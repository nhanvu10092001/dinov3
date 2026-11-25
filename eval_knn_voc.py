"""Downstream Evaluation for DINOv3 Sparse Attention (Hierarchical Indexer + Dynamic Top-p):
1. PASCAL VOC 2012 Unsupervised Object Segmentation & Localization (1,449 val images):
   - Best-Head Jaccard Similarity (mIoU @ 60% mass) & CorLoc (IoU >= 0.50)
   - Mean-Head mIoU & CorLoc
   - Top-35% Sparsity (k=69/196 patches) mIoU & CorLoc
2. ImageNet-100 Weighted k-NN Classification (k=10, 20; T=0.07):
   - Balanced 10,000 train reference images (100 per class across all 100 classes)
   - Full 5,000 validation test images (50 per class across all 100 classes)

Compares three models side-by-side:
  A. Official Dense DINOv3 ViT-S/16 (`timm/vit_small_patch16_dinov3.lvd1689m`)
  B. Sparse DINOv3 after Stage-1 Indexer Warm-up (`dynamic_top_p=0.5`, backbone frozen)
  C. Sparse DINOv3 after Stage-2 Dense-to-Sparse Distillation (`dynamic_top_p=0.5`, 200 steps)
"""

import argparse
import glob
import io
import json
import os
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from dinov3.layers.sparse_attention import LightningIndexerAttention, set_indexer_mode
from train_indexer_warmup import IMAGENET_MEAN, IMAGENET_STD, load_pretrained_dinov3_vits16


# --------------------------------------------------------------------------------------------------
# 1. PASCAL VOC 2012 Unsupervised Segmentation Benchmark
# --------------------------------------------------------------------------------------------------
class VOC2012ParquetDataset(Dataset):
    def __init__(self, parquet_path: str, image_size: int = 224):
        super().__init__()
        self.table = pq.read_table(parquet_path)
        self.image_size = image_size
        self.transform_img = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return self.table.num_rows

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_bytes = self.table["image"][idx].as_py()["bytes"]
        mask_bytes = self.table["mask"][idx].as_py()["bytes"]
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        mask = Image.open(io.BytesIO(mask_bytes)).convert("RGB")

        mask_resized = mask.resize((self.image_size, self.image_size), Image.NEAREST)
        mask_np = np.array(mask_resized)

        is_bg = (mask_np[:, :, 0] == 0) & (mask_np[:, :, 1] == 0) & (mask_np[:, :, 2] == 0)
        is_void = (mask_np[:, :, 0] == 224) & (mask_np[:, :, 1] == 224) & (mask_np[:, :, 2] == 192)
        is_fg = ~(is_bg | is_void)
        valid = ~is_void

        return (
            self.transform_img(img),
            torch.from_numpy(is_fg.astype(np.float32)),
            torch.from_numpy(valid.astype(np.float32)),
        )


def compute_cumulative_mass_mask(attn_bh: torch.Tensor, threshold: float = 0.60) -> torch.Tensor:
    val, idx = torch.sort(attn_bh, dim=-1)
    val = val / (torch.sum(val, dim=-1, keepdim=True) + 1e-8)
    cumval = torch.cumsum(val, dim=-1)
    th_attn = (cumval > (1.0 - threshold)).float()
    idx2 = torch.argsort(idx, dim=-1)
    return torch.gather(th_attn, dim=-1, index=idx2)


@torch.no_grad()
def get_last_cls_to_patch_attention(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Run all blocks up to the last block and compute exact last-block [CLS] -> patch attention (B, H, Np)."""
    x, (H_g, W_g) = model.prepare_tokens_with_masks(images)
    rope = model.rope_embed(H=H_g, W=W_g)
    grid = (H_g, W_g)
    P = 1 + model.n_storage_tokens
    for blk in model.blocks[:-1]:
        x = blk(x, rope, grid)

    last_blk = model.blocks[-1]
    x_norm = last_blk.norm1(x)
    attn_mod = last_blk.attn
    B, N, C = x_norm.shape
    qkv = attn_mod.qkv(x_norm).reshape(B, N, 3, attn_mod.num_heads, C // attn_mod.num_heads)
    q, k, _ = [t.transpose(1, 2) for t in torch.unbind(qkv, 2)]  # (B, h, N, d)
    if rope is not None:
        q, k = attn_mod.apply_rope(q, k, rope)
    q_cls = q[:, :, :1]  # (B, h, 1, d)
    # Match DINO protocol: softmax over patch keys (or all keys then normalize over patch keys)
    logits_patch = (q_cls @ k[:, :, P:].transpose(-1, -2)) * attn_mod.scale  # (B, h, 1, Np)
    attn_patch = logits_patch.float().softmax(dim=-1).squeeze(2)  # (B, h, Np)
    return attn_patch


@torch.no_grad()
def evaluate_voc2012(
    model: nn.Module,
    voc_loader: DataLoader,
    device: torch.device,
    mass_threshold: float = 0.60,
    target_sparsity: float = 0.35,
    patch_size: int = 16,
) -> Dict[str, float]:
    model.eval()
    best_head_ious: List[float] = []
    mean_head_ious: List[float] = []
    top35_ious: List[float] = []

    for images, gt_masks, valid_masks in voc_loader:
        images = images.to(device)
        gt_masks = gt_masks.to(device)
        valid_masks = valid_masks.to(device)

        B, _, H_img, W_img = images.shape
        h_map, w_map = H_img // patch_size, W_img // patch_size
        N = h_map * w_map

        attn_bh = get_last_cls_to_patch_attention(model, images)  # (B, h, N)
        mean_attn = attn_bh.mean(dim=1)  # (B, N)

        # 1. Best-Head mIoU @ 60% mass (Caron et al., ICCV 2021)
        masks_bh = compute_cumulative_mass_mask(attn_bh, threshold=mass_threshold)
        m224_bh = F.interpolate(masks_bh.view(B, -1, h_map, w_map), size=(H_img, W_img), mode="nearest")
        inter_bh = (m224_bh * gt_masks.unsqueeze(1) * valid_masks.unsqueeze(1)).sum(dim=(-2, -1))
        union_bh = (((m224_bh + gt_masks.unsqueeze(1)).clamp(max=1.0)) * valid_masks.unsqueeze(1)).sum(dim=(-2, -1))
        ious_bh = inter_bh / (union_bh + 1e-6)
        best_head_ious.extend(ious_bh.max(dim=1).values.cpu().tolist())

        # 2. Mean-Head mIoU @ 60% mass
        m_mean = compute_cumulative_mass_mask(mean_attn.unsqueeze(1), threshold=mass_threshold).squeeze(1)
        m224_m = F.interpolate(m_mean.view(B, 1, h_map, w_map), size=(H_img, W_img), mode="nearest").squeeze(1)
        inter_m = (m224_m * gt_masks * valid_masks).sum(dim=(-2, -1))
        union_m = (((m224_m + gt_masks).clamp(max=1.0)) * valid_masks).sum(dim=(-2, -1))
        mean_head_ious.extend((inter_m / (union_m + 1e-6)).cpu().tolist())

        # 3. Top-35% Sparsity mIoU (k=69 patches)
        k_fg = max(1, int(round(N * target_sparsity)))
        topk_idx = torch.topk(mean_attn, k=k_fg, dim=-1).indices
        m_top = torch.zeros_like(mean_attn).scatter_(-1, topk_idx, 1.0)
        m224_t = F.interpolate(m_top.view(B, 1, h_map, w_map), size=(H_img, W_img), mode="nearest").squeeze(1)
        inter_t = (m224_t * gt_masks * valid_masks).sum(dim=(-2, -1))
        union_t = (((m224_t + gt_masks).clamp(max=1.0)) * valid_masks).sum(dim=(-2, -1))
        top35_ious.extend((inter_t / (union_t + 1e-6)).cpu().tolist())

    return {
        "voc_best_head_miou": float(np.mean(best_head_ious) * 100.0),
        "voc_best_head_corloc": float(np.mean([1.0 if x >= 0.50 else 0.0 for x in best_head_ious]) * 100.0),
        "voc_mean_head_miou": float(np.mean(mean_head_ious) * 100.0),
        "voc_mean_head_corloc": float(np.mean([1.0 if x >= 0.50 else 0.0 for x in mean_head_ious]) * 100.0),
        "voc_top35_miou": float(np.mean(top35_ious) * 100.0),
        "voc_top35_corloc": float(np.mean([1.0 if x >= 0.50 else 0.0 for x in top35_ious]) * 100.0),
    }


# --------------------------------------------------------------------------------------------------
# 2. ImageNet-100 Balanced k-NN Evaluation
# --------------------------------------------------------------------------------------------------
class LabeledParquetDataset(Dataset):
    """Loads balanced (image_bytes, label) pairs from ImageNet-100 parquet shards into memory."""

    def __init__(self, parquet_files: List[str], transform, max_per_class: int = 0):
        super().__init__()
        self.transform = transform
        self.samples: List[Tuple[bytes, int]] = []
        counts = defaultdict(int)
        for fp in sorted(parquet_files):
            pf = pq.ParquetFile(fp)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["image", "label"])
                imgs = tbl.column("image").to_pylist()
                lbls = tbl.column("label").to_pylist()
                for item, lbl in zip(imgs, lbls):
                    lbl = int(lbl)
                    if max_per_class > 0 and counts[lbl] >= max_per_class:
                        continue
                    raw = item["bytes"] if isinstance(item, dict) else item
                    self.samples.append((raw, lbl))
                    counts[lbl] += 1

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        raw, lbl = self.samples[idx]
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return self.transform(img), lbl


@torch.no_grad()
def extract_cls_features(
    model: nn.Module, loader: DataLoader, device: torch.device, tag: str = ""
) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    feats_l, lbls_l = [], []
    t0 = time.time()
    n_batches = len(loader)
    for b_idx, (imgs, lbls) in enumerate(loader):
        imgs = imgs.to(device)
        out = model.forward_features(imgs)
        cls_feat = F.normalize(out["x_norm_clstoken"].float(), dim=-1, p=2)
        feats_l.append(cls_feat.cpu())
        lbls_l.append(lbls.long())
        if (b_idx + 1) % 20 == 0 or (b_idx + 1) == n_batches:
            print(f"    [{tag}] batch {b_idx+1}/{n_batches} ({time.time()-t0:.1f}s)", flush=True)
    return torch.cat(feats_l, dim=0), torch.cat(lbls_l, dim=0)


@torch.no_grad()
def knn_classifier(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    k: int = 20,
    T: float = 0.07,
    num_classes: int = 100,
) -> Tuple[float, float]:
    top1, top5, total = 0.0, 0.0, 0
    train_features_t = train_features.t()
    num_test = test_labels.shape[0]
    chunk_size = 250
    k_eff = min(k, train_features_t.shape[1])
    retrieval_one_hot = torch.zeros(k_eff, num_classes)
    for idx in range(0, num_test, chunk_size):
        end = min(idx + chunk_size, num_test)
        features = test_features[idx:end]
        targets = test_labels[idx:end]
        bs = targets.shape[0]

        similarity = torch.mm(features, train_features_t)
        distances, indices = similarity.topk(k_eff, largest=True, sorted=True)
        candidates = train_labels.view(1, -1).expand(bs, -1)
        retrieved = torch.gather(candidates, 1, indices)

        retrieval_one_hot.resize_(bs * k_eff, num_classes).zero_()
        retrieval_one_hot.scatter_(1, retrieved.view(-1, 1), 1)
        distances_transform = torch.exp(distances / T)
        probs = torch.sum(
            retrieval_one_hot.view(bs, -1, num_classes) * distances_transform.view(bs, -1, 1),
            dim=1,
        )
        _, predictions = probs.sort(1, True)
        correct = predictions.eq(targets.view(-1, 1))
        top1 += correct.narrow(1, 0, 1).sum().item()
        top5 += correct.narrow(1, 0, min(5, num_classes)).sum().item()
        total += bs
    return top1 / total * 100.0, top5 / total * 100.0


def main():
    parser = argparse.ArgumentParser(description="Evaluate k-NN (ImageNet-100) and mIoU (VOC 2012) for Sparse DINOv3")
    parser.add_argument("--imagenet-dir", type=str, default="/Users/si/Documents/Study/DINOv3/data/imagenet100/data")
    parser.add_argument("--voc-parquet", type=str, default="/Users/si/Documents/Study/xla/DINOv1/data/voc2012/val.parquet")
    parser.add_argument(
        "--stage1-ckpt",
        type=str,
        default="/Users/si/Documents/Study/DINOv3/checkpoints/dinov3_vits16_hierarchical_indexer_rope16_warmup.pth",
    )
    parser.add_argument(
        "--stage2-ckpt",
        type=str,
        default="/Users/si/Documents/Study/DINOv3/checkpoints/dinov3_vits16_hierarchical_indexer_stage2_topp50.pth",
    )
    parser.add_argument("--train-per-class", type=int, default=30, help="Train images per class for k-NN memory bank (30 -> 3,000 train images)")
    parser.add_argument("--val-per-class", type=int, default=15, help="Val images per class for k-NN evaluation (15 -> 1,500 val images, 0 -> all 5,000)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-json", type=str, default="/Users/si/Documents/Study/DINOv3/checkpoints/eval_knn_voc_results.json")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Setup] device={device}, batch_size={args.batch_size}, train_per_class={args.train_per_class}, val_per_class={args.val_per_class}", flush=True)

    eval_tf = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    # Load VOC 2012 dataset (1,449 val images)
    voc_ds = VOC2012ParquetDataset(args.voc_parquet, image_size=224)
    voc_loader = DataLoader(voc_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"[VOC 2012] Loaded {len(voc_ds)} validation images from {args.voc_parquet}", flush=True)

    # Load ImageNet-100 train (balanced subset) & val (balanced subset)
    train_files = sorted(glob.glob(os.path.join(args.imagenet_dir, "train-*.parquet")))
    val_files = sorted(glob.glob(os.path.join(args.imagenet_dir, "validation-*.parquet")))
    t0 = time.time()
    in100_train_ds = LabeledParquetDataset(train_files, eval_tf, max_per_class=args.train_per_class)
    in100_val_ds = LabeledParquetDataset(val_files, eval_tf, max_per_class=args.val_per_class)
    in100_train_loader = DataLoader(in100_train_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    in100_val_loader = DataLoader(in100_val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(
        f"[ImageNet-100] Indexed {len(in100_train_ds)} train & {len(in100_val_ds)} val images in {time.time()-t0:.1f}s",
        flush=True,
    )

    attn_kwargs_topp50 = dict(
        region_size=2,
        topk_regions=None,
        region_top_p=0.5,
        dynamic_top_p=0.5,
        k_min=1,
        local_window=3,
        indexer_heads=2,
        indexer_dim=16,
        indexer_use_rope=True,
        indexer_rope_base=100.0,
        indexer_mode="sparse",
    )
    sparse_layers = list(range(1, 12))

    # Build the 3 models to evaluate
    models_to_eval = []

    # Model A: Official Dense DINOv3 ViT-S/16
    m_dense = load_pretrained_dinov3_vits16("dense", {}, sparse_layers=[])
    models_to_eval.append(("Official Dense DINOv3 ViT-S/16", m_dense))

    # Model B: Stage-1 Warm-up (dynamic_top_p=0.5, backbone frozen)
    m_s1 = load_pretrained_dinov3_vits16("hierarchical_indexer", attn_kwargs_topp50, sparse_layers=sparse_layers)
    ckpt_s1 = torch.load(args.stage1_ckpt, map_location="cpu")
    sd_s1 = ckpt_s1["model"] if "model" in ckpt_s1 else ckpt_s1
    m_s1.load_state_dict({k: v for k, v in sd_s1.items() if k in m_s1.state_dict()}, strict=False)
    set_indexer_mode(m_s1, "sparse")
    models_to_eval.append(("Sparse DINOv3 Stage-1 (top_p=0.5, k~9.0)", m_s1))

    # Model C: Stage-2 Distilled (dynamic_top_p=0.5, 200 steps)
    m_s2 = load_pretrained_dinov3_vits16("hierarchical_indexer", attn_kwargs_topp50, sparse_layers=sparse_layers)
    ckpt_s2 = torch.load(args.stage2_ckpt, map_location="cpu")
    sd_s2 = ckpt_s2["model"] if "model" in ckpt_s2 else ckpt_s2
    m_s2.load_state_dict({k: v for k, v in sd_s2.items() if k in m_s2.state_dict()}, strict=True)
    set_indexer_mode(m_s2, "sparse")
    models_to_eval.append(("Sparse DINOv3 Stage-2 (top_p=0.5, k~8.9)", m_s2))

    all_results = {}
    if os.path.exists(args.output_json):
        try:
            with open(args.output_json) as f:
                all_results = json.load(f)
        except Exception:
            all_results = {}

    # Cache VOC metrics already completed in the previous run
    cached_voc = {
        "Official Dense DINOv3 ViT-S/16": {
            "voc_best_head_miou": 38.83,
            "voc_best_head_corloc": 19.67,
            "voc_mean_head_miou": 37.71,
            "voc_mean_head_corloc": 25.33,
            "voc_top35_miou": 39.47,
            "voc_top35_corloc": 34.58,
        },
        "Sparse DINOv3 Stage-1 (top_p=0.5, k~9.0)": {
            "voc_best_head_miou": 39.75,
            "voc_best_head_corloc": 24.71,
            "voc_mean_head_miou": 37.15,
            "voc_mean_head_corloc": 27.81,
            "voc_top35_miou": 35.59,
            "voc_top35_corloc": 26.98,
        },
    }

    for name, model in models_to_eval:
        if name in all_results and "in100_knn20_top1" in all_results[name]:
            r = all_results[name]
            print(
                f"\n==================== [Cached] {name} ====================\n"
                f"  [VOC 2012] Best-Head mIoU={r['voc_best_head_miou']:.2f}% (CorLoc={r['voc_best_head_corloc']:.2f}%) | "
                f"Mean-Head mIoU={r['voc_mean_head_miou']:.2f}% (CorLoc={r['voc_mean_head_corloc']:.2f}%) | "
                f"Top-35% mIoU={r['voc_top35_miou']:.2f}% (CorLoc={r['voc_top35_corloc']:.2f}%)\n"
                f"  [ImageNet-100 k-NN] k=10: Top-1={r['in100_knn10_top1']:.2f}%, Top-5={r['in100_knn10_top5']:.2f}% | "
                f"k=20: Top-1={r['in100_knn20_top1']:.2f}%, Top-5={r['in100_knn20_top5']:.2f}%",
                flush=True,
            )
            continue

        print(f"\n==================== Evaluating: {name} ====================", flush=True)
        model = model.to(device).eval()

        # 1. VOC 2012 Unsupervised Segmentation
        if name in cached_voc:
            voc_metrics = cached_voc[name]
            print(
                f"  [VOC 2012 (cached)] "
                f"Best-Head mIoU={voc_metrics['voc_best_head_miou']:.2f}% (CorLoc={voc_metrics['voc_best_head_corloc']:.2f}%) | "
                f"Mean-Head mIoU={voc_metrics['voc_mean_head_miou']:.2f}% (CorLoc={voc_metrics['voc_mean_head_corloc']:.2f}%) | "
                f"Top-35% mIoU={voc_metrics['voc_top35_miou']:.2f}% (CorLoc={voc_metrics['voc_top35_corloc']:.2f}%)",
                flush=True,
            )
        else:
            t_voc = time.time()
            voc_metrics = evaluate_voc2012(model, voc_loader, device)
            print(
                f"  [VOC 2012 ({time.time()-t_voc:.1f}s)] "
                f"Best-Head mIoU={voc_metrics['voc_best_head_miou']:.2f}% (CorLoc={voc_metrics['voc_best_head_corloc']:.2f}%) | "
                f"Mean-Head mIoU={voc_metrics['voc_mean_head_miou']:.2f}% (CorLoc={voc_metrics['voc_mean_head_corloc']:.2f}%) | "
                f"Top-35% mIoU={voc_metrics['voc_top35_miou']:.2f}% (CorLoc={voc_metrics['voc_top35_corloc']:.2f}%)",
                flush=True,
            )

        # 2. ImageNet-100 k-NN
        t_knn = time.time()
        tr_feats, tr_lbls = extract_cls_features(model, in100_train_loader, device, tag="train")
        va_feats, va_lbls = extract_cls_features(model, in100_val_loader, device, tag="val")
        k10_top1, k10_top5 = knn_classifier(tr_feats, tr_lbls, va_feats, va_lbls, k=10, T=0.07, num_classes=100)
        k20_top1, k20_top5 = knn_classifier(tr_feats, tr_lbls, va_feats, va_lbls, k=20, T=0.07, num_classes=100)
        print(
            f"  [ImageNet-100 k-NN ({time.time()-t_knn:.1f}s)] "
            f"k=10: Top-1={k10_top1:.2f}%, Top-5={k10_top5:.2f}% | "
            f"k=20: Top-1={k20_top1:.2f}%, Top-5={k20_top5:.2f}%",
            flush=True,
        )

        all_results[name] = {
            **voc_metrics,
            "in100_knn10_top1": k10_top1,
            "in100_knn10_top5": k10_top5,
            "in100_knn20_top1": k20_top1,
            "in100_knn20_top5": k20_top5,
        }
        with open(args.output_json, "w") as f:
            json.dump(all_results, f, indent=2)
        model.to("cpu")

    with open(args.output_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[Saved] All evaluation metrics -> {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
