"""Stage-1 Dense Warm-up for Hierarchical / Lightning Indexer on DINOv3 ViT-S/16.

Follows the DeepSeek-V3.2 DSA Stage-1 protocol:
  - Load pretrained dense DINOv3 ViT-S/16 weights (`timm/vit_small_patch16_dinov3.lvd1689m`).
  - Freeze the entire backbone; train ONLY the lightweight `indexer.*` parameters (230K params)
    via KL distillation from each block's dense attention map (`indexer_mode="dense_distill"`).
  - Supports multi-resolution views (global 224px + local 96px) directly streamed from
    ImageNet-100 parquet shards (`clane9/imagenet-100`).
  - Evaluates before & after warm-up on ImageNet-100 validation:
      1. Mean KL divergence across 12 blocks
      2. Hierarchical Top-K recall vs dense attention mean-head Top-K
      3. Cosine similarity of [CLS] embeddings between dense DINOv3 and sparse mode

Usage:
    PYTHONPATH=/Users/si/Documents/Study/DINOv3 python train_indexer_warmup.py \
        --data-dir /Users/si/Documents/Study/DINOv3/data/imagenet100/data \
        --steps 1000 --batch-size 32
"""

import argparse
import glob
import io
import json
import math
import os
import random
import time
from typing import Dict, List, Optional

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import DataLoader, IterableDataset
from torchvision import transforms

from dinov3.layers.sparse_attention import (
    HierarchicalIndexerAttention,
    LightningIndexerAttention,
    collect_indexer_losses,
    set_indexer_mode,
)
from dinov3.models.vision_transformer import vit_small

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ParquetImageDataset(IterableDataset):
    """Streams PIL images from Hugging Face ImageNet-100 parquet shards without unpacking to disk."""

    def __init__(
        self,
        parquet_files: List[str],
        global_transform,
        local_transform=None,
        shuffle: bool = True,
        seed: int = 0,
        max_samples: Optional[int] = None,
    ):
        super().__init__()
        assert len(parquet_files) > 0, "No parquet files found"
        self.parquet_files = sorted(parquet_files)
        self.global_transform = global_transform
        self.local_transform = local_transform
        self.shuffle = shuffle
        self.seed = seed
        self.max_samples = max_samples
        self._epoch = 0

    def _iter_once(self):
        rng = random.Random(self.seed + self._epoch)
        files = list(self.parquet_files)
        if self.shuffle:
            rng.shuffle(files)
        seen = 0
        for fp in files:
            pf = pq.ParquetFile(fp)
            rg_indices = list(range(pf.num_row_groups))
            if self.shuffle:
                rng.shuffle(rg_indices)
            for rg in rg_indices:
                table = pf.read_row_group(rg, columns=["image"])
                col = table.column("image").to_pylist()
                if self.shuffle:
                    rng.shuffle(col)
                for item in col:
                    raw = item["bytes"] if isinstance(item, dict) else item
                    img = Image.open(io.BytesIO(raw)).convert("RGB")
                    g = self.global_transform(img)
                    if self.local_transform is not None:
                        yield g, self.local_transform(img)
                    else:
                        yield g
                    seen += 1
                    if self.max_samples is not None and seen >= self.max_samples:
                        return

    def __iter__(self):
        if self.max_samples is not None:
            yield from self._iter_once()
            return
        while True:
            yield from self._iter_once()
            self._epoch += 1


def load_pretrained_dinov3_vits16(
    attn_type: str,
    attn_kwargs: dict,
    sparse_layers: Optional[List[int]] = None,
    hf_repo: str = "timm/vit_small_patch16_dinov3.lvd1689m",
) -> torch.nn.Module:
    ckpt_path = hf_hub_download(hf_repo, "model.safetensors")
    sd = load_file(ckpt_path)
    mapped = {
        k.replace("reg_token", "storage_tokens")
        .replace(".gamma_1", ".ls1.gamma")
        .replace(".gamma_2", ".ls2.gamma"): v
        for k, v in sd.items()
    }
    model = vit_small(
        patch_size=16,
        n_storage_tokens=4,
        qkv_bias=False,
        mask_k_bias=False,
        layerscale_init=1e-5,
        pos_embed_rope_base=100.0,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_dtype="fp32",
        attn_type=attn_type,
        attn_kwargs=attn_kwargs,
        sparse_layers=sparse_layers,
    )
    model.init_weights()
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    assert not unexpected, f"Unexpected keys: {unexpected}"
    bad_missing = [k for k in missing if ".indexer." not in k and k not in ("mask_token", "rope_embed.periods")]
    assert not bad_missing, f"Unexpected missing keys: {bad_missing}"
    return model


@torch.no_grad()
def evaluate_indexer(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: int = 16,
) -> Dict[str, float]:
    """Measure dense-vs-sparse CLS cosine similarity, mean KL, and Top-K recall across all 12 blocks."""
    model.eval()
    # 1. Measure CLS cosine similarity: dense_distill (exact dense) vs sparse
    cos_sims = []
    # 2. Hook into every block's attention to measure recall@k of actual selected indices vs dense top-k
    recalls_by_block: Dict[int, List[float]] = {}
    kls_by_block: Dict[int, List[float]] = {}

    for b_idx, imgs in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        imgs = imgs.to(device)

        # Dense reference forward
        set_indexer_mode(model, "dense_distill")
        out_dense = model.forward_features(imgs)
        cls_dense = F.normalize(out_dense["x_norm_clstoken"].float(), dim=-1)

        # Sparse forward (with store_attention=True to capture last_semantic_idx)
        set_indexer_mode(model, "sparse")
        for blk in model.blocks:
            if isinstance(blk.attn, LightningIndexerAttention):
                blk.attn.store_attention = True
        out_sparse = model.forward_features(imgs)
        cls_sparse = F.normalize(out_sparse["x_norm_clstoken"].float(), dim=-1)
        cos_sims.append((cls_dense * cls_sparse).sum(-1).mean().item())

        # Per-block Top-K recall and KL against dense attention on the exact same block inputs
        x, (H_g, W_g) = model.prepare_tokens_with_masks(imgs)
        rope = model.rope_embed(H=H_g, W=W_g)
        P = x.shape[1] - H_g * W_g
        grid = (H_g, W_g)
        for li, blk in enumerate(model.blocks):
            attn_mod = blk.attn
            x_norm = blk.norm1(x)
            if isinstance(attn_mod, LightningIndexerAttention):
                B, N, C = x_norm.shape
                qkv = attn_mod.qkv(x_norm).reshape(B, N, 3, attn_mod.num_heads, C // attn_mod.num_heads)
                q, k, _ = [t.transpose(1, 2) for t in torch.unbind(qkv, 2)]
                q, k = attn_mod.apply_rope(q, k, rope)
                q_p, k_p = q[:, :, P:], k[:, :, P:]
                excl = attn_mod._local_exclusion(grid, device)
                dense_logits = ((q_p @ k_p.transpose(-1, -2)) * attn_mod.scale).float()
                dense_logits = dense_logits.masked_fill(excl, float("-inf"))
                target = dense_logits.softmax(-1).mean(1)  # (B, Np, Np)

                # Full KL of indexer
                I_full = attn_mod._indexer_scores(x_norm, P, grid=grid).float().masked_fill(excl, float("-inf"))
                kl = attn_mod._kl(target, I_full, ~excl.expand_as(target)).item()
                kls_by_block.setdefault(li, []).append(kl)

                # Recall of actual dynamically selected indices (hierarchical or flat) vs dense top-16
                true_topk = target.masked_fill(excl, -1.0).topk(min(16, target.shape[-1]), dim=-1).indices  # (B, Np, k_ref)
                # Run sparse attention on x_norm to get last_semantic_idx for this exact dense input
                attn_mod.store_attention = True
                _ = attn_mod(x_norm, rope=rope, grid_size=grid)
                sel_idx = attn_mod.last_semantic_idx  # (B, Np, k)
                sel_valid = getattr(attn_mod, "last_semantic_valid", None)
                match = true_topk.unsqueeze(-1) == sel_idx.unsqueeze(-2)
                if sel_valid is not None:
                    match = match & sel_valid.unsqueeze(-2)
                hit = match.any(-1).float().mean().item()
                recalls_by_block.setdefault(li, []).append(hit)

            # Advance x along the dense trajectory so every block is evaluated on clean dense inputs
            if isinstance(attn_mod, LightningIndexerAttention):
                attn_mod.indexer_mode = "dense_distill"
                x = blk(x, rope, grid)
                attn_mod.indexer_mode = "sparse"
            else:
                x = blk(x, rope, grid)

        for blk in model.blocks:
            if isinstance(blk.attn, LightningIndexerAttention):
                blk.attn.store_attention = False

    mean_kl = sum(sum(v) / len(v) for v in kls_by_block.values()) / max(len(kls_by_block), 1)
    mean_recall = sum(sum(v) / len(v) for v in recalls_by_block.values()) / max(len(recalls_by_block), 1)
    mean_cos = sum(cos_sims) / max(len(cos_sims), 1)
    return {
        "val_indexer_kl": mean_kl,
        "val_topk_recall": mean_recall,
        "val_cls_cos_sim": mean_cos,
    }


def main():
    parser = argparse.ArgumentParser(description="Stage-1 Indexer Dense Warm-up on ImageNet-100")
    parser.add_argument("--data-dir", type=str, default="/Users/si/Documents/Study/DINOv3/data/imagenet100/data")
    parser.add_argument("--output-dir", type=str, default="/Users/si/Documents/Study/DINOv3/checkpoints")
    parser.add_argument("--attn-type", type=str, default="hierarchical_indexer", choices=["hierarchical_indexer", "lightning_indexer"])
    parser.add_argument("--region-size", type=int, default=2)
    parser.add_argument("--topk-regions", type=int, default=None)
    parser.add_argument("--region-top-p", type=float, default=0.5)
    parser.add_argument("--dynamic-top-p", type=float, default=0.5, help="Dynamically select smallest top-k tokens per query with cumulative prob > p (e.g. 0.5)")
    parser.add_argument("--k-min", type=int, default=1, help="Minimum tokens kept per query when dynamic_top_p is set")
    parser.add_argument("--local-window", type=int, default=3)
    parser.add_argument("--indexer-heads", type=int, default=2)
    parser.add_argument("--indexer-dim", type=int, default=16)
    parser.add_argument("--indexer-use-rope", action="store_true", help="Enable DINOv3 2D RoPE inside LightningIndexer")
    parser.add_argument("--indexer-rope-dim", type=int, default=None, help="Partial RoPE dim inside indexer (default: full indexer_dim)")
    parser.add_argument("--indexer-rope-base", type=float, default=100.0)
    parser.add_argument("--dense-first-blocks", type=int, default=1, help="Number of initial blocks kept as dense SelfAttention (no indexer/KL)")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--use-local-crop", action="store_true", help="Also distill on 96x96 local crop each step")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[Setup] device={device}, attn_type={args.attn_type}, steps={args.steps}, bs={args.batch_size}, lr={args.lr}", flush=True)

    train_files = sorted(glob.glob(os.path.join(args.data_dir, "train-*.parquet")))
    val_files = sorted(glob.glob(os.path.join(args.data_dir, "validation-*.parquet")))
    assert train_files, f"No train-*.parquet found in {args.data_dir}"
    assert val_files, f"No validation-*.parquet found in {args.data_dir}"
    print(f"[Data] train shards={len(train_files)}, val shards={len(val_files)}", flush=True)

    global_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.4, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    local_tf = (
        transforms.Compose([
            transforms.RandomResizedCrop(96, scale=(0.05, 0.4), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        if args.use_local_crop
        else None
    )
    val_tf = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_ds = ParquetImageDataset(train_files, global_tf, local_tf, shuffle=True, seed=args.seed)
    val_ds = ParquetImageDataset(val_files, val_tf, None, shuffle=False, seed=args.seed, max_samples=args.eval_batches * args.batch_size)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=0)

    attn_kwargs = dict(
        dynamic_top_p=args.dynamic_top_p,
        k_min=args.k_min,
        local_window=args.local_window,
        indexer_heads=args.indexer_heads,
        indexer_dim=args.indexer_dim,
        indexer_use_rope=args.indexer_use_rope,
        indexer_rope_dim=args.indexer_rope_dim,
        indexer_rope_base=args.indexer_rope_base,
        indexer_loss_weight=1.0,
    )
    if args.attn_type == "hierarchical_indexer":
        attn_kwargs.update(
            region_size=args.region_size,
            topk_regions=args.topk_regions,
            region_top_p=args.region_top_p,
        )

    sparse_layers = list(range(args.dense_first_blocks, 12)) if args.dense_first_blocks > 0 else None
    model = load_pretrained_dinov3_vits16(args.attn_type, attn_kwargs, sparse_layers=sparse_layers).to(device)
    dense_count = sum(type(b.attn).__name__ == "SelfAttention" for b in model.blocks)
    print(f"[Arch] dense_blocks={dense_count} (0..{args.dense_first_blocks-1}), sparse_blocks={12 - dense_count}", flush=True)

    # Freeze entire backbone; train ONLY indexer.*
    for p in model.parameters():
        p.requires_grad_(False)
    indexer_params = []
    for name, p in model.named_parameters():
        if ".indexer." in name:
            p.requires_grad_(True)
            indexer_params.append(p)
    n_trainable = sum(p.numel() for p in indexer_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[Model] trainable={n_trainable:,} / {n_total:,} ({100.0 * n_trainable / n_total:.2f}%)", flush=True)

    # Baseline evaluation before warm-up
    before_metrics = evaluate_indexer(model, val_loader, device, max_batches=args.eval_batches)
    print(
        f"[Eval BEFORE] kl={before_metrics['val_indexer_kl']:.4f} | "
        f"topk_recall={before_metrics['val_topk_recall']*100:.2f}% | "
        f"cls_cos_sim={before_metrics['val_cls_cos_sim']:.4f}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(indexer_params, lr=args.lr, weight_decay=0.0)

    def lr_for_step(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * float(step + 1) / float(max(args.warmup_steps, 1))
        progress = float(step - args.warmup_steps) / float(max(args.steps - args.warmup_steps, 1))
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    set_indexer_mode(model, "dense_distill")
    model.train()

    t_start = time.perf_counter()
    running_kl = 0.0
    train_iter = iter(train_loader)

    for step in range(1, args.steps + 1):
        lr = lr_for_step(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch = next(train_iter)
        optimizer.zero_grad(set_to_none=True)
        if args.use_local_crop:
            g_imgs, l_imgs = batch
            g_imgs = g_imgs.to(device)
            l_imgs = l_imgs.to(device)
            outs = model.forward_features([g_imgs, l_imgs], [None, None])
            dummy = (outs[0]["x_norm_clstoken"].sum() + outs[1]["x_norm_clstoken"].sum()) * 0.0
        else:
            g_imgs = batch.to(device)
            out = model.forward_features(g_imgs)
            dummy = out["x_norm_clstoken"].sum() * 0.0

        dummy.backward()
        torch.nn.utils.clip_grad_norm_(indexer_params, max_norm=1.0)
        optimizer.step()

        losses = collect_indexer_losses(model)
        step_kl = sum(losses.values()) / max(len(losses), 1)
        running_kl += step_kl

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            elapsed = time.perf_counter() - t_start
            avg_kl = running_kl / (args.log_every if step % args.log_every == 0 and step > 1 else (1 if step == 1 else step % args.log_every))
            running_kl = 0.0
            print(
                f"[Step {step:4d}/{args.steps}] lr={lr:.2e} | train_kl={avg_kl:.4f} | "
                f"elapsed={elapsed:.1f}s ({elapsed/step*1000:.0f} ms/step)",
                flush=True,
            )

    after_metrics = evaluate_indexer(model, val_loader, device, max_batches=args.eval_batches)
    print(
        f"[Eval AFTER ] kl={after_metrics['val_indexer_kl']:.4f} | "
        f"topk_recall={after_metrics['val_topk_recall']*100:.2f}% | "
        f"cls_cos_sim={after_metrics['val_cls_cos_sim']:.4f}",
        flush=True,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    tags = []
    if args.dense_first_blocks > 0:
        tags.append(f"df{args.dense_first_blocks}")
    if args.indexer_use_rope:
        rdim = args.indexer_dim if args.indexer_rope_dim is None else args.indexer_rope_dim
        tags.append(f"rope{rdim}")
    tag_str = ("_" + "_".join(tags)) if tags else ""
    ckpt_name = f"dinov3_vits16_{args.attn_type}{tag_str}_warmup.pth"
    ckpt_path = os.path.join(args.output_dir, ckpt_name)
    indexer_sd = {k: v.cpu() for k, v in model.state_dict().items() if ".indexer." in k}
    torch.save(
        {
            "attn_type": args.attn_type,
            "attn_kwargs": attn_kwargs,
            "sparse_layers": sparse_layers,
            "args": vars(args),
            "before_metrics": before_metrics,
            "after_metrics": after_metrics,
            "indexer_state_dict": indexer_sd,
            "model": {k: v.cpu() for k, v in model.state_dict().items()},
        },
        ckpt_path,
    )
    metrics_path = os.path.join(args.output_dir, f"dinov3_vits16_{args.attn_type}{tag_str}_warmup_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({"args": vars(args), "before": before_metrics, "after": after_metrics}, f, indent=2)
    print(f"[Saved] checkpoint -> {ckpt_path}", flush=True)
    print(f"[Saved] metrics    -> {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
