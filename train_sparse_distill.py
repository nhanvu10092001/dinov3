"""Stage-2 Dense-to-Sparse Feature & Attention Distillation for DINOv3 ViT-S/16.

Implements Option A (2-model Dense-to-Sparse Distillation):
  1. Frozen Teacher: Official Dense DINOv3 ViT-S/16 (`timm/vit_small_patch16_dinov3.lvd1689m`).
  2. Trainable Student: Sparse DINOv3 ViT-S/16 with Block 0 dense (`SelfAttention`) and
     Blocks 1..11 using `HierarchicalIndexerAttention` (BiFormer 2D region pool + Lightning
     Indexer with DINOv3 2D RoPE + Dynamic Top-p selection `dynamic_top_p=0.5`), initialized
     from the Stage-1 warm-up checkpoint.

Two synergistic losses (no 3rd EMA model needed):
  - Output Alignment Loss (L_feat):
      Cosine distance + Smooth-L1 on normalized [CLS] and patch tokens between Sparse Student
      and Frozen Official Dense Teacher.
  - Internal Sparse Indexer KL Loss (L_KL-indexer):
      Injected automatically via `AddAuxiliaryLoss` inside each sparse block in `indexer_mode="sparse"`,
      aligning the indexer's scores on the dynamically selected keys with the student's evolving
      head-mean sparse attention weights.
"""

import argparse
import glob
import json
import math
import os
import random
import time
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from dinov3.layers.sparse_attention import (
    LightningIndexerAttention,
    collect_indexer_losses,
    set_indexer_mode,
)
from train_indexer_warmup import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ParquetImageDataset,
    load_pretrained_dinov3_vits16,
)


@torch.no_grad()
def evaluate_stage2(
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: int = 16,
) -> Dict[str, float]:
    """Evaluate Sparse Student against Frozen Official Dense Teacher on ImageNet-100 validation."""
    teacher.eval()
    student.eval()
    set_indexer_mode(student, "sparse")
    for blk in student.blocks:
        if isinstance(blk.attn, LightningIndexerAttention):
            blk.attn.store_attention = True

    cls_cos_list: List[float] = []
    patch_cos_list: List[float] = []
    cls_l2_list: List[float] = []
    k_by_block: Dict[int, List[float]] = {}

    for b_idx, imgs in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        imgs = imgs.to(device)
        out_t = teacher.forward_features(imgs)
        out_s = student.forward_features(imgs)

        cls_t = F.normalize(out_t["x_norm_clstoken"].float(), dim=-1)
        cls_s = F.normalize(out_s["x_norm_clstoken"].float(), dim=-1)
        cls_cos_list.append((cls_t * cls_s).sum(-1).mean().item())
        cls_l2_list.append((cls_t - cls_s).norm(dim=-1).mean().item())

        pat_t = F.normalize(out_t["x_norm_patchtokens"].float(), dim=-1)
        pat_s = F.normalize(out_s["x_norm_patchtokens"].float(), dim=-1)
        patch_cos_list.append((pat_t * pat_s).sum(-1).mean().item())

        for li, blk in enumerate(student.blocks):
            if isinstance(blk.attn, LightningIndexerAttention) and blk.attn.last_dynamic_k is not None:
                k_by_block.setdefault(li, []).append(blk.attn.last_dynamic_k.float().mean().item())

    for blk in student.blocks:
        if isinstance(blk.attn, LightningIndexerAttention):
            blk.attn.store_attention = False

    per_block_k = {f"block_{li}": sum(v) / len(v) for li, v in sorted(k_by_block.items())}
    mean_k = sum(per_block_k.values()) / max(len(per_block_k), 1)
    return {
        "val_cls_cos_sim": sum(cls_cos_list) / max(len(cls_cos_list), 1),
        "val_patch_cos_sim": sum(patch_cos_list) / max(len(patch_cos_list), 1),
        "val_cls_l2": sum(cls_l2_list) / max(len(cls_l2_list), 1),
        "val_mean_dynamic_k": mean_k,
        "val_per_block_k": per_block_k,
    }


def main():
    parser = argparse.ArgumentParser(description="Stage-2 Dense-to-Sparse Distillation on ImageNet-100")
    parser.add_argument("--data-dir", type=str, default="/Users/si/Documents/Study/DINOv3/data/imagenet100/data")
    parser.add_argument(
        "--warmup-ckpt",
        type=str,
        default="/Users/si/Documents/Study/DINOv3/checkpoints/dinov3_vits16_hierarchical_indexer_rope16_warmup.pth",
    )
    parser.add_argument("--output-dir", type=str, default="/Users/si/Documents/Study/DINOv3/checkpoints")
    parser.add_argument("--region-size", type=int, default=2)
    parser.add_argument("--topk-regions", type=int, default=8)
    parser.add_argument("--k-semantic", type=int, default=32)
    parser.add_argument("--dynamic-top-p", type=float, default=0.5)
    parser.add_argument("--k-min", type=int, default=1)
    parser.add_argument("--local-window", type=int, default=3)
    parser.add_argument("--indexer-heads", type=int, default=2)
    parser.add_argument("--indexer-dim", type=int, default=16)
    parser.add_argument("--indexer-rope-base", type=float, default=100.0)
    parser.add_argument("--indexer-loss-weight", type=float, default=0.1)
    parser.add_argument("--dense-first-blocks", type=int, default=1)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--backbone-lr", type=float, default=5e-5)
    parser.add_argument("--indexer-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=200)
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
    print(
        f"[Setup] device={device}, steps={args.steps}, bs={args.batch_size}, "
        f"backbone_lr={args.backbone_lr}, indexer_lr={args.indexer_lr}, dynamic_top_p={args.dynamic_top_p}",
        flush=True,
    )

    train_files = sorted(glob.glob(os.path.join(args.data_dir, "train-*.parquet")))
    val_files = sorted(glob.glob(os.path.join(args.data_dir, "validation-*.parquet")))
    assert train_files and val_files, f"Missing parquet shards in {args.data_dir}"

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.4, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_ds = ParquetImageDataset(train_files, train_tf, None, shuffle=True, seed=args.seed)
    val_ds = ParquetImageDataset(
        val_files, val_tf, None, shuffle=False, seed=args.seed, max_samples=args.eval_batches * args.batch_size
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=0)

    # 1. Load Frozen Official Dense Teacher
    teacher = load_pretrained_dinov3_vits16("dense", {}, sparse_layers=[]).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # 2. Load Sparse Student (Block 0 dense + Blocks 1..11 HierarchicalIndexerAttention + RoPE + Dynamic Top-p)
    attn_kwargs = dict(
        region_size=args.region_size,
        topk_regions=args.topk_regions,
        k_semantic=args.k_semantic,
        dynamic_top_p=args.dynamic_top_p,
        k_min=args.k_min,
        local_window=args.local_window,
        indexer_heads=args.indexer_heads,
        indexer_dim=args.indexer_dim,
        indexer_use_rope=True,
        indexer_rope_base=args.indexer_rope_base,
        indexer_loss_weight=args.indexer_loss_weight,
        indexer_mode="sparse",
    )
    sparse_layers = list(range(args.dense_first_blocks, 12))
    student = load_pretrained_dinov3_vits16(
        "hierarchical_indexer", attn_kwargs, sparse_layers=sparse_layers
    ).to(device)

    if os.path.exists(args.warmup_ckpt):
        ckpt = torch.load(args.warmup_ckpt, map_location="cpu")
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        # Filter out blocks.0.attn.indexer.* if block 0 is dense
        filtered = {k: v for k, v in state.items() if k in student.state_dict()}
        student.load_state_dict(filtered, strict=False)
        print(f"[Init] Loaded Stage-1 warm-up weights from {args.warmup_ckpt}", flush=True)

    # Parameter groups: train attention projections + norms + layerscale + indexer (keep FFN & patch_embed frozen or low-lr;
    # here we train all attention qkv/proj/ls1/norm1/norm/cls_norm + indexer so sparse attention adapts fast without overfitting FFN)
    backbone_params = []
    indexer_params = []
    for name, p in student.named_parameters():
        if name == "mask_token":
            p.requires_grad_(False)
            continue
        if ".indexer." in name:
            p.requires_grad_(True)
            indexer_params.append(p)
        elif any(k in name for k in (".attn.", ".norm1.", ".ls1.", "norm.", "cls_norm.", "cls_token", "storage_tokens")):
            p.requires_grad_(True)
            backbone_params.append(p)
        else:
            p.requires_grad_(False)

    n_bb = sum(p.numel() for p in backbone_params)
    n_idx = sum(p.numel() for p in indexer_params)
    n_tot = sum(p.numel() for p in student.parameters())
    print(
        f"[Student] trainable backbone(attn+norm)={n_bb:,} | indexer={n_idx:,} | total={n_bb+n_idx:,}/{n_tot:,} "
        f"({100.0*(n_bb+n_idx)/n_tot:.1f}%)",
        flush=True,
    )

    before_metrics = evaluate_stage2(teacher, student, val_loader, device, max_batches=args.eval_batches)
    print(
        f"[Eval BEFORE Stage-2] cls_cos_sim={before_metrics['val_cls_cos_sim']:.4f} | "
        f"patch_cos_sim={before_metrics['val_patch_cos_sim']:.4f} | "
        f"mean_dynamic_k={before_metrics['val_mean_dynamic_k']:.2f}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr, "weight_decay": args.weight_decay},
            {"params": indexer_params, "lr": args.indexer_lr, "weight_decay": 0.0},
        ]
    )

    def lr_scale(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(args.warmup_steps, 1))
        progress = float(step - args.warmup_steps) / float(max(args.steps - args.warmup_steps, 1))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    os.makedirs(args.output_dir, exist_ok=True)
    p_tag = f"topp{int(args.dynamic_top_p*100)}" if args.dynamic_top_p is not None else f"k{args.k_semantic}"
    ckpt_path = os.path.join(
        args.output_dir, f"dinov3_vits16_hierarchical_indexer_stage2_{p_tag}.pth"
    )
    metrics_path = os.path.join(
        args.output_dir, f"dinov3_vits16_hierarchical_indexer_stage2_{p_tag}_metrics.json"
    )

    def save_state(step_done: int, cur_metrics: Dict[str, float]):
        torch.save(
            {
                "attn_type": "hierarchical_indexer",
                "attn_kwargs": attn_kwargs,
                "sparse_layers": sparse_layers,
                "steps": step_done,
                "before_metrics": before_metrics,
                "after_metrics": cur_metrics,
                "model": student.state_dict(),
            },
            ckpt_path,
        )
        with open(metrics_path, "w") as f:
            json.dump(
                {
                    "args": vars(args),
                    "steps_completed": step_done,
                    "before_metrics": before_metrics,
                    "after_metrics": cur_metrics,
                    "history": history,
                },
                f,
                indent=2,
            )

    student.train()
    set_indexer_mode(student, "sparse")
    train_iter = iter(train_loader)
    history = []
    t0 = time.time()
    running_feat = 0.0
    running_cls = 0.0
    running_pat = 0.0
    running_kl = 0.0
    last_eval_metrics = before_metrics

    try:
        for step in range(args.steps):
            imgs = next(train_iter).to(device)
            scale = lr_scale(step)
            optimizer.param_groups[0]["lr"] = args.backbone_lr * scale
            optimizer.param_groups[1]["lr"] = args.indexer_lr * scale
            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                out_t = teacher.forward_features(imgs)
                t_cls = out_t["x_norm_clstoken"].float().contiguous()
                t_pat = out_t["x_norm_patchtokens"].float().contiguous()
                t_cls_norm = F.normalize(t_cls, dim=-1)
                t_pat_norm = F.normalize(t_pat, dim=-1)

            out_s = student.forward_features(imgs)
            s_cls = out_s["x_norm_clstoken"].float().contiguous()
            s_pat = out_s["x_norm_patchtokens"].float().contiguous()
            s_cls_norm = F.normalize(s_cls, dim=-1)
            s_pat_norm = F.normalize(s_pat, dim=-1)

            # Output Feature Distillation Loss: Cosine + Smooth-L1 on CLS and Patch tokens
            loss_cls_cos = 1.0 - (s_cls_norm * t_cls_norm).sum(dim=-1).mean()
            loss_pat_cos = 1.0 - (s_pat_norm * t_pat_norm).sum(dim=-1).mean()
            loss_cls_l1 = F.smooth_l1_loss(s_cls, t_cls)
            loss_pat_l1 = F.smooth_l1_loss(s_pat, t_pat)
            loss_feat = loss_cls_cos + loss_pat_cos + 0.5 * (loss_cls_l1 + loss_pat_l1)

            # Backward triggers both loss_feat and AddAuxiliaryLoss (L_KL-indexer on selected sparse keys)
            loss_feat.backward()
            torch.nn.utils.clip_grad_norm_(backbone_params + indexer_params, max_norm=1.0)
            optimizer.step()

            kl_dict = collect_indexer_losses(student)
            step_kl = sum(kl_dict.values()) / max(len(kl_dict), 1)
            running_feat += loss_feat.item()
            running_cls += (1.0 - loss_cls_cos.item())
            running_pat += (1.0 - loss_pat_cos.item())
            running_kl += step_kl

            if (step + 1) % args.log_every == 0 or step == 0:
                denom = args.log_every if (step + 1) % args.log_every == 0 and step > 0 else 1
                avg_feat = running_feat / denom
                avg_cls = running_cls / denom
                avg_pat = running_pat / denom
                avg_kl = running_kl / denom
                running_feat = running_cls = running_pat = running_kl = 0.0
                elapsed = time.time() - t0
                print(
                    f"[Step {step+1:4d}/{args.steps}] loss_feat={avg_feat:.4f} | "
                    f"train_cls_cos={avg_cls:.4f} | train_patch_cos={avg_pat:.4f} | "
                    f"sparse_idx_kl={avg_kl:.4f} | lr_bb={optimizer.param_groups[0]['lr']:.2e} | "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )
                history.append(
                    {
                        "step": step + 1,
                        "train_loss_feat": avg_feat,
                        "train_cls_cos": avg_cls,
                        "train_patch_cos": avg_pat,
                        "train_sparse_indexer_kl": avg_kl,
                    }
                )
                save_state(step + 1, last_eval_metrics)

            if (step + 1) % args.eval_every == 0 and (step + 1) < args.steps:
                mid_metrics = evaluate_stage2(teacher, student, val_loader, device, max_batches=args.eval_batches)
                last_eval_metrics = mid_metrics
                print(
                    f"  --> [Val @ Step {step+1}] cls_cos_sim={mid_metrics['val_cls_cos_sim']:.4f} | "
                    f"patch_cos_sim={mid_metrics['val_patch_cos_sim']:.4f} | "
                    f"mean_dynamic_k={mid_metrics['val_mean_dynamic_k']:.2f}",
                    flush=True,
                )
                save_state(step + 1, last_eval_metrics)
                student.train()
                set_indexer_mode(student, "sparse")
    except KeyboardInterrupt:
        print("\n[Interrupted] Caught SIGINT, saving current checkpoint...", flush=True)

    after_metrics = evaluate_stage2(teacher, student, val_loader, device, max_batches=args.eval_batches)
    print(
        f"[Eval AFTER Stage-2]  cls_cos_sim={after_metrics['val_cls_cos_sim']:.4f} | "
        f"patch_cos_sim={after_metrics['val_patch_cos_sim']:.4f} | "
        f"mean_dynamic_k={after_metrics['val_mean_dynamic_k']:.2f}",
        flush=True,
    )
    save_state(len(history) * args.log_every, after_metrics)
    print(f"[Saved] checkpoint -> {ckpt_path}", flush=True)
    print(f"[Saved] metrics    -> {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
