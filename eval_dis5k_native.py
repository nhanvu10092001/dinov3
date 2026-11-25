"""Native-Resolution (Original Size) & Multi-Resolution Evaluation on DIS5K for DINOv3 Checkpoints.

Evaluates the two checkpoints in `dis5k_2_checkpoints/`:
  1. Default (Dense): `dis5k_2_checkpoints/dis5k_dense_finetune_512px_best.pth`
  2. Sparse (Hierarchical Indexer): `dis5k_2_checkpoints/dis5k_hierarchical_indexer_finetune_512px_best.pth`

Protocol:
  - Keeps original image aspect ratio and native resolution (snapped to the nearest multiple of patch_size=16,
    without resizing down to 512x512).
  - If an image exceeds `--max-native-tokens` (default 36,864 tokens = 3072x3072 px so that 100% of images
    run without CUDA OOM on an 8GB GPU; or auto-fallback on CUDA OOM when running with higher budget),
    proportionally scales `(H, W)` only as needed to fit GPU memory while preserving aspect ratio, and
    evaluates predicted masks against the exact original-resolution ground-truth mask `(H_orig, W_orig)`.
  - Computes full DIS5K segmentation metrics (`mIoU`, `Dice`, `maxF_beta`, `meanF_beta`, `MAE`),
    per-image inference latency (`mean_latency_ms`, `p50_latency_ms`, `p90_latency_ms`, `max_latency_ms`),
    peak GPU VRAM (`peak_vram_mb`), sparse indexer statistics (`mean_dynamic_k`, `mean_local_window`),
    and resolution bucket breakdowns across `DIS-VD` (470 images) and `DIS-TE1..TE4` (2,000 images).
  - Also runs a synthetic multi-resolution latency & VRAM scaling benchmark (`512x512` -> `5120x5120`)
    comparing Dense (Math SDPA / Flash SDPA) vs. Sparse (`HierarchicalIndexerAttention`).
"""

import argparse
import glob
import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from dinov3.layers.sparse_attention import LightningIndexerAttention, set_indexer_mode
from train_indexer_warmup import IMAGENET_MEAN, IMAGENET_STD, load_pretrained_dinov3_vits16


class SegDecoder(nn.Module):
    """Multi-level Conv + GroupNorm + GELU segmentation head matching the trained checkpoints."""

    def __init__(self, embed_dim: int = 384, n_layers: int = 4, decoder_dim: int = 256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim * n_layers, decoder_dim, kernel_size=1, bias=False),
            nn.GroupNorm(32, decoder_dim),
            nn.GELU(),
        )
        self.up1 = nn.Sequential(
            nn.Conv2d(decoder_dim, decoder_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, decoder_dim // 2),
            nn.GELU(),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(decoder_dim // 2, decoder_dim // 4, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, decoder_dim // 4),
            nn.GELU(),
        )
        self.head = nn.Conv2d(decoder_dim // 4, 1, kernel_size=1, bias=True)

    def forward(self, feats: Tuple[torch.Tensor, ...], out_size: Tuple[int, int]) -> torch.Tensor:
        x = torch.cat(feats, dim=1)
        x = self.proj(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up1(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up2(x)
        x = self.head(x)
        return F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)


class DINOv3SegModel(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        decoder_dim: int = 256,
        out_indices: Tuple[int, ...] = (2, 5, 8, 11),
    ):
        super().__init__()
        self.backbone = backbone
        self.out_indices = out_indices
        self.decoder = SegDecoder(
            embed_dim=backbone.embed_dim,
            n_layers=len(out_indices),
            decoder_dim=decoder_dim,
        )

    def forward(self, x: torch.Tensor, out_size: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        if out_size is None:
            out_size = (x.shape[-2], x.shape[-1])
        feats = self.backbone.get_intermediate_layers(x, n=self.out_indices, reshape=True, norm=True)
        return self.decoder(feats, out_size)


def compute_native_grid_size(
    orig_h: int,
    orig_w: int,
    patch_size: int = 16,
    max_tokens: Optional[int] = 36864,
) -> Tuple[int, int, float]:
    """Compute inference `(H_inf, W_inf)` divisible by `patch_size` while keeping native resolution
    (or scaling proportionally if `orig_tokens > max_tokens`)."""
    scale = 1.0
    if max_tokens is not None and max_tokens > 0:
        est_tokens = (orig_h / patch_size) * (orig_w / patch_size)
        if est_tokens > max_tokens:
            scale = math.sqrt(max_tokens / est_tokens)
    h_inf = max(patch_size, int(round((orig_h * scale) / patch_size)) * patch_size)
    w_inf = max(patch_size, int(round((orig_w * scale) / patch_size)) * patch_size)
    while max_tokens is not None and max_tokens > 0 and (h_inf // patch_size) * (w_inf // patch_size) > max_tokens:
        if h_inf >= w_inf and h_inf > patch_size:
            h_inf -= patch_size
        elif w_inf > patch_size:
            w_inf -= patch_size
        else:
            break
    linear_ratio = math.sqrt((h_inf * w_inf) / max(1, orig_h * orig_w))
    return h_inf, w_inf, min(1.0, linear_ratio)


@torch.no_grad()
def compute_dis_metrics_single(
    prob: torch.Tensor,
    gt: torch.Tensor,
    thresholds: torch.Tensor,
    beta2: float = 0.3,
) -> Tuple[float, float, float, np.ndarray, float]:
    """Compute binary IoU (@0.5), Dice (@0.5), MAE, and 33-threshold F_beta curve on GPU."""
    pred_bin = (prob >= 0.5).float()
    tp05 = (pred_bin * gt).sum().item()
    fp05 = (pred_bin * (1.0 - gt)).sum().item()
    fn05 = ((1.0 - pred_bin) * gt).sum().item()
    iou = tp05 / (tp05 + fp05 + fn05 + 1e-6)
    dice = (2.0 * tp05) / (2.0 * tp05 + fp05 + fn05 + 1e-6)
    mae = (prob - gt).abs().mean().item()

    # Multi-threshold F_beta (beta^2 = 0.3 standard in DIS5K / SOD) via 256-bin histogram on GPU
    gt_bool = gt >= 0.5
    total_pos = gt_bool.sum().item()
    if total_pos == 0:
        f_curve = np.zeros(len(thresholds), dtype=np.float64)
        return iou, dice, mae, f_curve, 0.0

    # Fast exact histogram thresholding (avoids allocating [T, H, W] for 6K x 8K masks)
    bins = 256
    prob_idx = (prob.clamp(0.0, 1.0) * (bins - 1)).long()
    pos_hist = torch.bincount(prob_idx[gt_bool], minlength=bins).float()
    neg_hist = torch.bincount(prob_idx[~gt_bool], minlength=bins).float()

    # Cumulative counts from threshold bin up to 255
    tp_cum = torch.flip(torch.cumsum(torch.flip(pos_hist, [0]), dim=0), [0])
    fp_cum = torch.flip(torch.cumsum(torch.flip(neg_hist, [0]), dim=0), [0])

    th_bins = (thresholds * (bins - 1)).long().clamp(0, bins - 1)
    tp_t = tp_cum[th_bins]
    fp_t = fp_cum[th_bins]
    prec = tp_t / (tp_t + fp_t + 1e-8)
    rec = tp_t / (total_pos + 1e-8)
    f_beta = ((1.0 + beta2) * prec * rec) / (beta2 * prec + rec + 1e-8)
    f_curve = f_beta.cpu().numpy().astype(np.float64)
    return iou, dice, mae, f_curve, float(f_curve.mean())


@torch.no_grad()
def evaluate_split_native(
    model: DINOv3SegModel,
    split_dir: str,
    device: torch.device,
    max_native_tokens: int = 36864,
    max_samples: Optional[int] = None,
    collect_sparse_stats: bool = False,
) -> Dict[str, object]:
    model.eval()
    im_files = sorted(glob.glob(os.path.join(split_dir, "im", "*.jpg")))
    if max_samples is not None and max_samples > 0:
        im_files = im_files[:max_samples]

    if collect_sparse_stats:
        for blk in model.backbone.blocks:
            if isinstance(blk.attn, LightningIndexerAttention):
                blk.attn.store_attention = True

    thresholds = torch.linspace(0.0, 1.0, 256, device=device)
    ious: List[float] = []
    dices: List[float] = []
    maes: List[float] = []
    f_curves: List[np.ndarray] = []
    latencies_ms: List[float] = []
    infer_tokens_list: List[int] = []
    orig_mp_list: List[float] = []
    scale_ratios: List[float] = []
    exact_native_flags: List[float] = []
    dyn_k_list: List[float] = []
    loc_w_list: List[float] = []
    dyn_reg_list: List[float] = []

    buckets_data = {
        "<=1.5K_px (<8K_tok)": {"ious": [], "dices": [], "f_curves": [], "maes": [], "lat": [], "tok": []},
        "1.5K..2.5K_px (8K..20K_tok)": {"ious": [], "dices": [], "f_curves": [], "maes": [], "lat": [], "tok": []},
        "2.5K..4K+_px (20K..40K_tok)": {"ious": [], "dices": [], "f_curves": [], "maes": [], "lat": [], "tok": []},
    }

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    # Warm-up GPU once
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        dummy = torch.zeros(1, 3, 512, 512, device=device)
        _ = model(dummy, out_size=(512, 512))
    torch.cuda.synchronize(device)
    del dummy

    t_split_start = time.perf_counter()
    for idx, im_p in enumerate(im_files):
        gt_p = im_p.replace("/im/", "/gt/").replace(".jpg", ".png")
        with Image.open(im_p) as im_pil_raw:
            im_pil = im_pil_raw.convert("RGB")
        with Image.open(gt_p) as gt_pil_raw:
            gt_pil = gt_pil_raw.convert("L")

        orig_w, orig_h = im_pil.size
        orig_mp_list.append((orig_h * orig_w) / 1e6)

        h_inf, w_inf, lin_ratio = compute_native_grid_size(
            orig_h, orig_w, patch_size=16, max_tokens=max_native_tokens
        )
        n_tok = (h_inf // 16) * (w_inf // 16)
        infer_tokens_list.append(n_tok)
        scale_ratios.append(lin_ratio)
        exact_native_flags.append(1.0 if lin_ratio >= 0.999 else 0.0)

        if (im_pil.height, im_pil.width) != (h_inf, w_inf):
            im_in = im_pil.resize((w_inf, h_inf), Image.BICUBIC)
        else:
            im_in = im_pil

        img_t = TF.normalize(TF.to_tensor(im_in), IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0).to(device)
        gt_t = (torch.from_numpy(np.array(gt_pil)).to(device).float() / 255.0 >= 0.5).float()

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        # Predict logits at inference grid and bilinearly upsample to exact original mask resolution (orig_h, orig_w)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(img_t, out_size=(orig_h, orig_w)).squeeze(0).squeeze(0).float()
        torch.cuda.synchronize(device)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        prob = logits.sigmoid()
        iou, dice, mae, f_curve, _ = compute_dis_metrics_single(prob, gt_t, thresholds)
        ious.append(iou)
        dices.append(dice)
        maes.append(mae)
        f_curves.append(f_curve)

        if collect_sparse_stats:
            k_blocks, w_blocks, r_blocks = [], [], []
            for blk in model.backbone.blocks:
                if isinstance(blk.attn, LightningIndexerAttention):
                    if blk.attn.last_dynamic_k is not None:
                        k_blocks.append(blk.attn.last_dynamic_k.float().mean().item())
                    if blk.attn.last_local_window_size is not None:
                        w_blocks.append(blk.attn.last_local_window_size.float().mean().item())
                    if getattr(blk.attn, "last_dynamic_regions", None) is not None:
                        r_blocks.append(blk.attn.last_dynamic_regions.float().mean().item())
                    # Clear cached diagnostic tensors & per-grid lookup tables so VRAM does not grow across diverse aspect ratios
                    blk.attn.last_route_idx = None
                    blk.attn.last_route_valid = None
                    blk.attn.last_dynamic_regions = None
                    blk.attn.last_semantic_idx = None
                    blk.attn.last_semantic_valid = None
                    blk.attn.last_dynamic_k = None
                    blk.attn.last_local_window_size = None
                    blk.attn.last_local_valid = None
                    if len(blk.attn._cache) > 8:
                        blk.attn._cache.clear()
            if k_blocks:
                dyn_k_list.append(float(np.mean(k_blocks)))
            if w_blocks:
                loc_w_list.append(float(np.mean(w_blocks)))
            if r_blocks:
                dyn_reg_list.append(float(np.mean(r_blocks)))
        else:
            for blk in model.backbone.blocks:
                if hasattr(blk.attn, "_cache") and len(blk.attn._cache) > 8:
                    blk.attn._cache.clear()

        if n_tok < 8000:
            bkey = "<=1.5K_px (<8K_tok)"
        elif n_tok < 20000:
            bkey = "1.5K..2.5K_px (8K..20K_tok)"
        else:
            bkey = "2.5K..4K+_px (20K..40K_tok)"
        buckets_data[bkey]["ious"].append(iou)
        buckets_data[bkey]["dices"].append(dice)
        buckets_data[bkey]["f_curves"].append(f_curve)
        buckets_data[bkey]["maes"].append(mae)
        buckets_data[bkey]["lat"].append(lat_ms)
        buckets_data[bkey]["tok"].append(n_tok)

        del img_t, gt_t, logits, prob
        if (idx + 1) % 100 == 0 or (idx + 1) == len(im_files):
            print(
                f"  [{os.path.basename(split_dir)}] {idx+1}/{len(im_files)} | "
                f"running mIoU={np.mean(ious)*100:.2f}% | Dice={np.mean(dices)*100:.2f}% | "
                f"mean_lat={np.mean(latencies_ms):.1f}ms | elapsed={time.perf_counter()-t_split_start:.1f}s",
                flush=True,
            )

    if collect_sparse_stats:
        for blk in model.backbone.blocks:
            if isinstance(blk.attn, LightningIndexerAttention):
                blk.attn.store_attention = False

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    mean_f_curve = np.mean(np.stack(f_curves, axis=0), axis=0)
    max_f_beta = float(np.max(mean_f_curve) * 100.0)
    mean_f_beta = float(np.mean(mean_f_curve) * 100.0)

    buckets_summary = {}
    for bkey, bd in buckets_data.items():
        if len(bd["ious"]) > 0:
            bf_curve = np.mean(np.stack(bd["f_curves"], axis=0), axis=0)
            buckets_summary[bkey] = {
                "count": len(bd["ious"]),
                "mIoU": float(np.mean(bd["ious"]) * 100.0),
                "Dice": float(np.mean(bd["dices"]) * 100.0),
                "maxF_beta": float(np.max(bf_curve) * 100.0),
                "meanF_beta": float(np.mean(bf_curve) * 100.0),
                "MAE": float(np.mean(bd["maes"])),
                "mean_latency_ms": float(np.mean(bd["lat"])),
                "p50_latency_ms": float(np.median(bd["lat"])),
                "mean_tokens": float(np.mean(bd["tok"])),
            }

    return {
        "num_images": len(im_files),
        "max_token_budget": max_native_tokens,
        "mean_infer_tokens": float(np.mean(infer_tokens_list)),
        "median_infer_tokens": float(np.median(infer_tokens_list)),
        "max_infer_tokens": int(np.max(infer_tokens_list)),
        "mean_orig_megapixels": float(np.mean(orig_mp_list)),
        "mean_linear_scale_ratio": float(np.mean(scale_ratios)),
        "exact_native_size_ratio_pct": float(np.mean(exact_native_flags) * 100.0),
        "mIoU": float(np.mean(ious) * 100.0),
        "Dice": float(np.mean(dices) * 100.0),
        "maxF_beta": max_f_beta,
        "meanF_beta": mean_f_beta,
        "MAE": float(np.mean(maes)),
        "mean_latency_ms": float(np.mean(latencies_ms)),
        "p50_latency_ms": float(np.median(latencies_ms)),
        "p90_latency_ms": float(np.percentile(latencies_ms, 90)),
        "max_latency_ms": float(np.max(latencies_ms)),
        "fps": float(1000.0 / np.mean(latencies_ms)),
        "peak_vram_mb": float(peak_vram_mb),
        "mean_dynamic_regions": float(np.mean(dyn_reg_list)) if dyn_reg_list else 0.0,
        "mean_dynamic_k": float(np.mean(dyn_k_list)) if dyn_k_list else 0.0,
        "mean_local_window": float(np.mean(loc_w_list)) if loc_w_list else 0.0,
        "buckets": buckets_summary,
    }


@torch.no_grad()
def benchmark_resolution_scaling(
    dense_model: DINOv3SegModel,
    sparse_model: DINOv3SegModel,
    device: torch.device,
    resolutions: Sequence[int] = (512, 1024, 1536, 2048, 2560, 3072),
    warmup: int = 1,
    repeats: int = 2,
) -> List[Dict[str, object]]:
    results = []
    amp_ctx = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    for res in resolutions:
        n_patch = (res // 16) * (res // 16)
        row: Dict[str, object] = {
            "resolution": f"{res}x{res}",
            "res_px": res,
            "patch_tokens": n_patch,
            "total_tokens": n_patch + 5,
        }

        # 1. Dense Math SDPA (explicit N x N attention matrix without FlashAttention kernel)
        dense_model.to(device).eval()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            with amp_ctx(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                x = torch.randn(1, 3, res, res, device=device)
                for _ in range(warmup):
                    _ = dense_model(x, out_size=(res, res))
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(repeats):
                    _ = dense_model(x, out_size=(res, res))
                torch.cuda.synchronize(device)
                row["dense_math_ms"] = float((time.perf_counter() - t0) * 1000.0 / repeats)
                row["dense_math_vram_mb"] = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
                del x
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                row["dense_math_ms"] = None
                row["dense_math_vram_mb"] = "OOM"
            else:
                raise
        dense_model.to("cpu")
        torch.cuda.empty_cache()

        # 2. Dense Flash/Default SDPA
        dense_model.to(device).eval()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            with amp_ctx():
                x = torch.randn(1, 3, res, res, device=device)
                for _ in range(warmup):
                    _ = dense_model(x, out_size=(res, res))
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(repeats):
                    _ = dense_model(x, out_size=(res, res))
                torch.cuda.synchronize(device)
                row["dense_flash_ms"] = float((time.perf_counter() - t0) * 1000.0 / repeats)
                row["dense_flash_vram_mb"] = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
                del x
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                row["dense_flash_ms"] = None
                row["dense_flash_vram_mb"] = "OOM"
            else:
                raise
        dense_model.to("cpu")
        torch.cuda.empty_cache()

        # 3. Sparse Hierarchical Indexer
        sparse_model.to(device).eval()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            with amp_ctx():
                x = torch.randn(1, 3, res, res, device=device)
                for _ in range(warmup):
                    _ = sparse_model(x, out_size=(res, res))
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(repeats):
                    _ = sparse_model(x, out_size=(res, res))
                torch.cuda.synchronize(device)
                row["sparse_hier_ms"] = float((time.perf_counter() - t0) * 1000.0 / repeats)
                row["sparse_hier_vram_mb"] = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
                del x
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                row["sparse_hier_ms"] = None
                row["sparse_hier_vram_mb"] = "OOM"
            else:
                raise
        sparse_model.to("cpu")
        torch.cuda.empty_cache()

        print(
            f"  [Scale {res}x{res} ({n_patch} tok)] "
            f"Dense(Math)={row['dense_math_ms']}ms ({row['dense_math_vram_mb']}MB) | "
            f"Dense(Flash)={row['dense_flash_ms']}ms ({row['dense_flash_vram_mb']}MB) | "
            f"Sparse(Hier)={row['sparse_hier_ms']}ms ({row['sparse_hier_vram_mb']}MB)",
            flush=True,
        )
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate Dense and Sparse DINOv3 Checkpoints on DIS5K at Original Size")
    parser.add_argument("--dis5k-dir", type=str, default="/home/si/study/xla/dinov3/data/dis5k")
    parser.add_argument(
        "--dense-ckpt",
        type=str,
        default="/home/si/study/xla/dinov3/dis5k_2_checkpoints/dis5k_dense_finetune_512px_best.pth",
    )
    parser.add_argument(
        "--sparse-ckpt",
        type=str,
        default="/home/si/study/xla/dinov3/dis5k_2_checkpoints/dis5k_hierarchical_indexer_finetune_512px_best.pth",
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["DIS-VD", "DIS-TE1", "DIS-TE2", "DIS-TE3", "DIS-TE4"],
    )
    parser.add_argument(
        "--max-native-tokens",
        type=int,
        default=16384,
        help="Max token budget per image for native-resolution evaluation (16384 = 2048x2048 px fits 8GB VRAM with unbounded 2-level Dynamic Top-p).",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--run-scaling", action="store_true", help="Also run multi-resolution latency scaling benchmark")
    parser.add_argument(
        "--output-json",
        type=str,
        default="/home/si/study/xla/dinov3/dis5k_2_checkpoints/dis5k_eval_original_size_results.json",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Setup] device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    # 1. Build & load Default (Dense) model
    dense_bb = load_pretrained_dinov3_vits16("dense", {}, sparse_layers=[])
    dense_model = DINOv3SegModel(dense_bb, decoder_dim=256)
    ckpt_dense = torch.load(args.dense_ckpt, map_location="cpu", weights_only=False)
    dense_model.load_state_dict(ckpt_dense["model"], strict=True)
    print(f"[Loaded] Default/Dense checkpoint: {args.dense_ckpt}", flush=True)

    # 2. Build & load Sparse (Hierarchical Indexer) model
    attn_kwargs = dict(
        region_size=2,
        topk_regions=None,
        region_top_p=0.5,
        k_semantic=None,
        dynamic_top_p=0.5,
        k_min=1,
        local_window=3,
        dynamic_local_windows=(3, 5, 7),
        dynamic_local_top_p=0.7,
        dynamic_local_max_ratio=0.5,
        indexer_heads=2,
        indexer_dim=16,
        indexer_use_rope=True,
        indexer_rope_base=100.0,
        indexer_loss_weight=0.1,
        indexer_mode="sparse",
    )
    sparse_bb = load_pretrained_dinov3_vits16(
        "hierarchical_indexer", attn_kwargs, sparse_layers=list(range(1, 12))
    )
    sparse_model = DINOv3SegModel(sparse_bb, decoder_dim=256)
    ckpt_sparse = torch.load(args.sparse_ckpt, map_location="cpu", weights_only=False)
    sparse_model.load_state_dict(ckpt_sparse["model"], strict=True)
    set_indexer_mode(sparse_model.backbone, "sparse")
    print(f"[Loaded] Sparse/Hierarchical-Indexer checkpoint: {args.sparse_ckpt}", flush=True)

    output_data: Dict[str, object] = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "args": vars(args),
        "splits": {},
    }
    if os.path.exists(args.output_json):
        try:
            with open(args.output_json) as f:
                output_data = json.load(f)
        except Exception:
            pass

    if args.run_scaling:
        print("\n==================== Multi-Resolution Latency & VRAM Scaling ====================", flush=True)
        output_data["resolution_scaling"] = benchmark_resolution_scaling(dense_model, sparse_model, device)
        with open(args.output_json, "w") as f:
            json.dump(output_data, f, indent=2)

    for split_name in args.splits:
        split_dir = os.path.join(args.dis5k_dir, split_name)
        if not os.path.isdir(split_dir):
            print(f"[Skip] {split_dir} not found", flush=True)
            continue

        output_data.setdefault("splits", {}).setdefault(split_name, {})

        for model_key, model_obj, is_sparse in [
            ("dense_finetune", dense_model, False),
            ("hierarchical_indexer_finetune", sparse_model, True),
        ]:
            print(f"\n==================== Evaluating {model_key} on {split_name} (Original Size) ====================", flush=True)
            model_obj.to(device).eval()
            metrics = evaluate_split_native(
                model_obj,
                split_dir=split_dir,
                device=device,
                max_native_tokens=args.max_native_tokens,
                max_samples=args.max_samples,
                collect_sparse_stats=is_sparse,
            )
            output_data["splits"][split_name][model_key] = metrics
            print(
                f"  --> [{split_name} | {model_key}] "
                f"mIoU={metrics['mIoU']:.2f}% | Dice={metrics['Dice']:.2f}% | "
                f"maxF={metrics['maxF_beta']:.2f}% | meanF={metrics['meanF_beta']:.2f}% | "
                f"MAE={metrics['MAE']:.4f} | mean_lat={metrics['mean_latency_ms']:.1f}ms "
                f"(p50={metrics['p50_latency_ms']:.1f}ms, p90={metrics['p90_latency_ms']:.1f}ms) | "
                f"peak_VRAM={metrics['peak_vram_mb']:.1f}MB",
                flush=True,
            )
            model_obj.to("cpu")
            torch.cuda.empty_cache()

            with open(args.output_json, "w") as f:
                json.dump(output_data, f, indent=2)

    print(f"\n[Done] Saved all original-size evaluation results to {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
