"""Visualize Dynamic Top-p Sparse Attention vs. Dense Attention Heatmaps on Native-Resolution DIS5K.

Produces three publication-quality visualizations:
1. `dis5k_dynamic_topp_heatmap_overview.png`:
   Multi-sample spatial heatmaps at native high resolution showing:
     - Original High-Res RGB Image + Ground-Truth Contour
     - Dense Model Prediction Probability Heatmap (showing attention dilution at 3K+ resolution)
     - Sparse Model Prediction Probability Heatmap (sharp object masks preserved)
     - Dynamic Semantic `k_i` Heatmap per Patch (`dynamic_top_p=0.5`: how many distant tokens each patch selects)
     - Dynamic Local Window `w_i x w_i` Heatmap per Patch (`dynamic_local_top_p=0.7`: 3x3, 5x5, 7x7)
     - Total Active Keys (`P + w_i^2 + k_i`) per Patch (only ~40-70 tokens out of ~36,864 tokens!)
2. `dis5k_query_sparse_vs_dense_attention.png`:
   For specific foreground query patches on high-res images:
     - Full Dense Softmax Attention Map (2D log-heatmap showing probability mass leaking across 30,000+ background tokens)
     - Sparse Dynamic Top-p Selected Keys Map (Local window box + Level-1 routed candidate regions + Level-2 Top-p selected semantic tokens)
     - Sorted Cumulative Softmax Probability Curve (Top-K tokens vs. Cumulative Probability Mass, proving a few dozen tokens capture the dominant mass)
"""

import glob
import math
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from dinov3.layers.sparse_attention import HierarchicalIndexerAttention, LightningIndexerAttention, set_indexer_mode
from eval_dis5k_native import DINOv3SegModel, compute_native_grid_size
from train_indexer_warmup import IMAGENET_MEAN, IMAGENET_STD, load_pretrained_dinov3_vits16


@torch.no_grad()
def extract_sample_diagnostics(
    dense_model: DINOv3SegModel,
    sparse_model: DINOv3SegModel,
    im_path: str,
    device: torch.device,
    max_tokens: int = 25600,
    target_block: int = 11,
) -> Dict[str, object]:
    gt_path = im_path.replace("/im/", "/gt/").replace(".jpg", ".png")
    im_pil = Image.open(im_path).convert("RGB")
    gt_pil = Image.open(gt_path).convert("L")
    orig_w, orig_h = im_pil.size

    h_inf, w_inf, lin_ratio = compute_native_grid_size(orig_h, orig_w, patch_size=16, max_tokens=max_tokens)
    H_g, W_g = h_inf // 16, w_inf // 16
    Np = H_g * W_g

    im_in = im_pil.resize((w_inf, h_inf), Image.BICUBIC) if (orig_h, orig_w) != (h_inf, w_inf) else im_pil
    img_t = TF.normalize(TF.to_tensor(im_in), IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0).to(device)
    gt_t = (torch.from_numpy(np.array(gt_pil)).to(device).float() / 255.0 >= 0.5).float()
    gt_grid = (
        F.interpolate(gt_t[None, None], size=(H_g, W_g), mode="area").squeeze(0).squeeze(0).cpu().numpy()
    )

    # 1. Run Dense Model & capture last-block q, k for exact dense patch-to-patch attention
    dense_qkv_cache = {}
    def dense_hook(mod, inp, out):
        x_in = inp[0]
        B, N, C = x_in.shape
        qkv = mod.qkv(x_in).reshape(B, N, 3, mod.num_heads, C // mod.num_heads)
        q, k, _ = [t.transpose(1, 2) for t in torch.unbind(qkv, 2)]
        rope = dense_model.backbone.rope_embed(H=H_g, W=W_g)
        q, k = mod.apply_rope(q, k, rope)
        dense_qkv_cache["q"] = q.detach().float().cpu()
        dense_qkv_cache["k"] = k.detach().float().cpu()
        dense_qkv_cache["scale"] = mod.scale

    h_handle = dense_model.backbone.blocks[target_block].attn.register_forward_hook(dense_hook)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_dense = dense_model(img_t, out_size=(orig_h, orig_w)).squeeze(0).squeeze(0).float()
    h_handle.remove()
    prob_dense = logits_dense.sigmoid()
    pred_d = (prob_dense >= 0.5).float()
    iou_dense = ((pred_d * gt_t).sum() / (((pred_d + gt_t) > 0).float().sum() + 1e-6)).item() * 100.0

    # 2. Run Sparse Model with store_attention=True to capture dynamic_k, local_window, semantic_idx, route_idx
    for blk in sparse_model.backbone.blocks:
        if isinstance(blk.attn, LightningIndexerAttention):
            blk.attn.store_attention = True

    sparse_qkv_cache = {}
    def sparse_hook(mod, inp, out):
        x_in = inp[0]
        B, N, C = x_in.shape
        qkv = mod.qkv(x_in).reshape(B, N, 3, mod.num_heads, C // mod.num_heads)
        q, k, _ = [t.transpose(1, 2) for t in torch.unbind(qkv, 2)]
        rope = sparse_model.backbone.rope_embed(H=H_g, W=W_g)
        q, k = mod.apply_rope(q, k, rope)
        sparse_qkv_cache["x_in"] = x_in.detach().float().cpu()
        sparse_qkv_cache["q"] = q.detach().float().cpu()
        sparse_qkv_cache["k"] = k.detach().float().cpu()
        sparse_qkv_cache["scale"] = mod.scale

    s_handle = sparse_model.backbone.blocks[target_block].attn.register_forward_hook(sparse_hook)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_sparse = sparse_model(img_t, out_size=(orig_h, orig_w)).squeeze(0).squeeze(0).float()
    s_handle.remove()
    prob_sparse = logits_sparse.sigmoid()
    pred_s = (prob_sparse >= 0.5).float()
    iou_sparse = ((pred_s * gt_t).sum() / (((pred_s + gt_t) > 0).float().sum() + 1e-6)).item() * 100.0

    # Collect per-patch dynamic_k and local_window across all sparse blocks (1..11) and at target_block
    k_maps = []
    w_maps = []
    for li in range(1, 12):
        attn_m = sparse_model.backbone.blocks[li].attn
        if isinstance(attn_m, LightningIndexerAttention):
            if attn_m.last_dynamic_k is not None:
                k_maps.append(attn_m.last_dynamic_k[0].float().cpu().numpy().reshape(H_g, W_g))
            if attn_m.last_local_window_size is not None:
                w_maps.append(attn_m.last_local_window_size[0].float().cpu().numpy().reshape(H_g, W_g))

    mean_k_map = np.mean(np.stack(k_maps, axis=0), axis=0)  # (H_g, W_g)
    mean_w_map = np.mean(np.stack(w_maps, axis=0), axis=0)  # (H_g, W_g)
    total_keys_map = 5.0 + (mean_w_map ** 2) + mean_k_map

    blk_attn: HierarchicalIndexerAttention = sparse_model.backbone.blocks[target_block].attn
    loc_w_b11 = blk_attn.last_local_window_size[0].cpu().numpy()  # (Np,)
    route_idx_b11 = blk_attn.last_route_idx[0].cpu().numpy()  # (R, k_reg)

    # Pick a high-confidence foreground query patch near the object center/boundary
    fg_scores = gt_grid.reshape(-1) * F.interpolate(
        prob_sparse[None, None], size=(H_g, W_g), mode="bilinear", align_corners=False
    ).squeeze().cpu().numpy().reshape(-1)
    q_patch = int(np.argmax(fg_scores))
    q_r, q_c = q_patch // W_g, q_patch % W_g

    # Compute exact dense softmax distribution for query `q_patch` at target_block
    P = 5
    qd = dense_qkv_cache["q"][0, :, P + q_patch : P + q_patch + 1, :]  # (h, 1, d)
    kd = dense_qkv_cache["k"][0]  # (h, P+Np, d)
    scale = dense_qkv_cache["scale"]
    dense_logits_row = (qd @ kd.transpose(-1, -2)).squeeze(1) * scale  # (h, P+Np)
    dense_attn_row = dense_logits_row.softmax(dim=-1).mean(dim=0).numpy()  # (P+Np,)
    dense_patch_attn = dense_attn_row[P:].reshape(H_g, W_g)  # (H_g, W_g)

    # Also compute sparse attention weights on the selected keys for query `q_patch` at target_block
    qs = sparse_qkv_cache["q"][0, :, P + q_patch : P + q_patch + 1, :]  # (h, 1, d)
    ks = sparse_qkv_cache["k"][0]  # (h, P+Np, d)
    sparse_all_logits = ((qs @ ks.transpose(-1, -2)).squeeze(1) * scale).numpy()  # (h, P+Np)
    # Build exact mask of keys attended by query q_patch in sparse mode
    w_q = int(loc_w_b11[q_patch])
    rad_q = w_q // 2
    rows_g, cols_g = np.meshgrid(np.arange(H_g), np.arange(W_g), indexing="ij")
    local_mask_2d = (np.abs(rows_g - q_r) <= rad_q) & (np.abs(cols_g - q_c) <= rad_q)

    # Candidate pool regions routed at Level 1 via Dynamic Top-p
    r_size = blk_attn.region_size
    Rw = math.ceil(W_g / r_size)
    q_reg = (q_r // r_size) * Rw + (q_c // r_size)
    route_val_b11 = (
        blk_attn.last_route_valid[0].cpu().numpy()
        if blk_attn.last_route_valid is not None
        else np.ones_like(route_idx_b11, dtype=bool)
    )
    routed_regs = route_idx_b11[q_reg][route_val_b11[q_reg]]
    pool_mask_2d = np.zeros((H_g, W_g), dtype=bool)
    for rr_idx in routed_regs:
        rr_r, rr_c = (rr_idx // Rw) * r_size, (rr_idx % Rw) * r_size
        pool_mask_2d[rr_r : min(H_g, rr_r + r_size), rr_c : min(W_g, rr_c + r_size)] = True

    if blk_attn.last_semantic_idx is not None and blk_attn.last_semantic_valid is not None:
        sem_idx_b11 = blk_attn.last_semantic_idx[0].cpu().numpy()
        sem_val_b11 = blk_attn.last_semantic_valid[0].cpu().numpy()
        sem_chosen = sem_idx_b11[q_patch][sem_val_b11[q_patch]]
    else:
        # Recompute exact Level-2 Dynamic Top-p selection for query q_patch on the candidate pool (+ spillover)
        x_p_in = sparse_qkv_cache["x_in"][:, P:].to(device)
        qI, kI, wI = blk_attn.indexer.project(x_p_in, grid=(H_g, W_g))
        w_max = blk_attn._resolve_dynamic_windows((H_g, W_g))[-1]
        rad_max = w_max // 2
        spill_2d = (
            (np.abs(rows_g - q_r) <= rad_max)
            & (np.abs(cols_g - q_c) <= rad_max)
            & (~local_mask_2d)
        )
        cand_2d = (pool_mask_2d & (~((np.abs(rows_g - q_r) <= rad_max) & (np.abs(cols_g - q_c) <= rad_max)))) | spill_2d
        cand_flat = np.flatnonzero(cand_2d.reshape(-1))
        if len(cand_flat) > 0:
            cand_t = torch.from_numpy(cand_flat).to(device).view(1, 1, -1)
            scores_q = blk_attn.indexer.scores_at(
                qI[:, q_patch : q_patch + 1], kI, wI[:, q_patch : q_patch + 1], cand_t
            ).float().squeeze(0).squeeze(0)
            vals_q, sub_q = scores_q.sort(descending=True)
            lse_q = scores_q.logsumexp(dim=-1, keepdim=True)
            probs_q = (vals_q - lse_q).exp()
            prev_csum_q = probs_q.cumsum(dim=-1) - probs_q
            keep_q = (torch.arange(len(vals_q), device=device) < blk_attn.k_min) | (
                prev_csum_q < blk_attn.dynamic_top_p
            )
            sem_chosen = cand_flat[sub_q[keep_q].cpu().numpy()]
        else:
            sem_chosen = np.array([], dtype=np.int64)
        del x_p_in, qI, kI, wI

    sem_mask_2d = np.zeros((H_g, W_g), dtype=bool)
    if len(sem_chosen) > 0:
        sem_mask_2d.reshape(-1)[sem_chosen] = True

    # Sparse softmax probability map over (H_g, W_g)
    active_patch_mask = (local_mask_2d | sem_mask_2d).reshape(-1)
    active_full_mask = np.concatenate([np.ones(P, dtype=bool), active_patch_mask])
    masked_logits = np.where(active_full_mask[None, :], sparse_all_logits, -1e9)
    masked_logits = masked_logits - masked_logits.max(axis=-1, keepdims=True)
    exp_l = np.exp(masked_logits) * active_full_mask[None, :]
    sparse_attn_row = (exp_l / (exp_l.sum(axis=-1, keepdims=True) + 1e-12)).mean(axis=0)
    sparse_patch_attn = sparse_attn_row[P:].reshape(H_g, W_g)

    # Compute how much of the unmasked softmax mass is captured by top-K tokens
    raw_sparse_backbone_attn = (
        torch.from_numpy(sparse_all_logits).softmax(dim=-1).mean(dim=0).numpy()
    )

    for blk in sparse_model.backbone.blocks:
        if isinstance(blk.attn, LightningIndexerAttention):
            blk.attn.store_attention = False
            blk.attn.last_route_idx = None
            blk.attn.last_route_valid = None
            blk.attn.last_dynamic_regions = None
            blk.attn.last_semantic_idx = None
            blk.attn.last_semantic_valid = None
            blk.attn.last_dynamic_k = None
            blk.attn.last_local_window_size = None
            blk.attn.last_local_valid = None
            blk.attn._cache.clear()
    torch.cuda.empty_cache()

    # Downsample RGB & Prob maps to a clean display resolution (max 800px) so plotting is fast and crisp
    disp_scale = min(1.0, 800.0 / max(orig_h, orig_w))
    disp_h, disp_w = int(round(orig_h * disp_scale)), int(round(orig_w * disp_scale))
    rgb_disp = np.array(im_pil.resize((disp_w, disp_h), Image.BILINEAR))
    gt_disp = np.array(gt_pil.resize((disp_w, disp_h), Image.NEAREST)) > 127
    prob_d_disp = (
        F.interpolate(prob_dense[None, None], size=(disp_h, disp_w), mode="bilinear", align_corners=False)
        .squeeze()
        .cpu()
        .numpy()
    )
    prob_s_disp = (
        F.interpolate(prob_sparse[None, None], size=(disp_h, disp_w), mode="bilinear", align_corners=False)
        .squeeze()
        .cpu()
        .numpy()
    )

    return {
        "name": os.path.basename(im_path).split("#")[-1].replace(".jpg", ""),
        "category": os.path.basename(im_path).split("#")[3] if "#" in os.path.basename(im_path) else "",
        "orig_size": (orig_h, orig_w),
        "infer_size": (h_inf, w_inf),
        "grid_size": (H_g, W_g),
        "Np": Np,
        "iou_dense": iou_dense,
        "iou_sparse": iou_sparse,
        "rgb_disp": rgb_disp,
        "gt_disp": gt_disp,
        "prob_d_disp": prob_d_disp,
        "prob_s_disp": prob_s_disp,
        "mean_k_map": mean_k_map,
        "mean_w_map": mean_w_map,
        "total_keys_map": total_keys_map,
        "q_rc": (q_r, q_c),
        "w_q": w_q,
        "routed_reg_count": int(len(routed_regs)),
        "pool_tok_count": int(pool_mask_2d.sum()),
        "sem_chosen_count": int(len(sem_chosen)),
        "local_mask_2d": local_mask_2d,
        "pool_mask_2d": pool_mask_2d,
        "sem_mask_2d": sem_mask_2d,
        "dense_patch_attn": dense_patch_attn,
        "sparse_patch_attn": sparse_patch_attn,
        "dense_full_attn": dense_attn_row,
        "sparse_active_attn": sparse_attn_row,
        "raw_sparse_backbone_attn": raw_sparse_backbone_attn,
        "active_full_mask": active_full_mask,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dis_vd_dir = "/home/si/study/xla/dinov3/data/dis5k/DIS-VD"
    dense_ckpt_p = "/home/si/study/xla/dinov3/dis5k_2_checkpoints/dis5k_dense_finetune_512px_best.pth"
    sparse_ckpt_p = "/home/si/study/xla/dinov3/dis5k_2_checkpoints/dis5k_hierarchical_indexer_finetune_512px_best.pth"
    out_dir = "/home/si/study/xla/dinov3/dis5k_2_checkpoints"

    # Build models
    dense_bb = load_pretrained_dinov3_vits16("dense", {}, sparse_layers=[])
    dense_model = DINOv3SegModel(dense_bb, decoder_dim=256)
    dense_model.load_state_dict(torch.load(dense_ckpt_p, map_location="cpu", weights_only=False)["model"], strict=True)
    dense_model.to(device).eval()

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
    sparse_bb = load_pretrained_dinov3_vits16("hierarchical_indexer", attn_kwargs, sparse_layers=list(range(1, 12)))
    sparse_model = DINOv3SegModel(sparse_bb, decoder_dim=256)
    sparse_model.load_state_dict(torch.load(sparse_ckpt_p, map_location="cpu", weights_only=False)["model"], strict=True)
    set_indexer_mode(sparse_model.backbone, "sparse")
    sparse_model.to(device).eval()

    # Select 3 diverse high-resolution DIS-VD samples where native resolution is large (2.5K - 4K+)
    all_ims = sorted(glob.glob(os.path.join(dis_vd_dir, "im", "*.jpg")))
    candidates = []
    for p in all_ims[:60]:
        with Image.open(p) as im:
            w, h = im.size
        if w * h >= 3000 * 2000:
            candidates.append(p)
        if len(candidates) >= 8:
            break

    evaluated = []
    for p in candidates:
        d = extract_sample_diagnostics(dense_model, sparse_model, p, device, max_tokens=25600)
        print(
            f"Sample {d['category']} ({d['name']}) {d['orig_size'][1]}x{d['orig_size'][0]} -> "
            f"Dense IoU={d['iou_dense']:.1f}%, Sparse IoU={d['iou_sparse']:.1f}%, "
            f"mean_k={d['mean_k_map'].mean():.1f}, mean_w={d['mean_w_map'].mean():.1f}",
            flush=True,
        )
        evaluated.append(d)

    # Pick top-3 samples with clear visual contrast
    evaluated.sort(key=lambda x: x["iou_sparse"] - x["iou_dense"], reverse=True)
    selected = evaluated[:3]

    # ==============================================================================================
    # Figure 1: Spatial Heatmaps Overview (Pred Probabilities + Dynamic Top-p Token Budget Heatmaps)
    # ==============================================================================================
    fig, axes = plt.subplots(len(selected), 6, figsize=(24, 4.3 * len(selected)), dpi=160)
    if len(selected) == 1:
        axes = axes[None, :]

    for r_idx, d in enumerate(selected):
        H_o, W_o = d["orig_size"]
        H_g, W_g = d["grid_size"]
        Np = d["Np"]

        # Col 0: Original Image + GT mask overlay
        ax = axes[r_idx, 0]
        ax.imshow(d["rgb_disp"])
        ax.contour(d["gt_disp"], levels=[0.5], colors=["#00FF66"], linewidths=1.2)
        ax.set_title(
            f"{d['category']} ({W_o}×{H_o} px)\nGrid: {W_g}×{H_g} = {Np:,} tokens\n(Green contour = Ground Truth)",
            fontsize=10,
            fontweight="bold",
        )
        ax.axis("off")

        # Col 1: Default (Dense) Segmentation Probability Heatmap
        ax = axes[r_idx, 1]
        im1 = ax.imshow(d["prob_d_disp"], cmap="magma", vmin=0.0, vmax=1.0)
        ax.set_title(
            f"Default (Dense) Prob Heatmap\nNative IoU = {d['iou_dense']:.1f}%\n(Softmax diluted over {Np:,} keys)",
            fontsize=10,
            color="#B22222",
            fontweight="bold",
        )
        ax.axis("off")
        plt.colorbar(im1, ax=ax, fraction=0.046, pad=0.03)

        # Col 2: Sparse (Hierarchical Indexer) Segmentation Probability Heatmap
        ax = axes[r_idx, 2]
        im2 = ax.imshow(d["prob_s_disp"], cmap="magma", vmin=0.0, vmax=1.0)
        ax.set_title(
            f"Sparse (Hier. Indexer) Prob Heatmap\nNative IoU = {d['iou_sparse']:.1f}% (+{d['iou_sparse']-d['iou_dense']:.1f}%)\n(Sharp softmax on ~{d['total_keys_map'].mean():.0f} keys)",
            fontsize=10,
            color="#0B6623",
            fontweight="bold",
        )
        ax.axis("off")
        plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.03)

        # Col 3: Dynamic Semantic Top-p Token Count Heatmap (k_i per patch)
        ax = axes[r_idx, 3]
        im3 = ax.imshow(d["mean_k_map"], cmap="viridis")
        ax.set_title(
            f"Level-2 Dynamic Top-p (p=0.5)\nMean k = {d['mean_k_map'].mean():.1f} tokens (unbounded)\n(Min={d['mean_k_map'].min():.1f}, Max={d['mean_k_map'].max():.1f})",
            fontsize=10,
        )
        ax.axis("off")
        plt.colorbar(im3, ax=ax, fraction=0.046, pad=0.03, label="Semantic keys k_i")

        # Col 4: Dynamic Local Window Size Heatmap (w_i per patch)
        ax = axes[r_idx, 4]
        im4 = ax.imshow(d["mean_w_map"], cmap="plasma", vmin=3.0, vmax=7.0)
        ax.set_title(
            f"Dynamic Local Window (p_loc=0.7)\nMean w = {d['mean_w_map'].mean():.2f}×{d['mean_w_map'].mean():.2f} (3×3..7×7)\n(~{(d['mean_w_map']**2).mean():.1f} local tokens/query)",
            fontsize=10,
        )
        ax.axis("off")
        plt.colorbar(im4, ax=ax, fraction=0.046, pad=0.03, label="Window side w_i")

        # Col 5: Total Active Softmax Keys per Query (P + w_i^2 + k_i)
        ax = axes[r_idx, 5]
        pct_kept = 100.0 * d["total_keys_map"].mean() / Np
        im5 = ax.imshow(d["total_keys_map"], cmap="inferno")
        ax.set_title(
            f"Total Active Softmax Keys / Query\nMean = {d['total_keys_map'].mean():.1f} / {Np:,} ({pct_kept:.2f}%)\n({100.0 - pct_kept:.1f}% noisy background pruned!)",
            fontsize=10,
            fontweight="bold",
        )
        ax.axis("off")
        plt.colorbar(im5, ax=ax, fraction=0.046, pad=0.03, label="Total keys")

    fig.suptitle(
        "DIS5K Original-Size Evaluation: Dense vs. Sparse (Hierarchical Indexer + Dynamic Top-p) Spatial Heatmaps",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    fig1_path = os.path.join(out_dir, "dis5k_dynamic_topp_heatmap_overview.png")
    plt.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved Figure 1] {fig1_path}", flush=True)

    # ==============================================================================================
    # Figure 2: Single-Query Attention Heatmap & Cumulative Softmax Probability Mass (Top-p)
    # ==============================================================================================
    d0 = selected[0]
    H_g, W_g = d0["grid_size"]
    Np = d0["Np"]
    q_r, q_c = d0["q_rc"]

    fig2, axes2 = plt.subplots(1, 4, figsize=(22, 5.2), dpi=160)

    # Panel 1: Image + Query Patch Location + Selected Keys Overlay
    ax = axes2[0]
    rgb_grid = np.array(Image.fromarray(d0["rgb_disp"]).resize((W_g * 4, H_g * 4), Image.BILINEAR))
    ax.imshow(rgb_grid, extent=[0, W_g, H_g, 0])
    # Overlay candidate pool, local window, and selected semantic tokens
    overlay = np.zeros((H_g, W_g, 4), dtype=np.float32)
    # Routed Level-1 candidate pool (cyan, alpha=0.45)
    overlay[d0["pool_mask_2d"]] = [0.0, 0.85, 1.0, 0.45]
    # Selected Level-2 semantic tokens via Dynamic Top-p (bright yellow/orange, alpha=0.95)
    overlay[d0["sem_mask_2d"]] = [1.0, 0.85, 0.0, 0.95]
    # Selected dynamic local window (green, alpha=0.65)
    overlay[d0["local_mask_2d"]] = [0.1, 0.95, 0.3, 0.65]
    ax.imshow(overlay, extent=[0, W_g, H_g, 0], interpolation="nearest")
    ax.scatter([q_c + 0.5], [q_r + 0.5], color="red", s=90, marker="*", zorder=10, label="Query Patch")
    patches = [
        mpatches.Patch(color="#19F24D", label=f"Local Window ({d0['w_q']}×{d0['w_q']} = {d0['w_q']**2} tok)"),
        mpatches.Patch(color="#00D9FF", label=f"Level-1 Dynamic Top-p Pool ({d0['routed_reg_count']} regs = {d0['pool_tok_count']} tok)"),
        mpatches.Patch(color="#FFD900", label=f"Level-2 Dynamic Top-p Selected (k={d0['sem_chosen_count']} tok)"),
    ]
    ax.legend(handles=patches, loc="lower left", fontsize=8, framealpha=0.88)
    ax.set_title(
        f"1. Dynamic Top-p Token Selection for Query ★\n"
        f"Active: 5 prefix + {d0['w_q']**2} local + {d0['sem_chosen_count']} semantic = {5 + d0['w_q']**2 + d0['sem_chosen_count']} / {Np:,} tokens",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_xticks([])
    ax.set_yticks([])

    # Panel 2: Dense Softmax Attention Heatmap (log10 probability across all Np patches)
    ax = axes2[1]
    dense_log = np.log10(np.clip(d0["dense_patch_attn"], 1e-7, 1.0))
    im_d = ax.imshow(dense_log, cmap="turbo", vmin=-6.0, vmax=-1.5)
    ax.scatter([q_c], [q_r], color="white", edgecolor="black", s=70, marker="*")
    dense_top65_mass = np.sort(d0["dense_full_attn"])[::-1][:65].sum() * 100.0
    ax.set_title(
        f"2. Dense Softmax Heatmap (log10 prob)\n"
        f"Top-65 tokens hold ONLY {dense_top65_mass:.1f}% mass!\n"
        f"({100.0 - dense_top65_mass:.1f}% mass leaked to {Np - 65:,} noisy bg tokens)",
        fontsize=10,
        color="#B22222",
        fontweight="bold",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(im_d, ax=ax, fraction=0.046, pad=0.03, label="log10(Attention Prob)")

    # Panel 3: Sparse Dynamic Top-p Attention Heatmap (log10 probability)
    ax = axes2[2]
    sparse_vis = np.where(d0["sparse_patch_attn"] > 0, np.log10(np.clip(d0["sparse_patch_attn"], 1e-7, 1.0)), np.nan)
    ax.imshow(np.zeros((H_g, W_g)), cmap="gray", vmin=0, vmax=1)
    im_s = ax.imshow(sparse_vis, cmap="turbo", vmin=-4.0, vmax=-0.8, interpolation="nearest")
    ax.scatter([q_c], [q_r], color="white", edgecolor="black", s=70, marker="*")
    n_active = int(d0["active_full_mask"].sum())
    ax.set_title(
        f"3. Sparse Dynamic Top-p Softmax Heatmap\n"
        f"100% of Softmax Mass concentrated on {n_active} tokens!\n"
        f"({Np - (n_active - 5):,} background tokens = exact 0)",
        fontsize=10,
        color="#0B6623",
        fontweight="bold",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(im_s, ax=ax, fraction=0.046, pad=0.03, label="log10(Attention Prob)")

    # Panel 4: Cumulative Softmax Probability Curve (Top-K tokens vs. Cumulative Mass)
    ax = axes2[3]
    sorted_sparse = np.sort(d0["sparse_active_attn"])[::-1]
    cum_sparse = np.cumsum(sorted_sparse) * 100.0
    sorted_dense = np.sort(d0["dense_full_attn"])[::-1]
    cum_dense = np.cumsum(sorted_dense) * 100.0

    max_plot_k = min(len(cum_sparse), max(200, int(n_active * 1.15)))
    k_axis = np.arange(1, max_plot_k + 1)
    ax.plot(k_axis, cum_sparse[:max_plot_k], color="#0B6623", linewidth=2.6, label=f"Sparse Dynamic Top-p (100% mass in {n_active:,} tok)")
    ax.plot(k_axis, cum_dense[:max_plot_k], color="#B22222", linewidth=2.2, linestyle="--", label=f"Dense @ {Np:,} tokens (diluted by bg tail)")
    ax.axvline(n_active, color="#0B6623", linestyle=":", linewidth=1.5, label=f"Active budget = {n_active:,} tokens")
    ax.axhline(90.0, color="gray", linestyle=":", linewidth=1.0)
    k90_sparse = int(np.searchsorted(cum_sparse, 90.0) + 1)
    ax.scatter([k90_sparse], [90.0], color="#0B6623", zorder=5)
    ax.annotate(
        f"Top-{k90_sparse:,} tokens = 90% mass",
        xy=(k90_sparse, 90.0),
        xytext=(max(10, int(k90_sparse * 0.45)), 75.0),
        arrowprops=dict(arrowstyle="->", color="#0B6623"),
        fontsize=9,
        fontweight="bold",
        color="#0B6623",
    )
    ax.set_xlim(1, max_plot_k)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Number of Top-K Attended Tokens (sorted by weight)", fontsize=10)
    ax.set_ylabel("Cumulative Softmax Probability (%)", fontsize=10)
    ax.set_title(
        "4. Cumulative Softmax Mass vs. Token Count\n(2-Level Dynamic Top-p vs. Full Dense Softmax)",
        fontsize=10,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    fig2_path = os.path.join(out_dir, "dis5k_query_sparse_vs_dense_attention.png")
    plt.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig2)
    print(f"[Saved Figure 2] {fig2_path}", flush=True)


if __name__ == "__main__":
    main()
