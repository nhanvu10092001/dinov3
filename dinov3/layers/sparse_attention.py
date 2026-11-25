# Sparse attention variants for DINOv3 vision transformers.
#
# All classes are drop-in replacements for `dinov3.layers.attention.SelfAttention`:
#   * same constructor signature (+ keyword-only extras),
#   * same parameter names (`qkv`, `proj`) -> dense DINOv3 checkpoints load directly
#     (LightningIndexerAttention only adds `indexer.*` parameters),
#   * same RoPE handling (`SelfAttention.apply_rope`),
#   * support for an arbitrary number of prefix tokens (CLS + storage/register tokens).
#
# Token layout inside a block: [prefix tokens (P = 1 + n_storage_tokens) | patch tokens (H_g * W_g)].
# Prefix tokens are "global routers": prefix queries attend to every token and every patch query
# attends to every prefix key (generalisation of the bidirectional [CLS] conduit of DINOv1-S^3).
#
# Classes
#   SpatialSemanticAttention      S^3 ported from DINOv1 (local window + dense-score top-K, mask based)
#   MultiScale2DWindowAttention   per-head multi-scale sliding windows ported from DINOv1
#   RegionRoutingAttention        Method A: region-level routing (BiFormer-style), no N x N scores
#   LightningIndexerAttention     Method B: low-dim learned indexer (DeepSeek DSA-style) + sparse attention

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dinov3.utils import cat_keep_shapes, uncat_with_shapes

from .attention import SelfAttention, rope_apply
from .rope_position_encoding import RopePositionEmbedding

GridSize = Tuple[int, int]


# --------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------
class AddAuxiliaryLoss(torch.autograd.Function):
    """Identity on `x`; in backward, injects d(loss)/d(loss) = 1 so that `loss` is optimised
    without having to return it to the training loop (works with compile / FSDP / checkpointing)."""

    @staticmethod
    def forward(ctx, x: Tensor, loss: Tensor) -> Tensor:
        ctx.loss_dtype = loss.dtype
        ctx.loss_shape = loss.shape
        ctx.loss_requires_grad = loss.requires_grad
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        grad_loss = None
        if ctx.loss_requires_grad:
            grad_loss = torch.ones(ctx.loss_shape, dtype=ctx.loss_dtype, device=grad_output.device)
        return grad_output, grad_loss


def _masked_softmax(logits: Tensor, out_dtype: torch.dtype) -> Tensor:
    # fp32 softmax for stability; every row always has at least one finite entry (self/prefix)
    return logits.float().softmax(dim=-1).to(out_dtype)


def _rowdot(q: Tensor, keys: Tensor) -> Tensor:
    """Per-query dot products with a per-query key set.
    q: (..., d), keys: (..., S, d) -> (..., S). Uses matmul (..., S, d) @ (..., d, 1) to avoid
    materialising a huge (..., S, d) elementwise product buffer at high resolution."""
    return torch.matmul(keys, q.unsqueeze(-1)).squeeze(-1)


def _rowmix(attn: Tensor, values: Tensor) -> Tensor:
    """attn: (..., S), values: (..., S, d) -> (..., d). Uses matmul (..., 1, S) @ (..., S, d) to avoid
    materialising a huge (..., S, d) elementwise product buffer at high resolution."""
    return torch.matmul(attn.unsqueeze(-2), values).squeeze(-2)


# --------------------------------------------------------------------------------------------------
# Base class
# --------------------------------------------------------------------------------------------------
class _SparseSelfAttentionBase(SelfAttention):
    """Shared plumbing: qkv projection, RoPE, prefix/patch layout, prefix (global) rows,
    local-window gathering. Subclasses implement `_patch_attention`."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        device=None,
        *,
        num_prefix_tokens: int = 1,
        store_attention: bool = False,
    ) -> None:
        super().__init__(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            mask_k_bias=mask_k_bias,
            device=device,
        )
        self.dim = dim
        self.head_dim = dim // num_heads
        self.num_prefix_tokens = num_prefix_tokens
        # If True, prefix-query attention maps (B, heads, P, N) are kept in `last_prefix_attn`
        # (e.g. for DINO [CLS] attention visualisation / VOC segmentation eval).
        self.store_attention = store_attention
        self.last_prefix_attn: Optional[Tensor] = None
        self._cache: Dict[tuple, object] = {}

    # ---------------------------------------------------------------- public API (matches SelfAttention)
    def forward(self, x: Tensor, attn_bias=None, rope=None, grid_size: Optional[GridSize] = None) -> Tensor:
        qkv = self.qkv(x)
        attn_v = self.compute_attention(qkv=qkv, attn_bias=attn_bias, rope=rope, grid_size=grid_size, x=x)
        x = self.proj(attn_v)
        x = self.proj_drop(x)
        return x

    def forward_list(self, x_list, attn_bias=None, rope_list=None, grid_size_list=None) -> List[Tensor]:
        if rope_list is None:
            rope_list = [None] * len(x_list)
        if grid_size_list is None:
            grid_size_list = [None] * len(x_list)
        assert len(x_list) == len(rope_list) == len(grid_size_list)
        x_flat, shapes, num_tokens = cat_keep_shapes(x_list)
        qkv_flat = self.qkv(x_flat)
        qkv_list = uncat_with_shapes(qkv_flat, shapes, num_tokens)
        att_out = [
            self.compute_attention(qkv, attn_bias=attn_bias, rope=rope, grid_size=gs, x=x)
            for qkv, x, rope, gs in zip(qkv_list, x_list, rope_list, grid_size_list)
        ]
        x_flat, shapes, num_tokens = cat_keep_shapes(att_out)
        x_flat = self.proj(x_flat)
        return uncat_with_shapes(x_flat, shapes, num_tokens)

    def compute_attention(self, qkv: Tensor, attn_bias=None, rope=None, grid_size=None, x=None) -> Tensor:
        assert attn_bias is None
        B, N, _ = qkv.shape
        C = self.qkv.in_features
        qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]  # (B, h, N, d)
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)
        P, grid = self._resolve_layout(N, rope, grid_size)
        out = self._attention(q, k, v, P, grid, x)  # (B, h, N, d)
        return out.transpose(1, 2).reshape(B, N, C)

    # ---------------------------------------------------------------- layout
    def _resolve_layout(self, N: int, rope, grid_size: Optional[GridSize]) -> Tuple[int, GridSize]:
        if grid_size is not None:
            H_g, W_g = int(grid_size[0]), int(grid_size[1])
            P = N - H_g * W_g
        else:
            if rope is not None:
                n_patches = rope[0].shape[-2]
                P = N - n_patches
            else:
                P = self.num_prefix_tokens
                n_patches = N - P
            side = math.isqrt(n_patches)
            assert side * side == n_patches, (
                f"Cannot infer a square grid from {n_patches} patches; pass grid_size=(H, W) explicitly"
            )
            H_g = W_g = side
        assert P >= 0, f"Invalid layout: N={N}, grid={H_g}x{W_g}"
        return P, (H_g, W_g)

    # ---------------------------------------------------------------- default attention = prefix rows + patch rows
    def _attention(self, q: Tensor, k: Tensor, v: Tensor, P: int, grid: GridSize, x: Optional[Tensor]) -> Tensor:
        out_patch = self._patch_attention(q, k, v, P, grid, x)  # (B, h, Np, d)
        if P == 0:
            return out_patch
        out_prefix = self._prefix_attention(q, k, v, P)
        return torch.cat([out_prefix, out_patch.to(out_prefix.dtype)], dim=2)

    def _prefix_attention(self, q: Tensor, k: Tensor, v: Tensor, P: int) -> Tensor:
        q_pre = q[:, :, :P]
        if self.store_attention:
            attn = _masked_softmax((q_pre @ k.transpose(-1, -2)) * self.scale, v.dtype)
            self.last_prefix_attn = attn.detach()
            return attn @ v
        return F.scaled_dot_product_attention(q_pre, k, v)

    def _patch_attention(self, q, k, v, P, grid, x) -> Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    # ---------------------------------------------------------------- local window helpers
    def _window_valid(self, grid: GridSize, w: int, device) -> Tensor:
        """(Np, w*w) bool: True if the window position is inside the image."""
        key = ("win_valid", grid, w, device)
        if key not in self._cache:
            H_g, W_g = grid
            idx = torch.arange(1, H_g * W_g + 1, device=device, dtype=torch.float32).view(1, 1, H_g, W_g)
            unf = F.unfold(idx, kernel_size=w, padding=w // 2)  # (1, w*w, Np)
            self._cache[key] = unf[0].transpose(0, 1) > 0
        return self._cache[key]

    @staticmethod
    def _unfold_window(t: Tensor, grid: GridSize, w: int) -> Tensor:
        """t: (B, h, Np, d) -> (B, h, Np, w*w, d) local w x w neighbourhood (zero padded)."""
        B, h, Np, d = t.shape
        H_g, W_g = grid
        t2 = t.transpose(-1, -2).reshape(B * h, d, H_g, W_g)
        if t2.dtype in (torch.float16, torch.bfloat16) and t2.device.type == "cpu":
            unf = F.unfold(t2.float(), kernel_size=w, padding=w // 2).to(t2.dtype)
        else:
            unf = F.unfold(t2, kernel_size=w, padding=w // 2)  # (B*h, d*w*w, Np)
        return unf.view(B, h, d, w * w, Np).permute(0, 1, 4, 3, 2)

    def _local_logits(self, q_p: Tensor, k_p: Tensor, grid: GridSize, w: int) -> Tensor:
        """Returns local window logits (B, h, Np, w*w) masked for boundary positions.
        When B*h*Np*(w*w)*d is large, processes heads one by one to bound peak unfold memory."""
        B, h, Np, d = q_p.shape
        valid = self._window_valid(grid, w, q_p.device)
        if B * h * Np * w * w * d > 16_000_000 and h > 1:
            logits = q_p.new_empty((B, h, Np, w * w))
            for hi in range(h):
                k_w = self._unfold_window(k_p[:, hi : hi + 1], grid, w)
                lg = _rowdot(q_p[:, hi : hi + 1], k_w) * self.scale
                del k_w
                logits[:, hi : hi + 1] = lg.masked_fill(~valid, float("-inf"))
            return logits
        k_win = self._unfold_window(k_p, grid, w)
        logits = _rowdot(q_p, k_win) * self.scale
        del k_win
        return logits.masked_fill(~valid, float("-inf"))

    def _local_mix(self, a_loc: Tensor, v_p: Tensor, grid: GridSize, w: int) -> Tensor:
        """Mixes local window attention weights `a_loc` (B, h, Np, w*w) with unfolded values `v_p`."""
        B, h, Np, d = v_p.shape
        if B * h * Np * w * w * d > 16_000_000 and h > 1:
            out = v_p.new_empty((B, h, Np, d))
            for hi in range(h):
                v_w = self._unfold_window(v_p[:, hi : hi + 1], grid, w)
                out[:, hi : hi + 1] = _rowmix(a_loc[:, hi : hi + 1], v_w)
                del v_w
            return out
        v_win = self._unfold_window(v_p, grid, w)
        out = _rowmix(a_loc, v_win)
        del v_win
        return out

    def _chebyshev_local_mask(self, grid: GridSize, radius: int, device) -> Tensor:
        """(Np, Np) bool: True where |dr| <= radius and |dc| <= radius."""
        key = ("cheb", grid, radius, device)
        if key not in self._cache:
            H_g, W_g = grid
            r = torch.arange(H_g, device=device).repeat_interleave(W_g)
            c = torch.arange(W_g, device=device).repeat(H_g)
            m = ((r[:, None] - r[None, :]).abs() <= radius) & ((c[:, None] - c[None, :]).abs() <= radius)
            self._cache[key] = m
        return self._cache[key]

    def extra_repr(self) -> str:
        return f"dim={self.dim}, num_heads={self.num_heads}, num_prefix_tokens={self.num_prefix_tokens}"


# --------------------------------------------------------------------------------------------------
# S^3: Spatial-Semantic Sparse Softmax Attention (port of DINOv1 models/sparse_attention.py)
# --------------------------------------------------------------------------------------------------
class SpatialSemanticAttention(_SparseSelfAttentionBase):
    """
    Port of DINOv1 `SpatialSemanticAttention`:
        Y_i = softmax(Q_i K_{S_i}^T / sqrt(d)) V_{S_i},
        S_i = Local window(i)  U  Top-K_semantic(i)  U  prefix tokens.

    Differences vs. the DINOv1 version (forward values / gradients are identical):
      * the similarity matrix used *only* for Top-K selection is computed under `no_grad`
        (top-k indices carry no gradient), and the masked softmax runs through SDPA;
      * CLS routing is generalised to all prefix tokens (CLS + storage tokens);
      * RoPE comes from DINOv3 (`rope` argument) instead of a module attribute.
    This class still needs the N x N score matrix for selection; see RegionRouting /
    LightningIndexer attention for variants that avoid it.
    """

    MODES = ("dense", "local_only", "semantic_only", "sparse")

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        device=None,
        *,
        num_prefix_tokens: int = 1,
        store_attention: bool = False,
        sparse_mode: str = "sparse",
        k_local_window: int = 3,
        k_semantic: int = 16,
        cls_full_attn: bool = True,
    ) -> None:
        super().__init__(
            dim, num_heads, qkv_bias, proj_bias, attn_drop, proj_drop, mask_k_bias, device,
            num_prefix_tokens=num_prefix_tokens, store_attention=store_attention,
        )
        assert sparse_mode in self.MODES, f"sparse_mode must be one of {self.MODES}"
        self.sparse_mode = sparse_mode
        self.k_local_window = k_local_window
        self.k_semantic = k_semantic
        self.cls_full_attn = cls_full_attn
        self.last_attn: Optional[Tensor] = None

    def _prefix_mask(self, N: int, P: int, device) -> Tensor:
        key = ("prefix_mask", N, P, self.cls_full_attn, device)
        if key not in self._cache:
            m = torch.zeros(N, N, dtype=torch.bool, device=device)
            if P > 0:
                if self.cls_full_attn:
                    m[:P, :] = True
                else:
                    m[:P, :P] = True
                m[:, :P] = True
            self._cache[key] = m
        return self._cache[key]

    def get_local_mask(self, grid: GridSize, P: int, device) -> Tensor:
        """(N, N) bool: local Chebyshev window between patches + prefix routing."""
        key = ("s3_local", grid, P, self.k_local_window, self.cls_full_attn, device)
        if key not in self._cache:
            H_g, W_g = grid
            N = P + H_g * W_g
            m = self._prefix_mask(N, P, device).clone()
            m[P:, P:] = self._chebyshev_local_mask(grid, self.k_local_window // 2, device)
            self._cache[key] = m
        return self._cache[key]

    @torch.no_grad()
    def build_attention_mask(self, q: Tensor, k: Tensor, P: int, grid: GridSize) -> Optional[Tensor]:
        B, h, N, _ = q.shape
        device = q.device
        if self.sparse_mode == "dense":
            return None
        local = self.get_local_mask(grid, P, device)
        if self.sparse_mode == "local_only":
            return local[None, None]
        if self.sparse_mode == "semantic_only":
            # DINOv1 semantics: prefix routing only when cls_full_attn, otherwise pure top-K
            if self.cls_full_attn:
                base = self._prefix_mask(N, P, device)
            else:
                base = torch.zeros(N, N, dtype=torch.bool, device=device)
        else:
            base = local
        sim = (q @ k.transpose(-1, -2)) * self.scale
        sim = sim.masked_fill(base[None, None], float("-inf"))
        kk = min(self.k_semantic, N)
        topk_idx = sim.topk(kk, dim=-1).indices
        semantic = torch.zeros(B, h, N, N, dtype=torch.bool, device=device)
        semantic.scatter_(-1, topk_idx, True)
        return semantic | base[None, None]

    def _attention(self, q, k, v, P, grid, x):
        mask = self.build_attention_mask(q, k, P, grid)
        if self.store_attention:
            logits = (q @ k.transpose(-1, -2)) * self.scale
            if mask is not None:
                logits = logits.masked_fill(~mask, float("-inf"))
            attn = _masked_softmax(logits, v.dtype)
            self.last_attn = attn.detach()
            self.last_prefix_attn = attn[:, :, :P].detach()
            return attn @ v
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    def extra_repr(self) -> str:
        return (
            super().extra_repr()
            + f", sparse_mode={self.sparse_mode}, k_local_window={self.k_local_window}, k_semantic={self.k_semantic}"
        )


# --------------------------------------------------------------------------------------------------
# Multi-scale 2D sliding-window attention (port of DINOv1 MultiScale2DWindowAttention)
# --------------------------------------------------------------------------------------------------
class MultiScale2DWindowAttention(_SparseSelfAttentionBase):
    """
    Heads are split into groups with different 2D window sizes (e.g. 3x3, 5x5, 7x7, dense).
    Prefix queries attend to all tokens; each windowed patch query attends to
    [prefix keys || w x w neighbours] (if `cls_bidirectional`), dense heads attend to all keys.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 6,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        device=None,
        *,
        num_prefix_tokens: int = 1,
        store_attention: bool = False,
        head_window_sizes: Optional[Sequence[int]] = None,
        cls_bidirectional: bool = True,
    ) -> None:
        super().__init__(
            dim, num_heads, qkv_bias, proj_bias, attn_drop, proj_drop, mask_k_bias, device,
            num_prefix_tokens=num_prefix_tokens, store_attention=store_attention,
        )
        if head_window_sizes is None:
            base_pattern = (3, 5, 7, -1, -1, -1)
            if num_heads == 3:
                base_pattern = (3, 5, -1)
            head_window_sizes = tuple(base_pattern[i % len(base_pattern)] for i in range(num_heads))
        head_window_sizes = tuple(int(w) for w in head_window_sizes)
        assert len(head_window_sizes) == num_heads
        self.head_window_sizes = head_window_sizes
        self.cls_bidirectional = cls_bidirectional
        groups: Dict[int, List[int]] = {}
        for h_idx, w in enumerate(head_window_sizes):
            groups.setdefault(w, []).append(h_idx)
        self.head_groups = [(w, idx) for w, idx in groups.items()]

    def _patch_attention(self, q, k, v, P, grid, x):
        H_g, W_g = grid
        q_p, k_p, v_p = q[:, :, P:], k[:, :, P:], v[:, :, P:]
        out = torch.empty_like(q_p)
        for w, heads in self.head_groups:
            if heads == list(range(heads[0], heads[-1] + 1)):
                hs = slice(heads[0], heads[-1] + 1)
            else:
                hs = torch.tensor(heads, device=q.device)
            q_g = q_p[:, hs]
            if w <= 0 or (w >= H_g and w >= W_g):
                out[:, hs] = F.scaled_dot_product_attention(q_g, k[:, hs], v[:, hs]).to(out.dtype)
                continue
            logits_loc = self._local_logits(q_g, k_p[:, hs], grid, w)
            if P > 0 and self.cls_bidirectional:
                logits_pre = (q_g @ k[:, hs, :P].transpose(-1, -2)) * self.scale  # (B,hg,Np,P)
                attn = _masked_softmax(torch.cat([logits_pre, logits_loc], dim=-1), v.dtype)
                a_pre, a_loc = attn[..., :P], attn[..., P:]
                y = a_pre @ v[:, hs, :P] + self._local_mix(a_loc, v_p[:, hs], grid, w)
            else:
                a_loc = _masked_softmax(logits_loc, v.dtype)
                y = self._local_mix(a_loc, v_p[:, hs], grid, w)
            out[:, hs] = y.to(out.dtype)
        return out

    def extra_repr(self) -> str:
        return super().extra_repr() + f", head_window_sizes={self.head_window_sizes}"


# --------------------------------------------------------------------------------------------------
# Method A: Region routing (Bi-level routing attention)
# --------------------------------------------------------------------------------------------------
class RegionRoutingAttention(_SparseSelfAttentionBase):
    """
    Method A - region-level routing, no N x N score matrix.

      1. Patches are grouped into r x r regions (R = ceil(H/r) * ceil(W/r) regions, Pr = r^2 tokens each).
      2. Region descriptors q_bar, k_bar = mean of q, k over valid tokens of each region.
      3. Region adjacency A = q_bar k_bar^T  (R x R, per head, no grad) -> top-k regions per region.
         If a local window is used, regions overlapping the local windows of the query region
         (Chebyshev region distance <= ceil(radius / r)) are excluded so no key is counted twice.
      4. Every query of region rho attends (one exact softmax) to
            prefix tokens  U  its w x w local window  U  all tokens of the k routed regions.
         All queries of a region share the routed keys -> dense batched GEMMs (Pr x k*Pr).

    Cost: O(R^2 d) routing + O(N (P + w^2 + k r^2) d) attention.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        device=None,
        *,
        num_prefix_tokens: int = 1,
        store_attention: bool = False,
        region_size: int = 2,
        topk_regions: int = 4,
        local_window: int = 3,
        exclude_local_regions: bool = True,
    ) -> None:
        super().__init__(
            dim, num_heads, qkv_bias, proj_bias, attn_drop, proj_drop, mask_k_bias, device,
            num_prefix_tokens=num_prefix_tokens, store_attention=store_attention,
        )
        assert region_size >= 1 and topk_regions >= 1
        assert local_window == 0 or local_window % 2 == 1, "local_window must be 0 (off) or odd"
        self.region_size = region_size
        self.topk_regions = topk_regions
        self.local_window = local_window
        self.exclude_local_regions = exclude_local_regions
        self.last_route_idx: Optional[Tensor] = None

    def _region_meta(self, grid: GridSize, device):
        key = ("region", grid, self.region_size, self.local_window, self.exclude_local_regions, device)
        if key not in self._cache:
            H_g, W_g = grid
            r = self.region_size
            Rh, Rw = math.ceil(H_g / r), math.ceil(W_g / r)
            Hp, Wp = Rh * r, Rw * r
            valid = torch.zeros(Hp, Wp, dtype=torch.bool, device=device)
            valid[:H_g, :W_g] = True
            tok_valid = valid.view(Rh, r, Rw, r).permute(0, 2, 1, 3).reshape(Rh * Rw, r * r)  # (R, Pr)
            rr = torch.arange(Rh, device=device).repeat_interleave(Rw)
            rc = torch.arange(Rw, device=device).repeat(Rh)
            dist = torch.maximum((rr[:, None] - rr[None, :]).abs(), (rc[:, None] - rc[None, :]).abs())
            if self.local_window > 0 and self.exclude_local_regions:
                excl_radius = math.ceil((self.local_window // 2) / r)
                excluded = dist <= excl_radius
            else:
                excluded = torch.zeros_like(dist, dtype=torch.bool)
            self._cache[key] = (Rh, Rw, Hp, Wp, tok_valid, excluded)
        return self._cache[key]

    def _patch_attention(self, q, k, v, P, grid, x):
        B, h, N, d = q.shape
        H_g, W_g = grid
        Np = H_g * W_g
        r = self.region_size
        Pr = r * r
        Rh, Rw, Hp, Wp, tok_valid, excluded = self._region_meta(grid, q.device)
        R = Rh * Rw

        q_p, k_p, v_p = q[:, :, P:], k[:, :, P:], v[:, :, P:]

        def to_reg(t: Tensor) -> Tensor:  # (B,h,Np,X) -> (B,h,R,Pr,X)
            X = t.shape[-1]
            t = t.reshape(B, h, H_g, W_g, X)
            if Hp != H_g or Wp != W_g:
                t = F.pad(t, (0, 0, 0, Wp - W_g, 0, Hp - H_g))
            return t.reshape(B, h, Rh, r, Rw, r, X).permute(0, 1, 2, 4, 3, 5, 6).reshape(B, h, R, Pr, X)

        def from_reg(t: Tensor) -> Tensor:  # (B,h,R,Pr,X) -> (B,h,Np,X)
            X = t.shape[-1]
            t = t.reshape(B, h, Rh, Rw, r, r, X).permute(0, 1, 2, 4, 3, 5, 6).reshape(B, h, Hp, Wp, X)
            return t[:, :, :H_g, :W_g].reshape(B, h, Np, X)

        qr, kr, vr = to_reg(q_p), to_reg(k_p), to_reg(v_p)  # (B,h,R,Pr,d)

        # ---- 1-3. region routing (no gradient through indices)
        k_eff = min(self.topk_regions, R)
        with torch.no_grad():
            wv = tok_valid.to(torch.float32)[:, :, None]  # (R,Pr,1)
            cnt = wv.sum(1).clamp_min(1.0)  # (R,1)
            q_bar = (qr.float() * wv).sum(3) / cnt  # (B,h,R,d)
            k_bar = (kr.float() * wv).sum(3) / cnt
            adj = q_bar @ k_bar.transpose(-1, -2)  # (B,h,R,R)
            adj = adj.masked_fill(excluded, float("-inf"))
            vals, idx = adj.topk(k_eff, dim=-1)  # (B,h,R,k)
            sel_valid = torch.isfinite(vals)
            key_valid = (sel_valid[..., None] & tok_valid[idx]).reshape(B, h, R, 1, k_eff * Pr)
        self.last_route_idx = idx.detach() if self.store_attention else None

        # ---- gather routed key/value tokens: (B,h,R,k*Pr,d)
        flat_idx = idx.reshape(B, h, R * k_eff, 1).expand(-1, -1, -1, Pr * d)
        k_sel = torch.gather(kr.reshape(B, h, R, Pr * d), 2, flat_idx).reshape(B, h, R, k_eff * Pr, d)
        v_sel = torch.gather(vr.reshape(B, h, R, Pr * d), 2, flat_idx).reshape(B, h, R, k_eff * Pr, d)

        logits_route = (qr @ k_sel.transpose(-1, -2)) * self.scale  # (B,h,R,Pr,k*Pr)
        logits_route = logits_route.masked_fill(~key_valid, float("-inf"))
        logits_route = from_reg(logits_route)  # (B,h,Np,k*Pr)

        parts = []
        if P > 0:
            parts.append((q_p @ k[:, :, :P].transpose(-1, -2)) * self.scale)  # (B,h,Np,P)
        if self.local_window > 0:
            logits_loc = self._local_logits(q_p, k_p, grid, self.local_window)
            parts.append(logits_loc)
        parts.append(logits_route)
        sizes = [t.shape[-1] for t in parts]
        attn = _masked_softmax(torch.cat(parts, dim=-1), v.dtype)
        chunks = list(torch.split(attn, sizes, dim=-1))

        a_route = chunks.pop()
        out = from_reg(to_reg(a_route) @ v_sel)  # (B,h,Np,d)
        if self.local_window > 0:
            a_loc = chunks.pop()
            out = out + self._local_mix(a_loc, v_p, grid, self.local_window)
        if P > 0:
            out = out + chunks.pop() @ v[:, :, :P]
        return out

    def extra_repr(self) -> str:
        return (
            super().extra_repr()
            + f", region_size={self.region_size}, topk_regions={self.topk_regions}, local_window={self.local_window}"
        )


# --------------------------------------------------------------------------------------------------
# Method B: Lightning indexer
# --------------------------------------------------------------------------------------------------
class LightningIndexer(nn.Module):
    """
    Cheap token-level scorer (DeepSeek-V3.2 DSA style):
        I[i, j] = sum_h w[i, h] * ReLU(q^I[i, h] . k^I[j])
    q^I: (H_I x d_I) per query, k^I: d_I per key (shared across indexer heads), w: H_I per query.
    Optionally applies DINOv3-style 2D RoPE (full or partial `rope_dim`) to q^I and k^I.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int = 2,
        head_dim: int = 16,
        device=None,
        *,
        use_rope: bool = False,
        rope_dim: Optional[int] = None,
        rope_base: float = 100.0,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.use_rope = use_rope
        self.wq = nn.Linear(dim, n_heads * head_dim, bias=False, device=device)
        self.wk = nn.Linear(dim, head_dim, bias=False, device=device)
        self.ww = nn.Linear(dim, n_heads, bias=False, device=device)
        if use_rope:
            rdim = head_dim if rope_dim is None else rope_dim
            assert 0 < rdim <= head_dim and rdim % 4 == 0, f"Invalid indexer rope_dim={rdim} for head_dim={head_dim}"
            self.rope_dim = rdim
            self.rope_embed = RopePositionEmbedding(
                embed_dim=rdim,
                num_heads=1,
                base=rope_base,
                normalize_coords="separate",
                dtype=torch.float32,
                device=device,
            )
        else:
            self.rope_dim = 0
            self.rope_embed = None

    def _apply_rope(self, q: Tensor, k: Tensor, grid: Optional[GridSize]) -> Tuple[Tensor, Tensor]:
        if not self.use_rope:
            return q, k
        Np = q.shape[1]
        if grid is None:
            side = math.isqrt(Np)
            assert side * side == Np, f"Cannot infer square grid from {Np} patches for indexer RoPE"
            grid = (side, side)
        sin, cos = self.rope_embed(H=grid[0], W=grid[1])  # (Np, rope_dim)
        rdim = self.rope_dim
        q_dtype, k_dtype = q.dtype, k.dtype
        sin_q, cos_q = sin[None, :, None, :], cos[None, :, None, :]
        sin_k, cos_k = sin[None, :, :], cos[None, :, :]
        if rdim == self.head_dim:
            q = rope_apply(q.to(sin.dtype), sin_q, cos_q).to(q_dtype)
            k = rope_apply(k.to(sin.dtype), sin_k, cos_k).to(k_dtype)
        else:
            q_pe = rope_apply(q[..., :rdim].to(sin.dtype), sin_q, cos_q).to(q_dtype)
            k_pe = rope_apply(k[..., :rdim].to(sin.dtype), sin_k, cos_k).to(k_dtype)
            q = torch.cat([q_pe, q[..., rdim:]], dim=-1)
            k = torch.cat([k_pe, k[..., rdim:]], dim=-1)
        return q, k

    def project(self, x: Tensor, grid: Optional[GridSize] = None) -> Tuple[Tensor, Tensor, Tensor]:
        B, N, _ = x.shape
        q = self.wq(x).view(B, N, self.n_heads, self.head_dim)  # (B,N,H_I,d_I)
        k = self.wk(x)  # (B,N,d_I)
        q, k = self._apply_rope(q, k, grid)
        w = self.ww(x) * (self.n_heads**-0.5)  # (B,N,H_I)
        return q, k, w

    @staticmethod
    def scores(q: Tensor, k: Tensor, w: Tensor) -> Tensor:
        """All pairs: q (B,Nq,H,d), k (B,Nk,d), w (B,Nq,H) -> (B,Nq,Nk)."""
        s = torch.einsum("bihd,bjd->bihj", q, k).relu()  # (B,Nq,H_I,Nk)
        return (s * w.unsqueeze(-1)).sum(2)

    @staticmethod
    def scores_at(q: Tensor, k: Tensor, w: Tensor, idx: Tensor) -> Tensor:
        """Selected pairs only: idx (B,Nq,S) -> (B,Nq,S)."""
        B, Nq, S = idx.shape
        d = k.shape[-1]
        k_sel = torch.gather(k, 1, idx.reshape(B, Nq * S, 1).expand(B, Nq * S, d)).view(B, Nq, S, d)
        s = torch.einsum("bihd,bisd->bihs", q, k_sel).relu()  # (B,Nq,H_I,S)
        return (s * w.unsqueeze(-1)).sum(2)

    def forward(self, x_q: Tensor, x_k: Tensor, grid: Optional[GridSize] = None) -> Tensor:
        if x_q is x_k:
            q, k, w = self.project(x_q, grid=grid)
            return self.scores(q, k, w)
        q, _, w = self.project(x_q, grid=grid)
        _, k, _ = self.project(x_k, grid=grid)
        return self.scores(q, k, w)  # (B,Nq,Nk)


class LightningIndexerAttention(_SparseSelfAttentionBase):
    """
    Method B - low-dimensional learned indexer selects the semantic keys.

      S_i = prefix tokens  U  w x w local window(i)  U  top-k_semantic_j I[i, j]  (j outside the window)

    * The indexer reads the (detached) block input x - no RoPE, i.e. purely content-based retrieval;
      locality is handled by the explicit local window.
    * Selection is shared by all attention heads (one gather per query) and done under no_grad.
    * Training of the indexer (top-k has no gradient) uses an auxiliary KL loss that is injected
      directly into backward through `AddAuxiliaryLoss` (no change to the training loop needed):
        - indexer_mode="sparse":        KL(sg[head-mean attention on selected keys] || softmax(I on selected keys))
        - indexer_mode="dense_distill": output = dense attention (warm-up stage), and
                                        KL(sg[head-mean dense attention over non-local patches] || softmax(I))
      The loss only updates the indexer (input and target are detached).
    """

    INDEXER_MODES = ("sparse", "dense_distill")

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        device=None,
        *,
        num_prefix_tokens: int = 1,
        store_attention: bool = False,
        k_semantic: Optional[int] = None,
        dynamic_top_p: Optional[float] = 0.5,
        k_min: int = 1,
        local_window: int = 3,
        dynamic_local_windows: Optional[Sequence[int]] = None,
        dynamic_local_top_p: Optional[float] = None,
        dynamic_local_max_ratio: float = 0.5,
        indexer_heads: int = 2,
        indexer_dim: int = 16,
        indexer_use_rope: bool = False,
        indexer_rope_dim: Optional[int] = None,
        indexer_rope_base: float = 100.0,
        indexer_loss_weight: float = 1.0,
        indexer_mode: str = "sparse",
        indexer_chunk_size: int = 1024,
    ) -> None:
        super().__init__(
            dim, num_heads, qkv_bias, proj_bias, attn_drop, proj_drop, mask_k_bias, device,
            num_prefix_tokens=num_prefix_tokens, store_attention=store_attention,
        )
        assert indexer_mode in self.INDEXER_MODES
        assert local_window == 0 or local_window % 2 == 1
        assert dynamic_top_p is None or (0.0 < dynamic_top_p <= 1.0), "dynamic_top_p must be in (0, 1] or None"
        assert dynamic_local_top_p is None or (0.0 < dynamic_local_top_p <= 1.0), (
            "dynamic_local_top_p must be in (0, 1] or None"
        )
        assert 0.0 < dynamic_local_max_ratio <= 1.0, "dynamic_local_max_ratio must be in (0, 1]"
        assert k_min >= 1
        assert k_semantic is None or k_semantic >= 1, "k_semantic must be >= 1 or None"
        if dynamic_local_windows is not None:
            win_tuple = tuple(sorted(set(int(w) for w in dynamic_local_windows)))
            assert len(win_tuple) >= 1 and all(w >= 1 and w % 2 == 1 for w in win_tuple), (
                "dynamic_local_windows must contain positive odd window sizes (e.g. (3, 5, 7, 9, ...))"
            )
            self.dynamic_local_windows: Optional[Tuple[int, ...]] = win_tuple
        else:
            self.dynamic_local_windows = None
        self.dynamic_local_top_p = dynamic_local_top_p
        self.dynamic_local_max_ratio = dynamic_local_max_ratio
        self.k_semantic = k_semantic
        self.dynamic_top_p = dynamic_top_p
        self.k_min = k_min
        self.local_window = local_window
        self.indexer_loss_weight = indexer_loss_weight
        self.indexer_mode = indexer_mode
        self.indexer_chunk_size = indexer_chunk_size
        self.indexer = LightningIndexer(
            dim,
            n_heads=indexer_heads,
            head_dim=indexer_dim,
            device=device,
            use_rope=indexer_use_rope,
            rope_dim=indexer_rope_dim,
            rope_base=indexer_rope_base,
        )
        self.last_indexer_loss: Optional[Tensor] = None
        self.last_semantic_idx: Optional[Tensor] = None
        self.last_semantic_valid: Optional[Tensor] = None
        self.last_dynamic_k: Optional[Tensor] = None
        self.last_local_window_size: Optional[Tensor] = None
        self.last_local_valid: Optional[Tensor] = None

    # ---------------------------------------------------------------- helpers
    def _apply_dynamic_top_p(self, top_vals: Tensor, row_logsumexp: Tensor, valid: Tensor) -> Tensor:
        """
        Keep the smallest prefix of sorted top-k candidates per query whose cumulative
        indexer probability exp(top_vals - row_logsumexp) exceeds `self.dynamic_top_p`
        (always keeping at least `self.k_min` valid tokens, and capped at `top_vals.shape[-1]`).
        """
        if self.dynamic_top_p is None or self.dynamic_top_p >= 1.0:
            if self.store_attention:
                self.last_dynamic_k = valid.sum(dim=-1).detach()
            return valid
        probs = torch.where(valid, (top_vals - row_logsumexp).exp(), torch.zeros_like(top_vals))
        csum = probs.cumsum(dim=-1)
        prev_csum = csum - probs
        pos = torch.arange(top_vals.shape[-1], device=top_vals.device)
        keep = valid & ((pos < self.k_min) | (prev_csum < self.dynamic_top_p))
        if self.store_attention:
            self.last_dynamic_k = keep.sum(dim=-1).detach()
        return keep
    def _aux_enabled(self) -> bool:
        return self.training and torch.is_grad_enabled() and self.indexer_loss_weight > 0

    def _record_loss(self, loss: Tensor) -> None:
        compiling = getattr(torch, "compiler", None) is not None and torch.compiler.is_compiling()
        if not compiling:
            self.last_indexer_loss = loss.detach()

    def _indexer_scores(self, x: Tensor, P: int, grid: Optional[GridSize] = None) -> Tensor:
        x_p = x[:, P:].detach()
        return self.indexer(x_p, x_p, grid=grid)  # (B,Np,Np)

    def _local_exclusion(self, grid: GridSize, device) -> Tensor:
        if self.local_window > 0:
            return self._chebyshev_local_mask(grid, self.local_window // 2, device)
        Np = grid[0] * grid[1]
        key = ("no_excl", Np, device)
        if key not in self._cache:
            self._cache[key] = torch.zeros(Np, Np, dtype=torch.bool, device=device)
        return self._cache[key]

    def _dynamic_local_enabled(self) -> bool:
        return self.local_window > 0 and self.dynamic_local_top_p is not None

    def _resolve_dynamic_windows(self, grid: GridSize) -> Tuple[int, ...]:
        """Resolve the increasing sequence of concentric odd window sizes (w_min, ..., w_max) for `grid`.
        If `self.dynamic_local_windows` is explicitly set, uses it; otherwise automatically generates
        all odd sizes starting from `self.local_window` (e.g. 3, 5, 7, 9, 11, ...) up to the resolution-scaled
        bound `dynamic_local_max_ratio * min(H_g, W_g)` (not capped at 7x7)."""
        if self.dynamic_local_windows is not None:
            return self.dynamic_local_windows
        H_g, W_g = grid
        w_min = max(3, self.local_window)
        r_min = w_min // 2
        # Scale max radius with grid resolution: at 14x14 (224px) & ratio=0.5 -> r_max=3 (7x7);
        # at 32x32 (512px) -> r_max=8 (17x17); at 64x64 (1024px) -> r_max=16 (33x33), etc.
        max_side = max(1, int(math.floor(min(H_g, W_g) * self.dynamic_local_max_ratio)))
        r_max = max(r_min, max_side // 2)
        return tuple(2 * r + 1 for r in range(r_min, r_max + 1))

    def _dynamic_window_meta(self, grid: GridSize, device):
        """Precompute concentric window indices (Np, W_max^2), validity mask (Np, W_max^2),
        and Chebyshev distance (W_max^2,) inside the largest window W_max for `grid`."""
        windows = self._resolve_dynamic_windows(grid)
        w_max = windows[-1]
        key = ("dyn_win_meta", grid, windows, device)
        if key not in self._cache:
            H_g, W_g = grid
            Np = H_g * W_g
            idx_grid = torch.arange(1, Np + 1, device=device, dtype=torch.float32).view(1, 1, H_g, W_g)
            unf = F.unfold(idx_grid, kernel_size=w_max, padding=w_max // 2)  # (1, W_max^2, Np)
            unf_t = unf[0].transpose(0, 1).long()  # (Np, W_max^2)
            win_valid = unf_t > 0  # (Np, W_max^2)
            win_idx = (unf_t - 1).clamp(min=0)  # (Np, W_max^2)

            rad_max = w_max // 2
            offs = torch.arange(-rad_max, rad_max + 1, device=device)
            dr, dc = torch.meshgrid(offs, offs, indexing="ij")
            cheb = torch.maximum(dr.abs(), dc.abs()).reshape(-1)  # (W_max^2,)
            cand_radii = torch.tensor([w // 2 for w in windows], dtype=torch.long, device=device)  # (K_w,)
            self._cache[key] = (w_max, win_idx, win_valid, cheb, cand_radii)
        return self._cache[key]

    @torch.no_grad()
    def _select_dynamic_local_window(
        self, qI: Tensor, kI: Tensor, wI: Tensor, grid: GridSize
    ) -> Tuple[int, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """
        Evaluate increasing concentric windows (3x3, 5x5, 7x7, 9x9, 11x11, ..., W_max x W_max) per query:
          1. Score the W_max x W_max neighbourhood with the Lightning Indexer: I_win (B, Np, W_max^2).
          2. Vectorised ring accumulation (`scatter_add_` + `cumsum` over Chebyshev distance r = 0..r_max)
             computes the cumulative probability mass of every concentric square in one pass (no Python loop).
          3. Pick the smallest window w_i = 2*r_i + 1 whose cumulative probability mass >= `dynamic_local_top_p`
             (fallback to W_max if < threshold).
          4. Tokens inside w_i (cheb <= rad_i) form the solid local sliding window (`local_keep`).
          5. Tokens outside w_i (cheb > rad_i) are NOT discarded: they are returned as `spillover_valid`
             with their precomputed indexer scores `I_win` so they enter the global/semantic candidate pool.
        Returns:
          (w_max, win_idx (Np, W_max^2), rad_i (B, Np, 1), local_keep (B, Np, W_max^2),
           spillover_valid (B, Np, W_max^2), I_win (B, Np, W_max^2))
        """
        B, Np, _, _ = qI.shape
        w_max, win_idx, win_valid, cheb, cand_radii = self._dynamic_window_meta(grid, qI.device)
        rad_max = w_max // 2
        win_idx_b = win_idx.unsqueeze(0).expand(B, -1, -1)  # (B, Np, W_max^2)
        I_win = self.indexer.scores_at(qI.detach(), kI.detach(), wI.detach(), win_idx_b).float()
        I_win = I_win.masked_fill(~win_valid.unsqueeze(0), float("-inf"))
        probs = I_win.softmax(dim=-1)  # (B, Np, W_max^2)

        # Vectorised cumulative mass for all concentric radii 0..rad_max
        ring_mass = probs.new_zeros((B, Np, rad_max + 1))
        ring_mass.scatter_add_(-1, cheb.view(1, 1, -1).expand(B, Np, -1), probs)
        cum_mass = ring_mass.cumsum(dim=-1)  # (B, Np, rad_max + 1)

        # Evaluate candidate radii (e.g. r = 1, 2, 3, 4, 5, ... -> 3x3, 5x5, 7x7, 9x9, 11x11, ...)
        cand_mass = cum_mass.index_select(-1, cand_radii)  # (B, Np, K_w)
        hits = cand_mass >= self.dynamic_local_top_p
        # Guarantee the largest candidate radius is selected if threshold is not met earlier
        hits[..., -1] = True
        first_idx = hits.to(torch.int64).argmax(dim=-1, keepdim=True)  # (B, Np, 1)
        rad_i = cand_radii[first_idx]  # (B, Np, 1)

        cheb_v = cheb.view(1, 1, -1)
        win_valid_v = win_valid.unsqueeze(0)
        local_keep = win_valid_v & (cheb_v <= rad_i)  # (B, Np, W_max^2)
        spillover_valid = win_valid_v & (cheb_v > rad_i)  # (B, Np, W_max^2)

        if self.store_attention:
            self.last_local_window_size = (2 * rad_i.squeeze(-1) + 1).detach()
            self.last_local_valid = local_keep.detach()
        else:
            self.last_local_window_size = None
            self.last_local_valid = None
        return w_max, win_idx, rad_i, local_keep, spillover_valid, I_win

    # ---------------------------------------------------------------- forward
    def _attention(self, q, k, v, P, grid, x):
        assert x is not None, "LightningIndexerAttention needs the block input x"
        if self.indexer_mode == "dense_distill":
            return self._dense_distill(q, k, v, P, grid, x)
        return super()._attention(q, k, v, P, grid, x)

    def _patch_attention(self, q, k, v, P, grid, x):
        B, h, N, d = q.shape
        Np = grid[0] * grid[1]
        q_p, k_p, v_p = q[:, :, P:], k[:, :, P:], v[:, :, P:]

        qI, kI, wI = self.indexer.project(x[:, P:].detach(), grid=grid)  # grad -> indexer only
        k_cap = Np if self.k_semantic is None else min(self.k_semantic, Np)
        dyn_loc = self._dynamic_local_enabled()

        with torch.no_grad():
            if dyn_loc:
                w_max, _, rad_i, local_keep, _, _ = self._select_dynamic_local_window(qI, kI, wI, grid)
                H_g, W_g = grid
                pr = torch.arange(H_g, device=q.device).repeat_interleave(W_g)
                pc = torch.arange(W_g, device=q.device).repeat(H_g)
            else:
                excl = self._local_exclusion(grid, q.device)
                if self.store_attention and self.local_window > 0:
                    self.last_local_window_size = torch.full(
                        (B, Np), self.local_window, dtype=torch.long, device=q.device
                    )
                    self.last_local_valid = self._window_valid(grid, self.local_window, q.device)[None].expand(
                        B, -1, -1
                    )
                else:
                    self.last_local_window_size = None
                    self.last_local_valid = None

            # all-pairs indexer scores, chunked over queries; never stored for backward
            vals_l, idx_l, lse_l = [], [], []
            for s in range(0, Np, self.indexer_chunk_size):
                e = min(s + self.indexer_chunk_size, Np)
                I_c = self.indexer.scores(qI[:, s:e].detach(), kI.detach(), wI[:, s:e].detach()).float()
                if dyn_loc:
                    # Exclude only each query's chosen dynamic local window (cheb <= rad_i);
                    # spillover rings (rad_i < cheb <= w_max // 2) remain unmasked in the global pool!
                    cheb_c = torch.maximum(
                        (pr[s:e, None] - pr[None, :]).abs(),
                        (pc[s:e, None] - pc[None, :]).abs(),
                    )  # (e-s, Np)
                    excl_c = cheb_c.unsqueeze(0) <= rad_i[:, s:e]  # (B, e-s, Np)
                    I_c = I_c.masked_fill(excl_c, float("-inf"))
                else:
                    I_c = I_c.masked_fill(excl[s:e], float("-inf"))
                if k_cap < Np:
                    v_c, i_c = I_c.topk(k_cap, dim=-1)
                else:
                    v_c, i_c = I_c.sort(dim=-1, descending=True)
                vals_l.append(v_c)
                idx_l.append(i_c)
                if self.dynamic_top_p is not None and self.dynamic_top_p < 1.0:
                    lse_l.append(I_c.logsumexp(dim=-1, keepdim=True))
            vals, sem_idx = torch.cat(vals_l, 1), torch.cat(idx_l, 1)  # (B,Np,k_cap)
            sem_valid = torch.isfinite(vals)
            row_lse = torch.cat(lse_l, 1) if lse_l else vals.new_zeros(B, Np, 1)
            sem_valid = self._apply_dynamic_top_p(vals, row_lse, sem_valid)

            # Trim tensor width to the actual maximum dynamic-k needed in this batch when k_semantic is not fixed
            compiling = getattr(torch, "compiler", None) is not None and torch.compiler.is_compiling()
            if self.k_semantic is None and self.dynamic_top_p is not None and self.dynamic_top_p < 1.0 and not compiling:
                k_eff = max(1, int(sem_valid.sum(dim=-1).max().item()))
                vals = vals[..., :k_eff]
                sem_idx = sem_idx[..., :k_eff]
                sem_valid = sem_valid[..., :k_eff]
            else:
                k_eff = vals.shape[-1]
        self.last_semantic_idx = sem_idx.detach() if self.store_attention else None
        self.last_semantic_valid = sem_valid.detach() if self.store_attention else None

        # gather semantic keys / values (shared selection for all heads)
        g_idx = sem_idx.reshape(B, 1, Np * k_eff, 1).expand(B, h, Np * k_eff, d)
        k_sem = torch.gather(k_p, 2, g_idx).reshape(B, h, Np, k_eff, d)
        v_sem = torch.gather(v_p, 2, g_idx).reshape(B, h, Np, k_eff, d)
        logits_sem = _rowdot(q_p, k_sem) * self.scale  # (B,h,Np,k)
        logits_sem = logits_sem.masked_fill(~sem_valid[:, None], float("-inf"))

        parts = []
        if P > 0:
            parts.append((q_p @ k[:, :, :P].transpose(-1, -2)) * self.scale)
        if self.local_window > 0:
            if dyn_loc:
                logits_loc = self._local_logits(q_p, k_p, grid, w_max)
                logits_loc = logits_loc.masked_fill(~local_keep[:, None], float("-inf"))
            else:
                logits_loc = self._local_logits(q_p, k_p, grid, self.local_window)
            parts.append(logits_loc)
        parts.append(logits_sem)
        sizes = [t.shape[-1] for t in parts]
        attn = _masked_softmax(torch.cat(parts, dim=-1), v.dtype)
        chunks = list(torch.split(attn, sizes, dim=-1))

        a_sem = chunks.pop()  # (B,h,Np,k)
        out = _rowmix(a_sem, v_sem)
        if self.local_window > 0:
            a_loc = chunks.pop()
            eff_w = w_max if dyn_loc else self.local_window
            out = out + self._local_mix(a_loc, v_p, grid, eff_w)
        if P > 0:
            out = out + chunks.pop() @ v[:, :, :P]

        if self._aux_enabled():
            with torch.no_grad():
                target = a_sem.float().mean(1)  # (B,Np,k) head-mean attention on selected keys
                target = target / target.sum(-1, keepdim=True).clamp_min(1e-12)
            pred_logits = self.indexer.scores_at(qI, kI, wI, sem_idx).float()  # only selected pairs
            pred_logits = pred_logits.masked_fill(~sem_valid, float("-inf"))
            loss = self._kl(target, pred_logits, sem_valid)
            self._record_loss(loss)
            out = AddAuxiliaryLoss.apply(out, loss * self.indexer_loss_weight)
        return out

    def _dense_distill(self, q, k, v, P, grid, x):
        """Warm-up stage: dense attention output, indexer distilled from the dense attention map."""
        out = F.scaled_dot_product_attention(q, k, v)
        if self._aux_enabled():
            excl = self._local_exclusion(grid, q.device)
            I = self._indexer_scores(x, P, grid=grid)
            with torch.no_grad():
                q_p, k_p = q[:, :, P:], k[:, :, P:]
                logits = ((q_p @ k_p.transpose(-1, -2)) * self.scale).float()
                logits = logits.masked_fill(excl, float("-inf"))
                target = logits.softmax(-1).mean(1)  # (B,Np,Np)
            valid = ~excl.expand_as(target)
            pred_logits = I.float().masked_fill(excl, float("-inf"))
            loss = self._kl(target, pred_logits, valid)
            self._record_loss(loss)
            out = AddAuxiliaryLoss.apply(out, loss * self.indexer_loss_weight)
        return out

    @staticmethod
    def _kl(target: Tensor, pred_logits: Tensor, valid: Tensor) -> Tensor:
        """KL(target || softmax(pred_logits)) averaged over queries; invalid entries ignored."""
        log_pred = pred_logits.log_softmax(-1).masked_fill(~valid, 0.0)
        log_tgt = target.clamp_min(1e-12).log().masked_fill(~valid, 0.0)
        kl = (target * (log_tgt - log_pred)).sum(-1)
        row_ok = valid.any(-1)
        return (kl * row_ok).sum() / row_ok.sum().clamp_min(1)

    def extra_repr(self) -> str:
        return (
            super().extra_repr()
            + f", k_semantic={self.k_semantic}, dynamic_top_p={self.dynamic_top_p}, local_window={self.local_window}, "
            + f"dynamic_local_windows={self.dynamic_local_windows}, dynamic_local_top_p={self.dynamic_local_top_p}, "
            + f"indexer_mode={self.indexer_mode}"
        )


# --------------------------------------------------------------------------------------------------
# Method C: Hierarchical 2D indexer (BiFormer region pool + Lightning indexer token selection)
# --------------------------------------------------------------------------------------------------
class HierarchicalIndexerAttention(LightningIndexerAttention):
    """
    Hierarchical 2D Indexer Attention (BiFormer 2D region pool + DeepSeek Lightning Indexer).

    Eliminates the O(N^2) all-pairs indexer scoring in `sparse` mode via two levels of Dynamic Top-p:
      Level 1 (Region, O(R^2)):
        Pool indexer projections (q^I, k^I, w^I) over r x r 2D regions (R = ceil(H/r)*ceil(W/r)),
        score region pairs with `LightningIndexer.scores` (R x R), and select regions dynamically
        whose cumulative region probability exceeds `region_top_p` (defaults to `dynamic_top_p` when
        `topk_regions is None`) to form a candidate pool of all tokens in the selected regions.
      Level 2 (Token, O(N * M)):
        Run `LightningIndexer.scores_at` only on the candidate pool tokens per query (excluding the
        exact w x w local window so no key is counted twice), and dynamically select the smallest
        prefix of sorted pool tokens whose cumulative indexer probability exceeds `dynamic_top_p`
        (without any fixed `k_semantic` cap when `k_semantic is None`).
        When `dynamic_local_top_p` is set, each query dynamically selects its concentric local
        window w_i in `dynamic_local_windows` (e.g. (3, 5, 7)), and the non-selected outer rings
        inside W_max x W_max spill over into the Level-2 global/semantic candidate pool so they
        compete alongside the routed distant regions with zero double-counting.
      Attention:
        One exact softmax over: prefix tokens U dynamic local w_i x w_i window U selected semantic tokens.

    Subclasses `LightningIndexerAttention`, so two-stage training (`dense_distill` warm-up ->
    `sparse` KL on selected keys), `set_indexer_mode`, and `collect_indexer_losses` work identically.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        device=None,
        *,
        num_prefix_tokens: int = 1,
        store_attention: bool = False,
        region_size: int = 2,
        topk_regions: Optional[int] = None,
        region_top_p: Optional[float] = None,
        k_semantic: Optional[int] = None,
        dynamic_top_p: Optional[float] = 0.5,
        k_min: int = 1,
        local_window: int = 3,
        dynamic_local_windows: Optional[Sequence[int]] = None,
        dynamic_local_top_p: Optional[float] = None,
        dynamic_local_max_ratio: float = 0.5,
        indexer_heads: int = 2,
        indexer_dim: int = 16,
        indexer_use_rope: bool = False,
        indexer_rope_dim: Optional[int] = None,
        indexer_rope_base: float = 100.0,
        indexer_loss_weight: float = 1.0,
        indexer_mode: str = "sparse",
    ) -> None:
        super().__init__(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            mask_k_bias=mask_k_bias,
            device=device,
            num_prefix_tokens=num_prefix_tokens,
            store_attention=store_attention,
            k_semantic=k_semantic,
            dynamic_top_p=dynamic_top_p,
            k_min=k_min,
            local_window=local_window,
            dynamic_local_windows=dynamic_local_windows,
            dynamic_local_top_p=dynamic_local_top_p,
            dynamic_local_max_ratio=dynamic_local_max_ratio,
            indexer_heads=indexer_heads,
            indexer_dim=indexer_dim,
            indexer_use_rope=indexer_use_rope,
            indexer_rope_dim=indexer_rope_dim,
            indexer_rope_base=indexer_rope_base,
            indexer_loss_weight=indexer_loss_weight,
            indexer_mode=indexer_mode,
        )
        assert region_size >= 1
        assert topk_regions is None or topk_regions >= 1
        assert region_top_p is None or (0.0 < region_top_p <= 1.0), "region_top_p must be in (0, 1] or None"
        self.region_size = region_size
        self.topk_regions = topk_regions
        self.region_top_p = region_top_p
        self.last_route_idx: Optional[Tensor] = None
        self.last_route_valid: Optional[Tensor] = None
        self.last_dynamic_regions: Optional[Tensor] = None

    def _hier_meta(self, grid: GridSize, device):
        dyn_loc = self._dynamic_local_enabled()
        eff_win = self._resolve_dynamic_windows(grid)[-1] if dyn_loc else self.local_window
        key = ("hier_idx", grid, self.region_size, eff_win, device)
        if key not in self._cache:
            H_g, W_g = grid
            r = self.region_size
            Rh, Rw = math.ceil(H_g / r), math.ceil(W_g / r)
            R, Pr = Rh * Rw, r * r
            Hp, Wp = Rh * r, Rw * r

            rows = torch.arange(Hp, device=device)
            cols = torch.arange(Wp, device=device)
            gr, gc = torch.meshgrid(rows, cols, indexing="ij")
            valid = (gr < H_g) & (gc < W_g)
            flat = (gr.clamp(max=H_g - 1) * W_g + gc.clamp(max=W_g - 1)).long()
            tok_valid = valid.view(Rh, r, Rw, r).permute(0, 2, 1, 3).reshape(R, Pr)
            reg_tok_idx = flat.view(Rh, r, Rw, r).permute(0, 2, 1, 3).reshape(R, Pr)

            pr = torch.arange(H_g, device=device).repeat_interleave(W_g)  # (Np,)
            pc = torch.arange(W_g, device=device).repeat(H_g)  # (Np,)
            patch_to_reg = (pr // r) * Rw + (pc // r)  # (Np,)

            if eff_win > 0:
                rad = eff_win // 2
                rr = torch.arange(Rh, device=device).repeat_interleave(Rw)
                rc = torch.arange(Rw, device=device).repeat(Rh)
                dist = torch.maximum((rr[:, None] - rr[None, :]).abs(), (rc[:, None] - rc[None, :]).abs())
                # Exclude only regions completely inside every query's W_max (or local_window) box
                max_tok_dist = torch.where(dist == 0, r - 1, (dist + 1) * r - 1)
                excluded = max_tok_dist <= rad
            else:
                excluded = torch.zeros((R, R), dtype=torch.bool, device=device)

            self._cache[key] = (Rh, Rw, Hp, Wp, tok_valid, reg_tok_idx, patch_to_reg, pr, pc, excluded)
        return self._cache[key]

    @staticmethod
    def _pool_regions(
        t: Tensor, H_g: int, W_g: int, Rh: int, Rw: int, Hp: int, Wp: int, r: int, tok_valid: Tensor
    ) -> Tensor:
        """Mean-pool per-patch tensor (B, Np, *rest) over valid tokens of each r x r region -> (B, R, *rest)."""
        B = t.shape[0]
        rest = t.shape[2:]
        t = t.reshape(B, H_g, W_g, -1)
        if Hp != H_g or Wp != W_g:
            t = F.pad(t, (0, 0, 0, Wp - W_g, 0, Hp - H_g))
        t = t.reshape(B, Rh, r, Rw, r, -1).permute(0, 1, 3, 2, 4, 5).reshape(B, Rh * Rw, r * r, -1)
        wv = tok_valid.to(torch.float32)[None, :, :, None]
        cnt = wv.sum(2).clamp_min(1.0)
        pooled = (t.float() * wv).sum(2) / cnt
        return pooled.reshape(B, Rh * Rw, *rest)

    def _patch_attention(self, q, k, v, P, grid, x):
        B, h, N, d = q.shape
        H_g, W_g = grid
        Np = H_g * W_g
        r = self.region_size
        Pr = r * r
        Rh, Rw, Hp, Wp, tok_valid, reg_tok_idx, patch_to_reg, pr, pc, excluded = self._hier_meta(grid, q.device)
        R = Rh * Rw
        dyn_loc = self._dynamic_local_enabled()

        q_p, k_p, v_p = q[:, :, P:], k[:, :, P:], v[:, :, P:]
        qI, kI, wI = self.indexer.project(x[:, P:].detach(), grid=grid)  # grad -> indexer only

        with torch.no_grad():
            if dyn_loc:
                w_max, win_idx, _, local_keep, spillover_valid, I_win = self._select_dynamic_local_window(
                    qI, kI, wI, grid
                )
            elif self.store_attention and self.local_window > 0:
                self.last_local_window_size = torch.full(
                    (B, Np), self.local_window, dtype=torch.long, device=q.device
                )
                self.last_local_valid = self._window_valid(grid, self.local_window, q.device)[None].expand(
                    B, -1, -1
                )
            else:
                self.last_local_window_size = None
                self.last_local_valid = None

            # ---- Level 1: 2D region routing -> candidate pool (B, Np, M) in O(R^2)
            qI_bar = self._pool_regions(qI.detach(), H_g, W_g, Rh, Rw, Hp, Wp, r, tok_valid)
            kI_bar = self._pool_regions(kI.detach(), H_g, W_g, Rh, Rw, Hp, Wp, r, tok_valid)
            wI_bar = self._pool_regions(wI.detach(), H_g, W_g, Rh, Rw, Hp, Wp, r, tok_valid)
            adj = self.indexer.scores(qI_bar, kI_bar, wI_bar).float()  # (B, R, R)
            adj = adj.masked_fill(excluded, float("-inf"))

            eff_reg_top_p = self.region_top_p if self.region_top_p is not None else self.dynamic_top_p
            if self.topk_regions is not None and self.topk_regions < R:
                k_reg_cap = min(self.topk_regions, R)
                reg_vals, reg_idx = adj.topk(k_reg_cap, dim=-1)  # (B, R, k_reg_cap)
            else:
                reg_vals, reg_idx = adj.sort(dim=-1, descending=True)  # (B, R, R)
            reg_valid = torch.isfinite(reg_vals)

            if self.topk_regions is None and eff_reg_top_p is not None and eff_reg_top_p < 1.0:
                reg_lse = adj.logsumexp(dim=-1, keepdim=True)
                reg_probs = torch.where(reg_valid, (reg_vals - reg_lse).exp(), torch.zeros_like(reg_vals))
                reg_csum = reg_probs.cumsum(dim=-1)
                reg_prev_csum = reg_csum - reg_probs
                reg_pos = torch.arange(reg_vals.shape[-1], device=reg_vals.device)
                reg_valid = reg_valid & ((reg_pos < 1) | (reg_prev_csum < eff_reg_top_p))
                compiling = getattr(torch, "compiler", None) is not None and torch.compiler.is_compiling()
                if not compiling:
                    k_reg_eff = max(1, int(reg_valid.sum(dim=-1).max().item()))
                    reg_vals = reg_vals[..., :k_reg_eff]
                    reg_idx = reg_idx[..., :k_reg_eff]
                    reg_valid = reg_valid[..., :k_reg_eff]
                else:
                    k_reg_eff = reg_vals.shape[-1]
            else:
                k_reg_eff = reg_vals.shape[-1]

            if self.store_attention:
                self.last_dynamic_regions = reg_valid.sum(dim=-1).detach()
                self.last_route_valid = reg_valid.detach()
            else:
                self.last_dynamic_regions = None
                self.last_route_valid = None

            M = k_reg_eff * Pr
            cand_idx = reg_tok_idx[reg_idx].reshape(B, R, M)  # (B, R, M)
            cand_valid = (reg_valid[..., None] & tok_valid[reg_idx]).reshape(B, R, M)

            # ---- Fused query-chunked Level-2 scoring + Dynamic Top-p + Gather/Softmax/Mix for large grids
            # When B * Np * (M + W_max^2) is large and we are in inference mode (no aux loss),
            # process queries in chunks of `q_chunk` from Level-2 scoring all the way to attention output `out`
            # without ever allocating full-image (B, Np, M) or (B, Np, k_eff) index tensors in GPU VRAM!
            pool_width_est = M + (w_max * w_max if dyn_loc else 0)
            if not self._aux_enabled() and B * Np * pool_width_est > 4_000_000:
                self.last_route_idx = reg_idx.detach().cpu() if self.store_attention else None
                eff_w = (w_max if dyn_loc else self.local_window) if self.local_window > 0 else 0
                if self.local_window > 0:
                    logits_loc_full = self._local_logits(q_p, k_p, grid, eff_w)
                    if dyn_loc:
                        logits_loc_full = logits_loc_full.masked_fill(~local_keep[:, None], float("-inf"))
                else:
                    logits_loc_full = None

                out = v_p.new_empty((B, h, Np, d))
                dyn_k_full = torch.empty((B, Np), dtype=torch.long, device=q.device) if self.store_attention else None
                q_chunk = max(64, min(512, 4_000_000 // max(1, B * pool_width_est)))

                for s in range(0, Np, q_chunk):
                    e = min(s + q_chunk, Np)
                    p_reg_c = patch_to_reg[s:e]
                    p_tok_c = cand_idx[:, p_reg_c, :]  # (B, e-s, M)
                    p_val_c = cand_valid[:, p_reg_c, :]  # (B, e-s, M)
                    if self.local_window > 0:
                        rad_excl = (w_max // 2) if dyn_loc else (self.local_window // 2)
                        dr = (pr[None, s:e, None] - pr[p_tok_c]).abs()
                        dc = (pc[None, s:e, None] - pc[p_tok_c]).abs()
                        p_val_c = p_val_c & ~((dr <= rad_excl) & (dc <= rad_excl))
                    ic = self.indexer.scores_at(
                        qI[:, s:e].detach(), kI.detach(), wI[:, s:e].detach(), p_tok_c
                    ).float()
                    ic = ic.masked_fill(~p_val_c, float("-inf"))
                    if dyn_loc:
                        i_sp_c = I_win[:, s:e].masked_fill(~spillover_valid[:, s:e], float("-inf"))
                        w_idx_c = win_idx[s:e].unsqueeze(0).expand(B, -1, -1)
                        p_tok_c = torch.cat([w_idx_c, p_tok_c], dim=-1)
                        ic = torch.cat([i_sp_c, ic], dim=-1)
                    if self.k_semantic is not None and self.k_semantic < p_tok_c.shape[-1]:
                        v_c, sub_c = ic.topk(self.k_semantic, dim=-1)
                    else:
                        v_c, sub_c = ic.sort(dim=-1, descending=True)
                    s_idx_c = torch.gather(p_tok_c, -1, sub_c)
                    s_val_c = torch.isfinite(v_c)
                    if self.dynamic_top_p is not None and self.dynamic_top_p < 1.0:
                        lse_c = ic.logsumexp(dim=-1, keepdim=True)
                    else:
                        lse_c = v_c.new_zeros(B, e - s, 1)
                    del p_tok_c, p_val_c, ic, sub_c
                    s_val_c = self._apply_dynamic_top_p(v_c, lse_c, s_val_c)
                    del v_c, lse_c
                    if dyn_k_full is not None:
                        dyn_k_full[:, s:e] = s_val_c.sum(dim=-1)
                    k_c = max(1, int(s_val_c.sum(dim=-1).max().item())) if (
                        self.k_semantic is None and self.dynamic_top_p is not None and self.dynamic_top_p < 1.0
                    ) else s_val_c.shape[-1]
                    s_idx_c = s_idx_c[..., :k_c]
                    s_val_c = s_val_c[..., :k_c]

                    # Gather & compute attention immediately for chunk [s:e] with local width k_c
                    q_c = q_p[:, :, s:e]
                    parts_c = []
                    if P > 0:
                        parts_c.append((q_c @ k[:, :, :P].transpose(-1, -2)) * self.scale)
                    if logits_loc_full is not None:
                        parts_c.append(logits_loc_full[:, :, s:e])
                    lg_sem_c = q_c.new_empty((B, h, e - s, k_c))
                    g_idx_c = s_idx_c.reshape(B, (e - s) * k_c, 1).expand(B, (e - s) * k_c, d)
                    for hi in range(h):
                        k_h = torch.gather(k_p[:, hi], 1, g_idx_c).view(B, e - s, k_c, d)
                        lg_sem_c[:, hi] = _rowdot(q_c[:, hi], k_h) * self.scale
                        del k_h
                    lg_sem_c = lg_sem_c.masked_fill(~s_val_c[:, None], float("-inf"))
                    parts_c.append(lg_sem_c)
                    sizes_c = [t.shape[-1] for t in parts_c]
                    attn_c = _masked_softmax(torch.cat(parts_c, dim=-1), v.dtype)
                    del parts_c, lg_sem_c, s_idx_c, s_val_c
                    chunks_c = list(torch.split(attn_c, sizes_c, dim=-1))
                    del attn_c
                    a_sem_c = chunks_c.pop()
                    out_c = v_p.new_empty((B, h, e - s, d))
                    for hi in range(h):
                        v_h = torch.gather(v_p[:, hi], 1, g_idx_c).view(B, e - s, k_c, d)
                        out_c[:, hi] = _rowmix(a_sem_c[:, hi], v_h)
                        del v_h
                    del a_sem_c, g_idx_c
                    if logits_loc_full is not None:
                        logits_loc_full[:, :, s:e] = chunks_c.pop()
                    if P > 0:
                        out_c = out_c + chunks_c.pop() @ v[:, :, :P]
                    out[:, :, s:e] = out_c
                    del out_c, chunks_c

                del cand_idx, cand_valid
                if logits_loc_full is not None:
                    out = out + self._local_mix(logits_loc_full.to(v.dtype), v_p, grid, eff_w)
                    del logits_loc_full
                if self.store_attention:
                    self.last_dynamic_k = dyn_k_full.detach()
                    self.last_semantic_idx = None
                    self.last_semantic_valid = None
                return out

            pool_tok_idx = cand_idx[:, patch_to_reg, :]  # (B, Np, M)
            pool_valid = cand_valid[:, patch_to_reg, :]  # (B, Np, M)

            # Exact token-level exclusion of the W_max (or local_window) box from routed regions (zero overlap)
            if self.local_window > 0:
                rad_excl = (w_max // 2) if dyn_loc else (self.local_window // 2)
                dr = (pr[None, :, None] - pr[pool_tok_idx]).abs()
                dc = (pc[None, :, None] - pc[pool_tok_idx]).abs()
                pool_valid = pool_valid & ~((dr <= rad_excl) & (dc <= rad_excl))

            I_pool = self.indexer.scores_at(qI.detach(), kI.detach(), wI.detach(), pool_tok_idx).float()
            I_pool = I_pool.masked_fill(~pool_valid, float("-inf"))

            if dyn_loc:
                # Non-selected outer local rings (rad_i < cheb <= w_max // 2) spill over into the global pool
                I_spill = I_win.masked_fill(~spillover_valid, float("-inf"))
                win_idx_b = win_idx.unsqueeze(0).expand(B, -1, -1)
                pool_tok_idx = torch.cat([win_idx_b, pool_tok_idx], dim=-1)  # (B, Np, W_max^2 + M)
                I_pool = torch.cat([I_spill, I_pool], dim=-1)  # (B, Np, W_max^2 + M)

            pool_size = pool_tok_idx.shape[-1]
            if self.k_semantic is not None and self.k_semantic < pool_size:
                vals, sub_idx = I_pool.topk(self.k_semantic, dim=-1)  # (B, Np, k_cap)
            else:
                vals, sub_idx = I_pool.sort(dim=-1, descending=True)  # (B, Np, pool_size)
            sem_idx = torch.gather(pool_tok_idx, -1, sub_idx)
            sem_valid = torch.isfinite(vals)
            if self.dynamic_top_p is not None and self.dynamic_top_p < 1.0:
                row_lse = I_pool.logsumexp(dim=-1, keepdim=True)
            else:
                row_lse = vals.new_zeros(B, Np, 1)
            sem_valid = self._apply_dynamic_top_p(vals, row_lse, sem_valid)

            # Trim tensor width to the actual maximum dynamic-k needed in this batch when k_semantic is not fixed
            compiling = getattr(torch, "compiler", None) is not None and torch.compiler.is_compiling()
            if self.k_semantic is None and self.dynamic_top_p is not None and self.dynamic_top_p < 1.0 and not compiling:
                k_eff = max(1, int(sem_valid.sum(dim=-1).max().item()))
                vals = vals[..., :k_eff]
                sem_idx = sem_idx[..., :k_eff]
                sem_valid = sem_valid[..., :k_eff]
            else:
                k_eff = vals.shape[-1]

        self.last_route_idx = reg_idx.detach() if self.store_attention else None
        self.last_semantic_idx = sem_idx.detach() if self.store_attention else None
        self.last_semantic_valid = sem_valid.detach() if self.store_attention else None

        # ---- gather semantic keys / values (shared selection for all heads)
        if B * h * Np * k_eff * d > 16_000_000 and h > 1:
            logits_sem = q_p.new_empty((B, h, Np, k_eff))
            q_chunk_g = max(64, 4_000_000 // max(1, B * k_eff * d))
            for s in range(0, Np, q_chunk_g):
                e = min(s + q_chunk_g, Np)
                g_idx_c = sem_idx[:, s:e].reshape(B, (e - s) * k_eff, 1).expand(B, (e - s) * k_eff, d)
                for hi in range(h):
                    k_h = torch.gather(k_p[:, hi], 1, g_idx_c).view(B, e - s, k_eff, d)
                    logits_sem[:, hi, s:e] = _rowdot(q_p[:, hi, s:e], k_h) * self.scale
                    del k_h
                del g_idx_c
        else:
            k_p_flat = k_p.permute(0, 2, 1, 3).reshape(B, Np, h * d)
            g_idx = sem_idx.reshape(B, Np * k_eff, 1).expand(B, Np * k_eff, h * d)
            k_sem = torch.gather(k_p_flat, 1, g_idx).view(B, Np, k_eff, h, d).permute(0, 3, 1, 2, 4)
            del k_p_flat, g_idx
            logits_sem = _rowdot(q_p, k_sem) * self.scale  # (B, h, Np, k_eff)
            del k_sem
        logits_sem = logits_sem.masked_fill(~sem_valid[:, None], float("-inf"))

        parts = []
        if P > 0:
            parts.append((q_p @ k[:, :, :P].transpose(-1, -2)) * self.scale)
        if self.local_window > 0:
            if dyn_loc:
                logits_loc = self._local_logits(q_p, k_p, grid, w_max)
                logits_loc = logits_loc.masked_fill(~local_keep[:, None], float("-inf"))
            else:
                logits_loc = self._local_logits(q_p, k_p, grid, self.local_window)
            parts.append(logits_loc)
        parts.append(logits_sem)
        sizes = [t.shape[-1] for t in parts]
        attn = _masked_softmax(torch.cat(parts, dim=-1), v.dtype)
        del parts, logits_sem
        chunks = list(torch.split(attn, sizes, dim=-1))

        a_sem = chunks.pop()
        if B * h * Np * k_eff * d > 16_000_000 and h > 1:
            out = v_p.new_empty((B, h, Np, d))
            q_chunk_g = max(64, 4_000_000 // max(1, B * k_eff * d))
            for s in range(0, Np, q_chunk_g):
                e = min(s + q_chunk_g, Np)
                g_idx_c = sem_idx[:, s:e].reshape(B, (e - s) * k_eff, 1).expand(B, (e - s) * k_eff, d)
                for hi in range(h):
                    v_h = torch.gather(v_p[:, hi], 1, g_idx_c).view(B, e - s, k_eff, d)
                    out[:, hi, s:e] = _rowmix(a_sem[:, hi, s:e], v_h)
                    del v_h
                del g_idx_c
        else:
            v_p_flat = v_p.permute(0, 2, 1, 3).reshape(B, Np, h * d)
            g_idx = sem_idx.reshape(B, Np * k_eff, 1).expand(B, Np * k_eff, h * d)
            v_sem = torch.gather(v_p_flat, 1, g_idx).view(B, Np, k_eff, h, d).permute(0, 3, 1, 2, 4)
            del v_p_flat, g_idx
            out = _rowmix(a_sem, v_sem)
            del v_sem
        if self.local_window > 0:
            a_loc = chunks.pop()
            eff_w = w_max if dyn_loc else self.local_window
            out = out + self._local_mix(a_loc, v_p, grid, eff_w)
        if P > 0:
            out = out + chunks.pop() @ v[:, :, :P]

        if self._aux_enabled():
            with torch.no_grad():
                target = a_sem.float().mean(1)
                target = target / target.sum(-1, keepdim=True).clamp_min(1e-12)
            pred_logits = self.indexer.scores_at(qI, kI, wI, sem_idx).float()
            pred_logits = pred_logits.masked_fill(~sem_valid, float("-inf"))
            loss = self._kl(target, pred_logits, sem_valid)
            self._record_loss(loss)
            out = AddAuxiliaryLoss.apply(out, loss * self.indexer_loss_weight)
        return out

    def extra_repr(self) -> str:
        return (
            super().extra_repr()
            + f", region_size={self.region_size}, topk_regions={self.topk_regions}, region_top_p={self.region_top_p}"
        )


# --------------------------------------------------------------------------------------------------
# Registry / utilities
# --------------------------------------------------------------------------------------------------
ATTENTION_CLASSES = {
    "dense": SelfAttention,
    "s3": SpatialSemanticAttention,
    "spatial_semantic": SpatialSemanticAttention,
    "multiscale_window": MultiScale2DWindowAttention,
    "region_routing": RegionRoutingAttention,
    "lightning_indexer": LightningIndexerAttention,
    "hierarchical_indexer": HierarchicalIndexerAttention,
}


def get_attention_class(attn_type: str):
    if attn_type not in ATTENTION_CLASSES:
        raise ValueError(f"Unknown attn_type '{attn_type}'. Available: {sorted(ATTENTION_CLASSES)}")
    return ATTENTION_CLASSES[attn_type]


def collect_indexer_losses(model: nn.Module) -> Dict[str, float]:
    """Logging helper: last auxiliary indexer KL value of every LightningIndexerAttention module."""
    out = {}
    for name, m in model.named_modules():
        if isinstance(m, LightningIndexerAttention) and m.last_indexer_loss is not None:
            out[f"indexer_kl/{name}"] = float(m.last_indexer_loss)
    return out


def set_indexer_mode(model: nn.Module, mode: str) -> None:
    """Switch every LightningIndexerAttention between 'dense_distill' (warm-up) and 'sparse'."""
    assert mode in LightningIndexerAttention.INDEXER_MODES
    for m in model.modules():
        if isinstance(m, LightningIndexerAttention):
            m.indexer_mode = mode
