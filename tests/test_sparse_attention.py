"""Tests for dinov3/layers/sparse_attention.py and its integration in DinoVisionTransformer.

Run: python -m pytest tests/test_sparse_attention.py -q
"""

import pytest
import torch
import torch.nn.functional as F

from dinov3.layers.attention import SelfAttention
from dinov3.layers.sparse_attention import (
    HierarchicalIndexerAttention,
    LightningIndexerAttention,
    MultiScale2DWindowAttention,
    RegionRoutingAttention,
    SpatialSemanticAttention,
    collect_indexer_losses,
    set_indexer_mode,
)
from dinov3.layers.rope_position_encoding import RopePositionEmbedding
from dinov3.models.vision_transformer import vit_small

torch.manual_seed(0)
DIM, HEADS = 64, 4

ALL_CLASSES = {
    "s3": (SpatialSemanticAttention, dict(k_semantic=8)),
    "multiscale_window": (MultiScale2DWindowAttention, dict(head_window_sizes=(3, 5, -1, -1))),
    "region_routing": (RegionRoutingAttention, dict(region_size=2, topk_regions=3)),
    "lightning_indexer": (LightningIndexerAttention, dict(dynamic_top_p=0.5)),
    "hierarchical_indexer": (HierarchicalIndexerAttention, dict(region_size=2, region_top_p=0.5, dynamic_top_p=0.5)),
}


def _rope(H, W):
    rope = RopePositionEmbedding(DIM, num_heads=HEADS, base=100.0, dtype=torch.float32)
    return rope(H=H, W=W)


def _make(cls, P=1, **kw):
    torch.manual_seed(0)
    m = cls(DIM, num_heads=HEADS, qkv_bias=True, num_prefix_tokens=P, **kw)
    return m.eval()


def _copy_dense(sparse_mod):
    dense = SelfAttention(DIM, num_heads=HEADS, qkv_bias=True).eval()
    dense.load_state_dict(sparse_mod.state_dict(), strict=False)
    return dense


# ---------------------------------------------------------------------------------------------- shapes
@pytest.mark.parametrize("name", list(ALL_CLASSES))
@pytest.mark.parametrize("P,grid", [(1, (6, 6)), (5, (7, 5)), (0, (4, 4)), (1, (14, 14))])
def test_forward_shapes_and_finite(name, P, grid):
    cls, kw = ALL_CLASSES[name]
    m = _make(cls, P=P, **kw)
    N = P + grid[0] * grid[1]
    x = torch.randn(2, N, DIM)
    y = m(x, rope=_rope(*grid), grid_size=grid)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("name", list(ALL_CLASSES))
def test_forward_list_multi_resolution(name):
    cls, kw = ALL_CLASSES[name]
    m = _make(cls, P=5, **kw)
    grids = [(14, 14), (6, 6)]
    xs = [torch.randn(2, 5 + h * w, DIM) for h, w in grids]
    ys = m.forward_list(xs, rope_list=[_rope(*g) for g in grids], grid_size_list=grids)
    for x, y, g in zip(xs, ys, grids):
        assert y.shape == x.shape
        # list path == single path
        torch.testing.assert_close(y, m(x, rope=_rope(*g), grid_size=g), rtol=1e-5, atol=1e-5)


def test_grid_inferred_from_rope_when_square():
    m = _make(RegionRoutingAttention, P=5)
    x = torch.randn(1, 5 + 36, DIM)
    torch.testing.assert_close(m(x, rope=_rope(6, 6)), m(x, rope=_rope(6, 6), grid_size=(6, 6)))


# ---------------------------------------------------------------------------------------------- exactness
@pytest.mark.parametrize("grid", [(6, 6), (7, 5)])
def test_region_routing_equals_dense_when_all_regions_selected(grid):
    m = _make(RegionRoutingAttention, P=5, region_size=2, topk_regions=10_000, local_window=0)
    dense = _copy_dense(m)
    x = torch.randn(2, 5 + grid[0] * grid[1], DIM)
    rope = _rope(*grid)
    torch.testing.assert_close(m(x, rope=rope, grid_size=grid), dense(x, rope=rope), rtol=1e-4, atol=1e-5)


def test_region_routing_with_local_window_no_double_counting():
    # local window + all non-overlapping regions == dense (each key counted exactly once)
    grid = (8, 8)
    m = _make(RegionRoutingAttention, P=1, region_size=2, topk_regions=10_000, local_window=3)
    dense = _copy_dense(m)
    x = torch.randn(1, 1 + 64, DIM)
    rope = _rope(*grid)
    y = m(x, rope=rope, grid_size=grid)
    # not dense (keys in excluded-but-non-window regions are dropped) but must be close in structure:
    assert torch.isfinite(y).all()
    # with region_size=1 the excluded regions coincide exactly with the 3x3 window -> dense
    m1 = _make(RegionRoutingAttention, P=1, region_size=1, topk_regions=10_000, local_window=3)
    torch.testing.assert_close(m1(x, rope=rope, grid_size=grid), _copy_dense(m1)(x, rope=rope), rtol=1e-4, atol=1e-5)


def test_lightning_equals_dense_when_k_covers_all():
    grid = (5, 5)
    m = _make(LightningIndexerAttention, P=5, dynamic_top_p=1.0, local_window=0)
    x = torch.randn(2, 5 + 25, DIM)
    rope = _rope(*grid)
    torch.testing.assert_close(m(x, rope=rope, grid_size=grid), _copy_dense(m)(x, rope=rope), rtol=1e-4, atol=1e-5)
    m2 = _make(LightningIndexerAttention, P=5, dynamic_top_p=1.0, local_window=3)  # window + rest == all
    torch.testing.assert_close(m2(x, rope=rope, grid_size=grid), _copy_dense(m2)(x, rope=rope), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("grid", [(6, 6), (7, 5)])
@pytest.mark.parametrize("local_window", [0, 3])
def test_hierarchical_equals_dense_when_all_covered(grid, local_window):
    m = _make(
        HierarchicalIndexerAttention,
        P=5,
        region_size=2,
        topk_regions=None,
        region_top_p=1.0,
        k_semantic=None,
        dynamic_top_p=1.0,
        local_window=local_window,
    )
    x = torch.randn(2, 5 + grid[0] * grid[1], DIM)
    rope = _rope(*grid)
    torch.testing.assert_close(m(x, rope=rope, grid_size=grid), _copy_dense(m)(x, rope=rope), rtol=1e-4, atol=1e-5)


def test_hierarchical_two_level_dynamic_top_p_unbounded():
    """Verify Level-1 region Dynamic Top-p (topk_regions=None) and Level-2 token Dynamic Top-p (k_semantic=None)
    dynamically adapt candidate pool size and selected semantic token count without fixed caps."""
    grid = (10, 10)
    m = _make(
        HierarchicalIndexerAttention,
        P=1,
        region_size=2,
        topk_regions=None,
        region_top_p=0.6,
        k_semantic=None,
        dynamic_top_p=0.5,
        local_window=3,
        dynamic_local_windows=(3, 5, 7),
        dynamic_local_top_p=0.7,
        indexer_use_rope=True,
        store_attention=True,
    ).train()
    x = torch.randn(2, 1 + 100, DIM, requires_grad=True)
    rope = _rope(*grid)
    y = m(x, rope=rope, grid_size=grid)
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert m.last_dynamic_regions is not None and m.last_dynamic_regions.shape == (2, 25)
    assert (m.last_dynamic_regions >= 1).all()
    assert m.last_route_idx.shape[-1] == int(m.last_dynamic_regions.max().item())
    assert m.last_dynamic_k is not None and m.last_dynamic_k.shape == (2, 100)
    assert m.last_semantic_idx.shape[-1] == int(m.last_dynamic_k.max().item())
    y.sum().backward()
    assert m.indexer.wq.weight.grad is not None and m.indexer.wq.weight.grad.abs().sum() > 0


def test_hierarchical_tiny_grid_all_local_no_nan():
    # 2x2 grid with 3x3 local window -> all patches are local, 0 non-local candidates
    grid = (2, 2)
    m = _make(HierarchicalIndexerAttention, P=1, region_size=2, topk_regions=4, dynamic_top_p=0.5, local_window=3).train()
    x = torch.randn(2, 1 + 4, DIM, requires_grad=True)
    y = m(x, rope=_rope(*grid), grid_size=grid)
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("cls", [LightningIndexerAttention, HierarchicalIndexerAttention])
@pytest.mark.parametrize("rope_dim", [None, 8])
def test_indexer_with_dinov3_rope(cls, rope_dim):
    grid = (7, 5)
    m = _make(
        cls,
        P=5,
        dynamic_top_p=0.5,
        local_window=3,
        indexer_heads=2,
        indexer_dim=16,
        indexer_use_rope=True,
        indexer_rope_dim=rope_dim,
        indexer_rope_base=100.0,
    ).train()
    x = torch.randn(2, 5 + 35, DIM, requires_grad=True)
    rope = _rope(*grid)
    for mode in ("dense_distill", "sparse"):
        m.indexer_mode = mode
        m.zero_grad()
        y = m(x, rope=rope, grid_size=grid)
        assert y.shape == x.shape and torch.isfinite(y).all()
        y.sum().backward()
        assert m.indexer.wq.weight.grad is not None and m.indexer.wq.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("cls", [LightningIndexerAttention, HierarchicalIndexerAttention])
def test_indexer_dynamic_top_p(cls):
    grid = (6, 6)
    m = _make(
        cls,
        P=1,
        dynamic_top_p=0.5,
        k_min=2,
        local_window=3,
        indexer_use_rope=True,
        store_attention=True,
    ).train()
    x = torch.randn(2, 1 + 36, DIM, requires_grad=True)
    rope = _rope(*grid)
    y = m(x, rope=rope, grid_size=grid)
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert m.last_dynamic_k is not None
    assert m.last_dynamic_k.shape == (2, 36)
    assert (m.last_dynamic_k >= 2).all()
    assert (m.last_semantic_valid.sum(-1) == m.last_dynamic_k).all()
    # Tensor width dynamically trimmed to batch max active k
    assert m.last_semantic_idx.shape[-1] == int(m.last_dynamic_k.max().item())
    y.sum().backward()
    assert m.indexer.wq.weight.grad is not None and m.indexer.wq.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("cls", [LightningIndexerAttention, HierarchicalIndexerAttention])
@pytest.mark.parametrize("grid", [(8, 8), (9, 7)])
def test_dynamic_local_window_with_spillover_equals_dense_when_all_covered(cls, grid):
    """With dynamic concentric windows (3, 5, 7) and spillover to global pool, selecting all global
    candidates must equal exact dense attention (every token in 7x7 is either in the chosen w_i x w_i
    local window or spilled over into the global pool with zero double-counting)."""
    kw = dict(
        P=5,
        dynamic_top_p=1.0,
        local_window=3,
        dynamic_local_windows=(3, 5, 7),
        dynamic_local_top_p=0.65,
        indexer_use_rope=True,
        store_attention=True,
    )
    if cls is HierarchicalIndexerAttention:
        kw.update(region_size=2, topk_regions=10_000)
    m = _make(cls, **kw)
    x = torch.randn(2, 5 + grid[0] * grid[1], DIM)
    rope = _rope(*grid)
    y = m(x, rope=rope, grid_size=grid)
    torch.testing.assert_close(y, _copy_dense(m)(x, rope=rope), rtol=1e-4, atol=1e-5)
    # Every query chose a window in {3, 5, 7}
    assert m.last_local_window_size is not None
    assert set(m.last_local_window_size.unique().tolist()).issubset({3, 5, 7})


@pytest.mark.parametrize("cls", [LightningIndexerAttention, HierarchicalIndexerAttention])
def test_dynamic_local_window_thresholds_and_spillover_disjointness(cls):
    """Verify threshold extremes (p->0 picks 3x3 and spills 5x5/7x7 rings to global; p=1.0 picks 7x7)
    and verify that chosen local keys and selected semantic/global keys are 100% disjoint."""
    grid = (8, 8)
    Np = grid[0] * grid[1]
    x = torch.randn(2, 1 + Np, DIM, requires_grad=True)
    rope = _rope(*grid)

    for p_loc, expected_w in [(1e-6, 3), (0.65, None), (1.0, 7)]:
        kw = dict(
            P=1,
            dynamic_top_p=0.5,
            k_min=2,
            local_window=3,
            dynamic_local_windows=(3, 5, 7),
            dynamic_local_top_p=p_loc,
            indexer_use_rope=True,
            store_attention=True,
        )
        if cls is HierarchicalIndexerAttention:
            kw.update(region_size=2, topk_regions=6)
        m = _make(cls, **kw).train()
        xi = x.clone().detach().requires_grad_(True)
        y = m(xi, rope=rope, grid_size=grid)
        assert torch.isfinite(y).all()
        if expected_w is not None:
            assert (m.last_local_window_size == expected_w).all()

        # Verify zero overlap between active local window tokens and selected semantic tokens
        _, win_idx, _, _, _ = m._dynamic_window_meta(grid, x.device)  # (Np, 49)
        local_valid = m.last_local_valid  # (B, Np, 49)
        sem_idx = m.last_semantic_idx  # (B, Np, k_eff)
        sem_valid = m.last_semantic_valid  # (B, Np, k_eff)
        for b in range(2):
            for q_idx in range(Np):
                loc_set = set(win_idx[q_idx][local_valid[b, q_idx]].tolist())
                sem_set = set(sem_idx[b, q_idx][sem_valid[b, q_idx]].tolist())
                assert loc_set.isdisjoint(sem_set), f"Overlap at query {q_idx}: {loc_set & sem_set}"

        y.sum().backward()
        assert m.indexer.wq.weight.grad is not None and m.indexer.wq.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("cls", [LightningIndexerAttention, HierarchicalIndexerAttention])
def test_dynamic_local_window_auto_grows_beyond_7x7_across_resolutions(cls):
    """When `dynamic_local_windows=None` and `dynamic_local_top_p` is set, the candidate concentric
    windows automatically grow (3, 5, 7, 9, 11, ...) with the resolution grid (not capped at 7x7)."""
    kw = dict(
        P=1,
        dynamic_top_p=0.5,
        local_window=3,
        dynamic_local_windows=None,
        dynamic_local_top_p=0.85,
        dynamic_local_max_ratio=0.5,
        indexer_use_rope=True,
        store_attention=True,
    )
    if cls is HierarchicalIndexerAttention:
        kw.update(region_size=2, topk_regions=6)
    m = _make(cls, **kw)

    # At 6x6 grid -> (3,), at 14x14 -> (3, 5, 7), at 22x22 -> (3, 5, 7, 9, 11)
    assert m._resolve_dynamic_windows((6, 6)) == (3,)
    assert m._resolve_dynamic_windows((14, 14)) == (3, 5, 7)
    assert m._resolve_dynamic_windows((22, 22)) == (3, 5, 7, 9, 11)

    grid = (22, 22)
    Np = grid[0] * grid[1]
    x = torch.randn(1, 1 + Np, DIM)
    y = m(x, rope=_rope(*grid), grid_size=grid)
    assert torch.isfinite(y).all()
    chosen_sizes = set(m.last_local_window_size.unique().tolist())
    assert chosen_sizes.issubset({3, 5, 7, 9, 11})
    # With p=0.85 over 11x11 (121 tokens), queries naturally expand beyond 7x7 to 9x9 or 11x11
    assert any(w > 7 for w in chosen_sizes), f"Expected windows > 7x7 on 22x22 grid, got {chosen_sizes}"


def test_s3_dense_mode_equals_dense():
    m = _make(SpatialSemanticAttention, P=1, sparse_mode="dense")
    x = torch.randn(2, 1 + 36, DIM)
    rope = _rope(6, 6)
    torch.testing.assert_close(m(x, rope=rope, grid_size=(6, 6)), _copy_dense(m)(x, rope=rope), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("mode", SpatialSemanticAttention.MODES)
def test_s3_store_attention_matches_sdpa_and_rows_sum_to_one(mode):
    m = _make(SpatialSemanticAttention, P=1, sparse_mode=mode, k_semantic=6)
    x = torch.randn(2, 1 + 36, DIM)
    rope = _rope(6, 6)
    y_sdpa = m(x, rope=rope, grid_size=(6, 6))
    m.store_attention = True
    y_explicit = m(x, rope=rope, grid_size=(6, 6))
    torch.testing.assert_close(y_sdpa, y_explicit, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(m.last_attn.sum(-1), torch.ones(2, HEADS, 37))


def test_s3_support_size():
    # interior patch: 9 local + 1 CLS + k semantic
    m = _make(SpatialSemanticAttention, P=1, k_semantic=6, store_attention=True)
    x = torch.randn(1, 1 + 64, DIM)
    m(x, rope=_rope(8, 8), grid_size=(8, 8))
    interior = 1 + 3 * 8 + 3  # patch (3,3)
    assert int((m.last_attn[0, 0, interior] > 0).sum()) == 9 + 1 + 6


def test_multiscale_all_dense_heads_equals_dense():
    m = _make(MultiScale2DWindowAttention, P=1, head_window_sizes=(-1, -1, -1, -1))
    x = torch.randn(2, 1 + 36, DIM)
    rope = _rope(6, 6)
    torch.testing.assert_close(m(x, rope=rope, grid_size=(6, 6)), _copy_dense(m)(x, rope=rope), rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------------------------- gradients
@pytest.mark.parametrize("name", list(ALL_CLASSES))
def test_gradient_flow(name):
    cls, kw = ALL_CLASSES[name]
    m = _make(cls, P=1, **kw).train()
    x = torch.randn(2, 1 + 36, DIM, requires_grad=True)
    m(x, rope=_rope(6, 6), grid_size=(6, 6)).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert m.qkv.weight.grad is not None and m.qkv.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("cls", [LightningIndexerAttention, HierarchicalIndexerAttention])
@pytest.mark.parametrize("mode", ["sparse", "dense_distill"])
def test_indexer_aux_loss_trains_only_indexer(cls, mode):
    grid = (6, 6)
    x = torch.randn(2, 1 + 36, DIM)
    rope = _rope(*grid)
    grads = {}
    for w in (0.0, 1.0):
        m = _make(cls, P=1, dynamic_top_p=0.5, indexer_loss_weight=w, indexer_mode=mode).train()
        xi = x.clone().requires_grad_(True)
        m(xi, rope=rope, grid_size=grid).sum().backward()
        grads[w] = (m.qkv.weight.grad.clone(), xi.grad.clone(), m.indexer.wq.weight.grad)
    # backbone / input gradients are unaffected by the auxiliary loss
    torch.testing.assert_close(grads[0.0][0], grads[1.0][0])
    torch.testing.assert_close(grads[0.0][1], grads[1.0][1])
    # the indexer only gets gradient from the auxiliary loss
    assert grads[0.0][2] is None
    assert grads[1.0][2] is not None and grads[1.0][2].abs().sum() > 0


def test_indexer_learns_to_match_dense_topk():
    """Distilling the indexer increases its top-k overlap with the dense attention top-k."""
    torch.manual_seed(0)
    grid = (8, 8)
    m = _make(LightningIndexerAttention, P=1, dynamic_top_p=0.5, indexer_mode="dense_distill").train()
    for p in m.parameters():
        p.requires_grad_(False)
    for p in m.indexer.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(m.indexer.parameters(), lr=1e-2)
    x = torch.randn(4, 1 + 64, DIM)
    rope = _rope(*grid)

    def overlap():
        with torch.no_grad():
            B, N, _ = x.shape
            qkv = m.qkv(x).reshape(B, N, 3, HEADS, DIM // HEADS).permute(2, 0, 3, 1, 4)
            q, k = m.apply_rope(qkv[0], qkv[1], rope)
            excl = m._local_exclusion(grid, x.device)
            dense = (q[:, :, 1:] @ k[:, :, 1:].transpose(-1, -2)).softmax(-1).mean(1).masked_fill(excl, -1)
            I = m._indexer_scores(x, 1).masked_fill(excl, float("-inf"))
            a, b = dense.topk(8, -1).indices, I.topk(8, -1).indices
            return (a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).float().mean().item()

    before = overlap()
    for _ in range(150):
        opt.zero_grad()
        m(x.clone().requires_grad_(True), rope=rope, grid_size=grid).sum().mul(0).backward()
        opt.step()
    after = overlap()
    assert after > before + 0.1, (before, after)
    assert m.last_indexer_loss is not None


# ---------------------------------------------------------------------------------------------- model integration
@pytest.mark.parametrize("attn_type,kw", [
    ("s3", dict(k_semantic=8)),
    ("multiscale_window", dict(head_window_sizes=(3, 5, 7, -1, -1, -1))),
    ("region_routing", dict(region_size=2, topk_regions=4)),
    ("lightning_indexer", dict(dynamic_top_p=0.5)),
    ("hierarchical_indexer", dict(region_size=2, topk_regions=4, dynamic_top_p=0.5)),
])
def test_vit_small_integration(attn_type, kw):
    model = vit_small(n_storage_tokens=4, attn_type=attn_type, attn_kwargs=kw, sparse_layers=[0, 1, -1])
    model.init_weights()
    assert [type(b.attn).__name__ for b in model.blocks].count("SelfAttention") == 12 - 3
    model.train()
    g = torch.randn(2, 3, 64, 64)  # 4x4 grid
    l = torch.randn(2, 3, 32, 48)  # 2x3 grid (non-square)
    masks = torch.zeros(2, 16, dtype=torch.bool)
    masks[:, :3] = True
    out = model.forward_features([g, l], [masks, None])
    assert out[0]["x_norm_patchtokens"].shape == (2, 16, 384)
    assert out[1]["x_norm_patchtokens"].shape == (2, 6, 384)
    (out[0]["x_norm_clstoken"].sum() + out[1]["x_norm_clstoken"].sum()).backward()

    model.eval()
    with torch.no_grad():
        feats = model.get_intermediate_layers(torch.randn(1, 3, 80, 48), n=2, reshape=True)
    assert feats[0].shape == (1, 384, 5, 3)


def test_dense_checkpoint_loads_into_sparse_models():
    dense = vit_small(n_storage_tokens=4)
    dense.init_weights()
    sd = dense.state_dict()
    for attn_type in ("s3", "multiscale_window", "region_routing"):
        m = vit_small(n_storage_tokens=4, attn_type=attn_type)
        m.load_state_dict(sd, strict=True)
    for attn_type in ("lightning_indexer", "hierarchical_indexer"):
        m = vit_small(n_storage_tokens=4, attn_type=attn_type)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected and all(".attn.indexer." in k for k in missing)


@pytest.mark.parametrize("attn_type", ["lightning_indexer", "hierarchical_indexer"])
def test_helpers(attn_type):
    model = vit_small(attn_type=attn_type, attn_kwargs=dict(dynamic_top_p=0.5), sparse_layers=[-1])
    model.init_weights()
    set_indexer_mode(model, "dense_distill")
    assert model.blocks[-1].attn.indexer_mode == "dense_distill"
    model.train()
    model.forward_features(torch.randn(1, 3, 64, 64))["x_norm_clstoken"].sum().backward()
    assert list(collect_indexer_losses(model)) == ["indexer_kl/blocks.11.attn"]


def test_build_model_from_config():
    omegaconf = pytest.importorskip("omegaconf")
    from dinov3.configs import get_default_config
    from dinov3.models import build_model

    cfg = get_default_config()
    omegaconf.OmegaConf.set_struct(cfg, True)
    user = omegaconf.OmegaConf.create(
        {"student": {"arch": "vit_small", "attn_type": "region_routing",
                     "attn_kwargs": {"region_size": 2, "topk_regions": 4}, "sparse_layers": [0, 1]}}
    )
    cfg = omegaconf.OmegaConf.merge(cfg, user)
    student, teacher, _ = build_model(cfg.student, img_size=64)
    assert isinstance(student.blocks[0].attn, RegionRoutingAttention)
    assert isinstance(teacher.blocks[1].attn, RegionRoutingAttention)
    assert type(student.blocks[2].attn) is SelfAttention
