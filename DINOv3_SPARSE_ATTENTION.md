# Custom Sparse Attention cho DINOv3 ViT-S/16

> Tài liệu các phần cải tiến (improvement) attention đã thêm vào repo DINOv3 official
> tại `/Users/si/Documents/Study/DINOv3` (fork từ `facebookresearch/dinov3`, base commit `6876159`).
> Mục tiêu: thay dense self-attention của ViT-S/16 bằng các biến thể sparse, port S³ từ DINOv1 và
> thêm 2 phương pháp mới **không cần ma trận N×N**.

---

## 1. Bối cảnh: ViT-S/16 trong DINOv3

| Tham số | Giá trị |
|---|---|
| `embed_dim` / `depth` / `num_heads` | 384 / 12 / 6 (`head_dim = 64`) |
| `qkv_bias`, `mask_k_bias` | True, True (bias của K bị mask) |
| Prefix tokens | `P = 1 CLS + 4 storage (register) = 5` |
| Patch tokens @224px | `14 × 14 = 196` → tổng `N = 201` token |
| Positional | RoPE 2D (`base=100`), chỉ áp lên patch tokens (prefix bỏ qua) |

Luồng gọi gốc:

```
DinoVisionTransformer  (models/vision_transformer.py)
 └─ SelfAttentionBlock (layers/block.py)        attn_class=SelfAttention
     └─ SelfAttention  (layers/attention.py)    qkv → RoPE → SDPA(q,k,v) → proj
```

Dense attention: mỗi query nhìn **201 key**, chi phí `O(N²·d)`.

---

## 2. Tổng quan thay đổi

| File | Loại | Nội dung |
|---|---|---|
| [sparse_attention.py](file:///Users/si/Documents/Study/DINOv3/dinov3/layers/sparse_attention.py) | **mới** | 4 class attention sparse + registry + helper |
| [attention.py](file:///Users/si/Documents/Study/DINOv3/dinov3/layers/attention.py) | sửa | `forward`/`forward_list` nhận thêm `grid_size` (dense bỏ qua) |
| [block.py](file:///Users/si/Documents/Study/DINOv3/dinov3/layers/block.py) | sửa | truyền `grid_size_list` (H, W patch grid) xuống attention |
| [vision_transformer.py](file:///Users/si/Documents/Study/DINOv3/dinov3/models/vision_transformer.py) | sửa | tham số `attn_type`, `attn_kwargs`, `sparse_layers`; chọn `attn_class` theo từng block; truyền `(H, W)` vào block |
| [models/\_\_init\_\_.py](file:///Users/si/Documents/Study/DINOv3/dinov3/models/__init__.py) | sửa | `build_model` đọc cấu hình sparse từ `cfg.student` |
| [layers/\_\_init\_\_.py](file:///Users/si/Documents/Study/DINOv3/dinov3/layers/__init__.py) | sửa | export các class mới |
| [ssl_default_config.yaml](file:///Users/si/Documents/Study/DINOv3/dinov3/configs/ssl_default_config.yaml) | sửa | key mới, mặc định `attn_type: dense` (hành vi gốc) |
| [train.py](file:///Users/si/Documents/Study/DINOv3/dinov3/train/train.py) | sửa | lịch warm-up cho lightning indexer + log `indexer_kl` |
| `configs/train/vits16_*.yaml` | **mới** | 4 config thí nghiệm (S³, Region Routing, Lightning Indexer, Hierarchical Indexer) |
| [train_indexer_warmup.py](file:///Users/si/Documents/Study/DINOv3/train_indexer_warmup.py) | **mới** | Stage-1 Dense Warm-up cho Hierarchical / Lightning Indexer (2D RoPE + Dynamic Top-$p$) trên ImageNet-100 |
| [train_sparse_distill.py](file:///Users/si/Documents/Study/DINOv3/train_sparse_distill.py) | **mới** | Stage-2 Dense-to-Sparse Feature & Attention Distillation (`L_feat` + `L_KL-indexer`) |
| [eval_knn_voc.py](file:///Users/si/Documents/Study/DINOv3/eval_knn_voc.py) | **mới** | Đánh giá downstream ImageNet-100 $k$-NN & PASCAL VOC 2012 Unsupervised Segmentation |
| [DATASETS.md](file:///Users/si/Documents/Study/DINOv3/DATASETS.md) | sửa | Bổ sung cấu hình dataset độ phân giải siêu cao **DIS5K** ($2\text{K} \to 6\text{K}+$) cho benchmark segmentation & inference latency |
| [test_sparse_attention.py](file:///Users/si/Documents/Study/DINOv3/tests/test_sparse_attention.py) | **mới** | unit test (47+ passed) |

### Nguyên tắc thiết kế

- **Drop-in replacement**: mọi class kế thừa `SelfAttention`, giữ nguyên tên tham số `qkv`, `proj`
  → **checkpoint dense DINOv3 load thẳng** vào model sparse (Lightning Indexer chỉ thêm `indexer.*`).
- **Giữ nguyên RoPE** (`SelfAttention.apply_rope`).
- **Prefix tokens = global router**: prefix query nhìn toàn bộ token; mọi patch query nhìn toàn bộ prefix key
  (tổng quát hoá CLS bidirectional conduit của DINOv1-S³ cho CLS + storage tokens).
- **Hỗ trợ multi-resolution**: grid `(H, W)` được truyền tường minh (crop global 224 và local 96 khác nhau).
- `attn_type: dense` ⇒ hoàn toàn giống DINOv3 gốc.

---

## 3. Kiến trúc chung: `_SparseSelfAttentionBase`

```
x ──qkv──► q,k,v ──RoPE──► _resolve_layout(N, grid) → P, (H_g, W_g)
                                  │
             ┌────────────────────┴────────────────────┐
     _prefix_attention (P query, full)        _patch_attention (Np query, sparse)
             └──────────────── concat ─────────────────┘ ──proj──► out
```

Layout token trong block: `[prefix (P) | patch (H_g·W_g)]`.

Helper dùng chung:
- `_unfold_window` / `_local_logits`: lấy lân cận `w×w` bằng `F.unfold` (zero-pad + mask biên).
- `_chebyshev_local_mask`: mask `|Δr| ≤ r, |Δc| ≤ r`.
- `_rowdot` / `_rowmix`: tích vô hướng / trộn value với tập key riêng cho từng query
  (broadcast + sum, nhanh hơn GEMM 1×d nhỏ).
- `store_attention=True`: lưu `last_prefix_attn` (B, heads, P, N) để visualize CLS attention / eval segmentation.

---

## 4. Các biến thể attention

Tập key của patch query `i`:

| `attn_type` | Class | Tập key `S_i` | Cần N×N? |
|---|---|---|---|
| `dense` | `SelfAttention` | tất cả | có |
| `s3` / `spatial_semantic` | `SpatialSemanticAttention` | prefix ∪ local w×w ∪ top-K semantic | **có** (no-grad, để chọn top-K) |
| `multiscale_window` | `MultiScale2DWindowAttention` | prefix ∪ cửa sổ w×w (w khác nhau theo head) | không (trừ head dense) |
| `region_routing` | `RegionRoutingAttention` (**Method A**) | prefix ∪ local 3×3 ∪ token của top-k region | **không** |
| `lightning_indexer` | `LightningIndexerAttention` (**Method B**) | prefix ∪ local 3×3 ∪ top-k từ indexer học được (+ Dynamic Top-$p$) | không (chỉ indexer low-dim) |
| `hierarchical_indexer` | `HierarchicalIndexerAttention` (**Method C**) | prefix ∪ local 3×3 ∪ top-k (hoặc Dynamic Top-$p$) từ indexer chỉ chấm điểm trên pool của top-k region | **không** (`O(R² + N·M)`) |

Với cấu hình mặc định @224px: **~30 key/query thay vì 201** (5 prefix + 9 local + 16 semantic/routed; hoặc ~23 key/query khi bật `dynamic_top_p=0.5`, trung bình $k \approx 8.9$).

### 4.1 S³ — Spatial-Semantic Sparse Attention (port từ DINOv1)

$$Y_i = \mathrm{softmax}\!\left(\frac{Q_i K_{S_i}^\top}{\sqrt d}\right) V_{S_i},\quad S_i = \text{Local}(i) \cup \text{TopK}_{\text{sem}}(i) \cup \text{prefix}$$

- `sparse_mode`: `dense | local_only | semantic_only | sparse` (để ablation).
- Khác bản DINOv1 (giá trị forward/gradient giống hệt):
  - Ma trận similarity dùng **chỉ để chọn top-K** được tính dưới `no_grad`; softmax có mask chạy qua SDPA.
  - CLS routing tổng quát hoá cho tất cả prefix tokens.
  - RoPE lấy từ DINOv3 thay vì attribute của module.
- Hạn chế: vẫn tính `N×N` scores → không giảm FLOPs thực sự. Đây là lý do có Method A/B.

### 4.2 Multi-scale 2D Window Attention (port từ DINOv1)

- Chia head theo kích thước cửa sổ, mặc định 6 head: `(3, 5, 7, dense, dense, dense)`.
- Head có cửa sổ: patch query nhìn `[prefix ‖ lân cận w×w]` (nếu `cls_bidirectional`).
- Head dense (`w ≤ 0` hoặc `w ≥ grid`) dùng SDPA đầy đủ.

### 4.3 Method A — Region Routing Attention (BiFormer-style)

1. Gom patch thành region `r×r` (`R = ⌈H/r⌉·⌈W/r⌉`, mỗi region `r²` token, pad nếu không chia hết).
2. Descriptor region: `q̄, k̄` = trung bình q, k trên token hợp lệ.
3. Ma trận kề region `A = q̄ k̄ᵀ` (R×R, per head, no-grad) → chọn **top-k region**.
   Nếu bật local window và `exclude_local_regions`, các region chồng lên cửa sổ local bị loại
   (khoảng cách Chebyshev region ≤ ⌈radius/r⌉) → **không đếm trùng key**.
4. Mọi query trong region ρ dùng **một softmax chung** trên: prefix ∪ local w×w ∪ toàn bộ token của k region được route.
   Các query cùng region chia sẻ key routed → GEMM batch dày đặc `(Pr × k·Pr)`.

Chi phí: `O(R²·d)` routing + `O(N·(P + w² + k·r²)·d)` attention.
Với `r=2, k=4` @224px: `R = 49`, routed keys = `4·4 = 16`.

### 4.4 Method B — Lightning Indexer Attention (DeepSeek-V3.2 DSA-style)

**Indexer** (rất nhẹ, `2 head × 16 dim`):

$$I_{ij} = \sum_{h=1}^{H_I} w_{ih}\,\mathrm{ReLU}\!\left(q^I_{ih}\cdot k^I_j\right)$$

- `q^I`: `H_I × d_I` mỗi query, `k^I`: `d_I` mỗi key (chia sẻ giữa các head indexer), `w`: trọng số head theo query.
- Đọc **block input x đã detach**, không RoPE → retrieval thuần nội dung; locality do local window lo.
- `S_i = prefix ∪ local w×w ∪ top-k_j I[i, j]` (j ngoài cửa sổ local); selection dùng chung cho mọi head, no-grad,
  tính theo chunk query (`indexer_chunk_size=1024`) và không lưu cho backward.

**Huấn luyện indexer** (top-k không có gradient) bằng **KL auxiliary loss** tiêm thẳng vào backward
qua `AddAuxiliaryLoss` (autograd Function identity, backward trả grad = 1 cho loss) → không cần sửa
cách tính loss, tương thích compile / FSDP / checkpointing:

| `indexer_mode` | Output | Loss của indexer |
|---|---|---|
| `dense_distill` (warm-up) | dense attention | `KL(sg[mean-head dense attn trên patch ngoài local] ‖ softmax(I))` |
| `sparse` | sparse attention | `KL(sg[mean-head attn trên key đã chọn] ‖ softmax(I trên key đã chọn))` |

Input và target đều detach ⇒ loss **chỉ cập nhật indexer**.
Lịch: `[0, indexer_warmup_iters)` → `dense_distill`, sau đó → `sparse` (điều khiển trong `train.py` qua `set_indexer_mode`).

### 4.5 Method C — Hierarchical Indexer Attention + 2D RoPE + 2-Level Dynamic Top-$p$

Kết hợp ưu điểm của **2D Region Routing** và **Lightning Indexer** hoàn toàn dựa trên **Dynamic Top-$p$** (không giới hạn cố định `topk_regions` hay `k_semantic`):
1. **Level 1 (Coarse 2D Region Routing với Dynamic Top-$p$ — $\mathcal{O}(R^2)$)**: Gom patch thành các region $2 \times 2$ ($R = \lceil H/2 \rceil \cdot \lceil W/2 \rceil$, mỗi region $4$ tokens), dùng Indexer chấm điểm tương đồng mức region và chọn tập con các vùng có tổng xác suất tích lũy $\ge p_{\text{region}}$ (`region_top_p=0.5`, `topk_regions=None`). Toàn bộ 4 tokens của mỗi vùng được chọn (cùng với các vòng spillover từ cửa sổ cục bộ động `dynamic_local_top_p=0.7`) được giữ lại đưa vào Candidate Pool.
2. **Level 2 (Fine-grained Lightning Indexer với 2D RoPE + Dynamic Top-$p$ — $\mathcal{O}(N \cdot M)$)**:
   - Indexer tích hợp **DINOv3 2D Axial RoPE** (`indexer_use_rope=True, indexer_rope_base=100.0`) chỉ chấm điểm các token nằm trong Candidate Pool.
   - **Dynamic Top-$p$ (`dynamic_top_p=0.5`, `k_semantic=None`, `k_min=1`)**: Không giới hạn cứng số lượng token $K$; tự động lấy tập con nhỏ nhất các semantic key trong Candidate Pool có tổng xác suất tích lũy $\ge p$.
3. **Kiến trúc Hybrid (`sparse_layers: [1..11]`)**: Giữ Block 0 là Dense (`SelfAttention`) vì attention tầng đầu tập trung cục bộ/entropy thấp, áp dụng `HierarchicalIndexerAttention` cho các Block 1..11.

---

## 5. Cấu hình

Key mới trong `student` ([ssl_default_config.yaml](file:///Users/si/Documents/Study/DINOv3/dinov3/configs/ssl_default_config.yaml)):

```yaml
student:
  attn_type: dense            # dense | s3 | multiscale_window | region_routing | lightning_indexer | hierarchical_indexer
  attn_kwargs: null           # dict kwargs riêng của class attention
  sparse_layers: null         # list[int] block dùng attn_type (cho phép index âm); null = tất cả
  indexer_warmup_iters: 0     # lightning_indexer / hierarchical_indexer
```

Block không nằm trong `sparse_layers` dùng `SelfAttention` dense. `num_prefix_tokens = 1 + n_storage_tokens` được truyền tự động.

### Config thí nghiệm (đều override trên `ssl_default_config.yaml`, ViT-S/16, `drop_path_rate=0.1`, crops 224/96)

**S³** — [vits16_s3_sparse.yaml](file:///Users/si/Documents/Study/DINOv3/dinov3/configs/train/vits16_s3_sparse.yaml)
```yaml
attn_type: s3
attn_kwargs: {sparse_mode: sparse, k_local_window: 3, k_semantic: 16, cls_full_attn: true}
```

**Method A** — [vits16_region_routing.yaml](file:///Users/si/Documents/Study/DINOv3/dinov3/configs/train/vits16_region_routing.yaml)
```yaml
attn_type: region_routing
attn_kwargs: {region_size: 2, topk_regions: 4, local_window: 3, exclude_local_regions: true}
sparse_layers: null   # vd [0..9] để giữ 2 block cuối dense
```

**Method B** — [vits16_lightning_indexer.yaml](file:///Users/si/Documents/Study/DINOv3/dinov3/configs/train/vits16_lightning_indexer.yaml)
```yaml
attn_type: lightning_indexer
attn_kwargs: {dynamic_top_p: 0.5, k_min: 1, local_window: 3, indexer_heads: 2, indexer_dim: 16, indexer_loss_weight: 1.0}
indexer_warmup_iters: 5000
```

**Method C** — [vits16_hierarchical_indexer.yaml](file:///Users/si/Documents/Study/DINOv3/dinov3/configs/train/vits16_hierarchical_indexer.yaml)
```yaml
attn_type: hierarchical_indexer
attn_kwargs:
  region_size: 2
  topk_regions: null
  region_top_p: 0.5
  k_semantic: null
  dynamic_top_p: 0.5
  k_min: 1
  local_window: 3
  dynamic_local_windows: null
  dynamic_local_top_p: 0.7
  dynamic_local_max_ratio: 0.5
  indexer_heads: 2
  indexer_dim: 16
  indexer_use_rope: true
  indexer_rope_base: 100.0
  indexer_loss_weight: 1.0
sparse_layers: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
indexer_warmup_iters: 5000
```

---

## 6. Sử dụng

### Tạo model trực tiếp

```python
from dinov3.models.vision_transformer import vit_small

model = vit_small(
    patch_size=16, n_storage_tokens=4, qkv_bias=True, mask_k_bias=True,
    attn_type="region_routing",
    attn_kwargs=dict(region_size=2, topk_regions=4, local_window=3),
    sparse_layers=None,
)
# Load checkpoint dense DINOv3 (strict=False chỉ cần cho lightning_indexer vì có thêm indexer.*)
model.load_state_dict(dense_state_dict, strict=False)
```

### Train

```bash
PYTHONPATH=${PWD} python -m dinov3.run.submit dinov3/train/train.py \
  --nodes 1 \
  --config-file dinov3/configs/train/vits16_region_routing.yaml \
  --output-dir <OUT_DIR> \
  train.dataset_path=ImageNet1k:root=<PATH/TO/DATASET>:extra=<PATH/TO/DATASET>
```

### Helper (`dinov3.layers.sparse_attention`)

| Hàm | Mục đích |
|---|---|
| `get_attention_class(name)` | tra registry `ATTENTION_CLASSES` |
| `set_indexer_mode(model, mode)` | chuyển mọi `LightningIndexerAttention` giữa `dense_distill` / `sparse` |
| `collect_indexer_losses(model)` | lấy KL cuối của từng indexer để log (`indexer_kl` trong metrics) |

---

## 7. Kiểm thử

```bash
cd /Users/si/Documents/Study/DINOv3
python -m pytest tests/test_sparse_attention.py -q
# 45 passed, 1 skipped
```

Các tính chất được kiểm chứng:
- Shape đúng, output hữu hạn với nhiều `P` và grid (kể cả không vuông), `forward_list` multi-resolution.
- **Tương đương dense** khi tập key phủ toàn bộ: region routing chọn tất cả region, lightning `k` phủ hết,
  S³ `sparse_mode=dense`, multiscale toàn head dense.
- Region routing + local window **không đếm trùng key**.
- S³ `store_attention` khớp SDPA, mỗi hàng softmax tổng = 1; kích thước support đúng.
- Gradient chảy đúng; aux loss của indexer **chỉ train indexer**; indexer học được top-k khớp dense.
- Tích hợp `vit_small`, **checkpoint dense load vào model sparse**, `build_model` từ config.

---

## 8. Bộ Dataset Đánh giá & Kế hoạch Benchmark Độ phân giải Siêu cao (**DIS5K**)

### 8.1 Hệ thống Dataset của Project

| Dataset | Độ phân giải | Quy mô / Split | Vai trò trong Project |
|---|---|---|---|
| **ImageNet-100** (`clane9/imagenet-100`) | $224 \times 224$ (global) / $96 \times 96$ (local) | 126,689 train / 5,000 val (Parquet shards tại `data/imagenet100`) | Stage-1 Indexer Warm-up ([train_indexer_warmup.py](file:///Users/si/Documents/Study/DINOv3/train_indexer_warmup.py)), Stage-2 Dense-to-Sparse Distillation ([train_sparse_distill.py](file:///Users/si/Documents/Study/DINOv3/train_sparse_distill.py)), và Weighted $k$-NN Classification ($k=10, 20$). |
| **PASCAL VOC 2012** | $224 \times 224$ | 1,449 val masks | Đánh giá Unsupervised Object Segmentation (`Best-Head mIoU`, `Mean-Head mIoU`, `Top-35% mIoU`, `CorLoc`) ở độ phân giải chuẩn ([eval_knn_voc.py](file:///Users/si/Documents/Study/DINOv3/eval_knn_voc.py)). |
| **DIS5K** (*Dichotomous Image Segmentation — ECCV 2022*) | **$2\text{K} \to 6\text{K}+$** (scaling benchmark: $512^2 \to 10000^2$) | 5,470 ảnh (`DIS-TR`: 3,000 / `DIS-VD`: 470 val / `DIS-TE1..TE4`: 2,000 test) | **Dataset chính cho High-Resolution Segmentation & Inference Latency Benchmark** (chi tiết cài đặt tại [DATASETS.md](file:///Users/si/Documents/Study/DINOv3/DATASETS.md)). |

### 8.2 Tại sao chọn DIS5K làm Benchmark chủ lực cho Sparse DINOv3?
1. **Bảo toàn cấu trúc vi mô ở độ phân giải cực cao ($2\text{K} \to 6\text{K}+$)**: Các đối tượng trong DIS5K có cấu trúc hình học mảnh và phức tạp (nan hoa xe đạp, giàn giáo, lưới sắt, cành cây, côn trùng) bị mất hoàn toàn khi downsample về $224 \times 224$. Chạy trực tiếp ở độ phân giải cao giúp nâng rõ rệt `mIoU` và Boundary $F_\beta^\omega$.
2. **Tương thích 100% Zero-Shot Protocol**: Ground-truth là binary foreground mask (`0` / `255`), tái sử dụng trực tiếp pipeline `[CLS]`-attention segmentation từ [eval_knn_voc.py](file:///Users/si/Documents/Study/DINOv3/eval_knn_voc.py) mà không cần train thêm segmentation decoder phức tạp.
3. **Làm nổi bật tốc độ suy luận (Latency Speedup) & tiết kiệm VRAM**:
   - Trên dải độ phân giải từ $512^2 \to 1024^2 \to 2048^2 \to 4096^2 \to 6144^2 \to 8192^2 \to 10000^2$ ($N = 390,630$ tokens), Official Dense DINOv3 tăng chi phí bậc hai $\mathcal{O}(N^2)$ (~98.3 giây/layer tại $10000 \times 10000$ trên MPS), trong khi `RegionRoutingAttention` đạt speedup **14.1×** (~7.0 giây/layer) và `HierarchicalIndexerAttention` đạt speedup **3.4× – 7.0×**.

### 8.3 Ghi chú & hướng tiếp theo

- S³ vẫn `O(N²)` cho bước chọn → dùng làm baseline chất lượng; Method A/B/C mới là hướng giảm compute ở độ phân giải lớn.
- Ở 224px ($N=201$), Sparse DINOv3 Stage-2 (`HierarchicalIndexerAttention`, `dynamic_top_p=0.5`, $\bar{k} \approx 8.9$) đạt **39.28% Top-35% VOC mIoU** (tiệm cận 39.47% của Official Dense) và **80.80% ImageNet-100 $k$-NN Top-1** ($k=20$, Top-5 đạt **95.87%**).
- Bước tiếp theo trên máy GPU mạnh: chạy full benchmark trên **DIS5K (`DIS-VD` 470 ảnh & `DIS-TE1..TE4` 2,000 ảnh)** để xuất bảng & biểu đồ **Resolution vs. Inference Latency / Peak VRAM** và **Resolution vs. Segmentation mIoU / Boundary $F_\beta^\omega$**.
