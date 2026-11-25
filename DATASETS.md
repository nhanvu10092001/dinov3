# Dataset setups for DINOv3

## Evaluations

### High-Resolution Dichotomous Image Segmentation on DIS5K (Sparse DINOv3 Benchmark)

We use **[DIS5K](https://github.com/xuebinqin/DIS)** (*Dichotomous Image Segmentation*, Qin et al., ECCV 2022) as the primary high-resolution benchmark ($2\text{K} \to 6\text{K}+$) to evaluate **unsupervised/dense object segmentation quality (`mIoU`, Boundary $F_\beta^\omega$, `CorLoc`)** alongside **multi-resolution inference latency and peak memory scaling** ($512^2 \to 1024^2 \to 2048^2 \to 4096^2 \to 8192^2 \to 10000^2$) for Sparse DINOv3 (`RegionRoutingAttention`, `LightningIndexerAttention`, and `HierarchicalIndexerAttention` with Dynamic Top-$p$).

#### Dataset Overview
- **Total images**: 5,470 high-resolution natural images with pixel-accurate binary foreground/background masks covering fine-grained, thin, and complex geometric structures (e.g., bicycles, fences, branches, meshes, insects).
- **Splits**:
  - `DIS-TR`: 3,000 training images
  - `DIS-VD`: 470 validation images (**primary validation split for zero-shot segmentation & latency scaling**)
  - `DIS-TE1` .. `DIS-TE4`: 2,000 test images ($4 \times 500$ subsets stratified by ascending geometric and structural complexity)
- **Native resolution**: predominantly $2\text{K} \to 6\text{K}+$ (many images $\ge 4000 \times 6000$), making downsampling to $224 \times 224$ destructive to fine structures and motivating direct high-resolution ViT inference.

#### Setup & Directory Structure
Download the official DIS5K archive from the [DIS repository](https://github.com/xuebinqin/DIS) (Google Drive: `DIS5K.zip`) and extract it under `data/dis5k` (or set `DIS5K_ROOT`):

```shell
export DIS5K_ROOT=${PWD}/data/dis5k
mkdir -p ${DIS5K_ROOT}
# Place and unzip DIS5K.zip into ${DIS5K_ROOT}
```

Expected directory structure:
- `${DIS5K_ROOT}/DIS-VD/im/<image_id>.jpg` — high-resolution RGB images (470 validation samples)
- `${DIS5K_ROOT}/DIS-VD/gt/<image_id>.png` — binary ground-truth foreground masks (`0` background, `255` foreground)
- `${DIS5K_ROOT}/DIS-TE1/im/[...]`, `${DIS5K_ROOT}/DIS-TE1/gt/[...]` (500 test samples, complexity level 1)
- `${DIS5K_ROOT}/DIS-TE2/im/[...]`, `${DIS5K_ROOT}/DIS-TE2/gt/[...]` (500 test samples, complexity level 2)
- `${DIS5K_ROOT}/DIS-TE3/im/[...]`, `${DIS5K_ROOT}/DIS-TE3/gt/[...]` (500 test samples, complexity level 3)
- `${DIS5K_ROOT}/DIS-TE4/im/[...]`, `${DIS5K_ROOT}/DIS-TE4/gt/[...]` (500 test samples, complexity level 4)
- `${DIS5K_ROOT}/DIS-TR/im/[...]`, `${DIS5K_ROOT}/DIS-TR/gt/[...]` (3,000 train samples, optional)

#### Evaluation Protocol on DIS5K
1. **Zero-Shot Unsupervised `[CLS]`-Attention Segmentation**:
   - Directly compatible with the binary mask protocol in [eval_knn_voc.py](file:///Users/si/Documents/Study/DINOv3/eval_knn_voc.py) (`Best-Head mIoU @ 60% mass`, `Mean-Head mIoU`, `Top-35% Sparsity mIoU`, and `CorLoc @ IoU >= 0.50`, plus Boundary F-measure $F_\beta^\omega$).
2. **Multi-Resolution Inference Latency & VRAM Scaling**:
   - Evaluate Official Dense DINOv3 (`SelfAttention`) vs. Sparse DINOv3 (`RegionRoutingAttention` and `HierarchicalIndexerAttention` with `dynamic_top_p=0.5`) across escalating resolutions: $512^2$, $1024^2$, $2048^2$, $4096^2$ ($N=65,541$ tokens), $6144^2$ ($N=147,461$), $8192^2$ ($N=262,149$), and $10000^2$ ($N=390,630$).

---

### Pre-Training / Distillation & Low-Resolution Benchmarks

- **ImageNet-100 (`clane9/imagenet-100`)**: Hosted locally in [data/imagenet100](file:///Users/si/Documents/Study/DINOv3/data/imagenet100/README.md) as Parquet shards (`126,689` train / `5,000` validation images). Used for Stage-1 Indexer Warm-up ([train_indexer_warmup.py](file:///Users/si/Documents/Study/DINOv3/train_indexer_warmup.py)), Stage-2 Dense-to-Sparse Distillation ([train_sparse_distill.py](file:///Users/si/Documents/Study/DINOv3/train_sparse_distill.py)), and Weighted $k$-NN Classification ($k \in \{10, 20\}$, $T=0.07$ in [eval_knn_voc.py](file:///Users/si/Documents/Study/DINOv3/eval_knn_voc.py)).
- **PASCAL VOC 2012 (`val`, 1,449 masks)**: Standard $224 \times 224$ unsupervised object segmentation baseline in [eval_knn_voc.py](file:///Users/si/Documents/Study/DINOv3/eval_knn_voc.py).

---

### Depth Estimation on NYU

Create a folder to host the [NYU dataset](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) for example:

```
export DEPTH_DATASETS_ROOT=${HOME}/datasets
mkdir -p ${DEPTH_DATASETS_ROOT}/NYU
```

We use the NYU subset extracted by [BTS](https://github.com/cleinc/bts/blob/master/tensorflow/README.md) from the 120k samples of the original NYU raw dataset.

#### Option 1 -- Follow BTS's instructions
Please follow BTS instructions to create the dataset:
- [train set](https://github.com/cleinc/bts/blob/master/tensorflow/README.md#nyu-depvh-v2)
- [test set](https://github.com/cleinc/bts/blob/master/README.md#prepare-nyu-depth-v2-test-set).

Make sure you also download the train and test splits:
```
wget https://github.com/cleinc/bts/blob/master/train_test_inputs/nyudepthv2_train_files_with_gt.txt -O ${DEPTH_DATASETS_ROOT}/NYU/nyu_train.txt
wget https://github.com/cleinc/bts/blob/master/train_test_inputs/nyudepthv2_test_files_with_gt.txt -O ${DEPTH_DATASETS_ROOT}/NYU/nyu_test.txt
```

#### Option 2 (preferred) -- Download the readily availble dataset from BinsFormer
Alternatively, one can download the dataset from the following Google Drive [link](https://drive.google.com/file/d/1xI9ksHzCC_kUz6Z4FL_b1ttgj3RVHGwW/view?usp=sharing). If the Google Drive link is not available anymore, try Option 1.

Expected contents:
- `$DEPTH_DATASETS_ROOT/NYU/basement/[...]`
- `$DEPTH_DATASETS_ROOT/NYU/basement_0001a/[...]`
- `$DEPTH_DATASETS_ROOT/NYU/basement_0001b/[...]`
- `$DEPTH_DATASETS_ROOT/NYU/bathroom/[...]`
- `$DEPTH_DATASETS_ROOT/NYU/[...]`
- `$DEPTH_DATASETS_ROOT/NYU/study_room_0004/[...]`
- `$DEPTH_DATASETS_ROOT/NYU/study_room_0005a/[...]`
- `$DEPTH_DATASETS_ROOT/NYU/study_room_0005b/[...]`
- `$DEPTH_DATASETS_ROOT/NYU/nyu_test.txt`
- `$DEPTH_DATASETS_ROOT/NYU/nyu_train.txt`

Note: if data is downloaded with Option 2 make sure to rename `nyu` into `NYU`.

