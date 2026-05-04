# snakeskin_fgvc

Low-resource fine-grained classification of 12 illegal snake skin product categories.
Systematically compares **3 pretraining paradigms × 5 adaptation strategies** under
severe few-shot conditions (~3 800 images total).

| Backbone | Pretraining | Adapter variants |
|---|---|---|
| ViT-B/16 | ImageNet-1k supervised | Linear probe, Full FT, LoRA, DoRA, VPT |
| DINOv2 ViT-B/14 | Self-supervised (IN-21k+) | same |
| BioCLIP ViT-B/16 | Species-level biological (TreeOfLife-10M) | same |

---

## Setup

```bash
pip install -r requirements.txt
```

## Data layout

Place images in `data/snakeskin/` with one subdirectory per class:

```
data/snakeskin/
├── class_A/   (e.g. cobra_belt)
├── class_B/
└── ...        (12 classes total)
```

Split indices are auto-generated on first run and cached in `data/splits/seed_{N}.json`.

## Quick start

```bash
# Smoke test (no real data needed, downloads ViT weights once):
python scripts/smoke_test.py

# Smoke test without downloading pretrained weights:
python scripts/smoke_test.py --no-pretrained

# Unit tests (no download, synthetic data):
pytest tests/test_dataset.py -v

# Single experiment (IN-1k ViT, linear probe, seed 42):
python scripts/train.py

# Override config values:
python scripts/train.py backbone=dinov2_vitb14 adapter=lora seed=123

# Smoke experiment via config (1 epoch):
python scripts/train.py +experiment=in1k_linear_smoke
```

## Experiment output

Each run saves to `runs/{backbone}_{adapter}_seed{N}/`:

```
runs/in1k_vit_linear_seed42/
├── config.yaml   # full resolved Hydra config
├── best.pt       # best checkpoint (by val macro-F1)
├── last.pt       # final checkpoint
└── metrics.json  # training history + best val metrics
```

## Delivery phases

| Phase | Status | Content |
|---|---|---|
| 1 | ✅ | Skeleton, data pipeline, smoke test |
| 2 | 🔜 | DINOv2 & BioCLIP backbones |
| 3 | 🔜 | LoRA, DoRA (peft), VPT (custom) |
| 4 | 🔜 | Trainer: mixup, AMP, full evaluation |
| 5 | 🔜 | Attention rollout & Grad-CAM |
| 6 | 🔜 | run_matrix.py, results/summary.csv |
