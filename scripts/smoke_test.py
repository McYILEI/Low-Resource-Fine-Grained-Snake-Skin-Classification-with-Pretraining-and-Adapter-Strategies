"""Smoke test: load pretrained IN-1k ViT-B/16, linear probe, 1 epoch on synthetic data.

Verifies the full pipeline (data → transform → backbone → head → loss → backward)
without requiring real snakeskin images. Downloads pretrained weights (~330 MB on
first run).

Usage:
    cd snakeskin_fgvc
    python scripts/smoke_test.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from PIL import Image
from torch.optim import AdamW

from src.data.dataset import SnakeSkinDataset, build_dataloader, build_or_load_splits
from src.data.transforms import build_train_transform, build_val_transform
from src.models.backbones import IN1kViT
from src.models.classifier import LinearProbeClassifier, count_trainable_params
from src.training.losses import build_loss
from src.training.scheduler import build_cosine_with_warmup
from src.utils.seed import set_seed


NUM_CLASSES = 12
SAMPLES_PER_CLASS = 20
SEED = 42
BATCH_SIZE = 8


def _make_synthetic_dataset(root: Path) -> None:
    """Write solid-colour JPEG images — one subdirectory per class."""
    rng = np.random.default_rng(0)
    for cls_idx in range(NUM_CLASSES):
        cls_dir = root / f"class_{cls_idx:02d}"
        cls_dir.mkdir(parents=True, exist_ok=True)
        for img_idx in range(SAMPLES_PER_CLASS):
            color = tuple(rng.integers(0, 256, 3).tolist())
            Image.new("RGB", (64, 64), color).save(
                cls_dir / f"img_{img_idx:04d}.jpg"
            )


def run_smoke_test(pretrained: bool = True) -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[smoke] device={device}  pretrained={pretrained}")

    with tempfile.TemporaryDirectory() as tmp:
        data_root = Path(tmp) / "snakeskin"
        splits_dir = Path(tmp) / "splits"
        _make_synthetic_dataset(data_root)

        splits = build_or_load_splits(
            root=data_root, splits_dir=splits_dir, seed=SEED
        )
        class_names = splits["classes"]
        print(
            f"[smoke] classes={len(class_names)} | "
            f"train={len(splits['train'])} val={len(splits['val'])}"
        )

        train_ds = SnakeSkinDataset(
            data_root, splits, "train", transform=build_train_transform(224)
        )
        val_ds = SnakeSkinDataset(
            data_root, splits, "val", transform=build_val_transform(224)
        )

        train_loader = build_dataloader(
            train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
        )
        val_loader = build_dataloader(
            val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
        )

        # Model
        backbone = IN1kViT(pretrained=pretrained)
        model = LinearProbeClassifier(backbone, num_classes=NUM_CLASSES).to(device)
        param_info = count_trainable_params(model)
        print(
            f"[smoke] trainable={param_info['trainable']:,} / "
            f"{param_info['total']:,} ({param_info['trainable_pct']:.2f}%)"
        )

        optimizer = AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3
        )
        scheduler = build_cosine_with_warmup(optimizer, warmup_epochs=0, total_epochs=1)
        criterion = build_loss("ce", label_smoothing=0.1).to(device)

        # ── 1 training epoch ─────────────────────────────────────────────────
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        print(f"[smoke] train_loss={total_loss / len(train_loader):.4f}")

        # ── Validation ───────────────────────────────────────────────────────
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                preds = model(images).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        print(f"[smoke] val_acc={correct/total:.4f}  ({correct}/{total} correct)")

    print("[smoke] PASSED — pipeline is functional.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Use random weights (faster, no download).",
    )
    args = parser.parse_args()
    run_smoke_test(pretrained=not args.no_pretrained)
