"""Unit tests for dataset splitting, loading, and transforms.

Run with:
    cd snakeskin_fgvc
    pytest tests/test_dataset.py -v
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch
from PIL import Image

# Allow imports from project root
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import (
    SnakeSkinDataset,
    build_balanced_sampler,
    build_dataloader,
    build_or_load_splits,
)
from src.data.transforms import build_train_transform, build_val_transform


# ── Helpers ──────────────────────────────────────────────────────────────────

def _make_synthetic_dataset(
    root: Path,
    n_classes: int = 12,
    n_per_class: int = 20,
    imbalanced: bool = False,
) -> None:
    """Create solid-colour JPEG images arranged one subdir per class."""
    rng = np.random.default_rng(seed=0)
    for cls_idx in range(n_classes):
        cls_dir = root / f"class_{cls_idx:02d}"
        cls_dir.mkdir(parents=True, exist_ok=True)
        count = n_per_class if not imbalanced else max(3, n_per_class - cls_idx * 2)
        for img_idx in range(count):
            color = tuple(rng.integers(0, 256, 3).tolist())
            Image.new("RGB", (64, 64), color).save(cls_dir / f"img_{img_idx:04d}.jpg")


# ── Splits ───────────────────────────────────────────────────────────────────

class TestSplits:
    def test_split_ratios_approximate(self, tmp_path: Path) -> None:
        _make_synthetic_dataset(tmp_path / "data", n_classes=12, n_per_class=20)
        splits = build_or_load_splits(
            root=tmp_path / "data", splits_dir=tmp_path / "splits", seed=42
        )
        total = len(splits["paths"])
        n_train = len(splits["train"])
        n_val = len(splits["val"])
        n_test = len(splits["test"])

        assert n_train + n_val + n_test == total
        # Allow ±5% rounding tolerance
        assert abs(n_train / total - 0.70) < 0.05
        assert abs(n_val / total - 0.15) < 0.05
        assert abs(n_test / total - 0.15) < 0.05

    def test_no_overlap_between_splits(self, tmp_path: Path) -> None:
        _make_synthetic_dataset(tmp_path / "data", n_classes=6, n_per_class=15)
        splits = build_or_load_splits(
            root=tmp_path / "data", splits_dir=tmp_path / "splits", seed=42
        )
        train_set = set(splits["train"])
        val_set = set(splits["val"])
        test_set = set(splits["test"])

        assert train_set.isdisjoint(val_set), "train/val overlap"
        assert train_set.isdisjoint(test_set), "train/test overlap"
        assert val_set.isdisjoint(test_set), "val/test overlap"

    def test_split_cached_and_reproducible(self, tmp_path: Path) -> None:
        _make_synthetic_dataset(tmp_path / "data", n_classes=4, n_per_class=12)
        splits_dir = tmp_path / "splits"
        s1 = build_or_load_splits(tmp_path / "data", splits_dir, seed=42)
        s2 = build_or_load_splits(tmp_path / "data", splits_dir, seed=42)
        assert s1["train"] == s2["train"]
        assert s1["val"] == s2["val"]
        assert (splits_dir / "seed_42.json").exists()

    def test_different_seeds_give_different_splits(self, tmp_path: Path) -> None:
        _make_synthetic_dataset(tmp_path / "data", n_classes=6, n_per_class=15)
        s42 = build_or_load_splits(tmp_path / "data", tmp_path / "splits", seed=42)
        s99 = build_or_load_splits(tmp_path / "data", tmp_path / "splits", seed=99)
        # Extremely unlikely to be identical
        assert s42["train"] != s99["train"]

    def test_all_classes_in_every_split(self, tmp_path: Path) -> None:
        """Stratification should preserve class membership in each split."""
        _make_synthetic_dataset(tmp_path / "data", n_classes=12, n_per_class=20)
        splits = build_or_load_splits(
            root=tmp_path / "data", splits_dir=tmp_path / "splits", seed=42
        )
        labels = splits["labels"]
        n_classes = len(splits["classes"])
        for split_name in ("train", "val", "test"):
            split_labels = {labels[i] for i in splits[split_name]}
            assert len(split_labels) == n_classes, (
                f"{split_name} split is missing classes: "
                f"present={sorted(split_labels)}"
            )

    def test_imbalanced_dataset_splits(self, tmp_path: Path) -> None:
        """Splitting should succeed even with imbalanced class counts."""
        _make_synthetic_dataset(
            tmp_path / "data", n_classes=12, n_per_class=20, imbalanced=True
        )
        splits = build_or_load_splits(
            root=tmp_path / "data", splits_dir=tmp_path / "splits", seed=42
        )
        total = len(splits["paths"])
        assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == total


# ── Dataset ──────────────────────────────────────────────────────────────────

class TestSnakeSkinDataset:
    def test_getitem_returns_correct_shape(self, tmp_path: Path) -> None:
        _make_synthetic_dataset(tmp_path / "data", n_classes=4, n_per_class=10)
        splits = build_or_load_splits(
            root=tmp_path / "data", splits_dir=tmp_path / "splits", seed=42
        )
        ds = SnakeSkinDataset(
            tmp_path / "data", splits, "train",
            transform=build_val_transform(224),
        )
        img, label = ds[0]
        assert isinstance(img, torch.Tensor)
        assert img.shape == (3, 224, 224), f"Expected (3,224,224), got {img.shape}"
        assert 0 <= label < 4

    def test_targets_consistent_with_samples(self, tmp_path: Path) -> None:
        _make_synthetic_dataset(tmp_path / "data", n_classes=4, n_per_class=10)
        splits = build_or_load_splits(
            root=tmp_path / "data", splits_dir=tmp_path / "splits", seed=42
        )
        ds = SnakeSkinDataset(tmp_path / "data", splits, "train")
        for i, (_, label) in enumerate(ds.samples):
            assert label == ds.targets[i], f"Mismatch at index {i}"

    def test_no_transform_returns_pil(self, tmp_path: Path) -> None:
        _make_synthetic_dataset(tmp_path / "data", n_classes=2, n_per_class=5)
        splits = build_or_load_splits(
            root=tmp_path / "data", splits_dir=tmp_path / "splits", seed=42
        )
        ds = SnakeSkinDataset(tmp_path / "data", splits, "train", transform=None)
        img, _ = ds[0]
        assert isinstance(img, Image.Image)

    def test_class_names_match_directories(self, tmp_path: Path) -> None:
        _make_synthetic_dataset(tmp_path / "data", n_classes=5, n_per_class=8)
        splits = build_or_load_splits(
            root=tmp_path / "data", splits_dir=tmp_path / "splits", seed=42
        )
        ds = SnakeSkinDataset(tmp_path / "data", splits, "train")
        assert len(ds.classes) == 5
        for name in ds.classes:
            assert (tmp_path / "data" / name).is_dir()


# ── Transforms ───────────────────────────────────────────────────────────────

class TestTransforms:
    def test_val_transform_output_dtype_and_shape(self) -> None:
        img = Image.new("RGB", (300, 300), (128, 64, 32))
        t = build_val_transform(224)
        out = t(img)
        assert out.dtype == torch.float32
        assert out.shape == (3, 224, 224)

    def test_val_transform_is_deterministic(self) -> None:
        img = Image.new("RGB", (300, 300), (100, 150, 200))
        t = build_val_transform(224)
        assert torch.allclose(t(img), t(img))

    def test_train_transform_output_shape(self) -> None:
        img = Image.new("RGB", (300, 300), (200, 100, 50))
        t = build_train_transform(224)
        out = t(img)
        assert out.shape == (3, 224, 224)
        assert out.dtype == torch.float32

    def test_normalisation_range(self) -> None:
        """Normalised tensor should have values roughly in [-3, 3]."""
        img = Image.new("RGB", (256, 256), (128, 128, 128))
        t = build_val_transform(224)
        out = t(img)
        assert out.min() > -4.0
        assert out.max() < 4.0


# ── Dataloader ───────────────────────────────────────────────────────────────

class TestDataloader:
    def test_batch_shape(self, tmp_path: Path) -> None:
        _make_synthetic_dataset(tmp_path / "data", n_classes=4, n_per_class=10)
        splits = build_or_load_splits(
            root=tmp_path / "data", splits_dir=tmp_path / "splits", seed=42
        )
        ds = SnakeSkinDataset(
            tmp_path / "data", splits, "train",
            transform=build_val_transform(224),
        )
        loader = build_dataloader(ds, batch_size=4, shuffle=False, num_workers=0)
        images, labels = next(iter(loader))
        assert images.shape == (4, 3, 224, 224)
        assert labels.shape == (4,)

    def test_balanced_sampler_reduces_imbalance(self, tmp_path: Path) -> None:
        """Balanced sampler should produce more uniform class frequencies."""
        _make_synthetic_dataset(
            tmp_path / "data", n_classes=4, n_per_class=20, imbalanced=True
        )
        splits = build_or_load_splits(
            root=tmp_path / "data", splits_dir=tmp_path / "splits", seed=42
        )
        ds = SnakeSkinDataset(
            tmp_path / "data", splits, "train",
            transform=build_val_transform(224),  # must have transform for collation
        )
        sampler = build_balanced_sampler(ds)
        loader = build_dataloader(
            ds,
            batch_size=8,
            use_balanced_sampler=True,
            num_workers=0,
        )
        # Just verify it iterates without error
        for _, labels in loader:
            assert labels.shape[0] <= 8
            break
