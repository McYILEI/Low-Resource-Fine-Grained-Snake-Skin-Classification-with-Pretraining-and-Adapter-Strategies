"""Snake skin product dataset with stratified splitting and balanced sampling."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def _discover_samples(
    root: Path,
) -> Tuple[List[str], List[int], List[str], Dict[str, int]]:
    """Scan root for class subdirectories and collect image paths.

    Args:
        root: Dataset root with one subdirectory per class.

    Returns:
        Tuple of (rel_paths, labels, classes, class_to_idx).
    """
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    if not classes:
        raise ValueError(f"No class subdirectories found in {root}")

    class_to_idx = {c: i for i, c in enumerate(classes)}
    rel_paths: List[str] = []
    labels: List[int] = []

    for cls in classes:
        for img_path in (root / cls).iterdir():
            if img_path.suffix.lower() in IMAGE_EXTENSIONS:
                rel_paths.append(str(img_path.relative_to(root)))
                labels.append(class_to_idx[cls])

    if not rel_paths:
        raise ValueError(f"No images found under {root}")

    return rel_paths, labels, classes, class_to_idx


def build_or_load_splits(
    root: Path,
    splits_dir: Path,
    seed: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Dict:
    """Build (or load cached) stratified train/val/test splits.

    Split indices are persisted to `splits_dir/seed_{seed}.json` so that
    re-running with the same seed reproduces the exact same partition.

    Args:
        root:        Dataset root (`data/snakeskin/`).
        splits_dir:  Where to save/load split JSON files.
        seed:        Random seed for reproducibility.
        train_ratio: Fraction of data for training (default 0.70).
        val_ratio:   Fraction of data for validation (default 0.15).
                     test_ratio is implicitly 1 - train_ratio - val_ratio.

    Returns:
        Dict with keys: train, val, test (index lists), paths, labels,
        classes, class_to_idx.
    """
    split_file = splits_dir / f"seed_{seed}.json"

    if split_file.exists():
        with open(split_file) as f:
            return json.load(f)

    rel_paths, labels, classes, class_to_idx = _discover_samples(root)
    indices = list(range(len(rel_paths)))

    # First split: train vs (val + test)
    train_idx, valtest_idx = train_test_split(
        indices,
        test_size=round(1.0 - train_ratio, 10),
        stratify=labels,
        random_state=seed,
    )

    # Second split: val vs test from the valtest pool
    # test_of_valtest = test_ratio / (1 - train_ratio)
    test_ratio = 1.0 - train_ratio - val_ratio
    test_of_valtest = test_ratio / (1.0 - train_ratio)

    valtest_labels = [labels[i] for i in valtest_idx]
    try:
        val_idx, test_idx = train_test_split(
            valtest_idx,
            test_size=round(test_of_valtest, 10),
            stratify=valtest_labels,
            random_state=seed,
        )
    except ValueError:
        # Fallback to non-stratified if any class has < 2 samples in valtest
        val_idx, test_idx = train_test_split(
            valtest_idx,
            test_size=round(test_of_valtest, 10),
            random_state=seed,
        )

    splits = {
        "train": [int(i) for i in train_idx],
        "val": [int(i) for i in val_idx],
        "test": [int(i) for i in test_idx],
        "paths": rel_paths,
        "labels": labels,
        "classes": classes,
        "class_to_idx": class_to_idx,
    }

    splits_dir.mkdir(parents=True, exist_ok=True)
    with open(split_file, "w") as f:
        json.dump(splits, f, indent=2)

    return splits


class SnakeSkinDataset(Dataset):
    """Image dataset for a single split of the snake skin product data.

    Args:
        root:       Path to `data/snakeskin/` with one subdir per class.
        split_data: Dict returned by `build_or_load_splits`.
        split:      One of 'train', 'val', 'test'.
        transform:  Callable that takes a PIL Image and returns a Tensor.
    """

    def __init__(
        self,
        root: Path,
        split_data: Dict,
        split: str,
        transform: Optional[Callable] = None,
    ) -> None:
        assert split in ("train", "val", "test"), f"Invalid split: {split!r}"
        self.root = root
        self.transform = transform
        self.classes: List[str] = split_data["classes"]
        self.class_to_idx: Dict[str, int] = split_data["class_to_idx"]

        indices = split_data[split]
        all_paths = split_data["paths"]
        all_labels = split_data["labels"]

        self.samples: List[Tuple[str, int]] = [
            (all_paths[i], all_labels[i]) for i in indices
        ]
        self.targets: List[int] = [all_labels[i] for i in indices]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Load image at `idx`, apply transform, return (tensor, label)."""
        rel_path, label = self.samples[idx]
        img = Image.open(self.root / rel_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def build_balanced_sampler(dataset: SnakeSkinDataset) -> WeightedRandomSampler:
    """Class-balanced sampler that compensates for label imbalance.

    Each class is sampled at equal expected frequency by assigning per-sample
    weights inversely proportional to class frequency.

    Args:
        dataset: A SnakeSkinDataset whose `.targets` attribute is populated.

    Returns:
        WeightedRandomSampler with replacement (same length as dataset).
    """
    class_counts = np.bincount(dataset.targets, minlength=len(dataset.classes))
    class_weights = 1.0 / np.maximum(class_counts, 1).astype(float)
    sample_weights = torch.tensor(
        [class_weights[t] for t in dataset.targets], dtype=torch.float32
    )
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(dataset),
        replacement=True,
    )


def build_dataloader(
    dataset: SnakeSkinDataset,
    batch_size: int,
    shuffle: bool = False,
    use_balanced_sampler: bool = False,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = False,
) -> DataLoader:
    """DataLoader factory with optional class-balanced sampling.

    Args:
        dataset:              The split dataset.
        batch_size:           Samples per batch.
        shuffle:              Randomise order each epoch (train only).
        use_balanced_sampler: Replace shuffle with class-balanced sampling.
        num_workers:          Dataloader worker processes.
        pin_memory:           Pin CPU memory for faster GPU transfer.
        drop_last:            Drop the last incomplete batch (train only).

    Returns:
        Configured DataLoader.
    """
    sampler = None
    if use_balanced_sampler:
        sampler = build_balanced_sampler(dataset)
        shuffle = False  # mutually exclusive with sampler

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )
