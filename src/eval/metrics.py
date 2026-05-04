"""Evaluation metrics: Top-1 accuracy, macro-F1, and per-class F1."""
from __future__ import annotations

from typing import Dict, List

import torch
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score


def build_metrics(num_classes: int, device: torch.device) -> MetricCollection:
    """Build the standard torchmetrics collection for this project.

    Metrics:
        top1:         Top-1 accuracy (micro-averaged over all samples).
        macro_f1:     Macro-averaged F1 (unweighted mean over classes).
        per_class_f1: Per-class F1, shape [num_classes].

    Args:
        num_classes: Total number of output classes.
        device:      Device to place metric state tensors on.

    Returns:
        MetricCollection moved to `device`. Call `.update(logits, labels)` and
        `.compute()` to get results; `.reset()` between epochs.
    """
    return MetricCollection(
        {
            "top1": MulticlassAccuracy(num_classes=num_classes, average="micro"),
            "macro_f1": MulticlassF1Score(num_classes=num_classes, average="macro"),
            "per_class_f1": MulticlassF1Score(num_classes=num_classes, average="none"),
        }
    ).to(device)


def format_metrics(computed: Dict, class_names: List[str]) -> Dict:
    """Convert raw torchmetrics output to a JSON-serialisable dict.

    Args:
        computed:     Dict returned by MetricCollection.compute().
        class_names:  Ordered list of class name strings.

    Returns:
        Dict with scalar floats for top1/macro_f1 and a nested dict for
        per_class_f1 keyed by class name.
    """
    result: Dict = {}
    for k, v in computed.items():
        if k == "per_class_f1":
            result[k] = {class_names[i]: float(v[i]) for i in range(len(class_names))}
        else:
            result[k] = float(v)
    return result
