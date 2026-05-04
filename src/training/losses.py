"""Loss functions for classification."""
from __future__ import annotations

import torch.nn as nn


def build_loss(name: str = "ce", label_smoothing: float = 0.0) -> nn.Module:
    """Instantiate a classification loss.

    Args:
        name:             Loss name. Currently supports 'ce' (cross-entropy).
        label_smoothing:  Smoothing factor in [0, 1). 0.1 is the project default.

    Returns:
        Loss module. Accepts (logits [B, C], targets [B]) and returns scalar.

    Raises:
        ValueError: If `name` is not recognised.
    """
    if name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    raise ValueError(f"Unknown loss: {name!r}")
