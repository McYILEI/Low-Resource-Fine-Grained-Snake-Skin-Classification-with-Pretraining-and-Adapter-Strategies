"""Learning-rate schedulers: cosine annealing with linear warmup."""
from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def build_cosine_with_warmup(
    optimizer: Optimizer,
    warmup_epochs: int,
    total_epochs: int,
    min_lr_ratio: float = 0.0,
) -> LambdaLR:
    """Cosine annealing schedule with linear warmup, stepped per epoch.

    During warmup (epochs 0 … warmup_epochs-1):
        lr = base_lr * (epoch + 1) / warmup_epochs

    After warmup:
        lr = base_lr * [min_lr_ratio + (1 - min_lr_ratio) * 0.5 *
             (1 + cos(π * progress))]

    where progress ∈ [0, 1] over the post-warmup epochs.

    Args:
        optimizer:      The wrapped AdamW (or any) optimizer.
        warmup_epochs:  Number of linear warmup epochs.
        total_epochs:   Total training epochs including warmup.
        min_lr_ratio:   Final LR as a fraction of base LR (default 0 = decay to 0).

    Returns:
        LambdaLR scheduler. Call `.step()` once after each epoch.
    """
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / max(warmup_epochs, 1)
        post = epoch - warmup_epochs
        total_post = max(total_epochs - warmup_epochs, 1)
        progress = post / total_post
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)
