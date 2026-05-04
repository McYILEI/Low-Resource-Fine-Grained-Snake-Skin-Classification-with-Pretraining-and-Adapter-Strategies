"""ViT attention rollout visualisation — implemented in Phase 5.

Reference: Abnar & Zuidema (2020) "Quantifying Attention Flow in Transformers".
Attention rollout recursively multiplies attention matrices across layers,
giving a single saliency map per input image.
"""
from __future__ import annotations


def attention_rollout(*args, **kwargs):
    """Compute and save attention rollout heatmaps. Implemented in Phase 5."""
    raise NotImplementedError("Attention rollout is implemented in Phase 5.")
