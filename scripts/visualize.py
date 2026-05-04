"""Attention rollout and Grad-CAM visualisation script — implemented in Phase 5.

For each class, selects the top-3 correctly classified and top-2 misclassified
validation images, then saves attention rollout heatmaps to
runs/{exp_name}/viz/.

Usage (Phase 5):
    python scripts/visualize.py runs/in1k_vit_linear_seed42/best.pt
"""
from __future__ import annotations


def main():
    raise NotImplementedError(
        "visualize.py is implemented in Phase 5. "
        "Train a model first with scripts/train.py."
    )


if __name__ == "__main__":
    main()
