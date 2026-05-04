"""Confusion matrix visualisation using seaborn + matplotlib."""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: List[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
    normalize: bool = True,
) -> None:
    """Plot and save a normalised confusion matrix heatmap.

    Args:
        y_true:       Ground-truth integer class labels.
        y_pred:       Predicted integer class labels.
        class_names:  Ordered list of class name strings.
        output_path:  File path to save the figure (PNG).
        title:        Figure title.
        normalize:    If True, show row-normalised recall values; else raw counts.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.metrics import confusion_matrix
    except ImportError as exc:
        raise ImportError(
            "plot_confusion_matrix requires matplotlib, seaborn, and scikit-learn."
        ) from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True).clip(min=1)
        cm_plot = cm.astype(float) / row_sums
        fmt, vmin, vmax = ".2f", 0.0, 1.0
    else:
        cm_plot, fmt, vmin, vmax = cm, "d", None, None

    n = len(class_names)
    fig_size = max(8, n * 0.75)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))

    sns.heatmap(
        cm_plot,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=vmin,
        vmax=vmax,
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
