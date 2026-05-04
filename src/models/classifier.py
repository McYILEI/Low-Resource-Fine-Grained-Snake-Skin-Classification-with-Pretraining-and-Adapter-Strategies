"""Classifier combining a backbone with an adapter strategy and a linear head."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from .backbones import FeatureOutput


class LinearProbeClassifier(nn.Module):
    """Frozen backbone + single linear classification head.

    The backbone runs inside `torch.no_grad()` for memory efficiency.
    Only the linear head is updated during training.

    Args:
        backbone:    Any backbone with `embed_dim` and `forward_features()`.
        num_classes: Number of output classes.
    """

    def __init__(self, backbone: nn.Module, num_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embed_dim, num_classes)

        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feats: FeatureOutput = self.backbone.forward_features(x)
        return self.head(feats.cls_token)


class FullFTClassifier(nn.Module):
    """Fully trainable backbone + linear classification head.

    Args:
        backbone:    Any backbone with `embed_dim` and `forward_features()`.
        num_classes: Number of output classes.
    """

    def __init__(self, backbone: nn.Module, num_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats: FeatureOutput = self.backbone.forward_features(x)
        return self.head(feats.cls_token)


class PEFTClassifier(nn.Module):
    """PEFT-adapted backbone (LoRA or DoRA) + linear classification head.

    The backbone has already been wrapped by apply_lora() or apply_dora()
    before being passed here. Only LoRA/DoRA matrices and the head are trained.

    Args:
        backbone:    Backbone already wrapped with apply_lora() or apply_dora().
        num_classes: Number of output classes.
    """

    def __init__(self, backbone: nn.Module, num_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats: FeatureOutput = self.backbone.forward_features(x)
        return self.head(feats.cls_token)


class VPTClassifier(nn.Module):
    """VPT-adapted backbone + linear classification head.

    The backbone has already been patched by apply_vpt() before being passed
    here. Only the prompt tokens (backbone._vpt_prompts) and the head are
    trained; all original backbone weights remain frozen.

    Args:
        backbone:    Backbone already patched with apply_vpt().
        num_classes: Number of output classes.
    """

    def __init__(self, backbone: nn.Module, num_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats: FeatureOutput = self.backbone.forward_features(x)
        return self.head(feats.cls_token)


def count_trainable_params(model: nn.Module) -> Dict[str, object]:
    """Report total, trainable, and trainable-fraction parameter counts.

    Args:
        model: Any nn.Module.

    Returns:
        Dict with keys 'total' (int), 'trainable' (int), 'trainable_pct' (float).
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "trainable_pct": 100.0 * trainable / max(total, 1),
    }


def build_classifier(backbone: nn.Module, num_classes: int, adapter_cfg) -> nn.Module:
    """Instantiate a full classifier for the given adapter strategy.

    Applies the adapter in-place to the backbone, then wraps it with the
    appropriate classifier head class.

    Args:
        backbone:    Pretrained backbone (IN1kViT, DINOv2ViT, BioCLIPViT).
        num_classes: Number of output classes.
        adapter_cfg: Hydra OmegaConf node OR plain string name.
                     If a string, defaults are used for adapter hyperparams.

    Returns:
        Classifier module ready for training. Call count_trainable_params()
        immediately after to log the trainable-parameter percentage.

    Raises:
        ValueError: If adapter_name is not recognised.
    """
    # Accept either an OmegaConf config node or a plain string
    if isinstance(adapter_cfg, str):
        adapter_name = adapter_cfg
        _cfg = {}
    else:
        adapter_name = adapter_cfg.name
        _cfg = adapter_cfg

    if adapter_name == "linear":
        return LinearProbeClassifier(backbone, num_classes)

    if adapter_name == "full":
        return FullFTClassifier(backbone, num_classes)

    if adapter_name == "lora":
        from .adapters.lora import apply_lora
        apply_lora(
            backbone,
            rank=_cfg.get("rank", 8),
            alpha=_cfg.get("alpha", 16),
            dropout=_cfg.get("dropout", 0.0),
            target_modules=list(_cfg.get("target_modules", [])) or None,
        )
        return PEFTClassifier(backbone, num_classes)

    if adapter_name == "dora":
        from .adapters.lora import apply_dora
        apply_dora(
            backbone,
            rank=_cfg.get("rank", 8),
            alpha=_cfg.get("alpha", 16),
            dropout=_cfg.get("dropout", 0.0),
            target_modules=list(_cfg.get("target_modules", [])) or None,
        )
        return PEFTClassifier(backbone, num_classes)

    if adapter_name == "vpt":
        from .adapters.vpt import apply_vpt
        apply_vpt(
            backbone,
            prompt_length=_cfg.get("prompt_length", 10),
            num_layers=_cfg.get("num_layers", 12),
        )
        return VPTClassifier(backbone, num_classes)

    raise ValueError(
        f"Unknown adapter: {adapter_name!r}. "
        f"Choose from 'linear', 'full', 'lora', 'dora', 'vpt'."
    )
