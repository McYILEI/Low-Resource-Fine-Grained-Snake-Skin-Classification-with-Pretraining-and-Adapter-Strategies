"""Albumentations-based augmentation pipelines for train/val/test.

Each backbone was pretrained with different pixel normalisation statistics:
- IN-1k ViT and DINOv2: ImageNet mean/std
- BioCLIP (OpenCLIP ViT-B/16): OpenAI CLIP mean/std

Pass normalization='clip' when building transforms for BioCLIP.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

# ImageNet statistics — ViT-B/16 IN-1k and DINOv2
IMAGENET_MEAN: Tuple[float, ...] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, ...] = (0.229, 0.224, 0.225)

# OpenAI CLIP statistics — BioCLIP (OpenCLIP ViT-B/16)
CLIP_MEAN: Tuple[float, ...] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: Tuple[float, ...] = (0.26862954, 0.26130258, 0.27577711)


def _get_norm_stats(normalization: str) -> Tuple[Tuple, Tuple]:
    if normalization == "clip":
        return CLIP_MEAN, CLIP_STD
    if normalization == "imagenet":
        return IMAGENET_MEAN, IMAGENET_STD
    raise ValueError(
        f"Unknown normalization: {normalization!r}. Choose 'imagenet' or 'clip'."
    )


class PilToAlbumentations:
    """Adapter: PIL Image → albumentations pipeline → CHW float32 Tensor.

    Args:
        pipeline: Composed albumentations transform ending with ToTensorV2.
    """

    def __init__(self, pipeline: A.Compose) -> None:
        self.pipeline = pipeline

    def __call__(self, img: Image.Image):
        arr = np.array(img)
        return self.pipeline(image=arr)["image"]

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.pipeline})"


def build_train_transform(
    image_size: int = 224,
    normalization: str = "imagenet",
) -> PilToAlbumentations:
    """Strong augmentation pipeline for training.

    Augmentations chosen for texture-sensitive fine-grained classification:
    - RandomResizedCrop: preserves local scale variation in product shots.
    - ColorJitter: handles lighting variation across product photography.
    - GaussianBlur: mimics motion/focus blur.
    - Rare ToGray (p=0.02): discourages colour-only shortcuts; snake skin
      discrimination is primarily textural.

    Args:
        image_size:    Target spatial resolution (default 224).
        normalization: 'imagenet' (ViT IN-1k, DINOv2) or 'clip' (BioCLIP).

    Returns:
        Transform callable that accepts a PIL Image and returns a float32 Tensor.
    """
    mean, std = _get_norm_stats(normalization)
    pipeline = A.Compose([
        A.RandomResizedCrop(size=(image_size, image_size), scale=(0.5, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=0.8),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        A.ToGray(p=0.02),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])
    return PilToAlbumentations(pipeline)


def build_val_transform(
    image_size: int = 224,
    normalization: str = "imagenet",
) -> PilToAlbumentations:
    """Deterministic centre-crop pipeline for validation and test.

    Follows the standard ImageNet eval protocol: resize shorter side to
    int(image_size * 256/224), then centre-crop to image_size × image_size.

    Args:
        image_size:    Target spatial resolution (default 224).
        normalization: 'imagenet' (ViT IN-1k, DINOv2) or 'clip' (BioCLIP).

    Returns:
        Transform callable that accepts a PIL Image and returns a float32 Tensor.
    """
    mean, std = _get_norm_stats(normalization)
    resize_to = int(image_size * 256 / 224)
    pipeline = A.Compose([
        A.Resize(height=resize_to, width=resize_to),
        A.CenterCrop(height=image_size, width=image_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])
    return PilToAlbumentations(pipeline)


def normalization_for_backbone(backbone_name: str) -> str:
    """Return the correct normalization key for a given backbone.

    Args:
        backbone_name: Value of cfg.backbone.name.

    Returns:
        'clip' for BioCLIP, 'imagenet' for all others.
    """
    return "clip" if backbone_name == "bioclip" else "imagenet"
