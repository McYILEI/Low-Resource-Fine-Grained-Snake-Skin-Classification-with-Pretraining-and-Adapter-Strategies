"""Unified backbone interface exposing forward_features() → FeatureOutput.

All three backbones return the same FeatureOutput so that adapters and
classifiers are completely backbone-agnostic.

Backbone            | Pretraining          | patch_size | embed_dim | norm
--------------------|----------------------|------------|-----------|----------
IN1kViT (ViT-B/16)  | ImageNet-1k superv.  | 16         | 768       | imagenet
DINOv2ViT (ViT-B/14)| DINOv2 self-superv.  | 14         | 768       | imagenet
BioCLIPViT (ViT-B/16)| TreeOfLife-10M CLIP | 16         | 768*      | clip

* Pre-projection hidden size. BioCLIP projects 768 → 512 for contrastive
  training; we stop before the projection to keep 768-D and remain
  comparable across backbones.

Loading notes
-------------
DINOv2  : torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
          Downloads ~330 MB on first call; cached in ~/.cache/torch/hub.
          Positional embeddings are interpolated automatically for non-native
          resolutions (training: 518×518, we use: 224×224).

BioCLIP : open_clip.create_model_and_transforms('hf-hub:imageomics/bioclip')
          Requires open-clip-torch>=2.20.0.
          Uses VisionTransformer.forward_features() to get pre-projection
          tokens. Verified against open_clip 2.20–2.24.
          ⚠ Run `python scripts/verify_bioclip.py` to confirm your
          open_clip version exposes this interface correctly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

try:
    import timm
except ImportError:
    timm = None  # type: ignore


@dataclass
class FeatureOutput:
    """Container for backbone feature outputs.

    Attributes:
        cls_token:    Global [CLS] representation, shape [B, D].
        patch_tokens: Per-patch representations, shape [B, N, D].
        embed_dim:    Feature dimension D (identical across all backbones: 768).
    """

    cls_token: torch.Tensor
    patch_tokens: torch.Tensor
    embed_dim: int


# ── IN-1k ViT ────────────────────────────────────────────────────────────────

class IN1kViT(nn.Module):
    """ViT-B/16 pretrained on ImageNet-1k (supervised), loaded via timm.

    Args:
        model_name: timm model identifier (default 'vit_base_patch16_224').
        pretrained:  Load ImageNet-1k weights. Set False for testing.
    """

    def __init__(
        self,
        model_name: str = "vit_base_patch16_224",
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if timm is None:
            raise ImportError("timm is required: pip install timm>=0.9.12")

        # global_pool="" disables pooling so forward_features returns
        # the full [B, N+1, D] token sequence including the CLS token.
        self._model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
        )
        self.embed_dim: int = self._model.embed_dim
        self.patch_size: int = 16

    def forward_features(self, x: torch.Tensor) -> FeatureOutput:
        """Extract CLS token and patch tokens.

        Args:
            x: Input images [B, 3, 224, 224].

        Returns:
            FeatureOutput with cls_token [B, 768] and patch_tokens [B, 196, 768].
        """
        tokens = self._model.forward_features(x)  # [B, 197, 768]
        return FeatureOutput(
            cls_token=tokens[:, 0],
            patch_tokens=tokens[:, 1:],
            embed_dim=self.embed_dim,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x).cls_token


# ── DINOv2 ───────────────────────────────────────────────────────────────────

class DINOv2ViT(nn.Module):
    """DINOv2 ViT-B/14, loaded from torch.hub (facebookresearch/dinov2).

    DINOv2 was trained with self-supervised DINO+iBOT objectives on a curated
    LVD-142M dataset. Positional embeddings are bicubically interpolated when
    the input size differs from the native training resolution (518×518).
    At 224×224 input: patch_size=14 → 16×16 = 256 patch tokens.

    Args:
        pretrained: Load official DINOv2 weights. Set False for shape testing
                    without downloading (~330 MB).
        force_reload: Force torch.hub to re-download even if cached.
    """

    def __init__(
        self,
        pretrained: bool = True,
        force_reload: bool = False,
    ) -> None:
        super().__init__()
        self._model = torch.hub.load(
            "facebookresearch/dinov2",
            "dinov2_vitb14",
            pretrained=pretrained,
            force_reload=force_reload,
        )
        self.embed_dim: int = 768
        self.patch_size: int = 14

    def forward_features(self, x: torch.Tensor) -> FeatureOutput:
        """Extract CLS token and patch tokens via DINOv2's forward_features.

        DINOv2's forward_features returns a dict:
            x_norm_clstoken:    [B, 768]  — layer-normed CLS token
            x_norm_patchtokens: [B, N, 768] — layer-normed patch tokens

        Args:
            x: Input images [B, 3, H, W]. H=W=224 recommended.

        Returns:
            FeatureOutput with cls_token [B, 768] and patch_tokens [B, 256, 768]
            for 224×224 input.
        """
        out = self._model.forward_features(x)
        return FeatureOutput(
            cls_token=out["x_norm_clstoken"],
            patch_tokens=out["x_norm_patchtokens"],
            embed_dim=self.embed_dim,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x).cls_token


# ── BioCLIP ──────────────────────────────────────────────────────────────────

class BioCLIPViT(nn.Module):
    """BioCLIP ViT-B/16, loaded from imageomics/bioclip via open_clip.

    BioCLIP is a CLIP-style model trained on TreeOfLife-10M, a dataset of
    ~10 M biological specimen images spanning 450k+ species. It is relevant
    here because snake skin products are derived from species-level subjects.

    Architecture: OpenCLIP ViT-B/16 with a 768-D transformer and a 768→512
    projection head used during contrastive training.

    Feature extraction strategy (open_clip 3.x compatible)
    -------------------------------------------------------
    open_clip 3.x removed `forward_features()`. Instead we:
      1. Set visual.proj = None   — disables the 768→512 linear projection.
      2. Set visual.output_tokens = True — makes forward() return
         (cls_token [B,768], patch_tokens [B,N,768]) instead of just the CLS.
    Both outputs are then in the same 768-D pre-projection space, consistent
    with IN1kViT and DINOv2ViT. The projection was trained for CLIP's
    contrastive objective; removing it preserves spatial information for
    fine-grained classification.

    Verified against open_clip 3.3.0 (the version found on this machine).

    Args:
        model_id:   HuggingFace hub identifier (default 'imageomics/bioclip').
        pretrained: Load BioCLIP weights. Set False for shape testing.
    """

    def __init__(
        self,
        model_id: str = "imageomics/bioclip",
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        try:
            import open_clip
        except ImportError:
            raise ImportError(
                "open-clip-torch is required for BioCLIP: "
                "pip install open-clip-torch>=2.20.0"
            )

        if pretrained:
            model, _, _ = open_clip.create_model_and_transforms(
                f"hf-hub:{model_id}"
            )
        else:
            # Random-init ViT-B-16 for shape testing — no download needed
            model, _, _ = open_clip.create_model_and_transforms(
                "ViT-B-16", pretrained=None
            )

        self._visual = model.visual

        # embed_dim = pre-projection hidden size, inferred from ln_post's shape
        self.embed_dim: int = self._visual.ln_post.normalized_shape[0]  # 768
        self.patch_size: int = 16

        # Disable the 768→512 projection so forward() returns 768-D features.
        # This must happen BEFORE output_tokens is set.
        self._visual.proj = None

        # With output_tokens=True, forward(x) returns (cls [B,768], patches [B,N,768]).
        self._visual.output_tokens = True

        # We only need the visual encoder; release the text encoder
        del model

    def forward_features(self, x: torch.Tensor) -> FeatureOutput:
        """Extract pre-projection CLS token and patch tokens.

        Calls visual.forward(x) with proj=None and output_tokens=True, which
        returns (cls_token [B, 768], patch_tokens [B, N, 768]) — both in the
        pre-projection 768-D space.

        Args:
            x: Input images [B, 3, 224, 224], normalised with CLIP statistics.

        Returns:
            FeatureOutput with cls_token [B, 768] and patch_tokens [B, 196, 768].
        """
        cls_token, patch_tokens = self._visual(x)
        return FeatureOutput(
            cls_token=cls_token,
            patch_tokens=patch_tokens,
            embed_dim=self.embed_dim,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x).cls_token


# ── Factory ──────────────────────────────────────────────────────────────────

_BACKBONE_REGISTRY = {
    "in1k_vit": IN1kViT,
    "dinov2_vitb14": DINOv2ViT,
    "bioclip": BioCLIPViT,
}


def build_backbone(cfg) -> nn.Module:
    """Instantiate a backbone from a Hydra backbone config node.

    Args:
        cfg: OmegaConf node with at minimum a `name` field.

    Returns:
        Backbone nn.Module with `embed_dim` attribute and `forward_features()`.

    Raises:
        ValueError: If `cfg.name` is not registered.
    """
    name = cfg.name
    if name not in _BACKBONE_REGISTRY:
        raise ValueError(
            f"Unknown backbone: {name!r}. Choose from {list(_BACKBONE_REGISTRY)}"
        )

    if name == "in1k_vit":
        return IN1kViT(
            model_name=cfg.get("model_name", "vit_base_patch16_224"),
            pretrained=cfg.get("pretrained", True),
        )
    if name == "dinov2_vitb14":
        return DINOv2ViT(
            pretrained=cfg.get("pretrained", True),
        )
    if name == "bioclip":
        return BioCLIPViT(
            model_id=cfg.get("model_id", "imageomics/bioclip"),
            pretrained=cfg.get("pretrained", True),
        )
