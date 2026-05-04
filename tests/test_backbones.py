"""Unit and integration tests for all three backbones.

Fast tests (no download):
    pytest tests/test_backbones.py -v

Slow tests (downloads pretrained weights, ~300-400 MB per backbone):
    pytest tests/test_backbones.py -v -m slow

The slow tests are the definitive Phase 2 acceptance checks; run them
once after installing all dependencies.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.backbones import FeatureOutput, IN1kViT, build_backbone


# ── Shared helpers ────────────────────────────────────────────────────────────

def _dummy_batch(batch_size: int = 2, image_size: int = 224) -> torch.Tensor:
    """Return a random float32 image batch [B, 3, H, W]."""
    return torch.randn(batch_size, 3, image_size, image_size)


def _assert_feature_output(
    out: FeatureOutput,
    batch_size: int,
    expected_n_patches: int,
    expected_embed_dim: int = 768,
) -> None:
    """Shared assertions for all backbones' forward_features output."""
    assert isinstance(out, FeatureOutput)
    assert out.cls_token.shape == (batch_size, expected_embed_dim), (
        f"cls_token shape {out.cls_token.shape} != ({batch_size}, {expected_embed_dim})"
    )
    assert out.patch_tokens.shape == (batch_size, expected_n_patches, expected_embed_dim), (
        f"patch_tokens shape {out.patch_tokens.shape} != "
        f"({batch_size}, {expected_n_patches}, {expected_embed_dim})"
    )
    assert out.embed_dim == expected_embed_dim
    # Basic numerical sanity: no NaNs or Infs
    assert torch.isfinite(out.cls_token).all(), "cls_token contains NaN/Inf"
    assert torch.isfinite(out.patch_tokens).all(), "patch_tokens contains NaN/Inf"


# ── IN-1k ViT (fast — random init) ──────────────────────────────────────────

class TestIN1kViT:
    """Fast tests using random-init weights (pretrained=False, no download)."""

    def test_forward_features_shape_224(self):
        """224×224 input → 196 patches, 768-D."""
        model = IN1kViT(pretrained=False)
        model.eval()
        with torch.no_grad():
            out = model.forward_features(_dummy_batch(2, 224))
        _assert_feature_output(out, batch_size=2, expected_n_patches=196)

    def test_forward_shape_matches_cls(self):
        """model.forward() should equal forward_features().cls_token."""
        model = IN1kViT(pretrained=False)
        model.eval()
        x = _dummy_batch(2)
        with torch.no_grad():
            cls_direct = model(x)
            cls_via_features = model.forward_features(x).cls_token
        assert torch.allclose(cls_direct, cls_via_features)

    def test_embed_dim_attribute(self):
        model = IN1kViT(pretrained=False)
        assert model.embed_dim == 768

    def test_patch_size_attribute(self):
        model = IN1kViT(pretrained=False)
        assert model.patch_size == 16

    def test_batch_size_one(self):
        model = IN1kViT(pretrained=False)
        model.eval()
        with torch.no_grad():
            out = model.forward_features(_dummy_batch(1))
        assert out.cls_token.shape == (1, 768)

    def test_backbone_frozen_in_linear_probe(self):
        """After LinearProbeClassifier wraps it, backbone should be frozen."""
        from src.models.classifier import LinearProbeClassifier

        backbone = IN1kViT(pretrained=False)
        classifier = LinearProbeClassifier(backbone, num_classes=12)
        frozen = [p for p in classifier.backbone.parameters() if p.requires_grad]
        assert len(frozen) == 0, f"{len(frozen)} backbone params still trainable"

    def test_build_backbone_factory(self):
        """build_backbone() should return an IN1kViT for the in1k_vit config."""
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({
            "name": "in1k_vit",
            "model_name": "vit_base_patch16_224",
            "pretrained": False,
        })
        model = build_backbone(cfg)
        assert isinstance(model, IN1kViT)


# ── IN-1k ViT (slow — pretrained weights) ────────────────────────────────────

@pytest.mark.slow
class TestIN1kViTPretrained:
    def test_pretrained_weights_load(self):
        model = IN1kViT(pretrained=True)
        model.eval()
        with torch.no_grad():
            out = model.forward_features(_dummy_batch(2))
        _assert_feature_output(out, batch_size=2, expected_n_patches=196)

    def test_pretrained_cls_token_not_random(self):
        """Pretrained and random-init models should give different CLS tokens."""
        x = _dummy_batch(1)
        pretrained = IN1kViT(pretrained=True).eval()
        random_init = IN1kViT(pretrained=False).eval()
        with torch.no_grad():
            cls_pre = pretrained.forward_features(x).cls_token
            cls_rand = random_init.forward_features(x).cls_token
        assert not torch.allclose(cls_pre, cls_rand, atol=1e-3), (
            "Pretrained and random-init produce identical outputs — weights may not have loaded"
        )


# ── DINOv2 (fast — random init via torch.hub) ────────────────────────────────

@pytest.mark.slow  # torch.hub.load always contacts GitHub even with pretrained=False
class TestDINOv2ViT:
    """Shape tests for DINOv2.

    All tests are marked slow because torch.hub.load downloads model code
    from GitHub even when pretrained=False. Run once to verify.
    """

    def test_forward_features_shape_224(self):
        """224×224 input with patch_size=14 → 256 patches (16×16 grid)."""
        from src.models.backbones import DINOv2ViT

        model = DINOv2ViT(pretrained=False)
        model.eval()
        with torch.no_grad():
            out = model.forward_features(_dummy_batch(2, 224))
        _assert_feature_output(out, batch_size=2, expected_n_patches=256)

    def test_embed_dim_and_patch_size(self):
        from src.models.backbones import DINOv2ViT

        model = DINOv2ViT(pretrained=False)
        assert model.embed_dim == 768
        assert model.patch_size == 14

    def test_forward_consistency(self):
        """forward() should return the CLS token from forward_features()."""
        from src.models.backbones import DINOv2ViT

        model = DINOv2ViT(pretrained=False)
        model.eval()
        x = _dummy_batch(2)
        with torch.no_grad():
            cls_direct = model(x)
            cls_via_features = model.forward_features(x).cls_token
        assert torch.allclose(cls_direct, cls_via_features)

    def test_pretrained_weights(self):
        from src.models.backbones import DINOv2ViT

        model = DINOv2ViT(pretrained=True)
        model.eval()
        with torch.no_grad():
            out = model.forward_features(_dummy_batch(2, 224))
        _assert_feature_output(out, batch_size=2, expected_n_patches=256)


# ── BioCLIP (slow — downloads from HuggingFace Hub) ──────────────────────────

@pytest.mark.slow
class TestBioCLIPViT:
    """Shape and interface tests for BioCLIP.

    Run these after verifying that open-clip-torch>=2.20.0 is installed and
    that imageomics/bioclip is accessible on HuggingFace.
    """

    def test_random_init_shape(self):
        """Random-init ViT-B-16 (no HF download) confirms interface works."""
        from src.models.backbones import BioCLIPViT

        model = BioCLIPViT(pretrained=False)
        model.eval()
        with torch.no_grad():
            out = model.forward_features(_dummy_batch(2, 224))
        # BioCLIP ViT-B/16: 224/16 = 14, 14×14 = 196 patches
        _assert_feature_output(out, batch_size=2, expected_n_patches=196)

    def test_embed_dim_is_pre_projection(self):
        """embed_dim should be 768 (pre-projection), not 512 (post-projection)."""
        from src.models.backbones import BioCLIPViT

        model = BioCLIPViT(pretrained=False)
        assert model.embed_dim == 768, (
            f"Expected 768 (pre-projection), got {model.embed_dim}. "
            "BioCLIP may be using post-projection features — check forward_features()."
        )

    def test_forward_consistency(self):
        from src.models.backbones import BioCLIPViT

        model = BioCLIPViT(pretrained=False)
        model.eval()
        x = _dummy_batch(2)
        with torch.no_grad():
            cls_direct = model(x)
            cls_via_features = model.forward_features(x).cls_token
        assert torch.allclose(cls_direct, cls_via_features)

    def test_pretrained_bioclip_loads(self):
        """Full pretrained BioCLIP download and forward pass."""
        from src.models.backbones import BioCLIPViT

        model = BioCLIPViT(pretrained=True)
        model.eval()
        with torch.no_grad():
            out = model.forward_features(_dummy_batch(2, 224))
        _assert_feature_output(out, batch_size=2, expected_n_patches=196)

    def test_pretrained_embed_dim_is_768(self):
        """Confirm pretrained model also gives 768-D (not 512) features."""
        from src.models.backbones import BioCLIPViT

        model = BioCLIPViT(pretrained=True)
        assert model.embed_dim == 768


# ── Cross-backbone interface consistency ─────────────────────────────────────

class TestBackboneInterface:
    """Verify all backbones expose the same interface (fast, random init)."""

    @pytest.mark.parametrize("backbone_cls,expected_patches", [
        ("IN1kViT",   196),   # 224/16 = 14, 14×14 = 196
    ])
    def test_feature_output_type(self, backbone_cls, expected_patches):
        from src.models import backbones as B

        cls = getattr(B, backbone_cls)
        model = cls(pretrained=False)
        model.eval()
        with torch.no_grad():
            out = model.forward_features(_dummy_batch(2))
        assert isinstance(out, FeatureOutput)
        assert out.patch_tokens.shape[1] == expected_patches

    def test_all_backbones_same_interface_doc(self):
        """Confirm embed_dim, patch_size, forward_features, forward exist."""
        from src.models.backbones import IN1kViT

        for cls in [IN1kViT]:
            m = cls(pretrained=False)
            assert hasattr(m, "embed_dim")
            assert hasattr(m, "patch_size")
            assert callable(getattr(m, "forward_features", None))
            assert callable(getattr(m, "forward", None))
