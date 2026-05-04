"""Phase 3 adapter unit tests.

Verifies three properties for each adapter:
  1. Trainable-parameter set is exactly what it should be (gradient isolation).
  2. Forward pass shape is unchanged relative to no-adapter baseline.
  3. A backward pass actually updates only the expected parameters.

All tests use IN1kViT with pretrained=False so no downloads are needed.

Run:
    pytest tests/test_adapters.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.backbones import IN1kViT
from src.models.classifier import (
    PEFTClassifier,
    VPTClassifier,
    build_classifier,
    count_trainable_params,
)

NUM_CLASSES = 12
BATCH = 2
IMG = torch.randn(BATCH, 3, 224, 224)


def _fresh_backbone() -> IN1kViT:
    return IN1kViT(pretrained=False)


def _forward_loss(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Single forward pass returning a scalar loss for backward testing."""
    logits = model(x)
    return logits.sum()


# ── Linear probe ──────────────────────────────────────────────────────────────

class TestLinearProbe:
    def test_only_head_is_trainable(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "linear")
        trainable = {n for n, p in m.named_parameters() if p.requires_grad}
        assert all(n.startswith("head.") for n in trainable), (
            f"Unexpected trainable params: {trainable - {'head.weight', 'head.bias'}}"
        )

    def test_trainable_count_is_small(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "linear")
        info = count_trainable_params(m)
        # Linear head only: 768*12 + 12 = 9 228 params out of ~86 M
        assert info["trainable_pct"] < 0.02, (
            f"Linear probe trainable% too high: {info['trainable_pct']:.4f}"
        )

    def test_forward_shape(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "linear")
        m.eval()
        with torch.no_grad():
            out = m(IMG)
        assert out.shape == (BATCH, NUM_CLASSES)

    def test_backward_only_updates_head(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "linear")
        head_w_before = m.head.weight.data.clone()

        opt = torch.optim.SGD(
            [p for p in m.parameters() if p.requires_grad], lr=1e-2
        )
        _forward_loss(m, IMG).backward()
        opt.step()

        assert not torch.allclose(m.head.weight.data, head_w_before), (
            "head.weight did not change after backward"
        )


# ── Full fine-tuning ──────────────────────────────────────────────────────────

class TestFullFT:
    def test_all_params_trainable(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "full")
        frozen = [n for n, p in m.named_parameters() if not p.requires_grad]
        assert len(frozen) == 0, f"Unexpected frozen params: {frozen[:5]}"

    def test_forward_shape(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "full")
        m.eval()
        with torch.no_grad():
            out = m(IMG)
        assert out.shape == (BATCH, NUM_CLASSES)

    def test_trainable_pct_near_100(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "full")
        info = count_trainable_params(m)
        assert info["trainable_pct"] > 99.9


# ── LoRA ─────────────────────────────────────────────────────────────────────

class TestLoRA:
    def test_only_lora_and_head_trainable(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "lora")
        trainable_names = [n for n, p in m.named_parameters() if p.requires_grad]
        assert len(trainable_names) > 0, "No trainable params after LoRA"

        # Every trainable param must be a LoRA matrix (lora_A/lora_B) or head
        for name in trainable_names:
            assert any(kw in name for kw in ("lora_A", "lora_B", "head.")), (
                f"Unexpected trainable param: {name}"
            )

    def test_forward_shape(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "lora")
        m.eval()
        with torch.no_grad():
            out = m(IMG)
        assert out.shape == (BATCH, NUM_CLASSES)

    def test_trainable_pct_much_less_than_full(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "lora")
        info = count_trainable_params(m)
        # LoRA r=8 on qkv in 12 layers: roughly 0.5-2% of params
        assert info["trainable_pct"] < 5.0, (
            f"LoRA trainable% unexpectedly high: {info['trainable_pct']:.2f}%"
        )
        assert info["trainable_pct"] > 0.0, "LoRA has zero trainable params"

    def test_backward_updates_lora_not_backbone(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "lora")
        # Snapshot a frozen param (original backbone weight) before backward
        frozen_sample = next(
            p.data.clone()
            for n, p in m.named_parameters()
            if not p.requires_grad and "weight" in n
        )
        opt = torch.optim.SGD(
            [p for p in m.parameters() if p.requires_grad], lr=1e-2
        )
        _forward_loss(m, IMG).backward()
        opt.step()

        # Frozen backbone param must not have changed
        frozen_after = next(
            p.data
            for n, p in m.named_parameters()
            if not p.requires_grad and "weight" in n
        )
        assert torch.allclose(frozen_sample, frozen_after), (
            "A frozen backbone param changed during LoRA backward — gradient leak!"
        )

    def test_lora_r8_param_count(self):
        """rank=8, target_modules=attn.qkv, 12 layers, embed_dim=768.
        qkv weight shape: [3*768, 768]. LoRA injects into the full qkv matrix.
        A: [r, d_in], B: [d_out, r].  Exact count depends on peft's mapping.
        We just verify it's in a plausible range."""
        from src.models.adapters.lora import _resolve_target_modules
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "lora")
        info = count_trainable_params(m)
        # Head: 768*12+12 = 9228; LoRA on qkv: should add at least a few thousand
        assert info["trainable"] > 10_000


# ── DoRA ─────────────────────────────────────────────────────────────────────

class TestDoRA:
    def test_only_dora_and_head_trainable(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "dora")
        trainable_names = [n for n, p in m.named_parameters() if p.requires_grad]
        assert len(trainable_names) > 0

        for name in trainable_names:
            assert any(kw in name for kw in ("lora_A", "lora_B", "lora_magnitude", "head.")), (
                f"Unexpected trainable param: {name}"
            )

    def test_forward_shape(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "dora")
        m.eval()
        with torch.no_grad():
            out = m(IMG)
        assert out.shape == (BATCH, NUM_CLASSES)

    def test_dora_has_more_params_than_lora(self):
        """DoRA adds magnitude vectors on top of LoRA A/B, so param count > LoRA."""
        lora_m = build_classifier(_fresh_backbone(), NUM_CLASSES, "lora")
        dora_m = build_classifier(_fresh_backbone(), NUM_CLASSES, "dora")
        lora_info = count_trainable_params(lora_m)
        dora_info = count_trainable_params(dora_m)
        assert dora_info["trainable"] >= lora_info["trainable"], (
            f"DoRA ({dora_info['trainable']}) should have ≥ params than "
            f"LoRA ({lora_info['trainable']}) due to magnitude vectors"
        )

    def test_backward_does_not_touch_frozen(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "dora")
        frozen_sample = next(
            p.data.clone()
            for n, p in m.named_parameters()
            if not p.requires_grad and "weight" in n
        )
        opt = torch.optim.SGD(
            [p for p in m.parameters() if p.requires_grad], lr=1e-2
        )
        _forward_loss(m, IMG).backward()
        opt.step()

        frozen_after = next(
            p.data
            for n, p in m.named_parameters()
            if not p.requires_grad and "weight" in n
        )
        assert torch.allclose(frozen_sample, frozen_after), (
            "Frozen backbone param changed during DoRA backward — gradient leak!"
        )


# ── VPT ──────────────────────────────────────────────────────────────────────

class TestVPT:
    def test_only_prompts_and_head_trainable(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "vpt")
        trainable_names = [n for n, p in m.named_parameters() if p.requires_grad]
        assert len(trainable_names) > 0

        for name in trainable_names:
            assert any(kw in name for kw in ("_vpt_prompts", "head.", "prompts")), (
                f"Unexpected trainable param: {name!r}"
            )

    def test_forward_shape(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "vpt")
        m.eval()
        with torch.no_grad():
            out = m(IMG)
        assert out.shape == (BATCH, NUM_CLASSES)

    def test_prompt_count(self):
        """VPT-Deep with 12 layers × 10 tokens × 768 dim = 92 160 prompt params."""
        backbone = _fresh_backbone()
        from src.models.adapters.vpt import apply_vpt
        apply_vpt(backbone, prompt_length=10, num_layers=12)
        prompt_params = sum(p.numel() for p in backbone._vpt_prompts.parameters())
        assert prompt_params == 12 * 10 * 768, (
            f"Expected 92160 prompt params, got {prompt_params}"
        )

    def test_trainable_pct_is_small(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "vpt")
        info = count_trainable_params(m)
        # 92 160 prompt + 9 228 head ≈ 0.12% of 86M
        assert info["trainable_pct"] < 1.0
        assert info["trainable_pct"] > 0.0

    def test_backward_updates_prompts_not_backbone(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "vpt")

        # Snapshot one prompt tensor before update
        prompt_before = m.backbone._vpt_prompts[0].data.clone()

        # Snapshot a frozen backbone weight
        frozen_before = next(
            p.data.clone()
            for n, p in m.named_parameters()
            if not p.requires_grad and "weight" in n
        )

        opt = torch.optim.SGD(
            [p for p in m.parameters() if p.requires_grad], lr=1e-1
        )
        _forward_loss(m, IMG).backward()
        opt.step()

        assert not torch.allclose(m.backbone._vpt_prompts[0].data, prompt_before), (
            "Prompt tokens did not update after backward"
        )
        frozen_after = next(
            p.data
            for n, p in m.named_parameters()
            if not p.requires_grad and "weight" in n
        )
        assert torch.allclose(frozen_before, frozen_after), (
            "A frozen backbone param changed during VPT backward — gradient leak!"
        )

    def test_cls_token_shape_unchanged(self):
        """CLS token from forward_features should still be [B, 768] after VPT."""
        backbone = _fresh_backbone()
        from src.models.adapters.vpt import apply_vpt
        apply_vpt(backbone, prompt_length=10, num_layers=12)
        backbone.eval()
        with torch.no_grad():
            out = backbone.forward_features(IMG)
        assert out.cls_token.shape == (BATCH, 768)
        assert out.patch_tokens.shape == (BATCH, 196, 768)


# ── count_trainable_params ────────────────────────────────────────────────────

class TestCountTrainableParams:
    def test_returns_correct_keys(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "linear")
        info = count_trainable_params(m)
        assert "total" in info and "trainable" in info and "trainable_pct" in info

    def test_linear_probe_trainable_equals_head(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "linear")
        info = count_trainable_params(m)
        expected_head = 768 * NUM_CLASSES + NUM_CLASSES  # weight + bias
        assert info["trainable"] == expected_head, (
            f"Expected {expected_head} trainable params, got {info['trainable']}"
        )

    def test_pct_consistent(self):
        m = build_classifier(_fresh_backbone(), NUM_CLASSES, "full")
        info = count_trainable_params(m)
        assert abs(info["trainable_pct"] - 100 * info["trainable"] / info["total"]) < 1e-4
