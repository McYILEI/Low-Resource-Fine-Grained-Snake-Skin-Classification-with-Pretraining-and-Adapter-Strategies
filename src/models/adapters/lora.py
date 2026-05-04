"""LoRA adapter via the peft library.

Reference: Hu et al. (2022) "LoRA: Low-Rank Adaptation of Large Language Models".
           https://arxiv.org/abs/2106.09685

Key implementation details
--------------------------
- W' = W + (alpha/r) * B @ A, where A ∈ R^{r×d_in}, B ∈ R^{d_out×r}.
- A initialised from N(0, σ²), B initialised to **zero** so ΔW = 0 at init.
- Applied to query and value projections in all attention layers.
- `target_modules` must match the actual parameter names in the backbone.
  Timm ViT uses 'qkv' (fused) or 'attn.qkv'; DINOv2 uses 'attn.qkv';
  open_clip ViT uses 'attn.in_proj'. We use a backbone-aware resolver.
"""
from __future__ import annotations

from typing import List

import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model


def _resolve_target_modules(backbone: nn.Module) -> List[str]:
    """Infer attention projection module names from the backbone's state dict.

    Walks the parameter names and returns the first matching pattern for
    the query/value projection matrices in the backbone's attention layers.

    Returns:
        List of module name fragments (e.g. ['qkv'] or ['q_proj', 'v_proj']).
    """
    param_names = [n for n, _ in backbone.named_parameters()]

    # timm ViT-B/16 and DINOv2 (fused QKV projection)
    if any("attn.qkv" in n for n in param_names):
        return ["attn.qkv"]

    # open_clip ViT (in_proj is the fused QKV)
    if any("attn.in_proj" in n for n in param_names):
        return ["attn.in_proj"]

    # HuggingFace-style split projections
    if any("query" in n for n in param_names):
        return ["query", "value"]

    # Fallback: separate q/v
    return ["q_proj", "v_proj"]


def apply_lora(
    backbone: nn.Module,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
    target_modules: List[str] | None = None,
) -> nn.Module:
    """Wrap a backbone with LoRA using the peft library.

    Freezes all backbone parameters and inserts trainable LoRA matrices
    (A, B) into the specified attention projection layers. All other
    parameters retain requires_grad=False.

    Args:
        backbone:        Pre-trained backbone (IN1kViT, DINOv2ViT, BioCLIPViT).
        rank:            LoRA rank r (default 8).
        alpha:           LoRA scaling factor alpha (default 16; scale = alpha/r).
        dropout:         Dropout probability on the LoRA path (default 0).
        target_modules:  Module name fragments to inject LoRA into.
                         If None, auto-resolved from backbone parameter names.

    Returns:
        PEFT-wrapped backbone. Original backbone parameters are frozen;
        only LoRA A/B matrices have requires_grad=True.
    """
    if target_modules is None:
        target_modules = _resolve_target_modules(backbone)

    # peft wraps the *inner* timm/hub model, not our nn.Module wrapper.
    # For IN1kViT/DINOv2ViT the trainable transformer is at ._model / ._model.
    inner = _get_inner_model(backbone)

    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
        # TaskType.FEATURE_EXTRACTION: no causal LM head, just backbone
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    peft_inner = get_peft_model(inner, config)
    _set_inner_model(backbone, peft_inner)

    return backbone


def apply_dora(
    backbone: nn.Module,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
    target_modules: List[str] | None = None,
) -> nn.Module:
    """Wrap a backbone with DoRA (Weight-Decomposed LoRA) via peft.

    Reference: Liu et al. (2024) "DoRA: Weight-Decomposed Low-Rank Adaptation".
               https://arxiv.org/abs/2402.09353

    DoRA decomposes W = m * (V / ‖V‖), then applies LoRA only to the
    directional component V. Enabled by `use_dora=True` in LoraConfig
    (requires peft >= 0.9.0).

    Args identical to apply_lora(); see that docstring.

    Returns:
        PEFT-wrapped backbone with DoRA matrices.
    """
    if target_modules is None:
        target_modules = _resolve_target_modules(backbone)

    inner = _get_inner_model(backbone)

    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
        use_dora=True,
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    peft_inner = get_peft_model(inner, config)
    _set_inner_model(backbone, peft_inner)

    return backbone


# ── Helpers: inner model access ───────────────────────────────────────────────

def _get_inner_model(backbone: nn.Module) -> nn.Module:
    """Return the raw transformer model inside our backbone wrapper.

    Our wrapper classes (IN1kViT, DINOv2ViT, BioCLIPViT) store the actual
    pretrained model as a private attribute. peft needs to see this directly
    to inject LoRA layers by parameter name.
    """
    for attr in ("_model", "_visual"):
        inner = getattr(backbone, attr, None)
        if inner is not None:
            return inner
    raise AttributeError(
        f"Cannot locate inner model on {type(backbone).__name__}. "
        f"Expected attribute '_model' or '_visual'."
    )


def _set_inner_model(backbone: nn.Module, peft_model: nn.Module) -> None:
    """Replace the inner model attribute with the peft-wrapped version."""
    for attr in ("_model", "_visual"):
        if hasattr(backbone, attr):
            setattr(backbone, attr, peft_model)
            return
    raise AttributeError(
        f"Cannot locate inner model on {type(backbone).__name__} to replace."
    )
