"""VPT-Deep (Visual Prompt Tuning) adapter — custom implementation.

Reference: Jia et al. (2022) "Visual Prompt Tuning".
           https://arxiv.org/abs/2203.12119

Design
------
VPT-Deep prepends L learnable prompt tokens to the patch+CLS token sequence
at the INPUT of every transformer block. Only the prompts and the
classification head are trained; all backbone weights are frozen.

Architecture (per layer):
    input to block i:  [CLS | patch_1 … patch_N]          (length 1+N)
    after prepending:  [CLS | p_1 … p_L | patch_1 … patch_N]  (length 1+L+N)
    output of block i: [CLS' | p_1' … p_L' | patch_1' … patch_N']
    passed to block i+1: drop prompt outputs, re-prepend fresh prompts
                         → [CLS' | p_1 … p_L | patch_1' … patch_N']

Prompt tokens are randomly initialised from U(-0.5, 0.5) and are shared
across images in a batch but are LAYER-SPECIFIC (each layer has its own set).

This module monkey-patches the forward method of each timm/DINOv2 transformer
block using a closure. The backbone's own parameters are frozen before patching.

Supported backbones
-------------------
- IN1kViT  : timm VisionTransformer → blocks at _model.blocks
- DINOv2ViT: facebookresearch/dinov2 → blocks at _model.blocks
- BioCLIPViT: open_clip VisionTransformer → blocks at _visual.transformer.resblocks

Usage
-----
    from src.models.adapters.vpt import apply_vpt
    backbone = apply_vpt(backbone, prompt_length=10, num_layers=12)
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


# ── Block wrappers ────────────────────────────────────────────────────────────

class _TimmBlockWithPrompts(nn.Module):
    """Wraps a single timm/DINOv2 transformer Block to inject VPT prompts.

    The original block's forward signature is:
        block(x)  →  x                    (timm)
        block(x, attn_bias=None)  →  x    (DINOv2)

    After wrapping:
        wrapped(x, prompts)  →  x_out, stripped of prompt positions
    """

    def __init__(self, block: nn.Module, prompts: nn.Parameter) -> None:
        super().__init__()
        self.block = block
        # prompts shape: [prompt_length, embed_dim]  — registered as Parameter
        # so it appears in named_parameters() and is moved with .to(device)
        self.prompts = prompts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 1+N, D] → prepend prompts → block → strip prompts → [B, 1+N, D]"""
        B = x.shape[0]
        L = self.prompts.shape[0]

        # Expand prompts from [L, D] to [B, L, D]
        p = self.prompts.unsqueeze(0).expand(B, -1, -1)

        # Insert prompts between CLS (pos 0) and patch tokens (pos 1…N)
        x_with_prompts = torch.cat([x[:, :1], p, x[:, 1:]], dim=1)  # [B, 1+L+N, D]

        # Forward through the original block (handles its own self-attention)
        try:
            out = self.block(x_with_prompts)
        except TypeError:
            # Some DINOv2 blocks accept extra kwargs
            out = self.block(x_with_prompts, attn_bias=None)

        # Strip prompt positions; keep CLS and patch tokens
        out = torch.cat([out[:, :1], out[:, 1 + L:]], dim=1)  # [B, 1+N, D]
        return out


class _OpenCLIPResBlockWithPrompts(nn.Module):
    """Wraps a single open_clip ResidualAttentionBlock to inject VPT prompts.

    open_clip's ResidualAttentionBlock signature:
        block(x: Tensor, attn_mask=None)  →  Tensor
    where x has shape [seq_len, batch, dim]  (note: seq-first layout).
    """

    def __init__(self, block: nn.Module, prompts: nn.Parameter) -> None:
        super().__init__()
        self.block = block
        self.prompts = prompts  # [L, D]

    def forward(self, x: torch.Tensor, attn_mask=None) -> torch.Tensor:
        """x: [1+N, B, D]  (seq-first) → prepend prompts → block → strip."""
        L = self.prompts.shape[0]
        B = x.shape[1]

        # prompts: [L, D] → [L, B, D]
        p = self.prompts.unsqueeze(1).expand(-1, B, -1)

        # Insert: [CLS, p_1…p_L, patch_1…patch_N]  (seq-first)
        x_with_prompts = torch.cat([x[:1], p, x[1:]], dim=0)  # [1+L+N, B, D]

        out = self.block(x_with_prompts, attn_mask=attn_mask)

        # Strip prompt positions
        out = torch.cat([out[:1], out[1 + L:]], dim=0)  # [1+N, B, D]
        return out


# ── Public API ────────────────────────────────────────────────────────────────

def apply_vpt(
    backbone: nn.Module,
    prompt_length: int = 10,
    num_layers: int = 12,
) -> nn.Module:
    """Apply VPT-Deep to a backbone: freeze all weights, inject prompt tokens.

    Prompt parameters are registered inside the backbone wrapper so they are
    visible to the optimizer and move correctly with model.to(device).

    Args:
        backbone:       IN1kViT, DINOv2ViT, or BioCLIPViT instance.
        prompt_length:  Number of prompt tokens per layer (default 10).
        num_layers:     Number of transformer layers to inject (default 12).
                        Must be ≤ actual number of blocks in the backbone.

    Returns:
        Same backbone object with all weights frozen and VPT prompt parameters
        injected. The returned object has an attribute `_vpt_prompts` that is
        an `nn.ParameterList` of shape [num_layers, prompt_length, embed_dim].
    """
    # 1. Freeze everything first
    for p in backbone.parameters():
        p.requires_grad_(False)

    # 2. Locate the list of transformer blocks and embed_dim
    blocks, layout = _locate_blocks(backbone)

    if num_layers > len(blocks):
        raise ValueError(
            f"num_layers={num_layers} exceeds the backbone's block count "
            f"({len(blocks)}). Set num_layers ≤ {len(blocks)}."
        )
    blocks = blocks[:num_layers]
    embed_dim = backbone.embed_dim

    # 3. Create learnable prompt parameters (one set per layer)
    prompts_list = nn.ParameterList([
        nn.Parameter(
            torch.empty(prompt_length, embed_dim).uniform_(-0.5, 0.5)
        )
        for _ in range(num_layers)
    ])

    # 4. Wrap each block with its corresponding prompt parameter
    wrapped_blocks = nn.ModuleList()
    for block, prompts in zip(blocks, prompts_list):
        if layout == "seq_first":
            wrapped_blocks.append(_OpenCLIPResBlockWithPrompts(block, prompts))
        else:
            wrapped_blocks.append(_TimmBlockWithPrompts(block, prompts))

    # 5. Patch the backbone's block container in-place
    _replace_blocks(backbone, wrapped_blocks, num_layers, layout)

    # 6. Expose prompts as a named attribute for easy introspection
    backbone._vpt_prompts = prompts_list

    return backbone


# ── Internal helpers ──────────────────────────────────────────────────────────

def _locate_blocks(backbone: nn.Module):
    """Return (block_list, layout) where layout is 'batch_first' or 'seq_first'.

    Returns:
        blocks: list of the backbone's transformer block modules.
        layout: token layout used by those blocks ('batch_first' [B,N,D]
                or 'seq_first' [N,B,D] as in open_clip).
    """
    backbone_type = type(backbone).__name__

    if backbone_type == "IN1kViT":
        # timm VisionTransformer: _model.blocks is a ModuleList
        blocks = list(backbone._model.blocks)
        return blocks, "batch_first"

    if backbone_type == "DINOv2ViT":
        # facebookresearch/dinov2: _model.blocks
        blocks = list(backbone._model.blocks)
        return blocks, "batch_first"

    if backbone_type == "BioCLIPViT":
        # open_clip VisionTransformer: _visual.transformer.resblocks
        blocks = list(backbone._visual.transformer.resblocks)
        return blocks, "batch_first"  # open_clip ≥ 2.x uses batch-first internally

    raise ValueError(
        f"VPT: unsupported backbone type '{backbone_type}'. "
        f"Expected IN1kViT, DINOv2ViT, or BioCLIPViT."
    )


def _replace_blocks(
    backbone: nn.Module,
    wrapped: nn.ModuleList,
    num_layers: int,
    layout: str,
) -> None:
    """Replace the first `num_layers` blocks in the backbone with wrapped ones."""
    backbone_type = type(backbone).__name__

    if backbone_type in ("IN1kViT", "DINOv2ViT"):
        orig = backbone._model.blocks
        for i in range(num_layers):
            orig[i] = wrapped[i]
        return

    if backbone_type == "BioCLIPViT":
        orig = backbone._visual.transformer.resblocks
        for i in range(num_layers):
            orig[i] = wrapped[i]
        return

    raise ValueError(f"Cannot replace blocks for backbone '{backbone_type}'.")
