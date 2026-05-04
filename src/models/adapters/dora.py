"""DoRA adapter — thin re-export of the unified apply_dora() in lora.py.

DoRA and LoRA share all infrastructure; the only difference is `use_dora=True`
in LoraConfig. Keeping a separate module preserves the file layout requested
by the project spec and makes the distinction explicit in imports.
"""
from __future__ import annotations

from .lora import apply_dora  # noqa: F401 — re-exported for direct import

__all__ = ["apply_dora"]
