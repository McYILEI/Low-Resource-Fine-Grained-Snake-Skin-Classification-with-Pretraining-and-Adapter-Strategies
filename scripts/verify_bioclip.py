"""BioCLIP interface verification script.

Confirms that:
1. open_clip can be imported.
2. imageomics/bioclip loads without errors.
3. visual.proj=None + visual.output_tokens=True yields (cls[B,768], patches[B,196,768]).
4. embed_dim is inferred correctly from ln_post.

Usage:
    cd snakeskin_fgvc
    python scripts/verify_bioclip.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch


def check(label: str, condition: bool, detail: str = "") -> bool:
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {label}")
    if not condition and detail:
        print(f"         → {detail}")
    return condition


def main() -> None:
    print("=" * 60)
    print("BioCLIP interface verification  (open_clip 3.x compatible)")
    print("=" * 60)
    all_ok = True

    # ── 1. Import ────────────────────────────────────────────────────────────
    print("\n[1] Import open_clip")
    try:
        import open_clip
        version = getattr(open_clip, "__version__", "unknown")
        ok = check(f"import open_clip  (version={version})", True)
    except ImportError as e:
        check("import open_clip", False, str(e))
        print("Fix: pip install open-clip-torch>=2.20.0")
        sys.exit(1)
    all_ok &= ok

    # ── 2. Load from HuggingFace ─────────────────────────────────────────────
    print("\n[2] Load imageomics/bioclip from HuggingFace Hub")
    try:
        model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
        visual = model.visual
        ok = check("create_model_and_transforms('hf-hub:imageomics/bioclip')", True)
    except Exception as e:
        check("load BioCLIP", False, str(e))
        print("\nPossible causes:")
        print("  - No internet / HuggingFace Hub unreachable")
        print("  - Model ID changed (check: https://huggingface.co/imageomics/bioclip)")
        sys.exit(1)
    all_ok &= ok

    # ── 3. ln_post gives embed_dim=768 ───────────────────────────────────────
    print("\n[3] Infer embed_dim from visual.ln_post (pre-projection dim)")
    try:
        embed_dim = visual.ln_post.normalized_shape[0]
        ok = check(f"visual.ln_post.normalized_shape[0] == 768  (got {embed_dim})", embed_dim == 768)
    except Exception as e:
        ok = check("visual.ln_post.normalized_shape", False, str(e))
    all_ok &= ok

    # ── 4. proj exists and has shape [768, 512] ───────────────────────────────
    print("\n[4] Projection matrix shape (768→512 for contrastive training)")
    try:
        proj = visual.proj
        shape = tuple(proj.shape) if proj is not None else None
        ok = check(f"visual.proj.shape == (768, 512)  (got {shape})", shape == (768, 512))
    except Exception as e:
        ok = check("visual.proj", False, str(e))
    all_ok &= ok

    # ── 5. Disable proj + enable output_tokens ────────────────────────────────
    print("\n[5] Set visual.proj=None + visual.output_tokens=True")
    try:
        visual.proj = None
        visual.output_tokens = True
        ok = check("assignment succeeded", True)
    except Exception as e:
        ok = check("assignment", False, str(e))
    all_ok &= ok

    # ── 6. Forward pass shapes ───────────────────────────────────────────────
    print("\n[6] Forward pass: visual(x) with 224×224 input (batch_size=1)")
    x = torch.randn(1, 3, 224, 224)
    visual.eval()
    try:
        with torch.no_grad():
            result = visual(x)

        ok_tuple = check(
            f"output is tuple  (got {type(result).__name__})",
            isinstance(result, tuple),
            "Expected (cls, patches) tuple — output_tokens may not have taken effect",
        )
        all_ok &= ok_tuple

        if isinstance(result, tuple) and len(result) == 2:
            cls_token, patch_tokens = result
            ok_cls = check(
                f"cls_token.shape == (1, 768)  (got {tuple(cls_token.shape)})",
                tuple(cls_token.shape) == (1, 768),
                "If dim==512 the projection is still being applied",
            )
            ok_patches = check(
                f"patch_tokens.shape == (1, 196, 768)  (got {tuple(patch_tokens.shape)})",
                tuple(patch_tokens.shape) == (1, 196, 768),
            )
            ok_finite_cls = check(
                "cls_token has no NaN/Inf",
                torch.isfinite(cls_token).all().item(),
            )
            ok_finite_p = check(
                "patch_tokens has no NaN/Inf",
                torch.isfinite(patch_tokens).all().item(),
            )
            all_ok &= ok_cls and ok_patches and ok_finite_cls and ok_finite_p
        else:
            all_ok = False

    except Exception as e:
        ok = check("forward pass", False, str(e))
        all_ok &= ok

    # ── 7. Round-trip through BioCLIPViT wrapper ─────────────────────────────
    print("\n[7] BioCLIPViT wrapper (pretrained=True)")
    try:
        from src.models.backbones import BioCLIPViT, FeatureOutput
        m = BioCLIPViT(pretrained=True)
        m.eval()
        with torch.no_grad():
            out = m.forward_features(torch.randn(2, 3, 224, 224))
        ok_type  = check(f"returns FeatureOutput  (got {type(out).__name__})", isinstance(out, FeatureOutput))
        ok_cls   = check(f"cls_token [2, 768]  (got {tuple(out.cls_token.shape)})", tuple(out.cls_token.shape) == (2, 768))
        ok_patch = check(f"patch_tokens [2, 196, 768]  (got {tuple(out.patch_tokens.shape)})", tuple(out.patch_tokens.shape) == (2, 196, 768))
        ok_dim   = check(f"embed_dim == 768  (got {out.embed_dim})", out.embed_dim == 768)
        all_ok  &= ok_type and ok_cls and ok_patch and ok_dim
    except Exception as e:
        ok = check("BioCLIPViT wrapper", False, str(e))
        all_ok &= ok

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    if all_ok:
        print("All checks PASSED — BioCLIP is ready for Phase 3.")
    else:
        print("Some checks FAILED — report the output above.")
    print("=" * 60)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
