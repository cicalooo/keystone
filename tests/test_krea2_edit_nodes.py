"""Unit tests for ported Kredit core helpers in keystone_nodes/krea2_edit/core.py (GPU-free)."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = KEYSTONE_ROOT / "engine" / "comfyui"
for p in (KEYSTONE_ROOT, COMFY_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def test_color_match_pulls_tone_back_to_the_source():
    import torch
    from keystone_nodes.krea2_edit import core

    torch.manual_seed(0)
    source = (0.5 + 0.1 * torch.randn(1, 32, 24, 3)).clamp(0, 1)  # flat, muted
    burnt = ((source - 0.5) * 2.2 + 0.58).clamp(0, 1)             # contrast blown, brighter
    burnt[..., 0] = (burnt[..., 0] * 1.15).clamp(0, 1)            # warm cast
    fixed = core.match_color(burnt, source, 1.0)
    assert fixed.shape == burnt.shape and fixed.dtype == burnt.dtype
    err = lambda a: (a.mean(dim=(1, 2)) - source.mean(dim=(1, 2))).abs().max().item()  # noqa: E731
    assert err(fixed) < 0.01 < err(burnt)
    assert abs(fixed.std().item() - source.std().item()) < 0.01 < abs(burnt.std().item() - source.std().item())
    assert torch.equal(core.match_color(burnt, source, 0.0), burnt)
    half = core.match_color(burnt, source, 0.5)
    assert err(fixed) < err(half) < err(burnt)
    # A batch is matched to the first reference; an alpha channel passes through untouched.
    rgba = torch.cat([burnt.repeat(2, 1, 1, 1), torch.ones(2, 32, 24, 1)], dim=-1)
    out = core.match_color(rgba, source.repeat(3, 1, 1, 1), 1.0)
    assert out.shape == rgba.shape and torch.equal(out[..., 3:], rgba[..., 3:])


def test_krea2_edit_core_modes_geometry_and_patches():
    import torch
    from keystone_nodes.krea2_edit import core

    # 1. Identity v1.2 is hard-aligned even when BESIDE requested
    modes, notes = core.resolve_reference_modes("identity v1.2", 2, core.BESIDE, core.BESIDE)
    assert modes == [core.ALIGNED, core.ALIGNED]
    assert notes

    # 2. Identity v2 restage 2-ref composite: first aligned, last beside
    modes2, _ = core.resolve_reference_modes("identity v2 restage", 2, core.AUTO, core.AUTO)
    assert modes2 == [core.ALIGNED, core.BESIDE]

    # 3. Fit geometry encodes exact /16 target grid
    recorded = {}

    class FakeVAE:
        def encode(self, pixels):
            recorded["shape"] = tuple(pixels.shape)
            return torch.zeros((1, 16, pixels.shape[1] // 8, pixels.shape[2] // 8))

    img = torch.rand((1, 700, 1000, 3))
    lat = core.fit_encode_image(img, FakeVAE(), 64, 64, fit_mode="fit")
    assert recorded["shape"][1] % 16 == 0 and recorded["shape"][2] % 16 == 0
    assert lat.ndim == 4

    # 4. RoPE position patch shifts BESIDE reference to right of target
    patch_fn = core.make_position_patch([core.BESIDE])
    target_ids = torch.zeros((1, 4, 3))
    target_ids[0, :, 1] = torch.tensor([0.0, 0.0, 1.0, 1.0])
    target_ids[0, :, 2] = torch.tensor([0.0, 1.0, 0.0, 1.0])
    ref_ids = target_ids.clone()
    img_ids = torch.cat([target_ids, ref_ids], dim=1)
    patched = patch_fn({"img_ids": img_ids, "transformer_options": {"reference_image_num_tokens": [4]}})
    assert float(patched["img_ids"][0, 4:, 2].min()) == 2.0

    # 5. Attention boost patch (no aux scaling) builds additive bias for target->ref columns
    attn_patch = core.make_attention_patch(boosts=[2.0], mask_cols=[None], ref_grids=[(2, 2)])
    assert not hasattr(attn_patch, "_kredit_aux_span")
    v = torch.zeros((1, 2, 10, 4))
    out = attn_patch(
        v, v, v,
        extra_options={"img_slice": [2, 10], "reference_image_num_tokens": [4]},
    )
    bias = out["attn_mask"]
    assert math.isclose(float(bias[0, 0, 2, 6]), math.log(2.0), rel_tol=1e-4)
    assert float(bias[0, 0, 2, 0]) == 0.0

    # 6. Double-patch guard raises on second install_krea2_patches call
    class FakeModel:
        def __init__(self):
            self.model_options = {"transformer_options": {"patches": {}}}

        def clone(self):
            m = FakeModel()
            m.model_options = {
                "transformer_options": {
                    "patches": {k: list(v) for k, v in self.model_options["transformer_options"]["patches"].items()}
                }
            }
            return m

        def set_model_patch(self, fn, name):
            self.model_options["transformer_options"]["patches"].setdefault(name, []).append(fn)

        def set_model_attn1_patch(self, fn):
            self.model_options["transformer_options"]["patches"].setdefault("attn1_patch", []).append(fn)

    m0 = FakeModel()
    m1 = core.install_krea2_patches(m0, position_patch=patch_fn, attention_patch=attn_patch)
    assert core.existing_krea2_patches(m1)
    try:
        core.install_krea2_patches(m1, position_patch=patch_fn)
        raise AssertionError("Expected RuntimeError on double patch")
    except RuntimeError:
        pass
