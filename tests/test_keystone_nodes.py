"""Tests verifying lifted Keystone V3 nodes, custom schedulers, hot-path helpers, and standalone isolation."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = KEYSTONE_ROOT / "engine" / "comfyui"
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))


def test_keystone_nodes_register_all_16_and_schedulers():
    if str(COMFY_ROOT) not in sys.path:
        sys.path.insert(0, str(COMFY_ROOT))

    import comfy.samplers
    import custom_nodes.keystone_nodes as kn

    async def _run():
        ext = await kn.comfy_entrypoint()
        nodes = await ext.get_node_list()
        schemas = {cls.define_schema().node_id: cls.define_schema() for cls in nodes}
        expected = {
            "KeystoneDiffusionModelLoader",
            "KeystoneLoras",
            "KeystoneLivePreview",
            "KeystoneCurveAttnSparse",
            "KeystoneCurveAttnCache",
            "KeystoneH3Frameset",
            "KeystoneLoadVideo",
            "KeystoneReferenceEncodes",
            "KeystoneReferenceGeneration",
            "KeystoneH3AddGuide",
            "KeystoneSaveVideo",
            "KeystoneKrea2Edit",
            "KeystoneKrea2EditOptions",
            "KeystoneColorMatch",
            "KeystoneRefModCreate",
            "KeystoneRefModLoad",
        }
        assert set(schemas.keys()) == expected
        for nid in ("KeystoneReferenceEncodes", "KeystoneReferenceGeneration"):
            assert "refmods" in {inp.id for inp in schemas[nid].inputs}
        assert "KeystoneTurboPreset" not in schemas
        for nid, sc in schemas.items():
            assert sc.category.startswith("Keystone"), f"{nid} category not Keystone-branded: {sc.category}"
            assert "Keystone" in (sc.display_name or ""), f"{nid} display_name not Keystone-branded: {sc.display_name}"

        k2_inputs = {inp.id for inp in schemas["KeystoneKrea2Edit"].inputs}
        assert "aux" not in k2_inputs and "aux_strength" not in k2_inputs
        k2_opt_inputs = {inp.id for inp in schemas["KeystoneKrea2EditOptions"].inputs}
        assert {"ref_mask", "ref_mask_first", "negative_mode"} <= k2_opt_inputs

        for sched in ("power_shift", "flow_turbo"):
            assert sched in comfy.samplers.SCHEDULER_HANDLERS
            assert sched in comfy.samplers.SCHEDULER_NAMES

        # Ensure runtime ComfyUI/Keystone modules resolve inside standalone KEYSTONE_ROOT
        # (pip-installed wheel dependencies in sys.prefix site-packages like comfy_kitchen/comfy_aimdo are allowed)
        prefix_root = Path(sys.prefix).resolve()
        outside = []
        for name, mod in list(sys.modules.items()):
            mod_file = getattr(mod, "__file__", "")
            if not mod_file or not (name.startswith("comfy") or "keystone" in name.lower()):
                continue
            resolved = Path(str(mod_file)).resolve()
            if resolved.is_relative_to(KEYSTONE_ROOT.resolve()):
                continue
            if resolved.is_relative_to(prefix_root) and "site-packages" in resolved.parts:
                continue
            outside.append((name, str(mod_file)))
        assert not outside, f"Standalone keystone imported modules outside KEYSTONE_ROOT: {outside}"

    asyncio.run(_run())


def test_keystone_single_shape_logo_svg_valid():
    svg_path = KEYSTONE_ROOT / "web" / "assets" / "keystone-logo.svg"
    assert svg_path.is_file()
    txt = svg_path.read_text(encoding="utf-8")
    assert "<svg" in txt and "</svg>" in txt
    assert txt.count("<path") == 1, "Minimalistic single-shape logo must contain exactly one <path>"
    assert "currentColor" in txt


def test_keystone_readme_logo_svg_valid():
    import xml.etree.ElementTree as ET

    svg_path = KEYSTONE_ROOT / "web" / "assets" / "keystone-logo-readme.svg"
    assert svg_path.is_file()
    txt = svg_path.read_text(encoding="utf-8")
    root = ET.fromstring(txt)
    assert root.tag.endswith("svg")
    assert txt.count("<path") == 1
    assert 'fill="#ffffff"' in txt
    assert 'stroke="#000000"' in txt
    assert "<filter" in txt and "<feGaussianBlur" in txt and "<feOffset" in txt
    readme_txt = (KEYSTONE_ROOT / "README.md").read_text(encoding="utf-8")
    assert "web/assets/keystone-logo-readme.svg" in readme_txt


def test_power_shift_and_flow_turbo_sigmas_monotonic():
    if str(COMFY_ROOT) not in sys.path:
        sys.path.insert(0, str(COMFY_ROOT))

    import torch
    import comfy.model_sampling as ms_mod
    from keystone_nodes.samplers import flow_turbo_sigmas, power_shift_sigmas

    class _MSAV(ms_mod.ModelSamplingDiscreteFlow, ms_mod.CONST):
        def __init__(self, shift=12.0):
            super().__init__()
            self.set_parameters(shift=shift, multiplier=1000)

    ms = _MSAV(12.0)
    assert power_shift_sigmas(ms, 0).tolist() == [0.0]
    for fn in (power_shift_sigmas, flow_turbo_sigmas):
        for steps in (1, 2, 4, 6, 8, 10, 12, 20):
            sigs = fn(ms, steps)
            assert sigs.dtype == torch.float32
            assert len(sigs) == steps + 1
            assert float(sigs[0]) == 1.0 and float(sigs[-1]) == 0.0
            vals = sigs.tolist()
            assert all(a > b for a, b in zip(vals, vals[1:])), f"{fn.__name__} not strictly decreasing at steps={steps}: {vals}"


def test_cflora_branch_fast_path_and_block_dispatch_cpu():
    if str(COMFY_ROOT) not in sys.path:
        sys.path.insert(0, str(COMFY_ROOT))

    import types
    import torch
    from collections import OrderedDict
    from keystone_nodes.loras.branch import CFLoraBank, CFLoraBranch
    from keystone_nodes.curve_attn.blocks import CurveBlockDispatch
    from keystone_nodes.live_preview.preview import _rgb_tensor_to_pil

    # 1. CFLoraBranch matches explicit up @ down @ x math on CPU
    torch.manual_seed(0)
    up = torch.randn((4, 2), dtype=torch.float32)
    down = torch.randn((2, 3), dtype=torch.float32)
    bank = CFLoraBank(OrderedDict([("blk.lin", (up, down))]))
    patcher = types.SimpleNamespace(model=bank)
    base = lambda x: x[:, :4] if x.shape[-1] >= 4 else torch.cat([x, x[:, :1]], dim=-1)
    branch = CFLoraBranch(patcher, "blk.lin", base)

    x = torch.randn((5, 3), dtype=torch.float32)
    with torch.no_grad():
        got = branch(x)
        expected = base(x) + (x @ down.t()) @ up.t()
    assert torch.allclose(got, expected, atol=1e-5)

    # 2. CurveBlockDispatch without active cache run executes directly without closure crash
    sentinel_extra = {"original_block": lambda a: {"img": a["img"] + 1}}
    disp = CurveBlockDispatch(0, 4, None, cache=None, providers=(), foreign=None)
    res = disp({"img": torch.tensor([2.0]), "transformer_options": {}}, sentinel_extra)
    assert float(res["img"].item()) == 3.0

    # 3. _rgb_tensor_to_pil handles empty, float, and uint8 batches cleanly
    assert _rgb_tensor_to_pil(torch.zeros((0, 4, 4, 3), dtype=torch.float32)) == []
    pils_f = _rgb_tensor_to_pil(torch.rand((2, 8, 8, 3), dtype=torch.float32))
    assert len(pils_f) == 2 and pils_f[0].size == (8, 8)
    pils_u = _rgb_tensor_to_pil(torch.zeros((2, 8, 8, 3), dtype=torch.uint8))
    assert len(pils_u) == 2 and pils_u[0].size == (8, 8)
