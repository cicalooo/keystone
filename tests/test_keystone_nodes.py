"""Tests verifying lifted Keystone V3 nodes, power_shift scheduler, and standalone ComfyUI isolation."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = KEYSTONE_ROOT / "engine" / "comfyui"
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))


def test_keystone_nodes_register_all_15_and_power_shift():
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
            "KeystoneSmallBigAttention",
            "KeystoneH3Frameset",
            "KeystoneLoadVideo",
            "KeystoneReferenceEncodes",
            "KeystoneReferenceGeneration",
            "KeystoneH3AddGuide",
            "KeystoneSaveVideo",
            "KeystoneTurboPreset",
            "KeystoneKrea2Edit",
            "KeystoneKrea2EditOptions",
        }
        assert set(schemas.keys()) == expected
        for nid, sc in schemas.items():
            assert sc.category.startswith("Keystone"), f"{nid} category not Keystone-branded: {sc.category}"
            assert "Keystone" in (sc.display_name or ""), f"{nid} display_name not Keystone-branded: {sc.display_name}"

        k2_inputs = {inp.id for inp in schemas["KeystoneKrea2Edit"].inputs}
        assert "aux" not in k2_inputs and "aux_strength" not in k2_inputs
        k2_opt_inputs = {inp.id for inp in schemas["KeystoneKrea2EditOptions"].inputs}
        assert {"ref_mask", "ref_mask_first", "negative_mode"} <= k2_opt_inputs

        assert "power_shift" in comfy.samplers.SCHEDULER_HANDLERS
        assert "power_shift" in comfy.samplers.SCHEDULER_NAMES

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
