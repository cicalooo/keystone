"""Tests verifying lifted Keystone V3 nodes, custom schedulers, hot-path helpers, and standalone isolation."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = KEYSTONE_ROOT / "engine" / "comfyui"
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))


def test_keystone_nodes_register_all_17_and_schedulers():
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
            "KeystoneH3LatentUpscale",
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
    from keystone_nodes.loras.branch import CFLoraBank, CFLoraBranch, fuse
    from keystone_nodes.curve_attn.blocks import CurveBlockDispatch
    from keystone_nodes.live_preview.preview import _rgb_tensor_to_pil

    # 1. CFLoraBranch matches explicit up @ down @ x math on CPU
    torch.manual_seed(0)
    up = torch.randn((4, 2), dtype=torch.float32)
    down = torch.randn((2, 3), dtype=torch.float32)
    bank = CFLoraBank(OrderedDict([("blk.lin", fuse([(up, down, 1.0)], torch.float32))]))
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


def test_live_preview_shows_both_upscale_passes_without_a_noise_frame_between_cpu(monkeypatch):
    if str(COMFY_ROOT) not in sys.path:
        sys.path.insert(0, str(COMFY_ROOT))
    import time
    import types
    import torch
    import comfy.latent_formats
    import comfy.utils
    from keystone_nodes.live_preview import preview

    monkeypatch.setattr(preview, "load_tae_decoder", lambda *a, **k: None)  # latent2rgb, no model
    monkeypatch.setattr(preview, "_encode_frames", lambda *a, **k: ("b64", 8, 8, "image/webp"))
    model = types.SimpleNamespace(latent_format=comfy.latent_formats.MiniMaxH3Video())
    owner = types.SimpleNamespace(model_patcher=types.SimpleNamespace(model=model))
    wrapper = preview._H3PreviewWrapper("7", 0, 24, 64, 2)
    sent: list[dict] = []
    monkeypatch.setattr(wrapper, "_send", lambda payload, *a, **k: sent.append(dict(payload)))

    def run_pass(h, w, sigmas):
        sent.clear()
        latent, shapes = comfy.utils.pack_latents([torch.randn(1, 24, 2, h, w), torch.randn(1, 32, 2, 9)])

        def sample(noise, latent_image, sampler, sig, mask, callback, *a, **k):
            for i in range(len(sig) - 1):
                time.sleep(0.05)  # let the encode worker take each frame
                callback(i, latent, latent, len(sig) - 1)
            return latent

        sample.class_obj = owner
        wrapper(sample, latent, latent, None, torch.tensor(sigmas), None, None, True, 0, latent_shapes=shapes)
        progress = [p["step"] for p in sent if "image" not in p]
        return progress, sorted({p["step"] for p in sent if "image" in p})

    assert run_pass(4, 6, [1.0, 0.9, 0.7, 0.4, 0.0]) == ([0, 1, 2, 3, 4], [0, 1, 3, 4])
    # Pass 2 starts from pass 1's video: its frame stays up until pass 2 has one of its own.
    assert run_pass(6, 10, [0.89, 0.7, 0.4, 0.0]) == ([0, 1, 2, 3], [1, 3])


def test_lora_branch_skips_the_zero_blocks_of_stacked_qkv_factors_cpu(monkeypatch):
    """Lightx2v Turbo LoRAs stack separate q/k/v LoRAs into one factor that is 2/3 zeros."""
    if str(COMFY_ROOT) not in sys.path:
        sys.path.insert(0, str(COMFY_ROOT))
    import torch
    from comfy.model_patcher import ModelPatcher
    from keystone_nodes.loras import branch as branch_mod

    monkeypatch.setattr(branch_mod, "_BRANCH_ROW_CHUNK", 4)
    torch.manual_seed(0)
    turbo = (torch.block_diag(*(torch.randn(4, 2) for _ in range(3))), torch.randn(6, 5), 0.5)
    style = (torch.randn(12, 3), torch.randn(3, 5), 0.8)
    full = lambda rows: sum(s * (rows @ d.t()) @ u.t() for u, d, s in contributions)

    for contributions, stored in (([turbo], 12 * 2 + 6 * 5), ([style, turbo], 12 * (2 + 3) + (6 + 3) * 5)):
        model = torch.nn.Module()
        model.qkv = torch.nn.Linear(5, 12, bias=False)
        base = model.qkv.weight.detach().clone()
        cpu = torch.device("cpu")
        patcher = ModelPatcher(model, load_device=cpu, offload_device=cpu)
        assert branch_mod.attach(patcher, {"qkv": contributions}, torch.float32, "t") == stored * 4
        forward = patcher.object_patches["qkv.forward"]

        x = torch.randn(10, 5)
        with torch.no_grad():
            assert torch.allclose(forward(x), x @ base.t() + full(x), atol=1e-5)
        x3 = torch.randn(2, 5, 5, requires_grad=True)  # autograd takes the out-of-place path
        assert torch.allclose(forward(x3), x3 @ base.t() + full(x3), atol=1e-5)


def test_h3_latent_upscale_resizes_video_only_and_masks_audio_cpu():
    if str(COMFY_ROOT) not in sys.path:
        sys.path.insert(0, str(COMFY_ROOT))
    import torch
    import comfy.nested_tensor
    from custom_nodes.keystone_nodes.media import KeystoneH3LatentUpscale

    video = torch.randn(1, 24, 7, 30, 17)  # 480x272 render
    audio = torch.randn(1, 32, 2, 116)
    samples = {"samples": comfy.nested_tensor.NestedTensor((video, audio))}

    # 'model' without a model falls back to a plain resize instead of failing
    for method, refine in (("bilinear", 0.0), ("model", 0.35)):
        out = KeystoneH3LatentUpscale.execute(samples, 768, 432, method=method, audio_refine=refine).result[0]
        v, a = out["samples"].tensors
        assert v.shape == (1, 24, 7, 27, 48)
        assert torch.equal(a, audio)
        mv, ma = out["noise_mask"].tensors
        assert mv.shape == (1, 1, 7, 27, 48) and bool((mv == 1).all())
        assert ma.shape == (1, 1, 2, 116) and torch.allclose(ma, torch.full_like(ma, refine))
    assert "noise_mask" not in samples
