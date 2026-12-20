"""Validate generated MiniMax H3 graphs against real ComfyUI / CuteAndFunnyNodes / CurveAttn V3 schemas."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = STUDIO_ROOT / "engine" / "comfyui"
for p in (STUDIO_ROOT, COMFY_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pipeline.h3_workflow as h3wf
from pipeline.config import ATTENTION_PRESETS, H3GenerationRequest, PipelineConfig, load_pipeline_config
from pipeline.h3_workflow import build_h3_workflow, validate_workflow_against_object_info

# Graph-shape tests must not depend on the host's torch/Kitchen build: pin the
# sol_attn probe to "available"; the dense step-down test overrides it locally.
h3wf._sol_sparse_available = lambda: True


def _schema_to_object_info_entry(node_cls: Any) -> tuple[str, dict[str, Any]]:
    from comfy_api.latest import _io

    schema = node_cls.define_schema()
    v1_inputs = _io.create_input_dict_v1(schema.inputs)
    return schema.node_id, {"input": v1_inputs}


def _collect_real_v3_schemas() -> dict[str, dict[str, Any]]:
    """Import real Keystone V3 nodes + bundled ComfyUI core MiniMax H3 nodes."""
    info: dict[str, dict[str, Any]] = {}

    # 1. All 13 unified Keystone V3 nodes from bundled engine/comfyui/custom_nodes/keystone_nodes
    kn_mod = importlib.import_module("custom_nodes.keystone_nodes")
    for cls in kn_mod.KEYSTONE_NODES:
        nid, entry = _schema_to_object_info_entry(cls)
        info[nid] = entry

    # 2. Core MiniMax H3 Sigma Shift & ImageToVideo from bundled engine/comfyui/comfy_extras
    mm_core = importlib.import_module("comfy_extras.nodes_minimax_h3")
    for cls in (mm_core.MiniMaxH3SigmaShift, mm_core.MiniMaxH3ImageToVideo):
        nid, entry = _schema_to_object_info_entry(cls)
        info[nid] = entry

    # Prevent ComfyUI's top-level server.py from shadowing keystone/server package
    if "server" in sys.modules and not hasattr(sys.modules["server"], "__path__"):
        del sys.modules["server"]
    if str(STUDIO_ROOT) in sys.path:
        sys.path.remove(str(STUDIO_ROOT))
    sys.path.insert(0, str(STUDIO_ROOT))

    return info


REAL_V3_SCHEMAS = _collect_real_v3_schemas()


def _validate_subset(graph: dict[str, dict[str, Any]]) -> list[str]:
    subset = {nid: spec for nid, spec in graph.items() if spec["class_type"] in REAL_V3_SCHEMAS}
    return validate_workflow_against_object_info(subset, REAL_V3_SCHEMAS)


@pytest.mark.parametrize("attn_key", list(ATTENTION_PRESETS.keys()))
def test_all_attention_presets_schema_valid(attn_key: str):
    cfg = load_pipeline_config(STUDIO_ROOT / "nonexistent.json")
    req = H3GenerationRequest(
        prompt="A cinematic shot of <Picture 1> walking in neon rain.",
        mode="REF2VA",
        duration=8,
        aspect_ratio="9:16",
        attention_preset=attn_key,
        cache_preset="turbo_safe",
        ref_images=["glimmer_studio/ref1.png"],
        ref_videos=["glimmer_studio/clip1.mp4"],
    )
    graph, meta = build_h3_workflow(req, cfg)
    errors = _validate_subset(graph)
    assert errors == [], f"Schema errors for {attn_key}: {errors}"

    class_types = {n["class_type"] for n in graph.values()}
    assert "KeystoneH3Frameset" in class_types
    assert "KeystoneLoadVideo" in class_types
    assert "KeystoneReferenceEncodes" in class_types
    assert "KeystoneReferenceGeneration" in class_types
    assert "KeystoneSaveVideo" in class_types
    assert "KeystoneLivePreview" in class_types
    assert "MiniMaxH3SigmaShift" in class_types

    # Verify LivePreview strictly keeps vae_preview off on RTX 3090
    lp_node = next(n for n in graph.values() if n["class_type"] == "KeystoneLivePreview")
    assert lp_node["inputs"]["vae_preview"] == "off"

    preset = ATTENTION_PRESETS[attn_key]
    if preset["backend"] == "curveattn":
        assert "KeystoneCurveAttnSparse" in class_types
        assert "KeystoneCurveAttnCache" in class_types
        sparse = next(n for n in graph.values() if n["class_type"] == "KeystoneCurveAttnSparse")
        assert sparse["inputs"]["selection"] == preset["selection"]
        # Every sparse preset streams QKV (lowest VRAM on 24 GiB cards)
        assert sparse["inputs"]["qkv_mode"] == "chunked"
        assert sparse["inputs"]["dense_backend"] == "comfy_kitchen_int8"
    else:
        assert "KeystoneCurveAttnSparse" not in class_types
        backend = next(n for n in graph.values() if n["class_type"] == "ModelAttentionBackend")
        assert backend["inputs"]["attention"] == "comfy kitchen attention"


def test_default_preset_is_auto_and_wires_tau_and_vsa_keep():
    cfg = load_pipeline_config(STUDIO_ROOT / "nonexistent.json")
    assert cfg.attention.preset == "h3_auto"
    graph, meta = build_h3_workflow(H3GenerationRequest(prompt="Default attention.", mode="T2VA"), cfg)
    assert meta["attention_preset"] == "h3_auto"
    sparse = next(n for n in graph.values() if n["class_type"] == "KeystoneCurveAttnSparse")
    assert sparse["inputs"]["selection"] == "auto"
    assert sparse["inputs"]["selection.tau"] == 1.3
    assert sparse["inputs"]["selection.keep_percent"] == 10.0
    assert sparse["inputs"]["protect_audio"] is True
    assert _validate_subset(graph) == []


@pytest.mark.parametrize("legacy", [
    "curveattn_vsa_chunked", "curveattn_reblock_pooled", "curveattn_sla_chunked",
    "curveattn_sol_chunked", "smallbig_turbo", "dense_kitchen",
])
def test_legacy_attention_presets_migrate(legacy: str):
    from pipeline.config import LEGACY_ATTENTION_PRESETS

    cfg = load_pipeline_config(STUDIO_ROOT / "nonexistent.json")
    graph, meta = build_h3_workflow(
        H3GenerationRequest(prompt="Legacy key.", mode="T2VA", attention_preset=legacy), cfg
    )
    assert meta["attention_preset"] == LEGACY_ATTENTION_PRESETS[legacy]
    assert any("retired" in n for n in meta["notes"])
    assert "KeystoneSmallBigAttention" not in {n["class_type"] for n in graph.values()}
    assert _validate_subset(graph) == []


def test_qkv_auto_native_for_moderate_clips_chunked_for_heavy():
    cfg = load_pipeline_config(STUDIO_ROOT / "nonexistent.json")

    def qkv(**kw):
        g, _ = build_h3_workflow(H3GenerationRequest(prompt="QKV auto.", mode="T2VA", **kw), cfg)
        assert _validate_subset(g) == []
        return next(n for n in g.values() if n["class_type"] == "KeystoneCurveAttnSparse")["inputs"]["qkv_mode"]

    assert qkv(duration=5.0, megapixels=0.4) == "native"       # ~13.5k tokens: skip chunked stats pass
    assert qkv(duration=8.0, megapixels=0.4) == "chunked"      # ~20.7k tokens on 24 GiB
    assert qkv(duration=5.0, megapixels=0.8) == "chunked"
    cfg.hardware.vram_gib = 48.0
    cfg.hardware.vram_guard_max_mp = 1.5
    assert qkv(duration=8.0, megapixels=0.6) == "native"
    cfg.hardware.vram_guard_max_mp = 0.5
    assert qkv(duration=8.0, megapixels=0.6) == "chunked"     # guard still wins
    cfg.hardware.vram_gib = 12.0
    assert qkv(duration=5.0, megapixels=0.4) == "chunked"


def test_auto_vram_guard_forces_chunked_qkv_on_heavy_clips():
    cfg = load_pipeline_config(STUDIO_ROOT / "nonexistent.json")
    req = H3GenerationRequest(
        prompt="Long 15 second multi-shot sequence.",
        mode="REF2VA",
        duration=15,
        aspect_ratio="16:9",
        attention_preset="h3_auto",
        attention_overrides={"qkv_mode": "native"},
        auto_vram_guard=True,
    )
    graph, meta = build_h3_workflow(req, cfg)
    sparse = next(n for n in graph.values() if n["class_type"] == "KeystoneCurveAttnSparse")
    assert sparse["inputs"]["qkv_mode"] == "chunked"
    assert any("VRAM guard" in note for note in meta["notes"])
    assert _validate_subset(graph) == []

    # Short clip at default size keeps the requested native QKV
    req_short = H3GenerationRequest(
        prompt="Short.", mode="T2VA", duration=5, attention_overrides={"qkv_mode": "native"},
    )
    g2, m2 = build_h3_workflow(req_short, cfg)
    sparse2 = next(n for n in g2.values() if n["class_type"] == "KeystoneCurveAttnSparse")
    assert sparse2["inputs"]["qkv_mode"] == "native"
    assert not any("VRAM guard" in note for note in m2["notes"])


def test_l2va_last_frame_ref2va_swap_and_t2va_modes_schema_valid():
    cfg = load_pipeline_config(STUDIO_ROOT / "nonexistent.json")
    # L2VA: <Picture 1> is wired as the LAST frame only
    req_last = H3GenerationRequest(
        prompt="The scene converges onto <Picture 1>.",
        mode="L2VA",
        duration=5,
        aspect_ratio="9:16",
        ref_images=["glimmer_studio/p1.png"],
    )
    g_last, _ = build_h3_workflow(req_last, cfg)
    i2v = next(n for n in g_last.values() if n["class_type"] == "MiniMaxH3ImageToVideo")
    assert "last_frame" in i2v["inputs"] and "first_frame" not in i2v["inputs"]
    assert _validate_subset(g_last) == []

    # Video subject/object swap goes through REF2VA; no guide node any more
    req_swap = H3GenerationRequest(
        prompt="Replace subject in <Video 1> with <Picture 1>.",
        mode="REF2VA",
        duration=5,
        aspect_ratio="9:16",
        ref_images=["glimmer_studio/p1.png"],
        ref_videos=["glimmer_studio/v1.mp4"],
    )
    g_swap, _ = build_h3_workflow(req_swap, cfg)
    assert not any(n["class_type"] == "KeystoneH3AddGuide" for n in g_swap.values())
    assert any(n["class_type"] == "KeystoneReferenceEncodes" for n in g_swap.values())
    assert _validate_subset(g_swap) == []

    # T2VA (no refs)
    req_t2v = H3GenerationRequest(prompt="Ocean waves at dusk.", mode="T2VA", duration=5, aspect_ratio="16:9")
    g_t2v, _ = build_h3_workflow(req_t2v, cfg)
    assert not any(n["class_type"] == "KeystoneReferenceEncodes" for n in g_t2v.values())
    assert any(n["class_type"] == "KeystoneReferenceGeneration" for n in g_t2v.values())
    assert _validate_subset(g_t2v) == []


def test_cf_loras_i2va_explicit_models_and_manual_cache():
    cfg = load_pipeline_config(STUDIO_ROOT / "nonexistent.json")
    req = H3GenerationRequest(
        prompt="Start smoothly from the first frame as she smiles.",
        mode="I2VA",
        duration=8,
        aspect_ratio="9:16",
        unet_name="minimax_h3_turbo.safetensors",
        clip_name="qwen3vl_minimax_h3_nvfp4.safetensors",
        video_vae_name="minimax_h3_sol_vae.safetensors",
        audio_vae_name="minimax_h3_audio_vae.safetensors",
        attention_preset="h3_vsa",
        attention_overrides={"keep_percent": 15.0, "protect_audio": True, "qkv_mode": "chunked"},
        cache_preset="manual",
        cache_overrides={"cache_threshold": 0.04, "cache_span": "whole", "cache_max_mib": 1536},
        ref_images=["sample_media/first.png", "sample_media/last.png"],
        lora_quantized_layers="auto",
        loras=[
            {"on": True, "lora": "minimax_h3_dmd_8step.safetensors", "strength": 0.8},
            {"on": False, "lora": "ignored_disabled.safetensors", "strength": 1.0},
            {"enabled": True, "name": "minimax_h3_character_v1.safetensors", "strength": 0.65},
            {"on": True, "lora": "zero_strength.safetensors", "strength": 0.0},
        ],
    )
    graph, meta = build_h3_workflow(req, cfg)
    assert _validate_subset(graph) == []

    # CF Loras node used instead of LoraLoaderModelOnly
    lora_nodes = [n for n in graph.values() if n["class_type"] == "KeystoneLoras"]
    assert len(lora_nodes) == 1
    linp = lora_nodes[0]["inputs"]
    assert linp["quantized_layers"] == "auto"
    assert linp["lora_1"] == {"on": True, "lora": "minimax_h3_dmd_8step.safetensors", "strength": 0.8}
    assert linp["lora_2"] == {"on": True, "lora": "minimax_h3_character_v1.safetensors", "strength": 0.65}
    assert "lora_3" not in linp

    # True I2VA wires MiniMaxH3ImageToVideo with first_frame + last_frame
    i2v_nodes = [n for n in graph.values() if n["class_type"] == "MiniMaxH3ImageToVideo"]
    assert len(i2v_nodes) == 1
    assert "first_frame" in i2v_nodes[0]["inputs"]
    assert "last_frame" in i2v_nodes[0]["inputs"]

    # KeystoneCurveAttnSparse received custom keep_percent & protect_audio
    sparse = next(n for n in graph.values() if n["class_type"] == "KeystoneCurveAttnSparse")
    assert sparse["inputs"]["selection.keep_percent"] == 15.0
    assert sparse["inputs"]["protect_audio"] is True

    # KeystoneCurveAttnCache manual clamped span='whole' -> 'middle' because qkv_mode='chunked'
    cache = next(n for n in graph.values() if n["class_type"] == "KeystoneCurveAttnCache")
    assert cache["inputs"]["preset"] == "manual"
    assert cache["inputs"]["preset.threshold"] == 0.04
    assert cache["inputs"]["preset.span"] == "middle"
    assert cache["inputs"]["max_mib"] == 1536
    assert any("clamped to 'middle'" in n for n in meta["notes"])

    # Meta records explicit models & LoRAs
    assert meta["clip"] == "qwen3vl_minimax_h3_nvfp4.safetensors"
    assert meta["video_vae"] == "minimax_h3_sol_vae.safetensors"
    assert meta["audio_vae"] == "minimax_h3_audio_vae.safetensors"
    assert len(meta["loras"]) == 2


def test_kj_loader_compute_dtype_fp16_accum_and_custom_duration():
    cfg = load_pipeline_config(STUDIO_ROOT / "nonexistent.json")
    # Default KJ loader: compute_dtype=bf16, enable_fp16_accumulation=True -> CurveAttn disable_fp16_accum=False
    req_on = H3GenerationRequest(
        prompt="Custom 6.5 second shot.",
        mode="T2VA",
        duration=6.5,
        h3_snap_mode="nearest",
        aspect_ratio="16:9",
        compute_dtype="bf16",
        enable_fp16_accumulation=True,
        attention_preset="h3_auto",
    )
    g_on, m_on = build_h3_workflow(req_on, cfg)
    assert _validate_subset(g_on) == []
    loader = next(n for n in g_on.values() if n["class_type"] == "KeystoneDiffusionModelLoader")
    assert loader["inputs"]["compute_dtype"] == "bf16"
    assert loader["inputs"]["enable_fp16_accumulation"] is True
    assert loader["inputs"]["sage_attention"] == "disabled"
    sparse = next(n for n in g_on.values() if n["class_type"] == "KeystoneCurveAttnSparse")
    assert sparse["inputs"]["disable_fp16_accum"] is False
    # 6.5s * 24 = 156f -> nearest 17k+5 is 158f (6.58s)
    ref_gen = next(n for n in g_on.values() if n["class_type"] == "KeystoneReferenceGeneration")
    assert ref_gen["inputs"]["length"] == 158
    assert m_on["snapped_frames"] == 158
    assert m_on["actual_duration_s"] == 6.58

    # Turning fp16_accumulation OFF syncs CurveAttn disable_fp16_accum=True and snap_mode='down'
    req_off = H3GenerationRequest(
        prompt="Custom 5.0 second down-snapped shot.",
        mode="T2VA",
        duration=5.0,
        h3_snap_mode="down",
        aspect_ratio="9:16",
        compute_dtype="fp16",
        enable_fp16_accumulation=False,
        attention_preset="h3_sol_fast",
    )
    g_off, m_off = build_h3_workflow(req_off, cfg)
    assert _validate_subset(g_off) == []
    loader2 = next(n for n in g_off.values() if n["class_type"] == "KeystoneDiffusionModelLoader")
    assert loader2["inputs"]["compute_dtype"] == "fp16"
    assert loader2["inputs"]["enable_fp16_accumulation"] is False
    sp_off = next(n for n in g_off.values() if n["class_type"] == "KeystoneCurveAttnSparse")
    assert sp_off["inputs"]["disable_fp16_accum"] is True
    assert sp_off["inputs"]["dense_steps"] == ""
    assert m_off["snapped_frames"] == 107
    assert m_off["actual_duration_s"] == 4.46


def test_defaults_steps_megapixels_and_all_19_aspect_ratios():
    from pipeline.config import H3_ASPECT_RATIOS

    cfg = load_pipeline_config(STUDIO_ROOT / "nonexistent.json")
    assert cfg.generation.steps == 6
    assert cfg.cf3090.megapixels == 0.4
    assert len(H3_ASPECT_RATIOS) == 19

    # Default steps=6 and megapixels=0.4
    req_def = H3GenerationRequest(prompt="Default settings check.", mode="T2VA")
    assert req_def.steps == 6
    g_def, m_def = build_h3_workflow(req_def, cfg)
    assert _validate_subset(g_def) == []
    sched_def = next(n for n in g_def.values() if n["class_type"] == "BasicScheduler")
    fs_def = next(n for n in g_def.values() if n["class_type"] == "KeystoneH3Frameset")
    assert sched_def["inputs"]["steps"] == 6
    assert fs_def["inputs"]["size_by.megapixels"] == 0.4
    assert m_def["megapixels"] == 0.4

    # Steps bounds 1..50 and megapixels bounds 0.1..2.0
    for st_in, st_exp, mp_in, mp_exp in (
        (1, 1, 0.1, 0.1),
        (6, 6, 0.4, 0.4),
        (50, 50, 2.0, 2.0),
        (0, 1, 0.01, 0.1),
        (99, 50, 5.0, 2.0),
    ):
        req = H3GenerationRequest(prompt="Bounds check.", mode="T2VA", steps=st_in, megapixels=mp_in)
        g, m = build_h3_workflow(req, cfg)
        assert _validate_subset(g) == []
        sched = next(n for n in g.values() if n["class_type"] == "BasicScheduler")
        fs = next(n for n in g.values() if n["class_type"] == "KeystoneH3Frameset")
        assert sched["inputs"]["steps"] == st_exp
        assert fs["inputs"]["size_by.megapixels"] == mp_exp
        assert m["megapixels"] == mp_exp

    # All 19 aspect ratios build schema-valid workflows
    for ar in H3_ASPECT_RATIOS:
        req = H3GenerationRequest(prompt=f"Aspect {ar}", mode="T2VA", aspect_ratio=ar, steps=6, megapixels=0.4)
        g, _ = build_h3_workflow(req, cfg)
        assert _validate_subset(g) == [], f"Schema validation failed for aspect ratio {ar}"
        fs = next(n for n in g.values() if n["class_type"] == "KeystoneH3Frameset")
        assert fs["inputs"]["aspect_ratio"] == ar


def test_hardware_agnostic_vram_guard_and_seed_lock():
    cfg = load_pipeline_config(STUDIO_ROOT / "nonexistent.json")
    # Default profile is auto (hardware-agnostic 24 GiB baseline)
    assert cfg.hardware.profile == "auto"
    assert cfg.hardware.vram_gib == 24.0
    assert cfg.hardware.vram_guard_max_mp == 0.5
    assert cfg.hardware.allow_vae_preview is False
    assert cfg.generation.seed == 0

    # Fixed seed 0 produces noise_seed == 0; seed -1 produces non-negative random seed
    g_zero, m_zero = build_h3_workflow(H3GenerationRequest(prompt="Fixed zero.", mode="T2VA", seed=0), cfg)
    assert _validate_subset(g_zero) == []
    noise_zero = next(n for n in g_zero.values() if n["class_type"] == "RandomNoise")
    assert noise_zero["inputs"]["noise_seed"] == 0
    assert m_zero["seed"] == 0

    g_rand, m_rand = build_h3_workflow(H3GenerationRequest(prompt="Random seed.", mode="T2VA", seed=-1), cfg)
    assert _validate_subset(g_rand) == []
    noise_rand = next(n for n in g_rand.values() if n["class_type"] == "RandomNoise")
    assert noise_rand["inputs"]["noise_seed"] >= 0
    assert m_rand["seed"] >= 0

    # On a 48 GiB profile, a 1.0MP 10s native-QKV run stays native (guard thresholds scale)
    cfg.hardware.profile = "gpu_48gb"
    cfg.hardware.gpu_name = "48 GiB GPU"
    cfg.hardware.vram_gib = 48.0
    cfg.hardware.vram_guard_max_mp = 1.5
    cfg.hardware.vram_guard_max_duration = 20.0
    cfg.hardware.allow_vae_preview = True

    req = H3GenerationRequest(
        prompt="High VRAM test.",
        mode="T2VA",
        duration=10.0,
        megapixels=1.0,
        attention_preset="h3_sol_quality",
        attention_overrides={"qkv_mode": "native"},
        seed=424242,
    )
    g, m = build_h3_workflow(req, cfg)
    assert _validate_subset(g) == []
    sparse = next(n for n in g.values() if n["class_type"] == "KeystoneCurveAttnSparse")
    assert sparse["inputs"]["selection"] == "sol-attn"
    assert sparse["inputs"]["qkv_mode"] == "native"
    assert not any("VRAM guard" in note for note in m["notes"])
    noise = next(n for n in g.values() if n["class_type"] == "RandomNoise")
    assert noise["inputs"]["noise_seed"] == 424242
    assert m["seed"] == 424242


def test_curveattn_steps_down_to_dense_without_sol():
    real = h3wf._sol_sparse_available
    h3wf._sol_sparse_available = lambda: False
    try:
        cfg = load_pipeline_config(STUDIO_ROOT / "nonexistent.json")
        req = H3GenerationRequest(
            prompt="Fresh install probe.",
            mode="T2VA",
            duration=5.0,
            aspect_ratio="16:9",
            attention_preset="h3_auto",
        )
        graph, meta = build_h3_workflow(req, cfg)
    finally:
        h3wf._sol_sparse_available = real
    assert meta["attention_preset"] == "h3_dense"
    class_types = {n["class_type"] for n in graph.values()}
    assert "KeystoneCurveAttnSparse" not in class_types
    assert "ModelAttentionBackend" in class_types
    assert any("sol_attn" in note for note in meta["notes"])
    assert _validate_subset(graph) == []


def test_sol_backend_probe_never_raises_and_reports_reason():
    import comfy_kitchen as ck
    from keystone_nodes.curve_attn import sparse as curve_sparse

    real = ck.sol_attn_is_available

    def _boom(*args, **kwargs):
        raise RuntimeError("boom")

    ck.sol_attn_is_available = _boom
    try:
        available, reason = curve_sparse._sol_backend_available()
    finally:
        ck.sol_attn_is_available = real
    assert available is False
    assert reason and "dense" in reason


def test_curveattn_sparse_dense_fallback_without_sol():
    import torch
    from keystone_nodes.curve_attn import sparse as curve_sparse

    calls = []

    def _dense(*args, **kwargs):
        calls.append((args, kwargs))
        return "dense-out"

    state = curve_sparse.SparseState(dense_attention=_dense, min_tokens=0)
    state.sol_available = False
    state.sol_unavailable_reason = "test GPU has no sol_attn; using dense"
    options = curve_sparse.publish({}, state, state.base_decision())
    override = curve_sparse.make_attention_override(state)
    q = torch.zeros((1, 64, 256), dtype=torch.float32)
    out = override(None, q, q, q, 2, transformer_options=options)
    assert out == "dense-out"
    assert calls, "dense backend must be invoked for the owned step"
    assert state.dense_calls == 1 and state.sparse_calls == 0
    assert state.last_reason == "test GPU has no sol_attn; using dense"


def test_keep_reference_audio_and_audio_refs_wire_into_graph():
    cfg = load_pipeline_config(STUDIO_ROOT / "nonexistent.json")
    req = H3GenerationRequest(
        prompt="Keep the street ambience.",
        mode="REF2VA",
        duration=7.0,
        aspect_ratio="16:9",
        attention_preset="h3_dense",
        ref_images=["glimmer_studio/ref1.png"],
        ref_videos=["glimmer_studio/clip1.mp4"],
        ref_audios=["glimmer_studio/music.wav"],
        use_video_audio=True,
    )
    graph, _ = build_h3_workflow(req, cfg)
    assert _validate_subset(graph) == []
    enc = next(n for n in graph.values() if n["class_type"] == "KeystoneReferenceEncodes")
    assert enc["inputs"]["ref_video_use_own_audio"] is True
    aud_keys = sorted(k for k in enc["inputs"] if k.startswith("ref_audios.ref_audio_"))
    assert len(aud_keys) == 1
    loader_id = next(nid for nid, n in graph.items() if n["class_type"] == "LoadAudio")
    assert enc["inputs"][aud_keys[0]] == [loader_id, 0]

    req_off = H3GenerationRequest(
        prompt="Fresh score.",
        mode="REF2VA",
        duration=7.0,
        aspect_ratio="16:9",
        attention_preset="h3_dense",
        ref_videos=["glimmer_studio/clip1.mp4"],
        use_video_audio=False,
    )
    graph_off, _ = build_h3_workflow(req_off, cfg)
    enc_off = next(n for n in graph_off.values() if n["class_type"] == "KeystoneReferenceEncodes")
    assert enc_off["inputs"]["ref_video_use_own_audio"] is False

    # Audio-only REF2VA wires LoadAudio cleanly and does not claim video-own-audio
    req_aud_only = H3GenerationRequest(
        prompt="Narrate to <Audio 1>.",
        mode="REF2VA",
        duration=5.0,
        aspect_ratio="16:9",
        attention_preset="h3_dense",
        ref_audios=["glimmer_studio/voice.wav"],
    )
    graph_aud, _ = build_h3_workflow(req_aud_only, cfg)
    assert _validate_subset(graph_aud) == []
    enc_aud = next(n for n in graph_aud.values() if n["class_type"] == "KeystoneReferenceEncodes")
    assert enc_aud["inputs"]["ref_video_use_own_audio"] is False
    assert "ref_audios.ref_audio_1" in enc_aud["inputs"]


def test_h3_guider_and_sampler_rework():
    cfg = load_pipeline_config(STUDIO_ROOT / "nonexistent.json")

    # Default cfg=1.0 -> BasicGuider (no ConditioningZeroOut / CFGGuider), res_multistep + flow_turbo
    g_turbo, m_turbo = build_h3_workflow(H3GenerationRequest(prompt="Turbo check.", mode="T2VA"), cfg)
    assert _validate_subset(g_turbo) == []
    ctypes_t = {n["class_type"] for n in g_turbo.values()}
    assert "BasicGuider" in ctypes_t
    assert "CFGGuider" not in ctypes_t and "ConditioningZeroOut" not in ctypes_t
    assert "KeystoneTurboPreset" not in ctypes_t
    assert m_turbo["sampler_name"] == "res_multistep"
    assert m_turbo["scheduler"] == "flow_turbo"
    ks = next(n for n in g_turbo.values() if n["class_type"] == "KSamplerSelect")
    assert ks["inputs"]["sampler_name"] == "res_multistep"

    # Legacy res4com_turbo migrates cleanly to res_multistep; cfg > 1.0 uses CFGGuider
    g_cfg, m_cfg = build_h3_workflow(
        H3GenerationRequest(prompt="Legacy + CFG.", mode="T2VA", cfg=2.5, sampler_name="res4com_turbo"),
        cfg,
    )
    assert _validate_subset(g_cfg) == []
    ctypes_c = {n["class_type"] for n in g_cfg.values()}
    assert "CFGGuider" in ctypes_c and "ConditioningZeroOut" in ctypes_c
    assert "KeystoneTurboPreset" not in ctypes_c
    assert m_cfg["sampler_name"] == "res_multistep"

    # ER-SDE emits SamplerER_SDE in ODE mode
    g_er, _ = build_h3_workflow(
        H3GenerationRequest(prompt="ER-SDE check.", mode="T2VA", sampler_name="er_sde", scheduler="power_shift"),
        cfg,
    )
    er = next(n for n in g_er.values() if n["class_type"] == "SamplerER_SDE")
    assert er["inputs"] == {"solver_type": "ODE", "max_stage": 3, "eta": 0.0, "s_noise": 1.0}


def test_video_edit_sends_the_video_to_the_text_encoder_and_the_picture_at_full_size():
    def sizes(prompt, qwen="none", image="0.6MP", pictures=1):
        cfg = PipelineConfig()
        cfg.cf3090.ref_qwen_size, cfg.cf3090.ref_image_size = qwen, image
        wf, meta = build_h3_workflow(
            H3GenerationRequest(prompt=prompt, mode="REF2VA", ref_videos=["v.mp4"], ref_images=["p.png"] * pictures), cfg,
        )
        assert (cfg.cf3090.ref_qwen_size, cfg.cf3090.ref_image_size) == (qwen, image)  # saved settings stay
        got = {(n["inputs"]["ref_qwen_size"], n["inputs"]["ref_image_size"])
               for n in wf.values() if n["class_type"].startswith("KeystoneReference")}
        assert len(got) == 1  # the encode node and the generation node agree
        return got.pop(), sum("Video edit" in n for n in meta["notes"])

    edit = "summary:\n[video editing + reference generation] The target video is an edited version of <Video 1>."
    assert sizes(edit) == (("0.1MP", "max"), 2)
    assert sizes(edit, qwen="0.4MP", image="native") == (("0.4MP", "native"), 0)
    assert sizes(edit, pictures=3) == (("0.1MP", "0.6MP"), 1)
    assert sizes("summary:\n[reference generation] A walk.") == (("none", "0.6MP"), 0)
