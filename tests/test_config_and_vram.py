"""Tests for pipeline configuration, local model auto-discovery, and RTX 3090 VRAM headroom."""
from __future__ import annotations

import json
import sys
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from pipeline.config import (
    ModelStoreConfig,
    ATTENTION_PRESETS,
    CACHE_PRESETS,
    estimate_glimmer_vram_gib,
    load_pipeline_config,
    save_pipeline_config,
    snap_h3_duration,
)


def test_tier_a_plus_headroom_budget():
    # 30B Vision-Language GGUF (11.94 GiB) + mmproj-Q8_0 (1.91 GiB) + CPU embed @ 64K ctx
    b = estimate_glimmer_vram_gib(
        weights_gib=11.94,
        mmproj_gib=1.91,
        context_len=65536,
        kv_type="q8_0",
        cpu_embed=True,
        cpu_mmproj=False,
    )
    assert b.fits is True
    assert b.peak_llm_gib <= 16.5
    assert b.headroom_gib >= 7.5
    assert not b.warnings


def test_oversized_quant_warns_and_fails_headroom():
    # Q4_K_XL (19.7 GiB) + F16 mmproj (3.58 GiB) all GPU -> must flag OOM risk
    b = estimate_glimmer_vram_gib(
        weights_gib=19.7,
        mmproj_gib=3.58,
        context_len=32768,
        kv_type="f16",
        cpu_embed=False,
        cpu_mmproj=False,
    )
    assert b.fits is False
    assert b.warnings


def _write_dummy_safetensors(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")


def _write_dummy_gguf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 64)


def test_local_comfy_model_discovery_and_gguf_present(tmp_path):
    default_cfg = load_pipeline_config(tmp_path / "nonexistent_for_defaults.json")
    assert default_cfg.hardware.profile == "auto"
    assert default_cfg.generation.mode == "T2VA"
    assert default_cfg.generation.duration == 5.0
    assert default_cfg.generation.aspect_ratio == "2:3"
    assert default_cfg.krea2.aspect_ratio == "2:3"
    assert default_cfg.h3_image.aspect_ratio == "2:3"
    assert default_cfg.moss_image.aspect_ratio == "2:3"
    assert default_cfg.cf3090.megapixels == 0.4
    assert default_cfg.generation.steps == 6
    assert default_cfg.generation.seed == 0
    assert default_cfg.generation.sampler_name == "res_multistep"
    assert default_cfg.generation.scheduler == "flow_turbo"
    assert default_cfg.attention.preset == "h3_auto"
    assert default_cfg.attention.cache_preset == "off"
    assert default_cfg.llm.context_length == 32768
    assert default_cfg.llm.max_tokens == 8192
    assert default_cfg.llm.reasoning_strength == "high"
    assert default_cfg.comfy.default_tae_decoder == "auto"
    assert default_cfg.live_preview.vae_preview == "off"
    assert default_cfg.generation.loras == []

    # Build a synthetic ComfyUI + LLM store in tmp_path
    from pipeline.config import PipelineConfig

    models_dir = tmp_path / "models"
    llm_dir = tmp_path / "llm"
    _write_dummy_safetensors(models_dir / "diffusion_models" / "minimax_h3_base.safetensors")
    _write_dummy_safetensors(models_dir / "text_encoders" / "qwen3vl_minimax_h3.safetensors")
    _write_dummy_safetensors(models_dir / "vae" / "minimax_h3_sol_vae.safetensors")
    _write_dummy_safetensors(models_dir / "vae" / "minimax_h3_audio_vae.safetensors")
    _write_dummy_safetensors(models_dir / "vae_approx" / "taeh3_taehv.safetensors")
    _write_dummy_safetensors(models_dir / "loras" / "minimax_h3_style.safetensors")
    _write_dummy_gguf(llm_dir / "vision-model-q4.gguf")
    _write_dummy_gguf(llm_dir / "mmproj-vision-q8_0.gguf")

    cfg_file = tmp_path / "synth_config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "model_stores": {
                    "comfy_model_dirs": [str(models_dir)],
                    "llm_model_dirs": [str(llm_dir)],
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = load_pipeline_config(cfg_file)
    assert cfg.comfy.default_unet == "minimax_h3_base.safetensors"
    assert cfg.comfy.default_clip == "qwen3vl_minimax_h3.safetensors"
    assert cfg.comfy.default_video_vae == "minimax_h3_sol_vae.safetensors"
    assert cfg.comfy.default_audio_vae == "minimax_h3_audio_vae.safetensors"
    assert "taeh3_taehv.safetensors" in cfg.discovered_models["tae_decoders"]
    assert cfg.comfy.default_tae_decoder == "auto"

    # Verify synthetic GGUF and mmproj discovered and valid
    q_path = Path(cfg.llm.model_path)
    m_path = Path(cfg.llm.mmproj_path)
    assert q_path.is_file()
    assert m_path.is_file()
    assert q_path.read_bytes()[:4] == b"GGUF"
    assert m_path.read_bytes()[:4] == b"GGUF"


def test_attention_and_cache_presets_complete():
    expected = {"h3_auto", "h3_sol_quality", "h3_sol_fast", "h3_sla", "h3_vsa", "h3_dense"}
    assert set(ATTENTION_PRESETS.keys()) == expected
    assert "turbo_safe" in CACHE_PRESETS
    assert "off" in CACHE_PRESETS
    assert "manual" in CACHE_PRESETS


def test_corrupted_clip_excluded_and_config_roundtrip(tmp_path):
    from pipeline.config import PipelineConfig

    models_dir = tmp_path / "models"
    (models_dir / "text_encoders").mkdir(parents=True)
    # Corrupted safetensors header must be excluded and recorded in corrupted_models
    (models_dir / "text_encoders" / "corrupt_clip.safetensors").write_bytes(b"\x04\x00\x00\x00\x00\x00\x00\x00bad!")
    _write_dummy_safetensors(models_dir / "diffusion_models" / "minimax_h3_base.safetensors")
    _write_dummy_safetensors(models_dir / "text_encoders" / "healthy_minimax_h3_clip.safetensors")
    _write_dummy_safetensors(models_dir / "vae" / "minimax_h3_sol_vae.safetensors")
    _write_dummy_safetensors(models_dir / "vae" / "minimax_h3_audio_vae.safetensors")
    _write_dummy_safetensors(models_dir / "loras" / "minimax_h3_lora.safetensors")

    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps({"model_stores": {"comfy_model_dirs": [str(models_dir)], "llm_model_dirs": []}}),
        encoding="utf-8",
    )
    cfg = load_pipeline_config(cfg_file)
    assert "corrupt_clip.safetensors" not in cfg.discovered_models["text_encoders"]
    assert any("corrupt_clip.safetensors" in x for x in cfg.discovered_models["corrupted_models"])
    assert "healthy_minimax_h3_clip.safetensors" in cfg.discovered_models["text_encoders"]
    assert cfg.discovered_models["video_vaes"][0] == "minimax_h3_sol_vae.safetensors"
    assert cfg.discovered_models["audio_vaes"][0] == "minimax_h3_audio_vae.safetensors"
    assert cfg.discovered_models["loras"]

    # Modify model, VAE, CLIP, attention patch, and CF Loras stack -> save -> reload
    cfg.comfy.default_unet = cfg.discovered_models["h3_unets"][0]
    cfg.comfy.unet_weight_dtype = "fp8_e4m3fn"
    cfg.comfy.compute_dtype = "fp16"
    cfg.comfy.enable_fp16_accumulation = False
    cfg.comfy.clip_device = "cpu"
    cfg.attention.keep_percent = 15.0
    cfg.attention.protect_audio = True
    cfg.attention.cache_preset = "manual"
    cfg.attention.cache_threshold = 0.04
    cfg.generation.steps = 10
    cfg.generation.duration = 6.5
    cfg.generation.h3_snap_mode = "down"
    cfg.generation.lora_quantized_layers = "branch"
    cfg.generation.loras = [{"on": True, "lora": cfg.discovered_models["loras"][0], "strength": 0.75}]
    save_pipeline_config(cfg)

    reloaded = load_pipeline_config(cfg_file)
    assert reloaded.comfy.default_unet == cfg.comfy.default_unet
    assert reloaded.comfy.unet_weight_dtype == "fp8_e4m3fn"
    assert reloaded.comfy.compute_dtype == "fp16"
    assert reloaded.comfy.enable_fp16_accumulation is False
    assert reloaded.comfy.clip_device == "cpu"
    assert reloaded.attention.keep_percent == 15.0
    assert reloaded.attention.protect_audio is True
    assert reloaded.attention.cache_preset == "manual"
    assert reloaded.attention.cache_threshold == 0.04
    assert reloaded.generation.steps == 10
    assert reloaded.generation.duration == 6.5
    assert reloaded.generation.h3_snap_mode == "down"
    assert reloaded.generation.lora_quantized_layers == "branch"
    assert reloaded.generation.loras == [{"on": True, "lora": cfg.discovered_models["loras"][0], "strength": 0.75}]


def test_h3_17k_plus_5_duration_snapping_math():
    # 5s = 120f -> down=107, nearest=124, up=124
    assert snap_h3_duration(5.0, "down") == (107, 4.46)
    assert snap_h3_duration(5.0, "nearest") == (124, 5.17)
    assert snap_h3_duration(5.0, "up") == (124, 5.17)
    # 8s = 192f is exact 17*11 + 5
    assert snap_h3_duration(8.0, "down") == (192, 8.0)
    assert snap_h3_duration(8.0, "nearest") == (192, 8.0)
    assert snap_h3_duration(8.0, "up") == (192, 8.0)
    # 6s = 144f -> nearest=141 (5.88s); 10s = 240f -> nearest=243 (10.12s); 2.5s = 60f -> nearest=56 (2.33s)
    assert snap_h3_duration(6.0, "nearest") == (141, 5.88)
    # H3 is trained on clips up to 15 s: every longer request renders as the 15 s grid length.
    assert snap_h3_duration(15.0, "nearest") == (362, 15.08)
    assert snap_h3_duration(60.0, "up") == (362, 15.08)
    assert snap_h3_duration(60.0, "down") == (345, 14.38)
    assert snap_h3_duration(10.0, "nearest") == (243, 10.12)
    assert snap_h3_duration(2.5, "nearest") == (56, 2.33)
    # Every snapped value must satisfy n >= 5 and n % 17 == 5
    for s in (0.5, 1.0, 3.2, 7.5, 12.0, 20.0, 45.0):
        for mode in ("down", "nearest", "up"):
            n, _ = snap_h3_duration(s, mode)
            assert n >= 5 and n % 17 == 5


def test_settings_persist_across_restart_ninfer_tae_and_image_configs(tmp_path):
    """Restarting (load_pipeline_config) must preserve ninfer backend, live_preview.tae_decoder,
    krea2 edit/sampling fields, h3_image.prompt_preset, and use_video_audio=False."""
    from pipeline.config import PipelineConfig

    models_dir = tmp_path / "models"
    (models_dir / "vae_approx").mkdir(parents=True)
    (models_dir / "llm").mkdir(parents=True)
    _write_dummy_safetensors(models_dir / "vae_approx" / "custom_tae.safetensors")
    ninfer_path = models_dir / "llm" / "qwen4-test.ninfer"
    ninfer_path.write_bytes(b"NINF" + b"\0" * 16)

    cfg_file = tmp_path / "config.json"
    cfg = PipelineConfig(config_path=str(cfg_file), state_dir=str(tmp_path / "state"))
    cfg.comfy.comfy_root = str(tmp_path / "no_comfy")
    cfg.model_stores.comfy_model_dirs = [str(models_dir)]
    cfg.model_stores.llm_model_dirs = [str(models_dir / "llm")]
    cfg.llm.backend = "ninfer"
    cfg.llm.ninfer_model_path = str(ninfer_path)
    cfg.llm.max_tokens = 12288
    cfg.llm.video_fps = 3.0
    cfg.live_preview.tae_decoder = "custom_tae.safetensors"
    cfg.comfy.default_tae_decoder = "custom_tae.safetensors"
    cfg.generation.use_video_audio = False
    cfg.krea2.prompt_preset = "krea2_photoreal"
    cfg.krea2.edit_profile = "general_v2"
    cfg.krea2.ref_boost = 3.5
    cfg.krea2.ref_boost_first = 1.4
    cfg.krea2.grounding_px = 1024
    cfg.krea2.fit_mode = "crop (legacy)"
    cfg.krea2.ref_position = "beside (right of target)"
    cfg.krea2.bypass_edit = True
    cfg.h3_image.prompt_preset = "h3_img_scene"
    save_pipeline_config(cfg)

    reloaded = load_pipeline_config(cfg_file)
    assert reloaded.llm.backend == "ninfer"
    assert reloaded.llm.ninfer_model_path == str(ninfer_path)
    assert reloaded.llm.max_tokens == 12288
    assert reloaded.llm.video_fps == 3.0
    assert reloaded.live_preview.tae_decoder == "custom_tae.safetensors"
    assert reloaded.comfy.default_tae_decoder == "custom_tae.safetensors"
    assert reloaded.generation.use_video_audio is False
    assert reloaded.krea2.prompt_preset == "krea2_photoreal"
    assert reloaded.krea2.edit_profile == "general_v2"
    assert reloaded.krea2.ref_boost == 3.5
    assert reloaded.krea2.ref_boost_first == 1.4
    assert reloaded.krea2.grounding_px == 1024
    assert reloaded.krea2.fit_mode == "crop (legacy)"
    assert reloaded.krea2.ref_position == "beside (right of target)"
    assert reloaded.krea2.bypass_edit is True
    assert reloaded.h3_image.prompt_preset == "h3_img_scene"


def test_legacy_res4com_migration_and_krea2_sampler_lock(tmp_path):
    cfg_file = tmp_path / "legacy_config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "generation": {
                    "sampler_name": "res4com_turbo",
                    "scheduler": "ddim_uniform",
                },
                "krea2": {
                    "sampler_name": "er_sde",
                    "scheduler": "power_shift",
                    "steps": 16,
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = load_pipeline_config(cfg_file)
    assert cfg.generation.sampler_name == "res_multistep"
    assert cfg.generation.scheduler == "flow_turbo"
    assert cfg.krea2.sampler_name == "euler"
    assert cfg.krea2.scheduler == "simple"
    assert cfg.krea2.steps == 8
