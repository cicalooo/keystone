"""Unit tests for MiniMax H3 Image (T2I, I2I, Ref-to-Image) workflow, stacks, HF recipes & VLM prompts."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))

from pipeline.config import H3ImageGenerationRequest, ModelStoreConfig, PipelineConfig, discover_local_models, load_pipeline_config
from pipeline.h3_image_workflow import build_h3_image_workflow, solve_h3_image_dimensions
from pipeline.h3_workflow import validate_workflow_against_object_info
from pipeline.hf_hub import load_curated_recipes
from pipeline.stacks import (
    DEFAULT_H3_IMAGE_STACK_ID,
    DEFAULT_H3_STACK_ID,
    DEFAULT_KREA2_STACK_ID,
    bind_downloaded_asset_to_stacks,
    build_stack_override_schema,
    evaluate_stack_readiness,
    load_stacks,
)
from pipeline.vision_llm import (
    H3_IMAGE_PROMPT_PRESETS,
    H3_IMAGE_SKILL_DIR,
    build_system_prompt,
    parse_h3_image_response,
)


def _touch(p: Path, data: bytes | None = None) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    if data is None and p.suffix == ".safetensors":
        hdr = json.dumps({"__metadata__": {"format": "pt"}}).encode("utf-8")
        data = struct.pack("<Q", len(hdr)) + hdr
    p.write_bytes(data if data is not None else b"{}")
    return p


def _cfg_with_h3_image() -> PipelineConfig:
    cfg = PipelineConfig()
    cfg.discovered_models = {
        "all_unets": ["minimax_h3_image_pruned_w4a8.safetensors"],
        "h3_image_unets": ["minimax_h3_image_pruned_w4a8.safetensors"],
        "text_encoders": ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"],
        "h3_clips": ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"],
        "vaes": ["minimax_h3_image_vae_fp16.safetensors"],
        "h3_image_vaes": ["minimax_h3_image_vae_fp16.safetensors"],
        "loras": ["style_test.safetensors"],
    }
    return cfg


def _synthetic_h3_image_object_info() -> dict:
    return {
        "KeystoneDiffusionModelLoader": {
            "input": {"required": {
                "model_name": [[]], "weight_dtype": [[]], "compute_dtype": [[]],
                "patch_cublaslinear": ["BOOLEAN"], "sage_attention": [[]], "enable_fp16_accumulation": ["BOOLEAN"],
            }, "optional": {"extra_state_dict": ["STRING"]}}
        },
        "KeystoneLoras": {"accept_all_inputs": True, "input": {"required": {"model": ["MODEL"], "quantized_layers": [[]]}}},
        "CLIPLoader": {"input": {"required": {"clip_name": [[]], "type": [[]]}, "optional": {"device": [[]]}}},
        "VAELoader": {"input": {"required": {"vae_name": [[]]}}},
        "LoadImage": {"input": {"required": {"image": [[]]}}},
        "ImageScale": {"input": {"required": {
            "image": ["IMAGE"], "upscale_method": [[]], "width": ["INT"], "height": ["INT"], "crop": [[]],
        }}},
        "VAEEncode": {"input": {"required": {"pixels": ["IMAGE"], "vae": ["VAE"]}}},
        "MiniMaxH3ImageConditioning": {
            "accept_all_inputs": True,
            "input": {"required": {
                "clip": ["CLIP"], "prompt": ["STRING"], "width": ["INT"], "height": ["INT"],
            }, "optional": {"vae": ["VAE"]}},
        },
        "BasicGuider": {"input": {"required": {"model": ["MODEL"], "conditioning": ["CONDITIONING"]}}},
        "RandomNoise": {"input": {"required": {"noise_seed": ["INT"]}}},
        "KSamplerSelect": {"input": {"required": {"sampler_name": [[]]}}},
        "BasicScheduler": {"input": {"required": {"model": ["MODEL"], "scheduler": [[]], "steps": ["INT"], "denoise": ["FLOAT"]}}},
        "SamplerCustomAdvanced": {"input": {"required": {"noise": ["NOISE"], "guider": ["GUIDER"], "sampler": ["SAMPLER"], "sigmas": ["SIGMAS"], "latent_image": ["LATENT"]}}},
        "VAEDecode": {"input": {"required": {"samples": ["LATENT"], "vae": ["VAE"]}}},
        "SaveImage": {"input": {"required": {"images": ["IMAGE"], "filename_prefix": ["STRING"]}}},
    }


def test_h3_image_dimensions_snap_32_and_cap_16mp():
    for ar in ("16:9", "9:16", "1:1", "21:9", "4:3"):
        for mp in (0.5, 4.0, 16.0):
            w, h = solve_h3_image_dimensions(ar, mp)
            assert w % 32 == 0 and h % 32 == 0
            assert w >= 256 and h >= 256
            assert w * h <= 4096 * 4096


def test_h3_image_t2i_ref_and_i2i_workflows():
    cfg = _cfg_with_h3_image()
    obj_info = _synthetic_h3_image_object_info()

    # 1. T2I mode
    req_t2i = H3ImageGenerationRequest(
        prompt="Wide architectural courtyard bathed in crisp morning light",
        mode="H3_IMG_T2I",
        aspect_ratio="16:9",
        megapixels=4.0,
        steps=6,
        seed=123,
    )
    g_t2i, m_t2i = build_h3_image_workflow(req_t2i, cfg)
    assert m_t2i["adapter"] == "minimax_h3_image"
    assert m_t2i["mode"] == "H3_IMG_T2I"
    assert m_t2i["cfg"] == 1.0
    assert m_t2i["denoise"] == 1.0
    ctypes = {n["class_type"] for n in g_t2i.values()}
    assert "MiniMaxH3ImageConditioning" in ctypes
    assert "MiniMaxH3SigmaShift" not in ctypes
    assert "KeystoneLivePreview" not in ctypes
    assert "KeystoneTurboPreset" not in ctypes
    clip_node = next(n for n in g_t2i.values() if n["class_type"] == "CLIPLoader")
    assert clip_node["inputs"]["type"] == "minimax"
    assert m_t2i["sampler_name"] == "euler"
    assert m_t2i["scheduler"] == "simple"
    assert m_t2i["steps"] == 6
    assert not validate_workflow_against_object_info(g_t2i, obj_info)

    # 1b. ER-SDE uses SamplerER_SDE ODE node cleanly
    g_er, m_er = build_h3_image_workflow(
        H3ImageGenerationRequest(prompt="ER-SDE H3 image.", sampler_name="er_sde", scheduler="beta"),
        cfg,
    )
    assert m_er["sampler_name"] == "er_sde"
    assert m_er["scheduler"] == "beta"
    er_node = next(n for n in g_er.values() if n["class_type"] == "SamplerER_SDE")
    assert er_node["inputs"] == {"solver_type": "ODE", "max_stage": 3, "eta": 0.0, "s_noise": 1.0}

    # 2. Ref-to-Image mode with up to 16 refs, match_source_size=True, anchor_ref_latents=False
    refs18 = [f"ref_{i}.png" for i in range(1, 19)]
    req_ref = H3ImageGenerationRequest(
        prompt="Combine character <Picture 1> into scene <Picture 2> with lighting from <Picture 16>",
        mode="H3_IMG_REF",
        anchor_ref_latents=False,
        match_source_size=True,
        ref_images=refs18,
    )
    g_ref, m_ref = build_h3_image_workflow(req_ref, cfg)
    assert m_ref["mode"] == "H3_IMG_REF"
    assert m_ref["ref_count"] == 16
    cond_ref = next(n for n in g_ref.values() if n["class_type"] == "MiniMaxH3ImageConditioning")
    assert "vae" not in cond_ref["inputs"]
    assert cond_ref["inputs"]["width"] == 0 and cond_ref["inputs"]["height"] == 0
    assert "images.image_1" in cond_ref["inputs"]
    assert "images.image_16" in cond_ref["inputs"]
    assert "images.image_17" not in cond_ref["inputs"]
    assert not validate_workflow_against_object_info(g_ref, obj_info)

    # 3. I2I mode encodes Picture 1 and uses denoise < 1.0
    req_i2i = H3ImageGenerationRequest(
        prompt="Repaint <Picture 1> with moody rain and neon reflections",
        mode="H3_IMG_I2I",
        denoise=0.65,
        anchor_ref_latents=True,
        ref_images=["source.png", "style.png"],
    )
    g_i2i, m_i2i = build_h3_image_workflow(req_i2i, cfg)
    assert m_i2i["mode"] == "H3_IMG_I2I"
    assert m_i2i["denoise"] == 0.65
    ctypes_i2i = {n["class_type"] for n in g_i2i.values()}
    assert "ImageScale" in ctypes_i2i and "VAEEncode" in ctypes_i2i
    sched = next(n for n in g_i2i.values() if n["class_type"] == "BasicScheduler")
    assert sched["inputs"]["denoise"] == 0.65
    samp = next(n for n in g_i2i.values() if n["class_type"] == "SamplerCustomAdvanced")
    enc_id = next(nid for nid, n in g_i2i.items() if n["class_type"] == "VAEEncode")
    assert samp["inputs"]["latent_image"] == [enc_id, 0]
    assert not validate_workflow_against_object_info(g_i2i, obj_info)


def test_h3_image_discovery_stack_migration_recipes_and_vlm(tmp_path):
    store = tmp_path / "models"
    _touch(store / "diffusion_models" / "minimax_h3_ref2va_pruned_w6a8.safetensors")
    _touch(store / "diffusion_models" / "minimax_h3_image_pruned_w4a8.safetensors")
    _touch(store / "text_encoders" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    _touch(store / "vae" / "minimax_h3_sol_vae_int8_convrot.safetensors")
    _touch(store / "vae" / "minimax_h3_audio_vae_fp32.safetensors")
    _touch(store / "vae" / "minimax_h3_image_vae_fp16.safetensors")

    disc = discover_local_models(model_stores=ModelStoreConfig(comfy_model_dirs=[str(store)], llm_model_dirs=[]))
    assert disc["h3_image_unets"] == ["minimax_h3_image_pruned_w4a8.safetensors"]
    assert "minimax_h3_image_pruned_w4a8.safetensors" not in disc["h3_unets"]
    assert disc["h3_image_vaes"] == ["minimax_h3_image_vae_fp16.safetensors"]
    assert disc["h3_clips"] == ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"]

    # v1 stacks.json auto-migrates to include minimax_h3_image_studio
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    v1_stacks = state_dir / "stacks.json"
    v1_stacks.write_text(json.dumps({
        "version": 1,
        "stacks": [
            {"id": DEFAULT_H3_STACK_ID, "name": "H3", "modality": "video", "adapter": "minimax_h3", "components": {}},
            {"id": DEFAULT_KREA2_STACK_ID, "name": "Krea2", "modality": "image", "adapter": "krea2_turbo_kredit", "components": {}, "edit_defaults": {"ref_boost": 2.0}},
        ],
    }), encoding="utf-8")

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({
        "state_dir": str(state_dir),
        "model_stores": {"comfy_model_dirs": [str(store)], "llm_model_dirs": []},
        "comfy": {"comfy_root": str(tmp_path / "no_comfy")},
    }), encoding="utf-8")
    cfg = load_pipeline_config(cfg_path)
    stacks = load_stacks(cfg, cfg.discovered_models)
    by_id = {s["id"]: s for s in stacks}
    assert DEFAULT_H3_IMAGE_STACK_ID in by_id
    h3img_stack = by_id[DEFAULT_H3_IMAGE_STACK_ID]
    assert h3img_stack["components"]["unet"] == "minimax_h3_image_pruned_w4a8.safetensors"
    assert h3img_stack["components"]["clip"] == "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    assert h3img_stack["components"]["vae"] == "minimax_h3_image_vae_fp16.safetensors"
    assert evaluate_stack_readiness(h3img_stack, cfg.discovered_models)["ready"] is True

    # v1 Krea 2 stack also migrated ref_boost=2.0 -> None + profile_boosts
    k2_mig = by_id[DEFAULT_KREA2_STACK_ID]
    assert k2_mig["edit_defaults"]["ref_boost"] is None
    assert k2_mig["edit_defaults"]["profile_boosts"]["general_v2"] == 4.0

    schema = build_stack_override_schema(h3img_stack, cfg.discovered_models)
    keys = {f["key"] for f in schema["fields"]}
    assert {"components.unet", "components.clip", "components.vae", "loader.compute_dtype"} <= keys
    assert not any(k.startswith(("defaults.", "edit_defaults.")) for k in keys)
    unet_field = next(f for f in schema["fields"] if f["key"] == "components.unet")
    assert unet_field["options"][0] == "minimax_h3_image_pruned_w4a8.safetensors"
    assert "minimax_h3_ref2va_pruned_w6a8.safetensors" in unet_field["options"]
    vae_field = next(f for f in schema["fields"] if f["key"] == "components.vae")
    assert "minimax_h3_sol_vae_int8_convrot.safetensors" in vae_field["options"]

    # Auto-bind INT8 H3 Image UNET
    _touch(store / "diffusion_models" / "minimax_h3_image_pruned_int8_convrot.safetensors")
    stacks2, bound = bind_downloaded_asset_to_stacks(
        cfg, stacks, filename="minimax_h3_image_pruned_int8_convrot.safetensors", subdir="diffusion_models"
    )
    assert bound is True
    assert next(s for s in stacks2 if s["id"] == DEFAULT_H3_IMAGE_STACK_ID)["components"]["unet"] == "minimax_h3_image_pruned_int8_convrot.safetensors"

    # Curated HF recipes expose minimax_h3_image_w4a8 with clip installed & H3 video UNET/VAE as local_candidates
    recipes = load_curated_recipes(cfg.discovered_models, 24.0)
    rec = next(r for r in recipes if r["id"] == "minimax_h3_image_w4a8")
    unet_file = next(f for f in rec["files"] if f["slot"] == "unet")
    assert "minimax_h3_ref2va_pruned_w6a8.safetensors" in unet_file["local_candidates"]
    clip_file = next(f for f in rec["files"] if f["slot"] == "clip")
    assert clip_file["installed"] is True

    # Browser duplicate download naming e.g. ' (1).safetensors' is also matched as installed
    dup_disc = {
        "all_unets": ["minimax_h3_ref2va_pruned_w6a8.safetensors"],
        "h3_unets": ["minimax_h3_ref2va_pruned_w6a8.safetensors"],
        "h3_image_unets": [],
        "text_encoders": ["qwen3vl_32b_minimax_h3_nvfp4_awq (1).safetensors"],
        "h3_clips": ["qwen3vl_32b_minimax_h3_nvfp4_awq (1).safetensors"],
        "vaes": ["minimax_h3_sol_vae_int8_convrot.safetensors"],
        "video_vaes": ["minimax_h3_sol_vae_int8_convrot.safetensors"],
        "h3_image_vaes": [],
    }
    dup_rec = next(r for r in load_curated_recipes(dup_disc, 24.0) if r["id"] == "minimax_h3_image_w4a8")
    dup_clip = next(f for f in dup_rec["files"] if f["slot"] == "clip")
    assert dup_clip["installed"] is True
    assert dup_clip["matched_local"] == "qwen3vl_32b_minimax_h3_nvfp4_awq (1).safetensors"

    # VLM H3 Image contract + parser
    sys_ref, kind_ref = build_system_prompt(
        "h3_img_auto",
        mode="H3_IMG_REF",
        duration=0,
        aspect_ratio="4:3",
        attachments=[{"kind": "image", "filename": "p1.png"}, {"kind": "image", "filename": "p2.png"}],
        megapixels=4.0,
        steps=6,
        modality="image",
        image_adapter="minimax_h3_image",
    )
    assert kind_ref == "h3_img_edit"
    assert "<Picture 1>" in sys_ref
    parsed = parse_h3_image_response(
        "Mode: H3_IMG_REF\nAspect ratio: 4:3\n\n```prompt\nPlace the person from <Picture 1> onto <Picture 2>.\n```"
    )
    assert parsed.mode == "H3_IMG_REF"
    assert parsed.aspect_ratio == "4:3"
    assert "<Picture 1>" in parsed.enhanced_prompt


def test_h3_custom_synced_aspect_ratio_image_and_video():
    from pipeline.config import H3GenerationRequest
    from pipeline.h3_workflow import build_h3_workflow

    # H3 Image custom ratio ("9:7")
    w, h = solve_h3_image_dimensions("9:7", 4.0)
    assert w % 32 == 0 and h % 32 == 0 and w > h
    cfg_img = _cfg_with_h3_image()
    _, meta_img = build_h3_image_workflow(
        H3ImageGenerationRequest(prompt="Wide portrait", mode="H3_IMG_T2I", aspect_ratio="9:7", megapixels=4.0),
        cfg_img,
    )
    assert meta_img["aspect_ratio"] == "9:7"
    assert meta_img["width"] == w and meta_img["height"] == h

    # H3 Video custom ratio ("9:7") uses KeystoneH3Frameset 'scale dimensions'
    cfg_vid = PipelineConfig()
    g_vid, meta_vid = build_h3_workflow(
        H3GenerationRequest(prompt="Custom ratio video", mode="T2VA", aspect_ratio="9:7", duration=5.0),
        cfg_vid,
    )
    frameset = next(n for n in g_vid.values() if n["class_type"] == "KeystoneH3Frameset")
    assert frameset["inputs"]["size_by"] == "scale dimensions"
    assert frameset["inputs"]["size_by.width"] > frameset["inputs"]["size_by.height"]
    assert meta_vid["aspect_ratio"] == "9:7"


def _h3_image_system(preset: str, mode: str, n_images: int) -> str:
    return build_system_prompt(
        preset, mode=mode, duration=0, aspect_ratio="4:3", modality="image", image_adapter="minimax_h3_image",
        attachments=[{"kind": "image", "filename": f"p{i}.png"} for i in range(n_images)],
    )[0]


def test_h3_image_contracts_are_built_on_the_minimax_skill():
    t2i_guide = (H3_IMAGE_SKILL_DIR / "references" / "t2i-en.txt").read_text(encoding="utf-8").strip()
    edit_guide = (H3_IMAGE_SKILL_DIR / "references" / "edit-en.txt").read_text(encoding="utf-8").strip()

    assert list(H3_IMAGE_PROMPT_PRESETS) == [
        "h3_img_auto", "h3_img_scene", "h3_img_design", "h3_img_exact", "h3_img_sequence",
    ]
    for key, info in H3_IMAGE_PROMPT_PRESETS.items():
        for mode, n_images, guide, other in (
            ("H3_IMG_T2I", 0, t2i_guide, edit_guide),
            ("H3_IMG_REF", 2, edit_guide, t2i_guide),
            ("H3_IMG_I2I", 1, edit_guide, t2i_guide),
        ):
            system = _h3_image_system(key, mode, n_images)
            assert guide in system and other not in system, (key, mode)
            assert "## Writing rules" in system and "## Final check" in system
            # The skill's agent-only steps (MiniMax API rendering, its own reply format) must not reach the writer.
            assert "MINIMAX_API_KEY" not in system and "## Output format" not in system
            assert system.endswith(info["extra"])  # last, so a contract's own direction overrides the guide


def test_h3_image_contract_carries_only_the_active_modes_rules():
    headings = {
        "H3_IMG_T2I": "### Text to image",
        "H3_IMG_REF": "### Reference to image",
        "H3_IMG_I2I": "### Image to image",
    }
    for mode, n_images in (("H3_IMG_T2I", 0), ("H3_IMG_REF", 3), ("H3_IMG_I2I", 1)):
        system = _h3_image_system("h3_img_auto", mode, n_images)
        assert [m for m, h in headings.items() if h in system] == [mode]
        assert f"Mode: {mode}\n" in system  # the reply template names the live mode
    # No attachments always means text to image, whatever the toggle still says.
    assert headings["H3_IMG_T2I"] in _h3_image_system("h3_img_auto", "H3_IMG_REF", 0)


def test_removed_h3_image_contract_falls_back_to_auto():
    assert _h3_image_system("h3_img_editorial", "H3_IMG_T2I", 0) == _h3_image_system("h3_img_auto", "H3_IMG_T2I", 0)


def test_h3_image_multi_paragraph_prompt_survives_parsing():
    body = 'A clean poster.\n\nAcross the top, the title "Open Late".\n\nBelow it, a street at night.'
    parsed = parse_h3_image_response(f"Mode: H3_IMG_T2I\nAspect ratio: 3:4\n\n```prompt\n{body}\n```")
    assert parsed.enhanced_prompt == body
