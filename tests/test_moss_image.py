"""MOSS Image (Turbo T2I + BBOX layout) stack, workflow, contracts, and recipe tests."""
from __future__ import annotations

import json

from pipeline.config import MossImageGenerationRequest, PipelineConfig
from pipeline.hf_hub import load_curated_recipes
from pipeline.moss_workflow import build_moss_workflow, solve_moss_dimensions
from pipeline.stacks import (
    build_stack_override_schema,
    evaluate_stack_readiness,
    synthesize_default_stacks,
)
from pipeline.vision_llm import (
    MOSS_IMAGE_PROMPT_PRESETS,
    build_system_prompt,
    parse_moss_image_response,
)

FAKE_DISC = {
    "all_unets": ["Dirty-MossV3-CONVROT8.safetensors"],
    "text_encoders": ["qwen3.5_9b_int8_convrot.safetensors"],
    "vaes": ["flux2-vae_small.safetensors"],
    "moss_unets": ["Dirty-MossV3-CONVROT8.safetensors"],
    "moss_clips": ["qwen3.5_9b_int8_convrot.safetensors"],
    "moss_vaes": ["flux2-vae_small.safetensors"],
    "diffusion_models": ["Dirty-MossV3-CONVROT8.safetensors"],
    "loras": ["moss_image_base_dmd2_v2_bf16.safetensors"],
}


def test_moss_dimensions_are_multiple_of_16_within_4mp():
    for ar, mp in [("16:9", 1.0), ("1:1", 4.0), ("9:16", 0.25), ("4:5", 2.0)]:
        w, h = solve_moss_dimensions(ar, mp)
        assert w % 16 == 0 and h % 16 == 0
        assert 0 < w * h <= 4_000_000
        assert w >= 256 and h >= 256


def test_moss_workflow_graph_shape_and_canvas_override():
    cfg = PipelineConfig()
    cfg.discovered_models = FAKE_DISC
    graph, meta = build_moss_workflow(
        MossImageGenerationRequest(prompt="A red bicycle.", seed=7), cfg
    )
    class_types = {n["class_type"] for n in graph.values()}
    assert "CLIPLoader" in class_types and "VAELoader" in class_types
    clip_loader = next(n for n in graph.values() if n["class_type"] == "CLIPLoader")
    assert clip_loader["inputs"]["type"] == "moss_image"
    assert class_types <= {
        "KeystoneDiffusionModelLoader", "KeystoneLoras", "LoraLoaderBypassModelOnly", "TorchCompileModel",
        "ModelSamplingAuraFlow", "CLIPLoader", "VAELoader", "CLIPTextEncode",
        "EmptyFlux2LatentImage", "BasicGuider", "RandomNoise", "KSamplerSelect",
        "BasicScheduler", "SamplerCustomAdvanced", "VAEDecode", "SaveImage",
    }
    # CFG 1.0 Turbo: exactly one conditioning node, no negative branch.
    assert sum(1 for n in graph.values() if n["class_type"] == "CLIPTextEncode") == 1
    assert meta["cfg"] == 1.0 and meta["adapter"] == "moss_image" and meta["mode"] == "MOSS_T2I"
    # DMD2-trained sampling: lcm/simple/8/CFG1, shift 4.4817, bypass-loaded LoRA auto-bound.
    assert meta["sampler_name"] == "lcm" and meta["scheduler"] == "simple" and meta["steps"] == 8
    assert meta["shift"] == 4.4817
    assert meta["dmd2_lora"] == "moss_image_base_dmd2_v2_bf16.safetensors"
    bypass = next(n for n in graph.values() if n["class_type"] == "LoraLoaderBypassModelOnly")
    assert bypass["inputs"]["strength_model"] == 1.0
    assert "KeystoneLoras" not in class_types  # DMD2 must not go through the merging loader
    shift_node = next(n for n in graph.values() if n["class_type"] == "ModelSamplingAuraFlow")
    assert shift_node["inputs"]["shift"] == 4.4817

    # BBOX canvas override honored only when both dims are valid /16 within 4MP.
    _, meta2 = build_moss_workflow(
        MossImageGenerationRequest(prompt="layout", width=1536, height=1024), cfg
    )
    assert (meta2["width"], meta2["height"]) == (1536, 1024)
    _, meta3 = build_moss_workflow(
        MossImageGenerationRequest(prompt="layout", width=1535, height=1024), cfg
    )
    assert (meta3["width"], meta3["height"]) != (1535, 1024)
    assert any("ignored" in n for n in meta3["notes"])

    # Explicitly disabling the DMD2 LoRA row suppresses auto-bind (standalone checkpoint path).
    graph_off, meta_off = build_moss_workflow(
        MossImageGenerationRequest(
            prompt="x", seed=1,
            loras=[{"on": False, "lora": "moss_image_base_dmd2_v2_bf16.safetensors", "strength": 1.0}],
        ),
        cfg,
    )
    assert meta_off["dmd2_lora"] is None
    assert "LoraLoaderBypassModelOnly" not in {n["class_type"] for n in graph_off.values()}


def test_moss_default_stack_readiness_and_schema(tmp_path):
    cfg = PipelineConfig(state_dir=str(tmp_path / "state"))
    stacks = synthesize_default_stacks(cfg, FAKE_DISC)
    moss = next(s for s in stacks if s.get("adapter") == "moss_image")
    assert moss["components"]["unet"] == "Dirty-MossV3-CONVROT8.safetensors"
    assert moss["components"]["clip"] == "qwen3.5_9b_int8_convrot.safetensors"
    assert moss["components"]["vae"] == "flux2-vae_small.safetensors"
    assert moss["defaults"]["cfg"] == 1.0
    assert moss["defaults"]["aspect_ratio"] == "2:3"
    assert moss["defaults"]["sampler_name"] == "lcm" and moss["defaults"]["shift"] == 4.4817
    assert moss["defaults"]["loras"] == [
        {"on": True, "lora": "moss_image_base_dmd2_v2_bf16.safetensors", "strength": 1.0}
    ]

    ready = evaluate_stack_readiness(moss, FAKE_DISC)
    assert ready["ready"] is True and ready["missing"] == []

    not_ready = evaluate_stack_readiness(moss, {**FAKE_DISC, "vaes": []})
    assert not_ready["ready"] is False
    assert {m["slot"] for m in not_ready["missing"]} == {"vae"}

    schema = build_stack_override_schema(moss, FAKE_DISC)
    keys = {f["key"] for f in schema["fields"]}
    assert {"components.unet", "components.clip", "components.vae"} <= keys
    assert not any(k.startswith("components.edit_loras") for k in keys)


def test_moss_recipe_pins_clip_and_vae_required():
    recipes = load_curated_recipes(FAKE_DISC, 24.0)
    rec = next(r for r in recipes if r["id"] == "moss_image_turbo_int8")
    by_slot = {f["slot"]: f for f in rec["files"]}
    assert by_slot["clip"]["filename"] == "qwen3.5_9b_int8_convrot.safetensors"
    assert by_slot["clip"]["required"] is True and by_slot["clip"]["installed"] is True
    assert by_slot["vae"]["filename"] == "flux2-vae_small.safetensors"
    assert by_slot["vae"]["required"] is True and by_slot["vae"]["installed"] is True
    # Base UNET is the optional fallback; the user's existing checkpoint is not required.
    assert by_slot["unet"]["required"] is False
    assert rec["required_ready"] is True

    dmd2 = next(r for r in recipes if r["id"] == "moss_image_dmd2_lora")
    assert dmd2["repo"] == "data-archetype/moss_image_base_dmd2"
    dmd2_file = dmd2["files"][0]
    assert dmd2_file["slot"] == "dmd2_lora" and dmd2_file["subdir"] == "loras"
    assert dmd2_file["filename"] == "moss_image_base_dmd2_v2_bf16.safetensors"
    assert dmd2_file["installed"] is True and dmd2["required_ready"] is True


def test_moss_auto_contract_is_faithful_default_and_parser():
    assert MOSS_IMAGE_PROMPT_PRESETS["moss_auto"]["label"] == "Auto Contract (MOSS Image)"
    system, guide_kind = build_system_prompt(
        "moss_auto",
        mode="MOSS_T2I",
        duration=8,
        aspect_ratio="16:9",
        modality="image",
        image_adapter="moss_image",
        megapixels=1.0,
        steps=8,
    )
    assert guide_kind == "moss_t2i"
    assert "MOSS_T2I" in system
    assert "Faithful to the user's prose" in system
    assert "never invent" in system.lower()

    # Unknown preset falls back to the faithful Auto contract, never Krea2.
    system2, _ = build_system_prompt(
        "bogus", mode="MOSS_T2I", duration=8, aspect_ratio="16:9",
        modality="image", image_adapter="moss_image",
    )
    assert "MOSS IMAGE OUTPUT CONTRACT" in system2

    parsed = parse_moss_image_response(
        "Mode: MOSS_T2I\nAspect ratio: 4:5\n\n```prompt\nA red bike beside a blue door.\n```\n"
    )
    assert parsed.mode == "MOSS_T2I"
    assert parsed.aspect_ratio == "4:5"
    assert parsed.enhanced_prompt == "A red bike beside a blue door."


def test_moss_layout_json_prompt_round_trips_through_builder():
    # What the BBOX editor compiles: summary caption + yxyx abs_centralized items.
    layout = json.dumps({
        "summary": {"caption": "A travel poster."},
        "items": [{
            "label": "text", "caption": "Title.", "text": "EXPLORE",
            "bbox": [-288, -592, 352, 32],
        }],
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    })
    cfg = PipelineConfig()
    cfg.discovered_models = FAKE_DISC
    _, meta = build_moss_workflow(
        MossImageGenerationRequest(prompt=layout, width=1536, height=1024), cfg
    )
    assert meta["prompt"] == layout
    assert (meta["width"], meta["height"]) == (1536, 1024)
