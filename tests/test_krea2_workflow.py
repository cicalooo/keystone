"""Unit tests for Krea 2 Turbo (CFG 1.0 only) workflow compilation & Edit LoRA auto-injection."""
from __future__ import annotations

import sys
from pathlib import Path

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))

from pipeline.config import Krea2GenerationRequest, PipelineConfig
from pipeline.h3_workflow import validate_workflow_against_object_info
from pipeline.krea2_workflow import MissingEditLoraError, build_krea2_workflow, solve_krea2_dimensions


def _cfg_with_krea2_models(*, with_edit_loras: bool = True) -> PipelineConfig:
    cfg = PipelineConfig()
    cfg.discovered_models = {
        "all_unets": ["krea2_turbo_int8_convrot.safetensors"],
        "krea2_unets": ["krea2_turbo_int8_convrot.safetensors"],
        "text_encoders": ["qwen3vl_4b_int8_convrot.safetensors"],
        "krea2_clips": ["qwen3vl_4b_int8_convrot.safetensors"],
        "vaes": ["qwen_image_vae.safetensors"],
        "krea2_vaes": ["qwen_image_vae.safetensors"],
        "loras": (
            [
                "krea2_identity_edit_v2.safetensors",
                "krea2_general_edit_v2.safetensors",
                "krea2_identity_edit_v1_2.safetensors",
                "krea2_style_reference.safetensors",
            ]
            if with_edit_loras
            else ["krea2_style_reference.safetensors"]
        ),
        "krea2_edit_loras": (
            {
                "identity_v2": ["krea2_identity_edit_v2.safetensors"],
                "general_v2": ["krea2_general_edit_v2.safetensors"],
                "identity_v1_2": ["krea2_identity_edit_v1_2.safetensors"],
            }
            if with_edit_loras
            else {"identity_v2": [], "general_v2": [], "identity_v1_2": []}
        ),
    }
    return cfg


def test_krea2_color_match_follows_decode_only_for_edits():
    cfg = _cfg_with_krea2_models(with_edit_loras=True)

    def save_input(graph):
        save = next(n for n in graph.values() if n["class_type"] == "SaveImage")
        return graph[save["inputs"]["images"][0]]

    edit = Krea2GenerationRequest(prompt="Same woman, waist-up by the escalator", mode="KREA2_EDIT",
                                  edit_profile="identity_v1_2", ref_boost=1.0, color_match=1.0,
                                  ref_images=["anchor.png"])
    graph, meta = build_krea2_workflow(edit, cfg)
    cm = save_input(graph)
    assert cm["class_type"] == "KeystoneColorMatch" and cm["inputs"]["strength"] == 1.0
    assert graph[cm["inputs"]["image"][0]]["class_type"] == "VAEDecode"
    assert graph[cm["inputs"]["reference"][0]]["class_type"] == "LoadImage"  # the edit source
    kredit = next(n for n in graph.values() if n["class_type"] == "KeystoneKrea2Edit")
    assert kredit["inputs"]["ref_boost"] == 1.0 and kredit["inputs"]["recipe"] == "identity v1.2"
    assert meta["color_match"] == 1.0

    edit.color_match = 0.0
    assert save_input(build_krea2_workflow(edit, cfg)[0])["class_type"] == "VAEDecode"
    t2i = Krea2GenerationRequest(prompt="A woman by an escalator", mode="KREA2_T2I", color_match=1.0)
    graph_t, meta_t = build_krea2_workflow(t2i, cfg)
    assert save_input(graph_t)["class_type"] == "VAEDecode" and meta_t["color_match"] == 0.0


def test_krea2_dimensions_snap_16_and_cap_2mp():
    w, h = solve_krea2_dimensions("16:9", 1.0)
    assert w % 16 == 0 and h % 16 == 0
    assert w * h <= 2 * 1024 * 1024
    w2, h2 = solve_krea2_dimensions("1:1", 2.0)
    assert w2 % 16 == 0 and h2 % 16 == 0
    assert w2 * h2 <= 2 * 1024 * 1024


def test_krea2_t2i_bypasses_edit_loras_and_locks_cfg1():
    cfg = _cfg_with_krea2_models(with_edit_loras=True)
    req = Krea2GenerationRequest(
        prompt="Editorial portrait under tungsten studio light",
        mode="KREA2_T2I",
        aspect_ratio="16:9",
        megapixels=1.0,
        steps=8,
        seed=42,
        loras=[{"on": True, "lora": "krea2_style_reference.safetensors", "strength": 0.7}],
    )
    graph, meta = build_krea2_workflow(req, cfg)
    assert meta["mode"] == "KREA2_T2I"
    assert meta["cfg"] == 1.0
    assert meta["injected_edit_loras"] == []
    assert len(meta["user_loras"]) == 1

    ctypes = {n["class_type"] for n in graph.values()}
    assert "BasicGuider" in ctypes
    assert "CFGGuider" not in ctypes
    assert "KeystoneKrea2Edit" in ctypes
    assert "KeystoneKrea2EditOptions" in ctypes

    opts_node = next(n for n in graph.values() if n["class_type"] == "KeystoneKrea2EditOptions")
    assert opts_node["inputs"]["negative_mode"] == "text-only"
    assert opts_node["inputs"]["bypass_edit"] is True

    kredit_node = next(n for n in graph.values() if n["class_type"] == "KeystoneKrea2Edit")
    assert "aux" not in kredit_node["inputs"]
    assert "source_image" not in kredit_node["inputs"]


def test_krea2_edit_single_two_ref_hybrid_and_missing_lora():
    cfg = _cfg_with_krea2_models(with_edit_loras=True)

    # 1. Two-image composite with Identity V2 Restage
    req_comp = Krea2GenerationRequest(
        prompt="Place the person naturally in the rainy Tokyo alley",
        mode="KREA2_EDIT",
        edit_profile="identity_v2_restage",
        ref_images=["scene.png", "person.png"],
    )
    graph, meta = build_krea2_workflow(req_comp, cfg)
    assert meta["mode"] == "KREA2_EDIT"
    assert meta["injected_edit_loras"][0]["lora"] == "krea2_identity_edit_v2.safetensors"
    assert meta["injected_edit_loras"][0]["strength"] == 1.0
    kredit_node = next(n for n in graph.values() if n["class_type"] == "KeystoneKrea2Edit")
    assert kredit_node["inputs"]["recipe"] == "identity v2 restage"
    assert "source_image" in kredit_node["inputs"]
    assert "reference_image" in kredit_node["inputs"]

    # 2. Hybrid V2 clamps combined LoRAs <= 0.75 (default 0.6 + 0.6)
    req_hyb = Krea2GenerationRequest(
        prompt="Change jacket to olive leather and keep likeness",
        mode="KREA2_EDIT",
        edit_profile="hybrid_v2",
        hybrid_strength=1.0,  # attempted over-strength must clamp to 0.75
        ref_images=["person.png"],
    )
    graph_h, meta_h = build_krea2_workflow(req_hyb, cfg)
    assert len(meta_h["injected_edit_loras"]) == 2
    assert all(r["strength"] <= 0.75 for r in meta_h["injected_edit_loras"])

    # 3. Validate against synthetic /object_info
    obj_info = {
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
        "KeystoneKrea2EditOptions": {"input": {"required": {
            "fit_mode": [[]], "ref_position": [[]], "ref_position_first": [[]], "ref_boost_first": ["FLOAT"],
            "negative_mode": [[]], "system_prompt": ["STRING"], "bypass_edit": ["BOOLEAN"], "verbose": ["BOOLEAN"],
        }, "optional": {"ref_mask": ["MASK"], "ref_mask_first": ["MASK"], "source_latent": ["LATENT"], "reference_latent": ["LATENT"], "target_latent": ["LATENT"]}}},
        "KeystoneKrea2Edit": {"input": {"required": {
            "model": ["MODEL"], "clip": ["CLIP"], "prompt": ["STRING"], "recipe": [[]],
            "ref_boost": ["FLOAT"], "grounding_px": ["INT"], "width": ["INT"], "height": ["INT"], "batch_size": ["INT"],
        }, "optional": {"vae": ["VAE"], "source_image": ["IMAGE"], "reference_image": ["IMAGE"], "options": ["KEYSTONE_KREA2_OPTIONS"]}}},
        "BasicGuider": {"input": {"required": {"model": ["MODEL"], "conditioning": ["CONDITIONING"]}}},
        "RandomNoise": {"input": {"required": {"noise_seed": ["INT"]}}},
        "KSamplerSelect": {"input": {"required": {"sampler_name": [[]]}}},
        "BasicScheduler": {"input": {"required": {"model": ["MODEL"], "scheduler": [[]], "steps": ["INT"], "denoise": ["FLOAT"]}}},
        "SamplerCustomAdvanced": {"input": {"required": {"noise": ["NOISE"], "guider": ["GUIDER"], "sampler": ["SAMPLER"], "sigmas": ["SIGMAS"], "latent_image": ["LATENT"]}}},
        "VAEDecode": {"input": {"required": {"samples": ["LATENT"], "vae": ["VAE"]}}},
        "SaveImage": {"input": {"required": {"images": ["IMAGE"], "filename_prefix": ["STRING"]}}},
    }
    errs = validate_workflow_against_object_info(graph_h, obj_info)
    assert not errs, f"Validation errors: {errs}"

    # 4. Missing Edit LoRA raises structured MissingEditLoraError
    cfg_miss = _cfg_with_krea2_models(with_edit_loras=False)
    try:
        build_krea2_workflow(req_comp, cfg_miss)
        raise AssertionError("Expected MissingEditLoraError")
    except MissingEditLoraError as exc:
        assert exc.missing_slots == ["identity_v2"]
        assert exc.expected_filenames["identity_v2"] == "krea2_identity_edit_v2.safetensors"



def test_krea2_vlm_contract_and_parser():
    from pipeline.vision_llm import build_system_prompt, parse_krea2_response

    sys_t2i, kind_t2i = build_system_prompt(
        "krea2_auto",
        mode="KREA2_T2I",
        duration=0,
        aspect_ratio="16:9",
        attachments=[],
        megapixels=1.0,
        steps=8,
        modality="image",
    )
    assert kind_t2i == "krea2_t2i"
    assert "CFG=1.0" in sys_t2i

    sys_edit, kind_edit = build_system_prompt(
        "krea2_photoreal",
        mode="KREA2_EDIT",
        duration=0,
        aspect_ratio="3:4",
        attachments=[{"kind": "image", "filename": "a.png"}],
        megapixels=1.0,
        steps=8,
        modality="image",
        edit_profile="identity_v2_restage",
    )
    assert kind_edit == "krea2_edit"
    assert "identity_v2_restage" in sys_edit

    parsed = parse_krea2_response(
        "Mode: KREA2_EDIT\nEdit Profile: general_v2 | Aspect ratio: 3:4\n\n```prompt\nChange jacket to olive leather.\n```"
    )
    assert parsed.mode == "KREA2_EDIT"
    assert parsed.edit_profile == "general_v2"
    assert parsed.aspect_ratio == "3:4"
    assert parsed.enhanced_prompt == "Change jacket to olive leather."


def test_krea2_auto_contract_is_faithful_default():
    from pipeline.vision_llm import build_system_prompt

    faithful_bits = (
        "Faithful to the user's prose",
        "Do NOT add unrequested",
        "overrides the guide above",
    )

    sys_t2i, kind_t2i = build_system_prompt(
        "krea2_auto",
        mode="KREA2_T2I",
        duration=0,
        aspect_ratio="16:9",
        attachments=[],
        megapixels=1.0,
        steps=8,
        modality="image",
    )
    assert kind_t2i == "krea2_t2i"
    for bit in faithful_bits:
        assert bit in sys_t2i
    # Faithful directive must land after the guide so it can override it.
    assert sys_t2i.index("Faithful to the user's prose") > sys_t2i.index(
        "Krea 2 Turbo Text-to-Image Prompt Guide"
    )

    sys_edit, kind_edit = build_system_prompt(
        "krea2_auto",
        mode="KREA2_EDIT",
        duration=0,
        aspect_ratio="3:4",
        attachments=[{"kind": "image", "filename": "a.png"}],
        megapixels=1.0,
        steps=8,
        modality="image",
        edit_profile="identity_v2_restage",
    )
    assert kind_edit == "krea2_edit"
    for bit in faithful_bits:
        assert bit in sys_edit
    assert sys_edit.index("Faithful to the user's prose") > sys_edit.index(
        "Krea 2 Turbo Edit Prompt Guide"
    )

    # Unknown preset falls back to the (faithful) Auto Contract.
    sys_fallback, _ = build_system_prompt(
        "nonexistent_preset",
        mode="KREA2_T2I",
        duration=0,
        aspect_ratio="16:9",
        attachments=[],
        megapixels=1.0,
        steps=8,
        modality="image",
    )
    assert "Faithful to the user's prose" in sys_fallback

    # Other presets are unaffected.
    sys_photoreal, _ = build_system_prompt(
        "krea2_photoreal",
        mode="KREA2_T2I",
        duration=0,
        aspect_ratio="16:9",
        attachments=[],
        megapixels=1.0,
        steps=8,
        modality="image",
    )
    assert "Faithful to the user's prose" not in sys_photoreal
    assert "zero CGI/plastic artifacts" in sys_photoreal


def test_krea2_ref_boost_profile_shifts_and_precedence():
    cfg = _cfg_with_krea2_models(with_edit_loras=True)

    # Profile default shifts (ignoring stale scalar edit_defaults.ref_boost=2.0)
    stale_stack = {
        "id": "krea2_turbo_studio",
        "edit_defaults": {
            "ref_boost": 2.0,
            "profile_boosts": {
                "identity_v2_restage": 2.0,
                "identity_v2_facelock": 1.5,
                "general_v2": 4.0,
                "identity_v1_2": 4.0,
                "hybrid_v2": 2.5,
            },
        },
    }

    expected_single = {
        "identity_v2_restage": 2.0,
        "identity_v2_facelock": 1.5,
        "general_v2": 4.0,
        "identity_v1_2": 4.0,
        "hybrid_v2": 2.5,
    }
    for prof, boost in expected_single.items():
        req = Krea2GenerationRequest(
            prompt="Restage subject",
            mode="KREA2_EDIT",
            edit_profile=prof,
            ref_boost=None,
            ref_images=["a.png"],
        )
        g, m = build_krea2_workflow(req, cfg, stack=stale_stack)
        knode = next(n for n in g.values() if n["class_type"] == "KeystoneKrea2Edit")
        assert knode["inputs"]["ref_boost"] == boost, f"{prof}: expected {boost}, got {knode['inputs']['ref_boost']}"
        assert m["ref_boost"] == boost

    # 2-ref composite Identity V2 Restage defaults to 2.5 when profile_boosts is unset
    req_2ref = Krea2GenerationRequest(
        prompt="Composite",
        mode="KREA2_EDIT",
        edit_profile="identity_v2_restage",
        ref_boost=None,
        ref_images=["scene.png", "person.png"],
    )
    g2, m2 = build_krea2_workflow(req_2ref, cfg, stack={"id": "clean", "edit_defaults": {}})
    assert m2["ref_boost"] == 2.5

    # Identity V1.2 forces aligned (trained) placement
    req_v12 = Krea2GenerationRequest(
        prompt="Face swap",
        mode="KREA2_EDIT",
        edit_profile="identity_v1_2",
        ref_position="beside (right of target)",
        ref_position_first="bag of features",
        ref_images=["scene.png", "face.png"],
    )
    g12, m12 = build_krea2_workflow(req_v12, cfg, stack=stale_stack)
    opts12 = next(n for n in g12.values() if n["class_type"] == "KeystoneKrea2EditOptions")
    assert opts12["inputs"]["ref_position"] == "aligned (trained)"
    assert opts12["inputs"]["ref_position_first"] == "aligned (trained)"
    assert m12["ref_position"] == "aligned (trained)"

    # Explicit req.ref_boost wins over stack profile_boosts
    req_exp = Krea2GenerationRequest(
        prompt="Custom boost",
        mode="KREA2_EDIT",
        edit_profile="general_v2",
        ref_boost=3.2,
        ref_images=["a.png"],
    )
    _, m_exp = build_krea2_workflow(req_exp, cfg, stack=stale_stack)
    assert m_exp["ref_boost"] == 3.2


def test_krea2_custom_synced_aspect_ratio_and_unassigned_lora():
    cfg = _cfg_with_krea2_models(with_edit_loras=True)

    # Custom synced aspect ratio (not in H3_ASPECT_RATIOS) solves cleanly on /16 grid
    w, h = solve_krea2_dimensions("9:7", 1.0)
    assert w % 16 == 0 and h % 16 == 0 and w > h
    req_ar = Krea2GenerationRequest(
        prompt="Custom ratio portrait",
        mode="KREA2_T2I",
        aspect_ratio="9:7",
        megapixels=1.0,
    )
    _, meta_ar = build_krea2_workflow(req_ar, cfg)
    assert meta_ar["aspect_ratio"] == "9:7"
    assert meta_ar["width"] == w and meta_ar["height"] == h

    # Explicitly unassigned slot on stack must NOT auto-use discovered LoRAs on disk
    unassigned_stack = {
        "id": "k2_unassigned",
        "adapter": "krea2_turbo_kredit",
        "components": {
            "edit_loras": {"identity_v2": "", "general_v2": "krea2_general_edit_v2.safetensors"},
            "edit_loras_unassigned": ["identity_v2"],
        },
    }
    req_un = Krea2GenerationRequest(
        prompt="Keep likeness",
        mode="KREA2_EDIT",
        edit_profile="identity_v2_restage",
        ref_images=["person.png"],
    )
    try:
        build_krea2_workflow(req_un, cfg, stack=unassigned_stack)
        raise AssertionError("Expected MissingEditLoraError for unassigned slot")
    except MissingEditLoraError as exc:
        assert exc.missing_slots == ["identity_v2"]
        assert exc.expected_filenames["identity_v2"] == "krea2_identity_edit_v2.safetensors"

    # Non-existent explicit stack filename must NOT silently fall back to another file on disk
    missing_explicit_stack = {
        "id": "k2_missing_explicit",
        "adapter": "krea2_turbo_kredit",
        "components": {
            "edit_loras": {"identity_v2": "krea2_identity_edit_v2_missing.safetensors"},
        },
    }
    try:
        build_krea2_workflow(req_un, cfg, stack=missing_explicit_stack)
        raise AssertionError("Expected MissingEditLoraError for missing explicit LoRA")
    except MissingEditLoraError as exc2:
        assert exc2.missing_slots == ["identity_v2"]
        assert exc2.expected_filenames["identity_v2"] == "krea2_identity_edit_v2_missing.safetensors"


def test_krea2_enforces_euler_simple_8_steps_always():
    cfg = _cfg_with_krea2_models(with_edit_loras=True)
    req = Krea2GenerationRequest(
        prompt="Editorial portrait",
        mode="KREA2_T2I",
        steps=20,
        sampler_name="er_sde",
        scheduler="power_shift",
    )
    graph, meta = build_krea2_workflow(req, cfg)
    assert meta["sampler_name"] == "euler"
    assert meta["scheduler"] == "simple"
    assert meta["steps"] == 8
    ks = next(n for n in graph.values() if n["class_type"] == "KSamplerSelect")
    sched = next(n for n in graph.values() if n["class_type"] == "BasicScheduler")
    assert ks["inputs"]["sampler_name"] == "euler"
    assert sched["inputs"]["scheduler"] == "simple"
    assert sched["inputs"]["steps"] == 8
