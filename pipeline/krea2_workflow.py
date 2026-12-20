"""Deterministic ComfyUI API workflow builder for Krea 2 Turbo (T2I & Edit / Kredit V3, CFG 1.0)."""
from __future__ import annotations

import math
import secrets
from typing import Any

from .config import (
    H3_ASPECT_RATIOS,
    KREA2_LOCKED_SAMPLER,
    KREA2_LOCKED_SCHEDULER,
    KREA2_LOCKED_STEPS,
    Krea2GenerationRequest,
    PipelineConfig,
    normalize_compile_dit,
    parse_aspect_ratio_wh,
)
from .h3_workflow import _GraphBuilder, _clamp, _normalize_lora_rows

KREA2_CFG_LOCKED = 1.0
KREA2_SAMPLER_LOCKED = KREA2_LOCKED_SAMPLER
KREA2_SCHEDULER_LOCKED = KREA2_LOCKED_SCHEDULER
KREA2_STEPS_LOCKED = KREA2_LOCKED_STEPS

KREA2_EDIT_PROFILES: dict[str, dict[str, Any]] = {
    "identity_v2_restage": {
        "label": "Identity V2 · Restage",
        "recipe": "identity v2 restage",
        "slots": ["identity_v2"],
        "default_boost": 2.0,
        "composite_default_boost": 2.5,
        "default_boost_first": 1.0,
        "recommended_range": [1.0, 3.0],
        "default_ref_position": "auto (recipe)",
        "forced_ref_position": None,
        "description": "Restage a person across scenes, poses, lighting, or 2-ref composites.",
    },
    "identity_v2_facelock": {
        "label": "Identity V2 · Face-Lock",
        "recipe": "identity v2 face-lock",
        "slots": ["identity_v2"],
        "default_boost": 1.5,
        "composite_default_boost": 1.5,
        "default_boost_first": 1.0,
        "recommended_range": [1.0, 2.0],
        "default_ref_position": "auto (recipe)",
        "forced_ref_position": None,
        "description": "Preserve reference framing and facial likeness.",
    },
    "general_v2": {
        "label": "General Edit V2",
        "recipe": "general v2",
        "slots": ["general_v2"],
        "default_boost": 4.0,
        "composite_default_boost": 4.0,
        "default_boost_first": 1.0,
        "recommended_range": [2.5, 5.0],
        "default_ref_position": "auto (recipe)",
        "forced_ref_position": None,
        "description": "Instruction editing: recolor, relight, background swap, text edits, restyles.",
    },
    "identity_v1_2": {
        "label": "Identity V1.2 (Legacy)",
        "recipe": "identity v1.2",
        "slots": ["identity_v1_2"],
        "default_boost": 4.0,
        "composite_default_boost": 4.0,
        "default_boost_first": 1.0,
        "recommended_range": [3.0, 5.0],
        "default_ref_position": "aligned (trained)",
        "forced_ref_position": "aligned (trained)",
        "description": "Legacy v1.2 aligned likeness and face/character sheets.",
    },
    "hybrid_v2": {
        "label": "Hybrid V2 (0.6 + 0.6)",
        "recipe": "identity v2 restage",
        "slots": ["identity_v2", "general_v2"],
        "default_boost": 2.5,
        "composite_default_boost": 2.5,
        "default_boost_first": 1.0,
        "recommended_range": [1.5, 3.5],
        "default_ref_position": "auto (recipe)",
        "forced_ref_position": None,
        "description": "Combined Identity V2 + General Edit V2 clamped to 0.6/0.6.",
    },
}


def default_ref_boost_for_profile(profile_key: str, ref_count: int = 1) -> float:
    """Return Kredit-documented default ref_boost for the given Edit LoRA profile & ref count."""
    spec = KREA2_EDIT_PROFILES.get(profile_key) or KREA2_EDIT_PROFILES["identity_v2_restage"]
    if int(ref_count) >= 2 and spec.get("composite_default_boost") is not None:
        return float(spec["composite_default_boost"])
    return float(spec.get("default_boost", 2.0))

_DEFAULT_LORA_FILENAMES: dict[str, dict[str, str]] = {
    "identity_v2": {
        "full": "krea2_identity_edit_v2.safetensors",
        "r128": "krea2_identity_edit_v2_r128.safetensors",
        "r64": "krea2_identity_edit_v2_r64.safetensors",
    },
    "general_v2": {
        "full": "krea2_general_edit_v2.safetensors",
        "r128": "krea2_general_edit_v2_r128.safetensors",
        "r64": "krea2_general_edit_v2_r64.safetensors",
    },
    "identity_v1_2": {
        "full": "krea2_identity_edit_v1_2.safetensors",
        "r128": "krea2_identity_edit_v1_2.safetensors",
        "r64": "krea2_identity_edit_v1_2.safetensors",
    },
}


class MissingEditLoraError(RuntimeError):
    """Raised when Krea 2 Edit requires an Edit LoRA that is not present locally."""

    def __init__(
        self,
        *,
        profile: str,
        missing_slots: list[str],
        expected_filenames: dict[str, str],
        recipe_id: str = "krea2_edit_loras",
    ) -> None:
        self.profile = profile
        self.missing_slots = list(missing_slots)
        self.expected_filenames = dict(expected_filenames)
        self.recipe_id = recipe_id
        names = ", ".join(expected_filenames.get(s, s) for s in missing_slots)
        super().__init__(f"Missing required Krea 2 Edit LoRA(s) for {profile}: {names}")


def solve_krea2_dimensions(aspect_ratio: str, megapixels: float = 1.0) -> tuple[int, int]:
    """Solve pixel dimensions from aspect ratio and megapixels, snapped to /16 for Krea 2."""
    _, w_part, h_part = parse_aspect_ratio_wh(aspect_ratio, "16:9")
    mp = _clamp(float(megapixels), 0.1, 2.0)
    target_px = mp * 1_000_000.0
    ratio = w_part / h_part
    raw_w = math.sqrt(target_px * ratio)
    raw_h = raw_w / ratio
    width = max(64, int(round(raw_w / 16.0)) * 16)
    height = max(64, int(round(raw_h / 16.0)) * 16)
    # Keep within 2.0 MP ceiling so Edit LoRAs stay in trained range
    while width * height > 2 * 1024 * 1024:
        if width >= height and width > 64:
            width -= 16
        elif height > 64:
            height -= 16
        else:
            break
    return width, height


def _resolve_krea2_edit_loras(
    req: Krea2GenerationRequest,
    config: PipelineConfig,
    stack: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    profile_key = req.edit_profile if req.edit_profile in KREA2_EDIT_PROFILES else "identity_v2_restage"
    profile_spec = KREA2_EDIT_PROFILES[profile_key]
    slots = list(profile_spec["slots"])
    is_hybrid = len(slots) > 1
    hybrid_strength = _clamp(float(req.hybrid_strength or 0.6), 0.1, 0.75)

    disc = config.discovered_models or {}
    all_loras = set(disc.get("loras") or [])
    disc_edit = disc.get("krea2_edit_loras") or {}
    stack_comps = (stack or {}).get("components") or {}
    stack_edit = stack_comps.get("edit_loras") or {}
    unassigned_slots = set(str(x) for x in (stack_comps.get("edit_loras_unassigned") or []) if x)
    preferred_rank = getattr(config.krea2, "preferred_lora_rank", "full")
    if preferred_rank not in ("full", "r128", "r64"):
        preferred_rank = "full"

    resolved: list[dict[str, Any]] = []
    missing_slots: list[str] = []
    expected_filenames: dict[str, str] = {}

    for slot in slots:
        req_has = isinstance(req.edit_loras, dict) and slot in req.edit_loras
        req_val = str((req.edit_loras or {}).get(slot) or "").strip() if req_has else ""
        stack_has = isinstance(stack_edit, dict) and slot in stack_edit
        stack_val = str(stack_edit.get(slot) or "").strip() if stack_has else ""
        disc_candidates = list(disc_edit.get(slot) or [])

        chosen = ""
        if req_has:
            if req_val and (not disc or req_val in all_loras):
                chosen = req_val
            # req explicitly set "" or requested a non-present file: do not fall back to disk
        elif slot in unassigned_slots:
            # User explicitly cleared/disabled this slot on the active stack: do not fall back to disk
            chosen = ""
        elif stack_has and stack_val:
            if not disc or stack_val in all_loras:
                chosen = stack_val
            # Configured file is missing from disk: do not silently substitute a different file
        elif not stack_has and disc_candidates:
            # Programmatic / legacy call with no edit_loras slot mapping in stack
            chosen = disc_candidates[0]
        elif stack is None and disc_candidates:
            chosen = disc_candidates[0]

        explicit = req_val or stack_val
        if not chosen or (disc and chosen not in all_loras):
            missing_slots.append(slot)
            expected_filenames[slot] = explicit or _DEFAULT_LORA_FILENAMES.get(slot, {}).get(
                preferred_rank, f"krea2_{slot}.safetensors"
            )
        else:
            strength = hybrid_strength if is_hybrid else 1.0
            resolved.append({"on": True, "lora": chosen, "strength": strength, "slot": slot})

    if missing_slots:
        raise MissingEditLoraError(
            profile=profile_key,
            missing_slots=missing_slots,
            expected_filenames=expected_filenames,
            recipe_id="krea2_edit_loras",
        )

    return resolved


def build_krea2_workflow(
    req: Krea2GenerationRequest,
    config: PipelineConfig,
    stack: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Compile a Krea 2 Turbo (CFG 1.0 only) T2I or Edit ComfyUI API workflow."""
    g = _GraphBuilder()
    notes: list[str] = []
    disc = config.discovered_models or {}
    stack_comps = (stack or {}).get("components") or {}
    stack_loader = (stack or {}).get("loader") or {}
    stack_edit_def = (stack or {}).get("edit_defaults") or {}

    unet_name = (
        req.unet_name
        or stack_comps.get("unet")
        or (disc.get("krea2_unets") or [""])[0]
        or "krea2_turbo_int8_convrot.safetensors"
    )
    clip_name = (
        req.clip_name
        or stack_comps.get("clip")
        or (disc.get("krea2_clips") or [""])[0]
        or "qwen3vl_4b_int8_convrot.safetensors"
    )
    vae_name = (
        req.vae_name
        or stack_comps.get("vae")
        or (disc.get("krea2_vaes") or [""])[0]
        or "qwen_image_vae.safetensors"
    )

    unet_weight_dtype = req.unet_weight_dtype or stack_loader.get("unet_weight_dtype") or "default"
    compute_dtype = req.compute_dtype or stack_loader.get("compute_dtype") or "bf16"
    clip_device = req.clip_device or stack_loader.get("clip_device") or "default"
    enable_fp16_accum = (
        bool(req.enable_fp16_accumulation)
        if req.enable_fp16_accumulation is not None
        else bool(stack_loader.get("enable_fp16_accumulation", True))
    )

    megapixels = _clamp(float(req.megapixels or config.krea2.megapixels or 1.0), 0.1, 2.0)
    aspect_ratio, _, _ = parse_aspect_ratio_wh(req.aspect_ratio, "16:9")
    width, height = solve_krea2_dimensions(aspect_ratio, megapixels)
    if (
        (req.steps and int(req.steps) != KREA2_STEPS_LOCKED)
        or (req.sampler_name and str(req.sampler_name) != KREA2_SAMPLER_LOCKED)
        or (req.scheduler and str(req.scheduler) != KREA2_SCHEDULER_LOCKED)
    ):
        notes.append(
            f"Krea 2 Turbo is locked to {KREA2_SAMPLER_LOCKED} / {KREA2_SCHEDULER_LOCKED} / {KREA2_STEPS_LOCKED} steps."
        )
    steps = KREA2_STEPS_LOCKED
    batch_size = max(1, min(4, int(req.batch_size or 1)))
    seed = secrets.randbelow(2**31 - 1) if int(req.seed) < 0 else int(req.seed)
    sampler_name = KREA2_SAMPLER_LOCKED
    scheduler = KREA2_SCHEDULER_LOCKED

    ref_images = [p for p in (req.ref_images or [])[:2] if p]
    if len(req.ref_images or []) > 2:
        notes.append("Krea 2 Edit supports up to 2 reference images; extra references ignored.")

    bypass_edit = bool(req.bypass_edit)
    is_edit = bool(ref_images) and not bypass_edit and str(req.mode).upper() != "KREA2_T2I"
    effective_mode = "KREA2_EDIT" if is_edit else "KREA2_T2I"

    profile_key = req.edit_profile if req.edit_profile in KREA2_EDIT_PROFILES else str(
        stack_edit_def.get("active_profile") or "identity_v2_restage"
    )
    if profile_key not in KREA2_EDIT_PROFILES:
        profile_key = "identity_v2_restage"
    profile_spec = KREA2_EDIT_PROFILES[profile_key]

    # 1. Load Krea 2 Turbo DiT via KeystoneDiffusionModelLoader
    model_id = g.add(
        "KeystoneDiffusionModelLoader",
        {
            "model_name": unet_name,
            "weight_dtype": unet_weight_dtype,
            "compute_dtype": compute_dtype,
            "patch_cublaslinear": False,
            "sage_attention": "disabled",
            "enable_fp16_accumulation": enable_fp16_accum,
        },
        title="Keystone Diffusion Model Loader (Krea 2 Turbo)",
    )
    model_ref: list[Any] = [model_id, 0]

    # 2. Auto-inject Edit LoRA(s) in Edit mode + optional user style LoRAs
    injected_edit_loras: list[dict[str, Any]] = []
    if is_edit:
        injected_edit_loras = _resolve_krea2_edit_loras(req, config, stack)
    else:
        notes.append("T2I mode: Edit LoRAs bypassed.")

    user_loras = _normalize_lora_rows(req.loras)
    combined_loras = [
        {"on": True, "lora": row["lora"], "strength": row["strength"]}
        for row in injected_edit_loras
    ] + user_loras

    lora_quantized_layers = req.lora_quantized_layers or config.generation.lora_quantized_layers or "auto"
    if combined_loras:
        lora_inputs: dict[str, Any] = {
            "model": model_ref,
            "quantized_layers": lora_quantized_layers,
        }
        for idx, row in enumerate(combined_loras, 1):
            lora_inputs[f"lora_{idx}"] = row
        lora_id = g.add("KeystoneLoras", lora_inputs, title="Keystone LoRAs (Krea 2)")
        model_ref = [lora_id, 0]

    # 2b. Opt-in torch.compile / CUDA Graph wrapper for fixed-shape image inference
    compile_dit = normalize_compile_dit(req.compile_dit if req.compile_dit is not None else getattr(config.krea2, "compile_dit", "off"))
    if compile_dit in ("inductor", "cudagraphs"):
        tc_id = g.add(
            "TorchCompileModel",
            {"model": model_ref, "backend": compile_dit},
            title=f"TorchCompileModel ({compile_dit})",
        )
        model_ref = [tc_id, 0]

    # 3. Load Qwen3-VL 4B CLIP (type="krea2") & Qwen Image VAE
    clip_id = g.add(
        "CLIPLoader",
        {"clip_name": clip_name, "type": "krea2", "device": clip_device},
        title="Qwen3-VL 4B CLIP (krea2)",
    )
    vae_id = g.add("VAELoader", {"vae_name": vae_name}, title="Qwen Image VAE")

    # 4. Reference image loaders (max 2)
    img_refs: list[list[Any]] = []
    if is_edit:
        for idx, path in enumerate(ref_images, 1):
            lid = g.add("LoadImage", {"image": path}, title=f"Reference Image {idx}")
            img_refs.append([lid, 0])

    # 5. KeystoneKrea2EditOptions + KeystoneKrea2Edit (CFG 1.0 -> negative_mode="text-only")
    fit_mode = str(req.fit_mode or stack_edit_def.get("fit_mode") or "fit")
    ref_position = str(
        req.ref_position
        or stack_edit_def.get("ref_position")
        or profile_spec.get("default_ref_position")
        or "auto (recipe)"
    )
    ref_position_first = str(
        req.ref_position_first
        or stack_edit_def.get("ref_position_first")
        or "auto (recipe)"
    )
    forced_pos = profile_spec.get("forced_ref_position")
    if is_edit and forced_pos:
        if ref_position != forced_pos or (len(img_refs) >= 2 and ref_position_first != forced_pos):
            notes.append(
                f"{profile_spec['label']} requires '{forced_pos}' placement; overriding requested placement."
            )
        ref_position = str(forced_pos)
        ref_position_first = str(forced_pos)

    ref_boost_first = float(
        req.ref_boost_first
        if req.ref_boost_first is not None
        else stack_edit_def.get("ref_boost_first", profile_spec.get("default_boost_first", 1.0))
    )
    grounding_px = int(req.grounding_px if req.grounding_px is not None else stack_edit_def.get("grounding_px", 768))

    profile_boosts = stack_edit_def.get("profile_boosts") or {}
    if req.ref_boost is not None:
        ref_boost = float(req.ref_boost)
    elif profile_key in profile_boosts and profile_boosts[profile_key] is not None:
        ref_boost = float(profile_boosts[profile_key])
    else:
        ref_boost = default_ref_boost_for_profile(profile_key, len(ref_images))

    opts_id = g.add(
        "KeystoneKrea2EditOptions",
        {
            "fit_mode": fit_mode,
            "ref_position": ref_position,
            "ref_position_first": ref_position_first,
            "ref_boost_first": ref_boost_first,
            "negative_mode": "text-only",
            "system_prompt": "",
            "bypass_edit": not is_edit,
            "verbose": False,
        },
        title="Keystone Krea2 Edit Options",
    )

    resolved_recipe = profile_spec["recipe"] if is_edit else "auto"
    kredit_inputs: dict[str, Any] = {
        "model": model_ref,
        "clip": [clip_id, 0],
        "prompt": req.prompt,
        "recipe": resolved_recipe,
        "ref_boost": ref_boost,
        "grounding_px": grounding_px,
        "vae": [vae_id, 0],
        "width": width,
        "height": height,
        "batch_size": batch_size,
        "options": [opts_id, 0],
    }
    if len(img_refs) >= 1:
        kredit_inputs["source_image"] = img_refs[0]
    if len(img_refs) >= 2:
        kredit_inputs["reference_image"] = img_refs[1]

    kredit_id = g.add("KeystoneKrea2Edit", kredit_inputs, title=f"Keystone Krea2 ({effective_mode})")

    # 6. CFG 1.0 Turbo Sampling (BasicGuider + SamplerCustomAdvanced)
    guider_id = g.add(
        "BasicGuider",
        {"model": [kredit_id, 0], "conditioning": [kredit_id, 1]},
        title="BasicGuider (CFG 1.0 Turbo)",
    )
    noise_id = g.add("RandomNoise", {"noise_seed": seed}, title="RandomNoise")
    samp_id = g.add("KSamplerSelect", {"sampler_name": sampler_name}, title=f"KSamplerSelect ({sampler_name})")
    sched_id = g.add(
        "BasicScheduler",
        {"model": [kredit_id, 0], "scheduler": scheduler, "steps": steps, "denoise": 1.0},
        title=f"BasicScheduler ({scheduler})",
    )
    sampler_adv_id = g.add(
        "SamplerCustomAdvanced",
        {
            "noise": [noise_id, 0],
            "guider": [guider_id, 0],
            "sampler": [samp_id, 0],
            "sigmas": [sched_id, 0],
            "latent_image": [kredit_id, 3],
        },
        title="SamplerCustomAdvanced",
    )

    # 7. VAE Decode & SaveImage
    dec_id = g.add("VAEDecode", {"samples": [sampler_adv_id, 0], "vae": [vae_id, 0]}, title="VAE Decode")
    image_ref: list[Any] = [dec_id, 0]
    color_match = max(0.0, min(1.0, float(req.color_match or 0.0)))
    if is_edit and color_match > 0.0:
        cm_id = g.add(
            "KeystoneColorMatch",
            {"image": image_ref, "reference": img_refs[0], "strength": color_match},
            title="Keystone Color Match (source tone)",
        )
        image_ref = [cm_id, 0]
    save_id = g.add(
        "SaveImage",
        {"images": image_ref, "filename_prefix": req.filename_prefix},
        title="Save Image",
    )

    meta = {
        "modality": "image",
        "adapter": "krea2_turbo_kredit",
        "mode": effective_mode,
        "prompt": req.prompt,
        "seed": seed,
        "cfg": KREA2_CFG_LOCKED,
        "color_match": color_match if is_edit else 0.0,
        "steps": steps,
        "sampler_name": sampler_name,
        "scheduler": scheduler,
        "width": width,
        "height": height,
        "aspect_ratio": aspect_ratio,
        "megapixels": round((width * height) / 1_000_000.0, 2),
        "batch_size": batch_size,
        "unet": unet_name,
        "weight_dtype": unet_weight_dtype,
        "compute_dtype": compute_dtype,
        "enable_fp16_accumulation": enable_fp16_accum,
        "clip": clip_name,
        "vae": vae_name,
        "edit_profile": profile_key if is_edit else "none",
        "recipe": resolved_recipe,
        "ref_boost": ref_boost,
        "ref_boost_first": ref_boost_first,
        "ref_position": ref_position,
        "ref_position_first": ref_position_first,
        "fit_mode": fit_mode,
        "grounding_px": grounding_px,
        "injected_edit_loras": injected_edit_loras,
        "user_loras": user_loras,
        "loras": combined_loras,
        "lora_quantized_layers": lora_quantized_layers,
        "compile_dit": compile_dit,
        "kredit_node_id": kredit_id,
        "save_node_id": save_id,
        "notes": notes,
    }
    return g.nodes, meta
