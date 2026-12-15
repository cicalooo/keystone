"""Deterministic ComfyUI API workflow builder for MOSS Image (T2I, DMD2/Turbo, CFG 1.0)."""
from __future__ import annotations

import math
import secrets
from typing import Any

from .config import (
    MossImageGenerationRequest,
    PipelineConfig,
    normalize_compile_dit,
    normalize_sampler_name,
    normalize_scheduler_name,
    parse_aspect_ratio_wh,
)
from .h3_workflow import _GraphBuilder, _clamp, _normalize_lora_rows

MOSS_IMAGE_CFG_LOCKED = 1.0
# DMD2 LoRA (data-archetype v2) is trained at flow shift exp(1.5)=4.4817, not the
# base model's 5.0; ModelSamplingSD3 must not be used (it would turn output to noise).
MOSS_IMAGE_SHIFT = 4.4817
MOSS_IMAGE_DMD2_LORA = "moss_image_base_dmd2_v2_bf16.safetensors"
MOSS_IMAGE_DMD2_PREFIX = "moss_image_base_dmd2"
MOSS_IMAGE_CANVAS_MULTIPLE = 16
MOSS_IMAGE_MAX_AREA_PX = 4_000_000  # author-stated extrapolation ceiling (4MP)
MOSS_IMAGE_MODES = ("MOSS_T2I",)

_DEFAULT_UNET = "Dirty-MossV3-CONVROT8.safetensors"
_DEFAULT_CLIP = "qwen3.5_9b_int8_convrot.safetensors"
_DEFAULT_VAE = "flux2-vae_small.safetensors"


def solve_moss_dimensions(aspect_ratio: str, megapixels: float = 1.0) -> tuple[int, int]:
    """Solve pixel dimensions from aspect ratio and megapixels, snapped to /16 for MOSS Image."""
    _, w_part, h_part = parse_aspect_ratio_wh(aspect_ratio, "16:9")
    mp = _clamp(float(megapixels), 0.25, 4.0)
    target_px = mp * 1_000_000.0
    ratio = w_part / h_part
    raw_w = math.sqrt(target_px * ratio)
    raw_h = raw_w / ratio
    mult = MOSS_IMAGE_CANVAS_MULTIPLE
    width = max(256, int(round(raw_w / mult)) * mult)
    height = max(256, int(round(raw_h / mult)) * mult)
    while width * height > MOSS_IMAGE_MAX_AREA_PX:
        if width >= height and width > 256:
            width -= mult
        elif height > 256:
            height -= mult
        else:
            break
    return width, height


def build_moss_workflow(
    req: MossImageGenerationRequest,
    config: PipelineConfig,
    stack: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Compile a MOSS Image T2I (CFG 1.0 DMD2 Turbo) ComfyUI API workflow."""
    g = _GraphBuilder()
    notes: list[str] = []
    disc = config.discovered_models or {}
    stack_comps = (stack or {}).get("components") or {}
    stack_loader = (stack or {}).get("loader") or {}

    unet_name = (
        req.unet_name
        or stack_comps.get("unet")
        or (disc.get("moss_unets") or [""])[0]
        or _DEFAULT_UNET
    )
    clip_name = (
        req.clip_name
        or stack_comps.get("clip")
        or (disc.get("moss_clips") or [""])[0]
        or _DEFAULT_CLIP
    )
    vae_name = (
        req.vae_name
        or stack_comps.get("vae")
        or (disc.get("moss_vaes") or [""])[0]
        or _DEFAULT_VAE
    )

    unet_weight_dtype = str(req.unet_weight_dtype or stack_loader.get("unet_weight_dtype") or "default")
    compute_dtype = str(req.compute_dtype or stack_loader.get("compute_dtype") or "bf16")
    clip_device = str(req.clip_device or stack_loader.get("clip_device") or "default")
    enable_fp16_accum = (
        bool(req.enable_fp16_accumulation)
        if req.enable_fp16_accumulation is not None
        else bool(stack_loader.get("enable_fp16_accumulation", True))
    )

    aspect_ratio, _, _ = parse_aspect_ratio_wh(req.aspect_ratio, "16:9")
    megapixels = round(_clamp(float(req.megapixels or config.moss_image.megapixels or 1.0), 0.25, 4.0), 2)
    if req.width and req.height:
        if int(req.width) % 16 == 0 and int(req.height) % 16 == 0 and 0 < int(req.width) * int(req.height) <= MOSS_IMAGE_MAX_AREA_PX:
            width, height = int(req.width), int(req.height)
            notes.append(f"Explicit {width}x{height} canvas override honored (BBOX layout).")
        else:
            notes.append(
                f"Explicit {req.width}x{req.height} ignored: must be multiples of 16 within 4MP; solved from aspect ratio instead."
            )
            width, height = solve_moss_dimensions(aspect_ratio, megapixels)
    else:
        width, height = solve_moss_dimensions(aspect_ratio, megapixels)

    steps = max(1, min(50, int(req.steps or config.moss_image.steps or 8)))
    seed = secrets.randbelow(2**31 - 1) if int(req.seed) < 0 else int(req.seed)
    sampler_name = normalize_sampler_name(req.sampler_name or config.moss_image.sampler_name, "moss_image")
    scheduler = normalize_scheduler_name(req.scheduler or config.moss_image.scheduler, "moss_image")

    # 1. Load MOSS Image DiT via KeystoneDiffusionModelLoader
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
        title="Keystone Diffusion Model Loader (MOSS Image)",
    )
    model_ref: list[Any] = [model_id, 0]

    # 2. DMD2 distillation LoRA (bypass-loaded) + optional user style LoRAs.
    # The DMD2 delta is small vs bf16 rounding, so the standard merging loader
    # mostly loses it; LoraLoaderBypassModelOnly applies it unmerged (author card).
    user_loras = _normalize_lora_rows(req.loras)
    dmd2_rows = [
        r for r in user_loras
        if str(r["lora"]).replace("\\", "/").rsplit("/", 1)[-1].startswith(MOSS_IMAGE_DMD2_PREFIX)
    ]
    style_loras = [r for r in user_loras if r not in dmd2_rows]
    _dmd2_explicitly_off = any(
        isinstance(r, dict)
        and str(r.get("lora") or r.get("name") or "").replace("\\", "/").rsplit("/", 1)[-1].startswith(MOSS_IMAGE_DMD2_PREFIX)
        and ("on" in r and not r["on"] or "enabled" in r and not r["enabled"])
        for r in (req.loras or [])
    )
    _stack_dmd2 = str(stack_comps.get("dmd2_lora") or "").replace("\\", "/").rsplit("/", 1)[-1]
    if not dmd2_rows and not _dmd2_explicitly_off and _stack_dmd2.startswith(MOSS_IMAGE_DMD2_PREFIX):
        dmd2_rows = [{"on": True, "lora": _stack_dmd2, "strength": 1.0}]
        notes.append(f"Stack-bound DMD2 LoRA {_stack_dmd2} @1.0 (bypass) for Turbo sampling.")
    elif not dmd2_rows and not _dmd2_explicitly_off and MOSS_IMAGE_DMD2_LORA in (disc.get("loras") or []):
        # Turbo sampling below is only trained-for with the DMD2 LoRA applied;
        # auto-bind it (strength 1) when present on disk and not already requested.
        dmd2_rows = [{"on": True, "lora": MOSS_IMAGE_DMD2_LORA, "strength": 1.0}]
        notes.append(f"Auto-bound DMD2 LoRA {MOSS_IMAGE_DMD2_LORA} @1.0 (bypass) for Turbo sampling.")
    dmd2_lora_name = ""
    for row in dmd2_rows:
        dmd2_lora_name = str(row["lora"]).replace("\\", "/").rsplit("/", 1)[-1]
        bypass_id = g.add(
            "LoraLoaderBypassModelOnly",
            {
                "model": model_ref,
                "lora_name": dmd2_lora_name,
                "strength_model": float(row.get("strength") or 1.0),
            },
            title=f"MOSS DMD2 LoRA (bypass, {dmd2_lora_name})",
        )
        model_ref = [bypass_id, 0]
    lora_quantized_layers = str(req.lora_quantized_layers or config.generation.lora_quantized_layers or "auto")
    if style_loras:
        lora_inputs: dict[str, Any] = {
            "model": model_ref,
            "quantized_layers": lora_quantized_layers,
        }
        for idx, row in enumerate(style_loras, 1):
            lora_inputs[f"lora_{idx}"] = row
        lora_id = g.add("KeystoneLoras", lora_inputs, title="Keystone LoRAs (MOSS Image)")
        model_ref = [lora_id, 0]

    # 2b. Opt-in torch.compile / CUDA Graph wrapper for fixed-shape image inference
    compile_dit = normalize_compile_dit(req.compile_dit if req.compile_dit is not None else getattr(config.moss_image, "compile_dit", "off"))
    if compile_dit in ("inductor", "cudagraphs"):
        tc_id = g.add(
            "TorchCompileModel",
            {"model": model_ref, "backend": compile_dit},
            title=f"TorchCompileModel ({compile_dit})",
        )
        model_ref = [tc_id, 0]

    # 3. DMD2-trained shift 4.4817. No SLG: Turbo CFG 1.0 has no negative branch.
    shift_id = g.add(
        "ModelSamplingAuraFlow",
        {"model": model_ref, "shift": MOSS_IMAGE_SHIFT},
        title="ModelSamplingAuraFlow (shift 4.4817, DMD2)",
    )
    model_ref = [shift_id, 0]

    # 4. Load Qwen3.5 9B text encoder (CLIP type moss_image) & FLUX.2 small VAE
    clip_id = g.add(
        "CLIPLoader",
        {"clip_name": clip_name, "type": "moss_image", "device": clip_device},
        title="MOSS Image Qwen3.5 CLIP",
    )
    vae_id = g.add("VAELoader", {"vae_name": vae_name}, title="MOSS Image FLUX.2 VAE")

    # 5. Positive conditioning only (DMD2 Turbo: no negative prompt)
    cond_id = g.add(
        "CLIPTextEncode",
        {"clip": [clip_id, 0], "text": req.prompt},
        title="CLIP Text Encode (MOSS T2I)",
    )

    # 6. Empty Flux2 latent at target canvas
    latent_id = g.add(
        "EmptyFlux2LatentImage",
        {"width": width, "height": height, "batch_size": 1},
        title="Empty Flux2 Latent (MOSS)",
    )

    # 7. CFG 1.0 Turbo sampling (BasicGuider + SamplerCustomAdvanced)
    guider_id = g.add(
        "BasicGuider",
        {"model": model_ref, "conditioning": [cond_id, 0]},
        title="BasicGuider (CFG 1.0 Turbo)",
    )
    noise_id = g.add("RandomNoise", {"noise_seed": seed}, title="RandomNoise")
    samp_id = g.add("KSamplerSelect", {"sampler_name": sampler_name}, title=f"KSamplerSelect ({sampler_name})")
    sched_id = g.add(
        "BasicScheduler",
        {"model": model_ref, "scheduler": scheduler, "steps": steps, "denoise": 1.0},
        title=f"BasicScheduler ({scheduler}, {steps} steps)",
    )
    sampler_adv_id = g.add(
        "SamplerCustomAdvanced",
        {
            "noise": [noise_id, 0],
            "guider": [guider_id, 0],
            "sampler": [samp_id, 0],
            "sigmas": [sched_id, 0],
            "latent_image": [latent_id, 0],
        },
        title="SamplerCustomAdvanced (MOSS Image)",
    )

    # 8. VAE Decode & SaveImage
    dec_id = g.add("VAEDecode", {"samples": [sampler_adv_id, 0], "vae": [vae_id, 0]}, title="VAE Decode")
    save_id = g.add(
        "SaveImage",
        {"images": [dec_id, 0], "filename_prefix": req.filename_prefix},
        title="Save Image (MOSS Image)",
    )

    meta = {
        "modality": "image",
        "adapter": "moss_image",
        "mode": "MOSS_T2I",
        "prompt": req.prompt,
        "seed": seed,
        "cfg": MOSS_IMAGE_CFG_LOCKED,
        "steps": steps,
        "denoise": 1.0,
        "sampler_name": sampler_name,
        "scheduler": scheduler,
        "width": width,
        "height": height,
        "megapixels": round((width * height) / 1_000_000.0, 2),
        "aspect_ratio": aspect_ratio,
        "batch_size": 1,
        "unet": unet_name,
        "weight_dtype": unet_weight_dtype,
        "compute_dtype": compute_dtype,
        "enable_fp16_accumulation": enable_fp16_accum,
        "clip": clip_name,
        "clip_device": clip_device,
        "vae": vae_name,
        "shift": MOSS_IMAGE_SHIFT,
        "dmd2_lora": dmd2_lora_name or None,
        "user_loras": style_loras,
        "loras": user_loras,
        "lora_quantized_layers": lora_quantized_layers,
        "compile_dit": compile_dit,
        "cond_node_id": cond_id,
        "save_node_id": save_id,
        "notes": notes,
    }
    return g.nodes, meta
