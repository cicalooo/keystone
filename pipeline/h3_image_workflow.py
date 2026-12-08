"""Deterministic ComfyUI API workflow builder for MiniMax H3 Image (T2I, I2I, Ref-to-Image, CFG 1.0)."""
from __future__ import annotations

import math
import secrets
from typing import Any

from .config import (
    H3_ASPECT_RATIOS,
    H3ImageGenerationRequest,
    PipelineConfig,
    normalize_compile_dit,
    normalize_sampler_name,
    normalize_scheduler_name,
    parse_aspect_ratio_wh,
)
from .h3_workflow import _GraphBuilder, _clamp, _normalize_lora_rows

H3_IMAGE_CFG_LOCKED = 1.0
H3_IMAGE_CANVAS_MULTIPLE = 32
H3_IMAGE_MAX_AREA_PX = 4096 * 4096  # 16,777,216 px (16 MP trained ceiling)
H3_IMAGE_MODES = ("H3_IMG_T2I", "H3_IMG_I2I", "H3_IMG_REF")
H3_IMAGE_MAX_REFS = 16


def solve_h3_image_dimensions(aspect_ratio: str, megapixels: float = 4.0) -> tuple[int, int]:
    """Solve pixel dimensions from aspect ratio and megapixels, snapped to /32 for MiniMax H3 Image."""
    _, w_part, h_part = parse_aspect_ratio_wh(aspect_ratio, "16:9")
    mp = _clamp(float(megapixels), 0.5, 16.0)
    target_px = mp * 1_000_000.0
    ratio = w_part / h_part
    raw_w = math.sqrt(target_px * ratio)
    raw_h = raw_w / ratio
    mult = H3_IMAGE_CANVAS_MULTIPLE
    width = max(256, int(round(raw_w / mult)) * mult)
    height = max(256, int(round(raw_h / mult)) * mult)
    while width * height > H3_IMAGE_MAX_AREA_PX:
        if width >= height and width > 256:
            width -= mult
        elif height > 256:
            height -= mult
        else:
            break
    return width, height


def _normalize_h3_image_mode(raw_mode: str, ref_count: int, notes: list[str]) -> str:
    m = str(raw_mode or "H3_IMG_T2I").strip().upper()
    alias = {
        "T2I": "H3_IMG_T2I",
        "H3_IMG_T2I": "H3_IMG_T2I",
        "I2I": "H3_IMG_I2I",
        "H3_IMG_I2I": "H3_IMG_I2I",
        "REF": "H3_IMG_REF",
        "REF2I": "H3_IMG_REF",
        "H3_IMG_REF": "H3_IMG_REF",
    }
    norm = alias.get(m, "H3_IMG_REF" if ref_count > 0 else "H3_IMG_T2I")
    if ref_count <= 0 and norm != "H3_IMG_T2I":
        notes.append(f"{norm} requested with 0 reference images; falling back to H3_IMG_T2I.")
        return "H3_IMG_T2I"
    return norm


def build_h3_image_workflow(
    req: H3ImageGenerationRequest,
    config: PipelineConfig,
    stack: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Compile a MiniMax H3 Image (CFG 1.0, 6-step PDD grid) ComfyUI API workflow."""
    g = _GraphBuilder()
    notes: list[str] = []
    disc = config.discovered_models or {}
    stack_comps = (stack or {}).get("components") or {}
    stack_loader = (stack or {}).get("loader") or {}
    stack_defs = (stack or {}).get("defaults") or {}

    unet_name = (
        req.unet_name
        or stack_comps.get("unet")
        or (disc.get("h3_image_unets") or [""])[0]
        or "minimax_h3_image_pruned_w4a8.safetensors"
    )
    clip_name = (
        req.clip_name
        or stack_comps.get("clip")
        or (disc.get("h3_clips") or disc.get("text_encoders") or [""])[0]
        or "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    )
    vae_name = (
        req.vae_name
        or stack_comps.get("vae")
        or (disc.get("h3_image_vaes") or [""])[0]
        or "minimax_h3_image_vae_fp16.safetensors"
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
    megapixels = round(_clamp(float(req.megapixels or config.h3_image.megapixels or 4.0), 0.5, 16.0), 2)
    width, height = solve_h3_image_dimensions(aspect_ratio, megapixels)
    steps = max(1, min(50, int(req.steps or config.h3_image.steps or 6)))
    seed = secrets.randbelow(2**31 - 1) if int(req.seed) < 0 else int(req.seed)
    sampler_name = normalize_sampler_name(req.sampler_name or config.h3_image.sampler_name, "minimax_h3_image")
    scheduler = normalize_scheduler_name(req.scheduler or config.h3_image.scheduler, "minimax_h3_image")

    raw_refs = [p for p in (req.ref_images or []) if p]
    if len(raw_refs) > H3_IMAGE_MAX_REFS:
        notes.append(f"MiniMax H3 Image supports up to {H3_IMAGE_MAX_REFS} reference images; extra references ignored.")
    ref_images = raw_refs[:H3_IMAGE_MAX_REFS]

    effective_mode = _normalize_h3_image_mode(req.mode, len(ref_images), notes)
    is_i2i = effective_mode == "H3_IMG_I2I"
    is_ref = effective_mode == "H3_IMG_REF"
    use_refs = is_i2i or is_ref

    anchor_ref_latents = (
        bool(req.anchor_ref_latents)
        if req.anchor_ref_latents is not None
        else bool(stack_defs.get("anchor_ref_latents", config.h3_image.anchor_ref_latents))
    )
    match_source_size = (
        bool(req.match_source_size)
        if req.match_source_size is not None
        else bool(stack_defs.get("match_source_size", config.h3_image.match_source_size))
    )
    denoise = _clamp(
        float(req.denoise if req.denoise is not None else stack_defs.get("denoise", config.h3_image.denoise)),
        0.05,
        1.0,
    ) if is_i2i else 1.0

    # 1. Load MiniMax H3 Image DiT via KeystoneDiffusionModelLoader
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
        title="Keystone Diffusion Model Loader (MiniMax H3 Image)",
    )
    model_ref: list[Any] = [model_id, 0]

    # 2. Optional user style LoRAs
    user_loras = _normalize_lora_rows(req.loras)
    lora_quantized_layers = str(req.lora_quantized_layers or config.generation.lora_quantized_layers or "auto")
    if user_loras:
        lora_inputs: dict[str, Any] = {
            "model": model_ref,
            "quantized_layers": lora_quantized_layers,
        }
        for idx, row in enumerate(user_loras, 1):
            lora_inputs[f"lora_{idx}"] = row
        lora_id = g.add("KeystoneLoras", lora_inputs, title="Keystone LoRAs (H3 Image)")
        model_ref = [lora_id, 0]

    # 2b. Opt-in torch.compile / CUDA Graph wrapper for fixed-shape image inference
    compile_dit = normalize_compile_dit(req.compile_dit if req.compile_dit is not None else getattr(config.h3_image, "compile_dit", "off"))
    if compile_dit in ("inductor", "cudagraphs"):
        tc_id = g.add(
            "TorchCompileModel",
            {"model": model_ref, "backend": compile_dit},
            title=f"TorchCompileModel ({compile_dit})",
        )
        model_ref = [tc_id, 0]

    # 3. Load MiniMax Qwen3-VL CLIP & H3 Image VAE
    clip_id = g.add(
        "CLIPLoader",
        {"clip_name": clip_name, "type": "minimax", "device": clip_device},
        title="MiniMax H3 Qwen3-VL CLIP",
    )
    vae_id = g.add("VAELoader", {"vae_name": vae_name}, title="MiniMax H3 Image VAE")

    # 4. Reference / source image loaders (max 16)
    img_refs: list[list[Any]] = []
    if use_refs:
        for idx, path in enumerate(ref_images, 1):
            lid = g.add("LoadImage", {"image": path}, title=f"Picture {idx}")
            img_refs.append([lid, 0])

    # 5. MiniMaxH3ImageConditioning (supports up to 16 images.<image_i> inputs)
    cond_w, cond_h = (0, 0) if (is_ref and match_source_size and img_refs) else (width, height)
    cond_inputs: dict[str, Any] = {
        "clip": [clip_id, 0],
        "prompt": req.prompt,
        "width": cond_w,
        "height": cond_h,
    }
    if effective_mode == "H3_IMG_T2I" or anchor_ref_latents:
        cond_inputs["vae"] = [vae_id, 0]
    else:
        notes.append("VAE omitted from MiniMaxH3ImageConditioning: semantic vision-only reference conditioning.")

    if use_refs:
        for idx, ref in enumerate(img_refs, 1):
            cond_inputs[f"images.image_{idx}"] = ref

    cond_id = g.add(
        "MiniMaxH3ImageConditioning",
        cond_inputs,
        title=f"MiniMax H3 Image Conditioning ({effective_mode})",
    )

    # 6. Target Latent (T2I/REF use Conditioning's empty latent; I2I encodes Image 1 + denoise < 1.0)
    if is_i2i and img_refs:
        scale_id = g.add(
            "ImageScale",
            {
                "image": img_refs[0],
                "upscale_method": "lanczos",
                "width": width,
                "height": height,
                "crop": "center",
            },
            title="ImageScale (H3 Image I2I)",
        )
        enc_id = g.add(
            "VAEEncode",
            {"pixels": [scale_id, 0], "vae": [vae_id, 0]},
            title="VAEEncode (H3 Image I2I)",
        )
        latent_ref: list[Any] = [enc_id, 0]
    else:
        latent_ref = [cond_id, 1]

    # 7. CFG 1.0 Sampling on MiniMaxH3ImageModelSampling PDD sigma grid (BasicGuider + SamplerCustomAdvanced)
    guider_id = g.add(
        "BasicGuider",
        {"model": model_ref, "conditioning": [cond_id, 0]},
        title="BasicGuider (CFG 1.0 PDD)",
    )
    noise_id = g.add("RandomNoise", {"noise_seed": seed}, title="RandomNoise")
    if sampler_name == "er_sde":
        samp_id = g.add(
            "SamplerER_SDE",
            {"solver_type": "ODE", "max_stage": 3, "eta": 0.0, "s_noise": 1.0},
            title="Sampler ER-SDE (ODE)",
        )
    else:
        samp_id = g.add("KSamplerSelect", {"sampler_name": sampler_name}, title=f"KSamplerSelect ({sampler_name})")
    sched_id = g.add(
        "BasicScheduler",
        {"model": model_ref, "scheduler": scheduler, "steps": steps, "denoise": denoise},
        title=f"BasicScheduler ({scheduler}, denoise={denoise:.2f})",
    )
    sampler_adv_id = g.add(
        "SamplerCustomAdvanced",
        {
            "noise": [noise_id, 0],
            "guider": [guider_id, 0],
            "sampler": [samp_id, 0],
            "sigmas": [sched_id, 0],
            "latent_image": latent_ref,
        },
        title="SamplerCustomAdvanced (H3 Image)",
    )

    # 8. VAE Decode & SaveImage
    dec_id = g.add("VAEDecode", {"samples": [sampler_adv_id, 0], "vae": [vae_id, 0]}, title="VAE Decode")
    save_id = g.add(
        "SaveImage",
        {"images": [dec_id, 0], "filename_prefix": req.filename_prefix},
        title="Save Image (H3 Image)",
    )

    meta = {
        "modality": "image",
        "adapter": "minimax_h3_image",
        "mode": effective_mode,
        "prompt": req.prompt,
        "seed": seed,
        "cfg": H3_IMAGE_CFG_LOCKED,
        "steps": steps,
        "denoise": denoise,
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
        "vae": vae_name,
        "ref_count": len(img_refs) if use_refs else 0,
        "anchor_ref_latents": anchor_ref_latents,
        "match_source_size": match_source_size,
        "user_loras": user_loras,
        "loras": user_loras,
        "lora_quantized_layers": lora_quantized_layers,
        "compile_dit": compile_dit,
        "cond_node_id": cond_id,
        "save_node_id": save_id,
        "notes": notes,
    }
    return g.nodes, meta
