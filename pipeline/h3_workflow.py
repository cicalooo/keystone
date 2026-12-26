"""Deterministic ComfyUI API MiniMax H3 workflow builder emitting Keystone-branded nodes + ComfyUI core."""
from __future__ import annotations

import math
import re
import secrets
from dataclasses import replace
from typing import Any

from .config import (
    ATTENTION_PRESETS,
    CACHE_PRESETS,
    LEGACY_ATTENTION_PRESETS,
    normalize_attention_preset,
    normalize_sampler_name,
    normalize_scheduler_name,
    H3_ASPECT_RATIOS,
    H3GenerationRequest,
    Keystone3090Config,
    PipelineConfig,
    nearest_h3_aspect_ratio,
    parse_aspect_ratio_wh,
    resolve_live_preview_cadence,
    snap_h3_duration,
)
from .h3_video_contract import retime_frame_line


class _GraphBuilder:
    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self._counter = 1

    def add(self, class_type: str, inputs: dict[str, Any], title: str | None = None) -> str:
        nid = str(self._counter)
        self._counter += 1
        node: dict[str, Any] = {"class_type": class_type, "inputs": inputs}
        if title:
            node["_meta"] = {"title": title}
        self.nodes[nid] = node
        return nid


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _normalize_lora_rows(raw_loras: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Normalize KeystoneLoras ({on, lora, strength}) and legacy ({enabled, name, strength}) rows."""
    out: list[dict[str, Any]] = []
    for row in raw_loras or []:
        if not isinstance(row, dict):
            continue
        is_on = bool(row["on"]) if "on" in row else bool(row.get("enabled", True))
        if not is_on:
            continue
        name = str(row.get("lora") or row.get("name") or "").strip()
        if not name or name == "None":
            continue
        try:
            strength = float(row.get("strength", 1.0))
        except (TypeError, ValueError):
            continue
        if strength == 0.0:
            continue
        out.append({"on": True, "lora": name, "strength": strength})
    return out


def _sol_sparse_available() -> bool:
    """True when the compiled Kitchen sol_attn kernels can run on this host.

    Probed after ``comfy.quant_ops`` when ComfyUI is importable, because ComfyUI
    disables Kitchen's CUDA backend on PyTorch builds older than cu130 (and the
    sparse kernels with it). Unknown/probe failure returns True: the CurveAttn
    node re-probes at apply time and falls back to dense per call, so the
    builder only steps down to h3_dense on a definitive False.
    """
    try:
        import comfy_kitchen as ck
    except Exception:
        return True
    try:
        import torch

        cuda = getattr(torch.version, "cuda", None)
        if cuda and not getattr(torch.version, "hip", None):
            if tuple(int(x) for x in str(cuda).split(".")[:1]) < (13,):
                return False
    except Exception:
        pass
    try:
        return bool(ck.sol_attn_is_available())
    except Exception:
        return True


_CURVE_OVERRIDE_KEYS = (
    "keep_percent", "keep_percent_end", "tau", "tau_end", "qkv_mode", "dense_steps",
    "dense_last_steps", "min_tokens", "protect_audio", "protect_prefix", "dense_backend",
    "start_percent", "end_percent", "extra_tokens", "tail",
)


def _estimate_h3_tokens(frames: int, megapixels: float, aspect_w: float, aspect_h: float, multiple: int = 32) -> int:
    """Target-video DiT tokens: H3 packs 17k+5 frames into 5k+2 latent frames, 32 px per token."""
    k = max(0, (int(frames) - 5) // 17)
    latent_t = 5 * k + 2
    ratio = max(1e-6, float(aspect_w) / max(1e-6, float(aspect_h)))
    w = math.sqrt(max(0.01, float(megapixels)) * 1_000_000.0 * ratio)
    h = w / ratio
    mult = max(16, int(multiple or 32))
    w_px = max(mult, int(w // mult) * mult)
    h_px = max(mult, int(h // mult) * mult)
    return latent_t * (h_px // 32) * (w_px // 32)


def _native_qkv_token_budget(vram_gib: float) -> int:
    """Largest sequence that keeps full QKV resident without crowding a W6A8 DiT.

    Native QKV skips chunked Sol's first-step statistics pass (~25 ms per layer at
    14k tokens on an RTX 3090) at the cost of ~3 x tokens x 14 KiB of VRAM.
    """
    if vram_gib <= 17.0:
        return 0
    if vram_gib <= 25.0:
        return 16384
    if vram_gib <= 33.0:
        return 32768
    return 65536


def _upscale_max_mp(vram_gib: float) -> float:
    """Largest two-pass Upscale target per GPU class; only the 24 GiB (RTX 3090) value is tested."""
    for limit, mp in ((13.0, 0.5), (17.0, 0.6), (25.0, 1.0), (33.0, 1.5)):
        if vram_gib <= limit:
            return mp
    return 2.0


def _resolve_upscale(
    req: H3GenerationRequest, config: PipelineConfig, base_mp: float, notes: list[str],
) -> tuple[float, dict[str, Any] | None]:
    """Two-pass Upscale settings (request over cf3090 defaults) -> (base MP, plan or None)."""
    cf = config.cf3090
    if not (req.upscale if req.upscale is not None else cf.upscale):
        return base_mp, None
    base = round(_clamp(base_mp, 0.2, 0.6), 2)
    if base != base_mp:
        notes.append(f"Upscale: base {base_mp:.2f}MP -> {base:.2f}MP (two-pass base range is 0.2-0.6).")
    cap = _upscale_max_mp(float(config.hardware.vram_gib))
    want = float(req.upscale_mp if req.upscale_mp is not None else cf.upscale_mp)
    target = round(_clamp(want, 0.5, cap), 2)
    if target != round(want, 2):
        notes.append(f"Upscale: target {want:.2f}MP -> {target:.2f}MP (limit {cap:.1f}MP for this GPU).")
    if target <= base:
        notes.append(f"Upscale skipped: target {target:.2f}MP is not above the {base:.2f}MP base.")
        return base, None

    method = str(req.upscale_method or cf.upscale_method or "auto").strip().lower()
    if method not in ("auto", "model", "latent"):
        method = "auto"
    installed = cf.upscale_model in (config.discovered_models.get("latent_upscalers") or [])
    if method == "auto":
        method = "model" if installed else "latent"
    elif method == "model" and not installed:
        notes.append(f"Upscale: {cf.upscale_model} is not installed in latent_upscale_models; using latent resize.")
        method = "latent"
    strength = req.upscale_strength
    if strength is None:
        strength = cf.upscale_strength_model if method == "model" else cf.upscale_strength_latent
    steps = req.upscale_steps if req.upscale_steps is not None else cf.upscale_steps
    audio = req.upscale_audio_refine if req.upscale_audio_refine is not None else cf.upscale_audio_refine
    return base, {
        "method": method,
        "model": cf.upscale_model if method == "model" else None,
        "target_mp": target,
        "strength": round(_clamp(strength, 0.05, 1.0), 2),
        "steps": max(1, min(16, int(steps))),
        "audio_refine": round(_clamp(audio, 0.0, 1.0), 2),
    }


# Lightx2v's own sampling settings for these LoRAs (LightX2V configs/minimax_h3/distill/4steps).
_FL2V_TURBO_4STEP = re.compile(r"fl2v_turbo_4step_v[\d.]+_768p", re.IGNORECASE)
_TURBO_SLA = re.compile(r"fl2v_turbo_4step_v[\d.]+_768p_sla", re.IGNORECASE)


def _fl2v_lora(req: H3GenerationRequest, pattern: re.Pattern[str]) -> bool:
    """True when a matching LoRA is active on a clip it was trained for: text or first/last frame, no references."""
    if req.mode.upper() == "REF2VA" or req.ref_videos or req.ref_audios or req.refmods:
        return False
    return any(pattern.search(row["lora"]) for row in _normalize_lora_rows(req.loras))


def _auto_sla(req: H3GenerationRequest, config: PipelineConfig) -> bool:
    preset = normalize_attention_preset(req.attention_preset or config.attention.preset)
    return preset == "h3_auto" and _fl2v_lora(req, _TURBO_SLA)


def _resolve_attention_preset(
    req: H3GenerationRequest,
    config: PipelineConfig,
    megapixels: float,
    *,
    est_tokens: int = 0,
) -> tuple[str, dict[str, Any], list[str]]:
    notes: list[str] = []
    raw_key = req.attention_preset or config.attention.preset
    key = normalize_attention_preset(raw_key)
    if raw_key and raw_key != key:
        if raw_key in ATTENTION_PRESETS or raw_key in LEGACY_ATTENTION_PRESETS:
            notes.append(f"Attention preset '{raw_key}' was retired; using '{key}'.")
        else:
            notes.append(f"Unknown attention preset '{raw_key}', falling back to '{key}'.")

    preset = dict(ATTENTION_PRESETS[key])
    if preset["backend"] == "curveattn":
        if key == config.attention.preset:
            ac = config.attention
            for k in _CURVE_OVERRIDE_KEYS:
                if hasattr(ac, k):
                    preset[k] = getattr(ac, k)
        for k, v in (req.attention_overrides or {}).items():
            if v is not None and k in _CURVE_OVERRIDE_KEYS:
                preset[k] = v

    if _auto_sla(req, config):
        # After the overrides: the web UI always sends Auto's keep % and dense steps.
        key = "h3_sla"
        sla = ATTENTION_PRESETS[key]
        for k in ("label", "short_label", "vram_note", "selection", "keep_percent", "keep_percent_end",
                  "dense_steps", "dense_last_steps"):
            preset[k] = sla[k]
        notes.append("Turbo-SLA LoRA: using the settings it was trained with (SLA 15%, Euler, Simple).")

    if preset["backend"] == "curveattn" and not _sol_sparse_available():
        notes.append(
            "Comfy Kitchen sol_attn is not available (needs PyTorch cu130+ and an sm_80+ "
            f"CUDA GPU, or WMMA HIP); stepped down {key} -> h3_dense (Kitchen INT8 dense)."
        )
        key = "h3_dense"
        preset = dict(ATTENTION_PRESETS[key])

    if preset["backend"] == "curveattn":
        preset["keep_percent"] = _clamp(preset.get("keep_percent", 10.0), 0.5, 95.0)
        kpe = float(preset.get("keep_percent_end", -1.0))
        preset["keep_percent_end"] = -1.0 if kpe < 0.5 else _clamp(kpe, 0.5, 95.0)
        preset["tau"] = _clamp(preset.get("tau", 1.5), 0.0, 4.0)
        te = float(preset.get("tau_end", -1.0))
        preset["tau_end"] = -1.0 if te < 0.0 else _clamp(te, 0.0, 4.0)
        preset["min_tokens"] = max(0, min(1 << 20, int(preset.get("min_tokens", 12288))))
        preset["dense_last_steps"] = max(0, min(16, int(preset.get("dense_last_steps", 0))))
        preset["dense_steps"] = str(preset.get("dense_steps") or "")
        if preset.get("qkv_mode") not in ("auto", "native", "owned_bf16", "chunked"):
            preset["qkv_mode"] = "auto"
        if preset["qkv_mode"] == "auto":
            budget = _native_qkv_token_budget(float(config.hardware.vram_gib))
            fits = 0 < est_tokens <= budget and not req.ref_videos
            preset["qkv_mode"] = "native" if fits else "chunked"
        if preset.get("dense_backend") not in ("comfy_kitchen_int8", "pytorch"):
            preset["dense_backend"] = "comfy_kitchen_int8"
        # VRAM guard: long or large clips (or several ref videos on <=24 GiB) always stream QKV.
        guard_on = req.auto_vram_guard and config.attention.auto_vram_guard
        if guard_on and preset["qkv_mode"] != "chunked":
            hw = config.hardware
            heavy = (
                req.duration > float(hw.vram_guard_max_duration)
                or megapixels > float(hw.vram_guard_max_mp)
                or (float(hw.vram_gib) <= 24.5 and len(req.ref_videos) >= 2)
            )
            if heavy:
                notes.append(
                    f"VRAM guard ({hw.gpu_name or f'{float(hw.vram_gib):.0f} GiB GPU'}) switched QKV "
                    f"{preset['qkv_mode']} -> chunked for duration={req.duration}s, mp={megapixels:.2f}, "
                    f"ref_videos={len(req.ref_videos)}."
                )
                preset["qkv_mode"] = "chunked"

    return key, preset, notes


def _wire_attention_patch(
    g: _GraphBuilder,
    model_ref: list[Any],
    preset: dict[str, Any],
    *,
    disable_fp16_accum: bool = True,
) -> list[Any]:
    if preset["backend"] == "curveattn":
        sel = preset["selection"]
        inputs: dict[str, Any] = {
            "model": model_ref,
            "selection": sel,
            "min_tokens": int(preset.get("min_tokens", 12288)),
            "dense_steps": str(preset.get("dense_steps", "")),
            "dense_last_steps": int(preset.get("dense_last_steps", 0)),
            "start_percent": float(preset.get("start_percent", 0.0)),
            "end_percent": float(preset.get("end_percent", 1.0)),
            "protect_audio": bool(preset.get("protect_audio", False)),
            "protect_prefix": bool(preset.get("protect_prefix", False)),
            "extra_tokens": int(preset.get("extra_tokens", 0)),
            "tail": bool(preset.get("tail", False)),
            "disable_fp16_accum": bool(disable_fp16_accum),
            "dense_backend": str(preset.get("dense_backend", "comfy_kitchen_int8")),
            "qkv_mode": str(preset.get("qkv_mode", "chunked")),
            "verbose": False,
        }
        if sel == "auto":
            inputs["selection.tau"] = float(preset.get("tau", 1.5))
            inputs["selection.keep_percent"] = float(preset.get("keep_percent", 10.0))
        elif sel in ("vsa", "sla"):
            inputs["selection.keep_percent"] = float(preset.get("keep_percent", 10.0 if sel == "vsa" else 20.0))
            inputs["selection.keep_percent_end"] = float(preset.get("keep_percent_end", -1.0))
        elif sel == "sol-attn":
            inputs["selection.tau"] = float(preset.get("tau", 1.5))
            inputs["selection.tau_end"] = float(preset.get("tau_end", -1.0))
        nid = g.add("KeystoneCurveAttnSparse", inputs, title=f"Keystone Sparse Attention ({sel})")
        return [nid, 0]

    nid = g.add(
        "ModelAttentionBackend",
        {"model": model_ref, "attention": str(preset.get("attention", "comfy kitchen attention"))},
        title="ModelAttentionBackend (Kitchen INT8 dense)",
    )
    return [nid, 0]


def build_h3_workflow(
    req: H3GenerationRequest,
    config: PipelineConfig,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build a schema-accurate MiniMax H3 ComfyUI API graph using Keystone nodes & ComfyUI core."""
    g = _GraphBuilder()
    cf = config.cf3090
    megapixels = round(_clamp(float(req.megapixels if req.megapixels is not None else cf.megapixels), 0.1, 2.0), 2)
    steps = max(1, min(50, int(req.steps)))
    raw_ar = str(req.aspect_ratio or "9:16").strip()
    aspect_ratio, ar_w, ar_h = parse_aspect_ratio_wh(raw_ar, "9:16")
    is_preset_ar = aspect_ratio in H3_ASPECT_RATIOS
    unet_name = req.unet_name or config.comfy.default_unet
    unet_weight_dtype = str(req.unet_weight_dtype or config.comfy.unet_weight_dtype or "default")
    if unet_weight_dtype not in ("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2", "fp16", "bf16", "fp32"):
        unet_weight_dtype = "default"
    compute_dtype = str(req.compute_dtype or config.comfy.compute_dtype or "bf16")
    if compute_dtype not in ("default", "fp16", "bf16", "fp32"):
        compute_dtype = "bf16"
    enable_fp16_accum = (
        bool(req.enable_fp16_accumulation)
        if req.enable_fp16_accumulation is not None
        else bool(config.comfy.enable_fp16_accumulation)
    )
    clip_name = req.clip_name or config.comfy.default_clip
    clip_device = req.clip_device or config.comfy.clip_device or "default"
    video_vae_name = req.video_vae_name or config.comfy.default_video_vae
    audio_vae_name = req.audio_vae_name or config.comfy.default_audio_vae
    seed = req.seed if req.seed >= 0 else secrets.randbelow(2 ** 50)
    snap_mode = str(req.h3_snap_mode or config.generation.h3_snap_mode or "nearest").strip().lower()
    if snap_mode not in ("nearest", "down", "up"):
        snap_mode = "nearest"
    snapped_frames, actual_duration_s = snap_h3_duration(req.duration, snap_mode)
    prompt = retime_frame_line(req.prompt, actual_duration_s)
    up_notes: list[str] = []
    megapixels, up = _resolve_upscale(req, config, megapixels, up_notes)
    plan_mp = up["target_mp"] if up else megapixels  # attention and the VRAM guard plan for the bigger pass
    attn_key, attn_preset, notes = _resolve_attention_preset(
        req, config, plan_mp,
        est_tokens=_estimate_h3_tokens(snapped_frames, plan_mp, ar_w, ar_h, int(cf.multiple or 32)),
    )
    notes[:0] = up_notes

    # A video edit has to know the source video by its label and the new person or object in detail.
    if req.ref_videos and re.search(r"\[[^\]]*\bvideo editing\b[^\]]*\]", prompt):
        if cf.ref_qwen_size == "none":  # no <Video N> label reaches the text encoder
            cf = replace(cf, ref_qwen_size=Keystone3090Config.ref_qwen_size)
            notes.append(f"Video edit: Qwen Vision Ref Size none -> {cf.ref_qwen_size}, so the prompt can refer to <Video 1>.")
        # shortcut: two pictures at most, as each can add ~6k tokens to every step; raise it when VRAM allows.
        if 0 < len(req.ref_images) <= 2 and cf.ref_image_size not in ("max", "native"):
            notes.append(f"Video edit: Ref Image Size {cf.ref_image_size} -> max, for likeness.")
            cf = replace(cf, ref_image_size="max")

    # 1. Load MiniMax H3 diffusion model via KeystoneDiffusionModelLoader
    unet_id = g.add(
        "KeystoneDiffusionModelLoader",
        {
            "model_name": unet_name,
            "weight_dtype": unet_weight_dtype,
            "compute_dtype": compute_dtype,
            "patch_cublaslinear": False,
            "sage_attention": "disabled",
            "enable_fp16_accumulation": enable_fp16_accum,
        },
        title="Keystone Diffusion Model Loader (H3)",
    )
    model_ref: list[Any] = [unet_id, 0]

    # Optional stacked LoRAs via KeystoneLoras
    active_loras = _normalize_lora_rows(req.loras)
    lora_quantized_layers = str(req.lora_quantized_layers or config.generation.lora_quantized_layers or "auto")
    if lora_quantized_layers not in ("auto", "branch", "merge"):
        lora_quantized_layers = "auto"
    if active_loras:
        lora_inputs: dict[str, Any] = {
            "model": model_ref,
            "quantized_layers": lora_quantized_layers,
        }
        for idx, row in enumerate(active_loras, 1):
            lora_inputs[f"lora_{idx}"] = {
                "on": True,
                "lora": row["lora"],
                "strength": float(row["strength"]),
            }
        lid = g.add(
            "KeystoneLoras",
            lora_inputs,
            title=f"Keystone LoRAs ({len(active_loras)} active, {lora_quantized_layers})",
        )
        model_ref = [lid, 0]

    # 2. Keystone Live Preview (24 fps TAEHV, vae_preview strictly off)
    live_preview_node_id: str | None = None
    lp = config.live_preview
    lp_every = resolve_live_preview_cadence(
        int(getattr(lp, "every_n_steps", 0) or 0),
        steps,
        megapixels,
        actual_duration_s,
    )
    if lp.enabled:
        live_preview_node_id = g.add(
            "KeystoneLivePreview",
            {
                "model": model_ref,
                "preview_frames": int(lp.preview_frames),
                "preview_fps": int(lp.preview_fps),
                "max_resolution": int(lp.max_resolution),
                "every_n_steps": lp_every,
                "tae_decoder": str(lp.tae_decoder or config.comfy.default_tae_decoder),
                "suppress_default_preview": True,
                "throttle_secs": 0.0,
                "tae_mode": str(lp.tae_mode),
                "vae_preview": str(lp.vae_preview) if config.hardware.allow_vae_preview else "off",
                "encode_quality": str(lp.encode_quality),
                "verbose": False,
            },
            title="Keystone Live Preview (TAEHV)",
        )
        model_ref = [live_preview_node_id, 0]

    # 3. Selectable Attention Patch
    model_ref = _wire_attention_patch(g, model_ref, attn_preset, disable_fp16_accum=(not enable_fp16_accum))

    # 4. Optional Keystone Residual Cache
    cache_preset = req.cache_preset if req.cache_preset is not None else config.attention.cache_preset
    if cache_preset not in CACHE_PRESETS:
        cache_preset = "off"
    cache_applied = "off"
    if cache_preset != "off":
        if attn_preset.get("supports_cache", False):
            cov = req.cache_overrides or {}
            ac = config.attention
            max_mib = int(cov.get("cache_max_mib", cov.get("max_mib", ac.cache_max_mib)))
            cache_inputs: dict[str, Any] = {
                "model": model_ref,
                "preset": cache_preset,
                "max_mib": max(0, min(8192, max_mib)),
            }
            if cache_preset == "manual":
                span = str(cov.get("cache_span", cov.get("span", ac.cache_span)))
                if span not in ("middle", "whole"):
                    span = "middle"
                if (
                    span == "whole"
                    and attn_preset.get("backend") == "curveattn"
                    and attn_preset.get("qkv_mode") != "native"
                ):
                    notes.append("Keystone Residual Cache manual span='whole' requires native QKV; clamped to 'middle'.")
                    span = "middle"
                start_p = _clamp(cov.get("cache_start_percent", cov.get("start_percent", ac.cache_start_percent)), 0.0, 1.0)
                end_p = _clamp(cov.get("cache_end_percent", cov.get("end_percent", ac.cache_end_percent)), start_p, 1.0)
                cmode = str(cov.get("cache_mode", cov.get("mode", ac.cache_mode)))
                if cmode not in ("fingerprint", "first_block"):
                    cmode = "fingerprint"
                cache_inputs.update(
                    {
                        "preset.threshold": _clamp(cov.get("cache_threshold", cov.get("threshold", ac.cache_threshold)), 0.0, 0.2),
                        "preset.max_hits": max(1, min(2, int(cov.get("cache_max_hits", cov.get("max_hits", ac.cache_max_hits))))),
                        "preset.span": span,
                        "preset.start_percent": start_p,
                        "preset.end_percent": end_p,
                        "preset.min_steps": max(2, min(64, int(cov.get("cache_min_steps", cov.get("min_steps", ac.cache_min_steps))))),
                        "preset.temporal_guard": bool(cov.get("cache_temporal_guard", cov.get("temporal_guard", ac.cache_temporal_guard))),
                        "preset.audio_guard": bool(cov.get("cache_audio_guard", cov.get("audio_guard", ac.cache_audio_guard))),
                        "preset.mode": cmode,
                    }
                )
            cid = g.add("KeystoneCurveAttnCache", cache_inputs, title=f"Keystone Residual Cache ({cache_preset})")
            model_ref = [cid, 0]
            cache_applied = cache_preset
        else:
            notes.append(f"Keystone Residual Cache ({cache_preset}) skipped because '{attn_key}' manages its own turbo patch.")

    # 5. ComfyUI Core MiniMax H3 Sigma Shift + CLIP + Video VAE + Audio VAE
    shift_video = float(req.shift_video)
    if shift_video == H3GenerationRequest.shift_video and _fl2v_lora(req, _FL2V_TURBO_4STEP):
        shift_video = 6.0
        notes.append(f"FL2V 4-step Turbo LoRA: video shift {req.shift_video:g} -> 6, as it was trained.")
    shift_id = g.add(
        "MiniMaxH3SigmaShift",
        {
            "model": model_ref,
            "shift_video": shift_video,
            "shift_audio": float(req.shift_audio),
        },
        title="ModelSamplingMiniMaxH3",
    )
    model_ref = [shift_id, 0]

    clip_id = g.add(
        "CLIPLoader",
        {"clip_name": clip_name, "type": "minimax", "device": clip_device},
        title="Load H3 CLIP",
    )
    v_vae_id = g.add("VAELoader", {"vae_name": video_vae_name}, title="Load H3 Video VAE")
    a_vae_id = g.add("VAELoader", {"vae_name": audio_vae_name}, title="Load H3 Audio VAE")

    # 6. KeystoneH3Frameset
    if is_preset_ar:
        frameset_inputs: dict[str, Any] = {
            "aspect_ratio": aspect_ratio,
            "size_by": "scale total pixels",
            "size_by.megapixels": megapixels,
            "multiple": str(cf.multiple),
            "duration": int(max(1, min(150, round(actual_duration_s)))),
            "upscale": up["target_mp"] if up else 1.0,
        }
    else:
        mult = max(16, int(cf.multiple or 32))
        ratio_val = ar_w / ar_h
        raw_w = math.sqrt((megapixels * 1_000_000.0) * ratio_val)
        raw_h = raw_w / ratio_val
        custom_w = max(64, int(round(raw_w / mult)) * mult)
        custom_h = max(64, int(round(raw_h / mult)) * mult)
        frameset_inputs = {
            "aspect_ratio": nearest_h3_aspect_ratio(ar_w, ar_h),
            "size_by": "scale dimensions",
            "size_by.width": custom_w,
            "size_by.height": custom_h,
            "multiple": str(cf.multiple),
            "duration": int(max(1, min(150, round(actual_duration_s)))),
            "upscale": up["target_mp"] if up else 1.0,
        }
    frameset_id = g.add(
        "KeystoneH3Frameset",
        frameset_inputs,
        title=f"Keystone H3 Frameset ({aspect_ratio} · {megapixels:.1f}MP)",
    )
    width_ref = [frameset_id, 0]
    height_ref = [frameset_id, 1]
    length_val: int = int(snapped_frames)

    # 7. Reference media loaders
    img_node_refs: list[list[Any]] = []
    for i, img_name in enumerate(req.ref_images[:9], 1):
        iid = g.add("LoadImage", {"image": img_name}, title=f"Ref Image <Picture {i}>")
        img_node_refs.append([iid, 0])

    vid_node_refs: list[list[Any]] = []
    for i, vid_name in enumerate(req.ref_videos[:3], 1):
        win_start, win_len = 0.0, 0.0
        try:
            raw_win = (req.video_trims or {}).get(vid_name)
            if raw_win and len(raw_win) >= 2:
                ws, we = float(raw_win[0]), float(raw_win[1])
                if we > max(0.0, ws):
                    win_start, win_len = max(0.0, ws), round(we - max(0.0, ws), 3)
        except (TypeError, ValueError):
            win_start, win_len = 0.0, 0.0
        vid_id = g.add(
            "KeystoneLoadVideo",
            {
                "file": vid_name,
                "fps": 24.0,
                "start": win_start,
                "trim": win_len,
                "extend": 0.0,
                "megapixels": megapixels,
                "resize_filter": "bicubic",
                "frame_interp": "blend",
                "eof_mode": "hold",
                "audio": True,
                "duration_float": True,
                "h3_snap_mode": snap_mode,
                "h3_pad": "reflect",
            },
            title=f"Keystone Load Video <Video {i}>",
        )
        vid_node_refs.append([vid_id, 1])

    aud_node_refs: list[list[Any]] = []
    for i, aud_name in enumerate(req.ref_audios[:3], 1):
        aid = g.add("LoadAudio", {"audio": aud_name}, title=f"Ref Audio <Audio {i}>")
        aud_node_refs.append([aid, 0])

    # Saved Reference Cluster RefMods: their stored latents skip the VAE encode and continue
    # each type's <Picture>/<Video>/<Audio> numbering after the wired sockets above.
    refmod_ref: list[Any] | None = None
    refmod_names: list[str] = []
    for spec in req.refmods or []:
        name = str((spec or {}).get("name") or "").strip()
        if not name:
            continue
        try:
            strength = _clamp(float(spec.get("strength", 1.0)), 0.0, 1.0)
        except (TypeError, ValueError):
            strength = 1.0
        if strength <= 0.0:
            continue
        components = str(spec.get("components") or "All")
        load_inputs: dict[str, Any] = {
            "refmod": name,
            "strength": strength,
            "components": components if components in ("All", "Visual", "Audio") else "All",
            "visual_strength": 1.0,
            "audio_strength": 1.0,
        }
        if refmod_ref is not None:
            load_inputs["refmods"] = refmod_ref
        rid = g.add("KeystoneRefModLoad", load_inputs, title=f"Keystone Load RefMod ({name})")
        refmod_ref = [rid, 0]
        refmod_names.append(name)

    has_refs = bool(img_node_refs or vid_node_refs or aud_node_refs or refmod_ref)
    mode_upper = req.mode.upper()

    # 8. Conditioning & AV Latent
    pos2_ref: list[Any] | None = None  # Upscale refine conditioning; text and ref tokens are size-independent
    if (mode_upper in ("I2VA", "L2VA") and img_node_refs and not vid_node_refs and not aud_node_refs
            and refmod_ref is None):
        i2v_inputs: dict[str, Any] = {
            "clip": [clip_id, 0],
            "vae": [v_vae_id, 0],
            "prompt": prompt,
            "width": width_ref,
            "height": height_ref,
            "length": length_val,
        }
        if mode_upper == "L2VA":
            # Last-frame anchor: <Picture 1> is where the video lands.
            i2v_inputs["last_frame"] = img_node_refs[0]
            title = "MiniMax H3 L2VA (Last Frame)"
        else:
            i2v_inputs["first_frame"] = img_node_refs[0]
            if len(img_node_refs) >= 2:
                i2v_inputs["last_frame"] = img_node_refs[1]
            title = "MiniMax H3 I2VA (First/Last Frame)"
        ref_gen_id = g.add("MiniMaxH3ImageToVideo", i2v_inputs, title=title)
        if up:
            # keyframe latents live in the conditioning at the render size: rebuild them at the pass-2 size
            up_i2v_id = g.add(
                "MiniMaxH3ImageToVideo",
                {**i2v_inputs, "width": [frameset_id, 5], "height": [frameset_id, 6]},
                title=f"{title} · Upscale",
            )
            pos2_ref = [up_i2v_id, 0]
    elif has_refs:
        use_vid_own_audio = bool(req.use_video_audio) if vid_node_refs else False
        enc_inputs: dict[str, Any] = {
            "vae": [v_vae_id, 0],
            "audio_vae": [a_vae_id, 0],
            "width": width_ref,
            "height": height_ref,
            "length": length_val,
            "ref_image_size": cf.ref_image_size,
            "ref_video_use_own_audio": use_vid_own_audio,
            "ref_video_fps": 0.0,
            "ref_video_size": cf.ref_video_size,
            "ref_qwen_size": cf.ref_qwen_size,
            "ref_qwen_fps": float(cf.ref_qwen_fps),
            "ref_qwen_max_frames": int(cf.ref_qwen_max_frames),
            "ref_resize_filter": cf.ref_resize_filter,
            "length_snap": snap_mode,
            "encode_cache": bool(cf.encode_cache),
        }
        for i, ref in enumerate(img_node_refs, 1):
            enc_inputs[f"ref_images.ref_image_{i}"] = ref
        for i, ref in enumerate(vid_node_refs, 1):
            enc_inputs[f"ref_videos.ref_video_{i}"] = ref
        for i, ref in enumerate(aud_node_refs, 1):
            enc_inputs[f"ref_audios.ref_audio_{i}"] = ref
        if refmod_ref is not None:
            enc_inputs["refmods"] = refmod_ref

        enc_id = g.add("KeystoneReferenceEncodes", enc_inputs, title="Keystone Reference Encodes (Cache)")
        ref_gen_id = g.add(
            "KeystoneReferenceGeneration",
            {
                "clip": [clip_id, 0],
                "prompt": prompt,
                "width": width_ref,
                "height": height_ref,
                "length": length_val,
                "ref_image_size": cf.ref_image_size,
                "ref_video_use_own_audio": use_vid_own_audio,
                "ref_video_fps": 0.0,
                "ref_video_size": cf.ref_video_size,
                "ref_qwen_size": cf.ref_qwen_size,
                "ref_qwen_fps": float(cf.ref_qwen_fps),
                "ref_qwen_max_frames": int(cf.ref_qwen_max_frames),
                "ref_resize_filter": cf.ref_resize_filter,
                "encoded_refs": [enc_id, 0],
                "length_snap": snap_mode,
                "encode_cache": bool(cf.encode_cache),
            },
            title="Keystone Reference Generation",
        )
    else:
        ref_gen_id = g.add(
            "KeystoneReferenceGeneration",
            {
                "clip": [clip_id, 0],
                "vae": [v_vae_id, 0],
                "audio_vae": [a_vae_id, 0],
                "prompt": prompt,
                "width": width_ref,
                "height": height_ref,
                "length": length_val,
                "ref_image_size": cf.ref_image_size,
                "ref_video_use_own_audio": False,
                "ref_video_fps": 0.0,
                "ref_video_size": cf.ref_video_size,
                "ref_qwen_size": cf.ref_qwen_size,
                "ref_qwen_fps": float(cf.ref_qwen_fps),
                "ref_qwen_max_frames": int(cf.ref_qwen_max_frames),
                "ref_resize_filter": cf.ref_resize_filter,
                "length_snap": snap_mode,
                "encode_cache": bool(cf.encode_cache),
            },
            title="Keystone Reference Generation (T2VA)",
        )

    pos_ref: list[Any] = [ref_gen_id, 0]
    if pos2_ref is None:
        pos2_ref = pos_ref
    latent_ref: list[Any] = [ref_gen_id, 1]

    # 10. Guider + SamplerCustomAdvanced
    cfg_val = max(1.0, float(req.cfg))
    guider_type = "BasicGuider" if cfg_val <= 1.0 else "CFGGuider"

    def add_guider(cond: list[Any], suffix: str = "") -> str:
        if guider_type == "BasicGuider":
            return g.add(
                "BasicGuider",
                {"model": model_ref, "conditioning": cond},
                title=f"BasicGuider (CFG 1.0 Turbo){suffix}",
            )
        neg_id = g.add("ConditioningZeroOut", {"conditioning": cond}, title=f"Negative (ZeroOut){suffix}")
        return g.add(
            "CFGGuider",
            {"model": model_ref, "positive": cond, "negative": [neg_id, 0], "cfg": cfg_val},
            title=f"CFG Guider{suffix}",
        )

    guider_id = add_guider(pos_ref)
    noise_id = g.add("RandomNoise", {"noise_seed": int(seed)}, title="RandomNoise")

    raw_sampler = str(req.sampler_name or "").strip().lower()
    sampler_name = normalize_sampler_name(req.sampler_name, "minimax_h3")
    scheduler = normalize_scheduler_name(req.scheduler, "minimax_h3")
    if raw_sampler in ("res4com_turbo", "keystone_turbo"):
        notes.append(f"Legacy sampler '{raw_sampler}' is removed; using '{sampler_name}' + '{scheduler}'.")
    if _auto_sla(req, config):
        sampler_name, scheduler = "euler", "simple"

    if sampler_name == "er_sde":
        samp_id = g.add(
            "SamplerER_SDE",
            {"solver_type": "ODE", "max_stage": 3, "eta": 0.0, "s_noise": 1.0},
            title="Sampler ER-SDE (ODE)",
        )
    else:
        samp_id = g.add(
            "KSamplerSelect",
            {"sampler_name": sampler_name},
            title=f"KSamplerSelect ({sampler_name})",
        )
    sched_id = g.add(
        "BasicScheduler",
        {
            "model": model_ref,
            "scheduler": scheduler,
            "steps": steps,
            "denoise": 1.0,
        },
        title=f"BasicScheduler ({scheduler})",
    )
    sampler_ref = [samp_id, 0]
    sigmas_ref = [sched_id, 0]

    sampler_adv_id = g.add(
        "SamplerCustomAdvanced",
        {
            "noise": [noise_id, 0],
            "guider": [guider_id, 0],
            "sampler": sampler_ref,
            "sigmas": sigmas_ref,
            "latent_image": latent_ref,
        },
        title="SamplerCustomAdvanced",
    )
    sampler_node_ids = [sampler_adv_id]
    video_out: list[Any] = [sampler_adv_id, 0]
    audio_out: list[Any] = [sampler_adv_id, 0]

    # 10b. Two-pass Upscale: video-only latent upscale, then a short refine at the pass-2 size.
    if up:
        up_inputs: dict[str, Any] = {
            "samples": [sampler_adv_id, 0],
            "width": [frameset_id, 5],
            "height": [frameset_id, 6],
            "method": "model" if up["method"] == "model" else "bilinear",
            "audio_refine": up["audio_refine"],
        }
        if up["method"] == "model":
            up_model_id = g.add(
                "LatentUpscaleModelLoader", {"model_name": up["model"]}, title="Load H3 Latent Upscale Model"
            )
            up_inputs["upscale_model"] = [up_model_id, 0]
        up_id = g.add(
            "KeystoneH3LatentUpscale", up_inputs,
            title=f"Keystone H3 Latent Upscale ({up['method']} · {up['target_mp']:.1f}MP)",
        )
        guider2_id = add_guider(pos2_ref, " · Upscale") if pos2_ref is not pos_ref else guider_id
        sched2_id = g.add(
            "BasicScheduler",
            {"model": model_ref, "scheduler": scheduler, "steps": up["steps"], "denoise": up["strength"]},
            title=f"BasicScheduler ({scheduler} · Upscale {up['strength']:.2f})",
        )
        refine_id = g.add(
            "SamplerCustomAdvanced",
            {
                "noise": [noise_id, 0],
                "guider": [guider2_id, 0],
                "sampler": sampler_ref,
                "sigmas": [sched2_id, 0],
                "latent_image": [up_id, 0],
            },
            title="SamplerCustomAdvanced (Upscale Refine)",
        )
        sampler_node_ids.append(refine_id)
        video_out = [refine_id, 0]
        if up["audio_refine"] > 0.0:
            audio_out = video_out  # locked audio decodes from pass 1: bit-identical, mask or not

    # 11. AV Decode + KeystoneSaveVideo
    v_dec_id = g.add(
        "VAEDecode",
        {"samples": video_out, "vae": [v_vae_id, 0]},
        title="VAE Decode Video",
    )
    a_dec_id = g.add(
        "VAEDecodeAudio",
        {"samples": audio_out, "vae": [a_vae_id, 0]},
        title="VAE Decode Audio",
    )
    save_id = g.add(
        "KeystoneSaveVideo",
        {
            "images": [v_dec_id, 0],
            "soundtrack": [a_dec_id, 0],
            "audio": True,
            "filename_prefix": req.filename_prefix,
            "format": "mp4",
            "codec": "h264",
            "encoder": cf.save_encoder,
            "crf": float(cf.save_crf),
        },
        title="Keystone Save Video (NVENC H.264)",
    )

    meta = {
        "modality": "video",
        "adapter": "minimax_h3",
        "mode": req.mode,
        "prompt": prompt,
        "seed": seed,
        "steps": steps,
        "cfg": cfg_val,
        "guider": guider_type,
        "sampler_name": sampler_name,
        "scheduler": scheduler,
        "live_preview_every_n_steps": lp_every,
        "unet": unet_name,
        "weight_dtype": unet_weight_dtype,
        "compute_dtype": compute_dtype,
        "enable_fp16_accumulation": enable_fp16_accum,
        "clip": clip_name,
        "video_vae": video_vae_name,
        "audio_vae": audio_vae_name,
        "requested_duration_s": round(float(req.duration), 2),
        "actual_duration_s": actual_duration_s,
        "snapped_frames": snapped_frames,
        "h3_snap_mode": snap_mode,
        "loras": active_loras,
        "lora_quantized_layers": lora_quantized_layers,
        "attention_preset": attn_key,
        "attention_label": attn_preset["label"],
        "attention_effective": {
            k: v
            for k, v in attn_preset.items()
            if k not in ("label", "short_label", "vram_note")
        },
        "cache_preset": cache_applied,
        "aspect_ratio": aspect_ratio,
        "megapixels": megapixels,
        "upscale": up,
        "live_preview_node_id": live_preview_node_id,
        "save_node_id": save_id,
        "sampler_node_ids": sampler_node_ids,
        "ref_gen_node_id": ref_gen_id,
        "refmods": refmod_names,
        "subjects": [dict(x) for x in (req.subjects or [])],
        "notes": notes,
    }
    return g.nodes, meta


def validate_workflow_against_object_info(
    graph: dict[str, dict[str, Any]],
    object_info: dict[str, Any],
) -> list[str]:
    """Validate every node class_type and non-dynamic input key against ComfyUI /object_info."""
    errors: list[str] = []
    for nid, spec in graph.items():
        ctype = spec.get("class_type", "")
        info = object_info.get(ctype)
        if not info:
            errors.append(f"Node {nid}: missing class_type '{ctype}' in ComfyUI /object_info.")
            continue
        inp_def = info.get("input") or {}
        known_req = set((inp_def.get("required") or {}).keys())
        known_opt = set((inp_def.get("optional") or {}).keys())
        known_all = known_req | known_opt

        dyn_roots: set[str] = set()
        for bucket in (inp_def.get("required") or {}, inp_def.get("optional") or {}):
            for k, v in bucket.items():
                if isinstance(v, (list, tuple)) and v and v[0] in ("COMFY_DYNAMICCOMBO_V3", "COMFY_AUTOGROW_V3"):
                    dyn_roots.add(k)

        accept_all = bool(info.get("accept_all_inputs"))
        provided = set((spec.get("inputs") or {}).keys())
        for req_k in known_req:
            if req_k not in provided:
                errors.append(f"Node {nid} ({ctype}): missing required input '{req_k}'.")
        for k in provided:
            if k in known_all or accept_all:
                continue
            if ctype == "KeystoneLoras" and k.startswith("lora_") and k[5:].isdigit():
                continue
            if "." in k and k.split(".", 1)[0] in dyn_roots:
                continue
            errors.append(f"Node {nid} ({ctype}): unknown input '{k}'.")
    return errors
