"""Deterministic ComfyUI API MiniMax H3 workflow builder emitting Keystone-branded nodes + ComfyUI core."""
from __future__ import annotations

import math
import secrets
from typing import Any

from .config import (
    ATTENTION_PRESETS,
    CACHE_PRESETS,
    H3_ASPECT_RATIOS,
    H3GenerationRequest,
    PipelineConfig,
    nearest_h3_aspect_ratio,
    parse_aspect_ratio_wh,
    snap_h3_duration,
)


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

    Unknown/probe failure returns True: the CurveAttn node re-probes at apply
    time and falls back to dense per call, so the builder only steps down to
    dense_kitchen on a definitive False.
    """
    try:
        import comfy_kitchen as ck
    except Exception:
        return True
    try:
        return bool(ck.sol_attn_is_available())
    except Exception:
        return True


def _resolve_attention_preset(
    req: H3GenerationRequest,
    config: PipelineConfig,
    megapixels: float,
) -> tuple[str, dict[str, Any], list[str]]:
    notes: list[str] = []
    key = req.attention_preset or config.attention.preset
    if key not in ATTENTION_PRESETS:
        notes.append(f"Unknown attention preset '{key}', falling back to curveattn_vsa_chunked.")
        key = "curveattn_vsa_chunked"

    preset = dict(ATTENTION_PRESETS[key])
    if key == config.attention.preset:
        ac = config.attention
        if preset["backend"] == "curveattn":
            preset["keep_percent"] = float(ac.keep_percent)
            preset["keep_percent_end"] = float(ac.keep_percent_end)
            preset["tau"] = float(ac.tau)
            preset["tau_end"] = float(ac.tau_end)
            preset["qkv_mode"] = str(ac.qkv_mode)
            preset["dense_steps"] = str(ac.dense_steps)
            preset["dense_last_steps"] = int(ac.dense_last_steps)
            preset["min_tokens"] = int(ac.min_tokens)
            preset["protect_audio"] = bool(ac.protect_audio)
            preset["protect_prefix"] = bool(ac.protect_prefix)
            preset["dense_backend"] = str(ac.dense_backend)
            preset["reblock_summary"] = str(ac.reblock_summary)
            preset["reblock_updates"] = int(ac.reblock_updates)
            preset["reblock_refresh"] = int(ac.reblock_refresh)
        elif preset["backend"] == "smallbig":
            preset["profile"] = str(ac.smallbig_profile)
            preset["sparsity_ratio"] = float(ac.smallbig_sparsity_ratio)
            preset["protect"] = str(ac.smallbig_protect)
            preset["stream_qkv"] = bool(ac.smallbig_stream_qkv)
            preset["dense_steps"] = str(ac.dense_steps)
            preset["dense_last_steps"] = int(ac.dense_last_steps)

    ov = req.attention_overrides or {}
    if preset["backend"] == "curveattn":
        curve_keys = {
            "keep_percent", "keep_percent_end", "tau", "tau_end", "qkv_mode",
            "dense_steps", "dense_last_steps", "min_tokens", "protect_audio",
            "protect_prefix", "dense_backend", "reblock_summary", "reblock_updates",
            "reblock_refresh", "start_percent", "end_percent", "extra_tokens", "tail",
        }
        for k, v in ov.items():
            if v is not None and k in curve_keys:
                preset[k] = v
    elif preset["backend"] == "smallbig":
        smallbig_map = {
            "smallbig_profile": "profile",
            "smallbig_sparsity_ratio": "sparsity_ratio",
            "smallbig_protect": "protect",
            "smallbig_stream_qkv": "stream_qkv",
        }
        sb_keys = {"profile", "sparsity_ratio", "protect", "stream_qkv", "min_seq_len", "dense_steps", "dense_last_steps"}
        for k, v in ov.items():
            if v is None:
                continue
            mapped = smallbig_map.get(k, k)
            if mapped in sb_keys:
                preset[mapped] = v

    guard_on = req.auto_vram_guard and config.attention.auto_vram_guard
    if guard_on and key == "curveattn_reblock_pooled":
        hw = config.hardware
        max_mp = float(hw.vram_guard_max_mp)
        max_dur = float(hw.vram_guard_max_duration)
        if req.duration > max_dur or megapixels > max_mp or (float(hw.vram_gib) <= 24.5 and len(req.ref_videos) >= 2):
            hw_label = hw.gpu_name or f"{float(hw.vram_gib):.0f} GiB GPU"
            notes.append(
                f"VRAM guard ({hw_label}) stepped down Keystone Reblock -> Keystone VSA (chunked QKV) "
                f"for duration={req.duration}s, mp={megapixels:.2f}, ref_videos={len(req.ref_videos)}."
            )
            key = "curveattn_vsa_chunked"
            preset = dict(ATTENTION_PRESETS[key])
    if preset["backend"] == "curveattn" and not _sol_sparse_available():
        notes.append(
            "Comfy Kitchen sol_attn is not available on this GPU "
            "(needs sm_80+ CUDA or WMMA HIP); stepped down "
            f"{key} -> dense_kitchen (dense reference attention)."
        )
        key = "dense_kitchen"
        preset = dict(ATTENTION_PRESETS[key])

    if preset["backend"] == "curveattn":
        preset["keep_percent"] = _clamp(preset.get("keep_percent", 10.0), 0.5, 95.0)
        kpe = float(preset.get("keep_percent_end", -1.0))
        preset["keep_percent_end"] = -1.0 if kpe < 0.5 else _clamp(kpe, 0.5, 95.0)
        preset["tau"] = _clamp(preset.get("tau", 1.3), 0.0, 4.0)
        te = float(preset.get("tau_end", -1.0))
        preset["tau_end"] = -1.0 if te < 0.0 else _clamp(te, 0.0, 4.0)
        preset["min_tokens"] = max(0, min(1 << 20, int(preset.get("min_tokens", 12288))))
        preset["dense_last_steps"] = max(0, min(16, int(preset.get("dense_last_steps", 0))))
        if preset.get("qkv_mode") not in ("native", "owned_bf16", "chunked"):
            preset["qkv_mode"] = "chunked"
        if preset.get("dense_backend") not in ("comfy_kitchen_int8", "pytorch"):
            preset["dense_backend"] = "comfy_kitchen_int8"
        if preset.get("selection") == "reblock":
            preset["qkv_mode"] = "native"
            if preset.get("reblock_summary") not in ("pooled", "reweighted", "off"):
                preset["reblock_summary"] = "pooled"
            preset["reblock_updates"] = max(0, min(4, int(preset.get("reblock_updates", 1))))
            preset["reblock_refresh"] = max(1, min(8, int(preset.get("reblock_refresh", 2))))
    elif preset["backend"] == "smallbig":
        if preset.get("profile") not in ("Turbo", "Protected"):
            preset["profile"] = "Turbo"
        preset["sparsity_ratio"] = _clamp(preset.get("sparsity_ratio", 0.85), 0.0, 0.95)
        if preset["profile"] == "Turbo":
            preset["protect"] = "Off"
        elif preset.get("protect") not in ("Off", "Lang + audio", "Full"):
            preset["protect"] = "Lang + audio"
        preset["min_seq_len"] = max(0, min(1 << 20, int(preset.get("min_seq_len", 12228))))
        preset["dense_last_steps"] = max(0, min(8, int(preset.get("dense_last_steps", 0))))
        sb_db = str(preset.get("dense_backend", "comfy_kitchen"))
        if sb_db == "comfy_kitchen_int8":
            sb_db = "comfy_kitchen"
        if sb_db not in ("comfy_kitchen", "pytorch", "auto"):
            sb_db = "comfy_kitchen"
        preset["dense_backend"] = sb_db

    return key, preset, notes


def _wire_attention_patch(
    g: _GraphBuilder,
    model_ref: list[Any],
    preset: dict[str, Any],
    *,
    disable_fp16_accum: bool = True,
) -> list[Any]:
    backend = preset["backend"]
    if backend == "curveattn":
        sel = preset["selection"]
        inputs: dict[str, Any] = {
            "model": model_ref,
            "selection": sel,
            "min_tokens": int(preset.get("min_tokens", 12288)),
            "dense_steps": str(preset.get("dense_steps", "1")),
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
        if sel == "reblock":
            inputs["selection.keep_percent"] = float(preset.get("keep_percent", 20.0))
            inputs["selection.keep_percent_end"] = float(preset.get("keep_percent_end", -1.0))
            inputs["selection.reblock_summary"] = str(preset.get("reblock_summary", "pooled"))
            inputs["selection.reblock_updates"] = int(preset.get("reblock_updates", 1))
            inputs["selection.reblock_refresh"] = int(preset.get("reblock_refresh", 2))
            inputs["qkv_mode"] = "native"
        elif sel in ("vsa", "sla"):
            inputs["selection.keep_percent"] = float(preset.get("keep_percent", 10.0 if sel == "vsa" else 20.0))
            inputs["selection.keep_percent_end"] = float(preset.get("keep_percent_end", -1.0))
        elif sel == "sol-attn":
            inputs["selection.tau"] = float(preset.get("tau", 1.3))
            inputs["selection.tau_end"] = float(preset.get("tau_end", -1.0))
        nid = g.add("KeystoneCurveAttnSparse", inputs, title=f"Keystone Sparse Attention ({sel})")
        return [nid, 0]

    if backend == "smallbig":
        nid = g.add(
            "KeystoneSmallBigAttention",
            {
                "model": model_ref,
                "profile": str(preset.get("profile", "Turbo")),
                "sparsity_ratio": float(preset.get("sparsity_ratio", 0.85)),
                "protect": str(preset.get("protect", "Off")),
                "stream_qkv": bool(preset.get("stream_qkv", True)),
                "min_seq_len": int(preset.get("min_seq_len", 12228)),
                "dense_steps": str(preset.get("dense_steps", "")),
                "dense_last_steps": int(preset.get("dense_last_steps", 0)),
                "dense_backend": str(preset.get("dense_backend", "comfy_kitchen")),
                "disable_fp16_accum": bool(disable_fp16_accum),
                "enabled": True,
            },
            title=f"Keystone SmallBig Attention ({preset.get('profile', 'Turbo')})",
        )
        return [nid, 0]

    nid = g.add(
        "ModelAttentionBackend",
        {"model": model_ref, "attention": str(preset.get("attention", "comfy kitchen attention"))},
        title="ModelAttentionBackend (Dense Kitchen)",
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
    attn_key, attn_preset, notes = _resolve_attention_preset(req, config, megapixels)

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
    if config.live_preview.enabled:
        lp = config.live_preview
        live_preview_node_id = g.add(
            "KeystoneLivePreview",
            {
                "model": model_ref,
                "preview_frames": int(lp.preview_frames),
                "preview_fps": int(lp.preview_fps),
                "max_resolution": int(lp.max_resolution),
                "every_n_steps": int(lp.every_n_steps),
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
    shift_id = g.add(
        "MiniMaxH3SigmaShift",
        {
            "model": model_ref,
            "shift_video": float(req.shift_video),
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
            "upscale": 1.0,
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
            "upscale": 1.0,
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

    has_refs = bool(img_node_refs or vid_node_refs or aud_node_refs)
    mode_upper = req.mode.upper()

    # 8. Conditioning & AV Latent
    if mode_upper == "I2VA" and img_node_refs and not vid_node_refs and not aud_node_refs:
        i2v_inputs: dict[str, Any] = {
            "clip": [clip_id, 0],
            "vae": [v_vae_id, 0],
            "prompt": req.prompt,
            "width": width_ref,
            "height": height_ref,
            "length": length_val,
            "first_frame": img_node_refs[0],
        }
        if len(img_node_refs) >= 2:
            i2v_inputs["last_frame"] = img_node_refs[1]
        ref_gen_id = g.add(
            "MiniMaxH3ImageToVideo",
            i2v_inputs,
            title="MiniMax H3 I2VA (First/Last Frame)",
        )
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

        enc_id = g.add("KeystoneReferenceEncodes", enc_inputs, title="Keystone Reference Encodes (Cache)")
        ref_gen_id = g.add(
            "KeystoneReferenceGeneration",
            {
                "clip": [clip_id, 0],
                "prompt": req.prompt,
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
                "prompt": req.prompt,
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
    latent_ref: list[Any] = [ref_gen_id, 1]

    # 9. Optional V2V Motion/Camera Guide via KeystoneH3AddGuide
    if mode_upper == "V2V_GUIDE" and vid_node_refs:
        guide_mode = str(req.guide_mode or cf.guide_mode or "keyframes")
        if guide_mode not in ("keyframes", "clip"):
            guide_mode = "keyframes"
        guide_stride = max(1, min(600, int(req.guide_stride if req.guide_stride is not None else cf.guide_stride)))
        guide_id = g.add(
            "KeystoneH3AddGuide",
            {
                "positive": pos_ref,
                "latent": latent_ref,
                "vae": [v_vae_id, 0],
                "video": vid_node_refs[0],
                "mode": guide_mode,
                "stride": guide_stride,
                "start_frame": 0,
                "end_frame": -1,
                "clip_max_frames": 0,
                "video_fps": 0.0,
                "guide_audio": bool(req.guide_audio),
                "audio_vae": [a_vae_id, 0],
            },
            title="Keystone Add Guide (Keyframes)",
        )
        pos_ref = [guide_id, 0]
        latent_ref = [guide_id, 1]

    # 10. Guider + SamplerCustomAdvanced
    neg_id = g.add("ConditioningZeroOut", {"conditioning": pos_ref}, title="Negative (ZeroOut)")
    guider_id = g.add(
        "CFGGuider",
        {"model": model_ref, "positive": pos_ref, "negative": [neg_id, 0], "cfg": float(req.cfg)},
        title="CFG Guider",
    )
    noise_id = g.add("RandomNoise", {"noise_seed": int(seed)}, title="RandomNoise")

    if req.sampler_name in ("res4com_turbo", "keystone_turbo"):
        preset_id = g.add(
            "KeystoneTurboPreset",
            {
                "model": model_ref,
                "steps": steps,
                "power": 1.25,
                "midpoint_shift": 0.9,
                "denoise": 1.0,
            },
            title="Keystone H3 Turbo Preset",
        )
        sampler_ref = [preset_id, 0]
        sigmas_ref = [preset_id, 1]
    else:
        if req.sampler_name == "er_sde":
            samp_id = g.add(
                "SamplerER_SDE",
                {"solver_type": "ODE", "max_stage": 3, "eta": 0.0, "s_noise": 1.0},
                title="Sampler ER-SDE (ODE)",
            )
        else:
            samp_id = g.add(
                "KSamplerSelect",
                {"sampler_name": req.sampler_name or "euler"},
                title=f"KSamplerSelect ({req.sampler_name})",
            )
        sched_id = g.add(
            "BasicScheduler",
            {
                "model": model_ref,
                "scheduler": req.scheduler or "power_shift",
                "steps": steps,
                "denoise": 1.0,
            },
            title="BasicScheduler",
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

    # 11. AV Decode + KeystoneSaveVideo
    v_dec_id = g.add(
        "VAEDecode",
        {"samples": [sampler_adv_id, 0], "vae": [v_vae_id, 0]},
        title="VAE Decode Video",
    )
    a_dec_id = g.add(
        "VAEDecodeAudio",
        {"samples": [sampler_adv_id, 0], "vae": [a_vae_id, 0]},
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
        "seed": seed,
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
        "live_preview_node_id": live_preview_node_id,
        "save_node_id": save_id,
        "ref_gen_node_id": ref_gen_id,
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
