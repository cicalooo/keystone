"""Typed config patch schema & validation helpers shared across config and server."""
from __future__ import annotations

import re
from typing import Any

from .config import (
    HARDWARE_PROFILES,
    KREA2_LOCKED_SAMPLER,
    KREA2_LOCKED_SCHEDULER,
    KREA2_LOCKED_STEPS,
    PipelineConfig,
    is_valid_aspect_ratio,
    normalize_attention_preset,
    normalize_compile_dit,
    normalize_sampler_name,
    normalize_scheduler_name,
)

_ALLOWED_CUSTOM_THEME_KEYS = frozenset(
    {
        "scheme",
        "bg",
        "bg_elev",
        "bg_card",
        "border",
        "text",
        "text_dim",
        "accent",
        "text_on_accent",
        "green",
        "amber",
        "red",
        "radius",
        "border_w",
        "font",
        "blur",
    }
)
_HEX_COLOR_RE = re.compile(r"#[0-9a-fA-F]{3,8}")


def clamp_int(value: Any, lo: int, hi: int, default: int | None = None) -> int | None:
    try:
        return max(lo, min(hi, int(value)))
    except (TypeError, ValueError):
        return default


def clamp_float(
    value: Any,
    lo: float,
    hi: float,
    *,
    decimals: int | None = None,
    default: float | None = None,
) -> float | None:
    try:
        num = max(lo, min(hi, float(value)))
        return round(num, decimals) if decimals is not None else num
    except (TypeError, ValueError):
        return default


def coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value or "").strip().lower() in ("1", "true", "on", "yes")


def sanitize_lora_rows(raw: list[Any]) -> list[dict[str, Any]]:
    clean_loras: list[dict[str, Any]] = []
    for row in raw:
        if not isinstance(row, dict):
            continue
        name = str(row.get("lora") or row.get("name") or "").strip()
        if not name:
            continue
        try:
            strength = round(float(row.get("strength", 1.0)), 3)
        except (TypeError, ValueError):
            strength = 1.0
        is_on = bool(row["on"]) if "on" in row else bool(row.get("enabled", True))
        clean_loras.append({"on": is_on, "lora": name, "strength": strength})
    return clean_loras


def _sanitize_custom_theme(raw: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for ck, cv in raw.items():
        if ck not in _ALLOWED_CUSTOM_THEME_KEYS:
            continue
        if ck == "scheme":
            clean[ck] = "light" if str(cv).lower() == "light" else "dark"
        elif ck == "radius":
            v = clamp_int(cv, 0, 20)
            if v is not None:
                clean[ck] = v
        elif ck == "border_w":
            v = clamp_int(cv, 1, 3)
            if v is not None:
                clean[ck] = v
        elif ck == "blur":
            clean[ck] = bool(cv)
        elif ck == "font":
            f_val = str(cv or "sans").lower()
            if f_val in ("sans", "mono", "serif"):
                clean[ck] = f_val
        else:
            s_val = str(cv or "").strip()
            if _HEX_COLOR_RE.fullmatch(s_val):
                clean[ck] = s_val
    return clean


# Launch-critical settings: executables, engine URLs, install roots, model/engine files and
# folders. The settings UI never sends them (models go through /api/llm/apply, folders through
# /api/model-stores); accepting them here would let any caller of this endpoint choose the
# binary Keystone runs next (e.g. llm.ninfer_serve_bin = /bin/sh + a downloaded script).
_PROTECTED_KEY_SUFFIXES = ("_bin", "_url", "_root", "_file", "_path", "_dir", "_dirs")


def _is_protected_key(key: str) -> bool:
    return str(key).endswith(_PROTECTED_KEY_SUFFIXES)


def apply_config_patch(
    cfg: PipelineConfig,
    body: dict[str, Any],
    *,
    valid_edit_profiles: set[str] | tuple[str, ...] = (),
) -> list[str]:
    """Validate and apply a partial settings payload onto PipelineConfig in-place.

    Returns list of touched section names.
    """
    touched: list[str] = []
    if "active_modality" in body and str(body["active_modality"]).lower() in ("video", "image"):
        cfg.active_modality = str(body["active_modality"]).lower()
    if "active_video_stack_id" in body and body["active_video_stack_id"]:
        cfg.active_video_stack_id = str(body["active_video_stack_id"])
    if "active_image_stack_id" in body and body["active_image_stack_id"]:
        cfg.active_image_stack_id = str(body["active_image_stack_id"])

    sections = (
        ("hardware", cfg.hardware),
        ("attention", cfg.attention),
        ("cf3090", cfg.cf3090),
        ("generation", cfg.generation),
        ("krea2", cfg.krea2),
        ("h3_image", cfg.h3_image),
        ("live_preview", cfg.live_preview),
        ("ui", cfg.ui),
        ("llm", cfg.llm),
        ("comfy", cfg.comfy),
        ("model_stores", cfg.model_stores),
    )

    for sec_name, target in sections:
        sub = body.get(sec_name)
        if not isinstance(sub, dict):
            continue
        touched.append(sec_name)
        for k, v in sub.items():
            if not hasattr(target, k) or _is_protected_key(k):
                continue
            if sec_name == "hardware":
                if k == "profile":
                    p_str = str(v or "rtx_3090_24gb")
                    setattr(target, k, p_str if p_str in HARDWARE_PROFILES else "custom")
                elif k == "vram_gib":
                    val = clamp_float(v, 4.0, 256.0, decimals=1)
                    if val is not None:
                        setattr(target, k, val)
                elif k == "vram_guard_max_mp":
                    val = clamp_float(v, 0.1, 2.0, decimals=2)
                    if val is not None:
                        setattr(target, k, val)
                elif k == "vram_guard_max_duration":
                    val = clamp_float(v, 1.0, 150.0, decimals=1)
                    if val is not None:
                        setattr(target, k, val)
                elif k == "allow_vae_preview":
                    setattr(target, k, bool(v))
                else:
                    setattr(target, k, str(v or ""))
                continue

            if sec_name == "attention" and k == "preset":
                setattr(target, k, normalize_attention_preset(v))
                continue

            if sec_name == "live_preview":
                if k == "vae_preview":
                    setattr(target, k, str(v) if cfg.hardware.allow_vae_preview else "off")
                    continue
                if k == "pip_auto_open":
                    setattr(target, k, bool(v))
                    continue
                if k == "every_n_steps":
                    val = clamp_int(v, 0, 100)
                    if val is not None:
                        setattr(target, k, val)
                    continue

            if sec_name == "ui":
                if k == "chat_display":
                    if str(v) in ("auto", "open", "collapsed"):
                        setattr(target, k, str(v))
                elif k in ("pip_auto_open", "sidebar_collapsed", "video_muted"):
                    setattr(target, k, bool(v))
                elif k == "theme":
                    t = str(v or "").strip()
                    if t:
                        setattr(target, k, t)
                elif k == "custom_theme" and isinstance(v, dict):
                    setattr(target, k, _sanitize_custom_theme(v))
                continue

            if sec_name in ("generation", "krea2", "h3_image") and k == "loras" and isinstance(v, list):
                setattr(target, k, sanitize_lora_rows(v))
                continue

            if sec_name == "generation":
                if k == "seed":
                    try:
                        s_val = int(v)
                        setattr(target, k, -1 if s_val < 0 else min((1 << 50) - 1, s_val))
                    except (TypeError, ValueError):
                        pass
                    continue
                if k == "steps":
                    val = clamp_int(v, 1, 50)
                    if val is not None:
                        setattr(target, k, val)
                    continue
                if k == "aspect_ratio":
                    ar_str = str(v or "").strip()
                    if is_valid_aspect_ratio(ar_str):
                        setattr(target, k, ar_str)
                    continue

            if sec_name in ("krea2", "h3_image") and k == "aspect_ratio":
                ar_str = str(v or "").strip()
                if is_valid_aspect_ratio(ar_str):
                    setattr(target, k, ar_str)
                continue

            if sec_name in ("krea2", "h3_image") and k == "compile_dit":
                setattr(target, k, normalize_compile_dit(v))
                continue

            if sec_name == "cf3090" and k == "megapixels":
                val = clamp_float(v, 0.1, 2.0, decimals=2)
                if val is not None:
                    setattr(target, k, val)
                continue

            if sec_name == "krea2":
                if k == "native_preview_enabled":
                    setattr(target, k, bool(v))
                    continue
                if k == "native_preview_method":
                    m = str(v or "auto").lower()
                    if m in ("auto", "latent2rgb", "taesd", "none"):
                        setattr(target, k, m)
                    continue
                if k == "native_preview_size":
                    val = clamp_int(v, 128, 1024)
                    if val is not None:
                        setattr(target, k, val)
                    continue
                if k == "prompt_preset":
                    p = str(v or "").strip()
                    if p:
                        setattr(target, k, p)
                    continue
                if k == "edit_profile":
                    ep = str(v or "identity_v2_restage").strip()
                    if not valid_edit_profiles or ep in valid_edit_profiles:
                        setattr(target, k, ep)
                    continue
                if k == "profile_boosts" and isinstance(v, dict):
                    cur_pb = dict(getattr(target, "profile_boosts", {}) or {})
                    for pk, pv in v.items():
                        if not valid_edit_profiles or pk in valid_edit_profiles:
                            val = clamp_float(pv, 0.0, 10.0, decimals=2)
                            if val is not None:
                                cur_pb[pk] = val
                    setattr(target, k, cur_pb)
                    continue
                if k == "ref_boost":
                    if v is None or v == "":
                        setattr(target, k, None)
                    else:
                        val = clamp_float(v, 0.0, 10.0, decimals=2)
                        if val is not None:
                            setattr(target, k, val)
                    continue
                if k == "ref_boost_first":
                    val = clamp_float(v, 0.0, 10.0, decimals=2)
                    if val is not None:
                        setattr(target, k, val)
                    continue
                if k in ("fit_mode", "ref_position", "ref_position_first"):
                    setattr(target, k, str(v or ""))
                    continue
                if k == "grounding_px":
                    val = clamp_int(v, 0, 2048)
                    if val is not None:
                        setattr(target, k, val)
                    continue
                if k == "hybrid_strength":
                    val = clamp_float(v, 0.05, 1.0, decimals=2)
                    if val is not None:
                        setattr(target, k, val)
                    continue
                if k in ("bypass_edit", "edit_sequence"):
                    setattr(target, k, bool(v))
                    continue
                if k == "color_match":
                    val = clamp_float(v, 0.0, 1.0, decimals=2)
                    if val is not None:
                        setattr(target, k, val)
                    continue

            if sec_name == "h3_image":
                if k == "mode":
                    m = str(v or "H3_IMG_T2I").upper()
                    if m in ("H3_IMG_T2I", "H3_IMG_I2I", "H3_IMG_REF"):
                        setattr(target, k, m)
                    continue
                if k == "megapixels":
                    val = clamp_float(v, 0.5, 16.0, decimals=2)
                    if val is not None:
                        setattr(target, k, val)
                    continue
                if k == "steps":
                    val = clamp_int(v, 1, 50)
                    if val is not None:
                        setattr(target, k, val)
                    continue
                if k == "denoise":
                    val = clamp_float(v, 0.05, 1.0, decimals=2)
                    if val is not None:
                        setattr(target, k, val)
                    continue
                if k == "prompt_preset":
                    p = str(v or "").strip()
                    if p:
                        setattr(target, k, p)
                    continue
                if k in ("anchor_ref_latents", "match_source_size"):
                    setattr(target, k, bool(v))
                    continue

            if sec_name == "llm":
                if k == "max_tokens":
                    val = clamp_int(v, 256, 65536)
                    if val is not None:
                        setattr(target, k, val)
                    continue
                if k == "video_fps":
                    val = clamp_float(v, 0.25, 8.0, decimals=2)
                    if val is not None:
                        setattr(target, k, val)
                    continue
                if k == "cache_reuse":
                    val = clamp_int(v, 0, 4096)
                    if val is not None:
                        setattr(target, k, val)
                    continue
                if k == "batch_size":
                    val = clamp_int(v, 256, 8192)
                    if val is not None:
                        setattr(target, k, val)
                    continue
                if k == "ubatch_size":
                    val = clamp_int(v, 128, 2048)
                    if val is not None:
                        setattr(target, k, val)
                    continue
                if k == "cache_ram_mib":
                    val = clamp_int(v, -1, 32768)
                    if val is not None:
                        setattr(target, k, val)
                    continue
                if k in ("ninfer_fast_prefill", "ninfer_prefill_cublas", "ninfer_mlp_a8_decode"):
                    setattr(target, k, coerce_bool(v))
                    continue

            if sec_name == "comfy":
                if k == "ram_profile":
                    rp = str(v or "auto").lower()
                    if rp in ("auto", "conservative", "balanced", "performance", "custom"):
                        setattr(target, k, rp)
                    continue
                if k == "cache_mode":
                    cm = str(v or "auto").lower()
                    if cm in ("auto", "ram", "lru", "none"):
                        setattr(target, k, cm)
                    continue
                if k == "prefetch_weights":
                    setattr(target, k, coerce_bool(v))
                    continue
                if k == "prefetch_max_gib":
                    val = clamp_float(v, 0.0, 64.0, decimals=1)
                    if val is not None:
                        setattr(target, k, val)
                    continue
                if k == "disable_pinned_memory":
                    pm = str(v or "auto").lower()
                    if pm in ("auto", "on", "off"):
                        setattr(target, k, pm)
                    continue
                if k in ("cache_ram_active_gb", "cache_ram_inactive_gb", "vram_headroom_gb"):
                    cap = 16.0 if k == "vram_headroom_gb" else 512.0
                    val = clamp_float(v, 0.0, cap, decimals=1)
                    if val is not None:
                        setattr(target, k, val)
                    continue
                if k == "cache_lru_size":
                    val = clamp_int(v, 1, 32)
                    if val is not None:
                        setattr(target, k, val)
                    continue

            setattr(target, k, v)

    # Sync paired UI / LivePreview / Comfy keys
    lp_sub = body.get("live_preview") if isinstance(body.get("live_preview"), dict) else {}
    ui_sub = body.get("ui") if isinstance(body.get("ui"), dict) else {}
    comfy_sub = body.get("comfy") if isinstance(body.get("comfy"), dict) else {}
    if "pip_auto_open" in lp_sub:
        cfg.ui.pip_auto_open = bool(cfg.live_preview.pip_auto_open)
    elif "pip_auto_open" in ui_sub:
        cfg.live_preview.pip_auto_open = bool(cfg.ui.pip_auto_open)
    if "tae_decoder" in lp_sub and lp_sub.get("tae_decoder"):
        cfg.comfy.default_tae_decoder = str(cfg.live_preview.tae_decoder)
    elif "default_tae_decoder" in comfy_sub and comfy_sub.get("default_tae_decoder"):
        cfg.live_preview.tae_decoder = str(cfg.comfy.default_tae_decoder)

    # Final sampler/scheduler/compile normalization & strict Krea 2 lock
    cfg.generation.sampler_name = normalize_sampler_name(cfg.generation.sampler_name, "minimax_h3")
    cfg.generation.scheduler = normalize_scheduler_name(cfg.generation.scheduler, "minimax_h3")
    cfg.h3_image.sampler_name = normalize_sampler_name(cfg.h3_image.sampler_name, "minimax_h3_image")
    cfg.h3_image.scheduler = normalize_scheduler_name(cfg.h3_image.scheduler, "minimax_h3_image")
    cfg.h3_image.compile_dit = normalize_compile_dit(getattr(cfg.h3_image, "compile_dit", "off"))
    cfg.krea2.sampler_name = KREA2_LOCKED_SAMPLER
    cfg.krea2.scheduler = KREA2_LOCKED_SCHEDULER
    cfg.krea2.steps = KREA2_LOCKED_STEPS
    cfg.krea2.compile_dit = normalize_compile_dit(getattr(cfg.krea2, "compile_dit", "off"))

    return touched
