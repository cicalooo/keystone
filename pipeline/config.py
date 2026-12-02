"""Configuration, multi-folder ComfyUI & LLM GGUF model discovery, and RTX 3090 VRAM headroom math."""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

GIB = 1024 ** 3
CARD_GIB_3090 = 24.0
KEYSTONE_ROOT_DEFAULT = Path(__file__).resolve().parent.parent
COMFY_ROOT_DEFAULT = KEYSTONE_ROOT_DEFAULT / "engine" / "comfyui"
STATE_DIR_DEFAULT = Path.home() / ".local" / "share" / "keystone"
EXTRA_MODEL_PATHS_DEFAULT = STATE_DIR_DEFAULT / "extra_model_paths.yaml"
BERTH_CONFIG_DEFAULT = STATE_DIR_DEFAULT / "berth.toml"

H3_ASPECT_RATIOS: tuple[str, ...] = (
    "9:16",
    "10:16",
    "2:3",
    "3:4",
    "4:5",
    "1:2",
    "9:21",
    "9:32",
    "1:3",
    "16:9",
    "16:10",
    "3:2",
    "4:3",
    "5:4",
    "2:1",
    "21:9",
    "32:9",
    "3:1",
    "1:1",
)


def parse_aspect_ratio_wh(ar: str | None, fallback: str = "16:9") -> tuple[str, float, float]:
    """Parse any positive 'W:H' ratio (preset or reference-synced) within [0.2, 5.0] bounds."""
    fb = fallback if fallback in H3_ASPECT_RATIOS else "16:9"
    fb_w, fb_h = (float(x) for x in fb.split(":", 1))
    raw = str(ar or "").strip()
    if ":" not in raw:
        return fb, fb_w, fb_h
    left, right = raw.split(":", 1)
    try:
        w = float(left.strip())
        h = float(right.strip())
    except (TypeError, ValueError):
        return fb, fb_w, fb_h
    if not (math.isfinite(w) and math.isfinite(h)) or w <= 0.0 or h <= 0.0:
        return fb, fb_w, fb_h
    ratio = w / h
    if ratio < 0.2 or ratio > 5.0:
        return fb, fb_w, fb_h
    if raw in H3_ASPECT_RATIOS:
        return raw, w, h
    if w.is_integer() and h.is_integer():
        return f"{int(w)}:{int(h)}", w, h
    return raw, w, h


def is_valid_aspect_ratio(ar: str | None) -> bool:
    """Return True if *ar* is a valid positive 'W:H' ratio string within [0.2, 5.0]."""
    raw = str(ar or "").strip()
    if ":" not in raw:
        return False
    left, right = raw.split(":", 1)
    try:
        w = float(left.strip())
        h = float(right.strip())
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(w) and math.isfinite(h)) or w <= 0.0 or h <= 0.0:
        return False
    return 0.2 <= (w / h) <= 5.0


def nearest_h3_aspect_ratio(w: float, h: float) -> str:
    """Return the H3_ASPECT_RATIOS preset closest in log aspect ratio to w/h."""
    target = (w / h) if (w > 0 and h > 0) else (16.0 / 9.0)
    best = "16:9"
    best_err = float("inf")
    for cand in H3_ASPECT_RATIOS:
        cw, ch = (float(x) for x in cand.split(":", 1))
        err = abs(math.log((cw / ch) / target))
        if err < best_err:
            best_err = err
            best = cand
    return best

HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "auto": {
        "label": "Auto-detect GPU",
        "gpu_name": "Auto-detected GPU",
        "vram_gib": 24.0,
        "vram_guard_max_mp": 0.5,
        "vram_guard_max_duration": 10.0,
        "allow_vae_preview": False,
    },
    "gpu_12gb": {
        "label": "12 GiB GPU",
        "gpu_name": "12 GiB GPU",
        "vram_gib": 12.0,
        "vram_guard_max_mp": 0.3,
        "vram_guard_max_duration": 6.0,
        "allow_vae_preview": False,
    },
    "gpu_16gb": {
        "label": "16 GiB GPU",
        "gpu_name": "16 GiB GPU",
        "vram_gib": 16.0,
        "vram_guard_max_mp": 0.4,
        "vram_guard_max_duration": 8.0,
        "allow_vae_preview": False,
    },
    "rtx_3090_24gb": {
        "label": "RTX 3090 (24 GiB · Default)",
        "gpu_name": "NVIDIA RTX 3090 (24 GiB)",
        "vram_gib": 24.0,
        "vram_guard_max_mp": 0.5,
        "vram_guard_max_duration": 10.0,
        "allow_vae_preview": False,
    },
    "gpu_32gb": {
        "label": "32 GiB GPU (e.g. RTX 5090)",
        "gpu_name": "32 GiB GPU",
        "vram_gib": 32.0,
        "vram_guard_max_mp": 0.9,
        "vram_guard_max_duration": 14.0,
        "allow_vae_preview": True,
    },
    "gpu_48gb": {
        "label": "48 GiB GPU",
        "gpu_name": "48 GiB GPU",
        "vram_gib": 48.0,
        "vram_guard_max_mp": 1.5,
        "vram_guard_max_duration": 20.0,
        "allow_vae_preview": True,
    },
    "gpu_80gb": {
        "label": "80+ GiB GPU",
        "gpu_name": "80 GiB GPU",
        "vram_gib": 80.0,
        "vram_guard_max_mp": 2.0,
        "vram_guard_max_duration": 30.0,
        "allow_vae_preview": True,
    },
    "custom": {
        "label": "Custom GPU",
        "gpu_name": "Custom GPU",
        "vram_gib": 24.0,
        "vram_guard_max_mp": 0.5,
        "vram_guard_max_duration": 10.0,
        "allow_vae_preview": False,
    },
}

GENERATION_PRESETS: dict[str, dict[str, Any]] = {
    "draft": {
        "label": "Draft",
        "desc": "0.3MP · 4 steps · VSA Chunked",
        "megapixels": 0.3,
        "steps": 4,
        "attention_preset": "curveattn_vsa_chunked",
    },
    "balanced": {
        "label": "Balanced",
        "desc": "0.4MP · 6 steps · VSA Chunked",
        "megapixels": 0.4,
        "steps": 6,
        "attention_preset": "curveattn_vsa_chunked",
    },
    "quality": {
        "label": "Quality",
        "desc": "0.8MP · 10 steps · Reblock Pooled",
        "megapixels": 0.8,
        "steps": 10,
        "attention_preset": "curveattn_reblock_pooled",
    },
    "high": {
        "label": "High",
        "desc": "1.2MP · 14 steps · Dense Kitchen",
        "megapixels": 1.2,
        "steps": 14,
        "attention_preset": "dense_kitchen",
    },
}

KV_BYTES_PER_ELEM: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
}

# Curated RTX 3090 24 GiB attention patch presets (selectable in WebUI)
ATTENTION_PRESETS: dict[str, dict[str, Any]] = {
    "curveattn_reblock_pooled": {
        "label": "Keystone Reblock (Pooled INT8) — Best Quality/Speed",
        "short_label": "Keystone Reblock",
        "backend": "curveattn",
        "selection": "reblock",
        "keep_percent": 20.0,
        "keep_percent_end": -1.0,
        "reblock_summary": "pooled",
        "reblock_updates": 1,
        "reblock_refresh": 2,
        "min_tokens": 12288,
        "dense_steps": "1",
        "dense_last_steps": 0,
        "protect_audio": False,
        "protect_prefix": False,
        "qkv_mode": "native",
        "dense_backend": "comfy_kitchen_int8",
        "supports_cache": True,
        "vram_note": "Best quality/speed on 5-8s <=0.4MP; auto-steps to VSA chunked on >10s or heavy refs.",
    },
    "curveattn_vsa_chunked": {
        "label": "Keystone VSA (Chunked 3090) — Fastest & Lowest VRAM",
        "short_label": "Keystone VSA",
        "backend": "curveattn",
        "selection": "vsa",
        "keep_percent": 10.0,
        "keep_percent_end": -1.0,
        "min_tokens": 12288,
        "dense_steps": "1",
        "dense_last_steps": 0,
        "protect_audio": False,
        "protect_prefix": False,
        "qkv_mode": "chunked",
        "dense_backend": "comfy_kitchen_int8",
        "supports_cache": True,
        "vram_note": "4x4x4 3D cubes + 2048-tok streamed QKV; lowest peak VRAM on 24 GiB 3090.",
    },
    "curveattn_sla_chunked": {
        "label": "Keystone SLA (Chunked) — Balanced Fixed Top-K",
        "short_label": "Keystone SLA",
        "backend": "curveattn",
        "selection": "sla",
        "keep_percent": 20.0,
        "keep_percent_end": -1.0,
        "min_tokens": 12288,
        "dense_steps": "1",
        "dense_last_steps": 0,
        "protect_audio": True,
        "protect_prefix": False,
        "qkv_mode": "chunked",
        "dense_backend": "comfy_kitchen_int8",
        "supports_cache": True,
        "vram_note": "80% sparse top-k with audio protection and chunked QKV.",
    },
    "curveattn_sol_chunked": {
        "label": "Keystone Sol-Attn (Adaptive Tau, Chunked)",
        "short_label": "Keystone Sol",
        "backend": "curveattn",
        "selection": "sol-attn",
        "tau": 1.3,
        "tau_end": -1.0,
        "min_tokens": 12288,
        "dense_steps": "1",
        "dense_last_steps": 0,
        "protect_audio": True,
        "protect_prefix": False,
        "qkv_mode": "chunked",
        "dense_backend": "comfy_kitchen_int8",
        "supports_cache": True,
        "vram_note": "Adaptive tau sparsity + audio protection + chunked QKV.",
    },
    "smallbig_turbo": {
        "label": "Keystone SmallBig Turbo (Streamed QKV)",
        "short_label": "SmallBig Turbo",
        "backend": "smallbig",
        "profile": "Turbo",
        "sparsity_ratio": 0.85,
        "protect": "Off",
        "stream_qkv": True,
        "min_seq_len": 12228,
        "dense_steps": "",
        "dense_last_steps": 0,
        "dense_backend": "comfy_kitchen",
        "supports_cache": False,
        "vram_note": "Turbo distill parity with streamed QKV.",
    },
    "dense_kitchen": {
        "label": "Dense Comfy Kitchen Attention — Reference",
        "short_label": "Dense Kitchen",
        "backend": "dense",
        "attention": "comfy kitchen attention",
        "supports_cache": True,
        "vram_note": "Zero sparsity reference path (slowest on >5s clips).",
    },
}

CACHE_PRESETS: dict[str, str] = {
    "off": "Off",
    "turbo_safe": "Keystone Cache: turbo_safe (0.05, audio guard)",
    "native": "Keystone Cache: native (0.08, temporal+audio guard)",
    "fast": "Keystone Cache: fast (0.10, temporal+audio guard)",
    "manual": "Keystone Cache: manual (custom)",
}


def resolve_binary(configured: str, fallbacks: tuple[str, ...] = ()) -> str | None:
    """Resolve an executable from configured path, PATH, or explicit fallbacks."""
    cand = (configured or "").strip()
    if cand:
        p = Path(cand)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        found = shutil.which(cand)
        if found:
            return found
    for fb in fallbacks:
        p = Path(fb)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        found = shutil.which(fb)
        if found:
            return found
    return None


@dataclass
class VramBudget:
    quant_gib: float
    gpu_weights_gib: float
    mmproj_gib: float
    vit_compute_gib: float
    kv_global_gib: float
    swa_ring_gib: float
    compute_gib: float
    cuda_context_gib: float
    reserved_overhead_gib: float
    peak_llm_gib: float
    total_with_overhead_gib: float
    card_gib: float
    headroom_gib: float
    fits: bool
    warnings: list[str] = field(default_factory=list)


def estimate_glimmer_vram_gib(
    weights_gib: float,
    mmproj_gib: float = 1.91,
    context_len: int = 32768,
    kv_type: str = "q8_0",
    cpu_embed: bool = True,
    cpu_mmproj: bool = False,
    card_gib: float = CARD_GIB_3090,
    desktop_and_park_gib: float = 3.5,
    ubatch: int = 512,
) -> VramBudget:
    """Estimate LLM peak VRAM on RTX 3090."""
    embed_table_gib = 1.33 if cpu_embed else 0.0
    gpu_weights = max(1.0, weights_gib - embed_table_gib)
    vision_gpu = 0.0 if cpu_mmproj else mmproj_gib
    vit_compute = 0.0 if cpu_mmproj else 0.40

    kv_width = KV_BYTES_PER_ELEM.get(kv_type, 2.0)
    per_tok_bytes = 13 * 2 * 128 * (2.0 * kv_width)
    kv_global = (per_tok_bytes * context_len) / GIB

    swa_ring = (39 * (2048 + ubatch) * 2 * 128 * 2 * 2.0) / GIB
    swa_eff = swa_ring * (kv_width / 2.0)

    compute = 0.80
    cuda_ctx = 0.35
    peak_llm = gpu_weights + vision_gpu + vit_compute + kv_global + swa_eff + compute + cuda_ctx
    total_with_overhead = peak_llm + desktop_and_park_gib
    headroom = card_gib - peak_llm

    warnings: list[str] = []
    if headroom < 4.0:
        warnings.append(
            f"Tight Berth headroom ({headroom:.2f} GiB free before desktop/park residual). "
            "Enable cpu_embed or cpu_mmproj, or choose a smaller quant."
        )
    if total_with_overhead > card_gib:
        warnings.append(
            f"Projected total with desktop+ComfyUI park residual ({total_with_overhead:.2f} GiB) "
            f"exceeds {card_gib:.1f} GiB."
        )

    return VramBudget(
        quant_gib=round(weights_gib, 2),
        gpu_weights_gib=round(gpu_weights, 2),
        mmproj_gib=round(vision_gpu, 2),
        vit_compute_gib=round(vit_compute, 2),
        kv_global_gib=round(kv_global, 2),
        swa_ring_gib=round(swa_eff, 2),
        compute_gib=round(compute, 2),
        cuda_context_gib=round(cuda_ctx, 2),
        reserved_overhead_gib=round(desktop_and_park_gib, 2),
        peak_llm_gib=round(peak_llm, 2),
        total_with_overhead_gib=round(total_with_overhead, 2),
        card_gib=card_gib,
        headroom_gib=round(headroom, 2),
        fits=total_with_overhead <= card_gib,
        warnings=warnings,
    )


def _default_comfy_model_dirs() -> list[str]:
    dirs: list[str] = []
    env_dir = os.environ.get("KEYSTONE_COMFY_MODELS_DIR", "").strip()
    candidates = [Path(env_dir).expanduser()] if env_dir else []
    candidates.append(COMFY_ROOT_DEFAULT / "models")
    for cand in candidates:
        if cand.is_dir():
            s = str(cand.resolve())
            if s not in dirs:
                dirs.append(s)
    if not dirs:
        dirs.append(str((COMFY_ROOT_DEFAULT / "models").resolve()))
    return dirs


def _default_llm_model_dirs() -> list[str]:
    dirs: list[str] = []
    env_dir = os.environ.get("KEYSTONE_LLM_MODELS_DIR", "").strip()
    candidates = [Path(env_dir).expanduser()] if env_dir else []
    candidates.extend([
        COMFY_ROOT_DEFAULT / "models" / "llm",
        COMFY_ROOT_DEFAULT / "models" / "llm_gguf",
        Path.home() / "models",
    ])
    for cand in candidates:
        if cand.is_dir():
            s = str(cand.resolve())
            if s not in dirs:
                dirs.append(s)
    if not dirs:
        dirs.append(str((COMFY_ROOT_DEFAULT / "models" / "llm").resolve()))
    return dirs


@dataclass
class ModelStoreConfig:
    comfy_model_dirs: list[str] = field(default_factory=_default_comfy_model_dirs)
    llm_model_dirs: list[str] = field(default_factory=_default_llm_model_dirs)


@dataclass
class BerthConfig:
    berth_bin: str = "berth"
    gateway_url: str = "http://127.0.0.1:9799"
    comfyui_proxy_url: str = "http://127.0.0.1:8189"
    api_key_file: str = str(Path.home() / ".config" / "berth" / "api.key")
    config_file: str = str(BERTH_CONFIG_DEFAULT)
    llamacpp_engine_name: str = "keystone-llamacpp"
    comfy_engine_name: str = "keystone-comfyui"
    min_free_gib_for_llm: float = 17.5
    vram_wait_timeout_s: float = 15.0

    @property
    def llm_engine_name(self) -> str:
        return self.llamacpp_engine_name


@dataclass
class LLMConfig:
    backend: str = "llamacpp"
    llama_server_bin: str = "llama-server"
    direct_url: str = "http://127.0.0.1:8081"
    model_alias: str = ""
    model_path: str = ""
    mmproj_path: str = ""
    slot_save_path: str = str(Path.home() / ".cache" / "berth" / "kv" / "keystone-llamacpp")
    context_length: int = 32768
    kv_cache_type: str = "q8_0"
    cpu_embed: bool = True
    cpu_mmproj: bool = False
    reasoning_strength: str = "high"
    image_max_side: int = 1024
    video_fps: float = 2.0
    video_max_frames: int = 96
    glimmer_stamp_every: int = 1
    temperature: float = 0.6
    top_p: float = 0.9
    max_tokens: int = 8192

    def effective_llamacpp_alias(self) -> str:
        if self.model_alias and self.model_alias.strip():
            return self.model_alias.strip()
        if self.model_path:
            return Path(self.model_path).stem.lower().replace(" ", "-")
        return "keystone-llamacpp"

    def active_model_id(self) -> str:
        return self.effective_llamacpp_alias()

    def active_model_path(self) -> str:
        return self.model_path

    def active_direct_url(self) -> str:
        return self.direct_url

    def active_context_length(self) -> int:
        return int(self.context_length)


@dataclass
class ComfyConfig:
    comfy_root: str = str(COMFY_ROOT_DEFAULT)
    extra_model_paths_file: str = str(EXTRA_MODEL_PATHS_DEFAULT)
    direct_url: str = "http://127.0.0.1:8188"
    use_berth_proxy: bool = True
    default_unet: str = ""
    unet_weight_dtype: str = "default"
    compute_dtype: str = "bf16"
    enable_fp16_accumulation: bool = True
    default_clip: str = ""
    clip_device: str = "default"
    default_video_vae: str = ""
    default_audio_vae: str = ""
    default_tae_decoder: str = "auto"
    ram_profile: str = "auto"  # auto | conservative | balanced | performance | custom
    cache_mode: str = "auto"  # auto | ram | lru | none
    cache_ram_active_gb: float = 0.0
    cache_ram_inactive_gb: float = 0.0
    cache_lru_size: int = 2
    disable_pinned_memory: str = "auto"  # auto | on | off
    vram_headroom_gb: float = 1.0


@dataclass
class Keystone3090Config:
    megapixels: float = 0.4
    multiple: str = "32"
    ref_image_size: str = "auto"
    ref_video_size: str = "0.15MP"
    ref_qwen_size: str = "0.1MP"
    ref_qwen_fps: float = 1.0
    ref_qwen_max_frames: int = 0
    ref_resize_filter: str = "bilinear"
    encode_cache: bool = True
    load_video_short_side: int = 480
    guide_mode: str = "keyframes"
    guide_stride: int = 24
    save_encoder: str = "auto"
    save_crf: float = 18.0


@dataclass
class AttentionConfig:
    preset: str = "curveattn_vsa_chunked"
    auto_vram_guard: bool = True
    keep_percent: float = 10.0
    keep_percent_end: float = -1.0
    tau: float = 1.3
    tau_end: float = -1.0
    qkv_mode: str = "chunked"
    dense_steps: str = "1"
    dense_last_steps: int = 0
    min_tokens: int = 12288
    protect_audio: bool = False
    protect_prefix: bool = False
    dense_backend: str = "comfy_kitchen_int8"
    reblock_summary: str = "pooled"
    reblock_updates: int = 1
    reblock_refresh: int = 2
    smallbig_profile: str = "Turbo"
    smallbig_sparsity_ratio: float = 0.85
    smallbig_protect: str = "Off"
    smallbig_stream_qkv: bool = True
    cache_preset: str = "off"
    cache_max_mib: int = 1024
    cache_threshold: float = 0.05
    cache_max_hits: int = 1
    cache_span: str = "middle"
    cache_start_percent: float = 0.15
    cache_end_percent: float = 0.85
    cache_min_steps: int = 4
    cache_temporal_guard: bool = False
    cache_audio_guard: bool = True
    cache_mode: str = "fingerprint"


def snap_h3_duration(
    seconds: float,
    snap_mode: str = "nearest",
    fps: int = 24,
) -> tuple[int, float]:
    """Snap seconds to MiniMax H3's exact 17k+5 frame grid @ 24 fps."""
    sec = max(0.21, min(150.0, float(seconds)))
    raw = max(5, int(round(sec * fps)))
    down = raw - ((raw - 5) % 17) if raw >= 5 else 5
    up = raw if (raw >= 5 and raw % 17 == 5) else raw + (17 - ((raw - 5) % 17))
    mode = str(snap_mode or "nearest").strip().lower()
    if mode == "down":
        snapped = down
    elif mode == "up":
        snapped = up
    else:
        snapped = down if (raw - down) <= (up - raw) else up
    snapped = max(5, min(3592, int(snapped)))
    return snapped, round(snapped / float(fps), 2)


@dataclass
class HardwareConfig:
    profile: str = "auto"
    gpu_name: str = "Auto-detected GPU"
    vram_gib: float = 24.0
    vram_guard_max_mp: float = 0.5
    vram_guard_max_duration: float = 10.0
    allow_vae_preview: bool = False


@dataclass
class GenerationConfig:
    mode: str = "T2VA"
    prompt_preset: str = "auto_official"
    duration: float = 5.0
    h3_snap_mode: str = "nearest"
    aspect_ratio: str = "16:9"
    steps: int = 6
    cfg: float = 1.0
    seed: int = 0
    sampler_name: str = "er_sde"
    scheduler: str = "power_shift"
    shift_video: float = 12.0
    shift_audio: float = 3.0
    use_video_audio: bool = True
    lora_quantized_layers: str = "auto"
    loras: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class LivePreviewConfig:
    enabled: bool = True
    pip_auto_open: bool = False
    tae_decoder: str = "auto"
    preview_frames: int = 0
    preview_fps: int = 24
    max_resolution: int = 512
    every_n_steps: int = 1
    tae_mode: str = "auto"
    encode_quality: str = "auto"
    vae_preview: str = "off"


@dataclass
class UIConfig:
    pip_auto_open: bool = False
    theme: str = "keystone"
    custom_theme: dict[str, Any] = field(default_factory=dict)
    chat_display: str = "auto"
    sidebar_collapsed: bool = False
    video_muted: bool = False
    version: int = 1


@dataclass
class Krea2Config:
    auto_download_edit_loras: str = "ask"  # ask | auto
    preferred_lora_rank: str = "full"  # full | r128 | r64
    native_preview_enabled: bool = True
    native_preview_method: str = "auto"  # auto | latent2rgb | taesd | none
    native_preview_size: int = 512
    megapixels: float = 1.0
    aspect_ratio: str = "16:9"
    steps: int = 8
    batch_size: int = 1
    sampler_name: str = "euler"
    scheduler: str = "simple"
    loras: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class H3ImageConfig:
    mode: str = "H3_IMG_T2I"  # H3_IMG_T2I | H3_IMG_I2I | H3_IMG_REF
    megapixels: float = 4.0
    aspect_ratio: str = "16:9"
    steps: int = 6
    batch_size: int = 1
    sampler_name: str = "euler"
    scheduler: str = "simple"
    denoise: float = 0.75
    anchor_ref_latents: bool = True
    match_source_size: bool = False
    loras: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PipelineConfig:
    host: str = "127.0.0.1"
    port: int = 8190
    state_dir: str = str(STATE_DIR_DEFAULT)
    config_path: str = str(KEYSTONE_ROOT_DEFAULT / "config.json")
    active_modality: str = "video"  # video | image
    active_video_stack_id: str = "minimax_h3_default"
    active_image_stack_id: str = "krea2_turbo_studio"
    model_stores: ModelStoreConfig = field(default_factory=ModelStoreConfig)
    berth: BerthConfig = field(default_factory=BerthConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    comfy: ComfyConfig = field(default_factory=ComfyConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    cf3090: Keystone3090Config = field(default_factory=Keystone3090Config)
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    krea2: Krea2Config = field(default_factory=Krea2Config)
    h3_image: H3ImageConfig = field(default_factory=H3ImageConfig)
    live_preview: LivePreviewConfig = field(default_factory=LivePreviewConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    discovered_models: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class H3ImageGenerationRequest:
    prompt: str
    mode: str = "H3_IMG_T2I"  # H3_IMG_T2I | H3_IMG_I2I | H3_IMG_REF
    aspect_ratio: str = "16:9"
    megapixels: float = 4.0
    steps: int = 6
    seed: int = 0
    denoise: float = 0.75
    anchor_ref_latents: bool = True
    match_source_size: bool = False
    sampler_name: str = "euler"
    scheduler: str = "simple"
    unet_name: str | None = None
    unet_weight_dtype: str | None = None
    compute_dtype: str | None = None
    enable_fp16_accumulation: bool | None = None
    clip_name: str | None = None
    clip_device: str | None = None
    vae_name: str | None = None
    ref_images: list[str] = field(default_factory=list)
    loras: list[dict[str, Any]] = field(default_factory=list)
    lora_quantized_layers: str | None = None
    filename_prefix: str = "image/keystone_h3img"


@dataclass
class Krea2GenerationRequest:
    prompt: str
    mode: str = "KREA2_T2I"  # KREA2_T2I | KREA2_EDIT
    aspect_ratio: str = "16:9"
    megapixels: float = 1.0
    steps: int = 8
    seed: int = 0
    batch_size: int = 1
    sampler_name: str = "euler"
    scheduler: str = "simple"
    unet_name: str | None = None
    unet_weight_dtype: str | None = None
    compute_dtype: str | None = None
    enable_fp16_accumulation: bool | None = None
    clip_name: str | None = None
    clip_device: str | None = None
    vae_name: str | None = None
    edit_profile: str = "identity_v2_restage"
    edit_loras: dict[str, str] = field(default_factory=dict)
    hybrid_strength: float = 0.6
    ref_boost: float | None = None
    ref_boost_first: float = 1.0
    grounding_px: int = 768
    fit_mode: str = "fit"
    ref_position: str = "auto (recipe)"
    ref_position_first: str = "auto (recipe)"
    bypass_edit: bool = False
    ref_images: list[str] = field(default_factory=list)
    loras: list[dict[str, Any]] = field(default_factory=list)
    lora_quantized_layers: str | None = None
    filename_prefix: str = "image/keystone"


@dataclass
class H3GenerationRequest:
    prompt: str
    mode: str = "T2VA"  # T2VA | I2VA | REF2VA | V2V_GUIDE
    duration: float = 5.0
    h3_snap_mode: str | None = None
    aspect_ratio: str = "16:9"
    unet_name: str | None = None
    unet_weight_dtype: str | None = None
    compute_dtype: str | None = None
    enable_fp16_accumulation: bool | None = None
    clip_name: str | None = None
    clip_device: str | None = None
    video_vae_name: str | None = None
    audio_vae_name: str | None = None
    steps: int = 6
    cfg: float = 1.0
    seed: int = 0
    sampler_name: str = "er_sde"  # er_sde | res4com_turbo | keystone_turbo | euler
    scheduler: str = "power_shift"
    shift_video: float = 12.0
    shift_audio: float = 3.0
    attention_preset: str | None = None
    attention_overrides: dict[str, Any] = field(default_factory=dict)
    cache_preset: str | None = None
    cache_overrides: dict[str, Any] = field(default_factory=dict)
    auto_vram_guard: bool = True
    megapixels: float | None = None
    ref_images: list[str] = field(default_factory=list)
    ref_videos: list[str] = field(default_factory=list)
    ref_audios: list[str] = field(default_factory=list)
    use_video_audio: bool = True
    guide_audio: bool = False
    guide_mode: str | None = None
    guide_stride: int | None = None
    video_trims: dict[str, list[float]] | None = None
    loras: list[dict[str, Any]] = field(default_factory=list)
    lora_quantized_layers: str | None = None
    filename_prefix: str = "video/keystone"


def _safetensors_comfy_quant_ok(path: Path) -> bool:
    """Fast integrity check on comfy_quant JSON metadata tensors inside a safetensors file."""
    if not path.is_file() or path.suffix.lower() != ".safetensors":
        return True
    try:
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
            base = 8 + hdr_len
            for k, meta in hdr.items():
                if not k.endswith("comfy_quant"):
                    continue
                off = meta.get("data_offsets")
                if not off or len(off) != 2:
                    return False
                f.seek(base + int(off[0]))
                raw = f.read(int(off[1]) - int(off[0]))
                json.loads(raw)
        return True
    except Exception:
        return False


def _normalize_dir_list(paths: list[str] | None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in paths or []:
        s = str(raw or "").strip()
        if not s:
            continue
        p = Path(s).expanduser()
        key = str(p.resolve()) if p.exists() else str(p)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def write_comfy_extra_model_paths(
    comfy_model_dirs: list[str],
    yaml_path: str | Path = EXTRA_MODEL_PATHS_DEFAULT,
) -> Path:
    """Write ComfyUI extra_model_paths.yaml covering all user-selected ComfyUI model store roots."""
    target = Path(yaml_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    doc: dict[str, dict[str, Any]] = {}

    for idx, raw_dir in enumerate(_normalize_dir_list(comfy_model_dirs)):
        root = Path(raw_dir)
        if not root.is_dir():
            continue
        # Handle both a ComfyUI root (containing models/) and a direct models/ folder
        base = (root / "models") if (root / "models").is_dir() and not (root / "diffusion_models").is_dir() else root
        section: dict[str, Any] = {
            "base_path": str(base),
            "is_default": idx == 0,
            "checkpoints": "checkpoints/",
            "configs": "configs/",
            "loras": "loras/",
            "vae": "vae/",
            "text_encoders": "text_encoders/\nclip/",
            "diffusion_models": "diffusion_models/\nunet/",
            "clip_vision": "clip_vision/",
            "style_models": "style_models/",
            "embeddings": "embeddings/",
            "diffusers": "diffusers/",
            "vae_approx": "vae_approx/",
            "controlnet": "controlnet/",
            "upscale_models": "upscale_models/",
            "latent_upscale_models": "latent_upscale_models/",
            "model_patches": "model_patches/",
            "audio_encoders": "audio_encoders/",
        }
        doc[f"keystone_store_{idx}"] = section

    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    tmp.replace(target)
    return target


def discover_local_models(
    comfy_root: Path | None = None,
    *,
    model_stores: ModelStoreConfig | None = None,
    llm_config: LLMConfig | None = None,
) -> dict[str, Any]:
    """Scan all configured ComfyUI model stores and LLM GGUF directories."""
    comfy_roots: list[Path] = []
    if model_stores is not None:
        for d in _normalize_dir_list(model_stores.comfy_model_dirs):
            p = Path(d)
            if p.is_dir():
                if (p / "models").is_dir() and not (p / "diffusion_models").is_dir():
                    p = p / "models"
                if p not in comfy_roots:
                    comfy_roots.append(p)
    if comfy_root is not None:
        local_models = Path(comfy_root) / "models"
        if local_models.is_dir() and local_models not in comfy_roots:
            comfy_roots.append(local_models)

    llm_roots: list[Path] = []
    if model_stores is not None:
        for d in _normalize_dir_list(model_stores.llm_model_dirs):
            p = Path(d)
            if p.is_dir() and p not in llm_roots:
                llm_roots.append(p)
    # Also scan llm_gguf inside ComfyUI model roots if not explicitly added
    for cr in comfy_roots:
        p = cr / "llm_gguf"
        if p.is_dir() and p not in llm_roots:
            llm_roots.append(p)

    corrupted: list[str] = []

    def _scan_comfy_dirs(
        subs: tuple[str, ...],
        exts: tuple[str, ...],
        *,
        check_quant: bool = False,
        filter_fn=None,
    ) -> list[str]:
        found: list[str] = []
        seen: set[str] = set()
        for models_dir in comfy_roots:
            for sub in subs:
                d = models_dir / sub
                if not d.is_dir():
                    continue
                for p in sorted(d.rglob("*")):
                    if not p.is_file() or p.name.endswith((".part", ".tmp")) or p.suffix.lower() not in exts:
                        continue
                    rel = str(p.relative_to(d))
                    if rel in seen:
                        continue
                    if check_quant and not _safetensors_comfy_quant_ok(p):
                        corrupted.append(f"{sub}/{rel}")
                        continue
                    if filter_fn is None or filter_fn(rel):
                        seen.add(rel)
                        found.append(rel)
        return found

    def _is_h3_image_unet(name: str) -> bool:
        low = name.lower()
        return any(k in low for k in ("h3_image", "h3-image", "h3image"))

    def _is_h3_unet(name: str) -> bool:
        low = name.lower()
        return any(k in low for k in ("h3", "minimax")) and not _is_h3_image_unet(name)

    def _is_h3_lora(name: str) -> bool:
        low = name.lower()
        return any(k in low for k in ("h3", "mmh3", "mm3", "minimax", "dmd"))

    def _is_krea2_unet(name: str) -> bool:
        low = name.lower()
        return "krea" in low and "h3" not in low and "minimax" not in low

    def _is_krea2_clip(name: str) -> bool:
        low = name.lower()
        return any(k in low for k in ("qwen3vl_4b", "qwen3_vl_4b", "qwen3-vl-4b", "krea2"))

    def _is_h3_clip(name: str) -> bool:
        low = name.lower()
        return "minimax" in low or "qwen3vl_32b" in low

    def _is_krea2_vae(name: str) -> bool:
        low = name.lower()
        return "qwen_image_vae" in low or "krea2" in low

    def _is_h3_image_vae(name: str) -> bool:
        low = name.lower()
        return (
            ("h3_image" in low or "h3-image" in low or ("minimax" in low and "image" in low))
            and "qwen_image_vae" not in low
            and "audio_vae" not in low
        )

    def _classify_krea2_edit_lora(name: str) -> str | None:
        low = Path(name).name.lower()
        if "identity_edit_v2" in low:
            return "identity_v2"
        if "general_edit_v2" in low:
            return "general_v2"
        if "identity_edit_v1_2" in low or "identity_edit_v1.2" in low:
            return "identity_v1_2"
        return None

    def _lora_rank_key(name: str) -> tuple[int, str]:
        low = Path(name).name.lower()
        if "_r128" in low:
            return (1, low)
        if "_r64" in low:
            return (2, low)
        if "_r32" in low:
            return (3, low)
        return (0, low)

    def _is_krea2_style_lora(name: str) -> bool:
        low = name.lower()
        return "krea" in low and _classify_krea2_edit_lora(name) is None

    raw_unets = _scan_comfy_dirs(("diffusion_models", "unet"), (".safetensors",), check_quant=True)
    h3_unets = [u for u in raw_unets if _is_h3_unet(u)]
    h3_image_unets = sorted(
        [u for u in raw_unets if _is_h3_image_unet(u)],
        key=lambda n: (
            0 if "w4a8" in n.lower() else (1 if "int8" in n.lower() else (2 if "bf16" in n.lower() else 3)),
            n.lower(),
        ),
    )
    krea2_unets = sorted(
        [u for u in raw_unets if _is_krea2_unet(u)],
        key=lambda n: (0 if "turbo" in n.lower() else 1, n.lower()),
    )
    other_unets = [u for u in raw_unets if not _is_h3_unet(u)]
    video_unet_candidates = [
        u for u in raw_unets if not _is_h3_image_unet(u) and not _is_krea2_unet(u)
    ]
    all_unets = h3_unets + other_unets

    raw_clips = _scan_comfy_dirs(("text_encoders", "clip"), (".safetensors",), check_quant=True)
    clips = sorted(
        raw_clips,
        key=lambda n: (
            0 if "minimax_h3" in n.lower() else (1 if "qwen3vl" in n.lower() else 2),
            n.lower(),
        ),
    )
    krea2_clips = sorted(
        [c for c in raw_clips if _is_krea2_clip(c)],
        key=lambda n: (0 if "qwen3vl_4b" in n.lower() else 1, n.lower()),
    )
    h3_clips = sorted(
        [c for c in raw_clips if _is_h3_clip(c)],
        key=lambda n: (0 if "minimax_h3" in n.lower() else 1, n.lower()),
    )

    raw_vaes = _scan_comfy_dirs(("vae",), (".safetensors",), check_quant=True)
    video_vaes = sorted(
        [
            v
            for v in raw_vaes
            if not _is_h3_image_vae(v)
            and not _is_krea2_vae(v)
            and "audio_vae" not in v.lower()
            and "audio" not in v.lower()
        ],
        key=lambda n: (0 if "sol_vae" in n.lower() else 1, n.lower()),
    )
    audio_vaes = sorted(
        [v for v in raw_vaes if "audio_vae" in v.lower() or "audio" in v.lower()],
        key=lambda n: (0 if "audio_vae" in n.lower() else 1, n.lower()),
    )
    krea2_vaes = sorted(
        [v for v in raw_vaes if _is_krea2_vae(v)],
        key=lambda n: (0 if "qwen_image_vae" in n.lower() else 1, n.lower()),
    )
    h3_image_vaes = sorted(
        [v for v in raw_vaes if _is_h3_image_vae(v)],
        key=lambda n: (0 if "minimax_h3_image_vae" in n.lower() else 1, n.lower()),
    )

    taes = _scan_comfy_dirs(("vae_approx",), (".safetensors", ".pth"))
    raw_loras = _scan_comfy_dirs(("loras",), (".safetensors",))
    h3_loras = [l for l in raw_loras if _is_h3_lora(l)]
    krea2_edit_loras: dict[str, list[str]] = {
        "identity_v2": [],
        "general_v2": [],
        "identity_v1_2": [],
    }
    for l in raw_loras:
        cls = _classify_krea2_edit_lora(l)
        if cls:
            krea2_edit_loras[cls].append(l)
    for cls in krea2_edit_loras:
        krea2_edit_loras[cls].sort(key=_lora_rank_key)
    krea2_style_loras = [l for l in raw_loras if _is_krea2_style_lora(l)]
    loras = h3_loras + [l for l in raw_loras if not _is_h3_lora(l)]

    # Scan LLM directories recursively for .gguf and mmproj
    llm_gguf_items: list[dict[str, Any]] = []
    mmproj_items: list[dict[str, Any]] = []
    seen_abs: set[str] = set()

    for root in llm_roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.name.endswith((".part", ".tmp")):
                continue
            suf = p.suffix.lower()
            if suf != ".gguf":
                continue
            try:
                abs_p = str(p.resolve())
                size_gib = round(p.stat().st_size / GIB, 2)
            except OSError:
                continue
            if abs_p in seen_abs:
                continue
            seen_abs.add(abs_p)
            rel = str(p.relative_to(root))
            item = {
                "path": abs_p,
                "name": p.name,
                "rel": rel,
                "dir": str(root),
                "size_gib": size_gib,
            }
            if "mmproj" in p.name.lower():
                item["kind"] = "mmproj"
                mmproj_items.append(item)
            else:
                item["kind"] = "gguf"
                llm_gguf_items.append(item)

    llama_bin = resolve_binary(
        llm_config.llama_server_bin if llm_config else "llama-server",
        (str(Path.home() / ".local" / "bin" / "llama-server"), "llama-server"),
    )

    return {
        "h3_unets": h3_unets or video_unet_candidates,
        "h3_image_unets": h3_image_unets,
        "krea2_unets": krea2_unets,
        "all_unets": all_unets,
        "text_encoders": clips,
        "krea2_clips": krea2_clips,
        "h3_clips": h3_clips,
        "vaes": raw_vaes,
        "video_vaes": video_vaes,
        "audio_vaes": audio_vaes,
        "krea2_vaes": krea2_vaes,
        "h3_image_vaes": h3_image_vaes,
        "tae_decoders": taes,
        "loras": loras,
        "h3_loras": h3_loras,
        "krea2_edit_loras": krea2_edit_loras,
        "krea2_style_loras": krea2_style_loras,
        "llms_gguf": [i["rel"] for i in llm_gguf_items],
        "mmprojs": [i["rel"] for i in mmproj_items],
        "llm_gguf_items": llm_gguf_items,
        "mmproj_items": mmproj_items,
        "corrupted_models": corrupted,
        "backends": {
            "llamacpp": {"available": bool(llama_bin), "binary": llama_bin or ""},
        },
    }


def _pick_existing(preferred: str, candidates: list[str], keyword: str = "") -> str:
    if preferred in candidates:
        return preferred
    if keyword:
        for c in candidates:
            if keyword in c.lower():
                return c
    return candidates[0] if candidates else preferred


def _pick_existing_path(preferred: str, items: list[dict[str, Any]], keyword: str = "") -> str:
    if preferred and Path(preferred).is_file():
        return preferred
    if keyword:
        for it in items:
            if keyword in it["name"].lower():
                return it["path"]
    return items[0]["path"] if items else preferred


def save_pipeline_config(cfg: PipelineConfig, path: str | Path | None = None) -> Path:
    """Atomically persist PipelineConfig (excluding runtime-only discovery/path metadata)."""
    target = Path(path or cfg.config_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target.parent, 0o700)
    except OSError:
        pass
    save_dict = cfg.to_dict()
    save_dict.pop("discovered_models", None)
    save_dict.pop("config_path", None)
    tmp = target.with_suffix(target.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(save_dict, indent=2))
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(target)
    try:
        os.chmod(target, 0o600)
        dir_fd = os.open(str(target.parent), os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass
    return target


def load_pipeline_config(path: str | Path | None = None) -> PipelineConfig:
    """Load PipelineConfig from JSON (or create portable defaults) and auto-discover weights."""
    cfg_path = Path(path) if path else (KEYSTONE_ROOT_DEFAULT / "config.json")
    cfg = PipelineConfig(config_path=str(cfg_path))

    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            bak = cfg_path.with_suffix(cfg_path.suffix + ".bak")
            try:
                shutil.copy2(cfg_path, bak)
            except OSError:
                pass
            raw = {}
        for key in ("host", "port", "state_dir", "active_modality", "active_video_stack_id", "active_image_stack_id"):
            if key in raw:
                setattr(cfg, key, raw[key])
        if cfg.active_modality not in ("video", "image"):
            cfg.active_modality = "video"
        for section, cls_inst in (
            ("model_stores", cfg.model_stores),
            ("berth", cfg.berth),
            ("llm", cfg.llm),
            ("comfy", cfg.comfy),
            ("hardware", cfg.hardware),
            ("cf3090", cfg.cf3090),
            ("attention", cfg.attention),
            ("generation", cfg.generation),
            ("krea2", cfg.krea2),
            ("h3_image", cfg.h3_image),
            ("live_preview", cfg.live_preview),
            ("ui", cfg.ui),
        ):
            sub = raw.get(section)
            if isinstance(sub, dict):
                for k, v in sub.items():
                    if hasattr(cls_inst, k):
                        setattr(cls_inst, k, v)
        if cfg.krea2.preferred_lora_rank not in ("full", "r128", "r64"):
            cfg.krea2.preferred_lora_rank = "full"
        if cfg.krea2.auto_download_edit_loras not in ("ask", "auto"):
            cfg.krea2.auto_download_edit_loras = "ask"
        if cfg.krea2.native_preview_method not in ("auto", "latent2rgb", "taesd", "none"):
            cfg.krea2.native_preview_method = "auto"
        try:
            cfg.krea2.native_preview_size = max(128, min(1024, int(cfg.krea2.native_preview_size or 512)))
        except (TypeError, ValueError):
            cfg.krea2.native_preview_size = 512
        if cfg.h3_image.mode not in ("H3_IMG_T2I", "H3_IMG_I2I", "H3_IMG_REF"):
            cfg.h3_image.mode = "H3_IMG_T2I"
        try:
            cfg.h3_image.megapixels = round(max(0.5, min(16.0, float(cfg.h3_image.megapixels or 4.0))), 2)
        except (TypeError, ValueError):
            cfg.h3_image.megapixels = 4.0
        try:
            cfg.h3_image.steps = max(1, min(50, int(cfg.h3_image.steps or 6)))
        except (TypeError, ValueError):
            cfg.h3_image.steps = 6
        try:
            cfg.h3_image.denoise = round(max(0.05, min(1.0, float(cfg.h3_image.denoise if cfg.h3_image.denoise is not None else 0.75))), 2)
        except (TypeError, ValueError):
            cfg.h3_image.denoise = 0.75
        if cfg.comfy.ram_profile not in ("auto", "conservative", "balanced", "performance", "custom"):
            cfg.comfy.ram_profile = "auto"
        if cfg.comfy.cache_mode not in ("auto", "ram", "lru", "none"):
            cfg.comfy.cache_mode = "auto"
        if cfg.comfy.disable_pinned_memory not in ("auto", "on", "off"):
            cfg.comfy.disable_pinned_memory = "auto"
        if cfg.ui.chat_display not in ("auto", "open", "collapsed"):
            cfg.ui.chat_display = "auto"
        if not isinstance(cfg.ui.theme, str) or not cfg.ui.theme:
            cfg.ui.theme = "keystone"
        if not isinstance(cfg.ui.custom_theme, dict):
            cfg.ui.custom_theme = {}

    cfg.model_stores.comfy_model_dirs = _normalize_dir_list(cfg.model_stores.comfy_model_dirs)
    cfg.model_stores.llm_model_dirs = _normalize_dir_list(cfg.model_stores.llm_model_dirs)

    comfy_root = Path(cfg.comfy.comfy_root)
    discovered = discover_local_models(
        comfy_root,
        model_stores=cfg.model_stores,
        llm_config=cfg.llm,
    )
    cfg.discovered_models = discovered

    if cfg.comfy.default_unet in discovered["h3_image_unets"] or cfg.comfy.default_unet in discovered["krea2_unets"]:
        cfg.comfy.default_unet = ""
    cfg.comfy.default_unet = _pick_existing(
        cfg.comfy.default_unet, discovered["h3_unets"], "h3"
    )
    if cfg.comfy.default_clip in discovered["krea2_clips"]:
        cfg.comfy.default_clip = ""
    cfg.comfy.default_clip = _pick_existing(
        cfg.comfy.default_clip, discovered["h3_clips"] or discovered["text_encoders"], "minimax"
    )
    if (
        cfg.comfy.default_video_vae in discovered["h3_image_vaes"]
        or cfg.comfy.default_video_vae in discovered["krea2_vaes"]
        or cfg.comfy.default_video_vae in discovered["audio_vaes"]
    ):
        cfg.comfy.default_video_vae = ""
    cfg.comfy.default_video_vae = _pick_existing(cfg.comfy.default_video_vae, discovered["video_vaes"], "sol_vae")
    if (
        cfg.comfy.default_audio_vae in discovered["h3_image_vaes"]
        or cfg.comfy.default_audio_vae in discovered["krea2_vaes"]
        or cfg.comfy.default_audio_vae in discovered["video_vaes"]
    ):
        cfg.comfy.default_audio_vae = ""
    cfg.comfy.default_audio_vae = _pick_existing(cfg.comfy.default_audio_vae, discovered["audio_vaes"], "audio_vae")
    if cfg.comfy.default_tae_decoder != "auto":
        cfg.comfy.default_tae_decoder = _pick_existing(
            cfg.comfy.default_tae_decoder, discovered["tae_decoders"], "taehv"
        )
    cfg.live_preview.tae_decoder = cfg.comfy.default_tae_decoder

    # Auto-pick LLM GGUF / mmproj if configured path is empty or missing
    cfg.llm.model_path = _pick_existing_path(cfg.llm.model_path, discovered["llm_gguf_items"])
    if cfg.llm.model_path and not (cfg.llm.mmproj_path and Path(cfg.llm.mmproj_path).is_file()):
        # Prefer mmproj in same directory as selected GGUF
        m_dir = str(Path(cfg.llm.model_path).parent)
        same_dir = [it for it in discovered["mmproj_items"] if str(Path(it["path"]).parent) == m_dir]
        cfg.llm.mmproj_path = _pick_existing_path(cfg.llm.mmproj_path, same_dir or discovered["mmproj_items"])

    cfg.llm.backend = "llamacpp"

    mmproj = Path(cfg.llm.mmproj_path) if cfg.llm.mmproj_path else Path("")
    if cfg.llm.mmproj_path and mmproj.is_file() and mmproj.stat().st_size > 2.5 * GIB:
        cfg.llm.cpu_mmproj = True

    return cfg
