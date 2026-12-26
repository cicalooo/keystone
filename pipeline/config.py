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
        "label": "Turbo Draft",
        "desc": "0.3MP · 4 steps · Euler / Flow Turbo · Sol Fast",
        "megapixels": 0.3,
        "steps": 4,
        "cfg": 1.0,
        "sampler_name": "euler",
        "scheduler": "flow_turbo",
        "attention_preset": "h3_sol_fast",
    },
    "balanced": {
        "label": "Turbo Balanced",
        "desc": "0.4MP · 6 steps · RES-M / Flow Turbo · Auto",
        "megapixels": 0.4,
        "steps": 6,
        "cfg": 1.0,
        "sampler_name": "res_multistep",
        "scheduler": "flow_turbo",
        "attention_preset": "h3_auto",
    },
    "quality": {
        "label": "Turbo Quality",
        "desc": "0.8MP · 8 steps · RES-M / Power Shift · Sol Quality",
        "megapixels": 0.8,
        "steps": 8,
        "cfg": 1.0,
        "sampler_name": "res_multistep",
        "scheduler": "power_shift",
        "attention_preset": "h3_sol_quality",
    },
    "high": {
        "label": "High Detail",
        "desc": "1.0MP · 12 steps · ER-SDE ODE / Power Shift · Sol Quality",
        "megapixels": 1.0,
        "steps": 12,
        "cfg": 1.0,
        "sampler_name": "er_sde",
        "scheduler": "power_shift",
        "attention_preset": "h3_sol_quality",
    },
}

KREA2_LOCKED_SAMPLER = "euler"
KREA2_LOCKED_SCHEDULER = "simple"
KREA2_LOCKED_STEPS = 8

H3_VIDEO_SAMPLERS: list[dict[str, str]] = [
    {"id": "res_multistep", "label": "RES Multistep (2nd-order · Recommended)", "short_label": "RES-M", "note": "1 NFE/step 2nd-order exponential integrator; crisp 4–8 step H3 Turbo."},
    {"id": "er_sde", "label": "ER-SDE (ODE · 3rd-order)", "short_label": "ER-SDE", "note": "3rd-order deterministic ODE integrator; great for 6–12 step detail."},
    {"id": "euler", "label": "Euler (1st-order RF)", "short_label": "Euler", "note": "Fast canonical rectified-flow sampler; rock-solid at 4–8 steps."},
    {"id": "dpmpp_2m", "label": "DPM++ 2M (2nd-order ODE)", "short_label": "2M", "note": "Classic 2nd-order multistep ODE solver (1 NFE/step)."},
    {"id": "deis", "label": "DEIS (Exp. Integrator)", "short_label": "DEIS", "note": "High-order exponential multistep integrator for flow matching."},
    {"id": "uni_pc", "label": "UniPC (Predictor-Corrector)", "short_label": "UniPC", "note": "Unified predictor-corrector for fast low-step convergence."},
    {"id": "lcm", "label": "LCM (Distilled Turbo)", "short_label": "LCM", "note": "Consistency-style fast turbo sampling at 4–6 steps."},
    {"id": "euler_ancestral", "label": "Euler Ancestral (Stochastic)", "short_label": "Euler-A", "note": "Adds slight step-wise stochasticity for textured motion."},
    {"id": "res_multistep_ancestral", "label": "RES Multistep Ancestral", "short_label": "RES-MA", "note": "Stochastic RES variant with 2nd-order drift."},
]

H3_VIDEO_SCHEDULERS: list[dict[str, str]] = [
    {"id": "flow_turbo", "label": "Flow Turbo (Low-Step H3 · Recommended)", "short_label": "FlowTurbo", "note": "Keystone low-step curve tailored for 4–8 step shifted MiniMax H3 video."},
    {"id": "beta", "label": "Beta (Balanced Structure + Detail)", "short_label": "Beta", "note": "Smooth high-composition & fine-detail density without tail cliff."},
    {"id": "power_shift", "label": "Power Shift (H3 Video)", "short_label": "PowerShift", "note": "Keystone power-warped shifted schedule for 6–14 step H3 video."},
    {"id": "simple", "label": "Simple (Uniform Shift Grid)", "short_label": "Simple", "note": "Native uniform index spacing over MiniMaxH3SigmaShift."},
    {"id": "sgm_uniform", "label": "SGM Uniform", "short_label": "SGM", "note": "Uniform timestep grid for flow matching."},
    {"id": "linear_quadratic", "label": "Linear Quadratic", "short_label": "LinQuad", "note": "Linear high-sigma steps transitioning to dense detail tail."},
    {"id": "normal", "label": "Normal", "short_label": "Normal", "note": "Standard linear sigma schedule."},
]

H3_IMAGE_SAMPLERS: list[dict[str, str]] = [
    {"id": "euler", "label": "Euler (PDD Native · Recommended)", "short_label": "Euler", "note": "Matches MiniMax H3 Image 6-step PDD distillation directly."},
    {"id": "res_multistep", "label": "RES Multistep (2nd-order)", "short_label": "RES-M", "note": "Smooth 2nd-order flow-matching integration."},
    {"id": "er_sde", "label": "ER-SDE (ODE · 3rd-order)", "short_label": "ER-SDE", "note": "3rd-order deterministic ODE integrator."},
    {"id": "dpmpp_2m", "label": "DPM++ 2M (2nd-order ODE)", "short_label": "2M", "note": "2nd-order multistep ODE solver."},
    {"id": "deis", "label": "DEIS (Exp. Integrator)", "short_label": "DEIS", "note": "Exponential integrator multistep solver."},
    {"id": "lcm", "label": "LCM (Distilled Turbo)", "short_label": "LCM", "note": "Consistency-style fast solver."},
    {"id": "euler_ancestral", "label": "Euler Ancestral (Stochastic)", "short_label": "Euler-A", "note": "Stochastic Euler for subtle texture variation."},
]

H3_IMAGE_SCHEDULERS: list[dict[str, str]] = [
    {"id": "simple", "label": "Simple (PDD Native · Recommended)", "short_label": "Simple", "note": "Hits the native 6-step MiniMax H3 Image PDD grid."},
    {"id": "sgm_uniform", "label": "SGM Uniform", "short_label": "SGM", "note": "Uniform index grid across the PDD schedule."},
    {"id": "beta", "label": "Beta", "short_label": "Beta", "note": "Concentrates steps in mid-composition and detail phases."},
    {"id": "power_shift", "label": "Power Shift", "short_label": "PowerShift", "note": "Power-warped PDD grid spacing."},
    {"id": "flow_turbo", "label": "Flow Turbo", "short_label": "FlowTurbo", "note": "Softened detail-tail turbo schedule."},
    {"id": "linear_quadratic", "label": "Linear Quadratic", "short_label": "LinQuad", "note": "Linear-to-quadratic step density."},
]

SAMPLER_SCHEDULER_CATALOG: dict[str, dict[str, Any]] = {
    "minimax_h3": {
        "samplers": H3_VIDEO_SAMPLERS,
        "schedulers": H3_VIDEO_SCHEDULERS,
        "default_sampler": "res_multistep",
        "default_scheduler": "flow_turbo",
        "default_steps": 6,
        "locked": False,
    },
    "minimax_h3_image": {
        "samplers": H3_IMAGE_SAMPLERS,
        "schedulers": H3_IMAGE_SCHEDULERS,
        "default_sampler": "euler",
        "default_scheduler": "simple",
        "default_steps": 6,
        "locked": False,
    },
    "krea2_turbo_kredit": {
        "samplers": [
            {"id": KREA2_LOCKED_SAMPLER, "label": "Euler (Krea 2 Locked)", "short_label": "Euler", "note": "Krea 2 Turbo requires Euler + Simple + 8 steps."}
        ],
        "schedulers": [
            {"id": KREA2_LOCKED_SCHEDULER, "label": "Simple (Krea 2 Locked)", "short_label": "Simple", "note": "Krea 2 Turbo requires Euler + Simple + 8 steps."}
        ],
        "default_sampler": KREA2_LOCKED_SAMPLER,
        "default_scheduler": KREA2_LOCKED_SCHEDULER,
        "default_steps": KREA2_LOCKED_STEPS,
        "locked": True,
    },
    "moss_image": {
        "samplers": [
            {"id": "lcm", "label": "LCM (DMD2 Turbo)", "short_label": "LCM", "note": "MOSS DMD2 LoRA is distilled for LCM sampler (clean-estimate + fresh re-noise) at CFG 1.0; other samplers give worse results."}
        ],
        "schedulers": [
            {"id": "simple", "label": "Simple (DMD2 Turbo)", "short_label": "Simple", "note": "MOSS Image Turbo (DMD2) uses the Simple schedule."}
        ],
        "default_sampler": "lcm",
        "default_scheduler": "simple",
        "default_steps": 8,
        "locked": False,
    },
}

LEGACY_SAMPLER_ALIASES: dict[str, str] = {
    "res4com_turbo": "res_multistep",
    "keystone_turbo": "res_multistep",
}


def normalize_sampler_name(name: str | None, adapter: str = "minimax_h3") -> str:
    """Normalize/migrate sampler names against the adapter's allowed list."""
    if adapter == "krea2_turbo_kredit":
        return KREA2_LOCKED_SAMPLER
    entry = SAMPLER_SCHEDULER_CATALOG.get(adapter) or SAMPLER_SCHEDULER_CATALOG["minimax_h3"]
    allowed = {s["id"] for s in entry["samplers"]}
    key = str(name or "").strip().lower()
    key = LEGACY_SAMPLER_ALIASES.get(key, key)
    return key if key in allowed else entry["default_sampler"]


def normalize_scheduler_name(name: str | None, adapter: str = "minimax_h3") -> str:
    """Normalize scheduler names against the adapter's allowed list."""
    if adapter == "krea2_turbo_kredit":
        return KREA2_LOCKED_SCHEDULER
    entry = SAMPLER_SCHEDULER_CATALOG.get(adapter) or SAMPLER_SCHEDULER_CATALOG["minimax_h3"]
    allowed = {s["id"] for s in entry["schedulers"]}
    key = str(name or "").strip().lower()
    return key if key in allowed else entry["default_scheduler"]


COMPILE_DIT_MODES: tuple[str, ...] = ("off", "inductor", "cudagraphs")


def normalize_compile_dit(mode: str | None) -> str:
    """Validate optional torch.compile backend for fixed-shape image DiTs."""
    val = str(mode or "off").strip().lower()
    return val if val in COMPILE_DIT_MODES else "off"


def resolve_live_preview_cadence(
    every_n_steps: int,
    total_steps: int,
    megapixels: float = 0.4,
    duration: float = 5.0,
) -> int:
    """Compute live preview step interval (`0 = adaptive auto`, `>=1` explicit)."""
    raw = int(every_n_steps or 0)
    if raw >= 1:
        return min(100, raw)
    steps = max(1, int(total_steps or 6))
    mp = float(megapixels or 0.4)
    dur = float(duration or 5.0)
    if steps <= 6 and mp <= 0.6 and dur <= 8.0:
        return 1
    if steps <= 12:
        return 2
    return 3

KV_BYTES_PER_ELEM: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "f8_e4m3": 1.0,
    "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
}

# MiniMax H3 attention presets, measured on an RTX 3090 (sm_86, torch cu130, Comfy Kitchen
# 0.2.42) with real-width H3 layers at 5-8 s / 0.4 MP (14k-22k tokens). Per-step time relative
# to dense PyTorch SDPA: Kitchen int8 dense -10%, VSA 10% -18%, Sol tau 1.3 -30..-40%.
# QKV "auto" keeps QKV resident for moderate clips (skips chunked Sol's first-step stats pass)
# and streams it in chunks for long/large/multi-ref clips (lowest VRAM). Every sparse preset
# falls back to Kitchen int8 dense for short sequences and unsupported GPUs. No preset runs a
# dense step by default; dense_steps "0-0" or "1" adds one back.
DEFAULT_ATTENTION_PRESET = "h3_auto"

ATTENTION_PRESETS: dict[str, dict[str, Any]] = {
    "h3_auto": {
        "label": "Auto · RTX 3090 tuned (Sol-Attn, SLA / VSA when trained for it)",
        "short_label": "Auto",
        "backend": "curveattn",
        "selection": "auto",
        "tau": 1.5,
        "tau_end": -1.0,
        "keep_percent": 10.0,
        "keep_percent_end": -1.0,
        "min_tokens": 12288,
        "dense_steps": "",
        "dense_last_steps": 0,
        "protect_audio": True,
        "protect_prefix": False,
        "qkv_mode": "auto",
        "dense_backend": "comfy_kitchen_int8",
        "supports_cache": True,
        "vram_note": "Sol-Attn tau 1.5 on stock checkpoints; SLA 15% with the Turbo-SLA LoRA; "
                     "VSA 10% when the checkpoint carries the VSA coarse gate.",
    },
    "h3_sol_quality": {
        "label": "Sol-Attn · Quality (tau 1.0)",
        "short_label": "Sol Quality",
        "backend": "curveattn",
        "selection": "sol-attn",
        "tau": 1.0,
        "tau_end": -1.0,
        "min_tokens": 12288,
        "dense_steps": "",
        "dense_last_steps": 0,
        "protect_audio": True,
        "protect_prefix": False,
        "qkv_mode": "auto",
        "dense_backend": "comfy_kitchen_int8",
        "supports_cache": True,
        "vram_note": "Routes more key blocks exactly; closest sparse result to dense, ~8% slower than Auto.",
    },
    "h3_sol_fast": {
        "label": "Sol-Attn · Fast (tau 1.6)",
        "short_label": "Sol Fast",
        "backend": "curveattn",
        "selection": "sol-attn",
        "tau": 1.6,
        "tau_end": -1.0,
        "min_tokens": 12288,
        "dense_steps": "",
        "dense_last_steps": 0,
        "protect_audio": True,
        "protect_prefix": False,
        "qkv_mode": "auto",
        "dense_backend": "comfy_kitchen_int8",
        "supports_cache": True,
        "vram_note": "Sparsest Sol-Attn routing; for drafts and long clips.",
    },
    "h3_sla": {
        "label": "SLA 15% (for the Turbo-SLA LoRA)",
        "short_label": "SLA",
        "backend": "curveattn",
        "selection": "sla",
        "keep_percent": 15.0,
        "keep_percent_end": -1.0,
        "min_tokens": 12288,
        "dense_steps": "",
        "dense_last_steps": 0,
        "protect_audio": True,
        "protect_prefix": False,
        "qkv_mode": "auto",
        "dense_backend": "comfy_kitchen_int8",
        "supports_cache": True,
        "vram_note": "85% sparse, as Lightx2v trained the Turbo-SLA LoRA. Auto picks it for that LoRA; "
                     "other LoRAs were not trained for it.",
    },
    "h3_vsa": {
        "label": "VSA 10% (for VSA-distilled checkpoints)",
        "short_label": "VSA",
        "backend": "curveattn",
        "selection": "vsa",
        "keep_percent": 10.0,
        "keep_percent_end": -1.0,
        "min_tokens": 12288,
        "dense_steps": "",
        "dense_last_steps": 0,
        "protect_audio": False,
        "protect_prefix": False,
        "qkv_mode": "chunked",
        "dense_backend": "comfy_kitchen_int8",
        "supports_cache": True,
        "vram_note": "4x4x4 video cubes + coarse gate. Matches FastH3-VSA; on stock checkpoints Auto is faster.",
    },
    "h3_dense": {
        "label": "Dense · Kitchen INT8 (reference)",
        "short_label": "Dense",
        "backend": "dense",
        "attention": "comfy kitchen attention",
        "supports_cache": True,
        "vram_note": "No sparsity. Kitchen int8 attention is ~1.3x faster than PyTorch SDPA on RTX 30xx.",
    },
}

# Older Keystone configs, saved conversations and stacks still carry these keys.
LEGACY_ATTENTION_PRESETS: dict[str, str] = {
    "curveattn_vsa_chunked": "h3_auto",
    "curveattn_reblock_pooled": "h3_auto",
    "curveattn_sla_chunked": "h3_auto",
    "curveattn_sol_chunked": "h3_sol_quality",
    "smallbig_turbo": "h3_auto",
    "dense_kitchen": "h3_dense",
}


def normalize_attention_preset(key: Any) -> str:
    """Map legacy/unknown attention preset keys onto the current preset set."""
    k = str(key or "").strip()
    if k in ATTENTION_PRESETS:
        return k
    return LEGACY_ATTENTION_PRESETS.get(k, DEFAULT_ATTENTION_PRESET)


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
    draft_gib: float = 0.0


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
    draft_gib: float = 0.0,
    *,
    global_layers: int = 13,
    swa_layers: int = 39,
    head_count_kv: int = 2,
    head_dim: int = 128,
    swa_window: int = 2048,
    token_embd_gib: float | None = None,
) -> VramBudget:
    """Estimate LLM peak VRAM on RTX 3090."""
    if not cpu_embed:
        embed_table_gib = 0.0
    elif token_embd_gib is not None and token_embd_gib > 0:
        embed_table_gib = float(token_embd_gib)
    else:
        embed_table_gib = min(1.33, weights_gib * 0.055)
    gpu_weights = max(1.0, weights_gib - embed_table_gib)
    vision_gpu = 0.0 if cpu_mmproj else mmproj_gib
    vit_compute = 0.0 if cpu_mmproj else 0.40
    draft_gpu = max(0.0, float(draft_gib or 0.0))
    draft_overhead = 0.50 if draft_gpu > 0 else 0.0

    kv_width = KV_BYTES_PER_ELEM.get(kv_type, 2.0)
    g_layers = max(0, int(global_layers))
    s_layers = max(0, int(swa_layers))
    n_kv = max(1, int(head_count_kv or 2))
    h_dim = max(64, int(head_dim or 128))
    w_swa = max(0, int(swa_window))
    per_tok_bytes = g_layers * n_kv * h_dim * (2.0 * kv_width)
    kv_global = (per_tok_bytes * context_len) / GIB

    swa_ring = (s_layers * (w_swa + ubatch) * n_kv * h_dim * 2 * 2.0) / GIB
    swa_eff = swa_ring * (kv_width / 2.0)

    compute = 0.80
    cuda_ctx = 0.35
    peak_llm = gpu_weights + vision_gpu + vit_compute + draft_gpu + draft_overhead + kv_global + swa_eff + compute + cuda_ctx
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
        draft_gib=round(draft_gpu, 2),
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
    ninfer_engine_name: str = "keystone-ninfer"
    basalt_engine_name: str = "keystone-basalt"
    comfy_engine_name: str = "keystone-comfyui"
    min_free_gib_for_llm: float = 17.5
    vram_wait_timeout_s: float = 15.0

    @property
    def llm_engine_name(self) -> str:
        return self.llamacpp_engine_name


LLM_BACKENDS = ("llamacpp", "ninfer", "basalt")


@dataclass
class LLMConfig:
    backend: str = "llamacpp"
    llama_server_bin: str = "llama-server"
    direct_url: str = "http://127.0.0.1:8081"
    model_alias: str = ""
    model_path: str = ""
    mmproj_path: str = ""
    draft_model_path: str = ""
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
    # Speculative decoding: auto = DFlash2 / MTP / companion draft / ngram-mod fallback.
    speculation: str = "auto"
    spec_draft_n_max: int = 0  # 0 = best for the detected heads
    cache_reuse: int = 256  # --cache-reuse N (KV prompt-prefix shift reuse; 0 disables)
    batch_size: int = 2048  # -b N
    ubatch_size: int = 512  # -ub N
    cache_ram_mib: int = 8192  # --cache-ram N

    # ---- NInfer (second engine; backend = "ninfer") ----
    ninfer_serve_bin: str = "ninfer-serve"
    ninfer_direct_url: str = "http://127.0.0.1:8082"
    ninfer_model_path: str = ""
    ninfer_model_id: str = ""
    # n-gram (engram) table for models that name one (Qwen4 / Flash-Next); "" = auto-pair
    ninfer_ngram_table: str = ""
    ninfer_context_length: int = 32768
    # auto | bf16 | int8 | fp8 | rk8v4 | rk4v4 | rk4v4-e8 | k8v4 | nvfp4 ...
    ninfer_kv_dtype: str = "int8"
    ninfer_vision: bool = True
    ninfer_vision_residency: str = "auto"  # auto | resident | overlay | cpu
    ninfer_vision_max_merged: int = 4096
    ninfer_kv_headroom_mib: int = 1024
    # MoE experts: auto = on the GPU when the artifact fits the card with room for the
    # desktop, else pinned host RAM with a GPU expert cache. device | host force it.
    ninfer_expert_residency: str = "auto"
    ninfer_host_cache_mib: int = 8192
    # Speculation: auto | dflash2 | mtp | adaptive-mtp | dflash | dspark | dspine | lookup | off
    ninfer_spec: str = "auto"
    ninfer_draft_tokens: int = 0  # 0 = best for the artifact
    ninfer_ngram_draft_tokens: int = -1  # -1 = engine default (15 with --spec)
    ninfer_lookup_ngram: int = -1  # -1 = engine default
    ninfer_draft_model: str = ""  # dspine drafter artifact
    ninfer_prefill_chunk: int = 0  # 0 = auto (2048 with --prefill-cublas, else engine default)
    ninfer_fast_prefill: bool = True  # --fast-prefill-kernel for int8/fp8/rk* KV
    ninfer_prefill_cublas: bool = True  # --prefill-cublas for fast prompt/video prefill
    ninfer_mlp_a8_decode: bool = False  # --mlp-a8-decode
    ninfer_no_prefill_a8: bool = False  # --no-prefill-a8: force A16 prefill routes (workaround for non-finite logits on vision prefill)
    # Persist the host prefix-cache tier across restarts (system prompt + guide stay warm).
    ninfer_prefix_cache_file: str = str(Path.home() / ".cache" / "keystone" / "ninfer-prefix.cache")
    # Suspend to host RAM instead of being stopped when ComfyUI needs the GPU.
    ninfer_suspend: bool = True
    ninfer_stats_port: int = 0  # 0 = off; else /v1/load progress on this port
    # Send reference videos as native video_url (ninfer decodes + samples at video_fps);
    # off = pre-extracted frames like llama.cpp.
    ninfer_native_video: bool = True

    # ---- Basalt (third engine; backend = "basalt") ----
    basalt_bin: str = "basalt"
    basalt_direct_url: str = "http://127.0.0.1:8083"
    basalt_model_path: str = ""
    basalt_model_id: str = ""
    basalt_context_length: int = 32768
    basalt_kv: str = "int8"  # int8 | fp16
    basalt_vision: bool = True

    def active_backend(self) -> str:
        b = str(self.backend or "").lower()
        return b if b in LLM_BACKENDS else "llamacpp"

    def is_ninfer(self) -> bool:
        return self.active_backend() == "ninfer"

    def is_basalt(self) -> bool:
        return self.active_backend() == "basalt"

    def is_llamacpp(self) -> bool:
        return self.active_backend() == "llamacpp"

    def effective_basalt_model_id(self) -> str:
        if self.basalt_model_id and self.basalt_model_id.strip():
            return self.basalt_model_id.strip()
        if self.basalt_model_path:
            return Path(self.basalt_model_path).stem.lower().replace(" ", "-")
        return "keystone-basalt"

    def effective_ninfer_model_id(self) -> str:
        if self.ninfer_model_id and self.ninfer_model_id.strip():
            return self.ninfer_model_id.strip()
        if self.ninfer_model_path:
            return Path(self.ninfer_model_path).stem.lower().replace(" ", "-")
        return "keystone-ninfer"

    def effective_llamacpp_alias(self) -> str:
        if self.model_alias and self.model_alias.strip():
            return self.model_alias.strip()
        if self.model_path:
            return Path(self.model_path).stem.lower().replace(" ", "-")
        return "keystone-llamacpp"

    def active_model_id(self) -> str:
        if self.is_basalt():
            return self.effective_basalt_model_id()
        return self.effective_ninfer_model_id() if self.is_ninfer() else self.effective_llamacpp_alias()

    def active_model_path(self) -> str:
        if self.is_basalt():
            return self.basalt_model_path
        return self.ninfer_model_path if self.is_ninfer() else self.model_path

    def active_direct_url(self) -> str:
        if self.is_basalt():
            return self.basalt_direct_url
        return self.ninfer_direct_url if self.is_ninfer() else self.direct_url

    def active_context_length(self) -> int:
        if self.is_basalt():
            return int(self.basalt_context_length)
        return int(self.ninfer_context_length if self.is_ninfer() else self.context_length)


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
    # Page-cache prefetch of the next engine's weights at each Berth handoff. Speeds up
    # model loads but adds page-cache churn; max_gib caps one handoff's prefetch.
    prefetch_weights: bool = True
    prefetch_max_gib: float = 16.0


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
    save_encoder: str = "auto"
    save_crf: float = 18.0
    # Two-pass Upscale: base pass at megapixels, latent upscale to upscale_mp, short refine pass.
    upscale: bool = False
    upscale_mp: float = 1.0
    upscale_method: str = "auto"  # auto (model when installed, else latent) | model | latent
    upscale_model: str = "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"
    # shortcut: refine defaults are best guesses for the turbo models on a 3090; retune from real runs.
    upscale_strength_model: float = 0.4
    upscale_strength_latent: float = 0.55
    upscale_steps: int = 4
    upscale_audio_refine: float = 0.0  # 0 keeps pass-1 audio exactly


@dataclass
class AttentionConfig:
    preset: str = DEFAULT_ATTENTION_PRESET
    auto_vram_guard: bool = True
    keep_percent: float = 10.0
    keep_percent_end: float = -1.0
    tau: float = 1.5
    tau_end: float = -1.0
    qkv_mode: str = "auto"
    dense_steps: str = ""
    dense_last_steps: int = 0
    min_tokens: int = 12288
    protect_audio: bool = True
    protect_prefix: bool = False
    dense_backend: str = "comfy_kitchen_int8"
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


# The longest clip H3 is trained on. Longer videos are chained from several clips (Sequence).
H3_MAX_DURATION_S = 15.0


def snap_h3_duration(
    seconds: float,
    snap_mode: str = "nearest",
    fps: int = 24,
) -> tuple[int, float]:
    """Snap seconds to MiniMax H3's exact 17k+5 frame grid @ 24 fps."""
    sec = max(0.21, min(H3_MAX_DURATION_S, float(seconds)))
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
    snapped = max(5, int(snapped))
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
    aspect_ratio: str = "2:3"
    steps: int = 6
    cfg: float = 1.0
    seed: int = 0
    sampler_name: str = "res_multistep"
    scheduler: str = "flow_turbo"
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
    every_n_steps: int = 0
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
    aspect_ratio: str = "2:3"
    steps: int = 8
    batch_size: int = 1
    sampler_name: str = "euler"
    scheduler: str = "simple"
    prompt_preset: str = "krea2_auto"
    edit_profile: str = "identity_v2_restage"
    profile_boosts: dict[str, float] = field(
        default_factory=lambda: {
            "identity_v2_restage": 2.0,
            "identity_v2_facelock": 1.5,
            "general_v2": 4.0,
            "identity_v1_2": 4.0,
            "hybrid_v2": 2.5,
        }
    )
    ref_boost: float | None = None
    ref_boost_first: float = 1.0
    fit_mode: str = "fit"
    ref_position: str = "auto (recipe)"
    ref_position_first: str = "auto (recipe)"
    grounding_px: int = 768
    hybrid_strength: float = 0.6
    bypass_edit: bool = False
    color_match: float = 0.0  # 0..1: match edit output tone to the source (fixes burn from rendered sources)
    edit_sequence: bool = False  # Sequence runs anchor images 2..N on image 1 via Identity V1.2
    compile_dit: str = "off"
    loras: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class H3ImageConfig:
    mode: str = "H3_IMG_T2I"  # H3_IMG_T2I | H3_IMG_I2I | H3_IMG_REF
    megapixels: float = 4.0
    aspect_ratio: str = "2:3"
    steps: int = 6
    batch_size: int = 1
    sampler_name: str = "euler"
    scheduler: str = "simple"
    prompt_preset: str = "h3_img_auto"
    denoise: float = 0.75
    anchor_ref_latents: bool = True
    match_source_size: bool = False
    compile_dit: str = "off"
    loras: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class MossImageConfig:
    mode: str = "MOSS_T2I"  # MOSS_T2I only (DMD2 Turbo, CFG 1.0)
    megapixels: float = 1.0
    aspect_ratio: str = "2:3"
    steps: int = 8
    batch_size: int = 1
    sampler_name: str = "lcm"
    scheduler: str = "simple"
    cfg: float = 1.0
    prompt_preset: str = "moss_auto"
    denoise: float = 1.0
    compile_dit: str = "off"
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
    moss_image: MossImageConfig = field(default_factory=MossImageConfig)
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
    compile_dit: str | None = None
    filename_prefix: str = "image/keystone_h3img"


@dataclass
class MossImageGenerationRequest:
    prompt: str
    mode: str = "MOSS_T2I"  # MOSS_T2I only
    aspect_ratio: str = "16:9"
    megapixels: float = 1.0
    width: int | None = None  # explicit px override (BBOX editor); both required, multiples of 16
    height: int | None = None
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
    loras: list[dict[str, Any]] = field(default_factory=list)
    lora_quantized_layers: str | None = None
    compile_dit: str | None = None
    filename_prefix: str = "image/keystone_moss"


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
    color_match: float = 0.0
    ref_images: list[str] = field(default_factory=list)
    loras: list[dict[str, Any]] = field(default_factory=list)
    lora_quantized_layers: str | None = None
    compile_dit: str | None = None
    filename_prefix: str = "image/keystone"


@dataclass
class H3GenerationRequest:
    prompt: str
    mode: str = "T2VA"  # T2VA | I2VA (first[/last] frame) | L2VA (last frame) | REF2VA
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
    sampler_name: str = "res_multistep"
    scheduler: str = "flow_turbo"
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
    video_trims: dict[str, list[float]] | None = None
    # Saved Reference Cluster RefMods: [{"name": "keystone/subj_x", "strength": 1.0, "components": "All"}]
    refmods: list[dict[str, Any]] = field(default_factory=list)
    # Reference Cluster subjects this render uses ({id, handle, name, route, labels}); kept in job meta.
    subjects: list[dict[str, Any]] = field(default_factory=list)
    loras: list[dict[str, Any]] = field(default_factory=list)
    lora_quantized_layers: str | None = None
    filename_prefix: str = "video/keystone"
    # Two-pass Upscale; None = the cf3090 default.
    upscale: bool | None = None
    upscale_mp: float | None = None
    upscale_method: str | None = None
    upscale_strength: float | None = None
    upscale_steps: int | None = None
    upscale_audio_refine: float | None = None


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


def refmods_dir(state_dir: str | Path) -> Path:
    """Where Keystone keeps compiled Reference Cluster RefMods (a ComfyUI ``refmods`` folder)."""
    return Path(state_dir).expanduser() / "refmods"


def write_comfy_extra_model_paths(
    comfy_model_dirs: list[str],
    yaml_path: str | Path = EXTRA_MODEL_PATHS_DEFAULT,
    refmods_root: str | Path | None = None,
) -> Path:
    """Write ComfyUI extra_model_paths.yaml covering all user-selected ComfyUI model store roots.

    ``refmods_root`` registers Keystone's RefMod folder first for the ``refmods`` type, so
    Keystone Create RefMod saves there and Keystone Load RefMod finds it."""
    target = Path(yaml_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    doc: dict[str, dict[str, Any]] = {}
    if refmods_root is not None:
        root = Path(refmods_root).expanduser()  # created on first save, not here
        doc["keystone_refmods"] = {"base_path": str(root.parent), "is_default": True, "refmods": f"{root.name}/"}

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
            "refmods": "refmods/",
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

    def _is_moss_unet(name: str) -> bool:
        return "moss" in name.lower()

    def _is_moss_clip(name: str) -> bool:
        return "qwen3.5_9b" in name.lower()

    def _is_moss_vae(name: str) -> bool:
        return "flux2-vae" in name.lower()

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
    moss_unets = sorted(
        [u for u in raw_unets if _is_moss_unet(u)],
        key=lambda n: (0 if "moss_image" in n.lower() else 1, n.lower()),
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
    moss_clips = sorted(
        [c for c in raw_clips if _is_moss_clip(c)],
        key=lambda n: (0 if "int8" in n.lower() else 1, n.lower()),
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
    moss_vaes = sorted(
        [v for v in raw_vaes if _is_moss_vae(v)],
        key=lambda n: (0 if "flux2-vae_small" in n.lower() else 1, n.lower()),
    )

    taes = _scan_comfy_dirs(("vae_approx",), (".safetensors", ".pth"))
    latent_upscalers = _scan_comfy_dirs(("latent_upscale_models",), (".safetensors",))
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

    # Scan LLM directories recursively (models/subdir layout), preserving logical paths.
    llm_gguf_items: list[dict[str, Any]] = []
    mmproj_items: list[dict[str, Any]] = []
    draft_gguf_items: list[dict[str, Any]] = []
    ninfer_items: list[dict[str, Any]] = []
    ninfer_tables: list[dict[str, Any]] = []
    ninfer_drafters: list[dict[str, Any]] = []
    basalt_items: list[dict[str, Any]] = []
    seen_abs: set[str] = set()
    shard_groups: dict[tuple[str, str], list[tuple[int, str, int]]] = {}

    from .gguf_meta import (
        _SPLIT_SHARD_RE,
        find_best_draft,
        inspect_gguf_model,
        supported_llamacpp_spec_modes,
    )
    from .basalt_meta import inspect_basalt
    from .ninfer_meta import find_ngram_table, inspect_ninfer, supported_ninfer_spec_modes

    llama_bin = resolve_binary(
        llm_config.llama_server_bin if llm_config else "llama-server",
        (str(Path.home() / ".local" / "bin" / "llama-server"), "llama-server"),
    )
    ninfer_bin = resolve_binary(
        llm_config.ninfer_serve_bin if llm_config else "ninfer-serve",
        ("ninfer-serve", "/opt/ninfer/ninfer-serve", "/usr/local/bin/ninfer-serve"),
    )
    basalt_bin = resolve_binary(llm_config.basalt_bin if llm_config else "basalt", ("basalt", "/opt/basalt/bin/basalt"))
    try:
        from .berth import probe_llamacpp_capabilities, probe_ninfer_capabilities

        lc_caps = probe_llamacpp_capabilities(llama_bin) if llama_bin else {}
        ni_caps = probe_ninfer_capabilities(ninfer_bin) if ninfer_bin else {}
    except Exception:
        lc_caps, ni_caps = {}, {}
    lc_spec_types = set(lc_caps["supported_spec_types"]) if lc_caps.get("supported_spec_types") else None
    ni_spec_types = set(ni_caps["supported_spec_types"]) if ni_caps.get("supported_spec_types") else None

    def _subdir_group(rel_path: Path) -> tuple[str, str]:
        parts = rel_path.parent.parts
        if not parts:
            return ".", "Root"
        subdir = "/".join(parts)
        group = subdir if (parts[0] == "ninfer" and len(parts) > 1) else parts[0]
        return subdir, group

    for root in llm_roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.name.endswith((".part", ".tmp")):
                continue
            try:
                rel_p = p.relative_to(root)
            except ValueError:
                continue
            if any(part.startswith(".") for part in rel_p.parts):
                continue
            suf = p.suffix.lower()
            abs_p = os.path.abspath(str(p))
            if abs_p in seen_abs:
                continue
            subdir, group = _subdir_group(rel_p)
            rel = str(rel_p)

            if suf == ".ninfer":
                try:
                    seen_abs.add(abs_p)
                    art = inspect_ninfer(abs_p)
                    n_item: dict[str, Any] = {
                        "path": abs_p,
                        "name": p.name,
                        "rel": rel,
                        "dir": str(root),
                        "logical_dir": str(p.parent),
                        "subdir": subdir,
                        "group": group,
                        "size_gib": round(p.stat().st_size / GIB, 2),
                        "kind": "ninfer",
                        "components": list(art.components),
                        "family": art.family,
                        "moe": art.moe,
                        "context_length": art.context_length,
                        "is_drafter": art.is_drafter,
                        "badges": art.badges(),
                        "source": art.source,
                    }
                except Exception:  # discovery is advisory
                    continue
                if art.is_ngram_table:
                    ninfer_tables.append(n_item)
                elif art.is_drafter:
                    ninfer_drafters.append(n_item)
                else:
                    ninfer_items.append(n_item)
                continue

            if suf == ".basalt":
                pack = inspect_basalt(abs_p)
                if pack.readable:
                    seen_abs.add(abs_p)
                    basalt_items.append({
                        "path": abs_p, "name": p.name, "rel": rel, "dir": str(root), "logical_dir": str(p.parent),
                        "subdir": subdir, "group": group, "size_gib": round(p.stat().st_size / GIB, 2),
                        "kind": "basalt", "arch": pack.arch, "context_length": pack.context_length,
                        "badges": pack.badges(),
                    })
                continue

            if suf != ".gguf":
                continue
            try:
                size_bytes = p.stat().st_size
                size_gib = round(size_bytes / GIB, 2)
            except OSError:
                continue
            seen_abs.add(abs_p)
            minfo = inspect_gguf_model(abs_p)
            item: dict[str, Any] = {
                "path": abs_p,
                "name": p.name,
                "rel": rel,
                "dir": str(root),
                "logical_dir": str(p.parent),
                "subdir": subdir,
                "group": group,
                "size_gib": size_gib,
                "_size_bytes": size_bytes,
            }
            if minfo.is_mmproj:
                item["kind"] = "mmproj"
                item["projector_type"] = minfo.mmproj_projector_type
                item["quant_label"] = minfo.quant_label
                mmproj_items.append(item)
            elif minfo.is_draft and minfo.draft_info is not None:
                dinfo = minfo.draft_info
                item["kind"] = "draft_gguf"
                item["spec_type"] = dinfo.spec_type
                item["block_size"] = dinfo.block_size
                item["default_n_max"] = dinfo.default_n_max
                item["embedding_length"] = dinfo.embedding_length
                item["target_family"] = dinfo.target_family
                draft_gguf_items.append(item)
            else:
                if minfo.split_count > 1:
                    base_stem = _SPLIT_SHARD_RE.sub("", p.name)
                    shard_groups.setdefault((str(p.parent), base_stem), []).append(
                        (minfo.split_no, abs_p, size_bytes)
                    )
                    if minfo.split_no > 0:
                        continue
                item["kind"] = "gguf"
                item["arch"] = minfo.arch
                item["family"] = minfo.family
                item["quant_label"] = minfo.quant_label
                item["is_fp4_emulated"] = minfo.is_fp4_emulated
                item["context_length"] = minfo.context_length
                item["embedding_length"] = minfo.embedding_length
                item["moe"] = minfo.moe
                item["split_count"] = minfo.split_count
                item["mtp"] = minfo.speculation.has_mtp
                item["mtp_layers"] = minfo.speculation.mtp_layers
                item["mtp_source"] = minfo.speculation.source if minfo.speculation.has_mtp else ""
                llm_gguf_items.append(item)

    # Collapse split GGUF shards: sum total bytes onto shard 0
    for item in llm_gguf_items:
        base_stem = _SPLIT_SHARD_RE.sub("", item["name"])
        grp = shard_groups.get((item["logical_dir"], base_stem))
        if grp and len(grp) > 1:
            grp_sorted = sorted(grp, key=lambda x: x[0])
            total_b = sum(x[2] for x in grp_sorted)
            item["size_gib"] = round(total_b / GIB, 2)
            item["split_count"] = max(item.get("split_count", 1), len(grp_sorted))
            item["split_paths"] = [x[1] for x in grp_sorted]
        item.pop("_size_bytes", None)
    for item in mmproj_items + draft_gguf_items:
        item.pop("_size_bytes", None)

    draft_paths = [d["path"] for d in draft_gguf_items]

    def _pick_companion_mmproj(model_item: dict[str, Any]) -> str:
        mdir = Path(model_item["logical_dir"])
        parent_dir = mdir.parent
        mfam = model_item.get("family") or ""

        def _rank(mm: dict[str, Any], tier: int) -> tuple[int, int, int, str]:
            proj = mm.get("projector_type") or ""
            fam_mismatch = 0 if (not mfam or not proj or proj == mfam) else 1
            qlow = mm["name"].lower()
            q_rank = 0 if "q8" in qlow else (1 if "q4" in qlow else (2 if "f16" in qlow or "bf16" in qlow else 1))
            return (tier, fam_mismatch, q_rank, qlow)

        cands: list[tuple[tuple[int, int, int, str], str]] = []
        for mm in mmproj_items:
            mm_dir = Path(mm["logical_dir"])
            if mm_dir == mdir:
                cands.append((_rank(mm, 0), mm["path"]))
            elif mm_dir == parent_dir and str(mm_dir) != model_item["dir"]:
                cands.append((_rank(mm, 1), mm["path"]))
        if not cands:
            return ""
        cands.sort(key=lambda x: x[0])
        return cands[0][1]

    for item in llm_gguf_items:
        comp_mm = _pick_companion_mmproj(item)
        item["companion_mmproj"] = comp_mm
        item["has_vision"] = bool(comp_mm)
        best_draft, scope = find_best_draft(item["path"], candidate_drafts=draft_paths)
        item["companion_draft"] = best_draft
        item["draft_match_scope"] = scope
        if best_draft:
            d_match = next((d for d in draft_gguf_items if d["path"] == best_draft), None)
            item["draft_spec_type"] = d_match["spec_type"] if d_match else ""
            item["dflash"] = str(item["draft_spec_type"]).startswith("draft-dflash")
        else:
            item["draft_spec_type"] = ""
            item["dflash"] = False

        spec_info = supported_llamacpp_spec_modes(
            item["path"],
            candidate_drafts=draft_paths,
            binary_spec_types=lc_spec_types,
        )
        eff = spec_info["effective_auto"]
        item["supported_spec_modes"] = spec_info["supported"]
        item["recommended_spec_mode"] = eff.get("type") or "none"
        item["spec_summary"] = eff.get("detail") or eff.get("type") or "none"

        badges: list[str] = []
        if item["has_vision"]:
            badges.append("vision")
        if item["mtp"]:
            badges.append("MTP")
        if item["draft_spec_type"]:
            dlabel = item["draft_spec_type"].replace("draft-", "")
            dmap = {"dflash2": "DFlash2", "dflash": "DFlash", "dspark": "DSpark", "lilicorr": "LiLiCorr", "eagle3": "Eagle3"}
            badges.append(dmap.get(dlabel, dlabel.upper()))
        elif item["recommended_spec_mode"] == "ngram-mod":
            badges.append("n-gram")
        if item.get("split_count", 1) > 1:
            badges.append(f"{item['split_count']} shards")
        if item.get("is_fp4_emulated"):
            badges.append("FP4 (emulated on 3090)")
        item["badges"] = badges

    llm_gguf_items.sort(key=lambda x: (x["group"].lower(), x["is_fp4_emulated"], x["name"].lower()))
    mmproj_items.sort(key=lambda x: (x["group"].lower(), x["name"].lower()))
    draft_gguf_items.sort(key=lambda x: (x["group"].lower(), x["name"].lower()))

    table_paths = [t["path"] for t in ninfer_tables]
    has_ni_drafters = bool(ninfer_drafters)
    for n_item in ninfer_items:
        art = inspect_ninfer(n_item["path"])
        comp_table = find_ngram_table(n_item["path"], table_paths) if art.names_ngram_table else ""
        n_item["companion_ngram_table"] = comp_table
        res_guess = "host" if art.moe and n_item["size_gib"] >= 18.0 else ("device" if art.moe else "")
        nspec = supported_ninfer_spec_modes(
            art,
            expert_residency=res_guess or "auto",
            has_draft_model=has_ni_drafters,
            binary_spec_types=ni_spec_types,
        )
        neff = nspec["effective_auto"]
        n_item["supported_spec_modes"] = nspec["supported"]
        n_item["recommended_spec_mode"] = neff.get("type") or "none"
        n_item["spec_summary"] = neff.get("detail") or neff.get("type") or "none"

    ninfer_items.sort(key=lambda x: (x["group"].lower(), x["name"].lower()))

    return {
        "h3_unets": h3_unets or video_unet_candidates,
        "h3_image_unets": h3_image_unets,
        "krea2_unets": krea2_unets,
        "moss_unets": moss_unets,
        "all_unets": all_unets,
        "text_encoders": clips,
        "krea2_clips": krea2_clips,
        "h3_clips": h3_clips,
        "moss_clips": moss_clips,
        "vaes": raw_vaes,
        "video_vaes": video_vaes,
        "audio_vaes": audio_vaes,
        "krea2_vaes": krea2_vaes,
        "h3_image_vaes": h3_image_vaes,
        "moss_vaes": moss_vaes,
        "tae_decoders": taes,
        "latent_upscalers": latent_upscalers,
        "loras": loras,
        "h3_loras": h3_loras,
        "krea2_edit_loras": krea2_edit_loras,
        "krea2_style_loras": krea2_style_loras,
        "llms_gguf": [i["rel"] for i in llm_gguf_items],
        "mmprojs": [i["rel"] for i in mmproj_items],
        "draft_ggufs": [i["rel"] for i in draft_gguf_items],
        "llm_gguf_items": llm_gguf_items,
        "mmproj_items": mmproj_items,
        "draft_gguf_items": draft_gguf_items,
        "corrupted_models": corrupted,
        "ninfer_items": ninfer_items,
        "ninfer_ngram_tables": ninfer_tables,
        "ninfer_drafters": ninfer_drafters,
        "basalt_items": basalt_items,
        "backends": {
            "llamacpp": {"available": bool(llama_bin), "binary": llama_bin or "", **lc_caps},
            "ninfer": {"available": bool(ninfer_bin), "binary": ninfer_bin or "", **ni_caps},
            "basalt": {"available": bool(basalt_bin), "binary": basalt_bin or ""},
        },
    }


def _pick_existing(preferred: str, candidates: list[str], keyword: str = "") -> str:
    if preferred in candidates:
        return preferred
    if keyword:
        # FP4 checkpoints (nvfp4/mxfp4) run emulated, i.e. slowly, on pre-Blackwell GPUs such
        # as the RTX 3090: prefer any INT8-family match first.
        matches = [c for c in candidates if keyword in c.lower()]
        matches.sort(key=lambda c: any(t in c.lower() for t in ("nvfp4", "mxfp4", "fp4")))
        if matches:
            return matches[0]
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
    raw: dict[str, Any] = {}

    if cfg_path.is_file():
        try:
            loaded_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            raw = loaded_raw if isinstance(loaded_raw, dict) else {}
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
            ("moss_image", cfg.moss_image),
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
        if not isinstance(cfg.krea2.profile_boosts, dict):
            cfg.krea2.profile_boosts = {
                "identity_v2_restage": 2.0,
                "identity_v2_facelock": 1.5,
                "general_v2": 4.0,
                "identity_v1_2": 4.0,
                "hybrid_v2": 2.5,
            }
        try:
            cfg.krea2.ref_boost = None if cfg.krea2.ref_boost is None else round(max(0.0, min(10.0, float(cfg.krea2.ref_boost))), 2)
        except (TypeError, ValueError):
            cfg.krea2.ref_boost = None
        try:
            cfg.krea2.ref_boost_first = round(max(0.0, min(10.0, float(cfg.krea2.ref_boost_first if cfg.krea2.ref_boost_first is not None else 1.0))), 2)
        except (TypeError, ValueError):
            cfg.krea2.ref_boost_first = 1.0
        try:
            cfg.krea2.grounding_px = max(0, min(2048, int(cfg.krea2.grounding_px if cfg.krea2.grounding_px is not None else 768)))
        except (TypeError, ValueError):
            cfg.krea2.grounding_px = 768
        try:
            cfg.krea2.hybrid_strength = round(max(0.05, min(1.0, float(cfg.krea2.hybrid_strength if cfg.krea2.hybrid_strength is not None else 0.6))), 2)
        except (TypeError, ValueError):
            cfg.krea2.hybrid_strength = 0.6
        if not isinstance(cfg.krea2.prompt_preset, str) or not cfg.krea2.prompt_preset:
            cfg.krea2.prompt_preset = "krea2_auto"
        if not isinstance(cfg.h3_image.prompt_preset, str) or not cfg.h3_image.prompt_preset:
            cfg.h3_image.prompt_preset = "h3_img_auto"
        if not isinstance(cfg.moss_image.prompt_preset, str) or not cfg.moss_image.prompt_preset:
            cfg.moss_image.prompt_preset = "moss_auto"
        if cfg.moss_image.mode != "MOSS_T2I":
            cfg.moss_image.mode = "MOSS_T2I"
        try:
            cfg.moss_image.megapixels = round(max(0.25, min(4.0, float(cfg.moss_image.megapixels or 1.0))), 2)
        except (TypeError, ValueError):
            cfg.moss_image.megapixels = 1.0
        try:
            cfg.moss_image.steps = max(1, min(50, int(cfg.moss_image.steps or 8)))
        except (TypeError, ValueError):
            cfg.moss_image.steps = 8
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
        if cfg.attention.preset not in ATTENTION_PRESETS:
            legacy = str(cfg.attention.preset or "")
            cfg.attention.preset = normalize_attention_preset(legacy)
            if legacy in LEGACY_ATTENTION_PRESETS:
                # Legacy VSA/Reblock/SmallBig tunes do not carry over to the new presets.
                fresh = ATTENTION_PRESETS[cfg.attention.preset]
                for k in ("keep_percent", "keep_percent_end", "tau", "tau_end", "qkv_mode",
                          "dense_steps", "dense_last_steps", "min_tokens", "protect_audio",
                          "protect_prefix", "dense_backend"):
                    if k in fresh:
                        setattr(cfg.attention, k, fresh[k])
        if cfg.attention.qkv_mode not in ("auto", "native", "owned_bf16", "chunked"):
            cfg.attention.qkv_mode = "auto"
        if cfg.attention.dense_backend not in ("comfy_kitchen_int8", "pytorch"):
            cfg.attention.dense_backend = "comfy_kitchen_int8"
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

    cfg.generation.sampler_name = normalize_sampler_name(cfg.generation.sampler_name, "minimax_h3")
    cfg.generation.scheduler = normalize_scheduler_name(cfg.generation.scheduler, "minimax_h3")
    cfg.h3_image.sampler_name = normalize_sampler_name(cfg.h3_image.sampler_name, "minimax_h3_image")
    cfg.h3_image.scheduler = normalize_scheduler_name(cfg.h3_image.scheduler, "minimax_h3_image")
    cfg.krea2.sampler_name = KREA2_LOCKED_SAMPLER
    cfg.krea2.scheduler = KREA2_LOCKED_SCHEDULER
    cfg.krea2.steps = KREA2_LOCKED_STEPS
    cfg.krea2.compile_dit = normalize_compile_dit(getattr(cfg.krea2, "compile_dit", "off"))
    cfg.h3_image.compile_dit = normalize_compile_dit(getattr(cfg.h3_image, "compile_dit", "off"))
    try:
        cfg.live_preview.every_n_steps = max(0, min(100, int(cfg.live_preview.every_n_steps or 0)))
    except (TypeError, ValueError):
        cfg.live_preview.every_n_steps = 0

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
    lp_raw = raw.get("live_preview") if isinstance(raw.get("live_preview"), dict) else {}
    lp_tae_explicit = isinstance(lp_raw.get("tae_decoder"), str) and bool(lp_raw.get("tae_decoder").strip())
    if lp_tae_explicit and (
        cfg.live_preview.tae_decoder != cfg.comfy.default_tae_decoder
        or cfg.comfy.default_tae_decoder == "auto"
    ):
        if cfg.live_preview.tae_decoder != "auto":
            cfg.live_preview.tae_decoder = _pick_existing(
                cfg.live_preview.tae_decoder, discovered["tae_decoders"], "taehv"
            )
        cfg.comfy.default_tae_decoder = cfg.live_preview.tae_decoder
    else:
        if cfg.comfy.default_tae_decoder != "auto":
            cfg.comfy.default_tae_decoder = _pick_existing(
                cfg.comfy.default_tae_decoder, discovered["tae_decoders"], "taehv"
            )
        cfg.live_preview.tae_decoder = cfg.comfy.default_tae_decoder

    # Auto-pick LLM GGUF / mmproj if configured path is empty or missing
    native_ggufs = [it for it in discovered["llm_gguf_items"] if not it.get("is_fp4_emulated")]
    cfg.llm.model_path = _pick_existing_path(cfg.llm.model_path, native_ggufs or discovered["llm_gguf_items"])
    if cfg.llm.ninfer_model_path and not Path(cfg.llm.ninfer_model_path).is_file():
        cfg.llm.ninfer_model_path = ""
    if not cfg.llm.ninfer_model_path and discovered.get("ninfer_items"):
        cfg.llm.ninfer_model_path = discovered["ninfer_items"][0]["path"]
    if cfg.llm.is_ninfer() and not cfg.llm.ninfer_model_path:
        cfg.llm.backend = "llamacpp"
    if cfg.llm.basalt_model_path and not Path(cfg.llm.basalt_model_path).is_file():
        cfg.llm.basalt_model_path = ""
    if not cfg.llm.basalt_model_path and discovered.get("basalt_items"):
        cfg.llm.basalt_model_path = discovered["basalt_items"][0]["path"]
    if cfg.llm.is_basalt() and not cfg.llm.basalt_model_path:
        cfg.llm.backend = "llamacpp"
    if cfg.llm.model_path and not (cfg.llm.mmproj_path and Path(cfg.llm.mmproj_path).is_file()):
        # Prefer companion mmproj paired during discovery, else same-dir / any mmproj
        matched_gguf = next(
            (it for it in discovered["llm_gguf_items"] if it["path"] == os.path.abspath(cfg.llm.model_path)),
            None,
        )
        if matched_gguf and matched_gguf.get("companion_mmproj"):
            cfg.llm.mmproj_path = matched_gguf["companion_mmproj"]
        else:
            m_dir = str(Path(cfg.llm.model_path).parent)
            same_dir = [it for it in discovered["mmproj_items"] if str(Path(it["path"]).parent) == m_dir]
            cfg.llm.mmproj_path = _pick_existing_path(cfg.llm.mmproj_path, same_dir or discovered["mmproj_items"])

    if cfg.llm.draft_model_path and not Path(cfg.llm.draft_model_path).is_file():
        cfg.llm.draft_model_path = ""

    if cfg.llm.backend not in LLM_BACKENDS:
        cfg.llm.backend = "llamacpp"

    raw_llm = raw.get("llm") if isinstance(raw.get("llm"), dict) else {}
    mmproj = Path(cfg.llm.mmproj_path) if cfg.llm.mmproj_path else Path("")
    if "cpu_mmproj" not in raw_llm and cfg.llm.mmproj_path and mmproj.is_file() and mmproj.stat().st_size > 2.5 * GIB:
        cfg.llm.cpu_mmproj = True

    return cfg
