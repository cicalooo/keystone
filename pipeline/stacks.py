"""Modality-aware Model Stack blueprints, legacy config migration, readiness & schema introspection."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from .config import PipelineConfig, _pick_existing, normalize_sampler_name, normalize_scheduler_name

DEFAULT_H3_STACK_ID = "minimax_h3_default"
DEFAULT_KREA2_STACK_ID = "krea2_turbo_studio"
DEFAULT_H3_IMAGE_STACK_ID = "minimax_h3_image_studio"
DEFAULT_MOSS_IMAGE_STACK_ID = "moss_image_studio"

_EDIT_LORA_DEFAULTS: dict[str, str] = {
    "identity_v2": "krea2_identity_edit_v2.safetensors",
    "general_v2": "krea2_general_edit_v2.safetensors",
    "identity_v1_2": "krea2_identity_edit_v1_2.safetensors",
}

_EDIT_LORA_RECIPES: dict[str, str] = {
    "identity_v2": "krea2_edit_loras",
    "general_v2": "krea2_edit_loras",
    "identity_v1_2": "krea2_edit_loras",
}

# stacks.json format. Version 3 stops second-guessing component picks: files older than v3
# get the one-time repair for video stacks polluted by image weights (an early wiring bug).
# Version 4 appends the builtin MOSS Image stack when missing.
STACKS_VERSION = 4

# Every stack model slot offers every file of its type ("all", a discovered_models key).
# "suggested" lists, per adapter, the name-matched discovery lists shown first; dotted keys
# index nested lists. Mirrored as SLOT_SOURCES in web/model_combo.js (kept in sync by a test).
_SLOT_SOURCES: dict[str, dict[str, Any]] = {
    "unet": {
        "all": "all_unets",
        "noun": "diffusion models",
        "suggested": {
            "minimax_h3": ["h3_unets"],
            "minimax_h3_image": ["h3_image_unets"],
            "krea2_turbo_kredit": ["krea2_unets"],
            "moss_image": ["moss_unets"],
        },
    },
    "clip": {
        "all": "text_encoders",
        "noun": "text encoders",
        "suggested": {
            "minimax_h3": ["h3_clips"],
            "minimax_h3_image": ["h3_clips"],
            "krea2_turbo_kredit": ["krea2_clips"],
            "moss_image": ["moss_clips"],
        },
    },
    "vae": {
        "all": "vaes",
        "noun": "VAEs",
        "suggested": {"minimax_h3_image": ["h3_image_vaes"], "krea2_turbo_kredit": ["krea2_vaes"], "moss_image": ["moss_vaes"]},
    },
    "video_vae": {"all": "vaes", "noun": "VAEs", "suggested": {"minimax_h3": ["video_vaes"]}},
    "audio_vae": {"all": "vaes", "noun": "VAEs", "suggested": {"minimax_h3": ["audio_vaes"]}},
    "edit_loras.identity_v2": {
        "all": "loras",
        "noun": "LoRAs",
        "suggested": {"krea2_turbo_kredit": ["krea2_edit_loras.identity_v2"]},
    },
    "edit_loras.general_v2": {
        "all": "loras",
        "noun": "LoRAs",
        "suggested": {"krea2_turbo_kredit": ["krea2_edit_loras.general_v2"]},
    },
    "edit_loras.identity_v1_2": {
        "all": "loras",
        "noun": "LoRAs",
        "suggested": {"krea2_turbo_kredit": ["krea2_edit_loras.identity_v1_2"]},
    },
}


def _discovered_list(discovered: dict[str, Any], dotted: str) -> list[str]:
    cur: Any = discovered
    for part in dotted.split("."):
        cur = cur.get(part) if isinstance(cur, dict) else None
    return [str(x) for x in cur] if isinstance(cur, list) else []


def stack_slot_options(adapter: str, slot: str, discovered: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return (suggested, options) for a stack model slot.

    options holds every discovered file of the slot's type, name-matched suggestions first;
    a picked file is never limited to the files whose names match the adapter.
    """
    src = _SLOT_SOURCES[slot]
    everything = _discovered_list(discovered, src["all"])
    suggested = _dedupe_merge(*(_discovered_list(discovered, k) for k in src["suggested"].get(adapter, [])))
    if everything:
        present = set(everything)
        suggested = [s for s in suggested if s in present]
    return suggested, _dedupe_merge(suggested, everything)


def stacks_file_path(cfg: PipelineConfig) -> Path:
    return Path(cfg.state_dir).expanduser() / "stacks.json"


def _dedupe_merge(*lists: list[str] | None) -> list[str]:
    """Merge string lists preserving order while removing empty entries and duplicates."""
    seen: set[str] = set()
    out: list[str] = []
    for lst in lists:
        for item in lst or []:
            s = str(item or "").strip()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
    return out


def _write_private_json(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=2))
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def _pick_krea2_turbo_unet(discovered: dict[str, Any]) -> str:
    candidates = list(discovered.get("krea2_unets") or [])
    for c in candidates:
        if "turbo" in c.lower():
            return c
    return candidates[0] if candidates else ""


def _pick_best_edit_lora(slot: str, discovered: dict[str, Any], preferred_rank: str = "full") -> str:
    found = list((discovered.get("krea2_edit_loras") or {}).get(slot) or [])
    if not found:
        return ""
    rank = (preferred_rank or "full").lower()
    if rank == "r128":
        for f in found:
            if "_r128" in f.lower():
                return f
    elif rank == "r64":
        for f in found:
            if "_r64" in f.lower():
                return f
    elif rank == "full":
        for f in found:
            low = f.lower()
            if "_r128" not in low and "_r64" not in low and "_r32" not in low:
                return f
    return found[0]


def _synthesize_h3_image_stack(cfg: PipelineConfig, disc: dict[str, Any]) -> dict[str, Any]:
    """Build the default MiniMax H3 Image stack blueprint."""
    h3_img_cfg = getattr(cfg, "h3_image", None)
    h3_img_unet = (list(disc.get("h3_image_unets") or []) or [""])[0]
    h3_img_clip = _pick_existing(
        "",
        list(disc.get("h3_clips") or disc.get("text_encoders") or []),
        "minimax",
    )
    h3_img_vae = _pick_existing(
        "",
        list(disc.get("h3_image_vaes") or []),
        "minimax_h3_image_vae",
    )
    return {
        "id": DEFAULT_H3_IMAGE_STACK_ID,
        "name": "MiniMax H3 Image · T2I, I2I & Ref",
        "modality": "image",
        "adapter": "minimax_h3_image",
        "engine_badge": "Keystone + H3 Image",
        "builtin": True,
        "est_vram_gib": 18.5,
        "components": {
            "unet": h3_img_unet,
            "clip": h3_img_clip,
            "vae": h3_img_vae,
        },
        "loader": {
            "unet_weight_dtype": cfg.comfy.unet_weight_dtype,
            "compute_dtype": cfg.comfy.compute_dtype,
            "clip_device": cfg.comfy.clip_device,
            "enable_fp16_accumulation": bool(cfg.comfy.enable_fp16_accumulation),
        },
        "defaults": {
            "mode": str(getattr(h3_img_cfg, "mode", "H3_IMG_T2I") or "H3_IMG_T2I"),
            "steps": int(getattr(h3_img_cfg, "steps", 6) or 6),
            "cfg": 1.0,
            "megapixels": float(getattr(h3_img_cfg, "megapixels", 4.0) or 4.0),
            "aspect_ratio": str(getattr(h3_img_cfg, "aspect_ratio", "2:3") or "2:3"),
            "batch_size": int(getattr(h3_img_cfg, "batch_size", 1) or 1),
            "sampler_name": normalize_sampler_name(getattr(h3_img_cfg, "sampler_name", "euler"), "minimax_h3_image"),
            "scheduler": normalize_scheduler_name(getattr(h3_img_cfg, "scheduler", "simple"), "minimax_h3_image"),
            "denoise": float(getattr(h3_img_cfg, "denoise", 0.75) or 0.75),
            "anchor_ref_latents": bool(getattr(h3_img_cfg, "anchor_ref_latents", True)),
            "match_source_size": bool(getattr(h3_img_cfg, "match_source_size", False)),
        },
    }


def _synthesize_moss_image_stack(cfg: PipelineConfig, disc: dict[str, Any]) -> dict[str, Any]:
    """Build the default MOSS Image (DMD2 Turbo) stack blueprint."""
    moss_cfg = getattr(cfg, "moss_image", None)
    moss_unet = (list(disc.get("moss_unets") or []) or ["Dirty-MossV3-CONVROT8.safetensors"])[0]
    moss_clip = (list(disc.get("moss_clips") or []) or ["qwen3.5_9b_int8_convrot.safetensors"])[0]
    moss_vae = (list(disc.get("moss_vaes") or []) or ["flux2-vae_small.safetensors"])[0]
    return {
        "id": DEFAULT_MOSS_IMAGE_STACK_ID,
        "name": "MOSS Image (Turbo)",
        "modality": "image",
        "adapter": "moss_image",
        "engine_badge": "ComfyUI native · DMD2 Turbo",
        "builtin": True,
        "est_vram_gib": 16.0,
        "components": {
            "unet": moss_unet,
            "clip": moss_clip,
            "vae": moss_vae,
        },
        "loader": {
            "unet_weight_dtype": "default",
            "compute_dtype": "bf16",
            "clip_device": "default",
            "enable_fp16_accumulation": True,
        },
        "defaults": {
            "mode": "MOSS_T2I",
            "steps": int(getattr(moss_cfg, "steps", 8) or 8),
            "cfg": 1.0,
            "megapixels": float(getattr(moss_cfg, "megapixels", 1.0) or 1.0),
            "aspect_ratio": str(getattr(moss_cfg, "aspect_ratio", "2:3") or "2:3"),
            "batch_size": int(getattr(moss_cfg, "batch_size", 1) or 1),
            "sampler_name": normalize_sampler_name(getattr(moss_cfg, "sampler_name", "lcm"), "moss_image"),
            "scheduler": normalize_scheduler_name(getattr(moss_cfg, "scheduler", "simple"), "moss_image"),
            "denoise": 1.0,
            "shift": 4.4817,
            "loras": (
                [{"on": True, "lora": "moss_image_base_dmd2_v2_bf16.safetensors", "strength": 1.0}]
                if "moss_image_base_dmd2_v2_bf16.safetensors" in (disc.get("loras") or [])
                else []
            ),
        },
    }


def synthesize_default_stacks(cfg: PipelineConfig, discovered: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Build initial Video (MiniMax H3) + Image (Krea 2 Turbo + MiniMax H3 Image) stacks."""
    disc = discovered or cfg.discovered_models or {}
    preferred_rank = getattr(cfg.krea2, "preferred_lora_rank", "full")

    h3_stack: dict[str, Any] = {
        "id": DEFAULT_H3_STACK_ID,
        "name": "MiniMax H3 · Video + Audio",
        "modality": "video",
        "adapter": "minimax_h3",
        "engine_badge": "Keystone + H3",
        "builtin": True,
        "est_vram_gib": 18.5,
        "components": {
            "unet": cfg.comfy.default_unet or _pick_existing("", list(disc.get("h3_unets") or []), "h3"),
            "clip": cfg.comfy.default_clip or _pick_existing("", list(disc.get("text_encoders") or []), "minimax"),
            "video_vae": cfg.comfy.default_video_vae or _pick_existing("", list(disc.get("video_vaes") or []), "sol_vae"),
            "audio_vae": cfg.comfy.default_audio_vae or _pick_existing("", list(disc.get("audio_vaes") or []), "audio_vae"),
        },
        "loader": {
            "unet_weight_dtype": cfg.comfy.unet_weight_dtype,
            "compute_dtype": cfg.comfy.compute_dtype,
            "clip_device": cfg.comfy.clip_device,
            "enable_fp16_accumulation": bool(cfg.comfy.enable_fp16_accumulation),
        },
        "defaults": {
            "mode": cfg.generation.mode,
            "duration": float(cfg.generation.duration),
            "h3_snap_mode": cfg.generation.h3_snap_mode,
            "aspect_ratio": cfg.generation.aspect_ratio,
            "megapixels": float(cfg.cf3090.megapixels),
            "steps": int(cfg.generation.steps),
            "cfg": float(cfg.generation.cfg),
            "sampler_name": normalize_sampler_name(cfg.generation.sampler_name, "minimax_h3"),
            "scheduler": normalize_scheduler_name(cfg.generation.scheduler, "minimax_h3"),
        },
    }

    krea2_unet = _pick_krea2_turbo_unet(disc)
    krea2_clip = _pick_existing("", list(disc.get("krea2_clips") or []), "qwen3vl_4b")
    krea2_vae = _pick_existing("", list(disc.get("krea2_vaes") or []), "qwen_image_vae")
    krea2_stack: dict[str, Any] = {
        "id": DEFAULT_KREA2_STACK_ID,
        "name": "Krea 2 Turbo · T2I & Edit",
        "modality": "image",
        "adapter": "krea2_turbo_kredit",
        "engine_badge": "Keystone + Kredit V3",
        "builtin": True,
        "est_vram_gib": 16.5,
        "components": {
            "unet": krea2_unet,
            "clip": krea2_clip,
            "vae": krea2_vae,
            "edit_loras": {
                "identity_v2": _pick_best_edit_lora("identity_v2", disc, preferred_rank),
                "general_v2": _pick_best_edit_lora("general_v2", disc, preferred_rank),
                "identity_v1_2": _pick_best_edit_lora("identity_v1_2", disc, preferred_rank),
            },
        },
        "loader": {
            "unet_weight_dtype": "default",
            "compute_dtype": "bf16",
            "clip_device": "default",
            "enable_fp16_accumulation": True,
        },
        "edit_defaults": {
            "active_profile": "identity_v2_restage",
            "grounding_px": 768,
            "ref_boost": None,
            "profile_boosts": {
                "identity_v2_restage": 2.0,
                "identity_v2_facelock": 1.5,
                "general_v2": 4.0,
                "identity_v1_2": 4.0,
                "hybrid_v2": 2.5,
            },
            "ref_boost_first": 1.0,
            "fit_mode": "fit",
            "ref_position": "auto (recipe)",
            "ref_position_first": "auto (recipe)",
            "hybrid_strength": 0.6,
            "bypass_edit": False,
        },
        "defaults": {
            "steps": 8,
            "cfg": 1.0,
            "megapixels": float(getattr(cfg.krea2, "megapixels", 1.0) or 1.0),
            "aspect_ratio": str(getattr(cfg.krea2, "aspect_ratio", "2:3") or "2:3"),
            "batch_size": int(getattr(cfg.krea2, "batch_size", 1) or 1),
            "sampler_name": "euler",
            "scheduler": "simple",
        },
    }
    h3_image_stack = _synthesize_h3_image_stack(cfg, disc)
    moss_image_stack = _synthesize_moss_image_stack(cfg, disc)
    return [h3_stack, krea2_stack, h3_image_stack, moss_image_stack]


def _backfill_empty_slots(
    stacks: list[dict[str, Any]],
    cfg: PipelineConfig,
    discovered: dict[str, Any],
    *,
    repair_polluted: bool = False,
) -> bool:
    """Fill empty stack component slots when matching local files appear on disk.

    repair_polluted also swaps image weights out of video stacks; it runs only for stacks.json
    files older than STACKS_VERSION, so a model the user picks from the full list stays put.
    """
    changed = False
    preferred_rank = getattr(cfg.krea2, "preferred_lora_rank", "full")
    for st in stacks:
        comps = st.setdefault("components", {})
        if st.get("adapter") == "krea2_turbo_kredit":
            if not comps.get("unet"):
                cand = _pick_krea2_turbo_unet(discovered)
                if cand:
                    comps["unet"] = cand
                    changed = True
            if not comps.get("clip"):
                cand = _pick_existing("", list(discovered.get("krea2_clips") or []), "qwen3vl_4b")
                if cand:
                    comps["clip"] = cand
                    changed = True
            if not comps.get("vae"):
                cand = _pick_existing("", list(discovered.get("krea2_vaes") or []), "qwen_image_vae")
                if cand:
                    comps["vae"] = cand
                    changed = True
            eloras = comps.setdefault("edit_loras", {})
            unassigned = set(str(x) for x in (comps.get("edit_loras_unassigned") or []) if x)
            for slot in ("identity_v2", "general_v2", "identity_v1_2"):
                if slot in unassigned:
                    eloras[slot] = ""
                    continue
                if not eloras.get(slot):
                    cand = _pick_best_edit_lora(slot, discovered, preferred_rank)
                    if cand:
                        eloras[slot] = cand
                        changed = True
            ed = st.setdefault("edit_defaults", {})
            default_boosts = {
                "identity_v2_restage": 2.0,
                "identity_v2_facelock": 1.5,
                "general_v2": 4.0,
                "identity_v1_2": 4.0,
                "hybrid_v2": 2.5,
            }
            if "profile_boosts" not in ed or not isinstance(ed.get("profile_boosts"), dict):
                ed["profile_boosts"] = dict(default_boosts)
                if ed.get("ref_boost") == 2.0:
                    ed["ref_boost"] = None
                changed = True
            else:
                pb = ed["profile_boosts"]
                for pk, pv in default_boosts.items():
                    if pk not in pb:
                        pb[pk] = pv
                        changed = True
        elif st.get("adapter") == "minimax_h3_image":
            if not comps.get("unet"):
                cand = (list(discovered.get("h3_image_unets") or []) or [""])[0]
                if cand:
                    comps["unet"] = cand
                    changed = True
            if not comps.get("clip"):
                cand = _pick_existing("", list(discovered.get("h3_clips") or discovered.get("text_encoders") or []), "minimax")
                if cand:
                    comps["clip"] = cand
                    changed = True
            if not comps.get("vae"):
                cand = _pick_existing("", list(discovered.get("h3_image_vaes") or []), "minimax_h3_image_vae")
                if cand:
                    comps["vae"] = cand
                    changed = True
        elif st.get("adapter") == "moss_image":
            for slot, key in (("unet", "moss_unets"), ("clip", "moss_clips"), ("vae", "moss_vaes")):
                if not comps.get(slot):
                    cand = (list(discovered.get(key) or []) or [""])[0]
                    if cand:
                        comps[slot] = cand
                        changed = True
        elif st.get("adapter") == "minimax_h3":
            bad_video_unets = set(discovered.get("h3_image_unets") or []) | set(discovered.get("krea2_unets") or [])
            bad_video_clips = set(discovered.get("krea2_clips") or [])
            bad_video_vaes = (
                set(discovered.get("h3_image_vaes") or [])
                | set(discovered.get("krea2_vaes") or [])
                | set(discovered.get("audio_vaes") or [])
            )
            bad_audio_vaes = (
                set(discovered.get("h3_image_vaes") or [])
                | set(discovered.get("krea2_vaes") or [])
                | set(discovered.get("video_vaes") or [])
            )

            def _is_polluted_video_unet(val: str) -> bool:
                low = val.lower()
                return bool(
                    val in bad_video_unets
                    or any(k in low for k in ("h3_image", "h3-image", "h3image", "krea"))
                )

            def _is_polluted_video_vae(val: str) -> bool:
                low = val.lower()
                return bool(
                    val in bad_video_vaes
                    or any(k in low for k in ("h3_image", "h3-image", "qwen_image_vae", "audio_vae"))
                )

            def _is_polluted_audio_vae(val: str) -> bool:
                low = val.lower()
                return bool(
                    val in bad_audio_vaes
                    or any(k in low for k in ("h3_image", "h3-image", "qwen_image_vae", "sol_vae"))
                )

            cur_unet = str(comps.get("unet") or "")
            if not cur_unet or (repair_polluted and _is_polluted_video_unet(cur_unet)):
                repl_unet = cfg.comfy.default_unet or (list(discovered.get("h3_unets") or []) or [""])[0]
                if repl_unet and repl_unet != cur_unet:
                    comps["unet"] = repl_unet
                    changed = True
                elif cur_unet:
                    comps["unet"] = ""
                    changed = True

            cur_clip = str(comps.get("clip") or "")
            if not cur_clip or (repair_polluted and cur_clip in bad_video_clips):
                repl_clip = cfg.comfy.default_clip or (list(discovered.get("h3_clips") or []) or [""])[0]
                if repl_clip and repl_clip != cur_clip:
                    comps["clip"] = repl_clip
                    changed = True
                elif cur_clip:
                    comps["clip"] = ""
                    changed = True

            cur_vvae = str(comps.get("video_vae") or "")
            if not cur_vvae or (repair_polluted and _is_polluted_video_vae(cur_vvae)):
                repl_vvae = cfg.comfy.default_video_vae or (list(discovered.get("video_vaes") or []) or [""])[0]
                if repl_vvae and repl_vvae != cur_vvae:
                    comps["video_vae"] = repl_vvae
                    changed = True
                elif cur_vvae:
                    comps["video_vae"] = ""
                    changed = True

            cur_avae = str(comps.get("audio_vae") or "")
            if not cur_avae or (repair_polluted and _is_polluted_audio_vae(cur_avae)):
                repl_avae = cfg.comfy.default_audio_vae or (list(discovered.get("audio_vaes") or []) or [""])[0]
                if repl_avae and repl_avae != cur_avae:
                    comps["audio_vae"] = repl_avae
                    changed = True
                elif cur_avae:
                    comps["audio_vae"] = ""
                    changed = True
    return changed


def load_stacks(cfg: PipelineConfig, discovered: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Load stacks from stacks.json, auto-migrating from config.json and adding v2 H3 Image stack."""
    disc = discovered or cfg.discovered_models or {}
    path = stacks_file_path(cfg)
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            items = raw.get("stacks") if isinstance(raw, dict) else raw
            version = int(raw.get("version", 1)) if isinstance(raw, dict) else 1
            if isinstance(items, list) and items:
                stacks = [dict(s) for s in items if isinstance(s, dict) and s.get("id")]
                if stacks:
                    dirty = False
                    if version < 2 and not any(s.get("adapter") == "minimax_h3_image" for s in stacks):
                        stacks.append(_synthesize_h3_image_stack(cfg, disc))
                        dirty = True
                    if not any(s.get("adapter") == "moss_image" for s in stacks):
                        stacks.append(_synthesize_moss_image_stack(cfg, disc))
                        dirty = True
                    if _backfill_empty_slots(stacks, cfg, disc, repair_polluted=version < STACKS_VERSION):
                        dirty = True
                    if dirty or version < STACKS_VERSION:
                        save_stacks(cfg, stacks)
                    return stacks
        except (OSError, json.JSONDecodeError):
            pass

    stacks = synthesize_default_stacks(cfg, disc)
    save_stacks(cfg, stacks)
    return stacks


def save_stacks(cfg: PipelineConfig, stacks: list[dict[str, Any]]) -> Path:
    payload = {
        "version": STACKS_VERSION,
        "updated_at": time.time(),
        "stacks": stacks,
    }
    return _write_private_json(stacks_file_path(cfg), payload)


def get_stack(stacks: list[dict[str, Any]], stack_id: str | None) -> dict[str, Any] | None:
    if not stack_id:
        return None
    for st in stacks:
        if st.get("id") == stack_id:
            return st
    return None


def get_active_stack(cfg: PipelineConfig, stacks: list[dict[str, Any]], modality: str | None = None) -> dict[str, Any] | None:
    mod = (modality or cfg.active_modality or "video").lower()
    target_id = cfg.active_image_stack_id if mod == "image" else cfg.active_video_stack_id
    found = get_stack(stacks, target_id)
    if found and found.get("modality") == mod:
        return found
    for st in stacks:
        if st.get("modality") == mod:
            return st
    return stacks[0] if stacks else None


def _sync_edit_lora_unassigned(
    stack: dict[str, Any],
    existing: dict[str, Any] | None = None,
    *,
    mark_empty_as_unassigned: bool = False,
) -> dict[str, Any]:
    """Maintain components.edit_loras_unassigned when slots are explicitly cleared or assigned."""
    out = dict(stack)
    if out.get("adapter") != "krea2_turbo_kredit":
        return out
    comps = dict(out.get("components") or {})
    eloras = dict(comps.get("edit_loras") or {})
    prev_eloras = ((existing or {}).get("components") or {}).get("edit_loras") or {}
    unassigned = set(str(x) for x in (comps.get("edit_loras_unassigned") or []) if x)
    for slot in ("identity_v2", "general_v2", "identity_v1_2"):
        cur = str(eloras.get(slot) or "").strip()
        prev = str(prev_eloras.get(slot) or "").strip()
        if cur:
            unassigned.discard(slot)
        elif prev or mark_empty_as_unassigned:
            unassigned.add(slot)
    if unassigned:
        comps["edit_loras_unassigned"] = sorted(unassigned)
    else:
        comps.pop("edit_loras_unassigned", None)
    out["components"] = comps
    return out


def upsert_stack(
    cfg: PipelineConfig,
    stacks: list[dict[str, Any]],
    stack: dict[str, Any],
    *,
    mark_empty_edit_loras_unassigned: bool = False,
) -> list[dict[str, Any]]:
    sid = str(stack.get("id") or "").strip()
    if not sid:
        raise ValueError("Stack 'id' is required.")
    out = [dict(s) for s in stacks]
    for idx, existing in enumerate(out):
        if existing.get("id") == sid:
            out[idx] = _sync_edit_lora_unassigned(
                dict(stack), existing, mark_empty_as_unassigned=mark_empty_edit_loras_unassigned
            )
            save_stacks(cfg, out)
            return out
    out.append(
        _sync_edit_lora_unassigned(
            dict(stack), None, mark_empty_as_unassigned=mark_empty_edit_loras_unassigned
        )
    )
    save_stacks(cfg, out)
    return out


def delete_stack(cfg: PipelineConfig, stacks: list[dict[str, Any]], stack_id: str) -> tuple[list[dict[str, Any]], bool]:
    out = [dict(s) for s in stacks if s.get("id") != stack_id]
    deleted = len(out) != len(stacks)
    if deleted:
        save_stacks(cfg, out)
    return out, deleted


def _resolve_edit_lora_filename(
    configured: str,
    slot: str,
    discovered: dict[str, Any],
    *,
    unassigned: bool = False,
) -> tuple[str, bool]:
    all_loras = set(discovered.get("loras") or [])
    if unassigned:
        return configured or _EDIT_LORA_DEFAULTS.get(slot, ""), False
    if configured:
        return configured, (configured in all_loras)
    matched = list((discovered.get("krea2_edit_loras") or {}).get(slot) or [])
    if matched:
        return matched[0], True
    return _EDIT_LORA_DEFAULTS.get(slot, ""), False


def evaluate_stack_readiness(stack: dict[str, Any], discovered: dict[str, Any]) -> dict[str, Any]:
    """Compute live component presence, missing items, and edit LoRA availability."""
    comps = stack.get("components") or {}
    adapter = stack.get("adapter") or ""
    all_unets = set(discovered.get("all_unets") or [])
    all_clips = set(discovered.get("text_encoders") or [])
    all_vaes = set(discovered.get("vaes") or [])

    missing: list[dict[str, Any]] = []
    if adapter == "krea2_turbo_kredit":
        unet = str(comps.get("unet") or "")
        clip = str(comps.get("clip") or "")
        vae = str(comps.get("vae") or "")
        if not unet or unet not in all_unets:
            missing.append({"slot": "unet", "label": "Krea 2 Turbo UNET", "filename": unet, "recipe_id": "krea2_turbo_fp8"})
        if not clip or clip not in all_clips:
            missing.append({"slot": "clip", "label": "Qwen3-VL 4B CLIP", "filename": clip, "recipe_id": "krea2_turbo_fp8"})
        if not vae or vae not in all_vaes:
            missing.append({"slot": "vae", "label": "Qwen Image VAE", "filename": vae, "recipe_id": "krea2_turbo_fp8"})

        edit_loras_cfg = comps.get("edit_loras") or {}
        unassigned_set = set(str(x) for x in (comps.get("edit_loras_unassigned") or []) if x)
        edit_lora_status: dict[str, dict[str, Any]] = {}
        missing_loras: list[dict[str, Any]] = []
        for slot in ("identity_v2", "general_v2", "identity_v1_2"):
            is_unassigned = slot in unassigned_set
            fname, present = _resolve_edit_lora_filename(
                str(edit_loras_cfg.get(slot) or ""),
                slot,
                discovered,
                unassigned=is_unassigned,
            )
            info = {
                "slot": slot,
                "filename": fname,
                "present": present,
                "unassigned": is_unassigned,
                "recipe_id": _EDIT_LORA_RECIPES[slot],
            }
            edit_lora_status[slot] = info
            if not present:
                missing_loras.append(info)

        core_ready = len(missing) == 0
        return {
            "ready": core_ready,
            "edit_ready": core_ready and any(v["present"] for v in edit_lora_status.values()),
            "missing": missing,
            "missing_loras": missing_loras,
            "edit_lora_status": edit_lora_status,
            "est_vram_gib": float(stack.get("est_vram_gib") or 16.5),
        }

    if adapter == "minimax_h3_image":
        unet = str(comps.get("unet") or "")
        clip = str(comps.get("clip") or "")
        vae = str(comps.get("vae") or "")
        if not unet or unet not in all_unets:
            missing.append({"slot": "unet", "label": "MiniMax H3 Image UNET", "filename": unet, "recipe_id": "minimax_h3_image_w4a8"})
        if not clip or clip not in all_clips:
            missing.append({"slot": "clip", "label": "MiniMax H3 Qwen3-VL CLIP", "filename": clip, "recipe_id": "minimax_h3_image_w4a8"})
        if not vae or vae not in all_vaes:
            missing.append({"slot": "vae", "label": "MiniMax H3 Image VAE", "filename": vae, "recipe_id": "minimax_h3_image_w4a8"})
        core_ready = len(missing) == 0
        return {
            "ready": core_ready,
            "edit_ready": core_ready,
            "missing": missing,
            "missing_loras": [],
            "edit_lora_status": {},
            "est_vram_gib": float(stack.get("est_vram_gib") or 18.5),
        }

    if adapter == "moss_image":
        unet = str(comps.get("unet") or "")
        clip = str(comps.get("clip") or "")
        vae = str(comps.get("vae") or "")
        if not unet or unet not in all_unets:
            missing.append({"slot": "unet", "label": "MOSS Image UNET", "filename": unet, "recipe_id": "moss_image_turbo_int8"})
        if not clip or clip not in all_clips:
            missing.append({"slot": "clip", "label": "MOSS Qwen3.5 9B CLIP", "filename": clip, "recipe_id": "moss_image_turbo_int8"})
        if not vae or vae not in all_vaes:
            missing.append({"slot": "vae", "label": "FLUX.2 Small VAE", "filename": vae, "recipe_id": "moss_image_turbo_int8"})
        core_ready = len(missing) == 0
        return {
            "ready": core_ready,
            "edit_ready": core_ready,
            "missing": missing,
            "missing_loras": [],
            "edit_lora_status": {},
            "est_vram_gib": float(stack.get("est_vram_gib") or 16.0),
        }

    # MiniMax H3 video stack
    unet = str(comps.get("unet") or "")
    clip = str(comps.get("clip") or "")
    vvae = str(comps.get("video_vae") or "")
    avae = str(comps.get("audio_vae") or "")
    if not unet or unet not in all_unets:
        missing.append({"slot": "unet", "label": "MiniMax H3 UNET", "filename": unet, "recipe_id": "minimax_h3_core"})
    if not clip or clip not in all_clips:
        missing.append({"slot": "clip", "label": "MiniMax H3 CLIP", "filename": clip, "recipe_id": "minimax_h3_core"})
    if not vvae or vvae not in all_vaes:
        missing.append({"slot": "video_vae", "label": "Video VAE", "filename": vvae, "recipe_id": "minimax_h3_core"})
    if not avae or avae not in all_vaes:
        missing.append({"slot": "audio_vae", "label": "Audio VAE", "filename": avae, "recipe_id": "minimax_h3_core"})

    return {
        "ready": len(missing) == 0,
        "edit_ready": len(missing) == 0,
        "missing": missing,
        "missing_loras": [],
        "edit_lora_status": {},
        "est_vram_gib": float(stack.get("est_vram_gib") or 18.5),
    }


def _combo_options_from_object_info(
    object_info: dict[str, Any] | None,
    node_name: str,
    input_name: str,
    fallback: list[str],
) -> list[str]:
    if not object_info or node_name not in object_info:
        return list(fallback)
    inp = object_info[node_name].get("input") or {}
    spec = (inp.get("required") or {}).get(input_name) or (inp.get("optional") or {}).get(input_name)
    if isinstance(spec, (list, tuple)) and spec and isinstance(spec[0], list):
        return [str(x) for x in spec[0]]
    return list(fallback)


def build_stack_override_schema(
    stack: dict[str, Any],
    discovered: dict[str, Any],
    object_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return Stack Overrides fields: every model file per slot (name matches first) and loader dtypes from /object_info."""
    adapter = stack.get("adapter") or "minimax_h3"
    weight_dtypes = _combo_options_from_object_info(
        object_info,
        "KeystoneDiffusionModelLoader",
        "weight_dtype",
        ["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2", "fp16", "bf16", "fp32"],
    )
    compute_dtypes = _combo_options_from_object_info(
        object_info,
        "KeystoneDiffusionModelLoader",
        "compute_dtype",
        ["default", "fp16", "bf16", "fp32"],
    )

    def model_field(slot: str, label: str) -> dict[str, Any]:
        suggested, options = stack_slot_options(adapter, slot, discovered)
        if slot.startswith("edit_loras."):
            options = [""] + options
        return {
            "key": f"components.{slot}",
            "label": label,
            "type": "select",
            "options": options,
            "suggested": suggested,
            "noun": _SLOT_SOURCES[slot]["noun"],
        }

    loader_fields: list[dict[str, Any]] = [
        {"key": "loader.unet_weight_dtype", "label": "UNET Dtype", "type": "select", "options": weight_dtypes},
        {"key": "loader.compute_dtype", "label": "Compute Dtype", "type": "select", "options": compute_dtypes},
        {"key": "loader.clip_device", "label": "CLIP Device", "type": "select", "options": ["default", "cpu"]},
        {"key": "loader.enable_fp16_accumulation", "label": "FP16 Accumulation", "type": "checkbox"},
    ]

    if adapter == "krea2_turbo_kredit":
        return {
            "stack_id": stack.get("id"),
            "adapter": adapter,
            "modality": "image",
            "cfg_locked": 1.0,
            "fields": [
                model_field("unet", "UNET (Krea 2 Turbo)"),
                model_field("clip", "CLIP (Qwen3-VL 4B)"),
                model_field("vae", "VAE (Qwen Image)"),
                *loader_fields,
                model_field("edit_loras.identity_v2", "Identity V2 LoRA"),
                model_field("edit_loras.general_v2", "General Edit V2 LoRA"),
                model_field("edit_loras.identity_v1_2", "Identity V1.2 LoRA"),
            ],
        }

    if adapter == "minimax_h3_image":
        return {
            "stack_id": stack.get("id"),
            "adapter": adapter,
            "modality": "image",
            "cfg_locked": 1.0,
            "fields": [
                model_field("unet", "UNET (MiniMax H3 Image / Video)"),
                model_field("clip", "CLIP (MiniMax Qwen3-VL)"),
                model_field("vae", "VAE (MiniMax H3 Image / Video)"),
                *loader_fields,
            ],
        }

    if adapter == "moss_image":
        return {
            "stack_id": stack.get("id"),
            "adapter": adapter,
            "modality": "image",
            "cfg_locked": 1.0,
            "fields": [
                model_field("unet", "UNET (MOSS Image)"),
                model_field("clip", "CLIP (Qwen3.5 9B · moss_image)"),
                model_field("vae", "VAE (FLUX.2 Small)"),
                *loader_fields,
            ],
        }

    # MiniMax H3 video schema
    return {
        "stack_id": stack.get("id"),
        "adapter": adapter,
        "modality": "video",
        "fields": [
            model_field("unet", "UNET"),
            model_field("clip", "CLIP"),
            model_field("video_vae", "Video VAE"),
            model_field("audio_vae", "Audio VAE"),
            *loader_fields,
        ],
    }


def bind_downloaded_asset_to_stacks(
    cfg: PipelineConfig,
    stacks: list[dict[str, Any]],
    *,
    filename: str,
    subdir: str,
    stack_id: str | None = None,
    slot: str | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Auto-wire a newly downloaded weight or Edit LoRA into matching stacks."""
    out = [dict(s) for s in stacks]
    changed = False
    low = Path(filename).name.lower()

    for st in out:
        if stack_id and st.get("id") != stack_id:
            continue
        comps = st.setdefault("components", {})
        adapter = st.get("adapter") or ""

        if slot and slot.startswith("edit_loras.") and adapter == "krea2_turbo_kredit":
            sub_slot = slot.split(".", 1)[1]
            eloras = comps.setdefault("edit_loras", {})
            eloras[sub_slot] = filename
            unassigned = [s for s in (comps.get("edit_loras_unassigned") or []) if s != sub_slot]
            if unassigned:
                comps["edit_loras_unassigned"] = unassigned
            else:
                comps.pop("edit_loras_unassigned", None)
            changed = True
            continue

        if slot and adapter:
            comps[slot] = filename
            changed = True
            continue

        # Heuristic auto-bind when no explicit slot given
        if adapter == "krea2_turbo_kredit":
            if subdir == "diffusion_models" and "krea" in low and ("turbo" in low or not comps.get("unet")):
                comps["unet"] = filename
                changed = True
            elif subdir == "text_encoders" and ("qwen3vl_4b" in low or "krea2" in low):
                comps["clip"] = filename
                changed = True
            elif subdir == "vae" and ("qwen_image_vae" in low or "krea2" in low):
                comps["vae"] = filename
                changed = True
            elif subdir == "loras":
                eloras = comps.setdefault("edit_loras", {})
                matched_slot = ""
                if "identity_edit_v2" in low:
                    matched_slot = "identity_v2"
                elif "general_edit_v2" in low:
                    matched_slot = "general_v2"
                elif "identity_edit_v1_2" in low or "identity_edit_v1.2" in low:
                    matched_slot = "identity_v1_2"
                if matched_slot:
                    eloras[matched_slot] = filename
                    unassigned = [s for s in (comps.get("edit_loras_unassigned") or []) if s != matched_slot]
                    if unassigned:
                        comps["edit_loras_unassigned"] = unassigned
                    else:
                        comps.pop("edit_loras_unassigned", None)
                    changed = True
        elif adapter == "minimax_h3_image":
            if subdir == "diffusion_models" and ("h3_image" in low or "h3-image" in low or "h3image" in low):
                comps["unet"] = filename
                changed = True
            elif subdir == "text_encoders" and ("minimax_h3" in low or "qwen3vl_32b" in low or "qwen3.8" in low):
                comps["clip"] = filename
                changed = True
            elif subdir == "vae" and ("h3_image" in low or "h3-image" in low or ("minimax" in low and "image" in low)):
                comps["vae"] = filename
                changed = True

    if changed:
        save_stacks(cfg, out)
    return out, changed
