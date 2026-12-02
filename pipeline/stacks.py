"""Modality-aware Model Stack blueprints, legacy config migration, readiness & schema introspection."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from .config import PipelineConfig, _pick_existing

DEFAULT_H3_STACK_ID = "minimax_h3_default"
DEFAULT_KREA2_STACK_ID = "krea2_turbo_studio"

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


def stacks_file_path(cfg: PipelineConfig) -> Path:
    return Path(cfg.state_dir).expanduser() / "stacks.json"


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


def synthesize_default_stacks(cfg: PipelineConfig, discovered: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Build initial Video (MiniMax H3) + Image (Krea 2 Turbo) stacks from config & disk."""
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
            "sampler_name": cfg.generation.sampler_name,
            "scheduler": cfg.generation.scheduler,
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
            "ref_boost": 2.0,
            "ref_boost_first": 1.0,
            "fit_mode": "fit",
            "ref_position": "auto (recipe)",
            "ref_position_first": "auto (recipe)",
            "hybrid_strength": 0.6,
            "bypass_edit": False,
        },
        "defaults": {
            "steps": int(getattr(cfg.krea2, "steps", 8) or 8),
            "cfg": 1.0,
            "megapixels": float(getattr(cfg.krea2, "megapixels", 1.0) or 1.0),
            "aspect_ratio": str(getattr(cfg.krea2, "aspect_ratio", "16:9") or "16:9"),
            "batch_size": int(getattr(cfg.krea2, "batch_size", 1) or 1),
            "sampler_name": str(getattr(cfg.krea2, "sampler_name", "euler") or "euler"),
            "scheduler": str(getattr(cfg.krea2, "scheduler", "simple") or "simple"),
        },
    }
    return [h3_stack, krea2_stack]


def _backfill_empty_slots(stacks: list[dict[str, Any]], cfg: PipelineConfig, discovered: dict[str, Any]) -> bool:
    """Fill empty stack component slots when matching local files appear on disk."""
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
            for slot in ("identity_v2", "general_v2", "identity_v1_2"):
                if not eloras.get(slot):
                    cand = _pick_best_edit_lora(slot, discovered, preferred_rank)
                    if cand:
                        eloras[slot] = cand
                        changed = True
        elif st.get("adapter") == "minimax_h3":
            if not comps.get("unet") and cfg.comfy.default_unet:
                comps["unet"] = cfg.comfy.default_unet
                changed = True
            if not comps.get("clip") and cfg.comfy.default_clip:
                comps["clip"] = cfg.comfy.default_clip
                changed = True
            if not comps.get("video_vae") and cfg.comfy.default_video_vae:
                comps["video_vae"] = cfg.comfy.default_video_vae
                changed = True
            if not comps.get("audio_vae") and cfg.comfy.default_audio_vae:
                comps["audio_vae"] = cfg.comfy.default_audio_vae
                changed = True
    return changed


def load_stacks(cfg: PipelineConfig, discovered: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Load stacks from stacks.json, auto-migrating from config.json on first boot."""
    disc = discovered or cfg.discovered_models or {}
    path = stacks_file_path(cfg)
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            items = raw.get("stacks") if isinstance(raw, dict) else raw
            if isinstance(items, list) and items:
                stacks = [dict(s) for s in items if isinstance(s, dict) and s.get("id")]
                if stacks:
                    if _backfill_empty_slots(stacks, cfg, disc):
                        save_stacks(cfg, stacks)
                    return stacks
        except (OSError, json.JSONDecodeError):
            pass

    stacks = synthesize_default_stacks(cfg, disc)
    save_stacks(cfg, stacks)
    return stacks


def save_stacks(cfg: PipelineConfig, stacks: list[dict[str, Any]]) -> Path:
    payload = {
        "version": 1,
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


def upsert_stack(cfg: PipelineConfig, stacks: list[dict[str, Any]], stack: dict[str, Any]) -> list[dict[str, Any]]:
    sid = str(stack.get("id") or "").strip()
    if not sid:
        raise ValueError("Stack 'id' is required.")
    out = [dict(s) for s in stacks]
    for idx, existing in enumerate(out):
        if existing.get("id") == sid:
            out[idx] = dict(stack)
            save_stacks(cfg, out)
            return out
    out.append(dict(stack))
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
) -> tuple[str, bool]:
    all_loras = set(discovered.get("loras") or [])
    if configured and configured in all_loras:
        return configured, True
    matched = list((discovered.get("krea2_edit_loras") or {}).get(slot) or [])
    if matched:
        return matched[0], True
    return configured or _EDIT_LORA_DEFAULTS.get(slot, ""), False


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
        edit_lora_status: dict[str, dict[str, Any]] = {}
        missing_loras: list[dict[str, Any]] = []
        for slot in ("identity_v2", "general_v2", "identity_v1_2"):
            fname, present = _resolve_edit_lora_filename(str(edit_loras_cfg.get(slot) or ""), slot, discovered)
            info = {
                "slot": slot,
                "filename": fname,
                "present": present,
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
    """Return dynamic Stack Overrides fields filtered by adapter and ComfyUI /object_info."""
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

    if adapter == "krea2_turbo_kredit":
        ref_positions = _combo_options_from_object_info(
            object_info,
            "KeystoneKrea2EditOptions",
            "ref_position",
            ["auto (recipe)", "aligned (trained)", "beside (right of target)", "bag of features"],
        )
        fit_modes = _combo_options_from_object_info(
            object_info,
            "KeystoneKrea2EditOptions",
            "fit_mode",
            ["fit", "crop (legacy)"],
        )
        unets = list(discovered.get("krea2_unets") or discovered.get("all_unets") or [])
        clips = list(discovered.get("krea2_clips") or discovered.get("text_encoders") or [])
        vaes = list(discovered.get("krea2_vaes") or discovered.get("vaes") or [])
        loras = list(discovered.get("loras") or [])
        return {
            "stack_id": stack.get("id"),
            "adapter": adapter,
            "modality": "image",
            "cfg_locked": 1.0,
            "fields": [
                {"key": "components.unet", "label": "UNET (Krea 2 Turbo)", "type": "select", "options": unets},
                {"key": "components.clip", "label": "CLIP (Qwen3-VL 4B)", "type": "select", "options": clips},
                {"key": "components.vae", "label": "VAE (Qwen Image)", "type": "select", "options": vaes},
                {"key": "loader.unet_weight_dtype", "label": "UNET Dtype", "type": "select", "options": weight_dtypes},
                {"key": "loader.compute_dtype", "label": "Compute Dtype", "type": "select", "options": compute_dtypes},
                {"key": "loader.clip_device", "label": "CLIP Device", "type": "select", "options": ["default", "cpu"]},
                {"key": "loader.enable_fp16_accumulation", "label": "FP16 Accumulation", "type": "checkbox"},
                {
                    "key": "edit_defaults.active_profile",
                    "label": "Edit LoRA Profile",
                    "type": "select",
                    "options": [
                        "identity_v2_restage",
                        "identity_v2_facelock",
                        "general_v2",
                        "identity_v1_2",
                        "hybrid_v2",
                    ],
                },
                {"key": "components.edit_loras.identity_v2", "label": "Identity V2 LoRA", "type": "select", "options": [""] + loras},
                {"key": "components.edit_loras.general_v2", "label": "General Edit V2 LoRA", "type": "select", "options": [""] + loras},
                {"key": "components.edit_loras.identity_v1_2", "label": "Identity V1.2 LoRA", "type": "select", "options": [""] + loras},
                {"key": "edit_defaults.grounding_px", "label": "Grounding px", "type": "number", "min": 0, "max": 2048, "step": 64},
                {"key": "edit_defaults.ref_boost", "label": "Ref Boost", "type": "number", "min": 0.0, "max": 10.0, "step": 0.1},
                {"key": "edit_defaults.ref_boost_first", "label": "Ref Boost First", "type": "number", "min": 0.0, "max": 10.0, "step": 0.1},
                {"key": "edit_defaults.fit_mode", "label": "Fit Mode", "type": "select", "options": fit_modes},
                {"key": "edit_defaults.ref_position", "label": "Ref Position (Last)", "type": "select", "options": ref_positions},
                {"key": "edit_defaults.ref_position_first", "label": "Ref Position (First)", "type": "select", "options": ref_positions},
                {"key": "edit_defaults.hybrid_strength", "label": "Hybrid LoRA Strength", "type": "number", "min": 0.1, "max": 0.75, "step": 0.05},
            ],
        }

    # MiniMax H3 video schema
    return {
        "stack_id": stack.get("id"),
        "adapter": adapter,
        "modality": "video",
        "fields": [
            {"key": "defaults.mode", "label": "Mode", "type": "select", "options": ["REF2VA", "I2VA", "T2VA", "V2V_GUIDE"]},
            {"key": "components.unet", "label": "UNET", "type": "select", "options": list(discovered.get("h3_unets") or discovered.get("all_unets") or [])},
            {"key": "components.clip", "label": "CLIP", "type": "select", "options": list(discovered.get("text_encoders") or [])},
            {"key": "components.video_vae", "label": "Video VAE", "type": "select", "options": list(discovered.get("video_vaes") or [])},
            {"key": "components.audio_vae", "label": "Audio VAE", "type": "select", "options": list(discovered.get("audio_vaes") or [])},
            {"key": "loader.unet_weight_dtype", "label": "UNET Dtype", "type": "select", "options": weight_dtypes},
            {"key": "loader.compute_dtype", "label": "Compute Dtype", "type": "select", "options": compute_dtypes},
            {"key": "loader.clip_device", "label": "CLIP Device", "type": "select", "options": ["default", "cpu"]},
            {"key": "loader.enable_fp16_accumulation", "label": "FP16 Accumulation", "type": "checkbox"},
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
                if "identity_edit_v2" in low:
                    eloras["identity_v2"] = filename
                    changed = True
                elif "general_edit_v2" in low:
                    eloras["general_v2"] = filename
                    changed = True
                elif "identity_edit_v1_2" in low or "identity_edit_v1.2" in low:
                    eloras["identity_v1_2"] = filename
                    changed = True

    if changed:
        save_stacks(cfg, out)
    return out, changed
