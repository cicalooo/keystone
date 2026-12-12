"""ComfyUI graph that compiles a Reference Cluster subject into a saved RefMod."""
from __future__ import annotations

from typing import Any

from .reference_cluster import H3_LIMITS, enabled_members, normalize_refmod_settings

CONCEPT_BY_CATEGORY = {
    "person": "identity",
    "character": "identity",
    "creature": "identity",
    "object": "generic",
    "vehicle": "generic",
    "place": "background",
    "style": "style",
    "concept": "generic",
    "voice": "voice",
    "other": "generic",
}


def refmod_name(subject_id: str) -> str:
    """RefMod name (relative to Keystone's refmods folder) for a subject."""
    return f"keystone/{subject_id}"


def build_refmod_workflow(
    subject: dict[str, Any],
    staged: dict[str, str],
    *,
    video_vae: str,
    audio_vae: str,
    settings: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Graph: loaders for each enabled member -> KeystoneRefModCreate (an output node).

    ``staged`` maps member id -> ComfyUI input-relative file name.
    """
    cfg = normalize_refmod_settings(settings)
    nodes: dict[str, dict[str, Any]] = {}

    def add(class_type: str, inputs: dict[str, Any], title: str) -> str:
        nid = str(len(nodes) + 1)
        nodes[nid] = {"class_type": class_type, "inputs": inputs, "_meta": {"title": title}}
        return nid

    # Subjects hold at most one render's worth of media (H3_LIMITS), so every enabled
    # member is compiled and the labels assigned at render time match the bundle.
    images = enabled_members(subject, ("image",))
    videos = enabled_members(subject, ("video",))
    audios = enabled_members(subject, ("audio",))
    for kind, items in (("image", images), ("video", videos), ("audio", audios)):
        if len(items) > H3_LIMITS[kind]:
            raise ValueError(f"A subject compiles at most {H3_LIMITS[kind]} enabled {kind} members.")
    if not (images or videos or audios):
        raise ValueError("The subject has no enabled media to compile.")
    missing = [m.get("id") for m in images + videos + audios if m.get("id") not in staged]
    if missing:
        raise ValueError(f"Media not staged for: {', '.join(str(x) for x in missing)}")

    create: dict[str, Any] = {
        "name": refmod_name(str(subject["id"])),
        "description": str(subject.get("description") or ""),
        "concept_type": CONCEPT_BY_CATEGORY.get(str(subject.get("category") or ""), "generic"),
        "mode": cfg["mode"],
        "image_size": cfg["image_size"],
        "video_size": cfg["video_size"],
        "video_max_seconds": float(cfg["video_max_seconds"]),
        "grid": int(cfg["grid"]),
        "refine_steps": int(cfg["refine_steps"]),
        "audio_max_seconds": float(cfg["audio_max_seconds"]),
        "max_tokens": 0,
    }
    if images or videos:
        create["vae"] = [add("VAELoader", {"vae_name": video_vae}, "Load H3 Video VAE"), 0]
    if audios:
        create["audio_vae"] = [add("VAELoader", {"vae_name": audio_vae}, "Load H3 Audio VAE"), 0]
    for i, m in enumerate(images, 1):
        nid = add("LoadImage", {"image": staged[m["id"]]}, f"Subject image {i}")
        create[f"ref_images.ref_image_{i}"] = [nid, 0]
    for i, m in enumerate(videos, 1):
        start, trim = 0.0, 0.0
        if m.get("trim"):
            ws, we = float(m["trim"][0]), float(m["trim"][1])
            if we > max(0.0, ws):
                start, trim = max(0.0, ws), round(we - max(0.0, ws), 3)
        nid = add("KeystoneLoadVideo", {
            "file": staged[m["id"]],
            "fps": 24.0,
            "start": start,
            "trim": trim,
            "extend": 0.0,
            "megapixels": 0.6,  # the Create node resizes further; keeps decode memory bounded
            "resize_filter": "bicubic",
            "frame_interp": "blend",
            "eof_mode": "hold",
            "audio": False,
            "duration_float": True,
            "h3_snap_mode": "down",
            "h3_pad": "reflect",
        }, f"Subject clip {i}")
        create[f"ref_videos.ref_video_{i}"] = [nid, 1]
    for i, m in enumerate(audios, 1):
        nid = add("LoadAudio", {"audio": staged[m["id"]]}, f"Subject audio {i}")
        create[f"ref_audios.ref_audio_{i}"] = [nid, 0]
    create_id = add("KeystoneRefModCreate", create, f"Keystone Create RefMod ({subject.get('handle')})")
    meta = {
        "refmod_name": create["name"],
        "create_node_id": create_id,
        "settings": cfg,
        "counts": {"image": len(images), "video": len(videos), "audio": len(audios)},
    }
    return nodes, meta
