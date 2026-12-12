"""Keystone RefMod nodes: compile references into a saved RefMod, and load them for rendering.

The RefMod format and math are ported from ComfyUI-MiniMaxH3Mod (MIT, see NOTICE);
the presentation path is Keystone's: loaded RefMods feed the ``refmods`` socket
of Keystone Reference Encodes / Generation, which shows them to Qwen and
attaches their latents to the DiT in one pass.
"""
from __future__ import annotations

import json
import math
import os
import time

import comfy.model_management
import torch
from comfy_api.latest import io, ui

from ..log import cf_log
from ..reference import (
    KEYSTONE_REFMODS_TYPE,
    _CANVAS,
    _FPS,
    _adapt_canvas,
    _encode_audio_cached,
    _qwen_sample_indices,
    _ref_video_source,
    _resample_indices,
    _resize,
    _snap32,
    _sort_key,
    _tile_snap,
    _video_budget,
)
from .core import (
    COMPONENTS,
    CONCEPT_TYPES,
    MODES,
    H3RefMod,
    aspect_grid,
    encode_jpeg,
    load_refmods,
    optimize_latent,
    pool_latent,
    save_bundle,
)

LABEL = "Keystone RefMod"
FOLDER = "refmods"
IMAGE_SIZES = {"0.2MP": 200_000, "0.4MP": 400_000, "0.6MP": 600_000, "1.0MP": 1_000_000, "2.0MP": 2_000_000}
VIDEO_SIZES = ["0.1MP", "0.15MP", "0.2MP", "0.4MP"]
QWEN_IMAGE_PIXELS = 400_000   # stored presentation size for stills
QWEN_VIDEO_SIZE = "0.2mp"     # stored presentation size for clip frames
QWEN_VIDEO_FPS = 2.0          # stock H3 presentation rate; renders may sample it down
QWEN_VIDEO_MAX_FRAMES = 24
MIN_SHORT_EDGE = 256          # keep tiny sources above one VAE tile
_RESERVED = {"..", ".", ".git", "__pycache__", "graph_presets"}


# ---------------------------------------------------------------- storage

def refmod_roots() -> list[str]:
    """Registered ``refmods`` folders (extra_model_paths.yaml), then ComfyUI's models/refmods."""
    import folder_paths

    try:
        roots = list(folder_paths.get_folder_paths(FOLDER))
    except KeyError:
        roots = []
    fallback = os.path.join(folder_paths.models_dir, FOLDER)
    if fallback not in roots:
        roots.append(fallback)
    return roots


def clean_name(name: str) -> str:
    """Relative RefMod name without extension; rejects absolute paths and traversal."""
    rel = str(name or "").strip().replace("\\", "/")
    if rel.endswith(".safetensors"):
        rel = rel[: -len(".safetensors")]
    parts = [p for p in rel.split("/") if p]
    if not parts or rel.startswith("/") or (len(parts[0]) == 2 and parts[0][1] == ":") \
            or any(p in _RESERVED for p in parts):
        raise ValueError(f"{LABEL}: '{name}' is not a relative RefMod name.")
    return "/".join(parts)


def _inside(root: str, path: str) -> bool:
    root_r = os.path.realpath(root)
    return os.path.commonpath((root_r, os.path.realpath(path))) == root_r


def resolve_refmod(name: str) -> str:
    rel = clean_name(name)
    for root in refmod_roots():
        cand = os.path.join(root, rel + ".safetensors")
        if _inside(root, cand) and os.path.isfile(cand):
            return os.path.realpath(cand)
    raise FileNotFoundError(f"{LABEL}: RefMod '{rel}' not found in {refmod_roots()}.")


def save_path(name: str) -> str:
    root = refmod_roots()[0]
    path = os.path.join(root, clean_name(name))
    if not _inside(root, path + ".safetensors"):
        raise ValueError(f"{LABEL}: RefMod path leaves the refmods folder.")
    return path


# ---------------------------------------------------------------- compile helpers

def _area_size(w: int, h: int, pixels: int) -> tuple[int, int]:
    """Down-only to ``pixels`` area on the 32 px grid, VAE tile-snapped; tiny sources are lifted."""
    w, h = max(1, int(w)), max(1, int(h))
    scale = min(1.0, math.sqrt(pixels / float(w * h)))
    if min(w, h) * scale < MIN_SHORT_EDGE:
        scale = MIN_SHORT_EDGE / float(min(w, h))
    return _tile_snap(_snap32(w * scale), _snap32(h * scale))


def _compress(z: torch.Tensor, grid: int, refine_steps: int) -> tuple[torch.Tensor, str]:
    t, h, w = (int(n) for n in z.shape[2:])
    gh, gw = aspect_grid(grid, h / float(w))
    if gh >= h and gw >= w:
        return z, f"{t}x{h}x{w}"
    small = pool_latent(z, t, min(gh, h), min(gw, w))
    if refine_steps > 0:
        small = optimize_latent(small, z, refine_steps, device=comfy.model_management.get_torch_device())
    return small, f"{t}x{small.shape[3]}x{small.shape[4]}"


def _named(values) -> list:
    return [v for _, v in sorted((values or {}).items(), key=lambda kv: _sort_key(kv[0])) if v is not None]


def compile_refmods(vae, audio_vae, images, videos, audios, *, name, mode, image_size, video_size,
                    video_max_seconds, grid, refine_steps, audio_max_seconds, description,
                    concept_type) -> list[H3RefMod]:
    mode = "compressed" if mode == "compressed" else "full"
    mods: list[H3RefMod] = []
    if (images or videos) and vae is None:
        raise ValueError(f"{LABEL}: connect the H3 video VAE to compile images or videos.")
    if audios and audio_vae is None:
        raise ValueError(f"{LABEL}: connect the H3 audio VAE to compile audio.")
    common = {"description": description, "concept_type": concept_type, "tags": ["keystone"]}

    for k, img in enumerate(images, 1):
        img = img[:1]
        h, w = int(img.shape[1]), int(img.shape[2])
        tw, th = _area_size(w, h, IMAGE_SIZES.get(image_size, IMAGE_SIZES["0.4MP"]))
        resized = _resize(img, tw, th, "lanczos")
        z = vae.encode(resized).float().cpu()
        source_shape = "x".join(str(int(n)) for n in z.shape[2:])
        latent, pool = (z, source_shape)
        if mode == "compressed":
            latent, pool = _compress(z, grid, refine_steps)
        qw, qh = _area_size(w, h, QWEN_IMAGE_PIXELS)
        qwen = encode_jpeg(_resize(img, qw, qh, "lanczos")[0])
        mods.append(H3RefMod(name=f"{name}:image{k}", kind="image", latent=latent, mode=mode, source="image",
                             source_shape=source_shape, pool=pool, optimize_steps=refine_steps if mode == "compressed" else 0,
                             qwen_frames=[qwen], qwen_timestamps=[0.0], **common))
        cf_log(f"[{LABEL}] {name} image {k}: {w}x{h} -> {tw}x{th}, latent {pool}, {mods[-1].token_count:,} tokens.")

    for k, value in enumerate(videos, 1):
        frames, src_fps, _ = _ref_video_source(value, 0.0, f"video {k}", LABEL)
        idx = _resample_indices(int(frames.shape[0]), src_fps, float(_FPS))
        n = min(len(idx), max(5, int(round(float(video_max_seconds) * _FPS))))
        if n < 5:
            raise ValueError(f"{LABEL}: video {k} needs at least 5 frames (~0.2 s).")
        while n % 17 != 5:  # H3 reference-video grid
            n -= 1
        frames = frames[torch.tensor(idx[:n], dtype=torch.long, device=frames.device)]
        vh, vw = int(frames.shape[1]), int(frames.shape[2])
        cw0, ch0 = _adapt_canvas(vw, vh)
        if vw * vh < cw0 * ch0:
            cw0 = max(_CANVAS, round(vw / _CANVAS) * _CANVAS)
            ch0 = max(_CANVAS, round(vh / _CANVAS) * _CANVAS)
        cw, ch = _video_budget(cw0, ch0, cw0, ch0, video_size, snap=True)
        z = vae.encode(_resize(frames, cw, ch, "bilinear")).float().cpu()
        source_shape = "x".join(str(int(n_)) for n_ in z.shape[2:])
        latent, pool = (z, source_shape)
        if mode == "compressed":
            latent, pool = _compress(z, grid, refine_steps)
        sample = _qwen_sample_indices(n, QWEN_VIDEO_FPS, QWEN_VIDEO_MAX_FRAMES)
        qw, qh = _video_budget(cw, ch, cw, ch, QWEN_VIDEO_SIZE, snap=False)
        qframes = _resize(frames[torch.tensor(sample, dtype=torch.long, device=frames.device)], qw, qh, "bilinear")
        mods.append(H3RefMod(name=f"{name}:video{k}", kind="video", latent=latent, mode=mode, source="video",
                             source_shape=source_shape, pool=pool, optimize_steps=refine_steps if mode == "compressed" else 0,
                             qwen_frames=[encode_jpeg(f) for f in qframes],
                             qwen_timestamps=[i / float(_FPS) for i in sample], **common))
        cf_log(f"[{LABEL}] {name} video {k}: {n} frames ({n / _FPS:.2f}s) {cw}x{ch}, latent {pool}, "
               f"{mods[-1].token_count:,} tokens.")

    for k, audio in enumerate(audios, 1):
        wav, sr = audio["waveform"], int(audio["sample_rate"])
        keep = max(1, int(round(float(audio_max_seconds) * sr)))
        if int(wav.shape[-1]) > keep:
            audio = {**audio, "waveform": wav[..., :keep].contiguous()}
        latent, _ = _encode_audio_cached(audio_vae, audio, encode_cache=False)
        mods.append(H3RefMod(name=f"{name}:audio{k}", kind="audio", latent=latent.float().cpu(), mode="full",
                             source="audio", description=description,
                             concept_type=concept_type if concept_type in ("voice", "singing", "music_style", "sound_fx", "ambience") else "voice",
                             tags=["keystone"]))
        cf_log(f"[{LABEL}] {name} audio {k}: {mods[-1].latent_t / 40.0:.2f}s, {mods[-1].token_count:,} tokens.")
    return mods


# ---------------------------------------------------------------- nodes

class KeystoneRefModCreate(io.ComfyNode):
    """Compile reference media into one saved RefMod bundle."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KeystoneRefModCreate",
            display_name="Keystone Create RefMod",
            category="Keystone/refmod",
            search_aliases=["refmod", "h3 refmod", "reference cluster", "save reference latent"],
            description="VAE-encode reference images, clips and audio once and save them as a RefMod bundle "
                        "(upstream ComfyUI-MiniMaxH3Mod v5 format). Full keeps the encode; Compressed pools it "
                        "to a small grid (fewer DiT tokens, less detail).",
            is_output_node=True,
            inputs=[
                io.Vae.Input("vae", optional=True, tooltip="MiniMax H3 video VAE (images and clips)."),
                io.Vae.Input("audio_vae", optional=True, tooltip="MiniMax H3 audio VAE (audio members)."),
                io.String.Input("name", default="keystone/subject",
                                tooltip="Relative name under the first refmods folder, without extension."),
                io.String.Input("description", multiline=True, default=""),
                io.Combo.Input("concept_type", options=list(CONCEPT_TYPES), default="identity"),
                io.Combo.Input("mode", options=list(MODES), default="full",
                               tooltip="full = the VAE encode (most detail). compressed = pooled to `grid` (fewer tokens)."),
                io.Combo.Input("image_size", options=list(IMAGE_SIZES), default="0.4MP",
                               tooltip="Encode area for stills (down-only). 0.4MP matches the daily render."),
                io.Combo.Input("video_size", options=list(VIDEO_SIZES), default="0.15MP",
                               tooltip="Encode area for clips (down-only from the H3 canvas)."),
                io.Float.Input("video_max_seconds", default=5.0, min=0.25, max=30.0, step=0.25,
                               tooltip="Clip length kept from the start, snapped down to the 17k+5 frame grid."),
                io.Int.Input("grid", default=16, min=2, max=128, step=2,
                             tooltip="compressed: latent long edge after pooling (16 -> about 64 tokens per frame)."),
                io.Int.Input("refine_steps", default=200, min=0, max=5000,
                             tooltip="compressed: MSE refinement steps against the full latent (0 = pooling only)."),
                io.Float.Input("audio_max_seconds", default=15.0, min=0.5, max=120.0, step=0.5,
                               tooltip="Audio kept from the start (about 80 DiT tokens per second)."),
                io.Int.Input("max_tokens", default=0, min=0, max=1 << 20,
                             tooltip="Fail before saving when the visual members exceed this many DiT tokens. 0 = no cap."),
                io.Autogrow.Input("ref_images", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Image.Input("ref_image"), prefix="ref_image_", min=0, max=16)),
                io.Autogrow.Input("ref_videos", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.MultiType.Input(io.Image.Input("ref_video"), types=[io.Image, io.Video]),
                    prefix="ref_video_", min=0, max=3)),
                io.Autogrow.Input("ref_audios", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Audio.Input("ref_audio"), prefix="ref_audio_", min=0, max=3)),
            ],
            outputs=[
                io.String.Output(display_name="details", tooltip="JSON: saved path, members, token totals."),
                io.Custom(KEYSTONE_REFMODS_TYPE).Output(display_name="refmods"),
            ],
        )

    @classmethod
    def execute(cls, name, description="", concept_type="identity", mode="full", image_size="0.4MP",
                video_size="0.15MP", video_max_seconds=5.0, grid=16, refine_steps=200, audio_max_seconds=15.0,
                max_tokens=0, vae=None, audio_vae=None, ref_images=None, ref_videos=None,
                ref_audios=None) -> io.NodeOutput:
        t0 = time.perf_counter()
        rel = clean_name(name)
        images, videos, audios = _named(ref_images), _named(ref_videos), _named(ref_audios)
        if not (images or videos or audios):
            raise ValueError(f"{LABEL}: connect at least one reference image, video or audio.")
        mods = compile_refmods(
            vae, audio_vae, images, videos, audios, name=rel.rsplit("/", 1)[-1], mode=mode,
            image_size=image_size, video_size=video_size, video_max_seconds=video_max_seconds,
            grid=int(grid), refine_steps=int(refine_steps), audio_max_seconds=audio_max_seconds,
            description=str(description or ""), concept_type=concept_type)
        visual = sum(m.token_count for m in mods if not m.is_audio)
        audio_tokens = sum(m.token_count for m in mods if m.is_audio)
        if max_tokens and visual > int(max_tokens):
            raise ValueError(f"{LABEL}: visual members need {visual:,} DiT tokens, above max_tokens {int(max_tokens):,}. "
                             f"Use compressed mode, a smaller image/video size, or fewer references.")
        settings = {"mode": mode, "image_size": image_size, "video_size": video_size,
                    "video_max_seconds": float(video_max_seconds), "grid": int(grid),
                    "refine_steps": int(refine_steps), "audio_max_seconds": float(audio_max_seconds)}
        path = save_bundle(save_path(rel), rel.rsplit("/", 1)[-1], mods,
                           keystone_meta={"settings": settings, "created_at": time.time()})
        details = json.dumps({
            "name": rel,
            "path": path,
            "bytes": os.path.getsize(path),
            "mode": mode,
            "visual_tokens": visual,
            "audio_tokens": audio_tokens,
            "members": [{"kind": m.kind, "tokens": m.token_count, "latent": [m.latent_t, m.latent_h, m.latent_w]}
                        for m in mods],
            "seconds": round(time.perf_counter() - t0, 2),
        }, separators=(",", ":"))
        cf_log(f"[{LABEL}] saved {path} ({len(mods)} member(s), {visual:,} visual + {audio_tokens:,} audio tokens).")
        return io.NodeOutput(details, [(m, 1.0) for m in mods], ui=ui.PreviewText(details))


class KeystoneRefModLoad(io.ComfyNode):
    """Load a saved RefMod (Keystone or upstream ComfyUI-MiniMaxH3Mod file) for Keystone Reference nodes."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KeystoneRefModLoad",
            display_name="Keystone Load RefMod",
            category="Keystone/refmod",
            search_aliases=["refmod", "load refmod", "h3 refmod loader", "reference cluster"],
            description="Load a RefMod (v4 file or v5 bundle) and append it to a refmods chain. Connect the chain "
                        "to the refmods input of Keystone Reference Encodes / Generation.",
            inputs=[
                io.String.Input("refmod", default="", tooltip="Name relative to a refmods folder, e.g. keystone/subj_ab12."),
                io.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.05,
                               tooltip="1 = stored latent. Lower mixes toward a blurred copy (not an attention weight). 0 skips it."),
                io.Combo.Input("components", options=list(COMPONENTS), default="All"),
                io.Float.Input("visual_strength", default=1.0, min=0.0, max=1.0, step=0.05),
                io.Float.Input("audio_strength", default=1.0, min=0.0, max=1.0, step=0.05),
                io.Custom(KEYSTONE_REFMODS_TYPE).Input("refmods", optional=True,
                                                       tooltip="Earlier RefMods; this file is appended after them."),
            ],
            outputs=[
                io.Custom(KEYSTONE_REFMODS_TYPE).Output(display_name="refmods"),
                io.String.Output(display_name="summary"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, refmod="", **kwargs):
        try:
            st = os.stat(resolve_refmod(refmod))
            return f"{st.st_mtime_ns}:{st.st_size}"
        except (OSError, ValueError):
            return refmod

    @classmethod
    def execute(cls, refmod, strength=1.0, components="All", visual_strength=1.0, audio_strength=1.0,
                refmods=None) -> io.NodeOutput:
        chain = list(refmods or [])
        if float(strength) <= 0:
            return io.NodeOutput(chain, f"{refmod}: skipped (strength 0)")
        path = resolve_refmod(refmod)
        pairs = load_refmods(path, components, float(visual_strength), float(audio_strength))
        added = [(mod, s * float(strength)) for mod, s in pairs if s * float(strength) > 0]
        chain.extend(added)
        kinds = ", ".join(f"{m.kind} {m.token_count:,}t" for m, _ in added) or "nothing selected"
        return io.NodeOutput(chain, f"{clean_name(refmod)}: {kinds}")
