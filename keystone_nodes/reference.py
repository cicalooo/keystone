"""CF Reference Generation branch: from-scratch MiniMax H3 reference conditioning.

Rebuilt from the native ``MiniMaxH3ReferenceToVideo`` contract
(``comfy_extras/nodes_minimax_h3.py``), not from the previous CF copy.

Design targets:
- Daily render ~0.4MP (default 864x480); 1.0MP via a later upscale pass.
- Video refs carry motion, so they run small (daily 0.15MP compromise between
  the 0.1MP ultra-light and 0.2MP light tiers). Images carry likeness, so they
  stay at/above the render (``auto`` = render match + VAE tile snap).
- Every downscale lands on a grid the consumer uses: H3 VAE 16x / DiT 32px
  patches / 256px VAE tiles for passes, Qwen 32px vision grid, 17n+5 frame grid.

Native parity is preserved under ``ref_image_size="match-output"`` +
``ref_video_size="native"`` + ``ref_qwen_size="follow-video"`` +
``ref_qwen_fps=2.0`` + ``ref_resize_filter="lanczos"`` (bit-identical pixels;
soundtracks are trimmed to the kept frames, which stock does not do).
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from os import cpu_count

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
import node_helpers
import nodes
import torch
from comfy_api.latest import io
from .log import cf_log
# Shared tensor fingerprint + VAE latent cache (same module nodes.py uses, so
# identical pixels encode once across CF Reference / Masked Edit node hops).
from .cache import ENCODE_CACHE as _ENCODE_CACHE
from .cache import fingerprint as _fingerprint
from .cache import cache_get as _cache_get
from .cache import cache_put as _cache_put
from .refmod.core import decode_jpeg
from comfy_extras.nodes_minimax_h3 import CANVAS_MULTIPLE as _CANVAS
from comfy_extras.nodes_minimax_h3 import FPS as _FPS
from comfy_extras.nodes_minimax_h3 import PH3_IMAGE_EDIT as _PH3_EDIT
from comfy_extras.nodes_minimax_h3 import PH3_IMAGE_EDIT_VERBATIM as _PH3_EDIT_VERBATIM
from comfy_extras.nodes_minimax_h3 import PH3_IMAGE_SIZE as _PH3_SIZE
from comfy_extras.nodes_minimax_h3 import PH3_IMAGE_VISION_PIXELS as _PH3_VISION_PIXELS
from comfy_extras.nodes_minimax_h3 import REF_IMAGE_SHORT_EDGE as _REF_SHORT_EDGE
from comfy_extras.nodes_minimax_h3 import _av_latent as _core_av_latent
from comfy_extras.nodes_minimax_h3 import _empty_av_latent as _empty_av_latent
from comfy_extras.nodes_minimax_h3 import _encode_ref_audio as _core_encode_audio
from comfy_extras.nodes_minimax_h3 import _size_within_area as _core_size_within_area
from comfy_extras.nodes_minimax_h3 import adapt_canvas as _adapt_canvas
from comfy_extras.nodes_minimax_h3 import align_frame_count as _align_up
from comfy_extras.nodes_minimax_h3 import temporal_shape as _temporal_shape

try:  # official Minimax-H3-Image (absent on older ComfyUI; keep Pruna path working)
    from comfy_extras.nodes_minimax_h3 import IMAGE_REF_SHORT_EDGE as _MMH3_SHORT_EDGE
    from comfy_extras.nodes_minimax_h3 import IMAGE_REF_VAE_MAX_SHORT_EDGE as _MMH3_VAE_MAX
    from comfy_extras.nodes_minimax_h3 import IMAGE_SIZE as _MMH3_SIZE
    from comfy_extras.nodes_minimax_h3 import _size_short_edge as _core_size_short_edge
except ImportError:  # pragma: no cover - exercised only on older cores
    _MMH3_SHORT_EDGE = 1024
    _MMH3_VAE_MAX = 2048
    _MMH3_SIZE = 2048

    def _core_size_short_edge(width, height, low, high):
        """Fallback copy of core _size_short_edge (32px grid, short edge in [low, high])."""
        scale = min(max(min(width, height), low), high) / min(width, height)
        return tuple(max(_CANVAS, round(side * scale / _CANVAS) * _CANVAS)
                     for side in (width, height))
from PIL import Image

CF_REF_ENCODED_TYPE = "CF_REF_ENCODED"
CF_REFS_TYPE = "CF_REFS"  # same string as CF Image Bin cable; Comfy matches by string
_CF_REF_VERSION = 1

_QWEN_FPS_DEFAULT = 1.0  # daily; stock is 2.0 and stays available
_REF_IMAGE_SIZES = ["auto", "0.1MP", "0.2MP", "0.6MP", "match-output", "native", "max"]
_REF_VIDEO_SIZES = ["0.1MP", "0.15MP", "0.2MP", "auto", "match-output", "0.6MP", "native"]
_REF_QWEN_SIZES = ["0.1MP", "auto", "0.4MP", "follow-video", "none"]
_REF_RESIZE_FILTERS = ["bilinear", "lanczos", "area"]
_SNAP_MODES = ["down", "nearest", "up"]

_VAE_TILE = 256
_VAE_OVERLAP = 64
_VAE_CHUNK = 17
_SNAP_MAX_LOSS = 0.08
_TIMING_KEYS = ("decode", "resample", "resize", "vae", "qwen_prep", "audio", "refmods", "tokenize", "text_encode")


# ---------- grid / snap ----------

def _is_grid(n: int) -> bool:
    n = int(n)
    return n >= 5 and n % 17 == 5


def _snap_target(n: int, mode: str = "down") -> int:
    n = max(1, int(n))
    if _is_grid(n):
        return n
    up = int(_align_up(n))
    down = n - ((n - 5) % 17) if n >= 5 else 5
    mode = str(mode or "down").strip().lower()
    if mode == "up":
        return up
    if mode == "nearest":
        return down if (n - down) <= (up - n) else up
    return down


def _snap_length(length: int, mode: str, label: str) -> int:
    n = int(length)
    t = _snap_target(max(1, n), mode)
    if t != n:
        cf_log(f"[{label}] length {n}f -> {t}f (snap {mode}; 17k+5 grid).")
    return t


def _snap32(n: int) -> int:
    return max(_CANVAS, round(max(1, int(n)) / _CANVAS) * _CANVAS)


# ---------- VAE tile snap (encode passes, not correctness) ----------

def _vae_tiles(axis: int) -> int:
    axis = int(axis)
    if _VAE_TILE >= axis:
        return 1
    n = math.ceil(axis / _VAE_TILE)
    while _VAE_TILE * n - _VAE_OVERLAP * (n - 1) < axis:
        n += 1
    return n


def _tile_floor(axis: int) -> int:
    n = _vae_tiles(axis)
    if n <= 1:
        return int(axis)
    return (_VAE_TILE - _VAE_OVERLAP) * (n - 1) + _VAE_OVERLAP


def _tile_snap(cw: int, ch: int, max_loss: float = _SNAP_MAX_LOSS) -> tuple[int, int]:
    """Shrink onto the previous VAE tile boundary when it costs <=max_loss/axis.

    The smaller scale applies to both axes (no aspect squash), kept only when
    the tile count actually drops. 480x864 -> 448x800 (15 tiles -> 8).
    """
    cw, ch = int(cw), int(ch)
    if cw <= 0 or ch <= 0:
        return cw, ch
    scales: list[float] = []
    fw, fh = _tile_floor(cw), _tile_floor(ch)
    if fw < cw and (cw - fw) / cw <= max_loss:
        scales.append(fw / cw)
    if fh < ch and (ch - fh) / ch <= max_loss:
        scales.append(fh / ch)
    if not scales:
        return cw, ch
    s = min(scales)
    nw = max(_CANVAS, round(cw * s / _CANVAS) * _CANVAS)
    nh = max(_CANVAS, round(ch * s / _CANVAS) * _CANVAS)
    if _vae_tiles(nw) * _vae_tiles(nh) >= _vae_tiles(cw) * _vae_tiles(ch):
        return cw, ch
    return int(nw), int(nh)


# ---------- budgets (pure math, no torch) ----------

def _norm_mode(mode: str) -> str:
    return str(mode or "").strip().lower().replace(" ", "-").replace("_", "-")


# Legacy render-fraction aliases kept parseable so old widgets keep executing
# (they are no longer offered as combo values). Fraction of the RENDER area.
_RENDER_FRACTIONS = {"render-0.5x": 0.5, "render-0.35x": 0.35, "render-0.25x": 0.25}


def _size_snaps(norm: str) -> bool:
    """Budget modes that go through the VAE tiler. Exact modes (native/follow-video/none/unknown) do not."""
    if norm in _RENDER_FRACTIONS:
        return True
    return norm in (
        "auto", "match-output", "matchoutput", "match",
        "0.8mp", "0.8", "0.6mp", "0.6", "0.4mp", "0.4", "0.2mp", "0.2", "0.1mp", "0.1", "0.15mp", "0.15",
        "half-area", "halfarea", "half-size", "halfsize", "half",
    )


def _video_budget(cw0: int, ch0: int, width: int, height: int, mode: str, snap: bool = True) -> tuple[int, int]:
    base = max(1, int(cw0) * int(ch0))
    target = base
    norm = _norm_mode(mode)
    if norm == "auto":
        # 0.75x linear (≈56% area) so a small render is not a second full copy;
        # 0.4MP still caps large renders (1344x768 -> 832x480, then tile-snap).
        render = max(1, int(width) * int(height))
        scaled = max(1, int(render * 0.75 * 0.75))
        target = min(base, scaled, 400_000)
    elif norm in ("match-output", "matchoutput", "match"):
        target = min(base, max(1, int(width) * int(height)))
    elif norm in ("0.8mp", "0.8"):
        target = min(base, 800_000)
    elif norm in ("0.6mp", "0.6"):
        target = min(base, 600_000)
    elif norm in ("0.4mp", "0.4"):
        target = min(base, 400_000)
    elif norm in ("0.2mp", "0.2"):
        target = min(base, 200_000)
    elif norm in ("0.15mp", "0.15"):
        target = min(base, 150_000)
    elif norm in ("0.1mp", "0.1"):
        target = min(base, 100_000)
    elif norm in ("half-area", "halfarea", "half-size", "halfsize", "half"):
        target = int(base * 0.5)
    elif norm in _RENDER_FRACTIONS:
        # fraction of the RENDER area (width*height), still down-only from the base
        target = min(base, max(1, int(int(width) * int(height) * _RENDER_FRACTIONS[norm])))
    # "native", "follow-video", "none" (or unknown) leaves target == base
    if target >= base:
        cw, ch = int(cw0), int(ch0)
    else:
        s = math.sqrt(target / base)
        cw = max(_CANVAS, round(int(cw0) * s / _CANVAS) * _CANVAS)
        ch = max(_CANVAS, round(int(ch0) * s / _CANVAS) * _CANVAS)
    if snap and _size_snaps(norm):
        cw, ch = _tile_snap(cw, ch)
    return int(cw), int(ch)


def _match_pixels(w: int, h: int, width: int, height: int) -> tuple[int, int]:
    """Stock image match: down-only to the render area, 32px grid."""
    scale = min(1.0, math.sqrt((int(width) * int(height)) / (max(1, int(w)) * max(1, int(h)))))
    return (_snap32(int(w) * scale), _snap32(int(h) * scale))


def _max_pixels(w: int, h: int) -> tuple[int, int]:
    """Stock image max: 2048 short edge, down-only, 32px grid."""
    scale = min(1.0, float(_REF_SHORT_EDGE) / min(max(1, int(w)), max(1, int(h))))
    return (_snap32(int(w) * scale), _snap32(int(h) * scale))


def _native_pixels(w: int, h: int) -> tuple[int, int]:
    tw = max(_CANVAS, (max(1, int(w)) // _CANVAS) * _CANVAS)
    th = max(_CANVAS, (max(1, int(h)) // _CANVAS) * _CANVAS)
    return int(tw), int(th)


def _image_budget(w: int, h: int, width: int, height: int, mode: str, snap: bool = True) -> tuple[int, int]:
    norm = _norm_mode(mode) or "auto"
    if norm == "native":
        return _native_pixels(w, h)
    if norm == "max":
        return _max_pixels(w, h)
    if norm in ("match-output", "matchoutput", "match"):
        return _match_pixels(w, h, width, height)
    if norm != "auto" and _size_snaps(norm):
        # Fixed tiers only downscale the source, so 0.6MP can exceed the
        # output-matched default when likeness is worth the extra step tokens.
        # Legacy aliases (0.8MP/0.4MP/half-area/render-*) parse the same way.
        return _video_budget(w, h, width, height, norm, snap=snap)
    nominal = _match_pixels(w, h, width, height)  # auto (and unknown)
    return _tile_snap(*nominal) if snap else nominal


def _video_latent_t(n_frames: int) -> int:
    n = int(n_frames)
    if n <= 1:
        return 1
    return 2 if n <= 5 else ((n - 5) // 17) * 5 + 2


def _dit_tokens(n_frames: int, w: int, h: int) -> int:
    return _video_latent_t(n_frames) * math.ceil(int(w) / 32) * math.ceil(int(h) / 32)


def _qwen_tokens(n_frames: int, w: int, h: int) -> int:
    return math.ceil(int(n_frames) / 2) * math.ceil(int(w) / 32) * math.ceil(int(h) / 32)


# ---------- resize (stock-identical lanczos path) ----------

_LANCZOS_THREADS = max(1, min(8, int(cpu_count() or 1)))


def _lanczos_one(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    import numpy as _np

    pil = Image.fromarray(_np.clip(255.0 * image.cpu().numpy(), 0, 255).astype(_np.uint8))
    pil = pil.resize((width, height), resample=Image.Resampling.LANCZOS)
    t = _np.array(pil).astype(_np.float32) / 255.0
    return torch.from_numpy(t).movedim(-1, 0) if t.ndim == 3 else torch.from_numpy(t)


def _lanczos(samples: torch.Tensor, width: int, height: int) -> torch.Tensor:
    n = int(samples.shape[0])
    if samples.ndim != 4 or n < 2 or _LANCZOS_THREADS <= 1:
        return comfy.utils.lanczos(samples, width, height)
    imgs = samples.squeeze(1) if samples.shape[1] == 1 else samples.movedim(1, -1)
    first = _lanczos_one(imgs[0], width, height)
    out = torch.empty((n, *first.shape), dtype=first.dtype)
    out[0] = first

    def job(i: int):
        return i, _lanczos_one(imgs[i], width, height)

    with ThreadPoolExecutor(max_workers=min(_LANCZOS_THREADS, n - 1)) as ex:
        for i, fr in ex.map(job, range(1, n)):
            out[i] = fr
    return out.to(samples.device, samples.dtype)


def _resize(image: torch.Tensor, width: int, height: int, method: str = "bilinear") -> torch.Tensor:
    """Ref resize, stretch only (crop disabled, like stock)."""
    method = str(method or "bilinear")
    samples = image[..., :3].movedim(-1, 1)
    if method == "lanczos" and samples.ndim == 4:
        samples = _lanczos(samples, width, height)
    else:
        samples = comfy.utils.common_upscale(samples, width, height, method, "disabled")
    return samples.movedim(1, -1)


# ---------- refs plumbing ----------

def _as_single_image(img: torch.Tensor) -> torch.Tensor:
    if not isinstance(img, torch.Tensor):
        raise TypeError(f"refs item must be a torch.Tensor IMAGE, got {type(img).__name__}")
    if img.ndim == 3:
        img = img.unsqueeze(0)
    if img.ndim != 4:
        raise ValueError(f"refs image must be [1,H,W,C] (or [H,W,C]); got shape {tuple(img.shape)}")
    return img[:1].contiguous()


def _normalize_refs(refs) -> tuple[torch.Tensor, ...]:
    if refs is None:
        return ()
    if isinstance(refs, torch.Tensor):
        return (_as_single_image(refs),)
    if isinstance(refs, (list, tuple)):
        out: list[torch.Tensor] = []
        for item in refs:
            if item is None:
                continue
            if isinstance(item, (list, tuple)):
                for sub in item:
                    if sub is None:
                        continue
                    out.append(_as_single_image(sub))
            else:
                out.append(_as_single_image(item))
        return tuple(out)
    raise TypeError(f"refs expected tuple/list of IMAGE tensors or None, got {type(refs).__name__}")


def _sort_key(k: str):
    m = re.search(r"(\d+)$", k or "")
    return (int(m.group(1)) if m else 0, k)


def _warn_orphan_audio(ref_videos, ref_video_audios, label: str) -> list[str]:
    videos = {name.rsplit("_", 1)[-1] for name, v in (ref_videos or {}).items() if v is not None}
    orphans = []
    for key, audio in sorted((ref_video_audios or {}).items(), key=lambda kv: _sort_key(kv[0])):
        if audio is None:
            continue
        if key.rsplit("_", 1)[-1] not in videos:
            orphans.append(key)
            cf_log(f"[{label}] {key} has no matching ref_video; soundtrack ignored. "
                  f"Connect the matching ref_video or wire it into ref_audios.")
    return orphans


def _resample_indices(n: int, src_fps: float, dst_fps: float = 24.0) -> list[int]:
    n = int(n)
    if n <= 0:
        return []
    src, dst = float(src_fps), float(dst_fps)
    if src <= 0 or dst <= 0 or abs(src - dst) < 1e-6:
        return list(range(n))
    count = max(1, int(math.ceil(n * dst / src - 1e-6)))
    return [min(n - 1, int(math.floor((k / dst) * src + 0.5 + 1e-9))) for k in range(count)]


_FPS_NOTICE: list = []


def _ref_video_source(value, ref_video_fps: float, name: str, label: str):
    audio = None
    detected = None
    if hasattr(value, "get_components"):
        comps = value.get_components()
        frames = comps.images
        audio = getattr(comps, "audio", None)
        rate = getattr(comps, "frame_rate", None)
        detected = float(rate) if rate else None
    else:
        frames = value
    forced = float(ref_video_fps or 0.0)
    if forced > 0:
        fps = forced
    elif detected and detected > 0:
        fps = detected
        if abs(fps - _FPS) > 1e-3:
            cf_log(f"[{label}] {name}: source {fps:.3f} fps -> resampled to {_FPS} fps by timestamp.")
    else:
        fps = float(_FPS)
        if not _FPS_NOTICE:
            _FPS_NOTICE.append(True)
            cf_log(f"[{label}] IMAGE ref frames carry no fps; assuming {_FPS} (shown once). "
                  f"Wire a VIDEO or set ref_video_fps.")
    return frames, fps, audio


def _trim_soundtrack(audio: dict | None, n_frames: int) -> dict | None:
    if audio is None:
        return None
    wav = audio.get("waveform")
    sr = int(audio.get("sample_rate") or 0)
    if wav is None or sr <= 0:
        return audio
    need = max(1, int(round(int(n_frames) * sr / float(_FPS))))
    if int(wav.shape[-1]) <= need:
        return audio
    out = dict(audio)
    out["waveform"] = wav[..., :need].contiguous()
    return out


def _encode_audio_cached(audio_vae, audio, n_frames: int | None = None,
                         encode_cache: bool = True) -> tuple[torch.Tensor, int]:
    """Trim and encode reference audio, reusing identical waveform latents."""
    if n_frames is not None:
        audio = _trim_soundtrack(audio, n_frames)
    recipe = None
    if encode_cache:
        recipe = ("audio", _fingerprint(audio["waveform"]), int(audio["sample_rate"]))
        cached = _cache_get(audio_vae, recipe)
        if cached is not None:
            return cached, int(cached.shape[-1])
    latent, latent_t = _core_encode_audio(audio_vae, audio)
    if recipe is not None:
        _cache_put(audio_vae, recipe, latent)
    return latent, int(latent_t)


def _qwen_sample_indices(n: int, qwen_fps: float = _QWEN_FPS_DEFAULT, max_frames: int = 0) -> list[int]:
    """Frame indices (into a 24fps clip of ``n``) fed to Qwen.

    2.0 reproduces stock ``range(0, n, 12)`` exactly. ``max_frames`` caps by
    sampling evenly across the whole clip (first..last frame).
    """
    n = int(n)
    if n <= 0:
        return []
    fps = min(max(float(qwen_fps) if qwen_fps else _QWEN_FPS_DEFAULT, 1e-6), float(_FPS))
    step = _FPS / fps
    if abs(step - round(step)) < 1e-9:
        idx = list(range(0, n, max(1, int(round(step)))))
    else:
        idx, k = [], 0
        while True:
            i = int(math.floor(k * step + 1e-9))
            if i >= n:
                break
            if not idx or i != idx[-1]:
                idx.append(i)
            k += 1
    cap = max(0, int(max_frames or 0))
    if cap > 0 and len(idx) > cap:
        idx = [0] if cap == 1 else [int(round(j * (n - 1) / (cap - 1))) for j in range(cap)]
    return idx


_TAG_RE = re.compile(r"<\s*(Picture|Video|Audio)\s+(\d+)\s*>", re.IGNORECASE)
_TAG_KIND = {"image": "Picture", "video": "Video", "audio": "Audio"}


def _reference_map(encoded) -> str:
    srcs = encoded.get("ref_map_src")
    if srcs is None:
        types = [item["type"] for item in encoded["ref_items"]]
        srcs = [{"kind": t, "src": f"{t}_{i}"} for i, t in enumerate(types)]
        for i, t in enumerate(types[:-1]):
            if t == "audio" and types[i + 1] == "video":
                srcs[i]["of"] = srcs[i + 1]["src"]
    counts = {"image": 0, "video": 0, "audio": 0}
    items = []
    for src in srcs:
        kind = src["kind"]
        item = {"kind": kind, "tag": None, "src": src.get("src", kind)}
        if not src.get("untagged"):
            counts[kind] += 1
            item["tag"] = f"<{_TAG_KIND[kind]} {counts[kind]}>"
        for key in ("of", "s"):
            if src.get(key) is not None:
                item[key] = src[key]
        items.append(item)
    videos = {item["src"]: item for item in items if item["kind"] == "video"}
    labels, flags, video_s, audio_s = [], [], [], []
    for item in items:
        video = videos.get(item.get("of")) if item["kind"] == "audio" else None
        if item["kind"] == "video" and item["tag"]:
            flags.append(any(a.get("of") == item["src"] for a in items if a["kind"] == "audio"))
            video_s.append(item.get("s"))
            text = f"{item['tag']} = {item['src']}"
        elif item["kind"] == "video":
            text = f"{item['src']} = untagged video (VAE latents only, no <Video> tag: ref_qwen_size none)"
        elif video is not None and video["tag"]:
            text = f"{item['tag']} = soundtrack of {video['tag']} ({video['src']})"
        elif video is not None:
            text = f"{item['tag']} = soundtrack of {video['src']} (untagged video)"
            audio_s.append(item.get("s"))
        else:
            text = f"{item['tag']} = {item['src']}"
            if item["kind"] == "audio":
                audio_s.append(item.get("s"))
        if item.get("s") is not None:
            text += f", {item['s']:g} s"
        labels.append(text)
    return json.dumps({
        "pictures": counts["image"], "videos": counts["video"], "audios": counts["audio"],
        "untagged_videos": len(videos) - counts["video"],
        "video_soundtracks": flags, "audio_count": counts["audio"] - sum(flags),
        "video_seconds": video_s, "audio_seconds": audio_s,
        "order": [item["type"] for item in encoded["ref_items"]], "labels": labels, "items": items,
        "step_tokens": encoded.get("step_tokens", {}),
    }, separators=(",", ":"))


def _warn_ref_tags(prompt, encoded, label) -> None:
    have = {"picture": 0, "video": 0, "audio": 0}
    for item in encoded["ref_items"]:
        have["picture" if item["type"] == "image" else item["type"]] += 1
    over = sorted({(k.lower(), int(n)) for k, n in _TAG_RE.findall(str(prompt or ""))
                   if not 1 <= int(n) <= have[k.lower()]})
    if over:
        cited = ", ".join(f"<{k.capitalize()} {n}>" for k, n in over)
        cf_log(f"[{label}] prompt cites {cited} with no matching ref "
              f"(wired: Picture {have['picture']}, Video {have['video']}, Audio {have['audio']}).")


def _log_size(label, name, kind, mode, fw, fh, nw, nh, native_w, native_h, rw, rh, n, exact=False) -> None:
    tw, th = _vae_tiles(fw), _vae_tiles(fh)
    per = tw * th
    if n <= 1:
        passes = f"{per} VAE tile" if per == 1 else f"{per} VAE tiles"
    else:
        chunks = math.ceil(n / _VAE_CHUNK)
        passes = f"{tw}x{th}={per} tiles/chunk x {chunks} chunks = {per * chunks} VAE passes"
    note = ""
    if (int(nw), int(nh)) != (int(fw), int(fh)):
        before = _vae_tiles(nw) * _vae_tiles(nh)
        note = f"; tile-snap {int(nw)}x{int(nh)}->{int(fw)}x{int(fh)}, {before}->{per} tiles"
    elif exact:
        alt_w, alt_h = _tile_snap(fw, fh)
        if (alt_w, alt_h) != (int(fw), int(fh)):
            alt = _vae_tiles(alt_w) * _vae_tiles(alt_h)
            note = f"; exact, no snap ({alt_w}x{alt_h} would be {alt} tiles)"
    tokens = f"{_dit_tokens(n, fw, fh):,} DiT tokens/step"
    cf_log(f"[{label}] {name}: {kind} {mode} -> {int(fw)}x{int(fh)} "
          f"(native {int(native_w)}x{int(native_h)}, render {int(rw)}x{int(rh)}{note}), "
          f"{n} frame{'s' if n != 1 else ''}, {passes}, {tokens}.")


# ---------- RefMods (saved reference latents) ----------

KEYSTONE_REFMODS_TYPE = "KEYSTONE_REFMODS"


def _refmod_presentation(mod, vae, label: str) -> tuple[torch.Tensor, list[float]]:
    """Frames [N,H,W,3] + timestamps (s) that Qwen is shown for a RefMod.

    Keystone-compiled RefMods carry their own JPEG frames; other files (e.g. made
    with the upstream pack) are decoded from the stored latent with the video VAE.
    """
    if mod.qwen_frames:
        frames = torch.stack([decode_jpeg(f) for f in mod.qwen_frames])
        stamps = list(mod.qwen_timestamps) or [i / 2.0 for i in range(int(frames.shape[0]))]
        return frames, stamps
    if vae is None:
        raise ValueError(f"[{label}] RefMod '{mod.name}' has no stored presentation frames; "
                         f"connect the H3 video VAE so it can be decoded for the text encoder.")
    pixels = vae.decode(mod.latent)
    if pixels.ndim == 5 and pixels.shape[0] == 1:
        pixels = pixels[0]
    if pixels.ndim != 4 or pixels.shape[-1] != 3:
        raise ValueError(f"[{label}] decoding RefMod '{mod.name}' gave shape {tuple(pixels.shape)}.")
    pixels = pixels.float().cpu()
    if mod.kind == "image":
        return pixels[:1], [0.0]
    return pixels, [i / float(_FPS) for i in range(int(pixels.shape[0]))]


def _pick_by_time(stamps: list[float], fps: float, max_frames: int) -> list[int]:
    """Indices of stored frames nearest to a ``fps`` grid, evenly capped at ``max_frames``."""
    if not stamps:
        return []
    step = 1.0 / max(1e-6, float(fps))
    picked: list[int] = []
    t = stamps[0]
    while t <= stamps[-1] + 1e-6:
        idx = min(range(len(stamps)), key=lambda i: abs(stamps[i] - t))
        if not picked or idx != picked[-1]:
            picked.append(idx)
        t += step
    if max_frames and len(picked) > max_frames:
        picked = [picked[round(k * (len(picked) - 1) / max(1, max_frames - 1))] for k in range(max_frames)]
    return picked


def _refmod_seconds(mod) -> float:
    if mod.kind == "audio":
        return round(mod.latent_t / 40.0, 2)
    if mod.kind == "video" and mod.latent_t >= 2:
        return round((((mod.latent_t - 2) // 5) * 17 + 5) / float(_FPS), 2)
    return 0.0


def _append_refmods(kinds, refmods, *, width, height, ref_image_size, ref_qwen_size, ref_qwen_fps,
                    ref_qwen_max_frames, ref_resize_filter, vae, audio_vae, label,
                    ref_items, ref_blocks, ref_map_src) -> tuple[int, int]:
    """Append the RefMod members of ``kinds`` after the wired refs of that phase.

    Returns (visual DiT tokens, audio rows) added. Order within a kind follows
    the RefMod list, so <Picture>/<Video>/<Audio> numbers continue after the
    wired sockets of the same type.
    """
    tokens = audio_rows = 0
    for mod, strength in refmods or ():
        if mod.kind not in kinds:
            continue
        block = mod.ref_block(float(strength))
        if block is None:
            continue
        src = f"refmod:{mod.name}"
        if mod.kind == "audio":
            # The stored latent needs no audio VAE.
            ref_items.append({"type": "audio"})
            ref_map_src.append({"kind": "audio", "src": src, "s": _refmod_seconds(mod)})
            ref_blocks.append(block)
            audio_rows += 2 * int(mod.latent_t)
            continue
        frames, stamps = _refmod_presentation(mod, vae, label)
        h, w = int(frames.shape[1]), int(frames.shape[2])
        if mod.kind == "image":
            tw, th = _image_budget(w, h, width, height, ref_image_size, snap=False)
            ref_items.append({"type": "image", "data": _resize(frames[:1], tw, th, ref_resize_filter)})
            ref_map_src.append({"kind": "image", "src": src})
        else:
            qwen_mode = _norm_mode(ref_qwen_size or "follow-video")
            if qwen_mode == "none":
                ref_map_src.append({"kind": "video", "src": src, "s": _refmod_seconds(mod), "untagged": True})
            else:
                idx = _pick_by_time(stamps, ref_qwen_fps, int(ref_qwen_max_frames or 0))
                sel = frames[torch.tensor(idx, dtype=torch.long)]
                qw, qh = w, h
                if qwen_mode not in ("follow-video", "native"):
                    target = "0.2mp" if qwen_mode == "auto" else ref_qwen_size
                    qw, qh = _video_budget(w, h, width, height, target, snap=False)
                    if (qw, qh) != (w, h):
                        sel = _resize(sel, qw, qh, ref_resize_filter)
                ref_items.append({"type": "video", "data": sel, "timestamps": [stamps[i] for i in idx]})
                ref_map_src.append({"kind": "video", "src": src, "s": _refmod_seconds(mod)})
        ref_blocks.append(block)
        tokens += int(mod.token_count)
        cf_log(f"[{label}] RefMod {mod.name}: {mod.kind} {mod.mode} latent "
               f"{mod.latent_t}x{mod.latent_h}x{mod.latent_w}, strength {float(strength):g}, "
               f"{int(mod.token_count):,} DiT tokens/step (no VAE encode).")
    return tokens, audio_rows


# ---------- core build (shared by both nodes) ----------

def _build_refs(
    width, height, length,
    ref_image_size="auto", ref_video_size="0.15MP", ref_qwen_size="0.1MP",
    ref_qwen_fps=_QWEN_FPS_DEFAULT, ref_qwen_max_frames=0, ref_resize_filter="bilinear",
    vae=None, audio_vae=None,
    ref_images=None, ref_videos=None, ref_video_audios=None, ref_audios=None, refs=None,
    label="CF Reference Generation", ref_video_fps=0.0, ref_video_use_own_audio=False,
    encode_cache=True, timings=None, refmods=None,
) -> dict:
    if timings is None:
        timings = {}
    frame_count = _temporal_shape(int(length))[0]

    ref_items: list[dict] = []
    ref_blocks: list[dict] = []
    ref_tokens = 0
    ref_audio_rows = 0
    ref_map_src: list[dict] = []

    def _tick(key: str, t0: float) -> None:
        timings[key] = timings.get(key, 0.0) + (time.perf_counter() - t0)

    def _refmod_phase(kinds) -> None:
        nonlocal ref_tokens, ref_audio_rows
        if not refmods:
            return
        t0 = time.perf_counter()
        tok, rows = _append_refmods(
            kinds, refmods, width=width, height=height, ref_image_size=ref_image_size,
            ref_qwen_size=ref_qwen_size, ref_qwen_fps=ref_qwen_fps, ref_qwen_max_frames=ref_qwen_max_frames,
            ref_resize_filter=ref_resize_filter, vae=vae, audio_vae=audio_vae, label=label,
            ref_items=ref_items, ref_blocks=ref_blocks, ref_map_src=ref_map_src)
        ref_tokens += tok
        ref_audio_rows += rows
        _tick("refmods", t0)

    named_images = [
        (key, img) for key, img in sorted((ref_images or {}).items(), key=lambda kv: _sort_key(kv[0]))
        if img is not None
    ]
    cable = [img for img in _normalize_refs(refs) if img is not None]
    if len(named_images) + len(cable) > 25:
        raise ValueError(f"{label}: at most 25 reference images (sockets + refs cable).")
    named_images.extend((f"refs[{i}]", img) for i, img in enumerate(cable))
    for name, img in named_images:
        h, w = int(img.shape[1]), int(img.shape[2])
        nominal_w, nominal_h = _image_budget(w, h, width, height, ref_image_size, snap=False)
        tw, th = _image_budget(w, h, width, height, ref_image_size, snap=True)
        _log_size(label, name, "ref image", ref_image_size, tw, th, nominal_w, nominal_h,
                  w, h, width, height, 1, exact=_norm_mode(ref_image_size) in ("max", "match-output", "matchoutput", "match", "native"))
        ref_tokens += _dit_tokens(1, tw, th)
        t0 = time.perf_counter()
        resized = _resize(img[:1], tw, th, ref_resize_filter)
        _tick("resize", t0)
        ref_items.append({"type": "image", "data": resized})
        ref_map_src.append({"kind": "image", "src": name})
        if vae is not None:
            t0 = time.perf_counter()
            recipe = None
            if encode_cache:
                recipe = ("image", _fingerprint(img), int(tw), int(th), "disabled",
                          str(ref_resize_filter or "bilinear"))
                z = _cache_get(vae, recipe)
            else:
                z = None
            if z is None:
                z = vae.encode(resized)
                if recipe is not None:
                    _cache_put(vae, recipe, z)
            else:
                cf_log(f"[{label}] {name}: VAE encode cache hit {tuple(z.shape)}.")
            _tick("vae", t0)
            ref_blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16, "latent": z})
    _refmod_phase(("image",))

    ref_video_audios = ref_video_audios or {}
    fp_cache: dict = {}
    _warn_orphan_audio(ref_videos, ref_video_audios, label)
    for name, value in sorted((ref_videos or {}).items(), key=lambda kv: _sort_key(kv[0])):
        if value is None:
            continue
        soundtrack = ref_video_audios.get("ref_video_audio_" + name.rsplit("_", 1)[-1])
        t0 = time.perf_counter()
        frames, src_fps, own_audio = _ref_video_source(value, ref_video_fps, name, label)
        _tick("decode", t0)
        src_full = frames
        if soundtrack is None and own_audio is not None and ref_video_use_own_audio:
            soundtrack = own_audio
        # Kept frames first: resize is per-frame, so resize-then-truncate == truncate-then-resize.
        t0 = time.perf_counter()
        n_in = int(frames.shape[0])
        idx = _resample_indices(n_in, src_fps, float(_FPS))
        identity = abs(float(src_fps) - float(_FPS)) < 1e-6
        n_avail = n_in if identity else len(idx)
        if n_avail > frame_count:
            cf_log(f"[{label}] {name}: {n_avail} frames ({n_avail / _FPS:.2f}s) truncated to "
                  f"output length {frame_count} frames ({frame_count / _FPS:.2f}s).")
        n = min(n_avail, frame_count)
        if n < 5:
            raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)")
        while n % 17 != 5:
            n -= 1
        frames = frames[:n] if identity else frames[torch.tensor(idx[:n], dtype=torch.long, device=frames.device)]
        _tick("resample", t0)
        vh, vw = int(frames.shape[1]), int(frames.shape[2])
        cw0, ch0 = _adapt_canvas(vw, vh)
        if vw * vh < cw0 * ch0:  # stock: sub-canvas refs keep pixels, snapped to 32
            cw0 = max(_CANVAS, round(vw / _CANVAS) * _CANVAS)
            ch0 = max(_CANVAS, round(vh / _CANVAS) * _CANVAS)
        nominal_w, nominal_h = _video_budget(cw0, ch0, width, height, ref_video_size, snap=False)
        cw, ch = _video_budget(cw0, ch0, width, height, ref_video_size, snap=True)
        _log_size(label, name, "ref video", ref_video_size, cw, ch, nominal_w, nominal_h,
                  cw0, ch0, width, height, n, exact=_norm_mode(ref_video_size) == "native")
        ref_tokens += _dit_tokens(n, cw, ch)
        recipe = None
        z_hit = None
        if vae is not None and encode_cache:
            # identity fit (no resample, no crop, no resize — the filter cannot matter)
            # uses a canonical token so a bilinear ref encode and a lanczos Masked Edit
            # encode of the same pixels hit the same cache entry.
            ident = identity and n == int(src_full.shape[0]) and (int(cw), int(ch)) == (int(src_full.shape[2]), int(src_full.shape[1]))
            recipe = ("px", fp_cache.setdefault(name, _fingerprint(src_full)),
                      tuple(range(n)) if identity else tuple(idx[:n]),
                      int(cw), int(ch), "disabled",
                      "identity" if ident else str(ref_resize_filter or "bilinear"))
            z_hit = _cache_get(vae, recipe)
        frames_rs = None
        if z_hit is None:
            t0 = time.perf_counter()
            frames_rs = _resize(frames, cw, ch, ref_resize_filter)
            _tick("resize", t0)
        if soundtrack is not None:
            ref_items.append({"type": "audio"})
            ref_map_src.append({"kind": "audio", "src": name + ":audio", "of": name, "s": round(n / _FPS, 2)})
        qwen_mode = _norm_mode(ref_qwen_size or "follow-video")
        if qwen_mode != "none":
            t0 = time.perf_counter()
            sample_idx = _qwen_sample_indices(n, ref_qwen_fps, ref_qwen_max_frames)
            qwen_src = frames_rs if frames_rs is not None else frames
            if frames_rs is None:
                qwen_src = _resize(frames[torch.tensor(sample_idx, dtype=torch.long, device=frames.device)],
                                   cw, ch, ref_resize_filter)
            else:
                qwen_src = qwen_src[sample_idx]
            qw, qh = cw, ch
            if qwen_mode not in ("follow-video", "native"):
                target = "0.2mp" if qwen_mode == "auto" else ref_qwen_size
                qw, qh = _video_budget(cw, ch, width, height, target, snap=False)
                if (qw, qh) != (cw, ch):
                    qwen_src = _resize(qwen_src, qw, qh, ref_resize_filter)
            _tick("qwen_prep", t0)
            cf_log(f"[{label}] {name}: Qwen {qw}x{qh} ({ref_qwen_size}), {len(sample_idx)} frames "
                  f"@ {float(ref_qwen_fps):g} fps, ~{_qwen_tokens(len(sample_idx), qw, qh)} vision tokens.")
            ref_items.append({"type": "video", "data": qwen_src,
                              "timestamps": [i / _FPS for i in sample_idx]})
            ref_map_src.append({"kind": "video", "src": name, "s": round(n / _FPS, 2)})
        else:
            ref_map_src.append({"kind": "video", "src": name, "s": round(n / _FPS, 2), "untagged": True})
        if vae is None:
            continue
        t0 = time.perf_counter()
        if z_hit is not None:
            cf_log(f"[{label}] {name}: VAE encode cache hit {tuple(z_hit.shape)}: resize + encode skipped.")
            z = z_hit
        else:
            z = vae.encode(frames_rs)
            if recipe is not None:
                _cache_put(vae, recipe, z)
        _tick("vae", t0)
        del frames_rs
        audio_latent, ref_audio_t = (None, 0)
        if soundtrack is not None and audio_vae is not None:
            t0 = time.perf_counter()
            audio_latent, ref_audio_t = _encode_audio_cached(
                audio_vae, soundtrack, n, encode_cache=encode_cache)
            ref_audio_rows += 2 * int(ref_audio_t)
            _tick("audio", t0)
        ref_blocks.append({"kind": "video_audio" if ref_audio_t else "video",
                           "latent_t": z.shape[2], "latent_h": ch // 16, "latent_w": cw // 16,
                           "ref_audio_t": ref_audio_t, "latent": z, "audio_latent": audio_latent})
    _refmod_phase(("video",))

    for aname, audio in sorted((ref_audios or {}).items(), key=lambda kv: _sort_key(kv[0])):
        if audio is None:
            continue
        ref_items.append({"type": "audio"})
        ref_map_src.append({"kind": "audio", "src": aname,
                            "s": round(int(audio["waveform"].shape[-1]) / int(audio["sample_rate"]), 2)})
        if audio_vae is not None:
            t0 = time.perf_counter()
            audio_latent, ref_audio_t = _encode_audio_cached(
                audio_vae, audio, encode_cache=encode_cache)
            ref_audio_rows += 2 * int(ref_audio_t)
            _tick("audio", t0)
            ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t, "audio_latent": audio_latent})
    _refmod_phase(("audio",))

    render_tokens = _dit_tokens(frame_count, int(width), int(height))
    target_audio_rows = 2 * int(_temporal_shape(frame_count)[2])
    if ref_tokens or ref_audio_rows:
        if render_tokens:
            cf_log(f"[{label}] step tokens: render {render_tokens:,} + refs {ref_tokens:,} = "
                  f"{render_tokens + ref_tokens:,} ({(render_tokens + ref_tokens) / render_tokens:.2f}x render).")
        cf_log(f"[{label}] all DiT rows (excl. text/guides): video {render_tokens + ref_tokens:,} + "
              f"audio {target_audio_rows + ref_audio_rows:,} = "
              f"{render_tokens + ref_tokens + target_audio_rows + ref_audio_rows:,}.")

    return {
        "version": _CF_REF_VERSION,
        "ref_items": ref_items,
        "ref_blocks": ref_blocks,
        "ref_map_src": ref_map_src,
        "width": int(width),
        "height": int(height),
        "length": int(length),
        "frame_count": int(frame_count),
        "step_tokens": {
            "render": int(render_tokens),
            "refs": int(ref_tokens),
            "video_total": int(render_tokens + ref_tokens),
            "audio_refs": int(ref_audio_rows),
            "audio_total": int(target_audio_rows + ref_audio_rows),
        },
    }


def _is_molmo_clip(clip) -> bool:
    """Duck-type the Molmo2 projected CLIP without importing its pack.

    Real Qwen CLIP objects have neither ``phase_b_vision`` nor ``runtime``,
    so this cannot false-positive; a future rename upstream falls back to
    labels-only behavior instead of crashing.
    """
    return (
        getattr(clip, "__class__", None) is not None
        and clip.__class__.__name__ == "MolmoProjectedCLIP"
        and hasattr(clip, "phase_b_vision")
        and hasattr(clip, "runtime")
    )


def _condition(clip, prompt, encoded, timings=None) -> list:
    if timings is None:
        timings = {}
    if _is_molmo_clip(clip):
        # Shallow copy only: the loader object is process-cached and shared
        # with the Generate Text node, so never mutate it in place.
        local = copy.copy(clip)
        local.phase_b_vision = True
        cf_log("[Keystone Reference Generation] Molmo projected CLIP detected; vision enabled.")
        clip = local
    t0 = time.perf_counter()
    tokens = clip.tokenize(prompt, minimax_ref_items=list(encoded["ref_items"]))
    timings["tokenize"] = timings.get("tokenize", 0.0) + (time.perf_counter() - t0)
    t0 = time.perf_counter()
    cond = clip.encode_from_tokens_scheduled(tokens)
    timings["text_encode"] = timings.get("text_encode", 0.0) + (time.perf_counter() - t0)
    blocks = list(encoded.get("ref_blocks", []))
    if blocks:
        cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": blocks})
    return cond


def _log_timing(label: str, timings, total: float, reused: bool = False) -> None:
    parts = ["encoded_refs reused"] if reused else []
    parts.extend(f"{k} {timings[k]:.2f}s" for k in _TIMING_KEYS if k in timings)
    cf_log(f"[{label}] timing: {', '.join(parts)}, total {total:.2f}s")


def _reuse_geometry(encoded, width, height, length, length_snap, label: str) -> tuple[int, int, int]:
    if not isinstance(encoded, dict) or encoded.get("version") != _CF_REF_VERSION \
            or "ref_items" not in encoded or "ref_blocks" not in encoded:
        raise TypeError(f"{label}: encoded_refs must come from CF Reference Encodes "
                        f"(got {type(encoded).__name__}).")
    ew, eh, el = int(encoded["width"]), int(encoded["height"]), int(encoded["length"])
    snapped = _snap_length(int(length), length_snap, label)
    if (ew, eh, el) != (int(width), int(height), int(snapped)):
        cf_log(f"[{label}] encoded_refs connected; using its geometry {ew}x{eh}, length {el} "
              f"(local {int(width)}x{int(height)}, length {int(length)} ignored).")
    return ew, eh, el


# ---------- shared schema fragments ----------

def _size_inputs() -> list:
    return [
        io.Int.Input("width", default=864, min=32, max=nodes.MAX_RESOLUTION, step=32,
                     tooltip="Daily 864x480 ~0.4MP. Raise only for the base of a later upscale pass."),
        io.Int.Input("height", default=480, min=32, max=nodes.MAX_RESOLUTION, step=32),
        io.Int.Input("length", default=124, min=5, max=3600, step=17,
                     tooltip="Frame count at 24 fps, snapped to the 17k+5 grid (124 = ~5s)."),
        io.Combo.Input("ref_image_size", options=list(_REF_IMAGE_SIZES), default="auto",
                       tooltip="Likeness budget. 'auto' = output match + VAE tile-snap. Fixed 0.1/0.2/0.6MP tiers are down-only from the source; 0.6MP can exceed the render for stronger likeness. 'match-output' exact stock, 'native' input floored to 32px, 'max' 2048 short-edge stock."),
    ]


def _ref_inputs() -> list:
    return [
        io.Autogrow.Input("ref_images", optional=True,
                          template=io.Autogrow.TemplatePrefix(
                              input=io.Image.Input("ref_image", tooltip="Reference image (likeness/concept)."),
                              prefix="ref_image_", min=0, max=9)),
        io.Autogrow.Input("ref_videos", optional=True,
                          template=io.Autogrow.TemplatePrefix(
                              input=io.MultiType.Input(
                                  io.Image.Input("ref_video", tooltip="Reference video: VIDEO (any fps, auto-resampled to 24) or IMAGE frames (assumed 24 fps unless ref_video_fps is set). Motion source; runs small by design."),
                                  types=[io.Image, io.Video]),
                              prefix="ref_video_", min=0, max=3)),
        io.Autogrow.Input("ref_video_audios", optional=True,
                          template=io.Autogrow.TemplatePrefix(
                              input=io.Audio.Input("ref_audio", tooltip="Soundtrack of the same-numbered ref_video (trimmed to kept frames). Without a matching ref_video it is ignored."),
                              prefix="ref_video_audio_", min=0, max=3)),
        io.Autogrow.Input("ref_audios", optional=True,
                          template=io.Autogrow.TemplatePrefix(
                              input=io.Audio.Input("ref_audio", tooltip="Standalone reference audio."),
                              prefix="ref_audio_", min=0, max=3)),
        io.Custom(CF_REFS_TYPE).Input("refs", optional=True,
                                      tooltip="Ordered refs cable from CF Image Bin (CF_REFS). Continues <Picture> numbering after the ref_images sockets, in bin order."),
        io.Custom(KEYSTONE_REFMODS_TYPE).Input("refmods", optional=True,
                                               tooltip="Saved references from Keystone Load RefMod. Their stored latents skip the VAE encode; each member continues the <Picture>/<Video>/<Audio> numbering of its type after the wired sockets."),
    ]


def _budget_inputs() -> list:
    return [
        io.Boolean.Input("ref_video_use_own_audio", default=False,
                         tooltip="Also use a wired VIDEO's own soundtrack when ref_video_audio_N is empty. Adds an <Audio j> label + ref audio tokens."),
        io.Float.Input("ref_video_fps", default=0.0, min=0.0, max=240.0, step=0.001,
                       tooltip="Source fps override for ref_video_N. 0 = auto (VIDEO frame rate; IMAGE assumed 24)."),
        io.Combo.Input("ref_video_size", options=list(_REF_VIDEO_SIZES), default="0.15MP",
                       tooltip="Motion budget, down-only from native adapt_canvas. Daily 0.15MP; 0.1/0.2MP lower tiers, 'auto' 0.75x linear capped at 0.4MP, 'match-output' render area, 0.6MP high, 'native' exact stock. Budget modes tile-snap; native does not."),
        io.Combo.Input("ref_qwen_size", options=list(_REF_QWEN_SIZES), default="0.1MP",
                       tooltip="Qwen vision size, down-only from the video ref (32px grid, no tile-snap). 0.1MP Daily, auto = 0.2MP, 0.4MP High, follow-video = native, none = VAE-only. Text-encode only; does not change per-step DiT cost."),
        io.Float.Input("ref_qwen_fps", default=_QWEN_FPS_DEFAULT, min=0.25, max=24.0, step=0.25,
                       tooltip="Qwen sampling rate. 1.0 is the daily (half the tokens of stock 2.0; VAE motion latents untouched). 2.0 + follow-video + lanczos = stock."),
        io.Int.Input("ref_qwen_max_frames", default=0, min=0, max=4096, step=1,
                     tooltip="Cap on Qwen frames per ref video. 0 = no cap; over the cap picks evenly across the clip."),
        io.Combo.Input("ref_resize_filter", options=list(_REF_RESIZE_FILTERS), default="bilinear",
                       tooltip="'bilinear' daily (~2-3x faster, indistinguishable after 16x VAE). 'lanczos' bit-identical to stock."),
    ]


def _snap_input() -> io.Combo.Input:
    return io.Combo.Input("length_snap", options=list(_SNAP_MODES), default="down", optional=True,
                          tooltip="Off-grid lengths: down trims, nearest picks closest (ties trim), up pads. On-grid lengths untouched.")


# ---------- nodes ----------

class KeystoneReferenceEncodes(io.ComfyNode):
    """Pre-encode H3 refs once so prompt edits skip the VAE encode."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KeystoneReferenceEncodes",
            display_name="Keystone Reference Encodes",
            category="Keystone/video",
            search_aliases=["cf reference encodes", "cf reference generation", "minimax reference", "h3 ref cache", "cuteandfunny"],
            description="Resize + VAE-encode MiniMax H3 reference images/videos/audio once. Wire into CF Reference Generation; prompt edits then reuse the cached encode. Geometry (width/height/length) is inherited downstream.",
            inputs=[
                io.Vae.Input("vae", tooltip="Video VAE used to encode reference images/videos."),
                io.Vae.Input("audio_vae", optional=True, tooltip="Audio VAE. Without it reference audio only conditions the text encoder."),
                *_size_inputs(),
                *_ref_inputs(),
                *_budget_inputs(),
                _snap_input(),
                io.Boolean.Input("encode_cache", default=True, optional=True,
                                 tooltip="Reuse identical image/video/audio VAE latents. Video hits also skip resize; output identical; off = always re-encode."),
            ],
            outputs=[
                io.Custom(CF_REF_ENCODED_TYPE).Output("encoded_refs", display_name="encoded_refs",
                                                      tooltip="Pre-encoded refs for CF Reference Generation. Built for this width/height/length."),
                io.String.Output(display_name="reference_map",
                                 tooltip="Compact JSON of the <Picture i>/<Video k>/<Audio j> labels these refs get."),
            ],
        )

    @classmethod
    def execute(cls, vae, width, height, length, ref_image_size="auto", ref_video_size="0.15MP",
                ref_qwen_size="0.1MP", ref_qwen_fps=_QWEN_FPS_DEFAULT, ref_qwen_max_frames=0,
                ref_resize_filter="bilinear", audio_vae=None,
                ref_images=None, ref_videos=None, ref_video_audios=None, ref_audios=None, refs=None,
                ref_video_fps=0.0, ref_video_use_own_audio=False, length_snap="down",
                encode_cache=True, refmods=None) -> io.NodeOutput:
        t_all = time.perf_counter()
        timings: dict = {}
        length = _snap_length(length, length_snap, "CF Reference Encodes")
        encoded = _build_refs(
            width, height, length, ref_image_size=ref_image_size, ref_video_size=ref_video_size,
            ref_qwen_size=ref_qwen_size, ref_qwen_fps=ref_qwen_fps, ref_qwen_max_frames=ref_qwen_max_frames,
            ref_resize_filter=ref_resize_filter, vae=vae, audio_vae=audio_vae,
            ref_images=ref_images, ref_videos=ref_videos, ref_video_audios=ref_video_audios,
            ref_audios=ref_audios, refs=refs, label="CF Reference Encodes",
            ref_video_fps=ref_video_fps, ref_video_use_own_audio=ref_video_use_own_audio,
            encode_cache=bool(encode_cache), timings=timings, refmods=refmods)
        _log_timing("CF Reference Encodes", timings, time.perf_counter() - t_all)
        return io.NodeOutput(encoded, _reference_map(encoded))


class KeystoneReferenceGeneration(io.ComfyNode):
    """From-scratch MiniMax H3 Reference to Video (daily 0.4MP, small video refs)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KeystoneReferenceGeneration",
            display_name="Keystone Reference Generation",
            category="Keystone/video",
            search_aliases=["cf reference generation", "cf ref to video", "minimax reference", "h3 ref2va", "cuteandfunny"],
            description="<Picture i> / <Video k> / <Audio j> reference conditioning for MiniMax H3 (from-scratch rebuild; daily 864x480 base, 0.15MP video refs, render-matched images with low/high tiers). Optionally takes pre-encoded refs so prompt edits skip the VAE encode.",
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae", optional=True, tooltip="Video VAE. Without it reference images/videos only condition the text encoder."),
                io.Vae.Input("audio_vae", optional=True, tooltip="Audio VAE. Without it reference audio only conditions the text encoder."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                *_size_inputs(),
                *_ref_inputs(),
                *_budget_inputs(),
                io.Custom(CF_REF_ENCODED_TYPE).Input("encoded_refs", optional=True,
                                                    tooltip="Pre-encoded refs from CF Reference Encodes. When connected this node skips its own ref processing (ref sockets / refs cable / vae / ref_* settings ignored) and only tokenizes + text-encodes. Geometry is inherited from the encode."),
                _snap_input(),
                io.Boolean.Input("encode_cache", default=True, optional=True,
                                 tooltip="Reuse identical image/video/audio VAE latents. Video hits also skip resize; output identical; off = always re-encode."),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Latent.Output(),
                io.String.Output(display_name="reference_map",
                                 tooltip="Compact JSON of the <Picture i>/<Video k>/<Audio j> labels the refs got."),
            ],
        )

    @classmethod
    def execute(cls, clip, prompt, width, height, length, ref_image_size="auto", ref_video_size="0.15MP",
                ref_qwen_size="0.1MP", ref_resize_filter="bilinear", vae=None, audio_vae=None,
                ref_images=None, ref_videos=None, ref_video_audios=None, ref_audios=None, refs=None,
                ref_qwen_fps=_QWEN_FPS_DEFAULT, ref_qwen_max_frames=0, encoded_refs=None,
                ref_video_fps=0.0, ref_video_use_own_audio=False, length_snap="down",
                encode_cache=True, refmods=None) -> io.NodeOutput:
        t_all = time.perf_counter()
        timings: dict = {}
        reused = encoded_refs is not None
        if reused:
            width, height, length = _reuse_geometry(encoded_refs, width, height, length, length_snap,
                                                    "CF Reference Generation")
            has_local = any(any(v is not None for v in (d or {}).values())
                            for d in (ref_images, ref_videos, ref_video_audios, ref_audios)
                            ) or bool(_normalize_refs(refs)) or bool(refmods)
            if has_local:
                cf_log("[Keystone Reference Generation] encoded_refs connected; ignoring local ref sockets / refs cable.")
            encoded = encoded_refs
        else:
            length = _snap_length(length, length_snap, "CF Reference Generation")
            encoded = _build_refs(
                width, height, length, ref_image_size=ref_image_size, ref_video_size=ref_video_size,
                ref_qwen_size=ref_qwen_size, ref_qwen_fps=ref_qwen_fps,
                ref_qwen_max_frames=ref_qwen_max_frames, ref_resize_filter=ref_resize_filter,
                vae=vae, audio_vae=audio_vae, ref_images=ref_images, ref_videos=ref_videos,
                ref_video_audios=ref_video_audios, ref_audios=ref_audios, refs=refs,
                label="CF Reference Generation", ref_video_fps=ref_video_fps,
                ref_video_use_own_audio=ref_video_use_own_audio, encode_cache=bool(encode_cache),
                timings=timings, refmods=refmods)
        latent, _ = _empty_av_latent(width, height, length)
        cond = _condition(clip, prompt, encoded, timings)
        _warn_ref_tags(prompt, encoded, "CF Reference Generation")
        _log_timing("CF Reference Generation", timings, time.perf_counter() - t_all, reused=reused)
        return io.NodeOutput(cond, latent, _reference_map(encoded))


_MMH3_MAX_PICTURES = 9  # shared socket cap (subset of official 100, matches Pruna 9)
_MMH3_MODELS = ["pruna-h3-image", "minimax-h3-image"]
_MMH3_REFS_SIZES = ["0.4MP", "1.0MP", "2.0MP", "native"]
_MMH3_REFS_PIXELS = {"0.4mp": 400_000, "1.0mp": 1_000_000, "2.0mp": 2_000_000}


def _area_target(w: int, h: int, pixels: int) -> tuple[int, int]:
    """Aspect-preserving scale (up or down) to ``pixels`` area, 32px grid."""
    scale = math.sqrt(float(pixels) / max(1, int(w) * int(h)))
    return (_snap32(int(w) * scale), _snap32(int(h) * scale))


def _condition_mmh3_official(clip, prompt, vision_frames, ref_blocks, timings=None):
    """Official Minimax-H3-Image conditioning: images + 'Picture %d: ' labels (core path)."""
    if timings is None:
        timings = {}
    if _is_molmo_clip(clip):
        local = copy.copy(clip)
        local.phase_b_vision = True
        cf_log("[CF MMH3 Image] Molmo projected CLIP detected; vision enabled.")
        clip = local
    t0 = time.perf_counter()
    tokens = clip.tokenize(prompt, images=list(vision_frames), picture_label="Picture %d: ")
    timings["tokenize"] = timings.get("tokenize", 0.0) + (time.perf_counter() - t0)
    t0 = time.perf_counter()
    cond = clip.encode_from_tokens_scheduled(tokens)
    timings["text_encode"] = timings.get("text_encode", 0.0) + (time.perf_counter() - t0)
    if ref_blocks:
        cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": list(ref_blocks)})
    return cond


def _run_mmh3_image(clip, prompt, width=0, height=0, vae=None, images=None, refs=None,
                    refs_size="1.0MP", encode_cache=True, model="pruna-h3-image") -> io.NodeOutput:
    """Shared CF MMH3 Image execute for both Pruna (default) and official Minimax."""
    label = "CF MMH3 Image"
    t_all = time.perf_counter()
    timings: dict = {}

    model_key = str(model or "pruna-h3-image").strip().lower()
    if model_key not in ("pruna-h3-image", "minimax-h3-image"):
        raise ValueError(f"{label}: model must be one of {_MMH3_MODELS} (got {model!r}).")
    official = model_key == "minimax-h3-image"

    pics: list[tuple[str, torch.Tensor, bool]] = []  # (name, frame, from_refs_cable)
    for key in sorted((images or {}), key=_sort_key):
        img = (images or {})[key]
        if img is None:
            continue
        if not isinstance(img, torch.Tensor) or img.ndim != 4:
            raise TypeError(f"{label}: {key} must be an IMAGE batch, got "
                            f"{type(img).__name__}.")
        if img.shape[0] == 1:
            pics.append((key, _as_single_image(img), False))
        else:  # a wired batch (e.g. Image Bin image_list) flattens in order
            cf_log(f"[{label}] {key}: batch of {int(img.shape[0])} flattened in order.")
            pics.extend((f"{key}[{f}]", img[f:f + 1].contiguous(), False)
                        for f in range(int(img.shape[0])))
    if refs is not None:
        if isinstance(refs, torch.Tensor) and refs.ndim == 4:
            cable = tuple(refs[i:i + 1].contiguous() for i in range(int(refs.shape[0])))
        else:
            cable = _normalize_refs(refs)
        pics.extend((f"refs[{i}]", fr, True) for i, fr in enumerate(cable))
    if len(pics) > _MMH3_MAX_PICTURES:
        raise ValueError(f"{label}: at most {_MMH3_MAX_PICTURES} pictures "
                         f"(got {len(pics)}).")
    if pics and vae is None:
        cf_log(f"[{label}] no VAE: pictures condition text only (vision, no DiT anchors).")

    area = (int(width or 0) * int(height or 0)) or (_MMH3_SIZE ** 2 if official else _PH3_SIZE ** 2)
    ref_items: list[dict] = []
    ref_blocks: list[dict] = []
    ref_map_src: list[dict] = []
    vision_frames: list[torch.Tensor] = []
    ref_tokens = 0
    first_vae_size: tuple[int, int] | None = None

    def _tick(key: str, t0: float) -> None:
        timings[key] = timings.get(key, 0.0) + (time.perf_counter() - t0)

    refs_mode = _norm_mode(refs_size) or "1.0mp"
    if refs_mode not in ("0.4mp", "1.0mp", "2.0mp", "native"):
        raise ValueError(f"{label}: refs_size must be one of {_MMH3_REFS_SIZES} "
                         f"(got {refs_size!r}).")
    for name, img, from_refs in pics:
        h, w = int(img.shape[1]), int(img.shape[2])
        if official:
            # Official core: vision short-edge == 1024, VAE short-edge in [1024, 2048].
            # refs_size does not apply (core has no cable concept); cable uses the same rule.
            vw, vh = _core_size_short_edge(w, h, _MMH3_SHORT_EDGE, _MMH3_SHORT_EDGE)
            tw, th = _core_size_short_edge(w, h, _MMH3_SHORT_EDGE, _MMH3_VAE_MAX)
            filt = "bicubic"
        else:
            vw, vh = _core_size_within_area(w, h, _PH3_VISION_PIXELS)
            if from_refs:
                if refs_mode == "native":
                    tw, th = _native_pixels(w, h)
                    filt = "bicubic"
                else:
                    tw, th = _area_target(w, h, _MMH3_REFS_PIXELS[refs_mode])
                    filt = "lanczos" if refs_mode == "2.0mp" else "bicubic"
            else:
                tw, th = _core_size_within_area(w, h, area)
                filt = "bicubic"
        t0 = time.perf_counter()
        vision = _resize(img, vw, vh, filt)
        full = vision if (vw, vh) == (tw, th) else _resize(img, tw, th, filt)
        _tick("resize", t0)
        ref_tokens += _dit_tokens(1, tw, th)
        via = f", refs {refs_mode}" if (from_refs and not official) else ""
        cf_log(f"[{label}] {name}: {w}x{h} -> latent {tw}x{th}, vision {vw}x{vh}"
               f"{via}, {_dit_tokens(1, tw, th):,} DiT tokens/step.")
        if first_vae_size is None:
            first_vae_size = (int(tw), int(th))
        if vae is not None:
            t0 = time.perf_counter()
            recipe = None
            z = None
            if encode_cache:
                recipe = ("mmh3-image", model_key, _fingerprint(img), int(tw), int(th), filt)
                z = _cache_get(vae, recipe)
            if z is None:
                z = vae.encode(full)
                if recipe is not None:
                    _cache_put(vae, recipe, z)
            else:
                cf_log(f"[{label}] {name}: VAE encode cache hit {tuple(z.shape)}.")
            _tick("vae", t0)
            ref_blocks.append({"kind": "image", "latent_h": int(th) // 16,
                               "latent_w": int(tw) // 16, "latent": z})
        ref_items.append({"type": "image", "data": vision})
        vision_frames.append(vision)
        ref_map_src.append({"kind": "image", "src": name})

    text = str(prompt or "")
    if pics and not official:
        text = text.strip() if _PH3_EDIT_VERBATIM.match(text) else _PH3_EDIT.format(text)
    lw, lh = int(width or 0), int(height or 0)
    if pics and not (lw and lh):
        lw, lh = first_vae_size
    if not (lw and lh):
        lw = lh = _MMH3_SIZE if official else _PH3_SIZE
    if official:
        latent = {"samples": torch.zeros([1, 24, 1, int(lh) // 16, int(lw) // 16],
                                         device=comfy.model_management.intermediate_device())}
    else:
        latent = _core_av_latent(int(lw), int(lh), 1, 2)
    encoded = {
        "version": _CF_REF_VERSION,
        "mmh3_image_edit": True,
        "ph3_image_edit": True,
        "model": model_key,
        "ref_items": ref_items,
        "ref_blocks": ref_blocks,
        "ref_map_src": ref_map_src,
        "width": int(lw),
        "height": int(lh),
        "length": 1,
        "frame_count": 1,
        "step_tokens": {
            "render": int(_dit_tokens(1, int(lw), int(lh))),
            "refs": int(ref_tokens),
            "video_total": int(_dit_tokens(1, int(lw), int(lh)) + ref_tokens),
            "audio_refs": 0,
            "audio_total": 0,
        },
    }
    if official:
        cond = _condition_mmh3_official(clip, text, vision_frames, ref_blocks, timings)
    else:
        cond = _condition(clip, text, encoded, timings)
    _warn_ref_tags(text, encoded, label)
    _log_timing(label, timings, time.perf_counter() - t_all)
    return io.NodeOutput(cond, latent, _reference_map(encoded))


def _mmh3_inputs(with_model: bool) -> list:
    inputs = [
        io.Clip.Input("clip"),
        io.Vae.Input("vae", optional=True,
                     tooltip="VAE for DiT ref anchors. Optional: without it pictures still "
                             "condition text only (vision, no DiT anchors), like core."),
        io.String.Input("prompt", multiline=True, dynamic_prompts=True,
                        tooltip="Pruna: bare instruction gets \"Edit <Picture 1>. \" in front "
                                "unless it already starts with \"Edit <Picture N>\" or a "
                                "subject_definitions brief. Official: used as-is."),
    ]
    if with_model:
        inputs.append(
            io.Combo.Input("model", options=list(_MMH3_MODELS), default="pruna-h3-image",
                           tooltip="pruna-h3-image: 2912^2 output, Edit prefix, AV latent. "
                                   "minimax-h3-image: official 2048, no prefix, pure image latent."))
    inputs.extend([
        io.Int.Input("width", default=0, min=0, max=nodes.MAX_RESOLUTION, step=32,
                     tooltip="0 = image_1 sized for the model (2912^2 Pruna / 2048 Minimax); "
                             "else the edit renders at this size. T2I without images renders "
                             "the model default."),
        io.Int.Input("height", default=0, min=0, max=nodes.MAX_RESOLUTION, step=32),
        io.Autogrow.Input("images", optional=True,
                          template=io.Autogrow.TemplateNames(
                              io.Image.Input("image"),
                              names=[f"image_{i}" for i in range(1, _MMH3_MAX_PICTURES + 1)],
                              min=0)),
        io.Custom(CF_REFS_TYPE).Input("refs", optional=True,
                                       tooltip="Ordered refs cable from CF Image Bin. "
                                               "Continues <Picture> numbering after the image "
                                               "sockets, in bin order."),
        io.Combo.Input("refs_size", options=list(_MMH3_REFS_SIZES), default="1.0MP",
                       tooltip="Pruna only: latent size for the refs cable (sockets stay at "
                               "the output area). Official ignores this (1024-2048 short edge)."),
        io.Boolean.Input("encode_cache", default=True, optional=True,
                         tooltip="Reuse identical image VAE latents. Output identical; "
                                 "off = always re-encode."),
    ])
    return inputs


class KeystoneMMH3Image(io.ComfyNode):
    """Still-image edit conditioning for Pruna H3 Image and official Minimax H3 Image.

    image_1 is the picture to edit, the rest are references (<Picture 1>, ...).
    Pruna (default, p-h3-image semantics): 2912^2 output, 1MP vision, \"Edit <Picture 1>. \" prefix unless verbatim, AV latent (video+audio).
    Official (minimax-h3-image): 2048 default, short-edge 1024 vision / 1024-2048 VAE, no prefix (Picture labels), pure image latent.
    Batches (e.g. CF Image Bin image_list) flatten in order. No video/audio.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KeystoneMMH3Image",
            display_name="CF MMH3 Image",
            category="Keystone/image",
            search_aliases=["cf mmh3", "cf mmh3 image", "minimax h3 image", "mmh3 image edit",
                            "cf image edit", "cf ph3", "p-h3 image edit", "ph3 conditioning",
                            "cuteandfunny"],
            description=("Pruna H3 Image + official Minimax H3 Image edit conditioning: "
                         "prompt + images -> conditioning + single-frame latent. \"model\" picks "
                         "pruna-h3-image (2912^2, Edit prefix, AV latent) or minimax-h3-image "
                         "(2048, no prefix, pure image latent). image_1 is edited, the rest are "
                         "references. Batches flatten in order. No video/audio: stills only."),
            inputs=_mmh3_inputs(with_model=True),
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Latent.Output(),
                io.String.Output(display_name="reference_map",
                                 tooltip="Compact JSON of the <Picture i> labels the refs got."),
            ],
        )

    @classmethod
    def execute(cls, clip, prompt, model="pruna-h3-image", width=0, height=0, vae=None,
                images=None, refs=None, refs_size="1.0MP", encode_cache=True) -> io.NodeOutput:
        return _run_mmh3_image(clip, prompt, width=width, height=height, vae=vae, images=images,
                               refs=refs, refs_size=refs_size, encode_cache=encode_cache, model=model)
