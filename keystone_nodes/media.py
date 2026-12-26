import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import av
from av.video.reformatter import ColorPrimaries, ColorRange, ColorTrc
import folder_paths
import node_helpers
import nodes
import numpy as np
import torch
import torch.nn.functional as _CF_F
from PIL import Image, ImageOps
from typing_extensions import override

import comfy.audio
import comfy.ldm.minimax.model
import comfy.model_management
import comfy.nested_tensor
import comfy.patcher_extension
import comfy.utils
from comfy.cli_args import args
from comfy_api.latest import ComfyExtension, Input, InputImpl, Types, io, ui
from .log import cf_log, cf_warn
# Shared tensor fingerprint + VAE latent cache (also used by cf_reference.py, so a
# ref cable and Masked Edit's identical source pixels encode once across nodes).
from .cache import ENCODE_CACHE as _CF_ENCODE_CACHE
from .cache import fingerprint as _cf_tensor_fingerprint
from .cache import cache_get as _cf_encode_cache_get
from .cache import cache_put as _cf_encode_cache_put
from .cache import vae_encode_cached as _cf_vae_encode_cached
from comfy_extras.nodes_minimax_h3 import FPS as _H3_FPS
from comfy_extras.nodes_minimax_h3 import MiniMaxH3LatentUpscaleWithModel
from comfy_extras.nodes_minimax_h3 import align_frame_count as _h3_align_frame_count
from comfy_extras.nodes_minimax_h3 import _empty_av_latent as _h3_empty_av_latent
from comfy_extras.nodes_minimax_h3 import _encode_ref_audio as _h3_encode_ref_audio
from comfy_extras.nodes_minimax_h3 import _resize as _h3_resize
from comfy_extras.nodes_minimax_h3 import temporal_shape as _h3_temporal_shape
from comfy_extras.nodes_post_processing import ResizeType
from comfy_extras.nodes_video import preview_input_video, save_video_preview


_SIZE_MULTIPLES = (4, 8, 16, 32, 64, 128)

# UniRatio-style aspect + sizing vocabulary (self-contained; no UniResize import).
_H3_ASPECT_RATIOS = {
    "1:1": (1, 1),
    "5:4": (5, 4),
    "4:5": (4, 5),
    "4:3": (4, 3),
    "3:4": (3, 4),
    "3:2": (3, 2),
    "2:3": (2, 3),
    "16:10": (16, 10),
    "10:16": (10, 16),
    "16:9": (16, 9),
    "9:16": (9, 16),
    "2:1": (2, 1),
    "1:2": (1, 2),
    "21:9": (21, 9),
    "9:21": (9, 21),
    "32:9": (32, 9),
    "9:32": (9, 32),
    "3:1": (3, 1),
    "1:3": (1, 3),
}
_H3_RATIO_NAMES = list(_H3_ASPECT_RATIOS)
_H3_SIZE_MULTIPLES = ["disabled", "8", "16", "32", "64"]
_H3_EXPLICIT_SIZE_MODES = {
    ResizeType.SCALE_DIMENSIONS,
    ResizeType.MATCH_SIZE,
    ResizeType.SCALE_BY,
}


def _snap_multiple(n: int, multiple: int) -> int:
    multiple = max(1, int(multiple))
    n = max(1, int(n))
    snapped = ((n + multiple // 2) // multiple) * multiple
    if snapped < multiple:
        snapped = multiple
    return snapped


def _duration_seconds(total_frames: int, frame_rate, as_float: bool):
    fps = float(frame_rate) if frame_rate else 0.0
    seconds = (int(total_frames) / fps) if fps > 0 else 0.0
    return _duration_from_seconds(seconds, as_float)


def _duration_from_seconds(seconds: float, as_float: bool):
    seconds = float(seconds or 0.0)
    if as_float:
        return seconds
    return int(math.floor(seconds + 0.5))


def _apply_duration_extend(images: torch.Tensor, frame_rate, extend: float):
    """Hold the last frame for ``extend`` seconds past the loaded clip.

    Source duration is the unextended frame grid (frames / fps) and is frozen
    before any padding. The duration output is that locked value plus
    ``extend``, not a re-count of the padded batch, so changing the extension
    cannot move the source length. Returns
    ``(extended_images, source_images, locked_source_seconds, output_seconds)``.
    """
    n = int(images.shape[0]) if images is not None and images.ndim >= 1 else 0
    fps = float(frame_rate) if frame_rate else 0.0
    if n < 1 or fps <= 0:
        return images, images, 0.0, 0.0
    locked = n / fps
    extend = max(0.0, float(extend or 0.0))
    if extend <= 0:
        return images, images, locked, locked
    target = locked + extend
    target_frames = max(n + 1, int(round(target * fps)))
    extra = target_frames - n
    tail = images[-1:].expand(extra, *images.shape[1:]).contiguous()
    extended = torch.cat((images, tail), dim=0)
    return extended, images, locked, target


_H3_SNAP_MODES = ["down", "nearest", "up"]
_H3_PAD_MODES = ["reflect", "hold"]


def _h3_is_grid(n: int) -> bool:
    n = int(n)
    return n >= 5 and n % 17 == 5


def _h3_snap_target(n: int, mode: str = "down") -> int:
    """Target length on the MiniMax H3 17k+5 grid (n % 17 == 5, min 5).

    down: largest valid <= n (trim only; pads only when n < 5).
    up: smallest valid >= n (stock ``align_frame_count``).
    nearest: closest; a tie goes DOWN (trim beats pad).
    Already-valid lengths are returned unchanged.
    """
    n = max(1, int(n))
    if _h3_is_grid(n):
        return n
    up = int(_h3_align_frame_count(n))
    down = n - ((n - 5) % 17) if n >= 5 else 5
    mode = str(mode or "down").strip().lower()
    if mode == "up":
        return up
    if mode == "nearest":
        return down if (n - down) <= (up - n) else up
    return down


def _h3_nearest_frame_count(n: int) -> int:
    """Back-compat alias: nearest 17k+5 length (tie -> trim down)."""
    return _h3_snap_target(n, "nearest")


def _h3_pad_index(n: int, target: int, pad_mode: str = "reflect") -> torch.Tensor:
    """Indices (len target) into a length-n sequence: identity, then reflect (ping-pong,
    no repeated edge frame) or hold-last for the padded tail; trimming keeps the head."""
    n, target = int(n), int(target)
    if target <= n:
        return torch.arange(target, dtype=torch.long)
    idx = list(range(n))
    if str(pad_mode) == "reflect" and n >= 2:
        period = 2 * (n - 1)
        for j in range(n, target):
            k = j % period
            idx.append(k if k < n else period - k)
    else:
        idx.extend([n - 1] * (target - n))
    return torch.tensor(idx, dtype=torch.long)


def _h3_fit_frames(x: torch.Tensor, target: int, pad_mode: str = "reflect") -> torch.Tensor:
    """Trim the tail to ``target`` or pad by reflect/hold (dim 0). Never pads with blanks."""
    n = int(x.shape[0])
    if n == int(target):
        return x
    if n > int(target):
        return x[: int(target)].contiguous()
    return x[_h3_pad_index(n, target, pad_mode).to(x.device)].contiguous()


def _h3_fit_audio(audio: dict | None, n_frames: int, fps: float = 24.0, pad_mode: str = "reflect") -> dict | None:
    """Trim / pad a soundtrack to exactly n_frames / fps seconds. Padding mirrors the
    tail (reflect) for both pad modes - a held sample would be a DC click, silence a gap."""
    if not audio:
        return audio
    wav = audio.get("waveform")
    sr = int(audio.get("sample_rate") or 0)
    if wav is None or sr <= 0 or not fps or float(fps) <= 0:
        return audio
    need = max(1, int(round(int(n_frames) * sr / float(fps))))
    have = int(wav.shape[-1])
    if have == need:
        return audio
    out = dict(audio)
    if have > need:
        out["waveform"] = wav[..., :need].contiguous()
    elif have > 0:
        idx = _h3_pad_index(have, need, "reflect").to(wav.device)
        out["waveform"] = wav.index_select(-1, idx).contiguous()
    return out


def _apply_h3_length_snap(images: torch.Tensor, frame_rate, duration_float: bool,
                          mode: str = "down", pad_mode: str = "reflect"):
    """Snap frames to the H3 17k+5 grid (``mode``), duration = total_frames / fps.
    Returns ``(images, total_frames, duration)``."""
    n = int(images.shape[0]) if images is not None and images.ndim >= 1 else 0
    fps = float(frame_rate) if frame_rate else 0.0
    if n < 1:
        return images, 0, _duration_from_seconds(0.0, bool(duration_float))
    target = _h3_snap_target(n, mode)
    images = _h3_fit_frames(images, target, pad_mode)
    duration = _duration_seconds(target, fps, bool(duration_float))
    return images, int(target), duration


def _h3_snap_note(label: str, n: int, target: int, mode: str, pad_mode: str, why: str = "") -> str:
    if n == target:
        return ""
    if target < n:
        msg = f"{n}f -> {target}f (trimmed {n - target} tail frames, {(n - target) / _H3_FPS:.2f}s; snap {mode})"
    else:
        msg = f"{n}f -> {target}f (padded {target - n} frames by {pad_mode}, {(target - n) / _H3_FPS:.2f}s; snap {mode})"
    line = f"[{label}] WARNING length not on the 17k+5 grid: {msg}{'; ' + why if why else ''}"
    cf_log(line)
    return msg


def _scale_short_side_size(width: int, height: int, short_side: int, multiple: int = 32) -> tuple[int, int]:
    width = max(1, int(width))
    height = max(1, int(height))
    if short_side <= 0:
        tw, th = width, height
    elif height <= width:
        th = short_side
        tw = max(1, round(width * short_side / height))
    else:
        tw = short_side
        th = max(1, round(height * short_side / width))
    return _snap_multiple(tw, multiple), _snap_multiple(th, multiple)


# --- CF megapixels engine (CM Load Video learnings, standalone port) ---
_CF_RESIZE_FILTERS = ["bicubic", "lanczos", "bilinear", "nearest-exact", "area"]
_CF_FRAME_INTERPS = ["nearest", "blend"]
_CF_EOF_MODES = ["hold", "loop"]
_CF_IMAGE_EXTS = frozenset({".gif", ".webp", ".apng", ".png", ".avif", ".jpg", ".jpeg",
                            ".bmp", ".tiff", ".tif", ".qoi"})
_CF_VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".gif", ".mpg", ".mpeg",
                 ".wmv", ".flv", ".webp", ".apng", ".png", ".jpg", ".jpeg", ".bmp", ".avif",
                 ".tiff", ".tif", ".qoi",
                 ".ts", ".m2ts", ".mts", ".ogv", ".3gp", ".asf", ".vob", ".mxf")
_CF_AV_INTERP = {
    "nearest-exact": "POINT",
    "bilinear": "BILINEAR",
    "bicubic": "BICUBIC",
    "area": "AREA",
    "lanczos": "LANCZOS",
}


def _cf_scale_megapixels(width: int, height: int, megapixels: float, multiple: int = 32) -> tuple[int, int]:
    """Target total size in MP, aspect locked to source, snapped to multiple (H3 = 32)."""
    width, height = max(1, int(width)), max(1, int(height))
    mp = max(0.0, float(megapixels or 0.0))
    if mp <= 0:
        tw, th = width, height
    else:
        import math as _math
        sc = _math.sqrt(mp * 1_000_000 / (width * height))
        tw, th = max(1, round(width * sc)), max(1, round(height * sc))
    return _snap_multiple(tw, multiple), _snap_multiple(th, multiple)


def _cf_video_files() -> list[str]:
    d = folder_paths.get_input_directory()
    out = []
    for root, _, files in os.walk(d):
        for f in files:
            if f.lower().endswith(_CF_VIDEO_EXT):
                out.append(os.path.relpath(os.path.join(root, f), d).replace(os.sep, "/"))
    return sorted(out) or [""]


def _cf_av_interp(name: str):
    key = _CF_AV_INTERP.get(str(name), "BICUBIC")
    return getattr(av.video.reformatter.Interpolation, key, av.video.reformatter.Interpolation.BICUBIC)


def _cf_pil_filter(name: str):
    from PIL import Image
    return {"bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS, "bilinear": Image.BILINEAR,
            "nearest-exact": Image.NEAREST, "area": Image.BOX}.get(str(name), Image.BICUBIC)


def _cf_pil_probe(path: str) -> dict:
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        n = getattr(im, "n_frames", 1) or 1
        durs: list[float] = []
        canvas_w, canvas_h = None, None
        for i in range(n):
            try:
                im.seek(i)
            except EOFError:
                break
            if canvas_w is None:
                # Canvas size from the first frame. GIF/WebP/APNG frames can be
                # partial-region deltas; im.size stays the full canvas, but an
                # exif-transposed copy of a later partial frame must never be
                # used for sizing.
                canvas_w, canvas_h = int(im.size[0]), int(im.size[1])
            ms = im.info.get("duration", 100)
            try:
                ms = float(ms)
            except (TypeError, ValueError):
                ms = 100.0
            if not ms or ms <= 0:
                ms = 100.0
            durs.append(ms / 1000.0)
        if not durs:
            raise ValueError(f"[Keystone Load Video] no frames in {path}")
        if canvas_w is None:
            canvas_w, canvas_h = int(im.size[0]), int(im.size[1])
        if len(durs) <= 1:
            # Stills only: honour EXIF orientation (JPEG). Animated formats
            # (GIF/WebP/APNG) carry no EXIF orientation; transposing breaks
            # their delta-frame compositing state, so never touch them.
            try:
                im.seek(0)
                w, h = ImageOps.exif_transpose(im).size
            except Exception:
                w, h = canvas_w, canvas_h
        else:
            w, h = canvas_w, canvas_h
        animated = bool(getattr(im, "is_animated", len(durs) > 1))
    if not animated:
        return {"src_fps": 24.0, "duration": 1.0 / 24.0, "width": int(w), "height": int(h),
                "has_audio": False, "pil": True, "pil_frames": 1, "pil_durations": [1.0 / 24.0]}
    total = sum(durs)
    fps = len(durs) / total if total > 0 else 24.0
    return {"src_fps": float(fps), "duration": float(total), "width": int(w), "height": int(h),
            "has_audio": False, "pil": True, "pil_frames": len(durs), "pil_durations": durs}


def _cf_probe(path: str) -> dict:
    ext = os.path.splitext(path)[1].lower()
    if ext in _CF_IMAGE_EXTS:
        # GIF/WebP/APNG/stills: Pillow owns these. Never fall through to
        # PyAV here — av.open on animated WebP logs InvalidDataError noise and
        # on odd stills (QOI/AVIF/truncated) can stall the probe, leaving the
        # UI stuck on "probing". Let PIL errors raise directly.
        try:
            return _cf_pil_probe(path)
        except Exception as exc:
            raise ValueError(f"[Keystone Load Video] cannot probe {path}: {exc}") from exc
    try:
        with av.open(path, mode="r") as c:
            vs = c.streams.video[0]
            fps = float(vs.average_rate or vs.guessed_rate or 0) or 30.0
            if vs.duration is not None and vs.time_base is not None:
                dur = float(vs.duration * vs.time_base)
            elif c.duration is not None:
                dur = float(c.duration / av.time_base)
            elif vs.frames:
                dur = vs.frames / fps
            else:
                dur = 0.0
            w, h = int(vs.codec_context.width), int(vs.codec_context.height)
            try:
                for fr in c.decode(video=0):
                    if _rotation_quadrant(fr) % 2:
                        w, h = h, w
                    break
            except Exception:
                pass
            meta = {"src_fps": fps, "duration": dur, "width": w, "height": h,
                    "has_audio": len(c.streams.audio) > 0, "pil": False}
    except Exception:
        meta = None
    if meta is None or meta["duration"] <= 0:
        try:
            pil = _cf_pil_probe(path)
            if meta is not None:
                pil["has_audio"] = bool(meta.get("has_audio"))
            return pil
        except Exception:
            pass
    if meta is None:
        raise ValueError(f"[Keystone Load Video] cannot probe {path}")
    return meta


def _cf_plan_times(src_fps: float, src_duration: float, fps: float, start: float, trim: float) -> tuple[list[float], float]:
    out_fps = float(fps) if fps and fps > 0 else float(src_fps or 30.0)
    start = max(0.0, float(start or 0.0))
    end = src_duration if src_duration > 0 else math.inf
    if trim and trim > 0:
        end = min(end, start + float(trim))
    step = 1.0 / out_fps
    times, t = [], start
    limit = 10_000_000
    while t + 1e-6 < end and len(times) < limit:
        times.append(t)
        t += step
        if end is math.inf and len(times) > 2_000_000:
            break
    return times, out_fps


def _cf_resolve_loop(times: list[float], duration: float, eof_mode: str):
    n = len(times)
    if str(eof_mode).lower() != "loop" or duration <= 0:
        return list(times), None
    step = float(times[1] - times[0]) if n > 1 else 0.0
    if step <= 0:
        return list(times), None
    s = float(times[0])
    if s >= duration:
        s = s % duration
    span = duration - s
    if span <= 0:
        return list(times), None
    head = [s + k * step for k in range(n) if s + k * step < duration - 1e-9]
    if not head:
        head = [s]
    m = len(head)
    if m >= n:
        return head[:n], None
    tail = []
    for k in range(m, n):
        p = (s + k * step - s) % span
        tail.append(min(m - 1, int(round(p / step))))
    return head, tail


# swscale's nv12->rgb path differs from its yuv420p->rgb path (chroma
# upsampling), so NVDEC's downloaded frames must first be plane-reordered to
# the pix_fmt a software decoder would have produced; the reorder is lossless
# and makes the rgb output bit-identical to software decode.
_HW_PIX_TO_SW = {"nv12": "yuv420p", "nv16le": "yuv422p", "nv24le": "yuv444p", "p010le": "yuv420p10le"}


def _cf_parse_crop(crop, src_w: int, src_h: int) -> tuple[int, int, int, int] | None:
    """Parse a fixed spatial crop against ``(src_w, src_h)``.

    Accepts ``"x,y,w,h"`` in source pixels or ``"n:x,y,w,h"`` in normalized
    ``[0, 1]`` coordinates (the interactive editor writes pixels when the
    source size is known, normalized for browser-unplayable files).
    Empty, invalid, zero-size, or full-frame values return ``None``.
    """
    src_w, src_h = max(1, int(src_w)), max(1, int(src_h))
    if not isinstance(crop, str):
        return None
    s = crop.strip()
    if not s:
        return None
    low = s.lower()
    is_norm = low.startswith("n:")
    if low.startswith("norm:"):
        is_norm, s = True, s[5:].strip()
    elif is_norm:
        s = s[2:].strip()
    parts = [p.strip() for p in (s.split(",") if "," in s else s.split()) if p.strip()]
    if len(parts) != 4:
        return None
    try:
        x, y, w, h = (float(p) for p in parts)
    except ValueError:
        return None
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    if is_norm:
        px = int(round(max(0.0, min(1.0, x)) * src_w))
        py = int(round(max(0.0, min(1.0, y)) * src_h))
        pw = int(round(max(0.0, min(1.0, w)) * src_w))
        ph = int(round(max(0.0, min(1.0, h)) * src_h))
    else:
        px, py, pw, ph = int(round(x)), int(round(y)), int(round(w)), int(round(h))
    if pw <= 0 or ph <= 0:
        return None
    x0 = max(0, min(src_w - 1, px))
    y0 = max(0, min(src_h - 1, py))
    x1 = max(x0 + 1, min(src_w, px + pw))
    y1 = max(y0 + 1, min(src_h, py + ph))
    cw, ch = x1 - x0, y1 - y0
    if x0 == 0 and y0 == 0 and cw == src_w and ch == src_h:
        return None
    return (x0, y0, cw, ch)


def _cf_convert_av(frame, out_w: int, out_h: int, interp, crop_rect=None) -> np.ndarray:
    sw_fmt = _HW_PIX_TO_SW.get(frame.format.name)
    if sw_fmt:
        frame = frame.reformat(format=sw_fmt)
    rot = _rotation_quadrant(frame)
    if rot or crop_rect is not None:
        arr = frame.to_ndarray(format="rgb24")
        if rot:
            arr = np.ascontiguousarray(np.rot90(arr, k=rot, axes=(0, 1)))
        if crop_rect is not None:
            cx, cy, cw, ch = crop_rect
            fh, fw = arr.shape[0], arr.shape[1]
            x0 = max(0, min(fw - 1, cx))
            y0 = max(0, min(fh - 1, cy))
            x1 = max(x0 + 1, min(fw, cx + cw))
            y1 = max(y0 + 1, min(fh, cy + ch))
            arr = np.ascontiguousarray(arr[y0:y1, x0:x1])
        if arr.shape[1] != out_w or arr.shape[0] != out_h:
            vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
            arr = vf.reformat(width=out_w, height=out_h, format="rgb24", interpolation=interp).to_ndarray()
        return arr
    if out_w != frame.width or out_h != frame.height:
        frame = frame.reformat(width=out_w, height=out_h, format="rgb24", interpolation=interp)
    else:
        frame = frame.reformat(format="rgb24")
    return frame.to_ndarray()


# --- NVDEC-routed video open (shared by every PyAV decode path) ---
#
# One helper for all input av.open calls, routed by measured codec policy
# (below): HEVC/VP9 at 720p+ on CUDA/NVDEC, everything else on multithreaded
# software with zero CUDA cost. HWAccel keeps allow_software_fallback=True so
# streams cuvid cannot handle fall back per stream inside ffmpeg; frames are
# downloaded to system memory by PyAV (is_hw_owned=False) and plane-reordered
# to the software pix_fmt (_HW_PIX_TO_SW) before conversion, so output is
# bit-identical to software decode. NVDEC is a separate engine from the SMs,
# so decoding never fights ComfyUI sampling for GPU compute. A device-level
# open failure disables NVDEC for the process (only the first open pays the
# probe). Mirrors _nvenc_encoder_available on the encode side.
_CF_HWACCEL = None  # None = not probed yet; False = probed, software only; else HWAccel
# Codec-aware policy, measured on this box (240f clips; GPU concurrently busy,
# which is the realistic case since NVDEC contends then while software decode
# never does): hevc 1080p 112->408 fps and hevc 4K 53->157 fps on NVDEC (2.6-2.8x);
# vp9 1080p 336->520 fps (1.7x); h264 is FASTER on threaded software at every
# size (720p 1455 vs 820, 4K 134 vs 109 fps) and av1/dav1d is a wash (~2200 fps
# both). cuvid is also latency-bound on small frames (256x144: sw 0.08s vs hw
# 0.23s), so even the winning codecs stay software below ~720p area.
_CF_NVDEC_CODECS = frozenset({"hevc", "vp9"})
_CF_NVDEC_MIN_AREA = 600_000


def _cf_hwaccel():
    global _CF_HWACCEL
    if _CF_HWACCEL is None:
        try:
            from av.codec.hwaccel import HWAccel, hwdevices_available
            _CF_HWACCEL = HWAccel(device_type="cuda", allow_software_fallback=True) \
                if "cuda" in hwdevices_available() else False
        except Exception:
            _CF_HWACCEL = False
    return _CF_HWACCEL or None


def _cf_open_video_input(path: str):
    """``av.open(path, mode='r')`` routed to NVDEC only for the codecs/size
    where it measurably wins (see _CF_NVDEC_CODECS); software otherwise, with
    zero CUDA cost.

    The cheap metadata-only open decides (no codec context, no CUDA). Streams
    cuvid cannot handle fall back per stream inside ffmpeg
    (allow_software_fallback); a device-level failure disables NVDEC for the
    process so only one open pays the probe.
    """
    hw = _cf_hwaccel()
    container = av.open(path, mode="r")
    try:
        vs = container.streams.video[0]
        codec = str(vs.codec_name or "")
        area = int(vs.width or 0) * int(vs.height or 0)
    except (IndexError, AttributeError):
        codec, area = "", 0
    if hw is None or codec not in _CF_NVDEC_CODECS or area < _CF_NVDEC_MIN_AREA:
        return container
    container.close()
    try:
        return av.open(path, mode="r", hwaccel=hw)
    except Exception:
        global _CF_HWACCEL
        _CF_HWACCEL = False
        cf_log(f"[Keystone Load Video] NVDEC open failed for {os.path.basename(path)}; "
               "using software decode for this run.")
        return av.open(path, mode="r")


def _cf_decode_audio(path: str, t0: float, t1: float):
    chunks, rate = [], 0
    with av.open(path, mode="r") as c:
        a = c.streams.audio[0]
        res = av.audio.resampler.AudioResampler(format="fltp")
        if t0 > 1.0:
            try:
                c.seek(int(max(0.0, t0 - 1.0) / a.time_base), stream=a, backward=True)
            except Exception:
                c.seek(0)
        lead_skip = None
        for af in c.decode(audio=0):
            at = af.time if af.time is not None else 0.0
            sr = int(af.sample_rate or a.rate or 0)
            dur = af.samples / sr if sr else 0.0
            if at + dur <= t0:
                continue
            if at >= t1:
                break
            if lead_skip is None:
                lead_skip = max(0, int(round((t0 - at) * sr))) if sr else 0
            for rf in res.resample(af):
                chunks.append(rf.to_ndarray())
                rate = int(rf.sample_rate or sr or 1)
        if chunks and lead_skip:
            chunks[0] = chunks[0][:, lead_skip:]
    return chunks, rate


def _cf_load_pil_native(path, out_w: int, out_h: int, filt, info, crop_rect=None):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        n_src = int(info.get("pil_frames") or getattr(im, "n_frames", 1) or 1)
        durs = list(info.get("pil_durations") or [0.1] * n_src)
        animated = n_src > 1 or bool(getattr(im, "is_animated", False))
        native, src_starts = [], []
        acc = 0.0
        for i in range(n_src):
            try:
                im.seek(i)
            except EOFError:
                break
            if animated:
                # Sequential seek + direct convert preserves GIF/APNG/WebP
                # delta-frame compositing. ImageOps.exif_transpose() breaks
                # that state (frames decode as stale partial regions), so it
                # must only run on single-frame stills.
                fr = im.convert("RGBA")
            else:
                fr = ImageOps.exif_transpose(im).convert("RGBA")
            if crop_rect is not None:
                cx, cy, cw, ch = crop_rect
                fw, fh = fr.size
                x0 = max(0, min(fw - 1, cx))
                y0 = max(0, min(fh - 1, cy))
                x1 = max(x0 + 1, min(fw, cx + cw))
                y1 = max(y0 + 1, min(fh, cy + ch))
                fr = fr.crop((x0, y0, x1, y1))
            if fr.size != (out_w, out_h):
                fr = fr.resize((out_w, out_h), filt)
            bg = Image.new("RGB", fr.size, (0, 0, 0))
            bg.paste(fr, mask=fr.split()[3])
            arr = np.ascontiguousarray(np.asarray(bg))
            if not arr.flags.writeable:
                arr = arr.copy()
            native.append(torch.from_numpy(arr))
            src_starts.append(acc)
            acc += durs[i] if i < len(durs) else durs[-1]
    if not native:
        raise ValueError(f"[Keystone Load Video] no frames decoded from {path}")
    return native, src_starts, acc


def _cf_decode_pil_frames(path, times, out_fps, out_w, out_h, resize_filter, info, eof_mode, crop_rect=None):
    filt = _cf_pil_filter(resize_filter)
    native, src_starts, dur = _cf_load_pil_native(path, out_w, out_h, filt, info, crop_rect=crop_rect)
    head, tail = _cf_resolve_loop(times, dur, eof_mode)
    m, n = len(head), len(times)
    buf = torch.empty((len(times), out_h, out_w, 3), dtype=torch.uint8)
    src_index = [0] * len(times)
    starts = [0.0] * len(times)
    ends = [0.0] * len(times)
    st = np.asarray(src_starts, dtype=float)
    for k, t in enumerate(head):
        j = int(np.searchsorted(st, t + 1e-9, side="right") - 1)
        j = min(max(j, 0), len(native) - 1)
        buf[k].copy_(native[j])
        src_index[k] = j
        s0 = float(st[j])
        s1 = float(st[j + 1]) if j + 1 < len(st) else dur
        starts[k], ends[k] = s0, (s1 if s1 > s0 else s0)
    if tail is not None:
        for i, j in enumerate(tail, start=m):
            buf[i].copy_(buf[j])
            src_index[i] = src_index[j]
            starts[i], ends[i] = starts[j], ends[j]
    elif m < len(times):
        for i in range(m, len(times)):
            buf[i].copy_(buf[m - 1])
            src_index[i] = src_index[m - 1]
            starts[i], ends[i] = starts[m - 1], starts[m - 1]
    eff = list(head) + ([head[j] for j in tail] if tail is not None else [times[k] for k in range(m, n)])
    return buf, src_index, starts, ends, eff


def _cf_decode_av_frames(path, times, out_fps, out_w, out_h, interp, info, eof_mode, crop_rect=None):
    head, tail = _cf_resolve_loop(times, float(info["duration"] or 0.0), eof_mode)
    n, m = len(times), len(head)
    buf = torch.empty((n, out_h, out_w, 3), dtype=torch.uint8)
    src_index = [0] * n
    starts = [0.0] * n
    ends = [0.0] * n
    src_fps = float(info["src_fps"] or 0.0) or 30.0
    first_t = head[0]
    filled = 0
    with _cf_open_video_input(path) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        if first_t > 1.0:
            try:
                c.seek(int(max(0.0, first_t - 1.0) / vs.time_base), stream=vs, backward=True, any_frame=False)
            except Exception:
                c.seek(0)
        prev_t, prev_rgb = None, None
        for frame in c.decode(video=0):
            t = _frame_time(frame, vs)
            if prev_t is not None and filled < m and head[filled] < t - 1e-4:
                rgb = prev_rgb
                while filled < m and head[filled] < t - 1e-4:
                    buf[filled].copy_(rgb)
                    src_index[filled] = max(0, int(round(prev_t * src_fps)))
                    starts[filled], ends[filled] = prev_t, t
                    filled += 1
            prev_t = t
            prev_rgb = torch.from_numpy(np.ascontiguousarray(
                _cf_convert_av(frame, out_w, out_h, interp, crop_rect=crop_rect)))
            if filled >= m:
                break
        if prev_rgb is not None:
            while filled < m:
                buf[filled].copy_(prev_rgb)
                src_index[filled] = max(0, int(round(prev_t * src_fps)))
                starts[filled], ends[filled] = prev_t, prev_t
                filled += 1
    if filled == 0:
        raise ValueError(f"[Keystone Load Video] no frames decoded from {path}")
    if filled < m:
        for i in range(filled, m):
            buf[i].copy_(buf[filled - 1])
            src_index[i] = src_index[filled - 1]
            starts[i], ends[i] = starts[filled - 1], starts[filled - 1]
        filled = m
    if tail is not None:
        for i, j in enumerate(tail, start=m):
            buf[i].copy_(buf[j])
            src_index[i] = src_index[j]
            starts[i], ends[i] = starts[j], ends[j]
    eff = list(head) + ([head[j] for j in tail] if tail is not None else [times[k] for k in range(m, n)])
    return buf, src_index, starts, ends, eff


def _cf_blend_in_place(buf: torch.Tensor, times: list[float], starts: list[float], ends: list[float]):
    n = int(buf.shape[0])
    if n < 2:
        return buf
    t = np.asarray(times, dtype=float)
    st = np.asarray(starts, dtype=float)
    en = np.asarray(ends, dtype=float)
    span = en - st
    alpha = np.zeros(n, dtype=np.float64)
    ok = span > 1e-9
    alpha[ok] = np.clip((t[ok] - st[ok]) / span[ok], 0.0, 1.0)
    if not np.any(alpha > 1e-6):
        return buf
    sid = np.round(st * 1000.0).astype(np.int64)
    chg = np.nonzero(np.diff(sid) != 0)[0] + 1
    if chg.size == 0:
        return buf
    pos = np.searchsorted(chg, np.arange(n), side="right")
    has = pos < chg.size
    use = has & (alpha > 1e-6)
    if not np.any(use):
        return buf
    nxt = np.arange(n)
    nxt[use] = chg[pos[use]]
    a = torch.from_numpy(alpha.astype(np.float32)).to(buf.device)
    idx = torch.from_numpy(nxt.astype(np.int64)).to(buf.device)
    for s in range(0, n, 512):
        e = min(n, s + 512)
        w = a[s:e].view(-1, 1, 1, 1)
        mixed = buf[s:e].float() * (1.0 - w) + buf[idx[s:e]].float() * w
        buf[s:e].copy_(mixed.round().clamp_(0, 255).to(torch.uint8))
    return buf


def _cf_decode_file(path: str, times: list[float] | None = None, fps: float = 24.0,
                    megapixels: float = 0.4, resize_filter: str = "bicubic",
                    include_audio: bool = True, frame_interp: str = "nearest",
                    eof_mode: str = "hold", crop=None):
    info = _cf_probe(path)
    if times is None:
        times, out_fps = _cf_plan_times(info["src_fps"], info["duration"], fps, 0.0, 0.0)
    else:
        out_fps = float(fps)
    if not times:
        raise ValueError(f"[Keystone Load Video] window is empty for {path}")
    crop_rect = _cf_parse_crop(crop, info["width"], info["height"])
    eff_w, eff_h = (crop_rect[2], crop_rect[3]) if crop_rect is not None else (info["width"], info["height"])
    out_w, out_h = _cf_scale_megapixels(eff_w, eff_h, float(megapixels or 0.0), 32)
    n = len(times)
    if info.get("pil"):
        buf, src_index, starts, ends, eff = _cf_decode_pil_frames(
            path, list(times), out_fps, out_w, out_h, resize_filter, info, eof_mode, crop_rect=crop_rect)
    else:
        try:
            interp = _cf_av_interp(resize_filter)
            buf, src_index, starts, ends, eff = _cf_decode_av_frames(
                path, list(times), out_fps, out_w, out_h, interp, info, eof_mode, crop_rect=crop_rect)
        except Exception:
            info = _cf_pil_probe(path)
            crop_rect = _cf_parse_crop(crop, info["width"], info["height"])
            eff_w, eff_h = (crop_rect[2], crop_rect[3]) if crop_rect is not None else (info["width"], info["height"])
            out_w, out_h = _cf_scale_megapixels(eff_w, eff_h, float(megapixels or 0.0), 32)
            buf, src_index, starts, ends, eff = _cf_decode_pil_frames(
                path, list(times), out_fps, out_w, out_h, resize_filter, info, eof_mode, crop_rect=crop_rect)
    if str(frame_interp).lower() == "blend":
        _cf_blend_in_place(buf, eff, starts, ends)
    images = buf.float().div_(255.0)
    audio = None
    if include_audio and not info.get("pil") and info.get("has_audio"):
        first_t, last_t = times[0], times[-1]
        chunks, rate = _cf_decode_audio(path, first_t, last_t + 1.0 / max(out_fps, 1e-6))
        if chunks:
            wav = torch.from_numpy(np.concatenate(chunks, axis=1)).unsqueeze(0)
            want = max(1, int(round(n / out_fps * rate)))
            audio = {"waveform": wav[..., :want].contiguous(), "sample_rate": rate}
    fmap = {"source": "file", "file": path, "src_fps": float(info["src_fps"]), "fps": float(out_fps),
            "src_size": [info["width"], info["height"]], "crop": list(crop_rect) if crop_rect else None,
            "size": [out_w, out_h],
            "times": [float(x) for x in times], "src_index": src_index, "padded": [False] * n}
    return images, float(out_fps), audio, fmap, info


def _cf_plan_file(info: dict, fps: float, start: float, trim: float, extend: float,
                  snap_mode: str = "down", pad_mode: str = "reflect", eof_mode: str = "hold") -> dict:
    dur = float(info.get("duration") or 0.0)
    if str(eof_mode).lower() == "loop" and dur > 0 and trim and float(trim) > 0 \
            and float(start) + float(trim) > dur:
        times, out_fps = _cf_plan_times(info["src_fps"], float(start) + float(trim), fps, start, trim)
    else:
        times, out_fps = _cf_plan_times(info["src_fps"], info["duration"], fps, start, trim)
    if not times:
        raise ValueError(f"[Keystone Load Video] window is empty (start={start}, trim={trim})")
    n = len(times)
    index = list(range(n))
    if extend and extend > 0:
        target = max(n + 1, int(round((n / out_fps + float(extend)) * out_fps)))
        index += [n - 1] * (target - n)
    original = len(index)
    target = _h3_snap_target(original, snap_mode)
    if target != original:
        _h3_snap_note("Keystone Load Video", original, target, snap_mode, pad_mode)
        index = [index[i] for i in _h3_pad_index(original, target, pad_mode).tolist()]
    padded = [j >= n for j in range(len(index))]
    return {"times": times, "index": index, "padded": padded, "fps": float(out_fps),
            "window_frames": n, "original_frames": original, "length": len(index)}


def _cf_load_video_media(file, fps, start, trim, extend, megapixels, resize_filter,
                         frame_interp="blend", eof_mode="hold", h3_snap_mode="down", h3_pad="reflect",
                         include_audio=True, crop=""):
    if not file:
        raise ValueError("[Keystone Load Video] choose or upload a video file")
    path = folder_paths.get_annotated_filepath(file)
    meta = _cf_probe(path)
    plan = _cf_plan_file(meta, fps, start, trim, extend, h3_snap_mode, h3_pad, eof_mode)
    base, out_fps, aud, fmap, _ = _cf_decode_file(path, plan["times"], plan["fps"], megapixels,
                                                  resize_filter, include_audio=include_audio,
                                                  frame_interp=frame_interp, eof_mode=eof_mode,
                                                  crop=crop)
    index = torch.tensor(plan["index"], dtype=torch.long)
    imgs = base[index]
    fmap = dict(fmap, file=file,
                times=[plan["times"][i] for i in plan["index"]],
                src_index=[fmap["src_index"][i] for i in plan["index"]],
                padded=list(plan["padded"]))
    n, h, w = int(imgs.shape[0]), int(imgs.shape[1]), int(imgs.shape[2])
    if aud is not None:
        aud = _h3_fit_audio(aud, n, out_fps, h3_pad)
    src_frames = int(round(meta["duration"] * meta["src_fps"])) if meta["duration"] > 0 else 0
    info = {"file": file, "path": path, "start": float(start), "trim": float(trim), "extend": float(extend),
            "window_seconds": plan["window_frames"] / out_fps, "src_fps": float(meta["src_fps"]),
            "src_frames": src_frames, "src_duration": float(meta["duration"]),
            "src_width": int(meta["width"]), "src_height": int(meta["height"]),
            "crop": fmap.get("crop"),
            "fps": float(out_fps), "width": w, "height": h, "length": n,
            "original_frames": int(plan["original_frames"]), "duration": n / float(out_fps),
            "settings": {"file": file, "fps": fps, "start": start, "trim": trim, "extend": extend,
                         "megapixels": megapixels, "resize_filter": resize_filter,
                         "h3_snap_mode": h3_snap_mode, "h3_pad": h3_pad,
                         "frame_interp": frame_interp, "eof_mode": eof_mode,
                         "crop": str(crop or "")}}
    return imgs, aud, info



def _frame_time(frame: av.VideoFrame, stream) -> float:
    if frame.time is not None:
        return float(frame.time)
    if frame.pts is not None and stream.time_base is not None:
        return float(frame.pts * stream.time_base)
    return 0.0


def _rotation_quadrant(frame: av.VideoFrame) -> int:
    rot = getattr(frame, "rotation", 0) or 0
    return int(round(rot // 90)) % 4


_AV_INTERP = {
    "nearest-exact": "POINT",
    "bilinear": "BILINEAR",
    "bicubic": "BICUBIC",
    "area": "AREA",
    "lanczos": "LANCZOS",
}


def _av_interpolation(name: str):
    key = _AV_INTERP.get(name, "LANCZOS")
    return getattr(av.video.reformatter.Interpolation, key, av.video.reformatter.Interpolation.LANCZOS)


def _estimate_duration_s(container, vstream) -> float:
    if vstream.duration is not None and vstream.time_base is not None:
        return float(vstream.duration * vstream.time_base)
    if container.duration is not None:
        return float(container.duration / av.time_base)
    if vstream.frames and vstream.average_rate:
        return float(vstream.frames / vstream.average_rate)
    return 0.0


def _convert_frame(frame: av.VideoFrame, short_side: int, interp, multiple: int) -> np.ndarray:
    rot = _rotation_quadrant(frame)
    fw, fh = int(frame.width), int(frame.height)
    if rot % 2:
        fw, fh = fh, fw
    out_w, out_h = _scale_short_side_size(fw, fh, short_side, multiple)

    if rot:
        arr = frame.to_ndarray(format="rgb24")
        arr = np.ascontiguousarray(np.rot90(arr, k=rot, axes=(0, 1)))
        if arr.shape[1] != out_w or arr.shape[0] != out_h:
            vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
            vf = vf.reformat(width=out_w, height=out_h, format="rgb24", interpolation=interp)
            arr = vf.to_ndarray(format="rgb24")
        return arr

    if out_w != frame.width or out_h != frame.height:
        frame = frame.reformat(width=out_w, height=out_h, format="rgb24", interpolation=interp)
    else:
        frame = frame.reformat(format="rgb24")
    return frame.to_ndarray(format="rgb24")


def _audio_frame_time(aframe, astream) -> float | None:
    if aframe.time is not None:
        return float(aframe.time)
    if aframe.pts is not None and astream is not None and astream.time_base is not None:
        return float(aframe.pts * astream.time_base)
    return None


_SEEK_PREROLL_S = 1.0
_AUDIO_MAX_LEAD_PAD_S = 10.0


def _load_video_streamed(
    path: str,
    fps: float,
    short_side: int,
    resize_filter: str,
    include_audio: bool = True,
    multiple: int = 32,
    start_time: float = 0.0,
    duration: float = 0.0,
    max_frames: int = 0,
) -> tuple[torch.Tensor, Fraction, dict | None, dict | None]:
    """
    Stream-decode a video: skip unused HFR frames before RGB convert, resize during decode,
    store kept frames as uint8 until a single final float32 conversion.

    Window semantics: ``start_time`` is the first second to keep, ``duration``
    caps the kept length (0 = to end), ``max_frames`` caps kept frames
    (0 = no cap). Audio follows the same window: whole audio frames before
    ``start_time`` are skipped and the leading partial frame is cut
    sample-accurately, so audio sample 0 lines up with video frame 0.
    """
    short_side = int(short_side or 0)
    multiple = int(multiple or 32)
    interp = _av_interpolation(resize_filter)
    include_audio = bool(include_audio)
    eff_start = max(0.0, float(start_time or 0.0))
    eff_dur = max(0.0, float(duration or 0.0))
    eff_end = eff_start + eff_dur if eff_dur > 0 else None
    max_frames = max(0, int(max_frames or 0))

    with _cf_open_video_input(path) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in file: {path}")
        vstream = container.streams.video[0]
        vstream.thread_type = "AUTO"

        src_fps = float(vstream.average_rate) if vstream.average_rate else 30.0
        out_fps = src_fps if fps is None or float(fps) <= 0 else float(fps)
        out_fps_frac = Fraction(round(out_fps * 1000), 1000)
        interval = 1.0 / out_fps if out_fps > 0 else 1.0
        next_t = eff_start

        duration_s = _estimate_duration_s(container, vstream)
        if eff_end is not None:
            duration_s = eff_dur if duration_s <= 0 else min(duration_s, eff_dur)
        elif eff_start > 0 and duration_s > 0:
            duration_s = max(0.0, duration_s - eff_start)
        expected = max(1, int(round(duration_s * out_fps))) if duration_s > 0 else 0
        if max_frames > 0 and expected > max_frames:
            expected = max_frames

        # Seek near the window start so long files don't decode from 0.
        # Decode stays timestamp-correct: earlier frames are skipped by time.
        # Pre-roll so interleaved audio packets just before start (e.g. the
        # previous MKV cluster) are still demuxed for a sample-accurate cut.
        if eff_start > 0:
            try:
                container.seek(int(max(0.0, eff_start - _SEEK_PREROLL_S) * av.time_base), backward=True)
            except Exception:
                pass

        images_u8: torch.Tensor | None = None
        filled = 0
        metadata = dict(container.metadata) if container.metadata else None

        astream = None
        if include_audio:
            astream = next((s for s in container.streams.audio if s.codec_context is not None), None)
        audio_chunks: list[np.ndarray] = []
        audio_rate = 1
        audio_started = False
        audio_lead_skip = 0
        audio_lead_pad = 0
        if astream is not None:
            astream.thread_type = "AUTO"
            resampler = av.audio.resampler.AudioResampler(format="fltp")
            streams = (vstream, astream)
        else:
            resampler = None
            streams = (vstream,)

        def ensure_buf(h: int, w: int, need: int):
            nonlocal images_u8
            if images_u8 is None:
                images_u8 = torch.empty((max(need, 1), h, w, 3), dtype=torch.uint8)
                return
            if need <= images_u8.shape[0]:
                return
            grow = max(need - images_u8.shape[0], max(32, images_u8.shape[0] // 2))
            images_u8 = torch.cat(
                (images_u8, torch.empty((grow, h, w, 3), dtype=torch.uint8)),
                dim=0,
            )

        def push_rgb(rgb: np.ndarray, times: int):
            nonlocal filled
            if times <= 0:
                return
            h, w = int(rgb.shape[0]), int(rgb.shape[1])
            ensure_buf(h, w, filled + times if expected <= 0 else max(expected, filled + times))
            src = torch.from_numpy(np.ascontiguousarray(rgb))
            for _ in range(times):
                if filled >= images_u8.shape[0]:
                    ensure_buf(h, w, filled + 1)
                images_u8[filled].copy_(src)
                filled += 1

        video_done = False
        audio_done = astream is None
        for packet in container.demux(*streams):
            if packet.stream.type == "video":
                if video_done:
                    continue
                for frame in packet.decode():
                    t = _frame_time(frame, vstream)
                    if eff_end is not None and t >= eff_end - 1e-6:
                        video_done = True
                        break
                    # Skip RGB convert/resize for frames that will never be emitted.
                    if t + 1e-4 < next_t:
                        continue
                    rgb = _convert_frame(frame, short_side, interp, multiple)
                    while next_t <= t + 1e-4:
                        if eff_end is not None and next_t >= eff_end - 1e-6:
                            video_done = True
                            break
                        if expected > 0 and filled >= expected:
                            video_done = True
                            break
                        if max_frames > 0 and filled >= max_frames:
                            video_done = True
                            break
                        push_rgb(rgb, 1)
                        next_t += interval
                    if video_done:
                        break
            elif packet.stream.type == "audio" and resampler is not None:
                if audio_done:
                    continue
                for aframe in packet.decode():
                    at = _audio_frame_time(aframe, astream)
                    if at is not None:
                        try:
                            rate_hint = float(aframe.sample_rate or astream.rate or 0)
                        except Exception:
                            rate_hint = 0.0
                        frame_dur = (float(aframe.samples) / rate_hint) if rate_hint > 0 else 0.0
                        if frame_dur > 0 and at + frame_dur <= eff_start + 1e-4:
                            continue
                        if at is not None and at < eff_start - frame_dur - 1e-4:
                            continue
                        if eff_end is not None and at >= eff_end:
                            audio_done = True
                            break
                        # First kept frame straddles start: drop the samples
                        # before start (fltp resample keeps the rate).
                        if not audio_started and eff_start > 0 and at < eff_start and rate_hint > 0:
                            audio_lead_skip = max(0, int(round((eff_start - at) * rate_hint)))
                        # First audio after start (stream starts late): pad silence to keep sync.
                        elif not audio_started and eff_start > 0 and at > eff_start + 1e-4 and rate_hint > 0:
                            audio_lead_pad = min(int(round((at - eff_start) * rate_hint)),
                                                 int(rate_hint * _AUDIO_MAX_LEAD_PAD_S))
                    audio_started = True
                    for rf in resampler.resample(aframe):
                        audio_chunks.append(rf.to_ndarray())
                        audio_rate = int(rf.sample_rate or astream.rate or 1)
            if video_done and audio_done:
                break

        if resampler is not None and not audio_done:
            for rf in resampler.resample(None):
                audio_chunks.append(rf.to_ndarray())
                audio_rate = int(rf.sample_rate or astream.rate or 1)

        if images_u8 is None or filled <= 0:
            raise ValueError(f"No frames decoded from video: {path} (start={eff_start}, duration={eff_dur})")

        if expected > 0 and filled > expected:
            filled = expected
        if max_frames > 0 and filled > max_frames:
            filled = max_frames
        images_u8 = images_u8[:filled].contiguous()
        images = images_u8.to(dtype=torch.float32).mul_(1.0 / 255.0)
        del images_u8

        audio = None
        if audio_chunks:
            waveform = torch.from_numpy(np.concatenate(audio_chunks, axis=1)).unsqueeze(0)
            if audio_lead_skip > 0 and waveform.shape[-1] > audio_lead_skip:
                waveform = waveform[..., audio_lead_skip:].contiguous()
            elif audio_lead_pad > 0:
                pad = torch.zeros((*waveform.shape[:-1], audio_lead_pad), dtype=waveform.dtype)
                waveform = torch.cat((pad, waveform), dim=-1)
            if audio_rate > 0:
                if eff_dur > 0:
                    max_samples = max(1, int(round(eff_dur * audio_rate)))
                    if waveform.shape[-1] > max_samples:
                        waveform = waveform[..., :max_samples].contiguous()
                if max_frames > 0 and out_fps > 0:
                    video_samples = max(1, int(round((filled / out_fps) * audio_rate)))
                    if waveform.shape[-1] > video_samples:
                        waveform = waveform[..., :video_samples].contiguous()
            audio = {"waveform": waveform, "sample_rate": audio_rate}

        return images, out_fps_frac, audio, metadata


def _package_loaded_video(
    images: torch.Tensor,
    frame_rate: Fraction,
    audio_data: dict | None,
    metadata: dict | None,
    duration_float: bool,
) -> tuple:
    video = InputImpl.VideoFromComponents(
        Types.VideoComponents(
            images=images,
            audio=audio_data,
            frame_rate=frame_rate,
            metadata=metadata,
        )
    )
    height = int(images.shape[1])
    width = int(images.shape[2])
    total_frames = int(images.shape[0])
    duration = _duration_seconds(total_frames, frame_rate, bool(duration_float))
    out_fps = float(frame_rate) if frame_rate else 0.0
    return video, width, height, total_frames, duration, out_fps


def _trim_audio(audio: dict | None, duration: float) -> dict | None:
    if not audio or not duration or duration <= 0:
        return audio
    rate = int(audio.get("sample_rate") or 0)
    waveform = audio.get("waveform")
    if rate <= 0 or waveform is None:
        return audio
    max_samples = max(1, int(round(float(duration) * rate)))
    if waveform.shape[-1] <= max_samples:
        return audio
    return {"waveform": waveform[..., :max_samples].contiguous(), "sample_rate": rate}


def _resample_frames(images: torch.Tensor, src_rate, dst_fps: float, duration: float = 0.0,
                    frame_interp: str = "nearest"):
    src_fps = float(src_rate) if src_rate else 0.0
    out_fps = src_fps if dst_fps is None or float(dst_fps) <= 0 else float(dst_fps)
    if out_fps <= 0:
        out_fps = 30.0
    out_frac = Fraction(round(out_fps * 1000), 1000)
    n = int(images.shape[0])
    src_dur = (n / src_fps) if src_fps > 0 else 0.0
    keep_dur = src_dur
    if duration and float(duration) > 0:
        keep_dur = min(src_dur, float(duration)) if src_dur > 0 else float(duration)
    if src_fps <= 0 or abs(out_fps - src_fps) < 1e-6:
        if keep_dur > 0 and src_fps > 0:
            keep = max(1, min(n, int(round(keep_dur * src_fps))))
            images = images[:keep]
        return images, out_frac
    interval = 1.0 / out_fps
    end = keep_dur if keep_dur > 0 else src_dur
    times = []
    t = 0.0
    while t + 1e-6 < end:
        times.append(t)
        t += interval
    if not times:
        times = [0.0]
    if str(frame_interp or "nearest").lower() == "blend" and n > 1 and src_fps > 0:
        # Linear crossfade between neighbours by fractional phase (CM blend learning).
        out = []
        for tt in times:
            p = float(tt) * float(src_fps)
            j = int(math.floor(p + 1e-9))
            j = min(max(j, 0), n - 1)
            a = min(1.0, max(0.0, p - j))
            if a <= 1e-6 or j + 1 >= n:
                out.append(images[j])
            else:
                out.append(images[j] * (1.0 - a) + images[j + 1] * a)
        return torch.stack(out, dim=0).contiguous(), out_frac
    idx = [min(n - 1, max(0, int(round(tt * src_fps)))) for tt in times]
    return images[idx], out_frac


def _resize_export_images(images: torch.Tensor, megapixels: float, method: str, multiple: int = 32) -> torch.Tensor:
    h, w = int(images.shape[1]), int(images.shape[2])
    tw, th = _cf_scale_megapixels(w, h, float(megapixels or 0.0), int(multiple or 32))
    if (tw, th) == (w, h):
        return images
    return _cf_h3_resize(images, tw, th, "disabled", method)


def _resolve_export_codec(format_name: str, codec_name: str) -> tuple[str, str]:
    format_name = str(format_name or "auto")
    codec_name = str(codec_name or "auto")
    if format_name == "auto":
        format_name = "webm" if codec_name == "av1" else "mp4"
    if format_name == "webm" and codec_name == "h264":
        codec_name = "av1"
    return format_name, codec_name


_NVENC_CODEC = "h264_nvenc"
_NVENC_MIN_DIM = 128


def _nvenc_encoder_available() -> bool:
    try:
        av.Codec(_NVENC_CODEC, "w")
        return True
    except Exception:
        return False


def _save_components_nvenc(images: torch.Tensor, frame_rate, audio_data: dict | None,
                           metadata: dict | None, path: str, crf: float | None) -> None:
    """Encode tensor frames with NVIDIA NVENC H.264 (sRGB, yuv420p, aac audio).

    Mirrors the tensor path of Comfy's ``VideoFromComponents.save_to`` but uses
    the ``h264_nvenc`` encoder (preset p4, tune hq, VBR-CQ from ``crf``).
    """
    import json

    frame_rate = Fraction(round(float(frame_rate) * 1000), 1000)
    height, width = int(images.shape[1]), int(images.shape[2])
    cq = 18 if crf is None else max(0, min(51, int(round(float(crf)))))
    with av.open(path, mode="w", format="mp4",
                 options={"movflags": "use_metadata_tags+faststart"}) as output:
        if metadata is not None:
            for key, value in metadata.items():
                output.metadata[key] = json.dumps(value)
        video_stream = output.add_stream(_NVENC_CODEC, rate=frame_rate)
        video_stream.width = width
        video_stream.height = height
        video_stream.pix_fmt = "yuv420p"
        video_stream.options = {"preset": "p4", "tune": "hq", "rc": "vbr", "cq": str(cq)}
        video_stream.codec_context.color_primaries = ColorPrimaries.BT709
        video_stream.codec_context.color_trc = ColorTrc.IEC61966_2_1
        video_stream.codec_context.colorspace = 1  # BT709_NCL
        video_stream.codec_context.color_range = ColorRange.MPEG

        audio_stream = None
        audio_resampler = None
        waveform = None
        layout = "stereo"
        source_audio_sample_rate = 0
        if audio_data:
            source_audio_sample_rate = int(audio_data["sample_rate"])
            audio_sample_rate = source_audio_sample_rate
            waveform = audio_data["waveform"]
            waveform = waveform[0, :, :math.ceil((source_audio_sample_rate / frame_rate) * images.shape[0])]
            layout = {1: "mono", 2: "stereo", 6: "5.1"}.get(waveform.shape[0], "stereo")
            audio_stream = output.add_stream("aac", rate=audio_sample_rate, layout=layout)

        for frame in images:
            img = (frame * 255).clamp(0, 255).byte().cpu().numpy()
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            frame = frame.reformat(format="yuv420p", dst_colorspace=1)
            frame.color_primaries = ColorPrimaries.BT709
            frame.color_trc = ColorTrc.IEC61966_2_1
            frame.colorspace = 1
            frame.color_range = ColorRange.MPEG
            output.mux(video_stream.encode(frame))
        output.mux(video_stream.encode(None))

        if audio_stream is not None and waveform is not None:
            frame = av.AudioFrame.from_ndarray(
                waveform.float().cpu().contiguous().numpy(), format="fltp", layout=layout)
            frame.sample_rate = source_audio_sample_rate
            frame.pts = 0
            output.mux(audio_stream.encode(frame))
            output.mux(audio_stream.encode(None))


def _prepare_export_media(
    video,
    fps: float,
    trim: float,
    megapixels: float,
    resize_filter: str,
    frame_interp: str,
    include_audio: bool,
    images=None,
    soundtrack=None,
):
    """Remade from scratch on the CM Load Video learnings, for saving.

    Tensor-first (no file re-decode): resample with nearest/blend, resize by
    megapixels (aspect locked, 32px snap), then trim/fit audio to the exact
    exported frames. Images-only encodes directly at fps (0 = 24).
    """
    trim_s = float(trim or 0.0)
    if trim_s < 0:
        trim_s = 0.0
    metadata = None
    audio_data = None
    interp = str(frame_interp or "nearest")
    if video is None:
        if images is None:
            raise ValueError("Keystone Save Video needs a video or images input.")
        if images.dim() != 4 or int(images.shape[0]) < 1:
            raise ValueError("Keystone Save Video needs at least 1 frame.")
        base_fps = float(fps or 0.0)
        if base_fps <= 0:
            base_fps = 24.0
        frame_rate = Fraction(round(base_fps * 1000), 1000)
        images, frame_rate = _resample_frames(images, frame_rate, base_fps, trim_s, interp)
        images = _resize_export_images(images, float(megapixels or 0.0), str(resize_filter or "lanczos"))
        if include_audio and soundtrack is not None:
            dur = float(images.shape[0] / frame_rate) if frame_rate else 0.0
            audio_data = _trim_audio(soundtrack, dur)
        if not include_audio:
            audio_data = None
        return images, frame_rate, audio_data, metadata
    if images is None:
        components = video.get_components()
        images = components.images
        frame_rate = components.frame_rate
        audio_data = components.audio if include_audio else None
        metadata = components.metadata
    else:
        try:
            components = video.get_components()
        except Exception:
            components = None
        frame_rate = components.frame_rate if components is not None else Fraction(24, 1)
        metadata = components.metadata if components is not None else None
        if include_audio and soundtrack is None:
            audio_data = components.audio if components is not None else None
    images, frame_rate = _resample_frames(images, frame_rate, float(fps or 0.0), trim_s, interp)
    images = _resize_export_images(images, float(megapixels or 0.0), str(resize_filter or "lanczos"))
    if include_audio:
        dur = float(images.shape[0] / frame_rate) if frame_rate else 0.0
        audio_data = _trim_audio(audio_data, dur)
    if not include_audio:
        audio_data = None
    elif soundtrack is not None:
        dur = float(images.shape[0] / frame_rate) if frame_rate else 0.0
        audio_data = _trim_audio(soundtrack, dur)
    return images, frame_rate, audio_data, metadata


class KeystoneLoadVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        files = _cf_video_files()
        return io.Schema(
            node_id="KeystoneLoadVideo",
            display_name="Keystone Load Video",
            category="Keystone/video",
            has_intermediate_output=True,
            search_aliases=[
                "load video",
                "cf load video",
                "cf",
                "import video",
                "open video",
                "video fps",
                "megapixels",
                "resize video",
                "crop",
                "crop video",
                "cuteandfunny",
                "cm",
                "versatile",
                "gif",
            ],
            description="Load + trim a video on a visual timeline. Optional fixed spatial crop applies first, then window = start .. start+trim, resampled to fps (blend smooths low-fps GIFs to 24 fps), sized by megapixels (aspect locked to the cropped frame, 32px snap), then ALWAYS snapped to the MiniMax H3 17k+5 frame grid. GIF / animated WebP / APNG / stills decoded via Pillow with true frame delays; eof_mode=loop wraps short sources. Audio passes through, reflect-padded to the snapped length.",
            inputs=[
                io.Combo.Input("file", options=sorted(files), upload=io.UploadType.video,
                               extra_dict={"image_upload": True}),
                io.Float.Input(
                    "fps",
                    default=24.0,
                    min=0.0,
                    max=240.0,
                    step=1.0,
                    tooltip="Output frame rate. Default 24. 0 keeps the source FPS. When set, the node preview plays at this rate. Arrows step by 1; type a fraction to set an exact rate.",
                ),
                io.Float.Input(
                    "start",
                    default=0.0,
                    min=0.0,
                    max=86400.0,
                    step=1.0,
                    display_name="start",
                    tooltip="Start offset in seconds. Frames and audio before this time are skipped (audio is cut sample-accurately so it stays in sync). trim is a duration measured from this start. 0 starts at the beginning.",
                ),
                io.Float.Input(
                    "trim",
                    default=0.0,
                    min=0.0,
                    max=86400.0,
                    step=1.0,
                    display_name="trim",
                    tooltip="Duration in seconds to keep, measured from start (window = start .. start + trim). 0 keeps everything from start to the end of the clip. Images, video, and audio all stop at this length. Size and FPS options are unchanged. Arrows step by 1; type a fraction for an exact window.",
                ),
                io.Float.Input(
                    "extend",
                    default=0.0,
                    min=0.0,
                    max=86400.0,
                    step=1.0,
                    display_name="extend",
                    tooltip="Hold the last frame for this many extra seconds (before the H3 snap).",
                ),
                io.Float.Input(
                    "megapixels",
                    default=0.4,
                    min=0.0,
                    max=16.0,
                    step=0.05,
                    tooltip="Target total size in megapixels (aspect locked to source, then snapped to 32px so H3 always accepts it). 0 keeps source size.",
                ),
                io.Combo.Input(
                    "resize_filter",
                    options=list(_CF_RESIZE_FILTERS),
                    default="bicubic",
                    display_name="resize filter",
                    tooltip="Resize filter used for the megapixels fit.",
                ),
                io.Combo.Input(
                    "frame_interp",
                    options=list(_CF_FRAME_INTERPS),
                    default="blend",
                    display_name="frame interp",
                    tooltip="Resampling to fps: nearest holds/duplicates source frames; blend crossfades neighbours, giving smoother motion when upsampling low-fps GIFs to 24 fps. Bit-identical to nearest when fps matches.",
                ),
                io.Combo.Input(
                    "eof_mode",
                    options=list(_CF_EOF_MODES),
                    default="hold",
                    display_name="eof mode",
                    tooltip="Window past the source end (short GIF / still): hold repeats the last frame, loop wraps to the window start.",
                ),
                io.Boolean.Input(
                    "audio",
                    default=True,
                    label_on="audio on",
                    label_off="audio off",
                    tooltip="When on, decode source audio for the video and audio outputs. When off, skip audio decode.",
                ),
                io.Boolean.Input(
                    "duration_float",
                    default=True,
                    label_on="float",
                    label_off="int",
                    display_name="duration (int / float)",
                    tooltip="Duration output type. float keeps fractional seconds. int rounds to whole seconds.",
                ),
                io.Combo.Input(
                    "h3_snap_mode",
                    options=list(_H3_SNAP_MODES),
                    default="down",
                    display_name="h3 snap mode",
                    tooltip=(
                        "17k+5 snap (always on). down: largest 17k+5 <= frames (trims the tail, never pads; 120 -> 107). "
                        "nearest: closest grid value, ties trim (120 -> 124, 48 -> 56). "
                        "up: next grid value (stock align, always pads)."
                    ),
                ),
                io.Combo.Input(
                    "h3_pad",
                    options=list(_H3_PAD_MODES),
                    default="reflect",
                    display_name="h3 pad",
                    tooltip=(
                        "Only when snapping must pad: reflect plays the tail backwards (motion continues, "
                        "no frozen frame); hold repeats the last frame. Audio is always padded by "
                        "reflecting its tail, never silence."
                    ),
                ),
                io.String.Input(
                    "crop",
                    default="",
                    optional=True,
                    tooltip=(
                        "Fixed crop region applied first across the outputted length, before megapixels resize "
                        "and 32px snap (x,y,w,h in source pixels, or empty for full frame). Use the preview Crop "
                        "button to draw/adjust visually, or type coordinates directly."
                    ),
                ),
            ],
            outputs=[
                io.Image.Output(display_name="images", tooltip="Decoded video frames after crop/FPS/size changes."),
                io.Video.Output(display_name="video", tooltip="Video with the selected crop, FPS, and size."),
                io.Audio.Output(
                    display_name="audio",
                    tooltip="Source audio when audio is on and the file has an audio stream; otherwise empty.",
                ),
                io.Int.Output(
                    display_name="width",
                    tooltip="Frame width after crop and megapixels resize, snapped to 32px.",
                ),
                io.Int.Output(
                    display_name="height",
                    tooltip="Frame height after crop and megapixels resize, snapped to 32px.",
                ),
                io.Int.Output(
                    display_name="total_frames",
                    tooltip=(
                        "Frames after trim/fps/extend + 17k+5 snap (matches images batch size). "
                        "Always on the H3 grid (wire as H3 length)."
                    ),
                ),
                io.Custom("FLOAT,INT").Output(
                    display_name="duration",
                    tooltip=(
                        "Exported duration in seconds (always total_frames / FPS, parity with length). "
                        "Float or INT follows the duration toggle."
                    ),
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        file: str,
        fps: float = 24.0,
        start: float = 0.0,
        trim: float = 0.0,
        extend: float = 0.0,
        megapixels: float = 0.4,
        resize_filter: str = "bicubic",
        frame_interp: str = "blend",
        eof_mode: str = "hold",
        audio: bool = True,
        duration_float: bool = True,
        h3_snap_mode: str = "down",
        h3_pad: str = "reflect",
        crop: str = "",
    ) -> io.NodeOutput:
        crop_str = str(crop or "").strip()
        images, audio_data, info = _cf_load_video_media(
            file, float(fps or 0.0), max(0.0, float(start or 0.0)), float(trim or 0.0),
            float(extend or 0.0), float(megapixels or 0.0), str(resize_filter or "bicubic"),
            str(frame_interp or "blend"), str(eof_mode or "hold"),
            str(h3_snap_mode or "down"), str(h3_pad or "reflect"),
            include_audio=bool(audio), crop=crop_str,
        )
        frame_rate = Fraction(round(float(info["fps"]) * 1000), 1000)
        if abs(float(info["fps"]) - float(_H3_FPS)) > 1e-3:
            cf_log(f"[Keystone Load Video] WARNING h3 snap with fps {float(info['fps']):.3f}; "
                  f"MiniMax H3 runs at {_H3_FPS} fps - set fps to {_H3_FPS}.")
        video, width, height, total_frames, duration, _ = _package_loaded_video(
            images, frame_rate, audio_data, None, bool(duration_float)
        )
        # Preview the processed output whenever the window or look changes.
        # Image sources (GIF/WebP/APNG/stills) always get an encoded mp4
        # preview: preview_input_video would hand the raw .gif/.png to the
        # frontend <video> player, which can never load it and sits stuck on
        # "probing". True videos keep the passthrough when untouched.
        _cf_is_image = os.path.splitext(str(file or ""))[1].lower() in _CF_IMAGE_EXTS
        _cf_has_crop = (
            bool(info.get("crop"))
            if (isinstance(info, dict) and "crop" in info)
            else bool(_cf_parse_crop(crop_str, 10**9, 10**9))
        )
        if _cf_is_image or _cf_has_crop or float(fps or 0.0) > 0 or float(start or 0.0) > 0 or float(trim or 0.0) > 0 \
                or float(megapixels or 0.0) > 0 or float(extend or 0.0) > 0:
            preview = save_video_preview(video)
        else:
            preview = preview_input_video(file, video)
        return io.NodeOutput(images, video, audio_data, width, height, total_frames, duration, ui=preview)

    @classmethod
    def fingerprint_inputs(
        cls,
        file,
        fps=24.0,
        start=0.0,
        trim=0.0,
        extend=0.0,
        megapixels=0.4,
        resize_filter="bicubic",
        frame_interp="blend",
        eof_mode="hold",
        audio=True,
        duration_float=True,
        h3_snap_mode="down",
        h3_pad="reflect",
        crop="",
    ):
        video_path = folder_paths.get_annotated_filepath(file)
        try:
            mt, sz = os.path.getmtime(video_path), os.path.getsize(video_path)
        except Exception:
            mt, sz = 0, 0
        return (
            mt, sz,
            float(fps or 0),
            float(start or 0),
            float(trim or 0),
            float(extend or 0),
            float(megapixels or 0.0),
            str(resize_filter),
            str(frame_interp),
            str(eof_mode),
            bool(audio),
            bool(duration_float),
            str(h3_snap_mode),
            str(h3_pad),
            str(crop or "").strip(),
        )

    @classmethod
    def validate_inputs(cls, file, **kwargs):
        if not folder_paths.exists_annotated_filepath(file):
            return "Invalid video file: {}".format(file)
        return True


class KeystoneSaveVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KeystoneSaveVideo",
            display_name="Keystone Save Video",
            category="Keystone/video",
            is_output_node=True,
            outputs=[
                io.Video.Output(
                    display_name="video",
                    tooltip="Saved video (same frames/audio written to file).",
                ),
            ],
            search_aliases=[
                "save video",
                "cf save video",
                "cf",
                "export video",
                "write video",
                "cuteandfunny",
                "versatile",
            ],
            description="Save a video or an image batch straight to a file (no Create Video needed). Pass-through only: no FPS, trim, or resize — size the frames upstream (e.g. Keystone Load Video). Also passes the saved VIDEO through for downstream nodes.",
            inputs=[
                io.Video.Input("video", optional=True, tooltip="Video to save. Optional when images are connected: images + soundtrack are encoded directly at 24 fps."),
                io.Audio.Input(
                    "soundtrack",
                    optional=True,
                    tooltip="Optional audio to mux instead of the video soundtrack. With images and no video, this is the file soundtrack.",
                ),
                io.Image.Input(
                    "images",
                    optional=True,
                    tooltip="Optional replacement frames. With a video these replace its frames; without a video they are encoded directly at 24 fps (no Create Video needed).",
                ),
                io.Boolean.Input(
                    "audio",
                    default=True,
                    label_on="audio on",
                    label_off="audio off",
                    tooltip="When on, mux audio into the saved file. When off, write video only.",
                ),
                io.String.Input(
                    "filename_prefix",
                    default="video/ComfyUI",
                    tooltip="Prefix for the saved file. May include formatting such as %date:yyyy-MM-dd%.",
                ),
                io.Combo.Input(
                    "format",
                    options=["auto", "mp4", "mkv", "webm"],
                    default="mp4",
                    tooltip="Output container. mp4/h264 default. Auto uses MP4 for H.264 and WebM for AV1.",
                ),
                io.Combo.Input(
                    "codec",
                    options=["auto", "h264", "av1"],
                    default="h264",
                    tooltip="Video codec. h264 default (sRGB).",
                ),
                io.Combo.Input(
                    "encoder",
                    options=["auto", "nvenc", "cpu"],
                    default="auto",
                    tooltip="Encoder for mp4/mkv h264. auto prefers NVIDIA NVENC and falls back to CPU software encode (also used for tiny frames under 128px, which NVENC rejects). nvenc forces hardware encode and raises if unavailable. cpu forces software encode.",
                ),
                io.Float.Input(
                    "crf",
                    default=18.0,
                    min=0.0,
                    max=63.0,
                    step=1.0,
                    tooltip="Encode quality. Lower is higher quality and a larger file. H.264 typical 18, AV1 typical 24.",
                ),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
        )

    @classmethod
    def execute(
        cls,
        video=None,
        audio: bool = True,
        filename_prefix: str = "video/ComfyUI",
        format: str = "mp4",
        codec: str = "h264",
        encoder: str = "auto",
        crf: float = 18.0,
        soundtrack=None,
        images=None,
    ) -> io.NodeOutput:
        include_audio = bool(audio)
        metadata = None
        audio_data = None
        if video is None:
            if images is None:
                raise ValueError("Keystone Save Video needs a video or images input.")
            if images.dim() != 4 or int(images.shape[0]) < 1:
                raise ValueError("Keystone Save Video needs at least 1 frame.")
            frame_rate = Fraction(24, 1)
            if include_audio and soundtrack is not None:
                dur = float(images.shape[0] / frame_rate) if frame_rate else 0.0
                audio_data = _trim_audio(soundtrack, dur)
        elif images is None:
            components = video.get_components()
            images = components.images
            frame_rate = components.frame_rate
            metadata = components.metadata
            audio_data = components.audio if include_audio else None
        else:
            if images.dim() != 4 or int(images.shape[0]) < 1:
                raise ValueError("Keystone Save Video needs at least 1 frame.")
            try:
                components = video.get_components()
            except Exception:
                components = None
            frame_rate = components.frame_rate if components is not None else Fraction(24, 1)
            metadata = components.metadata if components is not None else None
            audio_data = components.audio if components is not None else None
            if soundtrack is not None:
                audio_data = soundtrack
            if not include_audio:
                audio_data = None
            elif audio_data is not None and frame_rate:
                dur = float(images.shape[0] / frame_rate)
                audio_data = _trim_audio(audio_data, dur)
        out_video, width, height, _, _, _ = _package_loaded_video(
            images, frame_rate, audio_data, metadata, True
        )
        format_name, codec_name = _resolve_export_codec(format, codec)
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
            filename_prefix,
            folder_paths.get_output_directory(),
            width,
            height,
        )
        saved_metadata = None
        hidden = getattr(cls, "hidden", None)
        if not args.disable_metadata and hidden is not None:
            meta = {}
            extra = getattr(hidden, "extra_pnginfo", None)
            prompt = getattr(hidden, "prompt", None)
            if extra is not None:
                meta.update(extra)
            if prompt is not None:
                meta["prompt"] = prompt
            if meta:
                saved_metadata = meta
        file = f"{filename}_{counter:05}_.{Types.VideoContainer.get_extension(format_name)}"
        save_path = os.path.join(full_output_folder, file)
        enc = str(encoder or "auto")
        nvenc_compatible = format_name in ("mp4", "mkv") and codec_name == "h264"
        if enc == "nvenc" and not nvenc_compatible:
            raise ValueError("encoder 'nvenc' needs format mp4/mkv with codec h264.")
        use_nvenc = enc == "nvenc" or (
            enc == "auto" and nvenc_compatible
            and width >= _NVENC_MIN_DIM and height >= _NVENC_MIN_DIM
            and _nvenc_encoder_available()
        )
        if use_nvenc:
            try:
                _save_components_nvenc(images, frame_rate, audio_data, saved_metadata,
                                       save_path, float(crf) if crf is not None else None)
            except Exception:
                if enc == "nvenc":
                    raise
                out_video.save_to(
                    save_path,
                    format=Types.VideoContainer(format_name),
                    codec=Types.VideoCodec(codec_name),
                    metadata=saved_metadata,
                    crf=float(crf) if crf is not None else None,
                )
        else:
            out_video.save_to(
                save_path,
                format=Types.VideoContainer(format_name),
                codec=Types.VideoCodec(codec_name),
                metadata=saved_metadata,
                crf=float(crf) if crf is not None else None,
            )
        preview = ui.PreviewVideo([ui.SavedResult(file, subfolder, io.FolderType.output)])
        return io.NodeOutput(out_video, ui=preview)


def _h3_grid_pad_count(n: int) -> tuple[int, int]:
    """(target, pad) for n frames on H3's 17k+5 grid.

    Mirrors the workflow's pad expressions (``a + ((4 - (a % 17) + 17) % 17) + 1``,
    pad ``((4 - (a % 17) + 17) % 17) + 1``): 120f -> 124, 48f -> 56.
    """
    n = max(1, int(n))
    pad = ((4 - (n % 17) + 17) % 17) + 1
    return n + pad, pad


def _h3_duration_to_length(duration_s: int) -> tuple[int, float]:
    """Seconds (int) -> H3 length on the 17k+5 grid at 24 fps, plus actual duration.

    Stock path: ``raw = duration * 24``, then ``align_frame_count`` snaps up until
    ``n % 17 == 5`` (min 5). Same grid Empty MiniMax / Image to Video use.
    5s -> 124f (5.167s), 8s -> 192f, 15s -> 362f.
    """
    raw = max(5, int(duration_s) * int(_H3_FPS))
    length = int(_h3_align_frame_count(raw))
    actual = float(length) / float(_H3_FPS)
    return length, actual


def _h3_ratio_of(ratio_name: str) -> float:
    try:
        rw, rh = _H3_ASPECT_RATIOS[ratio_name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown aspect ratio {ratio_name!r}; expected one of "
            f"{', '.join(_H3_RATIO_NAMES)}."
        ) from exc
    return rw / rh


def _h3_snap_edge(value: float, multiple: int) -> int:
    if multiple <= 1:
        return max(1, int(round(value)))
    return max(multiple, int(round(value / multiple)) * multiple)


def _h3_best_area_fit(ratio: float, area: float, multiple: int) -> tuple[int, int]:
    """Megapixel fit: score neighbourhood so cinematic ratios don't skew."""
    base_w = _h3_snap_edge(math.sqrt(area * ratio), multiple)
    base_h = _h3_snap_edge(math.sqrt(area / ratio), multiple)
    step = max(1, multiple)
    best = None
    for dw in range(-2, 3):
        for dh in range(-2, 3):
            w = base_w + dw * step
            h = base_h + dh * step
            if w < step or h < step:
                continue
            if w > nodes.MAX_RESOLUTION or h > nodes.MAX_RESOLUTION:
                continue
            err = (abs(w * h - area) / area) + (abs(w / h - ratio) / ratio)
            if best is None or err < best[0]:
                best = (err, w, h)
    if best is None:
        raise ValueError(
            f"No valid size for area {area:.0f} on a {multiple}px grid within "
            f"MAX_RESOLUTION ({nodes.MAX_RESOLUTION})."
        )
    return best[1], best[2]


def _h3_validate_wh(width: int, height: int) -> tuple[int, int]:
    if width < 1 or height < 1:
        raise ValueError("Resolved dimensions must be positive.")
    if width > nodes.MAX_RESOLUTION or height > nodes.MAX_RESOLUTION:
        raise ValueError(
            f"Resolved dimensions {width}x{height} exceed ComfyUI "
            f"MAX_RESOLUTION ({nodes.MAX_RESOLUTION})."
        )
    return int(width), int(height)


def _h3_tensor_wh(match) -> tuple[int, int] | None:
    """Width/height from an IMAGE [B,H,W,C] or MASK [B,H,W] tensor."""
    if match is None:
        return None
    if not hasattr(match, "shape") or match.dim() < 2:
        raise ValueError("match size needs an image or mask tensor.")
    if match.dim() == 4:
        return int(match.shape[2]), int(match.shape[1])
    if match.dim() == 3:
        return int(match.shape[-1]), int(match.shape[-2])
    raise ValueError(f"match size got unexpected tensor rank {match.dim()}.")


def _h3_solve_size(
    mode: str,
    ratio_name: str,
    multiple: int,
    *,
    megapixels: float = 1.0,
    longer_size: int = 1024,
    shorter_size: int = 768,
    width: int = 1344,
    height: int = 768,
    multiplier: float = 1.0,
    reference: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """UniRatio-equivalent solve: pinned edges stay exact; megapixels trades both."""
    explicit = {
        ResizeType.SCALE_DIMENSIONS,
        ResizeType.MATCH_SIZE,
        ResizeType.SCALE_BY,
        str(ResizeType.SCALE_DIMENSIONS),
        str(ResizeType.MATCH_SIZE),
        str(ResizeType.SCALE_BY),
    }
    if mode in explicit:
        if mode in (ResizeType.SCALE_DIMENSIONS, str(ResizeType.SCALE_DIMENSIONS)):
            tw, th = float(width), float(height)
        else:
            if reference is None:
                raise ValueError(
                    f"'{mode}' needs a reference image or mask on the match input."
                )
            tw, th = float(reference[0]), float(reference[1])
            if mode in (ResizeType.SCALE_BY, str(ResizeType.SCALE_BY)):
                if multiplier <= 0.0:
                    raise ValueError("multiplier must be positive.")
                tw *= multiplier
                th *= multiplier
        return _h3_validate_wh(_h3_snap_edge(tw, multiple), _h3_snap_edge(th, multiple))

    ratio = _h3_ratio_of(ratio_name)

    if mode in (ResizeType.SCALE_TOTAL_PIXELS, str(ResizeType.SCALE_TOTAL_PIXELS)):
        if megapixels <= 0.0:
            raise ValueError("megapixels must be positive.")
        return _h3_validate_wh(*_h3_best_area_fit(ratio, megapixels * 1_000_000, multiple))

    if mode in (ResizeType.SCALE_LONGER_DIMENSION, str(ResizeType.SCALE_LONGER_DIMENSION)):
        if longer_size < 1:
            raise ValueError("longer_size must be positive.")
        pinned = _h3_snap_edge(longer_size, multiple)
        other = _h3_snap_edge(pinned / ratio if ratio >= 1.0 else pinned * ratio, multiple)
        return _h3_validate_wh(*((pinned, other) if ratio >= 1.0 else (other, pinned)))

    if mode in (ResizeType.SCALE_SHORTER_DIMENSION, str(ResizeType.SCALE_SHORTER_DIMENSION)):
        if shorter_size < 1:
            raise ValueError("shorter_size must be positive.")
        pinned = _h3_snap_edge(shorter_size, multiple)
        other = _h3_snap_edge(pinned * ratio if ratio >= 1.0 else pinned / ratio, multiple)
        return _h3_validate_wh(*((other, pinned) if ratio >= 1.0 else (pinned, other)))

    if mode in (ResizeType.SCALE_WIDTH, str(ResizeType.SCALE_WIDTH)):
        if width < 1:
            raise ValueError("width must be positive.")
        pinned = _h3_snap_edge(width, multiple)
        return _h3_validate_wh(pinned, _h3_snap_edge(pinned / ratio, multiple))

    if mode in (ResizeType.SCALE_HEIGHT, str(ResizeType.SCALE_HEIGHT)):
        if height < 1:
            raise ValueError("height must be positive.")
        pinned = _h3_snap_edge(height, multiple)
        return _h3_validate_wh(_h3_snap_edge(pinned * ratio, multiple), pinned)

    raise ValueError(f"Unsupported sizing mode: {mode!r}")


def _h3_match_input() -> io.MultiType.Input:
    return io.MultiType.Input(
        "match",
        [io.Image, io.Mask],
        tooltip="Reference image or mask. Aspect ratio is ignored.",
    )


def _h3_size_by_options(*, megapixels: float = 1.0, total_pixels_first: bool = False) -> list:
    """DynamicCombo options — H3 defaults first (scale width 1344).

    ``total_pixels_first`` puts the megapixel budget mode first so it becomes the
    selected sizing mode; ``megapixels`` sets that mode's default budget.
    """
    total_pixels = io.DynamicCombo.Option(
        ResizeType.SCALE_TOTAL_PIXELS,
        [
            io.Float.Input(
                "megapixels",
                default=megapixels,
                min=0.01,
                max=16.0,
                step=0.01,
                tooltip="Total pixel budget. 1.0 is roughly 1024x1024; H3 1344x768 is ~1.03 MP.",
            ),
        ],
    )
    opts = [
        io.DynamicCombo.Option(
            ResizeType.SCALE_WIDTH,
            [
                io.Int.Input(
                    "width",
                    default=1344,
                    min=1,
                    max=nodes.MAX_RESOLUTION,
                    step=1,
                    tooltip="Width is pinned; height follows the aspect ratio. Stock H3 empty latent is 1344 at 16:9.",
                ),
            ],
        ),
        io.DynamicCombo.Option(
            ResizeType.SCALE_HEIGHT,
            [
                io.Int.Input(
                    "height",
                    default=768,
                    min=1,
                    max=nodes.MAX_RESOLUTION,
                    step=1,
                    tooltip="Height is pinned; width follows the aspect ratio.",
                ),
            ],
        ),
        io.DynamicCombo.Option(
            ResizeType.SCALE_SHORTER_DIMENSION,
            [
                io.Int.Input(
                    "shorter_size",
                    default=768,
                    min=1,
                    max=nodes.MAX_RESOLUTION,
                    step=1,
                    tooltip="Shorter edge lands on this (after grid snap); longer edge follows aspect. H3 base short edge is 768.",
                ),
            ],
        ),
        io.DynamicCombo.Option(
            ResizeType.SCALE_LONGER_DIMENSION,
            [
                io.Int.Input(
                    "longer_size",
                    default=1344,
                    min=1,
                    max=nodes.MAX_RESOLUTION,
                    step=1,
                    tooltip="Longer edge lands on this (after grid snap); shorter edge follows aspect.",
                ),
            ],
        ),
        total_pixels,
        io.DynamicCombo.Option(
            ResizeType.SCALE_DIMENSIONS,
            [
                io.Int.Input(
                    "width",
                    default=1344,
                    min=1,
                    max=nodes.MAX_RESOLUTION,
                    step=1,
                    tooltip="Exact width. Aspect ratio is ignored.",
                ),
                io.Int.Input(
                    "height",
                    default=768,
                    min=1,
                    max=nodes.MAX_RESOLUTION,
                    step=1,
                    tooltip="Exact height. Aspect ratio is ignored.",
                ),
            ],
        ),
        io.DynamicCombo.Option(ResizeType.MATCH_SIZE, [_h3_match_input()]),
        io.DynamicCombo.Option(
            ResizeType.SCALE_BY,
            [
                _h3_match_input(),
                io.Float.Input(
                    "multiplier",
                    default=1.0,
                    min=0.01,
                    max=8.0,
                    step=0.01,
                    tooltip="Scale factor applied to the reference's size.",
                ),
            ],
        ),
    ]
    if total_pixels_first:
        opts.remove(total_pixels)
        opts.insert(0, total_pixels)
    return opts


class KeystoneH3Frameset(io.ComfyNode):
    """Keystone H3 Frameset: canvas hub locked to 24 fps (width/height + int/float duration + 17k+5 length)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KeystoneH3Frameset",
            display_name="Keystone H3 Frameset",
            category="Keystone/video",
            search_aliases=[
                "cf h3 frameset",
                "h3 frameset",
                "h3 size",
                "h3 duration",
                "minimax frameset",
                "minimax hub",
                "h3 hub",
                "h3 length",
                "17k+5",
                "width height length",
                "cuteandfunny",
            ],
            description=(
                "Frameset hub for MiniMax H3, locked to 24 fps. UniRatio-style aspect + sizing "
                "rule -> width/height on a grid (default 32). Duration in whole seconds "
                "-> length on the 17k+5 frame grid (stock snap-up: 5s -> 124). "
                "Outputs both the int seconds and the float seconds (length / 24) plus "
                "the frame length. Wire width/height/length into Empty MiniMax, "
                "Image to Video, CF Reference Generation. "
                "The upscale widget retargets the resolved generation size to a megapixel "
                "budget on the same grid (upscale_w/upscale_h); 0.4MP base + 1.0 upscale "
                "-> ~1.0MP at the same aspect. "
                "The width, height, duration_float and length sockets are optional overrides: "
                "connect one to reuse an upstream value exactly instead of the widgets below "
                "(a connected length is snapped up to the grid and both durations follow it). "
                "Disconnected (0) keeps the widget values."
            ),
            inputs=[
                io.Combo.Input(
                    "aspect_ratio",
                    options=_H3_RATIO_NAMES,
                    default="9:16",
                    tooltip="Target shape. Portrait variants are listed separately. Ignored by scale dimensions, match size, and scale by multiplier. Skipped for any edge with a width/height wire connected.",
                ),
                io.DynamicCombo.Input(
                    "size_by",
                    tooltip="How to fix the size: pin one edge, both edges, megapixels, or a reference image. Skipped for any edge with a width/height wire connected.",
                    options=_h3_size_by_options(megapixels=0.4, total_pixels_first=True),
                ),
                io.Combo.Input(
                    "multiple",
                    options=_H3_SIZE_MULTIPLES,
                    default="32",
                    tooltip="Both edges land on this grid. H3 uses 32. 'disabled' returns exact pixels. Skipped for any edge with a width/height wire connected.",
                ),
                io.Int.Input(
                    "duration",
                    default=7,
                    min=1,
                    max=150,
                    step=1,
                    tooltip=(
                        "Target duration in whole seconds at locked 24 fps. Converted to raw "
                        f"frames (seconds x {_H3_FPS}) then snapped up to the next "
                        "17k+5 grid length (5s -> 124 frames / ~5.17s actual). Trained "
                        "range is roughly 5-15s. Wiring an INT here overrides the widget; "
                        "a length or duration_float wire overrides this widget entirely."
                    ),
                ),
                io.Float.Input(
                    "upscale",
                    default=1.0,
                    min=0.5,
                    max=4.0,
                    step=0.1,
                    tooltip="Target megapixels for the upscale outputs. Rescales the resolved generation size (out_w/out_h aspect) to this MP budget on the same multiple grid. 0.4MP base + 1.0 -> ~1.0MP upscale_w/upscale_h.",
                ),
                io.Int.Input(
                    "width",
                    default=0,
                    min=0,
                    max=nodes.MAX_RESOLUTION,
                    step=1,
                    optional=True,
                    force_input=True,
                    tooltip="Optional width override: connect an upstream width to reuse it exactly (widgets skipped for width). 0 (disconnected) uses the aspect/size widgets.",
                ),
                io.Int.Input(
                    "height",
                    default=0,
                    min=0,
                    max=nodes.MAX_RESOLUTION,
                    step=1,
                    optional=True,
                    force_input=True,
                    tooltip="Optional height override: connect an upstream height to reuse it exactly (widgets skipped for height). 0 (disconnected) uses the aspect/size widgets.",
                ),
                io.Float.Input(
                    "duration_float",
                    default=0.0,
                    min=0.0,
                    max=150.0,
                    step=0.01,
                    optional=True,
                    force_input=True,
                    tooltip="Optional exact-seconds override: connect to time from float seconds instead of the whole-seconds duration widget. Rounded to frames and snapped up to the 17k+5 grid; both duration outputs and length follow it. 0 (disconnected) uses the duration widget.",
                ),
                io.Int.Input(
                    "length",
                    default=0,
                    min=0,
                    max=3600,
                    step=1,
                    optional=True,
                    force_input=True,
                    tooltip="Optional frame-count override: connect an upstream length to reuse it. Snapped up to the 17k+5 grid when needed; both duration outputs follow it. 0 (disconnected) uses the duration widget.",
                ),
            ],
            outputs=[
                io.Int.Output(
                    display_name="width",
                    tooltip="Resolved width. Wire to MiniMax H3 width.",
                ),
                io.Int.Output(
                    display_name="height",
                    tooltip="Resolved height. Wire to MiniMax H3 height.",
                ),
                io.Int.Output(
                    display_name="duration",
                    tooltip="Snapped duration in whole seconds at locked 24 fps (rounded length / 24).",
                ),
                io.Float.Output(
                    display_name="duration_float",
                    tooltip="Same snapped duration as float seconds (length / 24 at locked 24 fps).",
                ),
                io.Int.Output(
                    display_name="length",
                    tooltip="Total frames on the 17k+5 grid at locked 24 fps. Wire to MiniMax H3 length.",
                ),
                io.Int.Output(
                    display_name="upscale_w",
                    tooltip="Upscaled width at the upscale MP budget, same aspect as width/height on the multiple grid. Wire to the image upscale width.",
                ),
                io.Int.Output(
                    display_name="upscale_h",
                    tooltip="Upscaled height at the upscale MP budget, same aspect as width/height on the multiple grid. Wire to the image upscale height.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        aspect_ratio: str = "9:16",
        multiple: str = "32",
        duration: int = 7,
        size_by: dict | None = None,
        upscale: float = 1.0,
        width: int = 0,
        height: int = 0,
        duration_float: float = 0.0,
        length: int = 0,
    ) -> io.NodeOutput:
        size_by = size_by or {"size_by": str(ResizeType.SCALE_TOTAL_PIXELS), "megapixels": 0.4}
        mode = size_by.get("size_by", str(ResizeType.SCALE_WIDTH))
        reference = None
        if mode in _H3_EXPLICIT_SIZE_MODES or mode in {
            str(ResizeType.MATCH_SIZE),
            str(ResizeType.SCALE_BY),
        }:
            if size_by.get("match") is not None:
                reference = _h3_tensor_wh(size_by.get("match"))

        grid = 1 if multiple == "disabled" else int(multiple)
        solved_w, solved_h = _h3_solve_size(
            mode,
            aspect_ratio,
            grid,
            megapixels=float(size_by.get("megapixels", 1.0)),
            longer_size=int(size_by.get("longer_size", 1344)),
            shorter_size=int(size_by.get("shorter_size", 768)),
            width=int(size_by.get("width", 1344)),
            height=int(size_by.get("height", 768)),
            multiplier=float(size_by.get("multiplier", 1.0)),
            reference=reference,
        )
        # Wired overrides win over the widgets (0 / None = disconnected).
        width_in = int(width or 0)
        height_in = int(height or 0)
        out_w = width_in if width_in > 0 else int(solved_w)
        out_h = height_in if height_in > 0 else int(solved_h)
        out_w, out_h = _h3_validate_wh(out_w, out_h)
        try:
            target_mp = float(upscale)
        except (TypeError, ValueError):
            target_mp = 1.0
        if not math.isfinite(target_mp) or target_mp <= 0.0:
            raise ValueError("upscale must be a positive megapixel budget.")
        target_mp = min(4.0, max(0.5, target_mp))
        upscale_w, upscale_h = _h3_validate_wh(
            *_h3_best_area_fit(out_w / out_h, target_mp * 1_000_000, grid)
        )

        length_in = int(length or 0)
        float_in = float(duration_float or 0.0)
        if length_in > 0:
            # Upstream frame count: snap up so the grid math stays correct,
            # then both durations follow the snapped length.
            snapped = int(_h3_align_frame_count(max(1, length_in)))
            if snapped != length_in:
                _h3_snap_note("Keystone H3 Frameset", length_in, snapped, "up", "-",
                              "length wire snapped to the 17k+5 grid")
            duration_float_out = snapped / float(_H3_FPS)
        elif float_in > 0:
            raw = max(5, int(round(float_in * int(_H3_FPS))))
            snapped = int(_h3_align_frame_count(raw))
            duration_float_out = snapped / float(_H3_FPS)
        else:
            snapped, duration_float_out = _h3_duration_to_length(int(duration))
        duration_int_out = _duration_from_seconds(float(duration_float_out), False)
        return io.NodeOutput(
            int(out_w), int(out_h), int(duration_int_out), float(duration_float_out), int(snapped),
            int(upscale_w), int(upscale_h)
        )


class KeystoneH3LatentUpscale(io.ComfyNode):
    """Pass-2 latent for two-pass H3: resize only the video, keep the audio as clean context."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KeystoneH3LatentUpscale",
            display_name="Keystone H3 Latent Upscale",
            category="Keystone/video",
            search_aliases=["h3 upscale", "h3 hires", "two pass", "latent upscale minimax"],
            description=(
                "Upscales the video of a MiniMax H3 AV latent for a refine pass: 'model' runs a latent "
                "upscale model (falls back to bilinear when none is wired), the others resize. Audio is "
                "untouched and masked by audio_refine (0 keeps pass-1 audio exactly; the model still "
                "attends to it, so lip sync holds)."
            ),
            inputs=[
                io.Latent.Input("samples"),
                io.Int.Input("width", default=768, min=32, max=nodes.MAX_RESOLUTION, step=16,
                             tooltip="Wire Keystone H3 Frameset upscale_w."),
                io.Int.Input("height", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=16,
                             tooltip="Wire Keystone H3 Frameset upscale_h."),
                io.Combo.Input("method", options=["model", "bilinear", "bislerp", "nearest-exact"], default="model"),
                io.Float.Input("audio_refine", default=0.0, min=0.0, max=1.0, step=0.05,
                               tooltip="Audio denoise in the refine pass. 0 keeps pass-1 audio, 1 re-generates it."),
                io.LatentUpscaleModel.Input("upscale_model", optional=True),
            ],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, samples, width, height, method="model", audio_refine=0.0, upscale_model=None) -> io.NodeOutput:
        if method == "model" and upscale_model is None:
            cf_warn("[Keystone H3 Latent Upscale] method 'model' without an upscale_model; using bilinear.")
            method = "bilinear"
        latents = samples["samples"]
        if method == "model":
            out = dict(MiniMaxH3LatentUpscaleWithModel.execute(upscale_model, samples, width, height).result[0])
        else:
            video = latents.tensors[0] if latents.is_nested else latents
            video = comfy.utils.common_upscale(video, width // 16, height // 16, method, "disabled")
            out = samples.copy()
            out["samples"] = comfy.nested_tensor.NestedTensor((video, latents.tensors[1])) if latents.is_nested else video
            out.pop("noise_mask", None)
        if latents.is_nested:
            video, audio = out["samples"].tensors
            out["noise_mask"] = comfy.nested_tensor.NestedTensor((
                torch.ones_like(video[:, :1]),
                torch.full_like(audio[:, :1], float(audio_refine)),
            ))
        return io.NodeOutput(out)






def _cf_center_crop_xy(old_w: int, old_h: int, width: int, height: int) -> tuple[int, int]:
    """(x, y) trim per side of comfy.utils.common_upscale(crop='center') for old -> new size."""
    old_aspect = old_w / old_h
    new_aspect = width / height
    x = y = 0
    if old_aspect > new_aspect:
        x = round((old_w - old_w * (new_aspect / old_aspect)) / 2)
    elif old_aspect < new_aspect:
        y = round((old_h - old_h * (old_aspect / new_aspect)) / 2)
    return int(x), int(y)


def _cf_lanczos(samples: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Threaded lanczos on NCHW, pixel-identical to comfy.utils.lanczos (shared with reference.py)."""
    from .reference import _lanczos

    return _lanczos(samples, width, height)


def _cf_effective_crop(old_w: int, old_h: int, width: int, height: int, crop: str) -> str:
    """'center' that crops nothing is the same pixels as 'disabled' (lets encode-cache keys match)."""
    if crop == "center" and _cf_center_crop_xy(old_w, old_h, width, height) == (0, 0):
        return "disabled"
    return crop


def _cf_upscale(samples: torch.Tensor, width: int, height: int, method: str, crop: str) -> torch.Tensor:
    """comfy.utils.common_upscale for 4-D NCHW with the threaded lanczos; anything else -> stock."""
    if samples.ndim != 4 or method != "lanczos":
        return comfy.utils.common_upscale(samples, width, height, method, crop)
    s = samples
    if crop == "center":
        x, y = _cf_center_crop_xy(int(samples.shape[-1]), int(samples.shape[-2]), width, height)
        s = samples.narrow(-2, y, int(samples.shape[-2]) - y * 2).narrow(-1, x, int(samples.shape[-1]) - x * 2)
    return _cf_lanczos(s, width, height)


def _cf_h3_resize(image: torch.Tensor, width: int, height: int, crop: str, method: str = "lanczos") -> torch.Tensor:
    """Ref resize with selectable filter. ``lanczos`` is bit-identical to stock ``_resize`` (threaded)."""
    method = str(method or "lanczos")
    samples = image[..., :3].movedim(-1, 1)
    samples = _cf_upscale(samples, width, height, method, crop)
    return samples.movedim(1, -1)


# --- CF Image Bin: ordered refs cable ---
#
# Cable type is ``CF_REFS``: an ordered tuple of [1,H,W,C] IMAGE tensors,
# Ref 1..N in bin order. No cross-pack import; consumers match the type string.
# Limits mirror the frontend (web/cf_image_bin.js MAX_IMAGES / TRAINED_DEFAULT);
# keep them in sync.



_CF_EDIT_TIMING_KEYS = ("decode", "resample", "resize", "vae", "mask", "audio", "preview")
def _cf_video_latent_t(n_frames: int) -> int:
    """Latent frames the H3 VAE produces for n pixel frames (1 for a still, else 17k+5 grid)."""
    n = int(n_frames)
    if n <= 1:
        return 1
    return 2 if n <= 5 else ((n - 5) // 17) * 5 + 2


def _cf_h3_add_time(timings, key: str, t0: float) -> None:
    if timings is None:
        return
    timings[key] = timings.get(key, 0.0) + (time.perf_counter() - t0)


def _cf_h3_log_edit_timing(label: str, timings, total: float) -> None:
    parts = [f"{key} {timings.get(key, 0.0):.2f}s" for key in _CF_EDIT_TIMING_KEYS]
    cf_log(f"[{label}] timing: {', '.join(parts)}, total {total:.2f}s")


def _cf_h3_resample_indices(n: int, src_fps: float, dst_fps: float = float(_H3_FPS)) -> list[int]:
    """Nearest source frame for each output time t = k / dst_fps over the source duration.

    Source frame i is taken to start at i / src_fps (constant frame rate). Output
    count = ceil(n * dst / src) (a 10 s 30 fps clip -> 240). Same rate -> identity.
    """
    n = int(n)
    if n <= 0:
        return []
    src = float(src_fps)
    dst = float(dst_fps)
    if src <= 0 or dst <= 0 or abs(src - dst) < 1e-6:
        return list(range(n))
    duration = n / src
    count = max(1, int(math.ceil(duration * dst - 1e-6)))
    return [min(n - 1, int(math.floor((k / dst) * src + 0.5 + 1e-9))) for k in range(count)]


def _cf_resample_to_h3(frames: torch.Tensor, src_fps: float) -> torch.Tensor:
    idx = _cf_h3_resample_indices(int(frames.shape[0]), src_fps, float(_H3_FPS))
    if len(idx) == int(frames.shape[0]) and idx == list(range(len(idx))):
        return frames
    return frames[torch.tensor(idx, dtype=torch.long, device=frames.device)]


_CF_FPS_NOTICE_SHOWN: list = []


def _cf_ref_video_source(value, ref_video_fps, name, label):
    """IMAGE tensor or VIDEO input -> (frames, source fps, own audio or None).

    ref_video_fps > 0 forces the source fps. 0 = auto: a VIDEO input's
    frame_rate (stock Load Video, Keystone Load Video's video output, Create Video);
    an IMAGE batch carries no rate, so it is assumed to already be 24 fps.
    """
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
        if abs(fps - _H3_FPS) > 1e-3:
            cf_log(f"[{label}] {name}: source {fps:.3f} fps -> resampled to {_H3_FPS} fps by timestamp.")
    else:
        fps = float(_H3_FPS)
        if not _CF_FPS_NOTICE_SHOWN:
            _CF_FPS_NOTICE_SHOWN.append(True)
            cf_log(f"[{label}] IMAGE ref frames carry no fps; assuming {_H3_FPS} (shown once). Wire a VIDEO or set ref_video_fps.")
    return frames, fps, audio





_CF_GUIDE_MODES = ["keyframes", "clip"]


def _cf_guide_plan(frame_count: int, n_src: int, mode: str = "keyframes", start: int = 0,
                   end: int = -1, stride: int = 24, clip_max_frames: int = 0) -> list[tuple[int, int]]:
    """List of (target_frame_idx, n_frames) guides. Guide frame i is anchored at output frame i
    (same 24 fps timeline as the resampled source).

    keyframes: single frames at start, start+stride, ... plus the last eligible frame
    when the previous anchor is at least stride/2 away.
    clip: one contiguous clip from ``start``, cut to the 17k+5 grid (stock rule), capped
    by ``clip_max_frames`` (0 = no cap) and by the output length.
    """
    frame_count = int(frame_count)
    n_src = int(n_src)
    last = min(frame_count, n_src) - 1
    if end is not None and int(end) >= 0:
        last = min(last, int(end))
    start = max(0, int(start))
    if last < start:
        return []
    if mode == "clip":
        n = last - start + 1
        if clip_max_frames and int(clip_max_frames) > 0:
            n = min(n, int(clip_max_frames))
        if n < 5:
            return [(start, 1)]
        while n % 17 != 5:
            n -= 1
        return [(start, n)]
    stride = max(1, int(stride))
    idx = list(range(start, last + 1, stride))
    if last - idx[-1] >= max(1, stride // 2):  # end anchor unless one is already near
        idx.append(last)
    return [(i, 1) for i in idx]


def _cf_guide_cost(width: int, height: int, frame_count: int, plan) -> tuple[int, int, float]:
    """(target video rows, extra guide rows, rough step-time ratio vs no guide).

    Ratio model (token-dominated DiT): half linear (MLP/proj) + half attention (quadratic),
    ignoring text/ref/audio rows, so it slightly overstates the ratio when refs are large.
    """
    rows_per_t = math.ceil(int(height) / 32) * math.ceil(int(width) / 32)
    base = _h3_temporal_shape(frame_count)[1] * rows_per_t
    extra = sum(_cf_video_latent_t(n) for _, n in plan) * rows_per_t
    r = (base + extra) / max(1, base)
    return base, extra, 0.5 * r + 0.5 * r * r


class KeystoneH3AddGuide(io.ComfyNode):
    """Keystone H3 Add Guide: anchor frames of a source clip onto the MiniMax H3 target timeline.

    Mirrors stock ``MiniMaxH3AddGuide`` (center-crop to the output canvas, VAE encode,
    append to ``minimax_keyframes`` on positive, 17k+5 clip rule, optional audio anchor)
    and adds: IMAGE or VIDEO input with automatic 24 fps timestamp resample (same helper
    as CF Reference Generation), keyframe stride / clip cap to bound compute, and a cost readout.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KeystoneH3AddGuide",
            display_name="Keystone H3 Add Guide",
            category="Keystone/video",
            search_aliases=["cf add guide", "minimax guide", "h3 guide", "keyframe guide", "cuteandfunny"],
            description=(
                "Guide = keep the clip's room, camera and motion: frames of the source clip are pinned at the same "
                "output frames (stock MiniMax H3 Add Guide mechanism). Refs + prompt (CF Reference Generation) = who/what "
                "changes. Wire positive + latent from CF Reference Generation, the same VIDEO you use as ref_video_1, and "
                "feed the outputs to the sampler. Guides are encoded at the output size (the model requires it); "
                "cost scales with how many frames are anchored, so prefer keyframes with a stride over a full clip. "
                "Guided frames copy the source pixels' layout, so for a person swap keep the stride coarse "
                "(the swapped person is free between anchors) or the original person may persist."
            ),
            inputs=[
                io.Conditioning.Input("positive"),
                io.Latent.Input("latent", tooltip="MiniMax H3 AV latent (e.g. CF Reference Generation's latent output)."),
                io.Vae.Input("vae"),
                io.MultiType.Input(
                    io.Image.Input("video", tooltip="Guide clip: VIDEO (any fps, auto-resampled to 24 by timestamp) or IMAGE frames (assumed 24 fps unless video_fps is set)."),
                    types=[io.Image, io.Video]),
                io.Combo.Input("mode", options=list(_CF_GUIDE_MODES), default="keyframes",
                    tooltip="keyframes: single frames every `stride` frames (+ last) - cheap. clip: one contiguous 17k+5 clip like stock - strongest, up to ~3x slower at full length."),
                io.Int.Input("stride", default=24, min=1, max=600, step=1,
                    tooltip="keyframes mode: anchor every Nth output frame (24 = 1/s). Lower = tighter motion lock, more compute."),
                io.Int.Input("start_frame", default=0, min=0, max=9999, step=1, tooltip="First output frame to guide (guide frame i is pinned at output frame i)."),
                io.Int.Input("end_frame", default=-1, min=-1, max=9999, step=1, tooltip="Last output frame to guide (-1 = to the end of output or clip)."),
                io.Int.Input("clip_max_frames", default=0, min=0, max=3600, step=17,
                    tooltip="clip mode: cap guide length (0 = full overlap). Cut down to the 17k+5 grid."),
                io.Float.Input("video_fps", default=0.0, min=0.0, max=240.0, step=0.001,
                    tooltip="Source fps override. 0 = auto (VIDEO frame rate; IMAGE assumed 24)."),
                io.Boolean.Input("guide_audio", default=False,
                    tooltip="Also anchor the VIDEO's own soundtrack at start_frame (keeps original audio). Needs audio_vae."),
                io.Vae.Input("audio_vae", optional=True),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Latent.Output(display_name="latent"),
                io.String.Output(display_name="info", tooltip="Guides placed + extra tokens + rough step-time ratio."),
            ],
        )

    @classmethod
    def execute(cls, positive, latent, vae, video, mode="keyframes", stride=24, start_frame=0, end_frame=-1,
                clip_max_frames=0, video_fps=0.0, guide_audio=False, audio_vae=None) -> io.NodeOutput:
        from comfy.ldm.minimax.model import FRAME_PER_TOKEN, FRAME_RESCALE
        samples = latent["samples"]
        if not samples.is_nested or len(samples.tensors) != 2 or samples.tensors[0].ndim != 5 or samples.tensors[0].shape[1] != 24:
            raise ValueError("Keystone H3 Add Guide expects a MiniMax H3 AV latent")
        vlat = samples.tensors[0]
        height, width = vlat.shape[3] * 16, vlat.shape[4] * 16
        frame_count = sum(FRAME_PER_TOKEN[k % 5] for k in range(vlat.shape[2]))

        frames, src_fps, own_audio = _cf_ref_video_source(video, video_fps, "video", "Keystone H3 Add Guide")
        frames = _cf_resample_to_h3(frames, src_fps)
        if int(frames.shape[0]) != int(frame_count):
            d = int(frames.shape[0]) - int(frame_count)
            cf_log(f"[Keystone H3 Add Guide] WARNING guide clip {int(frames.shape[0])}f vs latent {frame_count}f: "
                  + (f"last {d} clip frames unused." if d > 0 else f"last {-d} output frames unguided (no padding).")
                  + " Match CF Reference Generation length to the snapped clip length.")
        plan = _cf_guide_plan(frame_count, frames.shape[0], mode, start_frame, end_frame, stride, clip_max_frames)
        if not plan:
            raise ValueError(f"Keystone H3 Add Guide: no frames to guide (start {start_frame}, end {end_frame}, "
                             f"output {frame_count} frames, clip {frames.shape[0]} frames).")

        keyframes = list(positive[0][1].get("minimax_keyframes", []))
        for idx, n in plan:
            # stock: center cover-crop to the output canvas, then VAE encode
            px = _h3_resize(frames[idx:idx + n], width, height, "center")
            keyframes.append({"resolved_frame_index": int(idx), "latent": vae.encode(px)})

        if guide_audio and own_audio is not None:
            if audio_vae is None:
                raise ValueError("Keystone H3 Add Guide: guide_audio needs audio_vae")
            a0 = int(plan[0][0])
            wav, sr = own_audio["waveform"], int(own_audio["sample_rate"])
            off = -(-(a0 * sr) // _H3_FPS)
            trimmed = {"waveform": wav[..., off:].contiguous(), "sample_rate": sr}
            audio_latent, audio_rt = _h3_encode_ref_audio(audio_vae, trimmed)
            max_rt = math.floor(samples.tensors[1].shape[-1] - FRAME_RESCALE * a0)
            if max_rt >= 1:
                if audio_rt > max_rt:
                    audio_latent = audio_latent[..., :max_rt].clone()
                keyframes.append({"resolved_frame_index": a0, "audio_latent": audio_latent})

        positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})
        base, extra, ratio = _cf_guide_cost(width, height, frame_count, plan)
        where = ", ".join(f"{i}" if n == 1 else f"{i}+{n}f" for i, n in plan)
        info = (f"{len(plan)} guide(s) at output frame(s) [{where}] on {width}x{height}, {frame_count}f; "
                f"+{extra} video tokens over {base} (~{ratio:.2f}x step time, rough)")
        cf_log(f"[Keystone H3 Add Guide] {info}")
        return io.NodeOutput(positive, latent, info)


# --- CF H3 Masked Edit (masked video-to-video in MiniMax H3 units) ---
#
# Source clip -> VAE latent as the starting point; a nested noise_mask (same
# pattern as ComfyUI-H3-Multishot h3_retake) says which H3 rows regenerate.
# The model reads it per 2x2 latent patch (32 px) per latent frame
# (comfy/ldm/minimax/model.py mask_row_values / model_base._pool_masks_to_token_grid)
# and pins preserved rows at the cond timestep; the sampler re-injects them each
# step (samplers.py KSamplerX0Inpaint, model_base.scale_latent_inpaint).
# No extra tokens: cost equals a plain render of the same size/length.

_CF_H3_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)  # == comfy.ldm.minimax.model.FRAME_PER_TOKEN (asserted at runtime)


def _cf_h3_latent_frame_spans(latent_t: int) -> list[tuple[int, int]]:
    """[start, end) pixel-frame span of each latent frame: 1,4,4,4,4 repeating per 17 frames."""
    spans, cur = [], 0
    for k in range(int(latent_t)):
        n = _CF_H3_FRAME_PER_TOKEN[k % 5]
        spans.append((cur, cur + n))
        cur += n
    return spans


def _cf_fit_frame_count(x: torch.Tensor, n: int) -> torch.Tensor:
    """Trim to n or pad by repeating the last frame (dim 0)."""
    if x.shape[0] >= n:
        return x[:n]
    return torch.cat([x, x[-1:].expand(n - x.shape[0], *x.shape[1:])], dim=0)


_CF_CUT_CACHE: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()
_CF_CUT_CHUNK = 16


def _cf_cut_diffs(frames: torch.Tensor, size: int = 48) -> torch.Tensor:
    """Per-pair mean |grey diff| on size x size area thumbnails. Same math as the old one-shot version
    (every op is per frame), but in 16-frame chunks so no full-res float copy of the whole clip is made
    (124 f 1080p: ~1 GB -> ~130 MB peak), and cached per source tensor (SAM3.1 + Masked Edit share it)."""
    key = (_cf_tensor_fingerprint(frames), int(size))
    hit = _CF_CUT_CACHE.get(key)
    if hit is not None:
        _CF_CUT_CACHE.move_to_end(key)
        return hit.clone()
    n = int(frames.shape[0])
    parts = []
    for a in range(0, n, _CF_CUT_CHUNK):
        g = frames[a:a + _CF_CUT_CHUNK, ..., :3].float().mean(dim=-1, keepdim=True).movedim(-1, 1).cpu()
        parts.append(torch.nn.functional.interpolate(g, size=(size, size), mode="area"))
        del g
    g = torch.cat(parts)
    d = (g[1:] - g[:-1]).abs().mean(dim=(1, 2, 3))
    _CF_CUT_CACHE[key] = d.clone()
    while len(_CF_CUT_CACHE) > 8:
        _CF_CUT_CACHE.popitem(last=False)
    return d


def _cf_detect_cuts(frames: torch.Tensor, threshold: float = 0.12, size: int = 48) -> list[int]:
    """Frame indices i where a hard cut starts (between i-1 and i). CPU, downscaled grey MAD,
    also requiring the jump to be >= 4x the clip's median difference."""
    n = int(frames.shape[0])
    if n < 2:
        return []
    d = _cf_cut_diffs(frames, int(size))
    med = float(d.median()) if d.numel() else 0.0
    return [i + 1 for i, v in enumerate(d.tolist()) if v > threshold and v >= 4.0 * max(med, 1e-4)]


def _cf_build_h3_mask(mask_px: torch.Tensor, latent_t: int, lat_h: int, lat_w: int,
                      grow_px: int = 32, feather_px: int = 16, invert: bool = False,
                      preserve_strength: float = 0.0, cuts=()) -> tuple[torch.Tensor, list[int]]:
    """[F, H, W] pixel mask (1 = regenerate, F = 17n+5 output frames) -> [latent_t, lat_h, lat_w].

    Max over each latent frame's pixel frames and over each 16 px latent cell; grow
    and feather in latent cells (16 px); latent blocks touching a cut take the union
    of their neighbours plus one extra cell of grow. Unmasked value = preserve_strength.
    """
    m = mask_px.float()
    if invert:
        m = 1.0 - m
    m = m.clamp(0, 1)
    # spatial: max per latent cell
    m = torch.nn.functional.adaptive_max_pool2d(m[:, None], (lat_h, lat_w))[:, 0]
    # temporal: max over each latent frame's pixel frames
    spans = _cf_h3_latent_frame_spans(latent_t)
    lm = torch.stack([m[a:b].amax(dim=0) for a, b in spans])
    # cuts: union across neighbours for blocks containing / starting at a cut
    cut_blocks = []
    for c in cuts or ():
        for k, (a, b) in enumerate(spans):
            if a <= c < b:
                cut_blocks.append(k)
                break
    base = lm.clone()
    extra = set()
    for k in sorted(set(cut_blocks)):
        lo, hi = max(0, k - 1), min(latent_t, k + 2)
        u = base[lo:hi].amax(dim=0)
        for j in range(lo, hi):
            lm[j] = torch.maximum(lm[j], u)
            extra.add(j)
    r = max(0, int(math.ceil(int(grow_px) / 16)))
    if r:
        lm = torch.nn.functional.max_pool2d(lm[:, None], 2 * r + 1, stride=1, padding=r)[:, 0]
    if extra:
        idx = sorted(extra)
        lm[idx] = torch.nn.functional.max_pool2d(lm[idx][:, None], 3, stride=1, padding=1)[:, 0]
    f = max(0, int(math.ceil(int(feather_px) / 16)))
    if f:
        soft = torch.nn.functional.avg_pool2d(lm[:, None], 2 * f + 1, stride=1, padding=f,
                                              count_include_pad=False)[:, 0]
        lm = torch.maximum(lm, soft)
    p = float(max(0.0, min(1.0, preserve_strength)))
    lm = p + (1.0 - p) * lm
    return lm.clamp(0, 1), sorted(set(cut_blocks))


def _cf_audio_mask(shape, mode: str, have_audio_t: int):
    """[B, C, 2, Ta] mask: keep -> 0 over the encoded source span, 1 on any padded tail;
    regenerate -> all 1 (h3_retake pattern: full latent shape, time last)."""
    m = torch.ones(shape, dtype=torch.float32)
    if mode == "keep" and have_audio_t > 0:
        m[..., :min(int(have_audio_t), shape[-1])] = 0.0
    return m


def _cf_h3_edit_length_inputs() -> list:
    return [
        io.Combo.Input("length_from", options=["video", "latent"], default="video", optional=True,
            tooltip="video: output length follows the source clip (after 24 fps resample). A 17k+5 clip is used "
                    "as-is (no padding); otherwise it is snapped with length_snap and the latent is rebuilt at that "
                    "length (warning if it differs from the incoming latent). latent: old behaviour - force the "
                    "clip to the incoming latent length (trim, or pad with length_pad)."),
        io.Combo.Input("length_snap", options=list(_H3_SNAP_MODES), default="down", optional=True,
            tooltip="Off-grid source: down trims to the grid value below (no padding), nearest picks the closest "
                    "(ties trim), up pads to the next."),
        io.Combo.Input("length_pad", options=list(_H3_PAD_MODES), default="reflect", optional=True,
            tooltip="When padding is unavoidable: reflect (ping-pong tail) or hold (repeat last frame). Mask follows "
                    "the same indices; kept audio is reflect-padded, never silence."),
    ]


def _cf_h3_edit_speed_inputs() -> list:
    return [
        io.Boolean.Input("encode_cache", default=True, optional=True,
            tooltip="Reuse the source VAE latent when the same frames are encoded at the same size again (rerun after "
                    "changing mask/grow/feather/strength, or the identical pixels already encoded by CF Reference Generation). "
                    "Output identical; off = always re-encode."),
        io.Combo.Input("source_fit", options=["center_crop", "stretch"], default="center_crop", optional=True,
            tooltip="How the source is fitted to the latent size. center_crop: stock Add Guide crop (default, unchanged). "
                    "stretch: plain resize like CF Reference Generation's ref_video (no crop; tiny aspect squash when the source "
                    "and render ratios differ, e.g. 1920x1080 -> 1344x768). With stretch + ref_video_size native/"
                    "match-output at the same size the source is VAE-encoded once and shared via encode_cache."),
        io.Combo.Input("preview_mode", options=["off", "small", "full"], default="off", optional=True,
            tooltip="off (default): no overlay, 8px placeholder. small: 512 px longest side. full: render size. "
                    "Mask math is identical. Watch the mask with CF Masking Playback instead of full."),
    ]


def _cf_h3_mask_preview(frames, lm, spans, height, width, crop, mode, resized_px=None) -> torch.Tensor:
    """Regenerate-region overlay. off is an 8px placeholder. full matches the old full-size preview."""
    mode = str(mode or "off")
    if mode not in ("small", "full"):
        return torch.zeros(1, 8, 8, 3)
    lat_h, lat_w = int(lm.shape[-2]), int(lm.shape[-1])
    patch = torch.nn.functional.max_pool2d(lm[:, None], 2, stride=2, ceil_mode=True)
    patch = patch.repeat_interleave(2, -2).repeat_interleave(2, -1)[:, :, :lat_h, :lat_w]
    per = torch.cat([patch[k:k + 1].expand(b - a, -1, -1, -1) for k, (a, b) in enumerate(spans)])
    red = torch.tensor([1.0, 0.0, 0.0]).view(1, 1, 1, 3)
    n = int(per.shape[0])
    if mode == "full":
        px = resized_px if resized_px is not None else _cf_h3_resize(frames, width, height, crop, "lanczos")
        preview = torch.empty((int(px.shape[0]), height, width, 3), dtype=torch.float32)
        for a in range(0, int(px.shape[0]), 16):
            up = torch.nn.functional.interpolate(per[a:a + 16], size=(height, width), mode="nearest")[:, 0, ..., None]
            preview[a:a + 16] = (px[a:a + 16, ..., :3].float().cpu() * (1 - 0.5 * up) + red * 0.5 * up).clamp(0, 1)
        return preview
    long = max(int(height), int(width))
    scale = 512 / long if long > 512 else 1.0
    ph, pw = max(2, int(round(height * scale))), max(2, int(round(width * scale)))
    src = frames
    if crop == "center":
        x, y = _cf_center_crop_xy(int(src.shape[2]), int(src.shape[1]), width, height)
        if x or y:
            src = src[:, y:int(src.shape[1]) - y, x:int(src.shape[2]) - x]
    preview = torch.empty((n, ph, pw, 3), dtype=torch.float32)
    for a in range(0, n, 16):
        b = min(n, a + 16)
        fr = torch.nn.functional.interpolate(
            src[a:b, ..., :3].float().movedim(-1, 1), size=(ph, pw), mode="area").movedim(1, -1)
        up = torch.nn.functional.interpolate(per[a:b], size=(ph, pw), mode="nearest")[:, 0, ..., None]
        preview[a:b] = (fr * (1 - 0.5 * up) + red * 0.5 * up).clamp(0, 1)
    return preview


_CF_MASK_SOURCES = ("SAM 2.1", "SAM 3/3.1")


def _cf_mask_source_input():
    return io.Combo.Input("mask_source", options=list(_CF_MASK_SOURCES), default="SAM 2.1", optional=True,
        tooltip="Where the mask comes from; it is normalised before use. SAM 2.1 (CoordinationMatrix CM Segment): "
                "frames are the CM Load Video output (24 fps, already 17k+5 snapped) - aligned by time to this "
                "node's 24 fps frames, an object-major object_masks batch is folded into a union. SAM 3/3.1 "
                "(CF SAM3.1 Video Mask): one mask per 24 fps (or per source) frame, old behaviour. Both: "
                "[N,H,W]/[N,1,H,W]/[N,H,W,C] -> [N,H,W], bool/0-255 -> 0..1 float, CPU, 1 = regenerate; "
                "size is resampled to the render size with the video's crop.")


def _cf_normalise_mask(mask, mask_source, n_src: int, n_vid: int, idx, label: str):
    """Any MASK-like tensor -> float [n_vid, H, W] in 0..1 on CPU aligned to the 24 fps frames."""
    m = mask
    if isinstance(m, (list, tuple)):
        m = torch.stack([torch.as_tensor(x).reshape(-1, x.shape[-2], x.shape[-1]).float() for x in m]).amax(0)
    m = torch.as_tensor(m).detach().cpu()
    if m.ndim == 4 and m.shape[-1] in (1, 3, 4) and m.shape[1] not in (1,):
        m = m[..., 0] if m.shape[-1] == 1 else m[..., :3].float().amax(-1)  # [N,H,W,C]
    elif m.ndim == 4:
        m = m.float().amax(1)  # [N,1,H,W] / [N,C,H,W]
    elif m.ndim == 2:
        m = m[None]
    m = m.reshape(-1, m.shape[-2], m.shape[-1])
    m = m.float()
    if m.numel() and float(m.max()) > 1.0:
        m = m / 255.0
    m = m.clamp(0, 1)
    n = int(m.shape[0])
    src = str(mask_source or "SAM 2.1")
    if n == 1:
        return m.expand(n_vid, -1, -1)
    if n == n_vid:
        return m
    if n == n_src:
        return m[torch.tensor(idx, dtype=torch.long)]
    if src == "SAM 2.1":
        # CM Segment object_masks is object-major [O*N]: fold to a union
        for base in (n_vid, n_src):
            if base > 1 and n % base == 0:
                cf_log(f"[{label}] mask_source SAM 2.1: {n} masks = {n // base} objects x {base}f, using the union")
                u = m.reshape(n // base, base, *m.shape[1:]).amax(0)
                return u if base == n_vid else u[torch.tensor(idx, dtype=torch.long)]
        # different length (e.g. CM Load Video trimmed/snapped/padded at another fps): stretch by time
        cf_log(f"[{label}] WARNING mask has {n}f, video {n_src}f (src) / {n_vid}f (24 fps); time-stretching the "
              f"mask. For exact alignment wire CM Load Video's video output into this node's video.")
        j = torch.clamp(torch.round(torch.arange(n_vid, dtype=torch.float64) * n / max(1, n_vid)).long(), 0, n - 1)
        return m[j]
    cf_log(f"[{label}] WARNING mask has {n}f, video {n_src}f (src) / {n_vid}f (24 fps); trimming/padding")
    return m


