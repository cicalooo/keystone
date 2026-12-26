"""MiniMax H3 live inference preview.

A MODEL patch that renders an animated multi-frame preview on its own node body
while H3 samples.

H3 is the reason this is not just KJNodes' generic Model Preview Override:

  * H3 latents are ``comfy.nested_tensor.NestedTensor(video, audio)``. NestedTensor
    has no ``detach``/``movedim``, reports ``ndim`` as the max over its streams, and
    forwards ``__getitem__`` to *both* streams -- so every generic latent->RGB path
    either throws or indexes the audio tensor as if it were video.
  * Inside an OUTER_SAMPLE wrapper the callback receives the *flat packed* [B, 1, N]
    tensor, not the nested view; the nesting callback is installed outside us in
    comfy/samplers.py. ``comfy.utils.unpack_latents(x0, latent_shapes)`` is the split.
"""

import base64
from collections import OrderedDict
import io as pyio
import logging
import queue
import threading
import time
import uuid
from fractions import Fraction

import numpy as np
import torch
from PIL import Image

import comfy.latent_formats
import comfy.model_management
import comfy.patcher_extension
import comfy.utils
import latent_preview
from comfy_api.latest import io

from .tiny_vae import AUTO as TAE_AUTO
from .tiny_vae import list_tae_decoders, load_tae_decoder

try:
    from server import PromptServer
except ImportError:
    PromptServer = None

try:
    from aiohttp import web
except ImportError:  # pragma: no cover - ComfyUI supplies aiohttp at runtime
    web = None

try:
    from comfy_execution.utils import get_executing_context
except ImportError:  # pragma: no cover - compatibility with older ComfyUI builds
    get_executing_context = None

EVENT = "keystone_live_preview"

# Suppressing the stock preview requires a temporary class-level patch because the
# sampler creates the previewer before this OUTER_SAMPLE wrapper runs.  Keep that
# patch serialized: two simultaneous prompts must not restore each other's methods.
_PREVIEW_SUPPRESS_LOCK = threading.RLock()

_RESAMPLE = {
    "nearest-exact": Image.NEAREST,
    "lanczos": Image.LANCZOS,
    "bilinear": Image.BILINEAR,
}

# Bound the amount of image data held/encoded by one event. Schema limits protect
# normal workflows, but old workflows can still carry arbitrary values. The budget
# must fit a full 24 fps clip (124 frames at 512x292 for 5 s) so TAEHV previews stay
# on the true pixel timeline instead of being silently thinned to a slideshow.
_MAX_PREVIEW_PIXELS = 128 * 512 * 512

# 0 = automatic. The caps are deliberately source-aware: latent2rgb is nearly free,
# the 2D TAE costs one decode per frame, and the temporal TAEHV decoder produces the
# whole 24 fps pixel timeline in one pass. Explicit 1-256 always wins.
_AUTO_FRAME_CAPS = {
    "latent": 32,
    "tae": 16,
    "tae_full": 128,
    "vae": 8,
}

# A base64 preview is capped at 32 MiB in the browser.  The corresponding
# decoded MP4 is at most 24 MiB (32 * 3 / 4, rounded down), which is also the
# maximum amount accepted by the same-origin fallback endpoint below.
_MAX_PREVIEW_MEDIA_BYTES = 24 * 1024 * 1024
_PREVIEW_MEDIA_TTL_SECONDS = 5 * 60
_PREVIEW_MEDIA_CACHE_BYTES = 128 * 1024 * 1024

# H3's EmptyMiniMaxH3LatentAV / task nodes are authored on a 24 fps pixel timeline.
# Latent tokens are not 1:1 with pixels: FRAME_PER_TOKEN cycles (1, 4, 4, 4, 4).
_H3_CONTENT_FPS = 24
_H3_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)


def _bounded_int(value, default, minimum, maximum):
    """Convert an untrusted/legacy workflow value into a bounded integer."""
    try:
        value = int(value)
    except (TypeError, ValueError, OverflowError):
        value = default
    return min(maximum, max(minimum, value))


def _bounded_float(value, default, minimum, maximum):
    """Convert an untrusted/legacy workflow value into a bounded float."""
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        value = default
    return min(maximum, max(minimum, value))


def _is_oom(exc):
    """Whether an exception looks like a CUDA/VRAM out-of-memory."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    try:
        message = str(exc).lower()
    except Exception:
        return False
    return "out of memory" in message or "cuda out of memory" in message


_BLEH_CONFLICT_WARNED = False


def _check_bleh_conflict():
    """Warn once if ComfyUI-bleh would also try to preview H3.

    Bleh expects madebyollin taeh3.pth (decoder.* + TGrow) and crashes with
    KeyError 'decoder.7.conv.weight' on the Kijai bare taeh3.safetensors this
    node uses. H3 must be in bleh's blacklist_formats so this node owns it.
    Returns True when a conflict is likely. Never raises.
    """
    global _BLEH_CONFLICT_WARNED
    if _BLEH_CONFLICT_WARNED:
        return True
    try:
        from pathlib import Path as _Path

        bleh_dir = _Path(__file__).resolve().parents[1] / "ComfyUI-bleh"
        if not bleh_dir.is_dir():
            return False
        cfg = bleh_dir / "blehconfig.yaml"
        if not cfg.is_file():
            cfg = bleh_dir / "blehconfig.json"
        if not cfg.is_file():
            logging.warning(
                "[KeystoneLivePreview] ComfyUI-bleh is installed but has no blehconfig; "
                "add minimaxh3video/minimaxh3av to previews.blacklist_formats or bleh "
                "will crash on taeh3.safetensors (decoder.7.conv.weight)."
            )
            _BLEH_CONFLICT_WARNED = True
            return True
        try:
            import json as _json

            text = cfg.read_text(encoding="utf-8")
            if cfg.suffix == ".json":
                loaded = _json.loads(text)
            else:
                try:
                    import yaml as _yaml  # type: ignore

                    loaded = _yaml.safe_load(text)
                except ImportError:
                    loaded = None
                    for name in ("minimaxh3video", "minimaxh3av"):
                        if name in text.lower():
                            loaded = {"previews": {"blacklist_formats": [name]}}
                            break
            previews = (loaded or {}).get("previews", {}) if isinstance(loaded, dict) else {}
            blacklisted = {str(v).lower() for v in previews.get("blacklist_formats", []) or []}
        except Exception:
            return False
        if "minimaxh3video" in blacklisted or "minimaxh3av" in blacklisted:
            return False
        logging.warning(
            "[KeystoneLivePreview] ComfyUI-bleh is installed and H3 is not blacklisted; "
            "add minimaxh3video/minimaxh3av to previews.blacklist_formats in "
            "ComfyUI-bleh/blehconfig.yaml or bleh will crash on taeh3.safetensors "
            "(decoder.7.conv.weight)."
        )
        _BLEH_CONFLICT_WARNED = True
        return True
    except Exception:
        return False


def _pixel_frames_for_latent_t(latent_t):
    """Pixel-frame span covered by ``latent_t`` H3 video latent tokens."""
    try:
        latent_t = int(latent_t)
    except (TypeError, ValueError, OverflowError):
        return 0
    if latent_t <= 0:
        return 0
    return sum(_H3_FRAME_PER_TOKEN[i % 5] for i in range(latent_t))


def _latent_slot_offsets(latent_t):
    """Exclusive-start pixel offsets for each latent token on the H3 grid."""
    try:
        latent_t = int(latent_t)
    except (TypeError, ValueError, OverflowError):
        return []
    if latent_t <= 0:
        return []
    offsets = []
    cursor = 0
    for i in range(latent_t):
        offsets.append(cursor)
        cursor += _H3_FRAME_PER_TOKEN[i % 5]
    return offsets


def _as_fraction_rate(rate):
    """Normalize an encode rate for PyAV / WebP without integer rounding drift."""
    if isinstance(rate, Fraction):
        value = rate
    else:
        try:
            value = Fraction(rate).limit_denominator(10_000)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            value = Fraction(_H3_CONTENT_FPS, 1)
    if value <= 0:
        value = Fraction(1, 10)
    # Keep encoder rates in a practical preview band. Sub-1 values are valid:
    # a sparse subsample of a long clip must play slower than 1 fps to stay realtime.
    lo = Fraction(1, 10)
    hi = Fraction(60, 1)
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _frame_duration_ms(fps):
    """Uniform per-frame duration for animated WebP (legacy / fallback path)."""
    rate = float(_as_fraction_rate(fps))
    return max(1, int(round(1000.0 / rate)))


def _encode_fps(content_fps, preview_frame_count, pixel_frame_count):
    """Average encoder fps that spans the pixel clip duration.

    Prefer timeline-aware encoding via ``_preview_timeline`` / PTS. This average
    rate remains as a fallback and for payload reporting when only frame counts
    are known.
    """
    content_fps = _bounded_int(content_fps, _H3_CONTENT_FPS, 1, 60)
    try:
        preview_frame_count = int(preview_frame_count)
    except (TypeError, ValueError, OverflowError):
        preview_frame_count = 1
    try:
        pixel_frame_count = int(pixel_frame_count)
    except (TypeError, ValueError, OverflowError):
        pixel_frame_count = 0
    if preview_frame_count <= 1:
        return Fraction(content_fps, 1)
    if pixel_frame_count <= 0:
        # Fallback when the latent length is unknown: treat the widget as a
        # direct encode rate (legacy behaviour).
        return Fraction(content_fps, 1)
    return _as_fraction_rate(
        Fraction(preview_frame_count * content_fps, pixel_frame_count)
    )


def _pixel_timeline(pixel_indices, pixel_frame_count, content_fps):
    """Timestamp sampled pixel frames on the H3 content clock.

    Returns ``(pixel_offsets, duration_ms_list, encode_fps, pixel_frame_count)``.

    ``pixel_indices`` are already pixel-timeline frame numbers (TAEHV output),
    unlike latent indices.  Durations use cumulative millisecond rounding so the
    clip total stays exactly ``pixel_frame_count / content_fps`` instead of
    drifting by ~1 ms per frame (which is visible as a slow-motion preview on
    long WebP clips).
    """
    content_fps = _bounded_int(content_fps, _H3_CONTENT_FPS, 1, 60)
    try:
        indices = [int(i) for i in pixel_indices]
    except (TypeError, ValueError, OverflowError):
        indices = []
    if not indices:
        indices = [0]
    try:
        total = int(pixel_frame_count)
    except (TypeError, ValueError, OverflowError):
        total = 0
    if total <= 0:
        total = max(1, max(indices) + 1)
    # Sampling helpers return increasing indices; clamp defensively for callers that
    # hand us legacy/cached values.
    indices = [min(max(0, i), total - 1) for i in indices]
    if any(b <= a for a, b in zip(indices, indices[1:])):
        indices = sorted(indices)
    ends = indices[1:] + [total]
    start_ms = [int(round(o * 1000.0 / content_fps)) for o in indices]
    end_ms = [int(round(e * 1000.0 / content_fps)) for e in ends]
    durations_ms = [max(1, end - start) for start, end in zip(start_ms, end_ms)]
    encode_fps = _encode_fps(content_fps, len(indices), total)
    return indices, durations_ms, encode_fps, total


def _preview_timeline(latent_indices, latent_t, content_fps):
    """Map sampled latent indices onto the H3 pixel timeline.

    H3 tokens cover uneven pixel spans ``(1,4,4,4,4)``. A flat average encode
    rate therefore cannot keep subsampled previews on the content clock;
    timestamps / per-frame durations must follow the actual pixel offsets.
    """
    content_fps = _bounded_int(content_fps, _H3_CONTENT_FPS, 1, 60)
    offsets_all = _latent_slot_offsets(latent_t)
    pixel_frame_count = _pixel_frames_for_latent_t(latent_t)
    try:
        indices = [int(i) for i in latent_indices]
    except (TypeError, ValueError, OverflowError):
        indices = []
    if not indices or not offsets_all or pixel_frame_count <= 0:
        n = max(1, len(indices) if indices else 1)
        encode_fps = _encode_fps(content_fps, n, pixel_frame_count)
        uniform = _frame_duration_ms(encode_fps)
        return list(range(n)), [uniform] * n, encode_fps, pixel_frame_count

    clamped = [min(max(0, i), len(offsets_all) - 1) for i in indices]
    pixel_offsets = [offsets_all[i] for i in clamped]
    return _pixel_timeline(pixel_offsets, pixel_frame_count, content_fps)


# --------------------------------------------------------------------------------------
# transport
# --------------------------------------------------------------------------------------


class _PreviewMediaStore:
    """Bounded in-memory store for same-origin media fallback responses.

    The normal preview transport is a targeted websocket event carrying base64
    data.  A few browser environments reject ``blob:`` URLs for media elements,
    so the frontend can copy only the affected MP4 to this short-lived store and
    load it through ComfyUI's own origin instead.  Entries are immutable after
    insertion and all bookkeeping is protected because uploads and sampler
    workers can arrive on different threads.
    """

    def __init__(self, *, ttl_seconds=_PREVIEW_MEDIA_TTL_SECONDS,
                 max_bytes=_PREVIEW_MEDIA_CACHE_BYTES):
        self.ttl_seconds = max(1.0, float(ttl_seconds))
        self.max_bytes = max(1, int(max_bytes))
        self._entries = OrderedDict()
        self._bytes = 0
        self._lock = threading.RLock()

    @staticmethod
    def _now():
        return time.monotonic()

    def _purge_locked(self, now=None):
        now = self._now() if now is None else now
        expired = [
            token for token, entry in self._entries.items()
            if entry[1] <= now
        ]
        for token in expired:
            data, _ = self._entries.pop(token)
            self._bytes -= len(data)

    def put(self, data):
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("preview media must be bytes")
        data = bytes(data)
        if not data or len(data) > _MAX_PREVIEW_MEDIA_BYTES:
            raise ValueError("preview media is missing or too large")
        if len(data) > self.max_bytes:
            raise ValueError("preview media exceeds cache capacity")
        now = self._now()
        with self._lock:
            self._purge_locked(now)
            while self._entries and self._bytes + len(data) > self.max_bytes:
                _, (old_data, _) = self._entries.popitem(last=False)
                self._bytes -= len(old_data)
            token = uuid.uuid4().hex
            self._entries[token] = (data, now + self.ttl_seconds)
            self._bytes += len(data)
            return token

    @staticmethod
    def _valid_token(token):
        if not isinstance(token, str) or len(token) != 32:
            return False
        return all(char in "0123456789abcdef" for char in token.lower())

    def get(self, token):
        if not self._valid_token(token):
            return None
        now = self._now()
        with self._lock:
            self._purge_locked(now)
            entry = self._entries.get(token.lower())
            if entry is None:
                return None
            data, _ = entry
            self._entries.move_to_end(token.lower())
            self._entries[token.lower()] = (data, now + self.ttl_seconds)
            return data

    def delete(self, token):
        if not self._valid_token(token):
            return False
        with self._lock:
            entry = self._entries.pop(token.lower(), None)
            if entry is None:
                return False
            self._bytes -= len(entry[0])
            return True

    def snapshot(self):
        """Return a small state snapshot for tests and diagnostics."""
        with self._lock:
            self._purge_locked()
            return len(self._entries), self._bytes


def _preview_media_range(data, range_header):
    """Return ``(start, end)`` for one RFC 9110 byte range, or ``None``."""
    if not range_header:
        return 0, len(data) - 1
    if not range_header.lower().startswith("bytes="):
        return None
    spec = range_header[6:].split(",", 1)[0].strip()
    if "-" not in spec:
        return None
    start_text, end_text = spec.split("-", 1)
    try:
        if not start_text:
            suffix = int(end_text)
            if suffix <= 0:
                return None
            start = max(0, len(data) - suffix)
            end = len(data) - 1
        else:
            start = int(start_text)
            end = int(end_text) if end_text else len(data) - 1
            if start < 0 or start >= len(data) or end < start:
                return None
            end = min(end, len(data) - 1)
    except (TypeError, ValueError, OverflowError):
        return None
    return start, end


_MEDIA_ROUTES_LOCK = threading.RLock()


def _register_preview_media_routes():
    """Register the temporary same-origin media fallback routes once per server.

    Returns True once the routes exist. Safe (and cheap) to call on every run:
    at import time ``PromptServer.instance`` may not exist yet, in which case
    this is a no-op returning False and the sampler wrapper retries it per run.
    """
    if PromptServer is None or web is None:
        return False
    with _MEDIA_ROUTES_LOCK:
        server = getattr(PromptServer, "instance", None)
        routes = getattr(server, "routes", None) if server is not None else None
        if routes is None:
            return False
        if getattr(server, "_mmh3_preview_media_routes", False):
            return True

        store = _PreviewMediaStore()
        setattr(server, "_mmh3_preview_media_store", store)

        @routes.post("/minimax_h3_preview/media")
        async def _upload_preview_media(request):
            content_type = request.headers.get("Content-Type", "")
            content_type = content_type.split(";", 1)[0].strip().lower()
            if content_type != "video/mp4":
                return web.json_response({"error": "video/mp4 is required"}, status=415)
            try:
                content_length = request.content_length
            except (AttributeError, TypeError, ValueError):
                content_length = None
            if content_length is not None and content_length > _MAX_PREVIEW_MEDIA_BYTES:
                return web.json_response({"error": "preview media is too large"}, status=413)
            try:
                data = await request.content.read(_MAX_PREVIEW_MEDIA_BYTES + 1)
                token = store.put(data)
            except ValueError as exc:
                return web.json_response({"error": str(exc)}, status=413)
            except Exception:
                logging.exception("[KeystoneLivePreview] same-origin media upload failed")
                return web.json_response({"error": "preview media upload failed"}, status=400)
            return web.json_response({"token": token})

        async def _serve_preview_media(request):
            token = request.match_info.get("token", "")
            data = store.get(token)
            if data is None:
                return web.json_response({"error": "preview media not found"}, status=404)
            byte_range = _preview_media_range(data, request.headers.get("Range"))
            if byte_range is None:
                return web.Response(
                    status=416,
                    headers={"Content-Range": f"bytes */{len(data)}"},
                )
            start, end = byte_range
            body = data[start:end + 1]
            headers = {
                "Accept-Ranges": "bytes",
                "Cache-Control": "no-store",
                "Content-Type": "video/mp4",
                "Content-Length": str(len(body)),
            }
            if request.headers.get("Range"):
                headers["Content-Range"] = f"bytes {start}-{end}/{len(data)}"
            return web.Response(
                status=206 if request.headers.get("Range") else 200,
                body=body,
                headers=headers,
            )

        @routes.get("/minimax_h3_preview/media/{token}")
        async def _get_preview_media(request):
            return await _serve_preview_media(request)

        @routes.delete("/minimax_h3_preview/media/{token}")
        async def _delete_preview_media(request):
            store.delete(request.match_info.get("token", ""))
            return web.Response(status=204)

        setattr(server, "_mmh3_preview_media_routes", True)
        return True


_register_preview_media_routes()

_NVENC_PROBE_LOCK = threading.Lock()
_NVENC_PROBED = False
_NVENC_CACHED = False


def _nvenc_available():
    """Whether PyAV exposes an NVENC H.264 encoder. Probed lazily and once.

    Importing ``av`` at module import slows ComfyUI startup for every user --
    including those who only ever send stills or WebP -- so the probe (and the
    import itself) is deferred until the first multi-frame encode.
    """
    global _NVENC_PROBED, _NVENC_CACHED
    with _NVENC_PROBE_LOCK:
        if not _NVENC_PROBED:
            try:
                import av  # noqa: F401
                av.Codec("h264_nvenc", "w")
                _NVENC_CACHED = True
            except Exception:
                _NVENC_CACHED = False
            _NVENC_PROBED = True
        return _NVENC_CACHED


def __getattr__(name):
    # Backwards compatibility for anything reading the old import-time flag.
    if name == "_NVENC_AVAILABLE":
        return _nvenc_available()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# NVENC H.264 rejects sub-145x49 inputs at avcodec_open2. Latent-resolution frames are
# routinely smaller than that, so the WebP fallback is the common path at max_resolution=0.
_NVENC_MIN_W = 145
_NVENC_MIN_H = 49

_nvenc_warned = False

# A VAE object can be shared by nodes/prompts. CPU preview temporarily moves its
# first_stage_model, so access to a shared VAE must be serialized.
_VAE_LOCKS = {}
_VAE_LOCKS_GUARD = threading.Lock()


def _get_vae_lock(vae):
    key = id(vae)
    with _VAE_LOCKS_GUARD:
        return _VAE_LOCKS.setdefault(key, threading.RLock())


class _Worker:
    """Single background thread with a bounded queue.

    The sampler must never block on preview work, so normal submissions drop when
    full and cheap-preview submissions can replace the stale pending job. Shutdown
    is event based rather than sentinel based: a full queue can no longer
    prevent the worker from reaching its close hook, which is important for restoring
    a CPU-pinned VAE.
    """

    def __init__(self, name, maxsize, on_close=None, on_error=None):
        self.q = queue.Queue(maxsize=max(1, int(maxsize)))
        self.closed = False
        self._stopping = threading.Event()
        self._drain_on_stop = True
        self._state_lock = threading.Lock()
        self.on_close = on_close
        self.on_error = on_error
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()

    def submit(self, fn, block_timeout=None):
        """Queue `fn`. Returns False if it was dropped.

        Dropping is the point: a full queue means we are behind, and the sampler must
        not wait for us. `block_timeout` is for jobs worth waiting on -- the final step,
        whose frame is what the panel is left showing.
        """
        # Keep the closed check and queue insertion atomic with respect to shutdown.
        # Otherwise shutdown can observe an empty queue, clear it, and then a racing
        # submit can enqueue work after the worker has decided to exit.
        with self._state_lock:
            if self.closed:
                return False
            try:
                if block_timeout is None:
                    self.q.put_nowait(fn)
                else:
                    self.q.put(fn, timeout=max(0.0, float(block_timeout)))
                return True
            except queue.Full:
                return False

    def submit_latest(self, fn):
        """Queue ``fn`` while replacing obsolete pending jobs when full.

        Cheap previews are snapshots of a moving sampler state. If encoding falls
        behind, retaining the oldest queued snapshot makes the panel visibly lag
        behind the generation. This latest-wins variant keeps the active encode,
        drops every stale pending job, and enqueues the newest snapshot without
        ever blocking the sampler thread.
        """
        with self._state_lock:
            if self.closed:
                return False
            try:
                self.q.put_nowait(fn)
                return True
            except queue.Full:
                try:
                    while True:
                        self.q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.q.put_nowait(fn)
                    return True
                except queue.Full:
                    return False

    def _close(self):
        if self.on_close is not None:
            try:
                self.on_close()
            except Exception:
                logging.exception("[KeystoneLivePreview] worker close hook failed")

    def _run(self):
        while True:
            try:
                item = self.q.get(timeout=0.1)
            except queue.Empty:
                if self._stopping.is_set():
                    self._close()
                    return
                continue

            if self._stopping.is_set() and not self._drain_on_stop:
                self._close()
                return
            try:
                item()
            except Exception as exc:
                if self.on_error is not None:
                    try:
                        self.on_error(exc)
                    except Exception:
                        logging.exception("[KeystoneLivePreview] worker error callback failed")
                else:
                    logging.exception("[KeystoneLivePreview] worker error")

            # submit() is closed before shutdown clears the queue, so an empty queue
            # here is a stable indication that all drainable work has finished.
            if self._stopping.is_set() and (not self._drain_on_stop or self.q.empty()):
                self._close()
                return

    def shutdown(self, drain_timeout=5.0, drain=True):
        with self._state_lock:
            self.closed = True
            self._drain_on_stop = bool(drain)
            self._stopping.set()

        if not drain:
            # Do not start expensive queued VAE decodes after the sampler has ended.
            # An already-running decode cannot be interrupted safely, but it will
            # still execute _close() and restore the VAE when it completes.
            while True:
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    break

        # Join is best-effort: a CPU VAE decode can run for minutes and cannot be
        # interrupted. The thread is a daemon and will finish cleanup eventually.
        self.thread.join(timeout=max(0.0, float(drain_timeout)))


def _fit(pil, max_res, resample):
    """Scale so the longest side equals max_res, preserving aspect. 0 = leave native.

    Unlike ImageOps.contain this scales *up* too -- latent-resolution frames are ~84x48
    and would otherwise arrive unreadably small.
    """
    try:
        max_res = int(max_res)
    except (TypeError, ValueError, OverflowError):
        max_res = 0
    if max_res <= 0 or pil.width <= 0 or pil.height <= 0:
        return pil
    w, h = pil.width, pil.height
    if max(w, h) == max_res:
        return pil
    scale = max_res / max(w, h)
    return pil.resize((max(1, round(w * scale)), max(1, round(h * scale))), resample)


def _mp4_timeline_pts(pixel_offsets, pixel_frame_count):
    """Return ``(pts_list, duplicate_last)`` for a pixel-timeline MP4.

    The last sample must be held through the final pixel frame so the container
    duration equals ``pixel_frame_count / content_fps``.  A duplicate frame is only
    needed when the last sample starts before the final frame; otherwise the codec's
    one-frame duration already covers the remainder and adding a duplicate would
    stretch the clip by a whole frame.
    """
    try:
        pts = [int(p) for p in pixel_offsets]
    except (TypeError, ValueError, OverflowError):
        pts = []
    if not pts:
        return [0], False
    try:
        total = int(pixel_frame_count)
    except (TypeError, ValueError, OverflowError):
        total = 0
    if total <= 0:
        total = max(1, max(pts) + 1)
    pts = [min(max(0, p), total - 1) for p in pts]
    end_pts = total - 1
    if pts[-1] < end_pts:
        return pts + [end_pts], True
    return pts, False


def _encode_mp4_nvenc(frames, fps, pixel_offsets=None, pixel_frame_count=None, content_fps=None):
    """Fragmented MP4 so the browser can decode mid-download.

    When ``pixel_offsets`` are provided, frames are stamped onto the H3 pixel
    timeline at ``content_fps`` (24 = realtime) instead of a flat average rate.
    Returns (None, 0, 0) on any failure -- including too-small-for-NVENC -- so the
    caller falls through to WebP.
    """
    global _nvenc_warned
    if not frames:
        return None, 0, 0
    try:
        import av
    except Exception:
        return None, 0, 0

    pil_frames = [f if f.mode == "RGB" else f.convert("RGB") for f in frames]
    # yuv420p requires even dimensions.
    w0, h0 = pil_frames[0].width, pil_frames[0].height
    out_w, out_h = w0 & ~1, h0 & ~1
    if (out_w, out_h) != (w0, h0):
        pil_frames = [pf.resize((out_w, out_h), Image.NEAREST) for pf in pil_frames]
    if out_w < _NVENC_MIN_W or out_h < _NVENC_MIN_H:
        return None, 0, 0

    use_timeline = (
        pixel_offsets is not None
        and len(pixel_offsets) == len(pil_frames)
        and pixel_frame_count is not None
        and int(pixel_frame_count) > 0
    )
    if use_timeline:
        content_fps = _bounded_int(content_fps, _H3_CONTENT_FPS, 1, 60)
        stream_rate = Fraction(content_fps, 1)
        pts_list, duplicate_last = _mp4_timeline_pts(pixel_offsets, pixel_frame_count)
        encode_frames = (
            list(pil_frames) + [pil_frames[-1]] if duplicate_last else pil_frames
        )
    else:
        stream_rate = _as_fraction_rate(fps)
        pts_list = None
        encode_frames = pil_frames

    # Driver/GPU varies in what option combos are accepted; a bare preset always works.
    last_err = None
    for opts in ({"preset": "p1", "rc": "vbr", "cq": "23"}, {"preset": "p1"}):
        buf = pyio.BytesIO()
        try:
            container = av.open(
                buf, mode="w", format="mp4",
                options={"movflags": "frag_keyframe+empty_moov+default_base_moof"},
            )
            stream = container.add_stream("h264_nvenc", rate=stream_rate)
            stream.width = out_w
            stream.height = out_h
            stream.pix_fmt = "yuv420p"
            stream.options = opts
            for i, pf in enumerate(encode_frames):
                frame = av.VideoFrame.from_image(pf)
                if pts_list is not None:
                    frame.pts = pts_list[i]
                for pkt in stream.encode(frame):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)
            container.close()
            return base64.b64encode(buf.getvalue()).decode("ascii"), out_w, out_h
        except Exception as e:
            last_err = e
    if not _nvenc_warned:
        _nvenc_warned = True
        logging.warning(f"[KeystoneLivePreview] NVENC MP4 encode failed, using WebP: {last_err}")
    return None, 0, 0


def _encode_animated_webp(frames, fps, quality, durations_ms=None):
    if not frames:
        return None, 0, 0
    pil_frames = [f if f.mode == "RGB" else f.convert("RGB") for f in frames]
    if (
        durations_ms is not None
        and len(durations_ms) == len(pil_frames)
        and all(isinstance(d, (int, float)) for d in durations_ms)
    ):
        duration = [max(1, int(round(d))) for d in durations_ms]
    else:
        duration = _frame_duration_ms(fps)
    buf = pyio.BytesIO()
    try:
        pil_frames[0].save(
            buf, format="WEBP", save_all=True, append_images=pil_frames[1:],
            duration=duration, loop=0,
            quality=max(1, min(100, int(quality))), method=4,
        )
    except Exception as e:
        logging.warning(f"[KeystoneLivePreview] animated WebP encode failed: {e}")
        return None, 0, 0
    return base64.b64encode(buf.getvalue()).decode("ascii"), pil_frames[0].width, pil_frames[0].height


def _encode_jpeg(pil, quality):
    if pil.mode != "RGB":
        pil = pil.convert("RGB")
    buf = pyio.BytesIO()
    pil.save(buf, format="JPEG", quality=max(1, min(100, int(quality))))
    return base64.b64encode(buf.getvalue()).decode("ascii"), pil.width, pil.height


def _encode_frames(frames, fps, quality, pixel_offsets=None, durations_ms=None,
                    pixel_frame_count=None, content_fps=None):
    """-> (b64, w, h, mime). Single frame is a JPEG; multiple prefer NVENC MP4."""
    if not frames:
        return None, 0, 0, None
    if len(frames) == 1:
        b64, w, h = _encode_jpeg(frames[0], quality)
        return b64, w, h, "image/jpeg"
    if _nvenc_available():
        b64, w, h = _encode_mp4_nvenc(
            frames, fps,
            pixel_offsets=pixel_offsets,
            pixel_frame_count=pixel_frame_count,
            content_fps=content_fps,
        )
        if b64:
            return b64, w, h, "video/mp4"
    b64, w, h = _encode_animated_webp(frames, fps, quality, durations_ms=durations_ms)
    return b64, w, h, "image/webp"


class _StepTiming:
    """Track sampler callback timing independently from preview throttling."""

    def __init__(self, window_size=8):
        self.last_time = None
        self.window = []
        self.window_size = max(1, int(window_size))

    def tick(self, now=None):
        now = time.perf_counter() if now is None else float(now)
        step_ms = None
        if self.last_time is not None:
            step_ms = max(0.0, (now - self.last_time) * 1000.0)
            self.window.append(step_ms)
            if len(self.window) > self.window_size:
                self.window.pop(0)
        self.last_time = now
        avg_ms = (sum(self.window) / len(self.window)) if self.window else None
        return step_ms, avg_ms


# --------------------------------------------------------------------------------------
# latent -> RGB
# --------------------------------------------------------------------------------------

def _pick_indices(total, count):
    if count <= 0 or count >= total:
        return list(range(total))
    return np.linspace(0, total - 1, count).round().astype(int).tolist()


_RGB_MATRICES_LOCK = threading.Lock()
_RGB_MATRICES_CACHE = {}


def _rgb_matrices(latent_format, device, dtype):
    """Cached latent2rgb projection matrices for ``latent_format``.

    Rebuilding ``torch.tensor(factors)`` from nested Python lists on every
    sampler step is pure overhead: the factors are class-level constants. The
    cache is keyed by the constants objects themselves so sibling format
    instances share it, and an entry is rebuilt if those objects ever change.
    Only the cheap ``.to(device, dtype)`` copy happens per step.
    """
    factors = getattr(latent_format, "latent_rgb_factors", None)
    if factors is None:
        raise ValueError("latent format has no latent_rgb_factors")
    bias = getattr(latent_format, "latent_rgb_factors_bias", None)
    key = (id(factors), id(bias) if bias is not None else None)
    with _RGB_MATRICES_LOCK:
        entry = _RGB_MATRICES_CACHE.get(key)
        if entry is None or entry[0] is not factors or entry[1] is not bias:
            f_cpu = torch.tensor(factors, dtype=torch.float32).transpose(0, 1)
            b_cpu = (
                torch.tensor(bias, dtype=torch.float32)
                if bias is not None else None
            )
            entry = (factors, bias, f_cpu, b_cpu)
            _RGB_MATRICES_CACHE[key] = entry
    _, _, f_cpu, b_cpu = entry
    f = f_cpu.to(device=device, dtype=dtype)
    b = b_cpu.to(device=device, dtype=dtype) if b_cpu is not None else None
    return f, b


def _rgb_tensor_to_pil(rgb):
    """[T, H, W, 3] float/uint8 -> list of PIL frames with a single bulk host copy."""
    if rgb.shape[0] == 0:
        return []
    if rgb.dtype != torch.uint8:
        rgb = rgb.float().mul(255.0).clamp_(0, 255).to(torch.uint8)
    arr = rgb.contiguous().cpu().numpy()
    return [Image.fromarray(arr[i]) for i in range(arr.shape[0])]


def _latent_to_pil(video, latent_format, max_frames):
    """[B, 24, T, h, w] -> (PIL frames, latent indices, None).

    One bulk GPU->CPU copy for the whole stack rather than per-frame non_blocking
    copies, which tear at high resolution. Indices are returned so the encoder can
    place each sample on the H3 pixel timeline. The last item is non-None only for
    temporal decoders that already return pixel-frame indices.
    """
    if video is None or video.ndim != 5:
        raise ValueError("latent2rgb preview expects a 5D video latent")
    if getattr(latent_format, "latent_rgb_factors", None) is None:
        raise ValueError("latent format has no latent_rgb_factors")
    try:
        reshape = getattr(latent_format, "latent_rgb_factors_reshape", None)
        if reshape is not None:
            video = reshape(video)
        x = video[0]                                    # [C, T, h, w]
        idx = _pick_indices(x.shape[1], max_frames)
        if len(idx) != x.shape[1]:
            x = x[:, idx]
        x = x.movedim(0, -1).float()                    # [T, h, w, C]
        f, b = _rgb_matrices(latent_format, x.device, x.dtype)
        # linear() allocates, so the in-place scaling below never touches the sampler's tensor
        rgb = torch.nn.functional.linear(x, f, bias=b)
        rgb = rgb.add_(1.0).mul_(127.5).clamp_(0, 255).to(torch.uint8).cpu().numpy()
        return [Image.fromarray(rgb[i]) for i in range(rgb.shape[0])], list(idx), None
    except Exception as e:
        raise RuntimeError(f"latent2rgb decode failed: {e}") from e


def _tae_to_pil(video, tae, max_frames):
    """[B, 24, T, h, w] -> (PIL frames, indices, pixel_frame_count or None).

    The 2D TAE indexes latent tokens; the temporal TAEHV decoder returns the exact
    24 fps pixel timeline, so its indices are pixel frames and the caller must use
    a pixel timeline. Raises on failure so the caller can fall back to latent2rgb.
    """
    if video is None or video.ndim != 5:
        raise ValueError("TAE preview expects a 5D video latent")
    if getattr(tae, "temporal", False):
        if max_frames == 1:
            # A still needs one decoded frame, not the whole temporal clip. This is
            # especially important for the initial noise preview, which is sent
            # before the sampler loop starts.
            px = tae.decode(video[:1, :, 0])          # [1, 3, H, W]
            rgb = px[0].movedim(0, -1).unsqueeze(0)    # [1, H, W, 3]
            return _rgb_tensor_to_pil(rgb), [0], None
        # Otherwise the entire clip is decoded: temporal memory blocks chain
        # forward, so a prefix would only ever show the beginning of the video.
        rgb = tae.decode_video(video[:1], None)
        total = int(rgb.shape[0])
        idx = _pick_indices(total, max_frames)
        if len(idx) != total:
            rgb = rgb[idx]
        return _rgb_tensor_to_pil(rgb), list(idx), total
    idx = _pick_indices(video.shape[2], max_frames)
    rgb = tae.decode_video(video[:1], idx)              # [T, H, W, 3] in 0..1, on the cpu
    return _rgb_tensor_to_pil(rgb), list(idx), None


# --------------------------------------------------------------------------------------
# optional true-VAE decode
# --------------------------------------------------------------------------------------

class _VaeDecoder:
    """Full-resolution frames from the real H3 video VAE.

    MiniMaxH3VideoVAE.decode has a single-latent-frame branch (z.shape[2] == 1 ->
    _adaptive_decode) yielding exactly one full-res frame, so activations stay around
    a few hundred MB. The 5.2 GB of *weights* is the whole problem: alongside a ~21 GB
    H3 transformer on a 24 GB card they do not co-fit, and the GPU path makes ComfyUI
    evict and reload the transformer around every preview.

    Threading: the gpu path goes through VAE.decode -> load_models_gpu, which mutates
    global model-management state and could unload the transformer while the sampler is
    mid-forward-pass. It therefore runs *synchronously on the sampler thread*. The cpu
    path bypasses VAE.decode entirely, touches no shared state, and runs off-thread.
    """

    def __init__(self, vae, mode, frames):
        self.vae = vae
        self.mode = mode
        self.frames = max(1, frames)
        self.device = None          # resolved on first decode, once the DiT is resident
        self._restore = None        # (module, device, dtype) for the CPU path
        self._lock = _get_vae_lock(vae)

    def _weight_bytes(self):
        m = self.vae.first_stage_model
        total = 0
        for t in list(m.parameters()) + list(m.buffers()):
            total += t.numel() * t.element_size()
        return total

    def _resolve_device(self, load_device, slice_shape):
        if self.mode in ("gpu", "cpu"):
            self.device = self.mode
            logging.info(f"[KeystoneLivePreview] VAE preview device: {self.device} (forced)")
            return
        try:
            free = comfy.model_management.get_free_memory(load_device)
            weights = self._weight_bytes()
            act = self.vae.memory_used_decode(slice_shape, self.vae.vae_dtype)
            needed = weights + act * 1.2
            self.device = "gpu" if free > needed else "cpu"
            logging.info(
                f"[KeystoneLivePreview] VAE preview device: {self.device} (auto) -- free "
                f"{free / 2**30:.2f} GiB, weights {weights / 2**30:.2f} GiB, activations "
                f"{act / 2**30:.2f} GiB, needed {needed / 2**30:.2f} GiB"
            )
        except Exception as e:
            self.device = "cpu"
            logging.warning(f"[KeystoneLivePreview] VAE device probe failed ({e}); using cpu")

    def _pin_cpu(self):
        # Bypass VAE.decode and drive first_stage_model directly, the same move KJNodes
        # makes to pin TAEHV. fp16 conv3d on CPU is unusable, so cast to fp32 and restore
        # both device *and* dtype afterwards -- leaving it fp32 would double its VRAM
        # footprint when ComfyUI later loads it for the real decode.
        if self._restore is not None:
            return
        m = self.vae.first_stage_model
        p = next(m.parameters(), None)
        if p is None:
            raise RuntimeError("VAE has no parameters")
        self._restore = (m, p.device, p.dtype)
        m.to(device="cpu", dtype=torch.float32)

    def resolve(self, video):
        """Pick gpu vs cpu. Call on the sampler thread -- it reads live free VRAM,
        which is only meaningful once the transformer is resident.

        Once resolved, do not take the decode lock: a CPU decode may be in flight and
        the sampler must be able to drop the next queued decode instead of stalling.
        """
        if self.device is None:
            with self._lock:
                if self.device is None:
                    z_shape = (1, video.shape[1], 1, video.shape[3], video.shape[4])
                    self._resolve_device(video.device, z_shape)
        return self.device

    def decode(self, video):
        """[B, 24, T, h, w] -> (PIL frames, latent indices). resolve() first."""
        with self._lock:
            if self.device not in ("gpu", "cpu"):
                raise RuntimeError("VAE preview device was not resolved")
            t_total = video.shape[2]
            idx = _pick_indices(t_total, self.frames)
            out = []
            kept = []
            for i in idx:
                z = video[:1, :, i:i + 1]
                if self.device == "gpu":
                    px = self.vae.decode(z)                         # [B, T, H, W, C] in 0..1
                else:
                    self._pin_cpu()
                    with torch.no_grad():
                        px = self.vae.first_stage_model.decode(z.to(device="cpu", dtype=torch.float32))
                    # Match the host VAE.decode contract. Current MiniMax H3's
                    # first_stage_model already returns [0, 1], while older builds may
                    # still expose the generic [-1, 1] process_output transform.
                    process_output = getattr(self.vae, "process_output", None)
                    if process_output is not None:
                        processed = process_output(px)
                        if processed is not None:
                            px = processed
                    px = px.movedim(1, -1).clamp_(0.0, 1.0)
                if px.ndim == 5:
                    px = px[0]
                if px.ndim != 4:
                    continue
                u8 = (px.float() * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()
                out.extend(Image.fromarray(u8[j]) for j in range(u8.shape[0]))
                kept.append(int(i))
            return out, kept

    def restore(self):
        with self._lock:
            if self._restore is None:
                return
            m, device, dtype = self._restore
            self._restore = None
            try:
                m.to(device=device, dtype=dtype)
            except Exception as e:
                logging.warning(f"[KeystoneLivePreview] could not restore VAE to {device}/{dtype}: {e}")


# --------------------------------------------------------------------------------------
# the wrapper
# --------------------------------------------------------------------------------------

def _suppressed_preview_image(self_, preview_format, x0):
    return None


def _collect_preview_targets():
    """LatentPreviewer plus every registered subclass.

    Collected once per sampling run rather than on every sampler step: the walk
    is small but the callback runs dozens of times per generation, and previewer
    registrations only change across runs (custom nodes register at startup).
    """
    targets = [latent_preview.LatentPreviewer]
    stack = list(latent_preview.LatentPreviewer.__subclasses__())
    while stack:
        cls = stack.pop()
        targets.append(cls)
        stack.extend(cls.__subclasses__())
    return targets


_TAE_MODES = ("auto", "fast", "cpu", "compiled")
_VAE_PREVIEWS = ("off", "every 5", "every 10", "every 20", "every 50")
_ENCODE_QUALITIES = ("auto", "compact", "quality")


def _parse_tae_mode(mode):
    """Expand the compact ``tae_mode`` preset into the decoder tuning knobs.

    Returns ``(device, dtype, compile, skip_upscale_layers)``.
    """
    mode = mode if mode in _TAE_MODES else "auto"
    if mode == "cpu":
        return "cpu", "float32", False, 0
    if mode == "compiled":
        return "auto", "auto", True, 0
    if mode == "fast":
        # 16x -> 4x.  The temporal TAEHV decoder ignores this and keeps full res.
        return "auto", "auto", False, 2
    return "auto", "auto", False, 0


def _parse_vae_preview(value):
    """Map ``vae_preview`` to a step interval (0 = off). Accepts legacy ints."""
    if isinstance(value, (int, float)):
        return _bounded_int(value, 0, 0, 100)
    text = str(value).strip().lower()
    if text in ("off", "0", "none"):
        return 0
    if text.startswith("every "):
        text = text[6:].strip()
    try:
        return _bounded_int(int(text), 0, 0, 100)
    except (TypeError, ValueError, OverflowError):
        return 0


def _parse_encode_quality(value):
    """Map ``encode_quality`` to ``(upscale_method, jpeg_quality)``."""
    value = value if value in _ENCODE_QUALITIES else "auto"
    if value == "compact":
        return "bilinear", 65
    if value == "quality":
        return "lanczos", 92
    return "nearest-exact", 80


def _effective_frame_count(preview_frames, source, temporal=False):
    """Explicit frame caps win; 0 selects a source-aware automatic budget."""
    frames = _bounded_int(preview_frames, 0, 0, 256)
    if frames > 0:
        return frames
    if source == "tae":
        return _AUTO_FRAME_CAPS["tae_full" if temporal else "tae"]
    return _AUTO_FRAME_CAPS.get(source, _AUTO_FRAME_CAPS["latent"])


def _auto_skip_for_latent(video, max_resolution):
    """Smallest spatial upscale skip that still covers the transport size.

    Both H3 tiny-VAE families decode at 16x.  When the preview is transported at
    512 px, decoding at 16x (1344x768) and then downscaling wastes ~4x the TAE
    compute.  ``max_resolution=0`` requests native output, so it keeps 16x.
    """
    try:
        max_resolution = int(max_resolution)
        h = int(video.shape[3])
        w = int(video.shape[4])
    except (TypeError, ValueError, OverflowError, IndexError):
        return 0
    if max_resolution <= 0 or h <= 0 or w <= 0:
        return 0
    longest_latent = max(h, w)
    best = 0
    for skip in range(4):
        ratio = 16 >> skip
        if longest_latent * ratio >= max_resolution:
            best = skip
        else:
            break
    return best


class _H3PreviewWrapper:
    def __init__(self, node_id, preview_frames, preview_fps, max_resolution, every_n_steps,
                 tae_decoder=TAE_AUTO, suppress_default=True, throttle_secs=0.0,
                 tae_mode="auto", vae=None, vae_preview="off", encode_quality="auto",
                 verbose=False):
        self.node_id = str(node_id) if node_id is not None else None
        self.tae_decoder = tae_decoder
        # Schema validation normally enforces these bounds, but wrappers can also
        # be invoked by old/cached workflows or directly by third-party nodes.
        self.preview_frames = _bounded_int(preview_frames, 0, 0, 256)
        self.preview_fps = _bounded_int(preview_fps, _H3_CONTENT_FPS, 1, 60)
        self.max_resolution = _bounded_int(max_resolution, 512, 0, 4096)
        self.every_n_steps = _bounded_int(every_n_steps, 1, 1, 100)
        self.tae_mode = tae_mode if tae_mode in _TAE_MODES else "auto"
        self.tae_device, self.tae_dtype, self.tae_compile, self.skip_upscale_layers = (
            _parse_tae_mode(self.tae_mode)
        )
        self.encode_quality = encode_quality if encode_quality in _ENCODE_QUALITIES else "auto"
        upscale_method, jpeg_quality = _parse_encode_quality(self.encode_quality)
        self.resample = _RESAMPLE.get(upscale_method, Image.NEAREST)
        self.jpeg_quality = _bounded_int(jpeg_quality, 80, 30, 100)
        self.suppress_default = bool(suppress_default)
        self.vae = vae
        self.vae_preview = vae_preview
        self.vae_every_n_steps = _parse_vae_preview(vae_preview)
        # The full-VAE path decodes one frame per sampled latent; more is never useful
        # and only multiplies the expensive decode. Device selection stays automatic.
        self.vae_frames = 1
        self.vae_device = "auto"
        self.verbose = bool(verbose)
        self.throttle_secs = _bounded_float(throttle_secs, 0.0, 0.0, 60.0)
        # Kept for host compatibility with older callers/tests.
        self.tae_oom_retry = True

    # -- plumbing ----------------------------------------------------------------------

    def _send(self, payload, run_id=None, prompt_id=None, client_id=None,
              _report_send_failure=True):
        if self.node_id is None or PromptServer is None:
            return
        payload = dict(payload)
        payload["node_id"] = self.node_id
        payload["verbose"] = self.verbose
        if run_id is not None:
            payload["run_id"] = run_id
        if prompt_id is not None:
            payload["prompt_id"] = prompt_id
        try:
            server = getattr(PromptServer, "instance", None)
            # Never broadcast previews from a headless/CLI execution to unrelated
            # browser sessions. The normal UI path supplies the target captured at
            # the start of this sampling run.
            if server is None or client_id is None:
                return
            server.send_sync(EVENT, payload, client_id)
        except Exception as e:
            if _report_send_failure:
                self._report_error(
                    "send", e, run_id=run_id, prompt_id=prompt_id, client_id=client_id,
                )
            elif self.verbose:
                logging.error("[KeystoneLivePreview] diagnostic event send failed: %s", e,
                              exc_info=True)
            else:
                logging.warning("[KeystoneLivePreview] diagnostic event send failed: %s", e)

    @staticmethod
    def _exception_message(exc):
        message = str(exc).strip()
        return message or type(exc).__name__

    def _report_error(self, stage, exc, *, run_id=None, prompt_id=None, client_id=None,
                      source=None, step=None, total=None, mime=None, width=None,
                      height=None, frame_count=None):
        """Log and optionally send a bounded, correlated preview failure diagnostic."""
        message = self._exception_message(exc)
        safe_message = message[:1000]
        error = {
            "stage": str(stage),
            "type": type(exc).__name__,
            "message": safe_message,
        }
        for key, value in (
            ("source", source), ("step", step), ("total", total), ("mime", mime),
            ("w", width), ("h", height), ("frame_count", frame_count),
        ):
            if value is not None:
                error[key] = value
        context = " ".join(
            f"{key}={value}" for key, value in (
                ("stage", error["stage"]), ("type", error["type"]),
                ("source", source), ("step", step), ("mime", mime),
                ("size", f"{width}x{height}" if width and height else None),
            ) if value is not None
        )
        log_message = f"[KeystoneLivePreview] preview failed ({context}): {safe_message}"
        if self.verbose:
            logging.error(
                "%s run_id=%s prompt_id=%s",
                log_message, run_id, prompt_id,
                exc_info=(type(exc), exc, getattr(exc, "__traceback__", None)),
            )
        else:
            logging.warning(log_message)
        payload = {"error": error}
        if step is not None:
            payload["step"] = step
        elif run_id is not None:
            # Boundary-0 lets a diagnostic claim a panel even if its media frame failed.
            payload["step"] = 0
        if total is not None:
            payload["total"] = total
        self._send(payload, run_id, prompt_id, client_id, _report_send_failure=False)

    def _frames_to_payload(self, frames, source, latent_t=None, latent_indices=None,
                           pixel_indices=None, pixel_frame_count=None):
        frames = list(frames)
        if not frames:
            raise RuntimeError("preview encoder received no frames")
        if pixel_indices is not None:
            try:
                timeline_indices = [int(i) for i in pixel_indices]
            except (TypeError, ValueError, OverflowError):
                timeline_indices = list(range(len(frames)))
            if len(timeline_indices) != len(frames):
                timeline_indices = list(range(len(frames)))
        elif latent_indices is None:
            timeline_indices = list(range(len(frames)))
        else:
            try:
                timeline_indices = [int(i) for i in latent_indices]
            except (TypeError, ValueError, OverflowError):
                timeline_indices = list(range(len(frames)))
            if len(timeline_indices) != len(frames):
                timeline_indices = list(range(len(frames)))

        frames = [_fit(frame, self.max_resolution, self.resample) for frame in frames]
        keep = list(range(len(frames)))
        if len(frames) > 1:
            pixels = max(1, frames[0].width * frames[0].height)
            allowed = max(1, _MAX_PREVIEW_PIXELS // pixels)
            # Without NVENC, 124-frame previews fall back to a slow 124-frame WebP
            # encode. Keep automatic previews responsive; explicit frame counts win.
            if self.preview_frames == 0 and allowed > 48 and not _nvenc_available():
                allowed = 48
            if allowed < len(frames):
                keep = _pick_indices(len(frames), allowed)
        frames = [frames[i] for i in keep]
        timeline_indices = [timeline_indices[i] for i in keep]
        if pixel_indices is not None:
            pixel_offsets, durations_ms, encode_fps, pixel_frames = _pixel_timeline(
                timeline_indices, pixel_frame_count, self.preview_fps,
            )
        else:
            pixel_offsets, durations_ms, encode_fps, pixel_frames = _preview_timeline(
                timeline_indices, latent_t, self.preview_fps,
            )
        b64, w, h, mime = _encode_frames(
            frames, encode_fps, self.jpeg_quality,
            pixel_offsets=pixel_offsets if pixel_frames > 0 else None,
            durations_ms=durations_ms if pixel_frames > 0 else None,
            pixel_frame_count=pixel_frames if pixel_frames > 0 else None,
            content_fps=self.preview_fps,
        )
        if not b64:
            raise RuntimeError("preview encoder returned no payload")
        payload = {
            "image": b64, "mime": mime, "w": w, "h": h, "source": source,
            # Report the content-timeline fps the user set (24 = realtime), not the
            # possibly much lower average encoder rate after latent subsampling.
            "fps": self.preview_fps if mime in ("video/mp4", "image/webp") else None,
            # Float keeps websocket payloads JSON-friendly while preserving the
            # fractional average rate (e.g. 48/31 ≈ 1.548 for 8/124 @ 24fps).
            "encode_fps": (
                float(encode_fps) if mime in ("video/mp4", "image/webp") else None
            ),
        }
        if len(frames) > 1:
            # Keep the timing contract explicit for the WebP/ImageDecoder player.
            # MP4 has a native duration too, but these values are useful when the
            # browser cannot read it immediately and make both transports agree on
            # the intended H3 pixel-timeline duration.
            payload["frame_count"] = len(frames)
            payload["duration_ms"] = int(sum(durations_ms)) if durations_ms else None
            payload["frame_durations_ms"] = (
                [max(1, int(round(d))) for d in durations_ms]
                if durations_ms and len(durations_ms) == len(frames) else None
            )
        else:
            payload["frame_count"] = len(frames)
            payload["duration_ms"] = None
            payload["frame_durations_ms"] = None
        return payload

    def _is_h3(self, model_patcher, latent_shapes):
        lf = getattr(model_patcher.model, "latent_format", None)
        if not isinstance(lf, comfy.latent_formats.MiniMaxH3Video):
            return False
        # H3 always samples the packed (video, audio) pair
        return latent_shapes is not None and len(latent_shapes) == 2

    # -- entry point -------------------------------------------------------------------

    def __call__(self, executor, noise, latent_image, sampler, sigmas, denoise_mask,
                 callback, disable_pbar, seed, **kwargs):
        latent_shapes = kwargs.get("latent_shapes")
        model_patcher = executor.class_obj.model_patcher

        if not self._is_h3(model_patcher, latent_shapes):
            # Clear a stale panel when a cached workflow has the node attached to
            # another model family. This is a status-only event; sampling itself
            # remains a completely untouched pass-through.
            run_id = uuid.uuid4().hex
            context = get_executing_context() if get_executing_context is not None else None
            prompt_id = getattr(context, "prompt_id", None)
            prompt_id = str(prompt_id) if prompt_id is not None else None
            server = getattr(PromptServer, "instance", None) if PromptServer is not None else None
            target_client_id = getattr(server, "client_id", None) if server is not None else None
            self._send({"step": 0, "total": 0, "disabled": True},
                       run_id, prompt_id, target_client_id)
            logging.warning(
                "[KeystoneLivePreview] attached to a non-MiniMax-H3 model "
                f"({type(getattr(model_patcher.model, 'latent_format', None)).__name__}); "
                "passing through without previews."
            )
            return executor(noise, latent_image, sampler, sigmas, denoise_mask,
                            callback, disable_pbar, seed, **kwargs)

        latent_format = model_patcher.model.latent_format
        original_callback = callback
        run_id = uuid.uuid4().hex
        context = get_executing_context() if get_executing_context is not None else None
        prompt_id = getattr(context, "prompt_id", None)
        prompt_id = str(prompt_id) if prompt_id is not None else None
        server = getattr(PromptServer, "instance", None) if PromptServer is not None else None
        target_client_id = getattr(server, "client_id", None) if server is not None else None
        sigmas_list = sigmas.detach().cpu().tolist() if sigmas is not None else []
        total_steps_init = max(0, len(sigmas_list) - 1)

        # The import-time registration may have run before PromptServer.instance
        # existed; retry here so the same-origin MP4 fallback is actually up.
        _register_preview_media_routes()
        # Previewer registrations only change across runs, so walk the class tree
        # once here instead of on every sampler step.
        preview_targets = _collect_preview_targets()

        # Held locally, never on self: the wrapper outlives the run (it rides on the model
        # patcher), and a cached decoder would keep its weights on the GPU forever.
        cheap = {
            "tae": None,
            "tae_loaded": False,
            "tae_disabled": False,
            "oom_count": 0,
        }

        def _ensure_tae(video):
            """Load the decoder once, after the latent size is known.

            Resolution-adaptive loading lets ``tae_mode=auto`` decode TAEHV at 8x
            when the preview is transported at 512 px instead of decoding 16x and
            throwing most of the pixels away. A native ``max_resolution=0`` keeps 16x.
            """
            if cheap["tae_disabled"]:
                return None
            if cheap["tae_loaded"]:
                return cheap["tae"]
            cheap["tae_loaded"] = True
            skip = self.skip_upscale_layers
            if self.tae_mode in ("auto", "cpu", "compiled"):
                skip = max(skip, _auto_skip_for_latent(video, self.max_resolution))
            cheap["tae"] = load_tae_decoder(
                self.tae_decoder, device=self.tae_device, dtype=self.tae_dtype,
                compile=self.tae_compile, skip_upscale_layers=skip,
            )
            if cheap["tae"] is not None:
                logging.info(
                    "[KeystoneLivePreview] tiny VAE ready: %s, %dx upscale%s",
                    type(cheap["tae"]).__name__, cheap["tae"].upscale_ratio,
                    " (temporal)" if getattr(cheap["tae"], "temporal", False) else "",
                )
            else:
                cheap["tae_disabled"] = True
            return cheap["tae"]
        # Time throttle state: progress events still go out every step, only image
        # decodes are throttled. The final step always emits.
        last_image_time = [0.0]

        def _cheap_frames(video, still=False):
            """-> (frames, timeline_indices, source, pixel_frame_count or None).

            The tiny VAE when one is loaded, latent2rgb otherwise. Runs on the sampler
            thread like latent2rgb does: taeh3 is ~10 MB and a few milliseconds per
            frame, and decoding here keeps it off the encoder thread, which would
            otherwise allocate VRAM concurrently with a forward pass. The temporal
            TAEHV decoder instead returns the whole 24 fps pixel timeline, and its
            indices are pixel frames rather than latent tokens.

            OOM is retried next step (empty cache, keep weights); any other decode
            error disables the TAE for the rest of the run.
            """
            tae = _ensure_tae(video)
            if tae is not None:
                try:
                    budget = 1 if still else _effective_frame_count(
                        self.preview_frames, "tae", getattr(tae, "temporal", False),
                    )
                    frames, idx, pixel_total = _tae_to_pil(video, tae, budget)
                    return frames, idx, "tae", pixel_total
                except Exception as e:
                    if _is_oom(e) and self.tae_oom_retry:
                        cheap["oom_count"] += 1
                        try:
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except Exception:
                            pass
                        logging.warning(
                            "[KeystoneLivePreview] tiny-VAE decode OOM (%s); falling back to "
                            "latent2rgb for this step and retrying next step (oom #%d).",
                            e, cheap["oom_count"],
                        )
                    else:
                        cheap["tae"] = None
                        cheap["tae_disabled"] = True
                        logging.warning(
                            f"[KeystoneLivePreview] tiny-VAE decode failed ({e}); falling back to "
                            "latent2rgb for the rest of this run."
                        )
            budget = 1 if still else _effective_frame_count(self.preview_frames, "latent")
            frames, idx, _ = _latent_to_pil(video, latent_format, budget)
            return frames, idx, "latent", None

        # Keep one encode in flight and only the newest pending snapshot. A stale
        # queue is worse than a dropped frame for a live panel because it makes the
        # display trail the sampler by several steps.
        def _encode_worker_error(exc):
            self._report_error(
                "encode", exc, run_id=run_id, prompt_id=prompt_id,
                client_id=target_client_id,
            )

        encoder = _Worker(
            "mmh3_preview_encode", maxsize=1, on_error=_encode_worker_error,
        )
        vae_worker = None
        vae_decoder = None
        if self.vae is not None and self.vae_every_n_steps > 0:
            vae_decoder = _VaeDecoder(self.vae, self.vae_device, self.vae_frames)
            # on_close runs after any in-flight decode, so restoring the VAE's device and
            # dtype can never race one.
            vae_worker = _Worker("mmh3_preview_vae", maxsize=1, on_close=vae_decoder.restore)

        # Boundary-0: seed the panel with the pure-noise latent and the sigma schedule.
        # Send this before decoding/encoding the first image so the frontend can
        # reset immediately even when a tiny/full VAE takes noticeable time.
        init = {"step": 0, "total": total_steps_init,
                "sigma": sigmas_list[0] if sigmas_list else None, "sigmas": sigmas_list}
        self._send(init, run_id, prompt_id, target_client_id)
        try:
            # Below full noise (Upscale pass 2) the panel keeps the previous pass's video instead.
            if sigmas_list and sigmas_list[0] >= 0.999:
                s0 = sigmas[0].to(noise.device)
                video0 = comfy.utils.unpack_latents(noise * s0, latent_shapes)[0]
                frames0, idx0, source0, pixel_total0 = _cheap_frames(video0, still=True)
                if frames0:
                    def _send_initial(frames=frames0, source=source0, latent_t=int(video0.shape[2]),
                                      timeline_indices=idx0, pixel_total=pixel_total0):
                        if pixel_total is not None:
                            p = self._frames_to_payload(
                                frames, source, pixel_indices=timeline_indices,
                                pixel_frame_count=pixel_total,
                            )
                        else:
                            p = self._frames_to_payload(
                                frames, source, latent_t=latent_t,
                                latent_indices=timeline_indices,
                            )
                        if p:
                            p.update({"step": 0, "total": total_steps_init,
                                      "sigma": sigmas_list[0] if sigmas_list else None})
                            self._send(p, run_id, prompt_id, target_client_id)
                    encoder.submit_latest(_send_initial)
        except Exception as e:
            self._report_error(
                "initial_decode", e, run_id=run_id, prompt_id=prompt_id,
                client_id=target_client_id, step=0, total=total_steps_init,
            )

        timing = _StepTiming()

        def new_callback(step, x0, x, total_steps):
            try:
                is_last = step >= total_steps - 1
                step_ms, avg_ms = timing.tick()
                sigma_val = sigmas_list[step] if 0 <= step < len(sigmas_list) else None

                # Progress is independent from image throttling. This keeps the
                # panel's bar and ETA accurate even when every_n_steps is large or
                # the encode worker is temporarily behind.
                self._send(
                    {"step": step + 1, "total": total_steps, "sigma": sigma_val,
                     "step_ms": step_ms, "avg_step_ms": avg_ms},
                    run_id, prompt_id, target_client_id,
                )
                if step % self.every_n_steps == 0 or is_last:
                    # Time throttle: progress above stays per-step, image decodes do
                    # not. The final frame always decodes.
                    now = time.perf_counter()
                    if (
                        not is_last
                        and self.throttle_secs > 0
                        and last_image_time[0] != 0.0
                        and (now - last_image_time[0]) < self.throttle_secs
                    ):
                        pass
                    else:
                        # Never rebind x0 -- the sampler reuses that tensor downstream.
                        video = comfy.utils.unpack_latents(x0, latent_shapes)[0]

                        # Avoid doing a costly TAE decode that will be discarded while
                        # the single encode worker is already carrying a pending job.
                        # The final frame is always decoded and submitted.
                        frames, timeline_indices, source, pixel_total = (
                            _cheap_frames(video)
                            if is_last or not encoder.q.full()
                            else ([], [], "latent", None)
                        )
                        if frames:
                            last_image_time[0] = now
                            latent_t = int(video.shape[2])
                            def _send_cheap(frames=frames, source=source, step_ms=step_ms,
                                            avg_ms=avg_ms, sigma_val=sigma_val,
                                            sent=step + 1, total=total_steps,
                                            latent_t=latent_t,
                                            timeline_indices=timeline_indices,
                                            pixel_total=pixel_total):
                                if pixel_total is not None:
                                    p = self._frames_to_payload(
                                        frames, source, pixel_indices=timeline_indices,
                                        pixel_frame_count=pixel_total,
                                    )
                                else:
                                    p = self._frames_to_payload(
                                        frames, source, latent_t=latent_t,
                                        latent_indices=timeline_indices,
                                    )
                                if p:
                                    p.update({"step": sent, "total": total, "sigma": sigma_val,
                                              "step_ms": step_ms, "avg_step_ms": avg_ms})
                                    self._send(p, run_id, prompt_id, target_client_id)
                            # Replace any obsolete pending snapshot so the newest frame is
                            # what the panel is left displaying when sampling ends.
                            encoder.submit_latest(_send_cheap)

                        if vae_decoder is not None and (step % self.vae_every_n_steps == 0 or is_last):
                            device = vae_decoder.resolve(video)
                            # Private copy: the sampler's tensor is long gone by the time an
                            # off-thread decode gets to it.
                            z = video[:1].detach().clone()

                            latent_t = int(video.shape[2])
                            def _send_vae(z=z, sent=step + 1, total=total_steps, sigma_val=sigma_val,
                                          latent_t=latent_t):
                                t0 = time.perf_counter()
                                try:
                                    vframes, vidx = vae_decoder.decode(z)
                                except Exception as e:
                                    self._report_error(
                                        "vae_decode", e, run_id=run_id, prompt_id=prompt_id,
                                        client_id=target_client_id, source="vae", step=sent,
                                        total=total,
                                    )
                                    return
                                try:
                                    logging.info(
                                        "[KeystoneLivePreview] VAE preview: %d frame(s) on %s in %.1fs "
                                        "(step %s/%s)", len(vframes), vae_decoder.device,
                                        time.perf_counter() - t0, sent, total)
                                    p = self._frames_to_payload(
                                        vframes, "vae", latent_t=latent_t, latent_indices=vidx,
                                    )
                                    if p:
                                        p.update({"step": sent, "total": total, "sigma": sigma_val})
                                        self._send(p, run_id, prompt_id, target_client_id)
                                except Exception as e:
                                    self._report_error(
                                        "vae_encode", e, run_id=run_id, prompt_id=prompt_id,
                                        client_id=target_client_id, source="vae", step=sent,
                                        total=total,
                                    )


                            if device == "gpu":
                                # Synchronous on purpose: VAE.decode -> load_models_gpu mutates
                                # global model-management state and could evict the transformer
                                # from under a concurrent forward pass. This stalls sampling.
                                _send_vae()
                            else:
                                vae_worker.submit(_send_vae)
            except Exception as e:
                self._report_error(
                    "callback", e, run_id=run_id, prompt_id=prompt_id,
                    client_id=target_client_id, step=step + 1, total=total_steps,
                )
            if original_callback is not None:
                # The stock callback owns the ComfyUI progress bar as well as the
                # previewer. Suppress only its image result, and only during this
                # callback invocation; holding the class patch for the whole prompt
                # would serialize otherwise independent prompts.
                if self.suppress_default:
                    with _PREVIEW_SUPPRESS_LOCK:
                        prev_methods = []
                        for cls in preview_targets:
                            if "decode_latent_to_preview_image" in cls.__dict__:
                                prev_methods.append((cls, cls.__dict__["decode_latent_to_preview_image"]))
                                cls.decode_latent_to_preview_image = _suppressed_preview_image
                        try:
                            original_callback(step, x0, x, total_steps)
                        finally:
                            for cls, prev in reversed(prev_methods):
                                cls.decode_latent_to_preview_image = prev
                else:
                    original_callback(step, x0, x, total_steps)

        try:
            return executor(noise, latent_image, sampler, sigmas, denoise_mask,
                            new_callback, disable_pbar, seed, **kwargs)
        finally:
            encoder.shutdown(drain_timeout=5.0)
            if vae_worker is not None:
                # Do not start queued, obsolete CPU decodes after sampling ends. An
                # already-running decode finishes and its close hook restores the VAE.
                vae_worker.shutdown(drain_timeout=2.0, drain=False)
            elif vae_decoder is not None:
                vae_decoder.restore()
            # After the encoder has drained: a queued job holds only PIL frames, but the
            # decoder's weights should not outlive the run.
            cheap["tae"] = None


# --------------------------------------------------------------------------------------
# node
# --------------------------------------------------------------------------------------

class KeystoneLivePreview(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KeystoneLivePreview",
            display_name="Keystone Live Preview",
            category="Keystone/Preview",
            description=(
                "Drop between the H3 model loader and the sampler to watch the video build up "
                "on this node's own panel, mid-generation. preview_frames=0 follows the source: "
                "latent2rgb is nearly free, the 2D tiny VAE decodes one frame per latent token, "
                "and the temporal TAEHV decoder returns the true 24 fps pixel timeline. "
                "tae_decoder=auto picks the best usable H3 checkpoint in models/vae_approx. "
                "Wiring the H3 video VAE with vae_preview is the expensive niche option."
            ),
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 model. Non-H3 models pass through untouched."),
                io.Int.Input(
                    "preview_frames", display_name="Frames (0=auto)",
                    default=0, min=0, max=256, step=1,
                    tooltip="Frames per preview. 0 = automatic: 32 for latent2rgb, 16 for the 2D "
                            "tiny VAE, up to 128 for the temporal TAEHV decoder (its whole 24 fps "
                            "pixel timeline, so 124 frames / 5 s stays realtime). 1 = a single "
                            "still; higher values cost more decode/transport time.",
                ),
                io.Int.Input(
                    "preview_fps", display_name="FPS (24=real)",
                    default=24, min=1, max=60, step=1,
                    tooltip="Content-timeline playback rate. H3 is authored at 24 fps, so 24 = "
                            "realtime, 12 = half-speed, 48 = 2x. Timestamps follow the H3 pixel "
                            "grid; ignored when a single still is shown.",
                ),
                io.Int.Input(
                    "max_resolution", default=512, min=0, max=4096, step=8,
                    tooltip="Longest side of the transmitted preview, in pixels. Latent2rgb frames "
                            "are tiny (84x48 for a 1344x768 generation) so this mostly upscales; "
                            "tiny-VAE frames are full resolution, so it downscales them for "
                            "transport. 0 = send at native resolution.",
                ),
                io.Int.Input(
                    "every_n_steps", default=1, min=1, max=100, step=1,
                    tooltip="Emit a preview every N sampler steps. The final step always emits.",
                ),
                io.Combo.Input(
                    "tae_decoder", display_name="Tiny VAE",
                    options=list_tae_decoders(), default=TAE_AUTO,
                    tooltip="Tiny VAE decoder from models/vae_approx. auto prefers a temporal "
                            "TAEHV checkpoint (true 24 fps pixel frames), then a 24-channel 2D "
                            "taeh3 checkpoint; none = latent2rgb. Both Kijai 2D taeh3 and "
                            "madebyollin TAEHV files are accepted. Put them in models/vae_approx: "
                            "VAELoader cannot load them ('VAE is invalid: None').",
                ),
                io.Boolean.Input(
                    "suppress_default_preview", default=True, advanced=True,
                    tooltip="Suppress the standard sampler-node preview so only this node's panel "
                            "updates. The progress bar still advances normally.",
                ),
                io.Float.Input(
                    "throttle_secs", default=0.0, min=0.0, max=60.0, step=0.1, advanced=True,
                    tooltip="Minimum seconds between image decodes. Progress bar/ETA still "
                            "update every step; only image work is throttled. 0 = throttle by "
                            "every_n_steps only. The final step always emits.",
                ),
                io.Combo.Input(
                    "tae_mode", display_name="Tiny VAE mode",
                    options=list(_TAE_MODES), default="auto", advanced=True,
                    tooltip="Tiny-VAE tuning preset. auto = device/dtype chosen by ComfyUI; "
                            "fast = skip the two trailing 2x stages (2D decoders only); "
                            "cpu = force CPU/fp32; compiled = torch.compile (2D only). "
                            "OOM automatically falls back to latent2rgb for that step.",
                ),
                io.Combo.Input(
                    "vae_preview", display_name="VAE preview",
                    options=list(_VAE_PREVIEWS), default="off", advanced=True,
                    tooltip="Real H3 video-VAE preview interval. off is recommended: the ~5.2 GB "
                            "VAE does not co-reside with a ~21 GB transformer on a 24 GB card, so "
                            "the GPU path evicts/reloads the transformer and the CPU path takes "
                            "minutes per frame. Requires the vae input below.",
                ),
                io.Combo.Input(
                    "encode_quality", display_name="Encode quality",
                    options=list(_ENCODE_QUALITIES), default="auto", advanced=True,
                    tooltip="Transport quality preset. auto = nearest-exact + quality 80; "
                            "compact = bilinear + 65 (smaller/faster); quality = lanczos + 92. "
                            "NVENC MP4 uses its own rate control.",
                ),
                io.Vae.Input(
                    "vae", optional=True, advanced=True,
                    tooltip="MiniMax H3 video VAE for the niche real-VAE preview path. "
                            "Only used when vae_preview is not off.",
                ),
                io.Boolean.Input(
                    "verbose", default=False, advanced=True,
                    tooltip="Include preview stage, exception type, and detailed traceback in the "
                            "ComfyUI log and browser console when a preview fails. The node always "
                            "shows a concise failure stage; image payloads and tensors are never logged.",
                ),
            ],
            outputs=[io.Model.Output(tooltip="Model with the live preview attached.")],
            hidden=[io.Hidden.unique_id],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, model, preview_frames=0, preview_fps=_H3_CONTENT_FPS,
                 max_resolution=512, every_n_steps=1, tae_decoder=TAE_AUTO,
                 suppress_default_preview=True, throttle_secs=0.0, tae_mode="auto",
                 vae_preview="off", encode_quality="auto", verbose=False,
                 vae=None) -> io.NodeOutput:
        # Normalize once at the node boundary as well as in the wrapper. This keeps
        # legacy/cached workflows from failing before the wrapper can protect itself.
        # Defaults on every keyword also keep old API-format prompts runnable after
        # the widget consolidation.
        preview_frames = _bounded_int(preview_frames, 0, 0, 256)
        preview_fps = _bounded_int(preview_fps, _H3_CONTENT_FPS, 1, 60)
        max_resolution = _bounded_int(max_resolution, 512, 0, 4096)
        every_n_steps = _bounded_int(every_n_steps, 1, 1, 100)
        throttle_secs = _bounded_float(throttle_secs, 0.0, 0.0, 60.0)
        tae_mode = tae_mode if tae_mode in _TAE_MODES else "auto"
        encode_quality = encode_quality if encode_quality in _ENCODE_QUALITIES else "auto"
        vae_every = _parse_vae_preview(vae_preview)
        _check_bleh_conflict()
        if vae_every > 0:
            if vae is None:
                logging.warning(
                    "[KeystoneLivePreview] vae_preview is enabled but no VAE is connected; "
                    "real-VAE previews are disabled."
                )
            else:
                logging.warning(
                    "[KeystoneLivePreview] real-VAE previews enabled (every %d steps). The H3 video "
                    "VAE is ~5.2 GB and will not co-reside with the transformer on a 24 GB card: "
                    "expect transformer eviction/reload on the gpu path, or minutes per frame on "
                    "the cpu path.", vae_every,
                )

        m = model.clone()
        m.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
            "minimax_h3_live_preview",
            _H3PreviewWrapper(
                cls.hidden.unique_id, preview_frames, preview_fps, max_resolution,
                every_n_steps, tae_decoder, suppress_default_preview, throttle_secs,
                tae_mode, vae, vae_preview, encode_quality, verbose,
            ),
        )
        return io.NodeOutput(m)
