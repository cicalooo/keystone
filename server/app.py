"""keystone local aiohttp backend (REST + SSE + WebSocket live preview multiplexer)."""
from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import mimetypes
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import av
from aiohttp import WSMsgType, web
from PIL import Image

from pipeline import H3GenerationRequest, H3ImageGenerationRequest, Krea2GenerationRequest, MossImageGenerationRequest, load_pipeline
from pipeline.config import (
    GENERATION_PRESETS,
    H3_ASPECT_RATIOS,
    HARDWARE_PROFILES,
    KREA2_LOCKED_SAMPLER,
    KREA2_LOCKED_SCHEDULER,
    KREA2_LOCKED_STEPS,
    SAMPLER_SCHEDULER_CATALOG,
    _pick_existing,
    discover_local_models,
    normalize_attention_preset,
    normalize_compile_dit,
    normalize_sampler_name,
    normalize_scheduler_name,
    is_valid_aspect_ratio,
    parse_aspect_ratio_wh,
    refmods_dir,
    save_pipeline_config,
)
from pipeline.reference_cluster import (
    CATEGORIES as CLUSTER_CATEGORIES,
    H3_LIMITS,
    REFMOD_DEFAULTS,
    ROLES as CLUSTER_ROLES,
    ClusterError,
    attached_subjects_text,
    catalog_text,
    enabled_members,
    finalize_prompt,
    mentioned_handles,
    plan_references,
    refmod_name,
    refmod_ready,
    resolve_subjects,
)
from pipeline.schemas import apply_config_patch
from pipeline.berth import (
    LLM_PRESETS,
    NINFER_LAUNCH_KEYS,
    apply_ninfer_settings,
    is_gpu_oom_error,
    llamacpp_speculation_report,
    ninfer_speculation_report,
    resolve_comfy_launch_flags,
    write_berth_toml,
)
from pipeline.gguf_meta import LLAMACPP_SPEC_MODES, speculation_args
from pipeline.hf_hub import inspect_repo_files, load_curated_recipes, search_models
from pipeline.krea2_workflow import KREA2_EDIT_PROFILES, MissingEditLoraError
from pipeline.stacks import (
    bind_downloaded_asset_to_stacks,
    build_stack_override_schema,
    delete_stack,
    evaluate_stack_readiness,
    get_active_stack,
    get_stack,
    upsert_stack,
)
from pipeline.vision_llm import (
    H3_IMAGE_PROMPT_PRESETS,
    KREA2_PROMPT_PRESETS,
    MOSS_IMAGE_PROMPT_PRESETS,
    PROMPT_PRESETS,
    apply_attachment_trims,
    reference_audio_labels,
    sequence_turn_text,
)
from pipeline.loader import KeystonePipeline
from server.cluster import ClusterService, kind_for as cluster_kind_for
from server.downloads import DownloadManager
from server.store import StudioStore
from server.vault import VaultError, VaultLockedError

LOGGER = logging.getLogger("keystone.server")


class RefModCompileError(Exception):
    """A RefMod compile could not be queued (``status`` is the HTTP status to answer with)."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status
_VIDEO_MODES = ("T2VA", "I2VA", "L2VA", "REF2VA")
# Retired modes still stored in old conversations/messages.
_LEGACY_VIDEO_MODES = {"V2V_GUIDE": "REF2VA", "FL2VA": "I2VA"}


def _normalize_video_mode(mode: Any) -> str:
    m = str(mode or "").strip().upper()
    return _LEGACY_VIDEO_MODES.get(m, m)
STUDIO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = STUDIO_ROOT / "web"
SESSION_COOKIE = "keystone_chat_session"
STREAM_TOKEN_HEADER = "X-Keystone-Stream-Token"
_WRITTEN_BERTH_SNAPSHOT: dict[str, Any] | None = None


def _berth_launch_snapshot(cfg: PipelineConfig) -> dict[str, Any]:
    """Everything generate_berth_toml() depends on, incl. artifact file identity:
    replacing a .ninfer/GGUF at the same path (new size/mtime/components) must
    regenerate berth.toml even when no setting changed — speculation flags are
    derived from the artifact TOC at generation time."""
    d = cfg.to_dict()
    llm = cfg.llm

    def _fp(path: str | None):
        if not path:
            return None
        p = Path(path).expanduser()
        try:
            st = p.stat()
        except OSError:
            return (str(p), None)
        comps = None
        if p.suffix.lower() == ".ninfer":
            try:
                from pipeline.ninfer_meta import inspect_ninfer

                comps = inspect_ninfer(str(p)).components
            except Exception:
                comps = None
        return (str(p), st.st_size, st.st_mtime_ns, comps)

    return {
        "llm": d.get("llm"), "comfy": d.get("comfy"), "berth": d.get("berth"),
        "model_stores": d.get("model_stores"), "hardware": d.get("hardware"),
        "krea2_preview": {k: (d.get("krea2") or {}).get(k) for k in
                          ("native_preview_enabled", "native_preview_method", "native_preview_size")},
        "artifacts": {
            "ninfer": _fp(llm.ninfer_model_path),
            "model": _fp(llm.model_path),
            "draft": _fp(getattr(llm, "ninfer_draft_model", "")),
        },
    }


def _record_berth_snapshot(cfg: PipelineConfig) -> None:
    global _WRITTEN_BERTH_SNAPSHOT
    _WRITTEN_BERTH_SNAPSHOT = _berth_launch_snapshot(cfg)
CSP_POLICY = (
    "default-src 'self'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob:; "
    "frame-src http://127.0.0.1:8188; "
    "style-src 'self' 'unsafe-inline'; "
    "script-src 'self'; "
    "connect-src 'self' ws: wss:"
)


def _web_asset_version() -> str:
    """Return a compact cache-busting token derived from static web asset mtimes."""
    mtimes: list[int] = []
    for name in ("styles.css", "app.js", "pip_preview.js", "theme_init.js"):
        p = WEB_DIR / name
        if p.is_file():
            mtimes.append(p.stat().st_mtime_ns)
    return format(max(mtimes, default=0), "x")


def _make_media_thumbnail(src: Path, thumb_dest: Path, kind: str) -> tuple[int, int, float]:
    w, h, dur = 0, 0, 0.0
    thumb_dest.parent.mkdir(parents=True, exist_ok=True)
    if kind == "image":
        with Image.open(src) as im:
            w, h = im.size
            cp = im.convert("RGB")
            cp.thumbnail((320, 320))
            cp.save(thumb_dest, format="JPEG", quality=82)
    elif kind == "video":
        ffmpeg = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
        ffprobe = shutil.which("ffprobe") or "/usr/bin/ffprobe"
        try:
            res = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height,duration",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "json",
                    str(src),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                info = json.loads(res.stdout)
                st = (info.get("streams") or [{}])[0]
                w = int(st.get("width") or 0)
                h = int(st.get("height") or 0)
                dur = float(st.get("duration") or (info.get("format") or {}).get("duration") or 0.0)
        except Exception:
            pass
        try:
            subprocess.run(
                [
                    ffmpeg,
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(src),
                    "-vf",
                    "scale=320:-2",
                    "-frames:v",
                    "1",
                    str(thumb_dest),
                ],
                capture_output=True,
                timeout=20,
                check=False,
            )
        except Exception:
            pass
    elif kind == "audio":
        ffprobe = shutil.which("ffprobe") or "/usr/bin/ffprobe"
        try:
            res = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "json",
                    str(src),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                info = json.loads(res.stdout)
                dur = float((info.get("format") or {}).get("duration") or 0.0)
        except Exception:
            pass
    return w, h, dur


def _extract_last_frame_png(src: Path, dest_png: Path) -> tuple[int, int]:
    """Decode the final video frame via PyAV and save as a PNG."""
    dest_png.parent.mkdir(parents=True, exist_ok=True)
    last_frame = None

    def _decode(seek_near_end: bool) -> Any:
        frame = None
        with av.open(str(src)) as container:
            vstreams = [s for s in container.streams if s.type == "video"]
            if not vstreams:
                raise ValueError("No video stream found")
            stream = vstreams[0]
            stream.thread_type = "AUTO"
            if seek_near_end and container.duration and container.duration > 2_000_000:
                try:
                    container.seek(max(0, int(container.duration - 2_000_000)))
                except Exception:
                    pass
            for f in container.decode(stream):
                frame = f
        return frame

    last_frame = _decode(seek_near_end=True)
    if last_frame is None:
        last_frame = _decode(seek_near_end=False)
    if last_frame is None:
        raise RuntimeError(f"Could not decode any video frames from {src.name}")
    img = last_frame.to_image().convert("RGB")
    img.save(dest_png, format="PNG")
    return img.size


def _probe_video(path: Path) -> dict[str, Any]:
    """Frame size, frame rate, duration and audio presence of a video (ffprobe)."""
    ffprobe = shutil.which("ffprobe") or "/usr/bin/ffprobe"
    res = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_type,width,height,r_frame_rate:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, timeout=20, check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or f"ffprobe failed on {path.name}")
    info = json.loads(res.stdout or "{}")
    streams = info.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video:
        raise RuntimeError(f"{path.name} has no video stream")
    num, _, den = str(video.get("r_frame_rate") or "24/1").partition("/")
    fps = float(num) / float(den) if den and float(den) else float(num or 24)
    return {
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "fps": round(fps, 3) or 24.0,
        "duration": float((info.get("format") or {}).get("duration") or 0.0),
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def _concat_videos(clips: list[tuple[Path, float | None, float | None]], dest: Path) -> None:
    """Render (source, in, out) clips in order into one H.264/AAC MP4. Each clip is trimmed, then scaled
    and padded to the first clip's frame size and rate; a clip without audio contributes silence."""
    probes = [_probe_video(src) for src, _, _ in clips]
    w, h, fps = probes[0]["width"], probes[0]["height"], probes[0]["fps"]
    if not w or not h:
        raise RuntimeError(f"Could not read the frame size of {clips[0][0].name}")
    inputs: list[str] = []
    chains: list[str] = []
    pairs = ""
    for i, ((src, t_in, t_out), probe) in enumerate(zip(clips, probes)):
        start = max(0.0, float(t_in or 0.0))
        end = min(probe["duration"], float(t_out)) if t_out is not None else probe["duration"]
        if end - start < 0.04:
            raise ValueError(f"{src.name}: the trimmed range is empty")
        length = end - start
        inputs += ["-i", str(src)]
        chains.append(
            f"[{i}:v]trim={start:.4f}:{end:.4f},setpts=PTS-STARTPTS,"
            f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
            f"setsar=1,fps={fps},format=yuv420p[v{i}]"
        )
        # Audio is padded/cut to the video length so every segment stays in sync after concat.
        audio_src = (
            f"[{i}:a]atrim={start:.4f}:{end:.4f},asetpts=PTS-STARTPTS,aresample=48000,aformat=channel_layouts=stereo"
            if probe["has_audio"] else "anullsrc=r=48000:cl=stereo"
        )
        chains.append(f"{audio_src},apad,atrim=0:{length:.4f}[a{i}]")
        pairs += f"[v{i}][a{i}]"
    graph = ";".join(chains) + f";{pairs}concat=n={len(clips)}:v=1:a=1[v][a]"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f".{dest.name}.part")  # not .mp4, so the output listing skips it mid-render
    ffmpeg = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
    res = subprocess.run(
        [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *inputs, "-filter_complex", graph,
         "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
         "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-f", "mp4", str(part)],
        capture_output=True, text=True, timeout=1800, check=False,
    )
    if res.returncode != 0:
        part.unlink(missing_ok=True)
        raise RuntimeError(res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "ffmpeg failed")
    os.replace(part, dest)


def _fmt_duration(secs: float) -> str:
    s = max(0.0, float(secs))
    if s < 60.0:
        return f"{s:.1f}s"
    m = int(s // 60)
    rem = int(round(s % 60))
    if rem == 60:
        m += 1
        rem = 0
    return f"{m}m{rem:02d}s"


def _progress_bar(step: int, total: int, width: int = 8) -> str:
    if total <= 0:
        return "░" * width
    filled = max(0, min(width, int(round((step / total) * width))))
    return "█" * filled + "░" * (width - filled)


class StudioServer:
    def __init__(self, pipeline: KeystonePipeline, store: StudioStore) -> None:
        self.pipeline = pipeline
        self.store = store
        self.vault = store.vault
        self.state_dir = Path(pipeline.config.state_dir).resolve()
        self.media_dir = (self.state_dir / "media").resolve()
        self.thumb_dir = (self.state_dir / "thumbs").resolve()
        self.output_root = (Path(pipeline.config.comfy.comfy_root) / "output").resolve()
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.thumb_dir.mkdir(parents=True, exist_ok=True)
        for d in (self.state_dir, self.media_dir, self.thumb_dir):
            try:
                os.chmod(d, 0o700)
            except OSError:
                pass

        self._ws_clients: set[web.WebSocketResponse] = set()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._active_chat_cancel: asyncio.Event | None = None
        self._telemetry_task: asyncio.Task[None] | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._last_prompt_id: str | None = None
        self._job_timing: dict[str, dict[str, Any]] = {}
        self._watchdog_task: asyncio.Task[None] | None = None
        self._comfy_unreachable_since: float | None = None
        self._job_missing_since: dict[str, float] = {}
        # prompt_id -> GPU out-of-memory requeues so far; ids waiting to be requeued
        self._comfy_oom_retries: dict[str, int] = {}
        self._comfy_requeue_pending: set[str] = set()
        self._unlock_failures: dict[str, list[float]] = {}
        # Reference Cluster: subjects + their media; RefMod compiles queued on ComfyUI
        # (prompt_id -> {"subject_id", "create_node_id", "details", "workflow"}).
        self.cluster = ClusterService(store, self.state_dir, refmods_dir(self.state_dir), _make_media_thumbnail)
        self._refmod_jobs: dict[str, dict[str, Any]] = {}
        self.downloads = DownloadManager(
            pipeline=pipeline,
            state_dir=self.state_dir,
            broadcast=self.broadcast,
            token_lookup=self._get_hf_token,
        )

    def _get_hf_token(self) -> str | None:
        if not self.vault.is_unlocked:
            return None
        try:
            return self.store.get_secret("hf_token")
        except VaultError:
            return None

    def _hf_token_status(self) -> dict[str, Any]:
        if not self.vault.is_unlocked:
            return {"configured": False, "hint": "", "vault_locked": True}
        try:
            st = self.store.has_secret("hf_token")
            st["vault_locked"] = False
            return st
        except VaultError:
            return {"configured": False, "hint": "", "vault_locked": True}

    def _mint_stream_session(self) -> tuple[str, str]:
        sid = secrets.token_urlsafe(32)
        token = secrets.token_urlsafe(32)
        self._sessions[sid] = {"token": token, "created_at": time.time()}
        if len(self._sessions) > 16:
            oldest = sorted(self._sessions.items(), key=lambda kv: kv[1]["created_at"])[0][0]
            self._sessions.pop(oldest, None)
        return sid, token

    @staticmethod
    def _set_session_cookie(resp: web.StreamResponse, sid: str) -> None:
        resp.set_cookie(
            SESSION_COOKIE,
            sid,
            httponly=True,
            samesite="Strict",
            path="/",
        )

    def _validate_origin(self, request: web.Request) -> bool:
        sfs = (request.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sfs and sfs not in ("same-origin", "none"):
            return False
        origin = (request.headers.get("Origin") or "").strip()
        if origin:
            port = self.pipeline.config.port
            allowed = {
                f"http://127.0.0.1:{port}",
                f"http://localhost:{port}",
                f"{request.scheme}://{request.host}",
            }
            if origin not in allowed:
                return False
        return True

    def _check_stream_access(
        self,
        request: web.Request,
        *,
        require_token_header: bool = True,
        require_unlocked: bool = True,
    ) -> web.Response | None:
        if not self._validate_origin(request):
            return web.json_response({"error": "Cross-origin access denied"}, status=403)
        sid = request.cookies.get(SESSION_COOKIE, "")
        sess = self._sessions.get(sid) if sid else None
        if not sess:
            return web.json_response(
                {"error": "Chat access restricted to active keystone chat stream session"},
                status=403,
            )
        if require_token_header:
            hdr_tok = request.headers.get(STREAM_TOKEN_HEADER, "")
            if not hdr_tok or not secrets.compare_digest(hdr_tok, sess["token"]):
                return web.json_response(
                    {"error": "Missing or invalid stream session token"},
                    status=403,
                )
        if self.vault.check_idle_lock():
            LOGGER.info("[vault] Auto-locked after 30 minutes of inactivity")
        if require_unlocked and not self.vault.is_unlocked:
            return web.json_response(
                {"error": "Vault is locked", "vault": self.vault.status()},
                status=423,
            )
        return None

    def _ensure_timing(self, pid: str) -> dict[str, Any]:
        return self._job_timing.setdefault(
            pid,
            {"started_at": time.monotonic(), "last_step": 0, "last_step_at": None, "step_times": [], "last_node": ""},
        )

    def _log_comfy_step(self, pid: str, step: int, total: int) -> None:
        if not pid or step <= 0 or total <= 0:
            return
        t = self._ensure_timing(pid)
        if step <= int(t["last_step"]):
            return
        now = time.monotonic()
        prev_t = t["last_step_at"] if t["last_step_at"] is not None else t["started_at"]
        step_dt = max(0.01, now - prev_t)
        delta_steps = max(1, step - int(t["last_step"]))
        t["step_times"].append(step_dt / delta_steps)
        t["last_step"] = step
        t["last_step_at"] = now
        avg = sum(t["step_times"]) / len(t["step_times"])
        elapsed = now - t["started_at"]
        eta = avg * max(0, total - step)
        pct = int(round((step / total) * 100))
        bar = _progress_bar(step, total)
        LOGGER.info(
            "[comfy] [%s] Step %d/%d (%d%%) [%s] | %.1fs/step | elapsed %s | ETA %s",
            pid[:8],
            step,
            total,
            pct,
            bar,
            avg,
            _fmt_duration(elapsed),
            _fmt_duration(eta),
        )

    async def broadcast(self, payload: dict[str, Any]) -> None:
        if not self._ws_clients:
            return
        text = json.dumps(payload)
        dead: list[web.WebSocketResponse] = []
        for ws in list(self._ws_clients):
            try:
                await ws.send_str(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._ws_clients.discard(ws)

    async def on_comfy_event(self, event: dict[str, Any]) -> None:
        ev_type = event.get("type")
        data = event.get("data") or {}
        prompt_id = data.get("prompt_id") or self._last_prompt_id
        if prompt_id and str(prompt_id) in self._job_timing:
            self._job_timing[str(prompt_id)]["last_event_at"] = time.monotonic()

        refmod_pid = str(data.get("prompt_id") or "")
        if refmod_pid and refmod_pid in self._refmod_jobs:
            await self._on_refmod_event(str(ev_type or ""), data, refmod_pid)
            return

        if ev_type == "comfy_ws_status":
            if event.get("connected"):
                LOGGER.info("[comfy] WebSocket connected (%s)", self.pipeline.config.comfy.direct_url)
            else:
                LOGGER.info("[comfy] WebSocket disconnected — reconnecting...")
            return

        if ev_type == "execution_start" and data.get("prompt_id"):
            self._last_prompt_id = str(data["prompt_id"])
            self._job_timing[self._last_prompt_id] = {
                "started_at": time.monotonic(),
                "last_step": 0,
                "last_step_at": None,
                "step_times": [],
                "last_node": "",
            }
            LOGGER.info("[comfy] [%s] Execution started", self._last_prompt_id[:8])
            try:
                job = self.store.update_job_by_prompt_id(self._last_prompt_id, status="running")
            except VaultLockedError:
                job = None
            await self.broadcast({"type": "job_update", "job": job})

        elif ev_type == "executing":
            node_id = data.get("node")
            pid = str(data.get("prompt_id") or prompt_id or "")
            if pid and node_id:
                node_str = str(node_id)
                t = self._ensure_timing(pid)
                if t["last_node"] != node_str:
                    t["last_node"] = node_str
                    try:
                        job = self.store.get_job_by_prompt_id(pid)
                    except VaultLockedError:
                        job = None
                    label = node_str
                    if job and isinstance(job.get("workflow"), dict):
                        nspec = job["workflow"].get(node_str)
                        if isinstance(nspec, dict):
                            title = (nspec.get("_meta") or {}).get("title")
                            ctype = nspec.get("class_type") or ""
                            label = f"{title} ({ctype})" if (title and ctype and title != ctype) else (title or ctype or node_str)
                    t["last_node_label"] = label
                    LOGGER.info("[comfy] [%s] Node %s: %s", pid[:8], node_str, label)

        elif ev_type == "progress":
            val = int(data.get("value") or 0)
            mx = int(data.get("max") or 0)
            if prompt_id:
                try:
                    existing = self.store.get_job_by_prompt_id(prompt_id)
                except VaultLockedError:
                    existing = None
                if existing and existing.get("status") in ("done", "cancelled", "error"):
                    return
                self._log_comfy_step(str(prompt_id), val, mx)
                try:
                    job = self.store.update_job_by_prompt_id(prompt_id, status="running", step=val, total_steps=mx)
                except VaultLockedError:
                    job = None
                await self.broadcast({"type": "job_progress", "prompt_id": prompt_id, "step": val, "total": mx, "job": job})

        elif ev_type in ("keystone_live_preview", "minimax_h3_preview"):
            pid = str(data.get("prompt_id") or prompt_id or "")
            try:
                job = self.store.get_job_by_prompt_id(pid) if pid else None
            except VaultLockedError:
                job = None
            if job and job.get("status") in ("done", "cancelled", "error"):
                return
            if pid and data.get("step") is not None:
                step_i = int(data.get("step") or 0)
                total_i = int(data.get("total") or (job["total_steps"] if job else 0))
                self._log_comfy_step(pid, step_i, total_i)
                try:
                    job = self.store.update_job_by_prompt_id(
                        pid,
                        status="running",
                        step=step_i,
                        total_steps=total_i,
                    )
                except VaultLockedError:
                    pass
            enriched = dict(data)
            enriched.setdefault("source", "keystone_taehv")
            enriched.setdefault("modality", "video")
            await self.broadcast(
                {
                    "type": "live_preview",
                    "prompt_id": pid,
                    "job_id": job["id"] if job else "",
                    "message_id": job["message_id"] if job else "",
                    "conversation_id": job["conversation_id"] if job else "",
                    "payload": enriched,
                }
            )

        elif ev_type == "latent_preview_fallback":
            pid = str(prompt_id or "")
            try:
                job = self.store.get_job_by_prompt_id(pid) if pid else None
            except VaultLockedError:
                job = None
            if job and job.get("status") in ("done", "cancelled", "error"):
                return
            is_native_image = bool(
                job
                and (
                    str(job.get("mode") or "").upper().startswith(("KREA2", "H3_IMG", "MOSS"))
                    or (job.get("meta") or {}).get("modality") == "image"
                    or (job.get("meta") or {}).get("adapter") in ("krea2_turbo_kredit", "minimax_h3_image", "moss_image")
                )
            )
            cfg = self.pipeline.config
            if is_native_image:
                if not getattr(cfg.krea2, "native_preview_enabled", True) or str(getattr(cfg.krea2, "native_preview_method", "auto")) == "none":
                    return
                enriched = dict(data)
                enriched["source"] = "comfy_native"
                enriched["modality"] = "image"
                if job:
                    if enriched.get("step") is None and job.get("step") is not None:
                        enriched["step"] = int(job["step"])
                    if enriched.get("total") is None and job.get("total_steps") is not None:
                        enriched["total"] = int(job["total_steps"])
            else:
                # MiniMax H3 uses KeystoneLivePreview (TAEHV 24fps); avoid overwriting video preview with static fallback frames
                if getattr(cfg.live_preview, "enabled", True):
                    return
                enriched = dict(data)
                enriched.setdefault("source", "latent_fallback")
                enriched.setdefault("modality", "video")
            await self.broadcast(
                {
                    "type": "live_preview",
                    "prompt_id": pid,
                    "job_id": job["id"] if job else "",
                    "message_id": job["message_id"] if job else "",
                    "conversation_id": job["conversation_id"] if job else "",
                    "payload": enriched,
                }
            )

        elif ev_type == "executed":
            pid = str(data.get("prompt_id") or prompt_id or "")
            node_id = str(data.get("node") or "")
            output = data.get("output") or {}
            if not pid:
                return
            try:
                job = self.store.get_job_by_prompt_id(pid)
            except VaultLockedError:
                job = None
            if job and job.get("status") == "cancelled":
                return
            save_node_id = str((job.get("meta") or {}).get("save_node_id") or "") if job else ""
            if save_node_id and node_id and node_id != save_node_id:
                return
            files = self._extract_output_files(output)
            if files:
                t = self._job_timing.pop(pid, None)
                el = _fmt_duration(time.monotonic() - t["started_at"]) if t else "?"
                names = ", ".join(f["rel_path"] for f in files)
                LOGGER.info("[comfy] [%s] Done in %s -> %s", pid[:8], el, names)
                try:
                    job = self.store.update_job_by_prompt_id(
                        pid,
                        status="done",
                        outputs=files,
                        finished_at=time.time(),
                    )
                except VaultLockedError:
                    job = None
                await self.broadcast({"type": "job_done", "prompt_id": pid, "job": job, "outputs": files})
                self._after_render_prefetch()

        elif ev_type == "execution_success":
            pid = str(data.get("prompt_id") or prompt_id or "")
            self._comfy_oom_retries.pop(pid, None)
            if pid:
                try:
                    job = self.store.get_job_by_prompt_id(pid)
                except VaultLockedError:
                    job = None
                if job and job["status"] != "cancelled" and (job["status"] != "done" or not job.get("outputs")):
                    # Fetch outputs from /history if executed event didn't carry them
                    hist = await self.pipeline.comfy.get_history(pid)
                    save_node_id = (job.get("meta") or {}).get("save_node_id")
                    files = self._extract_history_outputs(hist.get(pid, {}), save_node_id=save_node_id)
                    t = self._job_timing.pop(pid, None)
                    el = _fmt_duration(time.monotonic() - t["started_at"]) if t else "?"
                    out_list = files or job["outputs"]
                    names = ", ".join(f.get("rel_path", f.get("filename", "")) for f in out_list) or "(no files)"
                    LOGGER.info("[comfy] [%s] Done in %s -> %s", pid[:8], el, names)
                    try:
                        job = self.store.update_job_by_prompt_id(
                            pid,
                            status="done",
                            outputs=out_list,
                            finished_at=time.time(),
                        )
                    except VaultLockedError:
                        pass
                    await self.broadcast({"type": "job_done", "prompt_id": pid, "job": job, "outputs": job["outputs"] if job else []})
                    self._after_render_prefetch()
                else:
                    self._job_timing.pop(pid, None)
                await self.pipeline.comfy.delete_history(pid)

        elif ev_type in ("execution_error", "execution_interrupted"):
            pid = str(data.get("prompt_id") or prompt_id or "")
            is_cancel = ev_type == "execution_interrupted"
            err = "Stopped by user" if is_cancel else str(data.get("exception_message") or ev_type)
            status = "cancelled" if is_cancel else "error"
            if pid and not is_cancel and self._is_comfy_gpu_oom(data):
                attempt = self._comfy_oom_retries.get(pid, 0) + 1
                if attempt <= self.COMFY_OOM_RETRIES:
                    self._comfy_oom_retries[pid] = attempt
                    self._comfy_requeue_pending.add(pid)
                    LOGGER.warning(
                        "[comfy] [%s] Out of GPU memory; queueing it again (%d/%d) once other apps' VRAM settles",
                        pid[:8], attempt, self.COMFY_OOM_RETRIES,
                    )
                    self._job_timing.pop(pid, None)
                    self._job_missing_since.pop(pid, None)
                    # Back to "queued" now, so a Stop pressed during the wait cancels it.
                    try:
                        job = self.store.update_job_by_prompt_id(pid, status="queued", step=0)
                    except VaultLockedError:
                        job = None
                    if job:
                        await self.broadcast({"type": "job_progress", "prompt_id": pid, "job": job})
                    t = asyncio.create_task(self._requeue_comfy_after_oom(pid, attempt))
                    self._bg_tasks.add(t)
                    t.add_done_callback(self._bg_tasks.discard)
                    return
            self._comfy_oom_retries.pop(pid, None)
            if pid:
                self._job_timing.pop(pid, None)
                LOGGER.warning("[comfy] [%s] %s", pid[:8], status.upper())
                try:
                    job = self.store.update_job_by_prompt_id(pid, status=status, error=err, finished_at=time.time())
                except VaultLockedError:
                    job = None
                await self.pipeline.comfy.delete_history(pid)
                out_type = "job_cancelled" if is_cancel else "job_error"
                await self.broadcast({"type": out_type, "prompt_id": pid, "job": job, "error": err})

    @staticmethod
    def _refmod_details(text_output: Any) -> dict[str, Any] | None:
        """Parse Keystone Create RefMod's ui text (a JSON details string)."""
        items = text_output if isinstance(text_output, list) else [text_output]
        for item in items:
            try:
                parsed = json.loads(str(item))
            except (TypeError, ValueError):
                continue
            if isinstance(parsed, dict) and parsed.get("name"):
                return parsed
        return None

    async def _on_refmod_event(self, ev_type: str, data: dict[str, Any], pid: str) -> None:
        job = self._refmod_jobs.get(pid) or {}
        sid = str(job.get("subject_id") or "")
        if ev_type == "execution_start":
            LOGGER.info("[refmod] [%s] Compiling RefMod for %s", pid[:8], sid)
            await self.broadcast({"type": "refmod_progress", "subject_id": sid, "stage": "running"})
        elif ev_type == "executing" and data.get("node"):
            spec = (job.get("workflow") or {}).get(str(data["node"])) or {}
            title = (spec.get("_meta") or {}).get("title") or spec.get("class_type") or str(data["node"])
            await self.broadcast({"type": "refmod_progress", "subject_id": sid, "stage": "running", "node": title})
        elif ev_type == "progress":
            await self.broadcast({"type": "refmod_progress", "subject_id": sid, "stage": "running",
                                  "step": int(data.get("value") or 0), "total": int(data.get("max") or 0)})
        elif ev_type == "executed":
            if str(data.get("node") or "") == str(job.get("create_node_id") or ""):
                job["details"] = self._refmod_details((data.get("output") or {}).get("text"))
        elif ev_type in ("execution_success", "execution_error", "execution_interrupted"):
            details, err = job.get("details"), ""
            if ev_type == "execution_success" and details is None:
                try:
                    hist = await self.pipeline.comfy.get_history(pid)
                    outs = ((hist.get(pid) or {}).get("outputs") or {}).get(str(job.get("create_node_id") or "")) or {}
                    details = self._refmod_details(outs.get("text"))
                except Exception as exc:  # the file check below still decides
                    LOGGER.warning("[refmod] [%s] history lookup failed: %s", pid[:8], exc)
            elif ev_type == "execution_interrupted":
                err = "Stopped by user"
            elif ev_type == "execution_error":
                err = str(data.get("exception_message") or "RefMod compile failed").strip()
            self._refmod_jobs.pop(pid, None)
            removed = False
            try:
                if job.get("discard") or not self.store.get_subject(sid):
                    # The RefMod was removed (or the subject deleted) while it compiled.
                    removed = True
                    self.cluster.discard_refmod_files(sid, details)
                    subject = self.store.get_subject(sid)
                else:
                    subject = self.cluster.finish_compile(sid, details, err)
            except VaultLockedError:
                subject = None  # resolved on the next cluster listing (recover_interrupted)
            try:
                await self.pipeline.comfy.delete_history(pid)
            except Exception:
                pass
            state = ((subject or {}).get("refmod") or {}).get("status", "error")
            LOGGER.info("[refmod] [%s] %s -> %s%s", pid[:8], sid, state, f" ({err})" if err else "")
            if err or removed or (subject is not None and state != "ready"):
                why = (err or ((subject or {}).get("refmod") or {}).get("error")
                       or ("the subject or its RefMod was removed while it compiled" if removed else "the compile failed"))
                await self._fail_refmod_dependents(job, str((subject or {}).get("handle") or sid), why)
            await self.broadcast({
                "type": "cluster_update",
                "subject": self.cluster.public(subject) if subject else None,
                "subject_id": sid,
                "error": ((subject or {}).get("refmod") or {}).get("error") or err,
            })

    # A render that runs out of GPU memory (other apps grew mid-render) is queued again
    # under the same prompt id: ComfyUI already unloaded its models, reuses the outputs of
    # the nodes that finished, and DynamicVRAM re-plans against what is free now.
    COMFY_OOM_RETRIES = 2
    COMFY_OOM_RETRY_DELAY_S = 3.0

    @staticmethod
    def _is_comfy_gpu_oom(data: dict[str, Any]) -> bool:
        if "outofmemory" in str(data.get("exception_type") or "").lower().replace("_", ""):
            return True
        return is_gpu_oom_error(str(data.get("exception_message") or ""))

    async def _requeue_comfy_after_oom(self, pid: str, attempt: int) -> None:
        try:
            await self.pipeline.comfy.delete_history(pid)
            await asyncio.sleep(self.COMFY_OOM_RETRY_DELAY_S * attempt)
            try:
                job = self.store.get_job_by_prompt_id(pid)
            except VaultLockedError:
                job = None
            if not job or job.get("status") != "queued":  # stopped by the user meanwhile
                self._comfy_oom_retries.pop(pid, None)
                return
            graph = job.get("workflow")
            if not isinstance(graph, dict) or not graph:
                raise RuntimeError("the job has no stored workflow")
            await self.pipeline.requeue_workflow(graph, prompt_id=pid)
            self._job_missing_since.pop(pid, None)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._comfy_oom_retries.pop(pid, None)
            err = f"Out of GPU memory, and queueing the render again failed: {exc}"
            LOGGER.warning("[comfy] [%s] %s", pid[:8], err)
            try:
                job = self.store.update_job_by_prompt_id(pid, status="error", error=err, finished_at=time.time())
            except VaultLockedError:
                job = None
            await self.broadcast({"type": "job_error", "prompt_id": pid, "job": job, "error": err})
        finally:
            self._comfy_requeue_pending.discard(pid)

    def _after_render_prefetch(self) -> None:
        """A finished render is usually followed by a chat turn: warm the GGUF now."""
        try:
            prefetch = getattr(self.pipeline, "prefetch_llm_weights", None)
            if callable(prefetch):
                prefetch()
        except Exception as exc:  # best-effort; never affects job bookkeeping
            LOGGER.debug("LLM prefetch skipped: %s", exc)

    @staticmethod
    def _extract_output_files(output: dict[str, Any]) -> list[dict[str, Any]]:
        files: list[dict[str, Any]] = []
        for bucket in ("videos", "gifs", "images"):
            for item in output.get(bucket) or []:
                if not isinstance(item, dict):
                    continue
                folder_type = str(item.get("type") or "output").strip().lower()
                if folder_type != "output":
                    continue
                fname = item.get("filename")
                if not fname:
                    continue
                sub = (item.get("subfolder") or "").strip("/")
                rel = f"{sub}/{fname}" if sub else fname
                files.append(
                    {
                        "filename": fname,
                        "subfolder": sub,
                        "rel_path": rel,
                        "url": f"/api/outputs/{rel}",
                        "kind": "video" if fname.lower().endswith((".mp4", ".webm", ".mkv", ".mov")) else "image",
                    }
                )
        return files

    def _extract_history_outputs(self, entry: dict[str, Any], save_node_id: str | None = None) -> list[dict[str, Any]]:
        outputs_map = entry.get("outputs") or {}
        if save_node_id and str(save_node_id) in outputs_map:
            preferred = self._extract_output_files(outputs_map[str(save_node_id)])
            if preferred:
                return preferred
        out: list[dict[str, Any]] = []
        for node_out in outputs_map.values():
            out.extend(self._extract_output_files(node_out))
        return out

    # ---------- ComfyUI job watchdog ----------
    # A ComfyUI that dies or wedges mid-job (crash, kernel fault, killed process) never
    # sends execution_error, which used to leave the job "running" and the chat waiting
    # forever. These limits turn that into a visible job error.
    WATCHDOG_POLL_S = 5.0
    WATCHDOG_UNREACHABLE_S = 45.0   # ComfyUI not answering /queue at all
    WATCHDOG_MISSING_S = 20.0       # job absent from queue and history (ComfyUI restarted)
    WATCHDOG_STALL_S = 900.0        # alive but no event for this job (very slow loads fit)

    def _active_comfy_jobs(self) -> list[dict[str, Any]]:
        try:
            jobs = self.store.list_jobs(limit=50)
        except Exception:
            return []
        return [j for j in jobs if j.get("status") in ("queued", "running") and j.get("prompt_id")]

    async def _fail_comfy_job(self, pid: str, err: str) -> None:
        self._job_timing.pop(pid, None)
        self._job_missing_since.pop(pid, None)
        LOGGER.warning("[comfy] [%s] ERROR (watchdog): %s", pid[:8], err)
        try:
            job = self.store.update_job_by_prompt_id(pid, status="error", error=err, finished_at=time.time())
        except VaultLockedError:
            job = None
        await self.broadcast({"type": "job_error", "prompt_id": pid, "job": job, "error": err})

    async def _watchdog_tick(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        active = self._active_comfy_jobs()
        if not active:
            self._comfy_unreachable_since = None
            self._job_missing_since.clear()
            return
        comfy = self.pipeline.comfy
        queue = await comfy.get_queue_strict()
        if queue is None:
            if self._comfy_unreachable_since is None:
                self._comfy_unreachable_since = now
                LOGGER.warning("[comfy] Not responding with %d job(s) active; waiting %ds before failing them",
                               len(active), int(self.WATCHDOG_UNREACHABLE_S))
            elif now - self._comfy_unreachable_since >= self.WATCHDOG_UNREACHABLE_S:
                for job in active:
                    pid = str(job["prompt_id"])
                    t = self._job_timing.get(pid) or {}
                    node = t.get("last_node_label") or t.get("last_node") or ""
                    await self._fail_comfy_job(
                        pid,
                        "ComfyUI stopped responding"
                        + (f" during {node}" if node else "")
                        + f" (no answer for {int(now - self._comfy_unreachable_since)}s: the process crashed, "
                        "was killed, or is stuck). See logs/comfyui.log and the system journal; "
                        "restart the stack if it does not come back.",
                    )
                self._comfy_unreachable_since = None
            return
        self._comfy_unreachable_since = None
        in_queue: set[str] = set()
        for key in ("queue_running", "queue_pending"):
            for item in queue.get(key) or []:
                if isinstance(item, (list, tuple)) and len(item) > 1:
                    in_queue.add(str(item[1]))
        for job in active:
            pid = str(job["prompt_id"])
            if pid in in_queue or pid in self._comfy_requeue_pending:
                self._job_missing_since.pop(pid, None)
                timing = self._job_timing.get(pid)
                if job.get("status") == "running" and timing:
                    last = timing.get("last_event_at")
                    if last is None:
                        last = timing.get("started_at", now)
                    if now - last >= self.WATCHDOG_STALL_S:
                        node = timing.get("last_node_label") or timing.get("last_node") or "unknown node"
                        await comfy.interrupt()
                        await self._fail_comfy_job(
                            pid, f"ComfyUI made no progress for {int(now - last)}s at {node}; interrupted.")
                continue
            first = self._job_missing_since.setdefault(pid, now)
            if now - first < self.WATCHDOG_MISSING_S:
                continue
            try:
                hist = await comfy.get_history(pid)
            except Exception:
                hist = {}
            entry = (hist or {}).get(pid)
            if entry:
                # Finished but the WS event was missed: finalize through the normal path.
                self._job_missing_since.pop(pid, None)
                status = (entry.get("status") or {}).get("status_str")
                if status == "error":
                    await self.on_comfy_event({"type": "execution_error",
                                               "data": {"prompt_id": pid, "exception_message": "ComfyUI reported an error (see logs/comfyui.log)"}})
                else:
                    await self.on_comfy_event({"type": "execution_success", "data": {"prompt_id": pid}})
            else:
                await self._fail_comfy_job(
                    pid, "ComfyUI lost this job (it restarted or its queue was cleared). Queue it again.")

    async def _watchdog_loop(self) -> None:
        while True:
            try:
                await self._watchdog_tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOGGER.debug("Job watchdog error: %s", exc)
            await asyncio.sleep(self.WATCHDOG_POLL_S)

    async def _telemetry_loop(self) -> None:
        while True:
            try:
                if self._ws_clients:
                    t = await self.pipeline.telemetry()
                    await self.broadcast({"type": "telemetry", "data": t})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOGGER.debug("Telemetry poll error: %s", exc)
            await asyncio.sleep(1.5)

    # ---------- HTTP Handlers ----------

    async def handle_index(self, request: web.Request) -> web.StreamResponse:
        sid, token = self._mint_stream_session()
        html = (
            (WEB_DIR / "index.html")
            .read_text(encoding="utf-8")
            .replace("__KEYSTONE_STREAM_TOKEN__", token)
            .replace("__KEYSTONE_ASSET_V__", _web_asset_version())
        )
        resp = web.Response(
            text=html,
            content_type="text/html",
            headers={
                "Cache-Control": "no-store",
                "X-Frame-Options": "SAMEORIGIN",
                "Content-Security-Policy": CSP_POLICY,
            },
        )
        self._set_session_cookie(resp, sid)
        return resp

    async def handle_vault_status(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request, require_token_header=True, require_unlocked=False)
        if denied:
            return denied
        return web.json_response(self.vault.status())

    async def handle_vault_lock(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request, require_token_header=True, require_unlocked=False)
        if denied:
            return denied
        self.vault.lock()
        self._sessions.clear()
        sid, token = self._mint_stream_session()
        LOGGER.info("[vault] Locked (in-memory DEK zeroed, active stream sessions revoked)")
        resp = web.json_response({"ok": True, "vault": self.vault.status(), "stream_token": token})
        self._set_session_cookie(resp, sid)
        return resp

    async def handle_vault_unlock(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request, require_token_header=True, require_unlocked=False)
        if denied:
            return denied
        sid = request.cookies.get(SESSION_COOKIE, "") or "anon"
        now = time.time()
        attempts = [t for t in self._unlock_failures.get(sid, []) if now - t < 300]
        if len(attempts) >= 5:
            retry_after = int(300 - (now - attempts[0]))
            return web.json_response(
                {"ok": False, "error": "Too many unlock attempts. Try again later.", "vault": self.vault.status()},
                status=429,
                headers={"Retry-After": str(max(1, retry_after))},
            )
        try:
            self.vault.unlock_or_init()
            migrated = self.store.migrate_plaintext_to_encrypted()
            if migrated:
                LOGGER.info("[vault] Migrated %d legacy field(s) to AES-256-GCM", migrated)
        except VaultError as exc:
            attempts.append(now)
            self._unlock_failures[sid] = attempts
            return web.json_response({"ok": False, "error": str(exc), "vault": self.vault.status()}, status=503)
        self._unlock_failures.pop(sid, None)
        self._sessions.clear()
        sid2, token = self._mint_stream_session()
        LOGGER.info("[vault] Unlocked via Linux keyring")
        resp = web.json_response({"ok": True, "vault": self.vault.status(), "stream_token": token})
        self._set_session_cookie(resp, sid2)
        return resp

    async def handle_vault_rotate(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request, require_token_header=True, require_unlocked=True)
        if denied:
            return denied
        try:
            new_id = self.vault.rotate_dek()
            reencrypted = self.store.reencrypt_all()
        except VaultError as exc:
            return web.json_response({"ok": False, "error": str(exc), "vault": self.vault.status()}, status=503)
        LOGGER.info("[vault] DEK rotated (dek_id=%s, reencrypted_fields=%d)", new_id, reencrypted)
        return web.json_response({
            "ok": True,
            "dek_id": new_id,
            "reencrypted_fields": reencrypted,
            "vault": self.vault.status(),
        })

    async def handle_bootstrap(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request, require_token_header=True, require_unlocked=False)
        if denied:
            return denied
        data = await self.pipeline.bootstrap()
        data["hardware_profiles"] = HARDWARE_PROFILES
        data["generation_presets"] = GENERATION_PRESETS
        data["sampler_scheduler_catalog"] = SAMPLER_SCHEDULER_CATALOG
        data["vault"] = self.vault.status()
        data["hf_token"] = self._hf_token_status()
        data["downloads"] = self.downloads.list_jobs()
        data["comfy_launch"] = resolve_comfy_launch_flags(self.pipeline.config)
        cfg_p = Path(self.pipeline.config.config_path).expanduser().resolve()
        state_p = Path(self.pipeline.config.state_dir).expanduser().resolve()
        data["paths"] = {
            "output_dir": str(self.output_root),
            "config_path": str(cfg_p),
            "config_dir": str(cfg_p.parent),
            "state_dir": str(state_p),
        }
        if self.vault.is_unlocked:
            data["conversations"] = self.store.list_conversations()
            data["jobs"] = self.store.list_jobs(limit=50)
        else:
            data["conversations"] = []
            data["jobs"] = []
        return web.json_response(data)

    async def handle_list_conversations(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request)
        if denied:
            return denied
        q = request.query.get("q", "")
        return web.json_response({"conversations": self.store.list_conversations(q)})

    async def handle_create_conversation(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request)
        if denied:
            return denied
        body = await request.json() if request.can_read_body else {}
        cfg = self.pipeline.config
        conv = self.store.create_conversation(
            title=str(body.get("title") or "New chat"),
            preset=str(body.get("preset") or cfg.generation.prompt_preset or "auto_official"),
            h3_mode=str(body.get("h3_mode") or cfg.generation.mode or "REF2VA"),
            unet_name=str(body.get("unet_name") or cfg.comfy.default_unet),
            attention_preset=str(body.get("attention_preset") or cfg.attention.preset),
            cache_preset=str(body.get("cache_preset") or cfg.attention.cache_preset),
            ref_attachments=list(body.get("ref_attachments") or []),
        )
        return web.json_response(conv, status=201)

    async def handle_update_conversation(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request)
        if denied:
            return denied
        cid = request.match_info["id"]
        body = await request.json()
        conv = self.store.update_conversation(cid, **body)
        if not conv:
            return web.json_response({"error": "Not found"}, status=404)
        return web.json_response(conv)

    async def handle_delete_conversation(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request)
        if denied:
            return denied
        cid = request.match_info["id"]
        ok = self.store.delete_conversation(cid)
        return web.json_response({"deleted": ok}, status=200 if ok else 404)

    async def handle_get_messages(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request)
        if denied:
            return denied
        cid = request.match_info["id"]
        msgs = self.store.list_messages(cid)
        jobs = self.store.list_jobs(conversation_id=cid, limit=100)
        return web.json_response({"messages": msgs, "jobs": jobs})

    async def handle_update_message(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request)
        if denied:
            return denied
        mid = request.match_info["id"]
        body = await request.json()
        msg = self.store.update_message(mid, content=body.get("content"), h3_meta=body.get("h3_meta"))
        if not msg:
            return web.json_response({"error": "Not found"}, status=404)
        return web.json_response(msg)

    async def handle_delete_message(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request)
        if denied:
            return denied
        mid = request.match_info["id"]
        ok = self.store.delete_message(mid)
        return web.json_response({"deleted": ok}, status=200 if ok else 404)

    async def handle_branch_message(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request)
        if denied:
            return denied
        mid = request.match_info["id"]
        new_conv = self.store.branch_from_message(mid)
        if not new_conv:
            return web.json_response({"error": "Message not found"}, status=404)
        return web.json_response(new_conv, status=201)

    async def handle_media_upload(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request)
        if denied:
            return denied
        reader = await request.multipart()
        uploaded: list[dict[str, Any]] = []
        while True:
            field = await reader.next()
            if field is None:
                break
            if field.name != "file":
                continue
            orig_name = Path(field.filename or f"upload_{uuid.uuid4().hex[:6]}").name
            safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in orig_name)
            ext = Path(safe).suffix.lower()
            if ext in (".mp4", ".webm", ".mkv", ".mov", ".avi"):
                kind = "video"
            elif ext in (".wav", ".mp3", ".flac", ".ogg", ".m4a"):
                kind = "audio"
            else:
                kind = "image"
            mime = mimetypes.guess_type(safe)[0] or (
                "video/mp4" if kind == "video" else ("audio/wav" if kind == "audio" else "image/jpeg")
            )
            aid = f"att_{uuid.uuid4().hex[:12]}"
            dest = (self.media_dir / f"{aid}_{safe}").resolve()
            if not dest.is_relative_to(self.media_dir):
                return web.json_response({"error": "Invalid filename"}, status=400)
            with open(dest, "wb") as f:
                while True:
                    chunk = await field.read_chunk(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            thumb = (self.thumb_dir / f"{aid}.jpg").resolve()
            loop = asyncio.get_running_loop()
            w, h, dur = await loop.run_in_executor(None, _make_media_thumbnail, dest, thumb, kind)
            rec = self.store.save_attachment(
                {
                    "id": aid,
                    "filename": orig_name,
                    "kind": kind,
                    "mime": mime,
                    "path": str(dest),
                    "thumb_path": str(thumb) if thumb.is_file() else "",
                    "width": w,
                    "height": h,
                    "duration_s": round(dur, 2),
                }
            )
            rec["url"] = f"/api/media/{aid}"
            rec["thumb_url"] = f"/api/media/{aid}/thumb" if thumb.is_file() else f"/api/media/{aid}"
            uploaded.append(rec)
        return web.json_response({"attachments": uploaded})

    async def handle_stage_output_as_attachment(self, request: web.Request) -> web.Response:
        """Insert a finished ComfyUI output video/image back as a chat attachment (<Video 1>/<Picture 1>)."""
        denied = self._check_stream_access(request)
        if denied:
            return denied
        body = await request.json()
        rel = str(body.get("rel_path") or "").lstrip("/")
        src = (self.output_root / rel).resolve()
        if not src.is_relative_to(self.output_root) or not src.is_file():
            return web.json_response({"error": "Output file not found"}, status=404)
        ext = src.suffix.lower()
        kind = "video" if ext in (".mp4", ".webm", ".mkv", ".mov") else "image"
        mime = mimetypes.guess_type(src.name)[0] or ("video/mp4" if kind == "video" else "image/png")
        aid = f"att_{uuid.uuid4().hex[:12]}"
        dest = (self.media_dir / f"{aid}_{src.name}").resolve()
        shutil.copy2(src, dest)
        thumb = (self.thumb_dir / f"{aid}.jpg").resolve()
        loop = asyncio.get_running_loop()
        w, h, dur = await loop.run_in_executor(None, _make_media_thumbnail, dest, thumb, kind)
        rec = self.store.save_attachment(
            {
                "id": aid,
                "filename": src.name,
                "kind": kind,
                "mime": mime,
                "path": str(dest),
                "thumb_path": str(thumb) if thumb.is_file() else "",
                "width": w,
                "height": h,
                "duration_s": round(dur, 2),
            }
        )
        rec["url"] = f"/api/media/{aid}"
        rec["thumb_url"] = f"/api/media/{aid}/thumb" if thumb.is_file() else f"/api/media/{aid}"
        return web.json_response({"attachment": rec})

    async def handle_extract_last_frame(self, request: web.Request) -> web.Response:
        """Extract the final frame of a rendered video as a PNG image attachment for shot chaining."""
        denied = self._check_stream_access(request)
        if denied:
            return denied
        body = await request.json()
        rel = str(body.get("rel_path") or "").lstrip("/")
        if not rel:
            return web.json_response({"error": "rel_path is required"}, status=400)
        src = (self.output_root / rel).resolve()
        if not src.is_relative_to(self.output_root) or not src.is_file():
            return web.json_response({"error": "Output file not found"}, status=404)
        aid = f"att_{uuid.uuid4().hex[:12]}"
        out_name = f"{src.stem}_lastframe.png"
        dest = (self.media_dir / f"{aid}_{out_name}").resolve()
        thumb = (self.thumb_dir / f"{aid}.jpg").resolve()
        loop = asyncio.get_running_loop()
        try:
            w, h = await loop.run_in_executor(None, _extract_last_frame_png, src, dest)
            await loop.run_in_executor(None, _make_media_thumbnail, dest, thumb, "image")
        except Exception as exc:
            LOGGER.warning("Last-frame extraction failed for %s: %s", src.name, exc)
            return web.json_response({"error": f"Last-frame extraction failed: {exc}"}, status=422)
        rec = self.store.save_attachment(
            {
                "id": aid,
                "filename": out_name,
                "kind": "image",
                "mime": "image/png",
                "path": str(dest),
                "thumb_path": str(thumb) if thumb.is_file() else "",
                "width": w,
                "height": h,
                "duration_s": 0.0,
            }
        )
        rec["url"] = f"/api/media/{aid}"
        rec["thumb_url"] = f"/api/media/{aid}/thumb" if thumb.is_file() else f"/api/media/{aid}"
        return web.json_response({"attachment": rec})

    async def handle_concat_media(self, request: web.Request) -> web.Response:
        """Join rendered videos in order (each optionally trimmed to [in, out) seconds) into one MP4 in the
        output folder. Video-sequence joining and Timeline export both use this."""
        denied = self._check_stream_access(request)
        if denied:
            return denied
        try:
            body = await request.json()
        except ValueError:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        raw = body.get("clips") if isinstance(body, dict) else None
        if not isinstance(raw, list) or not 1 <= len(raw) <= 200:
            return web.json_response({"error": "clips must list 1 to 200 videos"}, status=400)
        clips: list[tuple[Path, float | None, float | None]] = []
        for item in raw:
            item = item if isinstance(item, dict) else {}
            rel = str(item.get("rel_path") or "").lstrip("/")
            src = (self.output_root / rel).resolve()
            if not rel or not src.is_relative_to(self.output_root) or not src.is_file() \
                    or src.suffix.lower() not in (".mp4", ".webm", ".mkv", ".mov"):
                return web.json_response({"error": f"Video not found: {rel or '(empty path)'}"}, status=404)
            try:
                t_in = None if item.get("in") is None else float(item["in"])
                t_out = None if item.get("out") is None else float(item["out"])
            except (TypeError, ValueError):
                return web.json_response({"error": f"in/out must be seconds for {rel}"}, status=400)
            clips.append((src, t_in, t_out))
        name = re.sub(r"[^a-z0-9_-]+", "", str(body.get("name") or "joined").lower())[:24] or "joined"
        dest = self.output_root / "video" / f"keystone_{name}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}.mp4"
        try:
            await asyncio.get_running_loop().run_in_executor(None, _concat_videos, clips, dest)
        except Exception as exc:
            LOGGER.warning("Joining %d clip(s) failed: %s", len(clips), exc)
            return web.json_response({"error": f"Joining failed: {exc}"}, status=422)
        rel = dest.relative_to(self.output_root).as_posix()
        return web.json_response(
            {"output": {"filename": dest.name, "subfolder": "video", "rel_path": rel, "url": f"/api/outputs/{rel}", "kind": "video"}}
        )

    def _timeline_path(self) -> Path:
        return Path(self.pipeline.config.state_dir).expanduser() / "timeline.json"

    async def handle_get_timeline(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request, require_unlocked=False)
        if denied:
            return denied
        try:
            project = json.loads(self._timeline_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            project = None
        return web.json_response({"project": project})

    async def handle_put_timeline(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request, require_unlocked=False)
        if denied:
            return denied
        try:
            body = await request.json()
        except ValueError:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        project = body.get("project") if isinstance(body, dict) else None
        if not isinstance(project, dict) or not isinstance(project.get("tracks"), list):
            return web.json_response({"error": "project with a tracks list is required"}, status=400)
        path = self._timeline_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(project), encoding="utf-8")
        os.replace(tmp, path)  # never leave a half-written project behind
        return web.json_response({"ok": True})

    async def handle_get_media(self, request: web.Request) -> web.StreamResponse:
        denied = self._check_stream_access(request, require_token_header=False, require_unlocked=True)
        if denied:
            return denied
        aid = request.match_info["id"]
        att = self.store.get_attachment(aid)
        if not att:
            return web.json_response({"error": "Not found"}, status=404)
        p = Path(att["path"]).resolve()
        if not p.is_relative_to(self.media_dir) or not p.is_file():
            return web.json_response({"error": "File missing"}, status=404)
        return web.FileResponse(p)

    async def handle_get_media_thumb(self, request: web.Request) -> web.StreamResponse:
        denied = self._check_stream_access(request, require_token_header=False, require_unlocked=True)
        if denied:
            return denied
        aid = request.match_info["id"]
        att = self.store.get_attachment(aid)
        if not att:
            return web.json_response({"error": "Not found"}, status=404)
        tp = Path(att["thumb_path"]).resolve() if att.get("thumb_path") else None
        if tp and tp.is_relative_to(self.thumb_dir) and tp.is_file():
            return web.FileResponse(tp)
        p = Path(att["path"]).resolve()
        if p.is_relative_to(self.media_dir) and p.is_file():
            return web.FileResponse(p)
        return web.json_response({"error": "Not found"}, status=404)

    async def handle_chat_stream(self, request: web.Request) -> web.StreamResponse:
        denied = self._check_stream_access(request)
        if denied:
            return denied
        body = await request.json()
        cfg = self.pipeline.config
        cid = str(body.get("conversation_id") or "")
        user_text = str(body.get("message") or "").strip()
        has_explicit_att_ids = "attachment_ids" in body and body.get("attachment_ids") is not None
        att_ids = list(body.get("attachment_ids") or []) if has_explicit_att_ids else []
        preset = str(body.get("preset") or cfg.generation.prompt_preset or "auto_official")
        raw_mode = str(body.get("mode") or cfg.generation.mode or "REF2VA").upper()
        modality = str(
            body.get("modality")
            or ("image" if raw_mode.startswith(("KREA2", "H3_IMG", "MOSS")) else cfg.active_modality)
            or "video"
        ).lower()
        img_adapter = "krea2_turbo_kredit"
        img_stack: dict[str, Any] | None = None
        if modality == "image":
            img_adapter, img_stack = self._resolve_image_adapter(body)
        edit_profile = str(body.get("edit_profile") or "identity_v2_restage")
        mode = raw_mode
        duration = round(max(0.5, min(150.0, float(body.get("duration") or cfg.generation.duration or 8.0))), 2)
        default_img_ar = (
            (img_stack or {}).get("defaults", {}).get("aspect_ratio")
            or (
                cfg.moss_image.aspect_ratio
                if img_adapter == "moss_image"
                else cfg.h3_image.aspect_ratio
                if img_adapter == "minimax_h3_image"
                else cfg.krea2.aspect_ratio
            )
            or "16:9"
        )
        aspect_ratio = str(body.get("aspect_ratio") or (default_img_ar if modality == "image" else cfg.generation.aspect_ratio) or "9:16")
        try:
            if modality == "image" and img_adapter == "moss_image":
                default_mp = cfg.moss_image.megapixels
                megapixels = round(max(0.25, min(4.0, float(body.get("megapixels") if body.get("megapixels") is not None else default_mp))), 2)
            elif modality == "image" and img_adapter == "minimax_h3_image":
                default_mp = cfg.h3_image.megapixels
                megapixels = round(max(0.5, min(16.0, float(body.get("megapixels") if body.get("megapixels") is not None else default_mp))), 2)
            else:
                default_mp = cfg.krea2.megapixels if modality == "image" else cfg.cf3090.megapixels
                megapixels = round(max(0.1, min(2.0, float(body.get("megapixels") if body.get("megapixels") is not None else default_mp))), 2)
        except (TypeError, ValueError, AttributeError):
            megapixels = 4.0 if (modality == "image" and img_adapter == "minimax_h3_image") else (1.0 if modality == "image" else 0.4)
        try:
            if modality == "image" and img_adapter == "moss_image":
                default_st = cfg.moss_image.steps
            elif modality == "image" and img_adapter == "minimax_h3_image":
                default_st = cfg.h3_image.steps
            else:
                default_st = cfg.krea2.steps if modality == "image" else cfg.generation.steps
            steps = max(1, min(50, int(body.get("steps") if body.get("steps") is not None else default_st)))
        except (TypeError, ValueError):
            steps = 8 if (modality == "image" and img_adapter == "moss_image") else 6 if (modality == "image" and img_adapter == "minimax_h3_image") else (8 if modality == "image" else 6)
        snap_raw = str(body.get("h3_snap_mode") or cfg.generation.h3_snap_mode or "nearest").lower()
        h3_snap = snap_raw if snap_raw in ("nearest", "down", "up") else "nearest"
        if snap_raw == "ceil":
            h3_snap = "up"
        elif snap_raw == "floor":
            h3_snap = "down"

        conv = self.store.get_conversation(cid) if cid else None
        if not conv:
            conv = self.store.create_conversation(
                title=(user_text[:48] or "Visual Prompt Session"),
                preset=preset,
                h3_mode=mode,
                unet_name=cfg.comfy.default_unet,
                attention_preset=cfg.attention.preset,
                cache_preset=cfg.attention.cache_preset,
            )
            cid = conv["id"]

        if has_explicit_att_ids:
            attachments = self.store.get_attachments(att_ids)
            for a in attachments:
                a["url"] = f"/api/media/{a['id']}"
                a["thumb_url"] = f"/api/media/{a['id']}/thumb"
            self.store.update_conversation(cid, ref_attachments=attachments)
        else:
            attachments = list(conv.get("ref_attachments") or [])
            for a in attachments:
                a.setdefault("url", f"/api/media/{a['id']}")
                a.setdefault("thumb_url", f"/api/media/{a['id']}/thumb")
        trims = body.get("attachment_trims") or {}
        if trims:
            attachments = apply_attachment_trims(attachments, trims)

        # Reference Cluster subjects (video only): the composer's picks, else the conversation's
        # current set, plus @handles typed in the message. The LLM sees their media.
        all_subjects: list[dict[str, Any]] = []
        explicit: list[dict[str, Any]] = []
        if modality == "video":
            all_subjects = self.store.list_subjects()
            if body.get("subject_ids") is not None:
                picked = [str(x) for x in body.get("subject_ids") or []]
            else:
                picked = [str(x) for x in conv.get("ref_subject_ids") or []]
            explicit = [s for s in resolve_subjects(all_subjects, picked, mentioned_handles(user_text)) if enabled_members(s)]

        if modality == "image":
            has_img_ref = any(a.get("kind") == "image" for a in attachments)
            if img_adapter == "minimax_h3_image":
                if not has_img_ref:
                    mode = "H3_IMG_T2I"
                elif mode in ("H3_IMG_I2I", "H3_IMG_REF"):
                    pass
                else:
                    mode = "H3_IMG_REF"
                if preset not in H3_IMAGE_PROMPT_PRESETS:
                    preset = "h3_img_auto"
            elif img_adapter == "moss_image":
                mode = "MOSS_T2I"
                if preset not in MOSS_IMAGE_PROMPT_PRESETS:
                    preset = "moss_auto"
            else:
                if has_img_ref and mode != "KREA2_T2I":
                    mode = "KREA2_EDIT"
                else:
                    mode = "KREA2_T2I"
                if preset not in KREA2_PROMPT_PRESETS:
                    preset = "krea2_auto"
        else:
            mode = _normalize_video_mode(mode)
            if mode not in _VIDEO_MODES:
                mode = "REF2VA" if attachments else "T2VA"
            elif attachments and mode == "T2VA":
                mode = "REF2VA"
            elif not attachments and mode in ("REF2VA", "I2VA", "L2VA"):
                mode = "T2VA"
            if explicit:
                mode = "REF2VA"  # saved subjects are references
            if preset in H3_IMAGE_PROMPT_PRESETS or preset in KREA2_PROMPT_PRESETS or preset in MOSS_IMAGE_PROMPT_PRESETS or preset not in PROMPT_PRESETS:
                preset = "auto_official"
        use_video_audio = bool(body.get("use_video_audio", cfg.generation.use_video_audio))
        soundtracks = 0
        plan = None
        if all_subjects:
            soundtracks = len(reference_audio_labels(attachments, use_video_audio)[0])
        if explicit:
            plan = plan_references(attachments, explicit, soundtrack_count=soundtracks)
        conv_update: dict[str, Any] = {"h3_mode": mode, "preset": preset}
        if modality == "video":
            conv_update["ref_subject_ids"] = [str(s["id"]) for s in explicit]
        self.store.update_conversation(cid, **conv_update)
        subject_text = self._subject_prompt_text(plan, all_subjects, explicit)

        # Smart sequence: the composer sends one turn per item; the writer gets the full brief,
        # the thread shows a short tag.
        llm_text = shown_text = user_text
        user_meta = self._subject_turn_meta(plan)
        seq = body.get("sequence")
        if isinstance(seq, dict) and user_text:
            try:
                seq_total = max(2, min(50, int(seq.get("total"))))
                seq_index = max(1, min(seq_total, int(seq.get("index"))))
            except (TypeError, ValueError):
                seq_total = 0
            if seq_total:
                noun = "image" if modality == "image" else "clip"
                # A chained video turn carries the previous clip's last frame as its last image.
                n_img = sum(1 for a in attachments if a.get("kind") == "image")
                frame = f"<Picture {n_img}>" if seq.get("continues") and modality == "video" and n_img else ""
                llm_text = sequence_turn_text(user_text, seq_index, seq_total, noun, frame)
                shown_text = f"[{noun.capitalize()} {seq_index}/{seq_total}] {user_text}"
                # The chat folds a run's turns into one turn by this; the tagged text stays for the LLM history.
                user_meta = {**(user_meta or {}), "sequence": {"index": seq_index, "total": seq_total, "noun": noun, "request": user_text}}

        history = self.store.list_messages(cid)
        user_msg = self.store.add_message(
            cid, "user", shown_text, attachments=attachments, h3_meta=user_meta,
        )
        if len(history) == 0 and user_text:
            self.store.update_conversation(cid, title=user_text[:52])

        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(request)

        async def send_sse(obj: dict[str, Any]) -> bool:
            try:
                await resp.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                return True
            except (ConnectionResetError, ConnectionError):
                return False

        cancel_ev = asyncio.Event()
        self._active_chat_cancel = cancel_ev
        if not await send_sse({"type": "user_message", "conversation_id": cid, "message": user_msg}):
            self._active_chat_cancel = None
            return resp

        LOGGER.info(
            "[llm] Chat | mode=%s preset=%s refs=%d subjects=%d dur=%gs ar=%s mp=%s steps=%s snap=%s keep_audio=%s",
            mode, preset, len(attachments), len(explicit), duration, aspect_ratio, megapixels, steps, h3_snap,
            use_video_audio,
        )
        llm_attachments = attachments  # subjects are known by name and notes, never by their media
        run_mode = mode
        reran = False
        pulled_before_rerun: list[str] = []
        try:
            while True:
                final_ev: dict[str, Any] | None = None
                async for ev in self.pipeline.enhance_prompt(
                    history=history,
                    user_text=llm_text,
                    attachments=llm_attachments,
                    preset=preset,
                    default_mode=run_mode,
                    default_duration=duration,
                    default_aspect_ratio=aspect_ratio,
                    default_megapixels=megapixels,
                    default_steps=steps,
                    default_snap=h3_snap,
                    use_video_audio=use_video_audio,
                    modality=modality,
                    edit_profile=edit_profile,
                    image_adapter=(img_adapter if modality == "image" else None),
                    subject_text=subject_text,
                    cancel_event=cancel_ev,
                ):
                    if ev["type"] == "done":
                        final_ev = ev
                    elif not await send_sse(ev):
                        cancel_ev.set()
                        break
                if final_ev is None:
                    break
                parsed = dict(final_ev["parsed"])
                pulled: list[dict[str, Any]] = []
                if all_subjects:
                    pulled = [
                        s for s in resolve_subjects(all_subjects, (), mentioned_handles(parsed.get("enhanced_prompt") or ""))
                        if s not in explicit and enabled_members(s)
                    ]
                if pulled and not reran and parsed.get("guide") != "ref":
                    # A Base-guide reply pulled saved subjects: write it again under the Ref guide
                    # (subject_definitions etc.), since the render uses their RefMods as references.
                    reran = True
                    explicit = explicit + pulled
                    pulled_before_rerun = [str(s.get("handle")) for s in pulled]
                    plan = plan_references(attachments, explicit, soundtrack_count=soundtracks)
                    run_mode = "REF2VA"
                    subject_text = self._subject_prompt_text(plan, all_subjects, explicit)
                    user_msg = self.store.update_message(user_msg["id"], h3_meta=self._subject_turn_meta(plan)) or user_msg
                    names = ", ".join(f"@{s.get('handle')}" for s in pulled)
                    LOGGER.info("[llm] Reply pulled %s from the Reference Cluster; rewriting for their RefMods", names)
                    if not await send_sse({
                        "type": "restart",
                        "message": f"Pulling {names} from the Reference Cluster; rewriting the prompt for their RefMods...",
                        "user_message": user_msg,
                    }):
                        cancel_ev.set()
                        break
                    continue
                if plan is not None or pulled:
                    # The chat prompt keeps @handles; /api/generate binds them to RefMod labels.
                    fin = finalize_prompt(
                        parsed.get("enhanced_prompt") or "", attachments, explicit, pulled,
                        soundtrack_count=soundtracks, expand=False,
                    )
                    parsed["enhanced_prompt"] = fin.text
                    if fin.plan.subjects:
                        parsed["mode"] = "REF2VA"
                        parsed["subjects"] = fin.plan.summaries()
                        parsed["subject_ids"] = fin.plan.subject_ids()
                    pulled_handles = pulled_before_rerun + [str(s.get("handle")) for s in fin.pulled]
                    if pulled_handles:
                        parsed["subjects_pulled"] = list(dict.fromkeys(pulled_handles))
                    self.store.update_conversation(cid, ref_subject_ids=fin.plan.subject_ids())
                a_msg = self.store.add_message(
                    cid,
                    "assistant",
                    final_ev["content"],
                    reasoning=final_ev["reasoning"],
                    h3_meta=parsed,
                    attachments=attachments,
                    metrics=final_ev["metrics"],
                    parent_id=user_msg["id"],
                )
                m_info = final_ev["metrics"]
                spec_note = (
                    f" | draft {m_info['draft_accepted']}/{m_info['draft_tokens']} accepted"
                    if m_info.get("draft_tokens") else ""
                )
                LOGGER.info(
                    "[llm] Done in %ss | %s tok (%s t/s; decode %s t/s, prefill %s tok @ %s t/s%s) | Mode=%s %ss %s%s",
                    m_info.get("elapsed_s", 0),
                    m_info.get("completion_tokens", 0),
                    m_info.get("tok_per_s", 0),
                    m_info.get("decode_tok_per_s", "?"),
                    m_info.get("prefill_tokens", "?"),
                    m_info.get("prefill_tok_per_s", "?"),
                    spec_note,
                    parsed.get("mode", mode),
                    parsed.get("duration", duration),
                    parsed.get("aspect_ratio", aspect_ratio),
                    (" | subjects " + ", ".join(f"@{x.get('handle')}" for x in parsed["subjects"])) if parsed.get("subjects") else "",
                )
                await send_sse({"type": "assistant_message", "message": a_msg, "parsed": parsed, "metrics": final_ev["metrics"]})
                break
        except (ConnectionResetError, ConnectionError):
            LOGGER.info("Chat SSE client disconnected")
        except Exception as exc:
            LOGGER.exception("Chat stream error")
            await send_sse({"type": "error", "error": str(exc)})
        finally:
            if self._active_chat_cancel is cancel_ev:  # a newer turn may own it already
                self._active_chat_cancel = None
            try:
                await resp.write(b"data: [DONE]\n\n")
            except Exception:
                pass
        return resp

    @staticmethod
    def _subject_prompt_text(plan: Any, all_subjects: list[dict[str, Any]], explicit: list[dict[str, Any]]) -> str:
        """System-prompt text: the subjects attached to this turn, then the pullable catalog."""
        if not all_subjects:
            return ""
        chosen = {str(s.get("id")) for s in explicit}
        parts = [
            attached_subjects_text(plan) if plan is not None else "",
            catalog_text([s for s in all_subjects if str(s.get("id")) not in chosen]),
        ]
        return "\n\n".join(p for p in parts if p)

    @staticmethod
    def _subject_turn_meta(plan: Any) -> dict[str, Any] | None:
        """User-message meta for a turn with subjects (shown as chips on the message)."""
        if plan is None or not plan.subjects:
            return None
        return {"subjects": plan.summaries(), "subject_ids": plan.subject_ids()}

    def _request_from_body(self, body: dict[str, Any]) -> tuple[H3GenerationRequest, list[dict[str, Any]]]:
        cfg = self.pipeline.config
        att_ids = list(body.get("attachment_ids") or [])
        attachments = self.store.get_attachments(att_ids)
        if not attachments and body.get("message_id"):
            msg = self.store.get_message(str(body["message_id"]))
            if msg and msg.get("attachments"):
                attachments = msg["attachments"]
        requested_mode = _normalize_video_mode(body.get("mode"))
        if requested_mode not in _VIDEO_MODES:
            requested_mode = ""
        if not attachments and body.get("conversation_id") and requested_mode != "T2VA":
            conv = self.store.get_conversation(str(body["conversation_id"]))
            if conv and conv.get("ref_attachments"):
                attachments = list(conv["ref_attachments"])

        ref_images = [a["path"] for a in attachments if a.get("kind") == "image"]
        ref_videos = [a["path"] for a in attachments if a.get("kind") == "video"]
        ref_audios = [a["path"] for a in attachments if a.get("kind") == "audio"]

        # Reference Cluster subjects: the reply's subjects and any @handle in the prompt. They
        # render from their RefMods (handle_generate compiles missing or stale ones first);
        # @handles become the RefMods' reference labels here. Older replies stored labels in the
        # prompt: ``previous`` remaps those. Any number of subjects fits: RefMods use no sockets.
        prompt_text = str(body.get("prompt") or "").strip()
        subjects_in = [x for x in (body.get("subjects") or []) if isinstance(x, dict)]
        sub_ids = [str(x) for x in body.get("subject_ids") or []] or [str(x["id"]) for x in subjects_in if x.get("id")]
        handles = mentioned_handles(prompt_text)
        subject_plan = None
        if sub_ids or handles:
            chosen = [s for s in resolve_subjects(self.store.list_subjects(), sub_ids, handles) if enabled_members(s)]
            if chosen:
                keep_audio = bool(body.get("use_video_audio", cfg.generation.use_video_audio))
                fin = finalize_prompt(
                    prompt_text, attachments, chosen,
                    soundtrack_count=len(reference_audio_labels(attachments, keep_audio)[0]),
                    previous=subjects_in,
                )
                prompt_text = fin.text
                subject_plan = fin.plan

        has_refs = bool(ref_images or ref_videos or ref_audios or (subject_plan and subject_plan.refmods))
        effective_mode = requested_mode or ("REF2VA" if has_refs else "T2VA")
        if subject_plan is not None:
            effective_mode = "REF2VA"

        video_stack = (
            get_stack(self.pipeline.stacks, body.get("stack_id") or cfg.active_video_stack_id)
            or get_active_stack(cfg, self.pipeline.stacks, modality="video")
        )
        v_comps = (video_stack or {}).get("components") or {}
        v_loader = (video_stack or {}).get("loader") or {}

        loras_in = body["loras"] if "loras" in body and body["loras"] is not None else cfg.generation.loras
        raw_ar = str(body.get("aspect_ratio") or cfg.generation.aspect_ratio or "9:16")
        fb_ar = cfg.generation.aspect_ratio if is_valid_aspect_ratio(cfg.generation.aspect_ratio) else "9:16"
        raw_ar, _, _ = parse_aspect_ratio_wh(raw_ar, fb_ar if fb_ar in H3_ASPECT_RATIOS else "9:16")
        if not is_valid_aspect_ratio(str(body.get("aspect_ratio") or "")) and is_valid_aspect_ratio(fb_ar):
            raw_ar = fb_ar
        steps_val = max(1, min(50, int(body.get("steps") or cfg.generation.steps or 6)))
        mp_val = (
            round(max(0.1, min(2.0, float(body["megapixels"]))), 2)
            if body.get("megapixels") is not None
            else None
        )
        video_trims: dict[str, list[float]] = {}
        raw_trims = body.get("attachment_trims") or {}
        if isinstance(raw_trims, dict):
            for a in attachments:
                if a.get("kind") != "video":
                    continue
                t = raw_trims.get(a.get("id"))
                if isinstance(t, (list, tuple)) and len(t) >= 2:
                    try:
                        ws, we = float(t[0]), float(t[1])
                    except (TypeError, ValueError):
                        continue
                    if we > max(0.0, ws):
                        video_trims[str(a["path"])] = [max(0.0, ws), we]
        req = H3GenerationRequest(
            prompt=prompt_text,
            mode=effective_mode,
            duration=round(max(0.5, min(150.0, float(body.get("duration") or cfg.generation.duration or 8.0))), 2),
            h3_snap_mode=body.get("h3_snap_mode") or cfg.generation.h3_snap_mode,
            aspect_ratio=raw_ar,
            unet_name=body.get("unet_name") or v_comps.get("unet") or None,
            unet_weight_dtype=body.get("unet_weight_dtype") or v_loader.get("unet_weight_dtype") or None,
            compute_dtype=body.get("compute_dtype") or v_loader.get("compute_dtype") or None,
            enable_fp16_accumulation=(
                bool(body["enable_fp16_accumulation"])
                if "enable_fp16_accumulation" in body and body["enable_fp16_accumulation"] is not None
                else (bool(v_loader["enable_fp16_accumulation"]) if "enable_fp16_accumulation" in v_loader else None)
            ),
            clip_name=body.get("clip_name") or v_comps.get("clip") or None,
            clip_device=body.get("clip_device") or v_loader.get("clip_device") or None,
            video_vae_name=body.get("video_vae_name") or v_comps.get("video_vae") or None,
            audio_vae_name=body.get("audio_vae_name") or v_comps.get("audio_vae") or None,
            steps=steps_val,
            cfg=float(body.get("cfg") if body.get("cfg") is not None else cfg.generation.cfg),
            seed=int(body["seed"]) if body.get("seed") is not None else int(cfg.generation.seed),
            sampler_name=normalize_sampler_name(body.get("sampler_name") or cfg.generation.sampler_name, "minimax_h3"),
            scheduler=normalize_scheduler_name(body.get("scheduler") or cfg.generation.scheduler, "minimax_h3"),
            shift_video=float(body.get("shift_video") or cfg.generation.shift_video or 12.0),
            shift_audio=float(body.get("shift_audio") or cfg.generation.shift_audio or 3.0),
            attention_preset=body.get("attention_preset") or None,
            attention_overrides=dict(body.get("attention_overrides") or {}),
            cache_preset=body.get("cache_preset") if "cache_preset" in body else None,
            cache_overrides=dict(body.get("cache_overrides") or {}),
            auto_vram_guard=bool(body.get("auto_vram_guard", cfg.attention.auto_vram_guard)),
            megapixels=mp_val,
            ref_images=ref_images,
            ref_videos=ref_videos,
            ref_audios=ref_audios,
            use_video_audio=bool(body.get("use_video_audio", cfg.generation.use_video_audio)),
            video_trims=dict(video_trims),
            refmods=list(subject_plan.refmods) if subject_plan else [],
            subjects=subject_plan.summaries() if subject_plan else [],
            loras=list(loras_in or []),
            lora_quantized_layers=body.get("lora_quantized_layers") or cfg.generation.lora_quantized_layers,
        )
        return req, attachments

    def _resolve_image_adapter(self, body: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        cfg = self.pipeline.config
        raw_mode = str(body.get("mode") or "").upper()
        explicit_adapter = str(body.get("adapter") or "").strip()
        explicit_stack_id = str(body.get("stack_id") or "").strip()
        explicit_stack = get_stack(self.pipeline.stacks, explicit_stack_id) if explicit_stack_id else None
        stack_id = explicit_stack_id or cfg.active_image_stack_id
        stack = explicit_stack or get_stack(self.pipeline.stacks, stack_id) or get_active_stack(cfg, self.pipeline.stacks, modality="image")

        if explicit_adapter in ("minimax_h3_image", "krea2_turbo_kredit", "moss_image"):
            if stack and stack.get("adapter") == explicit_adapter:
                return explicit_adapter, stack
            matched = next((s for s in self.pipeline.stacks if s.get("adapter") == explicit_adapter), stack)
            return explicit_adapter, matched

        if explicit_stack and explicit_stack.get("adapter") in ("minimax_h3_image", "krea2_turbo_kredit", "moss_image"):
            return str(explicit_stack["adapter"]), explicit_stack

        if raw_mode.startswith("H3_IMG"):
            if stack and stack.get("adapter") == "minimax_h3_image":
                return "minimax_h3_image", stack
            matched = next((s for s in self.pipeline.stacks if s.get("adapter") == "minimax_h3_image"), stack)
            return "minimax_h3_image", matched

        if raw_mode.startswith("MOSS"):
            if stack and stack.get("adapter") == "moss_image":
                return "moss_image", stack
            matched = next((s for s in self.pipeline.stacks if s.get("adapter") == "moss_image"), stack)
            return "moss_image", matched

        if raw_mode.startswith("KREA2"):
            if stack and stack.get("adapter") == "krea2_turbo_kredit":
                return "krea2_turbo_kredit", stack
            matched = next((s for s in self.pipeline.stacks if s.get("adapter") == "krea2_turbo_kredit"), stack)
            return "krea2_turbo_kredit", matched

        adapter = (stack or {}).get("adapter") or "krea2_turbo_kredit"
        if adapter not in ("minimax_h3_image", "krea2_turbo_kredit", "moss_image"):
            adapter = "krea2_turbo_kredit"
        return adapter, stack

    def _h3_image_request_from_body(
        self,
        body: dict[str, Any],
        stack: dict[str, Any] | None = None,
    ) -> tuple[H3ImageGenerationRequest, list[dict[str, Any]], str | None]:
        cfg = self.pipeline.config
        att_ids = list(body.get("attachment_ids") or [])
        attachments = self.store.get_attachments(att_ids)
        if not attachments and body.get("message_id"):
            msg = self.store.get_message(str(body["message_id"]))
            if msg and msg.get("attachments"):
                attachments = msg["attachments"]
        requested_mode = str(body.get("mode") or "").upper()
        if not attachments and body.get("conversation_id") and requested_mode != "H3_IMG_T2I":
            conv = self.store.get_conversation(str(body["conversation_id"]))
            if conv and conv.get("ref_attachments"):
                attachments = list(conv["ref_attachments"])

        ref_images = [a["path"] for a in attachments if a.get("kind") == "image"][:16]
        if stack is None:
            stack_id = body.get("stack_id") or cfg.active_image_stack_id
            stack = get_stack(self.pipeline.stacks, stack_id) or next(
                (s for s in self.pipeline.stacks if s.get("adapter") == "minimax_h3_image"), None
            )
        defs = (stack or {}).get("defaults") or {}
        raw_ar, _, _ = parse_aspect_ratio_wh(
            str(body.get("aspect_ratio") or cfg.h3_image.aspect_ratio or defs.get("aspect_ratio") or "16:9"),
            "16:9",
        )
        mp_raw = body.get("megapixels") if body.get("megapixels") is not None else cfg.h3_image.megapixels
        mp_val = round(max(0.5, min(16.0, float(mp_raw or 4.0))), 2)
        steps_raw = body.get("steps") if body.get("steps") is not None else cfg.h3_image.steps
        steps_val = max(1, min(50, int(steps_raw or 6)))
        denoise_raw = body.get("denoise") if body.get("denoise") is not None else cfg.h3_image.denoise
        denoise_val = round(max(0.05, min(1.0, float(denoise_raw if denoise_raw is not None else 0.75))), 2)
        anchor_ref = bool(
            body["anchor_ref_latents"]
            if "anchor_ref_latents" in body and body["anchor_ref_latents"] is not None
            else cfg.h3_image.anchor_ref_latents
        )
        match_src = bool(
            body["match_source_size"]
            if "match_source_size" in body and body["match_source_size"] is not None
            else cfg.h3_image.match_source_size
        )
        if not ref_images:
            eff_mode = "H3_IMG_T2I"
        elif requested_mode in ("H3_IMG_T2I", "H3_IMG_I2I", "H3_IMG_REF"):
            eff_mode = requested_mode
        else:
            eff_mode = "H3_IMG_REF"

        loras_in = (
            body["loras"]
            if "loras" in body and body["loras"] is not None
            else (cfg.generation.loras or cfg.h3_image.loras)
        )
        req = H3ImageGenerationRequest(
            prompt=str(body.get("prompt") or "").strip(),
            mode=eff_mode,
            aspect_ratio=raw_ar,
            megapixels=mp_val,
            steps=steps_val,
            seed=int(body["seed"]) if body.get("seed") is not None else int(cfg.generation.seed),
            denoise=denoise_val,
            anchor_ref_latents=anchor_ref,
            match_source_size=match_src,
            sampler_name=normalize_sampler_name(
                body.get("sampler_name") or cfg.h3_image.sampler_name or defs.get("sampler_name"),
                "minimax_h3_image",
            ),
            scheduler=normalize_scheduler_name(
                body.get("scheduler") or cfg.h3_image.scheduler or defs.get("scheduler"),
                "minimax_h3_image",
            ),
            unet_name=body.get("unet_name") or None,
            unet_weight_dtype=body.get("unet_weight_dtype") or None,
            compute_dtype=body.get("compute_dtype") or None,
            enable_fp16_accumulation=(
                bool(body["enable_fp16_accumulation"])
                if "enable_fp16_accumulation" in body and body["enable_fp16_accumulation"] is not None
                else None
            ),
            clip_name=body.get("clip_name") or None,
            clip_device=body.get("clip_device") or None,
            vae_name=body.get("vae_name") or None,
            ref_images=ref_images,
            loras=list(loras_in or []),
            lora_quantized_layers=body.get("lora_quantized_layers") or cfg.generation.lora_quantized_layers,
            compile_dit=normalize_compile_dit(
                body.get("compile_dit") if "compile_dit" in body else cfg.h3_image.compile_dit
            ),
        )
        return req, attachments, (stack.get("id") if stack else None)

    def _moss_request_from_body(
        self,
        body: dict[str, Any],
        stack: dict[str, Any] | None = None,
    ) -> tuple[MossImageGenerationRequest, list[dict[str, Any]], str | None]:
        cfg = self.pipeline.config
        att_ids = list(body.get("attachment_ids") or [])
        attachments = self.store.get_attachments(att_ids)
        if stack is None:
            stack_id = body.get("stack_id") or cfg.active_image_stack_id
            stack = get_stack(self.pipeline.stacks, stack_id)
            if stack is None or stack.get("adapter") != "moss_image":
                stack = next((s for s in self.pipeline.stacks if s.get("adapter") == "moss_image"), stack)
        defs = (stack or {}).get("defaults") or {}
        raw_ar, _, _ = parse_aspect_ratio_wh(
            str(body.get("aspect_ratio") or cfg.moss_image.aspect_ratio or defs.get("aspect_ratio") or "16:9"),
            "16:9",
        )
        mp_raw = body.get("megapixels") if body.get("megapixels") is not None else cfg.moss_image.megapixels
        mp_val = round(max(0.25, min(4.0, float(mp_raw or 1.0))), 2)
        steps_raw = body.get("steps") if body.get("steps") is not None else cfg.moss_image.steps
        steps_val = max(1, min(50, int(steps_raw or 8)))
        try:
            width_val = int(body["width"]) if body.get("width") is not None else None
        except (TypeError, ValueError):
            width_val = None
        try:
            height_val = int(body["height"]) if body.get("height") is not None else None
        except (TypeError, ValueError):
            height_val = None
        loras_in = (
            body["loras"]
            if "loras" in body and body["loras"] is not None
            else (cfg.generation.loras or cfg.moss_image.loras)
        )
        req = MossImageGenerationRequest(
            prompt=str(body.get("prompt") or "").strip(),
            mode="MOSS_T2I",
            aspect_ratio=raw_ar,
            megapixels=mp_val,
            width=width_val,
            height=height_val,
            steps=steps_val,
            seed=int(body["seed"]) if body.get("seed") is not None else int(cfg.generation.seed),
            sampler_name=normalize_sampler_name(
                body.get("sampler_name") or cfg.moss_image.sampler_name or defs.get("sampler_name"),
                "moss_image",
            ),
            scheduler=normalize_scheduler_name(
                body.get("scheduler") or cfg.moss_image.scheduler or defs.get("scheduler"),
                "moss_image",
            ),
            unet_name=body.get("unet_name") or None,
            unet_weight_dtype=body.get("unet_weight_dtype") or None,
            compute_dtype=body.get("compute_dtype") or None,
            enable_fp16_accumulation=(
                bool(body["enable_fp16_accumulation"])
                if "enable_fp16_accumulation" in body and body["enable_fp16_accumulation"] is not None
                else None
            ),
            clip_name=body.get("clip_name") or None,
            clip_device=body.get("clip_device") or None,
            vae_name=body.get("vae_name") or None,
            loras=list(loras_in or []),
            lora_quantized_layers=body.get("lora_quantized_layers") or cfg.generation.lora_quantized_layers,
            compile_dit=normalize_compile_dit(
                body.get("compile_dit") if "compile_dit" in body else cfg.moss_image.compile_dit
            ),
        )
        return req, attachments, (stack.get("id") if stack else None)

    def _krea2_request_from_body(
        self,
        body: dict[str, Any],
        stack: dict[str, Any] | None = None,
    ) -> tuple[Krea2GenerationRequest, list[dict[str, Any]], str | None]:
        cfg = self.pipeline.config
        att_ids = list(body.get("attachment_ids") or [])
        attachments = self.store.get_attachments(att_ids)
        if not attachments and body.get("message_id"):
            msg = self.store.get_message(str(body["message_id"]))
            if msg and msg.get("attachments"):
                attachments = msg["attachments"]
        requested_mode = str(body.get("mode") or "").upper()
        if not attachments and body.get("conversation_id") and requested_mode != "KREA2_T2I":
            conv = self.store.get_conversation(str(body["conversation_id"]))
            if conv and conv.get("ref_attachments"):
                attachments = list(conv["ref_attachments"])

        ref_images = [a["path"] for a in attachments if a.get("kind") == "image"][:2]
        if stack is None:
            stack_id = body.get("stack_id") or cfg.active_image_stack_id
            stack = get_stack(self.pipeline.stacks, stack_id) or next(
                (s for s in self.pipeline.stacks if s.get("adapter") == "krea2_turbo_kredit"),
                None,
            ) or get_active_stack(cfg, self.pipeline.stacks, modality="image")
        ed = (stack or {}).get("edit_defaults") or {}
        raw_ar, _, _ = parse_aspect_ratio_wh(
            str(body.get("aspect_ratio") or cfg.krea2.aspect_ratio or "16:9"),
            "16:9",
        )
        mp_val = round(max(0.1, min(2.0, float(body.get("megapixels") if body.get("megapixels") is not None else cfg.krea2.megapixels))), 2)
        steps_val = max(1, min(50, int(body.get("steps") if body.get("steps") is not None else cfg.krea2.steps)))
        batch_val = max(1, min(4, int(body.get("batch_size") or body.get("batch_count") or cfg.krea2.batch_size or 1)))
        edit_profile = str(body.get("edit_profile") or cfg.krea2.edit_profile or ed.get("active_profile") or "identity_v2_restage")
        if edit_profile not in KREA2_EDIT_PROFILES:
            edit_profile = "identity_v2_restage"
        bypass_edit = bool(
            body["bypass_edit"]
            if "bypass_edit" in body and body["bypass_edit"] is not None
            else cfg.krea2.bypass_edit
        )
        eff_mode = "KREA2_EDIT" if (ref_images and not bypass_edit and requested_mode != "KREA2_T2I") else "KREA2_T2I"
        loras_in = (
            body["loras"]
            if "loras" in body and body["loras"] is not None
            else (cfg.generation.loras or cfg.krea2.loras)
        )
        ref_boost_val = body.get("ref_boost")
        if ref_boost_val is None and cfg.krea2.ref_boost is not None:
            ref_boost_val = cfg.krea2.ref_boost
        req = Krea2GenerationRequest(
            prompt=str(body.get("prompt") or "").strip(),
            mode=eff_mode,
            aspect_ratio=raw_ar,
            megapixels=mp_val,
            steps=KREA2_LOCKED_STEPS,
            seed=int(body["seed"]) if body.get("seed") is not None else int(cfg.generation.seed),
            batch_size=batch_val,
            sampler_name=KREA2_LOCKED_SAMPLER,
            scheduler=KREA2_LOCKED_SCHEDULER,
            unet_name=body.get("unet_name") or None,
            unet_weight_dtype=body.get("unet_weight_dtype") or None,
            compute_dtype=body.get("compute_dtype") or None,
            enable_fp16_accumulation=(
                bool(body["enable_fp16_accumulation"])
                if "enable_fp16_accumulation" in body and body["enable_fp16_accumulation"] is not None
                else None
            ),
            clip_name=body.get("clip_name") or None,
            clip_device=body.get("clip_device") or None,
            vae_name=body.get("vae_name") or None,
            edit_profile=edit_profile,
            edit_loras=dict(body.get("edit_loras") or {}),
            hybrid_strength=float(
                body.get("hybrid_strength")
                if body.get("hybrid_strength") is not None
                else cfg.krea2.hybrid_strength
            ),
            ref_boost=float(ref_boost_val) if ref_boost_val is not None else None,
            ref_boost_first=float(
                body.get("ref_boost_first")
                if body.get("ref_boost_first") is not None
                else cfg.krea2.ref_boost_first
            ),
            grounding_px=int(
                body.get("grounding_px")
                if body.get("grounding_px") is not None
                else cfg.krea2.grounding_px
            ),
            fit_mode=str(body.get("fit_mode") or cfg.krea2.fit_mode or ed.get("fit_mode") or "fit"),
            ref_position=str(body.get("ref_position") or cfg.krea2.ref_position or ed.get("ref_position") or "auto (recipe)"),
            ref_position_first=str(body.get("ref_position_first") or cfg.krea2.ref_position_first or ed.get("ref_position_first") or "auto (recipe)"),
            bypass_edit=bypass_edit,
            ref_images=ref_images,
            loras=list(loras_in or []),
            lora_quantized_layers=body.get("lora_quantized_layers") or cfg.generation.lora_quantized_layers,
            compile_dit=normalize_compile_dit(
                body.get("compile_dit") if "compile_dit" in body else cfg.krea2.compile_dit
            ),
        )
        return req, attachments, (stack.get("id") if stack else None)

    def _missing_lora_payload(self, exc: MissingEditLoraError) -> dict[str, Any]:
        cfg = self.pipeline.config
        recipes = load_curated_recipes(cfg.discovered_models, cfg.hardware.vram_gib)
        edit_rec = next((r for r in recipes if r.get("id") == exc.recipe_id), None)
        files = []
        if edit_rec:
            for f in edit_rec.get("files") or []:
                slot_name = str(f.get("slot") or "")
                if slot_name.startswith("edit_loras."):
                    short_slot = slot_name.split(".", 1)[1]
                    if short_slot in exc.missing_slots:
                        files.append(f)
        return {
            "profile": exc.profile,
            "missing_slots": exc.missing_slots,
            "expected_filenames": exc.expected_filenames,
            "recipe_id": exc.recipe_id,
            "repo_id": (edit_rec or {}).get("repo") or "conradlocke/krea2-identity-edit",
            "preferred_rank": cfg.krea2.preferred_lora_rank,
            "files": files,
        }

    async def handle_workflow_preview(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request)
        if denied:
            return denied
        body = await request.json()
        raw_mode = str(body.get("mode") or "").upper()
        explicit_mod = str(body.get("modality") or "").strip().lower()
        if explicit_mod in ("video", "image"):
            is_image = explicit_mod == "image"
        else:
            is_image = raw_mode.startswith(("KREA2", "H3_IMG", "MOSS")) or self.pipeline.config.active_modality == "image"
        if is_image:
            img_adapter, img_stack = self._resolve_image_adapter(body)
            if img_adapter == "minimax_h3_image":
                h3img_req, _, stack_id = self._h3_image_request_from_body(body, stack=img_stack)
                graph, meta = self.pipeline.build_h3_image_workflow(h3img_req, stack_id=stack_id, stage_paths=False)
                return web.json_response({"workflow": graph, "meta": meta})
            if img_adapter == "moss_image":
                moss_req, _, stack_id = self._moss_request_from_body(body, stack=img_stack)
                graph, meta = self.pipeline.build_moss_workflow(moss_req, stack_id=stack_id)
                return web.json_response({"workflow": graph, "meta": meta})
            k2_req, _, stack_id = self._krea2_request_from_body(body, stack=img_stack)
            try:
                graph, meta = self.pipeline.build_krea2_workflow(k2_req, stack_id=stack_id, stage_paths=False)
            except MissingEditLoraError as exc:
                return web.json_response(
                    {"error": str(exc), "code": "missing_edit_lora", "missing_lora": self._missing_lora_payload(exc)},
                    status=409,
                )
            return web.json_response({"workflow": graph, "meta": meta})
        try:
            req, _ = self._request_from_body(body)
        except ClusterError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        graph, meta = self.pipeline.build_workflow(req, stage_paths=False)
        return web.json_response({"workflow": graph, "meta": meta})

    async def handle_generate(self, request: web.Request) -> web.Response:
        denied = self._check_stream_access(request)
        if denied:
            return denied
        body = await request.json()
        raw_mode = str(body.get("mode") or "").upper()
        explicit_mod = str(body.get("modality") or "").strip().lower()
        if explicit_mod in ("video", "image"):
            is_image = explicit_mod == "image"
        else:
            is_image = raw_mode.startswith(("KREA2", "H3_IMG", "MOSS")) or self.pipeline.config.active_modality == "image"

        if is_image:
            img_adapter, img_stack = self._resolve_image_adapter(body)
            if img_adapter == "minimax_h3_image":
                h3img_req, attachments, stack_id = self._h3_image_request_from_body(body, stack=img_stack)
                if not h3img_req.prompt:
                    return web.json_response({"error": "Prompt is required."}, status=400)
                try:
                    self.pipeline.build_h3_image_workflow(h3img_req, stack_id=stack_id, stage_paths=False)
                except ValueError as exc:
                    return web.json_response({"error": str(exc)}, status=400)
                batch_count = max(1, min(4, int(body.get("batch_count") or body.get("batch_size") or 1)))
                cid = str(body.get("conversation_id") or "")
                mid = str(body.get("message_id") or "")
                if not cid or not self.store.get_conversation(cid):
                    conv = self.store.create_conversation(title=h3img_req.prompt[:48], h3_mode=h3img_req.mode)
                    cid = conv["id"]

                created_message = None
                if not mid:
                    for a in attachments:
                        a["url"] = f"/api/media/{a['id']}"
                        a["thumb_url"] = f"/api/media/{a['id']}/thumb"
                    u_msg = self.store.add_message(cid, "user", h3img_req.prompt, attachments=attachments)
                    created_message = self.store.add_message(
                        cid,
                        "assistant",
                        h3img_req.prompt,
                        h3_meta={
                            "modality": "image",
                            "adapter": "minimax_h3_image",
                            "mode": h3img_req.mode,
                            "aspect_ratio": h3img_req.aspect_ratio,
                            "enhanced_prompt": h3img_req.prompt,
                        },
                        attachments=attachments,
                        parent_id=u_msg["id"],
                    )
                    mid = created_message["id"]

                created_jobs: list[dict[str, Any]] = []
                for idx in range(1, batch_count + 1):
                    run_req = H3ImageGenerationRequest(
                        **{**h3img_req.__dict__, "seed": h3img_req.seed if (idx == 1 and h3img_req.seed >= 0) else -1}
                    )
                    result = await self.pipeline.create_h3_image(run_req, stack_id=stack_id, stage_paths=True)
                    m = result["meta"]
                    LOGGER.info(
                        "[comfy] Queued %s | %s %dx%d %s | %s | refs=%d",
                        result["prompt_id"][:8],
                        run_req.mode,
                        int(m.get("width", 0)),
                        int(m.get("height", 0)),
                        run_req.aspect_ratio,
                        Path(str(m.get("unet", ""))).stem,
                        int(m.get("ref_count", 0)),
                    )
                    job = self.store.create_job(
                        prompt_id=result["prompt_id"],
                        conversation_id=cid,
                        message_id=mid,
                        aspect_ratio=run_req.aspect_ratio,
                        duration=0.0,
                        mode=run_req.mode,
                        attention_preset="minimax_h3_image_pdd6",
                        cache_preset="off",
                        batch_index=idx,
                        batch_total=batch_count,
                        total_steps=run_req.steps,
                        workflow=result["workflow"],
                        meta=result["meta"],
                    )
                    created_jobs.append(job)
                    await self.broadcast({"type": "job_queued", "job": job})
                return web.json_response({"jobs": created_jobs, "conversation_id": cid, "message": created_message})

            if img_adapter == "moss_image":
                moss_req, attachments, stack_id = self._moss_request_from_body(body, stack=img_stack)
                if not moss_req.prompt:
                    return web.json_response({"error": "Prompt is required."}, status=400)
                batch_count = max(1, min(4, int(body.get("batch_count") or body.get("batch_size") or 1)))
                cid = str(body.get("conversation_id") or "")
                mid = str(body.get("message_id") or "")
                if not cid or not self.store.get_conversation(cid):
                    conv = self.store.create_conversation(title=moss_req.prompt[:48], h3_mode=moss_req.mode)
                    cid = conv["id"]
                created_message = None
                if not mid:
                    for a in attachments:
                        a["url"] = f"/api/media/{a['id']}"
                        a["thumb_url"] = f"/api/media/{a['id']}/thumb"
                    u_msg = self.store.add_message(cid, "user", moss_req.prompt, attachments=attachments)
                    created_message = self.store.add_message(
                        cid,
                        "assistant",
                        moss_req.prompt,
                        h3_meta={
                            "modality": "image",
                            "adapter": "moss_image",
                            "mode": moss_req.mode,
                            "aspect_ratio": moss_req.aspect_ratio,
                            "enhanced_prompt": moss_req.prompt,
                        },
                        attachments=attachments,
                        parent_id=u_msg["id"],
                    )
                    mid = created_message["id"]
                created_jobs: list[dict[str, Any]] = []
                for idx in range(1, batch_count + 1):
                    run_req = MossImageGenerationRequest(
                        **{**moss_req.__dict__, "seed": moss_req.seed if (idx == 1 and moss_req.seed >= 0) else -1}
                    )
                    result = await self.pipeline.create_moss_image(run_req, stack_id=stack_id)
                    m = result["meta"]
                    LOGGER.info(
                        "[comfy] Queued %s | %s %dx%d %s | %s",
                        result["prompt_id"][:8],
                        run_req.mode,
                        int(m.get("width", 0)),
                        int(m.get("height", 0)),
                        run_req.aspect_ratio,
                        Path(str(m.get("unet", ""))).stem,
                    )
                    job = self.store.create_job(
                        prompt_id=result["prompt_id"],
                        conversation_id=cid,
                        message_id=mid,
                        aspect_ratio=run_req.aspect_ratio,
                        duration=0.0,
                        mode=run_req.mode,
                        attention_preset="moss_image_turbo",
                        cache_preset="off",
                        batch_index=idx,
                        batch_total=batch_count,
                        total_steps=run_req.steps,
                        workflow=result["workflow"],
                        meta=result["meta"],
                    )
                    created_jobs.append(job)
                    await self.broadcast({"type": "job_queued", "job": job})
                return web.json_response({"jobs": created_jobs, "conversation_id": cid, "message": created_message})

            k2_req, attachments, stack_id = self._krea2_request_from_body(body, stack=img_stack)
            if not k2_req.prompt:
                return web.json_response({"error": "Prompt is required."}, status=400)
            cid = str(body.get("conversation_id") or "")
            mid = str(body.get("message_id") or "")
            if not cid or not self.store.get_conversation(cid):
                conv = self.store.create_conversation(title=k2_req.prompt[:48], h3_mode=k2_req.mode)
                cid = conv["id"]

            # Pre-validate Edit LoRA availability before creating conversation messages so
            # missing-LoRA / auto-download flows never leave orphaned duplicate chat turns.
            try:
                self.pipeline.build_krea2_workflow(k2_req, stack_id=stack_id, stage_paths=False)
            except ValueError as exc:
                return web.json_response({"error": str(exc)}, status=400)
            except MissingEditLoraError as exc:
                payload = self._missing_lora_payload(exc)
                if self.pipeline.config.krea2.auto_download_edit_loras == "auto":
                    pref = self.pipeline.config.krea2.preferred_lora_rank or "full"
                    enqueued = []
                    for slot in exc.missing_slots:
                        fname = exc.expected_filenames.get(slot)
                        match = next(
                            (f for f in payload["files"] if f.get("filename") == fname),
                            next((f for f in payload["files"] if f.get("rank") == pref and f.get("slot") == f"edit_loras.{slot}"), None),
                        )
                        if match:
                            dl = await self.downloads.enqueue(
                                repo_id=payload["repo_id"],
                                repo_path=str(match["repo_path"]),
                                subdir="loras",
                                filename=str(match["filename"]),
                                url=str(match["url"]),
                                expected_size=int(float(match.get("size_gb") or 0) * (1024 ** 3)),
                                bind_stack_id=stack_id or self.pipeline.config.active_image_stack_id,
                                bind_slot=f"edit_loras.{slot}",
                            )
                            enqueued.append(dl)
                    if not (enqueued and all(d.get("status") == "done" for d in enqueued)):
                        return web.json_response(
                            {
                                "status": "downloading_edit_loras",
                                "code": "missing_edit_lora",
                                "missing_lora": payload,
                                "downloads": enqueued,
                                "conversation_id": cid,
                            },
                            status=202,
                        )
                    # All needed files already existed on disk & were rebound -> continue to generate
                    k2_req.edit_loras = {}
                else:
                    return web.json_response(
                        {"error": str(exc), "code": "missing_edit_lora", "missing_lora": payload},
                        status=409,
                    )

            created_message = None
            if not mid:
                for a in attachments:
                    a["url"] = f"/api/media/{a['id']}"
                    a["thumb_url"] = f"/api/media/{a['id']}/thumb"
                u_msg = self.store.add_message(cid, "user", k2_req.prompt, attachments=attachments)
                created_message = self.store.add_message(
                    cid,
                    "assistant",
                    k2_req.prompt,
                    h3_meta={
                        "modality": "image",
                        "mode": k2_req.mode,
                        "edit_profile": k2_req.edit_profile if k2_req.mode == "KREA2_EDIT" else "none",
                        "aspect_ratio": k2_req.aspect_ratio,
                        "enhanced_prompt": k2_req.prompt,
                    },
                    attachments=attachments,
                    parent_id=u_msg["id"],
                )
                mid = created_message["id"]

            try:
                result = await self.pipeline.create_image(k2_req, stack_id=stack_id, stage_paths=True)
            except MissingEditLoraError as exc:
                payload = self._missing_lora_payload(exc)
                return web.json_response(
                    {"error": str(exc), "code": "missing_edit_lora", "missing_lora": payload},
                    status=409,
                )

            m = result["meta"]
            LOGGER.info(
                "[comfy] Queued %s | %s %dx%d %s | %s | EditLoRAs=%d",
                result["prompt_id"][:8],
                k2_req.mode,
                int(m.get("width", 0)),
                int(m.get("height", 0)),
                k2_req.aspect_ratio,
                Path(str(m.get("unet", ""))).stem,
                len(m.get("injected_edit_loras") or []),
            )
            job = self.store.create_job(
                prompt_id=result["prompt_id"],
                conversation_id=cid,
                message_id=mid,
                aspect_ratio=k2_req.aspect_ratio,
                duration=0.0,
                mode=k2_req.mode,
                attention_preset="krea2_turbo_cfg1",
                cache_preset="off",
                batch_index=1,
                batch_total=1,
                total_steps=k2_req.steps,
                workflow=result["workflow"],
                meta=result["meta"],
            )
            await self.broadcast({"type": "job_queued", "job": job})
            return web.json_response({"jobs": [job], "conversation_id": cid, "message": created_message})

        try:
            req, attachments = self._request_from_body(body)
        except ClusterError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        if not req.prompt:
            return web.json_response({"error": "Prompt is required."}, status=400)
        cfg = self.pipeline.config
        missing_video: list[str] = []
        if not (req.unet_name or cfg.comfy.default_unet):
            missing_video.append("UNET")
        if not (req.clip_name or cfg.comfy.default_clip):
            missing_video.append("CLIP")
        if not (req.video_vae_name or cfg.comfy.default_video_vae):
            missing_video.append("Video VAE")
        if not (req.audio_vae_name or cfg.comfy.default_audio_vae):
            missing_video.append("Audio VAE")
        if missing_video:
            return web.json_response(
                {
                    "error": (
                        f"MiniMax H3 Video stack is missing required weight(s): {', '.join(missing_video)}. "
                        "Open Models to select or download them."
                    )
                },
                status=400,
            )
        # Subjects render only from their RefMods: compile missing or stale ones first.
        try:
            refmod_waits = await self._ensure_subject_refmods([str(x.get("id")) for x in req.subjects or []])
        except RefModCompileError as exc:
            return web.json_response({"error": str(exc)}, status=exc.status)
        batch_count = max(1, min(4, int(body.get("batch_count") or 1)))
        cid = str(body.get("conversation_id") or "")
        mid = str(body.get("message_id") or "")
        if not cid or not self.store.get_conversation(cid):
            conv = self.store.create_conversation(title=req.prompt[:48], h3_mode=req.mode)
            cid = conv["id"]

        # Direct Create from composer: attach a user + prompt card message so inline previews & errors show in chat
        created_message = None
        if not mid:
            for a in attachments:
                a["url"] = f"/api/media/{a['id']}"
                a["thumb_url"] = f"/api/media/{a['id']}/thumb"
            typed = str(body.get("prompt") or "").strip() or req.prompt
            u_msg = self.store.add_message(cid, "user", typed, attachments=attachments)
            card_meta: dict[str, Any] = {
                "mode": req.mode,
                "duration": req.duration,
                "aspect_ratio": req.aspect_ratio,
                "enhanced_prompt": req.prompt,
            }
            if req.subjects:
                card_meta["subjects"] = req.subjects
                card_meta["subject_ids"] = [str(x.get("id")) for x in req.subjects]
            created_message = self.store.add_message(
                cid,
                "assistant",
                req.prompt,
                h3_meta=card_meta,
                attachments=attachments,
                parent_id=u_msg["id"],
            )
            mid = created_message["id"]

        created_jobs: list[dict[str, Any]] = []
        for idx in range(1, batch_count + 1):
            run_req = H3GenerationRequest(**{**req.__dict__, "seed": req.seed if (idx == 1 and req.seed >= 0) else -1})
            result = await self.pipeline.create_video(run_req, stage_paths=True)
            for cpid, _ in refmod_waits:
                if cpid in self._refmod_jobs:
                    self._refmod_jobs[cpid].setdefault("dependents", []).append(str(result["prompt_id"]))
            m = result["meta"]
            if refmod_waits:
                m["refmod_wait"] = list(dict.fromkeys(h for _, h in refmod_waits))
            short_unet = Path(str(m.get("unet", ""))).stem
            LOGGER.info(
                "[comfy] Queued %s | %s %.2fs (%df) %s | %s | %s | %s fp16_accum=%s | LoRAs=%d",
                result["prompt_id"][:8],
                run_req.mode,
                float(m.get("actual_duration_s", run_req.duration)),
                int(m.get("snapped_frames", 0)),
                run_req.aspect_ratio,
                short_unet,
                m.get("attention_preset", ""),
                m.get("compute_dtype", "bf16"),
                "on" if m.get("enable_fp16_accumulation") else "off",
                len(m.get("loras") or []),
            )
            job = self.store.create_job(
                prompt_id=result["prompt_id"],
                conversation_id=cid,
                message_id=mid,
                aspect_ratio=run_req.aspect_ratio,
                duration=run_req.duration,
                mode=run_req.mode,
                attention_preset=result["meta"]["attention_preset"],
                cache_preset=result["meta"]["cache_preset"],
                batch_index=idx,
                batch_total=batch_count,
                total_steps=run_req.steps,
                workflow=result["workflow"],
                meta=result["meta"],
            )
            created_jobs.append(job)
            await self.broadcast({"type": "job_queued", "job": job})
        if refmod_waits:
            LOGGER.info("[refmod] Render waits for the RefMod compile of %s",
                        ", ".join(f"@{h}" for h in dict.fromkeys(h for _, h in refmod_waits)))

        return web.json_response({
            "jobs": created_jobs, "conversation_id": cid, "message": created_message,
            "refmod_compiles": list(dict.fromkeys(h for _, h in refmod_waits)),
        })

    async def _reconcile_cancelled_jobs(self, running_pids: list[str]) -> None:
        if not running_pids:
            return
        # An interrupt lands between nodes/steps; a long VAE decode or encode can take a while.
        # Re-check for up to ~60 s so a job is never left "running" (which blocks the UI).
        still_running: set[str] = set(running_pids)
        for delay in (2.0, 3.0, 5.0, 10.0, 20.0, 20.0):
            await asyncio.sleep(delay)
            try:
                q = await self.pipeline.comfy.get_queue()
                still_running = {
                    str(item[1])
                    for item in (q.get("queue_running") or [])
                    if isinstance(item, (list, tuple)) and len(item) >= 2
                }
            except Exception:
                still_running = set()
            if not still_running.intersection(running_pids):
                break
        for pid in running_pids:
            if pid in still_running:
                continue
            try:
                job = self.store.get_job_by_prompt_id(pid)
            except VaultLockedError:
                continue
            if job and job.get("status") in ("queued", "running"):
                self._job_timing.pop(pid, None)
                try:
                    updated = self.store.update_job_by_prompt_id(
                        pid,
                        status="cancelled",
                        error="Stopped by user",
                        finished_at=time.time(),
                    )
                except VaultLockedError:
                    updated = None
                await self.pipeline.comfy.delete_history(pid)
                await self.broadcast(
                    {"type": "job_cancelled", "prompt_id": pid, "job": updated, "error": "Stopped by user"}
                )

    async def handle_cancel(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        # scope: "chat" stops only the streaming LLM turn, "render" only ComfyUI jobs, "all" both.
        # Stopping a render must never kill a chat turn that is already running (and vice versa).
        try:
            body = await request.json() if request.can_read_body else {}
        except Exception:
            body = {}
        scope = str((body or {}).get("scope") or "all").lower()
        if scope not in ("all", "chat", "render"):
            scope = "all"
        chat_cancelled = False
        if scope in ("all", "chat") and self._active_chat_cancel:
            self._active_chat_cancel.set()
            chat_cancelled = True
        if scope == "chat":
            return web.json_response({"chat_cancelled": chat_cancelled, "comfy_interrupted": False,
                                      "cancelled_jobs": [], "scope": scope})
        comfy_interrupted = await self.pipeline.cancel_comfy()
        cancelled_ids: list[str] = []
        running_pids: list[str] = []
        try:
            jobs = self.store.list_jobs(limit=50)
        except VaultLockedError:
            jobs = []
        for j in jobs:
            st = j.get("status")
            pid = str(j.get("prompt_id") or "")
            if st == "queued" and pid:
                self._job_timing.pop(pid, None)
                try:
                    updated = self.store.update_job_by_prompt_id(
                        pid,
                        status="cancelled",
                        error="Stopped by user",
                        finished_at=time.time(),
                    )
                except VaultLockedError:
                    updated = None
                cancelled_ids.append(j["id"])
                await self.broadcast(
                    {"type": "job_cancelled", "prompt_id": pid, "job": updated, "error": "Stopped by user"}
                )
            elif st == "running" and pid:
                running_pids.append(pid)
        if running_pids:
            t = asyncio.create_task(self._reconcile_cancelled_jobs(running_pids))
            self._bg_tasks.add(t)
            t.add_done_callback(self._bg_tasks.discard)
        return web.json_response(
            {
                "chat_cancelled": chat_cancelled,
                "comfy_interrupted": comfy_interrupted,
                "cancelled_jobs": cancelled_ids,
                "scope": scope,
            }
        )

    @staticmethod
    def _compact_remix_meta(job: dict[str, Any]) -> dict[str, Any]:
        m = dict(job.get("meta") or {})
        out: dict[str, Any] = {
            "job_id": job.get("id") or "",
            "prompt": m.get("prompt") or "",
            "modality": m.get("modality") or ("image" if str(job.get("mode") or "").startswith(("KREA2", "H3_IMG")) else "video"),
            "adapter": m.get("adapter") or "",
            "mode": m.get("mode") or job.get("mode") or "",
            "seed": m.get("seed"),
            "sampler_name": m.get("sampler_name") or "",
            "scheduler": m.get("scheduler") or "",
            "steps": m.get("steps") or job.get("total_steps"),
            "cfg": m.get("cfg"),
            "megapixels": m.get("megapixels"),
            "aspect_ratio": m.get("aspect_ratio") or job.get("aspect_ratio") or "",
            "duration": m.get("requested_duration_s") or job.get("duration"),
            "attention_preset": m.get("attention_preset") or job.get("attention_preset") or "",
            "cache_preset": m.get("cache_preset") or job.get("cache_preset") or "off",
            "loras": list(m.get("user_loras") if "user_loras" in m else (m.get("loras") or [])),
            "unet": m.get("unet") or "",
        }
        for opt_k in ("edit_profile", "ref_boost", "denoise", "anchor_ref_latents", "match_source_size"):
            if opt_k in m:
                out[opt_k] = m[opt_k]
        return out

    async def handle_list_outputs(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        by_rel: dict[str, dict[str, Any]] = {}
        by_name: dict[str, dict[str, Any]] = {}
        if self.vault.is_unlocked:
            try:
                for job in self.store.list_jobs(limit=200):
                    compact = self._compact_remix_meta(job)
                    if not compact.get("prompt"):
                        continue
                    for out in job.get("outputs") or []:
                        if not isinstance(out, dict):
                            continue
                        rel = str(out.get("rel_path") or "").lstrip("/")
                        fname = str(out.get("filename") or "")
                        if rel and rel not in by_rel:
                            by_rel[rel] = compact
                        if fname and fname not in by_name:
                            by_name[fname] = compact
            except Exception:
                pass
        items: list[dict[str, Any]] = []
        if self.output_root.is_dir():
            for p in self.output_root.rglob("*"):
                if not p.is_file():
                    continue
                if p.suffix.lower() not in (".mp4", ".webm", ".mkv", ".png", ".jpg", ".webp"):
                    continue
                rel = str(p.relative_to(self.output_root)).replace("\\", "/")
                st = p.stat()
                matched_meta = by_rel.get(rel) or by_name.get(p.name)
                items.append(
                    {
                        "filename": p.name,
                        "rel_path": rel,
                        "url": f"/api/outputs/{rel}",
                        "kind": "video" if p.suffix.lower() in (".mp4", ".webm", ".mkv") else "image",
                        "size_mb": round(st.st_size / (1024 ** 2), 2),
                        "mtime": st.st_mtime,
                        "job_meta": matched_meta,
                    }
                )
        items.sort(key=lambda x: x["mtime"], reverse=True)
        return web.json_response({"outputs": items[:200]})

    async def handle_serve_output(self, request: web.Request) -> web.StreamResponse:
        if deny := self._check_stream_access(request, require_token_header=False, require_unlocked=False):
            return deny
        sub = request.match_info["subpath"].lstrip("/")
        target = (self.output_root / sub).resolve()
        if not target.is_relative_to(self.output_root) or not target.is_file():
            return web.json_response({"error": "Not found"}, status=404)
        return web.FileResponse(target)

    async def handle_berth_status(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        return web.json_response(await self.pipeline.telemetry())

    async def handle_berth_park_comfy(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        return web.json_response(await self.pipeline.berth.park_comfyui())

    async def handle_berth_stop_llm(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        return web.json_response(await self.pipeline.berth.stop_llm())

    async def handle_refresh_models(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        cfg = self.pipeline.config
        discovered = await asyncio.to_thread(self.pipeline.refresh_models)
        cfg.comfy.default_unet = _pick_existing(
            cfg.comfy.default_unet, discovered["all_unets"] or discovered["h3_unets"], "h3"
        )
        cfg.comfy.default_clip = _pick_existing(cfg.comfy.default_clip, discovered["text_encoders"], "minimax")
        cfg.comfy.default_video_vae = _pick_existing(cfg.comfy.default_video_vae, discovered["video_vaes"], "sol_vae")
        cfg.comfy.default_audio_vae = _pick_existing(cfg.comfy.default_audio_vae, discovered["audio_vaes"], "audio_vae")
        if cfg.comfy.default_tae_decoder != "auto":
            cfg.comfy.default_tae_decoder = _pick_existing(
                cfg.comfy.default_tae_decoder, discovered["tae_decoders"], "taehv"
            )
        cfg.live_preview.tae_decoder = cfg.comfy.default_tae_decoder
        comfy_reload: dict[str, Any] = {"ok": False, "skipped": True}
        if str(request.query.get("reload") or "").lower() in ("1", "true", "yes"):
            # Top-bar refresh: also make a running ComfyUI see new/removed files without a restart.
            try:
                yaml_path = self.pipeline.sync_extra_model_paths()
                if await self.pipeline.comfy.is_reachable():
                    comfy_reload = await self.pipeline.comfy.reload_model_paths(yaml_path)
            except Exception as exc:
                LOGGER.warning("ComfyUI model-path reload failed: %s", exc)
                comfy_reload = {"ok": False, "error": str(exc)}
        return web.json_response({
            "discovered_models": discovered,
            "stacks": self.pipeline.get_stacks_with_readiness(),
            "config": cfg.to_dict(),
            "comfy_reload": comfy_reload,
        })

    async def handle_update_settings(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        body = await request.json()
        cfg = self.pipeline.config
        # The UI autosaves on nearly every interaction and always sends an `llm` dict
        # (max_tokens is per-request only), so presence of a section is not a launch
        # change. Regenerate berth.toml only when the launch snapshot differs from
        # the one last written — settings OR artifact files may have changed.
        global _WRITTEN_BERTH_SNAPSHOT
        apply_config_patch(cfg, body, valid_edit_profiles=set(KREA2_EDIT_PROFILES.keys()))
        save_pipeline_config(cfg)
        snap = _berth_launch_snapshot(cfg)
        if snap != _WRITTEN_BERTH_SNAPSHOT:
            try:
                write_berth_toml(cfg)
                _WRITTEN_BERTH_SNAPSHOT = snap
            except Exception as exc:
                LOGGER.warning("Failed to refresh berth.toml after settings update: %s", exc)
        return web.json_response({
            "ok": True,
            "config": cfg.to_dict(),
            "comfy_launch": resolve_comfy_launch_flags(cfg),
        })

    # ---------- Stacks, Hugging Face Hub & Downloads ----------

    async def handle_list_stacks(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        cfg = self.pipeline.config
        return web.json_response({
            "stacks": self.pipeline.get_stacks_with_readiness(),
            "active_modality": cfg.active_modality,
            "active_video_stack_id": cfg.active_video_stack_id,
            "active_image_stack_id": cfg.active_image_stack_id,
        })

    async def handle_upsert_stack(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        body = await request.json()
        cfg = self.pipeline.config
        if not isinstance(body, dict) or not str(body.get("id") or "").strip():
            return web.json_response({"error": "Stack object with non-empty 'id' is required."}, status=400)
        stacks = upsert_stack(
            cfg,
            self.pipeline.stacks,
            body,
            mark_empty_edit_loras_unassigned=isinstance(body.get("components"), dict) and "edit_loras" in body["components"],
        )
        self.pipeline.stacks = stacks
        if body.get("activate"):
            mod = str(body.get("modality") or cfg.active_modality).lower()
            cfg.active_modality = mod if mod in ("video", "image") else cfg.active_modality
            if cfg.active_modality == "image":
                cfg.active_image_stack_id = str(body["id"])
            else:
                cfg.active_video_stack_id = str(body["id"])
            save_pipeline_config(cfg)
        return web.json_response({
            "ok": True,
            "stacks": self.pipeline.get_stacks_with_readiness(),
            "active_modality": cfg.active_modality,
            "active_video_stack_id": cfg.active_video_stack_id,
            "active_image_stack_id": cfg.active_image_stack_id,
        })

    async def handle_patch_stack(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        sid = request.match_info["id"]
        existing = get_stack(self.pipeline.stacks, sid)
        if not existing:
            return web.json_response({"error": f"Stack '{sid}' not found."}, status=404)
        body = await request.json()
        updated = dict(existing)
        for sec in ("components", "loader", "edit_defaults", "defaults"):
            if isinstance(body.get(sec), dict):
                merged = dict(updated.get(sec) or {})
                for k, v in body[sec].items():
                    if sec == "components" and k == "edit_loras" and isinstance(v, dict):
                        el = dict(merged.get("edit_loras") or {})
                        el.update(v)
                        merged["edit_loras"] = el
                    elif sec == "edit_defaults" and k == "profile_boosts" and isinstance(v, dict):
                        pb = dict(merged.get("profile_boosts") or {})
                        pb.update(v)
                        merged["profile_boosts"] = pb
                    else:
                        merged[k] = v
                updated[sec] = merged
        for scalar in ("name", "engine_badge", "est_vram_gib"):
            if scalar in body:
                updated[scalar] = body[scalar]
        self.pipeline.stacks = upsert_stack(
            self.pipeline.config,
            self.pipeline.stacks,
            updated,
            mark_empty_edit_loras_unassigned=isinstance(body.get("components"), dict) and "edit_loras" in body["components"],
        )
        cfg = self.pipeline.config
        cfg_dirty = False
        if body.get("activate"):
            mod = str(updated.get("modality") or "video")
            cfg.active_modality = mod
            if mod == "image":
                cfg.active_image_stack_id = sid
            else:
                cfg.active_video_stack_id = sid
            cfg_dirty = True
        if updated.get("adapter") == "minimax_h3" and sid == cfg.active_video_stack_id:
            comps = updated.get("components") or {}
            ldr = updated.get("loader") or {}
            if comps.get("unet"):
                cfg.comfy.default_unet = str(comps["unet"])
                cfg_dirty = True
            if comps.get("clip"):
                cfg.comfy.default_clip = str(comps["clip"])
                cfg_dirty = True
            if comps.get("video_vae"):
                cfg.comfy.default_video_vae = str(comps["video_vae"])
                cfg_dirty = True
            if comps.get("audio_vae"):
                cfg.comfy.default_audio_vae = str(comps["audio_vae"])
                cfg_dirty = True
            if ldr.get("unet_weight_dtype"):
                cfg.comfy.unet_weight_dtype = str(ldr["unet_weight_dtype"])
                cfg_dirty = True
            if ldr.get("compute_dtype"):
                cfg.comfy.compute_dtype = str(ldr["compute_dtype"])
                cfg_dirty = True
            if ldr.get("clip_device"):
                cfg.comfy.clip_device = str(ldr["clip_device"])
                cfg_dirty = True
            if "enable_fp16_accumulation" in ldr:
                cfg.comfy.enable_fp16_accumulation = bool(ldr["enable_fp16_accumulation"])
                cfg_dirty = True
        if cfg_dirty:
            save_pipeline_config(cfg)
        return web.json_response({
            "ok": True,
            "stack": {**updated, "readiness": evaluate_stack_readiness(updated, cfg.discovered_models or {})},
            "stacks": self.pipeline.get_stacks_with_readiness(),
            "active_modality": cfg.active_modality,
            "active_video_stack_id": cfg.active_video_stack_id,
            "active_image_stack_id": cfg.active_image_stack_id,
        })

    async def handle_delete_stack(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        sid = request.match_info["id"]
        existing = get_stack(self.pipeline.stacks, sid)
        if not existing:
            return web.json_response({"error": f"Stack '{sid}' not found."}, status=404)
        if existing.get("builtin"):
            return web.json_response({"error": "Built-in stacks cannot be deleted."}, status=400)
        stacks, deleted = delete_stack(self.pipeline.config, self.pipeline.stacks, sid)
        self.pipeline.stacks = stacks
        cfg = self.pipeline.config
        cfg_dirty = False
        if cfg.active_image_stack_id == sid:
            fallback_img = get_active_stack(cfg, stacks, "image")
            cfg.active_image_stack_id = fallback_img["id"] if fallback_img else ""
            cfg_dirty = True
        if cfg.active_video_stack_id == sid:
            fallback_vid = get_active_stack(cfg, stacks, "video")
            cfg.active_video_stack_id = fallback_vid["id"] if fallback_vid else ""
            cfg_dirty = True
        if cfg_dirty:
            save_pipeline_config(cfg)
        return web.json_response({
            "ok": deleted,
            "stacks": self.pipeline.get_stacks_with_readiness(),
            "active_modality": cfg.active_modality,
            "active_video_stack_id": cfg.active_video_stack_id,
            "active_image_stack_id": cfg.active_image_stack_id,
        })

    async def handle_stack_schema(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        sid = request.match_info["id"]
        st = get_stack(self.pipeline.stacks, sid)
        if not st:
            return web.json_response({"error": f"Stack '{sid}' not found."}, status=404)
        obj_info = None
        if await self.pipeline.comfy.is_reachable():
            try:
                obj_info = await self.pipeline.comfy.get_object_info(
                    ["KeystoneDiffusionModelLoader", "KeystoneKrea2Edit", "KeystoneKrea2EditOptions"]
                )
            except Exception:
                obj_info = None
        schema = build_stack_override_schema(st, self.pipeline.config.discovered_models or {}, obj_info)
        return web.json_response({"schema": schema, "stack": st})

    async def handle_hf_recipes(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        cfg = self.pipeline.config
        recipes = load_curated_recipes(cfg.discovered_models, cfg.hardware.vram_gib)
        return web.json_response({"recipes": recipes})

    async def handle_hf_search(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        q = request.query.get("q", "")
        category = request.query.get("category", "all")
        limit = int(request.query.get("limit", "20") or 20)
        try:
            results = await search_models(q, category=category, limit=limit, token=self._get_hf_token())
            return web.json_response({"results": results})
        except PermissionError as exc:
            return web.json_response({"error": str(exc)}, status=401)
        except Exception as exc:
            return web.json_response({"error": f"Hugging Face search failed: {exc}"}, status=502)

    async def handle_hf_repo(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        repo = request.query.get("repo", "")
        cfg = self.pipeline.config
        try:
            data = await inspect_repo_files(
                repo,
                discovered=cfg.discovered_models,
                gpu_vram_gib=cfg.hardware.vram_gib,
                token=self._get_hf_token(),
            )
            return web.json_response(data)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except PermissionError as exc:
            return web.json_response({"error": str(exc)}, status=401)
        except FileNotFoundError as exc:
            return web.json_response({"error": str(exc)}, status=404)
        except Exception as exc:
            return web.json_response({"error": f"Failed to inspect repo: {exc}"}, status=502)

    async def handle_hf_token_status(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        return web.json_response(self._hf_token_status())

    async def handle_hf_token_set(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=True):
            return deny
        body = await request.json()
        token = str(body.get("token") or "").strip()
        if not token:
            return web.json_response({"error": "Token is required."}, status=400)
        try:
            self.store.set_secret("hf_token", token)
        except VaultLockedError as exc:
            return web.json_response({"error": str(exc)}, status=423)
        return web.json_response({"ok": True, "hf_token": self._hf_token_status()})

    async def handle_hf_token_delete(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=True):
            return deny
        self.store.delete_secret("hf_token")
        return web.json_response({"ok": True, "hf_token": self._hf_token_status()})

    async def handle_list_downloads(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        return web.json_response({"downloads": self.downloads.list_jobs()})

    async def handle_enqueue_download(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        body = await request.json()
        repo_id = str(body.get("repo_id") or "").strip()
        repo_path = str(body.get("repo_path") or "").strip()
        subdir = str(body.get("subdir") or "diffusion_models").strip()
        if not repo_id or not repo_path:
            return web.json_response({"error": "repo_id and repo_path are required."}, status=400)
        job = await self.downloads.enqueue(
            repo_id=repo_id,
            repo_path=repo_path,
            subdir=subdir,
            filename=body.get("filename"),
            url=body.get("url"),
            expected_sha256=str(body.get("sha256") or ""),
            expected_size=int(body.get("size_bytes") or 0),
            bind_stack_id=body.get("bind_stack_id"),
            bind_slot=body.get("bind_slot"),
        )
        return web.json_response({"ok": True, "download": job})

    async def handle_enqueue_recipe(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        body = await request.json()
        recipe_id = str(body.get("recipe_id") or "").strip()
        rank = str(body.get("rank") or self.pipeline.config.krea2.preferred_lora_rank or "full").lower()
        selected_filenames = set(body.get("filenames") or [])
        local_bindings = body.get("local_bindings") if isinstance(body.get("local_bindings"), dict) else {}
        cfg = self.pipeline.config
        disc = cfg.discovered_models or {}
        recipes = load_curated_recipes(disc, cfg.hardware.vram_gib)
        rec = next((r for r in recipes if r.get("id") == recipe_id), None)
        if not rec:
            return web.json_response({"error": f"Recipe '{recipe_id}' not found."}, status=404)

        stack_tmpl = rec.get("stack_template")
        target_stack_id = str(body.get("bind_stack_id") or (stack_tmpl or {}).get("id") or "")
        if stack_tmpl and body.get("register_stack", True) and not get_stack(self.pipeline.stacks, target_stack_id):
            new_stack = {
                **stack_tmpl,
                "est_vram_gib": rec.get("est_vram_gib", 16.5),
                "components": {},
                "loader": {"unet_weight_dtype": "default", "compute_dtype": "bf16", "clip_device": "default", "enable_fp16_accumulation": True},
            }
            self.pipeline.stacks = upsert_stack(cfg, self.pipeline.stacks, new_stack)

        bucket_map = {
            "diffusion_models": set(str(x) for x in (disc.get("all_unets") or [])),
            "text_encoders": set(str(x) for x in (disc.get("text_encoders") or [])),
            "vae": set(str(x) for x in (disc.get("vaes") or [])),
            "loras": set(str(x) for x in (disc.get("loras") or [])),
            "vae_approx": set(str(x) for x in (disc.get("tae_decoders") or [])),
        }
        bound_local: dict[str, str] = {}
        enqueued = []
        for f in rec.get("files") or []:
            fname = str(f.get("filename") or "")
            subdir = str(f.get("subdir") or "diffusion_models")
            slot = str(f.get("slot") or "")

            # Apply explicit user-picked local weight for this slot (e.g. MiniMax H3 Video model for H3 Image stack)
            chosen_local = str(local_bindings.get(slot) or "").strip() if slot else ""
            if chosen_local:
                valid_bucket = bucket_map.get(subdir, set())
                if chosen_local not in valid_bucket:
                    return web.json_response(
                        {"error": f"Selected local weight '{chosen_local}' was not found in {subdir}/."},
                        status=400,
                    )
                updated_stacks, bound = bind_downloaded_asset_to_stacks(
                    cfg,
                    self.pipeline.stacks,
                    filename=chosen_local,
                    subdir=subdir,
                    stack_id=target_stack_id or None,
                    slot=slot,
                )
                if bound:
                    self.pipeline.stacks = updated_stacks
                bound_local[slot] = chosen_local
                continue

            if selected_filenames and fname not in selected_filenames:
                continue
            if not selected_filenames:
                if f.get("installed"):
                    matched = str(f.get("matched_local") or "")
                    if matched and slot and target_stack_id:
                        target_st = get_stack(self.pipeline.stacks, target_stack_id)
                        cur_val = str(((target_st or {}).get("components") or {}).get(slot) or "")
                        if not cur_val:
                            updated_stacks, bound = bind_downloaded_asset_to_stacks(
                                cfg,
                                self.pipeline.stacks,
                                filename=matched,
                                subdir=subdir,
                                stack_id=target_stack_id,
                                slot=slot,
                            )
                            if bound:
                                self.pipeline.stacks = updated_stacks
                    continue
                if f.get("rank") and f.get("rank") != rank and f.get("slot") != "edit_loras.identity_v1_2":
                    continue
            dl = await self.downloads.enqueue(
                repo_id=str(rec.get("repo") or ""),
                repo_path=str(f.get("repo_path") or ""),
                subdir=subdir,
                filename=fname,
                url=str(f.get("url") or ""),
                expected_size=int(float(f.get("size_gb") or 0) * (1024 ** 3)),
                bind_stack_id=target_stack_id or cfg.active_image_stack_id,
                bind_slot=slot,
            )
            enqueued.append(dl)
        return web.json_response({
            "ok": True,
            "downloads": enqueued,
            "bound_local": bound_local,
            "stacks": self.pipeline.get_stacks_with_readiness(),
        })

    async def handle_pause_download(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        job = await self.downloads.pause(request.match_info["id"])
        if not job:
            return web.json_response({"error": "Download not found."}, status=404)
        return web.json_response({"ok": True, "download": job})

    async def handle_resume_download(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        job = await self.downloads.resume(request.match_info["id"])
        if not job:
            return web.json_response({"error": "Download not found."}, status=404)
        return web.json_response({"ok": True, "download": job})

    async def handle_cancel_download(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        job = await self.downloads.cancel(request.match_info["id"])
        if not job:
            return web.json_response({"error": "Download not found."}, status=404)
        return web.json_response({"ok": True, "download": job})

    async def handle_get_settings(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        return web.json_response({"config": self.pipeline.config.to_dict()})

    async def handle_fs_browse(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        raw_path = (request.query.get("path") or "").strip()
        target = Path(raw_path).expanduser() if raw_path else Path.home()
        if not target.exists():
            target = Path.home()
        if target.is_file():
            target = target.parent
        try:
            resolved = target.resolve()
        except OSError:
            resolved = Path.home().resolve()

        shortcuts: list[dict[str, str]] = []
        seen_sc: set[str] = set()
        for label, cand in (
            ("Home", Path.home()),
            ("keystone Models", Path(self.pipeline.config.comfy.comfy_root) / "models"),
            ("~/models", Path.home() / "models"),
            ("/mnt", Path("/mnt")),
            ("Media", Path("/run/media")),
        ):
            if cand.is_dir():
                sp = str(cand.resolve())
                if sp not in seen_sc:
                    seen_sc.add(sp)
                    shortcuts.append({"label": label, "path": sp})

        entries: list[dict[str, Any]] = []
        try:
            children = sorted(resolved.iterdir(), key=lambda p: p.name.lower())
        except PermissionError:
            return web.json_response({"error": f"Permission denied: {resolved}"}, status=403)
        except OSError as exc:
            return web.json_response({"error": str(exc)}, status=400)

        comfy_markers = {"diffusion_models", "unet", "text_encoders", "clip", "vae", "loras", "vae_approx"}
        for child in children:
            if child.name.startswith("."):
                continue
            try:
                if not child.is_dir():
                    continue
                sub_names: set[str] = set()
                gguf_cnt = 0
                try:
                    for idx, item in enumerate(child.iterdir()):
                        if idx >= 80:
                            break
                        if item.is_dir():
                            sub_names.add(item.name.lower())
                        else:
                            if item.suffix.lower() == ".gguf":
                                gguf_cnt += 1
                except OSError:
                    pass
                entries.append(
                    {
                        "name": child.name,
                        "path": str(child.resolve()),
                        "is_dir": True,
                        "comfy_hint": bool(sub_names & comfy_markers),
                        "gguf_count": gguf_cnt,
                    }
                )
            except OSError:
                continue

        parent = str(resolved.parent) if resolved.parent != resolved else None
        return web.json_response(
            {
                "current": str(resolved),
                "parent": parent,
                "shortcuts": shortcuts,
                "entries": entries,
            }
        )

    async def handle_open_path(self, request: web.Request) -> web.Response:
        """Open an allowlisted local Studio directory (output, config, or state) in the OS file manager."""
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        body = await request.json() if request.can_read_body else {}
        target = str(body.get("target") or "").strip().lower()
        cfg = self.pipeline.config
        allowlist: dict[str, Path] = {
            "output": self.output_root,
            "config": Path(cfg.config_path).expanduser().resolve().parent,
            "state": Path(cfg.state_dir).expanduser().resolve(),
        }
        if target not in allowlist:
            return web.json_response(
                {"error": "Unsupported target. Must be one of: output, config, state."},
                status=400,
            )
        target_dir = allowlist[target]
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return web.json_response({"error": f"Could not access {target_dir}: {exc}"}, status=500)

        opened = False
        try:
            if sys.platform.startswith("linux"):
                launcher = shutil.which("xdg-open") or shutil.which("gio")
                if launcher:
                    cmd = [launcher, "open", str(target_dir)] if Path(launcher).name == "gio" else [launcher, str(target_dir)]
                    subprocess.Popen(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    opened = True
            elif sys.platform == "darwin":
                subprocess.Popen(
                    ["open", str(target_dir)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                opened = True
            elif os.name == "nt":
                os.startfile(str(target_dir))  # type: ignore[attr-defined]
                opened = True
        except Exception as exc:
            return web.json_response({"error": f"Failed to open {target_dir}: {exc}"}, status=500)

        return web.json_response({"ok": True, "opened": opened, "target": target, "path": str(target_dir)})

    # ---------- Reference Cluster ----------

    def _cluster_subject_or_404(self, sid: str) -> tuple[dict[str, Any] | None, web.Response | None]:
        subject = self.store.get_subject(sid)
        if not subject:
            return None, web.json_response({"error": "Subject not found"}, status=404)
        return subject, None

    async def handle_cluster_list(self, request: web.Request) -> web.Response:
        if denied := self._check_stream_access(request):
            return denied
        try:
            if self.cluster.recover_interrupted(set(self._refmod_jobs)):
                LOGGER.info("[refmod] Settled RefMod compiles the studio lost track of")
        except Exception as exc:  # listing must still work
            LOGGER.warning("[refmod] Compile recovery failed: %s", exc)
        return web.json_response({
            "subjects": self.cluster.list_public(),
            "limits": H3_LIMITS,
            "categories": list(CLUSTER_CATEGORIES),
            "roles": list(CLUSTER_ROLES),
            "refmod_defaults": REFMOD_DEFAULTS,
        })

    async def handle_cluster_create(self, request: web.Request) -> web.Response:
        if denied := self._check_stream_access(request):
            return denied
        body = await request.json()
        try:
            subject = self.cluster.create(body if isinstance(body, dict) else {})
        except ClusterError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({"subject": self.cluster.public(subject)})

    async def handle_cluster_update(self, request: web.Request) -> web.Response:
        if denied := self._check_stream_access(request):
            return denied
        body = await request.json()
        try:
            subject = self.cluster.update(request.match_info["id"], body if isinstance(body, dict) else {})
        except KeyError:
            return web.json_response({"error": "Subject not found"}, status=404)
        except ClusterError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        public = self.cluster.public(subject)
        await self.broadcast({"type": "cluster_update", "subject": public, "subject_id": public["id"]})
        return web.json_response({"subject": public})

    async def handle_cluster_delete(self, request: web.Request) -> web.Response:
        if denied := self._check_stream_access(request):
            return denied
        sid = request.match_info["id"]
        if not self.cluster.delete(sid):
            return web.json_response({"error": "Subject not found"}, status=404)
        await self.broadcast({"type": "cluster_update", "subject": None, "subject_id": sid, "deleted": True})
        return web.json_response({"ok": True})

    async def _cluster_ingest(self, sid: str, src: Path, filename: str, *, move: bool) -> dict[str, Any]:
        """File work in a worker thread, store update on the loop."""
        subject = self.store.get_subject(sid)
        if not subject:
            raise KeyError(sid)
        loop = asyncio.get_running_loop()
        records = await loop.run_in_executor(
            None,
            lambda: self.cluster.prepare_member(sid, src, filename, members=list(subject.get("members") or []), move=move),
        )
        return self.cluster.attach_members(sid, records)

    @staticmethod
    def _cluster_local_source(raw: Any) -> Path:
        """A local file the user pasted as a path (a file manager copy the browser passed
        only as text). Read only when it resolves to a regular, readable file of a type a
        subject takes, so a symlink named like media cannot pull in anything else."""
        text = str(raw or "").strip()
        path = Path(text)
        if not text or not path.is_absolute():
            raise ClusterError("Not an absolute file path.")
        try:
            src = path.resolve(strict=True)
        except (OSError, RuntimeError):
            raise ClusterError("File not found.") from None
        if not src.is_file():
            raise ClusterError("Not a file.")
        if cluster_kind_for(src) is None:
            raise ClusterError("Unsupported file type. Use an image, video or audio file.")
        if not os.access(src, os.R_OK):
            raise ClusterError("Permission denied.")
        return src

    async def handle_cluster_add_members(self, request: web.Request) -> web.Response:
        """Add media to a subject: multipart ``file`` fields, or JSON ``{"attachment_id"}``
        (a chat upload) / ``{"rel_path"}`` (a finished render) / ``{"local_paths": [...]}``
        (files pasted from a file manager)."""
        if denied := self._check_stream_access(request):
            return denied
        sid = request.match_info["id"]
        _, missing = self._cluster_subject_or_404(sid)
        if missing:
            return missing
        errors: list[str] = []
        subject: dict[str, Any] | None = None
        try:
            if (request.content_type or "").startswith("multipart/"):
                reader = await request.multipart()
                while True:
                    part = await reader.next()
                    if part is None:
                        break
                    if part.name != "file":
                        continue
                    orig = Path(part.filename or "upload").name
                    tmp = self.cluster.subject_dir(sid) / f".upload_{uuid.uuid4().hex[:10]}{Path(orig).suffix.lower()}"
                    tmp.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        with open(tmp, "wb") as f:
                            while chunk := await part.read_chunk(1 << 20):
                                f.write(chunk)
                        subject = await self._cluster_ingest(sid, tmp, orig, move=True)
                    except ClusterError as exc:
                        errors.append(f"{orig}: {exc}")
                    finally:
                        tmp.unlink(missing_ok=True)
            else:
                body = await request.json()
                if body.get("attachment_id"):
                    att = self.store.get_attachment(str(body["attachment_id"]))
                    src = Path(att["path"]).resolve() if att else None
                    if not att or not src or not src.is_relative_to(self.media_dir) or not src.is_file():
                        return web.json_response({"error": "Attachment not found"}, status=404)
                    subject = await self._cluster_ingest(sid, src, str(att.get("filename") or src.name), move=False)
                elif body.get("rel_path"):
                    src = (self.output_root / str(body["rel_path"]).lstrip("/")).resolve()
                    if not src.is_relative_to(self.output_root) or not src.is_file():
                        return web.json_response({"error": "Output file not found"}, status=404)
                    subject = await self._cluster_ingest(sid, src, src.name, move=False)
                elif "local_paths" in body:
                    paths = body.get("local_paths")
                    if not isinstance(paths, list) or not paths or len(paths) > sum(H3_LIMITS.values()):
                        return web.json_response(
                            {"error": f"local_paths takes 1 to {sum(H3_LIMITS.values())} paths."}, status=400)
                    for raw in paths:
                        shown = Path(str(raw or "")).name or str(raw)
                        try:
                            src = self._cluster_local_source(raw)
                            subject = await self._cluster_ingest(sid, src, src.name, move=False)
                        except ClusterError as exc:
                            errors.append(f"{shown}: {exc}")
                        except OSError as exc:
                            errors.append(f"{shown}: {exc.strerror or exc}")
                else:
                    return web.json_response(
                        {"error": "Send files, attachment_id, rel_path or local_paths."}, status=400)
        except KeyError:
            return web.json_response({"error": "Subject not found"}, status=404)
        except ClusterError as exc:
            errors.append(str(exc))
        if subject is None:
            return web.json_response({"error": "; ".join(errors) or "No file received."}, status=400)
        public = self.cluster.public(subject)
        await self.broadcast({"type": "cluster_update", "subject": public, "subject_id": sid})
        return web.json_response({"subject": public, "errors": errors})

    async def handle_cluster_update_member(self, request: web.Request) -> web.Response:
        if denied := self._check_stream_access(request):
            return denied
        sid, mid = request.match_info["id"], request.match_info["mid"]
        body = await request.json()
        try:
            if "move" in body:
                subject = self.cluster.move_member(sid, mid, int(body.get("move") or 0))
            else:
                subject = self.cluster.update_member(sid, mid, body)
        except KeyError:
            return web.json_response({"error": "Not found"}, status=404)
        except (ClusterError, TypeError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        public = self.cluster.public(subject)
        await self.broadcast({"type": "cluster_update", "subject": public, "subject_id": sid})
        return web.json_response({"subject": public})

    async def handle_cluster_delete_member(self, request: web.Request) -> web.Response:
        if denied := self._check_stream_access(request):
            return denied
        sid, mid = request.match_info["id"], request.match_info["mid"]
        try:
            subject = self.cluster.delete_member(sid, mid)
        except KeyError:
            return web.json_response({"error": "Not found"}, status=404)
        public = self.cluster.public(subject)
        await self.broadcast({"type": "cluster_update", "subject": public, "subject_id": sid})
        return web.json_response({"subject": public})

    async def handle_cluster_member_file(self, request: web.Request) -> web.StreamResponse:
        if denied := self._check_stream_access(request, require_token_header=False, require_unlocked=True):
            return denied
        subject = self.store.get_subject(request.match_info["id"])
        p = self.cluster.member_file(subject, request.match_info["mid"]) if subject else None
        if p is None:
            return web.json_response({"error": "Not found"}, status=404)
        return web.FileResponse(p, headers={"Cache-Control": "private, max-age=3600"})

    async def handle_cluster_member_thumb(self, request: web.Request) -> web.StreamResponse:
        if denied := self._check_stream_access(request, require_token_header=False, require_unlocked=True):
            return denied
        subject = self.store.get_subject(request.match_info["id"])
        mid = request.match_info["mid"]
        p = None
        if subject:
            p = self.cluster.member_file(subject, mid, thumb=True)
            member = next((m for m in subject.get("members") or [] if m.get("id") == mid), {})
            if p is None and member.get("kind") == "image":
                p = self.cluster.member_file(subject, mid)
        if p is None:
            return web.json_response({"error": "Not found"}, status=404)
        return web.FileResponse(p, headers={"Cache-Control": "private, max-age=3600"})

    def _video_vae_names(self) -> tuple[str, str]:
        cfg = self.pipeline.config
        stack = (
            get_stack(self.pipeline.stacks, cfg.active_video_stack_id)
            or get_active_stack(cfg, self.pipeline.stacks, modality="video")
        )
        comps = (stack or {}).get("components") or {}
        return (
            str(comps.get("video_vae") or cfg.comfy.default_video_vae or ""),
            str(comps.get("audio_vae") or cfg.comfy.default_audio_vae or ""),
        )

    async def _queue_refmod_compile(self, subject: dict[str, Any], settings: Any = None) -> tuple[str, dict[str, Any]]:
        """Queue Keystone Create RefMod for a subject's enabled media on ComfyUI.

        Returns (compile prompt id, updated subject). Raises RefModCompileError."""
        sid = str(subject["id"])
        counts = {k: len(enabled_members(subject, (k,))) for k in H3_LIMITS}
        if not any(counts.values()):
            raise RefModCompileError("Enable at least one image, clip or audio file first.")
        over = [f"{counts[k]} {k} (max {H3_LIMITS[k]})" for k in H3_LIMITS if counts[k] > H3_LIMITS[k]]
        if over:
            raise RefModCompileError("Too many enabled files: " + ", ".join(over))
        video_vae, audio_vae = self._video_vae_names()
        need = []
        if (counts["image"] or counts["video"]) and not video_vae:
            need.append("Video VAE")
        if counts["audio"] and not audio_vae:
            need.append("Audio VAE")
        if need:
            raise RefModCompileError(f"The MiniMax H3 Video stack has no {' or '.join(need)}. Open Models to select one.")
        try:
            result = await self.pipeline.create_refmod(subject, video_vae=video_vae, audio_vae=audio_vae, settings=settings)
        except (ValueError, FileNotFoundError) as exc:
            raise RefModCompileError(str(exc)) from None
        except Exception as exc:
            LOGGER.exception("RefMod compile submit failed")
            raise RefModCompileError(f"Could not queue the compile on ComfyUI: {exc}", status=502) from None
        pid = str(result["prompt_id"])
        self._refmod_jobs[pid] = {
            "subject_id": sid,
            "create_node_id": str(result["meta"]["create_node_id"]),
            "details": None,
            "workflow": result["workflow"],
            "dependents": [],  # render prompt ids queued behind this compile
        }
        subject = self.cluster.mark_compiling(sid, pid, result["meta"]["settings"])
        LOGGER.info("[refmod] [%s] Queued RefMod compile for @%s (%s)", pid[:8], subject.get("handle"),
                    ", ".join(f"{v} {k}" for k, v in result["meta"]["counts"].items() if v))
        await self.broadcast({"type": "cluster_update", "subject": self.cluster.public(subject), "subject_id": sid})
        return pid, subject

    async def _ensure_subject_refmods(self, subject_ids: list[str]) -> list[tuple[str, str]]:
        """Compile, ahead of a render, every subject RefMod that is missing, stale or failed.

        Returns (compile prompt id, handle) pairs the render must follow. ComfyUI runs
        prompts in order, so a render queued after them loads the freshly saved files
        (the RefMod loader's cache key is the file's mtime). A subject that is already
        compiling is followed, not compiled twice. Raises RefModCompileError."""
        waits: list[tuple[str, str]] = []
        for sid in dict.fromkeys(str(x) for x in subject_ids):
            subject = self.store.get_subject(sid)
            if not subject or refmod_ready(subject):
                continue
            rm = subject.get("refmod") or {}
            handle = str(subject.get("handle") or sid)
            running = str(rm.get("prompt_id") or "")
            if rm.get("status") == "compiling" and running in self._refmod_jobs:
                waits.append((running, handle))
                continue
            self._drop_superseded_refmod(sid)
            try:
                pid, _ = await self._queue_refmod_compile(subject, rm.get("settings"))
            except RefModCompileError as exc:
                raise RefModCompileError(f"@{handle} has no up-to-date RefMod and it could not be compiled: {exc}",
                                         status=exc.status) from None
            waits.append((pid, handle))
        return waits

    def _drop_superseded_refmod(self, sid: str) -> None:
        """Delete a stale or failed RefMod file before recompiling it, so a failed compile
        cannot leave a render loading the old one, unless a queued render still uses it."""
        name = refmod_name(sid)
        if any(name in ((j.get("meta") or {}).get("refmods") or []) for j in self._active_comfy_jobs()):
            return
        try:
            self.cluster.refmod_path(sid).unlink(missing_ok=True)
        except (OSError, ValueError) as exc:
            LOGGER.warning("[refmod] could not remove the old RefMod for %s: %s", sid, exc)

    async def _fail_refmod_dependents(self, job: dict[str, Any], handle: str, err: str) -> None:
        """A compile failed: renders queued behind it are taken off ComfyUI's queue and failed."""
        for rpid in job.get("dependents") or []:
            try:
                await self.pipeline.comfy.delete_queue_item(rpid)
            except Exception:
                pass
            try:
                rjob = self.store.get_job_by_prompt_id(rpid)
            except VaultLockedError:
                rjob = None
            if rjob and rjob.get("status") in ("queued", "running"):
                await self._fail_comfy_job(rpid, f"The RefMod for @{handle} could not be compiled: {err}")

    async def handle_cluster_compile(self, request: web.Request) -> web.Response:
        """Compile a subject's enabled media into a RefMod (Keystone Create RefMod on ComfyUI)."""
        if denied := self._check_stream_access(request):
            return denied
        sid = request.match_info["id"]
        subject, missing = self._cluster_subject_or_404(sid)
        if missing:
            return missing
        body = await request.json() if request.can_read_body else {}
        rm = subject.get("refmod") or {}
        if rm.get("status") == "compiling" and rm.get("prompt_id") in self._refmod_jobs:
            return web.json_response({"error": "This subject is already compiling."}, status=409)
        try:
            pid, subject = await self._queue_refmod_compile(subject, (body or {}).get("settings") or rm.get("settings"))
        except RefModCompileError as exc:
            return web.json_response({"error": str(exc)}, status=exc.status)
        return web.json_response({"subject": self.cluster.public(subject), "prompt_id": pid})

    async def handle_cluster_remove_refmod(self, request: web.Request) -> web.Response:
        if denied := self._check_stream_access(request):
            return denied
        sid = request.match_info["id"]
        try:
            subject = self.cluster.remove_refmod(sid)
        except KeyError:
            return web.json_response({"error": "Subject not found"}, status=404)
        for pid, job in list(self._refmod_jobs.items()):
            if job.get("subject_id") == sid:  # a running compile now just writes an orphan we drop on finish
                job["discard"] = True
        public = self.cluster.public(subject)
        await self.broadcast({"type": "cluster_update", "subject": public, "subject_id": sid})
        return web.json_response({"subject": public})

    def _restart_marker_path(self) -> Path:
        return Path(self.pipeline.config.state_dir) / "pids" / "studio.restart"

    async def handle_restart_server(self, request: web.Request) -> web.Response:
        """Restart only the Studio server (ComfyUI/Berth untouched).

        Requires a supervisor that relaunches on the marker file
        (start_stack.sh sets KEYSTONE_SUPERVISED=1); unsupervised, exiting
        would leave no server at all, so refuse instead.
        """
        if deny := self._check_stream_access(request, require_unlocked=True):
            return deny
        body = await request.json() if request.can_read_body else {}
        if not isinstance(body, dict) or body.get("confirm") is not True:
            return web.json_response(
                {"error": "Explicit confirmation required (confirm: true)."}, status=400,
            )
        if os.environ.get("KEYSTONE_SUPERVISED") != "1":
            return web.json_response(
                {"error": "Studio was not started under start_stack.sh, so it cannot relaunch itself. "
                          "Restart it from that terminal instead."},
                status=409,
            )
        if self._active_chat_cancel:
            return web.json_response(
                {"error": "A chat generation is active. Stop it before restarting the server."}, status=409,
            )
        marker = self._restart_marker_path()
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(f"{os.getpid()}\n", encoding="utf-8")
        except OSError as exc:
            return web.json_response({"error": f"Cannot write restart marker: {exc}"}, status=500)

        async def _exit_for_restart() -> None:
            await asyncio.sleep(0.5)  # let the 200 response flush first
            LOGGER.info("[system] Studio restart requested via UI; exiting for supervisor relaunch")
            os.kill(os.getpid(), signal.SIGTERM)

        t = asyncio.create_task(_exit_for_restart())
        self._bg_tasks.add(t)
        t.add_done_callback(self._bg_tasks.discard)
        return web.json_response({"ok": True, "restarting": True})

    async def handle_reset_data(self, request: web.Request) -> web.Response:
        """Reset Keystone settings, stacks, chat/job history, and cached media without removing model files."""
        if deny := self._check_stream_access(request, require_unlocked=True):
            return deny
        body = await request.json() if request.can_read_body else {}
        if body.get("confirm") is not True:
            return web.json_response(
                {"error": "Explicit confirmation required (confirm: true)."},
                status=400,
            )

        if self._active_chat_cancel:
            self._active_chat_cancel.set()
        self._last_prompt_id = None
        self._job_timing.clear()

        cleared_downloads = await self.downloads.reset_all()
        include_cluster = body.get("include_cluster") is True
        deleted_rows = self.store.reset_all(include_subjects=include_cluster)
        removed_cluster = 0
        if include_cluster:
            for job in self._refmod_jobs.values():
                job["discard"] = True
            removed_cluster = self.cluster.wipe_files()

        removed_media = 0
        for cache_root in (self.media_dir, self.thumb_dir):
            root_res = cache_root.resolve()
            if not root_res.is_dir():
                continue
            for item in list(root_res.iterdir()):
                try:
                    resolved = item.resolve()
                    if not resolved.is_relative_to(root_res):
                        continue
                    if resolved.is_file() or item.is_symlink():
                        item.unlink(missing_ok=True)
                        removed_media += 1
                except OSError:
                    pass

        fresh_cfg = self.pipeline.reset_to_defaults()
        LOGGER.info(
            "[reset] Studio reset complete (db=%s, media=%d, downloads=%d, cluster=%s; models & outputs preserved)",
            deleted_rows,
            removed_media,
            cleared_downloads,
            f"{removed_cluster} files removed" if include_cluster else "kept",
        )
        await self.broadcast({"type": "studio_reset"})
        return web.json_response({
            "ok": True,
            "deleted": deleted_rows,
            "cleared_downloads": cleared_downloads,
            "removed_media_files": removed_media,
            "cluster_kept": not include_cluster,
            "removed_cluster_files": removed_cluster,
            "config": fresh_cfg.to_dict(),
            "stacks": self.pipeline.get_stacks_with_readiness(),
        })

    async def handle_update_model_stores(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        body = await request.json()
        cfg = self.pipeline.config
        if "comfy_model_dirs" in body and isinstance(body["comfy_model_dirs"], list):
            cfg.model_stores.comfy_model_dirs = [
                str(Path(str(d)).expanduser().resolve())
                for d in body["comfy_model_dirs"]
                if str(d).strip() and Path(str(d)).expanduser().is_dir()
            ]
        if "llm_model_dirs" in body and isinstance(body["llm_model_dirs"], list):
            cfg.model_stores.llm_model_dirs = [
                str(Path(str(d)).expanduser().resolve())
                for d in body["llm_model_dirs"]
                if str(d).strip() and Path(str(d)).expanduser().is_dir()
            ]

        discovered = await asyncio.to_thread(self.pipeline.refresh_models)
        yaml_path = self.pipeline.sync_extra_model_paths()
        self.pipeline.save_config()

        comfy_reload = {"ok": False, "skipped": True}
        if await self.pipeline.comfy.is_reachable():
            comfy_reload = await self.pipeline.comfy.reload_model_paths(yaml_path)

        try:
            write_berth_toml(cfg)
            _record_berth_snapshot(cfg)
        except Exception as exc:
            LOGGER.warning("Failed to update berth.toml after model store update: %s", exc)

        return web.json_response(
            {
                "ok": True,
                "model_stores": cfg.model_stores.__dict__,
                "discovered_models": discovered,
                "extra_model_paths_file": str(yaml_path),
                "comfy_reload": comfy_reload,
                "config": cfg.to_dict(),
            }
        )

    async def handle_apply_llm(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        return await self._apply_llm_body(await request.json())

    async def handle_llm_preset(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        preset_name = str((await request.json()).get("preset") or "")
        preset = LLM_PRESETS.get(preset_name)
        if preset is None:
            return web.json_response({"error": f"Unknown LLM preset: {preset_name}"}, status=400)
        return await self._apply_llm_body(dict(preset))

    async def _apply_llm_body(self, body: dict[str, Any]) -> web.Response:
        llm = self.pipeline.config.llm
        backend = str(body.get("backend") or llm.backend or "llamacpp").strip().lower()
        if backend not in ("llamacpp", "ninfer"):
            return web.json_response(
                {"error": f"Unsupported LLM backend: {backend}. Use 'llamacpp' or 'ninfer'."},
                status=400,
            )
        if backend == "ninfer":
            npath = str(body.get("ninfer_model_path") or llm.ninfer_model_path or "")
            if not npath or not Path(npath).is_file():
                return web.json_response({"error": "Pick a .ninfer model for the NInfer engine."}, status=400)
        # Settings that only shape the chat request (applied per message) vs. settings baked
        # into the engine command line (need the engine restarted).
        launch_keys = ("backend", "model_path", "mmproj_path", "draft_model_path", "model_alias", "kv_cache_type", "context_length",
                       "cpu_embed", "cpu_mmproj", "video_fps", "speculation", "spec_draft_n_max",
                       "cache_reuse", "batch_size", "ubatch_size", "cache_ram_mib",
                       *NINFER_LAUNCH_KEYS)
        before = {k: getattr(llm, k, None) for k in launch_keys}
        llm.backend = backend
        apply_ninfer_settings(llm, body)

        for key in (
            "model_path",
            "mmproj_path",
            "draft_model_path",
            "model_alias",
            "kv_cache_type",
            "reasoning_strength",
        ):
            if key in body and body[key] is not None:
                setattr(llm, key, str(body[key]))
        for key in ("context_length", "max_tokens"):
            if key in body and body[key] is not None:
                setattr(llm, key, int(body[key]))
        for key, lo, hi in (
            ("cache_reuse", 0, 4096),
            ("batch_size", 256, 8192),
            ("ubatch_size", 128, 2048),
            ("cache_ram_mib", -1, 32768),
        ):
            if key in body and body[key] is not None:
                setattr(llm, key, max(lo, min(hi, int(body[key]))))
        for key in ("cpu_embed", "cpu_mmproj"):
            if key in body and body[key] is not None:
                setattr(llm, key, bool(body[key]))
        if "video_fps" in body and body["video_fps"] is not None:
            llm.video_fps = float(body["video_fps"])
        if body.get("speculation") is not None:
            spec = str(body["speculation"]).strip().lower()
            llm.speculation = spec if spec in LLAMACPP_SPEC_MODES else "auto"
        if body.get("spec_draft_n_max") is not None:
            llm.spec_draft_n_max = max(0, min(32, int(body["spec_draft_n_max"])))

        if body.get("model_path") and not body.get("model_alias"):
            llm.model_alias = Path(llm.model_path).stem.lower().replace(" ", "-")

        await asyncio.to_thread(self.pipeline.refresh_models)
        self.pipeline.save_config()
        berth = self.pipeline.berth
        changed = sorted(k for k in launch_keys if getattr(llm, k, None) != before[k])
        reload_res: dict[str, Any] = {"ok": True, "changed": changed}
        model_id = self.pipeline.config.llm.active_model_id()
        if not changed:
            # Thinking strength / max tokens travel with each chat request: nothing to restart.
            ok, model_ready = True, True
            note = None  # applies to the next message; nothing to restart
        elif not await berth.is_gateway_reachable():
            # Fallback mode: Keystone launches llama-server itself on each LLM turn, from the
            # current config. Stopping it is enough; the next chat turn starts it fresh.
            await berth.stop_llm()
            try:
                write_berth_toml(self.pipeline.config)
                _record_berth_snapshot(self.pipeline.config)
            except Exception as exc:
                LOGGER.warning("Failed to update berth.toml after LLM change: %s", exc)
            reload_res.update({"mode": "fallback", "stopped": True})
            ok, model_ready = True, False
            note = "Saved. The LLM restarts with the new settings on your next chat message."
        else:
            reload_res.update(await berth.reload_llm_engine())
            model_ready = model_id in await berth.served_model_ids()
            reloaded = bool(reload_res.get("daemon_reloaded") or reload_res.get("gateway_reloaded"))
            ok = bool(reload_res.get("ok", True)) and reloaded
            if model_ready:
                note = None
            elif reloaded:
                note = "Engine is (re)loading the model in the background; chat waits for it automatically."
            else:
                note = (
                    "Berth did not pick up the new model config — run stop_stack.sh --all && "
                    "start_stack.sh, then chat. No background load was started."
                )
        LOGGER.info("[llm] Settings applied (%s)", ", ".join(changed) if changed else "per-request only")
        candidate_drafts = [
            d["path"] for d in (self.pipeline.config.discovered_models.get("draft_gguf_items") or []) if d.get("path")
        ]
        card_gib = float(self.pipeline.config.hardware.vram_gib or 24.0)
        return web.json_response(
            {
                "ok": ok,
                "reload": reload_res,
                "model_ready": model_ready,
                "note": note,
                "speculation": (
                    ninfer_speculation_report(llm, card_gib) if llm.is_ninfer()
                    else llamacpp_speculation_report(llm, card_gib, candidate_drafts=candidate_drafts)
                ),
                "config": self.pipeline.config.to_dict(),
                "discovered_models": self.pipeline.config.discovered_models,
            }
        )

    async def handle_ws(self, request: web.Request) -> web.StreamResponse:
        denied = self._check_stream_access(request, require_token_header=False, require_unlocked=False)
        if denied:
            return denied
        ws = web.WebSocketResponse(heartbeat=25.0)
        await ws.prepare(request)
        self._ws_clients.add(ws)
        try:
            t = await self.pipeline.telemetry()
            await ws.send_str(json.dumps({"type": "telemetry", "data": t}))
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    if msg.data == "ping":
                        await ws.send_str('{"type":"pong"}')
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            self._ws_clients.discard(ws)
        return ws


_LOOPBACK_HOSTNAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"})


def _split_host_header(host: str) -> str:
    """Hostname part of a Host header (port and IPv6 brackets removed), lowercased."""
    raw = (host or "").strip().lower()
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end] if end > 0 else raw
    if raw.count(":") == 1:
        raw = raw.rsplit(":", 1)[0]
    return raw.rstrip(".")


def host_header_allowed(host: str | None, configured_host: str = "127.0.0.1") -> bool:
    """DNS-rebinding guard. A page on attacker.example whose DNS is re-pointed at 127.0.0.1
    is same-origin to itself, so Origin / Sec-Fetch-Site checks pass and GET / would hand it
    a session token; its Host header still names the attacker's domain. Accept loopback
    names, IP literals (cannot be rebound), the configured bind host, and any extra names in
    KEYSTONE_ALLOWED_HOSTS (comma separated). No Host header = not a browser: allowed."""
    if host is None:
        return True
    name = _split_host_header(host)
    if not name:
        return False
    if name in _LOOPBACK_HOSTNAMES:
        return True
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        pass
    allowed = {_split_host_header(configured_host)}
    allowed.update(
        _split_host_header(h) for h in os.environ.get("KEYSTONE_ALLOWED_HOSTS", "").split(",") if h.strip()
    )
    return name in allowed


def create_app(
    pipeline: KeystonePipeline | None = None,
    store: StudioStore | None = None,
) -> web.Application:
    pipe = pipeline or load_pipeline()
    db_path = Path(pipe.config.state_dir) / "studio.db"
    st = store or StudioStore(db_path)
    srv = StudioServer(pipe, st)
    pipe.subscribe_events(srv.on_comfy_event)

    @web.middleware
    async def host_guard(request: web.Request, handler):
        if not host_header_allowed(request.headers.get("Host"), str(pipe.config.host or "127.0.0.1")):
            LOGGER.warning("[security] Rejected request with Host %r (DNS-rebinding guard; "
                           "add trusted names to KEYSTONE_ALLOWED_HOSTS)", request.headers.get("Host"))
            return web.json_response({"error": "Host not allowed"}, status=421)
        return await handler(request)

    app = web.Application(client_max_size=512 * 1024 * 1024, middlewares=[host_guard])
    app["studio_server"] = srv
    app["pipeline"] = pipe
    app["store"] = st

    app.router.add_get("/", srv.handle_index)
    app.router.add_get("/api/vault/status", srv.handle_vault_status)
    app.router.add_post("/api/vault/lock", srv.handle_vault_lock)
    app.router.add_post("/api/vault/unlock", srv.handle_vault_unlock)
    app.router.add_get("/api/bootstrap", srv.handle_bootstrap)
    app.router.add_get("/api/conversations", srv.handle_list_conversations)
    app.router.add_post("/api/conversations", srv.handle_create_conversation)
    app.router.add_patch("/api/conversations/{id}", srv.handle_update_conversation)
    app.router.add_delete("/api/conversations/{id}", srv.handle_delete_conversation)
    app.router.add_get("/api/conversations/{id}/messages", srv.handle_get_messages)
    app.router.add_patch("/api/messages/{id}", srv.handle_update_message)
    app.router.add_delete("/api/messages/{id}", srv.handle_delete_message)
    app.router.add_post("/api/messages/{id}/branch", srv.handle_branch_message)
    app.router.add_post("/api/media/upload", srv.handle_media_upload)
    app.router.add_post("/api/media/from-output", srv.handle_stage_output_as_attachment)
    app.router.add_post("/api/media/last-frame", srv.handle_extract_last_frame)
    app.router.add_post("/api/media/concat", srv.handle_concat_media)
    app.router.add_get("/api/timeline", srv.handle_get_timeline)
    app.router.add_put("/api/timeline", srv.handle_put_timeline)
    app.router.add_get("/api/media/{id}", srv.handle_get_media)
    app.router.add_get("/api/media/{id}/thumb", srv.handle_get_media_thumb)
    app.router.add_post("/api/chat/stream", srv.handle_chat_stream)
    app.router.add_get("/api/cluster", srv.handle_cluster_list)
    app.router.add_post("/api/cluster", srv.handle_cluster_create)
    app.router.add_patch("/api/cluster/{id}", srv.handle_cluster_update)
    app.router.add_delete("/api/cluster/{id}", srv.handle_cluster_delete)
    app.router.add_post("/api/cluster/{id}/members", srv.handle_cluster_add_members)
    app.router.add_patch("/api/cluster/{id}/members/{mid}", srv.handle_cluster_update_member)
    app.router.add_delete("/api/cluster/{id}/members/{mid}", srv.handle_cluster_delete_member)
    app.router.add_get("/api/cluster/{id}/members/{mid}", srv.handle_cluster_member_file)
    app.router.add_get("/api/cluster/{id}/members/{mid}/thumb", srv.handle_cluster_member_thumb)
    app.router.add_post("/api/cluster/{id}/refmod", srv.handle_cluster_compile)
    app.router.add_delete("/api/cluster/{id}/refmod", srv.handle_cluster_remove_refmod)
    app.router.add_post("/api/workflow/preview", srv.handle_workflow_preview)
    app.router.add_post("/api/generate", srv.handle_generate)
    app.router.add_post("/api/cancel", srv.handle_cancel)
    app.router.add_get("/api/outputs", srv.handle_list_outputs)
    app.router.add_get("/api/outputs/{subpath:.*}", srv.handle_serve_output)
    app.router.add_get("/api/berth/status", srv.handle_berth_status)
    app.router.add_post("/api/berth/park-comfy", srv.handle_berth_park_comfy)
    app.router.add_post("/api/berth/stop-llm", srv.handle_berth_stop_llm)
    app.router.add_get("/api/models", srv.handle_refresh_models)
    app.router.add_get("/api/stacks", srv.handle_list_stacks)
    app.router.add_post("/api/stacks", srv.handle_upsert_stack)
    app.router.add_patch("/api/stacks/{id}", srv.handle_patch_stack)
    app.router.add_delete("/api/stacks/{id}", srv.handle_delete_stack)
    app.router.add_get("/api/stacks/{id}/schema", srv.handle_stack_schema)
    app.router.add_get("/api/hf/recipes", srv.handle_hf_recipes)
    app.router.add_get("/api/hf/search", srv.handle_hf_search)
    app.router.add_get("/api/hf/repo", srv.handle_hf_repo)
    app.router.add_get("/api/hf/token", srv.handle_hf_token_status)
    app.router.add_post("/api/hf/token", srv.handle_hf_token_set)
    app.router.add_delete("/api/hf/token", srv.handle_hf_token_delete)
    app.router.add_get("/api/downloads", srv.handle_list_downloads)
    app.router.add_post("/api/downloads", srv.handle_enqueue_download)
    app.router.add_post("/api/downloads/recipe", srv.handle_enqueue_recipe)
    app.router.add_post("/api/downloads/{id}/pause", srv.handle_pause_download)
    app.router.add_post("/api/downloads/{id}/resume", srv.handle_resume_download)
    app.router.add_post("/api/downloads/{id}/cancel", srv.handle_cancel_download)
    app.router.add_get("/api/fs/browse", srv.handle_fs_browse)
    app.router.add_post("/api/system/open-path", srv.handle_open_path)
    app.router.add_post("/api/system/reset", srv.handle_reset_data)
    app.router.add_post("/api/system/restart", srv.handle_restart_server)
    app.router.add_post("/api/model-stores", srv.handle_update_model_stores)
    app.router.add_post("/api/llm/apply", srv.handle_apply_llm)
    app.router.add_post("/api/llm/preset", srv.handle_llm_preset)
    app.router.add_post("/api/settings", srv.handle_update_settings)
    app.router.add_get("/api/settings", srv.handle_get_settings)
    app.router.add_post("/api/vault/rotate", srv.handle_vault_rotate)
    app.router.add_get("/ws", srv.handle_ws)
    app.router.add_static("/static", WEB_DIR, show_index=False)

    async def on_response_prepare(request: web.Request, response: web.StreamResponse) -> None:
        if request.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"

    async def on_startup(_app: web.Application) -> None:
        await pipe.start()
        srv._telemetry_task = asyncio.create_task(srv._telemetry_loop(), name="studio_telemetry")
        srv._watchdog_task = asyncio.create_task(srv._watchdog_loop(), name="comfy_job_watchdog")

    async def on_cleanup(_app: web.Application) -> None:
        if srv._watchdog_task:
            srv._watchdog_task.cancel()
            try:
                await srv._watchdog_task
            except asyncio.CancelledError:
                pass
        if srv._telemetry_task:
            srv._telemetry_task.cancel()
            try:
                await srv._telemetry_task
            except asyncio.CancelledError:
                pass
        for t in list(srv._bg_tasks):
            t.cancel()
        if srv._bg_tasks:
            await asyncio.gather(*list(srv._bg_tasks), return_exceptions=True)
        await srv.downloads.close()
        await pipe.close()
        st.close()

    app.on_response_prepare.append(on_response_prepare)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


def main() -> None:
    verbose = os.environ.get("STUDIO_VERBOSE") == "1"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
    )
    if not verbose:
        logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
    app = create_app()
    cfg = app["pipeline"].config
    LOGGER.info("[keystone] WebUI ready on http://%s:%d", cfg.host, cfg.port)
    web.run_app(
        app,
        host=cfg.host,
        port=cfg.port,
        access_log=logging.getLogger("aiohttp.access") if verbose else None,
        print=None,
    )


if __name__ == "__main__":
    main()
