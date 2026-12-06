"""keystone local aiohttp backend (REST + SSE + WebSocket live preview multiplexer)."""
from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import os
import re
import secrets
import shutil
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

from pipeline import H3GenerationRequest, H3ImageGenerationRequest, Krea2GenerationRequest, load_pipeline
from pipeline.config import (
    GENERATION_PRESETS,
    H3_ASPECT_RATIOS,
    HARDWARE_PROFILES,
    _pick_existing,
    discover_local_models,
    normalize_attention_preset,
    is_valid_aspect_ratio,
    parse_aspect_ratio_wh,
    save_pipeline_config,
)
from pipeline.berth import (
    NINFER_LAUNCH_KEYS,
    apply_ninfer_settings,
    ninfer_speculation_report,
    resolve_comfy_launch_flags,
    write_berth_toml,
)
from pipeline.gguf_meta import speculation_args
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
from pipeline.vision_llm import H3_IMAGE_PROMPT_PRESETS, KREA2_PROMPT_PRESETS, PROMPT_PRESETS, apply_attachment_trims
from pipeline.loader import KeystonePipeline
from server.downloads import DownloadManager
from server.store import StudioStore
from server.vault import VaultError, VaultLockedError

LOGGER = logging.getLogger("keystone.server")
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
        self._last_prompt_id: str | None = None
        self._job_timing: dict[str, dict[str, Any]] = {}
        self._watchdog_task: asyncio.Task[None] | None = None
        self._comfy_unreachable_since: float | None = None
        self._job_missing_since: dict[str, float] = {}
        self._unlock_failures: dict[str, list[float]] = {}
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
                    str(job.get("mode") or "").upper().startswith(("KREA2", "H3_IMG"))
                    or (job.get("meta") or {}).get("modality") == "image"
                    or (job.get("meta") or {}).get("adapter") in ("krea2_turbo_kredit", "minimax_h3_image")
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
            if pid in in_queue:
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
            or ("image" if raw_mode.startswith(("KREA2", "H3_IMG")) else cfg.active_modality)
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
            or (cfg.h3_image.aspect_ratio if img_adapter == "minimax_h3_image" else cfg.krea2.aspect_ratio)
            or "16:9"
        )
        aspect_ratio = str(body.get("aspect_ratio") or (default_img_ar if modality == "image" else cfg.generation.aspect_ratio) or "9:16")
        try:
            if modality == "image" and img_adapter == "minimax_h3_image":
                default_mp = cfg.h3_image.megapixels
                megapixels = round(max(0.5, min(16.0, float(body.get("megapixels") if body.get("megapixels") is not None else default_mp))), 2)
            else:
                default_mp = cfg.krea2.megapixels if modality == "image" else cfg.cf3090.megapixels
                megapixels = round(max(0.1, min(2.0, float(body.get("megapixels") if body.get("megapixels") is not None else default_mp))), 2)
        except (TypeError, ValueError, AttributeError):
            megapixels = 4.0 if (modality == "image" and img_adapter == "minimax_h3_image") else (1.0 if modality == "image" else 0.4)
        try:
            if modality == "image" and img_adapter == "minimax_h3_image":
                default_st = cfg.h3_image.steps
            else:
                default_st = cfg.krea2.steps if modality == "image" else cfg.generation.steps
            steps = max(1, min(50, int(body.get("steps") if body.get("steps") is not None else default_st)))
        except (TypeError, ValueError):
            steps = 6 if (modality == "image" and img_adapter == "minimax_h3_image") else (8 if modality == "image" else 6)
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
            if preset in H3_IMAGE_PROMPT_PRESETS or preset in KREA2_PROMPT_PRESETS or preset not in PROMPT_PRESETS:
                preset = "auto_official"
        use_video_audio = bool(body.get("use_video_audio", cfg.generation.use_video_audio))
        self.store.update_conversation(cid, h3_mode=mode, preset=preset)

        history = self.store.list_messages(cid)
        user_msg = self.store.add_message(cid, "user", user_text, attachments=attachments)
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
            "[llm] Chat | mode=%s preset=%s refs=%d dur=%gs ar=%s mp=%s steps=%s snap=%s keep_audio=%s",
            mode, preset, len(attachments), duration, aspect_ratio, megapixels, steps, h3_snap, use_video_audio,
        )
        try:
            async for ev in self.pipeline.enhance_prompt(
                history=history,
                user_text=user_text,
                attachments=attachments,
                preset=preset,
                default_mode=mode,
                default_duration=duration,
                default_aspect_ratio=aspect_ratio,
                default_megapixels=megapixels,
                default_steps=steps,
                default_snap=h3_snap,
                use_video_audio=use_video_audio,
                modality=modality,
                edit_profile=edit_profile,
                image_adapter=(img_adapter if modality == "image" else None),
                cancel_event=cancel_ev,
            ):
                if ev["type"] == "done":
                    a_msg = self.store.add_message(
                        cid,
                        "assistant",
                        ev["content"],
                        reasoning=ev["reasoning"],
                        h3_meta=ev["parsed"],
                        attachments=attachments,
                        metrics=ev["metrics"],
                        parent_id=user_msg["id"],
                    )
                    p_info = ev["parsed"]
                    m_info = ev["metrics"]
                    spec_note = (
                        f" | draft {m_info['draft_accepted']}/{m_info['draft_tokens']} accepted"
                        if m_info.get("draft_tokens") else ""
                    )
                    LOGGER.info(
                        "[llm] Done in %ss | %s tok (%s t/s; decode %s t/s, prefill %s tok @ %s t/s%s) | Mode=%s %ss %s",
                        m_info.get("elapsed_s", 0),
                        m_info.get("completion_tokens", 0),
                        m_info.get("tok_per_s", 0),
                        m_info.get("decode_tok_per_s", "?"),
                        m_info.get("prefill_tokens", "?"),
                        m_info.get("prefill_tok_per_s", "?"),
                        spec_note,
                        p_info.get("mode", mode),
                        p_info.get("duration", duration),
                        p_info.get("aspect_ratio", aspect_ratio),
                    )
                    await send_sse({"type": "assistant_message", "message": a_msg, "parsed": ev["parsed"], "metrics": ev["metrics"]})
                else:
                    if not await send_sse(ev):
                        cancel_ev.set()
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
        has_refs = bool(ref_images or ref_videos or ref_audios)
        effective_mode = requested_mode or ("REF2VA" if has_refs else "T2VA")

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
            prompt=str(body.get("prompt") or "").strip(),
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
            sampler_name=str(body.get("sampler_name") or cfg.generation.sampler_name or "er_sde"),
            scheduler=str(body.get("scheduler") or cfg.generation.scheduler or "power_shift"),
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

        if explicit_adapter in ("minimax_h3_image", "krea2_turbo_kredit"):
            if stack and stack.get("adapter") == explicit_adapter:
                return explicit_adapter, stack
            matched = next((s for s in self.pipeline.stacks if s.get("adapter") == explicit_adapter), stack)
            return explicit_adapter, matched

        if explicit_stack and explicit_stack.get("adapter") in ("minimax_h3_image", "krea2_turbo_kredit"):
            return str(explicit_stack["adapter"]), explicit_stack

        if raw_mode.startswith("H3_IMG"):
            if stack and stack.get("adapter") == "minimax_h3_image":
                return "minimax_h3_image", stack
            matched = next((s for s in self.pipeline.stacks if s.get("adapter") == "minimax_h3_image"), stack)
            return "minimax_h3_image", matched

        if raw_mode.startswith("KREA2"):
            if stack and stack.get("adapter") == "krea2_turbo_kredit":
                return "krea2_turbo_kredit", stack
            matched = next((s for s in self.pipeline.stacks if s.get("adapter") == "krea2_turbo_kredit"), stack)
            return "krea2_turbo_kredit", matched

        adapter = (stack or {}).get("adapter") or "krea2_turbo_kredit"
        if adapter not in ("minimax_h3_image", "krea2_turbo_kredit"):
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
            str(body.get("aspect_ratio") or defs.get("aspect_ratio") or cfg.h3_image.aspect_ratio or "16:9"),
            "16:9",
        )
        mp_raw = body.get("megapixels") if body.get("megapixels") is not None else defs.get("megapixels", cfg.h3_image.megapixels)
        mp_val = round(max(0.5, min(16.0, float(mp_raw or 4.0))), 2)
        steps_raw = body.get("steps") if body.get("steps") is not None else defs.get("steps", cfg.h3_image.steps)
        steps_val = max(1, min(50, int(steps_raw or 6)))
        denoise_raw = body.get("denoise") if body.get("denoise") is not None else defs.get("denoise", cfg.h3_image.denoise)
        denoise_val = round(max(0.05, min(1.0, float(denoise_raw if denoise_raw is not None else 0.75))), 2)
        anchor_ref = bool(
            body["anchor_ref_latents"]
            if "anchor_ref_latents" in body and body["anchor_ref_latents"] is not None
            else defs.get("anchor_ref_latents", cfg.h3_image.anchor_ref_latents)
        )
        match_src = bool(
            body["match_source_size"]
            if "match_source_size" in body and body["match_source_size"] is not None
            else defs.get("match_source_size", cfg.h3_image.match_source_size)
        )
        if not ref_images:
            eff_mode = "H3_IMG_T2I"
        elif requested_mode in ("H3_IMG_T2I", "H3_IMG_I2I", "H3_IMG_REF"):
            eff_mode = requested_mode
        else:
            eff_mode = "H3_IMG_REF"

        loras_in = body["loras"] if "loras" in body and body["loras"] is not None else cfg.h3_image.loras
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
            sampler_name=str(body.get("sampler_name") or defs.get("sampler_name") or cfg.h3_image.sampler_name or "euler"),
            scheduler=str(body.get("scheduler") or defs.get("scheduler") or cfg.h3_image.scheduler or "simple"),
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
        edit_profile = str(body.get("edit_profile") or ed.get("active_profile") or "identity_v2_restage")
        if edit_profile not in KREA2_EDIT_PROFILES:
            edit_profile = "identity_v2_restage"
        bypass_edit = bool(body.get("bypass_edit", ed.get("bypass_edit", False)))
        eff_mode = "KREA2_EDIT" if (ref_images and not bypass_edit and requested_mode != "KREA2_T2I") else "KREA2_T2I"
        loras_in = body["loras"] if "loras" in body and body["loras"] is not None else cfg.krea2.loras
        req = Krea2GenerationRequest(
            prompt=str(body.get("prompt") or "").strip(),
            mode=eff_mode,
            aspect_ratio=raw_ar,
            megapixels=mp_val,
            steps=steps_val,
            seed=int(body["seed"]) if body.get("seed") is not None else int(cfg.generation.seed),
            batch_size=batch_val,
            sampler_name=str(body.get("sampler_name") or cfg.krea2.sampler_name or "euler"),
            scheduler=str(body.get("scheduler") or cfg.krea2.scheduler or "simple"),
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
            hybrid_strength=float(body.get("hybrid_strength") if body.get("hybrid_strength") is not None else ed.get("hybrid_strength", 0.6)),
            ref_boost=float(body["ref_boost"]) if body.get("ref_boost") is not None else None,
            ref_boost_first=float(body.get("ref_boost_first") if body.get("ref_boost_first") is not None else ed.get("ref_boost_first", 1.0)),
            grounding_px=int(body.get("grounding_px") if body.get("grounding_px") is not None else ed.get("grounding_px", 768)),
            fit_mode=str(body.get("fit_mode") or ed.get("fit_mode") or "fit"),
            ref_position=str(body.get("ref_position") or ed.get("ref_position") or "auto (recipe)"),
            ref_position_first=str(body.get("ref_position_first") or ed.get("ref_position_first") or "auto (recipe)"),
            bypass_edit=bypass_edit,
            ref_images=ref_images,
            loras=list(loras_in or []),
            lora_quantized_layers=body.get("lora_quantized_layers") or cfg.generation.lora_quantized_layers,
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
            is_image = raw_mode.startswith(("KREA2", "H3_IMG")) or self.pipeline.config.active_modality == "image"
        if is_image:
            img_adapter, img_stack = self._resolve_image_adapter(body)
            if img_adapter == "minimax_h3_image":
                h3img_req, _, stack_id = self._h3_image_request_from_body(body, stack=img_stack)
                graph, meta = self.pipeline.build_h3_image_workflow(h3img_req, stack_id=stack_id, stage_paths=False)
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
        req, _ = self._request_from_body(body)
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
            is_image = raw_mode.startswith(("KREA2", "H3_IMG")) or self.pipeline.config.active_modality == "image"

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

        req, attachments = self._request_from_body(body)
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
            u_msg = self.store.add_message(cid, "user", req.prompt, attachments=attachments)
            created_message = self.store.add_message(
                cid,
                "assistant",
                req.prompt,
                h3_meta={
                    "mode": req.mode,
                    "duration": req.duration,
                    "aspect_ratio": req.aspect_ratio,
                    "enhanced_prompt": req.prompt,
                },
                attachments=attachments,
                parent_id=u_msg["id"],
            )
            mid = created_message["id"]

        created_jobs: list[dict[str, Any]] = []
        for idx in range(1, batch_count + 1):
            run_req = H3GenerationRequest(**{**req.__dict__, "seed": req.seed if (idx == 1 and req.seed >= 0) else -1})
            result = await self.pipeline.create_video(run_req, stage_paths=True)
            m = result["meta"]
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

        return web.json_response({"jobs": created_jobs, "conversation_id": cid, "message": created_message})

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
            asyncio.create_task(self._reconcile_cancelled_jobs(running_pids))
        return web.json_response(
            {
                "chat_cancelled": chat_cancelled,
                "comfy_interrupted": comfy_interrupted,
                "cancelled_jobs": cancelled_ids,
                "scope": scope,
            }
        )

    async def handle_list_outputs(self, request: web.Request) -> web.Response:
        items: list[dict[str, Any]] = []
        if self.output_root.is_dir():
            for p in self.output_root.rglob("*"):
                if not p.is_file():
                    continue
                if p.suffix.lower() not in (".mp4", ".webm", ".mkv", ".png", ".jpg", ".webp"):
                    continue
                rel = str(p.relative_to(self.output_root))
                st = p.stat()
                items.append(
                    {
                        "filename": p.name,
                        "rel_path": rel,
                        "url": f"/api/outputs/{rel}",
                        "kind": "video" if p.suffix.lower() in (".mp4", ".webm", ".mkv") else "image",
                        "size_mb": round(st.st_size / (1024 ** 2), 2),
                        "mtime": st.st_mtime,
                    }
                )
        items.sort(key=lambda x: x["mtime"], reverse=True)
        return web.json_response({"outputs": items[:200]})

    async def handle_serve_output(self, request: web.Request) -> web.StreamResponse:
        sub = request.match_info["subpath"].lstrip("/")
        target = (self.output_root / sub).resolve()
        if not target.is_relative_to(self.output_root) or not target.is_file():
            return web.json_response({"error": "Not found"}, status=404)
        return web.FileResponse(target)

    async def handle_berth_status(self, request: web.Request) -> web.Response:
        return web.json_response(await self.pipeline.telemetry())

    async def handle_berth_park_comfy(self, request: web.Request) -> web.Response:
        return web.json_response(await self.pipeline.berth.park_comfyui())

    async def handle_berth_stop_llm(self, request: web.Request) -> web.Response:
        return web.json_response(await self.pipeline.berth.stop_llm())

    async def handle_refresh_models(self, request: web.Request) -> web.Response:
        if deny := self._check_stream_access(request, require_unlocked=False):
            return deny
        cfg = self.pipeline.config
        discovered = self.pipeline.refresh_models()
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
        body = await request.json()
        cfg = self.pipeline.config
        if "active_modality" in body and str(body["active_modality"]).lower() in ("video", "image"):
            cfg.active_modality = str(body["active_modality"]).lower()
        if "active_video_stack_id" in body and body["active_video_stack_id"]:
            cfg.active_video_stack_id = str(body["active_video_stack_id"])
        if "active_image_stack_id" in body and body["active_image_stack_id"]:
            cfg.active_image_stack_id = str(body["active_image_stack_id"])
        for sec_name, target in (
            ("hardware", cfg.hardware),
            ("attention", cfg.attention),
            ("cf3090", cfg.cf3090),
            ("generation", cfg.generation),
            ("krea2", cfg.krea2),
            ("h3_image", cfg.h3_image),
            ("live_preview", cfg.live_preview),
            ("ui", cfg.ui),
            ("llm", cfg.llm),
            ("comfy", cfg.comfy),
            ("model_stores", cfg.model_stores),
        ):
            sub = body.get(sec_name)
            if isinstance(sub, dict):
                for k, v in sub.items():
                    if not hasattr(target, k):
                        continue
                    if sec_name == "hardware":
                        if k == "profile":
                            p_str = str(v or "rtx_3090_24gb")
                            setattr(target, k, p_str if p_str in HARDWARE_PROFILES else "custom")
                        elif k == "vram_gib":
                            try:
                                setattr(target, k, round(max(4.0, min(256.0, float(v))), 1))
                            except (TypeError, ValueError):
                                pass
                        elif k == "vram_guard_max_mp":
                            try:
                                setattr(target, k, round(max(0.1, min(2.0, float(v))), 2))
                            except (TypeError, ValueError):
                                pass
                        elif k == "vram_guard_max_duration":
                            try:
                                setattr(target, k, round(max(1.0, min(150.0, float(v))), 1))
                            except (TypeError, ValueError):
                                pass
                        elif k == "allow_vae_preview":
                            setattr(target, k, bool(v))
                        else:
                            setattr(target, k, str(v or ""))
                        continue
                    if sec_name == "attention" and k == "preset":
                        setattr(target, k, normalize_attention_preset(v))
                        continue
                    if sec_name == "live_preview" and k == "vae_preview":
                        setattr(target, k, str(v) if cfg.hardware.allow_vae_preview else "off")
                        continue
                    if sec_name == "live_preview" and k == "pip_auto_open":
                        setattr(target, k, bool(v))
                        continue
                    if sec_name == "ui":
                        if k == "chat_display":
                            if str(v) in ("auto", "open", "collapsed"):
                                setattr(target, k, str(v))
                        elif k in ("pip_auto_open", "sidebar_collapsed", "video_muted"):
                            setattr(target, k, bool(v))
                        elif k == "theme":
                            t = str(v or "").strip()
                            if t:
                                setattr(target, k, t)
                        elif k == "custom_theme" and isinstance(v, dict):
                            allowed_keys = {
                                "scheme", "bg", "bg_elev", "bg_card", "border",
                                "text", "text_dim", "accent", "text_on_accent",
                                "green", "amber", "red", "radius", "border_w",
                                "font", "blur",
                            }
                            clean_ct: dict[str, Any] = {}
                            for ck, cv in v.items():
                                if ck not in allowed_keys:
                                    continue
                                if ck == "scheme":
                                    clean_ct[ck] = "light" if str(cv).lower() == "light" else "dark"
                                elif ck == "radius":
                                    try:
                                        clean_ct[ck] = max(0, min(20, int(cv)))
                                    except (TypeError, ValueError):
                                        pass
                                elif ck == "border_w":
                                    try:
                                        clean_ct[ck] = max(1, min(3, int(cv)))
                                    except (TypeError, ValueError):
                                        pass
                                elif ck == "blur":
                                    clean_ct[ck] = bool(cv)
                                elif ck == "font":
                                    f_val = str(cv or "sans").lower()
                                    if f_val in ("sans", "mono", "serif"):
                                        clean_ct[ck] = f_val
                                else:
                                    s_val = str(cv or "").strip()
                                    if re.fullmatch(r"#[0-9a-fA-F]{3,8}", s_val):
                                        clean_ct[ck] = s_val
                            setattr(target, k, clean_ct)
                        continue
                    if sec_name == "generation" and k == "seed":
                        try:
                            s_val = int(v)
                            setattr(target, k, -1 if s_val < 0 else min((1 << 50) - 1, s_val))
                        except (TypeError, ValueError):
                            pass
                        continue
                    if sec_name == "generation" and k == "loras" and isinstance(v, list):
                        clean_loras: list[dict[str, Any]] = []
                        for row in v:
                            if not isinstance(row, dict):
                                continue
                            name = str(row.get("lora") or row.get("name") or "").strip()
                            if not name:
                                continue
                            try:
                                strength = round(float(row.get("strength", 1.0)), 3)
                            except (TypeError, ValueError):
                                strength = 1.0
                            is_on = bool(row["on"]) if "on" in row else bool(row.get("enabled", True))
                            clean_loras.append({"on": is_on, "lora": name, "strength": strength})
                        setattr(target, k, clean_loras)
                        continue
                    if sec_name == "generation" and k == "steps":
                        try:
                            setattr(target, k, max(1, min(50, int(v))))
                        except (TypeError, ValueError):
                            pass
                        continue
                    if sec_name == "generation" and k == "aspect_ratio":
                        ar_str = str(v or "").strip()
                        if is_valid_aspect_ratio(ar_str):
                            setattr(target, k, ar_str)
                        continue
                    if sec_name in ("krea2", "h3_image") and k == "aspect_ratio":
                        ar_str = str(v or "").strip()
                        if is_valid_aspect_ratio(ar_str):
                            setattr(target, k, ar_str)
                        continue
                    if sec_name == "cf3090" and k == "megapixels":
                        try:
                            setattr(target, k, round(max(0.1, min(2.0, float(v))), 2))
                        except (TypeError, ValueError):
                            pass
                        continue
                    if sec_name == "krea2":
                        if k == "native_preview_enabled":
                            setattr(target, k, bool(v))
                            continue
                        if k == "native_preview_method":
                            m = str(v or "auto").lower()
                            if m in ("auto", "latent2rgb", "taesd", "none"):
                                setattr(target, k, m)
                            continue
                        if k == "native_preview_size":
                            try:
                                setattr(target, k, max(128, min(1024, int(v))))
                            except (TypeError, ValueError):
                                pass
                            continue
                    if sec_name == "h3_image":
                        if k == "mode":
                            m = str(v or "H3_IMG_T2I").upper()
                            if m in ("H3_IMG_T2I", "H3_IMG_I2I", "H3_IMG_REF"):
                                setattr(target, k, m)
                            continue
                        if k == "megapixels":
                            try:
                                setattr(target, k, round(max(0.5, min(16.0, float(v))), 2))
                            except (TypeError, ValueError):
                                pass
                            continue
                        if k == "steps":
                            try:
                                setattr(target, k, max(1, min(50, int(v))))
                            except (TypeError, ValueError):
                                pass
                            continue
                        if k == "denoise":
                            try:
                                setattr(target, k, round(max(0.05, min(1.0, float(v))), 2))
                            except (TypeError, ValueError):
                                pass
                            continue
                        if k in ("anchor_ref_latents", "match_source_size"):
                            setattr(target, k, bool(v))
                            continue
                    if sec_name == "comfy":
                        if k == "ram_profile":
                            rp = str(v or "auto").lower()
                            if rp in ("auto", "conservative", "balanced", "performance", "custom"):
                                setattr(target, k, rp)
                            continue
                        if k == "cache_mode":
                            cm = str(v or "auto").lower()
                            if cm in ("auto", "ram", "lru", "none"):
                                setattr(target, k, cm)
                            continue
                        if k == "prefetch_weights":
                            setattr(target, k, v if isinstance(v, bool) else str(v).lower() in ("1", "true", "on", "yes"))
                            continue
                        if k == "prefetch_max_gib":
                            try:
                                setattr(target, k, round(max(0.0, min(64.0, float(v))), 1))
                            except (TypeError, ValueError):
                                pass
                            continue
                        if k == "disable_pinned_memory":
                            pm = str(v or "auto").lower()
                            if pm in ("auto", "on", "off"):
                                setattr(target, k, pm)
                            continue
                        if k in ("cache_ram_active_gb", "cache_ram_inactive_gb", "vram_headroom_gb"):
                            try:
                                cap = 16.0 if k == "vram_headroom_gb" else 512.0
                                setattr(target, k, round(max(0.0, min(cap, float(v))), 1))
                            except (TypeError, ValueError):
                                pass
                            continue
                        if k == "cache_lru_size":
                            try:
                                setattr(target, k, max(1, min(32, int(v))))
                            except (TypeError, ValueError):
                                pass
                            continue
                    setattr(target, k, v)
        lp_sub = body.get("live_preview") if isinstance(body.get("live_preview"), dict) else {}
        ui_sub = body.get("ui") if isinstance(body.get("ui"), dict) else {}
        if "pip_auto_open" in lp_sub:
            cfg.ui.pip_auto_open = bool(cfg.live_preview.pip_auto_open)
        elif "pip_auto_open" in ui_sub:
            cfg.live_preview.pip_auto_open = bool(cfg.ui.pip_auto_open)
        save_pipeline_config(cfg)
        if isinstance(body.get("comfy"), dict) or any(
            k in (body.get("krea2") or {}) for k in ("native_preview_enabled", "native_preview_method", "native_preview_size")
        ):
            try:
                write_berth_toml(cfg)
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
        deleted_rows = self.store.reset_all()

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
            "[reset] Studio reset complete (db=%s, media=%d, downloads=%d; models & outputs preserved)",
            deleted_rows,
            removed_media,
            cleared_downloads,
        )
        await self.broadcast({"type": "studio_reset"})
        return web.json_response({
            "ok": True,
            "deleted": deleted_rows,
            "cleared_downloads": cleared_downloads,
            "removed_media_files": removed_media,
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

        discovered = self.pipeline.refresh_models()
        yaml_path = self.pipeline.sync_extra_model_paths()
        self.pipeline.save_config()

        comfy_reload = {"ok": False, "skipped": True}
        if await self.pipeline.comfy.is_reachable():
            comfy_reload = await self.pipeline.comfy.reload_model_paths(yaml_path)

        try:
            write_berth_toml(cfg)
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
        body = await request.json()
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
        launch_keys = ("backend", "model_path", "mmproj_path", "model_alias", "kv_cache_type", "context_length",
                       "cpu_embed", "cpu_mmproj", "video_fps", "speculation", "spec_draft_n_max",
                       *NINFER_LAUNCH_KEYS)
        before = {k: getattr(llm, k, None) for k in launch_keys}
        llm.backend = backend
        apply_ninfer_settings(llm, body)

        for key in (
            "model_path",
            "mmproj_path",
            "model_alias",
            "kv_cache_type",
            "reasoning_strength",
        ):
            if key in body and body[key] is not None:
                setattr(llm, key, str(body[key]))
        for key in ("context_length", "max_tokens"):
            if key in body and body[key] is not None:
                setattr(llm, key, int(body[key]))
        for key in ("cpu_embed", "cpu_mmproj"):
            if key in body and body[key] is not None:
                setattr(llm, key, bool(body[key]))
        if "video_fps" in body and body["video_fps"] is not None:
            llm.video_fps = float(body["video_fps"])
        if body.get("speculation") is not None:
            spec = str(body["speculation"]).strip().lower()
            llm.speculation = spec if spec in ("auto", "mtp", "ngram", "off") else "auto"
        if body.get("spec_draft_n_max") is not None:
            llm.spec_draft_n_max = max(0, min(8, int(body["spec_draft_n_max"])))

        if body.get("model_path") and not body.get("model_alias"):
            llm.model_alias = Path(llm.model_path).stem.lower().replace(" ", "-")

        self.pipeline.refresh_models()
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
        return web.json_response(
            {
                "ok": ok,
                "reload": reload_res,
                "model_ready": model_ready,
                "note": note,
                "speculation": (
                    ninfer_speculation_report(llm) if llm.is_ninfer()
                    else speculation_args(llm.model_path, llm.speculation, int(llm.spec_draft_n_max or 0))[1]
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


def create_app(
    pipeline: KeystonePipeline | None = None,
    store: StudioStore | None = None,
) -> web.Application:
    pipe = pipeline or load_pipeline()
    db_path = Path(pipe.config.state_dir) / "studio.db"
    st = store or StudioStore(db_path)
    srv = StudioServer(pipe, st)
    pipe.subscribe_events(srv.on_comfy_event)

    app = web.Application(client_max_size=512 * 1024 * 1024)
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
    app.router.add_get("/api/media/{id}", srv.handle_get_media)
    app.router.add_get("/api/media/{id}/thumb", srv.handle_get_media_thumb)
    app.router.add_post("/api/chat/stream", srv.handle_chat_stream)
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
    app.router.add_post("/api/model-stores", srv.handle_update_model_stores)
    app.router.add_post("/api/llm/apply", srv.handle_apply_llm)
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
        if srv._telemetry_task:
            srv._telemetry_task.cancel()
            try:
                await srv._telemetry_task
            except asyncio.CancelledError:
                pass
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
