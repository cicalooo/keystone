"""Async resumable Hugging Face weight downloader with .part isolation, SHA-256 & safetensors checks."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Coroutine

import aiohttp

from pipeline.config import _safetensors_comfy_quant_ok
from pipeline.hf_hub import build_hf_resolve_url
from pipeline.stacks import bind_downloaded_asset_to_stacks

LOGGER = logging.getLogger("keystone.downloads")

BroadcastFn = Callable[[dict[str, Any]], Coroutine[Any, Any, None]]
TokenLookupFn = Callable[[], str | None]


def _resolve_target_dir(pipeline, subdir: str) -> Path:
    cfg = pipeline.config
    clean = str(subdir or "diffusion_models").strip("/")
    if clean in ("llm", "llm_gguf"):
        dirs = list(cfg.model_stores.llm_model_dirs or [])
        if dirs:
            return Path(dirs[0]).expanduser()
        return Path(cfg.comfy.comfy_root) / "models" / "llm"

    dirs = list(cfg.model_stores.comfy_model_dirs or [])
    if dirs:
        root = Path(dirs[0]).expanduser()
        base = (root / "models") if (root / "models").is_dir() and not (root / "diffusion_models").is_dir() else root
        return base / clean
    return Path(cfg.comfy.comfy_root) / "models" / clean


class DownloadManager:
    """Manages queued/resumable model downloads with .part isolation and hot-reload."""

    def __init__(
        self,
        *,
        pipeline,
        state_dir: str | Path,
        broadcast: BroadcastFn | None = None,
        token_lookup: TokenLookupFn | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.state_dir = Path(state_dir).expanduser()
        self.manifest_path = self.state_dir / "downloads.json"
        self.broadcast = broadcast
        self.token_lookup = token_lookup
        self._jobs: dict[str, dict[str, Any]] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._load_manifest()

    def _load_manifest(self) -> None:
        if not self.manifest_path.is_file():
            return
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            for item in raw.get("downloads") or []:
                if isinstance(item, dict) and item.get("id"):
                    if item.get("status") == "downloading":
                        item["status"] = "paused"
                    self._jobs[str(item["id"])] = item
        except (OSError, json.JSONDecodeError):
            pass

    def _save_manifest(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_suffix(".json.tmp")
        payload = {"version": 1, "downloads": list(self._jobs.values())}
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, indent=2))
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        os.chmod(tmp, 0o600)
        tmp.replace(self.manifest_path)

    async def _emit(self, event_type: str, job: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
        if not self.broadcast:
            return
        msg: dict[str, Any] = {"type": event_type, "download": dict(job)}
        if extra:
            msg.update(extra)
        try:
            await self.broadcast(msg)
        except Exception:
            pass

    def list_jobs(self) -> list[dict[str, Any]]:
        return sorted(self._jobs.values(), key=lambda j: float(j.get("created_at") or 0.0), reverse=True)

    def get_job(self, dl_id: str) -> dict[str, Any] | None:
        item = self._jobs.get(dl_id)
        return dict(item) if item else None

    async def enqueue(
        self,
        *,
        repo_id: str,
        repo_path: str,
        subdir: str,
        filename: str | None = None,
        url: str | None = None,
        expected_sha256: str = "",
        expected_size: int = 0,
        bind_stack_id: str | None = None,
        bind_slot: str | None = None,
        auto_start: bool = True,
        reuse_existing: bool = True,
    ) -> dict[str, Any]:
        safe_name = Path(filename or repo_path).name
        if not safe_name or safe_name in (".", ".."):
            raise ValueError("Invalid target filename.")
        target_dir = _resolve_target_dir(self.pipeline, subdir)
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_path = (target_dir / safe_name).resolve()
        if not dest_path.is_relative_to(target_dir.resolve()):
            raise ValueError("Path traversal blocked.")
        part_path = Path(str(dest_path) + ".part")

        # Deduplicate concurrent active downloads targeting the exact same destination
        for existing in self._jobs.values():
            if existing.get("dest_path") == str(dest_path) and existing.get("status") in ("queued", "downloading"):
                if bind_stack_id:
                    existing["bind_stack_id"] = bind_stack_id
                if bind_slot:
                    existing["bind_slot"] = bind_slot
                self._save_manifest()
                return dict(existing)

        # Reuse valid existing file on disk cleanly instead of re-downloading or overwriting
        if (
            reuse_existing
            and dest_path.is_file()
            and not part_path.is_file()
            and (dest_path.suffix.lower() != ".safetensors" or _safetensors_comfy_quant_ok(dest_path))
        ):
            file_sz = dest_path.stat().st_size
            dl_id = f"dl_{uuid.uuid4().hex[:10]}"
            job = {
                "id": dl_id,
                "repo_id": repo_id,
                "repo_path": repo_path,
                "filename": safe_name,
                "subdir": subdir,
                "url": url or build_hf_resolve_url(repo_id, repo_path),
                "dest_path": str(dest_path),
                "part_path": str(part_path),
                "expected_sha256": expected_sha256,
                "expected_size": file_sz,
                "bytes_done": file_sz,
                "bytes_total": file_sz,
                "speed_bps": 0,
                "status": "done",
                "error": "",
                "bind_stack_id": bind_stack_id or "",
                "bind_slot": bind_slot or "",
                "created_at": time.time(),
                "finished_at": time.time(),
            }
            self._jobs[dl_id] = job
            discovered = await asyncio.to_thread(self.pipeline.refresh_models)
            yaml_path = self.pipeline.sync_extra_model_paths()
            if await self.pipeline.comfy.is_reachable():
                await self.pipeline.comfy.reload_model_paths(yaml_path)
            updated_stacks, bound = bind_downloaded_asset_to_stacks(
                self.pipeline.config,
                self.pipeline.stacks,
                filename=safe_name,
                subdir=subdir,
                stack_id=bind_stack_id or None,
                slot=bind_slot or None,
            )
            if bound:
                self.pipeline.stacks = updated_stacks
            self._save_manifest()
            await self._emit(
                "download_done",
                job,
                {
                    "discovered_models": discovered,
                    "stacks": self.pipeline.get_stacks_with_readiness(),
                },
            )
            return dict(job)

        dl_id = f"dl_{uuid.uuid4().hex[:10]}"
        job = {
            "id": dl_id,
            "repo_id": repo_id,
            "repo_path": repo_path,
            "filename": safe_name,
            "subdir": subdir,
            "url": url or build_hf_resolve_url(repo_id, repo_path),
            "dest_path": str(dest_path),
            "part_path": str(part_path),
            "expected_sha256": expected_sha256,
            "expected_size": int(expected_size or 0),
            "bytes_done": part_path.stat().st_size if part_path.is_file() else 0,
            "bytes_total": int(expected_size or 0),
            "speed_bps": 0,
            "status": "queued",
            "error": "",
            "bind_stack_id": bind_stack_id or "",
            "bind_slot": bind_slot or "",
            "created_at": time.time(),
            "finished_at": 0.0,
        }
        self._jobs[dl_id] = job
        self._save_manifest()
        await self._emit("download_queued", job)
        if auto_start:
            self._start_task(dl_id)
        return dict(job)

    def _start_task(self, dl_id: str) -> None:
        existing = self._tasks.get(dl_id)
        if existing and not existing.done():
            return
        self._tasks[dl_id] = asyncio.create_task(self._run_download(dl_id), name=f"hf_dl_{dl_id}")

    async def pause(self, dl_id: str) -> dict[str, Any] | None:
        job = self._jobs.get(dl_id)
        if not job:
            return None
        task = self._tasks.get(dl_id)
        job["status"] = "paused"
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._save_manifest()
        await self._emit("download_paused", job)
        return dict(job)

    async def resume(self, dl_id: str) -> dict[str, Any] | None:
        job = self._jobs.get(dl_id)
        if not job or job["status"] == "done":
            return dict(job) if job else None
        job["status"] = "queued"
        job["error"] = ""
        self._save_manifest()
        self._start_task(dl_id)
        return dict(job)

    async def cancel(self, dl_id: str) -> dict[str, Any] | None:
        job = self._jobs.get(dl_id)
        if not job:
            return None
        job["status"] = "cancelled"
        task = self._tasks.get(dl_id)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        try:
            Path(job["part_path"]).unlink(missing_ok=True)
        except OSError:
            pass
        job["bytes_done"] = 0
        job["speed_bps"] = 0
        self._save_manifest()
        await self._emit("download_cancelled", job)
        return dict(job)

    async def close(self) -> None:
        for task in list(self._tasks.values()):
            if not task.done():
                task.cancel()
        for task in list(self._tasks.values()):
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._tasks.clear()

    async def reset_all(self) -> int:
        """Cancel active downloads, clear manifest & incomplete .part files, never touching model files."""
        await self.close()
        cleared = len(self._jobs)
        for job in list(self._jobs.values()):
            if job.get("status") != "done" and job.get("part_path"):
                try:
                    Path(str(job["part_path"])).unlink(missing_ok=True)
                except OSError:
                    pass
        self._jobs.clear()
        try:
            self.manifest_path.unlink(missing_ok=True)
        except OSError:
            pass
        return cleared

    async def _run_download(self, dl_id: str) -> None:
        job = self._jobs.get(dl_id)
        if not job:
            return
        part_path = Path(job["part_path"])
        dest_path = Path(job["dest_path"])
        part_path.parent.mkdir(parents=True, exist_ok=True)

        token = self.token_lookup() if self.token_lookup else None
        headers: dict[str, str] = {"User-Agent": "keystone-studio/1.0"}
        if token:
            headers["Authorization"] = f"Bearer {token.strip()}"

        offset = part_path.stat().st_size if part_path.is_file() else 0
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"

        job["status"] = "downloading"
        job["bytes_done"] = offset
        self._save_manifest()
        await self._emit("download_progress", job)

        timeout = aiohttp.ClientTimeout(total=None, connect=15, sock_read=60)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as sess:
                for attempt in range(2):
                    async with sess.get(job["url"], headers=headers, allow_redirects=True) as resp:
                        if resp.status == 416 and offset > 0 and attempt == 0:
                            # Range unsatisfiable (already full or server changed) -> restart clean
                            part_path.unlink(missing_ok=True)
                            offset = 0
                            headers.pop("Range", None)
                            continue
                        if resp.status in (401, 403):
                            raise PermissionError(f"HF authentication failed (HTTP {resp.status}). Check Vault HF_TOKEN.")
                        if resp.status not in (200, 206):
                            raise RuntimeError(f"HTTP {resp.status} downloading {job['filename']}")

                        if resp.status == 200:
                            offset = 0
                            mode = "wb"
                            total = int(resp.headers.get("Content-Length") or job.get("expected_size") or 0)
                        else:
                            mode = "ab"
                            cl = int(resp.headers.get("Content-Length") or 0)
                            total = (offset + cl) if cl else int(job.get("expected_size") or 0)

                        job["bytes_done"] = offset
                        job["bytes_total"] = total
                        last_emit = time.monotonic()
                        window_bytes = 0
                        window_t0 = last_emit

                        with open(part_path, mode) as f:
                            async for chunk in resp.content.iter_chunked(1024 * 512):
                                if job["status"] in ("paused", "cancelled"):
                                    return
                                f.write(chunk)
                                n = len(chunk)
                                offset += n
                                window_bytes += n
                                now = time.monotonic()
                                if (now - last_emit) >= 0.25:
                                    dt = max(0.05, now - window_t0)
                                    job["bytes_done"] = offset
                                    job["speed_bps"] = int(window_bytes / dt)
                                    last_emit = now
                                    window_bytes = 0
                                    window_t0 = now
                                    await self._emit("download_progress", job)
                        break

            # Integrity verification before atomic rename
            final_size = part_path.stat().st_size
            job["bytes_done"] = final_size
            if job["bytes_total"] > 0 and final_size != job["bytes_total"]:
                raise RuntimeError(
                    f"Size mismatch for {job['filename']}: got {final_size} bytes, expected {job['bytes_total']}."
                )

            exp_sha = str(job.get("expected_sha256") or "").strip().lower()
            if exp_sha:
                loop = asyncio.get_running_loop()
                actual_sha = await loop.run_in_executor(None, self._sha256_file, part_path)
                if actual_sha != exp_sha:
                    raise RuntimeError(f"SHA-256 mismatch for {job['filename']}: {actual_sha[:12]} != {exp_sha[:12]}")

            if dest_path.suffix.lower() == ".safetensors" and not _safetensors_comfy_quant_ok(part_path):
                raise RuntimeError(f"Corrupted safetensors header in downloaded file {job['filename']}.")

            part_path.replace(dest_path)
            job["status"] = "done"
            job["speed_bps"] = 0
            job["finished_at"] = time.time()
            self._save_manifest()

            # Refresh local discovery, hot-reload ComfyUI, and auto-bind stack slots
            discovered = await asyncio.to_thread(self.pipeline.refresh_models)
            yaml_path = self.pipeline.sync_extra_model_paths()
            if await self.pipeline.comfy.is_reachable():
                await self.pipeline.comfy.reload_model_paths(yaml_path)

            updated_stacks, bound = bind_downloaded_asset_to_stacks(
                self.pipeline.config,
                self.pipeline.stacks,
                filename=job["filename"],
                subdir=job["subdir"],
                stack_id=job.get("bind_stack_id") or None,
                slot=job.get("bind_slot") or None,
            )
            if bound:
                self.pipeline.stacks = updated_stacks

            await self._emit(
                "download_done",
                job,
                {
                    "discovered_models": discovered,
                    "stacks": self.pipeline.get_stacks_with_readiness(),
                },
            )
        except asyncio.CancelledError:
            if job["status"] == "downloading":
                job["status"] = "paused"
            job["speed_bps"] = 0
            self._save_manifest()
            raise
        except Exception as exc:
            LOGGER.warning("[downloads] %s failed: %s", job["filename"], exc)
            job["status"] = "error"
            job["speed_bps"] = 0
            job["error"] = str(exc)
            self._save_manifest()
            await self._emit("download_error", job)

    @staticmethod
    def _sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                buf = f.read(1024 * 1024)
                if not buf:
                    break
                h.update(buf)
        return h.hexdigest().lower()
