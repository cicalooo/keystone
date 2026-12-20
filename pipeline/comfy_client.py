"""Async ComfyUI local API & WebSocket client with KeystoneLivePreview relay and hot model-path reload."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import shutil
import struct
import uuid
from pathlib import Path
from typing import Any, Callable, Coroutine
from urllib.parse import urlparse

import aiohttp

from .config import ComfyConfig

LOGGER = logging.getLogger("keystone.comfy")

EventHandler = Callable[[dict[str, Any]], Coroutine[Any, Any, None]]


class ComfyAPIClient:
    """Talks to local bundled ComfyUI API (via Berth proxy :8189 or direct :8188)."""

    def __init__(self, config: ComfyConfig, base_url: str | None = None) -> None:
        self.config = config
        self.base_url = (base_url or config.direct_url).rstrip("/")
        self.client_id = f"keystone-{uuid.uuid4().hex[:12]}"
        self.comfy_root = Path(config.comfy_root).resolve()
        self.input_stage_dir = (self.comfy_root / "input" / "keystone").resolve()
        self._session: aiohttp.ClientSession | None = None
        self._ws_task: asyncio.Task[None] | None = None
        self._handlers: list[EventHandler] = []
        self._ws_connected: bool = False
        self._ws_wake = asyncio.Event()
        self._ws_connected_ev = asyncio.Event()

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120, connect=5))
        return self._session

    def set_base_url(self, url: str) -> None:
        self.base_url = url.rstrip("/")

    def add_event_handler(self, handler: EventHandler) -> None:
        self._handlers.append(handler)

    async def _emit(self, event: dict[str, Any]) -> None:
        for h in list(self._handlers):
            try:
                await h(event)
            except Exception as exc:
                LOGGER.warning("Comfy event handler error: %s", exc)

    def _ws_url(self) -> str:
        parsed = urlparse(self.base_url)
        scheme = "wss" if parsed.scheme == "https" else "ws"
        return f"{scheme}://{parsed.netloc}/ws?clientId={self.client_id}"

    async def start_ws_listener(self) -> None:
        if self._ws_task and not self._ws_task.done():
            return
        self._ws_task = asyncio.create_task(self._ws_loop(), name="comfy_ws_listener")

    async def close(self) -> None:
        if self._ws_task:
            self._ws_task.cancel()
            try:
                await self._ws_task
            except asyncio.CancelledError:
                pass
            self._ws_task = None
        if self._session and not self._session.closed:
            await self._session.close()

    async def ensure_ws_connected(self, timeout_s: float = 3.0) -> bool:
        """Wake the WebSocket reconnect loop and wait briefly for a live connection."""
        if self._ws_connected:
            return True
        self._ws_wake.set()
        try:
            await asyncio.wait_for(self._ws_connected_ev.wait(), timeout=max(0.1, float(timeout_s)))
            return True
        except asyncio.TimeoutError:
            return self._ws_connected

    async def _ws_loop(self) -> None:
        while True:
            try:
                sess = await self._get_session()
                ws_url = self._ws_url()
                async with sess.ws_connect(ws_url, heartbeat=25.0, max_msg_size=64 * 1024 * 1024) as ws:
                    self._ws_connected = True
                    self._ws_connected_ev.set()
                    await self._emit({"type": "comfy_ws_status", "connected": True})
                    async for msg in ws:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            try:
                                payload = json.loads(msg.data)
                            except json.JSONDecodeError:
                                continue
                            await self._handle_text_message(payload)
                        elif msg.type == aiohttp.WSMsgType.BINARY:
                            await self._handle_binary_preview(msg.data)
                        elif msg.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSED):
                            break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._ws_connected:
                    LOGGER.info("ComfyUI WS disconnected (%s); retrying...", exc)
                self._ws_connected = False
                self._ws_connected_ev.clear()
                await self._emit({"type": "comfy_ws_status", "connected": False})
                self._ws_wake.clear()
                try:
                    await asyncio.wait_for(self._ws_wake.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass

    async def _handle_text_message(self, payload: dict[str, Any]) -> None:
        ev_type = payload.get("type")
        data = payload.get("data") or {}
        if ev_type in ("keystone_live_preview", "minimax_h3_preview"):
            await self._emit({"type": "keystone_live_preview", "data": data})
        elif ev_type in (
            "status",
            "execution_start",
            "executing",
            "progress",
            "progress_state",
            "executed",
            "execution_cached",
            "execution_error",
            "execution_interrupted",
            "execution_success",
        ):
            await self._emit({"type": ev_type, "data": data})

    async def _handle_binary_preview(self, raw: bytes) -> None:
        if len(raw) < 8:
            return
        event_type, img_format = struct.unpack(">II", raw[:8])
        if event_type != 1:
            return
        mime = "image/png" if img_format == 2 else "image/jpeg"
        b64 = base64.b64encode(raw[8:]).decode("ascii")
        await self._emit(
            {
                "type": "latent_preview_fallback",
                "data": {"mime": mime, "image": b64, "source": "latent_fallback"},
            }
        )

    async def is_reachable(self) -> bool:
        try:
            sess = await self._get_session()
            async with sess.get(f"{self.base_url}/system_stats", timeout=aiohttp.ClientTimeout(total=2)) as resp:
                return resp.status == 200
        except Exception:
            return False

    async def get_system_stats(self) -> dict[str, Any] | None:
        try:
            sess = await self._get_session()
            async with sess.get(f"{self.base_url}/system_stats", timeout=aiohttp.ClientTimeout(total=4)) as resp:
                if resp.status == 200:
                    return await resp.json()
        except Exception:
            return None
        return None

    async def get_object_info(self, node_names: list[str] | None = None) -> dict[str, Any]:
        sess = await self._get_session()
        if node_names:
            out: dict[str, Any] = {}
            for name in node_names:
                try:
                    async with sess.get(
                        f"{self.base_url}/object_info/{name}",
                        timeout=aiohttp.ClientTimeout(total=5),
                    ) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            if isinstance(data, dict):
                                out.update(data)
                except Exception:
                    pass
            return out
        async with sess.get(f"{self.base_url}/object_info", timeout=aiohttp.ClientTimeout(total=15)) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def probe_capabilities(self) -> dict[str, Any]:
        required_nodes = [
            "KeystoneDiffusionModelLoader",
            "KeystoneLoras",
            "KeystoneLivePreview",
            "KeystoneCurveAttnSparse",
            "KeystoneCurveAttnCache",
            "KeystoneH3Frameset",
            "KeystoneLoadVideo",
            "KeystoneReferenceEncodes",
            "KeystoneReferenceGeneration",
            "KeystoneH3AddGuide",
            "KeystoneSaveVideo",
            "KeystoneKrea2Edit",
            "KeystoneKrea2EditOptions",
            "KeystoneColorMatch",
            "BasicGuider",
            "SaveImage",
            "MiniMaxH3ImageConditioning",
            "MiniMaxH3ImageToVideo",
            "MiniMaxH3SigmaShift",
            "ModelAttentionBackend",
        ]
        if not await self.is_reachable():
            return {"reachable": False, "nodes": {n: False for n in required_nodes}, "ws_connected": self._ws_connected}
        info = await self.get_object_info(required_nodes)
        return {
            "reachable": True,
            "ws_connected": self._ws_connected,
            "nodes": {n: (n in info) for n in required_nodes},
        }

    async def reload_model_paths(self, yaml_path: str | Path | None = None) -> dict[str, Any]:
        """Hot-reload extra_model_paths.yaml in running bundled ComfyUI without restarting."""
        target_yaml = str(yaml_path or self.config.extra_model_paths_file)
        try:
            sess = await self._get_session()
            async with sess.post(
                f"{self.base_url}/keystone/reload_model_paths",
                json={"yaml_path": target_yaml},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                data = await resp.json()
                return data if isinstance(data, dict) else {"ok": resp.status == 200}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def stage_media(self, src_path: Path, safe_name: str | None = None) -> str:
        """Copy media into bundled ComfyUI input/keystone/ and return relative input path."""
        src = Path(src_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Media file not found: {src}")
        self.input_stage_dir.mkdir(parents=True, exist_ok=True)
        base = Path(safe_name or src.name).name
        clean = "".join(c if (c.isalnum() or c in "._-") else "_" for c in base)
        if not clean:
            clean = f"media_{uuid.uuid4().hex[:8]}{src.suffix}"
        dest = (self.input_stage_dir / clean).resolve()
        if not dest.is_relative_to(self.input_stage_dir):
            raise ValueError("Path traversal blocked while staging media.")
        if dest != src:
            shutil.copy2(src, dest)
        return str(dest.relative_to(self.comfy_root / "input"))

    async def submit_workflow(
        self,
        graph: dict[str, dict[str, Any]],
        submit_url: str | None = None,
        *,
        prompt_id: str | None = None,
    ) -> str:
        """Queue a graph. ``prompt_id`` requeues under an existing id (a canonical UUID ComfyUI
        minted), so the job, its UI card and live previews keep tracking it."""
        sess = await self._get_session()
        target = (submit_url or self.base_url).rstrip("/")
        payload: dict[str, Any] = {"prompt": graph, "client_id": self.client_id}
        if prompt_id:
            payload["prompt_id"] = str(prompt_id)
        async with sess.post(f"{target}/prompt", json=payload, timeout=aiohttp.ClientTimeout(total=30)) as resp:
            data = await resp.json()
            if resp.status != 200 or "prompt_id" not in data:
                err_obj = data.get("error") if isinstance(data, dict) else None
                err_msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj or "rejected")
                node_errs_raw = data.get("node_errors") if isinstance(data, dict) else None
                node_details: list[str] = []
                if isinstance(node_errs_raw, dict):
                    for nid, info in node_errs_raw.items():
                        errs = info.get("errors") if isinstance(info, dict) else None
                        if isinstance(errs, list) and errs:
                            msgs = "; ".join(str(e.get("details") or e.get("message") or e) for e in errs if isinstance(e, dict))
                            cls = info.get("class_type") or ""
                            node_details.append(f"{nid}({cls}): {msgs}" if cls else f"{nid}: {msgs}")
                        else:
                            node_details.append(str(nid))
                detail_str = "; ".join(node_details) if node_details else "none"
                raise RuntimeError(f"ComfyUI /prompt rejected ({resp.status}): {err_msg} (nodes={detail_str})")
            return str(data["prompt_id"])

    async def get_queue(self) -> dict[str, Any]:
        try:
            sess = await self._get_session()
            async with sess.get(f"{self.base_url}/queue", timeout=aiohttp.ClientTimeout(total=4)) as resp:
                if resp.status == 200:
                    return await resp.json()
        except Exception:
            pass
        return {"queue_running": [], "queue_pending": []}

    async def get_queue_strict(self, timeout_s: float = 4.0) -> dict[str, Any] | None:
        """Like get_queue, but None when ComfyUI does not answer (dead or wedged)."""
        try:
            sess = await self._get_session()
            async with sess.get(f"{self.base_url}/queue", timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
                if resp.status == 200:
                    return await resp.json()
        except Exception:
            return None
        return None

    async def get_history(self, prompt_id: str) -> dict[str, Any]:
        sess = await self._get_session()
        async with sess.get(f"{self.base_url}/history/{prompt_id}", timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status == 200:
                return await resp.json()
        return {}

    async def delete_history(self, prompt_id: str) -> bool:
        """Purge a completed/errored prompt entry from ComfyUI's in-memory /history."""
        if not prompt_id:
            return False
        try:
            sess = await self._get_session()
            async with sess.post(
                f"{self.base_url}/history",
                json={"delete": [str(prompt_id)]},
                timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                return resp.status == 200
        except Exception:
            return False

    async def delete_queue_item(self, prompt_id: str) -> bool:
        """Remove one pending prompt from ComfyUI's queue (a running prompt is not affected)."""
        if not prompt_id:
            return False
        try:
            sess = await self._get_session()
            async with sess.post(
                f"{self.base_url}/queue",
                json={"delete": [str(prompt_id)]},
                timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                return resp.status == 200
        except Exception:
            return False

    async def clear_queue(self) -> bool:
        try:
            sess = await self._get_session()
            async with sess.post(
                f"{self.base_url}/queue",
                json={"clear": True},
                timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                return resp.status == 200
        except Exception:
            return False

    async def interrupt(self) -> bool:
        try:
            sess = await self._get_session()
            async with sess.post(f"{self.base_url}/interrupt", timeout=aiohttp.ClientTimeout(total=5)) as resp:
                return resp.status == 200
        except Exception:
            return False

    async def free_vram(self) -> bool:
        try:
            sess = await self._get_session()
            async with sess.post(
                f"{self.base_url}/free",
                json={"unload_models": True, "free_memory": True},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                return resp.status == 200
        except Exception:
            return False


ComfyClient = ComfyAPIClient
