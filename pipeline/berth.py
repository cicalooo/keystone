"""Berth GPU lease orchestration, dynamic berth.toml generation (llama.cpp + ComfyUI), and NVML/RAM telemetry."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp

from .config import (
    BerthConfig,
    GIB,
    KEYSTONE_ROOT_DEFAULT,
    LLMConfig,
    PipelineConfig,
    estimate_glimmer_vram_gib,
    load_pipeline_config,
    resolve_binary,
    write_comfy_extra_model_paths,
)

LOGGER = logging.getLogger("keystone.berth")


def read_gpu_telemetry(device_index: int = 0, default_vram_gib: float = 24.0) -> dict[str, Any]:
    """Read GPU VRAM usage and active GPU processes via NVML."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            procs: list[dict[str, Any]] = []
            seen: set[int] = set()
            for fn in (
                pynvml.nvmlDeviceGetComputeRunningProcesses,
                pynvml.nvmlDeviceGetGraphicsRunningProcesses,
            ):
                try:
                    for p in fn(handle):
                        if p.pid in seen:
                            continue
                        seen.add(p.pid)
                        comm = ""
                        try:
                            comm = Path(f"/proc/{p.pid}/comm").read_text().strip()
                        except OSError:
                            pass
                        used_mb = round((p.usedGpuMemory or 0) / (1024 ** 2), 1)
                        procs.append({"pid": int(p.pid), "name": comm, "vram_mb": used_mb})
                except Exception:
                    pass
            return {
                "available": True,
                "name": name,
                "used_gb": round(mem.used / GIB, 2),
                "free_gb": round(mem.free / GIB, 2),
                "total_gb": round(mem.total / GIB, 2),
                "used_bytes": int(mem.used),
                "free_bytes": int(mem.free),
                "total_bytes": int(mem.total),
                "processes": procs,
            }
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:
        fb_gib = round(float(default_vram_gib or 24.0), 2)
        return {
            "available": False,
            "name": f"GPU ({fb_gib:.0f} GiB · NVML unavailable)",
            "used_gb": 0.0,
            "free_gb": 0.0,
            "total_gb": fb_gib,
            "used_bytes": 0,
            "free_bytes": 0,
            "total_bytes": int(fb_gib * GIB),
            "processes": [],
            "error": str(exc),
        }


def read_ram_telemetry() -> dict[str, Any]:
    """Read system RAM usage from /proc/meminfo."""
    info: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                info[parts[0].rstrip(":")] = int(parts[1]) * 1024
        total = info.get("MemTotal", 0)
        avail = info.get("MemAvailable", info.get("MemFree", 0))
        used = max(0, total - avail)
        return {
            "used_gb": round(used / GIB, 2),
            "available_gb": round(avail / GIB, 2),
            "total_gb": round(total / GIB, 2),
        }
    except OSError:
        return {"used_gb": 0.0, "available_gb": 0.0, "total_gb": 64.0}


def _port_from_url(url: str, default: int) -> int:
    try:
        return int(url.rsplit(":", 1)[1].split("/", 1)[0])
    except Exception:
        return default


def _toml_str(s: str) -> str:
    return json.dumps(str(s))


def _toml_str_list(items: list[str]) -> str:
    return "[\n" + ",\n".join(f"  {_toml_str(x)}" for x in items) + "\n]"


def build_llama_server_command(llm: LLMConfig) -> list[str]:
    llama_bin = (
        resolve_binary(llm.llama_server_bin, (str(Path.home() / ".local" / "bin" / "llama-server"), "llama-server"))
        or llm.llama_server_bin
        or "llama-server"
    )
    cmd = [
        llama_bin,
        "-m",
        llm.model_path,
        "--alias",
        llm.effective_llamacpp_alias(),
        "-c",
        str(int(llm.context_length)),
        "-np",
        "1",
        "-ngl",
        "99",
        "-fa",
        "on",
        "-ctk",
        llm.kv_cache_type,
        "-ctv",
        llm.kv_cache_type,
        "--video-fps",
        str(int(max(1, round(float(llm.video_fps))))),
        "--jinja",
        "--host",
        "127.0.0.1",
        "--port",
        str(_port_from_url(llm.direct_url, 8081)),
    ]
    if llm.mmproj_path and Path(llm.mmproj_path).is_file():
        cmd += ["--mmproj", llm.mmproj_path]
        if llm.cpu_mmproj:
            cmd += ["--no-mmproj-offload"]
    if llm.cpu_embed:
        cmd += ["-ot", r"token_embd\.weight=CPU"]
    if llm.slot_save_path:
        Path(llm.slot_save_path).mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(llm.slot_save_path, 0o700)
        except OSError:
            pass
        cmd += ["--slot-save-path", llm.slot_save_path]
    return cmd


def _fmt_gb_arg(val: float) -> str:
    v = round(float(val), 1)
    return str(int(v)) if v.is_integer() else str(v)


def resolve_comfy_launch_flags(
    config: PipelineConfig,
    *,
    total_ram_gb: float | None = None,
    vram_gib: float | None = None,
) -> dict[str, Any]:
    """Compute hardware-agnostic ComfyUI RAM, pinned-memory, and native preview launch flags."""
    ram_gb = float(
        total_ram_gb
        if total_ram_gb is not None
        else (read_ram_telemetry().get("total_gb") or 64.0)
    )
    vram = float(
        vram_gib
        if vram_gib is not None
        else (config.hardware.vram_gib or 24.0)
    )
    comfy = config.comfy
    krea2 = config.krea2
    profile = str(getattr(comfy, "ram_profile", "auto") or "auto").lower()
    if profile not in ("auto", "conservative", "balanced", "performance", "custom"):
        profile = "auto"

    cache_flags: list[str] = []
    disable_pinning = True
    effective_cache_mode = "ram"

    def _auto_ram_thresholds() -> tuple[float, float]:
        if ram_gb > 96.0:
            active = 10.0
            inactive = round(min(48.0, ram_gb * 0.30), 1)
            return active, inactive
        active = round(min(10.0, max(4.0, ram_gb * 0.15)), 1)
        inactive = round(min(40.0, max(12.0, ram_gb * 0.50)), 1)
        return active, inactive

    if profile == "conservative":
        effective_cache_mode = "none"
        cache_flags = ["--cache-none"]
        disable_pinning = True
    elif profile == "balanced":
        effective_cache_mode = "ram"
        act, inact = _auto_ram_thresholds()
        cache_flags = ["--cache-ram", _fmt_gb_arg(act), _fmt_gb_arg(inact)]
        disable_pinning = True
    elif profile == "performance":
        effective_cache_mode = "lru"
        lru_n = max(1, min(32, int(getattr(comfy, "cache_lru_size", 4) or 4)))
        cache_flags = ["--cache-lru", str(lru_n)]
        disable_pinning = False
    elif profile == "custom":
        cmode = str(getattr(comfy, "cache_mode", "auto") or "auto").lower()
        if cmode == "none":
            effective_cache_mode = "none"
            cache_flags = ["--cache-none"]
        elif cmode == "lru":
            effective_cache_mode = "lru"
            lru_n = max(1, min(32, int(getattr(comfy, "cache_lru_size", 2) or 2)))
            cache_flags = ["--cache-lru", str(lru_n)]
        else:
            effective_cache_mode = "ram"
            auto_act, auto_inact = _auto_ram_thresholds()
            act = float(getattr(comfy, "cache_ram_active_gb", 0.0) or 0.0)
            inact = float(getattr(comfy, "cache_ram_inactive_gb", 0.0) or 0.0)
            act = act if act > 0 else auto_act
            inact = inact if inact > 0 else auto_inact
            if inact < act:
                inact = act
            cache_flags = ["--cache-ram", _fmt_gb_arg(act), _fmt_gb_arg(inact)]

        pin_cfg = str(getattr(comfy, "disable_pinned_memory", "auto") or "auto").lower()
        if pin_cfg == "on":
            disable_pinning = True
        elif pin_cfg == "off":
            disable_pinning = False
        else:
            disable_pinning = ram_gb <= 96.0 or ram_gb < (vram * 4.0)
    else:
        # auto profile: adapt to host RAM & GPU VRAM ratio
        if ram_gb <= 24.0:
            effective_cache_mode = "none"
            cache_flags = ["--cache-none"]
            disable_pinning = True
        else:
            effective_cache_mode = "ram"
            act, inact = _auto_ram_thresholds()
            cache_flags = ["--cache-ram", _fmt_gb_arg(act), _fmt_gb_arg(inact)]
            if ram_gb <= 96.0:
                disable_pinning = True
            else:
                disable_pinning = ram_gb < (vram * 4.0)

    flags: list[str] = list(cache_flags)
    if disable_pinning:
        flags.append("--disable-pinned-memory")

    headroom = max(0.0, min(16.0, float(getattr(comfy, "vram_headroom_gb", 1.0) or 1.0)))
    flags += ["--vram-headroom", _fmt_gb_arg(headroom)]

    preview_enabled = bool(getattr(krea2, "native_preview_enabled", True))
    preview_method = str(getattr(krea2, "native_preview_method", "auto") or "auto").lower()
    preview_size = max(128, min(1024, int(getattr(krea2, "native_preview_size", 512) or 512)))
    if preview_enabled and preview_method in ("auto", "latent2rgb", "taesd"):
        flags += ["--preview-method", preview_method, "--preview-size", str(preview_size)]
        effective_preview = preview_method
    else:
        flags += ["--preview-method", "none"]
        effective_preview = "none"

    summary = " ".join(flags)
    return {
        "flags": flags,
        "summary": summary,
        "ram_profile": profile,
        "effective_cache_mode": effective_cache_mode,
        "disable_pinned_memory": disable_pinning,
        "preview_method": effective_preview,
        "preview_size": preview_size,
        "vram_headroom_gb": headroom,
        "total_ram_gb": round(ram_gb, 1),
        "vram_gib": round(vram, 1),
    }


def build_comfyui_command(config: PipelineConfig) -> list[str]:
    comfy_root = Path(config.comfy.comfy_root)
    venv_py = KEYSTONE_ROOT_DEFAULT / ".venv" / "bin" / "python"
    py_bin = str(venv_py) if venv_py.is_file() else sys.executable
    extra_yaml = str(Path(config.comfy.extra_model_paths_file))
    resolved = resolve_comfy_launch_flags(config)
    cmd = [
        py_bin,
        str(comfy_root / "main.py"),
        "--base-directory",
        str(comfy_root),
        "--extra-model-paths-config",
        extra_yaml,
        "--offline",
        "--disable-partner-nodes",
        "--disable-metadata",
        "--disable-manager-ui",
        "--log-stdout",
        *resolved["flags"],
        "--listen",
        "127.0.0.1",
        "--port",
        str(_port_from_url(config.comfy.direct_url, 8188)),
    ]
    return cmd


def generate_berth_toml(config: PipelineConfig) -> str:
    """Render keystone's managed Berth configuration covering llama.cpp and ComfyUI."""
    llm = config.llm
    berth = config.berth
    gw_listen = berth.gateway_url.replace("http://", "").replace("https://", "").rstrip("/")

    lines: list[str] = [
        "# Auto-generated Berth configuration for keystone (strictly local/offline)",
        "",
        "[update]",
        "check = false",
        "",
        "[gateway]",
        f"listen = {_toml_str(gw_listen)}",
        "",
        "[engines]",
        "discover = false",
        "",
        "[park]",
        "floor_gib = 8.0",
        "residual_max_gib = 2.0",
        'ttl = "12h"',
        "",
        "[squatters]",
        'allow = ["waterfox", "firefox", "chromium", "chrome", "Xorg", "kwin", "Hyprland", "sway", "waybar", "plasmashell", "agy", "coolercontrol", "serein"]',
        "",
        "[priority]",
        'juggle_window = "5s"',
        "",
    ]

    # 1. llama.cpp engine (when a valid GGUF is configured)
    llama_bin = resolve_binary(llm.llama_server_bin, (str(Path.home() / ".local" / "bin" / "llama-server"), "llama-server"))
    if llama_bin and llm.model_path and Path(llm.model_path).is_file():
        cmd = build_llama_server_command(llm)
        alias = llm.effective_llamacpp_alias()
        w_mib = max(2048, int((Path(llm.model_path).stat().st_size / (1024 ** 2)) + 3200))
        lines += [
            "[[engine]]",
            f"name = {_toml_str(berth.llamacpp_engine_name)}",
            'type = "llamacpp"',
            f"url = {_toml_str(llm.direct_url)}",
            f"start = {_toml_str_list(cmd)}",
            f"serves = [{_toml_str(alias)}]",
            'priority = "foreground"',
            f"needs_mib = {min(22000, w_mib)}",
            f"prefetch = [{_toml_str(str(Path(llm.model_path).parent))}]",
        ]
        if llm.slot_save_path:
            lines += [
                f"kv_snapshots = {_toml_str(llm.slot_save_path)}",
                "kv_snapshots_mib = 8192",
            ]
        lines += [f"drain_slots = {_toml_str(llm.direct_url)}", ""]

    # 2. Bundled keystone ComfyUI engine
    comfy_cmd = build_comfyui_command(config)
    lines += [
        "[[engine]]",
        f"name = {_toml_str(berth.comfy_engine_name)}",
        'type = "comfyui"',
        f"url = {_toml_str(config.comfy.direct_url)}",
        f"start = {_toml_str_list(comfy_cmd)}",
        'priority = "foreground"',
        f"drain_comfyui = {_toml_str(config.comfy.direct_url)}",
        "keep_comfyui_up = true",
        'park_ttl = "12h"',
        "",
    ]
    return "\n".join(lines)


def write_berth_toml(config: PipelineConfig, path: str | Path | None = None) -> Path:
    """Atomically write keystone's berth.toml (chmod 0600) and extra_model_paths.yaml."""
    write_comfy_extra_model_paths(
        config.model_stores.comfy_model_dirs,
        config.comfy.extra_model_paths_file,
    )
    target = Path(path or config.berth.config_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target.parent, 0o700)
    except OSError:
        pass
    content = generate_berth_toml(config)
    tmp = target.with_suffix(target.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)
    os.chmod(tmp, 0o600)
    tmp.replace(target)
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
    return target


def validate_berth_toml(berth_bin: str, toml_path: str | Path) -> tuple[bool, str]:
    resolved = resolve_binary(berth_bin, (str(Path.home() / ".local" / "bin" / "berth"), "berth"))
    if not resolved:
        return True, "berth binary not installed; skipped check"
    try:
        res = subprocess.run(
            [resolved, "config", "check", "--strict", "--config", str(toml_path)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        return res.returncode == 0, out
    except Exception as exc:
        return False, str(exc)


class BerthClient:
    """Coordinates GPU leasing between llama.cpp and ComfyUI via Berth (with local fallback)."""

    def __init__(self, pipeline_config: PipelineConfig) -> None:
        self.pipeline_config = pipeline_config
        self.config: BerthConfig = pipeline_config.berth
        self.comfy_direct_url = pipeline_config.comfy.direct_url.rstrip("/")
        self.llm_config: LLMConfig = pipeline_config.llm
        self._turn_lock = asyncio.Lock()
        self._active_holder: str = "idle"
        self._managed_llm_proc: asyncio.subprocess.Process | None = None
        self._managed_llm_backend: str = ""
        self._session: aiohttp.ClientSession | None = None

    def active_llm_engine_name(self) -> str:
        return self.config.llamacpp_engine_name

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=30, connect=5)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def close(self) -> None:
        await self.stop_managed_llm()
        if self._session and not self._session.closed:
            await self._session.close()

    def read_api_key(self) -> str | None:
        p = Path(self.config.api_key_file)
        if p.is_file():
            tok = p.read_text(encoding="utf-8").strip()
            if tok:
                return tok
        if Path(self.config.berth_bin).is_file():
            try:
                res = subprocess.run(
                    [self.config.berth_bin, "key"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    return res.stdout.strip()
            except Exception:
                pass
        return None

    def gateway_headers(self) -> dict[str, str]:
        key = self.read_api_key()
        return {"Authorization": f"Bearer {key}"} if key else {}

    async def is_gateway_reachable(self) -> bool:
        try:
            sess = await self._get_session()
            async with sess.get(
                f"{self.config.gateway_url}/v1/models",
                headers=self.gateway_headers(),
                timeout=aiohttp.ClientTimeout(total=2),
            ) as resp:
                return resp.status in (200, 401, 503)
        except Exception:
            return False
    async def served_model_ids(self) -> set[str]:
        """Model ids the berth gateway currently routes (OpenAI ``GET /v1/models``)."""
        try:
            sess = await self._get_session()
            async with sess.get(
                f"{self.config.gateway_url}/v1/models",
                headers=self.gateway_headers(),
                timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                if resp.status != 200:
                    return set()
                body = await resp.json()
        except Exception:
            return set()
        ids: set[str] = set()
        data = body.get("data") if isinstance(body, dict) else None
        for entry in data if isinstance(data, list) else []:
            if isinstance(entry, dict) and entry.get("id"):
                ids.add(str(entry["id"]))
            elif isinstance(entry, str):
                ids.add(entry)
        return ids


    async def query_berth_cli_status(self) -> dict[str, Any] | None:
        berth_bin = resolve_binary(self.config.berth_bin, (str(Path.home() / ".local" / "bin" / "berth"), "berth"))
        if not berth_bin:
            return None
        try:
            proc = await asyncio.create_subprocess_exec(
                berth_bin,
                "status",
                "--format",
                "json",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=4.0)
            if proc.returncode == 0 and out.strip():
                return json.loads(out.decode("utf-8", errors="replace"))
        except Exception:
            return None
        return None

    async def get_status(self) -> dict[str, Any]:
        hw = self.pipeline_config.hardware
        gpu = read_gpu_telemetry(default_vram_gib=float(hw.vram_gib))
        ram = read_ram_telemetry()
        gw_up = await self.is_gateway_reachable()
        cli_status = await self.query_berth_cli_status()

        holder = self._active_holder
        leases: list[dict[str, Any]] = []
        waiters: list[dict[str, Any]] = []
        squatters: list[dict[str, Any]] = []

        if isinstance(cli_status, dict):
            leases = cli_status.get("leases") or []
            waiters = cli_status.get("waiters") or []
            squatters = cli_status.get("squatters") or cli_status.get("stowaways") or []
            if leases:
                first = leases[0]
                holder = first.get("engine") or first.get("as") or first.get("name") or holder

        active_path = Path(self.llm_config.active_model_path()) if self.llm_config.active_model_path() else Path("")
        mmproj_path = Path(self.llm_config.mmproj_path) if self.llm_config.mmproj_path else Path("")
        w_gib = (active_path.stat().st_size / GIB) if (str(active_path) and active_path.is_file()) else 11.94
        m_gib = (mmproj_path.stat().st_size / GIB) if (str(mmproj_path) and mmproj_path.is_file()) else 0.0
        eff_card_gib = (
            float(gpu["total_gb"])
            if hw.profile == "auto" and gpu.get("available") and float(gpu.get("total_gb") or 0) > 0
            else float(hw.vram_gib)
        )
        budget = estimate_glimmer_vram_gib(
            weights_gib=w_gib,
            mmproj_gib=m_gib,
            context_len=self.llm_config.active_context_length(),
            kv_type=self.llm_config.kv_cache_type,
            cpu_embed=self.llm_config.cpu_embed,
            cpu_mmproj=self.llm_config.cpu_mmproj,
            card_gib=eff_card_gib,
        )

        return {
            "berth_daemon_up": cli_status is not None,
            "gateway_up": gw_up,
            "mode": "berth_gateway" if gw_up else "local_arbiter_fallback",
            "active_backend": self.llm_config.backend,
            "active_llm_engine": self.active_llm_engine_name(),
            "active_model": self.llm_config.active_model_id(),
            "holder": holder,
            "leases": leases,
            "waiters": waiters,
            "squatters": squatters,
            "gpu": gpu,
            "ram": ram,
            "glimmer_budget": budget.__dict__,
            "raw_berth": cli_status,
        }

    async def park_comfyui(self) -> dict[str, Any]:
        sess = await self._get_session()
        try:
            async with sess.post(
                f"{self.comfy_direct_url}/free",
                json={"unload_models": True, "free_memory": True},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                ok = resp.status == 200
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        await asyncio.sleep(0.3)
        gpu = read_gpu_telemetry()
        return {"ok": ok, "free_gb": gpu["free_gb"], "used_gb": gpu["used_gb"]}

    async def wait_vram_free(self, min_free_gib: float, timeout_s: float | None = None) -> dict[str, Any]:
        deadline = time.monotonic() + (timeout_s or self.config.vram_wait_timeout_s)
        last = read_gpu_telemetry()
        while time.monotonic() < deadline:
            last = read_gpu_telemetry()
            if not last["available"] or last["free_gb"] >= min_free_gib:
                return {"ok": True, "free_gb": last["free_gb"], "used_gb": last["used_gb"]}
            await asyncio.sleep(0.25)
        return {
            "ok": False,
            "free_gb": last["free_gb"],
            "used_gb": last["used_gb"],
            "required_free_gb": min_free_gib,
        }

    def build_llama_server_command(self) -> list[str]:
        return build_llama_server_command(self.llm_config)

    async def _is_direct_llm_healthy(self, url: str | None = None) -> bool:
        base = (url or self.llm_config.active_direct_url()).rstrip("/")
        try:
            sess = await self._get_session()
            async with sess.get(f"{base}/health", timeout=aiohttp.ClientTimeout(total=2)) as resp:
                return resp.status == 200
        except Exception:
            return False

    async def stop_llm(self, engine_name: str | None = None) -> dict[str, Any]:
        """Stop/drain active LLM engine(s) via Berth gateway or managed fallback process."""
        targets = [engine_name] if engine_name else [self.config.llamacpp_engine_name]
        stopped_any = False
        if await self.is_gateway_reachable():
            sess = await self._get_session()
            for eng in targets:
                try:
                    async with sess.post(
                        f"{self.config.gateway_url}/v1/berth/stop",
                        headers=self.gateway_headers(),
                        json={"engine": eng},
                        timeout=aiohttp.ClientTimeout(total=15),
                    ) as resp:
                        body = await resp.text()
                        if resp.status == 409:
                            LOGGER.debug("Berth stop %s: not running (409)", eng)
                        elif resp.status in (200, 202, 204):
                            stopped_any = True
                            LOGGER.info("Berth stopped %s", eng)
                        else:
                            LOGGER.warning("Berth stop %s -> %s %s", eng, resp.status, body[:200])
                except Exception as exc:
                    LOGGER.warning("Berth gateway stop %s failed: %s", eng, exc)
        if self._managed_llm_proc is not None and self._managed_llm_proc.returncode is None:
            stopped_any = True
        await self.stop_managed_llm()
        if self._active_holder in targets:
            self._active_holder = "idle"
        if not stopped_any:
            return {"ok": True, "already_idle": True}
        min_free = min(18.0, float(self.pipeline_config.hardware.vram_gib) * 0.72)
        return await self.wait_vram_free(min_free_gib=min_free, timeout_s=10.0)

    def _berth_proc_pid(self, name: str) -> int | None:
        """pidfile pid, validated to still be our berth proc (guards against pid reuse)."""
        pid_file = Path(self.pipeline_config.state_dir) / "pids" / f"{name}.pid"
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except (ValueError, OSError):
            return None
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                cmdline = fh.read().decode("utf-8", errors="replace")
        except OSError:
            return None
        if "berth" not in cmdline or name.split("-", 1)[-1] not in cmdline:
            return None
        return pid

    async def _restart_berth_proc(
        self,
        name: str,
        args: list[str],
        *,
        allow_start: bool = False,
    ) -> int | None:
        """SIGTERM the pidfile-owned berth proc, then spawn a fresh one on the current toml.

        Returns the new pid, or None when there is nothing safe to restart. Never kills
        by pattern, so another checkout's daemon/gateway is left alone.
        """
        berth_bin = resolve_binary(self.config.berth_bin, (str(Path.home() / ".local" / "bin" / "berth"), "berth"))
        if not berth_bin:
            return None
        pid_file = Path(self.pipeline_config.state_dir) / "pids" / f"{name}.pid"
        log_file = Path(self.pipeline_config.state_dir) / "logs" / f"{name}.log"
        old_pid = self._berth_proc_pid(name)
        if old_pid is not None:
            try:
                os.kill(old_pid, signal.SIGTERM)
                for _ in range(25):
                    await asyncio.sleep(0.2)
                    try:
                        os.kill(old_pid, 0)
                    except OSError:
                        break
                else:
                    try:
                        os.kill(old_pid, signal.SIGKILL)
                    except OSError:
                        pass
            except OSError:
                pass
        elif not allow_start and not pid_file.is_file():
            return None
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            lf = open(log_file, "ab")
            proc = await asyncio.create_subprocess_exec(
                berth_bin,
                *args,
                stdout=lf,
                stderr=lf,
                start_new_session=True,
            )
            lf.close()
            pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
            return proc.pid
        except Exception as exc:
            LOGGER.warning("berth %s restart failed: %s", name, exc)
            return None

    async def reload_llm_engine(self) -> dict[str, Any]:
        """Stop existing LLM engines, write updated berth.toml, and recycle daemon + gateway.

        The daemon caches engine definitions at boot, so a gateway-only restart leaves the
        old model wired up and the new one can never serve (chat spins forever). Restarting
        the daemon too makes the switch take effect live; `berth run` engines re-attach.
        """
        await self.stop_llm()
        toml_path = write_berth_toml(self.pipeline_config)
        ok, msg = validate_berth_toml(self.config.berth_bin, toml_path)

        daemon_reloaded = False
        gw_reloaded = False
        if ok:
            gateway_pid_file = Path(self.pipeline_config.state_dir) / "pids" / "berth-gateway.pid"
            gateway_managed = gateway_pid_file.is_file() or await self.is_gateway_reachable()
            if (
                await self._restart_berth_proc(
                    "berth-daemon",
                    ["daemon", "-config", str(toml_path)],
                    allow_start=gateway_managed,
                )
                is not None
            ):
                for _ in range(10):
                    if await self.query_berth_cli_status() is not None:
                        daemon_reloaded = True
                        break
                    await asyncio.sleep(0.5)
            gw_listen = self.config.gateway_url.replace("http://", "").replace("https://", "").rstrip("/")
            comfy_listen = self.config.comfyui_proxy_url.replace("http://", "").replace("https://", "").rstrip("/")
            if await self._restart_berth_proc(
                "berth-gateway",
                ["gateway", "-config", str(toml_path), "--listen", gw_listen,
                 "--comfyui-listen", comfy_listen],
            ) is not None:
                await asyncio.sleep(0.6)
                gw_reloaded = await self.is_gateway_reachable()

        return {
            "ok": ok,
            "berth_toml": str(toml_path),
            "validation": msg,
            "daemon_reloaded": daemon_reloaded,
            "gateway_reloaded": gw_reloaded,
            "backend": self.llm_config.backend,
            "model": self.llm_config.active_model_id(),
        }

    async def stop_managed_llm(self) -> None:
        proc = self._managed_llm_proc
        self._managed_llm_proc = None
        self._managed_llm_backend = ""
        if proc is None or proc.returncode is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass

    async def _engine_holds_active_lease(self, engine_name: str) -> bool:
        cli_status = await self.query_berth_cli_status()
        if not isinstance(cli_status, dict):
            return False
        for lease in cli_status.get("leases") or []:
            eng = lease.get("engine") or lease.get("as") or lease.get("name") or ""
            st = lease.get("state") or ""
            if eng == engine_name and st == "active":
                return True
        return False

    async def acquire_llm_turn(self) -> dict[str, Any]:
        """Ensure ComfyUI is parked and llama.cpp is ready."""
        async with self._turn_lock:
            engine_name = self.active_llm_engine_name()
            backend = "llamacpp"

            if await self.is_gateway_reachable():
                if not await self._engine_holds_active_lease(engine_name):
                    sess = await self._get_session()
                    try:
                        async with sess.post(
                            f"{self.config.gateway_url}/v1/berth/switch",
                            headers=self.gateway_headers(),
                            json={"engine": engine_name},
                            timeout=aiohttp.ClientTimeout(total=15),
                        ) as resp:
                            LOGGER.info("Berth switch -> %s (%s)", engine_name, resp.status)
                    except Exception as exc:
                        LOGGER.warning("Berth switch hint failed (gateway will still switch on request): %s", exc)
                self._active_holder = engine_name
                return {
                    "mode": "berth_gateway",
                    "backend": backend,
                    "engine": engine_name,
                    "base_url": f"{self.config.gateway_url}/v1",
                    "headers": self.gateway_headers(),
                }

            # Local fallback arbiter when Berth gateway is not running
            if self._managed_llm_backend and self._managed_llm_backend != backend:
                await self.stop_managed_llm()

            await self.park_comfyui()
            direct_url = self.llm_config.active_direct_url()
            if not await self._is_direct_llm_healthy(direct_url):
                model_path = self.llm_config.active_model_path()
                if not model_path or not Path(model_path).is_file():
                    raise RuntimeError(
                        f"Selected {backend} model file does not exist: {model_path!r}. "
                        "Open Folders / Model Stores to pick a valid model."
                    )
                min_free = self.config.min_free_gib_for_llm
                vram_check = await self.wait_vram_free(min_free)
                if not vram_check["ok"]:
                    raise RuntimeError(
                        f"Insufficient free VRAM for {backend}: "
                        f"{vram_check['free_gb']:.2f} GiB free < {min_free:.2f} GiB required."
                    )
                cmd = self.build_llama_server_command()
                LOGGER.info("Starting fallback %s server: %s", backend, " ".join(cmd))
                self._managed_llm_proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
                self._managed_llm_backend = backend
                deadline = time.monotonic() + 90.0
                while time.monotonic() < deadline:
                    if self._managed_llm_proc.returncode is not None:
                        err = b""
                        if self._managed_llm_proc.stderr:
                            err = await self._managed_llm_proc.stderr.read()
                        raise RuntimeError(
                            f"{backend} exited early ({self._managed_llm_proc.returncode}): "
                            f"{err.decode('utf-8', errors='replace')[-1500:]}"
                        )
                    if await self._is_direct_llm_healthy(direct_url):
                        break
                    await asyncio.sleep(0.5)
                else:
                    await self.stop_managed_llm()
                    raise RuntimeError(f"Timed out waiting for {backend} /health.")

            self._active_holder = engine_name
            return {
                "mode": "local_fallback",
                "backend": backend,
                "engine": engine_name,
                "base_url": f"{direct_url.rstrip('/')}/v1",
                "headers": {},
            }

    async def acquire_comfy_turn(self) -> dict[str, Any]:
        """Ensure LLM releases VRAM before ComfyUI starts MiniMax H3 generation."""
        async with self._turn_lock:
            if await self.is_gateway_reachable():
                cli_status = await self.query_berth_cli_status()
                daemon_up = isinstance(cli_status, dict)
                if not daemon_up:
                    LOGGER.error(
                        "Berth gateway is reachable but berthd is unreachable — GPU leases are UNPROTECTED "
                        "and llama-server may still hold VRAM! Restart stack cleanly with stop_stack.sh --all && start_stack.sh."
                    )
                    holds_lease = False
                else:
                    holds_lease = any(
                        (lease.get("engine") or lease.get("as") or lease.get("name") or "") == self.config.comfy_engine_name
                        and (lease.get("state") or "") == "active"
                        for lease in (cli_status.get("leases") or [])
                    )
                if not holds_lease:
                    sess = await self._get_session()
                    try:
                        async with sess.post(
                            f"{self.config.gateway_url}/v1/berth/switch",
                            headers=self.gateway_headers(),
                            json={"engine": self.config.comfy_engine_name},
                            timeout=aiohttp.ClientTimeout(total=15),
                        ) as resp:
                            LOGGER.info("Berth switch -> %s (%s)", self.config.comfy_engine_name, resp.status)
                    except Exception as exc:
                        LOGGER.warning("Berth switch to comfyui failed: %s", exc)
                self._active_holder = self.config.comfy_engine_name
                return {
                    "mode": "berth_gateway",
                    "comfy_url": self.config.comfyui_proxy_url,
                    "berth_daemon_up": daemon_up,
                }

            await self.stop_managed_llm()
            wait_res = await self.wait_vram_free(min_free_gib=18.5, timeout_s=12.0)
            self._active_holder = self.config.comfy_engine_name
            return {
                "mode": "local_fallback",
                "comfy_url": self.comfy_direct_url,
                "vram": wait_res,
            }


def ensure_berth_stack(config: PipelineConfig) -> BerthClient:
    return BerthClient(pipeline_config=config)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="keystone Berth & ComfyUI config generator")
    parser.add_argument("--config", default=None, help="Path to keystone config.json")
    parser.add_argument("--write-config", action="store_true", help="Write berth.toml and extra_model_paths.yaml")
    parser.add_argument("--print-comfy-flags", action="store_true", help="Print resolved ComfyUI memory & preview CLI flags (one per line)")
    ns = parser.parse_args()
    cfg = load_pipeline_config(ns.config)
    if ns.print_comfy_flags:
        for flag in resolve_comfy_launch_flags(cfg)["flags"]:
            print(flag)
    elif ns.write_config:
        p = write_berth_toml(cfg)
        print(f"Wrote {p} and {cfg.comfy.extra_model_paths_file}")
    else:
        print(generate_berth_toml(cfg))
