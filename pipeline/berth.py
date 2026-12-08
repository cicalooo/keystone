"""Berth GPU lease orchestration, dynamic berth.toml generation (llama.cpp + ComfyUI), and NVML/RAM telemetry."""
from __future__ import annotations

import asyncio
from collections import deque
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp

from .gguf_meta import speculation_args
from .ninfer_meta import NINFER_SPEC_MODES, find_ngram_table, inspect_ninfer, ninfer_speculation_args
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
                        raw_mem = getattr(p, "usedGpuMemory", None)
                        if not isinstance(raw_mem, (int, float)) or raw_mem < 0 or raw_mem > mem.total:
                            raw_mem = 0
                        used_mb = round(raw_mem / (1024 ** 2), 1)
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


_KEYSTONE_GPU_MARKERS = ("llama-server", "ninfer", "comfyui/main.py", "keystone", "berth")
_LLM_GPU_MARKERS = ("llama-server", "ninfer")
LLM_RESIDUAL_MIB = 512


def gpu_other_apps_mib(device_index: int = 0) -> tuple[int, list[str]]:
    """VRAM held right now by processes that are not part of the Keystone stack (browser,
    chat apps, compositor), measured with NVML, and their names. (0, []) when unknown."""
    gpu = read_gpu_telemetry(device_index)
    total = 0.0
    names: list[str] = []
    for p in gpu.get("processes") or []:
        try:
            cmd = Path(f"/proc/{p['pid']}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            cmd = str(p.get("name") or "")
        if any(m in cmd for m in _KEYSTONE_GPU_MARKERS):
            continue
        mb = float(p.get("vram_mb") or 0)
        if mb > 0:
            total += mb
            names.append(f"{p.get('name') or p['pid']} {mb:.0f} MiB")
    return int(total), names


def gpu_llm_vram_mib(device_index: int = 0) -> tuple[int, list[str]]:
    """VRAM held right now by Keystone's LLM engine processes (llama-server / ninfer)."""
    gpu = read_gpu_telemetry(device_index)
    total = 0.0
    names: list[str] = []
    for p in gpu.get("processes") or []:
        try:
            cmd = Path(f"/proc/{p['pid']}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            cmd = str(p.get("name") or "")
        if not any(m in cmd for m in _LLM_GPU_MARKERS):
            continue
        mb = float(p.get("vram_mb") or 0)
        if mb > 0:
            total += mb
            names.append(f"{p.get('name') or p['pid']} {mb:.0f} MiB")
    return int(total), names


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


_HELP_CACHE: dict[tuple[str, float], str] = {}


def llama_server_supports(llama_bin: str, token: str) -> bool:
    """True when ``llama-server --help`` mentions ``token`` (cached per binary + mtime)."""
    return binary_supports(llama_bin, token)


def binary_supports(binary: str, token: str) -> bool:
    """True when ``<binary> --help`` mentions ``token`` (cached per resolved binary + mtime)."""
    path = shutil.which(binary) or binary
    try:
        key = (str(Path(path).resolve()), Path(path).stat().st_mtime)
    except OSError:
        return False
    text = _HELP_CACHE.get(key)
    if text is None:
        try:
            res = subprocess.run([path, "--help"], capture_output=True, text=True, timeout=30)
            text = (res.stdout or "") + (res.stderr or "")
        except (OSError, subprocess.SubprocessError):
            text = ""
        _HELP_CACHE[key] = text
    return token in text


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
    spec_args, spec_report = speculation_args(
        llm.model_path, getattr(llm, "speculation", "auto"), int(getattr(llm, "spec_draft_n_max", 0) or 0))
    if spec_args and spec_report.get("type", "").startswith("draft-") and not llama_server_supports(llama_bin, spec_report["type"]):
        LOGGER.warning("llama-server at %s has no --spec-type %s; speculation off (update llama.cpp)",
                       llama_bin, spec_report["type"])
        spec_args = []
    if spec_args:
        LOGGER.info("llama-server speculation: %s (%s)", " ".join(spec_args), spec_report.get("detail", spec_report.get("mode")))
    cmd += spec_args
    if llm.slot_save_path:
        Path(llm.slot_save_path).mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(llm.slot_save_path, 0o700)
        except OSError:
            pass
        cmd += ["--slot-save-path", llm.slot_save_path]
    return cmd


def resolve_ninfer_bin(llm: LLMConfig) -> str:
    return (
        resolve_binary(llm.ninfer_serve_bin, ("ninfer-serve", "/opt/ninfer/ninfer-serve", "/usr/local/bin/ninfer-serve"))
        or ""
    )


def ninfer_ngram_table(llm: LLMConfig) -> str:
    """The n-gram table this ninfer model needs: the configured one, else the one beside it."""
    if llm.ninfer_ngram_table and Path(llm.ninfer_ngram_table).is_file():
        return llm.ninfer_ngram_table
    art = inspect_ninfer(llm.ninfer_model_path)
    if not art.names_ngram_table:
        return ""
    return find_ngram_table(llm.ninfer_model_path)


def ninfer_can_suspend(llm: LLMConfig) -> bool:
    """--model-suspend applies to Qwen3.5-family artifacts only (Qwen4/Flash-Next, Gemma 4,
    Inkling 2, DeepSeek and Flint refuse it at startup)."""
    if not llm.ninfer_suspend:
        return False
    return inspect_ninfer(llm.ninfer_model_path).family == "qwen3"


def build_ninfer_serve_command(llm: LLMConfig, vram_gib: float = 24.0) -> list[str]:
    """ninfer-serve command line. Never passes --request-log-jsonl (prompts stay private).

    Every optional flag is checked against this binary's --help, so an older build keeps
    starting (it just lacks the feature)."""
    nbin = resolve_ninfer_bin(llm) or llm.ninfer_serve_bin or "ninfer-serve"
    has = lambda flag: binary_supports(nbin, flag)  # noqa: E731
    art = inspect_ninfer(llm.ninfer_model_path)
    cmd = [
        nbin,
        llm.ninfer_model_path,
        "--host", "127.0.0.1",
        "--port", str(_port_from_url(llm.ninfer_direct_url, 8082)),
        "--max-context", str(max(2048, int(llm.ninfer_context_length))),
        "--max-concurrency", "1",
        "--model-id", llm.effective_ninfer_model_id(),
        "--kv-headroom-mib", str(max(256, int(llm.ninfer_kv_headroom_mib))),
        "--host-cache-mib", str(max(0, int(llm.ninfer_host_cache_mib))),
    ]
    residency = ninfer_expert_residency(llm, vram_gib)
    if residency and has("--expert-residency"):
        cmd += ["--expert-residency", residency]
    kv_dt = (llm.ninfer_kv_dtype or "auto").strip().lower()
    if kv_dt and kv_dt != "auto":
        cmd += ["--kv-dtype", kv_dt]
    if llm.ninfer_vision and (art.has("vision") or not art.readable):
        cmd.append("--vision")
        res = (llm.ninfer_vision_residency or "overlay").strip().lower()
        cmd += ["--vision-residency", res if res in ("resident", "overlay", "cpu") else "overlay"]
        if int(llm.ninfer_vision_max_merged) >= 64:
            cmd += ["--vision-max-merged", str(min(16384, int(llm.ninfer_vision_max_merged)))]
        fps = float(llm.video_fps or 0)
        if fps > 0 and abs(fps - 2.0) > 1e-6 and has("--video-fps"):
            cmd += ["--video-fps", f"{min(8.0, fps):g}"]
    table = ninfer_ngram_table(llm)
    if table and has("--ngram-table"):
        cmd += ["--ngram-table", table]
    spec_args, _ = ninfer_speculation_args(
        art, llm.ninfer_spec, int(llm.ninfer_draft_tokens or 0), int(llm.ninfer_ngram_draft_tokens),
        int(llm.ninfer_lookup_ngram), llm.ninfer_draft_model)
    if "--adaptive-mtp" in spec_args and not has("--adaptive-mtp"):
        spec_args = [a for a in spec_args if a != "--adaptive-mtp"]
    cmd += spec_args
    if int(llm.ninfer_prefill_chunk or 0) > 0:
        cmd += ["--prefill-chunk", str(int(llm.ninfer_prefill_chunk))]
    if llm.ninfer_prefix_cache_file and has("--prefix-cache-file"):
        pc = Path(llm.ninfer_prefix_cache_file).expanduser()
        pc.parent.mkdir(parents=True, exist_ok=True)
        cmd += ["--prefix-cache-file", str(pc)]
    if ninfer_can_suspend(llm) and has("--model-suspend"):
        cmd.append("--model-suspend")
    if int(llm.ninfer_stats_port or 0) > 0:
        cmd += ["--stats-port", str(int(llm.ninfer_stats_port))]
    return cmd


# LLMConfig fields baked into the ninfer-serve command line (a change restarts the engine).
NINFER_LAUNCH_KEYS = (
    "ninfer_serve_bin", "ninfer_model_path", "ninfer_model_id", "ninfer_ngram_table", "ninfer_context_length",
    "ninfer_kv_dtype", "ninfer_vision", "ninfer_vision_residency", "ninfer_vision_max_merged",
    "ninfer_kv_headroom_mib", "ninfer_host_cache_mib", "ninfer_expert_residency", "ninfer_spec", "ninfer_draft_tokens",
    "ninfer_ngram_draft_tokens", "ninfer_lookup_ngram", "ninfer_draft_model", "ninfer_prefill_chunk",
    "ninfer_suspend", "ninfer_stats_port",
)
_NINFER_KV_DTYPES = ("auto", "bf16", "int8", "fp8", "rk8v4", "rk4v4", "rk4v4-e8", "k8v4", "nvfp4")


def apply_ninfer_settings(llm: LLMConfig, body: dict[str, Any]) -> None:
    """Validated ninfer_* settings from an apply request body (unknown keys ignored)."""
    def _int(key: str, lo: int, hi: int) -> None:
        if body.get(key) is not None:
            try:
                setattr(llm, key, max(lo, min(hi, int(body[key]))))
            except (TypeError, ValueError):
                pass

    for key in ("ninfer_model_path", "ninfer_ngram_table", "ninfer_draft_model", "ninfer_model_id"):
        if body.get(key) is not None:
            setattr(llm, key, str(body[key]).strip())
    if body.get("ninfer_model_path") and not body.get("ninfer_model_id"):
        llm.ninfer_model_id = ""  # derive from the new file
    if body.get("ninfer_spec") is not None:
        m = str(body["ninfer_spec"]).strip().lower()
        llm.ninfer_spec = m if m in NINFER_SPEC_MODES else "auto"
    if body.get("ninfer_kv_dtype") is not None:
        k = str(body["ninfer_kv_dtype"]).strip().lower()
        llm.ninfer_kv_dtype = k if k in _NINFER_KV_DTYPES else "int8"
    if body.get("ninfer_expert_residency") is not None:
        r = str(body["ninfer_expert_residency"]).strip().lower()
        llm.ninfer_expert_residency = r if r in ("auto", "device", "host", "disk") else "auto"
    if body.get("ninfer_vision_residency") is not None:
        r = str(body["ninfer_vision_residency"]).strip().lower()
        llm.ninfer_vision_residency = r if r in ("resident", "overlay", "cpu") else "overlay"
    for key in ("ninfer_vision", "ninfer_suspend", "ninfer_native_video"):
        if body.get(key) is not None:
            setattr(llm, key, bool(body[key]))
    _int("ninfer_context_length", 2048, 262144)
    _int("ninfer_draft_tokens", 0, 15)
    _int("ninfer_ngram_draft_tokens", -1, 63)
    _int("ninfer_lookup_ngram", -1, 64)
    _int("ninfer_prefill_chunk", 0, 16384)
    _int("ninfer_host_cache_mib", 0, 65536)
    _int("ninfer_kv_headroom_mib", 256, 8192)
    _int("ninfer_vision_max_merged", 0, 16384)


def ninfer_speculation_report(llm: LLMConfig) -> dict[str, Any]:
    art = inspect_ninfer(llm.ninfer_model_path)
    _, report = ninfer_speculation_args(
        art, llm.ninfer_spec, int(llm.ninfer_draft_tokens or 0), int(llm.ninfer_ngram_draft_tokens),
        int(llm.ninfer_lookup_ngram), llm.ninfer_draft_model)
    report.update(components=list(art.components), source=art.source, engine="ninfer",
                  expert_residency=ninfer_expert_residency(llm),
                  ngram_table=ninfer_ngram_table(llm), suspend=ninfer_can_suspend(llm))
    return report


# Margin on top of the VRAM other apps are measured to hold (they grow a little: a new
# browser tab, a video call) plus the CUDA context a parked ComfyUI keeps.
NINFER_FIT_MARGIN_MIB = 1024
# With host/disk experts the GPU holds the dense weights, KV and an expert cache that
# ninfer sizes to the VRAM actually free, so the lease only needs to cover the floor.
NINFER_HOST_EXPERTS_LEASE_MIB = 10240
# Runtime + workspace + vision overlay + KV beyond the weights (32K int8 context).
NINFER_RUNTIME_OVERHEAD_MIB = 2600


def _ninfer_weights_mib(llm: LLMConfig) -> float:
    try:
        return Path(llm.ninfer_model_path).stat().st_size / (1024 ** 2)
    except OSError:
        return 16000.0


def ninfer_usable_mib(vram_gib: float = 24.0, other_apps_mib: int | None = None) -> int:
    """VRAM ninfer can really have: the card less what other apps hold now (measured)."""
    if other_apps_mib is None:
        other_apps_mib, _ = gpu_other_apps_mib()
    return int(vram_gib * 1024 - max(0, other_apps_mib) - NINFER_FIT_MARGIN_MIB)


def ninfer_expert_residency(llm: LLMConfig, vram_gib: float = 24.0) -> str:
    """'device' or 'host' for MoE artifacts, '' for dense ones (flag not passed)."""
    art = inspect_ninfer(llm.ninfer_model_path)
    if not art.moe:
        return ""
    mode = (llm.ninfer_expert_residency or "auto").strip().lower()
    if mode in ("device", "host", "disk"):
        return mode
    fits = _ninfer_weights_mib(llm) + NINFER_RUNTIME_OVERHEAD_MIB <= ninfer_usable_mib(vram_gib)
    return "device" if fits else "host"


def fit_lease_mib(want_mib: int, vram_gib: float = 24.0, other_apps_mib: int | None = None) -> int:
    """Clamp an LLM lease to what Berth can actually free: the card less the VRAM other apps
    (browser, chat apps, compositor) hold right now, measured with NVML, less a small margin.
    Berth never grants a lease larger than that; it waits forever and the turn never starts."""
    return int(max(2048, min(int(want_mib), ninfer_usable_mib(vram_gib, other_apps_mib))))


def ninfer_needs_mib(llm: LLMConfig, vram_gib: float = 24.0) -> int:
    """Berth's needs_mib for ninfer: what the engine really needs, no arbitrary cap.
    Device experts: weights + KV/workspace (auto only picks device when that fits beside the
    apps measured on the card). Host/disk experts: a floor; ninfer sizes its GPU expert
    cache to the VRAM that is actually free."""
    if ninfer_expert_residency(llm, vram_gib) in ("host", "disk"):
        return NINFER_HOST_EXPERTS_LEASE_MIB
    return int(max(2048, _ninfer_weights_mib(llm) + NINFER_RUNTIME_OVERHEAD_MIB))


def llamacpp_needs_mib(llm: LLMConfig, vram_gib: float = 24.0) -> int:
    """Estimate llama.cpp VRAM lease in MiB using the glimmer budget model."""
    try:
        w_gib = (Path(llm.model_path).stat().st_size / GIB) if (llm.model_path and Path(llm.model_path).is_file()) else 12.0
    except OSError:
        w_gib = 12.0
    try:
        m_gib = (Path(llm.mmproj_path).stat().st_size / GIB) if (llm.mmproj_path and Path(llm.mmproj_path).is_file()) else 0.0
    except OSError:
        m_gib = 0.0
    budget = estimate_glimmer_vram_gib(
        weights_gib=w_gib,
        mmproj_gib=m_gib,
        context_len=int(llm.context_length or 32768),
        kv_type=str(llm.kv_cache_type or "q8_0"),
        cpu_embed=bool(llm.cpu_embed),
        cpu_mmproj=bool(llm.cpu_mmproj),
        card_gib=float(vram_gib or 24.0),
    )
    return int(max(2048, round(budget.peak_llm_gib * 1024)))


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


def resolve_park_limits(total_ram_gb: float | None = None) -> dict[str, float]:
    """RAM guards for parked engines, scaled to the host.

    * ``floor_gib``: Berth stops a parked engine when free RAM falls below this
      (the OOM guard; 0 would leave the choice to the kernel's OOM killer).
    * ``max_gib``: the most RAM one parked engine may hold; a bigger one is stopped
      instead of parked, so a parked ComfyUI can never crowd out llama.cpp's mmap.
    * ``pressure``: PSI memory-stall percentage above which parked engines are stopped.

    64 GiB host -> floor 9.4, max 28.2; 32 GiB -> floor 8, max 8; 128 GiB -> floor 19.2, max 57.6.
    """
    ram = float(total_ram_gb if total_ram_gb is not None else (read_ram_telemetry().get("total_gb") or 64.0))
    floor = round(max(8.0, ram * 0.15), 1)
    max_park = round(max(4.0, min(ram * 0.45, ram - 24.0)), 1)
    return {"floor_gib": floor, "max_gib": max_park, "pressure": 50.0}


def generate_berth_toml(config: PipelineConfig) -> str:
    """Render keystone's managed Berth configuration covering llama.cpp, NInfer and ComfyUI."""
    llm = config.llm
    berth = config.berth
    gw_listen = berth.gateway_url.replace("http://", "").replace("https://", "").rstrip("/")
    park = resolve_park_limits()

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
        f"floor_gib = {park['floor_gib']}",
        f"max_gib = {park['max_gib']}",
        f"pressure = {park['pressure']}",
        "residual_max_gib = 2.0",
        'ttl = "12h"',
        "",
        "[squatters]",
        'allow = ["waterfox", "firefox", "chromium", "chrome", "brave", "vivaldi", "zen", "librewolf", "Discord", "discord", "vesktop", "slack", "spotify", "obsidian", "steamwebhelper", "Xorg", "kwin", "Hyprland", "sway", "waybar", "plasmashell", "gnome-shell", "mutter", "niri", "river", "ghostty", "kitty", "alacritty", "wezterm", "foot", "electron", "code", "cursor", "zed", "agy", "coolercontrol", "serein"]',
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
        card_gib = float(config.hardware.vram_gib or 24.0)
        w_mib = llamacpp_needs_mib(llm, card_gib)
        lines += [
            "[[engine]]",
            f"name = {_toml_str(berth.llamacpp_engine_name)}",
            'type = "llamacpp"',
            f"url = {_toml_str(llm.direct_url)}",
            f"start = {_toml_str_list(cmd)}",
            f"serves = [{_toml_str(alias)}]",
            'priority = "foreground"',
            f"needs_mib = {fit_lease_mib(w_mib, card_gib)}",
        ]
        # Prefetch exactly this model (+ projector), not its whole folder: a shared llm/
        # directory full of GGUFs would otherwise evict the ComfyUI stack from page cache.
        prefetch = [str(Path(llm.model_path))]
        if llm.mmproj_path and Path(llm.mmproj_path).is_file():
            prefetch.append(str(Path(llm.mmproj_path)))
        lines.append(f"prefetch = [{', '.join(_toml_str(x) for x in prefetch)}]")
        if llm.slot_save_path:
            lines += [
                f"kv_snapshots = {_toml_str(llm.slot_save_path)}",
                "kv_snapshots_mib = 8192",
            ]
        lines += [f"drain_slots = {_toml_str(llm.direct_url)}", ""]

    # 2. NInfer engine (when ninfer-serve and a .ninfer artifact are configured)
    if resolve_ninfer_bin(llm) and llm.ninfer_model_path and Path(llm.ninfer_model_path).is_file():
        ncmd = build_ninfer_serve_command(llm, float(config.hardware.vram_gib or 24.0))
        nid = llm.effective_ninfer_model_id()
        lines += [
            "[[engine]]",
            f"name = {_toml_str(berth.ninfer_engine_name)}",
            'type = "ninfer"',
            f"url = {_toml_str(llm.ninfer_direct_url)}",
            f"start = {_toml_str_list(ncmd)}",
            f"serves = [{_toml_str(nid)}]",
            'priority = "foreground"',
            f"needs_mib = {fit_lease_mib(ninfer_needs_mib(llm, float(config.hardware.vram_gib or 24.0)), float(config.hardware.vram_gib or 24.0))}",
        ]
        # The n-gram table (10+ GiB) is read a few rows per token (--ngram-residency disk):
        # the page cache keeps its hot rows. Prefetching all of it would evict ComfyUI.
        prefetch = [str(Path(llm.ninfer_model_path))]
        lines.append(f"prefetch = [{', '.join(_toml_str(x) for x in prefetch)}]")
        # ninfer serves llama.cpp-shaped /slots (is_processing): drain waits for idle slots.
        lines.append(f"drain_slots = {_toml_str(llm.ninfer_direct_url)}")
        if "--model-suspend" in ncmd:
            # Park = ninfer's own suspend: device memory released, Engine + host caches kept;
            # wakes in ~2 s instead of a cold load.
            base = llm.ninfer_direct_url.rstrip("/")
            lines += [
                'park = "hook"',
                f"park_url = {_toml_str(f'{base}/v1/models/{nid}/suspend')}",
                f"resume_url = {_toml_str(f'{base}/v1/models/{nid}/resume')}",
            ]
        lines.append("")

    # 3. Bundled keystone ComfyUI engine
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
        # Park in RAM on a drain (WARM) instead of stopping: the next render resumes in
        # seconds. [park] floor_gib / max_gib / pressure stop it before RAM runs short.
        'park = "hook"',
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
        self._llm_stderr_tail: deque[str] = deque(maxlen=60)
        self._llm_stderr_task: asyncio.Task[None] | None = None
        self._managed_llm_backend: str = ""
        self._managed_llm_suspendable: bool = False
        self._session: aiohttp.ClientSession | None = None
        self._status_cache: tuple[float, dict[str, Any] | None] | None = None

    def active_llm_engine_name(self) -> str:
        return self.config.ninfer_engine_name if self.llm_config.is_ninfer() else self.config.llamacpp_engine_name

    def llm_engine_names(self) -> list[str]:
        return [self.config.llamacpp_engine_name, self.config.ninfer_engine_name]

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=30, connect=5)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def close(self) -> None:
        await self.stop_managed_llm()
        if self._session and not getattr(self._session, "closed", False):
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


    STATUS_CACHE_S = 1.5

    def invalidate_status_cache(self) -> None:
        self._status_cache = None

    def engine_lease_wait_reason(self, engine_name: str, since: float) -> str:
        """Berth's latest 'waiting: ...' reason for an engine whose lease is not granted yet,
        from ~/.local/state/berth/engines/<engine>.log (written by `berth run`). '' when the
        engine is not waiting (or the log predates ``since``, a time.time() stamp)."""
        log = Path.home() / ".local" / "state" / "berth" / "engines" / f"{engine_name}.log"
        try:
            if log.stat().st_mtime < since:
                return ""
            with open(log, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 16384))
                tail = f.read().decode("utf-8", "replace").splitlines()
        except OSError:
            return ""
        for line in reversed(tail):
            if line.startswith("berth:"):
                msg = line[len("berth:"):].strip()
                return msg[len("waiting:"):].strip() if msg.startswith("waiting:") else ""
        return ""

    async def unpark_all(self) -> bool:
        """Drop parked engines (a parked ComfyUI keeps a CUDA context on the card)."""
        berth_bin = resolve_binary(self.config.berth_bin, (str(Path.home() / ".local" / "bin" / "berth"), "berth"))
        if not berth_bin:
            return False
        try:
            proc = await asyncio.create_subprocess_exec(
                berth_bin, "unpark", "--all",
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
            _, err = await asyncio.wait_for(proc.communicate(), timeout=30.0)
            if proc.returncode != 0:
                LOGGER.warning("berth unpark --all -> %s: %s", proc.returncode, err.decode(errors="replace")[:200])
            else:
                LOGGER.info("berth unpark --all: parked engines dropped to free the card for the LLM")
            self.invalidate_status_cache()
            return proc.returncode == 0
        except Exception as exc:
            LOGGER.warning("berth unpark --all failed: %s", exc)
            return False

    async def wait_model_served(self, model_id: str, timeout_s: float = 10.0) -> bool | None:
        """Block on the gateway's ``GET /v1/berth/wait?model=`` until the engine answers.

        True once served, False on timeout/refusal, None when the gateway does not offer
        the endpoint (callers fall back to polling ``/v1/models``).
        """
        try:
            sess = await self._get_session()
            async with sess.get(
                f"{self.config.gateway_url}/v1/berth/wait",
                params={"model": model_id},
                headers=self.gateway_headers(),
                timeout=aiohttp.ClientTimeout(total=max(0.5, float(timeout_s))),
            ) as resp:
                if resp.status == 200:
                    return True
                if resp.status in (400, 404, 405, 501):
                    return None
                return False
        except asyncio.TimeoutError:
            return False
        except aiohttp.ClientConnectorError:
            return None
        except Exception:
            return None

    async def query_berth_cli_status(self, *, max_age_s: float | None = None) -> dict[str, Any] | None:
        """``berth status --format json``, cached briefly: a turn and the telemetry poll
        both ask within the same second, and each ask spawns a process."""
        ttl = self.STATUS_CACHE_S if max_age_s is None else float(max_age_s)
        cached = getattr(self, "_status_cache", None)
        if cached is not None and ttl > 0 and time.monotonic() - cached[0] < ttl:
            return cached[1]
        status = await self._query_berth_cli_status_uncached()
        self._status_cache = (time.monotonic(), status)
        return status

    async def _query_berth_cli_status_uncached(self) -> dict[str, Any] | None:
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
                active_lease = next((l for l in leases if (l.get("state") or "") == "active"), None)
                busy_lease = next(
                    (l for l in leases if (l.get("state") or "") in ("draining", "parking", "releasing")),
                    None,
                )
                chosen = active_lease or busy_lease or leases[0]
                eng = chosen.get("engine") or chosen.get("as") or chosen.get("name") or holder
                st = chosen.get("state") or ""
                holder = f"{eng} (parked)" if st == "parked" else eng

        active_path = Path(self.llm_config.active_model_path()) if self.llm_config.active_model_path() else Path("")
        mmproj_path = (Path(self.llm_config.mmproj_path)
                       if self.llm_config.mmproj_path and not self.llm_config.is_ninfer() else Path(""))
        w_gib = (active_path.stat().st_size / GIB) if (str(active_path) and active_path.is_file()) else 11.94
        m_gib = (mmproj_path.stat().st_size / GIB) if (str(mmproj_path) and mmproj_path.is_file()) else 0.0
        eff_card_gib = (
            float(gpu["total_gb"])
            if hw.profile == "auto" and gpu.get("available") and float(gpu.get("total_gb") or 0) > 0
            else float(hw.vram_gib)
        )
        other_apps_mib, other_apps = gpu_other_apps_mib()
        usable_lease_mib = ninfer_usable_mib(eff_card_gib, other_apps_mib)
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
            "other_apps_mib": other_apps_mib,
            "other_apps": other_apps,
            "usable_lease_mib": usable_lease_mib,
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

    async def wait_llm_vram_released(
        self,
        timeout_s: float = 20.0,
        max_residual_mib: int = LLM_RESIDUAL_MIB,
    ) -> dict[str, Any]:
        """Wait until llama-server / ninfer processes release GPU VRAM (<= residual)."""
        deadline = time.monotonic() + max(0.5, float(timeout_s))
        llm_mib = 0
        procs: list[str] = []
        gpu = read_gpu_telemetry()
        while True:
            gpu = read_gpu_telemetry()
            if not gpu["available"]:
                return {
                    "ok": True,
                    "llm_vram_mib": 0,
                    "llm_processes": [],
                    "free_gb": gpu["free_gb"],
                    "used_gb": gpu["used_gb"],
                }
            llm_mib, procs = gpu_llm_vram_mib()
            if llm_mib <= max_residual_mib:
                return {
                    "ok": True,
                    "llm_vram_mib": llm_mib,
                    "llm_processes": procs,
                    "free_gb": gpu["free_gb"],
                    "used_gb": gpu["used_gb"],
                }
            if time.monotonic() >= deadline:
                return {
                    "ok": False,
                    "llm_vram_mib": llm_mib,
                    "llm_processes": procs,
                    "free_gb": gpu["free_gb"],
                    "used_gb": gpu["used_gb"],
                }
            await asyncio.sleep(0.25)

    def build_llama_server_command(self) -> list[str]:
        return build_llama_server_command(self.llm_config)

    def build_active_llm_command(self) -> list[str]:
        if self.llm_config.is_ninfer():
            return build_ninfer_serve_command(self.llm_config, float(self.pipeline_config.hardware.vram_gib or 24.0))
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
        targets = [engine_name] if engine_name else self.llm_engine_names()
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
        self.invalidate_status_cache()
        if not stopped_any:
            return {"ok": True, "already_idle": True}
        return await self.wait_llm_vram_released(timeout_s=20.0)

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
                self.invalidate_status_cache()
                for _ in range(10):
                    if await self.query_berth_cli_status(max_age_s=0.0) is not None:
                        daemon_reloaded = True
                        break
                    await asyncio.sleep(0.5)
            gw_listen = self.config.gateway_url.replace("http://", "").replace("https://", "").rstrip("/")
            comfy_listen = self.config.comfyui_proxy_url.replace("http://", "").replace("https://", "").rstrip("/")
            if await self._restart_berth_proc(
                "berth-gateway",
                ["gateway", "-config", str(toml_path), "--listen", gw_listen,
                 "--comfyui-listen", comfy_listen],
                allow_start=gateway_managed,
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

    @staticmethod
    async def _drain_stderr(proc: asyncio.subprocess.Process, tail: "deque[str]") -> None:
        stream = proc.stderr
        if stream is None:
            return
        try:
            while True:
                line = await stream.readline()
                if not line:
                    return
                tail.append(line.decode("utf-8", errors="replace"))
        except Exception:
            return

    async def suspend_managed_ninfer(self) -> bool:
        """Fallback-mode park: ask our own ninfer-serve to give back its device memory
        (--model-suspend). The Engine, host caches and retained conversations stay; the next
        request resumes it in ~2 s. False when not applicable or refused (then stop it)."""
        proc = self._managed_llm_proc
        if (proc is None or proc.returncode is not None or self._managed_llm_backend != "ninfer"
                or not getattr(self, "_managed_llm_suspendable", False)):
            return False
        base = self.llm_config.ninfer_direct_url.rstrip("/")
        mid = self.llm_config.effective_ninfer_model_id()
        try:
            sess = await self._get_session()
            async with sess.post(f"{base}/v1/models/{mid}/suspend", json={},
                                 timeout=aiohttp.ClientTimeout(total=30)) as resp:
                body = await resp.text()
                if resp.status == 200:
                    LOGGER.info("ninfer suspended (device memory released)")
                    return True
                LOGGER.warning("ninfer suspend -> %s %s; stopping it instead", resp.status, body[:200])
        except Exception as exc:
            LOGGER.warning("ninfer suspend failed (%s); stopping it instead", exc)
        return False

    async def stop_managed_llm(self) -> None:
        proc = self._managed_llm_proc
        backend = self._managed_llm_backend
        stderr_task = getattr(self, "_llm_stderr_task", None)
        self._managed_llm_proc = None
        self._managed_llm_backend = ""
        self._managed_llm_suspendable = False
        self._llm_stderr_task = None
        if proc is not None and proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                try:
                    proc.terminate()
                except OSError:
                    pass
            try:
                # ninfer saves its prefix-cache file on SIGTERM: give it time to finish.
                await asyncio.wait_for(proc.wait(), timeout=15.0 if backend == "ninfer" else 2.0)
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
        if stderr_task is not None and not stderr_task.done():
            stderr_task.cancel()
            try:
                await stderr_task
            except (asyncio.CancelledError, Exception):
                pass

    async def _engine_holds_active_lease(self, engine_name: str) -> bool:
        cli_status = await self.query_berth_cli_status(max_age_s=0.5)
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
            backend = "ninfer" if self.llm_config.is_ninfer() else "llamacpp"

            if await self.is_gateway_reachable():
                if not await self._engine_holds_active_lease(engine_name):
                    self.invalidate_status_cache()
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
                min_free = (
                    min(self.config.min_free_gib_for_llm,
                        ninfer_needs_mib(self.llm_config, float(self.pipeline_config.hardware.vram_gib or 24.0)) / 1024.0)
                    if backend == "ninfer" else self.config.min_free_gib_for_llm
                )
                vram_check = await self.wait_vram_free(min_free)
                if not vram_check["ok"]:
                    raise RuntimeError(
                        f"Insufficient free VRAM for {backend}: "
                        f"{vram_check['free_gb']:.2f} GiB free < {min_free:.2f} GiB required."
                    )
                cmd = self.build_active_llm_command()
                LOGGER.info("Starting fallback %s server: %s", backend, " ".join(cmd))
                self._managed_llm_proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
                self._managed_llm_backend = backend
                self._managed_llm_suspendable = "--model-suspend" in cmd
                # llama-server logs heavily (video vision especially). Nothing read the pipe
                # after startup, so once its 64 KiB buffer filled llama-server blocked on a log
                # write and the chat froze. Drain it for the process lifetime; keep a tail.
                tail: deque[str] = deque(maxlen=60)
                self._llm_stderr_tail = tail
                drain = asyncio.create_task(self._drain_stderr(self._managed_llm_proc, tail))
                self._llm_stderr_task = drain
                deadline = time.monotonic() + (240.0 if backend == "ninfer" else 90.0)
                while time.monotonic() < deadline:
                    if self._managed_llm_proc.returncode is not None:
                        try:
                            await asyncio.wait_for(drain, timeout=2.0)
                        except (asyncio.TimeoutError, Exception):
                            pass
                        raise RuntimeError(
                            f"{backend} exited early ({self._managed_llm_proc.returncode}): "
                            f"{''.join(tail)[-1500:]}"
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

    def _lease_states(self, cli_status: dict[str, Any] | None) -> tuple[bool, bool, list[str]]:
        """Return (comfy_active, llm_busy, active_llm_names) from berth status JSON."""
        if not isinstance(cli_status, dict):
            return False, False, []
        comfy_active = False
        llm_busy = False
        active_llms: list[str] = []
        llm_names = set(self.llm_engine_names())
        for lease in cli_status.get("leases") or []:
            eng = lease.get("engine") or lease.get("as") or lease.get("name") or ""
            st = lease.get("state") or ""
            if eng == self.config.comfy_engine_name and st == "active":
                comfy_active = True
            if eng in llm_names and st in ("active", "draining", "releasing", "parking"):
                llm_busy = True
                active_llms.append(eng)
        return comfy_active, llm_busy, active_llms

    async def _is_comfy_direct_ready(self) -> bool:
        try:
            sess = await self._get_session()
            async with sess.get(f"{self.comfy_direct_url}/system_stats", timeout=aiohttp.ClientTimeout(total=2)) as resp:
                return resp.status == 200
        except Exception:
            return False

    async def acquire_comfy_turn(self) -> dict[str, Any]:
        """Ensure LLM releases VRAM and ComfyUI holds an active lease before workflow submission."""
        async with self._turn_lock:
            if await self.is_gateway_reachable():
                cli_status = await self.query_berth_cli_status(max_age_s=0.0)
                daemon_up = isinstance(cli_status, dict)
                if not daemon_up:
                    LOGGER.error(
                        "Berth gateway is reachable but berthd is unreachable — GPU leases are UNPROTECTED "
                        "and llama-server may still hold VRAM! Restart stack cleanly with stop_stack.sh --all && start_stack.sh."
                    )
                    await self.stop_llm()
                    await self.wait_llm_vram_released(timeout_s=20.0)
                    self._active_holder = self.config.comfy_engine_name
                    return {
                        "mode": "berth_gateway",
                        "comfy_url": self.config.comfyui_proxy_url,
                        "berth_daemon_up": False,
                    }

                comfy_active, llm_busy, _ = self._lease_states(cli_status)
                llm_mib, _ = gpu_llm_vram_mib()
                if comfy_active and not llm_busy and llm_mib <= LLM_RESIDUAL_MIB:
                    self._active_holder = self.config.comfy_engine_name
                    return {
                        "mode": "berth_gateway",
                        "comfy_url": self.config.comfyui_proxy_url,
                        "berth_daemon_up": True,
                    }

                switch_started = time.time()
                self.invalidate_status_cache()
                sess = await self._get_session()
                switch_ok = False
                try:
                    async with sess.post(
                        f"{self.config.gateway_url}/v1/berth/switch",
                        headers=self.gateway_headers(),
                        json={"engine": self.config.comfy_engine_name},
                        timeout=aiohttp.ClientTimeout(total=30),
                    ) as resp:
                        LOGGER.info("Berth switch -> %s (%s)", self.config.comfy_engine_name, resp.status)
                        switch_ok = resp.status < 400
                except Exception as exc:
                    LOGGER.warning("Berth switch to comfyui failed: %s", exc)
                if not switch_ok:
                    await self.stop_llm()

                timeout_s = max(45.0, float(self.config.vram_wait_timeout_s or 15.0) * 3.0)
                deadline = time.monotonic() + timeout_s
                blocked_since: float | None = None
                last_reason = ""
                while True:
                    cli_status = await self.query_berth_cli_status(max_age_s=0.0)
                    comfy_active, llm_busy, active_llms = self._lease_states(cli_status)
                    llm_mib, llm_procs = gpu_llm_vram_mib()
                    reason = self.engine_lease_wait_reason(self.config.comfy_engine_name, switch_started)
                    if reason:
                        last_reason = reason
                        low_reason = reason.lower()
                        if any(tok in low_reason for tok in ("pinned", "training", "hold", "refused")):
                            blocked_since = blocked_since or time.monotonic()
                            if time.monotonic() - blocked_since >= 15.0:
                                raise RuntimeError(f"Berth cannot grant ComfyUI lease: {reason}")
                        else:
                            blocked_since = None
                    else:
                        blocked_since = None

                    if comfy_active and not llm_busy and llm_mib <= LLM_RESIDUAL_MIB:
                        if await self._is_comfy_direct_ready():
                            break
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            f"Timed out waiting for ComfyUI GPU lease after LLM turn "
                            f"(comfy_active={comfy_active}, llm_busy={llm_busy} {active_llms}, "
                            f"llm_vram_mib={llm_mib} {llm_procs}"
                            + (f", berth={last_reason}" if last_reason else "")
                            + ")."
                        )
                    await asyncio.sleep(0.3)

                self._active_holder = self.config.comfy_engine_name
                return {
                    "mode": "berth_gateway",
                    "comfy_url": self.config.comfyui_proxy_url,
                    "berth_daemon_up": True,
                }

            if not await self.suspend_managed_ninfer():
                await self.stop_managed_llm()
            rel = await self.wait_llm_vram_released(timeout_s=20.0)
            if not rel["ok"]:
                raise RuntimeError(
                    f"LLM engine did not release VRAM before ComfyUI render "
                    f"({rel['llm_vram_mib']} MiB still held by {rel['llm_processes']})."
                )
            other_mib, _ = gpu_other_apps_mib()
            card_gib = float(self.pipeline_config.hardware.vram_gib or 24.0)
            min_free = max(4.0, min(16.0, card_gib * 0.65 - other_mib / 1024.0))
            wait_res = await self.wait_vram_free(min_free_gib=min_free, timeout_s=12.0)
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
