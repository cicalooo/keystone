"""Berth GPU lease orchestration, dynamic berth.toml generation (llama.cpp + ComfyUI), and NVML/RAM telemetry."""
from __future__ import annotations

import asyncio
from collections import deque
import dataclasses
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import threading
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp

from .gguf_meta import (
    _SPLIT_SHARD_RE,
    inspect_gguf_model,
    speculation_args,
    supported_llamacpp_spec_modes,
)
from .basalt_meta import inspect_basalt
from .ninfer_meta import (
    NINFER_SPEC_MODES,
    find_ngram_table,
    inspect_ninfer,
    ninfer_speculation_args,
    supported_ninfer_spec_modes,
)
from .config import (
    BerthConfig,
    GIB,
    KEYSTONE_ROOT_DEFAULT,
    LLMConfig,
    PipelineConfig,
    estimate_glimmer_vram_gib,
    load_pipeline_config,
    refmods_dir,
    resolve_binary,
    write_comfy_extra_model_paths,
)

LOGGER = logging.getLogger("keystone.berth")


_NVML_LOCK = threading.Lock()
_NVML_READY = False


def _nvml():
    """pynvml, initialised once per process. nvmlInit + nvmlShutdown around every read cost
    ~15 ms on the event loop, several times per 1.5 s telemetry tick; the queries alone ~2 ms."""
    global _NVML_READY
    import pynvml

    with _NVML_LOCK:
        if not _NVML_READY:
            pynvml.nvmlInit()
            _NVML_READY = True
    return pynvml


def _nvml_reset() -> None:
    """Drop the NVML session after an error so the next read re-initialises (driver reload)."""
    global _NVML_READY
    with _NVML_LOCK:
        if _NVML_READY:
            _NVML_READY = False
            try:
                import pynvml

                pynvml.nvmlShutdown()
            except Exception:
                pass


def read_gpu_telemetry(device_index: int = 0, default_vram_gib: float = 24.0) -> dict[str, Any]:
    """Read GPU VRAM usage and active GPU processes via NVML."""
    try:
        pynvml = _nvml()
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
        except Exception:
            _nvml_reset()
            raise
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


_KEYSTONE_GPU_MARKERS = ("llama-server", "ninfer", "basalt", "comfyui/main.py", "keystone", "berth")
_LLM_GPU_MARKERS = ("llama-server", "ninfer", "basalt")
LLM_RESIDUAL_MIB = 512


# Device memory NVML charges to no process (driver reservations, clients whose usage it
# cannot read, e.g. some Wayland GPU processes). ~0.9 GiB on a 3090 desktop: it is as
# unavailable to Keystone as a browser's VRAM, so it counts as "other apps".
_UNATTRIBUTED_MIN_MIB = 64

# Other apps' VRAM moves (tabs, video calls, games). Launch plans use the highest
# reading of the last OTHER_APPS_PEAK_WINDOW_S, so a plan made in a quiet second does not
# overcommit the card when the apps grow back a moment later.
OTHER_APPS_PEAK_WINDOW_S = 120.0
_OTHER_APPS_HISTORY: deque[tuple[float, int]] = deque(maxlen=512)


def reset_other_apps_history() -> None:
    _OTHER_APPS_HISTORY.clear()


def _record_other_apps(mib: int, now: float | None = None) -> None:
    _OTHER_APPS_HISTORY.append((time.monotonic() if now is None else now, int(mib)))


def recent_other_apps_peak_mib(window_s: float | None = None, now: float | None = None) -> int:
    """Highest other-apps VRAM measured within the window (0 when nothing was measured)."""
    now = time.monotonic() if now is None else now
    window = OTHER_APPS_PEAK_WINDOW_S if window_s is None else float(window_s)
    return max((m for t, m in _OTHER_APPS_HISTORY if now - t <= window), default=0)


def gpu_other_apps_mib(device_index: int = 0, gpu: dict[str, Any] | None = None) -> tuple[int, list[str]]:
    """VRAM held right now by everything that is not the Keystone stack: other processes
    (browser, chat apps, compositor) plus device memory NVML charges to no process, and
    their names. (0, []) when unknown.
    Pass ``gpu`` (a read_gpu_telemetry() result) to reuse a reading taken this tick."""
    if gpu is None:
        gpu = read_gpu_telemetry(device_index)
    total = 0.0
    all_procs = 0.0
    names: list[str] = []
    for p in gpu.get("processes") or []:
        mb = max(0.0, float(p.get("vram_mb") or 0))
        all_procs += mb
        try:
            cmd = Path(f"/proc/{p['pid']}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            cmd = str(p.get("name") or "")
        if any(m in cmd for m in _KEYSTONE_GPU_MARKERS):
            continue
        if mb > 0:
            total += mb
            names.append(f"{p.get('name') or p['pid']} {mb:.0f} MiB")
    used_mib = float(gpu.get("used_bytes") or 0) / (1024 ** 2)
    if gpu.get("available") and used_mib > 0:
        unattributed = used_mib - all_procs
        if unattributed >= _UNATTRIBUTED_MIN_MIB:
            total += unattributed
            names.append(f"driver/unattributed {unattributed:.0f} MiB")
        _record_other_apps(int(total))
    return int(total), names


def planning_other_apps_mib(device_index: int = 0) -> int:
    """Other apps' VRAM to plan an LLM launch against: now, or their recent peak if higher."""
    now_mib, _ = gpu_other_apps_mib(device_index)
    return max(int(now_mib), recent_other_apps_peak_mib())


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
_VERSION_CACHE: dict[tuple[str, float], str] = {}


def llama_server_supports(llama_bin: str, token: str) -> bool:
    """True when ``llama-server --help`` mentions ``token`` (cached per binary + mtime)."""
    return binary_supports(llama_bin, token)


def _binary_help_text(binary: str) -> str:
    path = shutil.which(binary) or binary
    try:
        key = (str(Path(path).resolve()), Path(path).stat().st_mtime)
    except OSError:
        return ""
    text = _HELP_CACHE.get(key)
    if text is None:
        try:
            res = subprocess.run([path, "--help"], capture_output=True, text=True, timeout=30)
            text = (res.stdout or "") + (res.stderr or "")
        except (OSError, subprocess.SubprocessError):
            text = ""
        _HELP_CACHE[key] = text
    return text


def _binary_version_text(binary: str) -> str:
    path = shutil.which(binary) or binary
    try:
        key = (str(Path(path).resolve()), Path(path).stat().st_mtime)
    except OSError:
        return ""
    ver = _VERSION_CACHE.get(key)
    if ver is None:
        try:
            res = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=10)
            raw = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
            ver = raw.splitlines()[0].strip() if raw else ""
        except (OSError, subprocess.SubprocessError):
            ver = ""
        _VERSION_CACHE[key] = ver
    return ver


def binary_supports(binary: str, token: str) -> bool:
    """True when ``<binary> --help`` mentions ``token`` (cached per resolved binary + mtime)."""
    return token in _binary_help_text(binary)


def probe_llamacpp_capabilities(llama_bin: str) -> dict[str, Any]:
    """Parse supported speculation types and performance flags from ``llama-server --help``."""
    text = _binary_help_text(llama_bin)
    m = re.search(r"--spec-type\s+([a-z0-9_,-]+)", text)
    spec_types = [s.strip() for s in m.group(1).split(",") if s.strip() and s.strip() != "none"] if m else []
    return {
        "version": _binary_version_text(llama_bin),
        "supported_spec_types": spec_types,
        "cache_reuse": "--cache-reuse" in text,
        "cache_ram": "--cache-ram" in text,
        "draft_kv_quant": "-ctkd" in text,
        "draft_ngl": "-ngld" in text or "--spec-draft-ngl" in text,
        "draft_ubatch": "--spec-draft-n-ubatch" in text,
        "fit_target": "--fit-target" in text,
        "mtmd_batch": "--mtmd-batch-max-tokens" in text,
        "ngram_mod_params": "--spec-ngram-mod-n-match" in text,
    }


def probe_ninfer_capabilities(ninfer_bin: str) -> dict[str, Any]:
    """Parse supported speculation modes and kernel flags from ``ninfer-serve --help``."""
    text = _binary_help_text(ninfer_bin)
    spec_types: list[str] = []
    for m in re.finditer(r"--spec\s+([a-z0-9_|,-]+)", text):
        raw = m.group(1)
        if "|" in raw:
            spec_types = [s.strip() for s in raw.split("|") if s.strip() and s.strip() != "none"]
            break
    return {
        "version": _binary_version_text(ninfer_bin),
        "supported_spec_types": spec_types,
        "adaptive_mtp": "--adaptive-mtp" in text,
        "fast_prefill": "--fast-prefill-kernel" in text,
        "prefill_cublas": "--prefill-cublas" in text,
        "mlp_a8_decode": "--mlp-a8-decode" in text,
        "model_suspend": "--model-suspend" in text,
        "prefix_cache": "--prefix-cache-file" in text,
        "expert_residency": "--expert-residency" in text,
        "video_fps": "--video-fps" in text,
        "ngram_table": "--ngram-table" in text,
        "lookup_ngram": "--lookup-ngram" in text,
        "ngram_draft_tokens": "--ngram-draft-tokens" in text,
    }


def _resolve_llama_bin(llm: LLMConfig) -> str:
    return (
        resolve_binary(llm.llama_server_bin, (str(Path.home() / ".local" / "bin" / "llama-server"), "llama-server"))
        or llm.llama_server_bin
        or "llama-server"
    )


def llamacpp_speculation(
    llm: LLMConfig,
    *,
    candidate_drafts: list[str] | None = None,
    warn: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """The speculation llama-server will actually run: the configured mode filtered by what
    this binary supports. Launch, VRAM budget, prefetch and the status report all use it, so
    they agree on the drafter (a cross-folder drafter the budget missed could OOM a
    full-offload launch)."""
    llama_bin = _resolve_llama_bin(llm)
    caps = probe_llamacpp_capabilities(llama_bin)
    bin_specs = set(caps.get("supported_spec_types") or [])
    spec_args, spec_report = speculation_args(
        llm.model_path,
        getattr(llm, "speculation", "auto"),
        int(getattr(llm, "spec_draft_n_max", 0) or 0),
        getattr(llm, "draft_model_path", ""),
        candidate_drafts=candidate_drafts,
        binary_spec_types=bin_specs or None,
    )
    spec_t = str(spec_report.get("type") or "")
    if spec_args and spec_t and spec_t != "none" and not llama_server_supports(llama_bin, spec_t):
        if warn:
            LOGGER.warning("llama-server at %s has no --spec-type %s; speculation off (update llama.cpp)",
                           llama_bin, spec_t)
        return [], {"mode": spec_report.get("mode", "auto"), "type": "none",
                    "detail": f"llama-server lacks --spec-type {spec_t}"}
    return spec_args, spec_report


class GpuMemoryShortError(RuntimeError):
    """An LLM launch could not get the VRAM it planned for (other apps hold it)."""


# Below this much free VRAM no LLM engine can start (dense weights, CUDA context, KV).
LLM_START_FLOOR_GIB = 2.0


# ---------- GPU-memory fallback ladder ----------
# Other apps' VRAM moves while Keystone runs, so a launch planned a minute ago can find
# less free memory than planned. A launch that runs out of GPU memory is retried one rung
# lower instead of failing the turn:
#   llama.cpp  1: projector on CPU, +1 GiB --fit slack
#              2: + no draft model, +2 GiB slack
#   NInfer     1: MoE experts in host memory, Vision overlay, +1 GiB KV headroom
#              2: + Vision on CPU, no speculation, embedding in host memory, +2 GiB
#   Basalt     1: MoE: +1 GiB VRAM reserve; dense: no speculation
#              2: MoE: +2 GiB VRAM reserve, no speculation
# A rung holds for FIT_LEVEL_TTL_S; the next cold start after that tries the full plan
# again. Applying LLM settings resets it.
MAX_FIT_LEVEL = 2
FIT_LEVEL_TTL_S = 900.0
_FIT_LEVELS: dict[str, tuple[int, float]] = {}


def current_fit_level(backend: str) -> int:
    return _FIT_LEVELS.get(backend, (0, 0.0))[0]


def fit_level_age_s(backend: str) -> float:
    entry = _FIT_LEVELS.get(backend)
    return time.monotonic() - entry[1] if entry else 0.0


def set_fit_level(backend: str, level: int) -> None:
    level = max(0, min(MAX_FIT_LEVEL, int(level)))
    if level:
        _FIT_LEVELS[backend] = (level, time.monotonic())
    else:
        _FIT_LEVELS.pop(backend, None)


def reset_fit_levels() -> None:
    _FIT_LEVELS.clear()


def _resolve_fit_level(backend: str, level: int | None) -> int:
    return current_fit_level(backend) if level is None else max(0, min(MAX_FIT_LEVEL, int(level)))


def describe_fit_level(backend: str, level: int) -> str:
    if level <= 0:
        return "full GPU plan"
    if backend == "ninfer":
        if level == 1:
            return "MoE experts in host memory, Vision overlay, +1 GiB headroom"
        return "Vision on CPU, no speculation, embedding in host memory, +2 GiB headroom"
    if backend == "basalt":
        return "a smaller GPU expert cache (MoE) or no speculation (dense)" if level == 1 else "no speculation"
    if level == 1:
        return "vision projector on CPU, +1 GiB fit slack"
    return "vision projector on CPU, no draft model, +2 GiB fit slack"


_GPU_OOM_MARKERS = (
    "out of memory", "out of gpu memory", "outofmemory", "cudaerrormemoryallocation",
    "cuda_error_out_of_memory", "cudamalloc failed", "allocation on device",
)


def is_gpu_oom_error(text: str) -> bool:
    """True for a CUDA / engine out-of-GPU-memory message (not host RAM exhaustion)."""
    low = str(text or "").lower()
    if not any(m in low for m in _GPU_OOM_MARKERS):
        return False
    gpu_words = ("gpu", "cuda", "device", "vram", "cudamalloc")
    return not ("host memory" in low and not any(w in low for w in gpu_words))


_EMBED_FIT_NOTE_LOGGED = False


def build_llama_server_command(
    llm: LLMConfig,
    vram_gib: float = 24.0,
    *,
    candidate_drafts: list[str] | None = None,
    level: int | None = None,
) -> list[str]:
    global _EMBED_FIT_NOTE_LOGGED
    level = _resolve_fit_level("llamacpp", level)
    llama_bin = _resolve_llama_bin(llm)
    spec_args, spec_report = llamacpp_speculation(llm, candidate_drafts=candidate_drafts, warn=True)
    if level >= 2 and "-md" in spec_args:
        # The drafter's weights and KV go; n-gram drafting needs no VRAM, so it stays.
        spec_args, spec_report = llamacpp_speculation(dataclasses.replace(llm, speculation="ngram-mod"), candidate_drafts=[])
        if "-md" in spec_args:
            spec_args, spec_report = [], {**spec_report, "type": "none"}
        spec_report = {**spec_report, "draft_model": "", "detail": "draft model off (GPU memory fallback)"}
        LOGGER.warning("llama-server GPU fallback level %d: draft model off to free VRAM (%s)", level,
                       spec_report.get("type") or "no speculation")

    # One NVML read for every fit decision below (each read is an NVML round trip).
    other_apps_mib = planning_other_apps_mib()
    use_cpu_mmproj = level >= 1 or llamacpp_effective_cpu_mmproj(
        llm, vram_gib, other_apps_mib, candidate_drafts=candidate_drafts
    )
    usable_mib = llamacpp_usable_mib(vram_gib, other_apps_mib)
    if use_cpu_mmproj and not llm.cpu_mmproj:
        LOGGER.debug(
            "llama-server: offloading mmproj to CPU (--no-mmproj-offload) so main model + drafter stay on GPU within %d MiB usable VRAM",
            usable_mib,
        )
    need_mib = llamacpp_needs_mib(llm, vram_gib, cpu_mmproj_override=use_cpu_mmproj, candidate_drafts=candidate_drafts)
    fit_gpu = need_mib <= usable_mib
    # '-ngl auto' lets llama.cpp's --fit place layers against the VRAM that is free when it
    # actually starts (other apps move between this plan and the launch); when everything
    # fits it changes nothing. Builds without --fit only take a layer count.
    can_fit = llama_server_supports(llama_bin, "--fit")
    ngl = "auto" if can_fit else "99"

    batch_sz = max(256, min(8192, int(getattr(llm, "batch_size", 2048) or 2048)))
    ubatch_sz = max(128, min(2048, int(getattr(llm, "ubatch_size", 512) or 512)))

    cmd = [
        llama_bin,
        "-m",
        llm.model_path,
        "--alias",
        llm.effective_llamacpp_alias(),
        "-c",
        str(int(llm.context_length)),
        "-b",
        str(batch_sz),
        "-ub",
        str(ubatch_sz),
        "-np",
        "1",
        "-ngl",
        ngl,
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
    cache_reuse = int(getattr(llm, "cache_reuse", 256) or 0)
    if cache_reuse > 0 and llama_server_supports(llama_bin, "--cache-reuse"):
        cmd += ["--cache-reuse", str(cache_reuse)]
    cache_ram_mib = int(getattr(llm, "cache_ram_mib", 8192))
    if cache_ram_mib >= 0 and llama_server_supports(llama_bin, "--cache-ram"):
        cmd += ["--cache-ram", str(cache_ram_mib)]
    if llm.mmproj_path and Path(llm.mmproj_path).is_file():
        cmd += ["--mmproj", llm.mmproj_path]
        if use_cpu_mmproj:
            cmd += ["--no-mmproj-offload"]
        elif llama_server_supports(llama_bin, "--mtmd-batch-max-tokens"):
            mtmd_toks = 2048 if (usable_mib - need_mib) >= 2560 else 1024
            cmd += ["--mtmd-batch-max-tokens", str(mtmd_toks)]
    if llm.cpu_embed:
        if not can_fit:
            cmd += ["-ot", r"token_embd\.weight=CPU"]
        elif not _EMBED_FIT_NOTE_LOGGED:
            # llama.cpp keeps the input embedding in host memory already, and any -ot
            # override makes --fit abort ("tensor_buft_overrides already set by user"),
            # which would pin every layer on the GPU however little VRAM is free.
            _EMBED_FIT_NOTE_LOGGED = True
            LOGGER.debug("llama-server: cpu_embed needs no -ot override with --fit (input embedding stays in host memory)")
    if spec_args:
        # DEBUG, not INFO: this builder also runs on every berth.toml regeneration for
        # both engines (incl. while NInfer is the active backend); the actual launch logs the full command.
        LOGGER.debug("llama-server speculation: %s (%s)", " ".join(spec_args), spec_report.get("detail", spec_report.get("mode")))
        cmd += spec_args
        if spec_report.get("type") == "ngram-mod" and llama_server_supports(llama_bin, "--spec-ngram-mod-n-match"):
            cmd += ["--spec-ngram-mod-n-match", "12", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "16"]
        if "-md" in spec_args:
            if fit_gpu and llama_server_supports(llama_bin, "-ngld"):
                cmd += ["-ngld", "99"]
            if llama_server_supports(llama_bin, "-ctkd"):
                cmd += ["-ctkd", llm.kv_cache_type, "-ctvd", llm.kv_cache_type]
            if llama_server_supports(llama_bin, "--spec-draft-n-ubatch"):
                cmd += ["--spec-draft-n-ubatch", "256"]
    if can_fit and llama_server_supports(llama_bin, "--fit-target"):
        fit_target = LLAMACPP_FIT_MARGIN_MIB  # llama.cpp's own default margin
        if not fit_gpu and "-md" in spec_args:
            draft_p = str(spec_report.get("draft_model") or "")
            try:
                draft_mib = int((Path(draft_p).stat().st_size / (1024 ** 2)) + 512) if draft_p and Path(draft_p).is_file() else 2048
            except OSError:
                draft_mib = 2048
            fit_target += draft_mib
        fit_target += 1024 * level  # fallback rungs leave room for apps that grew mid-launch
        if fit_target != LLAMACPP_FIT_MARGIN_MIB:
            cmd += ["--fit-target", str(fit_target)]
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


def ninfer_effective_vision_residency(
    llm: LLMConfig,
    vram_gib: float = 24.0,
    expert_residency: str | None = None,
    *,
    level: int | None = None,
) -> str:
    if inspect_ninfer(llm.ninfer_model_path).family == "muse-glimmer":
        return "resident"  # the engine refuses overlay and cpu for it
    level = _resolve_fit_level("ninfer", level)
    res = (llm.ninfer_vision_residency or "auto").strip().lower()
    if level >= 2:
        return "cpu"
    if level >= 1 and res != "cpu":
        return "overlay"
    if res in ("resident", "overlay", "cpu"):
        return res
    exp_res = expert_residency if expert_residency is not None else ninfer_expert_residency(llm, vram_gib, level=level)
    if exp_res in ("host", "disk"):
        return "overlay"
    fits_vis = _ninfer_weights_mib(llm) + NINFER_RUNTIME_OVERHEAD_MIB + 2048 <= ninfer_usable_mib(vram_gib)
    return "resident" if fits_vis else "overlay"


def _ninfer_spec_mode(llm: LLMConfig, level: int) -> str:
    """Speculation mode for a launch: drafters hold device memory, so rung 2 drops them."""
    return "off" if level >= 2 else llm.ninfer_spec


def build_ninfer_serve_command(llm: LLMConfig, vram_gib: float = 24.0, *, level: int | None = None) -> list[str]:
    """ninfer-serve command line. Never passes --request-log-jsonl (prompts stay private).

    Every optional flag is checked against this binary's --help, so an older build keeps
    starting (it just lacks the feature). ``level`` is the GPU-memory fallback rung
    (None: the current one)."""
    level = _resolve_fit_level("ninfer", level)
    nbin = resolve_ninfer_bin(llm) or llm.ninfer_serve_bin or "ninfer-serve"
    has = lambda flag: binary_supports(nbin, flag)  # noqa: E731
    art = inspect_ninfer(llm.ninfer_model_path)
    residency = ninfer_expert_residency(llm, vram_gib, level=level)
    cmd = [
        nbin,
        llm.ninfer_model_path,
        "--host", "127.0.0.1",
        "--port", str(_port_from_url(llm.ninfer_direct_url, 8082)),
        "--max-context", str(max(2048, int(llm.ninfer_context_length))),
        "--max-concurrency", "1",
        "--model-id", llm.effective_ninfer_model_id(),
        "--kv-headroom-mib", str(max(256, int(llm.ninfer_kv_headroom_mib)) + 1024 * level),
        "--host-cache-mib", str(max(0, int(llm.ninfer_host_cache_mib))),
    ]
    if residency and has("--expert-residency"):
        cmd += ["--expert-residency", residency]
    kv_dt = (llm.ninfer_kv_dtype or "auto").strip().lower()
    if kv_dt and kv_dt != "auto":
        cmd += ["--kv-dtype", kv_dt]
    if llm.ninfer_vision and (art.has("vision") or not art.readable):
        cmd.append("--vision")
        res = ninfer_effective_vision_residency(llm, vram_gib, expert_residency=residency, level=level)
        cmd += ["--vision-residency", res]
        if int(llm.ninfer_vision_max_merged) >= 64:
            cmd += ["--vision-max-merged", str(min(16384, int(llm.ninfer_vision_max_merged)))]
        fps = float(llm.video_fps or 0)
        if fps > 0 and abs(fps - 2.0) > 1e-6 and has("--video-fps"):
            cmd += ["--video-fps", f"{min(8.0, fps):g}"]
    table = ninfer_ngram_table(llm)
    if table and has("--ngram-table"):
        cmd += ["--ngram-table", table]
    caps = probe_ninfer_capabilities(nbin)
    ni_specs = set(caps["supported_spec_types"]) if caps.get("supported_spec_types") else None
    spec_args, _ = ninfer_speculation_args(
        art,
        _ninfer_spec_mode(llm, level),
        int(llm.ninfer_draft_tokens or 0),
        int(llm.ninfer_ngram_draft_tokens),
        int(llm.ninfer_lookup_ngram),
        llm.ninfer_draft_model,
        expert_residency=residency,
        binary_spec_types=ni_specs,
    )
    if "--adaptive-mtp" in spec_args and not has("--adaptive-mtp"):
        spec_args = [a for a in spec_args if a != "--adaptive-mtp"]
    cmd += spec_args
    # The engine refuses host embeddings for the other families.
    if level >= 2 and art.family in ("qwen3", "qwen4") and has("--embedding-residency"):
        cmd += ["--embedding-residency", "host"]
    fast_prefill_kv = kv_dt in ("auto", "int8", "fp8", "rk8v4", "rk4v4", "rk4v4-e8", "rk2v4-e8")
    if getattr(llm, "ninfer_fast_prefill", True) and fast_prefill_kv and has("--fast-prefill-kernel"):
        cmd.append("--fast-prefill-kernel")
    use_cublas = bool(getattr(llm, "ninfer_prefill_cublas", True)) and has("--prefill-cublas")
    if use_cublas:
        cmd.append("--prefill-cublas")
    if getattr(llm, "ninfer_mlp_a8_decode", False) and has("--mlp-a8-decode"):
        cmd.append("--mlp-a8-decode")
    if getattr(llm, "ninfer_no_prefill_a8", False) and has("--no-prefill-a8"):
        cmd.append("--no-prefill-a8")
    if art.family == "muse-glimmer" and has("--nvfp4-w4a8-int"):
        # shortcut: measured faster on an RTX 3090, slower on an RTX 5090; check the GPU if one is used.
        cmd.append("--nvfp4-w4a8-int")
    pchunk = int(llm.ninfer_prefill_chunk or 0)
    if pchunk > 0:
        cmd += ["--prefill-chunk", str(pchunk)]
    elif use_cublas and residency != "host" and has("--prefill-chunk"):
        cmd += ["--prefill-chunk", "2048"]
    # Muse Glimmer has no hybrid prefix cache; the engine refuses to start with the flag.
    if llm.ninfer_prefix_cache_file and art.family != "muse-glimmer" and has("--prefix-cache-file"):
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
    "ninfer_fast_prefill", "ninfer_prefill_cublas", "ninfer_mlp_a8_decode", "ninfer_no_prefill_a8",
    "ninfer_suspend", "ninfer_stats_port",
)


def resolve_basalt_bin(llm: LLMConfig) -> str:
    return resolve_binary(llm.basalt_bin, ("basalt", "/opt/basalt/bin/basalt")) or ""


def _basalt_spec_off(llm: LLMConfig, level: int) -> bool:
    # A dense pack has no expert cache to shrink, so its drafter goes first.
    return level >= (2 if inspect_basalt(llm.basalt_model_path).moe else 1)


def build_basalt_serve_command(llm: LLMConfig, *, level: int | None = None) -> list[str]:
    """``basalt serve`` command line. The engine picks the pack's drafter and window itself.
    ``level`` is the GPU-memory fallback rung (None: the current one)."""
    level = _resolve_fit_level("basalt", level)
    pack = inspect_basalt(llm.basalt_model_path)
    cmd = [
        resolve_basalt_bin(llm) or llm.basalt_bin or "basalt", "serve", llm.basalt_model_path,
        "--host", "127.0.0.1",
        "--port", str(_port_from_url(llm.basalt_direct_url, 8083)),
        "--alias", llm.effective_basalt_model_id(),
        "--max-context", str(max(2048, int(llm.basalt_context_length))),
        "--kv", llm.basalt_kv if llm.basalt_kv in BASALT_KV_TYPES else "int8",
        "--totals-file", "none",
    ]
    if pack.arch in ("qwen4exp", "museglimmer"):
        # Qwen4 otherwise reserves 3.9 GiB for 64 slots. Models with a single slot refuse the flag.
        cmd += ["--max-running", "1"]
    if llm.basalt_vision and pack.has_vision:
        cmd += ["--vision", "dynamic"]
    if pack.moe:
        # Reserves of Basalt's own RTX 3090 / 64 GB config; the expert cache takes the rest.
        cmd += ["--vram-reserve-mib", str(700 + 1024 * level), "--ram-reserve-mib", "6144"]
    if _basalt_spec_off(llm, level):
        cmd += ["--spec", "0"]
    return cmd


_BASALT_REFUSALS: dict[tuple[Any, ...], str] = {}


def basalt_pack_refusal(llm: LLMConfig, model_path: str) -> str:
    """Why the installed Basalt cannot load this pack, '' when it can. Asks the engine itself with
    the GPU hidden: it checks the pack's header and architecture before it looks for a card."""
    binary = resolve_basalt_bin(llm)
    if not binary:
        return "basalt is not installed (not on PATH or in /opt/basalt/bin)."
    if not inspect_basalt(model_path).readable:
        return f"{Path(model_path).name} is not a readable .basalt pack."
    key = (os.path.realpath(binary), os.stat(binary).st_mtime_ns, model_path, os.stat(model_path).st_mtime_ns)
    if key not in _BASALT_REFUSALS:
        try:
            res = subprocess.run(
                [binary, "--model", model_path, "--tokens", "1"],
                capture_output=True, text=True, timeout=20, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
        except (OSError, subprocess.SubprocessError) as exc:
            LOGGER.warning("basalt pack check failed: %s", exc)
            return ""
        m = re.search(r"error: --model: ([^\n]*)", res.stdout + res.stderr)
        _BASALT_REFUSALS[key] = (
            f"The installed Basalt ({_binary_version_text(binary)}) cannot load {Path(model_path).name}: {m.group(1)}"
            if m else ""
        )
    return _BASALT_REFUSALS[key]


BASALT_KV_TYPES = ("int8", "fp16")
# LLMConfig fields baked into the basalt command line (a change restarts the engine).
BASALT_LAUNCH_KEYS = (
    "basalt_bin", "basalt_model_path", "basalt_model_id", "basalt_context_length", "basalt_kv", "basalt_vision",
)


def apply_basalt_settings(llm: LLMConfig, body: dict[str, Any]) -> None:
    """Validated basalt_* settings from an apply request body (unknown keys ignored)."""
    if body.get("basalt_model_path"):
        llm.basalt_model_path = str(body["basalt_model_path"]).strip()
        llm.basalt_model_id = ""  # derive from the new file
    if body.get("basalt_model_id") is not None:
        llm.basalt_model_id = str(body["basalt_model_id"]).strip()
    if body.get("basalt_kv") in BASALT_KV_TYPES:
        llm.basalt_kv = body["basalt_kv"]
    if body.get("basalt_vision") is not None:
        llm.basalt_vision = bool(body["basalt_vision"])
    if body.get("basalt_context_length") is not None:
        try:
            llm.basalt_context_length = max(2048, min(262144, int(body["basalt_context_length"])))
        except (TypeError, ValueError):
            pass


def basalt_speculation_report(llm: LLMConfig) -> dict[str, Any]:
    pack = inspect_basalt(llm.basalt_model_path)
    level = current_fit_level("basalt")
    off = _basalt_spec_off(llm, level)
    return {
        "engine": "basalt",
        "mode": "auto",
        "type": "none" if off or not pack.drafters else pack.drafters[0],
        "detail": "drafter off (GPU memory fallback)" if off else "" if pack.drafters else "the pack has no drafter",
        "fit_level": level,
        "fit_fallback": describe_fit_level("basalt", level) if level else "",
    }


def basalt_needs_mib(llm: LLMConfig) -> int:
    """Berth's needs_mib: a MoE pack sizes its expert cache to the free VRAM, a dense one needs all its weights."""
    if inspect_basalt(llm.basalt_model_path).moe:
        return NINFER_HOST_EXPERTS_LEASE_MIB
    return int(Path(llm.basalt_model_path).stat().st_size / (1024 ** 2)) + NINFER_RUNTIME_OVERHEAD_MIB


# One-click LLM presets (apply-body fields, POST /api/llm/preset). Paths are this machine's
# model store layout; a preset whose files are missing fails the same validation as Apply.
_GGUF_9B_DIR = "/mnt/DATA/llm_gguf/ninfer-build/gguf-source"
_GGUF_GLIMMER_DIR = "/mnt/DATA/llm_gguf/Glimmer Abliterix"
_NINFER_35B_DIR = "/mnt/DATA/llm_gguf/ninfer/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-NInfer-v3"
LLM_PRESETS: dict[str, dict[str, Any]] = {
    "ninfer_qwen4_minimax": {
        "backend": "ninfer",
        "ninfer_model_path": f"{_NINFER_35B_DIR}/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-ninfer-v3.ninfer",
        "ninfer_ngram_table": f"{_NINFER_35B_DIR}/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer",
        "ninfer_model_id": "",
        "ninfer_context_length": 32768,
        "ninfer_kv_dtype": "int8",
        "ninfer_spec": "auto",
        "ninfer_vision": True,
        "ninfer_native_video": True,
        "ninfer_vision_residency": "auto",
        "ninfer_fast_prefill": True,
        "ninfer_no_prefill_a8": False,
        "ninfer_prefill_cublas": True,
        "ninfer_suspend": True,
    },
    "basalt_minimax": {
        "backend": "basalt",
        "basalt_model_path": "/mnt/COMFYUI/ninfer/basalt/Muse-Glimmer-1.5-30B-Uncensored-max-NVFP4.basalt",
        "basalt_context_length": 32768,
        "basalt_kv": "int8",
        "basalt_vision": True,
    },
    "llamacpp_minimax": {
        "backend": "llamacpp",
        "model_path": f"{_GGUF_GLIMMER_DIR}/Muse-Glimmer-30B-abliterix.i1-IQ4_XS.gguf",
        "mmproj_path": f"{_GGUF_GLIMMER_DIR}/Muse-Glimmer-30B-abliterix.mmproj-Q8_0.gguf",
        "draft_model_path": f"{_GGUF_GLIMMER_DIR}/Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf",
        "model_alias": "",
        "speculation": "auto",
        "spec_draft_n_max": 0,
        "context_length": 65536,
        "kv_cache_type": "q8_0",
    },
    "llamacpp_krea2": {
        "backend": "llamacpp",
        "model_path": f"{_GGUF_9B_DIR}/Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf",
        "mmproj_path": f"{_GGUF_9B_DIR}/Huihui-Qwen3.5-9B-abliterated.mmproj-f16.gguf",
        # Stock-Qwen MTP head sidecar (ttindall/Qwen3.5-9B-MTP-Sidecar-GGUF): drafts via
        # --spec-type draft-mtp -md <sidecar>; verified against this abliterated GGUF.
        "draft_model_path": f"{_GGUF_9B_DIR}/Qwen3.5-9B-MTP-sidecar-Q8_0.gguf",
        "model_alias": "",
        "speculation": "auto",
        "spec_draft_n_max": 3,
        "context_length": 32768,
        "kv_cache_type": "q8_0",
    },
}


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
        llm.ninfer_vision_residency = r if r in ("auto", "resident", "overlay", "cpu") else "auto"
    for key in (
        "ninfer_vision", "ninfer_suspend", "ninfer_native_video",
        "ninfer_fast_prefill", "ninfer_prefill_cublas", "ninfer_mlp_a8_decode", "ninfer_no_prefill_a8",
    ):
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


def ninfer_speculation_report(llm: LLMConfig, vram_gib: float = 24.0) -> dict[str, Any]:
    art = inspect_ninfer(llm.ninfer_model_path)
    level = current_fit_level("ninfer")
    residency = ninfer_expert_residency(llm, vram_gib, level=level)
    nbin = resolve_ninfer_bin(llm)
    caps = probe_ninfer_capabilities(nbin) if nbin else {}
    ni_specs = set(caps["supported_spec_types"]) if caps.get("supported_spec_types") else None
    _, report = ninfer_speculation_args(
        art,
        _ninfer_spec_mode(llm, level),
        int(llm.ninfer_draft_tokens or 0),
        int(llm.ninfer_ngram_draft_tokens),
        int(llm.ninfer_lookup_ngram),
        llm.ninfer_draft_model,
        expert_residency=residency,
        binary_spec_types=ni_specs,
    )
    sup = supported_ninfer_spec_modes(
        art,
        expert_residency=residency,
        binary_spec_types=ni_specs,
        draft_model=llm.ninfer_draft_model or "",
    )
    report.update(
        components=list(art.components),
        source=art.source,
        engine="ninfer",
        expert_residency=residency,
        vision_residency=ninfer_effective_vision_residency(llm, vram_gib, expert_residency=residency, level=level),
        fit_level=level,
        fit_fallback=describe_fit_level("ninfer", level) if level else "",
        ngram_table=ninfer_ngram_table(llm),
        suspend=ninfer_can_suspend(llm),
        supported_modes=sup["supported"],
        fast_prefill=bool(getattr(llm, "ninfer_fast_prefill", True)),
        prefill_cublas=bool(getattr(llm, "ninfer_prefill_cublas", True)),
    )
    return report


def llamacpp_speculation_report(
    llm: LLMConfig,
    vram_gib: float = 24.0,
    *,
    candidate_drafts: list[str] | None = None,
    other_apps_mib: int | None = None,
) -> dict[str, Any]:
    llama_bin = _resolve_llama_bin(llm)
    caps = probe_llamacpp_capabilities(llama_bin)
    bin_specs = set(caps["supported_spec_types"]) if caps.get("supported_spec_types") else None
    _, report = llamacpp_speculation(llm, candidate_drafts=candidate_drafts)
    level = current_fit_level("llamacpp")
    if level >= 2 and report.get("draft_model"):
        _, report = llamacpp_speculation(dataclasses.replace(llm, speculation="ngram-mod"), candidate_drafts=[])
        report = {**report, "draft_model": "", "detail": "draft model off (GPU memory fallback)"}
    sup = supported_llamacpp_spec_modes(
        llm.model_path,
        draft_model_path=getattr(llm, "draft_model_path", ""),
        candidate_drafts=candidate_drafts,
        binary_spec_types=bin_specs,
    )
    report.update(
        engine="llamacpp",
        supported_modes=sup["supported"],
        cpu_mmproj=level >= 1 or llamacpp_effective_cpu_mmproj(
            llm, vram_gib, other_apps_mib, candidate_drafts=candidate_drafts
        ),
        cache_reuse=int(getattr(llm, "cache_reuse", 256) or 0),
        fit_level=level,
        fit_fallback=describe_fit_level("llamacpp", level) if level else "",
    )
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
    """VRAM ninfer can really have: the card less what other apps hold (measured now, or
    their recent peak if higher)."""
    if other_apps_mib is None:
        other_apps_mib = planning_other_apps_mib()
    return int(vram_gib * 1024 - max(0, other_apps_mib) - NINFER_FIT_MARGIN_MIB)


def ninfer_expert_residency(llm: LLMConfig, vram_gib: float = 24.0, *, level: int | None = None) -> str:
    """'device' or 'host' for MoE artifacts, '' for dense ones (flag not passed).
    A GPU-memory fallback rung moves device experts to host memory, where ninfer sizes its
    GPU expert cache to the VRAM that is free when it starts."""
    art = inspect_ninfer(llm.ninfer_model_path)
    if not art.moe:
        return ""
    mode = (llm.ninfer_expert_residency or "auto").strip().lower()
    if mode == "disk":
        return mode
    if _resolve_fit_level("ninfer", level) >= 1:
        return "host"
    if mode in ("device", "host"):
        return mode
    fits = _ninfer_weights_mib(llm) + NINFER_RUNTIME_OVERHEAD_MIB <= ninfer_usable_mib(vram_gib)
    return "device" if fits else "host"


def fit_lease_mib(want_mib: int, vram_gib: float = 24.0, other_apps_mib: int | None = None) -> int:
    """Clamp an LLM lease to what Berth can actually free: the card less the VRAM other apps
    (browser, chat apps, compositor) hold right now, measured with NVML, less a small margin.
    Berth never grants a lease larger than that; it waits forever and the turn never starts."""
    return int(max(2048, min(int(want_mib), ninfer_usable_mib(vram_gib, other_apps_mib))))


def ninfer_needs_mib(llm: LLMConfig, vram_gib: float = 24.0, *, level: int | None = None) -> int:
    """Berth's needs_mib for ninfer: what the engine really needs, no arbitrary cap.
    Device experts: weights + KV/workspace (auto only picks device when that fits beside the
    apps measured on the card). Host/disk experts: a floor; ninfer sizes its GPU expert
    cache to the VRAM that is actually free."""
    if ninfer_expert_residency(llm, vram_gib, level=level) in ("host", "disk"):
        return NINFER_HOST_EXPERTS_LEASE_MIB
    return int(max(2048, _ninfer_weights_mib(llm) + NINFER_RUNTIME_OVERHEAD_MIB))


def _llamacpp_shard_paths(model_path: str) -> list[Path]:
    if not model_path:
        return []
    p = Path(model_path)
    if not p.is_file():
        return []
    minfo = inspect_gguf_model(p)
    if minfo.split_count <= 1 or not _SPLIT_SHARD_RE.search(p.name):
        return [p]
    base_stem = _SPLIT_SHARD_RE.sub("", p.name)
    shards = [
        cand for cand in sorted(p.parent.iterdir())
        if cand.is_file() and cand.suffix.lower() == ".gguf" and _SPLIT_SHARD_RE.sub("", cand.name) == base_stem
    ]
    return shards or [p]


def _llamacpp_weights_gib(model_path: str) -> float:
    shards = _llamacpp_shard_paths(model_path)
    if not shards:
        return 12.0
    try:
        return sum(s.stat().st_size for s in shards) / GIB
    except OSError:
        return 12.0


def _active_llamacpp_draft_path(llm: LLMConfig, candidate_drafts: list[str] | None = None) -> str:
    if not llm.is_llamacpp() or current_fit_level("llamacpp") >= 2:  # rung 2 launches without a drafter
        return ""
    _, spec_report = llamacpp_speculation(llm, candidate_drafts=candidate_drafts)
    d_path = str(spec_report.get("draft_model") or "")
    return d_path if d_path and Path(d_path).is_file() else ""


LLAMACPP_FIT_MARGIN_MIB = 1024


def llamacpp_usable_mib(vram_gib: float = 24.0, other_apps_mib: int | None = None) -> int:
    """VRAM llama.cpp can safely allocate: card minus other apps (now, or their recent peak)
    and driver/CUDA margin."""
    if other_apps_mib is None:
        other_apps_mib = planning_other_apps_mib()
    return int(vram_gib * 1024 - max(0, other_apps_mib) - LLAMACPP_FIT_MARGIN_MIB)


def llamacpp_effective_cpu_mmproj(
    llm: LLMConfig,
    vram_gib: float = 24.0,
    other_apps_mib: int | None = None,
    *,
    candidate_drafts: list[str] | None = None,
) -> bool:
    """True when mmproj should stay on CPU (explicitly requested, or GPU mmproj exceeds usable VRAM)."""
    if llm.cpu_mmproj:
        return True
    if not (llm.mmproj_path and Path(llm.mmproj_path).is_file()):
        return False
    need_gpu = llamacpp_needs_mib(llm, vram_gib, cpu_mmproj_override=False, candidate_drafts=candidate_drafts)
    return need_gpu > llamacpp_usable_mib(vram_gib, other_apps_mib)


def llamacpp_needs_mib(
    llm: LLMConfig,
    vram_gib: float = 24.0,
    *,
    cpu_mmproj_override: bool | None = None,
    candidate_drafts: list[str] | None = None,
) -> int:
    """Estimate llama.cpp VRAM lease in MiB using GGUF header geometry + glimmer budget."""
    w_gib = _llamacpp_weights_gib(llm.model_path)
    try:
        m_gib = (Path(llm.mmproj_path).stat().st_size / GIB) if (llm.mmproj_path and Path(llm.mmproj_path).is_file()) else 0.0
    except OSError:
        m_gib = 0.0
    try:
        draft_p = _active_llamacpp_draft_path(llm, candidate_drafts=candidate_drafts)
        d_gib = (Path(draft_p).stat().st_size / GIB) if draft_p else 0.0
    except OSError:
        d_gib = 0.0
    eff_cpu_mmproj = (
        llamacpp_effective_cpu_mmproj(llm, vram_gib, candidate_drafts=candidate_drafts)
        if cpu_mmproj_override is None else bool(cpu_mmproj_override)
    )
    minfo = inspect_gguf_model(llm.model_path) if (llm.model_path and Path(llm.model_path).is_file()) else None
    extra_kw: dict[str, Any] = {}
    if minfo and minfo.readable and minfo.block_count > 0:
        extra_kw = {
            "global_layers": minfo.global_layer_count,
            "swa_layers": minfo.swa_layer_count,
            "head_count_kv": minfo.head_count_kv or 2,
            "head_dim": minfo.key_length or 128,
            "swa_window": minfo.sliding_window,
            "token_embd_gib": minfo.token_embd_gib if minfo.token_embd_gib > 0 else None,
        }
    budget = estimate_glimmer_vram_gib(
        weights_gib=w_gib,
        mmproj_gib=m_gib,
        context_len=int(llm.context_length or 32768),
        kv_type=str(llm.kv_cache_type or "q8_0"),
        cpu_embed=bool(llm.cpu_embed),
        cpu_mmproj=eff_cpu_mmproj,
        card_gib=float(vram_gib or 24.0),
        ubatch=int(getattr(llm, "ubatch_size", 512) or 512),
        draft_gib=d_gib,
        **extra_kw,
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
    candidate_drafts = [d["path"] for d in (config.discovered_models.get("draft_gguf_items") or []) if d.get("path")]
    if llama_bin and llm.model_path and Path(llm.model_path).is_file():
        card_gib = float(config.hardware.vram_gib or 24.0)
        cmd = build_llama_server_command(llm, card_gib, candidate_drafts=candidate_drafts)
        alias = llm.effective_llamacpp_alias()
        w_mib = llamacpp_needs_mib(
            llm, card_gib, candidate_drafts=candidate_drafts,
            cpu_mmproj_override=True if current_fit_level("llamacpp") >= 1 else None,
        )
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
        # Prefetch exactly this model (+ shards + projector + drafter), not its whole folder:
        # a shared llm/ directory full of GGUFs would otherwise evict ComfyUI from page cache.
        prefetch = [str(sp) for sp in _llamacpp_shard_paths(llm.model_path)] or [str(Path(llm.model_path))]
        if llm.mmproj_path and Path(llm.mmproj_path).is_file():
            prefetch.append(str(Path(llm.mmproj_path)))
        if draft_path := _active_llamacpp_draft_path(llm, candidate_drafts=candidate_drafts):
            prefetch.append(str(Path(draft_path)))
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

    # 3. Basalt engine (when basalt and a .basalt pack are configured). Berth has no basalt
    # type; it is a plain OpenAI server to it.
    if resolve_basalt_bin(llm) and llm.basalt_model_path and Path(llm.basalt_model_path).is_file():
        lines += [
            "[[engine]]",
            f"name = {_toml_str(berth.basalt_engine_name)}",
            'type = "openai"',
            f"url = {_toml_str(llm.basalt_direct_url)}",
            f"start = {_toml_str_list(build_basalt_serve_command(llm))}",
            f"serves = [{_toml_str(llm.effective_basalt_model_id())}]",
            'priority = "foreground"',
            f"needs_mib = {fit_lease_mib(basalt_needs_mib(llm), float(config.hardware.vram_gib or 24.0))}",
        ]
        if not inspect_basalt(llm.basalt_model_path).moe:
            # A MoE pack can hold a 20 GiB n-gram table: prefetching that would evict ComfyUI.
            lines.append(f"prefetch = [{_toml_str(llm.basalt_model_path)}]")
        lines.append("")

    # 4. Bundled keystone ComfyUI engine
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
        refmods_root=refmods_dir(config.state_dir),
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
        return getattr(self.config, f"{self.llm_config.active_backend()}_engine_name")

    def llm_engine_names(self) -> list[str]:
        return [self.config.llamacpp_engine_name, self.config.ninfer_engine_name, self.config.basalt_engine_name]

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

    # The speculation report probes the engine binary and scans model folders for drafters;
    # the 1.5 s telemetry tick reuses it until the LLM settings or drafter list change.
    SPEC_REPORT_TTL_S = 10.0

    def _speculation_report(self, card_gib: float, candidate_drafts: list[str], other_apps_mib: int) -> dict[str, Any]:
        llm = self.llm_config
        key = (repr(sorted(vars(llm).items())), round(float(card_gib), 2), tuple(candidate_drafts),
               current_fit_level(llm.active_backend()))
        now = time.monotonic()
        hit = getattr(self, "_spec_report_cache", None)
        if hit is not None and hit[0] == key and now - hit[1] < self.SPEC_REPORT_TTL_S:
            return hit[2]
        report = (
            basalt_speculation_report(llm)
            if llm.is_basalt()
            else ninfer_speculation_report(llm, card_gib)
            if llm.is_ninfer()
            else llamacpp_speculation_report(llm, card_gib, candidate_drafts=candidate_drafts,
                                             other_apps_mib=other_apps_mib)
        )
        self._spec_report_cache = (key, now, report)
        return report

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
                       if self.llm_config.mmproj_path and self.llm_config.is_llamacpp() else Path(""))
        w_gib = (
            _llamacpp_weights_gib(str(active_path))
            if (str(active_path) and active_path.is_file() and self.llm_config.is_llamacpp())
            else ((active_path.stat().st_size / GIB) if (str(active_path) and active_path.is_file()) else 11.94)
        )
        m_gib = (mmproj_path.stat().st_size / GIB) if (str(mmproj_path) and mmproj_path.is_file()) else 0.0
        eff_card_gib = (
            float(gpu["total_gb"])
            if hw.profile == "auto" and gpu.get("available") and float(gpu.get("total_gb") or 0) > 0
            else float(hw.vram_gib)
        )
        other_apps_mib, other_apps = gpu_other_apps_mib(gpu=gpu)
        usable_lease_mib = (
            ninfer_usable_mib(eff_card_gib, other_apps_mib)
            if not self.llm_config.is_llamacpp()
            else llamacpp_usable_mib(eff_card_gib, other_apps_mib)
        )
        candidate_drafts = [
            d["path"] for d in (self.pipeline_config.discovered_models.get("draft_gguf_items") or []) if d.get("path")
        ]
        spec_report = self._speculation_report(eff_card_gib, candidate_drafts, other_apps_mib)
        draft_path = "" if not self.llm_config.is_llamacpp() else str(spec_report.get("draft_model") or "")
        try:
            d_gib = (Path(draft_path).stat().st_size / GIB) if draft_path else 0.0
        except OSError:
            d_gib = 0.0
        eff_cpu_mmproj = (
            bool(spec_report.get("cpu_mmproj", self.llm_config.cpu_mmproj))
            if self.llm_config.is_llamacpp()
            else self.llm_config.cpu_mmproj
        )
        minfo = (
            inspect_gguf_model(active_path)
            if (str(active_path) and active_path.is_file() and self.llm_config.is_llamacpp())
            else None
        )
        extra_kw: dict[str, Any] = {}
        if minfo and minfo.readable and minfo.block_count > 0:
            extra_kw = {
                "global_layers": minfo.global_layer_count,
                "swa_layers": minfo.swa_layer_count,
                "head_count_kv": minfo.head_count_kv or 2,
                "head_dim": minfo.key_length or 128,
                "swa_window": minfo.sliding_window,
                "token_embd_gib": minfo.token_embd_gib if minfo.token_embd_gib > 0 else None,
            }
        budget = estimate_glimmer_vram_gib(
            weights_gib=w_gib,
            mmproj_gib=m_gib,
            context_len=self.llm_config.active_context_length(),
            kv_type=self.llm_config.kv_cache_type,
            cpu_embed=self.llm_config.cpu_embed,
            cpu_mmproj=eff_cpu_mmproj,
            card_gib=eff_card_gib,
            ubatch=int(getattr(self.llm_config, "ubatch_size", 512) or 512),
            draft_gib=d_gib,
            **extra_kw,
        )

        return {
            "berth_daemon_up": cli_status is not None,
            "gateway_up": gw_up,
            "mode": "berth_gateway" if gw_up else "local_arbiter_fallback",
            "active_backend": self.llm_config.backend,
            "active_llm_engine": self.active_llm_engine_name(),
            "active_model": self.llm_config.active_model_id(),
            "speculation": spec_report,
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
        candidate_drafts = [
            d["path"] for d in (self.pipeline_config.discovered_models.get("draft_gguf_items") or []) if d.get("path")
        ]
        return build_llama_server_command(
            self.llm_config,
            float(self.pipeline_config.hardware.vram_gib or 24.0),
            candidate_drafts=candidate_drafts,
        )

    def build_active_llm_command(self) -> list[str]:
        vram = float(self.pipeline_config.hardware.vram_gib or 24.0)
        if self.llm_config.is_basalt():
            return build_basalt_serve_command(self.llm_config)
        if self.llm_config.is_ninfer():
            return build_ninfer_serve_command(self.llm_config, vram)
        candidate_drafts = [
            d["path"] for d in (self.pipeline_config.discovered_models.get("draft_gguf_items") or []) if d.get("path")
        ]
        return build_llama_server_command(self.llm_config, vram, candidate_drafts=candidate_drafts)

    async def _is_direct_llm_healthy(self, url: str | None = None) -> bool:
        base = (url or self.llm_config.active_direct_url()).rstrip("/")
        try:
            sess = await self._get_session()
            async with sess.get(f"{base}/health", timeout=aiohttp.ClientTimeout(total=2)) as resp:
                if resp.status == 200 and self.llm_config.is_basalt():
                    # Basalt answers 200 while it still loads the weights.
                    return bool((await resp.json()).get("loaded"))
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

    async def reload_llm_engine(self, *, reset_fit: bool = True) -> dict[str, Any]:
        """Stop existing LLM engines, write updated berth.toml, and recycle daemon + gateway.

        The daemon caches engine definitions at boot, so a gateway-only restart leaves the
        old model wired up and the new one can never serve (chat spins forever). Restarting
        the daemon too makes the switch take effect live; `berth run` engines re-attach.
        New settings start from the full GPU plan (``reset_fit``); a GPU-memory fallback
        reloads with its rung kept.
        """
        if reset_fit:
            reset_fit_levels()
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
                # ninfer saves its prefix-cache file on SIGTERM, and basalt stops its engine
                # process: give them time to finish.
                await asyncio.wait_for(proc.wait(), timeout=2.0 if backend == "llamacpp" else 15.0)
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

    async def degrade_llm_fit(self, reason: str) -> dict[str, Any] | None:
        """The active LLM engine ran out of GPU memory: move its next launch one fallback
        rung down and reload berth on that plan. None when already on the last rung."""
        backend = self.llm_config.active_backend()
        level = current_fit_level(backend)
        if level >= MAX_FIT_LEVEL:
            return None
        new_level = level + 1
        set_fit_level(backend, new_level)
        summary = describe_fit_level(backend, new_level)
        LOGGER.warning(
            "%s ran out of GPU memory (%s); relaunching on fallback level %d: %s",
            backend, " ".join(str(reason).split())[:300], new_level, summary,
        )
        reload_res = await self.reload_llm_engine(reset_fit=False)
        return {"backend": backend, "level": new_level, "summary": summary, "reload": reload_res}

    async def _engine_lease_state(self, engine_name: str) -> str:
        """The engine's Berth lease state ('active', 'parked', ...), '' when it has none (cold)."""
        cli_status = await self.query_berth_cli_status(max_age_s=0.5)
        if not isinstance(cli_status, dict):
            return ""
        for lease in cli_status.get("leases") or []:
            eng = lease.get("engine") or lease.get("as") or lease.get("name") or ""
            if eng == engine_name:
                return str(lease.get("state") or "unknown")
        return ""

    async def _maybe_restore_full_fit(self, backend: str, engine_name: str, *, gateway: bool) -> None:
        """After FIT_LEVEL_TTL_S on a fallback rung, a cold start tries the full plan again
        (a warm or parked engine keeps the plan it is running with)."""
        if not current_fit_level(backend) or fit_level_age_s(backend) < FIT_LEVEL_TTL_S:
            return
        if gateway:
            if await self._engine_lease_state(engine_name):
                return
            set_fit_level(backend, 0)
            LOGGER.info("%s: retrying the full GPU plan on this cold start", backend)
            await self.reload_llm_engine(reset_fit=False)
        else:
            set_fit_level(backend, 0)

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
            backend = self.llm_config.active_backend()

            if await self.is_gateway_reachable():
                await self._maybe_restore_full_fit(backend, engine_name, gateway=True)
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
                await self._maybe_restore_full_fit(backend, engine_name, gateway=False)
                model_path = self.llm_config.active_model_path()
                if not model_path or not Path(model_path).is_file():
                    raise RuntimeError(
                        f"Selected {backend} model file does not exist: {model_path!r}. "
                        "Open Folders / Model Stores to pick a valid model."
                    )
                card_gib = float(self.pipeline_config.hardware.vram_gib or 24.0)
                if backend == "ninfer":
                    want_mib = ninfer_needs_mib(self.llm_config, card_gib)
                elif backend == "basalt":
                    want_mib = basalt_needs_mib(self.llm_config)
                else:
                    want_mib = llamacpp_needs_mib(
                        self.llm_config, card_gib,
                        candidate_drafts=[
                            d["path"] for d in (self.pipeline_config.discovered_models.get("draft_gguf_items") or [])
                            if d.get("path")
                        ],
                        cpu_mmproj_override=True if current_fit_level(backend) >= 1 else None,
                    )
                min_free = min(self.config.min_free_gib_for_llm, want_mib / 1024.0)
                vram_check = await self.wait_vram_free(min_free)
                if not vram_check["ok"]:
                    # Keystone's turn takes priority over apps that grew meanwhile: start on
                    # what is free (llama.cpp --fit and ninfer's host experts / KV pool fit
                    # themselves; a launch that still runs short retries one rung lower).
                    if vram_check["free_gb"] < LLM_START_FLOOR_GIB:
                        raise GpuMemoryShortError(
                            f"Only {vram_check['free_gb']:.2f} GiB of VRAM is free for {backend} "
                            f"(other apps hold the rest; it needs at least {LLM_START_FLOOR_GIB:.0f} GiB)."
                        )
                    LOGGER.warning(
                        "Starting %s with %.2f GiB free (planned %.2f GiB); it fits itself to what is free",
                        backend, vram_check["free_gb"], min_free,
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
                deadline = time.monotonic() + (90.0 if backend == "llamacpp" else 240.0)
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
