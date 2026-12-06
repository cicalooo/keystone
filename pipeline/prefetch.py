"""RAM-guarded page-cache prefetch for the next engine's weights.

Berth hands the GPU between llama.cpp and ComfyUI. Each switch reloads tens of GiB
of weights; when those files are still (or already) in the kernel page cache the
load runs at memory speed instead of disk speed. ``posix_fadvise(WILLNEED)`` asks
the kernel to read a file in the background: it commits no process memory, the
kernel drops the pages under pressure, and the call returns at once.

Two guards keep this from crowding a 64 GiB host:

* Budget: only prefetch while ``MemAvailable`` stays above ``floor_gib`` after the
  read, so the active engine's own pages are never pushed out to make room.
* Dedupe: a file is advised at most once per ``cooldown_s``.
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterable

LOGGER = logging.getLogger("keystone.prefetch")
GIB = 1024 ** 3

# ComfyUI model folder aliases each stack component may live in.
_COMPONENT_SUBDIRS: dict[str, tuple[str, ...]] = {
    "unet": ("diffusion_models", "unet", "checkpoints"),
    "clip": ("text_encoders", "clip"),
    "vae": ("vae",),
    "video_vae": ("vae",),
    "audio_vae": ("vae", "audio_encoders"),
    "tae_decoder": ("vae_approx",),
}

_recent: dict[str, float] = {}
_lock = threading.Lock()


def mem_available_bytes() -> int | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def resolve_component_paths(components: dict[str, Any], comfy_roots: Iterable[str | Path]) -> list[Path]:
    """Absolute paths for a stack's weight files (unet first: it is the largest and loads last)."""
    roots = [Path(r) for r in comfy_roots if r]
    out: list[Path] = []
    for slot in ("unet", "clip", "video_vae", "vae", "audio_vae", "tae_decoder"):
        name = str((components or {}).get(slot) or "").strip()
        if not name or name in ("auto", "None"):
            continue
        cand = Path(name)
        if cand.is_absolute():
            if cand.is_file() and cand not in out:
                out.append(cand)
            continue
        for root in roots:
            hit = next(
                (root / sub / name for sub in _COMPONENT_SUBDIRS.get(slot, ()) if (root / sub / name).is_file()),
                None,
            )
            if hit is not None:
                if hit not in out:
                    out.append(hit)
                break
    return out


def plan_prefetch(
    paths: Iterable[str | Path],
    *,
    floor_gib: float,
    mem_available: int | None = None,
    cooldown_s: float = 120.0,
    now: float | None = None,
    max_gib: float | None = None,
) -> tuple[list[Path], str]:
    """Pick the files that fit above the RAM floor (and under ``max_gib``), in priority order."""
    avail = mem_available_bytes() if mem_available is None else mem_available
    if avail is None:
        return [], "MemAvailable unreadable"
    budget = avail - int(float(floor_gib) * GIB)
    capped = max_gib is not None and max_gib >= 0 and int(float(max_gib) * GIB) < budget
    if capped:
        budget = int(float(max_gib) * GIB)
    t = time.monotonic() if now is None else now
    picked: list[Path] = []
    skipped: list[str] = []
    for raw in paths:
        p = Path(raw)
        try:
            size = p.stat().st_size
        except OSError:
            continue
        with _lock:
            last = _recent.get(str(p))
        if last is not None and t - last < cooldown_s:
            continue
        if size > budget:
            skipped.append(p.name)
            continue
        picked.append(p)
        budget -= size
    limit = f"cap {max_gib:g} GiB" if capped else f"RAM floor {floor_gib:g} GiB"
    reason = f"skipped ({limit}): {', '.join(skipped)}" if skipped else ""
    return picked, reason


def _advise(paths: list[Path]) -> int:
    advised = 0
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY)
        except OSError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
            advised += 1
            with _lock:
                _recent[str(p)] = time.monotonic()
        except (OSError, AttributeError):
            pass
        finally:
            os.close(fd)
    return advised


def prefetch_files(paths: Iterable[str | Path], *, floor_gib: float = 12.0, label: str = "",
                   max_gib: float | None = None) -> dict[str, Any]:
    """Synchronously plan and issue WILLNEED for ``paths`` (returns immediately on Linux)."""
    if not hasattr(os, "posix_fadvise"):
        return {"ok": False, "advised": 0, "reason": "posix_fadvise unavailable"}
    picked, reason = plan_prefetch(paths, floor_gib=floor_gib, max_gib=max_gib)
    advised = _advise(picked)
    gib = sum(p.stat().st_size for p in picked if p.exists()) / GIB
    if advised:
        LOGGER.info("Prefetch %s: %d file(s), %.1f GiB into page cache%s", label or "", advised, gib,
                    f"; {reason}" if reason else "")
    elif reason:
        LOGGER.info("Prefetch %s %s", label or "", reason)
    return {"ok": True, "advised": advised, "gib": round(gib, 2), "reason": reason}


def schedule_prefetch(paths: Iterable[str | Path], *, floor_gib: float = 12.0, label: str = "",
                      max_gib: float | None = None) -> None:
    """Fire-and-forget prefetch from async code (fadvise can block briefly on slow disks)."""
    items = list(paths)
    if not items:
        return
    run = lambda: prefetch_files(items, floor_gib=floor_gib, label=label, max_gib=max_gib)  # noqa: E731
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        run()
        return
    loop.run_in_executor(None, run)
