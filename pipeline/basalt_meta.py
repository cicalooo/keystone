"""Read a ``.basalt`` pack's header: architecture, context length, vision, drafters.

A pack is ``BASALTMF``, u32 version, u32 section count and u64 file size, then 128-byte section
entries from byte 64 (64-byte name, u64 offset, u64 size). The ``meta`` section is JSON. Only
those two are read, never the weights."""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

BASALT_MAGIC = b"BASALTMF"
_MAX_META_BYTES = 256 * 1024 * 1024
# Architectures whose Basalt adapter takes video_url parts; the others get sampled frames.
_VIDEO_ARCHS = ("qwen4exp", "qwen35", "qwen35moe", "museglimmer")


@dataclass(frozen=True)
class BasaltPack:
    path: str
    readable: bool = False
    arch: str = ""
    context_length: int = 0
    moe: bool = False
    has_vision: bool = False
    drafters: tuple[str, ...] = ()

    @property
    def native_video(self) -> bool:
        return self.has_vision and self.arch in _VIDEO_ARCHS

    def badges(self) -> list[str]:
        out = [self.arch] if self.arch else []
        if self.has_vision:
            out.append("vision")
        return out + [{"dflash2": "DFlash2", "mtp": "MTP"}[d] for d in self.drafters]


def _read(path: str) -> BasaltPack:
    with open(path, "rb") as f:
        head = f.read(64)
        if len(head) < 64 or head[:8] != BASALT_MAGIC:
            return BasaltPack(path)
        count = min(struct.unpack_from("<I", head, 12)[0], 1024)
        table = f.read(128 * count)
        sections = {
            table[i:i + 64].split(b"\0", 1)[0].decode("utf-8", "replace"): struct.unpack_from("<QQ", table, i + 64)
            for i in range(0, len(table) - 127, 128)
        }
        offset, size = sections.get("meta", (0, 0))
        if not 0 < size <= _MAX_META_BYTES:
            return BasaltPack(path)
        f.seek(offset)
        meta: dict[str, Any] = json.loads(f.read(size))
    kv = meta.get("gguf_kv") or {}
    arch = str(meta.get("arch") or kv.get("general.architecture") or "")
    # MoE packs keep vision and drafters in their own sections; Muse Glimmer lists them in meta.
    drafters = []
    if "dflash2" in sections or meta.get("drafter"):
        drafters.append("dflash2")
    if "mtp/dense" in sections:
        drafters.append("mtp")
    return BasaltPack(
        path=path,
        readable=bool(arch),
        arch=arch,
        context_length=int(kv.get(f"{arch}.context_length") or 0),
        moe=int(kv.get(f"{arch}.expert_count") or 0) > 0,
        has_vision="vision/mmproj" in sections or bool((meta.get("checkpoint") or {}).get("vision")),
        drafters=tuple(drafters),
    )


@lru_cache(maxsize=64)
def _inspect(path: str, _mtime_ns: int, _size: int) -> BasaltPack:
    try:
        return _read(path)
    except (OSError, ValueError, TypeError, AttributeError, struct.error):
        return BasaltPack(path)


def inspect_basalt(path: str | Path) -> BasaltPack:
    """The pack's header facts (cached by mtime and size); ``readable`` is False when it has none."""
    p = os.path.abspath(str(path)) if path else ""
    try:
        st = os.stat(p)
    except OSError:
        return BasaltPack(p)
    return _inspect(p, st.st_mtime_ns, st.st_size)
