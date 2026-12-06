"""Minimal GGUF header reader + speculative-decoding detection for llama-server.

Reads only the metadata KV block and the tensor-info table (names), never tensor
data, so probing a 16 GiB model costs a few MB of reads. No dependency on the
``gguf`` package.
"""
from __future__ import annotations

import logging
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

LOGGER = logging.getLogger("keystone.gguf")

GGUF_MAGIC = b"GGUF"

# GGUF value types
_U8, _I8, _U16, _I16, _U32, _I32, _F32, _BOOL, _STR, _ARR, _U64, _I64, _F64 = range(13)
_SCALAR = {
    _U8: "<B", _I8: "<b", _U16: "<H", _I16: "<h", _U32: "<I", _I32: "<i",
    _F32: "<f", _BOOL: "<?", _U64: "<Q", _I64: "<q", _F64: "<d",
}

# Large arrays (tokenizer vocab/merges) are skipped, not materialised.
_KEEP_ARRAY_MAX = 64


@dataclass
class GGUFHeader:
    version: int
    metadata: dict[str, Any] = field(default_factory=dict)
    tensor_names: list[str] = field(default_factory=list)

    @property
    def arch(self) -> str:
        return str(self.metadata.get("general.architecture") or "")

    def arch_value(self, key: str, default: Any = None) -> Any:
        return self.metadata.get(f"{self.arch}.{key}", default)


def _read(f: BinaryIO, fmt: str) -> Any:
    size = struct.calcsize(fmt)
    buf = f.read(size)
    if len(buf) != size:
        raise ValueError("truncated GGUF header")
    return struct.unpack(fmt, buf)[0]


def _read_str(f: BinaryIO) -> str:
    n = _read(f, "<Q")
    if n > 1 << 26:
        raise ValueError("implausible GGUF string length")
    return f.read(n).decode("utf-8", errors="replace")


def _skip_str(f: BinaryIO) -> None:
    n = _read(f, "<Q")
    f.seek(n, 1)


def _read_value(f: BinaryIO, vtype: int) -> Any:
    if vtype in _SCALAR:
        return _read(f, _SCALAR[vtype])
    if vtype == _STR:
        return _read_str(f)
    if vtype == _ARR:
        itype = _read(f, "<I")
        count = _read(f, "<Q")
        if count <= _KEEP_ARRAY_MAX:
            return [_read_value(f, itype) for _ in range(count)]
        if itype in _SCALAR:
            f.seek(struct.calcsize(_SCALAR[itype]) * count, 1)
        elif itype == _STR:
            for _ in range(count):
                _skip_str(f)
        else:
            for _ in range(count):
                _read_value(f, itype)
        return f"<array[{count}]>"
    raise ValueError(f"unknown GGUF value type {vtype}")


def read_gguf_header(path: str | Path, *, tensor_names: bool = True) -> GGUFHeader:
    with open(path, "rb", buffering=1 << 20) as f:
        if f.read(4) != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file")
        version = _read(f, "<I")
        if version < 2:
            raise ValueError(f"{path}: GGUF v{version} is not supported")
        n_tensors = _read(f, "<Q")
        n_kv = _read(f, "<Q")
        header = GGUFHeader(version=version)
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read(f, "<I")
            header.metadata[key] = _read_value(f, vtype)
        if tensor_names:
            for _ in range(n_tensors):
                name = _read_str(f)
                n_dims = _read(f, "<I")
                f.seek(8 * n_dims + 4 + 8, 1)  # dims, ggml type, data offset
                header.tensor_names.append(name)
        return header


# --------------------------------------------------------------------------- speculation

# Draft tokens per step for a model's own MTP head(s). llama.cpp's reference setting
# for 27B-class single-head MTP (Qwen3.5/3.6/RVN) is 3; acceptance falls off quickly
# past the number of trained heads + 2, so cap at 4.
MTP_DRAFT_N_MAX_DEFAULT = 3
MTP_DRAFT_N_MAX_CAP = 4

_MTP_NAME_RE = re.compile(r"(?:^|[^a-z0-9])(mtp|nextn)(?:[^a-z0-9]|$)", re.IGNORECASE)

_SPEC_CACHE: dict[tuple[str, float, int], "SpeculationInfo"] = {}


@dataclass(frozen=True)
class SpeculationInfo:
    kind: str  # "mtp" | "none"
    source: str  # "gguf" | "filename" | "none"
    arch: str = ""
    mtp_layers: int = 0
    detail: str = ""

    @property
    def has_mtp(self) -> bool:
        return self.kind == "mtp"


def _mtp_from_header(header: GGUFHeader) -> int:
    layers = header.arch_value("nextn_predict_layers")
    try:
        n = int(layers or 0)
    except (TypeError, ValueError):
        n = 0
    if n > 0:
        return n
    # Converters that only ship the tensors: count distinct blocks holding nextn/mtp heads.
    blocks = {
        m.group(1)
        for name in header.tensor_names
        if (".nextn." in name or ".mtp." in name or name.startswith("mtp."))
        for m in [re.match(r"blk\.(\d+)\.", name)]
        if m
    }
    if blocks:
        return len(blocks)
    if any(name.startswith("mtp.") or ".nextn." in name for name in header.tensor_names):
        return 1
    return 0


def detect_speculation(model_path: str | Path) -> SpeculationInfo:
    """Detect built-in speculative heads (MTP / NextN) for a GGUF model.

    GGUF metadata (``<arch>.nextn_predict_layers`` or nextn/mtp tensors) is
    authoritative; the filename (``...-mtp.gguf`` / ``nextn``) is the fallback when
    the header cannot be read (e.g. split GGUF shard 2+, permission, truncated file).
    """
    p = Path(model_path) if model_path else None
    if not p or not p.is_file():
        return SpeculationInfo("none", "none", detail="model file not found")
    st = p.stat()
    key = (str(p), st.st_mtime, st.st_size)
    cached = _SPEC_CACHE.get(key)
    if cached is not None:
        return cached
    info: SpeculationInfo
    try:
        header = read_gguf_header(p)
        n = _mtp_from_header(header)
        if n > 0:
            info = SpeculationInfo("mtp", "gguf", header.arch, n,
                                   f"{header.arch}.nextn_predict_layers={n}")
        else:
            info = SpeculationInfo("none", "gguf", header.arch, 0, "no MTP/NextN heads in GGUF")
    except (OSError, ValueError, struct.error) as exc:
        LOGGER.info("GGUF header unreadable for %s (%s); using filename for speculation", p.name, exc)
        if _MTP_NAME_RE.search(p.stem):
            info = SpeculationInfo("mtp", "filename", "", 1, f"filename '{p.name}' marks MTP")
        else:
            info = SpeculationInfo("none", "filename", "", 0, "header unreadable; filename has no MTP marker")
    _SPEC_CACHE[key] = info
    return info


def speculation_args(model_path: str | Path, mode: str = "auto", draft_n_max: int = 0) -> tuple[list[str], dict[str, Any]]:
    """llama-server args for the best speculative decoding this model supports.

    mode: ``auto`` (MTP when detected, otherwise off), ``mtp`` (force MTP: also trusts
    the filename), ``ngram`` (prompt-lookup ngram-mod; good for prompt rewrites),
    ``off``.
    """
    mode = str(mode or "auto").strip().lower()
    report: dict[str, Any] = {"mode": mode, "type": "none"}
    if mode in ("off", "none", "false", "0"):
        return [], report
    if mode == "ngram":
        report.update(type="ngram-mod")
        return ["--spec-type", "ngram-mod"], report
    info = detect_speculation(model_path)
    report.update(source=info.source, detail=info.detail, mtp_layers=info.mtp_layers)
    use_mtp = info.has_mtp or (mode == "mtp" and bool(_MTP_NAME_RE.search(Path(str(model_path)).stem)))
    if mode == "mtp" and not use_mtp:
        report["detail"] = f"MTP forced but not found ({info.detail}); speculation off"
    if not use_mtp:
        return [], report
    n_max = int(draft_n_max or 0)
    if n_max <= 0:
        n_max = min(MTP_DRAFT_N_MAX_CAP, MTP_DRAFT_N_MAX_DEFAULT + max(0, info.mtp_layers - 1))
    n_max = max(1, min(8, n_max))
    report.update(type="draft-mtp", draft_n_max=n_max)
    return ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n_max)], report
