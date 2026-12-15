"""Minimal GGUF header reader + speculative-decoding detection for llama-server.

Reads only the metadata KV block and the tensor-info table (names), never tensor
data, so probing a 16 GiB model costs a few MB of reads. No dependency on the
``gguf`` package.
"""
from __future__ import annotations

import logging
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterable

LOGGER = logging.getLogger("keystone.gguf")

GGUF_MAGIC = b"GGUF"

# GGUF value types
_U8, _I8, _U16, _I16, _U32, _I32, _F32, _BOOL, _STR, _ARR, _U64, _I64, _F64 = range(13)
_SCALAR = {
    _U8: "<B", _I8: "<b", _U16: "<H", _I16: "<h", _U32: "<I", _I32: "<i",
    _F32: "<f", _BOOL: "<?", _U64: "<Q", _I64: "<q", _F64: "<d",
}

# Large arrays (tokenizer vocab/merges) are skipped, not materialised.
_KEEP_ARRAY_MAX = 128

# Common ggml_type -> (block_size, type_size_bytes) for exact embedding size math.
_GGML_TYPE_SIZES: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
}

_GIB = 1024 ** 3


@dataclass
class GGUFHeader:
    version: int
    metadata: dict[str, Any] = field(default_factory=dict)
    tensor_names: list[str] = field(default_factory=list)
    tensor_info: dict[str, tuple[tuple[int, ...], int]] = field(default_factory=dict)

    @property
    def arch(self) -> str:
        return str(self.metadata.get("general.architecture") or "")

    def arch_value(self, key: str, default: Any = None) -> Any:
        return self.metadata.get(f"{self.arch}.{key}", default)

    def tensor_bytes(self, name: str) -> int:
        info = self.tensor_info.get(name)
        if not info:
            return 0
        dims, gtype = info
        spec = _GGML_TYPE_SIZES.get(gtype)
        if not spec or not dims:
            return 0
        bs, ts = spec
        ne = 1
        for d in dims:
            ne *= int(d)
        return (ne // bs) * ts if bs > 0 else 0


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
                if name in ("token_embd.weight", "output.weight"):
                    dims = tuple(_read(f, "<Q") for _ in range(n_dims))
                    gtype = _read(f, "<I")
                    f.seek(8, 1)
                    header.tensor_info[name] = (dims, gtype)
                else:
                    f.seek(8 * n_dims + 4 + 8, 1)  # dims, ggml type, data offset
                header.tensor_names.append(name)
        return header


# --------------------------------------------------------------------------- speculation

LLAMACPP_SPEC_MODES: tuple[str, ...] = (
    "auto",
    "dflash2",
    "dflash",
    "mtp",
    "dspark",
    "lilicorr",
    "eagle3",
    "ngram-mod",
    "ngram-simple",
    "ngram",
    "off",
)

# Draft tokens per step for a model's own MTP head(s). llama.cpp's reference setting
# for 27B-class single-head MTP (Qwen3.5/3.6/RVN) is 3; acceptance falls off quickly
# past the number of trained heads + 2, so cap at 4.
MTP_DRAFT_N_MAX_DEFAULT = 3
MTP_DRAFT_N_MAX_CAP = 4

_MTP_NAME_RE = re.compile(r"(?:^|[^a-z0-9])(mtp|nextn)(?:[^a-z0-9]|$)", re.IGNORECASE)
_DRAFT_NAME_RE = re.compile(r"(?:^|[^a-z0-9])(dflash2|dflash|dspark|lilicorr|eagle3)(?:[^a-z0-9]|$)", re.IGNORECASE)
_DRAFT_VARIANT_ORDER = {
    "draft-dflash2": 0,
    "draft-dflash": 1,
    "draft-dspark": 2,
    "draft-lilicorr": 3,
    "draft-eagle3": 4,
}
_SPLIT_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_QUANT_LABEL_RE = re.compile(
    r"(?:^|[-_.])(i1-(?:IQ|Q)[0-9]+_[A-Za-z0-9_]+|(?:IQ|Q|TQ)[0-9]+_[A-Za-z0-9_]+|NVFP4|MXFP4|FP4|FP8|BF16|F16|F32)(?:$|[-_.])",
    re.IGNORECASE,
)
_FP4_RE = re.compile(r"(?:^|[^a-z0-9])(nvfp4|mxfp4|fp4)(?:[^a-z0-9]|$)", re.IGNORECASE)

_SPEC_CACHE: dict[tuple[str, float, int], "SpeculationInfo"] = {}
_DRAFT_CACHE: dict[tuple[str, float, int], "DraftModelInfo | None"] = {}
_MODEL_CACHE: dict[tuple[str, float, int], "GGUFModelInfo"] = {}


def _stat_key(p: Path) -> tuple[str, float, int]:
    st = p.stat()
    return (os.path.abspath(str(p)), st.st_mtime, st.st_size)


def _normalize_family(text: str) -> str:
    low = (text or "").lower().replace("_", "-")
    if not low:
        return ""
    if "muse-glimmer" in low or "museglimmer" in low or "glimmer" in low:
        return "muse-glimmer"
    if "qwen4" in low or "flash-next" in low or "flashnext" in low:
        return "qwen4"
    if "qwen3.8" in low or "qwen38" in low:
        return "qwen38"
    if "qwen3.5" in low or "qwen35" in low or "qwen3-5" in low or "rvn" in low or "parasyte" in low:
        return "qwen35"
    if "gemma-4" in low or "gemma4" in low:
        return "gemma4"
    if "glm4" in low or "glm-4" in low:
        return "glm4"
    if "deepseek" in low:
        return "deepseek"
    return ""


def _extract_quant_label(name: str, ftype: Any = None) -> str:
    m = _QUANT_LABEL_RE.search(Path(name).stem)
    if m:
        return m.group(1).upper().replace("I1-", "i1-")
    ft_map = {1: "F16", 7: "Q8_0", 12: "Q3_K_M", 15: "Q4_K_M", 26: "IQ3_S", 27: "IQ3_M", 30: "IQ4_XS", 32: "BF16"}
    try:
        return ft_map.get(int(ftype), "")
    except (TypeError, ValueError):
        return ""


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


@dataclass(frozen=True)
class DraftModelInfo:
    spec_type: str  # "draft-dflash" | "draft-dflash2" | "draft-dspark" | "draft-lilicorr" | "draft-eagle3" | "draft-simple"
    source: str     # "gguf" | "filename" | "explicit"
    arch: str = ""
    block_size: int = 0
    default_n_max: int = 0
    detail: str = ""
    embedding_length: int = 0
    target_family: str = ""
    target_layers: tuple[int, ...] = ()


@dataclass(frozen=True)
class GGUFModelInfo:
    path: str
    readable: bool
    arch: str = ""
    name: str = ""
    quant_label: str = ""
    is_fp4_emulated: bool = False
    is_mmproj: bool = False
    mmproj_projector_type: str = ""
    is_draft: bool = False
    draft_info: DraftModelInfo | None = None
    split_no: int = 0
    split_count: int = 1
    context_length: int = 0
    block_count: int = 0
    global_layer_count: int = 0
    swa_layer_count: int = 0
    sliding_window: int = 0
    head_count_kv: int = 0
    key_length: int = 128
    value_length: int = 128
    embedding_length: int = 0
    moe: bool = False
    token_embd_gib: float = 0.0
    speculation: SpeculationInfo = field(default_factory=lambda: SpeculationInfo("none", "none"))
    family: str = ""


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


def _spec_from_header(header: GGUFHeader) -> SpeculationInfo:
    n = _mtp_from_header(header)
    if n > 0:
        return SpeculationInfo("mtp", "gguf", header.arch, n, f"{header.arch}.nextn_predict_layers={n}")
    return SpeculationInfo("none", "gguf", header.arch, 0, "no MTP/NextN heads in GGUF")


def _draft_from_header(header: GGUFHeader, p: Path) -> DraftModelInfo | None:
    arch = header.arch.lower()
    if arch == "dflash":
        block_size = int(header.metadata.get("dflash.block_size") or 0)
        if "lilicorr.candidate_topk" in header.metadata or any(n.startswith("lilicorr.") for n in header.tensor_names):
            spec_type = "draft-lilicorr"
        elif (
            "dflash.conv_kernel_size" in header.metadata
            or "dflash.selector_top_k" in header.metadata
            or "selector_hidden.weight" in header.tensor_names
        ):
            spec_type = "draft-dflash2"
        elif (
            header.metadata.get("dflash.has_markov_context")
            or "markov_ctx_norm.weight" in header.tensor_names
            or "dspark" in p.name.lower()
        ):
            spec_type = "draft-dspark"
        else:
            spec_type = "draft-dflash"
        default_n_max = (block_size - 1) if block_size > 1 else (
            15 if spec_type in ("draft-dflash", "draft-dflash2") else 4
        )
        detail = f"{spec_type} (block_size={block_size})" if block_size else spec_type
        raw_layers = header.metadata.get("dflash.target_layers")
        target_layers = tuple(int(x) for x in raw_layers) if isinstance(raw_layers, list) else ()
        emb = int(header.arch_value("embedding_length") or 0)
        fam = _normalize_family(f"{header.metadata.get('general.name') or ''} {p.name}")
        return DraftModelInfo(
            spec_type=spec_type,
            source="gguf",
            arch=header.arch,
            block_size=block_size,
            default_n_max=default_n_max,
            detail=detail,
            embedding_length=emb,
            target_family=fam,
            target_layers=target_layers,
        )
    _blk_ids = {n.split(".")[1] for n in header.tensor_names if n.startswith("blk.") and n.count(".") > 1}
    _is_mtp_sidecar = (
        (int(header.metadata.get(f"{arch}.nextn_predict_layers") or 0) >= 1 or any(".nextn." in n for n in header.tensor_names))
        and _blk_ids == {str(int(header.arch_value("block_count") or 0) - 1)}
    )
    if _is_mtp_sidecar:
        emb = int(header.arch_value("embedding_length") or 0)
        fam = _normalize_family(f"{header.metadata.get('general.name') or ''} {p.name}")
        return DraftModelInfo(
            spec_type="draft-mtp",
            source="gguf",
            arch=header.arch,
            block_size=0,
            default_n_max=3,
            detail=f"draft-mtp (nextn head, blocks={header.arch_value('block_count')})",
            embedding_length=emb,
            target_family=fam,
        )
    if arch == "eagle3" or "eagle3" in arch:
        emb = int(header.arch_value("embedding_length") or 0)
        fam = _normalize_family(f"{header.metadata.get('general.name') or ''} {p.name}")
        return DraftModelInfo(
            spec_type="draft-eagle3",
            source="gguf",
            arch=header.arch,
            block_size=0,
            default_n_max=5,
            detail=f"draft-eagle3 ({header.arch})",
            embedding_length=emb,
            target_family=fam,
        )
    return None


def detect_speculation(model_path: str | Path) -> SpeculationInfo:
    """Detect built-in speculative heads (MTP / NextN) for a GGUF model.

    GGUF metadata (``<arch>.nextn_predict_layers`` or nextn/mtp tensors) is
    authoritative; the filename (``...-mtp.gguf`` / ``nextn``) is the fallback when
    the header cannot be read (e.g. split GGUF shard 2+, permission, truncated file).
    """
    p = Path(model_path) if model_path else None
    if not p or not p.is_file():
        return SpeculationInfo("none", "none", detail="model file not found")
    key = _stat_key(p)
    cached = _SPEC_CACHE.get(key)
    if cached is not None:
        return cached
    info: SpeculationInfo
    try:
        header = read_gguf_header(p)
        info = _spec_from_header(header)
    except (OSError, ValueError, struct.error) as exc:
        LOGGER.info("GGUF header unreadable for %s (%s); using filename for speculation", p.name, exc)
        if _MTP_NAME_RE.search(p.stem):
            info = SpeculationInfo("mtp", "filename", "", 1, f"filename '{p.name}' marks MTP")
        else:
            info = SpeculationInfo("none", "filename", "", 0, "header unreadable; filename has no MTP marker")
    _SPEC_CACHE[key] = info
    return info


def inspect_draft_gguf(path: str | Path) -> DraftModelInfo | None:
    """Detect an external DFlash/DFlash2/DSpark/LiLiCorr/Eagle3 draft GGUF sidecar."""
    p = Path(path) if path else None
    if not p or not p.is_file():
        return None
    key = _stat_key(p)
    if key in _DRAFT_CACHE:
        return _DRAFT_CACHE[key]
    info: DraftModelInfo | None = None
    try:
        header = read_gguf_header(p)
        info = _draft_from_header(header, p)
    except (OSError, ValueError, struct.error):
        m = _DRAFT_NAME_RE.search(p.name)
        if m:
            prefix = m.group(1).lower()
            spec_type = f"draft-{prefix}"
            default_n_max = 15 if prefix in ("dflash", "dflash2") else (5 if prefix == "eagle3" else 4)
            fam = _normalize_family(p.name)
            info = DraftModelInfo(
                spec_type=spec_type,
                source="filename",
                default_n_max=default_n_max,
                detail=f"filename '{p.name}' marks {spec_type}",
                target_family=fam,
            )
    _DRAFT_CACHE[key] = info
    return info


def is_draft_gguf(path: str | Path) -> bool:
    return inspect_draft_gguf(path) is not None


def _layer_split_counts(header: GGUFHeader, block_count: int, sliding_window: int) -> tuple[int, int]:
    if block_count <= 0:
        return 0, 0
    swa_pattern = header.arch_value("attention.sliding_window_pattern")
    if isinstance(swa_pattern, list) and swa_pattern:
        swa = sum(1 for x in swa_pattern if bool(x))
        return max(0, len(swa_pattern) - swa), swa
    rec_layers = header.arch_value("attention.recurrent_layers")
    if isinstance(rec_layers, list) and rec_layers:
        global_n = sum(1 for x in rec_layers if not bool(x))
        return global_n, 0
    interval = int(header.arch_value("full_attention_interval") or 0)
    if interval > 1:
        global_n = max(1, block_count // interval)
        return global_n, (block_count - global_n if sliding_window > 0 else 0)
    if sliding_window > 0:
        return max(1, block_count // 4), block_count - max(1, block_count // 4)
    return block_count, 0


def inspect_gguf_model(path: str | Path) -> GGUFModelInfo:
    """Inspect a GGUF file (main model, mmproj, draft, or split shard) from header + filename."""
    p = Path(path) if path else None
    if not p or not p.is_file():
        return GGUFModelInfo(path=str(path or ""), readable=False)
    key = _stat_key(p)
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    split_m = _SPLIT_SHARD_RE.search(p.name)
    fb_split_no = max(0, int(split_m.group(1)) - 1) if split_m else 0
    fb_split_count = max(1, int(split_m.group(2))) if split_m else 1

    try:
        header = read_gguf_header(p)
    except (OSError, ValueError, struct.error):
        spec = detect_speculation(p)
        dinfo = inspect_draft_gguf(p)
        qlabel = _extract_quant_label(p.name)
        is_mm = "mmproj" in p.name.lower()
        fam = _normalize_family(p.name)
        info = GGUFModelInfo(
            path=key[0],
            readable=False,
            quant_label=qlabel,
            is_fp4_emulated=bool(_FP4_RE.search(p.name)),
            is_mmproj=is_mm,
            mmproj_projector_type=fam if is_mm else "",
            is_draft=dinfo is not None,
            draft_info=dinfo,
            split_no=fb_split_no,
            split_count=fb_split_count,
            speculation=spec,
            family=fam,
        )
        _MODEL_CACHE[key] = info
        return info

    arch = header.arch
    name = str(header.metadata.get("general.name") or "")
    qlabel = _extract_quant_label(p.name, header.metadata.get("general.file_type"))
    gtype = str(header.metadata.get("general.type") or "").lower()
    is_mmproj = (
        arch.lower() == "clip"
        or gtype == "mmproj"
        or bool(header.metadata.get("clip.has_vision_encoder"))
        or "mmproj" in p.name.lower()
    )
    proj_type = str(header.metadata.get("clip.projector_type") or "") if is_mmproj else ""
    dinfo = None if is_mmproj else _draft_from_header(header, p)
    spec = SpeculationInfo("none", "gguf", arch, 0) if (is_mmproj or dinfo) else _spec_from_header(header)
    _SPEC_CACHE[key] = spec
    if not is_mmproj:
        _DRAFT_CACHE[key] = dinfo

    split_no = int(header.metadata.get("split.no") if header.metadata.get("split.no") is not None else fb_split_no)
    split_count = int(header.metadata.get("split.count") if header.metadata.get("split.count") is not None else fb_split_count)
    block_count = int(header.arch_value("block_count") or 0)
    swa = int(header.arch_value("attention.sliding_window") or 0)
    g_layers, s_layers = _layer_split_counts(header, block_count, swa)
    emb_bytes = header.tensor_bytes("token_embd.weight")
    fam = _normalize_family(f"{arch} {name} {p.name}")
    info = GGUFModelInfo(
        path=key[0],
        readable=True,
        arch=arch,
        name=name,
        quant_label=qlabel,
        is_fp4_emulated=bool(_FP4_RE.search(p.name) or _FP4_RE.search(qlabel)),
        is_mmproj=is_mmproj,
        mmproj_projector_type=_normalize_family(proj_type) or proj_type,
        is_draft=dinfo is not None,
        draft_info=dinfo,
        split_no=split_no,
        split_count=max(1, split_count),
        context_length=int(header.arch_value("context_length") or 0),
        block_count=block_count,
        global_layer_count=g_layers,
        swa_layer_count=s_layers,
        sliding_window=swa,
        head_count_kv=int(header.arch_value("attention.head_count_kv") or 0),
        key_length=int(header.arch_value("attention.key_length") or 128),
        value_length=int(header.arch_value("attention.value_length") or 128),
        embedding_length=int(header.arch_value("embedding_length") or 0),
        moe=int(header.arch_value("expert_count") or 0) > 1,
        token_embd_gib=round(emb_bytes / _GIB, 4) if emb_bytes > 0 else 0.0,
        speculation=spec,
        family=fam,
    )
    _MODEL_CACHE[key] = info
    return info


def is_draft_compatible(model_info: GGUFModelInfo, draft_info: DraftModelInfo) -> bool:
    """True when an external draft GGUF matches the target model's hidden width and family."""
    if model_info.is_mmproj or model_info.is_draft:
        return False
    if model_info.embedding_length > 0 and draft_info.embedding_length > 0:
        if model_info.embedding_length != draft_info.embedding_length:
            return False
    else:
        return False
    mfam = model_info.family
    dfam = draft_info.target_family
    if mfam and dfam and mfam != dfam:
        # Qwen3.5 and Qwen3.8 share the qwen35 GGUF architecture (5120 hidden width).
        if not ({mfam, dfam} <= {"qwen35", "qwen38"}):
            return False
    return True


def _iter_dir_drafts(directory: Path, model_abs: str) -> list[tuple[int, str, str, DraftModelInfo]]:
    out: list[tuple[int, str, str, DraftModelInfo]] = []
    if not directory.is_dir():
        return out
    try:
        entries = sorted(directory.iterdir())
    except OSError:
        return out
    for cand in entries:
        if not cand.is_file() or cand.suffix.lower() != ".gguf":
            continue
        if "mmproj" in cand.name.lower():
            continue
        cand_abs = os.path.abspath(str(cand))
        if cand_abs == model_abs:
            continue
        dinfo = inspect_draft_gguf(cand)
        if dinfo is not None:
            rank = _DRAFT_VARIANT_ORDER.get(dinfo.spec_type, 99)
            out.append((rank, cand.name.lower(), cand_abs, dinfo))
    out.sort(key=lambda t: (t[0], t[1]))
    return out


def find_best_draft(
    model_path: str | Path,
    *,
    candidate_drafts: Iterable[str | Path] | None = None,
    prefer_spec_type: str = "",
) -> tuple[str, str]:
    """Find the best external draft GGUF across same dir -> parent dir -> compatible cross-subdir.

    Returns ``(draft_path, scope)`` where scope is ``same_dir``, ``parent_dir``,
    ``compatible_arch``, or ``""`` when none matches.
    """
    p = Path(model_path) if model_path else None
    if not p or not p.is_file():
        return "", ""
    model_abs = os.path.abspath(str(p))

    def _pick(items: list[tuple[int, str, str, DraftModelInfo]], scope: str) -> tuple[str, str]:
        if not items:
            return "", ""
        if prefer_spec_type:
            for _, _, path_s, dinfo in items:
                if dinfo.spec_type == prefer_spec_type or (
                    prefer_spec_type == "draft-dflash" and dinfo.spec_type in ("draft-dflash2", "draft-dflash")
                ):
                    return path_s, scope
            return "", ""
        return items[0][2], scope

    # Tier 1: exact same directory
    hit, scope = _pick(_iter_dir_drafts(p.parent, model_abs), "same_dir")
    if hit:
        return hit, scope

    # Tier 2: parent directory only when p.parent is a nested quant/split folder (e.g. ModelRepo/IQ3_S/shard.gguf)
    is_nested_quant = bool(_QUANT_LABEL_RE.search(p.parent.name)) or bool(_SPLIT_SHARD_RE.search(p.name))
    if is_nested_quant and p.parent.parent != p.parent and p.parent.parent.name not in ("", "/", "llm_gguf", "models"):
        hit, scope = _pick(_iter_dir_drafts(p.parent.parent, model_abs), "parent_dir")
        if hit:
            return hit, scope

    # Tier 3: compatible architecture + embedding width across sibling model subdirs
    if candidate_drafts:
        minfo = inspect_gguf_model(p)
        compat: list[tuple[int, str, str, DraftModelInfo]] = []
        seen: set[str] = set()
        for raw in candidate_drafts:
            cand_abs = os.path.abspath(str(raw))
            if cand_abs in seen or cand_abs == model_abs:
                continue
            seen.add(cand_abs)
            dinfo = inspect_draft_gguf(cand_abs)
            if dinfo is not None and is_draft_compatible(minfo, dinfo):
                rank = _DRAFT_VARIANT_ORDER.get(dinfo.spec_type, 99)
                compat.append((rank, Path(cand_abs).name.lower(), cand_abs, dinfo))
        compat.sort(key=lambda t: (t[0], t[1]))
        hit, scope = _pick(compat, "compatible_arch")
        if hit:
            return hit, scope

    return "", ""


def find_companion_draft(model_path: str | Path) -> str:
    """Find a companion DFlash/DFlash2/DSpark/LiLiCorr/Eagle3 draft GGUF in the same or parent folder."""
    p = Path(model_path) if model_path else None
    if not p or not p.is_file():
        return ""
    path_s, scope = find_best_draft(p)
    if path_s and scope in ("same_dir", "parent_dir"):
        try:
            return str(Path(path_s).resolve()) if scope == "same_dir" else path_s
        except OSError:
            return path_s
    return ""


def _draft_sidecar_args(
    draft_p: Path,
    mode: str,
    draft_n_max: int,
    *,
    scope: str = "explicit",
) -> tuple[list[str], dict[str, Any]]:
    dinfo = inspect_draft_gguf(draft_p)
    if dinfo is None:
        dinfo = DraftModelInfo("draft-simple", "explicit", "", 0, 5, f"draft model '{draft_p.name}'")
    n_max = int(draft_n_max or 0) or dinfo.default_n_max or 15
    n_max = max(1, min(32, n_max))
    report: dict[str, Any] = {
        "mode": mode,
        "type": dinfo.spec_type,
        "source": dinfo.source,
        "detail": dinfo.detail,
        "draft_model": str(draft_p),
        "draft_scope": scope,
        "draft_n_max": n_max,
    }
    return ["--spec-type", dinfo.spec_type, "-md", str(draft_p), "--spec-draft-n-max", str(n_max)], report


def _ngram_args(mode: str, spec_type: str = "ngram-mod", detail: str = "") -> tuple[list[str], dict[str, Any]]:
    report: dict[str, Any] = {
        "mode": mode,
        "type": spec_type,
        "source": "builtin",
        "detail": detail or f"{spec_type} (prompt-lookup drafting, zero extra VRAM)",
    }
    return ["--spec-type", spec_type], report


def _binary_supports_spec(spec_type: str, binary_spec_types: set[str] | None) -> bool:
    if binary_spec_types is None:
        return True
    return spec_type in binary_spec_types


def speculation_args(
    model_path: str | Path,
    mode: str = "auto",
    draft_n_max: int = 0,
    draft_model_path: str | Path = "",
    *,
    candidate_drafts: Iterable[str | Path] | None = None,
    binary_spec_types: set[str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """llama-server args for the best speculative decoding this model supports.

    Speculation-first ``auto`` order:
      1. Explicit ``draft_model_path``
      2. Same/parent-dir ``draft-dflash2`` (fastest parallel block drafter)
      3. Built-in ``draft-mtp`` head (zero extra model load)
      4. Same/parent-dir companion draft (``draft-dflash``, ``draft-dspark``, ``draft-lilicorr``, ``draft-eagle3``)
      5. Cross-subdir compatible draft (matching architecture + embedding width)
      6. Lossless ``ngram-mod`` lookup fallback (zero VRAM; ideal for prompt rewrites)
    """
    mode = str(mode or "auto").strip().lower()
    if mode in ("none", "false", "0", "no", "disabled"):
        mode = "off"  # spellings older configs used for "off": never silently turn speculation on
    if mode not in LLAMACPP_SPEC_MODES:
        mode = "auto"
    report: dict[str, Any] = {"mode": mode, "type": "none"}
    if mode == "off":
        return [], report

    if mode in ("ngram", "ngram-mod"):
        if _binary_supports_spec("ngram-mod", binary_spec_types):
            return _ngram_args(mode, "ngram-mod")
        report["detail"] = "llama-server does not support ngram-mod"
        return [], report

    if mode == "ngram-simple":
        if _binary_supports_spec("ngram-simple", binary_spec_types):
            return _ngram_args(mode, "ngram-simple")
        report["detail"] = "llama-server does not support ngram-simple"
        return [], report

    explicit_draft = Path(draft_model_path) if draft_model_path and Path(draft_model_path).is_file() else None

    if mode in ("dflash2", "dflash", "dspark", "lilicorr", "eagle3"):
        want_type = f"draft-{mode}"
        chosen = explicit_draft
        scope = "explicit"
        if chosen is not None:
            dinfo = inspect_draft_gguf(chosen)
            if dinfo and mode == "dflash2" and dinfo.spec_type != "draft-dflash2":
                chosen = None
        if chosen is None:
            best_p, scope = find_best_draft(
                model_path,
                candidate_drafts=candidate_drafts,
                prefer_spec_type=want_type,
            )
            chosen = Path(best_p) if best_p else None
        if chosen is not None:
            args, rep = _draft_sidecar_args(chosen, mode, draft_n_max, scope=scope)
            if not _binary_supports_spec(rep["type"], binary_spec_types):
                # Fallback draft-dflash2 -> draft-dflash if older llama-server lacks draft-dflash2
                if rep["type"] == "draft-dflash2" and _binary_supports_spec("draft-dflash", binary_spec_types):
                    args[args.index("draft-dflash2")] = "draft-dflash"
                    rep["type"] = "draft-dflash"
                else:
                    return [], {"mode": mode, "type": "none", "detail": f"llama-server lacks {rep['type']}"}
            return args, rep
        report["detail"] = f"{mode} requested but no matching draft GGUF found; speculation off"
        return [], report

    info = detect_speculation(model_path)
    use_mtp = info.has_mtp or (mode == "mtp" and bool(_MTP_NAME_RE.search(Path(str(model_path)).stem)))

    if mode == "mtp":
        report.update(source=info.source, detail=info.detail, mtp_layers=info.mtp_layers)
        if not use_mtp:
            report["detail"] = f"MTP forced but not found ({info.detail}); speculation off"
            return [], report
        if not _binary_supports_spec("draft-mtp", binary_spec_types):
            report["detail"] = "llama-server lacks draft-mtp"
            return [], report
        n_max = int(draft_n_max or 0)
        if n_max <= 0:
            n_max = min(MTP_DRAFT_N_MAX_CAP, MTP_DRAFT_N_MAX_DEFAULT + max(0, info.mtp_layers - 1))
        n_max = max(1, min(8, n_max))
        report.update(type="draft-mtp", draft_n_max=n_max)
        return ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n_max)], report

    # ---- mode == "auto": speculation-first ----
    if explicit_draft is not None:
        args, rep = _draft_sidecar_args(explicit_draft, mode, draft_n_max, scope="explicit")
        if _binary_supports_spec(rep["type"], binary_spec_types):
            return args, rep
        if rep["type"] == "draft-dflash2" and _binary_supports_spec("draft-dflash", binary_spec_types):
            args[args.index("draft-dflash2")] = "draft-dflash"
            rep["type"] = "draft-dflash"
            return args, rep

    best_p, scope = find_best_draft(model_path, candidate_drafts=candidate_drafts)
    best_info = inspect_draft_gguf(best_p) if best_p else None

    # Prefer local DFlash2 over MTP when both exist, else MTP over older/cross-subdir drafters.
    if (
        best_p
        and best_info is not None
        and scope in ("same_dir", "parent_dir")
        and best_info.spec_type == "draft-dflash2"
    ):
        args, rep = _draft_sidecar_args(Path(best_p), mode, draft_n_max, scope=scope)
        if _binary_supports_spec(rep["type"], binary_spec_types):
            return args, rep
        if _binary_supports_spec("draft-dflash", binary_spec_types):
            args[args.index("draft-dflash2")] = "draft-dflash"
            rep["type"] = "draft-dflash"
            return args, rep

    if use_mtp and _binary_supports_spec("draft-mtp", binary_spec_types):
        n_max = int(draft_n_max or 0)
        if n_max <= 0:
            n_max = min(MTP_DRAFT_N_MAX_CAP, MTP_DRAFT_N_MAX_DEFAULT + max(0, info.mtp_layers - 1))
        n_max = max(1, min(8, n_max))
        report.update(source=info.source, detail=info.detail, mtp_layers=info.mtp_layers,
                      type="draft-mtp", draft_n_max=n_max)
        return ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n_max)], report

    if best_p and best_info is not None:
        args, rep = _draft_sidecar_args(Path(best_p), mode, draft_n_max, scope=scope)
        if _binary_supports_spec(rep["type"], binary_spec_types):
            return args, rep
        if rep["type"] == "draft-dflash2" and _binary_supports_spec("draft-dflash", binary_spec_types):
            args[args.index("draft-dflash2")] = "draft-dflash"
            rep["type"] = "draft-dflash"
            return args, rep

    if Path(str(model_path or "")).is_file() and _binary_supports_spec("ngram-mod", binary_spec_types):
        return _ngram_args(mode, "ngram-mod", "no neural drafter; lossless ngram-mod prompt lookup active")

    return [], report


def supported_llamacpp_spec_modes(
    model_path: str | Path,
    *,
    draft_model_path: str | Path = "",
    candidate_drafts: Iterable[str | Path] | None = None,
    binary_spec_types: set[str] | None = None,
) -> dict[str, Any]:
    """Enumerate supported llama.cpp speculation modes for a GGUF model and resolve ``auto``."""
    minfo = inspect_gguf_model(model_path)
    _, eff = speculation_args(
        model_path,
        "auto",
        0,
        draft_model_path,
        candidate_drafts=candidate_drafts,
        binary_spec_types=binary_spec_types,
    )
    eff_type = str(eff.get("type") or "none")

    modes: list[dict[str, Any]] = [
        {
            "mode": "auto",
            "spec_type": eff_type,
            "label": f"auto ({eff_type})" if eff_type != "none" else "auto (none)",
            "recommended": True,
            "available": True,
            "reason": eff.get("detail") or "",
            "draft_model": eff.get("draft_model") or "",
            "draft_scope": eff.get("draft_scope") or "",
        }
    ]

    for m in ("dflash2", "dflash", "mtp", "dspark", "lilicorr", "eagle3"):
        want = f"draft-{m}"
        bin_ok = _binary_supports_spec(want, binary_spec_types)
        if m == "mtp":
            avail = bool(minfo.speculation.has_mtp) and bin_ok
            reason = minfo.speculation.detail if minfo.speculation.has_mtp else "no MTP/NextN heads in GGUF"
            if minfo.speculation.has_mtp and not bin_ok:
                reason = "llama-server lacks draft-mtp"
            modes.append({
                "mode": m,
                "spec_type": want,
                "label": "MTP (built-in head)",
                "recommended": eff_type == want,
                "available": avail,
                "reason": reason,
                "draft_model": "",
                "draft_scope": "builtin" if minfo.speculation.has_mtp else "",
            })
        else:
            best_p, scope = find_best_draft(model_path, candidate_drafts=candidate_drafts, prefer_spec_type=want)
            if not best_p and draft_model_path and Path(draft_model_path).is_file():
                dinfo = inspect_draft_gguf(draft_model_path)
                if dinfo and (dinfo.spec_type == want or (m == "dflash" and dinfo.spec_type == "draft-dflash2")):
                    best_p, scope = str(draft_model_path), "explicit"
            avail = bool(best_p) and bin_ok
            reason = (
                f"{Path(best_p).name} ({scope})" if best_p
                else f"no {m} draft GGUF paired"
            )
            if best_p and not bin_ok:
                reason = f"llama-server lacks {want}"
            modes.append({
                "mode": m,
                "spec_type": want,
                "label": m.upper() if m != "dflash2" else "DFlash2",
                "recommended": eff_type == want,
                "available": avail,
                "reason": reason,
                "draft_model": best_p,
                "draft_scope": scope,
            })

    ngram_ok = _binary_supports_spec("ngram-mod", binary_spec_types)
    modes.append({
        "mode": "ngram-mod",
        "spec_type": "ngram-mod",
        "label": "n-gram lookup (prompt rewrites)",
        "recommended": eff_type == "ngram-mod",
        "available": ngram_ok,
        "reason": "lossless prompt-lookup drafting" if ngram_ok else "llama-server lacks ngram-mod",
        "draft_model": "",
        "draft_scope": "builtin",
    })
    modes.append({
        "mode": "off",
        "spec_type": "none",
        "label": "off",
        "recommended": False,
        "available": True,
        "reason": "disable speculative decoding",
        "draft_model": "",
        "draft_scope": "",
    })
    return {"supported": modes, "effective_auto": eff}
