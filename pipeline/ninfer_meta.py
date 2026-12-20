"""NInfer v3/v4 artifact inspection and ninfer-serve speculation selection.

A ``.ninfer`` entry file starts with a 32-byte header (``NINFER\\0\\3`` magic, the JSON
length as u64 LE, a 16-byte artifact id) followed by the JSON table of contents
(docs/maintainer/artifact-container.md). Only that JSON is read: components (text, vision,
mtp, dflash, dflash2, dspark, ngram, ...), the text architecture and public name. No payload.
v4 (``NINFER\\0\\4``) replaces the JSON with a binary section table; its section 9 is the JSON
holding the components and metadata (tensor bindings live in other, binary sections).
"""
from __future__ import annotations

import json
import logging
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("keystone.ninfer")

NINFER_MAGIC = b"NINFER\x00\x03"
NINFER_MAGIC_V4 = b"NINFER\x00\x04"
_V4_CONFIG_SECTION = 9
_HEADER_BYTES = 32
_MAX_JSON_BYTES = 256 << 20  # sanity cap; real tables of contents are a few MiB

# Speculation modes ninfer-serve accepts (--spec), plus Keystone's lookup / auto / off.
NINFER_SPEC_MODES = ("auto", "dflash2", "mtp", "adaptive-mtp", "dflash", "dspark", "dspine", "lookup", "off")

_NAME_COMPONENT_HINTS = {
    "vision": re.compile(r"(?:^|[^a-z])(vision|vl|vlm)(?:[^a-z]|$)", re.I),
    "mtp": re.compile(r"(?:^|[^a-z0-9])(mtp|nextn)(?:[^a-z0-9]|$)", re.I),
    "dflash2": re.compile(r"dflash2", re.I),
    "dflash": re.compile(r"(?:^|[^a-z0-9])dflash(?:[^a-z0-92]|$)", re.I),
    "dspark": re.compile(r"dspark", re.I),
    "dspine": re.compile(r"dspine", re.I),
}
_NGRAM_TABLE_RE = re.compile(r"(ngram|engram)", re.I)

_INFO_CACHE: dict[tuple[str, float, int], "NinferArtifact"] = {}


@dataclass(frozen=True)
class NinferArtifact:
    path: str
    readable: bool
    components: tuple[str, ...] = ()
    architecture: str = ""
    model_type: str = ""
    name: str = ""
    names_ngram_table: bool = False  # the text component expects an external n-gram table
    is_ngram_table: bool = False  # this file IS a standalone n-gram table (no text)
    proposal: str = ""  # "full" | "indexed" | ""
    moe: bool = False  # routed experts: --expert-residency applies
    source: str = "header"  # "header" | "filename"
    context_length: int = 0
    num_layers: int = 0
    num_experts: int = 0
    is_drafter: bool = False
    has_hot_ngram_profile: bool = False
    extra: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    def has(self, component: str) -> bool:
        return component in self.components

    @property
    def family(self) -> str:
        """Coarse model family used for speculation defaults."""
        a = f"{self.architecture} {self.model_type}".lower()
        if "qwen4" in a or "flash_next" in a or "flashnext" in a:
            return "qwen4"
        if "qwen3" in a:
            return "qwen3"
        if "gemma" in a:
            return "gemma4"
        if "inkling" in a:
            return "inkling2"
        if "deepseek" in a:
            return "deepseek"
        if "flint" in a:
            return "flint"
        if "glimmer" in a:
            return "muse-glimmer"
        if "hy4" in a:
            return "hy4"
        return a.split()[0] if a.strip() else ""

    def badges(self) -> list[str]:
        out = []
        if self.has("vision"):
            out.append("vision")
        if self.has("mtp"):
            out.append("MTP")
        for c, label in (("dflash2", "DFlash2"), ("dflash", "DFlash"), ("dspark", "DSpark"), ("dspine", "DSpine")):
            if self.has(c):
                out.append(label)
        if self.moe:
            out.append("MoE")
        if self.names_ngram_table:
            out.append("n-gram table")
        if self.is_drafter:
            out.append("drafter")
        return out


def _v4_config_json(sections: bytes) -> bytes:
    """Section table: u32 count, 12 more bytes, then (u32 id, u32 version, u64 offset, u64 size) each."""
    (count,) = struct.unpack_from("<I", sections, 0)
    for i in range(count):
        sec_id, _, offset, size = struct.unpack_from("<IIQQ", sections, 16 + 24 * i)
        if sec_id == _V4_CONFIG_SECTION:
            return sections[offset:offset + size]
    raise ValueError("no configuration section")


def read_ninfer_toc(path: str | Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        head = f.read(_HEADER_BYTES)
        if len(head) < _HEADER_BYTES or head[:8] not in (NINFER_MAGIC, NINFER_MAGIC_V4):
            raise ValueError(f"{path}: not a NInfer v3/v4 entry file")
        (json_bytes,) = struct.unpack("<Q", head[8:16])
        if not 0 < json_bytes <= _MAX_JSON_BYTES:
            raise ValueError(f"{path}: implausible table-of-contents size {json_bytes}")
        raw = f.read(json_bytes)
        if len(raw) != json_bytes:
            raise ValueError(f"{path}: truncated table of contents")
    if head[:8] == NINFER_MAGIC_V4:
        raw = _v4_config_json(raw)
    return json.loads(raw.decode("utf-8"))


def _from_toc(path: str, toc: dict[str, Any]) -> NinferArtifact:
    comps = toc.get("components") or {}
    if not isinstance(comps, dict) or not comps:
        raise ValueError("table of contents has no components")
    text = comps.get("text") or {}
    cfg = text.get("config") or {} if isinstance(text, dict) else {}
    archs = cfg.get("architectures") or []
    arch = str(archs[0]) if isinstance(archs, list) and archs else ""
    meta = toc.get("metadata") or {}
    proposal = text.get("proposal") or {} if isinstance(text, dict) else {}
    keys = tuple(sorted(comps.keys()))
    bindings = toc.get("bindings") or {}
    has_rows = isinstance(bindings, dict) and any(str(k).startswith("ngram/") for k in bindings)
    ngram_cfg_keys = [k for k in cfg if "ngram" in str(k).lower()]
    names_table = "text" in comps and not has_rows and ("ngram" in comps or bool(ngram_cfg_keys))
    n_experts = int(cfg.get("num_experts") or cfg.get("n_routed_experts") or 0)
    is_drafter = "text" not in comps and any(c in comps for c in ("dspine", "dflash2", "dflash", "dspark"))
    has_hot_profile = isinstance(bindings, dict) and any("hot" in str(k).lower() for k in bindings)
    return NinferArtifact(
        path=path,
        readable=True,
        components=keys,
        architecture=arch,
        model_type=str(cfg.get("model_type") or ""),
        name=str(meta.get("name") or "") if isinstance(meta, dict) else "",
        names_ngram_table=names_table,
        is_ngram_table="ngram" in comps and "text" not in comps,
        proposal=str(proposal.get("domain") or "") if isinstance(proposal, dict) else "",
        moe=n_experts > 1,
        source="header",
        context_length=int(cfg.get("max_position_embeddings") or 0),
        num_layers=int(cfg.get("num_hidden_layers") or 0),
        num_experts=n_experts,
        is_drafter=is_drafter,
        has_hot_ngram_profile=has_hot_profile,
    )


def _from_filename(path: str) -> NinferArtifact:
    stem = Path(path).stem
    if _NGRAM_TABLE_RE.search(stem) and not any(h.search(stem) for k, h in _NAME_COMPONENT_HINTS.items() if k != "mtp"):
        return NinferArtifact(path=path, readable=False, components=("ngram",), is_ngram_table=True, source="filename")
    comps = ["text"] + [k for k, rx in _NAME_COMPONENT_HINTS.items() if rx.search(stem)]
    fam = "qwen4" if re.search(r"qwen4|flash-?next", stem, re.I) else ""
    moe = fam == "qwen4" or bool(re.search(r"\bA\d+(\.\d+)?B\b|-a\d+b", stem, re.I))
    return NinferArtifact(
        path=path,
        readable=False,
        components=tuple(sorted(set(comps))),
        model_type=fam,
        names_ngram_table=fam == "qwen4",
        moe=moe,
        source="filename",
    )


def inspect_ninfer(path: str | Path) -> NinferArtifact:
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return NinferArtifact(path=str(p), readable=False, source="filename")
    abs_p = os.path.abspath(str(p))
    key = (abs_p, st.st_mtime, st.st_size)
    hit = _INFO_CACHE.get(key)
    if hit is not None:
        return hit
    try:
        info = _from_toc(abs_p, read_ninfer_toc(p))
    except (OSError, ValueError, json.JSONDecodeError, struct.error) as exc:
        LOGGER.info("NInfer header unreadable for %s (%s); using the filename", p.name, exc)
        info = _from_filename(abs_p)
    _INFO_CACHE[key] = info
    return info


def find_ngram_table(model_path: str | Path, candidates: list[str] | None = None) -> str:
    """The n-gram table beside a model that names one (same folder, parent folder, then candidates)."""
    p = Path(model_path)
    p_abs = os.path.abspath(str(p))
    pool: list[Path] = []
    if p.parent.is_dir():
        pool += sorted(x for x in p.parent.glob("*.ninfer") if os.path.abspath(str(x)) != p_abs)
    if p.parent.parent != p.parent and p.parent.parent.is_dir():
        pool += sorted(x for x in p.parent.parent.glob("*.ninfer") if os.path.abspath(str(x)) != p_abs)
    pool += [Path(c) for c in (candidates or []) if os.path.abspath(str(c)) != p_abs]
    seen: set[str] = set()
    for cand in pool:
        c_abs = os.path.abspath(str(cand))
        if c_abs in seen:
            continue
        seen.add(c_abs)
        if cand.is_file() and inspect_ninfer(cand).is_ngram_table:
            return c_abs
    return ""


def _binary_supports_ninfer_spec(spec_val: str, binary_spec_types: set[str] | None) -> bool:
    if binary_spec_types is None:
        return True
    return spec_val in binary_spec_types


def ninfer_speculation_args(
    art: NinferArtifact,
    mode: str = "auto",
    draft_tokens: int = 0,
    ngram_draft_tokens: int = -1,
    lookup_ngram: int = -1,
    draft_model: str = "",
    concurrency: int = 1,
    expert_residency: str = "auto",
    binary_spec_types: set[str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """ninfer-serve speculation flags for an artifact.

    auto:
      - Qwen4 / Flash-Next with one lane:
        * With host/disk experts and a ``dflash2`` component, ninfer-serve auto-picks DFlash2 (4 drafts).
        * With ``mtp``, ninfer-serve auto-picks MTP (2/3 drafts) + 8-token context lookup.
      - Other families: DSpark (Inkling 2) -> DFlash2 -> adaptive-MTP -> DFlash -> DSpark -> DSpine -> lookup.
    """
    mode = (mode or "auto").strip().lower()
    residency = (expert_residency or "auto").strip().lower()
    report: dict[str, Any] = {"mode": mode, "type": "none", "family": art.family}
    if mode not in NINFER_SPEC_MODES:
        mode = "auto"
    args: list[str] = []
    if mode == "off":
        report["type"] = "off"
        return ["--spec", "none"], report

    if mode == "auto":
        if art.family == "qwen4" and concurrency <= 1:
            if art.has("dflash2") and residency in ("host", "disk") and _binary_supports_ninfer_spec("dflash2", binary_spec_types):
                if int(draft_tokens or 0) > 0:
                    mode = "dflash2"
                else:
                    report.update(type="auto (DFlash2 ×4)", effective_mode="dflash2", draft_tokens=4)
                    return [], report
            elif art.has("mtp") and _binary_supports_ninfer_spec("mtp", binary_spec_types):
                if int(draft_tokens or 0) > 0:
                    mode = "mtp"
                else:
                    report.update(type="auto (MTP + context lookup)", effective_mode="mtp")
                    return [], report
        if mode == "auto":
            if art.family == "inkling2" and art.has("dspark") and _binary_supports_ninfer_spec("dspark", binary_spec_types):
                mode = "dspark"
            elif art.has("mtp") and _binary_supports_ninfer_spec("mtp", binary_spec_types):
                mode = "adaptive-mtp"
            elif art.has("dflash2") and _binary_supports_ninfer_spec("dflash2", binary_spec_types):
                mode = "dflash2"
            elif art.has("dspark") and _binary_supports_ninfer_spec("dspark", binary_spec_types):
                mode = "dspark"
            elif art.has("dflash") and _binary_supports_ninfer_spec("dflash", binary_spec_types):
                mode = "dflash"
            elif draft_model and Path(draft_model).is_file() and _binary_supports_ninfer_spec("dspine", binary_spec_types):
                mode = "dspine"
            elif art.family in ("flint", "hy4", "deepseek", "inkling2"):
                mode = "lookup"
            else:
                report["type"] = "none"
                return [], report

    needs = {"mtp": "mtp", "adaptive-mtp": "mtp", "dflash": "dflash", "dflash2": "dflash2", "dspark": "dspark"}
    if mode in needs and art.readable and not art.has(needs[mode]):
        report.update(type="none", detail=f"artifact has no {needs[mode]} component")
        return [], report
    if mode == "dspine" and not (draft_model and Path(draft_model).is_file()):
        report.update(type="none", detail="dspine needs a drafter artifact (draft model)")
        return [], report

    spec_flag = "mtp" if mode == "adaptive-mtp" else mode
    if spec_flag in ("mtp", "dflash", "dflash2", "dspark", "dspine") and not _binary_supports_ninfer_spec(spec_flag, binary_spec_types):
        report.update(type="none", detail=f"ninfer-serve lacks --spec {spec_flag}")
        return [], report

    if mode in ("mtp", "adaptive-mtp"):
        n = int(draft_tokens or 0) or (2 if art.family == "qwen4" else 3)
        if mode == "adaptive-mtp":
            n = max(n, 4) if not draft_tokens else n
        args = ["--spec", "mtp", "--draft-tokens", str(max(1, min(15, n)))]
        if mode == "adaptive-mtp":
            args.append("--adaptive-mtp")
        if art.proposal:
            args.append("--lm-head-draft")
    elif mode == "dflash2":
        if art.family in ("qwen4", "muse-glimmer"):  # longer Glimmer drafts are slower on an RTX 3090
            n = int(draft_tokens or 0) or 4
            args = ["--spec", "dflash2", "--draft-tokens", str(n), "--draft-min-p", "0.7"]
        else:
            n = int(draft_tokens or 0) or 7
            args = ["--spec", "dflash2", "--draft-tokens", str(n), "--lm-head-draft"]
    elif mode == "dflash":
        args = ["--spec", "dflash", "--draft-tokens", str(int(draft_tokens or 0) or 7)]
    elif mode == "dspark":
        args = ["--spec", "dspark"] + (["--draft-tokens", str(int(draft_tokens))] if draft_tokens else [])
    elif mode == "dspine":
        args = ["--spec", "dspine", "--draft-model", str(draft_model)]
        if draft_tokens:
            args += ["--draft-tokens", str(int(draft_tokens))]
    elif mode == "lookup":
        n_ctx = int(lookup_ngram) if int(lookup_ngram) > 0 else 8
        # Without --spec the engine may still load Muse Glimmer's 2.6 GiB drafter.
        args = (["--spec", "none"] if art.family == "muse-glimmer" else []) + ["--lookup-ngram", str(n_ctx)]

    # n-gram copying rides along with any --spec (engine default 15 when --spec is set),
    # except Qwen4's DFlash2, which refuses the flag, and Muse Glimmer, which has no copy proposals.
    if ngram_draft_tokens >= 0 and art.family != "muse-glimmer" and not (art.family == "qwen4" and mode == "dflash2"):
        args += ["--ngram-draft-tokens", str(max(0, min(63 if concurrency <= 1 else 15, ngram_draft_tokens)))]
    if art.family == "muse-glimmer" and mode == "dflash2" and lookup_ngram < 0:
        lookup_ngram = 8  # an explicit --spec turns off the engine's own default lookup
    if lookup_ngram >= 0 and mode != "lookup":
        args += ["--lookup-ngram", str(max(0, lookup_ngram))]
    report.update(type=mode, args=" ".join(args))
    return args, report


def supported_ninfer_spec_modes(
    art: NinferArtifact,
    *,
    expert_residency: str = "auto",
    has_draft_model: bool = False,
    binary_spec_types: set[str] | None = None,
    draft_model: str = "",
) -> dict[str, Any]:
    """Enumerate supported ninfer-serve speculation modes for an artifact.

    Pass ``draft_model`` (the configured drafter path) so 'auto' resolves exactly as the
    launch does: auto only picks DSpine for a drafter file that exists."""
    has_draft_model = has_draft_model or bool(draft_model and Path(draft_model).is_file())
    _, eff = ninfer_speculation_args(
        art,
        "auto",
        expert_residency=expert_residency,
        draft_model=draft_model if has_draft_model else "",
        binary_spec_types=binary_spec_types,
    )
    eff_type = str(eff.get("type") or "none")
    eff_mode = str(eff.get("effective_mode") or eff_type)
    auto_label = eff_type if eff_type.startswith("auto") else f"auto ({eff_type})"
    modes: list[dict[str, Any]] = [
        {
            "mode": "auto",
            "spec_type": eff_type,
            "label": auto_label,
            "recommended": True,
            "available": True,
            "reason": eff.get("detail") or "",
        }
    ]
    specs = (
        ("dflash2", "DFlash2", "dflash2"),
        ("adaptive-mtp", "adaptive MTP", "mtp"),
        ("mtp", "MTP", "mtp"),
        ("dflash", "DFlash", "dflash"),
        ("dspark", "DSpark", "dspark"),
        ("dspine", "DSpine (drafter model)", "dspine"),
    )
    for m, label, comp in specs:
        if m == "dspine":
            avail = _binary_supports_ninfer_spec("dspine", binary_spec_types)
            reason = "requires a DSpine drafter .ninfer" if not has_draft_model else "drafter configured"
        else:
            has_comp = (not art.readable) or art.has(comp)
            bin_ok = _binary_supports_ninfer_spec(comp, binary_spec_types)
            avail = has_comp and bin_ok
            reason = (
                f"{comp} component present" if has_comp else f"artifact has no {comp} component"
            )
            if has_comp and not bin_ok:
                reason = f"ninfer-serve lacks --spec {comp}"
        modes.append({
            "mode": m,
            "spec_type": m,
            "label": label,
            "recommended": eff_mode == m,
            "available": avail,
            "reason": reason,
        })
    modes.append({
        "mode": "lookup",
        "spec_type": "lookup",
        "label": "context lookup (--lookup-ngram)",
        "recommended": eff_mode == "lookup",
        "available": True,
        "reason": "zero-weight context n-gram matching",
    })
    modes.append({
        "mode": "off",
        "spec_type": "none",
        "label": "off",
        "recommended": False,
        "available": True,
        "reason": "disable speculative decoding",
    })
    return {"supported": modes, "effective_auto": eff}
