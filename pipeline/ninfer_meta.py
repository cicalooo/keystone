"""NInfer v3 artifact inspection and ninfer-serve speculation selection.

A ``.ninfer`` entry file starts with a 32-byte header (``NINFER\\0\\3`` magic, the JSON
length as u64 LE, a 16-byte artifact id) followed by the JSON table of contents
(docs/maintainer/artifact-container.md). Only that JSON is read: components (text, vision,
mtp, dflash, dflash2, dspark, ngram, ...), the text architecture and public name. No payload.
"""
from __future__ import annotations

import json
import logging
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("keystone.ninfer")

NINFER_MAGIC = b"NINFER\x00\x03"
_HEADER_BYTES = 32
_MAX_JSON_BYTES = 256 << 20  # sanity cap; real tables of contents are a few MiB

# Speculation modes ninfer-serve accepts (--spec), plus Keystone's own auto/off.
NINFER_SPEC_MODES = ("auto", "mtp", "adaptive-mtp", "dflash", "dflash2", "dspark", "dspine", "off")

_NAME_COMPONENT_HINTS = {
    "vision": re.compile(r"(?:^|[^a-z])(vision|vl|vlm)(?:[^a-z]|$)", re.I),
    "mtp": re.compile(r"(?:^|[^a-z0-9])(mtp|nextn)(?:[^a-z0-9]|$)", re.I),
    "dflash2": re.compile(r"dflash2", re.I),
    "dspark": re.compile(r"dspark", re.I),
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
        return a.split()[0] if a.strip() else ""

    def badges(self) -> list[str]:
        out = []
        if self.has("vision"):
            out.append("vision")
        if self.has("mtp"):
            out.append("MTP")
        for c in ("dflash2", "dflash", "dspark"):
            if self.has(c):
                out.append(c.upper() if c != "dflash2" else "DFlash2")
        if self.names_ngram_table:
            out.append("n-gram table")
        return out


def read_ninfer_toc(path: str | Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        head = f.read(_HEADER_BYTES)
        if len(head) < _HEADER_BYTES or head[:8] != NINFER_MAGIC:
            raise ValueError(f"{path}: not a NInfer v3 entry file")
        (json_bytes,) = struct.unpack("<Q", head[8:16])
        if not 0 < json_bytes <= _MAX_JSON_BYTES:
            raise ValueError(f"{path}: implausible table-of-contents size {json_bytes}")
        raw = f.read(json_bytes)
        if len(raw) != json_bytes:
            raise ValueError(f"{path}: truncated table of contents")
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
    # The n-gram (engram) table's rows are bound as `ngram/table`. A Qwen4 / Flash-Next model
    # declares the `ngram` component (its config) without that binding: the rows live in a
    # separate table artifact that ninfer-serve takes with --ngram-table.
    bindings = toc.get("bindings") or {}
    has_rows = isinstance(bindings, dict) and any(str(k).startswith("ngram/") for k in bindings)
    ngram_cfg_keys = [k for k in cfg if "ngram" in str(k).lower()]
    names_table = "text" in comps and not has_rows and ("ngram" in comps or bool(ngram_cfg_keys))
    return NinferArtifact(
        path=path,
        readable=True,
        components=keys,
        architecture=arch,
        model_type=str(cfg.get("model_type") or ""),
        name=str(meta.get("name") or "") if isinstance(meta, dict) else "",
        names_ngram_table=names_table,
        is_ngram_table="ngram" in comps and "text" not in comps and has_rows,
        proposal=str(proposal.get("domain") or "") if isinstance(proposal, dict) else "",
        moe=int(cfg.get("num_experts") or cfg.get("n_routed_experts") or 0) > 1,
        source="header",
    )


def _from_filename(path: str) -> NinferArtifact:
    stem = Path(path).stem
    if _NGRAM_TABLE_RE.search(stem) and not any(h.search(stem) for k, h in _NAME_COMPONENT_HINTS.items() if k != "mtp"):
        return NinferArtifact(path=path, readable=False, components=("ngram",), is_ngram_table=True, source="filename")
    comps = ["text"] + [k for k, rx in _NAME_COMPONENT_HINTS.items() if rx.search(stem)]
    fam = "qwen4" if re.search(r"qwen4|flash-?next", stem, re.I) else ""
    moe = fam == "qwen4" or bool(re.search(r"\bA\d+(\.\d+)?B\b|-a\d+b", stem, re.I))
    return NinferArtifact(path=path, readable=False, components=tuple(sorted(set(comps))),
                          model_type=fam, names_ngram_table=fam == "qwen4", moe=moe, source="filename")


def inspect_ninfer(path: str | Path) -> NinferArtifact:
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return NinferArtifact(path=str(p), readable=False, source="filename")
    key = (str(p), st.st_mtime, st.st_size)
    hit = _INFO_CACHE.get(key)
    if hit is not None:
        return hit
    try:
        info = _from_toc(str(p), read_ninfer_toc(p))
    except (OSError, ValueError, json.JSONDecodeError, struct.error) as exc:
        LOGGER.info("NInfer header unreadable for %s (%s); using the filename", p.name, exc)
        info = _from_filename(str(p))
    _INFO_CACHE[key] = info
    return info


def find_ngram_table(model_path: str | Path, candidates: list[str] | None = None) -> str:
    """The n-gram table beside a model that names one (same folder first, then candidates)."""
    p = Path(model_path)
    pool: list[Path] = []
    if p.parent.is_dir():
        pool += sorted(x for x in p.parent.glob("*.ninfer") if x != p)
    pool += [Path(c) for c in (candidates or []) if Path(c) != p]
    for cand in pool:
        if cand.is_file() and inspect_ninfer(cand).is_ngram_table:
            return str(cand)
    return ""


def ninfer_speculation_args(art: NinferArtifact, mode: str = "auto", draft_tokens: int = 0,
                            ngram_draft_tokens: int = -1, lookup_ngram: int = -1,
                            draft_model: str = "", concurrency: int = 1) -> tuple[list[str], dict[str, Any]]:
    """ninfer-serve speculation flags for an artifact.

    auto: Qwen4 / Flash-Next with one lane gets ninfer's own automatic drafting (MTP block,
    2 drafts on device experts / 3 on host, plus an 8-token context lookup) by passing no
    --spec: the measured best on an RTX 3090 for prose and prompt rewrites. Other families
    with an MTP component get --spec mtp --adaptive-mtp (3..N drafts); DFlash2-only
    artifacts get --spec dflash2 --draft-tokens 7 --lm-head-draft. Without heads: off.
    """
    mode = (mode or "auto").strip().lower()
    report: dict[str, Any] = {"mode": mode, "type": "none", "family": art.family}
    if mode not in NINFER_SPEC_MODES:
        mode = "auto"
    args: list[str] = []
    if mode == "off":
        report["type"] = "off"
        return ["--spec", "none"], report

    if mode == "auto":
        if art.family == "qwen4" and art.has("mtp") and concurrency <= 1:
            report.update(type="auto (MTP + context lookup)")
            return [], report
        if art.has("mtp"):
            mode = "adaptive-mtp"
        elif art.has("dflash2"):
            mode = "dflash2"
        elif art.has("dspark"):
            mode = "dspark"
        elif art.has("dflash"):
            mode = "dflash"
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
        if art.family == "qwen4":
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

    # n-gram copying rides along with any --spec (engine default 15 when --spec is set),
    # except Qwen4's DFlash2, which drafts with its drafter only and refuses the flag.
    if ngram_draft_tokens >= 0 and not (art.family == "qwen4" and mode == "dflash2"):
        args += ["--ngram-draft-tokens", str(max(0, min(63 if concurrency <= 1 else 15, ngram_draft_tokens)))]
    if lookup_ngram >= 0:
        args += ["--lookup-ngram", str(max(0, lookup_ngram))]
    report.update(type=mode, args=" ".join(args))
    return args, report
