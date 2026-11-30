from __future__ import annotations

from dataclasses import dataclass

import torch

from .common import pause_malloc_graph


# Rows the sampler denoises (they move between steps) vs. conditioning rows the
# H3 PackedLayout pins at a near-clean timestep (keyframes: cond / cond_audio,
# references: ref_img / ref_audio). Only denoised rows feed the drift decision;
# the residual itself always covers every row.
# A denoise mask further drops preserved rows (mask < PRESERVE_EPS) from the
# drift sample. The sampler re-injects them and the model pins them near the
# cond timestep, so they are treated like conditioning: carried, not gated.
DENOISED_KINDS = ("text", "audio", "video")
CONDITIONING_KINDS = ("cond", "cond_audio", "ref_img", "ref_audio")
KNOWN_KINDS = DENOISED_KINDS + CONDITIONING_KINDS
PRESERVE_EPS = 1e-3  # same cutoff MiniMaxH3Model uses for "fully generates"


def layout_problem(x, segments):
    """Why this packed layout cannot cache, or None.

    Accepts any contiguous cover of x's rows that holds exactly one non-empty
    text, audio and video segment plus any number of known conditioning
    segments. Unknown kinds are refused rather than guessed at.
    """
    if not segments:
        return "layout unavailable"
    kinds = [kind for _, _, kind in segments]
    unknown = sorted({k for k in kinds if k not in KNOWN_KINDS})
    if unknown:
        return "unknown segment kind " + ", ".join(map(str, unknown))
    for kind in DENOISED_KINDS:
        if kinds.count(kind) != 1:
            return f"layout needs exactly one {kind} segment"
    if segments[0][0] != 0 or segments[-1][1] != x.shape[0]:
        return "layout does not cover the sequence"
    if any(not 0 <= a < b for a, b, _ in segments):
        return "empty or inverted segment"
    if any(a[1] != b[0] for a, b in zip(segments, segments[1:])):
        return "layout is not contiguous"
    return None


def drift_segments(segments):
    """Denoised segments in layout order; fingerprints and guards use only these."""
    return tuple(s for s in segments if s[2] in DENOISED_KINDS)


@dataclass
class Entry:
    signature: tuple
    buffer: torch.Tensor
    anchor: tuple
    step: int = -1
    hits: int = 0
    valid: bool = False
    pre_middle: tuple = ()


def _weighted_rows(start, end, weights, device, limit=32):
    """Absolute row indices, stratified by mask strength. None if fully preserved.

    Quantiles follow row order, so a later temporal-guard chunk is still a
    contiguous token span. Duplicate indices are intentional: a row that holds
    most of the mask mass should dominate the mean.
    """
    n = end - start
    if weights.numel() != n:
        raise ValueError("CurveAttn Cache: denoise mask length")
    w = weights.detach().to(device="cpu", dtype=torch.float32).clamp(min=0)
    w = torch.where(w >= PRESERVE_EPS, w, torch.zeros_like(w))
    total, count = torch.stack((w.sum(), (w > 0).to(w.dtype).sum())).tolist()
    if count < 1 or total <= 0:
        return None
    take = min(limit, int(count))
    cdf = w.cumsum(0)
    targets = (torch.arange(take, dtype=torch.float32) + 0.5) * (total / take)
    local = torch.searchsorted(cdf, targets).clamp(max=n - 1)
    return (start + local).to(device=device, dtype=torch.long)


def fingerprint(x, segments, weights=None):
    weights = weights or {}
    result = []
    cols = torch.linspace(0, x.shape[1] - 1, min(32, x.shape[1]), device=x.device).long()
    for start, end, kind in segments:
        if end <= start:
            raise ValueError("CurveAttn Cache: empty cache segment")
        w = weights.get(kind)
        if w is None:
            rows = torch.linspace(start, end - 1, min(32, end - start), device=x.device).long()
        else:
            rows = _weighted_rows(start, end, w, x.device)
            if rows is None:
                result.append(x.detach().new_empty((0, int(cols.numel())), dtype=torch.float32))
                continue
        result.append(
            x.detach().index_select(0, rows).index_select(1, cols).to(dtype=torch.float32, copy=True))
    return tuple(result)


def _pair_drift_tensor(a, b):
    finite = torch.isfinite(a).all() & torch.isfinite(b).all()
    drift = (a - b).abs().mean() / b.abs().mean().clamp_min(1e-6)
    return torch.where(finite, drift, drift.new_full((), float("inf")))


def _drift_tensors(current, anchor):
    if not current or len(current) != len(anchor):
        return None
    values = []
    for a, b in zip(current, anchor):
        if a.numel() == 0 and b.numel() == 0:
            continue
        if a.shape != b.shape:
            return None
        values.append(_pair_drift_tensor(a, b))
    return values


def relative_drift(current, anchor):
    values = _drift_tensors(current, anchor)
    if values is None:
        return float("inf")
    if not values:
        return 0.0
    return float(torch.stack(values).amax().item())


def _segment_index(segments, kind):
    for i, (_, _, k) in enumerate(segments):
        if k == kind:
            return i
    return None


def modality_drift(current, anchor, segments, kind):
    """Relative drift for a single modality segment; inf if missing/mismatched.

    An empty sample is a fully preserved mask stream: nothing to guard.
    """
    idx = _segment_index(segments, kind)
    if idx is None or not current or not anchor or idx >= len(current) or idx >= len(anchor):
        return float("inf")
    if current[idx].numel() == 0 and anchor[idx].numel() == 0:
        return 0.0
    return relative_drift((current[idx],), (anchor[idx],))


def _temporal_video_drift_tensors(current, anchor, segments, chunks=4):
    idx = _segment_index(segments, "video")
    if idx is None or not current or not anchor or idx >= len(current) or idx >= len(anchor):
        return None
    a, b = current[idx], anchor[idx]
    if a.numel() == 0 and b.numel() == 0:
        return []
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] < 1:
        return None
    n = a.shape[0]
    parts = max(1, min(int(chunks), n))
    drifts = []
    for i in range(parts):
        lo = i * n // parts
        hi = (i + 1) * n // parts
        if hi <= lo:
            continue
        drifts.append(_pair_drift_tensor(a[lo:hi], b[lo:hi]))
    return drifts if drifts else None


def temporal_video_drift(current, anchor, segments, chunks=4):
    """Max relative drift across subsampled row-groups inside the video segment.

    FirstBlockCache-style local motion gate: a quiet global mean can hide a
    hot frame cluster; take the worst chunk drift instead.
    """
    drifts = _temporal_video_drift_tensors(current, anchor, segments, chunks=chunks)
    if drifts is None:
        return float("inf")
    if not drifts:
        return 0.0
    return float(torch.stack(drifts).amax().item())


def format_cache_report(cache, **meta) -> str:
    """One-line end-of-run cache telemetry for logs and tests."""
    span = meta.get("span", getattr(cache, "span", "middle"))
    mode = meta.get("mode", getattr(cache, "mode", "fingerprint"))
    start = meta.get("start_percent", getattr(cache, "start_percent", 0.2))
    end = meta.get("end_percent", getattr(cache, "end_percent", 0.8))
    max_drift = getattr(cache, "max_drift", float("nan"))
    if max_drift != max_drift:  # NaN
        drift_s = "n/a"
    elif max_drift == float("inf"):
        drift_s = "inf"
    else:
        drift_s = f"{max_drift:.4g}"
    return (
        f"CurveAttn cache: hits={cache.hits} refreshes={cache.refreshes} "
        f"bypasses={cache.bypasses} budget_bypasses={cache.budget_bypasses} "
        f"substeps={getattr(cache, 'substeps', 0)} "
        f"bytes={cache.bytes} span={span} mode={mode} "
        f"start={float(start):.2f} end={float(end):.2f} max_drift={drift_s}"
    )


class MiddleCache:
    def __init__(self, threshold=.01, max_hits=1, max_bytes=1024 * 1024 * 1024,
                 span="middle", start_percent=.2, end_percent=.8, min_steps=6,
                 temporal_guard=False, audio_guard=False, mode="fingerprint"):
        self.threshold = threshold
        self.max_hits = max_hits
        self.max_bytes = max_bytes
        if span not in ("middle", "whole"):
            raise ValueError("CurveAttn Cache: invalid cache span")
        if mode not in ("fingerprint", "first_block"):
            raise ValueError("CurveAttn Cache: invalid cache mode")
        self.span = span
        self.start_percent = float(start_percent)
        self.end_percent = float(end_percent)
        self.min_steps = int(min_steps)
        self.temporal_guard = bool(temporal_guard)
        self.audio_guard = bool(audio_guard)
        self.mode = mode
        self.entries = {}
        self.active = None
        self._pre_block0 = ()
        self.hits = self.refreshes = self.bypasses = 0
        self.budget_bypasses = 0
        self.substeps = 0
        self.last_bypass = None
        self.required_entry_bytes = 0
        self.max_drift = float("nan")

    @property
    def bytes(self):
        return sum(e.buffer.numel() * e.buffer.element_size()
                   for e in self.entries.values())

    def clear(self):
        self.active = None
        self._pre_block0 = ()
        self.entries.clear()

    def _first_block_sample(self, current, meta):
        """Block-0 residual delta ``fp(x_1) - fp(x_0)`` when available, else ``current``."""
        pre0 = self._pre_block0
        self._pre_block0 = ()
        if (self.mode != "first_block" or self.span != "middle" or not pre0
                or meta.get("drift_weights") is not None or len(pre0) != len(current)):
            return current
        if any(cur.shape != p0.shape for cur, p0 in zip(current, pre0)):
            return current
        return tuple(cur - p0 for cur, p0 in zip(current, pre0))

    def _decision_drift(self, current, entry, segments):
        """Return (may_use_drift, drift) using mode + optional guards in one host read."""
        if self.mode == "first_block":
            # Residual-input delta gating at span begin (post edge block 0 for
            # middle; pre-all for whole). Not a full FBC block-0 replace patch.
            anchor = entry.pre_middle or entry.anchor
        else:
            anchor = entry.anchor
        values = _drift_tensors(current, anchor)
        if values is None:
            return not self.audio_guard, float("inf")
        if self.temporal_guard:
            t_values = _temporal_video_drift_tensors(current, anchor, segments)
            if t_values is None:
                return not self.audio_guard, float("inf")
            values.extend(t_values)
        audio_t = None
        if self.audio_guard:
            idx = _segment_index(segments, "audio")
            if idx is None or idx >= len(current) or idx >= len(anchor):
                return False, float("inf")
            ca, aa = current[idx], anchor[idx]
            if ca.shape != aa.shape:
                return False, float("inf")
            if ca.numel() > 0 or aa.numel() > 0:
                audio_t = _pair_drift_tensor(ca, aa)
        if not values:
            return True, 0.0
        drift = float(torch.stack(values).amax().item())
        if audio_t is not None and drift >= self.threshold:
            audio = float(audio_t.item())
            if audio >= self.threshold:
                return False, max(drift, audio)
        return True, drift

    def _ineligible(self, x, segments, meta):
        if not meta.get("eligible", False):
            return meta.get("reason") or "ineligible step"
        if self.threshold <= 0 or self.max_bytes <= 0:
            return "threshold or budget is 0"
        if x.ndim != 2 or x.shape[1] == 0:
            return "unexpected hidden-state shape"
        if x.requires_grad or torch.is_grad_enabled():
            return "inference only"
        return layout_problem(x, segments)

    def _begin(self, args, meta):
        self.active = None
        if meta.get("substep") and meta.get("eligible", False):
            # Intermediate stage of a multi-stage sampler (heun-style midpoints,
            # dpmpp_2s, res_2s, ...): compute fully and leave the store alone.
            # Refreshing here would anchor the next step to a predictor state;
            # hitting would spend max_hits on an evaluation that is not a step.
            self.substeps += 1
            return
        x = args["img"]
        layout = args.get("layout")
        segments = tuple(getattr(layout, "segments", ()))
        problem = self._ineligible(x, segments, meta)
        if problem is not None:
            self.clear()
            self.bypasses += 1
            self.last_bypass = problem
            return
        denoised = drift_segments(segments)
        key = meta["key"]
        step, total = meta["step"], meta["total"]
        signature = (tuple(x.shape), x.dtype, x.device, segments, meta["policy"])
        entry = self.entries.get(key)
        if entry is not None and entry.signature != signature:
            del self.entries[key]
            entry = None
        if entry is None:
            needed = x.numel() * x.element_size()
            self.required_entry_bytes = max(self.required_entry_bytes, needed)
            if len(self.entries) >= 2 or self.bytes + needed > self.max_bytes:
                self.bypasses += 1
                self.budget_bypasses += 1
                return
            entry = Entry(signature, torch.empty_like(x), ())
            self.entries[key] = entry
        current = fingerprint(x, denoised, meta.get("drift_weights"))
        pre_middle = self._first_block_sample(current, meta) if self.mode == "first_block" else current
        sample = pre_middle if self.mode == "first_block" else current
        progress = step / (total - 1) if total > 1 else 0.
        min_steps = int(meta.get("min_steps", self.min_steps))
        start_p = float(meta.get("start_percent", self.start_percent))
        end_p = float(meta.get("end_percent", self.end_percent))
        may_hit = (entry.valid and total >= min_steps and step == entry.step + 1
                   and not meta["dense"] and start_p <= progress <= end_p
                   and entry.hits < self.max_hits)
        if may_hit:
            ok, drift = self._decision_drift(sample, entry, denoised)
            if drift == drift:  # not NaN
                prev = self.max_drift
                self.max_drift = drift if prev != prev else max(prev, drift)
        else:
            ok, drift = False, float("inf")
        if may_hit and ok and drift < self.threshold:
            entry.step = step
            entry.hits += 1
            self.hits += 1
            self.active = ("hit", entry)
        else:
            entry.valid = False
            entry.buffer.copy_(x)
            entry.anchor = current
            entry.pre_middle = pre_middle
            entry.step = step
            entry.hits = 0
            self.active = ("refresh", entry)

    def call(self, index, count, args, extra, meta, run_block):
        if index == 0:
            self.active = None
            self._pre_block0 = ()
            if self.mode == "first_block" and self.span == "middle" and count >= 3:
                x0 = args.get("img")
                segs0 = tuple(getattr(args.get("layout"), "segments", ()))
                if (isinstance(x0, torch.Tensor) and x0.ndim == 2 and x0.shape[1] > 0
                        and layout_problem(x0, segs0) is None):
                    with pause_malloc_graph():
                        self._pre_block0 = fingerprint(x0, drift_segments(segs0))
        if count < 3:
            return run_block(args, extra)
        first, last = (0, count - 1) if self.span == "whole" else (1, count - 2)
        try:
            if index == first:
                # meta may be a callable so it is computed lazily, at the
                # first span block, after every step wrapper has published.
                with pause_malloc_graph():
                    self._begin(args, meta() if callable(meta) else meta)
            if first <= index <= last and self.active is not None:
                mode, entry = self.active
                if mode == "hit":
                    if index == first:
                        args["img"].add_(entry.buffer)
                    result = {"img": args["img"]}
                else:
                    result = run_block(args, extra)
                    if index == last:
                        torch.sub(result["img"], entry.buffer, out=entry.buffer)
                        entry.valid = True
                        self.refreshes += 1
                if index == last:
                    self.active = None
                return result
            return run_block(args, extra)
        except BaseException:
            self.clear()
            raise
