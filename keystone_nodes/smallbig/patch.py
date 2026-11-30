"""SmallBig Attention — Turbo-first Kitchen Sol for MiniMax-H3.

Correctness path (Turbo, default): matches PlagueKind H3 SLA Kitchen turbo —
protect off, fixed top-k (``topk_ratio = 1 - sparsity``), ``tail=False``,
``sink_blocks=[0,0]``, ``sink_q=[0,0]``. No Sol-adaptive tau. No forced dense.

Speed edge (unique vs PlagueKind): when protect is Off and ``stream_qkv`` is
True, DiT blocks stream QKV through ``sol_attn_chunked`` with the *same*
uniform top-k routing. Chunked unavailable/fails → fall back to full
``sol_attn`` override (PlagueKind-equivalent).

Protected path: language (+ optional refs) and audio ranges are gathered,
K/V are permuted so the protected set is contiguous at the front, then
``sol_attn`` runs with ``sink_blocks=[0, n)``. Chunked is never used here —
Kitchen cannot express multi-span sinks without packing, and packing inside
the producer is unsafe.
"""
from __future__ import annotations

import importlib
import logging
import threading

import torch

log = logging.getLogger("Keystone.smallbig")

HEAD_DIM = 128
BLOCK_SIZE = 64  # comfy_kitchen sol_attn hardcodes 64
OK_DTYPES = (torch.bfloat16, torch.float16)
CALLBACK_KEY = "h3_smallbig_attention"
WRAPPER_KEY = "h3_smallbig_state"
PRODUCER_CHUNK = 8192

PROFILE_TURBO = "Turbo"
PROFILE_PROTECTED = "Protected"
PROFILES = (PROFILE_TURBO, PROFILE_PROTECTED)

PROTECT_OFF = "Off"
PROTECT_LANG_AUDIO = "Lang + audio"
PROTECT_FULL = "Full"
PROTECT_MODES = (PROTECT_OFF, PROTECT_LANG_AUDIO, PROTECT_FULL)

_AUDIO_KINDS = frozenset({
    "audio", "speech", "target_audio", "ref_audio", "cond_audio",
})
_REF_KINDS = frozenset({"cond", "ref_img", "ref_video", "video_ref"})

BACKEND_CANDIDATES = {
    "pytorch": (("comfy.ldm.modules.attention", "attention_pytorch"),),
    "comfy_kitchen": (
        ("comfy.ldm.modules.attention", "attention_comfy_kitchen_int8"),
        ("comfy.ldm.modules.attention", "attention_ck"),
    ),
}
DENSE_BACKENDS = ("comfy_kitchen", "pytorch", "auto")
_backend_cache: dict = {}

_compiler_tls = threading.local()
_compiler_lock = threading.Lock()
_compiler_holders = 0
_compiler_orig = None


# ---------------------------------------------------------------------------
# AIMDO malloc-graph bypass (same idea as other H3 Kitchen patches)
# ---------------------------------------------------------------------------

def _malloc_graph_enabled_with_bypass(device):
    if getattr(_compiler_tls, "count", 0) > 0:
        return False
    orig = _compiler_orig
    return False if orig is None else orig(device)


def acquire_compiler_bypass():
    global _compiler_holders, _compiler_orig
    _compiler_tls.count = getattr(_compiler_tls, "count", 0) + 1
    with _compiler_lock:
        _compiler_holders += 1
        if _compiler_holders == 1:
            try:
                import comfy.model_prefetch as model_prefetch
            except ImportError:
                return
            _compiler_orig = model_prefetch.malloc_graph_enabled
            model_prefetch.malloc_graph_enabled = _malloc_graph_enabled_with_bypass


def release_compiler_bypass():
    global _compiler_holders, _compiler_orig
    _compiler_tls.count = max(0, getattr(_compiler_tls, "count", 0) - 1)
    with _compiler_lock:
        if _compiler_holders <= 0:
            return
        _compiler_holders -= 1
        if _compiler_holders == 0:
            try:
                import comfy.model_prefetch as model_prefetch
            except ImportError:
                _compiler_orig = None
                return
            if (
                _compiler_orig is not None
                and model_prefetch.malloc_graph_enabled is _malloc_graph_enabled_with_bypass
            ):
                model_prefetch.malloc_graph_enabled = _compiler_orig
            _compiler_orig = None


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def parse_dense_steps(spec):
    steps = set()
    if not spec:
        return frozenset()
    for token in str(spec).split(","):
        token = token.strip()
        if not token:
            continue
        try:
            if "-" in token[1:]:
                a, b = token.split("-", 1)
                start, end = int(a), int(b)
                steps.update(range(min(start, end), max(start, end) + 1))
            else:
                steps.add(int(token))
        except ValueError:
            log.warning("SmallBig Attention: ignoring dense_steps token %r", token)
    return frozenset(steps)


def resolve_protect(profile, protect):
    """Turbo profile forces Off (PlagueKind Kitchen turbo parity)."""
    profile = str(profile or PROFILE_TURBO)
    if profile == PROFILE_TURBO:
        return PROTECT_OFF
    protect = str(protect or PROTECT_LANG_AUDIO)
    if protect not in PROTECT_MODES:
        return PROTECT_LANG_AUDIO
    if protect == PROTECT_OFF:
        # Protected profile with Off is pointless; upgrade to Lang+audio.
        return PROTECT_LANG_AUDIO
    return protect


def resolve_dense_backend(name):
    if name in (None, "auto"):
        return None
    if name in _backend_cache:
        return _backend_cache[name]
    fn = None
    for module_name, attr in BACKEND_CANDIDATES.get(name, ()):
        try:
            module = importlib.import_module(module_name)
            fn = getattr(module, attr, None)
            if fn is not None:
                break
        except Exception:
            continue
    if fn is None:
        log.warning("SmallBig Attention: could not resolve dense_backend=%r", name)
    _backend_cache[name] = fn
    return fn


def _sol_available(device):
    try:
        import comfy_kitchen as ck
        if hasattr(ck, "sol_attn_is_available"):
            return bool(ck.sol_attn_is_available(device))
        return True
    except Exception:
        return False


def _maybe_contiguous(t):
    return t if t.is_contiguous() else t.contiguous()


def _set_fp16_accum(enabled):
    backend = torch.backends.cuda.matmul
    for attr in (
        "allow_fp16_reduced_precision_reduction",
        "allow_bf16_reduced_precision_reduction",
    ):
        if hasattr(backend, attr):
            setattr(backend, attr, enabled)


def _call_next_wrapper(executor, *args, **kwargs):
    if not isinstance(executor, type) and callable(executor):
        return executor(*args, **kwargs)
    return executor.original(*args, **kwargs)


# ---------------------------------------------------------------------------
# Layout → protected token / block sets (PlagueKind Kitchen packing semantics)
# ---------------------------------------------------------------------------

def _language_ranges(start, stop, tags):
    """Language spans; missing tags → whole text segment (PlagueKind fallback)."""
    if tags is None:
        return ((int(start), int(stop)),)
    try:
        seq = tags.view(-1).tolist() if hasattr(tags, "view") else list(tags)
    except TypeError:
        return ((int(start), int(stop)),)
    width = int(stop) - int(start)
    if len(seq) != width:
        return ((int(start), int(stop)),)
    out = []
    run = None
    for i in range(width):
        try:
            is_lang = int(seq[i]) == 1
        except (TypeError, ValueError):
            return ((int(start), int(stop)),)
        if is_lang:
            if run is None:
                run = i
        elif run is not None:
            out.append((int(start) + run, int(start) + i))
            run = None
    if run is not None:
        out.append((int(start) + run, int(stop)))
    return tuple(out) if out else ((int(start), int(stop)),)


def collect_protect_ranges(layout, tags=None, protect=PROTECT_LANG_AUDIO):
    """Return half-open token ranges that must be exact sinks.

    Lang + audio: language tokens + audio/ref_audio (PlagueKind protect_audio).
    Full: also visual reference / cond / ref_img / ref_video (Heavy Enforcement).
    """
    protect = str(protect or PROTECT_LANG_AUDIO)
    if protect == PROTECT_OFF or layout is None:
        return ()
    ranges = []
    for item in getattr(layout, "segments", ()) or ():
        if len(item) != 3:
            continue
        start, stop, kind = item
        start, stop = int(start), int(stop)
        if stop <= start:
            continue
        if kind == "text":
            ranges.extend(_language_ranges(start, stop, tags))
        elif kind in _AUDIO_KINDS:
            ranges.append((start, stop))
        elif protect == PROTECT_FULL and kind in _REF_KINDS:
            ranges.append((start, stop))
    return tuple(ranges)


def protected_block_indices(token_ranges, tokens, block_size=BLOCK_SIZE):
    """Sorted unique key-block indices covering ``token_ranges``."""
    nk = (int(tokens) + block_size - 1) // block_size
    protected = set()
    for start, stop in token_ranges or ():
        first = max(0, int(start) // block_size)
        last = min(nk, (int(stop) + block_size - 1) // block_size)
        protected.update(range(first, last))
    return sorted(protected)


def _perm_index(protected_blocks, tokens, device, block_size=BLOCK_SIZE):
    nk = (tokens + block_size - 1) // block_size
    prot_set = set(protected_blocks)
    order = list(protected_blocks) + [b for b in range(nk) if b not in prot_set]
    parts = [
        torch.arange(
            b * block_size,
            min(tokens, (b + 1) * block_size),
            device=device,
            dtype=torch.int64,
        )
        for b in order
    ]
    return torch.cat(parts) if parts else torch.empty(0, device=device, dtype=torch.int64)


def pack_kv_protected(ks, vs, protected_blocks, tokens):
    """Permute K/V so protected blocks are contiguous at the front.

    Returns ``(ks, vs, sink_blocks)`` where ``sink_blocks = [0, n)`` or ``[0,0]``.
    Attention is invariant to key/value order, so the output needs no un-permute.
    """
    if not protected_blocks:
        return ks, vs, [0, 0]
    nk = (tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
    if len(protected_blocks) == nk:
        return ks, vs, [0, nk]
    # Already a pure prefix — no permute needed.
    if protected_blocks == list(range(len(protected_blocks))):
        return ks, vs, [0, len(protected_blocks)]
    idx = _perm_index(protected_blocks, tokens, ks.device)
    return ks.index_select(1, idx), vs.index_select(1, idx), [0, len(protected_blocks)]


def kitchen_route_kwargs(state, tokens=None, scale=None, protected_blocks=None):
    """Build sol_attn / sol_attn_chunked kwargs for the active profile.

    Turbo / protect Off: empty sinks, fixed top-k, tail False (PlagueKind Kitchen turbo).
    Protected: sinks expressed as a packed prefix ``[0, n)``; caller must pack K/V.
    """
    topk = float(state.topk_ratio)
    n_sink = len(protected_blocks or ())
    if state.protect == PROTECT_OFF or n_sink == 0:
        sink_blocks = [0, 0]
    else:
        sink_blocks = [0, n_sink]
    kw = dict(
        tau=0.0,
        topk_ratio=topk,
        sink_blocks=sink_blocks,
        sink_q=[0, 0],
        tail=False,
        token_aug=0,
    )
    if scale is not None:
        kw["scale"] = scale
    return kw


# ---------------------------------------------------------------------------
# Runtime state
# ---------------------------------------------------------------------------

class RuntimeState:
    def __init__(
        self,
        profile,
        sparsity_ratio,
        min_seq_len,
        dense_steps,
        dense_last_steps,
        protect,
        dense_fn,
        stream_qkv,
        disable_fp16_accum,
        producer_chunk=PRODUCER_CHUNK,
    ):
        self.profile = str(profile or PROFILE_TURBO)
        self.sparsity_ratio = float(sparsity_ratio)
        self.topk_ratio = max(1.0 - float(sparsity_ratio), 1e-6)
        self.min_seq_len = int(min_seq_len)
        self.dense_steps = parse_dense_steps(dense_steps)
        self.dense_last_steps = int(dense_last_steps)
        self.protect = resolve_protect(self.profile, protect)
        self.dense_fn = dense_fn
        self.stream_qkv = bool(stream_qkv) and self.protect == PROTECT_OFF
        self.disable_fp16_accum = bool(disable_fp16_accum)
        self.producer_chunk = max(64, int(producer_chunk))
        self.installed = set()
        self._compiler_held = False
        self._fp16_saved = None
        self.chunked_failed = False
        self.reset()

    def reset(self):
        self.current_step = -1
        self.last_sigma = None
        self.total_steps = -1
        self._last_sigmas = None
        self.logged = set()
        self.qnorm = None
        self.layout = None
        self.text_token_tags = None
        self.protect_ranges = ()
        self.force_dense_flag = False

    def log_once(self, key, message):
        if key not in self.logged:
            self.logged.add(key)
            log.info("SmallBig Attention: %s", message)

    def warn_once(self, key, message):
        if key not in self.logged:
            self.logged.add(key)
            log.warning("SmallBig Attention: %s", message)

    def ensure_compiler_bypass(self):
        if not self._compiler_held:
            acquire_compiler_bypass()
            self._compiler_held = True

    def update_step(self, transformer_options):
        sigmas = transformer_options.get("sigmas")
        sample_sigmas = transformer_options.get("sample_sigmas")
        if sample_sigmas is not None and sigmas is not None:
            try:
                schedule = sample_sigmas.reshape(-1)
                current = sigmas.reshape(-1)[0].to(
                    device=schedule.device, dtype=schedule.dtype,
                )
                if schedule.numel() >= 2:
                    self.total_steps = int(schedule.numel()) - 1
                    self.current_step = int(
                        torch.argmin(torch.abs(schedule[:-1] - current)).item()
                    )
                    self.last_sigma = float(current)
                    self._last_sigmas = sigmas
                    return
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass
        if sigmas is not None and self._last_sigmas is not sigmas:
            self._last_sigmas = sigmas
            sigma = float(
                sigmas.reshape(-1)[0] if hasattr(sigmas, "reshape") else sigmas[0]
            )
            if self.last_sigma != sigma:
                self.last_sigma = sigma
                self.current_step += 1
        if sample_sigmas is not None and self.total_steps == -1:
            try:
                self.total_steps = len(sample_sigmas) - 1
            except TypeError:
                pass

    def force_dense(self, tokens):
        if tokens < self.min_seq_len:
            return f"{tokens} tokens < min_seq_len {self.min_seq_len}"
        if self.force_dense_flag:
            return "dense schedule"
        if self.current_step in self.dense_steps:
            return f"step {self.current_step} in dense_steps"
        if self.total_steps > 0 and self.dense_last_steps > 0:
            if self.current_step >= self.total_steps - self.dense_last_steps:
                return f"step {self.current_step} in dense_last_steps"
        return None

    def refresh_protect_from_layout(self, layout=None, tags=None):
        if layout is not None:
            self.layout = layout
        if tags is not None:
            self.text_token_tags = tags
        if self.protect == PROTECT_OFF:
            self.protect_ranges = ()
            return
        lay = self.layout
        if lay is None:
            self.protect_ranges = ()
            return
        use_tags = self.text_token_tags
        if use_tags is None:
            use_tags = getattr(lay, "text_token_tags", None) or getattr(
                lay, "token_tags", None,
            )
        self.protect_ranges = collect_protect_ranges(lay, use_tags, self.protect)


# ---------------------------------------------------------------------------
# Kitchen sol_attn call (override path)
# ---------------------------------------------------------------------------

def _sol_attn_call(ck, qs, ks, vs, kw):
    try:
        return ck.sol_attn(qs, ks, vs, **kw)
    except TypeError:
        # Older kitchen without tail=
        slim = {k: v for k, v in kw.items() if k != "tail"}
        return ck.sol_attn(qs, ks, vs, **slim)


def _kitchen_sol_override(state, qs, ks, vs, out_dtype, b, heads, dim_head,
                          skip_output_reshape, scale=None):
    import comfy_kitchen as ck

    if qs.dtype != torch.bfloat16:
        qs = qs.to(torch.bfloat16)
        ks = ks.to(torch.bfloat16)
        vs = vs.to(torch.bfloat16)

    tokens = qs.shape[1]
    blocks = protected_block_indices(state.protect_ranges, tokens) if state.protect != PROTECT_OFF else []
    if blocks:
        ks, vs, _sink = pack_kv_protected(ks, vs, blocks, tokens)
        protected_for_route = blocks
    else:
        protected_for_route = []

    kw = kitchen_route_kwargs(
        state, tokens=tokens, scale=scale, protected_blocks=protected_for_route,
    )
    # After packing, sinks are always a prefix [0, n).
    if protected_for_route:
        kw["sink_blocks"] = [0, len(protected_for_route)]

    out = _sol_attn_call(
        ck,
        _maybe_contiguous(qs),
        _maybe_contiguous(ks),
        _maybe_contiguous(vs),
        kw,
    ).to(out_dtype)

    state.log_once(
        ("sol", tokens, state.protect),
        f"sol_attn S={tokens} profile={state.profile} protect={state.protect} "
        f"topk={state.topk_ratio:.4f} tail=False sinks={kw['sink_blocks']}",
    )
    if skip_output_reshape:
        return out.transpose(1, 2)
    return out.reshape(b, -1, heads * dim_head)


def make_attention_override(state: RuntimeState, previous=None):
    def override(func, q, k, v, heads, mask=None, attn_precision=None,
                 skip_reshape=False, skip_output_reshape=False, **kwargs):
        transformer_options = kwargs.get("transformer_options") or {}
        state.update_step(transformer_options)

        # Prefer layout already injected by the diffusion wrapper / block patch.
        layout = transformer_options.get("minimax_h3_layout") or state.layout
        tags = transformer_options.get("text_token_tags") or state.text_token_tags
        if layout is not None:
            state.refresh_protect_from_layout(layout, tags)

        def dense():
            kw = dict(
                mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                skip_output_reshape=skip_output_reshape, **kwargs,
            )
            if previous is not None:
                return previous(func, q, k, v, heads, **kw)
            if state.dense_fn is not None:
                return state.dense_fn(q, k, v, heads, **kw)
            return func(q, k, v, heads, **kw)

        if mask is not None:
            return dense()
        tokens = q.shape[2] if skip_reshape else q.shape[1]
        reason = state.force_dense(tokens)
        if reason is not None:
            state.log_once(("dense", tokens, reason), f"dense ({tokens}): {reason}")
            return dense()
        if not torch.is_tensor(q) or q.dtype not in OK_DTYPES:
            return dense()
        if q.device.type != "cuda":
            return dense()

        if skip_reshape:
            b, _, _, dim_head = q.shape
            # H3 already has BSHD layout after transpose; avoid redundant copies.
            qs = q.transpose(1, 2)
            ks = k.transpose(1, 2)
            vs = v.transpose(1, 2)
            if not qs.is_contiguous():
                qs, ks, vs = qs.contiguous(), ks.contiguous(), vs.contiguous()
        else:
            b, _, dim_head = q.shape
            dim_head //= heads
            qs = q.view(b, -1, heads, dim_head)
            ks = k.view(b, -1, heads, dim_head)
            vs = v.view(b, -1, heads, dim_head)
            if not qs.is_contiguous():
                qs, ks, vs = qs.contiguous(), ks.contiguous(), vs.contiguous()

        if dim_head != HEAD_DIM or qs.shape != ks.shape or qs.shape != vs.shape:
            return dense()

        state.log_once(
            "first_sparse",
            f"first sparse step={state.current_step} profile={state.profile} "
            f"topk={state.topk_ratio:.4f} tau=0.00 tail=False protect={state.protect}",
        )
        try:
            return _kitchen_sol_override(
                state, qs, ks, vs, q.dtype, b, heads, dim_head,
                skip_output_reshape, kwargs.get("scale"),
            )
        except (NotImplementedError, RuntimeError, TypeError, ValueError) as exc:
            state.warn_once("sparse_fail", f"sparse failed ({exc}); dense fallback")
            return dense()

    override._h3_smallbig_previous = previous
    return override


def install_override(state: RuntimeState, transformer_options):
    current = transformer_options.get("optimized_attention_override")
    if current in state.installed:
        return
    override = make_attention_override(state, current)
    state.installed.add(override)
    transformer_options["optimized_attention_override"] = override


# ---------------------------------------------------------------------------
# stream_qkv — chunked producer (Turbo / protect Off only)
# ---------------------------------------------------------------------------

def h3_stream_eligible(attn, x, rope_freqs, state: RuntimeState):
    if not state.stream_qkv or state.chunked_failed:
        return False
    if rope_freqs is None or x.device.type != "cuda":
        return False
    if x.dtype != torch.bfloat16:
        return False
    if getattr(attn, "head_dim", None) != HEAD_DIM:
        return False
    if not _sol_available(x.device):
        return False
    if state.force_dense(x.shape[0]) is not None:
        return False
    return True


def h3_stream_chunked(attn, x, rope_freqs, transformer_options, state: RuntimeState):
    """Uniform top-k Kitchen chunked path — same routing as Turbo override."""
    import comfy_kitchen as ck
    try:
        import comfy.model_management as model_management
    except ImportError:
        model_management = None

    n_tokens = x.shape[0]
    heads, head_dim = attn.heads, attn.head_dim
    state.log_once(
        "first_sparse",
        f"first sparse step={state.current_step} profile={state.profile} "
        f"topk={state.topk_ratio:.4f} tau=0.00 tail=False protect={state.protect}",
    )

    if state.qnorm is None or state.qnorm[0].device != x.device:
        if model_management is not None:
            state.qnorm = (
                model_management.cast_to(attn.q_norm.weight, device=x.device),
                model_management.cast_to(attn.k_norm.weight, device=x.device),
            )
        else:
            state.qnorm = (
                attn.q_norm.weight.to(device=x.device),
                attn.k_norm.weight.to(device=x.device),
            )
    qw, kw_w = state.qnorm
    route = kitchen_route_kwargs(state, tokens=n_tokens, protected_blocks=[])
    chunk = state.producer_chunk

    def chunks():
        for i in range(0, n_tokens, chunk):
            yield attn.qkv_proj(x[i:i + chunk])

    # No stats pooling in v1 — correctness over lag-1 reuse races.
    chunked_kw = dict(
        kmean=None,
        vscale=None,
        tau=0.0,
        topk_ratio=route["topk_ratio"],
        sink_blocks=[0, 0],
        sink_q=[0, 0],
        rope_eps=attn.q_norm.eps,
        token_aug=0,
        tail=False,
    )
    try:
        out, _kmean, _vscale = ck.sol_attn_chunked(
            chunks, n_tokens, heads, rope_freqs, (qw, kw_w), **chunked_kw,
        )
    except TypeError:
        chunked_kw.pop("tail", None)
        out, _kmean, _vscale = ck.sol_attn_chunked(
            chunks, n_tokens, heads, rope_freqs, (qw, kw_w), **chunked_kw,
        )

    state.log_once(
        ("producer", n_tokens),
        f"stream_qkv S={n_tokens} topk={state.topk_ratio:.4f} "
        f"sinks=[0,0] chunk={chunk} tail=False",
    )
    return attn.out_proj(out.view(n_tokens, heads * head_dim))


def make_h3_block_patch(block, block_index, state: RuntimeState, previous=None):
    def attention(h, rope_freqs=None, transformer_options=None):
        transformer_options = transformer_options or {}
        if not h3_stream_eligible(block.attn, h, rope_freqs, state):
            return block.attn(
                h, rope_freqs=rope_freqs, transformer_options=transformer_options,
            )
        state.ensure_compiler_bypass()
        try:
            return h3_stream_chunked(
                block.attn, h, rope_freqs, transformer_options, state,
            )
        except (NotImplementedError, TypeError, ValueError, RuntimeError) as exc:
            state.chunked_failed = True
            state.warn_once(
                ("producer_fail", block_index),
                f"sol_attn_chunked failed ({exc}); falling back to sol_attn override",
            )
            opts = dict(transformer_options)
            current = opts.get("optimized_attention_override")
            prev = getattr(current, "_h3_smallbig_previous", None)
            if prev is not None:
                # Keep our override (not previous) — we want sol_attn, not skip.
                pass
            return block.attn(h, rope_freqs=rope_freqs, transformer_options=opts)

    def block_patch(args, extra):
        original_block = extra["original_block"]

        def continue_block(block_args):
            if previous is not None:
                return previous(block_args, extra)
            return original_block(block_args)

        opts = args.get("transformer_options") or {}
        state.update_step(opts)
        layout = args.get("layout")
        if layout is not None:
            opts = dict(opts)
            opts["minimax_h3_layout"] = layout
            tags = getattr(layout, "text_token_tags", None) or getattr(
                layout, "token_tags", None,
            )
            if tags is not None:
                opts["text_token_tags"] = tags
            state.refresh_protect_from_layout(layout, tags)
            patched_opts = dict(args)
            patched_opts["transformer_options"] = opts
            args = patched_opts

        image = args.get("img")
        if (
            state.stream_qkv
            and torch.is_tensor(image)
            and image.ndim == 2
            and h3_stream_eligible(block.attn, image, args.get("rope_freqs"), state)
        ):
            patched = dict(args)
            patched["attention"] = attention
            return continue_block(patched)
        return continue_block(args)

    return block_patch


# ---------------------------------------------------------------------------
# Diffusion wrapper — dense schedule + layout injection (PlagueKind-style)
# ---------------------------------------------------------------------------

def _make_wrapper(state: RuntimeState):
    def wrapper(executor, x, timestep, context, transformer_options={},
                minimax_payload=None, **kwargs):
        to = transformer_options
        state.update_step(to)

        if state.disable_fp16_accum:
            if state._fp16_saved is None:
                backend = torch.backends.cuda.matmul
                state._fp16_saved = (
                    getattr(backend, "allow_fp16_reduced_precision_reduction", None),
                    getattr(backend, "allow_bf16_reduced_precision_reduction", None),
                )
            _set_fp16_accum(False)

        layout = None
        tags = None
        if minimax_payload is not None:
            layout = minimax_payload.get("layout")
            tags = minimax_payload.get("text_token_tags")
            if layout is not None:
                to["minimax_h3_layout"] = layout
            if tags is not None:
                to["text_token_tags"] = tags
            state.refresh_protect_from_layout(layout, tags)

        step0 = state.current_step
        state.force_dense_flag = bool(
            (state.dense_last_steps > 0
             and state.total_steps > 0
             and step0 >= state.total_steps - state.dense_last_steps)
            or step0 in state.dense_steps
        )

        if minimax_payload is not None:
            kwargs["minimax_payload"] = minimax_payload
        return _call_next_wrapper(
            executor, x, timestep, context,
            transformer_options=transformer_options, **kwargs,
        )

    return wrapper


# ---------------------------------------------------------------------------
# Public patch entry
# ---------------------------------------------------------------------------

def patch_h3_smallbig_attention(
    model,
    *,
    profile=PROFILE_TURBO,
    sparsity_ratio=0.85,
    min_seq_len=12228,
    dense_last_steps=0,
    dense_steps="",
    protect=PROTECT_OFF,
    stream_qkv=True,
    dense_backend="comfy_kitchen",
    disable_fp16_accum=True,
    producer_chunk=PRODUCER_CHUNK,
    **_ignored,
):
    """Clone ``model`` and install SmallBig Kitchen sparse attention."""
    profile = str(profile or PROFILE_TURBO)
    protect = resolve_protect(profile, protect)
    dense_fn = resolve_dense_backend(dense_backend)
    state = RuntimeState(
        profile=profile,
        sparsity_ratio=sparsity_ratio,
        min_seq_len=min_seq_len,
        dense_steps=dense_steps,
        dense_last_steps=dense_last_steps,
        protect=protect,
        dense_fn=dense_fn,
        stream_qkv=stream_qkv,
        disable_fp16_accum=disable_fp16_accum,
        producer_chunk=producer_chunk,
    )

    h3_model = None
    try:
        from comfy.ldm.minimax.model import MiniMaxH3Model
        candidate = model.get_model_object("diffusion_model")
        if isinstance(candidate, MiniMaxH3Model):
            h3_model = candidate
    except Exception:
        h3_model = None

    if h3_model is None:
        log.warning(
            "SmallBig Attention: native MiniMax H3 MODEL not detected; "
            "installing attention override only (no stream_qkv producer).",
        )

    m = model.clone()
    install_override(state, m.model_options.setdefault("transformer_options", {}))
    acquire_compiler_bypass()
    state._compiler_held = True

    try:
        import comfy.patcher_extension as patcher_extension
    except ImportError:
        patcher_extension = None

    def on_prepare(model_patcher, timestep, model_options):
        install_override(state, model_options.setdefault("transformer_options", {}))
        if not state._compiler_held:
            state.ensure_compiler_bypass()
            state.log_once(
                "aimdo_bypass",
                "AIMDO malloc-graph compiler bypassed for Kitchen path; "
                "DynamicVRAM unchanged",
            )
        if state.disable_fp16_accum:
            if state._fp16_saved is None:
                backend = torch.backends.cuda.matmul
                state._fp16_saved = (
                    getattr(backend, "allow_fp16_reduced_precision_reduction", None),
                    getattr(backend, "allow_bf16_reduced_precision_reduction", None),
                )
            _set_fp16_accum(False)

    def on_cleanup(model_patcher):
        if state._compiler_held:
            release_compiler_bypass()
            state._compiler_held = False
        if state._fp16_saved is not None:
            orig_fp16, orig_bf16 = state._fp16_saved
            backend = torch.backends.cuda.matmul
            if orig_fp16 is not None:
                backend.allow_fp16_reduced_precision_reduction = orig_fp16
            if orig_bf16 is not None:
                backend.allow_bf16_reduced_precision_reduction = orig_bf16
            state._fp16_saved = None
        state.reset()

    if patcher_extension is not None:
        m.add_callback_with_key(
            patcher_extension.CallbacksMP.ON_PREPARE_STATE, CALLBACK_KEY, on_prepare,
        )
        m.add_callback_with_key(
            patcher_extension.CallbacksMP.ON_CLEANUP, CALLBACK_KEY, on_cleanup,
        )

    try:
        m.add_wrapper_with_key("diffusion_model", WRAPPER_KEY, _make_wrapper(state))
    except Exception:
        log.debug("SmallBig Attention: diffusion_model wrapper not installed", exc_info=True)

    # stream_qkv DiT patches only when protect is Off (Turbo speed path).
    if state.stream_qkv:
        try:
            if h3_model is not None and getattr(h3_model, "blocks", None):
                existing = dict(
                    m.model_options
                    .get("transformer_options", {})
                    .get("patches_replace", {})
                    .get("dit", {})
                )
                for i, block in enumerate(h3_model.blocks):
                    replacement = make_h3_block_patch(
                        block, i, state, existing.get(("double_block", i)),
                    )
                    m.set_model_patch_replace(replacement, "dit", "double_block", i)
        except Exception:
            log.exception(
                "SmallBig Attention: H3 stream_qkv patches not installed; "
                "using sol_attn override only",
            )

    log.info(
        "SmallBig Attention installed | profile=%s | protect=%s | sparsity=%.2f | "
        "topk=%.4f | stream_qkv=%s | min_seq_len=%d | dense_last_steps=%d | "
        "dense_steps=%s | tail=False",
        state.profile, state.protect, state.sparsity_ratio, state.topk_ratio,
        state.stream_qkv, state.min_seq_len, state.dense_last_steps,
        sorted(state.dense_steps) or "-",
    )
    return m
