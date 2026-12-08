"""Shared CurveAttn dit dispatcher.

Both nodes need the per-block ``("dit", "double_block", i)`` replacement
slot: the residual cache wraps the middle stack and chunked qkv swaps the
block's attention. A slot holds one callable, so CurveAttn installs a single
immutable ``CurveBlockDispatch`` per block and every node rebuilds it with
its own layer added. The layer order is fixed here (cache outside, chunked
attention or VSA gate inside), so node order in the graph does not matter. A fresh
dispatcher is built per apply, so the input MODEL is never mutated.

Foreign double_block patches (notably native Model Sparse Attention) are
chained, not refused: install captures them as a fallback layer and verify
adopts ones added after Curve (Curve applied first). The fallback runs when
no Curve sparse provider owns the step; a cache hit skips the whole middle
stack including the foreign patch. Non-double_block dit patches (e.g.
block_loop caches) are still refused.
"""
from __future__ import annotations

from functools import partial

from .common import LOG, PREFIX

_ADOPTION_LOGGED: set = set()


def _describe(fn) -> str:
    """Short stable identity for logs and fingerprints."""
    try:
        name = type(fn).__name__
    except Exception:
        name = "?"
    qual = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None) or repr(fn)
    return f"{name}:{str(qual)[:128]}"


class CurveBlockDispatch:
    __slots__ = ("index", "count", "attention", "cache", "providers", "foreign")

    def __init__(self, index, count, attention, cache=None, providers=(), foreign=None):
        self.index = index
        self.count = count
        self.attention = attention
        self.cache = cache
        self.providers = tuple(providers)
        self.foreign = foreign

    def block_attention(self, options):
        """Chunked attention of the provider that owns this step, if any."""
        providers = self.providers
        if len(providers) == 1:
            state, fn = providers[0]
            decision, _, _ = state.resolve(options)
            return fn if decision is not None else None
        for state, fn in reversed(providers):
            decision, _, _ = state.resolve(options)
            if decision is not None:
                return fn
        return None

    def _run_fresh(self, options, block_args, block_extra):
        attention = self.block_attention(options)
        if attention is not None:
            local = dict(block_args)
            local["attention"] = attention
            return block_extra["original_block"](local)
        if self.foreign is not None:
            return self.foreign(block_args, block_extra)
        return block_extra["original_block"](block_args)

    def __call__(self, args, extra):
        options = args["transformer_options"]
        cache = self.cache
        run = cache.run_scope.current() if cache is not None else None
        if run is None:
            return self._run_fresh(options, args, extra)
        first = 0 if cache.span == "whole" else 1
        meta = partial(cache.metadata, options, run) if self.index == first else None
        return run.cache.call(
            self.index,
            self.count,
            args,
            extra,
            meta,
            lambda block_args, block_extra: self._run_fresh(options, block_args, block_extra),
        )


def _dit(model_options) -> dict:
    to = (model_options or {}).get("transformer_options") or {}
    return (to.get("patches_replace") or {}).get("dit") or {}


def check_dit(model_options, who):
    """Refuse non-chainable dit replacements. Chainable foreign double_block
    patches (e.g. Model Sparse Attention) are captured by install(), not refused."""
    for key, value in _dit(model_options).items():
        if isinstance(value, CurveBlockDispatch):
            continue
        name = key[0] if isinstance(key, tuple) and key else None
        if name == "double_block" and callable(value):
            continue
        raise ValueError(
            f"{who}: model already has dit block replacements from another node "
            "(for example Model Sparse Attention or another block cache).")


def foreign_signature(model_options) -> tuple:
    """Stable identity of chained foreign double_block patches.

    Joins the residual-cache policy so a graph change refreshes. Per-step
    dense/sparse switches inside one run rely on the drift check (bounded by
    max_hits); only the static foreign identity is fingerprinted here.

    Accepts either sampler model_options (with a transformer_options key) or
    transformer_options itself, since CacheState.policy receives the latter.
    """
    if isinstance(model_options, dict) and isinstance(model_options.get("transformer_options"), dict):
        to = model_options.get("transformer_options") or {}
    else:
        to = model_options or {}
    dit = (to.get("patches_replace") or {}).get("dit") or {}
    sig = []
    for key, value in dit.items():
        if not (isinstance(key, tuple) and key and key[0] == "double_block"):
            continue
        index = key[1] if len(key) > 1 else -1
        if isinstance(value, CurveBlockDispatch):
            if value.foreign is not None:
                sig.append((index, _describe(value.foreign)))
        elif callable(value):
            sig.append((index, _describe(value)))
    return tuple(sorted(sig))


def dispatchers(model_options) -> list[CurveBlockDispatch]:
    return [v for v in _dit(model_options).values() if isinstance(v, CurveBlockDispatch)]


def current_cache(model_options):
    for dispatch in dispatchers(model_options):
        if dispatch.cache is not None:
            return dispatch.cache
    return None


def install(patcher, diffusion_model, *, cache=None, provider=None, provider_factory=None):
    """Rebuild every block dispatcher on ``patcher`` (a clone) with a new layer.

    Foreign double_block callables present before Curve (e.g. native Model
    Sparse Attention applied first) are captured as the fallback layer instead
    of raising; put Curve nodes after such nodes in the graph.
    """
    check_dit(patcher.model_options, PREFIX)
    from .chunked_attention import make_chunked_attention
    factory = provider_factory or make_chunked_attention

    existing = _dit(patcher.model_options)
    if cache is not None and current_cache(patcher.model_options) is not None:
        raise ValueError(f"{PREFIX} Cache: this MODEL already has a CurveAttn residual cache.")
    model_blocks = diffusion_model.blocks
    count = len(model_blocks)
    for index, block in enumerate(model_blocks):
        old = existing.get(("double_block", index))
        if isinstance(old, CurveBlockDispatch):
            layer_cache = old.cache
            providers = old.providers
            foreign = old.foreign
        elif old is not None:
            layer_cache = None
            providers = ()
            foreign = old
            LOG.warning("%s: chaining foreign double_block patch on block %d (%s); "
                        "put Curve nodes after Model Sparse Attention",
                        PREFIX, index, _describe(old))
        else:
            layer_cache = None
            providers = ()
            foreign = None
        if cache is not None:
            layer_cache = cache
        if provider is not None:
            providers = providers + ((provider, factory(block.attn, provider, index)),)
        patcher.set_model_patch_replace(
            CurveBlockDispatch(index, count, block.attn, layer_cache, providers, foreign),
            "dit", "double_block", index)


def verify(model_options, who, *, cache=None, provider=None, provider_factory=None, patcher=None):
    """ON_PREPARE_STATE check that nobody replaced or dropped our layer.

    Foreign double_block callables added after Curve (Curve applied first) are
    adopted in place into new dispatchers so both speedups stay active. The
    adopted mapping lives in the per-step ``model_options`` copy the sampler
    forwards with, so the next step re-adopts from the patcher again.
    Non-double_block dit patches still raise.
    """
    to = (model_options or {}).get("transformer_options")
    if to is None:
        raise ValueError(f"{who}: missing transformer_options at prepare_state")
    patches = to.get("patches_replace") or {}
    dit = patches.get("dit") or {}
    for key, value in list(dit.items()):
        if isinstance(value, CurveBlockDispatch):
            continue
        name = key[0] if isinstance(key, tuple) and key else None
        if name == "double_block" and callable(value):
            continue
        raise ValueError(f"{who}: another node replaced CurveAttn dit patches "
                         f"({_describe(value)} on {key}); unwire it or put Curve nodes last")

    foreign_keys = [k for k, v in dit.items()
                    if not isinstance(v, CurveBlockDispatch)
                    and isinstance(k, tuple) and k and k[0] == "double_block"]
    if foreign_keys:
        refs = [v for v in dit.values() if isinstance(v, CurveBlockDispatch)]
        ref = refs[0] if refs else None
        if ref is not None:
            count = ref.count
        else:
            indices = [k[1] for k in dit
                       if isinstance(k, tuple) and len(k) > 1 and k[0] == "double_block"
                       and isinstance(k[1], int)]
            count = (max(indices) + 1) if indices else len(dit)
        block_attns: dict = {}
        if patcher is not None:
            try:
                diffusion = patcher.get_model_object("diffusion_model")
                for i, block in enumerate(getattr(diffusion, "blocks", ())):
                    block_attns[i] = getattr(block, "attn", None)
            except Exception:
                block_attns = {}
        if provider_factory is None and provider is not None:
            try:
                from .sparse import make_vsa_gate_attention  # noqa: F401
                from .chunked_attention import make_chunked_attention as _default_factory
                provider_factory = _default_factory
            except Exception:
                provider_factory = None
        for key in foreign_keys:
            foreign_fn = dit[key]
            index = key[1] if isinstance(key, tuple) and len(key) > 1 else 0
            if cache is not None:
                layer_cache = cache
            elif ref is not None:
                layer_cache = ref.cache
            else:
                layer_cache = None
            providers = ref.providers if ref is not None else ()
            if provider is not None and not any(s is provider for s, _ in providers):
                if provider_factory is None:
                    raise ValueError(
                        f"{who}: CurveAttn chunked layer missing and foreign dit patch "
                        f"({_describe(foreign_fn)} on {key}) cannot be rebuilt without "
                        f"its factory; put Curve nodes after Model Sparse Attention")
                attn = block_attns.get(index, ref.attention if ref is not None else None)
                providers = providers + ((provider, provider_factory(attn, provider, index)),)
            attn_obj = block_attns.get(index, ref.attention if ref is not None else None)
            dit[key] = CurveBlockDispatch(index, count, attn_obj, layer_cache,
                                          providers, foreign_fn)
        adopted = tuple(sorted(
            (k[1] if isinstance(k, tuple) and len(k) > 1 else -1,
             _describe(v.foreign) if isinstance(v, CurveBlockDispatch) else "?")
            for k, v in ((k, dit[k]) for k in foreign_keys)))
        if adopted not in _ADOPTION_LOGGED:
            _ADOPTION_LOGGED.add(adopted)
            LOG.warning("%s: adopted %d foreign double_block patch(es) %r; "
                        "Curve + foreign sparse both active",
                        who, len(foreign_keys), adopted)
        dit = _dit(model_options)
    if cache is not None and (not dit or any(v.cache is not cache for v in dit.values())):
        raise ValueError(f"{who}: CurveAttn cache layer missing from dit patches")
    if provider is not None and (not dit or any(
            all(state is not provider for state, _ in v.providers) for v in dit.values())):
        raise ValueError(f"{who}: CurveAttn chunked layer missing from dit patches")
