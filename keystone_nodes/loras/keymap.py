"""Krea 2-only key fallback for CF Loras.

ComfyUI core resolves most Krea 2 LoRAs (native ``diffusion_model.blocks.*``,
diffusers ``transformer_blocks.*`` via ``comfy.utils.krea2_to_diffusers``,
kohya ``lora_unet_*`` on native names).  Spellings seen in the wild that core
still misses, and that this module adds as extra key_map aliases:

* ``transformer.`` / ``base_model.model.`` prefixes on *native* names;
* kohya/musubi ``lora_unet_*`` / ``lycoris_*`` on *diffusers* names, and the
  double-underscore ``lora_unet__`` form;
* bare native names on raw ``nn.Parameter`` gains (``blocks.N.mod.lin``, norms);
* the ``.A`` / ``.B`` suffix pair, rewritten to ``.lora_A.weight`` /
  ``.lora_B.weight`` because ``comfy.weight_adapter`` does not accept it.

Only used when the connected model is ``comfy.model_base.Krea2``.  Aliases are
only added for bodies core's key_map does not already contain, so core always
wins.
"""

from __future__ import annotations

import logging
import re

LOG = logging.getLogger("cuteandfunny.cf_loras")

# Adapter suffixes, sorted longest-first by split_suffix so ``.lora_A.weight``
# is never truncated to ``.A``.  Used for Krea 2 aliasing and for the report's
# matched/unmatched accounting on every architecture.
_LORA_SUFFIXES = (
    ".lora_linear_layer.down.weight", ".lora_linear_layer.up.weight",
    "_lora.down.weight", "_lora.up.weight",
    ".lora_down.weight", ".lora_up.weight",
    ".lora_A.weight", ".lora_B.weight",
    ".lora_A.default.weight", ".lora_B.default.weight",
    ".lora_A", ".lora_B",
    ".lora.down.weight", ".lora.up.weight",
    ".lora_mid.weight", ".dora_scale",
    ".diff_b", ".diff", ".set_weight", ".alpha",
    ".hada_w1_a", ".hada_w1_b", ".hada_w2_a", ".hada_w2_b", ".hada_t1", ".hada_t2",
    ".lokr_w1", ".lokr_w2", ".lokr_w1_a", ".lokr_w1_b", ".lokr_w2_a", ".lokr_w2_b",
    ".lokr_t2", ".reshape_weight", ".oft_blocks", ".boft_blocks", ".rescale",
    ".w_norm", ".b_norm",
    ".a1.weight", ".a2.weight", ".b1.weight", ".b2.weight",
    ".A", ".B",
)
_SORTED_SUFFIXES = tuple(sorted(_LORA_SUFFIXES, key=len, reverse=True))

_SUFFIX_REWRITE = {".A": ".lora_A.weight", ".B": ".lora_B.weight"}

_STRIP_PREFIXES = (
    "diffusion_model.", "transformer.", "base_model.model.", "pipe.dit.",
    "model.diffusion_model.", "unet.", "lora_unet.",
)
_UNDERSCORE_PREFIXES = ("lora_unet_", "lycoris_", "lora_transformer_")


def split_suffix(key: str):
    """``blocks.0.mlp.up.lora_A.weight`` -> ``('blocks.0.mlp.up', '.lora_A.weight')``."""
    for suffix in _SORTED_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], suffix
    return None, None


def build_module_index(model_sd_keys, unet_config=None) -> dict:
    """Map every spelling of a Krea 2 module path to its canonical form.

    Canonical form is the state-dict key minus ``.weight`` for Linears, or the
    raw key for ``nn.Parameter`` entries (mod/norm gains).
    """
    model_sd_keys = list(model_sd_keys)
    index: dict[str, str] = {}
    for k in model_sd_keys:
        if not k.startswith("diffusion_model.") or not k.endswith(".weight"):
            continue
        canonical = k[: -len(".weight")]
        bare = canonical[len("diffusion_model."):]
        index[canonical] = canonical
        index[bare] = canonical
        index[bare.replace(".", "_")] = canonical

    # raw parameters (no ``.weight``); setdefault so they never shadow a Linear
    for k in model_sd_keys:
        if not k.startswith("diffusion_model.") or k.endswith(".weight"):
            continue
        bare = k[len("diffusion_model."):]
        index.setdefault(k, k)
        index.setdefault(bare, k)
        index.setdefault(bare.replace(".", "_"), k)

    if unet_config is None:
        return index
    try:
        import comfy.utils

        aliases = comfy.utils.krea2_to_diffusers(unet_config, output_prefix="diffusion_model.")
    except Exception as exc:
        LOG.debug("krea2 diffusers alias table unavailable (%s)", exc)
        return index

    for diffusers_key, native_key in aliases.items():
        if not diffusers_key.endswith(".weight") or not native_key.endswith(".weight"):
            continue
        canonical = native_key[: -len(".weight")]
        if canonical not in index:
            continue        # never invent a block the checkpoint does not have
        body = diffusers_key[: -len(".weight")]
        index.setdefault(body, canonical)
        index.setdefault(body.replace(".", "_"), canonical)
    return index


def _strip_prefixes(path: str) -> str:
    changed = True
    while changed:
        changed = False
        for pre in _STRIP_PREFIXES:
            if path.startswith(pre):
                path = path[len(pre):]
                changed = True
                break
    for pre in _UNDERSCORE_PREFIXES:
        if path.startswith(pre):
            path = path[len(pre):]
            break
    return path


def canonical_module(key_body: str, index: dict):
    """Resolve one LoRA key body to a canonical module path, or None."""
    body = _strip_prefixes(key_body)
    hit = index.get(body)
    if hit is not None:
        return hit
    # kohya ``lora_unet__blocks_0_...`` leaves a leading/doubled underscore
    squashed = re.sub(r"_{2,}", "_", body.replace(".", "_")).lstrip("_")
    return index.get(body.replace(".", "_")) or index.get(squashed)


def extend_for_krea2(lora_sd: dict, key_map: dict, index: dict, model_keys) -> tuple[dict, int]:
    """Rewrite ``.A``/``.B`` suffixes and add key_map aliases core lacks.

    Mutates ``key_map`` (pass a copy).  Returns ``(lora_sd, aliased_modules)``.
    """
    out: dict = {}
    aliased: set[str] = set()
    for key, value in lora_sd.items():
        body, suffix = split_suffix(key)
        if body is None:
            out[key] = value
            continue
        out[body + _SUFFIX_REWRITE.get(suffix, suffix)] = value
        if body in key_map or body in aliased:
            continue
        module = canonical_module(body, index)
        if module is None:
            continue
        weight_key = module + ".weight"
        key_map[body] = weight_key if weight_key in model_keys else module
        aliased.add(body)
    return out, len(aliased)


def normalize_for_h3(lora_sd: dict, index: dict) -> tuple[dict, int]:
    """Rewrite H3 LoRA keys onto canonical ``diffusion_model.<path>`` module keys.

    Preserves non-adapter passenger tensors (e.g. ``adaln_t_table``) and leaves
    unmatched keys (such as text-encoder keys) intact for ``match_stats``.
    Returns ``(normalized_sd, normalized_module_count)``.
    """
    out: dict = {}
    normalized: set[str] = set()
    for key, value in lora_sd.items():
        body, suffix = split_suffix(key)
        if body is None:
            out[key] = value
            continue
        new_suffix = _SUFFIX_REWRITE.get(suffix, suffix)
        module = canonical_module(body, index)
        if module is not None:
            out[module + new_suffix] = value
            if module != body or new_suffix != suffix:
                normalized.add(module)
        else:
            out[body + new_suffix] = value
    return out, len(normalized)
