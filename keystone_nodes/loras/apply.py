"""Stack orchestration for CF Loras: map keys, partition merge/branch, apply.

Key mapping is ComfyUI core's UNet path
(``model_lora_keys_unet`` + ``lora_convert.convert_lora`` + ``lora.load_lora``),
so every architecture core supports works.  Krea 2 additionally gets
:mod:`.keymap`'s alias fallback.  Text-encoder / CLIP keys in a LoRA file are
never applied (this node has no CLIP path); unmatched modules are noted in the
report.  Strength is plain: one model strength per row.
"""

from __future__ import annotations

import logging
from collections import OrderedDict

import comfy.lora
import comfy.lora_convert
import comfy.model_base
import comfy.utils
from comfy.quant_ops import QuantizedTensor
from comfy.weight_adapter import LoRAAdapter

from . import branch as branch_mod
from . import keymap

LOG = logging.getLogger("cuteandfunny.cf_loras")

# Layers whose forward is bypassed by a fused kernel, per weight layout.  A
# runtime branch on these would be silently dropped, so they must merge.
_FORWARD_BYPASSED: dict[str, tuple[str, ...]] = {}

BANK_TAG = "cf_loras_bank_"


class StackReport:
    def __init__(self):
        self.lines: list[str] = []
        self.merged = 0
        self.branched = 0
        self.bank_bytes = 0

    def add(self, line: str):
        self.lines.append(line)

    def text(self) -> str:
        return "\n".join(self.lines)


def _module_weight(model_patcher, module_path: str):
    try:
        module = model_patcher.get_model_object(module_path)
    except Exception:
        return None
    return getattr(module, "weight", None)


def _is_plain_lora(adapter) -> bool:
    """True for a bare rank decomposition with no locon/dora/reshape extras."""
    return (
        isinstance(adapter, LoRAAdapter)
        and adapter.weights[3] is None      # locon mid
        and adapter.weights[4] is None      # dora scale
        and adapter.weights[5] is None      # reshape / pad
        and adapter.weights[0].ndim == 2
        and adapter.weights[1].ndim == 2
    )


def _branchable(weight, module_path: str, mode: str) -> bool:
    if weight is None or mode == "merge":
        return False
    if mode == "auto" and not isinstance(weight, QuantizedTensor):
        return False        # unquantized merges are exact and free at runtime
    layout = getattr(weight, "_layout_cls", None)
    for suffix in _FORWARD_BYPASSED.get(layout, ()):
        if module_path.endswith(suffix):
            return False
    return True


def detect_quantization(model_patcher) -> str:
    """The diffusion model's dominant weight format, for the report."""
    layouts: dict[str, int] = {}
    plain = 0
    try:
        diffusion_model = model_patcher.get_model_object("diffusion_model")
    except Exception:
        return "unknown"
    for module in diffusion_model.modules():
        weight = getattr(module, "weight", None)
        if weight is None:
            continue
        if isinstance(weight, QuantizedTensor):
            layout = getattr(weight, "_layout_cls", "quantized")
            layouts[layout] = layouts.get(layout, 0) + 1
        else:
            plain += 1
    if not layouts:
        return "unquantized"
    parts = [f"{k.replace('TensorCore', '').replace('TensorWise', '').replace('Layout', '')}"
             f" x{v}" for k, v in sorted(layouts.items(), key=lambda kv: -kv[1])]
    if plain:
        parts.append(f"plain x{plain}")
    return ", ".join(parts)


def is_krea2(base_model) -> bool:
    krea2 = getattr(comfy.model_base, "Krea2", None)
    return krea2 is not None and isinstance(base_model, krea2)


def _unet_config(patcher):
    try:
        return patcher.model.model_config.unet_config
    except Exception:
        return None


def match_stats(lora_sd: dict, key_map: dict) -> tuple[int, int, int]:
    """``(matched_modules, unmatched_modules, unrecognised_tensors)`` for the report."""
    bodies = set()
    unrecognised = 0
    for k in lora_sd:
        body, _ = keymap.split_suffix(k)
        if body is None:
            unrecognised += 1
        else:
            bodies.add(body)
    matched = sum(1 for b in bodies if b in key_map)
    return matched, len(bodies) - matched, unrecognised


def apply_stack(model, entries, mode="auto"):
    """Apply ``[{'path','name','strength'}]`` to a model.

    ``mode``: ``auto`` (branch quantized diffusion layers, merge the rest),
    ``merge`` (stock behaviour) or ``branch`` (never touch a diffusion weight).
    Returns ``(model, report)``.  Text-encoder keys are ignored (no CLIP path).
    """
    report = StackReport()
    patcher = model.clone()

    key_map = comfy.lora.model_lora_keys_unet(patcher.model, {})
    report.add(f"model: {type(patcher.model).__name__}, base: {detect_quantization(patcher)}")

    krea_index = model_keys = None
    if is_krea2(patcher.model):
        model_keys = set(patcher.model.state_dict().keys())
        krea_index = keymap.build_module_index(model_keys, _unet_config(patcher))

    per_module: "OrderedDict[str, list]" = OrderedDict()

    for entry in entries:
        name = entry.get("name") or entry["path"]
        s_model = float(entry.get("strength", 1.0))
        lora_sd = comfy.utils.load_torch_file(entry["path"], safe_load=True)
        lora_sd = comfy.lora_convert.convert_lora(lora_sd)

        km = key_map
        aliased = 0
        if krea_index is not None:
            km = dict(key_map)
            lora_sd, aliased = keymap.extend_for_krea2(lora_sd, km, krea_index, model_keys)

        _, unmatched, unrecognised = match_stats(lora_sd, km)
        loaded = comfy.lora.load_lora(lora_sd, km, log_missing=False)

        merge: dict = {}
        branched_here = 0
        shape_skip = 0
        for weight_key, adapter in loaded.items():
            if (s_model == 0.0 or not isinstance(weight_key, str)
                    or not weight_key.startswith("diffusion_model.")
                    or not weight_key.endswith(".weight") or not _is_plain_lora(adapter)):
                merge[weight_key] = adapter
                continue
            module_path = weight_key[: -len(".weight")]
            weight = _module_weight(patcher, module_path)
            if not _branchable(weight, module_path, mode):
                merge[weight_key] = adapter
                continue
            up, down = adapter.weights[0], adapter.weights[1]
            if up.shape[0] != weight.shape[0] or down.shape[1] != weight.shape[1]:
                LOG.warning("CF Loras: shape mismatch on %s, skipped", weight_key)
                shape_skip += 1
                continue
            alpha = adapter.weights[2]
            scale = s_model * (float(alpha) / down.shape[0] if alpha is not None else 1.0)
            per_module.setdefault(module_path, []).append((up, down, scale))
            branched_here += 1

        # add_patches returns the keys it actually matched
        taken_model = set(patcher.add_patches(merge, s_model)) if (merge and s_model) else set()
        report.merged += len(taken_model)
        report.branched += branched_here

        detail = f"{len(taken_model)} model, {branched_here} branched"
        if s_model:
            rejected = len(merge) - len(taken_model)
            if rejected:
                detail += f", {rejected} rejected"
        if aliased:
            detail += f", {aliased} via Krea 2 aliases"
        if shape_skip:
            detail += f", {shape_skip} shape-mismatched"
        if unmatched:
            # includes text-encoder keys (lora_te_*, clip_*, etc.) — no CLIP path
            detail += f", {unmatched} unmatched (TE keys ignored)"
        if unrecognised:
            detail += f", {unrecognised} non-adapter tensors ignored"
        report.add(f"{name} @ {s_model:g}: {detail}")
        if not taken_model and not branched_here:
            report.add(f"  ! {name} matched no layers on this model")

    if per_module:
        report.bank_bytes = branch_mod.bank_bytes(per_module, model.model_dtype())
        n = 0
        while patcher.get_additional_models_with_key(f"{BANK_TAG}{n}"):
            n += 1      # a chain of CF Loras nodes must not overwrite each other's bank
        branch_mod.attach(patcher, per_module, model.model_dtype(), f"{BANK_TAG}{n}")
        report.add(f"branch bank: {len(per_module)} layers, "
                   f"{report.bank_bytes / (1024 ** 2):.0f} MB")

    return patcher, report
