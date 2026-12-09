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

import torch
import comfy.lora
import comfy.lora_convert
import comfy.model_base
import comfy.utils
from comfy.quant_ops import QuantizedTensor
from comfy.weight_adapter import LoRAAdapter

from . import adaln as adaln_mod
from . import branch as branch_mod
from . import keymap
from . import sidecars as sidecar_mod

LOG = logging.getLogger("cuteandfunny.cf_loras")
sidecar_mod.ensure_load_hook()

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


def _target_tensor(model_patcher, key: str):
    module_path, _, attr = key.rpartition(".")
    if not module_path or attr not in ("weight", "bias"):
        return None
    try:
        module = model_patcher.get_model_object(module_path)
    except Exception:
        return None
    return getattr(module, attr, None)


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


def apply_stack(model, entries, mode="auto", adaln_mode="auto", grid_path=""):
    """Apply ``[{'path','name','strength'}]`` to a model.

    ``mode``: ``auto`` (branch quantized diffusion layers, merge the rest),
    ``merge`` (stock behaviour) or ``branch`` (never touch a diffusion weight).
    ``adaln_mode``: ``auto`` (rebase H3 adaLN pairs), ``strip`` (drop
    mismatched pairs) or ``off``.
    Returns ``(model, report)``.  Text-encoder keys are ignored (no CLIP path).
    """
    report = StackReport()
    patcher = model.clone()

    key_map = comfy.lora.model_lora_keys_unet(patcher.model, {})
    report.add(f"model: {type(patcher.model).__name__}, base: {detect_quantization(patcher)}")

    krea_index = h3_index = model_keys = None
    is_h3 = sidecar_mod.is_h3_base(patcher.model)
    if is_krea2(patcher.model):
        model_keys = set(patcher.model.state_dict().keys())
        krea_index = keymap.build_module_index(model_keys, _unet_config(patcher))
    elif is_h3:
        model_keys = set(patcher.model.state_dict().keys())
        h3_index = keymap.build_module_index(model_keys)

    adaln_ctx = None
    target_dim = None
    if is_h3:
        try:
            diffusion_model = patcher.get_model_object("diffusion_model")
        except Exception:
            diffusion_model = None
        target_dim, table = adaln_mod.read_target(diffusion_model)
        report.add(f"adaLN: {'curve' if table is not None else 'dense'} (input dim {target_dim})")
        if adaln_mode != "off":
            upstream = adaln_mod.upstream_adaln_fix_warning(model)
            if upstream:
                report.add(upstream)
                LOG.warning("Keystone LoRAs:\n%s", upstream)
            adaln_ctx = adaln_mod.AdalnContext(
                target_dim,
                table,
                grid_path or adaln_mod.find_silu_grid(),
                sidecars=sidecar_mod.collect(patcher, diffusion_model),
                time_embedder=getattr(diffusion_model, "time_embedder", None),
            )
            try:
                patcher, attached = adaln_mod.port_attached_patches(
                    patcher, adaln_ctx, mode=adaln_mode)
            except Exception as exc:
                LOG.exception("Keystone LoRAs: incoming adaLN port failed")
                report.add(f"  ! incoming adaLN port failed ({exc}); left upstream patches")
            else:
                if attached["ported"] or attached["stripped"] or attached["unportable"]:
                    line = (
                        f"  incoming adaLN: ported {attached['ported']}, "
                        f"stripped {attached['stripped']}, "
                        f"unportable {attached['unportable']} "
                        f"across {attached['keys']} key(s)"
                    )
                    if attached["residual"] is not None:
                        line += f" (basis fit {attached['residual']:.1e})"
                    report.add(line)
                    for note in attached["notes"][:8]:
                        report.add(f"    ! {note}")

    per_module: "OrderedDict[str, list]" = OrderedDict()

    for entry in entries:
        name = entry.get("name") or entry["path"]
        s_model = float(entry.get("strength", 1.0))
        lora_sd = comfy.utils.load_torch_file(entry["path"], safe_load=True)
        lora_sd = comfy.lora_convert.convert_lora(lora_sd)

        km = key_map
        aliased = 0
        h3_aliased = 0
        adaln_note = ""
        if krea_index is not None:
            km = dict(key_map)
            lora_sd, aliased = keymap.extend_for_krea2(lora_sd, km, krea_index, model_keys)
        elif h3_index is not None:
            lora_sd, h3_aliased = keymap.normalize_for_h3(lora_sd, h3_index)
            table_key = next((k for k in lora_sd if k.endswith("adaln_t_table")), None)
            source_table = lora_sd.pop(table_key) if table_key is not None else None
            if adaln_ctx is not None and target_dim:
                try:
                    lora_sd, adaln_stats = adaln_mod.port_adaln_pairs(
                        lora_sd, adaln_ctx, source_table=source_table, mode=adaln_mode)
                except Exception as exc:
                    LOG.exception("Keystone LoRAs: adaLN port failed for %s", name)
                    report.add(f"{name}: adaLN port failed ({exc}); pairs left as-is")
                else:
                    if adaln_stats["ported"]:
                        adaln_note += f", adaLN ported x{adaln_stats['ported']}"
                    if adaln_stats["rebased"]:
                        adaln_note += f", adaLN rebased x{adaln_stats['rebased']}"
                    if adaln_stats["skipped"]:
                        adaln_note += f", adaLN dropped x{adaln_stats['skipped']}"
                    if adaln_stats["residual"] is not None:
                        adaln_note += f" (basis fit {adaln_stats['residual']:.1e})"

        _, unmatched, unrecognised = match_stats(lora_sd, km)
        loaded = comfy.lora.load_lora(lora_sd, km, log_missing=False)

        merge: dict = {}
        branched_here = 0
        shape_skip_keys: list[str] = []
        for weight_key, adapter in loaded.items():
            if (isinstance(weight_key, str) and weight_key.endswith((".weight", ".bias"))
                    and isinstance(adapter, tuple) and len(adapter) > 1
                    and adapter[0] == "diff" and adapter[1]):
                do_pad = (len(adapter[1]) > 1 and isinstance(adapter[1][1], dict)
                          and adapter[1][1].get("pad_weight"))
                if not do_pad:
                    target_t = _target_tensor(patcher, weight_key)
                    cand = adapter[1][0]
                    if target_t is not None and (not torch.is_tensor(cand) or tuple(cand.shape) != tuple(target_t.shape)):
                        LOG.debug("Keystone LoRAs: shape mismatch on %s, skipped", weight_key)
                        shape_skip_keys.append(weight_key)
                        continue

            if isinstance(weight_key, str) and weight_key.endswith(".weight") and _is_plain_lora(adapter):
                module_path = weight_key[: -len(".weight")]
                weight = _module_weight(patcher, module_path)
                up, down = adapter.weights[0], adapter.weights[1]
                if weight is not None and (up.shape[0] != weight.shape[0] or down.shape[1] != weight.shape[1]):
                    LOG.debug("Keystone LoRAs: shape mismatch on %s, skipped", weight_key)
                    shape_skip_keys.append(weight_key)
                    continue
                if (s_model == 0.0 or not weight_key.startswith("diffusion_model.")
                        or not _branchable(weight, module_path, mode)):
                    merge[weight_key] = adapter
                    continue
                alpha = adapter.weights[2]
                scale = s_model * (float(alpha) / down.shape[0] if alpha is not None else 1.0)
                per_module.setdefault(module_path, []).append((up, down, scale))
                branched_here += 1
                continue

            merge[weight_key] = adapter

        if shape_skip_keys:
            LOG.warning(
                "Keystone LoRAs: skipped %d shape-mismatched patch(es) in %s (first: %s)",
                len(shape_skip_keys), name, shape_skip_keys[0],
            )
        shape_skip = len(shape_skip_keys)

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
        if h3_aliased:
            detail += f", {h3_aliased} via H3 aliases"
        if shape_skip:
            detail += f", {shape_skip} shape-mismatched"
        if unmatched:
            # includes text-encoder keys (lora_te_*, clip_*, etc.) — no CLIP path
            detail += f", {unmatched} unmatched (TE keys ignored)"
        if unrecognised:
            detail += f", {unrecognised} non-adapter tensors ignored"
        report.add(f"{name} @ {s_model:g}: {detail}{adaln_note}")
        if not taken_model and not branched_here:
            report.add(f"  ! {name} matched no layers on this model")

    if adaln_ctx is not None and adaln_ctx.source:
        line = f"  adaLN basis: {adaln_ctx.source}"
        if adaln_ctx.residual is not None:
            line += f" (residual {adaln_ctx.residual:.1e})"
        report.add(line)

    if per_module:
        report.bank_bytes = branch_mod.bank_bytes(per_module, model.model_dtype())
        n = 0
        while patcher.get_additional_models_with_key(f"{BANK_TAG}{n}"):
            n += 1      # a chain of CF Loras nodes must not overwrite each other's bank
        branch_mod.attach(patcher, per_module, model.model_dtype(), f"{BANK_TAG}{n}")
        report.add(f"branch bank: {len(per_module)} layers, "
                   f"{report.bank_bytes / (1024 ** 2):.0f} MB")

    if is_h3 and adaln_mode != "off":
        adaln_mod.mark_stack_adaln(patcher)

    return patcher, report
