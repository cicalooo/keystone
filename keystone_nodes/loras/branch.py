"""Runtime low-rank branches for quantized weights.

Merging a LoRA into an int4 / w4a8 / fp8 weight goes dequantize -> add delta ->
requantize, and that round trip injects rounding noise of the same order as the
delta itself.  A separate branch ``y = W_q(x) + up @ down @ x`` is exact, keeps
the quantized kernel, and costs ~1.5% extra FLOPs at rank 64.

N LoRAs on one Linear are fused along the rank axis,

    sum_i s_i * B_i @ A_i @ x  ==  [s_1 B_1 | ... | s_N B_N] @ [A_1; ...; A_N] @ x

so a ten-LoRA stack still costs one extra matmul pair per layer. LoRAs that stack
separate q/k/v factors into one fused qkv (Lightx2v H3 Turbo) have a B that is 2/3
zeros: only its three diagonal blocks are stored and multiplied.

Only used for plain 2-D LoRA factors on ``diffusion_model.*.weight`` keys whose
weight is a ``QuantizedTensor`` (mode ``auto``) or always (mode ``branch``).
The patch replaces the Linear's ``forward``, so it relies on the model calling
``self.<linear>(x)``; verified for Krea 2.  Sliced/fused targets (tuple keys,
e.g. Flux ``linear1_qkv`` or MOSS/Flux3 fused qkv) are always merged instead.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management

# Row chunk for long-sequence runtime branches (e.g. video DiTs at 40k-200k tokens)
# so the low-rank intermediate stays a few MB and delta is fused into ``out`` via addmm_.
_BRANCH_ROW_CHUNK = 16384


class CFLoraBank(nn.Module):
    """Holds every runtime branch's factors as one movable, accountable module."""

    def __init__(self, pairs: "OrderedDict[str, tuple[torch.Tensor, torch.Tensor, list]]"):
        super().__init__()
        self.index: dict[str, int] = {}
        self.spans: dict[str, list] = {}
        for i, (name, (up, down, spans)) in enumerate(pairs.items()):
            self.register_parameter(f"up{i}", nn.Parameter(up, requires_grad=False))
            self.register_parameter(f"down{i}", nn.Parameter(down, requires_grad=False))
            self.index[name] = i
            self.spans[name] = spans

    def get(self, name: str):
        i = self.index[name]
        return getattr(self, f"up{i}"), getattr(self, f"down{i}")


class CFLoraBranch:
    """Object patch for a Linear's ``forward``.

    Patches ``.forward`` rather than the module so the memory manager's
    ``named_modules`` keys do not shift; holds the bank *patcher* so comfy's
    weakref bookkeeping does not report a leak.
    """

    def __init__(self, bank_patcher, name: str, original):
        self.bank_patcher = bank_patcher
        self.bank: CFLoraBank = bank_patcher.model
        self.name = name
        self.original = original
        idx = self.bank.index[name]
        self._up_key = f"up{idx}"
        self._down_key = f"down{idx}"
        self._params = self.bank._parameters
        self._spans = self.bank.spans[name]

    def _add(self, out, h, up):
        for rows, up_cols, h_cols in self._spans:
            out[:, rows].addmm_(h[:, h_cols], up[rows, up_cols].t())

    def __call__(self, input: torch.Tensor, *args, **kwargs):
        out = self.original(input, *args, **kwargs)
        if out.numel() == 0:
            return out
        params = self._params
        up = params[self._up_key]
        down = params[self._down_key]
        in_dev, in_dtype = input.device, input.dtype
        down_w = down if (down.device == in_dev and down.dtype == in_dtype) else comfy.model_management.cast_to_device(down, in_dev, in_dtype)
        inp_2d = (
            input if input.ndim == 2
            else (input.view(-1, input.shape[-1]) if input.ndim > 2 and input.is_contiguous() else None)
        )
        can_addmm = (
            inp_2d is not None
            and type(out) is torch.Tensor
            and out.ndim >= 2
            and out.is_contiguous()
            and not (out.requires_grad or input.requires_grad)
            and (not torch.is_inference_mode_enabled() or out.is_inference())
        )
        out_dev, out_dtype = out.device, out.dtype
        if can_addmm:
            out_2d = out.view(-1, out.shape[-1])
            if out_2d.shape[0] == inp_2d.shape[0]:
                rows = inp_2d.shape[0]
                up_w = up if (up.device == out_dev and up.dtype == out_dtype) else comfy.model_management.cast_to_device(up, out_dev, out_dtype)
                if rows <= _BRANCH_ROW_CHUNK:
                    h = F.linear(inp_2d, down_w)
                    del down_w
                    if h.dtype != out_dtype:
                        h = h.to(out_dtype)
                    self._add(out_2d, h, up_w)
                    return out
                for start in range(0, rows, _BRANCH_ROW_CHUNK):
                    end = start + _BRANCH_ROW_CHUNK
                    h = F.linear(inp_2d[start:end], down_w)
                    if h.dtype != out_dtype:
                        h = h.to(out_dtype)
                    self._add(out_2d[start:end], h, up_w)
                    del h
                return out
        h = F.linear(input, down_w)
        del down_w
        if h.dtype != out_dtype:
            h = h.to(out_dtype)
        up_w = up if (up.device == out_dev and up.dtype == out_dtype) else comfy.model_management.cast_to_device(up, out_dev, out_dtype)
        delta = h.new_zeros(*h.shape[:-1], up_w.shape[0])
        for rows, up_cols, h_cols in self._spans:
            delta[..., rows] += F.linear(h[..., h_cols], up_w[rows, up_cols])
        del h, up_w
        if (type(out) is torch.Tensor
                and not (out.requires_grad or delta.requires_grad)
                and (not torch.is_inference_mode_enabled() or out.is_inference())):
            return out.add_(delta)
        return out + delta


def _qkv_blocks(up):
    """The three diagonal blocks of a stacked q/k/v ``up``, one above the other, or None if it is not one."""
    if up.ndim != 2 or up.shape[0] % 3 or up.shape[1] % 3:
        return None
    n, r = up.shape[0] // 3, up.shape[1] // 3
    for i in range(3):
        band = up[i * n:(i + 1) * n]
        if band[:, :i * r].any() or band[:, (i + 1) * r:].any():
            return None
    return torch.cat([up[i * n:(i + 1) * n, i * r:(i + 1) * r] for i in range(3)])


def fuse(contributions, compute_dtype):
    """Concatenate per-LoRA ``(up, down, scale)`` triples into one ``(up, down, spans)``.

    The strength/alpha scale is folded into ``up``. ``spans`` lists the matmuls as
    ``(output rows, up columns, down rows)`` slices.
    """
    split, full = [], []
    for up, down, scale in contributions:
        up = (up.to(torch.float32) * float(scale)).to(compute_dtype)
        blocks = _qkv_blocks(up)
        (full if blocks is None else split).append((up if blocks is None else blocks, down.to(compute_dtype)))
    spans, col, row = [], 0, 0
    for up, _ in split:
        n, r = up.shape[0] // 3, up.shape[1]
        spans += [(slice(i * n, (i + 1) * n), slice(col, col + r), slice(row + i * r, row + (i + 1) * r))
                  for i in range(3)]
        col, row = col + r, row + 3 * r
    if full:
        spans.append((slice(None), slice(col, None), slice(row, None)))
    pairs = split + full
    if len(pairs) == 1:
        return (*pairs[0], spans)
    return torch.cat([up for up, _ in pairs], dim=1), torch.cat([down for _, down in pairs], dim=0), spans


def attach(model_patcher, per_module, compute_dtype, tag: str) -> int:
    """Build the bank, register it for VRAM accounting, patch every forward. Returns the bank's bytes."""
    if not per_module:
        return 0

    import comfy.model_patcher

    pairs: "OrderedDict[str, tuple[torch.Tensor, torch.Tensor, list]]" = OrderedDict()
    for module_path, contributions in per_module.items():
        pairs[module_path] = fuse(contributions, compute_dtype)

    bank = CFLoraBank(pairs)
    bank_patcher = comfy.model_patcher.ModelPatcher(
        bank,
        load_device=comfy.model_management.get_torch_device(),
        offload_device=comfy.model_management.unet_offload_device(),
    )
    model_patcher.set_additional_models(tag, [bank_patcher])

    for module_path in pairs:
        forward_key = f"{module_path}.forward"
        original = model_patcher.get_model_object(forward_key)
        model_patcher.add_object_patch(forward_key, CFLoraBranch(bank_patcher, module_path, original))
        # Match core BypassHook so fused linear_input_act / CombinedLinear paths do not bypass .forward.
        model_patcher.add_object_patch(f"{module_path}.comfy_force_forward", True)
    return sum(p.numel() * p.element_size() for p in bank.parameters())
