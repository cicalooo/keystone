"""CF Loras node (V3 schema).

Rows are added in the browser (``web/cf_loras.js``) and arrive as dynamic
``lora_N`` inputs holding ``{on, lora, strength}``; the schema sets
``accept_all_inputs`` so they reach ``execute`` as kwargs.
"""

from __future__ import annotations

import logging

import folder_paths
from comfy_api.latest import io

from . import apply as apply_mod
from . import sidecars as sidecar_mod

LOG = logging.getLogger("cuteandfunny.cf_loras")

NODE_ID = "KeystoneLoras"


def resolve_lora(name: str):
    """Map a stored lora name onto a real file, tolerating separator drift."""
    if not name or name == "None":
        return None
    path = folder_paths.get_full_path("loras", name)
    if path:
        return path
    wanted = name.replace("\\", "/").lower()
    for candidate in folder_paths.get_filename_list("loras"):
        normalized = candidate.replace("\\", "/").lower()
        if normalized == wanted or normalized.endswith("/" + wanted.rsplit("/", 1)[-1]):
            return folder_paths.get_full_path("loras", candidate)
    return None


def collect_rows(kwargs, resolve=resolve_lora):
    """Enabled ``lora_N`` rows, in UI order, as apply entries."""
    rows = []
    for key, value in kwargs.items():
        if not key.lower().startswith("lora_") or not isinstance(value, dict) or "lora" not in value:
            continue
        try:
            order = int(key.split("_", 1)[1])
        except (IndexError, ValueError):
            order = 1 << 30
        rows.append((order, value))
    rows.sort(key=lambda item: item[0])

    entries = []
    for _, value in rows:
        if not value.get("on", True):
            continue
        try:
            strength = float(value.get("strength", 1.0))
        except (TypeError, ValueError):
            continue
        if strength == 0.0:
            continue
        name = value.get("lora")
        if not name or name == "None":
            continue
        path = resolve(name)
        if path is None:
            LOG.warning("Keystone LoRAs: could not find lora %r, skipping", name)
            continue
        entries.append({"name": name, "path": path, "strength": strength})
    return entries


class KeystoneLoras(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=NODE_ID,
            display_name="Keystone LoRAs",
            category="Keystone/LoRAs",
            description=(
                "Stacked multi-LoRA loader for image models (SD1.5/2, SDXL, SD3, Flux, "
                "Flux.2/Klein, Chroma, Qwen-Image, HiDream, Lumina2/Z-Image, Krea 2, "
                "MOSS, ...). Uses ComfyUI core's LoRA key mapping; quantized layers "
                "can get an exact runtime branch instead of a lossy merge. Model path "
                "only — text-encoder keys in a LoRA file are ignored."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "quantized_layers", options=["auto", "branch", "merge"], default="auto",
                    tooltip="auto: runtime branch for quantized diffusion layers, merge the rest. "
                            "branch: never modify a diffusion weight. merge: stock behaviour "
                            "(lossy on int4/w4a8).",
                ),
                io.Combo.Input(
                    "adaln_port", options=["auto", "strip", "off"], default="auto", optional=True,
                    tooltip="MiniMax H3 adaLN basis conversion: auto rebases dense (2688) <-> curve (8) "
                            "pairs and emits bias deltas; strip drops mismatched pairs; off disables.",
                ),
            ],
            outputs=[
                io.Model.Output(display_name="MODEL"),
                io.String.Output(display_name="report", tooltip="Per-LoRA account of what was applied."),
            ],
            accept_all_inputs=True,
        )

    @classmethod
    def execute(cls, model, quantized_layers="auto", adaln_port="auto", **kwargs) -> io.NodeOutput:
        entries = collect_rows(kwargs)
        if not entries:
            has_adaln_patches = (
                adaln_port != "off"
                and sidecar_mod.is_h3_base(getattr(model, "model", None))
                and any(
                    isinstance(k, str) and k.endswith("adaln_proj.linear.weight")
                    for k in (getattr(model, "patches", None) or {})
                )
            )
            if not has_adaln_patches:
                return io.NodeOutput(model, "no LoRAs enabled")
        patcher, report = apply_mod.apply_stack(
            model, entries, mode=quantized_layers, adaln_mode=adaln_port
        )
        text = report.text()
        LOG.info("Keystone LoRAs:\n%s", text)
        return io.NodeOutput(patcher, text)
