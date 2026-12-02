"""Keystone unified ComfyUI V3 extension for standalone keystone Studio."""
from __future__ import annotations

import logging

from comfy_api.latest import ComfyExtension, io

from .curve_attn import KeystoneCurveAttnCache, KeystoneCurveAttnSparse
from .krea2_edit import KeystoneKrea2Edit, KeystoneKrea2EditOptions
from .live_preview import KeystoneLivePreview
from .loras.node import KeystoneLoras
from .media import (
    KeystoneH3AddGuide,
    KeystoneH3Frameset,
    KeystoneLoadVideo,
    KeystoneSaveVideo,
)
from .model_loader import KeystoneDiffusionModelLoader
from .model_paths_api import register_model_paths_route
from .reference import KeystoneReferenceEncodes, KeystoneReferenceGeneration
from .samplers import KeystoneTurboPreset, register_power_shift_scheduler
from .smallbig import KeystoneSmallBigAttention

LOG = logging.getLogger("Keystone")

KEYSTONE_NODES: list[type[io.ComfyNode]] = [
    KeystoneDiffusionModelLoader,
    KeystoneLoras,
    KeystoneLivePreview,
    KeystoneCurveAttnSparse,
    KeystoneCurveAttnCache,
    KeystoneSmallBigAttention,
    KeystoneH3Frameset,
    KeystoneLoadVideo,
    KeystoneReferenceEncodes,
    KeystoneReferenceGeneration,
    KeystoneH3AddGuide,
    KeystoneSaveVideo,
    KeystoneTurboPreset,
    KeystoneKrea2Edit,
    KeystoneKrea2EditOptions,
]


class KeystoneExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return list(KEYSTONE_NODES)


async def comfy_entrypoint() -> KeystoneExtension:
    register_power_shift_scheduler()
    register_model_paths_route()
    LOG.info("Keystone: loaded %d V3 nodes + power_shift scheduler", len(KEYSTONE_NODES))
    return KeystoneExtension()


__all__ = ["KEYSTONE_NODES", "KeystoneExtension", "comfy_entrypoint"]
