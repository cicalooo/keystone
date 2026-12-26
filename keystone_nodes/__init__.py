"""Keystone unified ComfyUI V3 extension for standalone keystone Studio."""
from __future__ import annotations

import logging

from comfy_api.latest import ComfyExtension, io

from .curve_attn import KeystoneCurveAttnCache, KeystoneCurveAttnSparse
from .krea2_edit import KeystoneColorMatch, KeystoneKrea2Edit, KeystoneKrea2EditOptions
from .live_preview import KeystoneLivePreview
from .loras.node import KeystoneLoras
from .loras.sidecars import ensure_load_hook as ensure_h3_adaln_sidecar_hook
from .media import (
    KeystoneH3AddGuide,
    KeystoneH3Frameset,
    KeystoneH3LatentUpscale,
    KeystoneLoadVideo,
    KeystoneSaveVideo,
)
from .model_loader import KeystoneDiffusionModelLoader
from .model_paths_api import register_model_paths_route
from .reference import KeystoneReferenceEncodes, KeystoneReferenceGeneration
from .refmod.nodes import KeystoneRefModCreate, KeystoneRefModLoad
from .samplers import register_keystone_schedulers

LOG = logging.getLogger("Keystone")

KEYSTONE_NODES: list[type[io.ComfyNode]] = [
    KeystoneDiffusionModelLoader,
    KeystoneLoras,
    KeystoneLivePreview,
    KeystoneCurveAttnSparse,
    KeystoneCurveAttnCache,
    KeystoneH3Frameset,
    KeystoneH3LatentUpscale,
    KeystoneLoadVideo,
    KeystoneReferenceEncodes,
    KeystoneReferenceGeneration,
    KeystoneH3AddGuide,
    KeystoneSaveVideo,
    KeystoneKrea2Edit,
    KeystoneKrea2EditOptions,
    KeystoneColorMatch,
    KeystoneRefModCreate,
    KeystoneRefModLoad,
]


class KeystoneExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return list(KEYSTONE_NODES)


async def comfy_entrypoint() -> KeystoneExtension:
    register_keystone_schedulers()
    register_model_paths_route()
    ensure_h3_adaln_sidecar_hook()
    LOG.info("Keystone: loaded %d V3 nodes + custom schedulers (power_shift, flow_turbo)", len(KEYSTONE_NODES))
    return KeystoneExtension()


__all__ = ["KEYSTONE_NODES", "KeystoneExtension", "comfy_entrypoint"]
