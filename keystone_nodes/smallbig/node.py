"""H3 SmallBig Attention — Turbo-first Kitchen Sol for MiniMax-H3."""
from __future__ import annotations

import logging
import sys
from pathlib import Path as _Path

from comfy_api.latest import io

log = logging.getLogger("Keystone.smallbig")

NODE_ID = "KeystoneSmallBigAttention"
DISPLAY_NAME = "Keystone SmallBig Attention"
CATEGORY = "Keystone/Attention"

try:
    from .patch import (  # type: ignore
        BLOCK_SIZE,
        DENSE_BACKENDS,
        HEAD_DIM,
        PROFILE_PROTECTED,
        PROFILE_TURBO,
        PROFILES,
        PROTECT_FULL,
        PROTECT_LANG_AUDIO,
        PROTECT_MODES,
        PROTECT_OFF,
        RuntimeState,
        kitchen_route_kwargs,
        make_attention_override,
        make_h3_block_patch,
        parse_dense_steps,
        patch_h3_smallbig_attention,
        protected_block_indices,
        resolve_protect,
    )
except ImportError:
    _root = _Path(__file__).resolve().parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))
    from sba.patch import (
        BLOCK_SIZE,
        DENSE_BACKENDS,
        HEAD_DIM,
        PROFILE_PROTECTED,
        PROFILE_TURBO,
        PROFILES,
        PROTECT_FULL,
        PROTECT_LANG_AUDIO,
        PROTECT_MODES,
        PROTECT_OFF,
        RuntimeState,
        kitchen_route_kwargs,
        make_attention_override,
        make_h3_block_patch,
        parse_dense_steps,
        patch_h3_smallbig_attention,
        protected_block_indices,
        resolve_protect,
    )


class KeystoneSmallBigAttention(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=NODE_ID,
            display_name=DISPLAY_NAME,
            category=CATEGORY,
            description=(
                "Turbo-first sparse attention for MiniMax-H3. Default Turbo "
                "matches PlagueKind Kitchen turbo LoRA distill (protect off, "
                "fixed top-k, tail off, all-sparse). Optional stream_qkv is the "
                "speed edge vs PlagueKind. Drop on MODEL after LoRAs."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "profile",
                    options=list(PROFILES),
                    default=PROFILE_TURBO,
                    tooltip=(
                        "Turbo (default): PlagueKind Kitchen turbo parity — "
                        "protect Off, fixed top-k, tail off. "
                        "Protected: language+audio (or Full) via K/V pack + sinks."
                    ),
                ),
                io.Float.Input(
                    "sparsity_ratio",
                    default=0.85,
                    min=0.0,
                    max=0.95,
                    step=0.05,
                    tooltip=(
                        "Fraction of unprotected key blocks skipped. "
                        "0.85 is common turbo distill; PlagueKind default is 0.80. "
                        "0.0 disables sparsity without removing the node."
                    ),
                ),
                io.Combo.Input(
                    "protect",
                    options=list(PROTECT_MODES),
                    default=PROTECT_OFF,
                    tooltip=(
                        "Ignored on Turbo (always Off). On Protected: "
                        "Lang + audio = PlagueKind protect_audio; "
                        "Full also pins visual refs (Heavy Enforcement style)."
                    ),
                ),
                io.Boolean.Input(
                    "stream_qkv",
                    default=True,
                    label_on="chunked (faster)",
                    label_off="full QKV",
                    tooltip=(
                        "Turbo speed edge: stream QKV via sol_attn_chunked with "
                        "the same uniform top-k routing. Auto-disabled when "
                        "protect is on. Falls back to sol_attn if unavailable."
                    ),
                ),
                io.Int.Input(
                    "min_seq_len",
                    default=12228,
                    min=0,
                    max=1 << 20,
                    step=1024,
                    optional=True,
                    tooltip=(
                        "Sequences shorter than this stay dense "
                        "(text-refiner / short clips). Matches PlagueKind default."
                    ),
                ),
                io.String.Input(
                    "dense_steps",
                    default="",
                    optional=True,
                    tooltip=(
                        "0-based steps forced dense, e.g. '0' or '0,1'. "
                        "Leave empty for turbo LoRAs (all-sparse)."
                    ),
                ),
                io.Int.Input(
                    "dense_last_steps",
                    default=0,
                    min=0,
                    max=8,
                    optional=True,
                    tooltip="Last N sampler steps run dense. Keep 0 for turbo.",
                ),
                io.Combo.Input(
                    "dense_backend",
                    options=list(DENSE_BACKENDS),
                    default="comfy_kitchen",
                    optional=True,
                    tooltip="Kernel for dense fall-through steps.",
                ),
                io.Boolean.Input(
                    "disable_fp16_accum",
                    default=True,
                    optional=True,
                    tooltip="Force off reduced-precision matmul reduction (H3 quality).",
                ),
                io.Boolean.Input(
                    "enabled",
                    default=True,
                    label_on="sparse",
                    label_off="dense (bypass)",
                    optional=True,
                    tooltip="Off returns the input MODEL unchanged.",
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(
        cls,
        model,
        profile=PROFILE_TURBO,
        sparsity_ratio=0.85,
        protect=PROTECT_OFF,
        stream_qkv=True,
        min_seq_len=12228,
        dense_steps="",
        dense_last_steps=0,
        dense_backend="comfy_kitchen",
        disable_fp16_accum=True,
        enabled=True,
        **_legacy,
    ) -> io.NodeOutput:
        if not enabled:
            return io.NodeOutput(model)
        try:
            patched = patch_h3_smallbig_attention(
                model,
                profile=profile,
                sparsity_ratio=sparsity_ratio,
                protect=protect,
                stream_qkv=stream_qkv,
                min_seq_len=min_seq_len,
                dense_steps=dense_steps,
                dense_last_steps=dense_last_steps,
                dense_backend=dense_backend,
                disable_fp16_accum=disable_fp16_accum,
            )
        except Exception:
            log.exception(
                "SmallBig Attention patch failed; passing model through (not sparsified)",
            )
            return io.NodeOutput(model)
        return io.NodeOutput(patched)


__all__ = [
    "BLOCK_SIZE",
    "CATEGORY",
    "DENSE_BACKENDS",
    "DISPLAY_NAME",
    "KeystoneSmallBigAttention",
    "HEAD_DIM",
    "NODE_ID",
    "PROFILE_PROTECTED",
    "PROFILE_TURBO",
    "PROFILES",
    "PROTECT_FULL",
    "PROTECT_LANG_AUDIO",
    "PROTECT_MODES",
    "PROTECT_OFF",
    "RuntimeState",
    "kitchen_route_kwargs",
    "make_attention_override",
    "make_h3_block_patch",
    "parse_dense_steps",
    "patch_h3_smallbig_attention",
    "protected_block_indices",
    "resolve_protect",
]
