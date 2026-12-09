"""Keystone Diffusion Model Loader with explicit compute_dtype and fp16 accumulation support."""
from __future__ import annotations

import logging

import comfy.sd
import comfy.utils
import folder_paths
import torch
from comfy.cli_args import args
from comfy_api.latest import io

from .loras import sidecars as h3_sidecars

LOG = logging.getLogger("Keystone.model_loader")

_DTYPE_MAP = {
    "fp8_e4m3fn": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}

_SAGE_MODES = [
    "disabled",
    "auto",
    "sageattn_qk_int8_pv_fp16_cuda",
    "sageattn_qk_int8_pv_fp16_triton",
    "sageattn_qk_int8_pv_fp8_cuda",
]


def _load_diffusion_model_keystone(
    unet_path: str,
    model_options: dict | None = None,
    extra_state_dict: str | None = None,
    disable_dynamic: bool = False,
):
    opts = {} if model_options is None else dict(model_options)
    sd, metadata = comfy.utils.load_torch_file(unet_path, return_metadata=True)
    if extra_state_dict:
        extra_sd = comfy.utils.load_torch_file(extra_state_dict)
        sd.update(extra_sd)
        del extra_sd
        prefix = comfy.sd.model_detection.unet_prefix_from_state_dict(sd)
        sd = comfy.utils.state_dict_prefix_replace(sd, {prefix: ""}, filter_keys=False)

    h3_sidecars.ensure_load_hook()
    model = comfy.sd.load_diffusion_model_state_dict(
        sd,
        model_options=opts,
        metadata=metadata,
        disable_dynamic=disable_dynamic,
    )
    if model is not None and h3_sidecars.is_h3_base(model.model) and h3_sidecars.collect(model) is None:
        extra = h3_sidecars.peel(sd, "")
        if extra:
            h3_sidecars.attach(model.model, extra)
    model.cached_patcher_init = (_load_diffusion_model_keystone, (unet_path, opts, extra_state_dict))
    return model


class KeystoneDiffusionModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KeystoneDiffusionModelLoader",
            display_name="Keystone Diffusion Model Loader",
            category="Keystone/Loaders",
            description=(
                "Loads a diffusion UNET/DiT model with explicit weight_dtype, compute_dtype, "
                "and CUDA fp16 matmul accumulation control."
            ),
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=folder_paths.get_filename_list("diffusion_models"),
                    tooltip="Diffusion model checkpoint from configured model stores.",
                ),
                io.Combo.Input(
                    "weight_dtype",
                    options=["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2", "fp16", "bf16", "fp32"],
                    default="default",
                ),
                io.Combo.Input(
                    "compute_dtype",
                    options=["default", "fp16", "bf16", "fp32"],
                    default="bf16",
                    tooltip="Compute dtype applied to the loaded model.",
                ),
                io.Boolean.Input("patch_cublaslinear", default=False),
                io.Combo.Input("sage_attention", options=_SAGE_MODES, default="disabled"),
                io.Boolean.Input(
                    "enable_fp16_accumulation",
                    default=True,
                    tooltip="Toggle torch.backends.cuda.matmul.allow_fp16_accumulation.",
                ),
                io.String.Input("extra_state_dict", optional=True, force_input=True),
            ],
            outputs=[io.Model.Output(display_name="MODEL")],
        )

    @classmethod
    def execute(
        cls,
        model_name: str,
        weight_dtype: str = "default",
        compute_dtype: str = "bf16",
        patch_cublaslinear: bool = False,
        sage_attention: str = "disabled",
        enable_fp16_accumulation: bool = True,
        extra_state_dict: str | None = None,
    ) -> io.NodeOutput:
        model_options: dict = {}
        if dtype := _DTYPE_MAP.get(weight_dtype):
            model_options["dtype"] = dtype
            LOG.info("KeystoneDiffusionModelLoader: %s weight_dtype=%s", model_name, dtype)
        if weight_dtype == "fp8_e4m3fn_fast":
            model_options["dtype"] = torch.float8_e4m3fn
            model_options["fp8_optimizations"] = True

        if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            torch.backends.cuda.matmul.allow_fp16_accumulation = bool(enable_fp16_accumulation)
        elif enable_fp16_accumulation:
            raise RuntimeError("torch.backends.cuda.matmul.allow_fp16_accumulation requires PyTorch 2.7.1+")

        if patch_cublaslinear:
            args.fast.add("cublas_ops")
        else:
            args.fast.discard("cublas_ops")

        unet_path = folder_paths.get_full_path_or_raise("diffusion_models", model_name)
        model = _load_diffusion_model_keystone(
            unet_path,
            model_options=model_options,
            extra_state_dict=extra_state_dict,
        )

        if dtype := _DTYPE_MAP.get(compute_dtype):
            model.set_model_compute_dtype(dtype)
            model.force_cast_weights = False
            LOG.info("KeystoneDiffusionModelLoader: %s compute_dtype=%s", model_name, dtype)

        if sage_attention != "disabled":
            LOG.warning(
                "KeystoneDiffusionModelLoader: sage_attention=%r requested; use KeystoneCurveAttnSparse for H3.",
                sage_attention,
            )

        return io.NodeOutput(model)
