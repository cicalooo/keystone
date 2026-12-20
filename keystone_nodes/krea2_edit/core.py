"""Keystone Krea 2 Edit core: training-matched reference geometry, grounding, and native-forward patches.

Ported from Kredit (https://github.com/conradlocke/kredit, Apache-2.0) into
Keystone's GPL-3.0 ComfyUI node pack, with AUX prompt weighting omitted.

The edit path does not replace ComfyUI's Krea 2 forward. Reference latents are carried
by conditioning (``reference_latents`` / ``reference_latents_method="index"``); the
native forward builds ``[text | target | refs...]`` and returns target tokens only.
Two lightweight model patches add only the parts native Krea 2 does not expose:

* ``post_input`` — exact fit centering and per-reference RoPE placement.
* ``attn1_patch`` / ``optimized_attention_override`` — per-reference attention boost/mask.
"""
from __future__ import annotations

import inspect
import math
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.patcher_extension
import comfy.utils

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

ALIGNED = "aligned (trained)"
BESIDE = "beside (right of target)"
BAG = "bag of features"
AUTO = "auto (recipe)"
REF_POSITIONS = [ALIGNED, BESIDE, BAG]

FIT_MODES = ["fit", "crop (legacy)"]
NEGATIVE_MODES = ["grounded (trained)", "text-only"]

RECIPES = [
    "auto",
    "identity v1.2",
    "identity v2 restage",
    "identity v2 face-lock",
    "general v2",
]

# Guidance only; the widget is never silently overridden.
RECIPE_BOOST_HINTS = {
    "identity v1.2": 4.0,
    "identity v2 restage": 2.0,
    "identity v2 face-lock": 1.5,
    "general v2": 4.0,
}

DEFAULT_SYSTEM_PROMPT = (
    "Describe the image by detailing the color, shape, size, "
    "texture, quantity, text, spatial relationships of the objects and background:"
)

# Terminal forward wrappers from other edit packs. Native reference latents and
# post_input patches are bypassed by those, so edit work must refuse them.
TERMINAL_WRAPPER_KEYS = ("krea2_edit", "uniedit", "uniedit_legacy")

_BIAS_CACHE_MAX = 2
_FLASH_CAP_CACHE: dict[int, bool] = {}
_IMAGE_GRID = 28  # Qwen3-VL vision patch 14 x merge 2


# ---------------------------------------------------------------------------
# Tensor / model helpers
# ---------------------------------------------------------------------------


def to_4d(value: torch.Tensor) -> torch.Tensor:
    """(B,C,T,H,W) -> (B*T,C,H,W); pass 4D through."""
    if value.ndim == 5:
        b, c, t, h, w = value.shape
        return value.reshape(b * t, c, h, w)
    return value


def padded_grid(h: int, w: int, patch: int) -> tuple[int, int]:
    return (math.ceil(int(h) / patch), math.ceil(int(w) / patch))


def latent_channels(model) -> int:
    try:
        value = getattr(model.model.latent_format, "latent_channels", 16)
        return int(value)
    except Exception:
        return 16


def empty_latent(model, width: int, height: int, batch_size: int = 1) -> dict:
    """Same contract as EmptySD3LatentImage, owned by KeystoneKrea2Edit."""
    channels = latent_channels(model)
    latent = torch.zeros(
        [max(1, int(batch_size)), channels, int(height) // 8, int(width) // 8],
        device=comfy.model_management.intermediate_device(),
        dtype=comfy.model_management.intermediate_dtype(),
    )
    return {"samples": latent, "downscale_ratio_spacial": 8}


def all_attrs(obj, names: Sequence[str]) -> bool:
    return all(hasattr(obj, name) for name in names)


_KREA2_REQUIRED = (
    "_forward", "_unpack_context", "first", "last", "txtfusion", "txtmlp",
    "pe_embedder", "blocks", "patch", "channels", "tdim",
)


def find_krea2_dit(model) -> Optional[Any]:
    """Return the raw SingleStreamDiT that the sampling forward receives."""
    dm0 = getattr(model, "model", None)
    if dm0 is None:
        return None
    inner = getattr(dm0, "diffusion_model", None)
    if inner is None:
        inner = getattr(dm0, "model", None)
    if inner is not None and all_attrs(inner, _KREA2_REQUIRED):
        return inner
    if all_attrs(dm0, _KREA2_REQUIRED):
        return dm0
    return None


def _forward_accepts_ref_latents(dm) -> bool:
    try:
        params = inspect.signature(dm._forward).parameters
    except (TypeError, ValueError):
        return False
    return "ref_latents" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def dm_wrappers(model) -> dict:
    transformer_options = getattr(model, "model_options", {}).get("transformer_options", {})
    return transformer_options.get("wrappers", {}).get(
        comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, {}
    )


def terminal_wrappers(model) -> list[str]:
    wrappers = dm_wrappers(model)
    return [key for key in TERMINAL_WRAPPER_KEYS if wrappers.get(key)]


def existing_krea2_patches(model) -> bool:
    transformer_options = getattr(model, "model_options", {}).get("transformer_options", {})
    if not isinstance(transformer_options, dict):
        return False
    if getattr(transformer_options.get("optimized_attention_override"), "_keystone_krea2_patch", False):
        return True
    patches = transformer_options.get("patches", {})
    for name in ("post_input", "attn1_patch"):
        for patch in patches.get(name, []) or []:
            if getattr(patch, "_keystone_krea2_patch", False):
                return True
    return False


def assert_krea2_available(model, need_native_refs: bool) -> Any:
    dm = find_krea2_dit(model)
    if dm is None:
        raise RuntimeError(
            "[KeystoneKrea2Edit] the connected model is not a Krea 2 SingleStreamDiT. "
            "Connect a Krea 2 Turbo/Raw/Kroma model (with an edit LoRA) through KeystoneKrea2Edit."
        )
    if need_native_refs and not _forward_accepts_ref_latents(dm):
        raise RuntimeError(
            "[KeystoneKrea2Edit] this ComfyUI build's Krea 2 forward does not expose native "
            "reference latents (`ref_latents`)."
        )
    return dm


# ---------------------------------------------------------------------------
# Pixel / latent source fitting (byte-identical to the trainer's _fit_prep)
# ---------------------------------------------------------------------------


def _vae_encode(vae, pixels: torch.Tensor) -> torch.Tensor:
    """VAE encode with a tiled retry on CUDA OOM."""
    try:
        return vae.encode(pixels)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        print(
            f"[KeystoneKrea2Edit] VAE encode OOM at {tuple(pixels.shape)} — retrying tiled",
            flush=True,
        )
        torch.cuda.empty_cache()
        if hasattr(vae, "encode_tiled"):
            return vae.encode_tiled(pixels)
        from comfy.ldm.vae import tiled_encode

        return tiled_encode(vae, pixels)


def fit_encode_image(
    image: torch.Tensor,
    vae,
    latent_h: int,
    latent_w: int,
    fit_mode: str = "fit",
) -> torch.Tensor:
    """Fit a source IMAGE to the target grid in pixel space, then VAE-encode.

    ``fit`` is the protocol the v1.2/v2 LoRAs were trained with:
      * near-matched aspect ratio (<=8% off): minimal center-crop, fill the grid;
      * genuine mismatch: AR-preserving resize with the trainer's /16 floor snap
        capped at the target, then center-crop so no axis is squashed.
    ``crop (legacy)`` is the v1/v1.1 geometry: center-crop to target AR, then resize.
    """
    ih, iw = int(image.shape[1]), int(image.shape[2])
    px_h, px_w = int(latent_h) * 8, int(latent_w) * 8

    if fit_mode == "fit":
        scale = min(px_h / ih, px_w / iw)
        if scale < 0.5:
            print(
                f"[KeystoneKrea2Edit] WARNING: source {iw}x{ih} is smaller than the output "
                f"{px_w}x{px_h} (upscaled x{1.0 / scale:.1f}); outside the trained range.",
                flush=True,
            )
        crop_tol = 0.08
        if ih * scale >= px_h * (1.0 - crop_tol) and iw * scale >= px_w * (1.0 - crop_tol):
            s = max(px_h / ih, px_w / iw)
            ch = min(ih, int(round(px_h / s)))
            cw = min(iw, int(round(px_w / s)))
            nh, nw = px_h, px_w
        else:
            nh = min(max(16, int(ih * scale) // 16 * 16), max(16, px_h // 16 * 16))
            nw = min(max(16, int(iw * scale) // 16 * 16), max(16, px_w // 16 * 16))
            ch = min(ih, max(1, int(round(nh / scale))))
            cw = min(iw, max(1, int(round(nw / scale))))
    else:
        scale = max(px_h / ih, px_w / iw)
        if scale > 2.0:
            print(
                f"[KeystoneKrea2Edit] WARNING: source {iw}x{ih} is smaller than the output "
                f"{px_w}x{px_h} (upscaled x{scale:.1f}); outside the trained range.",
                flush=True,
            )
        ch = min(ih, int(round(px_h / scale)))
        cw = min(iw, int(round(px_w / scale)))
        nh, nw = px_h, px_w

    y0, x0 = (ih - ch) // 2, (iw - cw) // 2
    crop = image[:, y0:y0 + ch, x0:x0 + cw, :3]
    if ch == nh and cw == nw:
        pixels = crop.float().clamp(0.0, 1.0)
    else:
        img = crop.movedim(-1, 1).float()
        img = F.interpolate(img, size=(nh, nw), mode="bicubic", antialias=True).clamp_(0.0, 1.0)
        pixels = img.movedim(1, -1)
    return _vae_encode(vae, pixels)


def fit_latent(src: torch.Tensor, latent_h: int, latent_w: int) -> torch.Tensor:
    """Latent-path fit: center-crop to target AR, then bilinear resize."""
    src = to_4d(src)
    sh, sw = src.shape[-2], src.shape[-1]
    if (sh, sw) == (latent_h, latent_w):
        return src
    s = max(latent_h / sh, latent_w / sw)
    ch = min(sh, int(round(latent_h / s)))
    cw = min(sw, int(round(latent_w / s)))
    y0, x0 = (sh - ch) // 2, (sw - cw) // 2
    src = src[..., y0:y0 + ch, x0:x0 + cw]
    return F.interpolate(src.float(), size=(latent_h, latent_w), mode="bilinear")


# ---------------------------------------------------------------------------
# Grounding / prompt encoding
# ---------------------------------------------------------------------------


def prep_grounding_image(image: torch.Tensor, grounding_px: int) -> torch.Tensor:
    """Qwen3-VL input prep: cap longest side and snap to the 28px vision grid."""
    samples = image[:1, :, :, :3].movedim(-1, 1)  # B,H,W,C -> B,C,H,W
    h, w = samples.shape[2], samples.shape[3]
    if grounding_px and max(h, w) > grounding_px:
        scale = float(grounding_px) / max(h, w)
        nw = max(_IMAGE_GRID, round(w * scale) // _IMAGE_GRID * _IMAGE_GRID)
        nh = max(_IMAGE_GRID, round(h * scale) // _IMAGE_GRID * _IMAGE_GRID)
        samples = comfy.utils.common_upscale(samples, nw, nh, "area", "disabled")
    return samples.movedim(1, -1)


def prompt_template(n_images: int, system_prompt: str = "") -> str:
    system = system_prompt.strip() or DEFAULT_SYSTEM_PROMPT
    vision = "<|vision_start|><|image_pad|><|vision_end|>" * max(0, int(n_images))
    return (
        "<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n"
        + vision + "{}<|im_end|>\n<|im_start|>assistant\n"
    )


def tokenize(clip, text: str, images: Optional[list] = None, system_prompt: str = ""):
    if images:
        return clip.tokenize(
            text,
            images=images,
            llama_template=prompt_template(len(images), system_prompt),
        )
    return clip.tokenize(text)


def encode_prompt(clip, text: str, images: Optional[list] = None, system_prompt: str = ""):
    tokens = tokenize(clip, text, images=images, system_prompt=system_prompt)
    return clip.encode_from_tokens_scheduled(tokens), tokens


def encode_prompt_pair(
    clip,
    positive_text: str,
    images: Optional[list] = None,
    system_prompt: str = "",
    negative_grounded: bool = False,
):
    """Encode positive and negative prompts, reusing vision tower outputs when grounded."""
    if negative_grounded and images:
        if positive_text == "":
            positive, positive_tokens = encode_prompt(
                clip, "", images=images, system_prompt=system_prompt
            )
            negative = [[entry[0], dict(entry[1] or {})] for entry in positive]
            return positive, positive_tokens, negative

        csm = getattr(clip, "cond_stage_model", None)
        clip_attr = getattr(csm, "clip", None)
        submodel = getattr(csm, clip_attr, None) if isinstance(clip_attr, str) else None
        transformer = getattr(submodel, "transformer", None)
        orig_preprocess = getattr(transformer, "preprocess_embed", None)

        if callable(orig_preprocess):
            vision_cache: dict = {}

            def cached_preprocess(embed, *args, **kwargs):
                if (
                    isinstance(embed, dict)
                    and embed.get("type") == "image"
                    and torch.is_tensor(embed.get("data"))
                ):
                    dev = kwargs.get("device", args[0] if args else None)
                    key = (id(embed["data"]), str(dev))
                    cached = vision_cache.get(key)
                    if cached is not None:
                        return cached
                    res = orig_preprocess(embed, *args, **kwargs)
                    vision_cache[key] = res
                    return res
                return orig_preprocess(embed, *args, **kwargs)

            had_attr = "preprocess_embed" in getattr(transformer, "__dict__", {})
            transformer.preprocess_embed = cached_preprocess
            try:
                positive, positive_tokens = encode_prompt(
                    clip, positive_text, images=images, system_prompt=system_prompt
                )
                negative, _ = encode_prompt(
                    clip, "", images=images, system_prompt=system_prompt
                )
            finally:
                if had_attr:
                    transformer.preprocess_embed = orig_preprocess
                else:
                    delattr(transformer, "preprocess_embed")
            return positive, positive_tokens, negative

        positive, positive_tokens = encode_prompt(
            clip, positive_text, images=images, system_prompt=system_prompt
        )
        negative, _ = encode_prompt(
            clip, "", images=images, system_prompt=system_prompt
        )
        return positive, positive_tokens, negative

    positive, positive_tokens = encode_prompt(
        clip, positive_text, images=images or None, system_prompt=system_prompt
    )
    if positive_text == "" and not images:
        negative = [[entry[0], dict(entry[1] or {})] for entry in positive]
    else:
        negative, _ = encode_prompt(clip, "")
    return positive, positive_tokens, negative


def attach_reference_latents(conditioning, references: Sequence[torch.Tensor]):
    """Attach raw reference latents to every conditioning entry.

    The model's own ``extra_conds`` applies ``process_latent_in`` exactly once.
    """
    if not references:
        return conditioning
    output = []
    for entry in conditioning:
        tensor, meta = entry[0], entry[1]
        meta = dict(meta or {})
        meta["reference_latents"] = list(references)
        meta["reference_latents_method"] = "index"
        output.append([tensor, meta])
    return output


# ---------------------------------------------------------------------------
# Reference placement
# ---------------------------------------------------------------------------


def resolve_reference_modes(
    recipe: str,
    n_refs: int,
    last_option: str,
    first_option: str,
) -> tuple[list[str], list[str]]:
    """Return (modes, notes). v1.2 is hard-aligned; v2 presets seed placement."""
    if n_refs <= 0:
        return [], []

    notes: list[str] = []
    last_default = ALIGNED
    first_default = ALIGNED

    if recipe == "identity v2 restage":
        last_default = BESIDE
    elif recipe == "identity v2 face-lock":
        last_default = ALIGNED
    elif recipe == "general v2":
        last_default = ALIGNED
    elif recipe == "identity v1.2":
        last_default = ALIGNED

    last = last_default if last_option == AUTO else last_option
    first = first_default if first_option == AUTO else first_option

    if recipe == "identity v1.2":
        forced = []
        if last != ALIGNED:
            forced.append(f"last={last!r}")
            last = ALIGNED
        if n_refs > 1 and first != ALIGNED:
            forced.append(f"first={first!r}")
            first = ALIGNED
        if forced:
            notes.append(
                "identity v1.2 is aligned-only; forced aligned (ignored "
                + ", ".join(forced) + ")."
            )

    if recipe == "general v2" and n_refs > 1:
        notes.append("general v2 is documented as single-image only; 2 references are wired.")

    if n_refs == 1:
        return [last], notes
    return [first] * (n_refs - 1) + [last], notes


def position_patch_needed(
    modes: Sequence[str],
    ref_latents: Sequence[torch.Tensor],
    target_h: int,
    target_w: int,
    patch: int,
) -> bool:
    if any(mode != ALIGNED for mode in modes):
        return True
    target_grid = padded_grid(target_h, target_w, patch)
    for ref in ref_latents:
        ref = to_4d(ref)
        if padded_grid(ref.shape[-2], ref.shape[-1], patch) != target_grid:
            return True
    return False


def make_position_patch(modes: Sequence[str]):
    """Build the ``post_input`` patch that adjusts only reference RoPE positions."""
    modes = tuple(modes)

    def keystone_krea2_position_patch(data):
        transformer_options = data.get("transformer_options", {}) or {}
        ref_lengths = transformer_options.get("reference_image_num_tokens")
        ids = data.get("img_ids")
        if not ref_lengths or ids is None:
            return data

        total_refs = int(sum(ref_lengths))
        target_tokens = int(ids.shape[1]) - total_refs
        if target_tokens <= 0:
            return data

        new_ids = ids.clone()
        target_ids = new_ids[0, :target_tokens]
        target_h = target_ids[:, 1].amax() + 1.0
        target_w = target_ids[:, 2].amax() + 1.0

        cursor = target_tokens
        x0 = target_w
        for index, length_raw in enumerate(ref_lengths):
            length = int(length_raw)
            ref_slice = new_ids[:, cursor:cursor + length]
            cursor += length
            mode = modes[index] if index < len(modes) else ALIGNED

            if mode == ALIGNED:
                ref_h = ref_slice[0, :, 1].amax() + 1.0
                ref_w = ref_slice[0, :, 2].amax() + 1.0
                ref_slice[..., 1].add_(torch.clamp_min((target_h - ref_h) * 0.5, 0.0))
                ref_slice[..., 2].add_(torch.clamp_min((target_w - ref_w) * 0.5, 0.0))
            elif mode == BESIDE:
                ref_slice[..., 2].sub_(ref_slice[0, :, 2].amin()).add_(x0)
                x0 = ref_slice[0, :, 2].amax() + 1.0
            elif mode == BAG:
                ref_slice[..., 1] = (target_h - 1.0) * 0.5
                ref_slice[..., 2] = (target_w - 1.0) * 0.5
            else:
                raise ValueError(f"[KeystoneKrea2Edit] unknown reference placement {mode!r}")

        output = dict(data)
        output["img_ids"] = new_ids
        return output

    keystone_krea2_position_patch._keystone_krea2_patch = True
    keystone_krea2_position_patch._keystone_krea2_kind = "position"
    keystone_krea2_position_patch._keystone_krea2_modes = modes
    return keystone_krea2_position_patch


# ---------------------------------------------------------------------------
# Attention patch: reference boost / masks
# ---------------------------------------------------------------------------


def mask_token_columns(mask: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
    m = mask[:1]
    if m.ndim == 2:
        m = m[None]
    m = F.interpolate(m[None].float(), size=(grid_h, grid_w), mode="area")[0, 0]
    return torch.nonzero(m.reshape(-1) > 0.5, as_tuple=True)[0]


def _normalise_mask_ndim(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim == 2:
        return mask[None, None, :, :]
    if mask.ndim == 3:
        return mask[:, None, :, :]
    return mask


def _compose_mask(existing, bias: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if existing is None:
        return bias
    if existing.dtype == torch.bool:
        existing = _normalise_mask_ndim(existing).to(bias.device)
        additive = torch.zeros(existing.shape, dtype=dtype, device=bias.device)
        additive = additive.masked_fill(~existing, torch.finfo(dtype).min)
        return additive + bias
    existing = _normalise_mask_ndim(existing).to(device=bias.device, dtype=dtype)
    return existing + bias


def _build_dense_bias(
    seq_len: int,
    text_len: int,
    ref_lengths: Sequence[int],
    boosts: Sequence[float],
    mask_cols: Sequence[Optional[torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    target_len = int(seq_len) - int(sum(ref_lengths)) - int(text_len)
    if target_len <= 0:
        return None
    bias = torch.zeros((1, 1, seq_len, seq_len), device=device, dtype=dtype)
    offset = int(text_len) + target_len
    any_bias = False
    for index, boost in enumerate(boosts):
        if index >= len(ref_lengths):
            break
        length = int(ref_lengths[index])
        if abs(boost - 1.0) <= 1e-9:
            cols = None
        elif index < len(mask_cols) and mask_cols[index] is not None:
            cols = offset + mask_cols[index].to(device)
        else:
            cols = torch.arange(offset, offset + length, device=device)
        if cols is not None and cols.numel() > 0:
            bias[:, :, text_len:text_len + target_len, cols] = math.log(max(boost, 1e-4))
            any_bias = True
        offset += length
    return bias if any_bias else None


def _can_use_flash_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    if not hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention"):
        return False
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        return False
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if q.ndim != 4 or q.shape[-1] > 256 or q.shape[-1] % 8 != 0:
        return False
    if k.shape[1] != v.shape[1] or q.shape[1] % k.shape[1] != 0:
        return False
    dev_idx = q.device.index if q.device.index is not None else 0
    capable = _FLASH_CAP_CACHE.get(dev_idx)
    if capable is None:
        capable = torch.cuda.get_device_capability(q.device)[0] >= 8
        _FLASH_CAP_CACHE[dev_idx] = capable
    return capable


def _build_boost_plan(
    seq_len: int,
    text_len: int,
    ref_lengths: Sequence[int],
    boosts: Sequence[float],
    mask_cols: Sequence[Optional[torch.Tensor]],
):
    total_refs = sum(int(r) for r in ref_lengths)
    target_len = int(seq_len) - total_refs - int(text_len)
    if target_len <= 0:
        return None

    ref_start = int(text_len) + target_len
    raw_groups: list[tuple[float, tuple[int, int] | torch.Tensor]] = [(0.0, (0, ref_start))]

    offset = ref_start
    any_boost = False
    for index, length_raw in enumerate(ref_lengths):
        length = int(length_raw)
        if length <= 0:
            continue
        boost = float(boosts[index]) if index < len(boosts) else 1.0
        if abs(boost - 1.0) <= 1e-9:
            raw_groups.append((0.0, (offset, offset + length)))
        else:
            log_b = math.log(max(boost, 1e-4))
            mcols = mask_cols[index] if index < len(mask_cols) else None
            if mcols is not None:
                if mcols.numel() == 0:
                    raw_groups.append((0.0, (offset, offset + length)))
                else:
                    any_boost = True
                    mcols_cpu = mcols.to(device="cpu", dtype=torch.long)
                    if mcols_cpu.numel() == length:
                        raw_groups.append((log_b, (offset, offset + length)))
                    else:
                        mask_bool = torch.ones(length, dtype=torch.bool)
                        mask_bool[mcols_cpu] = False
                        unboosted_local = torch.nonzero(mask_bool, as_tuple=True)[0]
                        if unboosted_local.numel() > 0:
                            raw_groups.append((0.0, offset + unboosted_local))
                        raw_groups.append((log_b, offset + mcols_cpu))
            else:
                any_boost = True
                raw_groups.append((log_b, (offset, offset + length)))
        offset += length

    if not any_boost:
        return None

    groups: list[tuple[float, tuple[int, int] | torch.Tensor]] = []
    for log_b, item in raw_groups:
        if (
            groups
            and isinstance(groups[-1][1], tuple)
            and isinstance(item, tuple)
            and groups[-1][0] == log_b
            and groups[-1][1][1] == item[0]
        ):
            groups[-1] = (log_b, (groups[-1][1][0], item[1]))
        else:
            groups.append((log_b, item))

    return int(text_len), target_len, tuple(groups)


def _flash_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale=None):
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    res = torch.ops.aten._scaled_dot_product_flash_attention(
        q, k, v, 0.0, False, False, scale=scale
    )
    return res[0], res[1]


def _flash_boosted_attention(
    func,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    heads: int,
    plan,
    device_idx_cache: dict,
    attn_precision,
    skip_output_reshape: bool,
    call_kwargs: dict,
) -> torch.Tensor:
    batch, q_heads, seq_len, dim_head = q.shape
    text_len, target_len, groups = plan
    ref_start = text_len + target_len
    scale = call_kwargs.get("scale", None)

    o_txt = None
    if text_len > 0:
        o_txt = func(
            q[:, :, :text_len],
            k,
            v,
            heads,
            mask=None,
            attn_precision=attn_precision,
            skip_reshape=True,
            skip_output_reshape=skip_output_reshape,
            **call_kwargs,
        )

    o_ref = None
    if ref_start < seq_len:
        o_ref = func(
            q[:, :, ref_start:],
            k,
            v,
            heads,
            mask=None,
            attn_precision=attn_precision,
            skip_reshape=True,
            skip_output_reshape=skip_output_reshape,
            **call_kwargs,
        )

    q_tgt = q[:, :, text_len:ref_start]
    o_acc = None
    lse_acc = None
    last_group = len(groups) - 1
    for g_idx, (log_b, item) in enumerate(groups):
        if isinstance(item, tuple):
            a, b = item
            kg = k[:, :, a:b]
            vg = v[:, :, a:b]
        else:
            cache_key = (id(item), str(q.device))
            dev_idx = device_idx_cache.get(cache_key)
            if dev_idx is None:
                if len(device_idx_cache) >= 8:
                    device_idx_cache.pop(next(iter(device_idx_cache)))
                dev_idx = item.to(device=q.device)
                device_idx_cache[cache_key] = dev_idx
            kg = k.index_select(2, dev_idx)
            vg = v.index_select(2, dev_idx)

        og, lseg = _flash_lse(q_tgt, kg, vg, scale=scale)
        if log_b != 0.0:
            lseg = lseg + log_b

        if o_acc is None:
            o_acc, lse_acc = og.float(), lseg
        else:
            weight = torch.sigmoid(lseg - lse_acc).unsqueeze(-1)
            o_acc = torch.lerp(o_acc, og.float(), weight)
            if g_idx != last_group:
                lse_acc = torch.logaddexp(lse_acc, lseg)

    if skip_output_reshape:
        out = torch.empty((batch, q_heads, seq_len, dim_head), device=q.device, dtype=q.dtype)
        if o_txt is not None:
            out[:, :, :text_len].copy_(o_txt)
        out[:, :, text_len:ref_start].copy_(o_acc)
        if o_ref is not None:
            out[:, :, ref_start:].copy_(o_ref)
        return out

    out = torch.empty((batch, seq_len, q_heads * dim_head), device=q.device, dtype=q.dtype)
    if o_txt is not None:
        out[:, :text_len].copy_(o_txt)
    out.view(batch, seq_len, q_heads, dim_head)[:, text_len:ref_start].copy_(
        o_acc.transpose(1, 2)
    )
    if o_ref is not None:
        out[:, ref_start:].copy_(o_ref)
    return out


def make_boost_attention_override(
    *,
    boosts: Sequence[float],
    mask_cols: Sequence[Optional[torch.Tensor]],
):
    """Exact mask-free FlashAttention-2 LSE override for target->ref boost."""
    boosts = tuple(float(b) for b in boosts)
    mask_cols = tuple(mask_cols)
    plan_cache: dict = {}
    device_idx_cache: dict = {}
    bias_cache: dict = {}

    def keystone_krea2_boost_attention_override(
        func,
        q,
        k,
        v,
        heads,
        mask=None,
        attn_precision=None,
        skip_reshape=False,
        skip_output_reshape=False,
        **kwargs,
    ):
        options = kwargs.get("transformer_options") or {}
        if "block_index" not in options:
            return func(
                q, k, v, heads, mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                **kwargs,
            )

        ref_lengths = options.get("reference_image_num_tokens")
        img_slice = options.get("img_slice")
        if not ref_lengths or not img_slice:
            return func(
                q, k, v, heads, mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                **kwargs,
            )

        seq_len = int(q.shape[2]) if skip_reshape else int(q.shape[1])
        text_len = int(img_slice[0])
        ref_tuple = tuple(int(r) for r in ref_lengths)
        plan_key = (seq_len, text_len, ref_tuple)
        if plan_key not in plan_cache:
            if len(plan_cache) >= 8:
                plan_cache.pop(next(iter(plan_cache)))
            plan_cache[plan_key] = _build_boost_plan(
                seq_len, text_len, ref_tuple, boosts, mask_cols
            )
        plan = plan_cache[plan_key]
        if plan is None:
            return func(
                q, k, v, heads, mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                **kwargs,
            )

        if mask is None and skip_reshape and _can_use_flash_lse(q, k, v):
            call_kwargs = dict(kwargs)
            call_kwargs["_inside_attn_wrapper"] = True
            return _flash_boosted_attention(
                func, q, k, v, heads, plan, device_idx_cache,
                attn_precision, skip_output_reshape, call_kwargs,
            )

        bkey = (seq_len, text_len, ref_tuple, str(v.device), str(v.dtype))
        if bkey not in bias_cache:
            if len(bias_cache) >= _BIAS_CACHE_MAX:
                bias_cache.pop(next(iter(bias_cache)))
            bias_cache[bkey] = _build_dense_bias(
                seq_len, text_len, ref_tuple, boosts, mask_cols, v.device, v.dtype
            )
        bias = bias_cache[bkey]
        composed = _compose_mask(mask, bias, v.dtype) if bias is not None else mask
        call_kwargs = dict(kwargs)
        call_kwargs["_inside_attn_wrapper"] = True
        return func(
            q, k, v, heads, mask=composed, attn_precision=attn_precision,
            skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
            **call_kwargs,
        )

    keystone_krea2_boost_attention_override._keystone_krea2_patch = True
    keystone_krea2_boost_attention_override._keystone_krea2_boost_override = True
    return keystone_krea2_boost_attention_override


def make_attention_patch(
    *,
    boosts: Sequence[float],
    mask_cols: Sequence[Optional[torch.Tensor]],
    ref_grids: Sequence[tuple[int, int]],
):
    """Unified attn1_patch: target->ref additive bias (no aux scaling)."""
    boosts = tuple(float(b) for b in boosts)
    mask_cols = tuple(mask_cols)
    ref_grids = tuple(ref_grids)
    bias_cache: dict = {}

    def keystone_krea2_attention_patch(q, k, v, pe=None, attn_mask=None, extra_options=None):
        options = extra_options or {}
        changed = {}

        if getattr(options.get("optimized_attention_override"), "_keystone_krea2_boost_override", False):
            return changed

        batch, _, seq_len, _ = v.shape
        del batch  # unused without aux branch
        ref_lengths = options.get("reference_image_num_tokens")
        img_slice = options.get("img_slice")
        if ref_lengths and img_slice:
            ref_tuple = tuple(int(r) for r in ref_lengths)
            key = (int(seq_len), int(img_slice[0]), ref_tuple, str(v.device), str(v.dtype))
            if key not in bias_cache:
                if len(bias_cache) >= _BIAS_CACHE_MAX:
                    bias_cache.pop(next(iter(bias_cache)))
                bias_cache[key] = _build_dense_bias(
                    seq_len, int(img_slice[0]), ref_tuple, boosts, mask_cols, v.device, v.dtype
                )
            bias = bias_cache[key]
            if bias is not None:
                changed["attn_mask"] = _compose_mask(attn_mask, bias, v.dtype)

        return changed

    keystone_krea2_attention_patch._keystone_krea2_patch = True
    keystone_krea2_attention_patch._keystone_krea2_kind = "attention"
    keystone_krea2_attention_patch._keystone_krea2_boosts = boosts
    keystone_krea2_attention_patch._keystone_krea2_mask_cols = mask_cols
    return keystone_krea2_attention_patch


# ---------------------------------------------------------------------------
# Model patch installation / conflict checks
# ---------------------------------------------------------------------------


def install_krea2_patches(model, position_patch=None, attention_patch=None):
    """Clone only when a patch is required; otherwise return the same model object."""
    if position_patch is None and attention_patch is None:
        return model
    if existing_krea2_patches(model):
        raise RuntimeError(
            "[KeystoneKrea2Edit] this model already carries Keystone Krea 2 edit patches. "
            "Use one KeystoneKrea2Edit node per model chain."
        )
    patched = model.clone()
    if position_patch is not None:
        patched.set_model_patch(position_patch, "post_input")
    if attention_patch is not None:
        patched.set_model_attn1_patch(attention_patch)
        boosts = getattr(attention_patch, "_keystone_krea2_boosts", ())
        if any(abs(b - 1.0) > 1e-9 for b in boosts):
            to = patched.model_options.setdefault("transformer_options", {})
            if "optimized_attention_override" not in to:
                to["optimized_attention_override"] = make_boost_attention_override(
                    boosts=boosts,
                    mask_cols=getattr(attention_patch, "_keystone_krea2_mask_cols", ()),
                )
    return patched


# ---------------------------------------------------------------------------
# Colour match (counters tone drift when the source is itself a Krea 2 render)
# ---------------------------------------------------------------------------

# BT.601 full-range RGB <-> YCbCr: brightness/contrast live in Y, cast/saturation in Cb/Cr.
_RGB_TO_YCC = torch.tensor([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])


def match_color(image: torch.Tensor, reference: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    """Give ``image`` (B,H,W,C in 0..1) the per-channel YCbCr mean and spread of ``reference``.

    An aligned identity edit re-renders its source through Krea 2 Turbo, so a source that is already a
    Turbo render picks up the model's contrast and saturation a second time ("burn"). Matching the
    output's luma/chroma statistics to the source undoes that global drift; ``strength`` blends.
    """
    strength = float(max(0.0, min(1.0, strength)))
    if strength <= 0.0:
        return image
    m = _RGB_TO_YCC.to(device=image.device, dtype=torch.float32)
    src = image[..., :3].float() @ m.T
    ref = reference[:1, ..., :3].float().to(image.device) @ m.T
    dims = (1, 2)
    mu_s, sd_s = src.mean(dim=dims, keepdim=True), src.std(dim=dims, keepdim=True).clamp_min(1e-5)
    mu_r, sd_r = ref.mean(dim=dims, keepdim=True), ref.std(dim=dims, keepdim=True)
    matched = (src - mu_s) / sd_s * sd_r + mu_r
    out = torch.lerp(src, matched, strength) @ torch.linalg.inv(m).T
    out = out.clamp(0.0, 1.0).to(image.dtype)
    if image.shape[-1] > 3:
        out = torch.cat([out, image[..., 3:]], dim=-1)
    return out
