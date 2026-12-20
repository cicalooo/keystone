"""Keystone Krea 2 Edit V3 nodes (ported from Kredit, AUX prompt omitted)."""
from __future__ import annotations

from typing import Optional

import torch
from comfy_api.latest import io

from . import core

KeystoneKrea2OptionsType = io.Custom("KEYSTONE_KREA2_OPTIONS")

_OPTION_DEFAULTS = {
    "fit_mode": "fit",
    "ref_position": core.AUTO,
    "ref_position_first": core.AUTO,
    "ref_boost_first": 1.0,
    "ref_mask": None,
    "ref_mask_first": None,
    "source_latent": None,
    "reference_latent": None,
    "target_latent": None,
    "negative_mode": "text-only",
    "system_prompt": "",
    "bypass_edit": False,
    "verbose": False,
}


class KeystoneKrea2EditOptions(io.ComfyNode):
    """Advanced and mask settings for KeystoneKrea2Edit."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KeystoneKrea2EditOptions",
            display_name="Keystone Krea2 Edit Options",
            category="Keystone/Krea2",
            description=(
                "Optional pipeline settings for Keystone Krea 2 Edit: fit mode, per-reference "
                "placement, first-reference boost, reference masks, pre-encoded latents, "
                "target-latent override, system prompt, negative grounding, bypass, and logging."
            ),
            inputs=[
                io.Combo.Input(
                    "fit_mode",
                    options=core.FIT_MODES,
                    default="fit",
                    tooltip="fit = v1.2/v2 training geometry. crop (legacy) = v1/v1.1 center-crop geometry.",
                ),
                io.Combo.Input(
                    "ref_position",
                    options=[core.AUTO] + core.REF_POSITIONS,
                    default=core.AUTO,
                    tooltip="Placement of the LAST reference (reference_image if wired, otherwise source_image).",
                ),
                io.Combo.Input(
                    "ref_position_first",
                    options=[core.AUTO] + core.REF_POSITIONS,
                    default=core.AUTO,
                    tooltip="Placement of the FIRST reference (source_image when both images are wired).",
                ),
                io.Float.Input(
                    "ref_boost_first",
                    default=1.0,
                    min=0.0,
                    max=1000.0,
                    step=0.01,
                    round=0.001,
                    tooltip="Attention boost for the first reference (scene). 1.0 = off.",
                ),
                io.Mask.Input(
                    "ref_mask",
                    optional=True,
                    tooltip="Region of the LAST reference that ref_boost applies to. Empty = whole reference.",
                ),
                io.Mask.Input(
                    "ref_mask_first",
                    optional=True,
                    tooltip="Region of the FIRST reference that ref_boost_first applies to (two references only).",
                ),
                io.Latent.Input(
                    "source_latent",
                    optional=True,
                    tooltip="Advanced pre-encoded latent for source slot. Pixel (source_image + vae) wins.",
                ),
                io.Latent.Input(
                    "reference_latent",
                    optional=True,
                    tooltip="Advanced pre-encoded latent for reference slot. Pixel (reference_image + vae) wins.",
                ),
                io.Latent.Input(
                    "target_latent",
                    optional=True,
                    tooltip="Advanced: use this latent instead of the embedded empty latent.",
                ),
                io.Combo.Input(
                    "negative_mode",
                    options=core.NEGATIVE_MODES,
                    default="text-only",
                    tooltip="text-only skips the second vision encode (recommended for Turbo CFG 1.0). "
                            "grounded (trained) encodes empty prompt + same images for CFG > 1.",
                ),
                io.String.Input(
                    "system_prompt",
                    multiline=True,
                    default="",
                    tooltip="Override the Qwen3-VL grounding system prompt. Empty = training default.",
                ),
                io.Boolean.Input(
                    "bypass_edit",
                    default=False,
                    tooltip="Force pure T2I: ignore source/reference images and latents, encode text-only, leave model unpatched.",
                ),
                io.Boolean.Input(
                    "verbose",
                    default=False,
                    tooltip="Print resolved recipe, placement, and slot geometry.",
                ),
            ],
            outputs=[KeystoneKrea2OptionsType.Output(display_name="options")],
        )

    @classmethod
    def execute(
        cls,
        fit_mode="fit",
        ref_position=core.AUTO,
        ref_position_first=core.AUTO,
        ref_boost_first=1.0,
        ref_mask=None,
        ref_mask_first=None,
        source_latent=None,
        reference_latent=None,
        target_latent=None,
        negative_mode="text-only",
        system_prompt="",
        bypass_edit=False,
        verbose=False,
    ) -> io.NodeOutput:
        return io.NodeOutput({
            "fit_mode": fit_mode,
            "ref_position": ref_position,
            "ref_position_first": ref_position_first,
            "ref_boost_first": float(ref_boost_first),
            "ref_mask": ref_mask,
            "ref_mask_first": ref_mask_first,
            "source_latent": source_latent,
            "reference_latent": reference_latent,
            "target_latent": target_latent,
            "negative_mode": negative_mode,
            "system_prompt": system_prompt,
            "bypass_edit": bool(bypass_edit),
            "verbose": bool(verbose),
        })


class KeystoneColorMatch(io.ComfyNode):
    """Pull an edited image's tone back to its source image."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KeystoneColorMatch",
            display_name="Keystone Color Match",
            category="Keystone/Krea2",
            search_aliases=["color match", "colour match", "burn fix", "tone match"],
            description=(
                "Matches the image's brightness, contrast, colour cast and saturation (YCbCr mean and "
                "spread) to the reference. Fixes the burnt look when the edit source is itself a render."
            ),
            inputs=[
                io.Image.Input("image", tooltip="The decoded edit result."),
                io.Image.Input("reference", tooltip="The edit's source image (first item is used)."),
                io.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.05,
                               tooltip="1 = full match, 0 = unchanged."),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, image, reference, strength=1.0) -> io.NodeOutput:
        return io.NodeOutput(core.match_color(image, reference, strength))


class KeystoneKrea2Edit(io.ComfyNode):
    """Krea 2 edit/T2I all-in-one: grounded encode, native reference path, model patch, latent."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KeystoneKrea2Edit",
            display_name="Keystone Krea2 Edit",
            category="Keystone/Krea2",
            search_aliases=["krea2 edit", "krea edit", "kredit", "identity edit", "krea2", "keystone krea2"],
            description=(
                "Krea 2 Turbo edit and T2I in one node. Pre-encodes references at target size, "
                "grounds the prompt with Qwen3-VL, attaches native Krea 2 reference latents, and "
                "emits the target empty latent. No source/reference images = untouched T2I passthrough."
            ),
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="Krea 2 Turbo (or compatible Krea 2 DiT) with an edit LoRA for edit work. "
                            "For pure T2I the model is passed through untouched.",
                ),
                io.Clip.Input(
                    "clip",
                    tooltip="Qwen3-VL 4B text encoder loaded with CLIPLoader type 'krea2'.",
                ),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Main edit instruction or T2I prompt.",
                ),
                io.Combo.Input(
                    "recipe",
                    options=core.RECIPES,
                    default="auto",
                    tooltip="Task preset / placement seeding (never auto-detects the LoRA).",
                ),
                io.Float.Input(
                    "ref_boost",
                    default=2.0,
                    min=0.0,
                    max=1000.0,
                    step=0.01,
                    round=0.001,
                    tooltip="Attention boost for the last/only reference. 1.0 = exact no-op.",
                ),
                io.Int.Input(
                    "grounding_px",
                    default=768,
                    min=0,
                    max=4096,
                    step=64,
                    tooltip="Longest side of each image fed to Qwen3-VL. 0 = native. 768 = v1.2/v2 default.",
                ),
                io.Vae.Input(
                    "vae",
                    optional=True,
                    tooltip="Encodes source/reference images in pixel space at exact target size before sampling.",
                ),
                io.Image.Input(
                    "source_image",
                    optional=True,
                    tooltip="Primary image / scene (frame 1). With a second reference, this is the scene/base.",
                ),
                io.Image.Input(
                    "reference_image",
                    optional=True,
                    tooltip="Optional second reference (person/subject, frame 2).",
                ),
                io.Int.Input(
                    "width",
                    default=1024,
                    min=64,
                    max=4096,
                    step=16,
                    display_mode=io.NumberDisplay.number,
                    tooltip="Output width in pixels; must be a multiple of 16.",
                ),
                io.Int.Input(
                    "height",
                    default=1024,
                    min=64,
                    max=4096,
                    step=16,
                    display_mode=io.NumberDisplay.number,
                    tooltip="Output height in pixels; must be a multiple of 16.",
                ),
                io.Int.Input(
                    "batch_size",
                    default=1,
                    min=1,
                    max=16,
                    step=1,
                    tooltip="Batch size of the embedded empty latent.",
                ),
                KeystoneKrea2OptionsType.Input(
                    "options",
                    optional=True,
                    tooltip="Optional Keystone Krea2 Edit Options node for advanced/mask settings.",
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model"),
                io.Conditioning.Output(display_name="positive"),
                io.Conditioning.Output(display_name="negative"),
                io.Latent.Output(display_name="latent"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        clip,
        prompt,
        recipe="auto",
        ref_boost=2.0,
        grounding_px=768,
        vae=None,
        source_image=None,
        reference_image=None,
        width=1024,
        height=1024,
        batch_size=1,
        options=None,
    ) -> io.NodeOutput:
        opts = dict(_OPTION_DEFAULTS)
        if options:
            opts.update(options)

        if core.existing_krea2_patches(model):
            raise RuntimeError(
                "[KeystoneKrea2Edit] the connected model already carries Keystone Krea 2 patches. "
                "Use one KeystoneKrea2Edit node per model chain."
            )

        fit_mode = opts["fit_mode"]
        if fit_mode not in core.FIT_MODES:
            raise ValueError(f"[KeystoneKrea2Edit] unknown fit_mode {fit_mode!r}")
        negative_mode = opts["negative_mode"]
        if negative_mode not in core.NEGATIVE_MODES:
            raise ValueError(f"[KeystoneKrea2Edit] unknown negative_mode {negative_mode!r}")
        if recipe not in core.RECIPES:
            print(f"[KeystoneKrea2Edit] WARNING: unknown recipe {recipe!r}; treating as auto.", flush=True)
            recipe = "auto"
        for key in ("ref_position", "ref_position_first"):
            if opts[key] not in [core.AUTO] + core.REF_POSITIONS:
                print(
                    f"[KeystoneKrea2Edit] WARNING: unknown {key} {opts[key]!r}; using auto.",
                    flush=True,
                )
                opts[key] = core.AUTO

        verbose = bool(opts.get("verbose"))
        bypass_edit = bool(opts.get("bypass_edit"))
        system_prompt = str(opts.get("system_prompt") or "")

        # ------------------------------------------------------------- target latent
        target_latent = opts.get("target_latent")
        if target_latent is not None:
            if "samples" not in target_latent:
                raise ValueError("[KeystoneKrea2Edit] target_latent has no 'samples' key.")
            samples = target_latent["samples"]
            latent_h, latent_w = int(samples.shape[-2]), int(samples.shape[-1])
            if int(width) != latent_w * 8 or int(height) != latent_h * 8:
                print(
                    f"[KeystoneKrea2Edit] target_latent overrides width/height: using "
                    f"{latent_w * 8}x{latent_h * 8}px (widgets {int(width)}x{int(height)}).",
                    flush=True,
                )
        else:
            if int(width) % 16 != 0 or int(height) % 16 != 0:
                raise ValueError(
                    f"[KeystoneKrea2Edit] width/height must be a multiple of 16 (got {int(width)}x"
                    f"{int(height)}); Krea 2 patchifies 16px blocks."
                )
            if int(width) < 64 or int(height) < 64:
                raise ValueError("[KeystoneKrea2Edit] width/height must be at least 64.")
            target_latent = core.empty_latent(model, int(width), int(height), int(batch_size))
            samples = target_latent["samples"]
            latent_h, latent_w = int(samples.shape[-2]), int(samples.shape[-1])

        pixels = (latent_w * 8) * (latent_h * 8)
        if pixels > 2 * 1024 * 1024:
            print(
                f"[KeystoneKrea2Edit] WARNING: output is {latent_w * 8}x{latent_h * 8} "
                f"({pixels / (1024 * 1024):.2f} MP); the LoRAs are documented up to ~2MP.",
                flush=True,
            )

        main_text = prompt if prompt is not None else ""

        # ---------------------------------------------------------- grounding images
        ground_images = []
        if not bypass_edit:
            for label, image in (("source_image", source_image), ("reference_image", reference_image)):
                if image is None:
                    continue
                if int(image.shape[0]) > 1:
                    print(
                        f"[KeystoneKrea2Edit] WARNING: {label} batch={int(image.shape[0])}; "
                        "prompting grounds on the first item.",
                        flush=True,
                    )
                ground_images.append(core.prep_grounding_image(image, int(grounding_px)))

        positive, _positive_tokens, negative = core.encode_prompt_pair(
            clip,
            main_text,
            images=ground_images or None,
            system_prompt=system_prompt,
            negative_grounded=(negative_mode == "grounded (trained)"),
        )

        # ------------------------------------------------------------ reference slots
        source_wired = not bypass_edit and (source_image is not None or opts.get("source_latent") is not None)
        reference_wired = not bypass_edit and (reference_image is not None or opts.get("reference_latent") is not None)
        has_refs = source_wired or reference_wired

        dm = None
        if has_refs:
            dm = core.assert_krea2_available(model, need_native_refs=True)
            terminal = core.terminal_wrappers(model)
            if terminal:
                raise RuntimeError(
                    "[KeystoneKrea2Edit] the connected model already carries terminal edit wrapper(s) "
                    f"{terminal}. Remove the upstream edit patch node."
                )

        refs: list[torch.Tensor] = []
        encode_cache: dict = {}

        def slot_latent(label: str, image, latent):
            if vae is not None and image is not None:
                if latent is not None:
                    print(
                        f"[KeystoneKrea2Edit] {label}: both image+vae and advanced latent are wired; "
                        "pixel path wins.",
                        flush=True,
                    )
                key = (id(image), tuple(image.shape), latent_h, latent_w, fit_mode)
                cached = encode_cache.get(key)
                if cached is None:
                    cached = core.fit_encode_image(image, vae, latent_h, latent_w, fit_mode)
                    encode_cache[key] = cached
                return cached
            if latent is not None:
                raw = core.to_4d(latent["samples"])
                if tuple(raw.shape[-2:]) != (latent_h, latent_w):
                    raw = core.fit_latent(raw, latent_h, latent_w)
                return raw
            if image is not None:
                raise RuntimeError(
                    f"[KeystoneKrea2Edit] {label} is wired but neither 'vae' nor the matching "
                    "advanced latent is connected."
                )
            return None

        if source_wired:
            lat = slot_latent("source", source_image, opts.get("source_latent"))
            if lat is not None:
                refs.append(lat)
        if reference_wired:
            lat = slot_latent("reference", reference_image, opts.get("reference_latent"))
            if lat is not None:
                refs.append(lat)

        if refs:
            positive = core.attach_reference_latents(positive, refs)
            negative = core.attach_reference_latents(negative, refs)

        modes: list[str] = []
        if refs:
            modes, notes = core.resolve_reference_modes(
                recipe, len(refs), opts["ref_position"], opts["ref_position_first"]
            )
            for note in notes:
                print(f"[KeystoneKrea2Edit] {note}", flush=True)

        # ------------------------------------------------------------- boosts/masks
        if len(refs) == 1:
            boosts = [float(ref_boost)]
            masks = [opts.get("ref_mask")]
            if opts.get("ref_mask_first") is not None:
                print("[KeystoneKrea2Edit] ref_mask_first is ignored with one reference.", flush=True)
        elif len(refs) >= 2:
            boosts = [float(opts.get("ref_boost_first", 1.0)), float(ref_boost)]
            masks = [opts.get("ref_mask_first"), opts.get("ref_mask")]
        else:
            boosts = []
            masks = []
        boosts = [max(0.0, value) for value in boosts]

        patch = int(dm.patch) if dm is not None else 2
        ref_grids = [
            core.padded_grid(int(ref.shape[-2]), int(ref.shape[-1]), patch)
            for ref in refs
        ]
        mask_cols: list[Optional[torch.Tensor]] = []
        for index, (grid, mask) in enumerate(zip(ref_grids, masks)):
            if mask is None:
                mask_cols.append(None)
                continue
            cols = core.mask_token_columns(mask, grid[0], grid[1])
            if cols.numel() == 0:
                print(
                    f"[KeystoneKrea2Edit] WARNING: mask for reference {index + 1} has no active "
                    "pixels; its boost is a no-op.",
                    flush=True,
                )
            mask_cols.append(cols)

        position_needed = bool(refs) and core.position_patch_needed(
            modes, refs, latent_h, latent_w, patch
        )
        attention_needed = any(abs(value - 1.0) > 1e-9 for value in boosts)

        position_patch = core.make_position_patch(modes) if position_needed else None
        attention_patch = None
        if attention_needed:
            attention_patch = core.make_attention_patch(
                boosts=boosts,
                mask_cols=mask_cols,
                ref_grids=ref_grids,
            )

        model_out = core.install_krea2_patches(model, position_patch, attention_patch)

        if refs:
            mode = "edit " + "+".join(
                name for name, wired in (("source", source_wired), ("reference", reference_wired)) if wired
            )
        elif bypass_edit:
            mode = "T2I (bypass_edit)"
        elif ground_images:
            mode = "reference-only (prompt grounded, no appearance path)"
        else:
            mode = "T2I passthrough"
        print(
            f"[KeystoneKrea2Edit] {mode} {latent_w * 8}x{latent_h * 8} recipe={recipe} "
            f"refs={len(refs)} boosts={boosts if boosts else '-'} placement={modes if modes else '-'}",
            flush=True,
        )
        if verbose:
            print(
                f"[KeystoneKrea2Edit] verbose target={tuple(samples.shape)} fit={fit_mode} "
                f"negative={negative_mode} position_patch={position_needed} "
                f"attention_patch={attention_needed} ref_grids={ref_grids}",
                flush=True,
            )

        return io.NodeOutput(model_out, positive, negative, target_latent)
