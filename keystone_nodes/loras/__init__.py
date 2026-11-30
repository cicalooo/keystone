"""CF Loras: stacked multi-LoRA loader (ported from ComfyUI-Krea2-PowerLoraStack).

Key mapping is ComfyUI core's UNet path (``comfy.lora.model_lora_keys_unet`` +
``comfy.lora_convert.convert_lora``), so every image architecture core knows
works.  :mod:`.keymap` only adds the Krea 2 spellings core does not resolve;
:mod:`.branch` keeps quantized weights exact.  Model path only — text-encoder
keys in a LoRA file are ignored (no CLIP in/out).
"""
