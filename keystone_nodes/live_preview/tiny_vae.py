"""Loaders for the MiniMax H3 tiny VAE decoders.

Two checkpoint families are supported and both live in ``models/vae_approx``:

* Kijai's 2D decoder (``taeh3.safetensors`` / ``taeh3_2d_kijai.safetensors``).
  Core ComfyUI cannot build this checkpoint.  ``comfy.sd.VAE`` only recognises TAE
  state dicts by ``taesd_decoder.1.weight`` (2D TAESD) or ``decoder.22.bias``
  (TAEHV), and this decoder is a *bare* decoder whose keys are plain module
  indices -- so ``VAELoader`` reports "VAE is invalid: None".  Even with the
  prefix fixed, ``comfy.taesd.taesd.Decoder`` hardcodes a 64-wide stack with three
  upsample stages, while taeh3 is 24 latent channels, 96 wide for its first half,
  and four upsample stages (H3's VAE is 16x spatial, not 8x).

* madebyollin's TAEHV ``decoder.*`` checkpoint.  ComfyUI core can build it, but
  cannot size it for H3's 24 latent channels / 2x patch, and its temporal decoder
  produces the whole 24 fps pixel timeline (17 pixel frames per 5 latent tokens),
  which is exactly what a smooth H3 preview needs.

These decoders are decode-only.  The 2D decoder is a flat ``nn.Sequential`` keyed
by positional module index, so the architecture is recoverable from the checkpoint
itself: an index carrying ``N.conv.0.weight`` is a Block, one carrying ``N.weight``
is a conv (the bias-less ones sit right after an upsample), and the gaps are the
parameterless modules.
"""

import logging

import torch
import torch.nn as nn

import comfy.model_management
import comfy.utils
import folder_paths
from comfy.taesd.taesd import Block, Clamp, conv

NONE = "none"
AUTO = "auto"

TAE_DEVICES = ("auto", "gpu", "cpu")
TAE_DTYPES = ("auto", "float32", "float16", "bfloat16")

_DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

H3_LATENT_CHANNELS = 24

_AUTO_MISS_WARNED = False


def list_tae_decoders():
    """vae_approx filenames, prefixed with "auto" (best available) and "none"."""
    try:
        files = folder_paths.get_filename_list("vae_approx")
    except Exception:
        files = []
    return [AUTO, NONE] + list(files)


def is_taehv_state_dict(sd):
    """Whether a state dict belongs to the madebyollin TAEHV family."""
    return "decoder.1.weight" in sd and "decoder.22.bias" in sd


def _safetensors_header(path):
    """Read only a safetensors header (no tensor payload). Returns a dict."""
    try:
        import json
        import struct
        with open(path, "rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            return json.loads(handle.read(header_len))
    except Exception:
        return {}


def _safetensors_keys(path):
    """Read only a safetensors header. Returns a key set (for format detection)."""
    return set(_safetensors_header(path)) - {"__metadata__"}


def _checkpoint_channels(path):
    """(latent_channels, temporal) from a safetensors header, or (None, False)."""
    header = _safetensors_header(path)
    if not header:
        return None, False
    if "decoder.1.weight" in header:
        shape = header["decoder.1.weight"].get("shape") or []
        if len(shape) >= 2:
            return int(shape[1]), True
    for key, info in header.items():
        if key == "__metadata__":
            continue
        parts = key.split(".")
        # Flat decoders use module index 1 for the input conv; some checkpoints
        # carry a "taesd_decoder."/"decoder." prefix that the loader strips.
        if len(parts) >= 2 and parts[-2] == "1" and parts[-1] == "weight":
            shape = info.get("shape") or []
            if len(shape) >= 2:
                return int(shape[1]), False
    return None, False


def _resolve_tae_device(device):
    """Map 'auto'/'gpu'/'cpu'/None/torch.device to a torch.device.

    'auto' honours --cpu-vae and friends via vae_device(). 'gpu' forces the
    torch device, 'cpu' forces CPU.
    """
    if device is None or (isinstance(device, str) and device == "auto"):
        return comfy.model_management.vae_device()
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str):
        name = device.strip().lower()
        if name == "cpu":
            return torch.device("cpu")
        if name in ("gpu", "cuda"):
            try:
                return comfy.model_management.get_torch_device()
            except Exception:
                return torch.device("cuda")
        raise ValueError(f"unknown TAE device '{device}' (expected one of {TAE_DEVICES})")
    raise TypeError(f"bad TAE device type {type(device)}")


def _resolve_tae_dtype(dtype, device):
    """Map 'auto'/None/string/torch.dtype to a torch.dtype."""
    if dtype is None or (isinstance(dtype, str) and dtype == "auto"):
        return comfy.model_management.vae_dtype(device, [torch.float16, torch.bfloat16])
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        if key in _DTYPE_MAP:
            return _DTYPE_MAP[key]
        raise ValueError(f"unknown TAE dtype '{dtype}' (expected one of {TAE_DTYPES})")
    raise TypeError(f"bad TAE dtype type {type(dtype)}")


def build_tae_decoder(sd):
    """Reconstruct the decoder's nn.Sequential from a flat, index-keyed state dict."""
    by_index = {}
    for k, v in sd.items():
        head, _, rest = k.partition(".")
        if not head.isdigit():
            raise ValueError(f"not a flat TAE decoder state dict (unexpected key '{k}')")
        by_index.setdefault(int(head), {})[rest] = v

    modules = []
    for i in range(max(by_index) + 1):
        entry = by_index.get(i)
        if entry is None:
            # index 0 is the input Clamp, 2 the ReLU after the input conv, the rest upsamples
            modules.append(Clamp() if i == 0 else nn.ReLU() if i == 2 else nn.Upsample(scale_factor=2))
        elif "conv.0.weight" in entry:
            w = entry["conv.0.weight"]
            # only pass the kwarg when it is needed -- older ComfyUI has no midblock-GN variant
            if "pool.0.weight" in entry:
                modules.append(Block(w.shape[1], w.shape[0], use_midblock_gn=True))
            else:
                modules.append(Block(w.shape[1], w.shape[0]))
        elif "weight" in entry:
            w = entry["weight"]
            modules.append(conv(w.shape[1], w.shape[0], bias="bias" in entry))
        else:
            raise ValueError(f"unrecognized TAE decoder module at index {i}: {sorted(entry)}")
    return nn.Sequential(*modules)


class TinyVaeDecoder:
    """Decode-only 2D tiny VAE. Output is [0, 1], the TAE family's convention.

    taeh3 is 2D: it decodes each latent frame independently, so T latent frames give
    T preview frames -- the temporal compression is not undone.  That caps the visual
    rate at roughly one frame per latent token (~6-7 fps for H3 at 24 fps content),
    which is why the temporal TAEHV decoder is preferred when available.
    """

    temporal = False
    decodes_full_timeline = False

    def __init__(self, sd, device=None, dtype=None, compile=False, skip_upscale_layers=0):
        # keys may carry a "taesd_decoder."/"decoder." prefix; strip whatever is common
        first = next(iter(sd))
        if not first.split(".")[0].isdigit():
            prefix = first.split(".")[0] + "."
            sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}

        resolved_device = _resolve_tae_device(device)
        resolved_dtype = _resolve_tae_dtype(dtype, resolved_device)
        try:
            skip_upscale_layers = int(skip_upscale_layers)
        except (TypeError, ValueError, OverflowError):
            skip_upscale_layers = 0
        skip_upscale_layers = max(0, skip_upscale_layers)

        self.device = resolved_device
        self.dtype = resolved_dtype
        self.compile = bool(compile)
        model = build_tae_decoder(sd)
        model.load_state_dict(sd)
        if skip_upscale_layers > 0:
            modules = list(model)
            up_idx = [i for i, m in enumerate(modules) if isinstance(m, nn.Upsample)]
            skip_upscale_layers = min(skip_upscale_layers, len(up_idx))
            if skip_upscale_layers > 0:
                drop = set(up_idx[-skip_upscale_layers:])
                model = nn.Sequential(*[m for i, m in enumerate(modules) if i not in drop])
        self.skip_upscale_layers = skip_upscale_layers
        model.eval().to(device=self.device, dtype=self.dtype)
        for p in model.parameters():
            p.requires_grad_(False)
        # Introspect before torch.compile: the compiled OptimizedModule
        # is not subscriptable/iterable, so this must run on the Sequential.
        self.latent_channels = model[1].weight.shape[1]
        self.upscale_ratio = 2 ** sum(isinstance(m, nn.Upsample) for m in model)
        if self.compile:
            try:
                model = torch.compile(model)
            except Exception as e:
                logging.warning(
                    "[MiniMaxH3Preview] torch.compile failed (%s); using eager mode.",
                    e,
                )
                self.compile = False
        self.model = model

    def decode(self, latent):
        """[B, C, h, w] -> [B, 3, h*ratio, w*ratio], float32 on the caller's device."""
        with torch.no_grad():
            out = self.model(latent.to(device=self.device, dtype=self.dtype))
        return out.to(device=latent.device, dtype=torch.float32)

    def decode_video(self, latent, frame_indices=None, output_device="cpu"):
        """[B, C, T, h, w] -> [n, h*ratio, w*ratio, 3] float [0, 1].

        One frame at a time, each parked on `output_device` as it lands: at 16x the
        full-resolution activations are the memory peak, not the weights, and a whole
        decoded clip held on the GPU would be a second peak on top of the sampler's.
        """
        x = latent[0]
        indices = range(x.shape[1]) if frame_indices is None else frame_indices
        frames = [
            self.decode(x[:, t].unsqueeze(0))[0].movedim(0, -1).to(output_device)
            for t in indices
        ]
        return torch.stack(frames, dim=0)


class TaehvDecoder:
    """Decode-only temporal TAEHV decoder (madebyollin's ``decoder.*`` layout).

    Unlike the 2D decoder this consumes the whole latent clip and returns the true
    H3 pixel timeline: 17 pixel frames per 5 latent tokens, i.e. 124 frames for the
    default 5 s / 24 fps clip.  That is what makes accurate, smooth 24 fps previews
    possible from a tiny VAE.
    """

    temporal = True
    decodes_full_timeline = True

    def __init__(self, sd, device=None, dtype=None, compile=False, skip_upscale_layers=0):
        try:
            from comfy.taesd.taehv import TAEHV, conv as taehv_conv
        except Exception as e:  # pragma: no cover - depends on the host ComfyUI build
            raise RuntimeError(f"this ComfyUI build has no TAEHV implementation ({e})") from e

        latent_channels = sd["decoder.1.weight"].shape[1]
        # The final conv emits image_channels * patch_size**2; H3 uses a 2x patch.
        patch_size = max(1, int(round((sd["decoder.22.bias"].shape[0] / 3) ** 0.5)))
        model = TAEHV(latent_channels=latent_channels)
        if model.patch_size != patch_size:
            model.patch_size = patch_size
            model.encoder[0] = taehv_conv(3 * patch_size ** 2, model.encoder[0].out_channels)
            model.decoder[-1] = taehv_conv(model.decoder[-1].in_channels, 3 * patch_size ** 2)
        model.load_state_dict(sd)
        # Decode only.  Dropping the encoder keeps its weights off the device entirely.
        del model.encoder

        # Spatial upscales are resolution-agnostic, so dropping trailing 2x stages is
        # a legitimate speed win when the preview is downscaled for transport anyway.
        # Keep at least two stages (8x for H3, 672x384 from a 1344x768 latent) so the
        # preview is not softer than the 512px default transport.
        try:
            skip_upscale_layers = max(0, int(skip_upscale_layers))
        except (TypeError, ValueError, OverflowError):
            skip_upscale_layers = 0
        up_idx = [
            i for i, m in enumerate(model.decoder) if isinstance(m, nn.Upsample)
        ]
        skip_upscale_layers = min(skip_upscale_layers, max(0, len(up_idx) - 2))
        if skip_upscale_layers > 0:
            modules = list(model.decoder)
            drop = set(up_idx[-skip_upscale_layers:])
            model.decoder = nn.Sequential(
                *[m for i, m in enumerate(modules) if i not in drop]
            )
        self.skip_upscale_layers = skip_upscale_layers

        self.device = _resolve_tae_device(device)
        self.dtype = _resolve_tae_dtype(dtype, self.device)
        model.eval().to(device=self.device, dtype=self.dtype)
        for p in model.parameters():
            p.requires_grad_(False)
        if device is not None and str(self.device).startswith("cuda"):
            try:
                model.to(memory_format=torch.channels_last)
            except Exception:
                pass

        self.model = model
        self.latent_channels = latent_channels
        self.upscale_ratio = patch_size * 2 ** sum(
            isinstance(m, nn.Upsample) for m in model.decoder
        )
        self.compile = False
        if compile:
            logging.info(
                "[MiniMaxH3Preview] torch.compile is not used for temporal TAEHV decoders."
            )

    def decode(self, latent):
        """[B, C, h, w] -> [B, 3, h*ratio, w*ratio], float32 on the caller's device."""
        with torch.no_grad():
            out = self.model.decode(latent.to(device=self.device, dtype=self.dtype).unsqueeze(2))
        out = out[:, :, 0] if out.ndim == 5 else out
        return out.to(device=latent.device, dtype=torch.float32)

    def decode_video(self, latent, frame_indices=None, output_device="cpu"):
        """[B, C, T, h, w] -> [n, h*ratio, w*ratio, 3] float [0, 1].

        TAEHV's temporal memory blocks chain forward, so the whole clip is decoded
        and ``frame_indices`` selects pixel frames from that result.  Sampling a
        prefix would only ever show the beginning of the video.
        """
        with torch.no_grad():
            out = self.model.decode(latent[:1].to(device=self.device, dtype=self.dtype))
        # H3: [B, 3, T_pixel, H, W]; other TAEHV formats may already be [B, T, ...].
        if out.ndim == 5:
            out = out[0].movedim(0, -1)     # [3, T, H, W] -> [T, H, W, 3]
        else:
            out = out[0]
        if frame_indices is not None:
            indices = [int(i) for i in frame_indices]
            if indices:
                out = out[indices]
        if output_device is not None:
            out = out.to(output_device)
        return out


def _load_one(name, device, dtype, compile, skip_upscale_layers):
    """Load a decoder by vae_approx filename. Returns (decoder, error)."""
    path = folder_paths.get_full_path("vae_approx", name)
    if path is None:
        return None, f"'{name}' not found in models/vae_approx"
    try:
        sd = comfy.utils.load_torch_file(path, safe_load=True)
        if not sd:
            return None, "checkpoint has no tensors"
        if is_taehv_state_dict(sd):
            decoder = TaehvDecoder(
                sd, device=device, dtype=dtype, compile=compile,
                skip_upscale_layers=skip_upscale_layers,
            )
        else:
            decoder = TinyVaeDecoder(
                sd, device=device, dtype=dtype, compile=compile,
                skip_upscale_layers=skip_upscale_layers,
            )
        return decoder, None
    except Exception as e:
        return None, str(e)


def _auto_candidates():
    """vae_approx names ordered so an H3 TAEHV checkpoint wins when present.

    Only safetensors headers are read.  Files that report a non-24-channel
    decoder are skipped without loading their weights, so a folder full of
    unrelated taesd checkpoints does not make every sampling run expensive.
    """
    try:
        names = list(folder_paths.get_filename_list("vae_approx"))
    except Exception:
        return []
    ranked = {0: [], 1: [], 2: []}
    for name in names:
        path = folder_paths.get_full_path("vae_approx", name)
        channels, temporal = _checkpoint_channels(path) if path else (None, False)
        if channels == H3_LATENT_CHANNELS:
            ranked[0 if temporal else 1].append(name)
        elif channels is None:
            # Unknown format (.pth/legacy); try last if nothing inspectable is present.
            ranked[2].append(name)
    return (
        sorted(ranked[0], key=str.lower)
        + sorted(ranked[1], key=str.lower)
        + sorted(ranked[2], key=str.lower)[:3]
    )


def load_tae_decoder(name, device="auto", dtype="auto", compile=False, skip_upscale_layers=0):
    """Load by vae_approx filename (or "auto"). Returns None (and logs) if unusable."""
    global _AUTO_MISS_WARNED
    if not name or name == NONE:
        return None

    if name == AUTO:
        for candidate in _auto_candidates():
            decoder, error = _load_one(
                candidate, device, dtype, compile, skip_upscale_layers,
            )
            if decoder is None:
                continue
            if decoder.latent_channels != H3_LATENT_CHANNELS:
                logging.debug(
                    "[MiniMaxH3Preview] skipping tiny VAE '%s': %d latent channels, need %d",
                    candidate, decoder.latent_channels, H3_LATENT_CHANNELS,
                )
                continue
            logging.info(
                "[MiniMaxH3Preview] auto-selected tiny VAE '%s' (%s)",
                candidate, "temporal 24 fps" if decoder.temporal else "2D",
            )
            return decoder
        if not _AUTO_MISS_WARNED:
            _AUTO_MISS_WARNED = True
            logging.warning(
                "[MiniMaxH3Preview] no usable H3 tiny VAE found in models/vae_approx; "
                "falling back to latent2rgb previews. Add taeh3 (TAEHV or 2D) or select "
                "'none' to silence this warning."
            )
        return None

    decoder, error = _load_one(name, device, dtype, compile, skip_upscale_layers)
    if decoder is None:
        logging.warning(
            "[MiniMaxH3Preview] could not load tiny VAE '%s' (%s); "
            "falling back to latent2rgb previews.",
            name, error,
        )
        return None
    if decoder.latent_channels != H3_LATENT_CHANNELS:
        logging.warning(
            "[MiniMaxH3Preview] tiny VAE '%s' has %d latent channels (H3 needs %d); "
            "falling back to latent2rgb previews.",
            name, decoder.latent_channels, H3_LATENT_CHANNELS,
        )
        return None
    logging.info(
        "[MiniMaxH3Preview] tiny VAE '%s' loaded: %d latent channels, %dx upscale, on %s/%s%s%s",
        name, decoder.latent_channels, decoder.upscale_ratio, decoder.device, decoder.dtype,
        " compiled" if decoder.compile else "",
        " temporal" if decoder.temporal else "",
    )
    return decoder
