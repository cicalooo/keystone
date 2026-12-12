"""RefMod core: saved MiniMax H3 reference latents (no training of the model).

Ported from ComfyUI-MiniMaxH3Mod by Luisa (luisacaotica), MIT License,
https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod (see NOTICE). Distributed
here under GPL-3.0 as part of keystone_nodes.

A RefMod stores what the H3 reference path would otherwise compute on every
render: the VAE latent of a reference image, video or audio clip. At render
time the latent is handed to the DiT as an ordinary ``minimax_refs`` block, so
it rides the same packed-layout / RoPE path as a native reference.

* ``full`` (upstream ``encode``): the VAE encode at the chosen size.
* ``compressed`` (upstream ``training``): the encode average-pooled to a small
  aspect-correct grid, optionally refined so its trilinear upsample matches
  the full latent (MSE only; no model weights involved). Fewer DiT tokens,
  less detail. This is spatial compression, not a concept extractor.

File format (interoperable with the upstream pack):

* version 4: one reference, tensor ``latent``, JSON metadata under ``refmod_meta``.
* version 5: a bundle, tensors ``ref_0..ref_{n-1}``, ``refmod_meta`` holds
  ``{"_format_version": 5, "kind": "bundle", "members": [...]}``.

Keystone adds, without changing what upstream readers load:

* ``kqwen_{i}_{f}``: JPEG bytes (uint8, 1-D) of the frames Qwen is shown for
  member ``i``, so a render presents the subject to the text encoder without
  decoding the latent. Upstream readers ignore these tensors.
* ``keystone_refmod`` header key: JSON with the presentation timestamps and
  the compile settings.
"""
from __future__ import annotations

import io as _io
import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

META_KEY = "refmod_meta"
LEGACY_AUDIO_META_KEY = "audio_refmod_meta"
KEYSTONE_META_KEY = "keystone_refmod"
KEYSTONE_META_VERSION = 1
QWEN_TENSOR = "kqwen_{index}_{frame}"
MAX_BUNDLE_MEMBERS = 256
COMPONENTS = ("All", "Visual", "Audio")
MODES = ("full", "compressed")
# Upstream names: encode == full, training == compressed (+ their legacy aliases).
MODE_ALIASES = {
    "encode": "full", "full": "full", "Full Reference": "full",
    "training": "compressed", "pooled": "compressed", "compressed": "compressed",
    "Compressed Reference": "compressed",
}
_UPSTREAM_MODE = {"full": "encode", "compressed": "training"}

CONCEPT_TYPES = (
    "generic", "identity", "pose_motion", "clothing", "background",
    "voice", "singing", "music_style", "sound_fx", "ambience", "style",
)


def normalize_mode(mode: str) -> str:
    return MODE_ALIASES.get(str(mode or "").strip(), "full")


# ---------------------------------------------------------------- latent math

def blur_latent(z: torch.Tensor, factor: int = 8) -> torch.Tensor:
    """Heavy low-pass copy used as the weakening target for strength < 1.

    Mixing toward a blurred copy keeps the latent on-manifold (upstream found
    that mixing toward noise or zero renders as wrong texture or grey).
    """
    if z.device.type == "mps":
        return blur_latent(z.cpu(), factor).to(z.device)
    if z.dim() == 4:  # audio [B, 32, 2, T]
        b, c, stereo, t = z.shape
        if t <= 1:
            return z
        flat = z.reshape(b * c * stereo, 1, t).float()
        down = F.adaptive_avg_pool1d(flat, max(1, t // factor))
        return F.interpolate(down, size=t, mode="linear", align_corners=False).reshape_as(z).to(z.dtype)
    if z.dim() != 5:
        raise ValueError(f"Unsupported RefMod latent shape: {tuple(z.shape)}")
    t, h, w = z.shape[2], z.shape[3], z.shape[4]
    down = F.adaptive_avg_pool3d(z.float(), (t, max(1, h // factor), max(1, w // factor)))
    return F.interpolate(down, size=(t, h, w), mode="trilinear", align_corners=False).to(z.dtype)


def aspect_grid(long_edge: int, aspect_hw: float) -> tuple[int, int]:
    """Even (h, w) latent grid whose long edge is ``long_edge`` and aspect matches h/w.

    Pooling a portrait latent into a square grid squashes the subject; the DiT
    patches 2x2 latent cells, so both sides are rounded to even.
    """
    long_edge = max(2, int(long_edge))
    if aspect_hw >= 1.0:
        h, w = long_edge, long_edge / aspect_hw
    else:
        w, h = long_edge, long_edge * aspect_hw
    return max(2, round(h / 2) * 2), max(2, round(w / 2) * 2)


def pool_latent(z: torch.Tensor, latent_t: int, latent_h: int, latent_w: int) -> torch.Tensor:
    """Average-pool a visual latent ``[1, 24, T, H, W]`` to ``(latent_t, latent_h, latent_w)``."""
    if tuple(z.shape[2:]) == (latent_t, latent_h, latent_w):
        return z
    if latent_h % 2 or latent_w % 2:
        raise ValueError(f"Pooled latent grid must be even, got {latent_h}x{latent_w}.")
    work = z.cpu() if z.device.type == "mps" else z
    pooled = F.adaptive_avg_pool3d(work.float(), (latent_t, latent_h, latent_w))
    return pooled.to(device=z.device, dtype=z.dtype)


def optimize_latent(z_small: torch.Tensor, z_full: torch.Tensor, steps: int = 200,
                    lr: float = 0.02, device: torch.device | str | None = None) -> torch.Tensor:
    """Refine the pooled latent so its trilinear upsample reconstructs the full latent.

    Model-free (MSE against the full VAE latent). Only the small latent is
    trainable; nothing teaches it which attribute to keep.
    """
    if steps <= 0:
        return z_small
    device = device or z_full.device
    # Node execution runs under inference mode; autograd needs it off here.
    with torch.inference_mode(False), torch.set_grad_enabled(True):
        target = z_full.clone().float().to(device)
        param = nn.Parameter(z_small.clone().float().to(device))
        opt = torch.optim.Adam([param], lr=lr)
        size = tuple(target.shape[2:])
        for _ in range(int(steps)):
            opt.zero_grad()
            loss = F.mse_loss(F.interpolate(param, size=size, mode="trilinear", align_corners=False), target)
            loss.backward()
            opt.step()
        return param.detach().to(device=z_small.device, dtype=z_small.dtype)


def visual_tokens(latent_t: int, latent_h: int, latent_w: int) -> int:
    """DiT tokens of a visual reference: each 2x2 latent cell is one token per latent frame."""
    return int(latent_t) * (int(latent_h) // 2) * (int(latent_w) // 2)


# ---------------------------------------------------------------- presentation frames

def encode_jpeg(frame: torch.Tensor, quality: int = 90) -> torch.Tensor:
    """[H, W, 3] float in [0, 1] -> uint8 1-D tensor of JPEG bytes."""
    import numpy as np
    from PIL import Image

    arr = (frame[..., :3].detach().float().cpu().clamp(0, 1) * 255.0).round().to(torch.uint8).numpy()
    buf = _io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=int(quality))
    return torch.from_numpy(np.frombuffer(buf.getvalue(), dtype=np.uint8).copy())


def decode_jpeg(data: torch.Tensor) -> torch.Tensor:
    """uint8 1-D JPEG bytes -> [H, W, 3] float in [0, 1]."""
    import numpy as np
    from PIL import Image

    with Image.open(_io.BytesIO(bytes(data.cpu().numpy().tobytes()))) as img:
        arr = np.asarray(img.convert("RGB")).copy()
    return torch.from_numpy(arr).float() / 255.0


# ---------------------------------------------------------------- the reference object

@dataclass
class H3RefMod:
    """One saved H3 reference: image ``[1,24,1,H,W]``, video ``[1,24,T,H,W]`` or audio ``[1,32,2,T]``."""

    name: str
    kind: str
    latent: torch.Tensor
    latent_h: int = 0
    latent_w: int = 0
    latent_t: int = 1
    mode: str = "full"
    source: str = ""
    source_shape: str = ""
    pool: str = ""
    optimize_steps: int = 0
    tags: list[str] = field(default_factory=list)
    description: str = ""
    concept_type: str = "generic"
    config: dict = field(default_factory=dict)
    sample_rate: int = 32000
    # Keystone presentation frames (JPEG bytes) + timestamps in seconds; empty = decode the latent.
    qwen_frames: list[torch.Tensor] = field(default_factory=list)
    qwen_timestamps: list[float] = field(default_factory=list)
    path: str = ""
    bundle_index: int = -1

    def __post_init__(self) -> None:
        self.mode = normalize_mode(self.mode)
        if self.kind == "audio":
            if self.latent.ndim != 4 or tuple(self.latent.shape[:3]) != (1, 32, 2) or self.latent.shape[-1] < 1:
                raise ValueError(f"{self.name}: audio RefMod latent must be [1,32,2,T]; got {tuple(self.latent.shape)}.")
            self.latent_t = int(self.latent.shape[-1])
            self.latent_h = self.latent_w = 0
            return
        if self.kind not in ("image", "video"):
            raise ValueError(f"{self.name}: kind must be image, video or audio; got {self.kind!r}.")
        if self.latent.ndim != 5 or tuple(self.latent.shape[:2]) != (1, 24):
            raise ValueError(f"{self.name}: visual RefMod latent must be [1,24,T,H,W]; got {tuple(self.latent.shape)}.")
        t, h, w = (int(n) for n in self.latent.shape[2:])
        if t < 1 or h < 2 or w < 2 or h % 2 or w % 2:
            raise ValueError(f"{self.name}: visual latent needs T>=1 and even H/W; got {t}x{h}x{w}.")
        if self.kind == "image" and t != 1:
            raise ValueError(f"{self.name}: image RefMod must have one latent frame; got {t}.")
        self.latent_t, self.latent_h, self.latent_w = t, h, w

    @property
    def is_audio(self) -> bool:
        return self.kind == "audio"

    @property
    def token_count(self) -> int:
        if self.is_audio:
            return 2 * self.latent_t
        return visual_tokens(self.latent_t, self.latent_h, self.latent_w)

    def ref_block(self, strength: float = 1.0) -> dict[str, Any] | None:
        """The ``minimax_refs`` block the native H3 packed layout consumes; None when strength <= 0."""
        if not math.isfinite(float(strength)) or strength <= 0.0:
            return None
        latent = self.latent
        if strength < 1.0:
            latent = strength * latent + (1.0 - strength) * blur_latent(latent)
        if self.is_audio:
            return {"kind": "audio", "ref_audio_t": self.latent_t, "audio_latent": latent}
        block: dict[str, Any] = {
            "kind": self.kind,
            "latent_h": self.latent_h,
            "latent_w": self.latent_w,
            "latent": latent,
        }
        if self.kind == "video":
            block.update({"latent_t": self.latent_t, "ref_audio_t": 0, "audio_latent": None})
        return block

    def metadata(self) -> dict[str, Any]:
        """Upstream-compatible version-4 member metadata."""
        meta: dict[str, Any] = {
            "_format_version": 4,
            "name": self.name,
            "kind": self.kind,
            "latent_h": self.latent_h,
            "latent_w": self.latent_w,
            "latent_t": self.latent_t,
            "mode": _UPSTREAM_MODE.get(self.mode, "encode"),
            "source": self.source,
            "source_shape": self.source_shape,
            "pool": self.pool,
            "optimize_steps": int(self.optimize_steps),
            "tags": list(self.tags),
            "description": self.description,
            "concept_type": self.concept_type,
            "sample_rate": int(self.sample_rate),
        }
        if self.config:
            meta["refmod_config"] = json.dumps(self.config)
        return meta

    @classmethod
    def from_metadata(cls, meta: dict[str, Any], latent: torch.Tensor, path: str = "",
                      bundle_index: int = -1) -> "H3RefMod":
        raw_config = meta.get("refmod_config")
        try:
            config = json.loads(raw_config) if isinstance(raw_config, str) else {}
        except ValueError:
            config = {}
        tags = meta.get("tags") or []
        return cls(
            name=str(meta.get("name") or os.path.splitext(os.path.basename(path))[0] or "refmod"),
            kind=str(meta.get("kind") or "image"),
            latent=latent,
            mode=str(meta.get("mode") or "encode"),
            source=str(meta.get("source") or ""),
            source_shape=str(meta.get("source_shape") or ""),
            pool=str(meta.get("pool") or ""),
            optimize_steps=int(meta.get("optimize_steps") or 0),
            tags=[str(t) for t in tags] if isinstance(tags, list) else [],
            description=str(meta.get("description") or ""),
            concept_type=str(meta.get("concept_type") or "generic"),
            config=config if isinstance(config, dict) else {},
            sample_rate=int(meta.get("sample_rate") or 32000),
            path=path,
            bundle_index=bundle_index,
        )


# ---------------------------------------------------------------- files

def _with_ext(path: str) -> str:
    return path if path.endswith(".safetensors") else path + ".safetensors"


def read_header(path: str) -> dict[str, str]:
    """safetensors header metadata (strings) without loading tensors."""
    with safe_open(_with_ext(path), framework="pt", device="cpu") as f:
        return dict(f.metadata() or {})


def read_refmod_meta(path: str) -> dict[str, Any] | None:
    """RefMod metadata from the header, or None when the file is not a RefMod."""
    try:
        header = read_header(path)
    except Exception:
        return None
    for key in (META_KEY, LEGACY_AUDIO_META_KEY):
        if key in header:
            try:
                meta = json.loads(header[key])
            except ValueError:
                return None
            return meta if isinstance(meta, dict) else None
    return None


def bundle_members(meta: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(meta, dict) or meta.get("_format_version") != 5 or meta.get("kind") != "bundle":
        raise ValueError("Unsupported RefMod bundle format.")
    refs = meta.get("members")
    if not isinstance(refs, list) or not refs or len(refs) > MAX_BUNDLE_MEMBERS:
        raise ValueError(f"A RefMod bundle must contain 1-{MAX_BUNDLE_MEMBERS} references.")
    for ref in refs:
        if not isinstance(ref, dict) or ref.get("kind") not in ("image", "video", "audio"):
            raise ValueError("Invalid RefMod bundle member.")
    return refs


def summarize(meta: dict[str, Any]) -> dict[str, Any]:
    """Member kinds and DiT token totals from metadata alone (no tensors)."""
    refs = bundle_members(meta) if meta.get("kind") == "bundle" else [meta]
    out = {"members": [], "visual_tokens": 0, "audio_tokens": 0}
    for ref in refs:
        kind = ref.get("kind")
        t = int(ref.get("latent_t") or 0)
        if kind == "audio":
            tokens = 2 * t
            out["audio_tokens"] += tokens
        else:
            tokens = visual_tokens(t or 1, int(ref.get("latent_h") or 0), int(ref.get("latent_w") or 0))
            out["visual_tokens"] += tokens
        out["members"].append({"name": ref.get("name", ""), "kind": kind, "tokens": tokens,
                               "mode": normalize_mode(str(ref.get("mode") or "encode"))})
    return out


def save_bundle(path: str, name: str, mods: list[H3RefMod], keystone_meta: dict[str, Any] | None = None) -> str:
    """Write a version-5 bundle atomically; returns the final path."""
    if not mods:
        raise ValueError("A RefMod bundle needs at least one reference.")
    if len(mods) > MAX_BUNDLE_MEMBERS:
        raise ValueError(f"A RefMod bundle holds at most {MAX_BUNDLE_MEMBERS} references.")
    destination = _with_ext(path)
    directory = os.path.dirname(destination) or "."
    os.makedirs(directory, exist_ok=True)
    meta = {"_format_version": 5, "kind": "bundle", "name": name, "members": [m.metadata() for m in mods]}
    tensors: dict[str, torch.Tensor] = {}
    qwen: dict[str, Any] = {}
    for i, mod in enumerate(mods):
        tensors[f"ref_{i}"] = mod.latent.detach().to(device="cpu", dtype=torch.float16).contiguous()
        if mod.qwen_frames:
            for f, data in enumerate(mod.qwen_frames):
                tensors[QWEN_TENSOR.format(index=i, frame=f)] = data.detach().cpu().contiguous()
            qwen[str(i)] = {"frames": len(mod.qwen_frames), "timestamps": [round(float(t), 4) for t in mod.qwen_timestamps]}
    kmeta = dict(keystone_meta or {})
    kmeta["version"] = KEYSTONE_META_VERSION
    kmeta["qwen"] = qwen
    header = {META_KEY: json.dumps(meta), KEYSTONE_META_KEY: json.dumps(kmeta)}
    fd, temporary = tempfile.mkstemp(prefix=".refmod-", suffix=".tmp", dir=directory)
    os.close(fd)
    try:
        save_file(tensors, temporary, metadata=header)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination


def _valid_latent(kind: str, latent: torch.Tensor) -> bool:
    if kind == "audio":
        return latent.ndim == 4 and tuple(latent.shape[:3]) == (1, 32, 2) and latent.shape[-1] > 0
    ok = (latent.ndim == 5 and tuple(latent.shape[:2]) == (1, 24) and all(n > 0 for n in latent.shape[2:])
          and all(n % 2 == 0 for n in latent.shape[-2:]))
    return ok and (kind != "image" or latent.shape[2] == 1)


def load_refmods(path: str, components: str = "All", visual_strength: float = 1.0,
                 audio_strength: float = 1.0) -> list[tuple[H3RefMod, float]]:
    """Load a version-4 file or version-5 bundle as ordered (mod, strength) pairs.

    Members excluded by ``components`` or whose modality strength is zero are
    skipped before their tensors are read.
    """
    if components not in COMPONENTS:
        raise ValueError(f"components must be one of {COMPONENTS}.")
    for weight in (visual_strength, audio_strength):
        if not math.isfinite(float(weight)) or not 0.0 <= float(weight) <= 1.0:
            raise ValueError("RefMod strengths must be between 0 and 1.")
    file_path = _with_ext(path)
    meta = read_refmod_meta(file_path)
    if meta is None:
        raise ValueError(f"{os.path.basename(file_path)} is not a RefMod (no '{META_KEY}' header).")
    header = read_header(file_path)
    try:
        kmeta = json.loads(header.get(KEYSTONE_META_KEY) or "{}")
    except ValueError:
        kmeta = {}
    qwen_index = kmeta.get("qwen") if isinstance(kmeta, dict) and isinstance(kmeta.get("qwen"), dict) else {}

    bundle = meta.get("kind") == "bundle"
    refs = bundle_members(meta) if bundle else [meta]
    out: list[tuple[H3RefMod, float]] = []
    with safe_open(file_path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for i, member in enumerate(refs):
            audio = member.get("kind") == "audio"
            strength = float(audio_strength if audio else visual_strength)
            if strength <= 0 or (components == "Visual" and audio) or (components == "Audio" and not audio):
                continue
            key = f"ref_{i}" if bundle else "latent"
            if key not in keys:
                raise ValueError(f"{os.path.basename(file_path)}: missing tensor '{key}'.")
            latent = f.get_tensor(key).float().clone()
            if not _valid_latent(str(member.get("kind")), latent):
                raise ValueError(f"{os.path.basename(file_path)}: invalid tensor layout for member {i} "
                                 f"({member.get('kind')}, {tuple(latent.shape)}).")
            mod = H3RefMod.from_metadata(member, latent, file_path, bundle_index=i if bundle else -1)
            q = qwen_index.get(str(i)) if bundle else qwen_index.get("0")
            if isinstance(q, dict):
                frames = []
                for frame in range(int(q.get("frames") or 0)):
                    qkey = QWEN_TENSOR.format(index=i if bundle else 0, frame=frame)
                    if qkey in keys:
                        frames.append(f.get_tensor(qkey).clone())
                if frames:
                    mod.qwen_frames = frames
                    stamps = [float(t) for t in (q.get("timestamps") or [])]
                    mod.qwen_timestamps = stamps if len(stamps) == len(frames) else [k / 2.0 for k in range(len(frames))]
            out.append((mod, strength))
    return out
