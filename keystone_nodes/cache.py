"""Shared tensor fingerprint + VAE latent cache for the whole pack.

One cache, shared by CF Reference Generation / CF Reference Encodes / CF MMH3
Image / CF H3 Masked Edit / Soft Mask Edit: same pixels + same VAE = same
latent, so a ref cable and Masked Edit's source pass encode once across nodes.
Key = VAE identity + the exact pixel recipe (source fingerprint, frame index
tuple, size, crop, filter), so a hit is provably the same pixels through the
same VAE. Latents are small (1.0 MP, 124 f: ~14 MB fp32); the LRU caps at
ENCODE_CACHE_MAX entries so stale graphs cannot pin VRAM indefinitely.

CPU-only logic; importable from both nodes.py and cf_reference.py (this module
imports neither — no import cycle).
"""
from __future__ import annotations

import hashlib
import weakref
from collections import OrderedDict

import torch

FP_FULL_MAX = 1 << 24
ENCODE_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
ENCODE_CACHE_MAX = 6


def fingerprint(x: torch.Tensor) -> tuple:
    """Cache-key identity. Small tensors: full content hash (collision-safe, ignores storage/version).
    Large: storage/shape/stride/in-place version plus sums of a strided probe (~64k values)."""
    meta = (tuple(x.shape), tuple(x.stride()), str(x.dtype), str(x.device))
    if x.numel() <= FP_FULL_MAX:
        b = x.detach().reshape(-1).contiguous().cpu().view(torch.uint8).numpy()
        return ("full",) + meta + (hashlib.blake2b(memoryview(b), digest_size=16).hexdigest(),)
    try:
        meta += (int(x._version),)
    except (RuntimeError, AttributeError):  # inference tensors have no version counter
        meta += (-1,)
    probe = x
    if x.ndim >= 1:
        sl = [slice(None, None, max(1, int(x.shape[0]) // 16))]
        for d in range(1, min(x.ndim, 3)):
            sl.append(slice(None, None, max(1, int(x.shape[d]) // 64)))
        probe = x[tuple(sl)]
    p = probe.detach().float().cpu()
    w = torch.arange(1, p.numel() + 1, dtype=torch.float64).reshape(p.shape) if p.numel() else p
    return (x.data_ptr(),) + meta + (float(p.sum()), float((p.double() * w).sum()) if p.numel() else 0.0)


def cache_get(vae, recipe):
    key = (id(vae), recipe)
    hit = ENCODE_CACHE.get(key)
    if hit is None or hit[0]() is not vae:
        return None
    ENCODE_CACHE.move_to_end(key)
    return hit[1].clone()


def cache_put(vae, recipe, z: torch.Tensor) -> None:
    try:
        ref = weakref.ref(vae)
    except TypeError:
        return
    ENCODE_CACHE[(id(vae), recipe)] = (ref, z.detach().clone())
    while len(ENCODE_CACHE) > ENCODE_CACHE_MAX:
        ENCODE_CACHE.popitem(last=False)


def vae_encode_cached(vae, recipe, pixels_fn, enabled: bool = True, label: str = "CF"):
    """vae.encode(pixels_fn()) with the shared latent cache. pixels_fn is only called on a miss."""
    if enabled and recipe is not None:
        z = cache_get(vae, recipe)
        if z is not None:
            from .cf_log import cf_log
            cf_log(f"[{label}] VAE encode cache hit {tuple(z.shape)}: resize + encode skipped.")
            return z
    z = vae.encode(pixels_fn())
    if enabled and recipe is not None:
        cache_put(vae, recipe, z)
    return z
