"""RefMod port: compile with fake VAEs, v5 bundle round-trip, upstream v4 compatibility, and
reference ordering when RefMods join wired references. All files live in tmp_path."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = KEYSTONE_ROOT / "engine" / "comfyui"
for p in (KEYSTONE_ROOT, COMFY_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _nodes():
    import custom_nodes.keystone_nodes.refmod.nodes as nodes
    import custom_nodes.keystone_nodes.refmod.core as core
    import custom_nodes.keystone_nodes.reference as reference

    return core, nodes, reference


class FakeVideoVAE:
    """H3 video VAE shapes: [T,H,W,3] -> [1,24,lt,H/16,W/16] (1 frame -> lt 1, 17k+5 -> 5k+2)."""

    def __init__(self) -> None:
        self.encodes = 0

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        self.encodes += 1
        t, h, w = int(pixels.shape[0]), int(pixels.shape[1]), int(pixels.shape[2])
        lt = 1 if t == 1 else (t - 5) // 17 * 5 + 2
        g = torch.Generator().manual_seed(t * 7919 + h * 31 + w)
        return torch.randn(1, 24, lt, h // 16, w // 16, generator=g)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        lt, lh, lw = int(latent.shape[2]), int(latent.shape[3]), int(latent.shape[4])
        frames = 1 if lt == 1 else (lt - 2) // 5 * 17 + 5
        return torch.rand(frames, lh * 16, lw * 16, 3)


class FakeAudioVAE:
    audio_sample_rate = 32000

    def encode(self, waveform_lc: torch.Tensor) -> torch.Tensor:  # [1, L, C] -> [1,32,2,T] at 40 latent fps
        return torch.randn(1, 32, 2, max(1, int(waveform_lc.shape[1]) // 800))


def _compile(nodes, mode="full", **kw):
    images = [torch.rand(1, 300, 200, 3)]
    videos = [torch.rand(60, 128, 224, 3)]  # 2.5 s at 24 fps -> snapped to 56 frames
    audios = [{"waveform": torch.randn(1, 2, 48000), "sample_rate": 32000}]  # 1.5 s
    args = dict(name="keystone/alice", mode=mode, image_size="0.4MP", video_size="0.15MP",
                video_max_seconds=5.0, grid=8, refine_steps=3, audio_max_seconds=15.0,
                description="Alice, red coat", concept_type="identity")
    args.update(kw)
    return nodes.compile_refmods(FakeVideoVAE(), FakeAudioVAE(), images, videos, audios, **args)


def test_compile_full_bundle_roundtrip_and_component_filter(tmp_path):
    core, nodes, _ = _nodes()
    mods = _compile(nodes)
    assert [m.kind for m in mods] == ["image", "video", "audio"]
    img, vid, aud = mods
    assert img.latent.shape[:3] == (1, 24, 1) and img.latent_h % 2 == 0 and img.latent_w % 2 == 0
    assert vid.latent_t == 17  # 56 frames = 17*3+5 -> 5*3+2
    assert aud.latent.shape == (1, 32, 2, 60)
    assert len(vid.qwen_frames) == len(vid.qwen_timestamps) > 1 and img.qwen_frames

    path = tmp_path / "keystone" / "alice.safetensors"
    path.parent.mkdir()
    core.save_bundle(str(path), "keystone/alice", mods, {"subject": "subj_test"})
    meta = core.read_refmod_meta(str(path))
    assert meta["_format_version"] == 5 and meta["kind"] == "bundle" and len(meta["members"]) == 3
    assert {m["mode"] for m in meta["members"] if m["kind"] != "audio"} == {"encode"}  # upstream spelling

    pairs = core.load_refmods(str(path))
    assert [s for _, s in pairs] == [1.0, 1.0, 1.0]
    loaded = [m for m, _ in pairs]
    assert [m.kind for m in loaded] == ["image", "video", "audio"]
    for a, b in zip(mods, loaded):
        assert b.latent.dtype == torch.float32 and tuple(b.latent.shape) == tuple(a.latent.shape)
        assert torch.allclose(a.latent.half().float(), b.latent)  # stored fp16
    assert len(loaded[1].qwen_frames) == len(vid.qwen_frames)
    assert [m.kind for m, _ in core.load_refmods(str(path), components="Visual")] == ["image", "video"]
    assert [m.kind for m, _ in core.load_refmods(str(path), components="Audio")] == ["audio"]
    assert [s for _, s in core.load_refmods(str(path), visual_strength=0.5)] == [0.5, 0.5, 1.0]


def test_compressed_mode_pools_latents_to_the_grid():
    _, nodes, _ = _nodes()
    full = _compile(nodes)
    comp = _compile(nodes, mode="compressed", grid=8, refine_steps=3)
    for f, c in zip(full[:2], comp[:2]):
        assert c.mode == "compressed" and max(c.latent_h, c.latent_w) <= 8
        assert c.latent_h % 2 == 0 and c.latent_w % 2 == 0
        assert c.token_count < f.token_count
        assert c.latent_t == f.latent_t
    assert comp[2].mode == "full"  # audio always keeps its full latent


def test_strength_blurs_and_zero_strength_drops():
    core, nodes, _ = _nodes()
    img = _compile(nodes)[0]
    assert torch.equal(img.ref_block(1.0)["latent"], img.latent)
    half = img.ref_block(0.5)["latent"]
    assert half.shape == img.latent.shape and not torch.equal(half, img.latent)
    assert img.ref_block(0.0) is None


def test_upstream_v4_standalone_and_legacy_audio_files_load(tmp_path):
    core, nodes, _ = _nodes()
    img, _, aud = _compile(nodes)
    v4 = tmp_path / "upstream_face.safetensors"
    meta = img.metadata()
    meta["mode"] = "training"  # upstream's name for compressed
    save_file({"latent": img.latent.half().contiguous()}, str(v4), metadata={"refmod_meta": json.dumps(meta)})
    ((mod, _),) = core.load_refmods(str(v4))
    assert mod.kind == "image" and mod.mode == "compressed" and not mod.qwen_frames
    assert mod.ref_block(1.0)["latent_h"] == img.latent_h

    legacy = tmp_path / "upstream_voice.safetensors"
    save_file({"latent": aud.latent.contiguous()}, str(legacy),
              metadata={core.LEGACY_AUDIO_META_KEY: json.dumps(aud.metadata())})
    ((voice, _),) = core.load_refmods(str(legacy))
    assert voice.kind == "audio" and voice.latent_t == aud.latent_t


def test_build_refs_numbers_refmods_after_wired_references(tmp_path):
    core, nodes, reference = _nodes()
    mods = _compile(nodes)
    path = tmp_path / "keystone" / "alice.safetensors"
    path.parent.mkdir()
    core.save_bundle(str(path), "keystone/alice", mods)
    pairs = core.load_refmods(str(path))
    vae = FakeVideoVAE()
    out = reference._build_refs(
        640, 368, 49,
        vae=vae, audio_vae=FakeAudioVAE(),
        ref_images={"ref_image_1": torch.rand(1, 256, 256, 3)},
        refmods=pairs,
        encode_cache=False,
    )
    kinds = [it["type"] for it in out["ref_items"]]
    assert kinds == ["image", "image", "video", "audio"]  # wired <Picture 1>, then RefMod <Picture 2>, ...
    assert len(out["ref_blocks"]) == 4
    srcs = [m["src"] for m in out["ref_map_src"]]
    assert srcs[0] != "refmod:keystone/alice:image1" and srcs[1:] == [
        "refmod:keystone/alice:image1", "refmod:keystone/alice:video1", "refmod:keystone/alice:audio1"]
    assert out["step_tokens"]["audio_refs"] == 2 * pairs[2][0].latent_t
    assert vae.encodes == 1  # only the wired image is encoded; RefMods carry their latents
