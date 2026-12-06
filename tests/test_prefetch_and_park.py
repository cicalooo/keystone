"""Page-cache prefetch planning (RAM floor, dedupe) and Berth park limits / toml wiring."""
from __future__ import annotations

import sys
from pathlib import Path

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))

from pipeline import prefetch as pf  # noqa: E402
from pipeline.berth import generate_berth_toml, resolve_park_limits  # noqa: E402
from pipeline.config import PipelineConfig  # noqa: E402

GIB = 1024 ** 3


def _sparse_file(path: Path, size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.truncate(size)
    return path


def test_plan_prefetch_respects_ram_floor_order_and_cooldown(tmp_path):
    pf._recent.clear()
    big = _sparse_file(tmp_path / "diffusion_models" / "dit.safetensors", 15 * GIB)
    te = _sparse_file(tmp_path / "text_encoders" / "te.safetensors", 14 * GIB)
    vae = _sparse_file(tmp_path / "vae" / "vae.safetensors", 2 * GIB)

    # 40 GiB available, 12 GiB floor -> 28 GiB budget: DiT (15) + TE? no (29 > 28) + VAE (2)
    picked, reason = pf.plan_prefetch([big, te, vae], floor_gib=12.0, mem_available=40 * GIB, now=1000.0)
    assert picked == [big, vae]
    assert "te.safetensors" in reason

    # Under the floor nothing is advised
    picked, _ = pf.plan_prefetch([big, te, vae], floor_gib=12.0, mem_available=10 * GIB, now=1000.0)
    assert picked == []

    # Advised files are skipped during the cooldown, then eligible again
    pf._recent[str(big)] = 1000.0
    picked, _ = pf.plan_prefetch([big], floor_gib=0.0, mem_available=64 * GIB, now=1050.0, cooldown_s=120.0)
    assert picked == []
    picked, _ = pf.plan_prefetch([big], floor_gib=0.0, mem_available=64 * GIB, now=1200.0, cooldown_s=120.0)
    assert picked == [big]
    pf._recent.clear()


def test_resolve_component_paths_maps_slots_to_model_folders(tmp_path):
    root = tmp_path / "models"
    dit = _sparse_file(root / "diffusion_models" / "h3.safetensors", 16)
    clip = _sparse_file(root / "clip" / "qwen.safetensors", 16)
    vvae = _sparse_file(root / "vae" / "sol_vae.safetensors", 16)
    avae = _sparse_file(root / "vae" / "audio_vae.safetensors", 16)
    paths = pf.resolve_component_paths(
        {"unet": "h3.safetensors", "clip": "qwen.safetensors", "video_vae": "sol_vae.safetensors",
         "audio_vae": "audio_vae.safetensors", "edit_loras": {"x": "y"}, "tae_decoder": "auto"},
        [tmp_path / "missing", root],
    )
    assert paths == [dit, clip, vvae, avae]


def test_prefetch_files_advises_without_reading(tmp_path):
    pf._recent.clear()
    f = _sparse_file(tmp_path / "w.safetensors", 4096)
    res = pf.prefetch_files([f], floor_gib=0.0)
    assert res["ok"] is True
    assert res["advised"] == 1
    assert str(f) in pf._recent
    pf._recent.clear()


def test_park_limits_scale_with_host_ram():
    assert resolve_park_limits(32.0) == {"floor_gib": 8.0, "max_gib": 8.0, "pressure": 50.0}
    lim64 = resolve_park_limits(62.6)
    assert lim64["floor_gib"] == 9.4
    assert lim64["max_gib"] == 28.2  # parked ComfyUI can never take more than ~45% of 64 GiB
    lim128 = resolve_park_limits(128.0)
    assert lim128["floor_gib"] == 19.2 and lim128["max_gib"] == 57.6


def test_berth_toml_parks_comfy_warm_and_prefetches_exact_llm_files(tmp_path):
    cfg = PipelineConfig()
    model = tmp_path / "llm" / "glimmer.gguf"
    proj = tmp_path / "llm" / "mmproj-glimmer.gguf"
    other = tmp_path / "llm" / "unrelated-70b.gguf"
    for p in (model, proj, other):
        _sparse_file(p, 8)
    cfg.llm.model_path = str(model)
    cfg.llm.mmproj_path = str(proj)
    cfg.llm.slot_save_path = str(tmp_path / "kv")
    cfg.llm.llama_server_bin = "/bin/true"
    toml = generate_berth_toml(cfg)
    assert 'park = "hook"' in toml
    assert "floor_gib = " in toml and "max_gib = " in toml and "pressure = " in toml
    prefetch_line = next(line for line in toml.splitlines() if line.startswith("prefetch = "))
    assert str(model) in prefetch_line and str(proj) in prefetch_line
    assert str(other) not in prefetch_line
    assert f'"{model.parent}"' not in prefetch_line


def test_plan_prefetch_max_gib_caps_one_handoff(tmp_path):
    pf._recent.clear()
    dit = _sparse_file(tmp_path / "dit.safetensors", 15 * GIB)
    te = _sparse_file(tmp_path / "te.safetensors", 13 * GIB)
    vae = _sparse_file(tmp_path / "vae.safetensors", 1 * GIB)
    # Plenty of RAM, but a 16 GiB cap: DiT (15) + VAE (1) fit, TE does not.
    picked, reason = pf.plan_prefetch([dit, te, vae], floor_gib=12.0, mem_available=60 * GIB,
                                      now=1.0, max_gib=16.0)
    assert picked == [dit, vae]
    assert "cap 16 GiB" in reason and "te.safetensors" in reason
    # The RAM floor still wins when it is tighter than the cap.
    picked, reason = pf.plan_prefetch([dit, te, vae], floor_gib=12.0, mem_available=20 * GIB,
                                      now=1.0, max_gib=16.0)
    assert picked == [vae] and "RAM floor" in reason
    pf._recent.clear()


def test_pipeline_prefetch_respects_toggle_and_cap(tmp_path):
    import pipeline.loader as loader_mod
    from pipeline.loader import load_pipeline

    calls: list[dict] = []
    real = loader_mod.schedule_prefetch
    loader_mod.schedule_prefetch = lambda paths, **kw: calls.append({"paths": list(paths), **kw})
    try:
        pipe = load_pipeline(tmp_path / "config.json")
        f = _sparse_file(tmp_path / "m.gguf", 8)
        pipe.llm_weight_files = lambda: [f]  # type: ignore[method-assign]
        assert pipe.config.comfy.prefetch_weights is True  # on by default
        pipe.config.comfy.prefetch_max_gib = 8.0
        pipe.prefetch_llm_weights()
        assert calls and calls[-1]["max_gib"] == 8.0 and calls[-1]["paths"] == [f]
        pipe.config.comfy.prefetch_weights = False
        n = len(calls)
        pipe.prefetch_llm_weights()
        pipe.prefetch_comfy_weights("video")
        assert len(calls) == n
    finally:
        loader_mod.schedule_prefetch = real
