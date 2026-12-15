"""Unit tests for Model Stacks, legacy config.json migration, Krea 2 LoRA discovery & schema filtering."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))

from pipeline.config import discover_local_models, load_pipeline_config
from pipeline.stacks import (
    DEFAULT_H3_STACK_ID,
    DEFAULT_KREA2_STACK_ID,
    STACKS_VERSION,
    bind_downloaded_asset_to_stacks,
    build_stack_override_schema,
    evaluate_stack_readiness,
    load_stacks,
)


def _touch(p: Path, data: bytes | None = None) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    if data is None and p.suffix == ".safetensors":
        hdr = json.dumps({"__metadata__": {"format": "pt"}}).encode("utf-8")
        data = struct.pack("<Q", len(hdr)) + hdr
    p.write_bytes(data if data is not None else b"{}")
    return p


def test_discovery_classifies_krea2_and_skips_part_files(tmp_path):
    store = tmp_path / "models"
    _touch(store / "diffusion_models" / "minimax_h3_ref2va.safetensors")
    _touch(store / "diffusion_models" / "krea2_turbo_int8_convrot.safetensors")
    _touch(store / "diffusion_models" / "krea2_turbo_fp8_scaled.safetensors.part")
    _touch(store / "text_encoders" / "qwen3vl_4b_int8_convrot.safetensors")
    _touch(store / "vae" / "qwen_image_vae.safetensors")
    _touch(store / "loras" / "krea2_identity_edit_v2_r64.safetensors")
    _touch(store / "loras" / "krea2_identity_edit_v2.safetensors")
    _touch(store / "loras" / "krea2_general_edit_v2_r128.safetensors")
    _touch(store / "loras" / "krea2_identity_edit_v1_2.safetensors")
    _touch(store / "loras" / "krea2_style_reference.safetensors")
    _touch(store / "loras" / "incomplete_edit.safetensors.part")

    from pipeline.config import ModelStoreConfig

    disc = discover_local_models(model_stores=ModelStoreConfig(comfy_model_dirs=[str(store)], llm_model_dirs=[]))
    assert "krea2_turbo_int8_convrot.safetensors" in disc["krea2_unets"]
    assert all(not u.endswith(".part") for u in disc["all_unets"])
    assert all(not l.endswith(".part") for l in disc["loras"])
    assert disc["krea2_clips"] == ["qwen3vl_4b_int8_convrot.safetensors"]
    assert disc["krea2_vaes"] == ["qwen_image_vae.safetensors"]
    # Full rank sorts before _r64
    assert disc["krea2_edit_loras"]["identity_v2"] == [
        "krea2_identity_edit_v2.safetensors",
        "krea2_identity_edit_v2_r64.safetensors",
    ]
    assert disc["krea2_edit_loras"]["general_v2"] == ["krea2_general_edit_v2_r128.safetensors"]
    assert disc["krea2_edit_loras"]["identity_v1_2"] == ["krea2_identity_edit_v1_2.safetensors"]
    assert disc["krea2_style_loras"] == ["krea2_style_reference.safetensors"]


def test_stacks_migration_readiness_schema_and_autobind(tmp_path):
    store = tmp_path / "models"
    _touch(store / "diffusion_models" / "h3_base.safetensors")
    _touch(store / "diffusion_models" / "krea2_turbo_int8_convrot.safetensors")
    _touch(store / "text_encoders" / "minimax_clip.safetensors")
    _touch(store / "text_encoders" / "qwen3vl_4b_int8_convrot.safetensors")
    _touch(store / "vae" / "minimax_h3_sol_vae.safetensors")
    _touch(store / "vae" / "minimax_h3_audio_vae.safetensors")
    _touch(store / "vae" / "qwen_image_vae.safetensors")

    cfg_path = tmp_path / "config.json"
    state_dir = tmp_path / "state"
    cfg_path.write_text(json.dumps({
        "state_dir": str(state_dir),
        "model_stores": {"comfy_model_dirs": [str(store)], "llm_model_dirs": []},
        "comfy": {
            "comfy_root": str(tmp_path / "no_comfy"),
            "default_unet": "h3_base.safetensors",
            "default_clip": "minimax_clip.safetensors",
            "default_video_vae": "minimax_h3_sol_vae.safetensors",
            "default_audio_vae": "minimax_h3_audio_vae.safetensors",
        },
    }), encoding="utf-8")

    cfg = load_pipeline_config(cfg_path)
    assert cfg.krea2.preferred_lora_rank == "full"
    stacks = load_stacks(cfg, cfg.discovered_models)
    assert (state_dir / "stacks.json").is_file()
    by_id = {s["id"]: s for s in stacks}
    assert DEFAULT_H3_STACK_ID in by_id and DEFAULT_KREA2_STACK_ID in by_id
    assert by_id[DEFAULT_H3_STACK_ID]["components"]["unet"] == "h3_base.safetensors"

    k2 = by_id[DEFAULT_KREA2_STACK_ID]
    assert k2["components"]["unet"] == "krea2_turbo_int8_convrot.safetensors"
    readiness = evaluate_stack_readiness(k2, cfg.discovered_models)
    assert readiness["ready"] is True
    assert len(readiness["missing_loras"]) == 3

    schema = build_stack_override_schema(k2, cfg.discovered_models)
    keys = {f["key"] for f in schema["fields"]}
    assert "components.vae" in keys
    assert "components.audio_vae" not in keys
    assert schema["cfg_locked"] == 1.0

    # Auto-bind newly downloaded Edit LoRA
    _touch(store / "loras" / "krea2_identity_edit_v2.safetensors")
    cfg.discovered_models = discover_local_models(model_stores=cfg.model_stores)
    stacks2, bound = bind_downloaded_asset_to_stacks(
        cfg, stacks, filename="krea2_identity_edit_v2.safetensors", subdir="loras"
    )
    assert bound is True
    k2_after = next(s for s in stacks2 if s["id"] == DEFAULT_KREA2_STACK_ID)
    assert k2_after["components"]["edit_loras"]["identity_v2"] == "krea2_identity_edit_v2.safetensors"
    assert evaluate_stack_readiness(k2_after, cfg.discovered_models)["edit_ready"] is True


def test_comfy_ram_flags_and_native_preview_routing(tmp_path):
    import asyncio
    from unittest.mock import AsyncMock
    from pipeline.berth import build_comfyui_command, resolve_comfy_launch_flags
    from pipeline.config import PipelineConfig
    from server.app import StudioServer
    from server.store import StudioStore
    from server.vault import MemoryKeyring, VaultManager

    cfg = PipelineConfig(state_dir=str(tmp_path / "state"))

    # Auto on 16 GiB RAM -> cache-none + disable pinning
    low = resolve_comfy_launch_flags(cfg, total_ram_gb=16.0, vram_gib=12.0)
    assert "--cache-none" in low["flags"]
    assert "--disable-pinned-memory" in low["flags"]
    assert "--preview-method" in low["flags"]
    assert low["preview_method"] == "auto"

    # Auto on 64 GiB RAM + 24 GiB VRAM -> bounded cache-ram + disable pinning
    mid = resolve_comfy_launch_flags(cfg, total_ram_gb=64.0, vram_gib=24.0)
    assert "--cache-ram" in mid["flags"]
    assert "--disable-pinned-memory" in mid["flags"]
    assert mid["effective_cache_mode"] == "ram"

    # Auto on 128 GiB RAM + 24 GiB VRAM -> pinning kept enabled
    high = resolve_comfy_launch_flags(cfg, total_ram_gb=128.0, vram_gib=24.0)
    assert "--cache-ram" in high["flags"]
    assert "--disable-pinned-memory" not in high["flags"]

    # Performance profile -> cache-lru + pinning enabled
    cfg.comfy.ram_profile = "performance"
    perf = resolve_comfy_launch_flags(cfg, total_ram_gb=64.0, vram_gib=24.0)
    assert "--cache-lru" in perf["flags"]
    assert "--disable-pinned-memory" not in perf["flags"]

    # Krea 2 native preview disabled
    cfg.comfy.ram_profile = "balanced"
    cfg.krea2.native_preview_enabled = False
    off_prev = resolve_comfy_launch_flags(cfg, total_ram_gb=64.0, vram_gib=24.0)
    idx = off_prev["flags"].index("--preview-method")
    assert off_prev["flags"][idx + 1] == "none"

    cmd = build_comfyui_command(cfg)
    assert "--preview-method" in cmd
    assert "--disable-pinned-memory" in cmd

    # Verify StudioServer.on_comfy_event separates MiniMax H3 TAEHV vs Krea 2 ComfyUI Native preview
    async def _check_preview_routing():
        from pipeline.loader import load_pipeline

        vault = VaultManager(tmp_path / "v.json", keyring=MemoryKeyring())
        store = StudioStore(tmp_path / "studio.db", vault=vault)
        try:
            cfg_file = tmp_path / "cfg_preview.json"
            cfg_file.write_text(json.dumps({
                "state_dir": str(tmp_path / "pstate"),
                "comfy": {"comfy_root": str(tmp_path / "no_comfy")},
                "model_stores": {"comfy_model_dirs": [], "llm_model_dirs": []},
            }), encoding="utf-8")
            pipe = load_pipeline(cfg_file)
            pipe_cfg = pipe.config
            srv = StudioServer(pipe, store)
            sent: list[dict] = []
            srv.broadcast = AsyncMock(side_effect=lambda payload: sent.append(payload))

            conv = store.create_conversation(title="prev test")
            msg_img = store.add_message(conv["id"], "assistant", "img")
            store.create_job(
                prompt_id="pid_krea2",
                conversation_id=conv["id"],
                message_id=msg_img["id"],
                aspect_ratio="16:9",
                duration=1,
                mode="KREA2_T2I",
                attention_preset="krea2_turbo",
                cache_preset="off",
                meta={"adapter": "krea2_turbo_kredit"},
            )
            msg_vid = store.add_message(conv["id"], "assistant", "vid")
            store.create_job(
                prompt_id="pid_h3",
                conversation_id=conv["id"],
                message_id=msg_vid["id"],
                aspect_ratio="9:16",
                duration=5,
                mode="T2VA",
                attention_preset="curveattn_vsa_chunked",
                cache_preset="off",
                meta={"adapter": "minimax_h3"},
            )

            # Fallback frame during H3 job when KeystoneLivePreview enabled -> suppressed
            srv._last_prompt_id = "pid_h3"
            await srv.on_comfy_event({"type": "latent_preview_fallback", "data": {"mime": "image/jpeg", "image": "abc"}})
            assert len(sent) == 0

            # KeystoneLivePreview event during H3 job -> forwarded with keystone_taehv source
            await srv.on_comfy_event({"type": "keystone_live_preview", "data": {"prompt_id": "pid_h3", "mime": "video/mp4", "image": "xyz", "step": 2, "total": 6}})
            assert len(sent) == 1
            assert sent[0]["payload"]["source"] == "keystone_taehv"

            # Native preview frame during Krea 2 job -> forwarded with comfy_native source
            srv._last_prompt_id = "pid_krea2"
            await srv.on_comfy_event({"type": "latent_preview_fallback", "data": {"mime": "image/jpeg", "image": "imgb64"}})
            assert len(sent) == 2
            assert sent[1]["prompt_id"] == "pid_krea2"
            assert sent[1]["payload"]["source"] == "comfy_native"
            assert sent[1]["payload"]["modality"] == "image"

            # Native preview disabled in Krea 2 settings -> suppressed
            pipe_cfg.krea2.native_preview_enabled = False
            await srv.on_comfy_event({"type": "latent_preview_fallback", "data": {"mime": "image/jpeg", "image": "imgb64"}})
            assert len(sent) == 2

            # MiniMax H3 Image job also routes through ComfyUI Native Preview when enabled
            pipe_cfg.krea2.native_preview_enabled = True
            msg_h3i = store.add_message(conv["id"], "assistant", "h3img")
            store.create_job(
                prompt_id="pid_h3img",
                conversation_id=conv["id"],
                message_id=msg_h3i["id"],
                aspect_ratio="16:9",
                duration=0,
                mode="H3_IMG_T2I",
                attention_preset="minimax_h3_image_pdd6",
                cache_preset="off",
                meta={"adapter": "minimax_h3_image", "modality": "image"},
            )
            srv._last_prompt_id = "pid_h3img"
            await srv.on_comfy_event({"type": "latent_preview_fallback", "data": {"mime": "image/jpeg", "image": "h3ib64"}})
            assert len(sent) == 3
            assert sent[2]["prompt_id"] == "pid_h3img"
            assert sent[2]["payload"]["source"] == "comfy_native"
            assert sent[2]["payload"]["modality"] == "image"
        finally:
            store.close()

    asyncio.run(_check_preview_routing())


def test_krea2_unassigned_edit_lora_not_backfilled_and_cleared_on_bind(tmp_path):
    from pipeline.stacks import upsert_stack

    store = tmp_path / "models"
    _touch(store / "diffusion_models" / "krea2_turbo_int8_convrot.safetensors")
    _touch(store / "text_encoders" / "qwen3vl_4b_int8_convrot.safetensors")
    _touch(store / "vae" / "qwen_image_vae.safetensors")
    _touch(store / "loras" / "krea2_identity_edit_v2_r64.safetensors")

    cfg_path = tmp_path / "config.json"
    state_dir = tmp_path / "state"
    cfg_path.write_text(json.dumps({
        "state_dir": str(state_dir),
        "model_stores": {"comfy_model_dirs": [str(store)], "llm_model_dirs": []},
        "comfy": {"comfy_root": str(tmp_path / "no_comfy")},
    }), encoding="utf-8")

    cfg = load_pipeline_config(cfg_path)
    stacks = load_stacks(cfg, cfg.discovered_models)
    k2 = next(s for s in stacks if s["id"] == DEFAULT_KREA2_STACK_ID)
    assert k2["components"]["edit_loras"]["identity_v2"] == "krea2_identity_edit_v2_r64.safetensors"

    # Switch off Identity V2 LoRA -> marked unassigned, NOT refilled by load_stacks/backfill
    k2["components"]["edit_loras"]["identity_v2"] = ""
    stacks = upsert_stack(cfg, stacks, k2, mark_empty_edit_loras_unassigned=True)
    reloaded = load_stacks(cfg, cfg.discovered_models)
    k2_rel = next(s for s in reloaded if s["id"] == DEFAULT_KREA2_STACK_ID)
    assert k2_rel["components"]["edit_loras"]["identity_v2"] == ""
    assert "identity_v2" in (k2_rel["components"].get("edit_loras_unassigned") or [])

    readiness = evaluate_stack_readiness(k2_rel, cfg.discovered_models)
    assert readiness["edit_lora_status"]["identity_v2"]["present"] is False
    assert readiness["edit_lora_status"]["identity_v2"]["unassigned"] is True

    # Auto-binding a downloaded weight clears the unassigned flag cleanly
    _touch(store / "loras" / "krea2_identity_edit_v2.safetensors")
    cfg.discovered_models = discover_local_models(model_stores=cfg.model_stores)
    bound_stacks, bound = bind_downloaded_asset_to_stacks(
        cfg,
        reloaded,
        filename="krea2_identity_edit_v2.safetensors",
        subdir="loras",
        stack_id=DEFAULT_KREA2_STACK_ID,
        slot="edit_loras.identity_v2",
    )
    assert bound is True
    k2_bound = next(s for s in bound_stacks if s["id"] == DEFAULT_KREA2_STACK_ID)
    assert k2_bound["components"]["edit_loras"]["identity_v2"] == "krea2_identity_edit_v2.safetensors"
    assert "identity_v2" not in (k2_bound["components"].get("edit_loras_unassigned") or [])


def test_video_defaults_and_stack_autoheal_exclude_image_weights(tmp_path):
    """Image-only UNETs/VAEs must never leak into H3 Video defaults, and polluted video
    stack slots auto-heal once valid H3 video weights exist on disk."""
    from pipeline.stacks import save_stacks

    store = tmp_path / "models"
    _touch(store / "diffusion_models" / "minimax_h3_image_pruned_int8_convrot.safetensors")
    _touch(store / "diffusion_models" / "krea2_turbo_int8_convrot.safetensors")
    _touch(store / "text_encoders" / "qwen3vl_4b_int8_convrot.safetensors")
    _touch(store / "vae" / "minimax_h3_image_vae_fp16.safetensors")
    _touch(store / "vae" / "qwen_image_vae.safetensors")

    cfg_path = tmp_path / "config.json"
    state_dir = tmp_path / "state"
    cfg_path.write_text(json.dumps({
        "state_dir": str(state_dir),
        "model_stores": {"comfy_model_dirs": [str(store)], "llm_model_dirs": []},
        "comfy": {"comfy_root": str(tmp_path / "no_comfy")},
    }), encoding="utf-8")

    cfg = load_pipeline_config(cfg_path)
    assert cfg.comfy.default_unet == ""
    assert cfg.comfy.default_video_vae == ""
    assert cfg.comfy.default_audio_vae == ""
    assert cfg.discovered_models["h3_unets"] == []
    assert cfg.discovered_models["video_vaes"] == []
    assert cfg.discovered_models["audio_vaes"] == []

    # Create a polluted stacks.json with image weights stuffed into minimax_h3_default
    stacks = load_stacks(cfg, cfg.discovered_models)
    h3_vid = next(s for s in stacks if s["id"] == DEFAULT_H3_STACK_ID)
    h3_vid["components"]["unet"] = "minimax_h3_image_pruned_int8_convrot.safetensors"
    h3_vid["components"]["video_vae"] = "minimax_h3_image_vae_fp16.safetensors"
    h3_vid["components"]["audio_vae"] = "minimax_h3_image_vae_fp16.safetensors"
    save_stacks(cfg, stacks)
    # Pollution came from an early wiring bug, so only pre-v3 files get the repair.
    stacks_path = state_dir / "stacks.json"
    legacy = json.loads(stacks_path.read_text(encoding="utf-8"))
    legacy["version"] = 2
    stacks_path.write_text(json.dumps(legacy), encoding="utf-8")

    # Now add real MiniMax H3 Video weights and reload
    _touch(store / "diffusion_models" / "minimax_h3_fl2va_pruned_w6a8.safetensors")
    _touch(store / "text_encoders" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    _touch(store / "vae" / "minimax_h3_sol_vae.safetensors")
    _touch(store / "vae" / "minimax_h3_audio_vae.safetensors")

    cfg2 = load_pipeline_config(cfg_path)
    assert cfg2.comfy.default_unet == "minimax_h3_fl2va_pruned_w6a8.safetensors"
    assert cfg2.comfy.default_video_vae == "minimax_h3_sol_vae.safetensors"
    assert cfg2.comfy.default_audio_vae == "minimax_h3_audio_vae.safetensors"

    healed = load_stacks(cfg2, cfg2.discovered_models)
    h3_healed = next(s for s in healed if s["id"] == DEFAULT_H3_STACK_ID)
    assert h3_healed["components"]["unet"] == "minimax_h3_fl2va_pruned_w6a8.safetensors"
    assert h3_healed["components"]["video_vae"] == "minimax_h3_sol_vae.safetensors"
    assert h3_healed["components"]["audio_vae"] == "minimax_h3_audio_vae.safetensors"
    assert json.loads(stacks_path.read_text(encoding="utf-8"))["version"] == STACKS_VERSION

    # From v3 on, a model picked from the full list stays, whatever its name says.
    h3_healed["components"]["unet"] = "krea2_turbo_int8_convrot.safetensors"
    h3_healed["components"]["audio_vae"] = "minimax_h3_image_vae_fp16.safetensors"
    save_stacks(cfg2, healed)
    kept = next(s for s in load_stacks(cfg2, cfg2.discovered_models) if s["id"] == DEFAULT_H3_STACK_ID)
    assert kept["components"]["unet"] == "krea2_turbo_int8_convrot.safetensors"
    assert kept["components"]["audio_vae"] == "minimax_h3_image_vae_fp16.safetensors"


def test_stack_override_schema_only_exposes_weights_and_loader(tmp_path):
    """Stack override schemas for all adapters must only expose weights/edit_loras and
    loader precision settings, never sampling settings. Image request builders must
    honor config sampling settings & user LoRAs over stack defaults."""
    import asyncio
    from unittest.mock import AsyncMock
    from pipeline.loader import load_pipeline
    from server.app import StudioServer
    from server.store import StudioStore
    from server.vault import MemoryKeyring, VaultManager

    store_dir = tmp_path / "models"
    _touch(store_dir / "diffusion_models" / "minimax_h3_ref2va.safetensors")
    _touch(store_dir / "diffusion_models" / "minimax_h3_image_pruned.safetensors")
    _touch(store_dir / "diffusion_models" / "krea2_turbo_int8.safetensors")
    _touch(store_dir / "text_encoders" / "minimax_clip.safetensors")
    _touch(store_dir / "text_encoders" / "qwen3vl_4b.safetensors")
    _touch(store_dir / "vae" / "minimax_h3_sol_vae.safetensors")
    _touch(store_dir / "vae" / "minimax_h3_audio_vae.safetensors")
    _touch(store_dir / "vae" / "minimax_h3_image_vae.safetensors")
    _touch(store_dir / "vae" / "qwen_image_vae.safetensors")
    _touch(store_dir / "loras" / "user_style_lora.safetensors")

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({
        "state_dir": str(tmp_path / "state"),
        "model_stores": {"comfy_model_dirs": [str(store_dir)], "llm_model_dirs": []},
        "comfy": {"comfy_root": str(tmp_path / "no_comfy")},
    }), encoding="utf-8")

    cfg = load_pipeline_config(cfg_path)
    stacks = load_stacks(cfg, cfg.discovered_models)
    for st in stacks:
        schema = build_stack_override_schema(st, cfg.discovered_models)
        keys = [f["key"] for f in schema["fields"]]
        assert keys, f"Expected schema fields for {st['id']}"
        for k in keys:
            assert k.startswith(("components.", "loader.")), f"Unexpected non-stack key {k} in {st['id']}"

    async def _check():
        pipe = load_pipeline(cfg_path)
        pipe.comfy.start_ws_listener = AsyncMock()
        vault = VaultManager(tmp_path / "v.json", keyring=MemoryKeyring())
        store = StudioStore(tmp_path / "studio.db", vault=vault)
        try:
            srv = StudioServer(pipe, store)
            pipe.config.generation.loras = [{"on": True, "lora": "user_style_lora.safetensors", "strength": 0.65}]
            pipe.config.h3_image.steps = 12
            pipe.config.h3_image.megapixels = 6.5
            pipe.config.h3_image.aspect_ratio = "3:4"
            pipe.config.krea2.steps = 14
            pipe.config.krea2.megapixels = 1.6
            pipe.config.krea2.edit_profile = "general_v2"
            pipe.config.krea2.ref_boost = 3.2

            # Give stacks different defaults to prove config sampling & user LoRAs win
            for st in pipe.stacks:
                st["defaults"] = {"steps": 4, "megapixels": 1.0, "aspect_ratio": "1:1"}
                st["edit_defaults"] = {"active_profile": "identity_v1_2", "ref_boost": 1.1}

            h3i_req, _, _ = srv._h3_image_request_from_body({"prompt": "test"})
            assert h3i_req.steps == 12
            assert h3i_req.megapixels == 6.5
            assert h3i_req.aspect_ratio == "3:4"
            assert h3i_req.loras == [{"on": True, "lora": "user_style_lora.safetensors", "strength": 0.65}]

            k2_req, _, _ = srv._krea2_request_from_body({"prompt": "test"})
            assert k2_req.steps == 8
            assert k2_req.sampler_name == "euler"
            assert k2_req.scheduler == "simple"
            assert k2_req.megapixels == 1.6
            assert k2_req.edit_profile == "general_v2"
            assert k2_req.ref_boost == 3.2
            assert k2_req.loras == [{"on": True, "lora": "user_style_lora.safetensors", "strength": 0.65}]
        finally:
            store.close()
            await pipe.close()

    asyncio.run(_check())


def test_stack_model_slots_offer_every_file_of_their_type(tmp_path):
    """Model dropdowns list every diffusion model / text encoder / VAE / LoRA for every adapter,
    with the adapter's name matches first, instead of only the files whose names match."""
    from pipeline.stacks import DEFAULT_H3_IMAGE_STACK_ID

    store = tmp_path / "models"
    unets = [
        "minimax_h3_ref2va.safetensors",
        "minimax_h3_image_pruned.safetensors",
        "krea2_turbo_int8.safetensors",
        "my_finetune.safetensors",
        "flux/flux_dev.safetensors",
    ]
    for u in unets:
        _touch(store / "diffusion_models" / u)
    for c in ("minimax_clip.safetensors", "qwen3vl_4b.safetensors", "t5xxl.safetensors"):
        _touch(store / "text_encoders" / c)
    for v in ("minimax_h3_sol_vae.safetensors", "minimax_h3_audio_vae.safetensors", "qwen_image_vae.safetensors", "ae.safetensors"):
        _touch(store / "vae" / v)
    _touch(store / "loras" / "krea2_identity_edit_v2.safetensors")
    _touch(store / "loras" / "user_style_lora.safetensors")

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({
        "state_dir": str(tmp_path / "state"),
        "model_stores": {"comfy_model_dirs": [str(store)], "llm_model_dirs": []},
        "comfy": {"comfy_root": str(tmp_path / "no_comfy")},
    }), encoding="utf-8")
    cfg = load_pipeline_config(cfg_path)
    disc = cfg.discovered_models
    by_id = {s["id"]: s for s in load_stacks(cfg, disc)}

    def fields(stack_id):
        return {f["key"]: f for f in build_stack_override_schema(by_id[stack_id], disc)["fields"]}

    expect_unets = {u.replace("\\", "/") for u in unets}
    for sid, first in (
        (DEFAULT_H3_STACK_ID, "minimax_h3_ref2va.safetensors"),
        (DEFAULT_KREA2_STACK_ID, "krea2_turbo_int8.safetensors"),
        (DEFAULT_H3_IMAGE_STACK_ID, "minimax_h3_image_pruned.safetensors"),
    ):
        f = fields(sid)
        unet = f["components.unet"]
        assert set(unet["options"]) == expect_unets, sid
        assert unet["options"][0] == first and unet["suggested"][0] == first
        assert unet["noun"] == "diffusion models"
        assert len(f["components.clip"]["options"]) == 3
        for key in ("components.vae", "components.video_vae", "components.audio_vae"):
            if key in f:
                assert len(f[key]["options"]) == 4, (sid, key)

    vid = fields(DEFAULT_H3_STACK_ID)
    assert vid["components.audio_vae"]["options"][0] == "minimax_h3_audio_vae.safetensors"
    assert "minimax_h3_audio_vae.safetensors" not in vid["components.video_vae"]["suggested"]
    k2 = fields(DEFAULT_KREA2_STACK_ID)
    ident = k2["components.edit_loras.identity_v2"]
    assert ident["options"] == ["", "krea2_identity_edit_v2.safetensors", "user_style_lora.safetensors"]
    assert ident["suggested"] == ["krea2_identity_edit_v2.safetensors"]


def test_frontend_slot_sources_mirror_the_server_table():
    import re

    from pipeline.stacks import _SLOT_SOURCES

    js = (KEYSTONE_ROOT / "web" / "model_combo.js").read_text(encoding="utf-8")
    block = re.search(r"// slot-sources:begin\s*export const SLOT_SOURCES = (\{.*?\});\s*// slot-sources:end", js, re.S)
    assert block, "SLOT_SOURCES markers missing from web/model_combo.js"
    assert json.loads(block.group(1)) == _SLOT_SOURCES
