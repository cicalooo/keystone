"""Tests for folder browser API, multi-folder ComfyUI/LLM model stores, extra_model_paths.yaml, and ninfer-serve."""
from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import yaml
from aiohttp.test_utils import TestClient, TestServer

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))

from pipeline.berth import (
    build_ninfer_serve_command,
    generate_berth_toml,
    validate_berth_toml,
    write_berth_toml,
)
from pipeline.config import (
    LLMConfig,
    ModelStoreConfig,
    PipelineConfig,
    discover_local_models,
    write_comfy_extra_model_paths,
)
from pipeline.loader import load_pipeline
from pipeline.vision_llm import VisionLLMClient
from server.app import STREAM_TOKEN_HEADER, create_app
from server.store import StudioStore
from server.vault import MemoryKeyring, VaultManager


def test_multi_folder_discovery_and_extra_model_paths_yaml(tmp_path):
    store1 = tmp_path / "comfy_store_1"
    (store1 / "diffusion_models").mkdir(parents=True)
    (store1 / "text_encoders").mkdir(parents=True)
    (store1 / "vae").mkdir(parents=True)
    (store1 / "loras").mkdir(parents=True)
    (store1 / "diffusion_models" / "minimax_test_h3.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
    (store1 / "text_encoders" / "minimax_h3_clip.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
    (store1 / "vae" / "minimax_h3_sol_vae.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
    (store1 / "loras" / "h3_style.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")

    llm_dir = tmp_path / "llm_store"
    (llm_dir / "gguf").mkdir(parents=True)
    (llm_dir / "nf").mkdir(parents=True)
    (llm_dir / "gguf" / "TestModel-IQ3_M.gguf").write_bytes(b"GGUF" + b"\x00" * 1024)
    (llm_dir / "gguf" / "TestModel.mmproj-Q8_0.gguf").write_bytes(b"GGUF" + b"\x00" * 512)
    (llm_dir / "nf" / "Qwen3.5-9B-vision.ninfer").write_bytes(b"NINF" + b"\x00" * 2048)

    ms = ModelStoreConfig(comfy_model_dirs=[str(store1)], llm_model_dirs=[str(llm_dir)])
    disc = discover_local_models(tmp_path / "empty_comfy", model_stores=ms)
    assert "minimax_test_h3.safetensors" in disc["h3_unets"]
    assert "minimax_h3_clip.safetensors" in disc["text_encoders"]
    assert "h3_style.safetensors" in disc["loras"]
    assert len(disc["llm_gguf_items"]) == 1
    assert len(disc["mmproj_items"]) == 1
    assert len(disc["ninfer_items"]) == 1
    assert disc["ninfer_items"][0]["has_vision"] is True

    yaml_out = write_comfy_extra_model_paths([str(store1)], tmp_path / "extra_model_paths.yaml")
    parsed = yaml.safe_load(yaml_out.read_text(encoding="utf-8"))
    assert "keystone_store_0" in parsed
    assert parsed["keystone_store_0"]["base_path"] == str(store1.resolve())


def test_ninfer_serve_command_berth_toml_and_vision_payload(tmp_path):
    gguf = tmp_path / "model.gguf"
    nf = tmp_path / "qwen-vision.ninfer"
    gguf.write_bytes(b"GGUF" + b"\x00" * 1024)
    nf.write_bytes(b"NINF" + b"\x00" * 1024)

    cfg = PipelineConfig(state_dir=str(tmp_path))
    cfg.comfy.extra_model_paths_file = str(tmp_path / "extra.yaml")
    cfg.llm.model_path = str(gguf)
    cfg.llm.ninfer_model_path = str(nf)
    cfg.llm.ninfer_vision = True
    cfg.llm.ninfer_vision_residency = "overlay"
    cfg.llm.ninfer_vision_max_merged = 768
    cfg.llm.reasoning_strength = "high"

    cmd = build_ninfer_serve_command(cfg.llm)
    assert "ninfer-serve" in cmd[0]
    assert str(nf) in cmd
    assert "--vision" in cmd
    assert "--vision-residency" in cmd and "overlay" in cmd
    assert "--default-reasoning-effort" in cmd and "high" in cmd
    assert "--request-log-jsonl" not in cmd

    toml_path = write_berth_toml(cfg, tmp_path / "berth.toml")
    txt = toml_path.read_text(encoding="utf-8")
    assert 'type = "ninfer"' in txt
    assert 'type = "llamacpp"' in txt
    assert 'type = "comfyui"' in txt
    assert "--disable-metadata" in txt
    assert "--request-log-jsonl" not in txt

    ok, out = validate_berth_toml(cfg.berth.berth_bin, toml_path)
    assert ok, f"Berth strict check failed: {out}"

    # VisionLLMClient payload formatting differences between ninfer and llamacpp
    cfg.llm.backend = "ninfer"
    vc = VisionLLMClient(config=cfg.llm, berth=None)  # type: ignore[arg-type]
    p_nf = vc.build_chat_payload([{"role": "user", "content": "test"}])
    assert p_nf["reasoning_effort"] == "high"
    assert "chat_template_kwargs" not in p_nf
    assert "enable_thinking" not in p_nf

    cfg.llm.backend = "llamacpp"
    p_lc = vc.build_chat_payload([{"role": "user", "content": "test"}])
    assert p_lc["chat_template_kwargs"]["reasoning_strength"] == "high"
    assert "reasoning_effort" not in p_lc


def test_folder_browser_model_stores_and_llm_apply_endpoints(tmp_path):
    async def _run():
        cfg_file = tmp_path / "config.json"
        pipe = load_pipeline(cfg_file)
        pipe.config.state_dir = str(tmp_path)
        pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        pipe.config.berth.config_file = str(tmp_path / "berth.toml")
        pipe.comfy.start_ws_listener = AsyncMock()
        pipe.comfy.is_reachable = AsyncMock(return_value=True)
        pipe.comfy.reload_model_paths = AsyncMock(return_value={"ok": True, "counts": {"diffusion_models": 1}})
        pipe.berth.reload_llm_engine = AsyncMock(return_value={"ok": True, "backend": "ninfer", "model": "demo"})

        custom_comfy = tmp_path / "my_comfy_models"
        (custom_comfy / "diffusion_models").mkdir(parents=True)
        (custom_comfy / "diffusion_models" / "h3_custom.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")

        custom_llm = tmp_path / "my_llms"
        custom_llm.mkdir()
        nf_file = custom_llm / "my_vision.ninfer"
        nf_file.write_bytes(b"NINF" + b"\x00" * 2048)

        st = StudioStore(tmp_path / "studio.db", vault=VaultManager(tmp_path / "vault.json", keyring=MemoryKeyring()))
        app = create_app(pipeline=pipe, store=st)

        async with TestClient(TestServer(app)) as client:
            # External unauthenticated browse must be denied (403)
            assert (await client.get(f"/api/fs/browse?path={tmp_path}")).status == 403

            r_idx = await client.get("/")
            m = re.search(r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"', await r_idx.text())
            assert m
            hdrs = {STREAM_TOKEN_HEADER: m.group(1)}

            # Authenticated folder browse returns child folders with ComfyUI / ninfer hints
            rb = await client.get(f"/api/fs/browse?path={tmp_path}", headers=hdrs)
            assert rb.status == 200
            bdata = await rb.json()
            by_name = {e["name"]: e for e in bdata["entries"]}
            assert by_name["my_comfy_models"]["comfy_hint"] is True
            assert by_name["my_llms"]["ninfer_count"] == 1

            # Update model stores -> rescans, writes extra_model_paths.yaml, hot-reloads ComfyUI
            rms = await client.post(
                "/api/model-stores",
                headers=hdrs,
                json={"comfy_model_dirs": [str(custom_comfy)], "llm_model_dirs": [str(custom_llm)]},
            )
            assert rms.status == 200
            ms_data = await rms.json()
            assert "h3_custom.safetensors" in ms_data["discovered_models"]["h3_unets"]
            assert any(i["path"] == str(nf_file.resolve()) for i in ms_data["discovered_models"]["ninfer_items"])
            pipe.comfy.reload_model_paths.assert_awaited_once()

            # Switch LLM backend to ninfer via /api/llm/apply
            rl = await client.post(
                "/api/llm/apply",
                headers=hdrs,
                json={
                    "backend": "ninfer",
                    "ninfer_model_path": str(nf_file),
                    "ninfer_context_length": 16384,
                    "ninfer_vision": True,
                    "reasoning_strength": "high",
                },
            )
            assert rl.status == 200
            ldata = await rl.json()
            assert ldata["config"]["llm"]["backend"] == "ninfer"
            assert ldata["config"]["llm"]["ninfer_context_length"] == 16384
            pipe.berth.reload_llm_engine.assert_awaited_once()

    asyncio.run(_run())
