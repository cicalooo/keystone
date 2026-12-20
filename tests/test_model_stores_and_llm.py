"""Tests for folder browser API, multi-folder ComfyUI/LLM model stores, extra_model_paths.yaml, and llama.cpp."""
from __future__ import annotations

import asyncio
import json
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
    build_llama_server_command,
    generate_berth_toml,
    validate_berth_toml,
    write_berth_toml,
)
from pipeline.config import (
    ModelStoreConfig,
    PipelineConfig,
    discover_local_models,
    load_pipeline_config,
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
    (llm_dir / "gguf" / "TestModel-IQ3_M.gguf").write_bytes(b"GGUF" + b"\x00" * 1024)
    (llm_dir / "gguf" / "TestModel.mmproj-Q8_0.gguf").write_bytes(b"GGUF" + b"\x00" * 512)

    ms = ModelStoreConfig(comfy_model_dirs=[str(store1)], llm_model_dirs=[str(llm_dir)])
    disc = discover_local_models(tmp_path / "empty_comfy", model_stores=ms)
    assert "minimax_test_h3.safetensors" in disc["h3_unets"]
    assert "minimax_h3_clip.safetensors" in disc["text_encoders"]
    assert "h3_style.safetensors" in disc["loras"]
    assert len(disc["llm_gguf_items"]) == 1
    assert len(disc["mmproj_items"]) == 1
    assert list(disc["backends"].keys()) == ["llamacpp", "ninfer", "basalt"]
    assert disc["ninfer_items"] == []

    yaml_out = write_comfy_extra_model_paths([str(store1)], tmp_path / "extra_model_paths.yaml")
    parsed = yaml.safe_load(yaml_out.read_text(encoding="utf-8"))
    assert "keystone_store_0" in parsed
    assert parsed["keystone_store_0"]["base_path"] == str(store1.resolve())


def test_llama_server_command_berth_toml_and_vision_payload(tmp_path):
    gguf = tmp_path / "model.gguf"
    mmproj = tmp_path / "model.mmproj-Q8_0.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 1024)
    mmproj.write_bytes(b"GGUF" + b"\x00" * 512)

    cfg = PipelineConfig(state_dir=str(tmp_path))
    cfg.comfy.extra_model_paths_file = str(tmp_path / "extra.yaml")
    cfg.llm.model_path = str(gguf)
    cfg.llm.mmproj_path = str(mmproj)
    cfg.llm.reasoning_strength = "high"

    cmd = build_llama_server_command(cfg.llm)
    assert "llama-server" in cmd[0]
    assert str(gguf) in cmd
    assert "--mmproj" in cmd and str(mmproj) in cmd
    assert "--request-log-jsonl" not in cmd

    toml_path = write_berth_toml(cfg, tmp_path / "berth.toml")
    txt = toml_path.read_text(encoding="utf-8")
    assert 'type = "llamacpp"' in txt
    assert 'type = "comfyui"' in txt
    assert 'type = "ninfer"' not in txt
    assert "--disable-metadata" in txt

    ok, out = validate_berth_toml(cfg.berth.berth_bin, toml_path)
    assert ok, f"Berth strict check failed: {out}"

    vc = VisionLLMClient(config=cfg.llm, berth=None)  # type: ignore[arg-type]
    p_lc = vc.build_chat_payload([{"role": "user", "content": "test"}])
    assert p_lc["chat_template_kwargs"]["reasoning_strength"] == "high"
    assert "reasoning_effort" not in p_lc


def test_config_with_missing_ninfer_model_falls_back_to_llamacpp(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "berth": {"llamacpp_engine_name": "keystone-llamacpp", "ninfer_engine_name": "keystone-ninfer"},
                "llm": {
                    "backend": "ninfer",
                    "context_length": 32768,
                    "ninfer_model_path": "/tmp/legacy.ninfer",
                    "ninfer_context_length": 65536,
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = load_pipeline_config(cfg_file)
    assert cfg.llm.backend == "llamacpp"
    assert cfg.llm.context_length == 32768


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
        pipe.berth.reload_llm_engine = AsyncMock(return_value={"ok": True, "daemon_reloaded": True, "gateway_reloaded": True})
        pipe.berth.is_gateway_reachable = AsyncMock(return_value=True)  # gateway mode: model switch reloads Berth
        pipe.berth.served_model_ids = AsyncMock(return_value={"my_vision"})

        custom_comfy = tmp_path / "my_comfy_models"
        (custom_comfy / "diffusion_models").mkdir(parents=True)
        (custom_comfy / "diffusion_models" / "h3_custom.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")

        custom_llm = tmp_path / "my_llms"
        custom_llm.mkdir()
        gguf_file = custom_llm / "my_vision.gguf"
        mmproj_file = custom_llm / "my_vision.mmproj-Q8_0.gguf"
        draft_file = custom_llm / "dflash-my_vision.gguf"
        gguf_file.write_bytes(b"GGUF" + b"\x00" * 2048)
        mmproj_file.write_bytes(b"GGUF" + b"\x00" * 512)
        draft_file.write_bytes(b"GGUF" + b"\x00" * 512)

        st = StudioStore(tmp_path / "studio.db", vault=VaultManager(tmp_path / "vault.json", keyring=MemoryKeyring()))
        app = create_app(pipeline=pipe, store=st)

        async with TestClient(TestServer(app)) as client:
            # External unauthenticated browse must be denied (403)
            assert (await client.get(f"/api/fs/browse?path={tmp_path}")).status == 403

            r_idx = await client.get("/")
            m = re.search(r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"', await r_idx.text())
            assert m
            hdrs = {STREAM_TOKEN_HEADER: m.group(1)}

            # Authenticated folder browse returns child folders with ComfyUI / GGUF hints
            rb = await client.get(f"/api/fs/browse?path={tmp_path}", headers=hdrs)
            assert rb.status == 200
            bdata = await rb.json()
            by_name = {e["name"]: e for e in bdata["entries"]}
            assert by_name["my_comfy_models"]["comfy_hint"] is True
            assert by_name["my_llms"]["gguf_count"] == 3

            # Update model stores -> rescans, writes extra_model_paths.yaml, hot-reloads ComfyUI
            rms = await client.post(
                "/api/model-stores",
                headers=hdrs,
                json={"comfy_model_dirs": [str(custom_comfy)], "llm_model_dirs": [str(custom_llm)]},
            )
            assert rms.status == 200
            ms_data = await rms.json()
            assert "h3_custom.safetensors" in ms_data["discovered_models"]["h3_unets"]
            assert any(i["path"] == str(gguf_file.resolve()) for i in ms_data["discovered_models"]["llm_gguf_items"])
            assert any(i["path"] == str(draft_file.resolve()) for i in ms_data["discovered_models"]["draft_gguf_items"])
            assert not any(i["path"] == str(draft_file.resolve()) for i in ms_data["discovered_models"]["llm_gguf_items"])
            main_item = next(i for i in ms_data["discovered_models"]["llm_gguf_items"] if i["path"] == str(gguf_file.resolve()))
            assert main_item["dflash"] is True
            pipe.comfy.reload_model_paths.assert_awaited_once()

            # NInfer without a .ninfer model, and unknown backends, are rejected cleanly
            r_bad = await client.post(
                "/api/llm/apply",
                headers=hdrs,
                json={"backend": "ninfer"},
            )
            assert r_bad.status == 400
            r_bad2 = await client.post("/api/llm/apply", headers=hdrs, json={"backend": "vllm"})
            assert r_bad2.status == 400

            # Apply llama.cpp config via /api/llm/apply
            rl = await client.post(
                "/api/llm/apply",
                headers=hdrs,
                json={
                    "backend": "llamacpp",
                    "model_path": str(gguf_file),
                    "mmproj_path": str(mmproj_file),
                    "draft_model_path": str(draft_file),
                    "speculation": "dflash",
                    "cache_reuse": 512,
                    "context_length": 16384,
                    "reasoning_strength": "high",
                },
            )
            assert rl.status == 200
            ldata = await rl.json()
            assert ldata["config"]["llm"]["backend"] == "llamacpp"
            assert ldata["config"]["llm"]["context_length"] == 16384
            assert ldata["config"]["llm"]["model_alias"] == "my_vision"
            assert ldata["config"]["llm"]["draft_model_path"] == str(draft_file)
            assert ldata["config"]["llm"]["speculation"] == "dflash"
            assert ldata["config"]["llm"]["cache_reuse"] == 512
            assert ldata["speculation"]["type"] == "draft-dflash"
            pipe.berth.reload_llm_engine.assert_awaited_once()

    asyncio.run(_run())


def test_llm_preset_endpoint_applies_preset(tmp_path):
    async def _run():
        import server.app as app_mod

        cfg_file = tmp_path / "config.json"
        pipe = load_pipeline(cfg_file)
        pipe.config.state_dir = str(tmp_path)
        pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        pipe.config.berth.config_file = str(tmp_path / "berth.toml")
        pipe.comfy.start_ws_listener = AsyncMock()
        pipe.comfy.is_reachable = AsyncMock(return_value=True)
        pipe.berth.reload_llm_engine = AsyncMock(return_value={"ok": True, "daemon_reloaded": True, "gateway_reloaded": True})
        pipe.berth.is_gateway_reachable = AsyncMock(return_value=True)
        pipe.berth.served_model_ids = AsyncMock(return_value=set())

        main = tmp_path / "main.gguf"; main.write_bytes(b"GGUF" + b"\x00" * 512)
        mmproj = tmp_path / "main.mmproj-f16.gguf"; mmproj.write_bytes(b"GGUF" + b"\x00" * 512)
        sidecar = tmp_path / "mtp-sidecar.gguf"; sidecar.write_bytes(b"GGUF" + b"\x00" * 512)
        art = tmp_path / "model.ninfer"; art.write_bytes(b"ninfer")
        orig = dict(app_mod.LLM_PRESETS)
        app_mod.LLM_PRESETS["llamacpp_krea2"] = {
            "backend": "llamacpp", "model_path": str(main), "mmproj_path": str(mmproj),
            "draft_model_path": str(sidecar), "speculation": "auto", "spec_draft_n_max": 3,
            "context_length": 32768, "kv_cache_type": "q8_0",
        }
        app_mod.LLM_PRESETS["ninfer_qwen4_minimax"] = {
            "backend": "ninfer", "ninfer_model_path": str(art), "ninfer_context_length": 32768,
            "ninfer_kv_dtype": "int8", "ninfer_vision": True,
        }
        try:
            st = StudioStore(tmp_path / "studio.db", vault=VaultManager(tmp_path / "vault.json", keyring=MemoryKeyring()))
            app = create_app(pipeline=pipe, store=st)
            async with TestClient(TestServer(app)) as client:
                r_idx = await client.get("/")
                m = re.search(r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"', await r_idx.text())
                hdrs = {STREAM_TOKEN_HEADER: m.group(1)}

                assert (await client.post("/api/llm/preset", headers=hdrs, json={"preset": "nope"})).status == 400

                r = await client.post("/api/llm/preset", headers=hdrs, json={"preset": "llamacpp_krea2"})
                assert r.status == 200
                llm = (await r.json())["config"]["llm"]
                assert llm["backend"] == "llamacpp"
                assert llm["model_path"] == str(main)
                assert llm["mmproj_path"] == str(mmproj)
                assert llm["draft_model_path"] == str(sidecar)
                assert llm["spec_draft_n_max"] == 3
                assert llm["context_length"] == 32768

                r2 = await client.post("/api/llm/preset", headers=hdrs, json={"preset": "ninfer_qwen4_minimax"})
                assert r2.status == 200
                llm2 = (await r2.json())["config"]["llm"]
                assert llm2["backend"] == "ninfer"
                assert llm2["ninfer_model_path"] == str(art)
                assert llm2["ninfer_kv_dtype"] == "int8"
        finally:
            app_mod.LLM_PRESETS.clear(); app_mod.LLM_PRESETS.update(orig)

    asyncio.run(_run())


def test_subdir_discovery_collapses_split_shards_and_preserves_symlinks(tmp_path):
    import struct

    def _s(text: str) -> bytes:
        b = text.encode()
        return struct.pack("<Q", len(b)) + b

    def _write_gguf(path: Path, kv: dict) -> Path:
        out = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(kv)))
        for key, val in kv.items():
            out += _s(key)
            if isinstance(val, str):
                out += struct.pack("<I", 8) + _s(val)
            else:
                out += struct.pack("<I", 4) + struct.pack("<I", int(val))
        path.write_bytes(bytes(out))
        return path

    llm_dir = tmp_path / "llm"
    repo_dir = llm_dir / "Qwen4-Unbound"
    quant_dir = repo_dir / "IQ3_S"
    quant_dir.mkdir(parents=True)
    _write_gguf(
        quant_dir / "Qwen4-IQ3_S-00001-of-00002.gguf",
        {"general.architecture": "qwen4exp", "qwen4exp.nextn_predict_layers": 1, "split.no": 0, "split.count": 2},
    )
    _write_gguf(quant_dir / "Qwen4-IQ3_S-00002-of-00002.gguf", {"split.no": 1, "split.count": 2})
    mm = _write_gguf(repo_dir / "mmproj-BF16.gguf", {"general.architecture": "clip", "clip.projector_type": "qwen4exp"})

    sym_dir = llm_dir / "RVN-vision"
    sym_dir.mkdir()
    real_mm = tmp_path / "external_mmproj.gguf"
    _write_gguf(real_mm, {"general.architecture": "clip"})
    (sym_dir / "RVN-mmproj.gguf").symlink_to(real_mm)
    _write_gguf(sym_dir / "RVN-IQ4_XS-mtp.gguf", {"general.architecture": "qwen35", "qwen35.nextn_predict_layers": 1})

    disc = discover_local_models(tmp_path / "no_comfy", model_stores=ModelStoreConfig(comfy_model_dirs=[], llm_model_dirs=[str(llm_dir)]))
    names = [i["name"] for i in disc["llm_gguf_items"]]
    assert "Qwen4-IQ3_S-00001-of-00002.gguf" in names
    assert "Qwen4-IQ3_S-00002-of-00002.gguf" not in names
    q4_item = next(i for i in disc["llm_gguf_items"] if i["name"] == "Qwen4-IQ3_S-00001-of-00002.gguf")
    assert q4_item["split_count"] == 2
    assert q4_item["subdir"] == "Qwen4-Unbound/IQ3_S"
    assert q4_item["group"] == "Qwen4-Unbound"
    assert q4_item["companion_mmproj"] == str(mm)
    assert q4_item["has_vision"] is True

    rvn_item = next(i for i in disc["llm_gguf_items"] if i["name"] == "RVN-IQ4_XS-mtp.gguf")
    assert rvn_item["has_vision"] is True
    assert rvn_item["companion_mmproj"].endswith("RVN-vision/RVN-mmproj.gguf")
