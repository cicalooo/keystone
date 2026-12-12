"""Tests for recommended Keystone improvements (schemas, cadence, TorchCompile, outputs remix, JS tests)."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))

from pipeline.config import (
    H3ImageGenerationRequest,
    Krea2GenerationRequest,
    PipelineConfig,
    load_pipeline_config,
    normalize_compile_dit,
    resolve_live_preview_cadence,
)
from pipeline.h3_image_workflow import build_h3_image_workflow
from pipeline.h3_workflow import build_h3_workflow
from pipeline.krea2_workflow import build_krea2_workflow
from pipeline.schemas import apply_config_patch


def test_resolve_live_preview_cadence_and_h3_workflow_wiring():
    assert resolve_live_preview_cadence(0, 4, 0.3, 5.0) == 1
    assert resolve_live_preview_cadence(0, 6, 0.4, 5.0) == 1
    assert resolve_live_preview_cadence(0, 10, 0.8, 5.0) == 2
    assert resolve_live_preview_cadence(0, 16, 0.4, 5.0) == 3
    assert resolve_live_preview_cadence(4, 6, 0.4, 5.0) == 4

    cfg = load_pipeline_config(KEYSTONE_ROOT / "nonexistent.json")
    assert cfg.live_preview.every_n_steps == 0

    from pipeline.config import H3GenerationRequest

    g_short, m_short = build_h3_workflow(H3GenerationRequest(prompt="Short turbo.", steps=6, megapixels=0.4, duration=5.0), cfg)
    lp_short = next(n for n in g_short.values() if n["class_type"] == "KeystoneLivePreview")
    assert lp_short["inputs"]["every_n_steps"] == 1
    assert m_short["prompt"] == "Short turbo."

    g_long, m_long = build_h3_workflow(H3GenerationRequest(prompt="Long clip.", steps=16, megapixels=0.8, duration=10.0), cfg)
    lp_long = next(n for n in g_long.values() if n["class_type"] == "KeystoneLivePreview")
    assert lp_long["inputs"]["every_n_steps"] == 3
    assert m_long["live_preview_every_n_steps"] == 3


def test_apply_config_patch_clamps_syncs_and_locks_krea2():
    cfg = PipelineConfig()
    touched = apply_config_patch(
        cfg,
        {
            "active_modality": "image",
            "generation": {
                "sampler_name": "res4com_turbo",
                "scheduler": "ddim_uniform",
                "steps": 999,
            },
            "krea2": {
                "sampler_name": "er_sde",
                "scheduler": "power_shift",
                "steps": 25,
                "compile_dit": "cudagraphs",
            },
            "h3_image": {
                "compile_dit": "inductor",
                "steps": 12,
            },
            "live_preview": {
                "pip_auto_open": True,
                "every_n_steps": 2,
                "tae_decoder": "custom.safetensors",
            },
        },
        valid_edit_profiles={"identity_v2_restage", "general_v2"},
    )
    assert "generation" in touched and "krea2" in touched
    assert cfg.active_modality == "image"
    assert cfg.generation.sampler_name == "res_multistep"
    assert cfg.generation.scheduler == "flow_turbo"
    assert cfg.generation.steps == 50
    assert cfg.krea2.sampler_name == "euler"
    assert cfg.krea2.scheduler == "simple"
    assert cfg.krea2.steps == 8
    assert cfg.krea2.compile_dit == "cudagraphs"
    assert cfg.h3_image.compile_dit == "inductor"
    assert cfg.h3_image.steps == 12
    assert cfg.ui.pip_auto_open is True
    assert cfg.live_preview.every_n_steps == 2
    assert cfg.comfy.default_tae_decoder == "custom.safetensors"
    assert normalize_compile_dit("bogus") == "off"


def test_opt_in_torch_compile_model_in_image_workflows():
    cfg = PipelineConfig()
    cfg.discovered_models = {
        "krea2_unets": ["krea2_turbo.safetensors"],
        "krea2_clips": ["qwen3vl_4b.safetensors"],
        "krea2_vaes": ["qwen_image_vae.safetensors"],
        "h3_image_unets": ["minimax_h3_image.safetensors"],
        "h3_clips": ["qwen3vl_32b.safetensors"],
        "h3_image_vaes": ["minimax_h3_image_vae.safetensors"],
    }

    # Off omits TorchCompileModel
    g_off, m_off = build_krea2_workflow(Krea2GenerationRequest(prompt="Portrait", mode="KREA2_T2I", compile_dit="off"), cfg)
    assert not any(n["class_type"] == "TorchCompileModel" for n in g_off.values())
    assert m_off["compile_dit"] == "off"

    # cudagraphs emits TorchCompileModel for Krea 2
    g_cg, m_cg = build_krea2_workflow(Krea2GenerationRequest(prompt="Portrait", mode="KREA2_T2I", compile_dit="cudagraphs"), cfg)
    tc_k2 = [n for n in g_cg.values() if n["class_type"] == "TorchCompileModel"]
    assert len(tc_k2) == 1 and tc_k2[0]["inputs"]["backend"] == "cudagraphs"
    assert m_cg["compile_dit"] == "cudagraphs" and m_cg["prompt"] == "Portrait"

    # inductor emits TorchCompileModel for H3 Image
    g_ind, m_ind = build_h3_image_workflow(H3ImageGenerationRequest(prompt="Landscape", compile_dit="inductor"), cfg)
    tc_h3i = [n for n in g_ind.values() if n["class_type"] == "TorchCompileModel"]
    assert len(tc_h3i) == 1 and tc_h3i[0]["inputs"]["backend"] == "inductor"
    assert m_ind["compile_dit"] == "inductor" and m_ind["prompt"] == "Landscape"


def test_outputs_endpoint_attaches_job_meta_for_remix(tmp_path):
    import asyncio
    import re
    from aiohttp.test_utils import TestClient, TestServer
    from pipeline.loader import load_pipeline
    from server.app import STREAM_TOKEN_HEADER, create_app
    from server.store import StudioStore
    from server.vault import MemoryKeyring, VaultManager

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text("{}", encoding="utf-8")
    out_dir = tmp_path / "comfy" / "output" / "video"
    out_dir.mkdir(parents=True)
    clip = out_dir / "keystone_00001.mp4"
    clip.write_bytes(b"fake-mp4-data")

    async def _run():
        pipe = load_pipeline(cfg_path)
        pipe.config.state_dir = str(tmp_path)
        pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        pipe.config.berth.config_file = str(tmp_path / "berth.toml")
        pipe.config.comfy.comfy_root = str(tmp_path / "comfy")
        pipe.comfy.start_ws_listener = AsyncMock()
        vault = VaultManager(tmp_path / "vault.json", keyring=MemoryKeyring())
        store = StudioStore(tmp_path / "studio.db", vault=vault)
        store.create_job(
            prompt_id="pid-remix-1",
            conversation_id="conv-1",
            message_id="msg-1",
            mode="T2VA",
            aspect_ratio="9:16",
            duration=6.0,
            attention_preset="h3_auto",
            cache_preset="off",
            total_steps=6,
            meta={
                "prompt": "Neon train passing in mist",
                "seed": 77,
                "sampler_name": "res_multistep",
                "scheduler": "flow_turbo",
                "steps": 6,
                "megapixels": 0.4,
            },
        )
        store.update_job_by_prompt_id(
            "pid-remix-1",
            status="done",
            outputs=[{"filename": "keystone_00001.mp4", "subfolder": "video", "rel_path": "video/keystone_00001.mp4", "kind": "video"}],
        )
        app = create_app(pipeline=pipe, store=store)
        try:
            async with TestClient(TestServer(app)) as client:
                home = await client.get("/")
                assert home.status == 200
                m = re.search(r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"', await home.text())
                assert m
                resp = await client.get("/api/outputs", headers={STREAM_TOKEN_HEADER: m.group(1)})
                assert resp.status == 200
                data = await resp.json()
                assert len(data["outputs"]) == 1
                jm = data["outputs"][0]["job_meta"]
                assert jm["prompt"] == "Neon train passing in mist"
                assert jm["seed"] == 77
                assert jm["sampler_name"] == "res_multistep"
                assert jm["scheduler"] == "flow_turbo"
        finally:
            store.close()
            await pipe.close()

    asyncio.run(_run())


def test_frontend_node_unit_tests():
    node_bin = shutil.which("node")
    assert node_bin, "node is required to run frontend tests"
    res = subprocess.run(
        [node_bin, "--test", str(KEYSTONE_ROOT / "tests" / "test_frontend_logic.mjs")],
        cwd=str(KEYSTONE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"node --test failed:\n{res.stdout}\n{res.stderr}"
