"""Unit tests for HF Hub recipes, companion reuse, repo parsing & resumable .part downloads."""
from __future__ import annotations

import asyncio
import hashlib
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))

from pipeline.config import ModelStoreConfig, PipelineConfig
from pipeline.hf_hub import (
    compute_vram_fit,
    inspect_repo_files,
    load_curated_recipes,
    parse_hf_repo_input,
    suggest_subdir_for_file,
)
from pipeline.stacks import load_stacks
from server.downloads import DownloadManager


def test_hf_recipes_companion_reuse_and_routing():
    repo_id, file_path = parse_hf_repo_input("https://huggingface.co/Comfy-Org/Krea-2/blob/main/split_files/vae/qwen_image_vae.safetensors")
    assert repo_id == "Comfy-Org/Krea-2"
    assert file_path == "split_files/vae/qwen_image_vae.safetensors"
    assert suggest_subdir_for_file("krea2_identity_edit_v2.safetensors", "conradlocke/krea2-identity-edit") == "loras"
    assert suggest_subdir_for_file("Qwen3VL-Q4_K_M.gguf", "user/repo") == "llm"

    assert compute_vram_fit(16.0, 24.0)["status"] == "fits"
    assert compute_vram_fit(23.0, 24.0)["status"] == "tight"
    assert compute_vram_fit(30.0, 24.0)["status"] == "exceeds"

    disc = {
        "all_unets": [],
        "text_encoders": ["qwen3vl_4b_int8_convrot.safetensors"],
        "vaes": ["qwen_image_vae.safetensors"],
        "loras": ["krea2_identity_edit_v2.safetensors"],
    }
    recipes = load_curated_recipes(disc, gpu_vram_gib=24.0)
    int8_rec = next(r for r in recipes if r["id"] == "krea2_turbo_int8")
    by_fn = {f["filename"]: f for f in int8_rec["files"]}
    assert by_fn["qwen3vl_4b_int8_convrot.safetensors"]["installed"] is True
    assert by_fn["qwen_image_vae.safetensors"]["installed"] is True
    assert by_fn["krea2_turbo_int8_convrot.safetensors"]["installed"] is False


def _valid_safetensors_bytes() -> bytes:
    hdr = json.dumps({"__metadata__": {"format": "pt"}}).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr


def test_inspect_repo_files_marks_installed_weights():
    tree = [
        {"type": "file", "path": "split_files/loras/h3_style.safetensors", "size": 10, "lfs": {"size": 2 * 1024 ** 3, "oid": "ab"}},
        {"type": "file", "path": "split_files/loras/new_style.safetensors", "size": 10},
        {"type": "file", "path": "README.md", "size": 10},
        {"type": "directory", "path": "split_files"},
    ]

    class _Resp:
        status = 200

        async def json(self):
            return tree

        def raise_for_status(self):
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class _Sess:
        def get(self, *a, **kw):
            return _Resp()

    disc = {"loras": ["sub/h3_style (1).safetensors"]}
    out = asyncio.run(inspect_repo_files("owner/repo", discovered=disc, session=_Sess()))
    by_name = {f["filename"]: f for f in out["files"]}
    assert set(by_name) == {"h3_style.safetensors", "new_style.safetensors"}
    assert by_name["h3_style.safetensors"]["installed"] is True  # browser " (1)" duplicate still matches
    assert by_name["new_style.safetensors"]["installed"] is False
    assert by_name["h3_style.safetensors"]["subdir"] == "loras"


def test_download_manager_part_verification_and_autobind(tmp_path):
    from aiohttp import web

    store_dir = tmp_path / "models"
    state_dir = tmp_path / "state"
    (store_dir / "loras").mkdir(parents=True, exist_ok=True)

    cfg = PipelineConfig(
        state_dir=str(state_dir),
        model_stores=ModelStoreConfig(comfy_model_dirs=[str(store_dir)], llm_model_dirs=[]),
    )
    cfg.discovered_models = {"all_unets": [], "text_encoders": [], "vaes": [], "loras": [], "krea2_edit_loras": {}}
    stacks = load_stacks(cfg, cfg.discovered_models)

    reload_calls = []

    class FakeComfy:
        async def is_reachable(self):
            return True

        async def reload_model_paths(self, yaml_path):
            reload_calls.append(str(yaml_path))
            return {"ok": True}

    class FakePipeline:
        def __init__(self):
            self.config = cfg
            self.stacks = stacks
            self.comfy = FakeComfy()

        def refresh_models(self):
            from pipeline.config import discover_local_models
            self.config.discovered_models = discover_local_models(model_stores=self.config.model_stores)
            return self.config.discovered_models

        def sync_extra_model_paths(self):
            return state_dir / "extra_model_paths.yaml"

        def get_stacks_with_readiness(self):
            return self.stacks

    good_bytes = _valid_safetensors_bytes()
    good_sha = hashlib.sha256(good_bytes).hexdigest()
    bad_bytes = b"\x10\x00\x00\x00\x00\x00\x00\x00NOT_JSON_HEADER"

    async def _run():
        app = web.Application()
        app.router.add_get("/good.safetensors", lambda _req: web.Response(body=good_bytes))
        app.router.add_get("/bad.safetensors", lambda _req: web.Response(body=bad_bytes))
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        events = []

        async def broadcast(ev):
            events.append(ev)

        pipe = FakePipeline()
        dm = DownloadManager(pipeline=pipe, state_dir=state_dir, broadcast=broadcast)
        try:
            # 1. Valid download commits atomically, hot-reloads ComfyUI, and auto-binds stack
            j1 = await dm.enqueue(
                repo_id="conradlocke/krea2-identity-edit",
                repo_path="krea2_identity_edit_v2.safetensors",
                subdir="loras",
                filename="krea2_identity_edit_v2.safetensors",
                url=f"http://127.0.0.1:{port}/good.safetensors",
                expected_sha256=good_sha,
                expected_size=len(good_bytes),
                bind_stack_id="krea2_turbo_studio",
                bind_slot="edit_loras.identity_v2",
            )
            await dm._tasks[j1["id"]]
            assert dm.get_job(j1["id"])["status"] == "done"
            assert (store_dir / "loras" / "krea2_identity_edit_v2.safetensors").is_file()
            assert not (store_dir / "loras" / "krea2_identity_edit_v2.safetensors.part").exists()
            assert len(reload_calls) == 1
            k2 = next(s for s in pipe.stacks if s["id"] == "krea2_turbo_studio")
            assert k2["components"]["edit_loras"]["identity_v2"] == "krea2_identity_edit_v2.safetensors"

            # 2. SHA-256 mismatch rejects commit and leaves final path absent
            j2 = await dm.enqueue(
                repo_id="conradlocke/krea2-identity-edit",
                repo_path="bad.safetensors",
                subdir="loras",
                filename="bad.safetensors",
                url=f"http://127.0.0.1:{port}/good.safetensors",
                expected_sha256="0" * 64,
                expected_size=len(good_bytes),
            )
            await dm._tasks[j2["id"]]
            assert dm.get_job(j2["id"])["status"] == "error"
            assert not (store_dir / "loras" / "bad.safetensors").exists()
        finally:
            await dm.close()
            await runner.cleanup()

    asyncio.run(_run())



def test_server_stacks_hf_token_and_krea2_endpoints(tmp_path):
    import re
    from unittest.mock import AsyncMock
    from aiohttp.test_utils import TestClient, TestServer
    from PIL import Image

    from pipeline.loader import load_pipeline
    from server.app import STREAM_TOKEN_HEADER, create_app
    from server.store import StudioStore
    from server.vault import MemoryKeyring, VaultManager

    async def _run():
        store_dir = tmp_path / "models"
        (store_dir / "diffusion_models").mkdir(parents=True, exist_ok=True)
        (store_dir / "text_encoders").mkdir(parents=True, exist_ok=True)
        (store_dir / "vae").mkdir(parents=True, exist_ok=True)
        (store_dir / "loras").mkdir(parents=True, exist_ok=True)
        hdr = _valid_safetensors_bytes()
        (store_dir / "diffusion_models" / "krea2_turbo_int8_convrot.safetensors").write_bytes(hdr)
        (store_dir / "text_encoders" / "qwen3vl_4b_int8_convrot.safetensors").write_bytes(hdr)
        (store_dir / "vae" / "qwen_image_vae.safetensors").write_bytes(hdr)

        cfg_file = tmp_path / "config.json"
        cfg_file.write_text(json.dumps({
            "state_dir": str(tmp_path / "state"),
            "model_stores": {"comfy_model_dirs": [str(store_dir)], "llm_model_dirs": []},
        }), encoding="utf-8")

        pipe = load_pipeline(cfg_file)
        pipe.comfy.start_ws_listener = AsyncMock()
        pipe.comfy.probe_capabilities = AsyncMock(return_value={"reachable": False, "nodes": {}, "ws_connected": False})
        pipe.comfy.get_queue = AsyncMock(return_value={"queue_running": [], "queue_pending": []})

        vault = VaultManager(tmp_path / "state" / "vault.json", keyring=MemoryKeyring())
        st = StudioStore(tmp_path / "state" / "studio.db", vault=vault)
        app = create_app(pipeline=pipe, store=st)

        async with TestClient(TestServer(app)) as client:
            idx = await client.get("/")
            html = await idx.text()
            tok = re.search(r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"', html).group(1)
            hdrs = {STREAM_TOKEN_HEADER: tok}

            # Stacks & schema
            r_stacks = await client.get("/api/stacks", headers=hdrs)
            assert r_stacks.status == 200
            d_stacks = await r_stacks.json()
            assert any(s["id"] == "krea2_turbo_studio" for s in d_stacks["stacks"])

            r_schema = await client.get("/api/stacks/krea2_turbo_studio/schema", headers=hdrs)
            assert r_schema.status == 200
            d_schema = await r_schema.json()
            assert d_schema["schema"]["cfg_locked"] == 1.0

            # HF recipes & Vault HF_TOKEN
            r_rec = await client.get("/api/hf/recipes", headers=hdrs)
            assert r_rec.status == 200
            rec_list = (await r_rec.json())["recipes"]
            assert any(r["id"] == "krea2_edit_loras" for r in rec_list)
            assert any(r["id"] == "krea2_turbo_nvfp4" for r in rec_list)
            h3_rec = next(r for r in rec_list if r["id"] == "minimax_h3_core")
            assert h3_rec["repo"] == "Comfy-Org/MiniMax-H3"
            assert any("w6a8" in f["filename"] for f in h3_rec["files"])
            for r in rec_list:
                if r.get("repo") == "Comfy-Org/Krea-2":
                    assert all(not str(f.get("repo_path", "")).startswith("split_files/") for f in r.get("files", []))

            r_tok = await client.post("/api/hf/token", json={"token": "hf_test_1234567890"}, headers=hdrs)
            assert r_tok.status == 200
            assert (await r_tok.json())["hf_token"]["configured"] is True

            # Bootstrap exposes paths & open-path validates allowlist
            r_boot = await client.get("/api/bootstrap", headers=hdrs)
            assert r_boot.status == 200
            d_boot = await r_boot.json()
            assert "output_dir" in (d_boot.get("paths") or {})
            assert "config_dir" in (d_boot.get("paths") or {})

            r_open_bad = await client.post("/api/system/open-path", json={"target": "../../etc"}, headers=hdrs)
            assert r_open_bad.status == 400

            # Custom theme persistence via /api/settings
            r_ct = await client.post(
                "/api/settings",
                json={
                    "ui": {
                        "theme": "custom",
                        "custom_theme": {"scheme": "light", "bg": "#fafafa", "accent": "#ff5500", "radius": 6, "border_w": 2, "font": "mono", "blur": False},
                    }
                },
                headers=hdrs,
            )
            assert r_ct.status == 200
            d_ct = await r_ct.json()
            assert d_ct["config"]["ui"]["theme"] == "custom"
            assert d_ct["config"]["ui"]["custom_theme"]["accent"] == "#ff5500"

            # Image workflow preview (T2I)
            r_prev = await client.post(
                "/api/workflow/preview",
                json={"modality": "image", "mode": "KREA2_T2I", "prompt": "Editorial studio portrait"},
                headers=hdrs,
            )
            assert r_prev.status == 200
            d_prev = await r_prev.json()
            assert d_prev["meta"]["cfg"] == 1.0
            assert d_prev["meta"]["mode"] == "KREA2_T2I"

            # Image generate with missing Edit LoRA returns 409 missing_edit_lora without creating orphaned messages
            img_path = tmp_path / "ref.png"
            Image.new("RGB", (64, 64), (120, 80, 40)).save(img_path)
            att = st.save_attachment({
                "filename": "ref.png", "kind": "image", "mime": "image/png", "path": str(img_path),
            })
            r_gen = await client.post(
                "/api/generate",
                json={
                    "modality": "image",
                    "mode": "KREA2_EDIT",
                    "prompt": "Make her wear a blue blazer",
                    "attachment_ids": [att["id"]],
                },
                headers=hdrs,
            )
            assert r_gen.status == 409
            d_gen = await r_gen.json()
            assert d_gen["code"] == "missing_edit_lora"
            assert d_gen["missing_lora"]["preferred_rank"] == "full"
            convs = st.list_conversations()
            assert all(len(st.list_messages(c["id"])) == 0 for c in convs)

    asyncio.run(_run())


def test_system_reset_clears_history_and_settings_preserves_models(tmp_path):
    async def _run():
        import re
        from unittest.mock import AsyncMock
        from aiohttp.test_utils import TestClient, TestServer
        from PIL import Image
        from pipeline.loader import load_pipeline
        from server.app import STREAM_TOKEN_HEADER, create_app
        from server.store import StudioStore
        from server.vault import MemoryKeyring, VaultManager

        store_dir = tmp_path / "models"
        (store_dir / "diffusion_models").mkdir(parents=True)
        model_file = store_dir / "diffusion_models" / "krea2_turbo_int8_convrot.safetensors"
        hdr = b"\x08\x00\x00\x00\x00\x00\x00\x00" + b"{}"
        model_file.write_bytes(hdr)

        comfy_root = tmp_path / "comfy"
        out_dir = comfy_root / "output"
        out_dir.mkdir(parents=True)
        rendered_file = out_dir / "keep_output.png"
        Image.new("RGB", (32, 32), (10, 20, 30)).save(rendered_file)

        state_dir = tmp_path / "state"
        cfg_file = tmp_path / "config.json"
        cfg_file.write_text(json.dumps({
            "state_dir": str(state_dir),
            "comfy": {"comfy_root": str(comfy_root)},
            "model_stores": {"comfy_model_dirs": [str(store_dir)], "llm_model_dirs": []},
        }), encoding="utf-8")

        pipe = load_pipeline(cfg_file)
        pipe.comfy.start_ws_listener = AsyncMock()
        pipe.comfy.probe_capabilities = AsyncMock(return_value={"reachable": False, "nodes": {}, "ws_connected": False})
        pipe.comfy.get_queue = AsyncMock(return_value={"queue_running": [], "queue_pending": []})

        vault = VaultManager(state_dir / "vault.json", keyring=MemoryKeyring())
        st = StudioStore(state_dir / "studio.db", vault=vault)
        app = create_app(pipeline=pipe, store=st)

        # Populate settings, HF token, conversation/message/job, media cache, & download record
        conv = st.create_conversation(title="To be wiped")
        msg = st.add_message(conv["id"], "user", "hello")
        st.create_job(
            prompt_id="pid_wipe",
            conversation_id=conv["id"],
            message_id=msg["id"],
            aspect_ratio="16:9",
            duration=0.0,
            mode="KREA2_T2I",
            attention_preset="krea2_turbo_cfg1",
            cache_preset="off",
        )
        media_cache = state_dir / "media" / "cached_upload.png"
        media_cache.parent.mkdir(parents=True, exist_ok=True)
        media_cache.write_bytes(b"png")

        async with TestClient(TestServer(app)) as client:
            tok = re.search(
                r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"',
                await (await client.get("/")).text(),
            ).group(1)
            hdrs = {STREAM_TOKEN_HEADER: tok}

            await client.post("/api/hf/token", json={"token": "hf_reset_secret_123456"}, headers=hdrs)
            await client.post(
                "/api/settings",
                json={"ui": {"theme": "cyanotype"}, "krea2": {"steps": 12}},
                headers=hdrs,
            )

            # Unconfirmed reset is rejected (HTTP 400)
            r_bad = await client.post("/api/system/reset", json={"confirm": False}, headers=hdrs)
            assert r_bad.status == 400
            assert len(st.list_conversations()) == 1

            # Confirmed reset clears history & settings cleanly while preserving model + output files
            r_ok = await client.post("/api/system/reset", json={"confirm": True}, headers=hdrs)
            assert r_ok.status == 200
            d_ok = await r_ok.json()
            assert d_ok["ok"] is True
            assert d_ok["deleted"]["conversations"] == 1
            assert d_ok["deleted"]["messages"] == 1
            assert d_ok["deleted"]["jobs"] == 1
            assert d_ok["removed_media_files"] >= 1
            assert st.list_conversations() == []
            assert st.list_jobs() == []
            assert st.has_secret("hf_token")["configured"] is False
            assert not media_cache.exists()
            assert pipe.config.ui.theme == "keystone"
            assert pipe.config.krea2.steps == 8
            assert str(store_dir.resolve()) not in pipe.config.model_stores.comfy_model_dirs

            # Model weights & rendered outputs MUST still exist intact
            assert model_file.is_file()
            assert rendered_file.is_file()

    asyncio.run(_run())


def test_h3_image_recipe_accepts_self_downloaded_h3_video_local_bindings(tmp_path):
    async def _run():
        import re
        from unittest.mock import AsyncMock
        from aiohttp.test_utils import TestClient, TestServer
        from pipeline.loader import load_pipeline
        from server.app import STREAM_TOKEN_HEADER, create_app
        from server.store import StudioStore
        from server.vault import MemoryKeyring, VaultManager

        store_dir = tmp_path / "models"
        (store_dir / "diffusion_models").mkdir(parents=True)
        (store_dir / "text_encoders").mkdir(parents=True)
        (store_dir / "vae").mkdir(parents=True)
        hdr = _valid_safetensors_bytes()
        (store_dir / "diffusion_models" / "minimax_h3_ref2va_pruned_w6a8.safetensors").write_bytes(hdr)
        (store_dir / "text_encoders" / "qwen3vl_32b_minimax_h3_nvfp4_awq (1).safetensors").write_bytes(hdr)
        (store_dir / "vae" / "minimax_h3_sol_vae_int8_convrot.safetensors").write_bytes(hdr)

        cfg_file = tmp_path / "config.json"
        cfg_file.write_text(json.dumps({
            "state_dir": str(tmp_path / "state"),
            "comfy": {"comfy_root": str(tmp_path / "no_comfy")},
            "model_stores": {"comfy_model_dirs": [str(store_dir)], "llm_model_dirs": []},
        }), encoding="utf-8")

        pipe = load_pipeline(cfg_file)
        pipe.comfy.start_ws_listener = AsyncMock()
        pipe.comfy.probe_capabilities = AsyncMock(return_value={"reachable": False, "nodes": {}, "ws_connected": False})
        pipe.comfy.get_queue = AsyncMock(return_value={"queue_running": [], "queue_pending": []})

        vault = VaultManager(tmp_path / "state" / "vault.json", keyring=MemoryKeyring())
        st = StudioStore(tmp_path / "state" / "studio.db", vault=vault)
        app = create_app(pipeline=pipe, store=st)

        try:
            async with TestClient(TestServer(app)) as client:
                tok = re.search(
                    r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"',
                    await (await client.get("/")).text(),
                ).group(1)
                hdrs = {STREAM_TOKEN_HEADER: tok}

                # Reject nonexistent local_bindings filename
                r_bad = await client.post(
                    "/api/downloads/recipe",
                    json={
                        "recipe_id": "minimax_h3_image_w4a8",
                        "local_bindings": {"unet": "does_not_exist.safetensors"},
                    },
                    headers=hdrs,
                )
                assert r_bad.status == 400

                # Bind self-downloaded H3 Video weights onto MiniMax H3 Image stack without HF downloads
                r_ok = await client.post(
                    "/api/downloads/recipe",
                    json={
                        "recipe_id": "minimax_h3_image_w4a8",
                        "register_stack": True,
                        "local_bindings": {
                            "unet": "minimax_h3_ref2va_pruned_w6a8.safetensors",
                            "vae": "minimax_h3_sol_vae_int8_convrot.safetensors",
                        },
                    },
                    headers=hdrs,
                )
                assert r_ok.status == 200
                data = await r_ok.json()
                assert data["downloads"] == []
                assert data["bound_local"]["unet"] == "minimax_h3_ref2va_pruned_w6a8.safetensors"
                h3_img_st = next(s for s in data["stacks"] if s["id"] == "minimax_h3_image_studio")
                assert h3_img_st["components"]["unet"] == "minimax_h3_ref2va_pruned_w6a8.safetensors"
                assert h3_img_st["components"]["clip"] == "qwen3vl_32b_minimax_h3_nvfp4_awq (1).safetensors"
                assert h3_img_st["components"]["vae"] == "minimax_h3_sol_vae_int8_convrot.safetensors"
                assert h3_img_st["readiness"]["ready"] is True
        finally:
            st.close()

    asyncio.run(_run())
