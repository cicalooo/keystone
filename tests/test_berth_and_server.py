"""Tests for SQLite persistence, Berth arbitration, aiohttp REST/WS routes, and zero-CivitAI policy."""
from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import pipeline.h3_workflow as _h3wf
from pipeline.config import load_pipeline_config

_h3wf._sol_sparse_available = lambda: True  # graph shape must not depend on the host torch build
from pipeline.loader import load_pipeline
from server.app import STREAM_TOKEN_HEADER, create_app
from server.store import StudioStore
from server.vault import MemoryKeyring, VaultManager


def _make_test_store(tmp_path: Path, name: str = "studio.db") -> StudioStore:
    vault = VaultManager(tmp_path / f"{name}.vault.json", keyring=MemoryKeyring())
    return StudioStore(tmp_path / name, vault=vault)


def _extract_stream_token(html: str) -> str:
    m = re.search(r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"', html)
    assert m, "keystone-stream-token meta tag not found in index.html"
    return m.group(1)


def test_store_conversations_branching_and_jobs(tmp_path):
    st = _make_test_store(tmp_path, "test.db")
    try:
        conv = st.create_conversation(title="Neon scene", h3_mode="REF2VA")
        m1 = st.add_message(conv["id"], "user", "Make a rain shot")
        m2 = st.add_message(
            conv["id"],
            "assistant",
            "Mode: I2VA\nDuration: 8 seconds | Aspect ratio: 9:16",
            reasoning="Analyze lighting...",
            h3_meta={"mode": "I2VA", "duration": 8, "aspect_ratio": "9:16", "enhanced_prompt": "Rain shot"},
            metrics={"total_tokens": 500, "elapsed_s": 5.0, "tok_per_s": 100.0},
            parent_id=m1["id"],
        )
        branch = st.branch_from_message(m2["id"])
        assert branch is not None
        assert "(branch)" in branch["title"]
        assert len(st.list_messages(branch["id"])) == 2

        job = st.create_job(
            prompt_id="pid_123",
            conversation_id=conv["id"],
            message_id=m2["id"],
            aspect_ratio="9:16",
            duration=8,
            mode="I2VA",
            attention_preset="curveattn_vsa_chunked",
            cache_preset="turbo_safe",
        )
        assert job["status"] == "queued"
        updated = st.update_job_by_prompt_id("pid_123", status="done", step=8, outputs=[{"filename": "out.mp4"}])
        assert updated["status"] == "done"
        assert updated["outputs"][0]["filename"] == "out.mp4"
    finally:
        st.close()


def test_no_civitai_anywhere_in_studio_code():
    for folder in ("web", "server", "pipeline"):
        for p in (STUDIO_ROOT / folder).rglob("*"):
            if p.is_file() and p.suffix in (".py", ".js", ".html", ".css"):
                text = p.read_text(encoding="utf-8", errors="ignore").lower()
                assert "civitai" not in text, f"Forbidden CivitAI reference found in {p}"
                if folder == "web":
                    assert "\uff0b" not in text, f"Missing-glyph U+FF0B found in {p}"


def test_server_endpoints_and_path_traversal_blocked(tmp_path):
    async def _run():
        cfg_file = tmp_path / "config.json"
        pipe = load_pipeline(cfg_file)
        pipe.config.state_dir = str(tmp_path)
        pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        pipe.config.berth.config_file = str(tmp_path / "berth.toml")
        # Avoid real ComfyUI WS connection during unit test
        pipe.comfy.start_ws_listener = AsyncMock()
        pipe.comfy.probe_capabilities = AsyncMock(return_value={"reachable": False, "nodes": {}, "ws_connected": False})
        pipe.comfy.get_queue = AsyncMock(return_value={"queue_running": [], "queue_pending": []})

        st = _make_test_store(tmp_path, "studio.db")
        app = create_app(pipeline=pipe, store=st)

        async with TestClient(TestServer(app)) as client:
            # External callers without chat stream session cookie + token are rejected (403)
            for ep in ("/api/conversations", "/api/bootstrap"):
                unauth = await client.get(ep)
                assert unauth.status == 403, f"Expected 403 for external GET {ep}, got {unauth.status}"
            unauth_wf = await client.post("/api/workflow/preview", json={"prompt": "x"})
            assert unauth_wf.status == 403

            # Loading GET / mints HttpOnly SameSite=Strict session cookie + ephemeral stream token
            r_idx = await client.get("/")
            assert r_idx.status == 200
            set_cookie = r_idx.headers.get("Set-Cookie", "")
            assert "keystone_chat_session=" in set_cookie
            assert "HttpOnly" in set_cookie
            assert "SameSite=Strict" in set_cookie
            assert "no-store" in (r_idx.headers.get("Cache-Control") or "")
            html_body = await r_idx.text()
            assert "__KEYSTONE_ASSET_V__" not in html_body
            assert "<script>" not in html_body
            assert "/static/theme_init.js?v=" in html_body
            assert "/static/styles.css?v=" in html_body
            assert "/static/app.js?v=" in html_body
            for asset in ("/static/theme_init.js", "/static/styles.css", "/static/app.js", "/static/pip_preview.js"):
                ra = await client.get(asset)
                assert ra.status == 200
                assert ra.headers.get("Cache-Control") == "no-cache"
            tok = _extract_stream_token(html_body)
            hdrs = {STREAM_TOKEN_HEADER: tok}

            # Cookie alone without X-Glimmer-Stream-Token header is rejected
            assert (await client.get("/api/conversations")).status == 403

            # Cross-origin caller even with cookie + token is rejected
            cross = await client.get(
                "/api/conversations",
                headers={**hdrs, "Origin": "http://evil.example"},
            )
            assert cross.status == 403

            # DNS rebinding: a rebound attacker domain is same-origin to itself, so it must be
            # stopped by Host before GET / can hand it a session token.
            rebound = {"Host": f"evil.example:{client.port}", "Origin": f"http://evil.example:{client.port}",
                       "Sec-Fetch-Site": "same-origin"}
            assert (await client.get("/", headers=rebound)).status == 421
            assert (await client.get("/api/conversations", headers={**hdrs, **rebound})).status == 421
            r_local = await client.get("/", headers={"Host": f"localhost:{client.port}"})
            assert r_local.status == 200
            hdrs = {STREAM_TOKEN_HEADER: _extract_stream_token(await r_local.text())}  # new session cookie

            # Launch-critical settings are never taken from a settings payload.
            pipe.config.llm.ninfer_serve_bin = "ninfer-serve"
            rp = await client.post("/api/settings", headers=hdrs, json={
                "llm": {"ninfer_serve_bin": "/bin/sh", "llama_server_bin": "/bin/sh",
                        "ninfer_model_path": "/tmp/x", "direct_url": "http://evil.example", "max_tokens": 4096},
                "comfy": {"comfy_root": "/tmp", "extra_model_paths_file": "/tmp/x.yaml"},
            })
            assert rp.status == 200
            assert pipe.config.llm.ninfer_serve_bin == "ninfer-serve"
            assert pipe.config.llm.llama_server_bin == "llama-server"
            assert pipe.config.llm.ninfer_model_path != "/tmp/x"
            assert pipe.config.llm.direct_url != "http://evil.example"
            assert pipe.config.comfy.comfy_root != "/tmp"
            assert pipe.config.llm.max_tokens == 4096

            r = await client.get("/api/bootstrap", headers=hdrs)
            assert r.status == 200
            boot = await r.json()
            assert "h3_auto" in boot["attention_presets"]
            assert "smallbig_turbo" not in boot["attention_presets"]
            assert boot["vault"]["unlocked"] is True

            # Live model rescan endpoint
            rm = await client.get("/api/models", headers=hdrs)
            assert rm.status == 200
            mdata = await rm.json()
            assert "video_vaes" in mdata["discovered_models"]
            assert "loras" in mdata["discovered_models"]

            # Auto-save settings endpoint writes to isolated tmp_path/config.json
            rs = await client.post(
                "/api/settings",
                headers=hdrs,
                json={
                    "comfy": {
                        "default_unet": "minimax_h3_turbo.safetensors",
                        "compute_dtype": "bf16",
                        "enable_fp16_accumulation": True,
                        "default_video_vae": "minimax_h3_sol_vae.safetensors",
                        "default_audio_vae": "minimax_h3_audio_vae.safetensors",
                    },
                    "attention": {"preset": "h3_sol_quality", "tau": 1.1, "cache_preset": "off"},
                    "generation": {
                        "steps": 12,
                        "duration": 6.5,
                        "h3_snap_mode": "nearest",
                        "lora_quantized_layers": "auto",
                        "loras": [{"on": True, "lora": "minimax_h3_character_v1.safetensors", "strength": 0.7}],
                    },
                },
            )
            assert rs.status == 200
            assert cfg_file.is_file()
            reloaded = load_pipeline_config(cfg_file)
            assert reloaded.comfy.compute_dtype == "bf16"
            assert reloaded.comfy.enable_fp16_accumulation is True
            assert reloaded.attention.preset == "h3_sol_quality"
            assert reloaded.attention.tau == 1.1
            assert reloaded.generation.steps == 12
            assert reloaded.generation.duration == 6.5
            assert reloaded.generation.loras[0]["lora"] == "minimax_h3_character_v1.safetensors"

            # Conversation pinned ref_attachments persistence + branch copy
            rc = await client.post("/api/conversations", headers=hdrs, json={"title": "Ref Session", "h3_mode": "REF2VA"})
            assert rc.status == 201
            conv = await rc.json()
            fake_ref = [{"id": "att_1", "kind": "image", "filename": "face.png", "path": str(tmp_path / "face.png")}]
            rp = await client.patch(f"/api/conversations/{conv['id']}", headers=hdrs, json={"ref_attachments": fake_ref})
            assert rp.status == 200
            patched = await rp.json()
            assert len(patched["ref_attachments"]) == 1
            assert patched["ref_attachments"][0]["id"] == "att_1"

            r2 = await client.post(
                "/api/workflow/preview",
                headers=hdrs,
                json={
                    "prompt": "Test neon street",
                    "mode": "T2VA",
                    "duration": 8,
                    "aspect_ratio": "9:16",
                    "attention_preset": "h3_auto",
                    "cache_preset": "turbo_safe",
                },
            )
            assert r2.status == 200
            wf = await r2.json()
            assert wf["meta"]["attention_preset"] == "h3_auto"
            assert any(n["class_type"] == "KeystoneCurveAttnSparse" for n in wf["workflow"].values())
            assert any(n["class_type"] == "KeystoneLoras" for n in wf["workflow"].values())

            # Path traversal must be rejected
            r3 = await client.get("/api/outputs/../../etc/passwd")
            assert r3.status == 404

            # Verify live_preview event relay through WS (authenticated by HttpOnly session cookie)
            ws = await client.ws_connect("/ws")
            first = await ws.receive_json()
            assert first["type"] == "telemetry"

            srv = app["studio_server"]
            await srv.on_comfy_event(
                {
                    "type": "keystone_live_preview",
                    "data": {
                        "prompt_id": "p_live",
                        "step": 2,
                        "total": 8,
                        "mime": "image/jpeg",
                        "image": "AAAA",
                        "source": "taehv",
                        "fps": 24,
                    },
                }
            )
            ev = await ws.receive_json()
            assert ev["type"] == "live_preview"
            assert ev["prompt_id"] == "p_live"
            assert ev["payload"]["step"] == 2
            await ws.close()

            # Vault lock -> 423 Locked -> Vault unlock -> 200 OK
            rlock = await client.post("/api/vault/lock", headers=hdrs)
            assert rlock.status == 200
            lock_data = await rlock.json()
            assert lock_data["vault"]["unlocked"] is False
            hdrs = {STREAM_TOKEN_HEADER: lock_data["stream_token"]}

            r_locked = await client.get("/api/conversations", headers=hdrs)
            assert r_locked.status == 423

            runlock = await client.post("/api/vault/unlock", headers=hdrs)
            assert runlock.status == 200
            unlock_data = await runlock.json()
            assert unlock_data["vault"]["unlocked"] is True
            hdrs = {STREAM_TOKEN_HEADER: unlock_data["stream_token"]}

            r_ok = await client.get("/api/conversations", headers=hdrs)
            assert r_ok.status == 200
            convs = (await r_ok.json())["conversations"]
            assert any(c["title"] == "Ref Session" for c in convs)

    asyncio.run(_run())


def test_multiturn_vision_history_retains_image_refs(tmp_path):
    from PIL import Image
    from pipeline.vision_llm import VisionLLMClient
    from pipeline.config import LLMConfig

    img1 = tmp_path / "ref1.png"
    img2 = tmp_path / "ref2.png"
    Image.new("RGB", (64, 64), (200, 50, 80)).save(img1)
    Image.new("RGB", (64, 64), (40, 120, 220)).save(img2)

    att1 = [{"id": "att_1", "kind": "image", "filename": "ref1.png", "path": str(img1)}]
    att12 = att1 + [{"id": "att_2", "kind": "image", "filename": "ref2.png", "path": str(img2)}]

    client = VisionLLMClient(config=LLMConfig(), berth=None)  # type: ignore[arg-type]

    # Turn 1: injects image_url part on current user turn
    msgs1, notes1 = client.build_messages_with_history("SYS", [], "Make her smile", att1)
    assert len(notes1) == 1
    assert isinstance(msgs1[-1]["content"], list)
    assert any(p.get("type") == "image_url" for p in msgs1[-1]["content"])

    # Turn 2 with same pinned ref: image stays in history turn 1 (KV cache hit!), turn 2 is plain text
    hist = [
        {"role": "user", "content": "Make her smile", "attachments": att1},
        {"role": "assistant", "content": "Mode: REF2VA\nDuration: 8 seconds | Aspect ratio: 9:16\n```prompt\n...\n```"},
    ]
    msgs2, notes2 = client.build_messages_with_history("SYS", hist, "Switch lighting to dusk", att1)
    assert notes2 == []
    assert isinstance(msgs2[1]["content"], list)
    assert any(p.get("type") == "image_url" for p in msgs2[1]["content"])
    assert msgs2[-1]["content"] == "Switch lighting to dusk"

    # Turn 3 with added ref2: re-injects updated multimodal parts on current turn
    msgs3, notes3 = client.build_messages_with_history("SYS", hist, "Use <Picture 2> background", att12)
    assert len(notes3) == 2
    assert isinstance(msgs3[-1]["content"], list)
    assert sum(1 for p in msgs3[-1]["content"] if p.get("type") == "image_url") == 2


def test_comfy_event_terminal_progress_logging(tmp_path):
    import logging

    class _ListHandler(logging.Handler):
        def __init__(self):
            super().__init__()
            self.records: list[str] = []

        def emit(self, record):
            self.records.append(self.format(record))

    async def _run():
        pipe = load_pipeline(tmp_path / "config.json")
        pipe.config.state_dir = str(tmp_path)
        pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        pipe.config.berth.config_file = str(tmp_path / "berth.toml")
        pipe.comfy.delete_history = AsyncMock(return_value=True)
        st = _make_test_store(tmp_path, "studio_log.db")
        app = create_app(pipeline=pipe, store=st)
        srv = app["studio_server"]
        st.create_job(
            prompt_id="pid_log_test_01",
            conversation_id="conv_x",
            message_id="msg_x",
            aspect_ratio="9:16",
            duration=8.0,
            mode="T2VA",
            attention_preset="curveattn_vsa_chunked",
            cache_preset="off",
            total_steps=8,
            workflow={"1": {"class_type": "KeystoneDiffusionModelLoader", "_meta": {"title": "Diffusion Model Loader KJ (H3)"}}},
        )

        logger = logging.getLogger("keystone.server")
        prev_level = logger.level
        logger.setLevel(logging.INFO)
        h = _ListHandler()
        logger.addHandler(h)
        try:
            await srv.on_comfy_event({"type": "execution_start", "data": {"prompt_id": "pid_log_test_01"}})
            await srv.on_comfy_event({"type": "executing", "data": {"prompt_id": "pid_log_test_01", "node": "1"}})
            await srv.on_comfy_event({"type": "progress", "data": {"prompt_id": "pid_log_test_01", "value": 1, "max": 8}})
            # Duplicate preview for step 1 must NOT double-log step 1
            await srv.on_comfy_event({"type": "keystone_live_preview", "data": {"prompt_id": "pid_log_test_01", "step": 1, "total": 8}})
            await srv.on_comfy_event({"type": "progress", "data": {"prompt_id": "pid_log_test_01", "value": 2, "max": 8}})
            await srv.on_comfy_event({
                "type": "executed",
                "data": {"prompt_id": "pid_log_test_01", "output": {"videos": [{"filename": "out.mp4", "subfolder": "video", "type": "output"}]}},
            })
            await srv.on_comfy_event({
                "type": "execution_success",
                "data": {"prompt_id": "pid_log_test_01"},
            })
        finally:
            logger.removeHandler(h)
            logger.setLevel(prev_level)
            st.close()

        joined = "\n".join(h.records)
        assert "Execution started" in joined
        assert "Node 1: Diffusion Model Loader KJ (H3)" in joined
        assert sum("Step 1/8" in r for r in h.records) == 1
        assert sum("Step 2/8" in r for r in h.records) == 1
        assert "Done in" in joined and "video/out.mp4" in joined
        pipe.comfy.delete_history.assert_awaited_once_with("pid_log_test_01")

    asyncio.run(_run())


def test_llm_switch_restarts_daemon_not_just_gateway(tmp_path):
    """Apply-and-switch must recycle the berth daemon: it caches engine definitions at
    boot, so a gateway-only restart leaves the old model wired up and the new one can
    never serve (chat spins until the engine timeout)."""
    import os
    import shutil
    import subprocess
    import time

    from pipeline.berth import BerthClient

    state = tmp_path / "state"
    (state / "pids").mkdir(parents=True)
    (state / "logs").mkdir(parents=True)

    fake = tmp_path / "fake-berth"
    fake.write_text('#!/bin/sh\nif [ "$1" = "status" ]; then echo "{}"; fi\nexit 0\n')
    fake.chmod(0o755)

    sleep_bin = shutil.which("sleep") or "/bin/sleep"
    sleeper_link = tmp_path / "berth-daemon-sleeper"
    os.symlink(sleep_bin, sleeper_link)
    old = subprocess.Popen([str(sleeper_link), "60"])
    try:
        (state / "pids" / "berth-daemon.pid").write_text(f"{old.pid}\n")

        cfg = load_pipeline_config(tmp_path / "nonexistent.json")
        cfg.state_dir = str(state)
        cfg.berth.berth_bin = str(fake)
        cfg.berth.config_file = str(tmp_path / "berth.toml")
        cfg.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        # A closed port: never reach (and send stop requests to) a live local Berth gateway.
        cfg.berth.gateway_url = "http://127.0.0.1:9"
        cfg.berth.comfyui_proxy_url = "http://127.0.0.1:9"
        client = BerthClient(cfg)

        for _ in range(25):
            if client._berth_proc_pid("berth-daemon") == old.pid:
                break
            time.sleep(0.01)
        assert client._berth_proc_pid("berth-daemon") == old.pid
        assert client._berth_proc_pid("berth-gateway") is None

        async def _run():
            try:
                return await client.reload_llm_engine()
            finally:
                await client.close()

        res = asyncio.run(_run())
        assert res["ok"] is True
        assert res["daemon_reloaded"] is True
        assert res["gateway_reloaded"] is False  # no gateway pidfile in this fixture
        assert old.poll() is not None, "stale daemon must be asked to exit"
        new_pid = int((state / "pids" / "berth-daemon.pid").read_text().strip())
        assert new_pid != old.pid
        assert (tmp_path / "berth.toml").is_file()
    finally:
        try:
            old.kill()
        except Exception:
            pass


def test_start_stack_watchdog_does_not_fire_while_parent_alive(tmp_path):
    """Watchdog in start_stack.sh must keep FD 0 attached to the exec 9> pipe, never
    to an inline heredoc (which would hit immediate EOF and kill berthd at t=0.8s)."""
    import subprocess
    import sys
    import time

    script_txt = (STUDIO_ROOT / "scripts" / "start_stack.sh").read_text(encoding="utf-8")
    assert 'exec 9> >("$VENV_PY" -u -c "$WD_PY_CODE"' in script_txt
    for line in script_txt.splitlines():
        if "exec 9>" in line:
            assert "<<'WD_PY'" not in line

    start_tok = 'WD_PY_CODE="$(cat <<\'WD_PY\'\n'
    end_tok = "\nWD_PY\n)\""
    i0 = script_txt.index(start_tok) + len(start_tok)
    i1 = script_txt.index(end_tok, i0)
    wd_py_code = script_txt[i0:i1]

    marker = tmp_path / "stopped.marker"
    early_marker = tmp_path / "early.marker"
    wd_pid_file = tmp_path / "watchdog.pid"
    wd_log = tmp_path / "watchdog.log"
    stop_script = tmp_path / "fake_stop.sh"
    stop_script.write_text(f"#!/usr/bin/env bash\ntouch {str(marker)!r}\n", encoding="utf-8")
    stop_script.chmod(0o755)

    bash_script = f"""set -euo pipefail
exec 9> >({sys.executable!r} -u -c "$WD_PY_CODE" {str(stop_script)!r} {str(wd_pid_file)!r} "$$" {str(wd_log)!r})
sleep 1.5
if [ -e {str(marker)!r} ]; then
  touch {str(early_marker)!r}
fi
exec 9>&-
"""
    import os
    env = dict(os.environ, WD_PY_CODE=wd_py_code)
    proc = subprocess.run(["bash", "-c", bash_script], env=env, capture_output=True, text=True, check=True)
    assert proc.returncode == 0
    assert not early_marker.exists(), "Watchdog fired spuriously while parent was still alive!"

    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline and not marker.exists():
        time.sleep(0.1)
    assert marker.is_file(), "Watchdog did not run stop_script after pipe close & parent exit"


def test_reload_llm_engine_revives_missing_daemon_when_gateway_managed(tmp_path):
    """When berth-gateway is managed/alive without a berth-daemon pidfile, reload_llm_engine
    must start berth-daemon alongside restarting the gateway so leases stay protected."""
    import os
    import shutil
    import subprocess
    import time

    from pipeline.berth import BerthClient

    state = tmp_path / "state"
    (state / "pids").mkdir(parents=True)
    (state / "logs").mkdir(parents=True)

    fake = tmp_path / "fake-berth"
    fake.write_text('#!/bin/sh\nif [ "$1" = "status" ]; then echo "{}"; fi\nexit 0\n')
    fake.chmod(0o755)

    sleep_bin = shutil.which("sleep") or "/bin/sleep"
    gw_sleeper = tmp_path / "berth-gateway-sleeper"
    os.symlink(sleep_bin, gw_sleeper)
    gw = subprocess.Popen([str(gw_sleeper), "60"])
    try:
        (state / "pids" / "berth-gateway.pid").write_text(f"{gw.pid}\n")
        assert not (state / "pids" / "berth-daemon.pid").exists()

        cfg = load_pipeline_config(tmp_path / "nonexistent.json")
        cfg.state_dir = str(state)
        cfg.berth.berth_bin = str(fake)
        cfg.berth.config_file = str(tmp_path / "berth.toml")
        cfg.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        # A closed port: never reach (and send stop requests to) a live local Berth gateway.
        cfg.berth.gateway_url = "http://127.0.0.1:9"
        cfg.berth.comfyui_proxy_url = "http://127.0.0.1:9"
        client = BerthClient(cfg)

        async def _run():
            try:
                return await client.reload_llm_engine()
            finally:
                await client.close()

        res = asyncio.run(_run())
        assert res["ok"] is True
        assert res["daemon_reloaded"] is True
        assert (state / "pids" / "berth-daemon.pid").is_file()
    finally:
        try:
            gw.kill()
        except Exception:
            pass


def test_query_berth_cli_status_resolves_bare_binary_on_path(tmp_path):
    """BerthClient.query_berth_cli_status() must resolve bare 'berth' via PATH
    instead of checking Path('berth').is_file() in CWD and falsely reporting unreachable."""
    import os
    from pipeline.berth import BerthClient

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    fake_berth = bin_dir / "berth"
    fake_berth.write_text('#!/bin/sh\necho \'{"leases":[{"engine":"keystone-comfyui","state":"active"}]}\'\n')
    fake_berth.chmod(0o755)

    old_path = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{bin_dir}:{old_path}"
    try:
        cfg = load_pipeline_config(tmp_path / "nonexistent.json")
        cfg.berth.berth_bin = "berth"
        client = BerthClient(cfg)

        async def _run():
            try:
                return await client.query_berth_cli_status()
            finally:
                await client.close()

        status = asyncio.run(_run())
        assert isinstance(status, dict)
        assert status["leases"][0]["engine"] == "keystone-comfyui"
    finally:
        os.environ["PATH"] = old_path


def test_midchat_modality_and_stack_switching_routes_cleanly(tmp_path):
    """Switching modality/stack mid-chat must route /api/workflow/preview and /api/generate
    to the requested modality & stack without letting stale modes or missing weights slip through."""
    import json
    import struct
    from pipeline.stacks import upsert_stack

    def _w(p: Path) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        hdr = json.dumps({"__metadata__": {"format": "pt"}}).encode("utf-8")
        p.write_bytes(struct.pack("<Q", len(hdr)) + hdr)

    store_dir = tmp_path / "models"
    _w(store_dir / "diffusion_models" / "minimax_h3_base.safetensors")
    _w(store_dir / "diffusion_models" / "minimax_h3_custom.safetensors")
    _w(store_dir / "diffusion_models" / "minimax_h3_image_pruned.safetensors")
    _w(store_dir / "diffusion_models" / "krea2_turbo_int8.safetensors")
    _w(store_dir / "text_encoders" / "minimax_h3_clip.safetensors")
    _w(store_dir / "text_encoders" / "qwen3vl_4b_krea2.safetensors")
    _w(store_dir / "vae" / "minimax_h3_sol_vae.safetensors")
    _w(store_dir / "vae" / "minimax_h3_audio_vae.safetensors")
    _w(store_dir / "vae" / "minimax_h3_image_vae.safetensors")
    _w(store_dir / "vae" / "qwen_image_vae.safetensors")

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({
        "state_dir": str(tmp_path / "state"),
        "model_stores": {"comfy_model_dirs": [str(store_dir)], "llm_model_dirs": []},
        "comfy": {"comfy_root": str(tmp_path / "no_comfy")},
    }), encoding="utf-8")

    async def _run():
        pipe = load_pipeline(cfg_path)
        pipe.comfy.start_ws_listener = AsyncMock()
        pipe.comfy.probe_capabilities = AsyncMock(return_value={"reachable": False, "nodes": {}, "ws_connected": False})
        pipe.comfy.get_queue = AsyncMock(return_value={"queue_running": [], "queue_pending": []})

        # Add a second custom H3 Video stack using minimax_h3_custom.safetensors
        pipe.stacks = upsert_stack(pipe.config, pipe.stacks, {
            "id": "custom_vid_stack",
            "name": "Custom H3 Video",
            "modality": "video",
            "adapter": "minimax_h3",
            "components": {
                "unet": "minimax_h3_custom.safetensors",
                "clip": "minimax_h3_clip.safetensors",
                "video_vae": "minimax_h3_sol_vae.safetensors",
                "audio_vae": "minimax_h3_audio_vae.safetensors",
            },
        })

        st = _make_test_store(tmp_path, "studio.db")
        app = create_app(pipeline=pipe, store=st)
        try:
            async with TestClient(TestServer(app)) as client:
                r_idx = await client.get("/")
                tok = _extract_stream_token(await r_idx.text())
                hdrs = {STREAM_TOKEN_HEADER: tok}

                # 1. Switched to Video mid-chat while a stale image mode H3_IMG_REF was carried over
                r1 = await client.post("/api/workflow/preview", headers=hdrs, json={
                    "modality": "video",
                    "stack_id": "custom_vid_stack",
                    "mode": "H3_IMG_REF",
                    "prompt": "camera pans across neon alley",
                })
                assert r1.status == 200
                d1 = await r1.json()
                assert d1["meta"]["unet"] == "minimax_h3_custom.safetensors"
                assert d1["workflow"][d1["meta"]["ref_gen_node_id"]]["_meta"]["title"] == "Keystone Reference Generation (T2VA)"
                assert d1["workflow"][d1["meta"]["save_node_id"]]["class_type"] == "KeystoneSaveVideo"

                # 2. Explicit Krea 2 stack_id must win over stale H3_IMG_REF mode
                r2 = await client.post("/api/workflow/preview", headers=hdrs, json={
                    "modality": "image",
                    "stack_id": "krea2_turbo_studio",
                    "mode": "H3_IMG_REF",
                    "prompt": "editorial portrait",
                })
                assert r2.status == 200
                d2 = await r2.json()
                assert d2["meta"]["unet"] == "krea2_turbo_int8.safetensors"
                assert d2["meta"]["mode"] == "KREA2_T2I"

                # 3. Video /api/generate pre-validates missing VAE weights with HTTP 400
                pipe.config.comfy.default_video_vae = ""
                pipe.stacks[0]["components"]["video_vae"] = ""
                r3 = await client.post("/api/generate", headers=hdrs, json={
                    "modality": "video",
                    "stack_id": "minimax_h3_default",
                    "prompt": "test missing vae",
                    "video_vae_name": "",
                })
                assert r3.status == 400
                d3 = await r3.json()
                assert "Video VAE" in d3["error"]
        finally:
            st.close()

    asyncio.run(_run())


def test_acquire_comfy_turn_waits_for_llm_release_and_active_comfy_lease(tmp_path):
    """Post-LLM acquire_comfy_turn must wait for LLM VRAM release and an active ComfyUI
    lease before returning, preventing instant 'VRAM grow failed' on ComfyUI."""
    import pipeline.berth as berth_mod
    from pipeline.berth import BerthClient

    cfg = load_pipeline_config(tmp_path / "nonexistent.json")
    cfg.berth.vram_wait_timeout_s = 5.0
    client = BerthClient(cfg)

    class _FakePostResp:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class _FakeSess:
        def __init__(self):
            self.posts = []

        def post(self, url, **kwargs):
            self.posts.append((url, kwargs.get("json")))
            return _FakePostResp()

    fake_sess = _FakeSess()
    statuses = [
        {"leases": [{"engine": "keystone-ninfer", "state": "active"}, {"engine": "keystone-comfyui", "state": "parked"}]},
        {"leases": [{"engine": "keystone-ninfer", "state": "draining"}, {"engine": "keystone-comfyui", "state": "waiting"}]},
        {"leases": [{"engine": "keystone-comfyui", "state": "active"}]},
    ]
    vram_seq = [
        (21000, ["ninfer-serve 21000 MiB"]),
        (19500, ["ninfer-serve 19500 MiB"]),
        (0, []),
    ]
    idx = {"s": 0, "v": 0}

    async def _cli_status(*, max_age_s=None):
        i = min(idx["s"], len(statuses) - 1)
        idx["s"] += 1
        return statuses[i]

    def _fake_llm_vram(device_index=0):
        i = min(idx["v"], len(vram_seq) - 1)
        idx["v"] += 1
        return vram_seq[i]

    orig_llm_vram = berth_mod.gpu_llm_vram_mib
    berth_mod.gpu_llm_vram_mib = _fake_llm_vram
    try:
        client.is_gateway_reachable = AsyncMock(return_value=True)
        client.query_berth_cli_status = _cli_status
        client._get_session = AsyncMock(return_value=fake_sess)
        client._is_comfy_direct_ready = AsyncMock(return_value=True)
        client.engine_lease_wait_reason = lambda eng, since: ""

        res = asyncio.run(client.acquire_comfy_turn())
        assert res["mode"] == "berth_gateway"
        assert res["berth_daemon_up"] is True
        assert idx["s"] >= 3
        assert idx["v"] >= 3
        assert any("/v1/berth/switch" in u for u, _ in fake_sess.posts)
    finally:
        berth_mod.gpu_llm_vram_mib = orig_llm_vram
        asyncio.run(client.close())


def test_acquire_comfy_turn_raises_clear_error_when_llm_fails_to_release(tmp_path):
    """If the LLM never releases VRAM before timeout, acquire_comfy_turn must fail
    clearly instead of submitting onto a full GPU."""
    import pipeline.berth as berth_mod
    from pipeline.berth import BerthClient

    cfg = load_pipeline_config(tmp_path / "nonexistent.json")
    client = BerthClient(cfg)

    orig_llm_vram = berth_mod.gpu_llm_vram_mib
    berth_mod.gpu_llm_vram_mib = lambda device_index=0: (20500, ["ninfer-serve 20500 MiB"])
    try:
        client.is_gateway_reachable = AsyncMock(return_value=False)
        client.suspend_managed_ninfer = AsyncMock(return_value=False)
        client.stop_managed_llm = AsyncMock()
        client.wait_llm_vram_released = AsyncMock(
            return_value={"ok": False, "llm_vram_mib": 20500, "llm_processes": ["ninfer-serve 20500 MiB"], "free_gb": 2.0, "used_gb": 22.0}
        )
        try:
            asyncio.run(client.acquire_comfy_turn())
            raise AssertionError("Expected RuntimeError when LLM holds VRAM")
        except RuntimeError as exc:
            assert "did not release VRAM" in str(exc)
            assert "20500" in str(exc)
    finally:
        berth_mod.gpu_llm_vram_mib = orig_llm_vram
        asyncio.run(client.close())


def test_berth_status_prefers_active_lease_over_parked_and_includes_desktop_apps(tmp_path):
    """get_status() must report the active engine as holder even when ComfyUI is parked
    first in leases, and generate_berth_toml() must allow desktop apps and size llama.cpp."""
    import pipeline.berth as berth_mod
    from pipeline.berth import BerthClient, generate_berth_toml, llamacpp_needs_mib

    gguf = tmp_path / "qwen35.gguf"
    gguf.write_bytes(b"\0" * 1024)
    cfg = load_pipeline_config(tmp_path / "nonexistent.json")
    cfg.llm.model_path = str(gguf)
    cfg.hardware.vram_gib = 24.0

    client = BerthClient(cfg)
    orig_other = berth_mod.gpu_other_apps_mib
    berth_mod.gpu_other_apps_mib = lambda device_index=0, gpu=None: (900, ["Discord 900 MiB"])
    try:
        client.is_gateway_reachable = AsyncMock(return_value=True)
        client.query_berth_cli_status = AsyncMock(
            return_value={
                "leases": [
                    {"engine": "keystone-comfyui", "state": "parked"},
                    {"engine": "keystone-ninfer", "state": "active"},
                ],
                "waiters": [],
                "squatters": [],
            }
        )
        st = asyncio.run(client.get_status())
        assert st["holder"] == "keystone-ninfer"
        assert st["other_apps_mib"] == 900
        assert st["usable_lease_mib"] == 24 * 1024 - 900 - berth_mod.NINFER_FIT_MARGIN_MIB

        toml = generate_berth_toml(cfg)
        assert '"Discord"' in toml
        assert llamacpp_needs_mib(cfg.llm, 24.0) >= 2048
    finally:
        berth_mod.gpu_other_apps_mib = orig_other
        asyncio.run(client.close())
