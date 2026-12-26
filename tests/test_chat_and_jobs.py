"""Tests for REF2VA output node filtering, mid-generation cancel, and LLM cancellation."""
from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from pipeline.berth import BerthClient
from pipeline.config import PipelineConfig
from pipeline.loader import load_pipeline
from pipeline.vision_llm import VisionLLMClient
from server.app import StudioServer, create_app
from server.store import StudioStore
from server.vault import MemoryKeyring, VaultManager


def _make_store(tmp_path: Path, name: str = "studio.db") -> StudioStore:
    vault = VaultManager(tmp_path / f"{name}.vault.json", keyring=MemoryKeyring())
    return StudioStore(tmp_path / name, vault=vault)


def test_extract_output_files_ignores_input_and_temp_previews():
    out = {
        "images": [
            {"filename": "ref_video.mp4", "subfolder": "", "type": "input"},
            {"filename": "preview_tmp.mp4", "subfolder": "", "type": "temp"},
            {"filename": "keystone_00002_.mp4", "subfolder": "video", "type": "output"},
        ]
    }
    files = StudioServer._extract_output_files(out)
    assert len(files) == 1
    assert files[0]["filename"] == "keystone_00002_.mp4"
    assert files[0]["rel_path"] == "video/keystone_00002_.mp4"
    assert files[0]["url"] == "/api/outputs/video/keystone_00002_.mp4"
    assert files[0]["kind"] == "video"


def test_ref2va_load_video_executed_does_not_complete_job_early(tmp_path):
    async def _run():
        pipe = load_pipeline(tmp_path / "config.json")
        pipe.config.state_dir = str(tmp_path)
        pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        pipe.config.berth.config_file = str(tmp_path / "berth.toml")
        pipe.comfy.delete_history = AsyncMock(return_value=True)
        pipe.comfy.get_history = AsyncMock(return_value={})
        st = _make_store(tmp_path)
        srv = StudioServer(pipe, st)
        broadcasts: list[dict] = []

        async def _capture(payload: dict):
            broadcasts.append(payload)

        srv.broadcast = _capture  # type: ignore[method-assign]

        try:
            conv = st.create_conversation(title="Multi-gen REF2VA", h3_mode="REF2VA")
            msg = st.add_message(conv["id"], "assistant", "Turn 2 prompt")
            job = st.create_job(
                prompt_id="pid_ref2va_1",
                conversation_id=conv["id"],
                message_id=msg["id"],
                aspect_ratio="9:16",
                duration=8.0,
                mode="REF2VA",
                attention_preset="curveattn_vsa_chunked",
                cache_preset="off",
                total_steps=6,
                meta={"save_node_id": "22"},
            )
            assert job["total_steps"] == 6

            # 1. KeystoneLoadVideo executes early with type="input" on node 8
            await srv.on_comfy_event(
                {
                    "type": "executed",
                    "prompt_id": "pid_ref2va_1",
                    "data": {
                        "prompt_id": "pid_ref2va_1",
                        "node": "8",
                        "output": {
                            "images": [{"filename": "t2va_prev.mp4", "subfolder": "", "type": "input"}]
                        },
                    },
                }
            )
            after_load = st.get_job_by_prompt_id("pid_ref2va_1")
            assert after_load is not None
            assert after_load["status"] == "queued"
            assert after_load["outputs"] == []
            assert pipe.comfy.delete_history.call_count == 0
            assert not any(b.get("type") == "job_done" for b in broadcasts)

            # 2. Progress updates run cleanly
            await srv.on_comfy_event(
                {
                    "type": "progress",
                    "prompt_id": "pid_ref2va_1",
                    "data": {"prompt_id": "pid_ref2va_1", "value": 3, "max": 6},
                }
            )
            running_job = st.get_job_by_prompt_id("pid_ref2va_1")
            assert running_job is not None
            assert running_job["status"] == "running"
            assert running_job["step"] == 3

            # 3. KeystoneSaveVideo executes on save_node_id="22" with type="output"
            await srv.on_comfy_event(
                {
                    "type": "executed",
                    "prompt_id": "pid_ref2va_1",
                    "data": {
                        "prompt_id": "pid_ref2va_1",
                        "node": "22",
                        "output": {
                            "images": [
                                {"filename": "keystone_00002_.mp4", "subfolder": "video", "type": "output"}
                            ]
                        },
                    },
                }
            )
            done_job = st.get_job_by_prompt_id("pid_ref2va_1")
            assert done_job is not None
            assert done_job["status"] == "done"
            assert len(done_job["outputs"]) == 1
            assert done_job["outputs"][0]["url"] == "/api/outputs/video/keystone_00002_.mp4"
            assert pipe.comfy.delete_history.call_count == 0
            assert any(b.get("type") == "job_done" for b in broadcasts)

            # 4. execution_success cleans up /history and keeps outputs intact
            await srv.on_comfy_event(
                {
                    "type": "execution_success",
                    "prompt_id": "pid_ref2va_1",
                    "data": {"prompt_id": "pid_ref2va_1"},
                }
            )
            assert pipe.comfy.delete_history.call_count == 1
            final_job = st.get_job_by_prompt_id("pid_ref2va_1")
            assert final_job is not None
            assert final_job["status"] == "done"
            assert final_job["outputs"][0]["filename"] == "keystone_00002_.mp4"
        finally:
            st.close()

    asyncio.run(_run())


def test_cancel_marks_queued_jobs_cancelled_and_blocks_late_progress(tmp_path):
    async def _run():
        pipe = load_pipeline(tmp_path / "config.json")
        pipe.config.state_dir = str(tmp_path)
        pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        pipe.config.berth.config_file = str(tmp_path / "berth.toml")
        pipe.comfy.start_ws_listener = AsyncMock()
        pipe.comfy.probe_capabilities = AsyncMock(return_value={"reachable": False, "nodes": {}, "ws_connected": False})
        pipe.comfy.get_queue = AsyncMock(return_value={"queue_running": [], "queue_pending": []})
        pipe.comfy.clear_queue = AsyncMock(return_value=True)
        pipe.comfy.interrupt = AsyncMock(return_value=True)
        pipe.comfy.delete_history = AsyncMock(return_value=True)

        st = _make_store(tmp_path)
        app = create_app(pipeline=pipe, store=st)
        srv: StudioServer = app["studio_server"]

        conv = st.create_conversation(title="Cancel test", h3_mode="T2VA")
        msg = st.add_message(conv["id"], "assistant", "Prompt")
        q_job = st.create_job(
            prompt_id="pid_queued_1",
            conversation_id=conv["id"],
            message_id=msg["id"],
            aspect_ratio="9:16",
            duration=6.0,
            mode="T2VA",
            attention_preset="curveattn_vsa_chunked",
            cache_preset="off",
            total_steps=6,
        )
        r_job = st.create_job(
            prompt_id="pid_running_1",
            conversation_id=conv["id"],
            message_id=msg["id"],
            aspect_ratio="9:16",
            duration=6.0,
            mode="T2VA",
            attention_preset="curveattn_vsa_chunked",
            cache_preset="off",
            total_steps=6,
        )
        st.update_job_by_prompt_id("pid_running_1", status="running", step=2, total_steps=6)

        async with TestClient(TestServer(app)) as client:
            import re
            from server.app import STREAM_TOKEN_HEADER

            html = await (await client.get("/")).text()
            tok = re.search(r'name="keystone-stream-token" content="([^"]+)"', html).group(1)
            hdrs = {STREAM_TOKEN_HEADER: tok}
            resp = await client.post("/api/cancel", headers=hdrs)
            assert resp.status == 200
            data = await resp.json()
            assert data["comfy_interrupted"] is True
            assert q_job["id"] in data["cancelled_jobs"]
            assert pipe.comfy.clear_queue.call_count == 1
            assert pipe.comfy.interrupt.call_count == 1

            # Queued job immediately cancelled
            q_after = st.get_job(q_job["id"])
            assert q_after is not None
            assert q_after["status"] == "cancelled"

            # Late progress event must NOT flip a cancelled job back to running
            await srv.on_comfy_event(
                {
                    "type": "progress",
                    "prompt_id": "pid_queued_1",
                    "data": {"prompt_id": "pid_queued_1", "value": 1, "max": 6},
                }
            )
            q_still = st.get_job(q_job["id"])
            assert q_still is not None
            assert q_still["status"] == "cancelled"

            # Interrupt event marks running job cancelled cleanly
            await srv.on_comfy_event(
                {
                    "type": "execution_interrupted",
                    "prompt_id": "pid_running_1",
                    "data": {"prompt_id": "pid_running_1"},
                }
            )
            r_after = st.get_job(r_job["id"])
            assert r_after is not None
            assert r_after["status"] == "cancelled"

    asyncio.run(_run())


def test_vision_llm_stream_chat_respects_cancel_event():
    async def _run():
        cfg = PipelineConfig()
        berth = BerthClient(cfg)
        berth.acquire_llm_turn = AsyncMock(side_effect=AssertionError("Should not acquire turn when already cancelled"))
        client = VisionLLMClient(cfg.llm, berth)
        cancel_ev = asyncio.Event()
        cancel_ev.set()
        events = []
        async for ev in client.stream_chat(history=[], user_text="test", cancel_event=cancel_ev):
            events.append(ev)
        assert events == [{"type": "cancelled"}]

    asyncio.run(_run())


def test_last_frame_extractor_and_hardware_settings(tmp_path):
    import re
    import av
    import numpy as np
    from server.app import STREAM_TOKEN_HEADER

    def _write_test_mp4(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(path), mode="w") as container:
            stream = container.add_stream("mpeg4", rate=24)
            stream.width = 64
            stream.height = 64
            stream.pix_fmt = "yuv420p"
            colors = ((255, 0, 0), (0, 255, 0), (0, 0, 255))
            for rgb in colors:
                arr = np.zeros((64, 64, 3), dtype=np.uint8)
                arr[:, :] = rgb
                frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
                for pkt in stream.encode(frame):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)

    async def _run():
        pipe = load_pipeline(tmp_path / "config.json")
        pipe.config.state_dir = str(tmp_path)
        pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        pipe.config.berth.config_file = str(tmp_path / "berth.toml")
        pipe.comfy.start_ws_listener = AsyncMock()
        pipe.comfy.probe_capabilities = AsyncMock(return_value={"reachable": False, "nodes": {}, "ws_connected": False})
        pipe.comfy.get_queue = AsyncMock(return_value={"queue_running": [], "queue_pending": []})

        st = _make_store(tmp_path)
        app = create_app(pipeline=pipe, store=st)
        srv: StudioServer = app["studio_server"]
        srv.output_root = (tmp_path / "outputs").resolve()
        srv.output_root.mkdir(parents=True, exist_ok=True)
        sample_mp4 = srv.output_root / "video" / "sample_chain.mp4"
        _write_test_mp4(sample_mp4)

        async with TestClient(TestServer(app)) as client:
            idx = await client.get("/")
            html = await idx.text()
            m = re.search(r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"', html)
            assert m
            headers = {STREAM_TOKEN_HEADER: m.group(1)}

            # Path traversal rejected
            bad = await client.post("/api/media/last-frame", json={"rel_path": "../secret.mp4"}, headers=headers)
            assert bad.status == 404

            # Extract final frame -> PNG image attachment saved on disk + DB
            ok = await client.post("/api/media/last-frame", json={"rel_path": "video/sample_chain.mp4"}, headers=headers)
            assert ok.status == 200
            payload = await ok.json()
            att = payload["attachment"]
            assert att["kind"] == "image"
            assert att["mime"] == "image/png"
            assert att["filename"] == "sample_chain_lastframe.png"
            assert att["width"] == 64 and att["height"] == 64
            assert Path(att["path"]).is_file()
            assert Path(att["thumb_path"]).is_file()

            # Hardware profile + seed settings persist cleanly
            upd = await client.post(
                "/api/settings",
                json={
                    "hardware": {
                        "profile": "gpu_48gb",
                        "gpu_name": "48 GiB GPU",
                        "vram_gib": 48,
                        "vram_guard_max_mp": 1.5,
                        "vram_guard_max_duration": 20,
                        "allow_vae_preview": True,
                    },
                    "generation": {"seed": 987654, "steps": 6},
                },
                headers=headers,
            )
            assert upd.status == 200
            upd_data = await upd.json()
            assert upd_data["config"]["hardware"]["profile"] == "gpu_48gb"
            assert upd_data["config"]["hardware"]["vram_gib"] == 48.0
            assert upd_data["config"]["hardware"]["allow_vae_preview"] is True
            assert upd_data["config"]["generation"]["seed"] == 987654

            # Bootstrap exposes hardware_profiles & generation_presets
            boot = await client.get("/api/bootstrap", headers=headers)
            assert boot.status == 200
            bdata = await boot.json()
            assert "rtx_3090_24gb" in bdata["hardware_profiles"]
            assert "balanced" in bdata["generation_presets"]

    asyncio.run(_run())


def test_berth_stop_llm_ignores_409_and_skips_vram_wait_when_idle():
    class _FakeResp:
        status = 409

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def text(self):
            return '{"error":{"message":"no running engine named keystone-llamacpp under a lease","type":"berth"}}'

    class _FakeSession:
        def post(self, *args, **kwargs):
            return _FakeResp()

    async def _run():
        cfg = PipelineConfig()
        berth = BerthClient(cfg)
        berth.is_gateway_reachable = AsyncMock(return_value=True)
        berth._get_session = AsyncMock(return_value=_FakeSession())
        berth.wait_vram_free = AsyncMock(return_value={"ok": True})

        res = await berth.stop_llm()
        assert res == {"ok": True, "already_idle": True}
        assert berth.wait_vram_free.call_count == 0

    asyncio.run(_run())


def test_stream_chat_waits_for_model_served_then_streams():
    import pipeline.vision_llm as vllm_mod

    class _FakeContent:
        def __init__(self, lines):
            self._lines = list(lines)

        async def readline(self):
            return self._lines.pop(0) if self._lines else b""

    class _FakeChatResp:
        status = 200

        def __init__(self, lines):
            self.content = _FakeContent(lines)

        async def text(self):
            return ""

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class _FakeChatSession:
        def __init__(self, *args, **kwargs):
            pass

        def post(self, *args, **kwargs):
            return _FakeChatResp(
                [b'data: {"choices": [{"delta": {"content": "Mode: T2VA"}}]}\n', b"data: [DONE]\n"]
            )

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    async def _run():
        cfg = PipelineConfig()
        berth = BerthClient(cfg)
        berth.acquire_llm_turn = AsyncMock(
            return_value={"mode": "berth_gateway", "base_url": "http://127.0.0.1:9799/v1", "headers": {}}
        )
        model = cfg.llm.active_model_id()
        berth.served_model_ids = AsyncMock(side_effect=[set(), set(), {model}])
        client = VisionLLMClient(cfg.llm, berth)
        real_session, real_poll = vllm_mod.aiohttp.ClientSession, vllm_mod.MODEL_SERVED_POLL_S
        vllm_mod.aiohttp.ClientSession = _FakeChatSession
        vllm_mod.MODEL_SERVED_POLL_S = 0.01
        try:
            events = [ev async for ev in client.stream_chat(history=[], user_text="hi")]
        finally:
            vllm_mod.aiohttp.ClientSession = real_session
            vllm_mod.MODEL_SERVED_POLL_S = real_poll
        kinds = [e["type"] for e in events]
        assert any(e.get("type") == "status" and "loading" in (e.get("message") or "").lower() for e in events)
        assert kinds[-1] == "done"
        assert berth.served_model_ids.call_count >= 3

    asyncio.run(_run())


def test_stream_chat_model_never_served_raises_clear_error():
    import pipeline.vision_llm as vllm_mod

    async def _run():
        cfg = PipelineConfig()
        berth = BerthClient(cfg)
        berth.acquire_llm_turn = AsyncMock(
            return_value={"mode": "berth_gateway", "base_url": "http://127.0.0.1:9799/v1", "headers": {}}
        )
        berth.served_model_ids = AsyncMock(return_value=set())
        client = VisionLLMClient(cfg.llm, berth)
        real_timeout, real_poll = vllm_mod.MODEL_SERVED_TIMEOUT_S, vllm_mod.MODEL_SERVED_POLL_S
        vllm_mod.MODEL_SERVED_TIMEOUT_S = 0.05
        vllm_mod.MODEL_SERVED_POLL_S = 0.01
        try:
            statuses = []
            try:
                async for ev in client.stream_chat(history=[], user_text="hi"):
                    if ev["type"] == "status":
                        statuses.append(ev["message"])
                raise AssertionError("expected RuntimeError for unserved model")
            except RuntimeError as exc:
                assert cfg.llm.active_model_id() in str(exc)
                assert "not serving" in str(exc)
            assert any("Engine starting" in m for m in statuses)
        finally:
            vllm_mod.MODEL_SERVED_TIMEOUT_S = real_timeout
            vllm_mod.MODEL_SERVED_POLL_S = real_poll
            await berth.close()

    asyncio.run(_run())


def test_apply_llm_reports_model_loading_state(tmp_path):
    import re

    from server.app import STREAM_TOKEN_HEADER

    async def _run():
        cfg_file = tmp_path / "config.json"
        pipe = load_pipeline(cfg_file)
        pipe.config.state_dir = str(tmp_path)
        pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        pipe.config.berth.config_file = str(tmp_path / "berth.toml")
        pipe.comfy.start_ws_listener = AsyncMock()
        pipe.comfy.probe_capabilities = AsyncMock(return_value={"reachable": False, "nodes": {}, "ws_connected": False})
        pipe.comfy.get_queue = AsyncMock(return_value={"queue_running": [], "queue_pending": []})
        pipe.berth.reload_llm_engine = AsyncMock(return_value={"ok": True, "daemon_reloaded": True, "gateway_reloaded": True})
        pipe.berth.served_model_ids = AsyncMock(return_value=set())
        st = _make_store(tmp_path)
        app = create_app(pipeline=pipe, store=st)
        async with TestClient(TestServer(app)) as client:
            idx = await client.get("/")
            m = re.search(r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"', await idx.text())
            assert m
            headers = {STREAM_TOKEN_HEADER: m.group(1)}
            r = await client.post(
                "/api/llm/apply", headers=headers, json={"backend": "llamacpp", "model_path": "/models/qwen-test.gguf"}
            )
            assert r.status == 200
            body = await r.json()
            assert body["ok"] is True
            assert body["model_ready"] is False
            assert body["note"]
            assert body["config"]["llm"]["model_alias"] == "qwen-test"
            pipe.berth.served_model_ids = AsyncMock(return_value={"qwen-test"})
            r2 = await client.post(
                "/api/llm/apply", headers=headers, json={"backend": "llamacpp", "model_path": "/models/qwen-test.gguf"}
            )
            body2 = await r2.json()
            assert body2["model_ready"] is True
            assert body2["note"] is None

    asyncio.run(_run())


def test_stream_chat_empty_completion_raises_instead_of_fake_done():
    import pipeline.vision_llm as vllm_mod

    lines: list[bytes] = []

    class _FakeEmptyContent:
        async def readline(self):
            return lines.pop(0) if lines else b""

    class _FakeEmptyResp:
        status = 200
        content = _FakeEmptyContent()

        async def text(self):
            return ""

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class _FakeEmptySession:
        def __init__(self, *args, **kwargs):
            pass

        def post(self, *args, **kwargs):
            return _FakeEmptyResp()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    async def _run():
        cfg = PipelineConfig()
        berth = BerthClient(cfg)
        berth.acquire_llm_turn = AsyncMock(
            return_value={"mode": "berth_gateway", "base_url": "http://127.0.0.1:9799/v1", "headers": {}}
        )
        berth.served_model_ids = AsyncMock(return_value={cfg.llm.active_model_id()})
        client = VisionLLMClient(cfg.llm, berth)
        real_session = vllm_mod.aiohttp.ClientSession
        vllm_mod.aiohttp.ClientSession = _FakeEmptySession
        try:
            try:
                async for _ in client.stream_chat(history=[], user_text="hi"):
                    pass
                raise AssertionError("expected RuntimeError for empty completion")
            except RuntimeError as exc:
                assert "empty completion" in str(exc)
            # An engine's HTTP 400 as Berth's gateway streams it: status 200, the bare JSON body.
            lines.append(b'{"error": {"message": "this server cannot read video", "type": "x"}}\n')
            with pytest.raises(RuntimeError, match="LLM stream error: this server cannot read video"):
                async for _ in client.stream_chat(history=[], user_text="hi"):
                    pass
        finally:
            vllm_mod.aiohttp.ClientSession = real_session

    asyncio.run(_run())


def test_keep_audio_request_mapping_and_audio_tag(tmp_path):
    from pipeline.vision_llm import VisionLLMClient

    assert PipelineConfig().generation.use_video_audio is True

    pipe = load_pipeline(tmp_path / "config.json")
    pipe.config.state_dir = str(tmp_path)  # the server creates its folders under state_dir
    st = _make_store(tmp_path)
    srv = StudioServer(pipe, st)
    try:
        r1, _ = srv._request_from_body({"prompt": "x", "mode": "T2VA"})
        assert r1.use_video_audio is True
        r1b, _ = srv._request_from_body({"prompt": "x", "mode": "T2VA", "use_video_audio": False})
        assert r1b.use_video_audio is False
        r2, _ = srv._request_from_body({"prompt": "x", "mode": "REF2VA", "use_video_audio": True})
        assert r2.use_video_audio is True
        pipe.config.generation.use_video_audio = True
        r3, _ = srv._request_from_body({"prompt": "x", "mode": "T2VA"})
        assert r3.use_video_audio is True

        wav = tmp_path / "ref.wav"
        wav.write_bytes(b"RIFF....WAVE")
        rec = st.save_attachment(
            {"filename": "ref.wav", "kind": "audio", "mime": "audio/wav", "path": str(wav)}
        )
        r4, atts = srv._request_from_body(
            {"prompt": "x", "mode": "REF2VA", "attachment_ids": [rec["id"]]}
        )
        assert r4.ref_audios == [str(wav)]
        assert r4.mode == "REF2VA"
        assert atts and atts[0]["kind"] == "audio"

        # Audio-only without explicit mode defaults to REF2VA (not T2VA)
        r5, _ = srv._request_from_body({"prompt": "x", "attachment_ids": [rec["id"]]})
        assert r5.mode == "REF2VA"
    finally:
        st.close()

    client = VisionLLMClient(pipe.config.llm, pipe.berth)
    parts, notes = client.build_multimodal_user_content(
        "hi", [{"id": "au1", "kind": "audio", "filename": "ref.wav", "path": str(wav)}]
    )
    assert parts[0] == {"type": "text", "text": "<Audio 1> (ref.wav):"}
    assert parts[-1] == {"type": "text", "text": "hi"}
    assert notes and notes[0]["kind"] == "audio"


def test_chat_stream_honours_user_mode_and_migrates_v2v_guide(tmp_path):
    import re
    from server.app import STREAM_TOKEN_HEADER

    async def _run():
        cfg_file = tmp_path / "config.json"
        pipe = load_pipeline(cfg_file)
        pipe.config.state_dir = str(tmp_path)
        pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        pipe.config.berth.config_file = str(tmp_path / "berth.toml")
        pipe.comfy.start_ws_listener = AsyncMock()
        st = _make_store(tmp_path)

        vid = tmp_path / "clip.mp4"
        vid.write_bytes(b"fake-mp4")
        vatt = st.save_attachment(
            {"filename": "clip.mp4", "kind": "video", "mime": "video/mp4", "path": str(vid)}
        )
        seen_modes: list[str] = []

        async def fake_enhance_prompt(**kwargs):
            seen_modes.append(kwargs["default_mode"])
            yield {
                "type": "done",
                "reasoning": "",
                "content": f"Mode: {kwargs['default_mode']}\nDuration: 5 seconds | Aspect ratio: 16:9\n```prompt\nok\n```",
                "parsed": {
                    "mode": kwargs["default_mode"],
                    "duration": 5,
                    "aspect_ratio": "16:9",
                    "enhanced_prompt": "ok",
                    "guide": "ref",
                },
                "metrics": {"elapsed_s": 0.1, "completion_tokens": 5, "tok_per_s": 50.0},
            }

        pipe.enhance_prompt = fake_enhance_prompt
        app = create_app(pipeline=pipe, store=st)
        async with TestClient(TestServer(app)) as client:
            idx = await client.get("/")
            m = re.search(r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"', await idx.text())
            assert m
            hdrs = {STREAM_TOKEN_HEADER: m.group(1)}

            # A swap request no longer gets silently re-routed: the user's mode is kept.
            r1 = await client.post(
                "/api/chat/stream",
                headers=hdrs,
                json={"message": "Swap the phone on the desk for a retro rotary phone", "attachment_ids": [vatt["id"]], "mode": "REF2VA"},
            )
            await r1.text()
            # The retired V2V_GUIDE mode (old conversations / clients) maps to REF2VA.
            r2 = await client.post(
                "/api/chat/stream",
                headers=hdrs,
                json={"message": "Keep the same motion", "attachment_ids": [vatt["id"]], "mode": "V2V_GUIDE"},
            )
            await r2.text()
            assert seen_modes == ["REF2VA", "REF2VA"]

    asyncio.run(_run())


def test_sequence_contracts_reach_every_writer():
    from pipeline.vision_llm import (
        H3_IMAGE_PROMPT_PRESETS, H3_IMAGE_SEQUENCE_EXTRA, KREA2_PROMPT_PRESETS, MOSS_IMAGE_PROMPT_PRESETS, PROMPT_PRESETS,
        SEQUENCE_BATCH_EXTRA, VIDEO_SEQUENCE_EXTRA, build_system_prompt,
    )

    # The composer's Sequence toggle switches to these keys (web/app.js SEQUENCE_CONTRACTS).
    cases = [
        (KREA2_PROMPT_PRESETS, "krea2_sequence", "KREA2_T2I", "krea2_turbo_kredit", "image", SEQUENCE_BATCH_EXTRA),
        (H3_IMAGE_PROMPT_PRESETS, "h3_img_sequence", "H3_IMG_T2I", "minimax_h3_image", "image", H3_IMAGE_SEQUENCE_EXTRA),
        (MOSS_IMAGE_PROMPT_PRESETS, "moss_sequence", "MOSS_T2I", "moss_image", "image", SEQUENCE_BATCH_EXTRA),
        (PROMPT_PRESETS, "video_sequence", "T2VA", None, "video", VIDEO_SEQUENCE_EXTRA),
    ]
    for presets, key, mode, adapter, modality, extra in cases:
        assert "Sequence" in presets[key]["label"]
        sys_prompt, _ = build_system_prompt(
            key, mode=mode, duration=5, aspect_ratio="16:9", modality=modality, image_adapter=adapter,
        )
        assert sys_prompt.rstrip().endswith(extra), key  # last, so it overrides the guide

    import re
    from pathlib import Path
    app_js = (Path(__file__).resolve().parents[1] / "web" / "app.js").read_text(encoding="utf-8")
    block = app_js[app_js.index("const SEQUENCE_CONTRACTS = {"):]
    block = block[:block.index("};")]
    slots = dict(re.findall(r'(\w+): \["\w+", "(\w+)"\]', block))
    assert slots == {"video": "video_sequence", "krea2": "krea2_sequence",
                     "h3_image": "h3_img_sequence", "moss_image": "moss_sequence"}


def test_off_the_rails_contract_reaches_krea2_and_moss_writers():
    from pipeline.vision_llm import (
        KREA2_PROMPT_PRESETS, MOSS_IMAGE_PROMPT_PRESETS, OFF_THE_RAILS_EXTRA,
        build_system_prompt,
    )

    for presets, key, mode, adapter in (
        (KREA2_PROMPT_PRESETS, "krea2_off_the_rails", "KREA2_T2I", "krea2_turbo_kredit"),
        (MOSS_IMAGE_PROMPT_PRESETS, "moss_off_the_rails", "MOSS_T2I", "moss_image"),
    ):
        assert presets[key]["label"].startswith("Off The Rails (")
        assert next(iter(presets)).endswith("_auto")  # the UI falls back to the first entry
        sys_prompt, _ = build_system_prompt(
            key, mode=mode, duration=0, aspect_ratio="16:9", modality="image", image_adapter=adapter,
        )
        assert sys_prompt.rstrip().endswith(OFF_THE_RAILS_EXTRA), key  # last, so it overrides the guide
        assert "Faithful to the user's prose" not in sys_prompt


def test_edit_sequence_anchor_brief():
    from pipeline.vision_llm import sequence_turn_text

    first = sequence_turn_text("10 images of a photoshoot", 1, 10, "image")
    assert "is image 1 of this series" not in first
    later = sequence_turn_text("10 images of a photoshoot", 4, 10, "image", "<Picture 1>")
    assert "<Picture 1> is image 1 of this series" in later and "Identity Edit" in later
    clip = sequence_turn_text("3 clips of a chase", 2, 3, "clip", "<Picture 1>")
    assert "<Picture 1> is the final frame of the previous clip" in clip  # clips keep the last-frame brief


def test_chat_stream_sequence_turn_briefs_writer_and_tags_thread(tmp_path):
    import re
    from server.app import STREAM_TOKEN_HEADER

    async def _run():
        pipe = load_pipeline(tmp_path / "config.json")
        pipe.config.state_dir = str(tmp_path)
        pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        pipe.config.berth.config_file = str(tmp_path / "berth.toml")
        pipe.comfy.start_ws_listener = AsyncMock()
        st = _make_store(tmp_path)
        seen: list[str] = []

        async def fake_enhance_prompt(**kwargs):
            seen.append(kwargs["user_text"])
            yield {
                "type": "done", "reasoning": "", "content": "ok",
                "parsed": {"mode": kwargs["default_mode"], "enhanced_prompt": "ok"},
                "metrics": {"elapsed_s": 0.1, "completion_tokens": 1, "tok_per_s": 10.0},
            }

        pipe.enhance_prompt = fake_enhance_prompt
        app = create_app(pipeline=pipe, store=st)
        ask = "Create 10 images of a photoshoot with a red haired woman in a Japanese mall"
        async with TestClient(TestServer(app)) as client:
            m = re.search(r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"', await (await client.get("/")).text())
            hdrs = {STREAM_TOKEN_HEADER: m.group(1)}
            body = {"message": ask, "modality": "image", "mode": "KREA2_T2I", "sequence": {"index": 3, "total": 10}}
            text = await (await client.post("/api/chat/stream", headers=hdrs, json=body)).text()
            cid = re.search(r'"conversation_id": "([^"]+)"', text).group(1)
            # Bad sequence values fall back to a plain turn.
            body2 = {**body, "conversation_id": cid, "sequence": {"index": "x", "total": None}}
            await (await client.post("/api/chat/stream", headers=hdrs, json=body2)).text()
            users = [x["content"] for x in st.list_messages(cid) if x["role"] == "user"]
            metas = [x["h3_meta"] for x in st.list_messages(cid) if x["role"] == "user"]
            # A chained video clip opens on the previous clip's last frame: the last attached image.
            ref = tmp_path / "ref.png"
            frame = tmp_path / "frame.png"
            ref.write_bytes(b"fake-png")
            frame.write_bytes(b"fake-png")
            ids = [st.save_attachment({"filename": f.name, "kind": "image", "mime": "image/png", "path": str(f)})["id"]
                   for f in (ref, frame)]
            body3 = {"message": "6 clips of a chase", "modality": "video", "mode": "REF2VA",
                     "attachment_ids": ids, "sequence": {"index": 2, "total": 6, "continues": True}}
            await (await client.post("/api/chat/stream", headers=hdrs, json=body3)).text()
            # A Krea 2 image run anchored on image 1: the anchor is the turn's only image.
            body4 = {"message": ask, "modality": "image", "mode": "KREA2_EDIT", "attachment_ids": ids[:1],
                     "sequence": {"index": 2, "total": 10, "continues": True}}
            await (await client.post("/api/chat/stream", headers=hdrs, json=body4)).text()

        assert seen[0].startswith(ask) and "image 3 of 10" in seen[0] and "Continue from the earlier" in seen[0]
        assert seen[1] == ask
        assert "<Picture 2> is the final frame of the previous clip" in seen[2] and "clip 2 of 6" in seen[2]
        assert "<Picture 1> is image 1 of this series" in seen[3] and "image 2 of 10" in seen[3]
        assert users == [f"[Image 3/10] {ask}", ask]
        # The chat folds a run into one turn by this meta, not by parsing the tag.
        assert metas[0]["sequence"] == {"index": 3, "total": 10, "noun": "image", "request": ask}
        assert not (metas[1] or {}).get("sequence")

    asyncio.run(_run())


def _sandboxed_app(tmp_path):
    """App on temp state and a temp ComfyUI root, so nothing touches the real output folder."""
    pipe = load_pipeline(tmp_path / "config.json")
    pipe.config.state_dir = str(tmp_path)
    pipe.config.comfy.comfy_root = str(tmp_path / "comfy")
    pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
    pipe.config.berth.config_file = str(tmp_path / "berth.toml")
    pipe.comfy.start_ws_listener = AsyncMock()
    return create_app(pipeline=pipe, store=_make_store(tmp_path))


async def _stream_headers(client) -> dict[str, str]:
    import re
    from server.app import STREAM_TOKEN_HEADER

    m = re.search(r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"', await (await client.get("/")).text())
    return {STREAM_TOKEN_HEADER: m.group(1)}


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")
def test_concat_joins_trimmed_clips_of_mixed_size_and_audio(tmp_path):
    from server.app import _probe_video

    out = tmp_path / "comfy" / "output" / "video"
    out.mkdir(parents=True)
    ff = shutil.which("ffmpeg")
    lavfi = [ff, "-loglevel", "error", "-f", "lavfi"]
    subprocess.run([*lavfi, "-i", "testsrc2=s=320x240:r=24:d=2", "-f", "lavfi", "-i", "sine=d=2", "-shortest",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out / "a.mp4")], check=True)
    # Different frame size and rate, and no audio track: still joins (scaled/padded, silence filled in).
    subprocess.run([*lavfi, "-i", "testsrc2=s=160x240:r=30:d=2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(out / "b.mp4")], check=True)

    async def _run():
        async with TestClient(TestServer(_sandboxed_app(tmp_path))) as client:
            hdrs = await _stream_headers(client)
            post = lambda body: client.post("/api/media/concat", headers=hdrs, json=body)  # noqa: E731
            r = await post({"clips": [{"rel_path": "video/a.mp4"}, {"rel_path": "video/b.mp4", "in": 0.5, "out": 1.5}],
                            "name": "Sequence!"})
            assert r.status == 200, await r.text()
            rel = (await r.json())["output"]["rel_path"]
            assert (await post({"clips": [{"rel_path": "../config.json"}]})).status == 404
            assert (await post({"clips": [{"rel_path": "video/a.mp4", "in": "soon"}]})).status == 400
            assert (await post({"clips": []})).status == 400
            return rel

    rel = asyncio.run(_run())
    assert rel.startswith("video/keystone_sequence_") and rel.endswith(".mp4")
    joined = _probe_video(tmp_path / "comfy" / "output" / rel)
    assert (joined["width"], joined["height"]) == (320, 240) and joined["has_audio"]
    assert abs(joined["duration"] - 3.0) < 0.15  # 2 s + the 1 s trimmed range
    assert not list(out.glob(".*.part"))


def test_timeline_project_round_trips(tmp_path):
    project = {"version": 1, "name": "Cut", "tracks": [{"id": "v1", "kind": "video", "clips": [
        {"id": "c1", "rel_path": "video/a.mp4", "url": "/api/outputs/video/a.mp4", "filename": "a.mp4",
         "duration": 2.0, "in": 0.0, "out": 1.5}]}]}

    async def _run():
        async with TestClient(TestServer(_sandboxed_app(tmp_path))) as client:
            hdrs = await _stream_headers(client)
            assert (await (await client.get("/api/timeline", headers=hdrs)).json()) == {"project": None}
            assert (await client.put("/api/timeline", headers=hdrs, json={"project": project})).status == 200
            assert (await (await client.get("/api/timeline", headers=hdrs)).json()) == {"project": project}
            assert (await client.put("/api/timeline", headers=hdrs, json={"project": {"name": "no tracks"}})).status == 400

    asyncio.run(_run())
    assert (tmp_path / "timeline.json").is_file() and not (tmp_path / "timeline.json.tmp").exists()


def _watchdog_fixture(tmp_path):
    pipe = load_pipeline(tmp_path / "config.json")
    pipe.config.state_dir = str(tmp_path)
    pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
    pipe.config.berth.config_file = str(tmp_path / "berth.toml")
    pipe.comfy.delete_history = AsyncMock(return_value=True)
    pipe.comfy.interrupt = AsyncMock(return_value=True)
    st = _make_store(tmp_path)
    srv = StudioServer(pipe, st)
    broadcasts: list[dict] = []

    async def _capture(payload: dict):
        broadcasts.append(payload)

    srv.broadcast = _capture  # type: ignore[method-assign]
    conv = st.create_conversation(title="Watchdog", h3_mode="T2VA")
    msg = st.add_message(conv["id"], "assistant", "prompt")
    st.create_job(prompt_id="pid_wd", conversation_id=conv["id"], message_id=msg["id"],
                  aspect_ratio="16:9", duration=5.0, mode="T2VA", attention_preset="h3_auto",
                  cache_preset="off", total_steps=6)
    return pipe, st, srv, broadcasts


def test_both_upscale_passes_log_and_broadcast_their_steps(tmp_path, caplog):
    async def _run():
        _, st, srv, broadcasts = _watchdog_fixture(tmp_path)
        conv = st.create_conversation(title="Upscale", h3_mode="T2VA")
        msg = st.add_message(conv["id"], "assistant", "prompt")
        for pid, samplers in (("two_pass", ["20", "24"]), ("one_pass", ["20"])):
            st.create_job(prompt_id=pid, conversation_id=conv["id"], message_id=msg["id"], aspect_ratio="16:9",
                          duration=5.0, mode="T2VA", attention_preset="h3_auto", cache_preset="off", total_steps=2,
                          meta={"sampler_node_ids": samplers})

        async def send(ev_type, pid, **data):
            await srv.on_comfy_event({"type": ev_type, "data": {"prompt_id": pid, **data}})

        try:
            for pid, nodes in (("two_pass", ("20", "22", "24", "30")), ("one_pass", ("20", "30"))):
                await send("execution_start", pid)
                for node in nodes:
                    await send("executing", pid, node=node)
                    if node in ("20", "24"):
                        for step in (1, 2):
                            await send("progress", pid, value=step, max=2)
                            await send("keystone_live_preview", pid, step=step, total=2)
        finally:
            st.close()
        return broadcasts

    with caplog.at_level("INFO"):
        broadcasts = asyncio.run(_run())
    steps = [r.getMessage().split("] ", 2)[2].split(" (")[0] for r in caplog.records if " Step " in r.getMessage()]
    assert steps == ["Pass 1/2 · Step 1/2", "Pass 1/2 · Step 2/2", "Pass 2/2 · Step 1/2", "Pass 2/2 · Step 2/2",
                     "Step 1/2", "Step 2/2"]
    want = ["Pass 1/2", "Pass 1/2", "Pass 2/2", "Pass 2/2", "", ""]
    assert [b["job"]["pass"] for b in broadcasts if b["type"] == "job_progress"] == want
    assert [b["payload"]["pass"] for b in broadcasts if b["type"] == "live_preview"] == want


def test_watchdog_fails_running_job_when_comfy_stops_responding(tmp_path):
    """The hang: ComfyUI dies mid-load and never sends execution_error."""
    async def _run():
        pipe, st, srv, broadcasts = _watchdog_fixture(tmp_path)
        try:
            await srv.on_comfy_event({"type": "execution_start", "data": {"prompt_id": "pid_wd"}})
            await srv.on_comfy_event({"type": "executing", "data": {"prompt_id": "pid_wd", "node": "1"}})
            pipe.comfy.get_queue_strict = AsyncMock(return_value=None)
            await srv._watchdog_tick(now=1000.0)
            assert st.get_job_by_prompt_id("pid_wd")["status"] == "running"  # grace period
            await srv._watchdog_tick(now=1000.0 + srv.WATCHDOG_UNREACHABLE_S)
            job = st.get_job_by_prompt_id("pid_wd")
            assert job["status"] == "error"
            assert "stopped responding" in job["error"]
            assert any(b["type"] == "job_error" and b["prompt_id"] == "pid_wd" for b in broadcasts)
        finally:
            st.close()

    asyncio.run(_run())


def test_watchdog_recovers_after_brief_outage_and_ignores_queued_jobs_in_queue(tmp_path):
    async def _run():
        pipe, st, srv, _ = _watchdog_fixture(tmp_path)
        try:
            pipe.comfy.get_queue_strict = AsyncMock(return_value=None)
            await srv._watchdog_tick(now=100.0)
            pipe.comfy.get_queue_strict = AsyncMock(
                return_value={"queue_running": [], "queue_pending": [[0, "pid_wd", {}, {}, []]]})
            await srv._watchdog_tick(now=130.0)
            pipe.comfy.get_queue_strict = AsyncMock(return_value=None)
            await srv._watchdog_tick(now=140.0)  # outage clock restarted, not 40 s old
            assert st.get_job_by_prompt_id("pid_wd")["status"] == "queued"
        finally:
            st.close()

    asyncio.run(_run())


def test_watchdog_fails_job_lost_by_restarted_comfy_and_finalizes_missed_success(tmp_path):
    async def _run():
        pipe, st, srv, broadcasts = _watchdog_fixture(tmp_path)
        try:
            empty = {"queue_running": [], "queue_pending": []}
            pipe.comfy.get_queue_strict = AsyncMock(return_value=empty)
            pipe.comfy.get_history = AsyncMock(return_value={})
            await srv._watchdog_tick(now=10.0)
            assert st.get_job_by_prompt_id("pid_wd")["status"] == "queued"
            await srv._watchdog_tick(now=10.0 + srv.WATCHDOG_MISSING_S)
            job = st.get_job_by_prompt_id("pid_wd")
            assert job["status"] == "error" and "lost this job" in job["error"]

            # A second job finished, but its WS event was missed: finalized as done.
            conv = st.create_conversation(title="Missed", h3_mode="T2VA")
            msg = st.add_message(conv["id"], "assistant", "p")
            st.create_job(prompt_id="pid_ok", conversation_id=conv["id"], message_id=msg["id"],
                          aspect_ratio="16:9", duration=5.0, mode="T2VA", attention_preset="h3_auto",
                          cache_preset="off", total_steps=6)
            hist = {"pid_ok": {"status": {"status_str": "success"}, "outputs": {"9": {"images": [
                {"filename": "keystone_00001_.mp4", "subfolder": "video", "type": "output"}]}}}}
            pipe.comfy.get_history = AsyncMock(return_value=hist)
            await srv._watchdog_tick(now=50.0)
            await srv._watchdog_tick(now=50.0 + srv.WATCHDOG_MISSING_S)
            assert st.get_job_by_prompt_id("pid_ok")["status"] == "done"
        finally:
            st.close()

    asyncio.run(_run())


def test_watchdog_interrupts_stalled_job(tmp_path):
    async def _run():
        pipe, st, srv, _ = _watchdog_fixture(tmp_path)
        try:
            await srv.on_comfy_event({"type": "execution_start", "data": {"prompt_id": "pid_wd"}})
            srv._job_timing["pid_wd"]["last_event_at"] = 0.0
            pipe.comfy.get_queue_strict = AsyncMock(
                return_value={"queue_running": [[0, "pid_wd", {}, {}, []]], "queue_pending": []})
            await srv._watchdog_tick(now=srv.WATCHDOG_STALL_S - 1)
            assert st.get_job_by_prompt_id("pid_wd")["status"] == "running"
            await srv._watchdog_tick(now=srv.WATCHDOG_STALL_S + 1)
            assert st.get_job_by_prompt_id("pid_wd")["status"] == "error"
            pipe.comfy.interrupt.assert_awaited()
        finally:
            st.close()

    asyncio.run(_run())


def test_cancel_scopes_keep_chat_and_render_independent(tmp_path):
    async def _run():
        pipe = load_pipeline(tmp_path / "config.json")
        pipe.config.state_dir = str(tmp_path)
        pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        pipe.config.berth.config_file = str(tmp_path / "berth.toml")
        pipe.comfy.start_ws_listener = AsyncMock()
        pipe.comfy.probe_capabilities = AsyncMock(return_value={"reachable": False, "nodes": {}, "ws_connected": False})
        pipe.comfy.get_queue = AsyncMock(return_value={"queue_running": [], "queue_pending": []})
        pipe.comfy.clear_queue = AsyncMock(return_value=True)
        pipe.comfy.interrupt = AsyncMock(return_value=True)
        st = _make_store(tmp_path)
        app = create_app(pipeline=pipe, store=st)
        srv: StudioServer = app["studio_server"]
        async with TestClient(TestServer(app)) as client:
            import re
            from server.app import STREAM_TOKEN_HEADER

            html = await (await client.get("/")).text()
            tok = re.search(r'name="keystone-stream-token" content="([^"]+)"', html).group(1)
            hdrs = {STREAM_TOKEN_HEADER: tok}
            # Stopping a render must not end the chat turn that is streaming.
            ev = asyncio.Event()
            srv._active_chat_cancel = ev
            data = await (await client.post("/api/cancel", json={"scope": "render"}, headers=hdrs)).json()
            assert data["comfy_interrupted"] is True and data["chat_cancelled"] is False
            assert not ev.is_set()
            # Stopping the chat must not interrupt ComfyUI.
            pipe.comfy.interrupt.reset_mock()
            data = await (await client.post("/api/cancel", json={"scope": "chat"}, headers=hdrs)).json()
            assert data["chat_cancelled"] is True and ev.is_set()
            pipe.comfy.interrupt.assert_not_called()
            # No body = global stop (both), as before.
            ev2 = asyncio.Event()
            srv._active_chat_cancel = ev2
            data = await (await client.post("/api/cancel", headers=hdrs)).json()
            assert data["scope"] == "all" and ev2.is_set() and data["comfy_interrupted"] is True
        st.close()

    asyncio.run(_run())


def test_apply_llm_thinking_change_needs_no_engine_restart(tmp_path):
    import re
    from server.app import STREAM_TOKEN_HEADER

    async def _run():
        pipe = load_pipeline(tmp_path / "config.json")
        pipe.config.state_dir = str(tmp_path)
        # Applying LLM settings rewrites berth.toml + extra_model_paths.yaml: keep them in tmp.
        pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        pipe.config.berth.config_file = str(tmp_path / "berth.toml")
        pipe.comfy.start_ws_listener = AsyncMock()
        pipe.comfy.probe_capabilities = AsyncMock(return_value={"reachable": False, "nodes": {}, "ws_connected": False})
        pipe.berth.reload_llm_engine = AsyncMock(return_value={"ok": True})
        pipe.berth.stop_llm = AsyncMock(return_value={"ok": True})
        pipe.berth.is_gateway_reachable = AsyncMock(return_value=False)
        st = _make_store(tmp_path)
        app = create_app(pipeline=pipe, store=st)
        async with TestClient(TestServer(app)) as client:
            m = re.search(r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"', await (await client.get("/")).text())
            hdrs = {STREAM_TOKEN_HEADER: m.group(1)}
            cur = pipe.config.llm
            body = {"backend": "llamacpp", "model_path": cur.model_path, "mmproj_path": cur.mmproj_path,
                    "context_length": cur.context_length, "kv_cache_type": cur.kv_cache_type,
                    "reasoning_strength": "low" if cur.reasoning_strength != "low" else "high"}
            data = await (await client.post("/api/llm/apply", headers=hdrs, json=body)).json()
            assert data["ok"] is True and data["reload"]["changed"] == []
            assert pipe.config.llm.reasoning_strength == body["reasoning_strength"]
            pipe.berth.reload_llm_engine.assert_not_called()
            pipe.berth.stop_llm.assert_not_called()
            # A launch setting (context) in fallback mode just stops the engine for a fresh start.
            body["context_length"] = int(cur.context_length) + 4096
            data = await (await client.post("/api/llm/apply", headers=hdrs, json=body)).json()
            assert data["ok"] is True and data["reload"]["changed"] == ["context_length"]
            pipe.berth.stop_llm.assert_called_once()
            pipe.berth.reload_llm_engine.assert_not_called()
        st.close()

    asyncio.run(_run())


def test_settings_autosave_rewrites_berth_toml_only_on_launch_change(tmp_path):
    """UI autosave fires on every interaction with an llm dict present; berth.toml
    (and its llama-server speculation log line) must only regenerate on a real change."""
    import re
    import server.app as app_mod
    from server.app import STREAM_TOKEN_HEADER

    calls = []
    orig = app_mod.write_berth_toml
    orig_snap = app_mod._WRITTEN_BERTH_SNAPSHOT
    app_mod.write_berth_toml = lambda cfg: calls.append(cfg)  # type: ignore[misc]

    async def _run():
        pipe = load_pipeline(tmp_path / "config.json")
        pipe.config.state_dir = str(tmp_path)
        pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        pipe.config.berth.config_file = str(tmp_path / "berth.toml")
        pipe.comfy.start_ws_listener = AsyncMock()
        pipe.comfy.probe_capabilities = AsyncMock(return_value={"reachable": False, "nodes": {}, "ws_connected": False})
        st = _make_store(tmp_path)
        app = create_app(pipeline=pipe, store=st)
        try:
            async with TestClient(TestServer(app)) as client:
                m = re.search(r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"', await (await client.get("/")).text())
                hdrs = {STREAM_TOKEN_HEADER: m.group(1)}
                llm = pipe.config.llm
                same = {"llm": {"max_tokens": llm.max_tokens, "video_fps": llm.video_fps}, "ui": {"theme": "keystone"}}
                # First save absorbs any apply-time normalization as one write.
                assert (await client.post("/api/settings", headers=hdrs, json=same)).status == 200
                calls.clear()
                app_mod._WRITTEN_BERTH_SNAPSHOT = app_mod._berth_launch_snapshot(pipe.config)
                assert (await client.post("/api/settings", headers=hdrs, json=same)).status == 200
                assert calls == []
                changed = {"llm": {"max_tokens": llm.max_tokens, "video_fps": float(llm.video_fps) + 1.0}}
                assert (await client.post("/api/settings", headers=hdrs, json=changed)).status == 200
                assert len(calls) == 1
        finally:
            st.close()

    try:
        asyncio.run(_run())
    finally:
        app_mod.write_berth_toml = orig
        app_mod._WRITTEN_BERTH_SNAPSHOT = orig_snap


def test_settings_autosave_rewrites_berth_toml_when_artifact_file_swapped(tmp_path):
    """Replacing the .ninfer at the same path (no settings change) must regenerate
    berth.toml: speculation flags derive from the artifact TOC (e.g. --spec mtp
    must vanish when the replacement artifact has no mtp component)."""
    import re
    import server.app as app_mod
    from server.app import STREAM_TOKEN_HEADER

    calls = []
    orig = app_mod.write_berth_toml
    orig_snap = app_mod._WRITTEN_BERTH_SNAPSHOT
    app_mod.write_berth_toml = lambda cfg: calls.append(cfg)  # type: ignore[misc]

    async def _run():
        pipe = load_pipeline(tmp_path / "config.json")
        pipe.config.state_dir = str(tmp_path)
        pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        pipe.config.berth.config_file = str(tmp_path / "berth.toml")
        art = tmp_path / "model.ninfer"
        art.write_bytes(b"NINFER\x00\x03" + b"x" * 64)
        pipe.config.llm.ninfer_model_path = str(art)
        pipe.comfy.start_ws_listener = AsyncMock()
        pipe.comfy.probe_capabilities = AsyncMock(return_value={"reachable": False, "nodes": {}, "ws_connected": False})
        st = _make_store(tmp_path)
        app = create_app(pipeline=pipe, store=st)
        app_mod._WRITTEN_BERTH_SNAPSHOT = app_mod._berth_launch_snapshot(pipe.config)
        try:
            async with TestClient(TestServer(app)) as client:
                m = re.search(r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"', await (await client.get("/")).text())
                hdrs = {STREAM_TOKEN_HEADER: m.group(1)}
                llm = pipe.config.llm
                same = {"llm": {"max_tokens": llm.max_tokens, "video_fps": llm.video_fps}}
                assert (await client.post("/api/settings", headers=hdrs, json=same)).status == 200
                assert calls == []
                art.write_bytes(b"NINFER\x00\x03" + b"y" * 128)  # swapped artifact, same path
                assert (await client.post("/api/settings", headers=hdrs, json=same)).status == 200
                assert len(calls) == 1
        finally:
            st.close()

    try:
        asyncio.run(_run())
    finally:
        app_mod.write_berth_toml = orig
        app_mod._WRITTEN_BERTH_SNAPSHOT = orig_snap


def test_restart_server_requires_confirm_and_supervisor(tmp_path, monkeypatch):
    import os
    import re
    import signal
    from unittest.mock import patch

    import server.app as app_mod
    from server.app import STREAM_TOKEN_HEADER

    monkeypatch.delenv("KEYSTONE_SUPERVISED", raising=False)

    async def _run():
        pipe = load_pipeline(tmp_path / "config.json")
        pipe.config.state_dir = str(tmp_path)
        pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
        pipe.config.berth.config_file = str(tmp_path / "berth.toml")
        pipe.comfy.start_ws_listener = AsyncMock()
        pipe.comfy.probe_capabilities = AsyncMock(return_value={"reachable": False, "nodes": {}, "ws_connected": False})
        st = _make_store(tmp_path)
        app = create_app(pipeline=pipe, store=st)
        srv = app["studio_server"]
        marker = tmp_path / "pids" / "studio.restart"
        try:
            async with TestClient(TestServer(app)) as client:
                m = re.search(r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"', await (await client.get("/")).text())
                hdrs = {STREAM_TOKEN_HEADER: m.group(1)}
                assert (await client.post("/api/system/restart", headers=hdrs, json={})).status == 400
                assert (await client.post("/api/system/restart", headers=hdrs, json={"confirm": True})).status == 409
                assert not marker.exists()
                monkeypatch.setenv("KEYSTONE_SUPERVISED", "1")
                srv._active_chat_cancel = asyncio.Event()
                assert (await client.post("/api/system/restart", headers=hdrs, json={"confirm": True})).status == 409
                srv._active_chat_cancel = None
                with patch.object(app_mod.os, "kill") as mock_kill:
                    r = await client.post("/api/system/restart", headers=hdrs, json={"confirm": True})
                    assert r.status == 200
                    assert (await r.json())["restarting"] is True
                    assert marker.read_text().strip() == str(os.getpid())
                    await asyncio.sleep(0.8)
                    mock_kill.assert_called_once_with(os.getpid(), signal.SIGTERM)
        finally:
            st.close()

    asyncio.run(_run())


def test_i2va_first_last_uses_base_guide_and_llm_cannot_override_mode():
    from pipeline.vision_llm import build_system_prompt

    imgs = [{"kind": "image", "path": "a.png"}, {"kind": "image", "path": "b.png"}]
    _, kind = build_system_prompt("auto_official", mode="I2VA", duration=5.0, aspect_ratio="9:16", attachments=imgs)
    assert kind == "base"
    _, kind = build_system_prompt("auto_official", mode="L2VA", duration=5.0, aspect_ratio="9:16", attachments=imgs[:1])
    assert kind == "base"
    _, kind = build_system_prompt("auto_official", mode="REF2VA", duration=5.0, aspect_ratio="9:16", attachments=imgs)
    assert kind == "ref"


def test_managed_llm_stderr_is_drained():
    async def _run():
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c",
            "import sys\nfor i in range(20000): sys.stderr.write('log line %d padding padding padding\\n' % i)\nprint('ok')",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        from collections import deque
        tail: deque[str] = deque(maxlen=5)
        drain = asyncio.create_task(BerthClient._drain_stderr(proc, tail))
        out = await asyncio.wait_for(proc.stdout.read(), timeout=20)  # would block forever undrained
        await asyncio.wait_for(proc.wait(), timeout=10)
        await drain
        assert out.strip() == b"ok"
        assert len(tail) == 5 and "19999" in tail[-1]

    asyncio.run(_run())
