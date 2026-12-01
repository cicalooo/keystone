"""Tests for REF2VA output node filtering, mid-generation cancel, and LLM cancellation."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock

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
            resp = await client.post("/api/cancel")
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
        assert any(e.get("type") == "status" and "Loading" in (e.get("message") or "") for e in events)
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

    asyncio.run(_run())


def test_apply_llm_reports_model_loading_state(tmp_path):
    import re

    from server.app import STREAM_TOKEN_HEADER

    async def _run():
        cfg_file = tmp_path / "config.json"
        pipe = load_pipeline(cfg_file)
        pipe.config.state_dir = str(tmp_path)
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

    class _FakeEmptyContent:
        async def readline(self):
            return b""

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
        finally:
            vllm_mod.aiohttp.ClientSession = real_session

    asyncio.run(_run())


def test_keep_audio_request_mapping_and_audio_tag(tmp_path):
    from pipeline.vision_llm import VisionLLMClient

    assert PipelineConfig().generation.use_video_audio is True

    pipe = load_pipeline(tmp_path / "config.json")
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


def test_chat_stream_autoroutes_object_person_swap_and_preserves_extension(tmp_path):
    import re
    from server.app import STREAM_TOKEN_HEADER

    async def _run():
        cfg_file = tmp_path / "config.json"
        pipe = load_pipeline(cfg_file)
        pipe.config.state_dir = str(tmp_path)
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

            # Object swap with video ref routes to V2V_GUIDE
            r1 = await client.post(
                "/api/chat/stream",
                headers=hdrs,
                json={"message": "Swap the phone on the desk for a retro rotary phone", "attachment_ids": [vatt["id"]], "mode": "REF2VA"},
            )
            await r1.text()
            # Pure video extension stays REF2VA
            r2 = await client.post(
                "/api/chat/stream",
                headers=hdrs,
                json={"message": "Extend this clip by 5 seconds as she walks out the door", "attachment_ids": [vatt["id"]], "mode": "REF2VA"},
            )
            await r2.text()
            assert seen_modes == ["V2V_GUIDE", "REF2VA"]

    asyncio.run(_run())
