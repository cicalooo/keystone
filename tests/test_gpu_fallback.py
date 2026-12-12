"""GPU-memory hardening: other apps' VRAM moves, Keystone's loads adapt instead of refusing."""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
for _p in (KEYSTONE_ROOT, KEYSTONE_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pipeline import berth as berth_mod  # noqa: E402
from pipeline.berth import (  # noqa: E402
    BerthClient,
    GpuMemoryShortError,
    build_llama_server_command,
    build_ninfer_serve_command,
    current_fit_level,
    is_gpu_oom_error,
    ninfer_needs_mib,
    set_fit_level,
)
from pipeline.config import LLMConfig, PipelineConfig  # noqa: E402
from pipeline.vision_llm import VisionLLMClient  # noqa: E402

MIB = 1024 ** 2
NINFER_OOM = (
    "LLM stream error: keystone-ninfer ran out of GPU memory while starting (exit 1): ERROR the weights "
    "need 2386 MiB on device 0, which has 486 MiB free (cudaMalloc failed: cudaErrorMemoryAllocation: out of memory)"
)


def _gpu(used_mib: int, procs: list[tuple[int, str, float]], available: bool = True) -> dict:
    return {
        "available": available,
        "used_bytes": used_mib * MIB,
        "processes": [{"pid": pid, "name": name, "vram_mb": mb} for pid, name, mb in procs],
    }


def test_other_apps_count_unattributed_vram_and_plans_use_recent_peak():
    # pids that do not exist: names come from NVML; llama-server is Keystone's own.
    busy = _gpu(5000, [(2_000_000_001, "Discord", 1000.0), (2_000_000_002, "llama-server", 2000.0)])
    mib, names = berth_mod.gpu_other_apps_mib(gpu=busy)
    assert mib == 3000  # Discord 1000 + 2000 MiB that NVML charges to no process
    assert any("unattributed" in n for n in names) and not any("llama" in n for n in names)

    quiet = _gpu(2000, [(2_000_000_001, "Discord", 500.0)])
    assert berth_mod.gpu_other_apps_mib(gpu=quiet)[0] == 2000
    orig = berth_mod.read_gpu_telemetry
    try:
        berth_mod.read_gpu_telemetry = lambda device_index=0, default_vram_gib=24.0: quiet
        # The apps were at 3000 MiB a moment ago: plan for that, not the quiet second.
        assert berth_mod.planning_other_apps_mib() == 3000
        assert berth_mod.llamacpp_usable_mib(24.0) == 24 * 1024 - 3000 - berth_mod.LLAMACPP_FIT_MARGIN_MIB
    finally:
        berth_mod.read_gpu_telemetry = orig
    later = time.monotonic() + berth_mod.OTHER_APPS_PEAK_WINDOW_S + 1
    assert berth_mod.recent_other_apps_peak_mib(now=later) == 0

    berth_mod.reset_other_apps_history()
    assert berth_mod.gpu_other_apps_mib(gpu=_gpu(0, [], available=False)) == (0, [])
    assert berth_mod.recent_other_apps_peak_mib() == 0


def test_gpu_oom_error_detection():
    for msg in (
        NINFER_OOM,
        "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9120.00 MiB on device 0: cudaMalloc failed: out of memory",
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
        "Allocation on device 0 would exceed allowed memory. (out of memory)",
    ):
        assert is_gpu_oom_error(msg), msg
    for msg in ("Connection refused", "model file not found", "out of host memory while pinning experts", ""):
        assert not is_gpu_oom_error(msg), msg


def _llama_models(tmp_path: Path):
    from test_gguf_speculation import _write_gguf

    d = tmp_path / "muse-fit"
    d.mkdir()
    main = _write_gguf(d / "main.gguf", {"general.architecture": "muse-glimmer"}, [])
    _write_gguf(d / "dflash-main.gguf", {"general.architecture": "dflash", "dflash.block_size": 16}, [])
    mmproj = _write_gguf(d / "mmproj-bf16.gguf", {"general.architecture": "clip"}, [])
    return main, mmproj


def test_llamacpp_lets_fit_place_layers_and_steps_down_the_ladder(tmp_path):
    main, mmproj = _llama_models(tmp_path)
    llm = LLMConfig(model_path=str(main), mmproj_path=str(mmproj), cpu_embed=True, cpu_mmproj=False)
    orig = (berth_mod.llama_server_supports, berth_mod.gpu_other_apps_mib, berth_mod.llamacpp_needs_mib)
    try:
        berth_mod.llama_server_supports = lambda _bin, _tok: True
        berth_mod.gpu_other_apps_mib = lambda device_index=0, gpu=None: (2000, ["Discord 2000 MiB"])
        berth_mod.llamacpp_needs_mib = lambda llm, vram_gib=24.0, *, cpu_mmproj_override=None, candidate_drafts=None: 15000

        l0 = build_llama_server_command(llm, level=0)
        assert l0[l0.index("-ngl") + 1] == "auto"  # --fit re-checks free VRAM when it really starts
        assert "-ot" not in l0  # an override would make --fit abort and pin every layer on the GPU
        assert "--no-mmproj-offload" not in l0 and "-md" in l0 and "--fit-target" not in l0

        l1 = build_llama_server_command(llm, level=1)
        assert "--no-mmproj-offload" in l1 and "-md" in l1
        assert l1[l1.index("--fit-target") + 1] == "2048"

        l2 = build_llama_server_command(llm, level=2)
        assert "-md" not in l2 and "--no-mmproj-offload" in l2
        assert l2[l2.index("--spec-type") + 1] == "ngram-mod"  # n-gram drafting needs no VRAM
        assert l2[l2.index("--fit-target") + 1] == "3072"

        set_fit_level("llamacpp", 1)  # no explicit level: the current rung
        assert "--no-mmproj-offload" in build_llama_server_command(llm)

        # A build without --fit keeps the fixed layer count and the embedding override.
        berth_mod.llama_server_supports = lambda _bin, tok: tok != "--fit"
        old = build_llama_server_command(llm, level=0)
        assert old[old.index("-ngl") + 1] == "99" and "-ot" in old
    finally:
        berth_mod.llama_server_supports, berth_mod.gpu_other_apps_mib, berth_mod.llamacpp_needs_mib = orig


def test_ninfer_steps_down_the_ladder(tmp_path):
    import test_ninfer_engine as t

    model = t._qwen4_model(tmp_path)
    serve = t._fake_serve(tmp_path, t._ALL_FLAGS + " --expert-residency --embedding-residency")
    llm = LLMConfig(backend="ninfer", ninfer_serve_bin=str(serve), ninfer_model_path=str(model),
                    ninfer_prefix_cache_file="")
    orig = berth_mod.gpu_other_apps_mib
    try:
        berth_mod.gpu_other_apps_mib = lambda device_index=0, gpu=None: (1000, ["Discord 1000 MiB"])

        def flag(cmd: list[str], name: str) -> str:
            return cmd[cmd.index(name) + 1]

        l0 = build_ninfer_serve_command(llm, 24.0, level=0)
        assert flag(l0, "--expert-residency") == "device" and flag(l0, "--vision-residency") == "resident"
        assert flag(l0, "--kv-headroom-mib") == "1024" and "--embedding-residency" not in l0

        l1 = build_ninfer_serve_command(llm, 24.0, level=1)
        assert flag(l1, "--expert-residency") == "host" and flag(l1, "--vision-residency") == "overlay"
        assert flag(l1, "--kv-headroom-mib") == "2048"
        assert ninfer_needs_mib(llm, 24.0, level=1) == berth_mod.NINFER_HOST_EXPERTS_LEASE_MIB

        l2 = build_ninfer_serve_command(llm, 24.0, level=2)
        assert flag(l2, "--vision-residency") == "cpu" and flag(l2, "--embedding-residency") == "host"
        assert flag(l2, "--kv-headroom-mib") == "3072"
        assert "--spec" not in l2 or flag(l2, "--spec") == "none"

        # An explicit 'device' choice still yields on a fallback rung; 'disk' stays put.
        llm.ninfer_expert_residency = "device"
        assert flag(build_ninfer_serve_command(llm, 24.0, level=1), "--expert-residency") == "host"
        llm.ninfer_expert_residency = "disk"
        assert flag(build_ninfer_serve_command(llm, 24.0, level=1), "--expert-residency") == "disk"
    finally:
        berth_mod.gpu_other_apps_mib = orig


def test_degrade_steps_once_per_failure_and_settings_reset_it():
    async def _run():
        cfg = PipelineConfig()
        cfg.llm.backend = "ninfer"
        client = BerthClient(cfg)
        client.reload_llm_engine = AsyncMock(return_value={"ok": True})
        try:
            s1 = await client.degrade_llm_fit(NINFER_OOM)
            assert s1["level"] == 1 and "host memory" in s1["summary"]
            client.reload_llm_engine.assert_awaited_with(reset_fit=False)
            assert (await client.degrade_llm_fit("again"))["level"] == 2
            assert await client.degrade_llm_fit("still short") is None  # last rung: give up
            assert current_fit_level("ninfer") == 2

            # Past the TTL, a cold engine retries the full plan; a parked one keeps its plan.
            orig_ttl = berth_mod.FIT_LEVEL_TTL_S
            berth_mod.FIT_LEVEL_TTL_S = 0.0
            try:
                client._engine_lease_state = AsyncMock(return_value="parked")
                await client._maybe_restore_full_fit("ninfer", "keystone-ninfer", gateway=True)
                assert current_fit_level("ninfer") == 2
                client._engine_lease_state = AsyncMock(return_value="")
                await client._maybe_restore_full_fit("ninfer", "keystone-ninfer", gateway=True)
                assert current_fit_level("ninfer") == 0
            finally:
                berth_mod.FIT_LEVEL_TTL_S = orig_ttl
        finally:
            await client.close()

        # Applying LLM settings starts from the full plan again.
        set_fit_level("ninfer", 2)
        client2 = BerthClient(cfg)
        client2.stop_llm = AsyncMock(side_effect=RuntimeError("stop reached"))
        try:
            await client2.reload_llm_engine()
        except RuntimeError:
            pass
        finally:
            await client2.close()
        assert current_fit_level("ninfer") == 0

    asyncio.run(_run())


def _llm_client(attempts: list):
    """VisionLLMClient whose single attempts replay ``attempts`` (event lists or exceptions)."""
    cfg = PipelineConfig()
    berth = BerthClient(cfg)
    berth.degrade_llm_fit = AsyncMock(return_value={"level": 1, "summary": "experts in host memory"})
    client = VisionLLMClient(cfg.llm, berth)
    calls = {"n": 0}

    async def _once(*args, **kwargs):
        step = attempts[calls["n"]]
        calls["n"] += 1
        for ev in step[:-1]:
            yield ev
        if isinstance(step[-1], BaseException):
            raise step[-1]
        yield step[-1]

    client._stream_chat_once = _once  # type: ignore[method-assign]
    return client, berth, calls


async def _collect(client) -> list[dict]:
    return [ev async for ev in client.stream_chat(history=[], user_text="hi")]


def test_stream_chat_relaunches_on_a_lower_rung_after_gpu_oom():
    done = {"type": "done", "content": "ok"}
    client, berth, calls = _llm_client([
        [{"type": "status", "message": "Acquiring"}, RuntimeError(NINFER_OOM)],
        [{"type": "content_delta", "delta": "o"}, done],
    ])
    events = asyncio.run(_collect(client))
    assert calls["n"] == 2 and events[-1] == done
    assert any("retrying with experts in host memory" in e.get("message", "") for e in events)
    berth.degrade_llm_fit.assert_awaited_once()

    # Berth could not fit the lease (apps hold the card): same retry path.
    client, berth, calls = _llm_client([[GpuMemoryShortError("Berth cannot fit")], [done]])
    assert asyncio.run(_collect(client))[-1] == done and calls["n"] == 2


def test_stream_chat_does_not_retry_other_errors_or_after_output():
    for attempts in (
        [[RuntimeError("LLM backend HTTP 400: bad request")]],
        [[{"type": "content_delta", "delta": "x"}, RuntimeError(NINFER_OOM)]],
    ):
        client, berth, calls = _llm_client(attempts)
        try:
            asyncio.run(_collect(client))
            raise AssertionError("expected the error to propagate")
        except RuntimeError as exc:
            assert "expected" not in str(exc)
        assert calls["n"] == 1
        berth.degrade_llm_fit.assert_not_awaited()

    # On the last rung the original error surfaces.
    client, berth, calls = _llm_client([[RuntimeError(NINFER_OOM)]])
    berth.degrade_llm_fit = AsyncMock(return_value=None)
    try:
        asyncio.run(_collect(client))
        raise AssertionError("expected the OOM to propagate")
    except RuntimeError as exc:
        assert "ran out of GPU memory" in str(exc)
    assert calls["n"] == 1


def test_render_out_of_gpu_memory_is_requeued_under_the_same_prompt_id(tmp_path):
    from test_chat_and_jobs import _watchdog_fixture

    oom = {"type": "execution_error", "data": {
        "prompt_id": "pid_oom", "exception_type": "torch.OutOfMemoryError",
        "exception_message": "CUDA out of memory. Tried to allocate 1.50 GiB"}}

    async def _run():
        pipe, st, srv, broadcasts = _watchdog_fixture(tmp_path)
        srv.COMFY_OOM_RETRY_DELAY_S = 0.0
        pipe.requeue_workflow = AsyncMock(return_value="pid_oom")
        conv = st.create_conversation(title="OOM", h3_mode="T2VA")
        msg = st.add_message(conv["id"], "assistant", "prompt")
        st.create_job(prompt_id="pid_oom", conversation_id=conv["id"], message_id=msg["id"],
                      aspect_ratio="16:9", duration=5.0, mode="T2VA", attention_preset="h3_auto",
                      cache_preset="off", total_steps=6, workflow={"1": {"class_type": "KSampler", "inputs": {}}})
        try:
            for attempt in (1, 2):
                await srv.on_comfy_event({"type": "execution_start", "data": {"prompt_id": "pid_oom"}})
                await srv.on_comfy_event(oom)
                assert "pid_oom" in srv._comfy_requeue_pending
                # The watchdog leaves a job waiting to be requeued alone.
                pipe.comfy.get_queue_strict = AsyncMock(return_value={"queue_running": [], "queue_pending": []})
                await srv._watchdog_tick(now=1000.0 * attempt)
                await srv._watchdog_tick(now=1000.0 * attempt + srv.WATCHDOG_MISSING_S + 1)
                await asyncio.gather(*list(srv._bg_tasks))
                assert pipe.requeue_workflow.await_count == attempt
                assert pipe.requeue_workflow.await_args.kwargs == {"prompt_id": "pid_oom"}
                assert st.get_job_by_prompt_id("pid_oom")["status"] == "queued"
            # Out of retries: the error reaches the job.
            await srv.on_comfy_event(oom)
            job = st.get_job_by_prompt_id("pid_oom")
            assert job["status"] == "error" and "out of memory" in job["error"]
            assert pipe.requeue_workflow.await_count == 2

            # Stopped by the user while waiting: not queued again.
            st.create_job(prompt_id="pid_stop", conversation_id=conv["id"], message_id=msg["id"],
                          aspect_ratio="16:9", duration=5.0, mode="T2VA", attention_preset="h3_auto",
                          cache_preset="off", total_steps=6, workflow={"1": {}})
            srv.COMFY_OOM_RETRY_DELAY_S = 0.05
            await srv.on_comfy_event({"type": "execution_error", "data": {**oom["data"], "prompt_id": "pid_stop"}})
            st.update_job_by_prompt_id("pid_stop", status="cancelled")
            await asyncio.gather(*list(srv._bg_tasks))
            assert pipe.requeue_workflow.await_count == 2

            # Other errors fail the job at once.
            await srv.on_comfy_event({"type": "execution_error", "data": {
                "prompt_id": "pid_wd", "exception_message": "mat1 and mat2 shapes cannot be multiplied"}})
            assert st.get_job_by_prompt_id("pid_wd")["status"] == "error"
        finally:
            st.close()

    asyncio.run(_run())
