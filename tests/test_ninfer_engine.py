from __future__ import annotations

import asyncio
import json
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

KEYSTONE_ROOT = Path(__file__).resolve().parents[1]
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))

from pipeline import berth as berth_mod  # noqa: E402
from pipeline.berth import (  # noqa: E402
    apply_ninfer_settings,
    build_ninfer_serve_command,
    validate_berth_toml,
    write_berth_toml,
)
from pipeline.config import LLMConfig, PipelineConfig, discover_local_models, ModelStoreConfig  # noqa: E402
from pipeline.ninfer_meta import (  # noqa: E402
    find_ngram_table,
    inspect_ninfer,
    ninfer_speculation_args,
    supported_ninfer_spec_modes,
)
from pipeline import vision_llm  # noqa: E402
from pipeline.vision_llm import VisionLLMClient, conversation_cache_key, ninfer_video_clip  # noqa: E402

_ALL_FLAGS = (
    "--spec none|mtp|dflash|dflash2|dspark|dspine --draft-tokens --adaptive-mtp --ngram-draft-tokens --lookup-ngram "
    "--draft-min-p --lm-head-draft --ngram-table --vision --vision-residency --vision-max-merged --video-fps "
    "--prefix-cache-file --model-suspend --prefill-chunk --stats-port --kv-dtype --host-cache-mib "
    "--fast-prefill-kernel --prefill-cublas --mlp-a8-decode --no-prefill-a8"
)


def _write_ninfer(path: Path, components: dict, bindings: dict | None = None, name: str = "") -> Path:
    toc = {"components": components, "objects": [], "bindings": bindings or {}, "uses": [],
           "metadata": {"name": name} if name else {}}
    raw = json.dumps(toc).encode()
    head = b"NINFER\x00\x03" + struct.pack("<Q", len(raw)) + b"\x00" * 16
    path.write_bytes(head + raw + b"\x00" * 64)
    return path


def _qwen4_model(d: Path) -> Path:
    comps = {
        "text": {"config": {"architectures": ["Qwen4ExpForCausalLM"], "model_type": "qwen4_exp_text",
                            "ngram_size": 3, "num_experts": 256, "num_experts_per_tok": 8}},
        "vision": {"config": {}}, "mtp": {"config": {}}, "dflash2": {"config": {}},
        "ngram": {"config": {"architectures": ["Qwen4ExpNgramTable"]}},
    }
    return _write_ninfer(d / "Qwen4-Heretic-IQ4_XS-Vision-MTP.ninfer", comps, {"text/embed": {}}, "qwen4-heretic")


def _qwen4_table(d: Path) -> Path:
    return _write_ninfer(d / "Qwen4-Engram-IQ4_NL.ninfer",
                         {"ngram": {"config": {"architectures": ["Qwen4ExpNgramTable"]}}},
                         {"ngram/table": {"object": "weight/000000"}})


def _qwen35_model(d: Path) -> Path:
    comps = {"text": {"config": {"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text"}},
             "vision": {"config": {}}, "mtp": {"config": {}}}
    return _write_ninfer(d / "Huihui-Qwen3.8-27B-abliterated.ninfer", comps, {"text/embed": {}})


def _glimmer_v4_model(d: Path) -> Path:
    """v4 container: a section table whose section 9 is the component JSON."""
    cfg = json.dumps({"components": {
        "text": {"config": {"architectures": ["MuseGlimmerForCausalLM"], "model_type": "muse_glimmer"}},
        "vision": {"config": {}}, "dflash2": {"config": {"block_size": 16}}}, "metadata": {"name": "Muse Glimmer"}}).encode()
    start = 16 + 2 * 24
    body = struct.pack("<IIII", 2, 0, 0, 0) + struct.pack("<IIQQ", 1, 1, start, 4)
    body += struct.pack("<IIQQ", 9, 1, start + 4, len(cfg)) + b"\x00abc" + cfg
    path = d / "Glimmer-v4.ninfer"
    path.write_bytes(b"NINFER\x00\x04" + struct.pack("<Q", len(body)) + b"\x00" * 16 + body + b"\x00" * 64)
    return path


def _fake_serve(d: Path, help_text: str = _ALL_FLAGS) -> Path:
    exe = d / "ninfer-serve"
    exe.write_text(f"#!/bin/sh\necho '{help_text}'\n")
    exe.chmod(0o755)
    return exe


def test_ninfer_header_components_ngram_pairing_and_filename_fallback(tmp_path):
    model, table = _qwen4_model(tmp_path), _qwen4_table(tmp_path)
    art = inspect_ninfer(model)
    assert art.readable and art.source == "header"
    assert art.family == "qwen4" and art.name == "qwen4-heretic"
    assert {"text", "vision", "mtp", "dflash2", "ngram"} <= set(art.components)
    assert art.names_ngram_table and not art.is_ngram_table
    assert inspect_ninfer(table).is_ngram_table
    assert find_ngram_table(model) == str(table)
    assert "n-gram table" in art.badges() and "DFlash2" in art.badges()

    junk = tmp_path / "Other-Qwen4-Vision-MTP.ninfer"
    junk.write_bytes(b"not a ninfer header at all" * 4)
    fb = inspect_ninfer(junk)
    assert fb.source == "filename" and fb.has("mtp") and fb.has("vision") and fb.family == "qwen4"


def test_ninfer_speculation_modes(tmp_path):
    q4 = inspect_ninfer(_qwen4_model(tmp_path))
    q35 = inspect_ninfer(_qwen35_model(tmp_path))

    args, rep = ninfer_speculation_args(q4, "auto")
    assert args == [] and "MTP" in rep["type"]  # engine's own MTP2 + context lookup
    assert ninfer_speculation_args(q4, "mtp")[0] == ["--spec", "mtp", "--draft-tokens", "2"]
    assert ninfer_speculation_args(q4, "dflash2")[0] == ["--spec", "dflash2", "--draft-tokens", "4", "--draft-min-p", "0.7"]
    assert "--ngram-draft-tokens" not in ninfer_speculation_args(q4, "dflash2", ngram_draft_tokens=8)[0]
    assert ninfer_speculation_args(q4, "auto", concurrency=4)[0][:2] == ["--spec", "mtp"]
    assert ninfer_speculation_args(q4, "auto", expert_residency="host")[1]["type"] == "auto (DFlash2 ×4)"
    assert ninfer_speculation_args(q4, "lookup")[0] == ["--lookup-ngram", "8"]
    assert ninfer_speculation_args(q4, "off")[0] == ["--spec", "none"]
    args, rep = ninfer_speculation_args(q4, "dspark")
    assert args == [] and "no dspark" in rep["detail"]
    assert ninfer_speculation_args(q4, "dspine")[0] == []  # no drafter given

    sup = supported_ninfer_spec_modes(q4, expert_residency="host")
    by_m = {m["mode"]: m for m in sup["supported"]}
    assert by_m["dflash2"]["available"] and by_m["dflash2"]["recommended"]
    assert by_m["mtp"]["available"] and not by_m["dspark"]["available"]
    assert by_m["auto"]["label"] == "auto (DFlash2 ×4)"

    args, _ = ninfer_speculation_args(q35, "auto")
    assert args[:4] == ["--spec", "mtp", "--draft-tokens", "4"] and "--adaptive-mtp" in args
    args, _ = ninfer_speculation_args(q35, "mtp", draft_tokens=3, ngram_draft_tokens=99, lookup_ngram=8)
    assert args == ["--spec", "mtp", "--draft-tokens", "3", "--ngram-draft-tokens", "63", "--lookup-ngram", "8"]


def test_glimmer_v4_only_gets_flags_the_engine_accepts(tmp_path):
    model = _glimmer_v4_model(tmp_path)
    art = inspect_ninfer(model)
    assert art.source == "header" and art.family == "muse-glimmer" and art.name == "Muse Glimmer"
    assert art.components == ("dflash2", "text", "vision")
    assert ninfer_speculation_args(art, "lookup")[0] == ["--spec", "none", "--lookup-ngram", "8"]
    serve = _fake_serve(tmp_path, _ALL_FLAGS + " --embedding-residency --nvfp4-w4a8-int")
    for residency in ("auto", "overlay", "cpu"):
        llm = LLMConfig(backend="ninfer", ninfer_serve_bin=str(serve), ninfer_model_path=str(model),
                        ninfer_prefix_cache_file=str(tmp_path / "prefix.cache"), ninfer_vision_residency=residency, ninfer_ngram_draft_tokens=8)
        for level in (0, 1, 2):
            cmd = build_ninfer_serve_command(llm, 24.0, level=level)
            assert cmd[cmd.index("--vision-residency") + 1] == "resident"
            assert "--nvfp4-w4a8-int" in cmd
            i = cmd.index("--spec")
            if level == 2:
                assert cmd[i + 1] == "none" and "--lookup-ngram" not in cmd
            else:
                assert cmd[i:i + 8] == ["--spec", "dflash2", "--draft-tokens", "4", "--draft-min-p", "0.7", "--lookup-ngram", "8"]
            assert not {"--lm-head-draft", "--ngram-draft-tokens", "--embedding-residency", "--model-suspend",
                        "--prefix-cache-file"} & set(cmd)


def test_ninfer_command_flag_detection_and_berth_toml(tmp_path):
    # Residency/lease decisions read live NVML; pin a typical desktop so the test does not
    # depend on what else holds VRAM on the machine running it.
    orig_other = berth_mod.gpu_other_apps_mib
    berth_mod.gpu_other_apps_mib = lambda device_index=0, gpu=None: (900, ["Discord 900 MiB"])
    try:
        _ninfer_command_flag_detection_and_berth_toml(tmp_path)
    finally:
        berth_mod.gpu_other_apps_mib = orig_other


def _ninfer_command_flag_detection_and_berth_toml(tmp_path):
    model, table = _qwen4_model(tmp_path), _qwen4_table(tmp_path)
    llm = LLMConfig(backend="ninfer", ninfer_serve_bin=str(_fake_serve(tmp_path)), ninfer_model_path=str(model),
                    ninfer_prefix_cache_file=str(tmp_path / "cache" / "prefix.cache"), video_fps=3.0)
    cmd = build_ninfer_serve_command(llm)
    assert cmd[1] == str(model)
    assert cmd[cmd.index("--ngram-table") + 1] == str(table)
    assert "--vision" in cmd and cmd[cmd.index("--video-fps") + 1] == "3"
    assert cmd[cmd.index("--port") + 1] == "8082"
    assert "--spec" not in cmd  # Qwen4 auto = the engine's own drafting
    assert "--model-suspend" not in cmd  # Qwen4 refuses it
    assert "--request-log-jsonl" not in cmd
    assert (tmp_path / "cache").is_dir()

    # Qwen3.5-family: adaptive MTP + suspend + speed kernels; an old binary without the flags drops them.
    llm.ninfer_model_path = str(_qwen35_model(tmp_path))
    llm.ninfer_model_id = ""
    llm.ninfer_no_prefill_a8 = True
    cmd = build_ninfer_serve_command(llm)
    assert "--model-suspend" in cmd and "--adaptive-mtp" in cmd
    assert "--fast-prefill-kernel" in cmd and "--prefill-cublas" in cmd and "--no-prefill-a8" in cmd
    assert cmd[cmd.index("--vision-residency") + 1] == "resident"
    assert cmd[cmd.index("--prefill-chunk") + 1] == "2048"
    old_dir = tmp_path / "old"
    old_dir.mkdir()
    berth_mod._HELP_CACHE.clear()
    llm.ninfer_serve_bin = str(_fake_serve(old_dir, "--spec --draft-tokens --vision"))
    cmd = build_ninfer_serve_command(llm)
    assert "--model-suspend" not in cmd and "--adaptive-mtp" not in cmd and "--video-fps" not in cmd
    assert "--prefix-cache-file" not in cmd and "--fast-prefill-kernel" not in cmd and "--prefill-cublas" not in cmd and "--no-prefill-a8" not in cmd

    # Berth entry: ninfer type, park hook = suspend/resume for suspendable models.
    berth_mod._HELP_CACHE.clear()
    cfg = PipelineConfig(state_dir=str(tmp_path))
    cfg.comfy.extra_model_paths_file = str(tmp_path / "extra.yaml")
    cfg.llm = LLMConfig(backend="ninfer", ninfer_serve_bin=str(_fake_serve(tmp_path)),
                        ninfer_model_path=llm.ninfer_model_path,
                        ninfer_prefix_cache_file=str(tmp_path / "prefix.cache"))
    txt = write_berth_toml(cfg, tmp_path / "berth.toml").read_text(encoding="utf-8")
    assert 'type = "ninfer"' in txt and 'name = "keystone-ninfer"' in txt
    assert 'park = "hook"' in txt and "/suspend" in txt and "/resume" in txt
    assert 'serves = ["huihui-qwen3.8-27b-abliterated"]' in txt
    ok, out = validate_berth_toml(cfg.berth.berth_bin, tmp_path / "berth.toml")
    assert ok, f"Berth strict check failed: {out}"


def test_ninfer_payload_native_video_and_apply_settings(tmp_path):
    llm = LLMConfig(backend="ninfer", reasoning_strength="medium")
    vc = VisionLLMClient(config=llm, berth=None)  # type: ignore[arg-type]
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    p = vc.build_chat_payload(msgs)
    assert p["reasoning_effort"] == "medium" and "chat_template_kwargs" not in p
    assert p["return_progress"] is True
    assert p["prompt_cache_key"] == conversation_cache_key(msgs + [{"role": "user", "content": "later turn"}])
    assert p["model"] == "keystone-ninfer"

    llm.backend = "llamacpp"
    assert "reasoning_effort" not in vc.build_chat_payload(msgs)

    body = {"ninfer_spec": "bogus", "ninfer_draft_tokens": 99, "ninfer_kv_dtype": "k8v4",
            "ninfer_ngram_draft_tokens": -5, "ninfer_suspend": False, "ninfer_context_length": 10}
    apply_ninfer_settings(llm, body)
    assert llm.ninfer_spec == "auto" and llm.ninfer_draft_tokens == 15 and llm.ninfer_kv_dtype == "k8v4"
    assert llm.ninfer_ngram_draft_tokens == -1 and llm.ninfer_suspend is False and llm.ninfer_context_length == 2048


def test_ninfer_discovery_lists_models_and_tables(tmp_path):
    d = tmp_path / "llm"
    d.mkdir()
    _qwen4_model(d)
    _qwen4_table(d)
    disc = discover_local_models(tmp_path / "comfy", model_stores=ModelStoreConfig(
        comfy_model_dirs=[], llm_model_dirs=[str(d)]))
    assert [i["name"] for i in disc["ninfer_items"]] == ["Qwen4-Heretic-IQ4_XS-Vision-MTP.ninfer"]
    assert [i["name"] for i in disc["ninfer_ngram_tables"]] == ["Qwen4-Engram-IQ4_NL.ninfer"]
    assert "vision" in disc["ninfer_items"][0]["components"]


def test_ninfer_503_loading_is_retried_then_streams(tmp_path):
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    calls = {"n": 0}

    async def chat(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return web.json_response({"error": {"code": "model_loading", "message": "The model is still loading."}},
                                     status=503, headers={"Retry-After": "2"})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for obj in (
            {"prompt_progress": {"total": 100, "cache": 40, "processed": 100, "time_ms": 3}},
            {"choices": [{"delta": {"content": "hello"}}]},
            {"choices": [], "usage": {"completion_tokens": 1, "prompt_tokens": 100},
             "timings": {"predicted_per_second": 150.0, "draft_n": 10, "draft_n_accepted": 8}},
        ):
            await resp.write(f"data: {json.dumps(obj)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        return resp

    class _Berth:
        def __init__(self, url):
            self.url = url

        async def acquire_llm_turn(self):
            return {"mode": "local_fallback", "backend": "ninfer", "engine": "keystone-ninfer",
                    "base_url": f"{self.url}/v1", "headers": {}}

        def __getattr__(self, name):
            async def _noop(*a, **k):
                return {}
            return _noop

    async def _run():
        app = web.Application()
        app.router.add_post("/v1/chat/completions", chat)
        server = TestServer(app)
        await server.start_server()
        try:
            llm = LLMConfig(backend="ninfer")
            vc = VisionLLMClient(config=llm, berth=_Berth(str(server.make_url("")).rstrip("/")))  # type: ignore[arg-type]
            orig_sleep = asyncio.sleep
            asyncio.sleep = lambda *_a, **_k: orig_sleep(0)  # type: ignore[assignment]
            try:
                events = [e async for e in vc.stream_chat([], "describe")]
            finally:
                asyncio.sleep = orig_sleep  # type: ignore[assignment]
        finally:
            await server.close()
        return events

    events = asyncio.run(_run())
    msgs = [e.get("message", "") for e in events if e.get("type") == "status"]
    assert any("loading the model" in m for m in msgs)
    assert any("Reading prompt 100/100" in m and "40 cached" in m for m in msgs)
    assert "".join(e.get("delta", "") for e in events if e.get("type") == "content_delta") == "hello"
    assert calls["n"] == 2


def test_ninfer_expert_residency_and_lease_fit_the_card(tmp_path):
    from pipeline.berth import ninfer_expert_residency, ninfer_needs_mib, ninfer_usable_mib

    orig_other = berth_mod.gpu_other_apps_mib
    berth_mod.gpu_other_apps_mib = lambda device_index=0, gpu=None: (1707, ["Discord 791 MiB"])  # measured desktop
    try:
        _residency_checks(tmp_path, ninfer_expert_residency, ninfer_needs_mib, ninfer_usable_mib)
    finally:
        berth_mod.gpu_other_apps_mib = orig_other


def _residency_checks(tmp_path, ninfer_expert_residency, ninfer_needs_mib, ninfer_usable_mib):
    model = _qwen4_model(tmp_path)
    with open(model, "r+b") as f:  # sparse 20.4 GiB file, like the Qwen4 IQ4_XS artifact
        f.truncate(int(20.45 * 1024 ** 3))
    llm = LLMConfig(backend="ninfer", ninfer_serve_bin=str(_fake_serve(tmp_path, _ALL_FLAGS + " --expert-residency")),
                    ninfer_model_path=str(model))
    usable = ninfer_usable_mib(24.0)
    assert usable == 24 * 1024 - 1707 - berth_mod.NINFER_FIT_MARGIN_MIB
    assert ninfer_expert_residency(llm, 24.0) == "host"  # does not fit beside the desktop apps
    assert ninfer_needs_mib(llm, 24.0) == berth_mod.NINFER_HOST_EXPERTS_LEASE_MIB < 21000
    berth_mod._HELP_CACHE.clear()
    cmd = build_ninfer_serve_command(llm, 24.0)
    assert cmd[cmd.index("--expert-residency") + 1] == "host"
    assert ninfer_expert_residency(llm, 48.0) == "device"  # a bigger card keeps experts on the GPU
    llm.ninfer_expert_residency = "device"
    want = int(20.45 * 1024) + berth_mod.NINFER_RUNTIME_OVERHEAD_MIB
    assert ninfer_expert_residency(llm, 24.0) == "device" and abs(ninfer_needs_mib(llm, 24.0) - want) <= 1

    dense = LLMConfig(backend="ninfer", ninfer_model_path=str(_qwen35_model(tmp_path)))
    assert ninfer_expert_residency(dense, 24.0) == ""  # no experts: flag not passed


def test_engine_lease_wait_reason_reads_berth_engine_log(tmp_path):
    import os
    import time

    from pipeline.berth import BerthClient

    home = os.environ.get("HOME")
    os.environ["HOME"] = str(tmp_path)
    try:
        log_dir = tmp_path / ".local" / "state" / "berth" / "engines"
        log_dir.mkdir(parents=True)
        log = log_dir / "keystone-ninfer.log"
        since = time.time() - 1
        log.write_text("old line\nberth: waiting: next in line: needs 22016 MiB; at most 21906 MiB can be freed\n")
        client = BerthClient.__new__(BerthClient)
        assert "can be freed" in client.engine_lease_wait_reason("keystone-ninfer", since)
        log.write_text(log.read_text() + "berth: granted\nninfer listening\n")
        assert client.engine_lease_wait_reason("keystone-ninfer", since) == ""
        assert client.engine_lease_wait_reason("keystone-ninfer", time.time() + 60) == ""  # stale log
        assert client.engine_lease_wait_reason("missing-engine", since) == ""
    finally:
        os.environ["HOME"] = home or ""


def _ninfer_merged_tokens(frames: int, w: int, h: int, limit: int) -> int:
    """ninfer's smart_resize_video: budgets for the frames it sampled, then pads an odd count to even."""
    padded, cap = (frames + 1) // 2 * 2, limit * 2048
    gw, gh = round(w / 32) * 32, round(h / 32) * 32
    if padded * gw * gh > cap:
        beta = math.sqrt(frames * w * h / cap)
        gw, gh = (max(32, math.floor(v / beta / 32) * 32) for v in (w, h))
    return padded * gw * gh // 2048


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")
@pytest.mark.parametrize("size,seconds", [("1024x576", 7.5), ("576x1024", 11.5), ("1920x1080", 3), ("640x360", 20)])
def test_video_clip_fits_the_merged_token_limit(tmp_path, monkeypatch, size, seconds):
    assert _ninfer_merged_tokens(15, 1024, 576, 4096) > 4096  # what ninfer refused
    monkeypatch.setattr(vision_llm, "_NINFER_VIDEO_CACHE", tmp_path / "cache")
    src = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=24:d={seconds}",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(src)], check=True)
    w, h, _, dur = vision_llm._probe_video(ninfer_video_clip(src, max_merged=4096))
    assert dur == pytest.approx(min(seconds, 15), abs=0.3)  # no more than H3 reads of a reference
    sw, sh = map(int, size.split("x"))
    assert w % 32 == h % 32 == 0 and abs(w / h / (sw / sh) - 1) < 0.15
    for frames in range(4, math.ceil(dur * 2) + 1):
        assert _ninfer_merged_tokens(frames, w, h, 4096) <= 4096


def test_video_limit_and_context_warning():
    vlm = VisionLLMClient(LLMConfig(backend="ninfer", ninfer_model_path="/x/Qwen4.ninfer", ninfer_context_length=32768), None)
    video, image = [{"kind": "video"}], [{"kind": "image"}]
    assert vlm._clip_max_merged() == 4096
    assert "32K" in vlm._video_warning(video) and not vlm._video_warning(image)
    vlm.config.ninfer_context_length = 65536
    assert not vlm._video_warning(video)
    vlm.config.backend = "basalt"
    assert vlm._clip_max_merged() == 0
