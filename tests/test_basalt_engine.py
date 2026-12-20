from __future__ import annotations

import asyncio
import io
import json
import struct
import sys
import tomllib
from pathlib import Path

KEYSTONE_ROOT = Path(__file__).resolve().parents[1]
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))

from pipeline.basalt_meta import inspect_basalt  # noqa: E402
from pipeline.berth import (  # noqa: E402
    BerthClient,
    apply_basalt_settings,
    basalt_pack_refusal,
    build_basalt_serve_command,
    generate_berth_toml,
)
from pipeline.config import LLMConfig, ModelStoreConfig, PipelineConfig, discover_local_models  # noqa: E402
from pipeline.vision_llm import VisionLLMClient  # noqa: E402


def _pack(path: Path, meta: dict, sections: tuple[str, ...] = ()) -> Path:
    raw = json.dumps(meta).encode()
    names = [*sections, "meta"]
    offset = 64 + 128 * len(names)
    head = struct.pack("<8sIIQ", b"BASALTMF", 2, len(names), offset + len(raw)).ljust(64, b"\0")
    table = b"".join(
        (n.encode().ljust(64, b"\0") + struct.pack("<QQ", offset, len(raw) if n == "meta" else 0)).ljust(128, b"\0")
        for n in names
    )
    path.write_bytes(head + table + raw)
    return path


def _glimmer(d: Path) -> Path:
    return _pack(d / "Muse Glimmer.basalt", {
        "arch": "museglimmer", "checkpoint": {"vision": {"depth": 50}}, "drafter": {"dir": "x"},
        "gguf_kv": {"general.architecture": "museglimmer", "museglimmer.context_length": 1048576},
    }, ("gguf",))


def _qwen4(d: Path) -> Path:
    return _pack(d / "Qwen4.basalt", {
        "gguf_kv": {"general.architecture": "qwen4exp", "qwen4exp.expert_count": 256},
    }, ("mtp/dense", "vision/mmproj", "dflash2"))


def _fake_basalt(d: Path, known: str) -> Path:
    b = d / "basalt"
    b.write_text(
        "#!/bin/sh\n[ \"$1\" = --version ] && echo v9 && exit 0\n"
        "[ -n \"$CUDA_VISIBLE_DEVICES\" ] && exit 9\n"
        "[ \"$1\" = --model ] || { echo \"basalt: error: unknown argument: $1\" >&2; exit 2; }\n"
        f"echo \"basalt: error: {known}\" >&2\nexit 2\n"
    )
    b.chmod(0o755)
    return b


def test_pack_header(tmp_path):
    g, q = inspect_basalt(_glimmer(tmp_path)), inspect_basalt(_qwen4(tmp_path))
    assert (g.arch, g.context_length, g.moe, g.drafters) == ("museglimmer", 1048576, False, ("dflash2",))
    assert (q.arch, q.moe, q.drafters) == ("qwen4exp", True, ("dflash2", "mtp"))
    assert g.native_video and q.native_video
    (tmp_path / "bad.basalt").write_bytes(b"BASALTMF" + b"\xff" * 200)
    assert not inspect_basalt(tmp_path / "bad.basalt").readable
    assert not inspect_basalt(tmp_path / "missing.basalt").readable


def test_command_and_memory_fallback(tmp_path):
    llm = LLMConfig(backend="basalt", basalt_bin=str(_fake_basalt(tmp_path, "gpu")), basalt_model_path=str(_glimmer(tmp_path)))
    cmd = build_basalt_serve_command(llm, level=0)
    assert cmd[1:3] == ["serve", llm.basalt_model_path]
    assert cmd[cmd.index("--port") + 1] == "8083" and cmd[cmd.index("--alias") + 1] == "muse-glimmer"
    assert cmd[cmd.index("--vision") + 1] == "dynamic" and cmd[cmd.index("--max-running") + 1] == "1"
    # A larger reserve makes a dense pack refuse to start sooner, so it never gets one.
    assert "--spec" not in cmd and "--vram-reserve-mib" not in build_basalt_serve_command(llm, level=2)
    assert "--spec" in build_basalt_serve_command(llm, level=1)
    llm.basalt_model_path = str(_qwen4(tmp_path))
    cmd = build_basalt_serve_command(llm, level=1)
    assert cmd[cmd.index("--vram-reserve-mib") + 1] == "1724" and "--spec" not in cmd
    assert "--spec" in build_basalt_serve_command(llm, level=2)


def test_refusal_names_the_unsupported_architecture(tmp_path):
    pack = str(_glimmer(tmp_path))
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir(), new.mkdir()
    refused = LLMConfig(basalt_bin=str(_fake_basalt(old, "--model: architecture is 'museglimmer', no model adapter")))
    assert "architecture is 'museglimmer'" in basalt_pack_refusal(refused, pack)
    assert basalt_pack_refusal(LLMConfig(basalt_bin=str(_fake_basalt(new, "gpu: no GPU is visible"))), pack) == ""


def test_berth_toml_discovery_and_payload(tmp_path, monkeypatch):
    pack = _glimmer(tmp_path)
    cfg = PipelineConfig()
    cfg.llm = LLMConfig(backend="basalt", basalt_bin=str(_fake_basalt(tmp_path, "gpu")), ninfer_model_path="")
    apply_basalt_settings(cfg.llm, {"basalt_model_path": str(pack), "basalt_kv": "bogus", "basalt_context_length": 1})
    assert (cfg.llm.basalt_kv, cfg.llm.basalt_context_length) == ("int8", 2048)
    engines = {e["name"]: e for e in tomllib.loads(generate_berth_toml(cfg))["engine"]}
    assert engines["keystone-basalt"]["type"] == "openai"
    assert engines["keystone-basalt"]["serves"] == ["muse-glimmer"]
    client = BerthClient(cfg)
    assert client.active_llm_engine_name() == "keystone-basalt"
    assert client.build_active_llm_command()[1] == "serve"

    found = discover_local_models(
        tmp_path / "comfy", model_stores=ModelStoreConfig(comfy_model_dirs=[], llm_model_dirs=[str(tmp_path)]),
        llm_config=cfg.llm,
    )
    assert [i["path"] for i in found["basalt_items"]] == [str(pack)]

    vlm = VisionLLMClient(cfg.llm, client)
    payload = vlm.build_chat_payload([{"role": "user", "content": "hi"}], strict_answer=True)
    assert payload["model"] == "muse-glimmer" and payload["reasoning_effort"] == "high"
    assert not {"chat_template_kwargs", "post_thinking", "cache_prompt", "return_progress"} & set(payload)

    replies = [{"is_sleeping": True}, {"modalities": {"video": False}}, {"modalities": {"video": True}}]
    monkeypatch.setattr("pipeline.vision_llm.time.sleep", lambda _s: None)
    monkeypatch.setattr("pipeline.vision_llm.urllib.request.urlopen", lambda *a, **k: io.BytesIO(json.dumps(replies.pop(0)).encode()))
    assert not vlm._native_video()  # waits for the load, then believes the engine
    assert vlm._native_video()
    frames = [{"kind": "video", "transport": "glimmer_layout_v1_parts"}]
    assert "sampled frames" in vlm._video_warning(frames) and "2K context" in vlm._video_warning(frames)
    cfg.llm.basalt_context_length = 65536
    assert vlm._video_warning([{"kind": "video", "transport": "basalt_native_video_url"}]) == ""


def test_apply_keeps_the_running_llm_when_the_build_cannot_load_the_pack(tmp_path):
    from types import SimpleNamespace

    from server.app import StudioServer

    llm = LLMConfig(backend="ninfer", basalt_bin=str(_fake_basalt(tmp_path, "--model: architecture is 'museglimmer', no adapter")))
    server = SimpleNamespace(pipeline=SimpleNamespace(config=SimpleNamespace(llm=llm)))
    body = {"backend": "basalt", "basalt_model_path": str(_glimmer(tmp_path))}
    resp = asyncio.run(StudioServer._apply_llm_body(server, body))
    assert resp.status == 400 and "museglimmer" in resp.text
    assert llm.backend == "ninfer" and llm.basalt_model_path == ""
