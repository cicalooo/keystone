from __future__ import annotations

import struct
import sys
from pathlib import Path

KEYSTONE_ROOT = Path(__file__).resolve().parents[1]
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))

from pipeline import berth as berth_mod  # noqa: E402
from pipeline.berth import build_llama_server_command  # noqa: E402
from pipeline.config import LLMConfig  # noqa: E402
from pipeline.gguf_meta import detect_speculation, read_gguf_header, speculation_args  # noqa: E402


def _s(text: str) -> bytes:
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def _write_gguf(path: Path, kv: dict, tensors: list[str]) -> Path:
    out = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kv)))
    for key, val in kv.items():
        out += _s(key)
        if isinstance(val, str):
            out += struct.pack("<I", 8) + _s(val)
        elif isinstance(val, list):  # string array (vocab-like, large to exercise skipping)
            out += struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(val))
            for item in val:
                out += _s(item)
        else:
            out += struct.pack("<I", 4) + struct.pack("<I", int(val))
    for name in tensors:
        out += _s(name) + struct.pack("<I", 2) + struct.pack("<QQ", 16, 16) + struct.pack("<I", 0) + struct.pack("<Q", 0)
    path.write_bytes(bytes(out))
    return path


def test_mtp_detected_from_metadata_tensors_and_filename(tmp_path):
    vocab = [f"tok{i}" for i in range(500)]
    meta = _write_gguf(tmp_path / "model-a.gguf",
                       {"general.architecture": "qwen35", "tokenizer.ggml.tokens": vocab, "qwen35.nextn_predict_layers": 1},
                       ["blk.0.attn_q.weight"])
    h = read_gguf_header(meta)
    assert h.arch == "qwen35" and h.metadata["tokenizer.ggml.tokens"] == "<array[500]>"
    info = detect_speculation(meta)
    assert info.has_mtp and info.source == "gguf" and info.mtp_layers == 1

    tensors_only = _write_gguf(tmp_path / "model-b.gguf", {"general.architecture": "glm4moe"},
                               ["blk.0.attn_q.weight", "blk.46.nextn.eh_proj.weight", "blk.46.nextn.enorm.weight"])
    assert detect_speculation(tensors_only).has_mtp

    plain = _write_gguf(tmp_path / "plain-mtp-looking.gguf", {"general.architecture": "qwen35"}, ["blk.0.attn_q.weight"])
    # header is authoritative: a readable GGUF without heads is not MTP whatever its name
    assert not detect_speculation(plain).has_mtp

    broken = tmp_path / "RVN-IQ4_XS-mtp.gguf"
    broken.write_bytes(b"GGUF\x03\x00")  # truncated: header unreadable -> filename fallback
    info = detect_speculation(broken)
    assert info.has_mtp and info.source == "filename"
    nope = tmp_path / "Glimmer-30B-Q4.gguf"
    nope.write_bytes(b"junk")
    assert not detect_speculation(nope).has_mtp


def test_speculation_args_modes_and_launch_command(tmp_path, monkeypatch=None):
    mtp = _write_gguf(tmp_path / "rvn.gguf", {"general.architecture": "qwen35", "qwen35.nextn_predict_layers": 1}, [])
    plain = _write_gguf(tmp_path / "glimmer.gguf", {"general.architecture": "muse-glimmer"}, [])
    assert speculation_args(mtp)[0] == ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    assert speculation_args(mtp, "auto", 2)[0][-1] == "2"
    assert speculation_args(plain)[0] == []
    assert speculation_args(plain, "mtp")[0] == []
    assert speculation_args(plain, "ngram")[0] == ["--spec-type", "ngram-mod"]
    assert speculation_args(mtp, "off")[0] == []

    orig = berth_mod.llama_server_supports
    try:
        berth_mod.llama_server_supports = lambda _bin, _tok: True
        cmd = build_llama_server_command(LLMConfig(model_path=str(mtp)))
        assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
        assert "--spec-type" not in build_llama_server_command(LLMConfig(model_path=str(plain)))
        # an old llama-server without draft-mtp must not get the flag (it would refuse to start)
        berth_mod.llama_server_supports = lambda _bin, _tok: False
        assert "--spec-type" not in build_llama_server_command(LLMConfig(model_path=str(mtp)))
    finally:
        berth_mod.llama_server_supports = orig
