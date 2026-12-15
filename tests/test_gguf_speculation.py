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
from pipeline.gguf_meta import (  # noqa: E402
    detect_speculation,
    find_best_draft,
    find_companion_draft,
    inspect_draft_gguf,
    inspect_gguf_model,
    is_draft_gguf,
    read_gguf_header,
    speculation_args,
    supported_llamacpp_spec_modes,
)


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


def test_mtp_sidecar_detected_as_draft_mtp(tmp_path):
    sidecar = _write_gguf(
        tmp_path / "Qwen3.5-9B-MTP-sidecar-Q8_0.gguf",
        {"general.architecture": "qwen35", "qwen35.block_count": 33, "qwen35.nextn_predict_layers": 1},
        ["token_embd.weight", "output.weight", "output_norm.weight",
         "blk.32.nextn.eh_proj.weight", "blk.32.nextn.enorm.weight", "blk.32.nextn.shared_head_norm.weight"],
    )
    info = inspect_draft_gguf(sidecar)
    assert info is not None and info.spec_type == "draft-mtp" and info.default_n_max == 3
    assert info.embedding_length == 0  # test GGUF carries no embedding_length KV
    model = _write_gguf(tmp_path / "main.gguf",
                        {"general.architecture": "qwen35", "qwen35.block_count": 33},
                        ["blk.0.attn_q.weight"])
    args, rep = speculation_args(model, "auto", 3, sidecar)
    assert args == ["--spec-type", "draft-mtp", "-md", str(sidecar), "--spec-draft-n-max", "3"]
    assert rep["type"] == "draft-mtp"
    # A full model with in-model MTP tensors is a target, not a sidecar draft
    full = _write_gguf(
        tmp_path / "full-mtp.gguf",
        {"general.architecture": "qwen35", "qwen35.block_count": 33, "qwen35.nextn_predict_layers": 1},
        ["blk.0.attn_q.weight", "blk.32.nextn.eh_proj.weight"],
    )
    assert inspect_draft_gguf(full) is None


def test_speculation_args_modes_and_launch_command(tmp_path, monkeypatch=None):
    mtp = _write_gguf(tmp_path / "rvn.gguf", {"general.architecture": "qwen35", "qwen35.nextn_predict_layers": 1}, [])
    plain = _write_gguf(tmp_path / "glimmer.gguf", {"general.architecture": "muse-glimmer"}, [])
    assert speculation_args(mtp)[0] == ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    assert speculation_args(mtp, "auto", 2)[0][-1] == "2"
    # Auto favors speculation: models without neural drafters fall back to lossless ngram-mod
    assert speculation_args(plain)[0] == ["--spec-type", "ngram-mod"]
    assert speculation_args(plain, "mtp")[0] == []
    assert speculation_args(plain, "ngram")[0] == ["--spec-type", "ngram-mod"]
    assert speculation_args(mtp, "off")[0] == []
    assert speculation_args(plain, "off")[0] == []

    orig = berth_mod.llama_server_supports
    try:
        berth_mod.llama_server_supports = lambda _bin, _tok: True
        cmd = build_llama_server_command(LLMConfig(model_path=str(mtp)))
        assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
        cmd_plain = build_llama_server_command(LLMConfig(model_path=str(plain)))
        assert cmd_plain[cmd_plain.index("--spec-type") + 1] == "ngram-mod"
        assert "--spec-type" not in build_llama_server_command(LLMConfig(model_path=str(plain), speculation="off"))
        # an old llama-server without draft-mtp/ngram-mod must not get the flag (it would refuse to start)
        berth_mod.llama_server_supports = lambda _bin, _tok: False
        assert "--spec-type" not in build_llama_server_command(LLMConfig(model_path=str(mtp)))
    finally:
        berth_mod.llama_server_supports = orig


def test_dflash_draft_detection_and_companion_pairing(tmp_path):
    model_dir = tmp_path / "muse-glimmer"
    model_dir.mkdir()
    main = _write_gguf(
        model_dir / "Muse-Glimmer-30B-Heretic-IQ4_XS.gguf",
        {"general.architecture": "muse-glimmer"},
        ["blk.0.attn_q.weight"],
    )
    dflash = _write_gguf(
        model_dir / "dflash-Muse-Glimmer-30B-Q4_K_M.gguf",
        {"general.architecture": "dflash", "dflash.block_size": 16},
        ["fc.weight", "blk.0.attn_q.weight"],
    )
    dflash2 = _write_gguf(
        tmp_path / "dflash2-test.gguf",
        {"general.architecture": "dflash", "dflash.block_size": 5, "dflash.conv_kernel_size": 3},
        ["selector_hidden.weight"],
    )
    dspark = _write_gguf(
        tmp_path / "dspark-test.gguf",
        {"general.architecture": "dflash", "dflash.block_size": 5, "dflash.has_markov_context": 1},
        ["markov_ctx_norm.weight"],
    )
    broken_dflash = tmp_path / "dflash-broken.gguf"
    broken_dflash.write_bytes(b"GGUF\x03\x00")

    d1 = inspect_draft_gguf(dflash)
    assert d1 is not None and d1.spec_type == "draft-dflash" and d1.block_size == 16 and d1.default_n_max == 15
    assert is_draft_gguf(dflash) and not is_draft_gguf(main)
    assert inspect_draft_gguf(dflash2).spec_type == "draft-dflash2"
    assert inspect_draft_gguf(dspark).spec_type == "draft-dspark"
    assert inspect_draft_gguf(broken_dflash).spec_type == "draft-dflash"

    assert find_companion_draft(main) == str(dflash.resolve())

    args, rep = speculation_args(main, "auto")
    assert args == ["--spec-type", "draft-dflash", "-md", str(dflash.resolve()), "--spec-draft-n-max", "15"]
    assert rep["type"] == "draft-dflash" and rep["draft_n_max"] == 15

    # Explicit draft overrides companion
    args_exp, rep_exp = speculation_args(main, "auto", 0, dflash2)
    assert args_exp == ["--spec-type", "draft-dflash2", "-md", str(dflash2), "--spec-draft-n-max", "4"]
    assert rep_exp["type"] == "draft-dflash2"

    # Forced dflash without any drafter turns speculation off
    lone_dir = tmp_path / "lone_dir"
    lone_dir.mkdir()
    lone = _write_gguf(lone_dir / "lone.gguf", {"general.architecture": "muse-glimmer"}, [])
    assert speculation_args(lone, "dflash")[0] == []

    orig = berth_mod.llama_server_supports
    try:
        berth_mod.llama_server_supports = lambda _bin, _tok: True
        cmd = build_llama_server_command(LLMConfig(model_path=str(main)))
        assert cmd[cmd.index("--spec-type") + 1] == "draft-dflash"
        assert cmd[cmd.index("-md") + 1] == str(dflash.resolve())
        assert cmd[cmd.index("--spec-draft-n-max") + 1] == "15"
        berth_mod.llama_server_supports = lambda _bin, _tok: False
        assert "--spec-type" not in build_llama_server_command(LLMConfig(model_path=str(main)))
    finally:
        berth_mod.llama_server_supports = orig


def test_llamacpp_auto_fit_cpu_mmproj_and_draft_kv(tmp_path):
    model_dir = tmp_path / "muse-fit"
    model_dir.mkdir()
    main = _write_gguf(model_dir / "main.gguf", {"general.architecture": "muse-glimmer"}, [])
    dflash = _write_gguf(model_dir / "dflash-main.gguf", {"general.architecture": "dflash", "dflash.block_size": 16}, [])
    mmproj = _write_gguf(model_dir / "mmproj-bf16.gguf", {"general.architecture": "clip"}, [])

    orig_sup = berth_mod.llama_server_supports
    orig_apps = berth_mod.gpu_other_apps_mib
    orig_needs = berth_mod.llamacpp_needs_mib
    try:
        berth_mod.llama_server_supports = lambda _bin, _tok: True
        berth_mod.gpu_other_apps_mib = lambda device_index=0, gpu=None: (3200, ["Discord 3200 MiB"])  # usable_mib(24.0) = 19328

        # 1. Plenty of headroom -> GPU mmproj, -ngl auto (--fit finds it all fits), -ctkd/-ctvd present
        berth_mod.llamacpp_needs_mib = lambda llm, vram_gib=24.0, *, cpu_mmproj_override=None, candidate_drafts=None: 15000
        cmd_ok = build_llama_server_command(LLMConfig(model_path=str(main), mmproj_path=str(mmproj), kv_cache_type="q8_0"))
        assert cmd_ok[cmd_ok.index("-ngl") + 1] == "auto"
        assert cmd_ok[cmd_ok.index("-ngld") + 1] == "99" and "--fit-target" not in cmd_ok
        assert "--no-mmproj-offload" not in cmd_ok
        assert cmd_ok[cmd_ok.index("-ctkd") + 1] == "q8_0"
        assert cmd_ok[cmd_ok.index("-ctvd") + 1] == "q8_0"

        # 2. GPU mmproj exceeds usable_mib, CPU mmproj fits -> auto --no-mmproj-offload
        def _needs_split(llm, vram_gib=24.0, *, cpu_mmproj_override=None, candidate_drafts=None):
            cpu_mm = berth_mod.llamacpp_effective_cpu_mmproj(llm, vram_gib) if cpu_mmproj_override is None else cpu_mmproj_override
            return 17500 if cpu_mm else 21000

        berth_mod.llamacpp_needs_mib = _needs_split
        cmd_cpu_mm = build_llama_server_command(LLMConfig(model_path=str(main), mmproj_path=str(mmproj), cpu_mmproj=False))
        assert cmd_cpu_mm[cmd_cpu_mm.index("-ngl") + 1] == "auto"
        assert "--no-mmproj-offload" in cmd_cpu_mm

        # 3. Even without GPU mmproj, main+draft exceeds usable_mib -> -ngl auto + --fit-target
        berth_mod.llamacpp_needs_mib = lambda llm, vram_gib=24.0, *, cpu_mmproj_override=None, candidate_drafts=None: 22000
        cmd_fit = build_llama_server_command(LLMConfig(model_path=str(main), mmproj_path=str(mmproj), cpu_mmproj=False))
        assert cmd_fit[cmd_fit.index("-ngl") + 1] == "auto"
        assert "--no-mmproj-offload" in cmd_fit
        assert "--fit-target" in cmd_fit
        assert "-md" in cmd_fit and str(dflash.resolve()) in cmd_fit
    finally:
        berth_mod.llama_server_supports = orig_sup
        berth_mod.gpu_other_apps_mib = orig_apps
        berth_mod.llamacpp_needs_mib = orig_needs


def test_dflash2_priority_cross_subdir_pairing_and_speed_flags(tmp_path):
    assert berth_mod.LLAMACPP_FIT_MARGIN_MIB == 1024

    # Mid-filename DFlash2 and Eagle3 fallbacks
    broken_df2 = tmp_path / "Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf"
    broken_df2.write_bytes(b"GGUF\x03\x00")
    assert inspect_draft_gguf(broken_df2).spec_type == "draft-dflash2"

    eagle = _write_gguf(
        tmp_path / "model-eagle3.gguf",
        {"general.architecture": "eagle3", "eagle3.embedding_length": 6656},
        [],
    )
    assert inspect_draft_gguf(eagle).spec_type == "draft-eagle3"

    # Cross-subdir compatible pairing + embedding mismatch rejection
    dir_a = tmp_path / "Glimmer Abliterix"
    dir_b = tmp_path / "GlimmerHeretic"
    dir_c = tmp_path / "QwenOther"
    dir_a.mkdir()
    dir_b.mkdir()
    dir_c.mkdir()

    df2_a = _write_gguf(
        dir_a / "Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf",
        {
            "general.architecture": "dflash",
            "general.name": "Muse-Glimmer-30B-DFlash2",
            "dflash.block_size": 16,
            "dflash.conv_kernel_size": 2,
            "dflash.embedding_length": 6656,
        },
        ["selector_hidden.weight"],
    )
    heretic = _write_gguf(
        dir_b / "Muse-Glimmer-30B-Heretic.gguf",
        {"general.architecture": "muse-glimmer", "muse-glimmer.embedding_length": 6656},
        [],
    )
    qwen_other = _write_gguf(
        dir_c / "Qwen-Other.gguf",
        {"general.architecture": "qwen35", "qwen35.embedding_length": 5120},
        [],
    )

    best_p, scope = find_best_draft(heretic, candidate_drafts=[df2_a])
    assert best_p == str(df2_a) and scope == "compatible_arch"
    assert find_best_draft(qwen_other, candidate_drafts=[df2_a]) == ("", "")

    # Binary fallback: if binary lacks draft-dflash2, auto falls back to draft-dflash
    args_fb, rep_fb = speculation_args(heretic, "auto", candidate_drafts=[df2_a], binary_spec_types={"draft-dflash", "ngram-mod"})
    assert rep_fb["type"] == "draft-dflash" and args_fb[1] == "draft-dflash"

    # Supported modes report
    sup = supported_llamacpp_spec_modes(heretic, candidate_drafts=[df2_a], binary_spec_types={"draft-dflash2", "ngram-mod"})
    by_mode = {m["mode"]: m for m in sup["supported"]}
    assert by_mode["dflash2"]["available"] is True and by_mode["dflash2"]["recommended"] is True
    assert by_mode["mtp"]["available"] is False
    assert by_mode["ngram-mod"]["available"] is True

    # Speed flags in build_llama_server_command
    orig_sup = berth_mod.llama_server_supports
    orig_apps = berth_mod.gpu_other_apps_mib
    orig_needs = berth_mod.llamacpp_needs_mib
    try:
        berth_mod.llama_server_supports = lambda _bin, _tok: True
        berth_mod.gpu_other_apps_mib = lambda device_index=0, gpu=None: (1000, [])
        berth_mod.llamacpp_needs_mib = lambda llm, vram_gib=24.0, *, cpu_mmproj_override=None, candidate_drafts=None: 15000
        cmd = build_llama_server_command(LLMConfig(model_path=str(heretic), cache_reuse=256), candidate_drafts=[str(df2_a)])
        assert cmd[cmd.index("--cache-reuse") + 1] == "256"
        assert cmd[cmd.index("-ngld") + 1] == "99"
        assert cmd[cmd.index("--spec-draft-n-ubatch") + 1] == "256"
        assert cmd[cmd.index("--spec-type") + 1] == "draft-dflash2"
    finally:
        berth_mod.llama_server_supports = orig_sup
        berth_mod.gpu_other_apps_mib = orig_apps
        berth_mod.llamacpp_needs_mib = orig_needs

    # The VRAM budget sees the same drafter the launch loads (a cross-folder drafter the
    # budget missed would make a "fits" decision that OOMs), and none when the build lacks it.
    orig_help = berth_mod._binary_help_text
    try:
        berth_mod._binary_help_text = lambda _b: "--spec-type none,draft-dflash2,ngram-mod --fit"
        llm = LLMConfig(model_path=str(heretic))
        assert berth_mod._active_llamacpp_draft_path(llm, candidate_drafts=[str(df2_a)]) == str(df2_a)
        assert berth_mod._active_llamacpp_draft_path(llm) == ""
        berth_mod._binary_help_text = lambda _b: "--spec-type none,draft-mtp,ngram-mod --fit"
        assert berth_mod._active_llamacpp_draft_path(llm, candidate_drafts=[str(df2_a)]) == ""
    finally:
        berth_mod._binary_help_text = orig_help


def test_split_gguf_metadata_and_parent_dir_pairing(tmp_path):
    repo = tmp_path / "Qwen4-35B-A3B-Unbound"
    quant = repo / "IQ3_S"
    quant.mkdir(parents=True)
    s1 = _write_gguf(
        quant / "Qwen4-IQ3_S-00001-of-00002.gguf",
        {"general.architecture": "qwen4exp", "qwen4exp.nextn_predict_layers": 1, "split.no": 0, "split.count": 2},
        [],
    )
    s2 = _write_gguf(
        quant / "Qwen4-IQ3_S-00002-of-00002.gguf",
        {"split.no": 1, "split.count": 2},
        [],
    )
    i1 = inspect_gguf_model(s1)
    i2 = inspect_gguf_model(s2)
    assert i1.split_no == 0 and i1.split_count == 2 and i1.speculation.has_mtp
    assert i2.split_no == 1 and i2.split_count == 2
