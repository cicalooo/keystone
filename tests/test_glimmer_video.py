"""Tests for Vision-LLM 28-px video vision preprocessing and H3 response parsing."""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from pipeline.berth import BerthClient
from pipeline.config import LLMConfig, PipelineConfig
from pipeline.vision_llm import (
    GLIMMER_GRID,
    GLIMMER_MAX_FRAME_TOKENS,
    VID_END,
    VID_SEP,
    VID_START,
    VisionLLMClient,
    build_glimmer_layout_parts,
    build_system_prompt,
    glimmer_frame_size,
    load_official_guide,
    parse_h3_response,
    uniform_indices,
)


def test_glimmer_frame_size_exact_ratios():
    # 16:9 -> 448x252 (16x9 = 144 tokens)
    h, w = glimmer_frame_size(1080, 1920)
    assert (h, w) == (252, 448)
    assert (h // GLIMMER_GRID) * (w // GLIMMER_GRID) <= GLIMMER_MAX_FRAME_TOKENS

    # 9:16 -> 252x448 (144 tokens)
    h2, w2 = glimmer_frame_size(1920, 1080)
    assert (h2, w2) == (448, 252)

    # 1:1 -> 336x336 (12x12 = 144 tokens)
    h3, w3 = glimmer_frame_size(1024, 1024)
    assert (h3, w3) == (336, 336)


def test_uniform_indices_cap_and_spacing():
    idx = uniform_indices(total=2400, src_fps=24.0, fps=2.0, max_frames=96)
    assert len(idx) == 96
    assert idx[0] == 0
    assert idx[1] == 12
    assert idx[-1] < 2400


def test_layout_v1_parts_structure():
    uris = ["data:image/png;base64,AAA", "data:image/png;base64,BBB", "data:image/png;base64,CCC"]
    parts = build_glimmer_layout_parts(uris, [0.0, 0.5, 1.0], stamp_every=1)
    assert parts[0] == {"type": "text", "text": f"{VID_START}Time: 0.0s"}
    assert parts[1]["type"] == "image_url"
    assert parts[2] == {"type": "text", "text": f"{VID_SEP}Time: 0.5s"}
    assert parts[-1] == {"type": "text", "text": VID_END}


def test_parse_h3_response_extracts_header_and_prompt():
    sample = (
        "Mode: I2VA\n"
        "Duration: 12 seconds | Aspect ratio: 16:9\n\n"
        "```prompt\n"
        "A moody handheld shot of <Picture 1> stepping into rain.\n"
        "[SOUNDS]: Soft thunder and footsteps.\n"
        "```\n"
    )
    parsed = parse_h3_response(sample)
    assert parsed.mode == "I2VA"
    assert parsed.duration == 12
    assert parsed.aspect_ratio == "16:9"
    assert "<Picture 1>" in parsed.enhanced_prompt
    assert "```" not in parsed.enhanced_prompt


def test_picture_tag_alignment(tmp_path):
    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.png"
    Image.new("RGB", (128, 128), (200, 40, 40)).save(img1)
    Image.new("RGB", (128, 128), (40, 200, 40)).save(img2)

    berth = BerthClient(PipelineConfig())
    client = VisionLLMClient(LLMConfig(), berth)
    parts, notes = client.build_multimodal_user_content(
        "Combine these two",
        [
            {"kind": "image", "path": str(img1), "filename": "a.png"},
            {"kind": "image", "path": str(img2), "filename": "b.png"},
        ],
    )
    assert [n["label"] for n in notes] == ["<Picture 1>", "<Picture 2>"]
    texts = [p["text"] for p in parts if p["type"] == "text"]
    assert any("<Picture 1>" in t for t in texts)
    assert any("<Picture 2>" in t for t in texts)
    assert texts[-1] == "Combine these two"


def test_official_guides_loaded_and_auto_selected():
    base_g = load_official_guide("base")
    ref_g = load_official_guide("ref")
    assert "integrated_multimodal_description" in base_g
    assert "subject_definitions" in ref_g

    sys_t2v, k_t2v = build_system_prompt("auto_official", mode="T2VA", duration=8, aspect_ratio="9:16", attachments=[])
    assert k_t2v == "base"
    assert "STRICT OUTPUT CONTRACT" in sys_t2v

    sys_ref, k_ref = build_system_prompt(
        "auto_official",
        mode="REF2VA",
        duration=8,
        aspect_ratio="9:16",
        attachments=[{"kind": "image", "path": "x.png"}],
    )
    assert k_ref == "ref"
    assert "subject_definitions" in sys_ref

    unfenced = (
        "Mode: T2VA\n"
        "Duration: 8 seconds | Aspect ratio: 9:16\n\n"
        "integrated_multimodal_description: [Shot 1] Live-action shot...\n\n"
        "overall_soundscape: Gentle wind.\n\n"
        "non_diegetic_music: None."
    )
    parsed = parse_h3_response(unfenced)
    assert parsed.mode == "T2VA"
    assert parsed.enhanced_prompt.startswith("integrated_multimodal_description:")


def test_improved_contracts_all_aspect_ratios_and_presets():
    from pipeline.vision_llm import PROMPT_PRESETS

    assert "dialogue_story" in PROMPT_PRESETS
    assert "clean_faithful" in PROMPT_PRESETS

    sys_p, kind = build_system_prompt("dialogue_story", mode="T2VA", duration=8, aspect_ratio="21:9", attachments=[])
    assert kind == "base"
    assert "Aspect ratio: <W:H>" in sys_p
    assert "Aspect ratio=21:9" in sys_p
    assert "snapped S.SS=" in sys_p
    assert "<d>...</d>" in sys_p

    # Valid non-default ratio is preserved
    p_valid = parse_h3_response("Mode: REF2VA\nDuration: 8 seconds | Aspect ratio: 21:9\n```prompt\nsubject_definitions: x\n```")
    assert p_valid.aspect_ratio == "21:9"

    # Unsupported aspect ratio falls back cleanly to default_aspect_ratio
    p_bad = parse_h3_response(
        "Mode: REF2VA\nDuration: 8 seconds | Aspect ratio: 99:7\n```prompt\nsubject_definitions: x\n```",
        default_aspect_ratio="2:3",
    )
    assert p_bad.aspect_ratio == "2:3"


def _write_test_clip(path: Path, *, seconds: float, rate: int = 10) -> None:
    import av
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, int(seconds * rate))
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=rate)
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        for i in range(n):
            arr = np.zeros((64, 64, 3), dtype=np.uint8)
            arr[:, :] = ((i * 37) % 256, (i * 91) % 256, (i * 53) % 256)
            for pkt in stream.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def test_long_reference_video_resampled_to_frame_cap(tmp_path):
    from pipeline.vision_llm import GLIMMER_MAX_REF_FRAMES, extract_glimmer_video_parts

    long_clip = tmp_path / "long_ref.mp4"
    _write_test_clip(long_clip, seconds=20.0)
    parts, meta = extract_glimmer_video_parts(long_clip)
    assert meta["frames"] <= GLIMMER_MAX_REF_FRAMES
    assert meta["frames"] > 1
    # Resampled sparsely across the full 20s instead of truncated at full rate
    assert meta["fps"] < 2.0
    assert meta["est_vision_tokens"] <= GLIMMER_MAX_REF_FRAMES * 144
    assert any(p["type"] == "image_url" for p in parts)


def test_short_reference_clip_keeps_full_rate(tmp_path):
    from pipeline.vision_llm import extract_glimmer_video_parts

    short_clip = tmp_path / "short_ref.mp4"
    _write_test_clip(short_clip, seconds=3.0)
    parts, meta = extract_glimmer_video_parts(short_clip)
    assert 1 < meta["frames"] <= 7  # ~3s at the default 2fps, no resampling
    assert meta["fps"] == 2.0
    assert any(p["type"] == "image_url" for p in parts)


def test_extract_honors_trim_window(tmp_path):
    from pipeline.vision_llm import GLIMMER_MAX_REF_FRAMES, extract_glimmer_video_parts

    clip = tmp_path / "trim_ref.mp4"
    _write_test_clip(clip, seconds=20.0)
    parts, meta = extract_glimmer_video_parts(clip, start_s=5.0, end_s=12.0)
    assert meta["trimmed"] is True
    assert meta["trim_start"] == 5.0
    assert meta["frames"] <= 17  # 7s at full 2fps, no resampling needed
    assert meta["fps"] == 2.0
    assert meta["est_vision_tokens"] <= GLIMMER_MAX_REF_FRAMES * 144
    assert parts[0] == {"type": "text", "text": f"{VID_START}Time: 5.0s"}
    assert any(p["type"] == "image_url" for p in parts)


def test_extract_trim_past_end_falls_back_to_full_range(tmp_path):
    from pipeline.vision_llm import extract_glimmer_video_parts

    clip = tmp_path / "trim_oob.mp4"
    _write_test_clip(clip, seconds=20.0)
    _, meta = extract_glimmer_video_parts(clip, start_s=100.0, end_s=200.0)
    assert meta["trimmed"] is False
    assert meta["trim_start"] == 0.0
    assert meta["frames"] <= 32


def test_attachment_trim_validation_and_overlay():
    from pipeline.vision_llm import VisionLLMClient, apply_attachment_trims

    assert VisionLLMClient._attachment_trim({"trim_start": 1.5, "trim_end": 7.0}) == (1.5, 7.0)
    assert VisionLLMClient._attachment_trim({}) == (None, None)
    assert VisionLLMClient._attachment_trim({"trim_start": 9.0, "trim_end": 7.0}) == (None, None)
    assert VisionLLMClient._attachment_trim({"trim_start": "x", "trim_end": 7.0}) == (None, None)

    atts = [{"id": "a1", "kind": "video", "path": "v.mp4"}, {"id": "a2", "kind": "image", "path": "i.png"}]
    out = apply_attachment_trims(atts, {"a1": [1.0, 7.5], "a2": [0.0, -1.0], "a9": [0.0, 5.0]})
    assert out[0]["trim_start"] == 1.0 and out[0]["trim_end"] == 7.5
    assert "trim_start" not in out[1]
    assert atts[0].get("trim_start") is None  # input copies, never mutated


def test_multimodal_labels_trimmed_range(tmp_path):
    from pipeline.config import LLMConfig
    from pipeline.vision_llm import VisionLLMClient

    clip = tmp_path / "label_ref.mp4"
    _write_test_clip(clip, seconds=6.0)
    att = {"id": "v1", "kind": "video", "filename": "label_ref.mp4",
           "path": str(clip), "trim_start": 0.5, "trim_end": 2.5}
    client = VisionLLMClient(LLMConfig(), berth=None)  # type: ignore[arg-type]
    parts, notes = client.build_multimodal_user_content("Describe this.", [att])
    assert parts[0]["text"].startswith("<Video 1> (label_ref.mp4):")
    assert "[reference trimmed to 0.5-2.5s]" in parts[0]["text"]
    assert notes and notes[0]["trimmed"] is True
    assert notes[0]["trim_start"] == 0.5


def test_h3_contracts_cover_all_scenarios_and_midturn_settings(tmp_path):
    from pipeline.config import LLMConfig
    from pipeline.vision_llm import VisionLLMClient, build_system_prompt

    sys_p, kind = build_system_prompt(
        "auto_official",
        mode="REF2VA",
        duration=10.0,
        aspect_ratio="16:9",
        attachments=[{"kind": "video", "path": "clip.mp4"}, {"kind": "audio", "path": "bgm.wav"}],
        h3_snap_mode="down",
        use_video_audio=False,
    )
    assert kind == "ref"
    for marker in (
        "Pure Text-to-Video",
        "First-Frame / Keyframe Anchor",
        "Last-Frame Anchor",
        "Video Keyframe Extension / Continuation",
        "Video Editing",
        "Object Swap",
        "Person Swap",
        "Audio References",
        "Keep ref audio=off",
    ):
        assert marker in sys_p

    # Mid-turn setting change banner injects authoritative changes without altering static guide prefix
    client = VisionLLMClient(LLMConfig(), berth=None)  # type: ignore[arg-type]
    history = [
        {"role": "user", "content": "Make a desert sunset"},
        {
            "role": "assistant",
            "content": "Mode: T2VA\nDuration: 5 seconds | Aspect ratio: 16:9\n```prompt\n...\n```",
            "h3_meta": {"mode": "T2VA", "duration": 5, "aspect_ratio": "16:9"},
        },
    ]
    msgs, _ = client.build_messages_with_history(
        sys_p,
        history,
        "Now add rain.",
        turn_settings={
            "mode": "T2VA",
            "duration": 10.0,
            "snapped_s": 9.83,
            "snapped_frames": 236,
            "aspect_ratio": "9:16",
            "use_video_audio": True,
            "n_vid": 0,
        },
    )
    last_user = msgs[-1]["content"]
    assert "[Studio Settings — authoritative for this turn; apply silently without commenting:" in last_user
    assert "Duration=10s (changed from 5s)" in last_user
    assert "Aspect ratio=9:16 (changed from 16:9)" in last_user
    assert "Now add rain." in last_user

    # Audio attachment carries duration_s when available
    wav = tmp_path / "voice.wav"
    wav.write_bytes(b"RIFF....WAVE")
    aparts, anotes = client.build_multimodal_user_content(
        "Use this voice",
        [{"id": "a1", "kind": "audio", "filename": "voice.wav", "path": str(wav), "duration_s": 4.2}],
    )
    assert aparts[0] == {"type": "text", "text": "<Audio 1> (voice.wav, 4.2s):"}
    assert anotes[0]["duration_s"] == 4.2

def test_keep_ref_audio_labels_video_soundtrack_like_the_encoder(tmp_path):
    """Keep ref audio=on: a video's soundtrack becomes <Audio N> (Ref guide §2.5),
    numbered before standalone audio exactly as KeystoneReferenceEncodes does."""
    import shutil
    import subprocess

    from pipeline.vision_llm import reference_audio_labels

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return
    with_audio = tmp_path / "talk.mp4"
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=64x64:d=1:r=10",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-shortest", "-c:v", "mpeg4",
                    "-c:a", "aac", str(with_audio)], check=True)
    silent = tmp_path / "silent.mp4"
    _write_test_clip(silent, seconds=1.0)
    song = tmp_path / "song.wav"
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=1", str(song)], check=True)

    atts = [
        {"kind": "audio", "path": str(song), "filename": "song.wav"},
        {"kind": "video", "path": str(silent), "filename": "silent.mp4"},
        {"kind": "video", "path": str(with_audio), "filename": "talk.mp4"},
    ]
    sounds, standalone = reference_audio_labels(atts, True)
    assert sounds == {2: "<Audio 1>"} and standalone == {0: "<Audio 2>"}
    sounds_off, standalone_off = reference_audio_labels(atts, False)
    assert sounds_off == {} and standalone_off == {0: "<Audio 1>"}

    client = VisionLLMClient(LLMConfig(), berth=None)  # type: ignore[arg-type]
    parts, notes = client.build_multimodal_user_content("Swap the speaker.", atts, keep_video_audio=True)
    texts = [p["text"] for p in parts if p["type"] == "text"]
    assert any(t.startswith("<Audio 2> (song.wav") for t in texts)
    assert any(t.startswith("<Audio 1> = synchronized audio track of <Video 2>") for t in texts)
    assert any(n.get("of") == "<Video 2>" for n in notes)

    sys_prompt, _ = build_system_prompt("auto_official", mode="REF2VA", duration=5, aspect_ratio="9:16",
                                        attachments=atts, use_video_audio=True)
    assert "2 audio(s) — <Audio 1> = synchronized audio track of <Video 2>" in sys_prompt
    assert "fully_copy" in sys_prompt and "audio reuse" in sys_prompt
    sys_off, _ = build_system_prompt("auto_official", mode="REF2VA", duration=5, aspect_ratio="9:16",
                                     attachments=atts, use_video_audio=False)
    assert "1 audio(s)." in sys_off
