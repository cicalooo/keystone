"""MiniMax H3 video writer: contracts per mode and style, and the format checker that repairs its replies."""
from __future__ import annotations

import re
import sys
from pathlib import Path

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))

from pipeline.h3_video_contract import PROMPT_PRESETS, check_h3_video_prompt
from pipeline.config import LLMConfig
from pipeline.vision_llm import VisionLLMClient, build_system_prompt, video_turn_meta

IMG, VID, AUD = {"kind": "image"}, {"kind": "video"}, {"kind": "audio"}
HEADINGS = {
    "T2VA": "### Text to video",
    "I2VA": "### First frame to video",
    "FL2VA": "### First and last frame to video",
    "L2VA": "### Last frame to video",
    "REF2VA": "### References to video",
}


def _system(preset="auto_official", mode="T2VA", attachments=(), duration=12.0):
    return build_system_prompt(
        preset, mode=mode, duration=duration, aspect_ratio="9:16", attachments=list(attachments),
    )


def test_each_mode_gets_only_its_own_rules():
    for mode, atts, heading, kind in (
        ("T2VA", [], "T2VA", "base"),
        ("I2VA", [IMG], "I2VA", "base"),
        ("I2VA", [IMG, IMG], "FL2VA", "base"),
        ("L2VA", [IMG], "L2VA", "base"),
        ("REF2VA", [IMG, VID], "REF2VA", "ref"),
    ):
        system, got = _system(mode=mode, attachments=atts)
        assert got == kind
        assert [k for k, h in HEADINGS.items() if h in system] == [heading]
        assert f"Mode: {mode}\n" in system  # the UI's mode, never FL2VA


def test_style_direction_comes_last_and_old_contracts_fall_back_to_auto():
    assert list(PROMPT_PRESETS) == [
        "auto_official", "cinematic", "action", "dialogue_story", "music_dance", "product_promo",
        "swap_element", "video_sequence",
    ]
    for key, info in PROMPT_PRESETS.items():
        assert _system(key)[0].endswith(info["extra"]), key
    for removed in ("dense_inventive", "clean_faithful", "official_base", "official_ref"):
        assert _system(removed) == _system("auto_official")


def test_swap_element_edits_the_video_with_or_without_a_picture():
    assert PROMPT_PRESETS["swap_element"]["label"] == "H3 Swap Element"
    for atts in ([VID, IMG], [VID]):
        system, kind = _system("swap_element", mode="REF2VA", attachments=atts)
        assert kind == "ref" and HEADINGS["REF2VA"] in system
        assert system.endswith(PROMPT_PRESETS["swap_element"]["extra"])
    # Small writers copy the example, so it has to be a legal prompt, and its shots must not bring the original back.
    example = system[system.rindex("subject_definitions:\n"):]
    assert _check(example, kind="ref", mode="REF2VA", n_img=1, n_vid=1) == (example, [])
    shots = example[example.index("[Shot 1] A medium"):example.index("overall_soundscape:")]
    assert not re.search(r"\b(man|his|he|him|suit|beard\w*)\b", shots)


def test_frame_anchor_with_audio_uses_the_reference_layout():
    system, kind = _system(mode="I2VA", attachments=[IMG, AUD])
    assert kind == "ref" and "`<Picture 1>` is the exact first frame" in system


BASE = (
    "integrated_multimodal_description: [Shot 1] Live-action, a man walks. "
    "[Shot 2] At 00:04.000, the camera cuts to his hands.\n\n"
    "overall_soundscape: Footsteps.\n\nnon_diegetic_music: N/A"
)


def _check(prompt, *, kind="base", mode="T2VA", seconds=8.0, n_img=0, n_vid=0, n_aud=0):
    return check_h3_video_prompt(
        prompt, kind=kind, mode=mode, seconds=seconds, n_img=n_img, n_vid=n_vid, n_aud=n_aud,
    )


def test_correct_prompt_is_left_alone():
    assert _check(BASE) == (BASE, [])


def test_frame_line_is_written_by_keystone():
    first, _ = _check(BASE, mode="I2VA", n_img=1)
    assert first.startswith(
        "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
        "integrated_multimodal_description:"
    )
    # A wrong line from the writer is replaced, with the real last shot and the rendered length.
    wrong = "How the reference pictures align with the target video — Picture 2 (from Shot 9) aligns with the 5.00-second mark.\n\n"
    both, _ = _check(wrong + BASE, mode="I2VA", seconds=8.0, n_img=2)
    assert both.startswith(
        "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark "
        "of the target video; Picture 2 (from Shot 2) aligns with the 8.00-second mark of the target video.\n\n"
        "integrated_multimodal_description:"
    )
    last, _ = _check(BASE, mode="L2VA", seconds=8.0, n_img=1)
    assert last.startswith(
        "How the reference pictures align with the target video — <Picture 1> (from [Shot 2]) aligns with the 8.00-second mark "
        "of the target video.\n\n"
    )


def test_missing_sound_sections_are_filled_in():
    fixed, notes = _check("**integrated_multimodal_description:** [Shot 1] A man walks.")
    assert fixed.startswith("integrated_multimodal_description: [Shot 1] A man walks.\n\noverall_soundscape: ")
    assert fixed.endswith("non_diegetic_music: N/A")
    assert len(notes) == 1 and "overall_soundscape" in notes[0]


def test_shot_numbers_and_cut_times_are_repaired():
    body = (
        "integrated_multimodal_description: [Shot 1] At 00:00.000, a man walks. [Shot 3] At 0:5.5, the camera cuts to a door. "
        "[Shot 4] At 00:20.000, the camera cuts to a street.\n\noverall_soundscape: Wind.\n\nnon_diegetic_music: N/A"
    )
    fixed, notes = _check(body, seconds=9.0)
    assert "[Shot 1] a man walks. [Shot 2] At 00:03.000, the camera cuts to a door. [Shot 3] At 00:06.000, the camera" in fixed
    assert any("cut times" in n for n in notes)
    # Times that fit are only reformatted, so the writer's rhythm is kept.
    kept, notes = _check(body.replace("00:20.000", "00:07.250"), seconds=9.0)
    assert "[Shot 2] At 00:05.500, " in kept and "[Shot 3] At 00:07.250, " in kept and notes == []


def test_cut_without_a_time_gets_one():
    fixed, notes = _check(BASE.replace("At 00:04.000, ", ""))
    assert "[Shot 2] At 00:04.000, the camera cuts to his hands." in fixed and notes


REF = (
    "subject_definitions:\n<Subject 1> is the woman in <Picture 1>.\n\n"
    "summary:\n[reference generation] <Subject 1> walks.\n\n"
    "retention_analysis:\n<Subject 1> (appears in [Shot 1], [Shot 3]): fully_preserved - her face is retained.\n\n"
    "detailed_description:\nThe target video is live-action.\n[Shot 1] <Subject 1> walks.\n"
    "[Shot 3] At 00:04.000, the camera cuts to her face.\n\n"
    "overall_soundscape:\nWind.\n\nnon_diegetic_music:\nN/A"
)


def test_reference_prompt_renumbers_shots_everywhere():
    fixed, notes = _check(REF, kind="ref", mode="REF2VA", n_img=1)
    assert fixed == REF.replace("[Shot 3]", "[Shot 2]") and notes == []


def test_label_problems_are_flagged_not_rewritten():
    broken = REF.replace("[Shot 3]", "[Shot 2]").replace("her face.", "her face beside <Subject 4> from <Picture 5>.")
    fixed, notes = _check(broken, kind="ref", mode="REF2VA", n_img=2)
    assert fixed == broken
    text = " ".join(notes)
    assert "<Picture 5>" in text and "<Subject 4>" in text and "<Picture 2>" in text
    _, notes = _check(BASE.replace("a man", "<Subject 1>"))
    assert any("<Subject 1>" in n for n in notes)


def test_reply_without_any_h3_section_is_flagged_and_untouched():
    fixed, notes = _check("A man walks down a street.")
    assert fixed == "A man walks down a street." and notes


def test_finished_reply_is_checked_against_the_turns_settings():
    reply = f"Mode: REF2VA\nDuration: 60 seconds | Aspect ratio: 9:16\n\n```prompt\n{BASE}\n```"
    meta = video_turn_meta(
        reply, mode="I2VA", duration=15.0, aspect_ratio="9:16", guide_kind="base", attachments=[IMG], snap_mode="nearest",
    )
    assert meta["mode"] == "I2VA" and meta["duration"] == 15  # the UI's mode, and H3's longest clip
    assert meta["enhanced_prompt"].startswith("For the target video, at 0.00 seconds")
    assert "notes" not in meta
    broken = video_turn_meta(
        reply.replace("a man", "<Picture 7>"), mode="T2VA", duration=8.0, aspect_ratio="9:16", guide_kind="base",
    )
    assert broken["notes"] == ["<Picture 7> is not attached."]
    # A custom system prompt asks for its own format, so its reply is not touched.
    custom = video_turn_meta("Just prose.", mode="T2VA", duration=8.0, aspect_ratio="9:16", guide_kind="custom")
    assert custom["enhanced_prompt"] == "Just prose." and "notes" not in custom


def test_ninfer_writes_the_video_answer_at_low_temperature():
    msgs = [{"role": "user", "content": "x"}]
    ninfer = VisionLLMClient(LLMConfig(backend="ninfer", reasoning_strength="low"), berth=None)
    assert ninfer.build_chat_payload(msgs, strict_answer=True)["post_thinking"] == {"temperature": 0.2}
    assert "post_thinking" not in ninfer.build_chat_payload(msgs)
    no_thinking = VisionLLMClient(LLMConfig(backend="ninfer", reasoning_strength="none"), berth=None)
    assert "post_thinking" not in no_thinking.build_chat_payload(msgs, strict_answer=True)
    llamacpp = VisionLLMClient(LLMConfig(backend="llamacpp"), berth=None)
    assert "post_thinking" not in llamacpp.build_chat_payload(msgs, strict_answer=True)


def test_render_refits_the_last_frame_time_to_the_rendered_length():
    from pipeline.config import H3GenerationRequest, PipelineConfig
    from pipeline.h3_workflow import build_h3_workflow

    written, _ = _check(BASE, mode="L2VA", seconds=8.0, n_img=1)
    # The clip length was changed on the card after the prompt was written: 5 s renders as 124 frames (5.17 s).
    _, meta = build_h3_workflow(
        H3GenerationRequest(prompt=written, mode="L2VA", aspect_ratio="9:16", duration=5.0, ref_images=["last.png"]),
        PipelineConfig(),
    )
    assert "aligns with the 5.17-second mark of the target video." in meta["prompt"]
    assert "8.00-second" not in meta["prompt"]
