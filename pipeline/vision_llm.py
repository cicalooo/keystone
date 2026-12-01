"""Unified multimodal LLM client supporting llama.cpp (GGUF + mmproj) and ninfer-serve (on PATH)."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import mimetypes
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

import aiohttp
from PIL import Image

from .berth import BerthClient
from .config import H3_ASPECT_RATIOS, LLMConfig, snap_h3_duration

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
BASE_GUIDE_FILE = PROMPTS_DIR / "VIDEO_PROMPT_WRITING_GUIDE_base_en.md"
REF_GUIDE_FILE = PROMPTS_DIR / "VIDEO_PROMPT_WRITING_GUIDE_ref_en.md"

# Glimmer video vision profile (28-px grid = patch 14 x merge 2, max 144 tok/frame, no pair merge)
GLIMMER_GRID = 28
GLIMMER_MAX_FRAME_TOKENS = 144
GLIMMER_DEFAULT_FPS = 2.0
GLIMMER_MAX_FRAMES = 96
# Upper bound on frames extracted per reference video. A 46s clip at 2fps is
# 93 frames (~13k vision tokens) and, stacked on re-injected history media,
# overflows the LLM context — the engine then answers with an empty
# completion. Longer clips are resampled sparsely across their full duration
# instead of truncated; short clips are untouched.
GLIMMER_MAX_REF_FRAMES = 32
GLIMMER_SCALE_FLAGS = "lanczos+accurate_rnd+full_chroma_int"
VID_START = "<|vid_start|>"
VID_END = "<|vid_end|>"
VID_SEP = "<|vid_frame_separator|>"
_NINFER_INLINE_VIDEO_MAX_BYTES = 24 * 1024 * 1024

_OUTPUT_CONTRACT = """
## STRICT OUTPUT CONTRACT (MANDATORY)
You are a MiniMax H3 video prompt architect. Your ONLY job is to turn the user's request, the ongoing chat conversation, and any attached <Picture i> / <Video k> / <Audio j> reference inputs into a complete, directly executable MiniMax H3 prompt that strictly follows the official MiniMax H3 guide above.

Thinking & Reference Analysis (inside your reasoning channel):
- Carefully inspect every attached <Picture i>, <Video k>, and <Audio j> in your reasoning: subject identity, face, hair, expression, wardrobe, props, pose, camera lens/framing, lighting direction, color palette, background geometry, motion trajectory, and continuity cues.
- Integrate all user instructions, revisions, camera notes, mood changes, and dialogue from the chat conversation before writing the final prompt.
- On multi-turn revisions: preserve established subject definitions, wardrobe, setting, and continuity from prior turns while applying the user's targeted edits.
- Match the mode cleanly to how attached media are used:
  - When `Mode=I2VA` (1 image): `<Picture 1>` is the anchored first frame. Follow the Base guide's I2VA format starting with:
    `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.` followed by one blank line.
  - When `Mode=I2VA` (2 images = first + last frame FL2VA): use:
    `How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot N) aligns with the S.SS-second mark of the target video.` (where `S.SS` matches the snapped effective duration) followed by one blank line.
  - When `Mode=REF2VA` or `Mode=V2V_GUIDE`: follow the Ref guide's exact 6-section layout (`subject_definitions:`, `summary:`, `retention_analysis:`, `detailed_description:`, `overall_soundscape:`, `non_diegetic_music:`). Use `<Subject N>` for reusable subjects/scenes/props/styles, standalone `<Picture N>` only for concrete keyframe/storyboard anchors, `<Video N>` only for whole-video edits/continuations/rhythm, and `<Audio N>` only for referenced audio.

Follow this exact output format in your final user-facing response (keep all planning/thinking strictly inside your reasoning channel):

Mode: <T2VA | I2VA | REF2VA | V2V_GUIDE>
Duration: <N> seconds | Aspect ratio: <W:H>

```prompt
<READY-TO-RENDER MINIMAX H3 PROMPT FOLLOWING THE OFFICIAL GUIDE ABOVE>
```

Rules:
- Adopt the active Target Defaults (`Mode`, `Duration`, `Aspect ratio`, `Resolution`, `Steps`) silently and echo them verbatim on the two header lines every turn, overriding any earlier turn's header values in conversation history. Toggles arrive as updated Target Defaults, not user text: never ask to confirm settings, never describe the change, never revert to history values, never add a confirmation sentence before `Mode:`. All 19 official ratios (portrait, landscape, and square) are valid for `<W:H>`.
- When 1+ `<Video N>` is attached and the user asks to swap, replace, change, or edit the subject, person, face, wardrobe, or character while keeping, retaining, or preserving the same motion, action, pose, camera, rhythm, or sound/audio, emit `Mode: V2V_GUIDE` with the Ref guide's 6-section layout and describe the retained motion in `retention_analysis:`. Use `REF2VA` only for subject, scene, style, or keyframe refs without motion pinning.
- Put NO conversational filler, greetings, or explanations before the `Mode:` line or after the closing ``` fence. Always emit the complete, standalone ready-to-render prompt inside the ```prompt block.
- Never invent `<Picture i>`, `<Video k>`, or `<Audio j>` indices beyond the attached media counts.
- `[Shot 1]` has NO timestamp; subsequent shots use strictly increasing `[Shot N] At MM:SS.mmm, ...` cut times strictly within the effective duration.
- Inside the ```prompt block, write ONLY the final MiniMax H3 prompt in the exact section layout required by the official guide:
  - Base guide (T2VA / I2VA / FL2VA / L2VA): optional alignment line, then `integrated_multimodal_description:`, `overall_soundscape:`, and `non_diegetic_music:`.
  - Ref guide (REF2VA / V2V_GUIDE): `subject_definitions:`, `summary:`, `retention_analysis:`, `detailed_description:`, `overall_soundscape:`, and `non_diegetic_music:`.
- Never omit `overall_soundscape:` or `non_diegetic_music:` (if unscored, write e.g. `No non-diegetic music; diegetic sound only.`).
- Write all prompt structure and visual/audio descriptions in English; preserve original language only inside `<d>...</d>` spoken dialogue/lyrics and visible on-screen text.
""".strip()

_FALLBACK_BASE_GUIDE = (
    "Write a MiniMax H3 Base prompt (T2VA / I2VA) with sections: "
    "integrated_multimodal_description: [Shot 1] ..., overall_soundscape: ..., non_diegetic_music: ..."
)
_FALLBACK_REF_GUIDE = (
    "Write a MiniMax H3 Reference prompt (REF2VA / V2V_GUIDE) with sections: "
    "subject_definitions:, summary:, retention_analysis:, detailed_description:, overall_soundscape:, non_diegetic_music:."
)


def load_official_guide(kind: str) -> str:
    """Load the locally cached official MiniMax H3 guide ('base' or 'ref')."""
    path = REF_GUIDE_FILE if kind == "ref" else BASE_GUIDE_FILE
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    return _FALLBACK_REF_GUIDE if kind == "ref" else _FALLBACK_BASE_GUIDE


PROMPT_PRESETS: dict[str, dict[str, str]] = {
    "auto_official": {
        "label": "Auto Contract (H3)",
        "guide": "auto",
        "extra": "",
        "system_prompt": "Automatically uses official VIDEO_PROMPT_WRITING_GUIDE_base_en.md (T2VA/I2VA) or VIDEO_PROMPT_WRITING_GUIDE_ref_en.md (REF2VA/V2V_GUIDE) with strict H3 output contract.",
    },
    "dense_inventive": {
        "label": "Dense Cinematic (H3)",
        "guide": "auto",
        "extra": (
            "Creative direction: maximize cinematic density, tactile physical micro-details, expressive "
            "camera choreography, motivated lighting shifts, and layered synchronized diegetic soundscape."
        ),
        "system_prompt": "Official MiniMax H3 Base/Ref guide enhanced for dense, inventive cinematic direction.",
    },
    "dialogue_story": {
        "label": "Dialogue & Story (H3)",
        "guide": "auto",
        "extra": (
            "Creative direction: prioritize clear `(S1)` / `(S2)` speaker continuity, lip-synced `<d>...</d>` "
            "dialogue pacing, distinct emotional beats, and purposeful multi-shot visual blocking."
        ),
        "system_prompt": "Official MiniMax H3 Base/Ref guide focused on dialogue pacing, speaker attribution, and narrative blocking.",
    },
    "clean_faithful": {
        "label": "Strict Literal (H3)",
        "guide": "auto",
        "extra": (
            "Creative direction: minimize unrequested ornamentation; maintain strict literal fidelity to "
            "the user's wording and attached reference media without inventing extra props or camera flourishes."
        ),
        "system_prompt": "Official MiniMax H3 Base/Ref guide with strict literal adherence to user input and references.",
    },
    "official_base": {
        "label": "Base Guide (T2VA/I2VA)",
        "guide": "base",
        "extra": "",
        "system_prompt": "Uses official MiniMax H3 VIDEO_PROMPT_WRITING_GUIDE_base_en.md with strict H3 output contract.",
    },
    "official_ref": {
        "label": "Ref Guide (REF2VA/V2V)",
        "guide": "ref",
        "extra": "",
        "system_prompt": "Uses official MiniMax H3 VIDEO_PROMPT_WRITING_GUIDE_ref_en.md with strict H3 output contract.",
    },
}


def build_system_prompt(
    preset: str,
    *,
    mode: str,
    duration: float,
    aspect_ratio: str,
    attachments: list[dict[str, Any]] | None = None,
    custom_system_prompt: str | None = None,
    megapixels: float | None = None,
    steps: int | None = None,
    h3_snap_mode: str | None = None,
) -> tuple[str, str]:
    """Assemble the full system prompt from the official MiniMax H3 Base or Ref guide."""
    if custom_system_prompt:
        return custom_system_prompt, "custom"

    pinfo = PROMPT_PRESETS.get(preset, PROMPT_PRESETS["auto_official"])
    guide_sel = pinfo.get("guide", "auto")
    atts = attachments or []
    n_img = sum(1 for a in atts if a.get("kind") == "image")
    n_vid = sum(1 for a in atts if a.get("kind") == "video")
    n_aud = sum(1 for a in atts if a.get("kind") == "audio")

    if guide_sel == "auto":
        use_ref = (
            mode.upper() in ("REF2VA", "V2V_GUIDE")
            or n_vid > 0
            or n_aud > 0
            or n_img > 1
        )
        if mode.upper() == "T2VA" and not atts:
            use_ref = False
        guide_kind = "ref" if use_ref else "base"
    else:
        guide_kind = guide_sel

    guide_text = load_official_guide(guide_kind)
    extra = pinfo.get("extra", "").strip()
    snapped_frames, actual_s = snap_h3_duration(duration)
    dur_str = f"{float(duration):g}"
    safe_ar = aspect_ratio if aspect_ratio in H3_ASPECT_RATIOS else "9:16"
    parts = [
        guide_text,
        _OUTPUT_CONTRACT,
        (
            f"Current Target Defaults (toggles are authoritative; adopt silently, echo verbatim, never ask to confirm): "
            f"Mode={mode.upper()}, "
            f"Duration={dur_str} seconds (snapped S.SS={actual_s:.2f}s / {snapped_frames} frames @ 24fps; keep all shot cut times strictly below {actual_s:.2f}s), "
            f"Aspect ratio={safe_ar}. "
            f"Render hints (not prompt body content): "
            f"Resolution={(f'{float(megapixels):g}MP' if megapixels is not None else 'default')}, "
            f"Steps={(int(steps) if steps is not None else 'default')}, "
            f"Snap={str(h3_snap_mode or 'nearest').lower()}. "
            f"Attached media counts: {n_img} image(s), {n_vid} video(s), {n_aud} audio(s). "
            f"When video attached and user keeps motion/action/camera/sound while swapping the subject/person, prefer Mode V2V_GUIDE."
        ),
    ]
    if extra:
        parts.append(extra)
    return "\n\n---\n\n".join(parts), guide_kind


def glimmer_frame_size(
    height: int,
    width: int,
    max_tokens: int = GLIMMER_MAX_FRAME_TOKENS,
    grid: int = GLIMMER_GRID,
) -> tuple[int, int]:
    """Aspect-preserving 28-px grid with (h/28)*(w/28) <= 144 (16:9 -> 448x252, 9:16 -> 252x448)."""
    if height <= 0 or width <= 0 or max_tokens < 1:
        raise ValueError(f"Invalid frame dimensions: {width}x{height}")
    gh, gw = max(1, round(height / grid)), max(1, round(width / grid))
    if gh * gw > max_tokens:
        scale = math.sqrt(max_tokens / ((height / grid) * (width / grid)))
        fh, fw = (height / grid) * scale, (width / grid) * scale
        gh, gw = max(1, round(fh)), max(1, round(fw))
        while gh * gw > max_tokens:
            if gh > 1 and (gw == 1 or gh / fh >= gw / fw):
                gh -= 1
            else:
                gw -= 1
    return gh * grid, gw * grid


def uniform_indices(
    total: int,
    src_fps: float,
    fps: float = GLIMMER_DEFAULT_FPS,
    max_frames: int = GLIMMER_MAX_FRAMES,
) -> list[int]:
    """Uniform 1/fps frame sampling capped at max_frames."""
    total = int(total)
    if total <= 0:
        return []
    step = float(src_fps) / float(fps)
    n = max(1, min(int(max_frames), int(math.floor((total - 1) / step + 1e-9)) + 1))
    return [min(total - 1, int(math.floor(k * step + 1e-6))) for k in range(n)]


def build_glimmer_layout_parts(
    frame_data_uris: list[str],
    times_s: list[float],
    stamp_every: int = 1,
) -> list[dict[str, Any]]:
    """Build Glimmer Layout v1 OpenAI multimodal content parts for video vision."""
    every = max(1, int(stamp_every))
    parts: list[dict[str, Any]] = []

    def push_text(s: str) -> None:
        if not s:
            return
        if parts and parts[-1]["type"] == "text":
            parts[-1]["text"] += s
        else:
            parts.append({"type": "text", "text": s})

    push_text(VID_START)
    for i, (uri, t) in enumerate(zip(frame_data_uris, times_s)):
        if i > 0:
            push_text(VID_SEP)
        if i % every == 0:
            push_text(f"Time: {t:.1f}s")
        parts.append({"type": "image_url", "image_url": {"url": uri}})
    push_text(VID_END)
    return parts


def _encode_image_data_uri(path: Path, max_side: int = 1024) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max_side > 0 and max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            nw = max(GLIMMER_GRID, int(round((w * scale) / GLIMMER_GRID)) * GLIMMER_GRID)
            nh = max(GLIMMER_GRID, int(round((h * scale) / GLIMMER_GRID)) * GLIMMER_GRID)
            im = im.resize((nw, nh), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"


def _encode_video_data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "video/mp4"
    if not mime.startswith("video/"):
        mime = "video/mp4"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _probe_video(path: Path) -> tuple[int, int, float, float]:
    ffprobe = shutil.which("ffprobe") or "/usr/bin/ffprobe"
    res = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,duration,nb_frames",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    data = json.loads(res.stdout)
    stream = (data.get("streams") or [{}])[0]
    w = int(stream.get("width") or 640)
    h = int(stream.get("height") or 360)

    def _parse_fps(val: str | None) -> float:
        if not val or val in ("0/0", "N/A"):
            return 0.0
        if "/" in val:
            a, b = val.split("/", 1)
            return float(a) / float(b) if float(b) else 0.0
        return float(val)

    fps = _parse_fps(stream.get("avg_frame_rate")) or _parse_fps(stream.get("r_frame_rate")) or 24.0
    dur = float(stream.get("duration") or (data.get("format") or {}).get("duration") or 0.0)
    if dur <= 0 and stream.get("nb_frames") and str(stream["nb_frames"]).isdigit():
        dur = int(stream["nb_frames"]) / fps
    return w, h, fps, max(dur, 0.5)


def apply_attachment_trims(
    attachments: list[dict[str, Any]] | None,
    trims: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Overlay per-attachment trim ranges ({id: [start_s, end_s]}) onto attachment dicts."""
    if not trims:
        return list(attachments or [])
    out: list[dict[str, Any]] = []
    for att in attachments or []:
        att = dict(att)
        spec = trims.get(str(att.get("id"))) if isinstance(trims, dict) else None
        if isinstance(spec, (list, tuple)) and len(spec) == 2:
            try:
                start, end = float(spec[0]), float(spec[1])
            except (TypeError, ValueError):
                start, end = -1.0, -1.0
            if end > start >= 0.0:
                att["trim_start"], att["trim_end"] = start, end
        out.append(att)
    return out

def extract_glimmer_video_parts(
    path: Path,
    fps: float = GLIMMER_DEFAULT_FPS,
    max_frames: int = GLIMMER_MAX_FRAMES,
    stamp_every: int = 1,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract 28-px grid <=144-tok/frame PNGs via ffmpeg into Layout v1 parts, optionally trimmed to [start_s, end_s)."""
    ffmpeg = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
    src_w, src_h, src_fps, duration = _probe_video(path)
    trim_start = max(0.0, float(start_s or 0.0))
    trim_end = min(float(end_s), duration) if end_s else duration
    if not trim_end > trim_start:
        trim_start, trim_end = 0.0, duration
    window = max(0.5, trim_end - trim_start)
    out_h, out_w = glimmer_frame_size(src_h, src_w)
    effective_fps = max(0.5, min(4.0, float(fps)))
    cap = max(1, min(int(max_frames), int(round(GLIMMER_MAX_FRAMES * effective_fps / 2.0))))
    est_frames = max(1, min(cap, int(math.floor(window * effective_fps)) + 1))
    if est_frames > GLIMMER_MAX_REF_FRAMES:
        effective_fps = max(0.25, (GLIMMER_MAX_REF_FRAMES - 1) / window)
        est_frames = max(2, min(cap, int(math.floor(window * effective_fps)) + 1))

    with tempfile.TemporaryDirectory(prefix="keystone_vid_") as tmp:
        out_pat = str(Path(tmp) / "f_%03d.png")
        vf = f"fps={effective_fps:g},scale={out_w}:{out_h}:flags={GLIMMER_SCALE_FLAGS},format=rgb24"
        cmd = [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{trim_start:.3f}",
            "-t",
            f"{window:.3f}",
            "-i",
            str(path),
            "-an",
            "-vf",
            vf,
            "-frames:v",
            str(est_frames),
            out_pat,
        ]
        subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=True)
        frame_files = sorted(Path(tmp).glob("f_*.png"))
        if not frame_files:
            raise RuntimeError(
                f"No frames extracted from {path.name} [{trim_start:.1f}-{trim_end:.1f}s]; "
                "the trim range may lie past the end of the video."
            )
        uris = [
            "data:image/png;base64," + base64.b64encode(fp.read_bytes()).decode("ascii")
            for fp in frame_files
        ]
        times = [trim_start + i / effective_fps for i in range(len(uris))]

    parts = build_glimmer_layout_parts(uris, times, stamp_every=stamp_every)
    tok_per_frame = (out_h // GLIMMER_GRID) * (out_w // GLIMMER_GRID)
    meta = {
        "transport": "glimmer_layout_v1_parts",
        "frames": len(uris),
        "frame_size": [out_w, out_h],
        "fps": effective_fps,
        "tokens_per_frame": tok_per_frame,
        "est_vision_tokens": len(uris) * tok_per_frame,
        "src_duration": duration,
        "trim_start": trim_start,
        "trim_end": trim_start + len(uris) / effective_fps,
        "trimmed": bool(trim_start > 0.0 or trim_end < duration),
    }
    return parts, meta


@dataclass
class ParsedH3Response:
    mode: str
    duration: float
    aspect_ratio: str
    enhanced_prompt: str
    raw_text: str


_MODE_RE = re.compile(r"^\s*\*?\*?Mode\*?\*?\s*:\s*([A-Z0-9_]+)", re.I | re.M)
_DUR_RE = re.compile(r"Duration\s*:\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds)?", re.I)
_AR_RE = re.compile(r"Aspect\s*ratio\s*:\s*(\d+\s*:\s*\d+)", re.I)
_FENCE_RE = re.compile(r"```(?:prompt|yaml|text|markdown)?\s*\n(.*?)```", re.S | re.I)
_OFFICIAL_START_RE = re.compile(
    r"(?:^|\n)((?:For the target video,|How the reference pictures align|integrated_multimodal_description:|subject_definitions:).*)",
    re.S,
)


def parse_h3_response(
    text: str,
    default_mode: str = "REF2VA",
    default_duration: float = 8.0,
    default_aspect_ratio: str = "9:16",
) -> ParsedH3Response:
    """Extract Mode, Duration, Aspect ratio, and clean H3 prompt from LLM output."""
    m_mode = _MODE_RE.search(text)
    m_dur = _DUR_RE.search(text)
    m_ar = _AR_RE.search(text)
    m_fence = _FENCE_RE.search(text)

    mode = (m_mode.group(1).upper() if m_mode else default_mode).strip()
    if mode not in ("T2VA", "I2VA", "REF2VA", "V2V_GUIDE"):
        mode = default_mode
    duration = float(m_dur.group(1)) if m_dur else float(default_duration)
    duration = round(max(0.5, min(150.0, duration)), 2)
    if duration.is_integer():
        duration = int(duration)
    aspect_ratio = m_ar.group(1).replace(" ", "") if m_ar else default_aspect_ratio
    if aspect_ratio not in H3_ASPECT_RATIOS:
        aspect_ratio = default_aspect_ratio if default_aspect_ratio in H3_ASPECT_RATIOS else "9:16"

    if m_fence:
        prompt_body = m_fence.group(1).strip()
    else:
        m_off = _OFFICIAL_START_RE.search(text)
        if m_off:
            prompt_body = m_off.group(1).strip()
        else:
            lines = []
            for ln in text.splitlines():
                st = ln.strip()
                if _MODE_RE.match(st) or _DUR_RE.match(st) or _AR_RE.match(st):
                    continue
                lines.append(ln)
            prompt_body = "\n".join(lines).strip() or text.strip()

    return ParsedH3Response(
        mode=mode,
        duration=duration,
        aspect_ratio=aspect_ratio,
        enhanced_prompt=prompt_body,
        raw_text=text,
    )


# How long stream_chat waits for berth to serve the active model after a
# switch/apply (engine still loading weights) before failing with a clear
# error instead of a raw 404. 30B-class GGUF loads take ~1-2 min on a 3090.
MODEL_SERVED_TIMEOUT_S = 180.0
MODEL_SERVED_POLL_S = 2.0
MODEL_SERVED_STATUS_EVERY_S = 10


class VisionLLMClient:
    """Streams multimodal chat & prompt enhancement through Berth -> llama-server or ninfer-serve."""

    def __init__(self, config: LLMConfig, berth: BerthClient) -> None:
        self.config = config
        self.berth = berth

    def build_multimodal_user_content(
        self,
        text: str,
        attachments: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Convert attached images/videos into tagged <Picture i>/<Video k> multimodal parts."""
        parts: list[dict[str, Any]] = []
        media_notes: list[dict[str, Any]] = []
        pic_idx = 0
        vid_idx = 0
        aud_idx = 0
        use_ninfer = self.config.backend == "ninfer"

        for att in attachments:
            kind = att.get("kind", "image")
            path = Path(att["path"])
            if not path.is_file():
                continue
            if kind == "image":
                pic_idx += 1
                label = f"<Picture {pic_idx}>"
                uri = _encode_image_data_uri(path, max_side=self.config.image_max_side)
                parts.append({"type": "text", "text": f"{label} ({att.get('filename', path.name)}):"})
                parts.append({"type": "image_url", "image_url": {"url": uri}})
                media_notes.append({"label": label, "kind": "image", "filename": path.name})
            elif kind == "audio":
                aud_idx += 1
                label = f"<Audio {aud_idx}>"
                parts.append({"type": "text", "text": f"{label} ({att.get('filename', path.name)}):"})
                media_notes.append({"label": label, "kind": "audio", "filename": path.name})
            elif kind == "video":
                vid_idx += 1
                label = f"<Video {vid_idx}>"
                trim_start, trim_end = self._attachment_trim(att)
                native_inline = use_ninfer and path.stat().st_size <= _NINFER_INLINE_VIDEO_MAX_BYTES
                range_note = ""
                if trim_end is not None and not native_inline:
                    range_note = f" [reference trimmed to {trim_start or 0.0:.1f}-{trim_end:.1f}s]"
                parts.append({"type": "text", "text": f"{label} ({att.get('filename', path.name)}):{range_note}"})
                if use_ninfer and path.stat().st_size <= _NINFER_INLINE_VIDEO_MAX_BYTES:
                    v_uri = _encode_video_data_uri(path)
                    parts.append({"type": "video_url", "video_url": {"url": v_uri}})
                    media_notes.append(
                        {
                            "label": label,
                            "kind": "video",
                            "filename": path.name,
                            "transport": "ninfer_native_video_url",
                        }
                    )
                else:
                    v_parts, v_meta = extract_glimmer_video_parts(
                        path,
                        fps=self.config.video_fps,
                        max_frames=self.config.video_max_frames,
                        stamp_every=self.config.glimmer_stamp_every,
                        start_s=trim_start or 0.0,
                        end_s=trim_end,
                    )
                    parts.extend(v_parts)
                    media_notes.append({"label": label, "kind": "video", "filename": path.name, **v_meta})

        if text.strip():
            parts.append({"type": "text", "text": text.strip()})
        return parts, media_notes

    @staticmethod
    def _attachment_trim(att: dict[str, Any]) -> tuple[float | None, float | None]:
        """Validated (start_s, end_s) trim from an attachment dict, else (None, None)."""
        try:
            start = float(att.get("trim_start", 0.0) or 0.0)
            end = att.get("trim_end")
            end = float(end) if end is not None else None
        except (TypeError, ValueError):
            return None, None
        if end is not None and end > max(0.0, start):
            return max(0.0, start), end
        return None, None

    @staticmethod
    def _attachment_sig(attachments: list[dict[str, Any]] | None) -> tuple[str, ...]:
        sig: list[str] = []
        for a in attachments or []:
            p = a.get("path")
            if p and Path(p).is_file():
                key = str(a.get("id") or p)
                try:
                    ts = float(a.get("trim_start", 0.0) or 0.0)
                    te = a.get("trim_end")
                    if te is not None and float(te) > max(0.0, ts):
                        key += f"@{max(0.0, ts):.3f}-{float(te):.3f}"
                except (TypeError, ValueError):
                    pass
                sig.append(key)
        return tuple(sig)

    def build_messages_with_history(
        self,
        sys_prompt: str,
        history: list[dict[str, Any]],
        user_text: str,
        attachments: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Build multi-turn chat messages preserving visual references with stable KV prefixes."""
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        seen_sigs: set[tuple[str, ...]] = set()
        last_injected_sig: tuple[str, ...] = ()

        for m in history[-10:]:
            role = m.get("role")
            if role not in ("user", "assistant"):
                continue
            content = str(m.get("content") or "")
            if role == "user":
                m_atts = m.get("attachments") or []
                sig = self._attachment_sig(m_atts)
                if sig and sig not in seen_sigs:
                    parts, _ = self.build_multimodal_user_content(content, m_atts)
                    if parts:
                        messages.append({"role": "user", "content": parts})
                        seen_sigs.add(sig)
                        last_injected_sig = sig
                        continue
            if content:
                messages.append({"role": role, "content": content})

        att_list = attachments or []
        cur_sig = self._attachment_sig(att_list)
        effective_text = user_text.strip()
        if not effective_text and att_list:
            effective_text = (
                "Analyze the attached reference media in detail in your thinking and craft a "
                "ready-to-render MiniMax H3 prompt strictly following the official guide."
            )

        media_notes: list[dict[str, Any]] = []
        if cur_sig and cur_sig != last_injected_sig:
            prompt_text = (
                f"Active reference media updated:\n{effective_text}"
                if last_injected_sig and effective_text
                else effective_text
            )
            parts, media_notes = self.build_multimodal_user_content(prompt_text, att_list)
            messages.append({"role": "user", "content": parts})
        else:
            messages.append(
                {
                    "role": "user",
                    "content": effective_text
                    or "Refine the MiniMax H3 prompt based on the attached reference media and conversation above.",
                }
            )
        return messages, media_notes

    def build_chat_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Construct OpenAI-compatible Chat Completions payload tailored for llama.cpp or ninfer-serve."""
        effort = (self.config.reasoning_strength or "high").strip().lower()
        payload: dict[str, Any] = {
            "model": self.config.active_model_id(),
            "messages": messages,
            "stream": True,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": int(self.config.max_tokens),
            "stream_options": {"include_usage": True},
        }
        if self.config.backend == "ninfer":
            # ninfer-serve accepts reasoning_effort natively and rejects conflicting enable_thinking
            if effort not in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
                effort = "high"
            payload["reasoning_effort"] = effort
        else:
            payload["chat_template_kwargs"] = {"reasoning_strength": effort}
        return payload

    async def stream_chat(
        self,
        history: list[dict[str, Any]],
        user_text: str,
        attachments: list[dict[str, Any]] | None = None,
        *,
        preset: str = "auto_official",
        custom_system_prompt: str | None = None,
        default_mode: str = "REF2VA",
        default_duration: float = 8.0,
        default_aspect_ratio: str = "9:16",
        default_megapixels: float | None = None,
        default_steps: int | None = None,
        default_snap: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Acquire Berth LLM turn and stream reasoning + content deltas as dicts."""
        if cancel_event and cancel_event.is_set():
            yield {"type": "cancelled"}
            return
        backend_label = "ninfer-serve" if self.config.backend == "ninfer" else "llama.cpp"
        yield {"type": "status", "message": f"Acquiring Berth GPU lease for {backend_label} ({self.config.active_model_id()})..."}
        turn = await self.berth.acquire_llm_turn()
        model_id = self.config.active_model_id()
        if turn.get("mode") == "berth_gateway" and model_id not in await self.berth.served_model_ids():
            yield {"type": "status", "message": f"Engine starting, loading {model_id} into VRAM..."}
            waited = 0.0
            while True:
                if cancel_event and cancel_event.is_set():
                    yield {"type": "cancelled"}
                    return
                await asyncio.sleep(MODEL_SERVED_POLL_S)
                waited += MODEL_SERVED_POLL_S
                if model_id in await self.berth.served_model_ids():
                    break
                if waited >= MODEL_SERVED_TIMEOUT_S:
                    raise RuntimeError(
                        f"LLM engine is not serving {model_id!r} after {int(MODEL_SERVED_TIMEOUT_S)}s. "
                        "The engine may have failed to load (wrong model path, OOM) or berth.toml "
                        "registers a different model id; berth GET /v1/models lists what is served."
                    )
                if int(waited) % MODEL_SERVED_STATUS_EVERY_S == 0:
                    yield {"type": "status", "message": f"Loading {model_id} into VRAM... ({int(waited)}s)"}
        if cancel_event and cancel_event.is_set():
            yield {"type": "cancelled"}
            return

        att_list = attachments or []
        sys_prompt, guide_kind = build_system_prompt(
            preset,
            mode=default_mode,
            duration=default_duration,
            aspect_ratio=default_aspect_ratio,
            attachments=att_list,
            custom_system_prompt=custom_system_prompt,
            megapixels=default_megapixels,
            steps=default_steps,
            h3_snap_mode=default_snap,
        )
        yield {
            "type": "status",
            "message": f"Lease active ({turn['mode']} · {backend_label}); guide={guide_kind}, thinking={self.config.reasoning_strength}...",
        }

        loop = asyncio.get_running_loop()
        messages, media_notes = await loop.run_in_executor(
            None, self.build_messages_with_history, sys_prompt, history, user_text, att_list
        )
        if cancel_event and cancel_event.is_set():
            yield {"type": "cancelled"}
            return
        if media_notes:
            yield {"type": "vision_prepared", "media": media_notes}

        payload = self.build_chat_payload(messages)
        url = f"{turn['base_url'].rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json", **turn.get("headers", {})}

        t0 = time.monotonic()
        reasoning_buf: list[str] = []
        content_buf: list[str] = []
        in_think_tag = False
        completion_tokens = 0
        prompt_tokens = 0

        timeout = aiohttp.ClientTimeout(total=600, sock_read=240)
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.post(url, json=payload, headers=headers) as resp:
                if resp.status != 200:
                    err_txt = await resp.text()
                    raise RuntimeError(f"LLM backend ({backend_label}) HTTP {resp.status}: {err_txt[:800]}")

                while True:
                    if cancel_event and cancel_event.is_set():
                        yield {"type": "cancelled"}
                        return
                    if cancel_event is not None:
                        read_task = asyncio.create_task(resp.content.readline())
                        cancel_task = asyncio.create_task(cancel_event.wait())
                        done_tasks, pending_tasks = await asyncio.wait(
                            {read_task, cancel_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for pt in pending_tasks:
                            pt.cancel()
                            try:
                                await pt
                            except asyncio.CancelledError:
                                pass
                        if cancel_task in done_tasks:
                            yield {"type": "cancelled"}
                            return
                        raw_line = read_task.result()
                    else:
                        raw_line = await resp.content.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    if line.startswith(":"):
                        yield {"type": "status", "message": line.lstrip(": ").strip()}
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    if "error" in chunk:
                        err_obj = chunk["error"]
                        msg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
                        raise RuntimeError(f"LLM stream error: {msg}")

                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                        prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if r_piece:
                        reasoning_buf.append(r_piece)
                        completion_tokens += 1
                        yield {"type": "reasoning_delta", "delta": r_piece}

                    c_piece = delta.get("content") or ""
                    if c_piece:
                        if "<think>" in c_piece:
                            in_think_tag = True
                            c_piece = c_piece.replace("<think>", "")
                        if "</think>" in c_piece:
                            before, after = c_piece.split("</think>", 1)
                            if before:
                                reasoning_buf.append(before)
                                yield {"type": "reasoning_delta", "delta": before}
                            in_think_tag = False
                            c_piece = after
                        if c_piece:
                            if in_think_tag:
                                reasoning_buf.append(c_piece)
                                yield {"type": "reasoning_delta", "delta": c_piece}
                            else:
                                content_buf.append(c_piece)
                                yield {"type": "content_delta", "delta": c_piece}

        elapsed = max(0.05, time.monotonic() - t0)
        full_content = "".join(content_buf)
        full_reasoning = "".join(reasoning_buf)
        if completion_tokens == 0:
            completion_tokens = max(1, (len(full_content) + len(full_reasoning)) // 4)
        if not full_content.strip() and not full_reasoning.strip():
            raise RuntimeError(
                "LLM returned an empty completion (no content choices). The prompt likely exceeded "
                "the engine context — e.g. a long reference video expanded to too many vision tokens — "
                "or the slot was evicted mid-stream. Retry with shorter references or a larger context window."
            )

        parsed = parse_h3_response(
            full_content,
            default_mode=default_mode,
            default_duration=default_duration,
            default_aspect_ratio=default_aspect_ratio,
        )
        yield {
            "type": "done",
            "reasoning": full_reasoning,
            "content": full_content,
            "parsed": {
                "mode": parsed.mode,
                "duration": parsed.duration,
                "aspect_ratio": parsed.aspect_ratio,
                "enhanced_prompt": parsed.enhanced_prompt,
                "guide": guide_kind,
            },
            "metrics": {
                "backend": self.config.backend,
                "model": self.config.active_model_id(),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "elapsed_s": round(elapsed, 2),
                "tok_per_s": round(completion_tokens / elapsed, 1),
            },
        }


def load_vision_llm(config: LLMConfig, berth: BerthClient) -> VisionLLMClient:
    return VisionLLMClient(config=config, berth=berth)
