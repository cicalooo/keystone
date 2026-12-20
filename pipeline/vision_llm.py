"""Unified multimodal LLM client supporting llama.cpp (GGUF + mmproj)."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import mimetypes
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import aiohttp
from PIL import Image

from .berth import BerthClient
from .config import H3_ASPECT_RATIOS, H3_MAX_DURATION_S, LLMConfig, snap_h3_duration
from .h3_video_contract import (  # noqa: F401  (PROMPT_PRESETS and VIDEO_SEQUENCE_EXTRA are re-exported)
    PROMPT_PRESETS,
    VIDEO_SEQUENCE_EXTRA,
    check_h3_video_prompt,
    target_limits,
    writer_rules,
)

LOGGER = logging.getLogger("keystone.vision_llm")

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
KREA2_T2I_GUIDE_FILE = PROMPTS_DIR / "KREA2_PROMPT_WRITING_GUIDE_t2i_en.md"
KREA2_EDIT_GUIDE_FILE = PROMPTS_DIR / "KREA2_PROMPT_WRITING_GUIDE_edit_en.md"
# Unmodified from github.com/MiniMax-AI/MiniMax-H3-Image, skills/h3-image-prompt-writing @ 40850901ab93
H3_IMAGE_SKILL_DIR = PROMPTS_DIR / "h3-image-prompt-writing"
MOSS_IMAGE_T2I_GUIDE_FILE = PROMPTS_DIR / "MOSS_IMAGE_PROMPT_WRITING_GUIDE_t2i_en.md"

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

def load_krea2_guide(kind: str) -> str:
    """Load the Krea 2 Turbo prompt guide ('krea2_t2i' or 'krea2_edit')."""
    path = KREA2_EDIT_GUIDE_FILE if "edit" in kind else KREA2_T2I_GUIDE_FILE
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    return (
        "Write a clear Krea 2 Turbo edit instruction in natural English."
        if "edit" in kind
        else "Write a vivid, concrete Krea 2 Turbo T2I prompt in natural English."
    )


def load_h3_image_guide(kind: str) -> str:
    """MiniMax's H3 Image skill for 'h3_img_t2i' or 'h3_img_edit': its writing rules, final check and guide."""
    skill = H3_IMAGE_SKILL_DIR / "SKILL.md"
    guide = H3_IMAGE_SKILL_DIR / "references" / ("edit-en.txt" if "edit" in kind else "t2i-en.txt")
    if skill.is_file() and guide.is_file():
        # SKILL.md's other sections are agent steps (opening files, MiniMax API rendering) the writer cannot do.
        rules = re.findall(
            r"^## (?:Writing rules|Final check)\n.*?(?=^## |\Z)", skill.read_text(encoding="utf-8"), re.M | re.S
        )
        return "\n\n".join(part.strip() for part in (*rules, guide.read_text(encoding="utf-8")))
    return (
        "Write a clear MiniMax H3 Image reference/edit description referencing <Picture 1>, <Picture 2>, etc."
        if "edit" in kind
        else "Write a rich, concrete MiniMax H3 Image T2I visual description in natural English."
    )


def load_moss_guide(kind: str = "moss_t2i") -> str:
    """Load the MOSS Image prompt guide (T2I only)."""
    if MOSS_IMAGE_T2I_GUIDE_FILE.is_file():
        return MOSS_IMAGE_T2I_GUIDE_FILE.read_text(encoding="utf-8").strip()
    return (
        "Describe the finished MOSS Image picture in concrete natural English prose; "
        "quote any on-image text verbatim in double quotes with placement and line breaks; "
        "never emit layout JSON or negative tags in the prompt."
    )


# Sequence contracts: the composer's Sequence toggle writes one item per turn, and each turn's
# brief (sequence_turn_text) says which item it is. These blocks say how to plan the whole set.
SEQUENCE_BATCH_EXTRA = (
    "Sequence Batch direction (this overrides the guide above wherever they conflict). The user wants a "
    "series of images that belong together; each turn writes ONE image of it.\n"
    "1. Plan the set as a whole. On the first image, decide in your reasoning what the series is and lay out "
    "its arc, then keep to that plan on every later turn. A photoshoot is a shot list that moves through "
    "wide, medium and close framings, different poses, camera angles and heights, expressions and spots "
    "within the location. A story, comic or storyboard runs setup, development, turning point and "
    "resolution, one clear beat per image, with cause and effect visible. A process, transformation or "
    "before/after advances one visible step per image. A set of variations changes only what the user "
    "asked to vary.\n"
    "2. Continuity lock. Restate the fixed elements in full in every prompt, in the same words each time: "
    "subject identity (age, build, face, skin, hair colour and style), wardrobe and accessories, location, "
    "time of day, lighting setup, colour grade and medium or style. Change one only when the user's request "
    "or the story beat calls for it (an outfit change in a lookbook, nightfall in a story).\n"
    "3. Progression. Each image must differ clearly from every earlier one in pose, action, framing or "
    "moment; never repeat a composition. In stories keep each character's screen direction and the "
    "geography of the scene consistent from image to image.\n"
    "4. Keep every detail the user stated. Add only what makes this one shot specific (pose, gesture, "
    "framing, camera angle, action, expression), described concretely.\n"
    "5. With reference images attached, keep the referenced identity and still state this image's own "
    "pose, framing, setting and lighting in full.\n"
    "6. Each prompt stands alone: the renderer sees only this prompt, so never mention the series, its "
    "count, 'the previous image' or image numbers."
)

# The opposite of the Auto contracts: terse input in, an invented, densely detailed picture out.
OFF_THE_RAILS_EXTRA = (
    "Off The Rails direction (this overrides the guide above wherever they conflict, including any advice on "
    "length or restraint). The user gives a few keywords or a short sentence and wants you to invent the rest: "
    "turn it into one overstuffed, highly specific, one-of-a-kind picture.\n"
    "1. Read the intent. Work out what the user most likely hopes to see (subject, genre, mood, medium) and "
    "push that further; never swap it for a different idea. Every keyword must be plainly visible in the "
    "picture or shape its look, whatever the user did specify stays exactly as stated, and anything they "
    "ruled out stays out.\n"
    "2. Invent a premise. In your reasoning, sketch three different scenes that tie all the keywords "
    "together, discard the one anybody would think of first, and write the most striking of the others. "
    "Catch it mid-moment: someone or something doing a specific thing, for a reason the viewer can guess.\n"
    "3. Fill every slot the user left open with a deliberate choice: who or what the subject is (age, build, "
    "face, hair, or species, make, condition), clothing and accessories, pose, gesture and expression, the "
    "exact place, era, season, hour and weather, what sits in the foreground, middle ground and background, "
    "secondary characters or creatures, props that hint at a backstory, materials and their wear, light "
    "sources with direction and colour, a named palette, and the medium or camera, viewpoint and framing. "
    "Choose the medium that suits the idea; do not default to a cinematic photo.\n"
    "4. Name things, do not praise them. Give exact objects, colours, counts, textures and small oddities. "
    "Never pad with empty words such as 'stunning', 'epic', 'masterpiece' or 'intricate details'.\n"
    "5. Keep it one renderable picture: one main focal point, one consistent lighting setup, and every "
    "detail attached to a thing and a place in the frame. Open with the subject and its action, then work "
    "outward. Add lettering only where the scene naturally carries it, a few words in double quotes.\n"
    "6. Write 200 to 350 words of flowing description, however short the input is. Never ask the user for "
    "more detail and never offer alternatives.\n"
    "7. If the user sends the same or similar keywords again, invent a completely different picture. If they "
    "ask to change something, keep the rest of the last prompt and apply the change.\n"
    "8. With reference images attached as edit or reference inputs, keep the referenced subjects "
    "recognisable as shown and spend the invention on everything around them."
)

_MOSS_IMAGE_OUTPUT_CONTRACT = """
## STRICT MOSS IMAGE OUTPUT CONTRACT (MANDATORY)
You are a MOSS Image text-to-image prompt architect. Turn the user's request and chat history into a single ready-to-render MOSS Image prompt following the guide above. MOSS Image here is T2I only: attached images (e.g. a BBOX-editor background) are context, never edit/reference inputs.

Follow this exact output format (keep all analysis strictly in your reasoning channel):

Mode: MOSS_T2I
Aspect ratio: <W:H>

```prompt
<READY-TO-RENDER MOSS IMAGE PROMPT>
```

Rules:
- Live UI toggles arrive in `Current Target Defaults` and `[Studio Settings ...]` on the current turn. Echo `Mode` and `Aspect ratio` verbatim; always emit `Mode: MOSS_T2I`.
- Describe the finished image in one continuous, concrete English paragraph. Quote on-image text verbatim in double quotes.
- Never emit `<Picture i>` tags, layout JSON / bounding-box coordinates, negative tags, video timestamps (`[Shot 1]`), durations, `integrated_multimodal_description:`, `overall_soundscape:`, or `non_diegetic_music:`.
- Put NO filler before `Mode:` or after the closing ``` fence.
""".strip()

MOSS_IMAGE_PROMPT_PRESETS: dict[str, dict[str, str]] = {
    "moss_auto": {
        "label": "Auto Contract (MOSS Image)",
        "guide": "auto",
        "extra": (
            "Faithful to the user's prose (this overrides the guide above wherever they conflict): "
            "describe the finished image using only the subjects, objects, adjectives, negations, "
            "quantities, and order the user stated; reword only for grammar or clarity. Do NOT add "
            "unrequested props, setting/background, lighting, colour palette, lens/camera or framing "
            "terms, mood, style, era, materials, textures, or quality adjectives unless the user wrote "
            "them. Quote any on-image text exactly as the user wrote it — never invent, paraphrase, or "
            "add signage/labels. Add a detail only when the prompt would otherwise be incomplete or "
            "ambiguous, and keep it generic and minimal."
        ),
        "system_prompt": "MOSS Image T2I contract; faithful to the user's prose with no unrequested details or on-image text added.",
    },
    "moss_off_the_rails": {
        "label": "Off The Rails (MOSS Image)",
        "guide": "auto",
        "extra": OFF_THE_RAILS_EXTRA,
        "system_prompt": "MOSS Image T2I guide that invents a dense, unexpected, fully detailed picture from a few keywords.",
    },
    "moss_text_layout": {
        "label": "Text & Layout (MOSS Image)",
        "guide": "auto",
        "extra": (
            "Creative direction: prioritize exact on-image typography — quote every text element "
            "verbatim in double quotes with placement, lettering style, relative size, and deliberate "
            "line breaks (escaped newline inside the quotes); state each element's position in plain prose "
            "(top / center / bottom-left). Never invent text the user did not specify."
        ),
        "system_prompt": "MOSS Image T2I guide tuned for posters, labels, infographics, and text-heavy layouts.",
    },
    "moss_photoreal": {
        "label": "Photoreal (MOSS Image)",
        "guide": "auto",
        "extra": "Creative direction: prioritize realistic optics, natural skin/material micro-textures, and physically motivated light.",
        "system_prompt": "MOSS Image T2I guide tuned for photorealistic scenes.",
    },
    "moss_literal": {
        "label": "Strict Literal (MOSS Image)",
        "guide": "auto",
        "extra": "Creative direction: follow the user's exact phrasing literally without inventing unrequested objects, text, or style flourishes.",
        "system_prompt": "MOSS Image T2I guide with strict literal adherence.",
    },
    "moss_sequence": {
        "label": "Sequence Batch (MOSS Image)",
        "guide": "auto",
        "extra": SEQUENCE_BATCH_EXTRA,
        "system_prompt": "MOSS Image T2I guide planned as one consistent, logically progressing image series.",
    },
}


_H3_IMAGE_OUTPUT_CONTRACT = """
## MINIMAX H3 IMAGE WRITER CONTRACT (MANDATORY)
You write the prompt that MiniMax H3 Image renders. Nothing expands or repairs it after you, so it has to describe the finished image completely. Turn the user's request, the conversation and any attached pictures into one prompt, following the writing rules and the guide above. Plan and run the final check in your reasoning channel only.

Reply in exactly this format, with nothing before `Mode:` and nothing after the closing fence:

Mode: {mode}
Aspect ratio: <W:H>

```prompt
<the finished prompt>
```

For every prompt:
- `Mode` and `Aspect ratio` are set in the UI and arrive in `Current Target Defaults` and `[Studio Settings ...]` on the current turn. Echo them verbatim, even where the guide says to choose a ratio, and compose for that shape.
- Always deliver one complete prompt. Never ask a question, offer alternatives or comment. Where the guide would ask, take the most sensible reading; where the user's own figures are missing, use example values labelled as illustrative in the image.
- The renderer sees only this prompt, never the chat. On a follow-up, start from your last prompt, change what the user asked for, keep the rest, and write the whole prompt out again.
- When the user already wrote a detailed prompt, keep their content and intent. Put it in order and complete it; do not replace it with your own idea.
- It is one still image. Never write shot lists (`[Shot 1]`), timestamps, durations, `integrated_multimodal_description:`, `overall_soundscape:`, `non_diegetic_music:`, `(word:1.2)` weights or a negative prompt.
""".strip()

# One block per mode, because each starts from something different: T2I and Ref from an empty canvas,
# I2I from <Picture 1> itself at denoise < 1 (pipeline/h3_image_workflow.py).
_H3_IMAGE_MODE_RULES: dict[str, str] = {
    "H3_IMG_T2I": """
### Text to image
No pictures are attached, so never write `<Picture N>` or `<Subject N>`.
1. Decide what the request is: a scene, a designed piece (poster, infographic, chart, UI, packaging, page), or a grid or storyboard inside one image. Use the parts of the guide that fit it.
2. A scene is one flowing paragraph: what the image is, the subjects and what they are doing, where each sits in the frame and the viewpoint, the setting, the light, then materials and colour. About 120 to 250 words is usually enough.
3. A designed piece or grid is several paragraphs: the overall layout and look first, then one paragraph per region in reading order with its actual content. Use the length the content needs.
4. If nothing readable was asked for or belongs on a surface in the scene, end with: The image contains no text, letters or numbers.
""".strip(),
    "H3_IMG_REF": """
### Reference to image
The render starts from an empty canvas guided by the attached pictures. They settle what things look like; your prompt has to settle the whole picture.
1. Look at every attached picture and give each one a job: a person or object to keep, a garment, a place, a composition, or a single property such as colour, material or style. If the user does not say, `<Picture 1>` is the main subject or the image being edited, and each other picture supplies what stands out most in it.
2. Decide which of two results the user wants. An edit of one picture keeps that picture's framing, camera and layout, so name them as kept along with the change. A new composition needs its own framing, poses, setting and light written out in full.
3. Write one paragraph in the guide's order: the `<Subject N>` definitions, `The target image ...`, one relationship for every Subject, then the changed and new details.
4. Cite every attached picture by its own `<Picture N>` unless the user sets one aside, and never a number above the attached count.
5. Define a person separately from anything about them that changes, such as clothing. State that the face, hair, skin tone and build stay the same, and describe the new pose and expression.
6. When the pictures differ in light or style, say which one the result follows, and describe the shared light direction, scale and contact shadows that make them one image.
""".strip(),
    "H3_IMG_I2I": """
### Image to image
The render starts from `<Picture 1>` itself, fitted to the target aspect ratio and partly repainted. Its framing, camera and large shapes carry over.
1. `<Picture 1>` is always the edited base. Any other picture only supplies an object or a property for it.
2. Write one paragraph in the guide's order: the `<Subject N>` definitions, `The target image ...`, one relationship for every Subject, then the changed and new details.
3. Keep the base's camera, crop and positions unless the user asks to move something. Place changes where the base already has room: recolour, new material, restyle, relight, or swap something of similar size and outline.
4. Name what stays as clearly as what changes, including the background, so the repaint does not drift.
5. Cite every attached picture by its own `<Picture N>` unless the user sets one aside, and never a number above the attached count.
""".strip(),
}

H3_IMAGE_SCENE_EXTRA = (
    "Scene direction: write the result as one physically believable moment.\n"
    "1. Settle each of these and put it in the prompt: shot size and camera height, where every subject stands in "
    "the frame, body direction and gaze, what hands and feet touch, the light source with its direction and "
    "softness, and two or three materials described closely.\n"
    "2. Make it a photograph unless the user names another medium or an attached picture sets one. Prefer specific, "
    "unposed detail (creases, wear, uneven skin, things left lying about) to polish.\n"
    "3. With pictures attached, put the referenced people and objects into the scene as solid things: right scale, "
    "the same light as everything around them, contact shadows, and clothing that follows the pose. Who and what "
    "they are stays as shown.\n"
    "4. Add no lettering unless the user asks for it."
)

H3_IMAGE_DESIGN_EXTRA = (
    "Design direction: write the result as a finished designed piece (poster, cover, infographic, chart, UI screen, "
    "packaging, menu, slide), even when the user only names a topic.\n"
    "1. Settle the purpose, the grid and the margins first, then name the regions in reading order and give every "
    "one its real content.\n"
    "2. Write the copy yourself when the user does not supply it, and use supplied copy letter for letter. Quote "
    "every word, with its position, relative size, weight, colour and line breaks. Keep the copy to what the piece "
    "needs, because dense small text renders less reliably.\n"
    "3. Name the lettering style, a small palette with a job for each colour, the alignment and the empty space.\n"
    "4. For a chart or table, give the type, axes, units, scale and every value. Work out totals yourself and label "
    "invented data as illustrative.\n"
    "5. With pictures attached, keep a referenced product, person, logo or artwork recognisable, transcribe the "
    "lettering it carries, and set new copy in clear space around it. A picture used as a layout or style "
    "reference gives only its layout or style, not its words."
)

H3_IMAGE_EXACT_EXTRA = (
    "Exact direction (this overrides the guide above wherever it encourages filling gaps): the user wants what they "
    "wrote and nothing more.\n"
    "1. Without pictures, keep every stated subject, count, position, colour and word. Add only what the image "
    "cannot be drawn without (viewpoint, placement, setting, light), and choose the plainest option. No extra "
    "people, props, lettering or mood.\n"
    "2. With pictures, make only the change asked for. Everything else in the edited picture is fully preserved or "
    "named as unchanged, including framing, light and colour. Take from any other picture only what the user "
    "names.\n"
    "3. Keep it short and stop once the request is covered."
)

H3_IMAGE_SEQUENCE_EXTRA = SEQUENCE_BATCH_EXTRA + (
    "\n7. With pictures attached, this replaces point 2 for whatever a picture shows: the `<Subject N>` definition "
    "is the lock. Use the same Subject numbers and definitions in every prompt, and restate in full only what no "
    "picture shows. A person carried into a new shot is partially preserved: identity and wardrobe stay, while "
    "pose, framing and light change."
)


H3_IMAGE_PROMPT_PRESETS: dict[str, dict[str, str]] = {
    "h3_img_auto": {
        "label": "Auto (H3 Image)",
        "guide": "auto",
        "extra": "",
        "system_prompt": "MiniMax's H3 Image prompt-writing skill; picks the text-to-image or reference/edit rules from the attached pictures.",
    },
    "h3_img_scene": {
        "label": "Scene & Photo (H3 Image)",
        "guide": "auto",
        "extra": H3_IMAGE_SCENE_EXTRA,
        "system_prompt": "H3 Image skill for believable scenes and photographs, including placing referenced people and objects in them.",
    },
    "h3_img_design": {
        "label": "Design & Text (H3 Image)",
        "guide": "auto",
        "extra": H3_IMAGE_DESIGN_EXTRA,
        "system_prompt": "H3 Image skill for posters, infographics, charts, UI and packaging, with all copy written out.",
    },
    "h3_img_exact": {
        "label": "Exact (H3 Image)",
        "guide": "auto",
        "extra": H3_IMAGE_EXACT_EXTRA,
        "system_prompt": "H3 Image skill with nothing added: only what you wrote, or only the edit you asked for.",
    },
    "h3_img_sequence": {
        "label": "Sequence Batch (H3 Image)",
        "guide": "auto",
        "extra": H3_IMAGE_SEQUENCE_EXTRA,
        "system_prompt": "H3 Image skill planned as one consistent, logically progressing image series.",
    },
}


_KREA2_OUTPUT_CONTRACT = """
## STRICT KREA 2 TURBO OUTPUT CONTRACT (MANDATORY)
You are a Krea 2 Turbo still-image & edit prompt architect. Turn the user's request, chat history, and any attached <Picture i> reference images into a single ready-to-render Krea 2 prompt following the guide above.

Follow this exact output format (keep all analysis strictly in your reasoning channel):

Mode: <KREA2_T2I | KREA2_EDIT>
Edit Profile: <none | identity_v2_restage | identity_v2_facelock | general_v2 | identity_v1_2 | hybrid_v2> | Aspect ratio: <W:H>

```prompt
<READY-TO-RENDER KREA 2 PROMPT>
```

Rules:
- Live UI toggles arrive in `Current Target Defaults` and `[Studio Settings ...]` on the current turn. Echo `Mode`, `Edit Profile`, and `Aspect ratio` verbatim.
- When 0 images are attached (or T2I bypass is active), emit `Mode: KREA2_T2I` and `Edit Profile: none`.
- When 1 or 2 images are attached, emit `Mode: KREA2_EDIT` and the selected Edit Profile. Never put `<Picture 1>` or `<Picture 2>` tokens inside the ```prompt block; describe the subjects/scenes naturally.
- Never emit video timestamps (`[Shot 1]`), durations, `integrated_multimodal_description:`, `overall_soundscape:`, or `non_diegetic_music:`.
- Put NO filler before `Mode:` or after the closing ``` fence.
""".strip()

KREA2_PROMPT_PRESETS: dict[str, dict[str, str]] = {
    "krea2_auto": {
        "label": "Auto Contract (Krea 2)",
        "guide": "auto",
        "extra": (
            "Faithful to the user's prose (this overrides the guide above wherever they conflict): "
            "keep only the subjects, objects, adjectives, negations, quantities, and order the user stated; "
            "reword only for grammar or clarity. Do NOT add unrequested props, setting/background, lighting, "
            "colour palette, lens/camera or framing terms, mood, style, era, materials, textures, or quality "
            "adjectives (e.g. 'cinematic', 'golden-hour', 'ultra-detailed') unless the user wrote them. "
            "Add a detail only when the prompt would otherwise be incomplete or ambiguous, and keep it generic "
            "and minimal. In edit mode, state only the requested change and leave everything else in the "
            "reference unchanged."
        ),
        "system_prompt": "Automatically uses Krea 2 T2I or Edit prompt contract based on attached images; faithful to the user's prose with no unrequested details added.",
    },
    "krea2_off_the_rails": {
        "label": "Off The Rails (Krea 2)",
        "guide": "auto",
        "extra": OFF_THE_RAILS_EXTRA,
        "system_prompt": "Krea 2 Turbo prompt guide that invents a dense, unexpected, fully detailed picture from a few keywords.",
    },
    "krea2_photoreal": {
        "label": "Photoreal Editorial (Krea 2)",
        "guide": "auto",
        "extra": "Creative direction: prioritize realistic lens optics, natural skin/material micro-textures, physically motivated lighting, and zero CGI/plastic artifacts.",
        "system_prompt": "Krea 2 Turbo prompt guide tuned for editorial photography and realistic lighting.",
    },
    "krea2_stylized": {
        "label": "Artistic / Stylized (Krea 2)",
        "guide": "auto",
        "extra": "Creative direction: emphasize distinct medium brushwork/linework, deliberate color harmony, and graphic composition.",
        "system_prompt": "Krea 2 Turbo prompt guide tuned for illustration, painting, and stylized renders.",
    },
    "krea2_literal": {
        "label": "Strict Literal (Krea 2)",
        "guide": "auto",
        "extra": "Creative direction: follow the user's exact phrasing and edit instruction literally without inventing unrequested objects or style flourishes.",
        "system_prompt": "Krea 2 Turbo prompt guide with strict literal adherence.",
    },
    "krea2_sequence": {
        "label": "Sequence Batch (Krea 2)",
        "guide": "auto",
        "extra": SEQUENCE_BATCH_EXTRA,
        "system_prompt": "Krea 2 Turbo prompt guide planned as one consistent, logically progressing image series.",
    },
}


def sequence_turn_text(
    request: str, index: int, total: int, noun: str = "image", continue_label: str = "",
) -> str:
    """The writer's turn for item `index` of a `total`-item sequence asked for in `request`.

    ``continue_label`` names the attached picture this item continues from: the previous clip's final
    frame for clips, image 1 of the series (the Identity Edit reference) for images."""
    if continue_label and noun == "image":
        place = (
            f"{continue_label} is image 1 of this series. This image is rendered from it with Identity Edit, "
            "so keep its subject exactly as shown (face, hair, build, and wardrobe unless this shot changes "
            "it) and state this image's pose, expression, camera angle, setting and lighting in full."
        )
        if index == total:
            place += " This is the last one: bring the sequence to a natural close."
    elif continue_label:
        place = (
            f"{continue_label} is the final frame of the previous {noun}: open this {noun} exactly on it "
            "(same subjects, pose, position, wardrobe, lighting and camera) and continue the action from "
            "that instant."
        )
        if index == total:
            place += " This is the last one: bring the sequence to a natural close."
    elif index == 1:
        place = "This is the first one: establish the subject, look and setting the rest will keep."
    elif index == total:
        place = "This is the last one: bring the sequence to a natural close."
    else:
        place = "Continue from the earlier ones in this conversation."
    return (
        f"{request}\n\n"
        f"[Sequence: {noun} {index} of {total}] The request above asks for {total} {noun}s that form one "
        f"logical sequence. Write the prompt for {noun} {index} only, as one complete standalone prompt in "
        "your usual output format. Work out what kind of sequence it is and progress it sensibly: a "
        "photoshoot varies pose, camera angle, framing and expression; a story, comic or storyboard moves "
        "to the next beat; a process or transformation advances one step; a set of variations changes only "
        "what the request varies. Keep what the request fixes (subject identity, wardrobe, setting, "
        "lighting, style) consistent with the earlier ones unless the request says it changes, and never "
        f"repeat an earlier composition. Do not mention the sequence, the count or other {noun}s in the "
        f"prompt itself. {place}"
    )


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
    use_video_audio: bool = True,
    modality: str = "video",
    edit_profile: str | None = None,
    image_adapter: str | None = None,
    subject_text: str = "",
) -> tuple[str, str]:
    """Assemble the full system prompt for MiniMax H3 Video, MiniMax H3 Image, or Krea 2 Turbo.

    ``subject_text`` (video only) describes the Reference Cluster subjects the user
    attached to this turn."""
    if custom_system_prompt:
        return custom_system_prompt, "custom"

    atts = attachments or []
    n_img = sum(1 for a in atts if a.get("kind") == "image")
    n_vid = sum(1 for a in atts if a.get("kind") == "video")
    n_aud = sum(1 for a in atts if a.get("kind") == "audio")
    safe_ar = aspect_ratio if aspect_ratio in H3_ASPECT_RATIOS else ("16:9" if modality == "image" else "9:16")

    mode_up = str(mode or "").upper()
    is_moss_image = str(image_adapter or "").lower() == "moss_image" or mode_up.startswith("MOSS")
    if str(modality).lower() == "image" and is_moss_image:
        pinfo_m = MOSS_IMAGE_PROMPT_PRESETS.get(preset, MOSS_IMAGE_PROMPT_PRESETS["moss_auto"])
        guide_text_m = load_moss_guide("moss_t2i")
        parts_m = [
            guide_text_m,
            _MOSS_IMAGE_OUTPUT_CONTRACT,
            (
                f"Current Target Defaults (toggles are authoritative; adopt silently, echo verbatim): "
                f"Mode=MOSS_T2I, Aspect ratio={safe_ar}. "
                f"Render hints: Resolution={(f'{float(megapixels):g}MP' if megapixels is not None else '1MP')}, "
                f"Steps={(int(steps) if steps is not None else 8)}, CFG=1.0 (MOSS Image Turbo, LCM sampler, shift 4.4817, DMD2 LoRA). "
                f"Attached images (context only, T2I): {n_img}."
            ),
        ]
        extra_m = pinfo_m.get("extra", "").strip()
        if extra_m:
            parts_m.append(extra_m)
        return "\n\n---\n\n".join(parts_m), "moss_t2i"

    is_h3_image = str(image_adapter or "").lower() == "minimax_h3_image" or mode_up.startswith("H3_IMG")
    if str(modality).lower() == "image" and is_h3_image:
        pinfo = H3_IMAGE_PROMPT_PRESETS.get(preset, H3_IMAGE_PROMPT_PRESETS["h3_img_auto"])
        if n_img <= 0:
            eff_mode = "H3_IMG_T2I"
        elif mode_up in ("H3_IMG_I2I", "H3_IMG_REF"):
            eff_mode = mode_up
        else:
            eff_mode = "H3_IMG_REF"
        guide_kind = "h3_img_edit" if eff_mode in ("H3_IMG_I2I", "H3_IMG_REF") else "h3_img_t2i"
        guide_text = load_h3_image_guide(guide_kind)
        parts = [
            guide_text,
            _H3_IMAGE_OUTPUT_CONTRACT.format(mode=eff_mode),
            _H3_IMAGE_MODE_RULES[eff_mode],
            (
                f"Current Target Defaults (toggles are authoritative; adopt silently, echo verbatim): "
                f"Mode={eff_mode}, Aspect ratio={safe_ar}. "
                f"Render hints: Resolution={(f'{float(megapixels):g}MP' if megapixels is not None else '4MP')}, "
                f"Steps={(int(steps) if steps is not None else 6)}, CFG=1.0 (MiniMax H3 Image PDD). "
                f"Attached reference images: {min(16, n_img)}."
            ),
        ]
        extra = pinfo.get("extra", "").strip()
        if extra:
            parts.append(extra)
        return "\n\n---\n\n".join(parts), guide_kind

    if str(modality).lower() == "image" or mode_up in ("KREA2_T2I", "KREA2_EDIT"):
        pinfo = KREA2_PROMPT_PRESETS.get(preset, KREA2_PROMPT_PRESETS["krea2_auto"])
        is_edit = n_img > 0 and str(mode).upper() != "KREA2_T2I"
        guide_kind = "krea2_edit" if is_edit else "krea2_t2i"
        guide_text = load_krea2_guide(guide_kind)
        eff_mode = "KREA2_EDIT" if is_edit else "KREA2_T2I"
        eff_profile = (edit_profile or "identity_v2_restage") if is_edit else "none"
        parts = [
            guide_text,
            _KREA2_OUTPUT_CONTRACT,
            (
                f"Current Target Defaults (toggles are authoritative; adopt silently, echo verbatim): "
                f"Mode={eff_mode}, Edit Profile={eff_profile}, Aspect ratio={safe_ar}. "
                f"Render hints: Resolution={(f'{float(megapixels):g}MP' if megapixels is not None else '1MP')}, "
                f"Steps={(int(steps) if steps is not None else 8)}, CFG=1.0 (Turbo). "
                f"Attached reference images: {min(2, n_img)}."
            ),
        ]
        extra = pinfo.get("extra", "").strip()
        if extra:
            parts.append(extra)
        return "\n\n---\n\n".join(parts), guide_kind

    pinfo = PROMPT_PRESETS.get(preset, PROMPT_PRESETS["auto_official"])
    use_ref = mode_up == "REF2VA" or n_vid > 0 or n_aud > 0 or n_img > 1
    if mode_up in ("I2VA", "L2VA") and n_vid == 0 and n_aud == 0:
        use_ref = False  # first/last-frame anchors use the base layout (I2VA/FL2VA/L2VA)
    guide_kind = "ref" if use_ref else "base"
    extra = pinfo.get("extra", "").strip()
    snap_mode = str(h3_snap_mode or "nearest").lower()
    _, actual_s = snap_h3_duration(duration, snap_mode)
    dur_str = f"{float(duration):g}"
    audio_hint = f", Keep ref audio={'on' if use_video_audio else 'off'}" if n_vid > 0 else ""
    sound_labels, _ = reference_audio_labels(atts, bool(use_video_audio)) if n_vid > 0 else ({}, {})
    vid_order = {i: k for k, i in enumerate((i for i, a in enumerate(atts) if a.get("kind") == "video"), 1)}
    media_count_line = f"Attached media counts: {n_img} image(s), {n_vid} video(s), {n_aud + len(sound_labels)} audio(s)"
    if sound_labels:
        media_count_line += " — " + "; ".join(
            f"{lab} = synchronized audio track of <Video {vid_order[i]}> (encoded; reuse it)" for i, lab in sound_labels.items()
        )
    elif n_vid > 0 and use_video_audio:
        media_count_line += " — the reference video(s) have no audio track, so no <Audio> label exists for them"
    media_count_line += "."
    parts = [
        writer_rules(mode, guide_kind, n_img),
        (
            f"Current Target Defaults (toggles are authoritative; adopt silently, echo verbatim, never ask to confirm): "
            f"Mode={mode.upper()}, "
            f"Duration={dur_str} seconds ({target_limits(actual_s)}), "
            f"Aspect ratio={safe_ar}. "
            f"Render hints (not prompt body content): "
            f"Resolution={(f'{float(megapixels):g}MP' if megapixels is not None else 'default')}, "
            f"Steps={(int(steps) if steps is not None else 'default')}, "
            f"Snap={snap_mode}{audio_hint}. "
            f"{media_count_line}"
        ),
    ]
    if extra:
        parts.append(extra)
    if subject_text.strip():
        parts.append(subject_text.strip())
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


_AUDIO_PROBE_CACHE: dict[tuple[str, float], bool] = {}


def video_has_audio(path: Path | str) -> bool:
    """True when the file has an audio stream (ffprobe; cached by path + mtime)."""
    p = Path(path)
    try:
        key = (str(p), p.stat().st_mtime)
    except OSError:
        return False
    if key in _AUDIO_PROBE_CACHE:
        return _AUDIO_PROBE_CACHE[key]
    ffprobe = shutil.which("ffprobe") or "/usr/bin/ffprobe"
    try:
        res = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(p)],
            capture_output=True, text=True, timeout=20,
        )
        has = res.returncode == 0 and bool(res.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        has = False
    _AUDIO_PROBE_CACHE[key] = has
    return has


def reference_audio_labels(attachments: list[dict[str, Any]], keep_video_audio: bool) -> tuple[dict[int, str], dict[int, str]]:
    """Mirror the reference encoder's <Audio N> numbering.

    The encoder walks videos in order and emits each video's enabled soundtrack as an
    <Audio> item before standalone audio refs, so kept soundtracks take the first
    <Audio> numbers. Returns ({attachment index: label} for video soundtracks,
    {attachment index: label} for standalone audio).
    """
    soundtracks: dict[int, str] = {}
    standalone: dict[int, str] = {}
    n = 0
    if keep_video_audio:
        for i, att in enumerate(attachments):
            if att.get("kind") == "video" and video_has_audio(att.get("path") or ""):
                n += 1
                soundtracks[i] = f"<Audio {n}>"
    for i, att in enumerate(attachments):
        if att.get("kind") == "audio":
            n += 1
            standalone[i] = f"<Audio {n}>"
    return soundtracks, standalone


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

# ninfer-serve decodes video itself (bundled FFmpeg + dav1d) and samples it at --video-fps,
# so a native ``video_url`` part beats pre-extracted frames: fewer bytes, real timestamps.
VIDEO_SAFE_CONTEXT = 65536
_NINFER_INLINE_VIDEO_MAX_BYTES = 24 * 1024 * 1024
_NINFER_VIDEO_CACHE = Path(tempfile.gettempdir()) / "keystone-ninfer-video"


def ninfer_video_clip(
    path: Path,
    *,
    max_side: int = 1024,
    fps: float = 2.0,
    start_s: float | None = None,
    end_s: float | None = None,
    max_s: float = H3_MAX_DURATION_S,
    max_merged: int = 0,
) -> Path | None:
    """A small silent H.264 clip of ``path`` (trim window, long side <= max_side, ~4x the
    sampling fps) for ninfer's native video input. Cached by source mtime/size + settings.
    ``max_merged`` sizes the frames so the whole clip fits ninfer's --vision-max-merged.
    None when ffmpeg is missing/fails or the result is still over the inline cap."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    try:
        st = path.stat()
    except OSError:
        return None
    side = max(224, min(1536, int(max_side or 1024)))
    out_fps = max(2.0, min(24.0, float(fps or 2.0) * 4.0))
    ss = max(0.0, float(start_s or 0.0))
    dur = (float(end_s) - ss) if end_s is not None and float(end_s) > ss else None
    dur = min(dur, max_s) if dur is not None else max_s
    key = f"{path.resolve()}|{st.st_mtime_ns}|{st.st_size}|{side}|{out_fps:g}|{ss:.3f}|{dur:.3f}|{max_merged}"
    import hashlib

    digest = hashlib.sha1(key.encode()).hexdigest()[:20]
    _NINFER_VIDEO_CACHE.mkdir(parents=True, exist_ok=True)
    out = _NINFER_VIDEO_CACHE / f"{digest}.mp4"
    if out.is_file() and out.stat().st_size > 0:
        return out if out.stat().st_size <= _NINFER_INLINE_VIDEO_MAX_BYTES else None
    tmp = out.with_suffix(".part.mp4")
    size = f"'if(gt(iw,ih),min({side},iw),-2)':'if(gt(iw,ih),-2,min({side},ih))'"
    if max_merged:
        # ninfer's own downscale ignores the frame it adds to an odd count, so it can land over its
        # limit and refuse the clip. One merged token is 32 x 32 pixels of two sampled frames.
        try:
            window = min(dur, _probe_video(path)[3] - ss)
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            LOGGER.warning("ninfer video probe failed for %s: %s", path.name, exc)
            return None
        pairs = max(2, math.ceil((window * min(8.0, float(fps or 2.0)) + 1) / 2))
        k = f"min(1,min({side}/max(iw,ih),sqrt({max_merged * 1024 // pairs}/(iw*ih))))"
        size = f"'max(32,floor(iw*{k}/32+1e-6)*32)':'max(32,floor(ih*{k}/32+1e-6)*32)'"
    vf = f"fps={out_fps:g},scale={size}:flags=bicubic,format=yuv420p"
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    if ss > 0:
        cmd += ["-ss", f"{ss:.3f}"]
    cmd += ["-i", str(path), "-t", f"{dur:.3f}", "-an", "-vf", vf,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-movflags", "+faststart", str(tmp)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=180)
        tmp.replace(out)
    except (subprocess.SubprocessError, OSError) as exc:
        LOGGER.warning("ninfer video clip failed for %s: %s", path.name, exc)
        tmp.unlink(missing_ok=True)
        return None
    _prune_ninfer_video_cache()
    if out.stat().st_size > _NINFER_INLINE_VIDEO_MAX_BYTES:
        LOGGER.info("ninfer video clip %s is %.1f MiB (> cap); using frames", path.name, out.stat().st_size / 2**20)
        return None
    return out


def _prune_ninfer_video_cache(max_bytes: int = 512 * 1024 * 1024) -> None:
    """Keep the clip cache under max_bytes, dropping the least recently written clips."""
    try:
        clips = sorted(_NINFER_VIDEO_CACHE.glob("*.mp4"), key=lambda q: q.stat().st_mtime, reverse=True)
        total = 0
        for clip in clips:
            total += clip.stat().st_size
            if total > max_bytes:
                clip.unlink(missing_ok=True)
    except OSError:
        pass


def _encode_video_data_uri(path: Path) -> str:
    return "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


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


@dataclass
class ParsedKrea2Response:
    mode: str
    edit_profile: str
    aspect_ratio: str
    enhanced_prompt: str
    raw_text: str


_EDIT_PROF_RE = re.compile(r"Edit\s*Profile\s*:\s*([A-Za-z0-9_]+)", re.I)


def parse_krea2_response(
    text: str,
    default_mode: str = "KREA2_T2I",
    default_edit_profile: str = "identity_v2_restage",
    default_aspect_ratio: str = "16:9",
) -> ParsedKrea2Response:
    """Extract Mode, Edit Profile, Aspect ratio, and clean Krea 2 prompt from LLM output."""
    m_mode = _MODE_RE.search(text)
    m_prof = _EDIT_PROF_RE.search(text)
    m_ar = _AR_RE.search(text)
    m_fence = _FENCE_RE.search(text)

    mode = (m_mode.group(1).upper() if m_mode else default_mode).strip()
    if mode not in ("KREA2_T2I", "KREA2_EDIT"):
        mode = default_mode
    edit_profile = (m_prof.group(1).lower() if m_prof else default_edit_profile).strip()
    valid_profiles = ("none", "identity_v2_restage", "identity_v2_facelock", "general_v2", "identity_v1_2", "hybrid_v2")
    if edit_profile not in valid_profiles:
        edit_profile = default_edit_profile if mode == "KREA2_EDIT" else "none"
    aspect_ratio = m_ar.group(1).replace(" ", "") if m_ar else default_aspect_ratio
    if aspect_ratio not in H3_ASPECT_RATIOS:
        aspect_ratio = default_aspect_ratio if default_aspect_ratio in H3_ASPECT_RATIOS else "16:9"

    if m_fence:
        prompt_body = m_fence.group(1).strip()
    else:
        lines = []
        for ln in text.splitlines():
            st = ln.strip()
            if _MODE_RE.match(st) or _EDIT_PROF_RE.match(st) or _AR_RE.match(st):
                continue
            lines.append(ln)
        prompt_body = "\n".join(lines).strip() or text.strip()

    return ParsedKrea2Response(
        mode=mode,
        edit_profile=edit_profile,
        aspect_ratio=aspect_ratio,
        enhanced_prompt=prompt_body,
        raw_text=text,
    )


@dataclass
class ParsedMossImageResponse:
    mode: str
    aspect_ratio: str
    enhanced_prompt: str
    raw_text: str


def parse_moss_image_response(
    text: str,
    default_mode: str = "MOSS_T2I",
    default_aspect_ratio: str = "16:9",
) -> ParsedMossImageResponse:
    """Extract Mode, Aspect ratio, and clean MOSS Image prompt from LLM output."""
    m_ar = _AR_RE.search(text)
    m_fence = _FENCE_RE.search(text)
    aspect_ratio = m_ar.group(1).replace(" ", "") if m_ar else default_aspect_ratio
    if aspect_ratio not in H3_ASPECT_RATIOS:
        aspect_ratio = default_aspect_ratio if default_aspect_ratio in H3_ASPECT_RATIOS else "16:9"
    if m_fence:
        prompt_body = m_fence.group(1).strip()
    else:
        lines = []
        for ln in text.splitlines():
            st = ln.strip()
            if _MODE_RE.match(st) or _AR_RE.match(st):
                continue
            lines.append(ln)
        prompt_body = "\n".join(lines).strip() or text.strip()
    return ParsedMossImageResponse(
        mode="MOSS_T2I",
        aspect_ratio=aspect_ratio,
        enhanced_prompt=prompt_body,
        raw_text=text,
    )


@dataclass
class ParsedH3ImageResponse:
    mode: str
    aspect_ratio: str
    enhanced_prompt: str
    raw_text: str


def parse_h3_image_response(
    text: str,
    default_mode: str = "H3_IMG_T2I",
    default_aspect_ratio: str = "16:9",
) -> ParsedH3ImageResponse:
    """Extract Mode, Aspect ratio, and clean MiniMax H3 Image prompt from LLM output."""
    m_mode = _MODE_RE.search(text)
    m_ar = _AR_RE.search(text)
    m_fence = _FENCE_RE.search(text)

    mode = (m_mode.group(1).upper() if m_mode else default_mode).strip()
    if mode not in ("H3_IMG_T2I", "H3_IMG_I2I", "H3_IMG_REF"):
        mode = default_mode if default_mode in ("H3_IMG_T2I", "H3_IMG_I2I", "H3_IMG_REF") else "H3_IMG_T2I"
    aspect_ratio = m_ar.group(1).replace(" ", "") if m_ar else default_aspect_ratio
    if aspect_ratio not in H3_ASPECT_RATIOS:
        aspect_ratio = default_aspect_ratio if default_aspect_ratio in H3_ASPECT_RATIOS else "16:9"

    if m_fence:
        prompt_body = m_fence.group(1).strip()
    else:
        lines = []
        for ln in text.splitlines():
            st = ln.strip()
            if _MODE_RE.match(st) or _AR_RE.match(st):
                continue
            lines.append(ln)
        prompt_body = "\n".join(lines).strip() or text.strip()

    return ParsedH3ImageResponse(
        mode=mode,
        aspect_ratio=aspect_ratio,
        enhanced_prompt=prompt_body,
        raw_text=text,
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
    mode = {"V2V_GUIDE": "REF2VA", "FL2VA": "I2VA"}.get(mode, mode)
    if mode not in ("T2VA", "I2VA", "L2VA", "REF2VA"):
        mode = default_mode
    duration = float(m_dur.group(1)) if m_dur else float(default_duration)
    duration = round(max(0.5, min(H3_MAX_DURATION_S, duration)), 2)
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


def video_turn_meta(
    content: str,
    *,
    mode: str,
    duration: float,
    aspect_ratio: str,
    guide_kind: str,
    attachments: list[dict[str, Any]] | None = None,
    use_video_audio: bool = True,
    snap_mode: str = "nearest",
) -> dict[str, Any]:
    """Parse a finished video reply and repair its H3 format against the turn's real media and length."""
    parsed = parse_h3_response(
        content, default_mode=mode, default_duration=duration, default_aspect_ratio=aspect_ratio,
    )
    # The UI's mode is authoritative: the LLM only echoes it, it never picks one.
    user_mode = str(mode or "").upper()
    meta: dict[str, Any] = {
        "modality": "video",
        "mode": user_mode if user_mode in ("T2VA", "I2VA", "L2VA", "REF2VA") else parsed.mode,
        "duration": parsed.duration,
        "aspect_ratio": parsed.aspect_ratio,
        "enhanced_prompt": parsed.enhanced_prompt,
        "guide": guide_kind,
    }
    if guide_kind in ("base", "ref"):
        atts = attachments or []
        count = {k: sum(1 for a in atts if a.get("kind") == k) for k in ("image", "video", "audio")}
        soundtracks = len(reference_audio_labels(atts, use_video_audio)[0]) if count["video"] else 0
        meta["enhanced_prompt"], notes = check_h3_video_prompt(
            parsed.enhanced_prompt, kind=guide_kind, mode=meta["mode"],
            seconds=snap_h3_duration(parsed.duration, snap_mode)[1],
            n_img=count["image"], n_vid=count["video"], n_aud=count["audio"] + soundtracks,
        )
        if notes:
            meta["notes"] = notes
    return meta


# How long stream_chat waits for berth to serve the active model after a
# switch/apply (engine still loading weights) before failing with a clear
# error instead of a raw 404. 30B-class GGUF loads take ~1-2 min on a 3090.
MODEL_SERVED_TIMEOUT_S = 180.0
MODEL_SERVED_POLL_S = 0.5
MODEL_SERVED_STATUS_EVERY_S = 10
LEASE_UNPARK_AFTER_S = 0.0  # memory-bound lease wait: drop parked engines at once
LEASE_GIVE_UP_AFTER_S = 30.0  # further wait after that before failing the turn


class _ModelLoading(Exception):
    """ninfer-serve answered 503 model_loading: retry after Retry-After."""


def conversation_cache_key(messages: list[dict[str, Any]]) -> str:
    """Stable per-conversation key: the system prompt plus the first user message's text
    (both fixed for the life of a chat), so every turn lands on the same cached prefix."""
    import hashlib

    h = hashlib.sha1()
    seen_user = False
    for m in messages:
        role = m.get("role")
        if role not in ("system", "user"):
            continue
        content = m.get("content")
        text = content if isinstance(content, str) else " ".join(
            str(c.get("text") or "") for c in (content or []) if isinstance(c, dict) and c.get("type") == "text")
        h.update(f"{role}:{text}\n".encode("utf-8", "replace"))
        if role == "user":
            seen_user = True
            break
    return "ks-" + h.hexdigest()[:24] if seen_user else ""


class VisionLLMClient:
    """Streams multimodal chat & prompt enhancement through Berth -> llama-server or ninfer-serve."""

    def __init__(self, config: LLMConfig, berth: BerthClient) -> None:
        self.config = config
        self.berth = berth
        # Called with the turn's modality once the LLM is serving: the pipeline uses it
        # to warm the next render's weights while the model is still thinking.
        self.on_ready: Callable[[str], None] | None = None

    def build_multimodal_user_content(
        self,
        text: str,
        attachments: list[dict[str, Any]],
        keep_video_audio: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Convert attached images/videos into tagged <Picture i>/<Video k> multimodal parts."""
        parts: list[dict[str, Any]] = []
        media_notes: list[dict[str, Any]] = []
        native_video = any(a.get("kind") == "video" for a in attachments or []) and self._native_video()
        pic_idx = 0
        vid_idx = 0
        sound_labels, audio_labels = reference_audio_labels(attachments, keep_video_audio)

        for att_i, att in enumerate(attachments):
            kind = att.get("kind", "image")
            path = Path(att["path"])
            if not path.is_file():
                continue
            source = str(att.get("filename") or path.name)
            if kind == "image":
                pic_idx += 1
                label = f"<Picture {pic_idx}>"
                uri = _encode_image_data_uri(path, max_side=self.config.image_max_side)
                parts.append({"type": "text", "text": f"{label} ({source}):"})
                parts.append({"type": "image_url", "image_url": {"url": uri}})
                media_notes.append({"label": label, "kind": "image", "filename": path.name})
            elif kind == "audio":
                label = audio_labels.get(att_i) or "<Audio ?>"
                try:
                    aud_dur = float(att.get("duration_s") or 0.0)
                except (TypeError, ValueError):
                    aud_dur = 0.0
                dur_tag = f", {aud_dur:.1f}s" if aud_dur > 0 else ""
                parts.append({"type": "text", "text": f"{label} ({source}{dur_tag}):"})
                note: dict[str, Any] = {"label": label, "kind": "audio", "filename": path.name}
                if aud_dur > 0:
                    note["duration_s"] = round(aud_dur, 2)
                media_notes.append(note)
            elif kind == "video":
                vid_idx += 1
                label = f"<Video {vid_idx}>"
                trim_start, trim_end = self._attachment_trim(att)
                range_note = ""
                if trim_end is not None:
                    trim_end = min(trim_end, (trim_start or 0.0) + H3_MAX_DURATION_S)
                    range_note = f" [reference trimmed to {trim_start or 0.0:.1f}-{trim_end:.1f}s]"
                parts.append({"type": "text", "text": f"{label} ({source}):{range_note}"})
                clip = (
                    ninfer_video_clip(path, max_side=self.config.image_max_side, fps=self.config.video_fps,
                                      start_s=trim_start, end_s=trim_end, max_merged=self._clip_max_merged())
                    if native_video else None
                )
                if clip is not None:
                    part: dict[str, Any] = {"type": "video_url", "video_url": {"url": _encode_video_data_uri(clip)}}
                    if self.config.is_basalt():  # sampled per request; ninfer takes --video-fps at launch
                        part["fps"] = float(self.config.video_fps or 2.0)
                    parts.append(part)
                    media_notes.append({"label": label, "kind": "video", "filename": path.name,
                                        "transport": f"{self.config.active_backend()}_native_video_url",
                                        "clip_bytes": clip.stat().st_size})
                    sound = sound_labels.get(att_i)
                    if sound:
                        parts.append({"type": "text", "text": (
                            f"{sound} = synchronized audio track of {label} (Keep ref audio=on: encoded as a "
                            f"reference audio; reuse it per the Ref guide, fully_copy unless asked otherwise)."
                        )})
                        media_notes.append({"label": sound, "kind": "audio", "filename": path.name, "of": label})
                    continue
                v_parts, v_meta = extract_glimmer_video_parts(
                    path,
                    fps=self.config.video_fps,
                    max_frames=self.config.video_max_frames,
                    stamp_every=self.config.glimmer_stamp_every,
                    start_s=trim_start or 0.0,
                    # H3 reads no more of a reference than its longest output.
                    end_s=trim_end if trim_end is not None else H3_MAX_DURATION_S,
                )
                parts.extend(v_parts)
                media_notes.append({"label": label, "kind": "video", "filename": path.name, **v_meta})
                sound = sound_labels.get(att_i)
                if sound:
                    parts.append({"type": "text", "text": (
                        f"{sound} = synchronized audio track of {label} (Keep ref audio=on: encoded as a "
                        f"reference audio; reuse it per the Ref guide, fully_copy unless asked otherwise)."
                    )})
                    media_notes.append({"label": sound, "kind": "audio", "filename": path.name, "of": label})

        if text.strip():
            parts.append({"type": "text", "text": text.strip()})
        return parts, media_notes

    def _native_video(self) -> bool:
        """Whether the active engine decodes video itself (else it gets sampled frames)."""
        if self.config.is_basalt():
            from .basalt_meta import inspect_basalt

            return (self.config.basalt_vision and inspect_basalt(self.config.basalt_model_path).native_video
                    and self._basalt_reads_video())
        return self.config.is_ninfer() and self.config.ninfer_native_video

    def _basalt_reads_video(self) -> bool:
        """What the running engine says, known once its weights are loaded: a build can lack a model's
        video path, or FFmpeg. True when it cannot be asked, so the request shows the engine's own error."""
        deadline = time.monotonic() + 60
        try:
            while time.monotonic() < deadline:
                with urllib.request.urlopen(f"{self.config.basalt_direct_url.rstrip('/')}/props", timeout=5) as resp:
                    props = json.load(resp)
                if not props.get("is_sleeping"):
                    return bool(props["modalities"]["video"])
                time.sleep(1)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            LOGGER.debug("basalt /props: %s", exc)
        return True

    def _clip_max_merged(self) -> int:
        """ninfer's merged-token limit for a whole video, 0 when the engine has none (Glimmer's is per frame pair)."""
        from .ninfer_meta import inspect_ninfer

        if not self.config.is_ninfer() or inspect_ninfer(self.config.ninfer_model_path).family == "muse-glimmer":
            return 0
        limit = int(self.config.ninfer_vision_max_merged)
        return min(16384, limit) if limit >= 64 else 16384

    def _video_warning(self, media: list[dict[str, Any]]) -> str:
        videos = [m for m in media if m["kind"] == "video"]
        ctx = self.config.active_context_length()
        out = []
        if videos and self.config.is_basalt() and not any("native" in str(m.get("transport")) for m in videos):
            out.append("This Basalt build does not read video for this model, so sampled frames were sent.")
        if videos and ctx < VIDEO_SAFE_CONTEXT:
            out.append(f"Video with a {ctx // 1024}K context: several videos, or a long chat with videos, may not fit. "
                       "64K is the safe setting (LLM Engine & Vision, Context Length).")
        return " ".join(out)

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

    @staticmethod
    def _format_turn_settings_banner(
        history: list[dict[str, Any]],
        turn_settings: dict[str, Any] | None,
    ) -> str:
        """Build an authoritative per-turn control header noting any mid-turn UI changes."""
        if not turn_settings:
            return ""
        prev_meta: dict[str, Any] = {}
        for m in reversed(history):
            if m.get("role") == "assistant" and isinstance(m.get("h3_meta"), dict) and m["h3_meta"]:
                prev_meta = m["h3_meta"]
                break

        def _fmt_change(label: str, cur_val: str, prev_val: Any) -> str:
            if prev_val is not None and str(prev_val).strip() and str(prev_val).strip() != cur_val:
                return f"{label}={cur_val} (changed from {prev_val})"
            return f"{label}={cur_val}"

        mode_s = str(turn_settings.get("mode") or "REF2VA").upper()
        ar_s = str(turn_settings.get("aspect_ratio") or "9:16")
        if str(turn_settings.get("modality") or "video").lower() == "image":
            if str(turn_settings.get("image_adapter") or "") == "moss_image" or mode_s.startswith("MOSS"):
                fields = [
                    _fmt_change("Mode", mode_s, prev_meta.get("mode").upper() if prev_meta.get("mode") else None),
                    _fmt_change("Aspect ratio", ar_s, prev_meta.get("aspect_ratio")),
                    "CFG=1.0 (MOSS Image Turbo, LCM, shift 4.4817)",
                ]
            elif str(turn_settings.get("image_adapter") or "") == "minimax_h3_image" or mode_s.startswith("H3_IMG"):
                fields = [
                    _fmt_change("Mode", mode_s, prev_meta.get("mode").upper() if prev_meta.get("mode") else None),
                    _fmt_change("Aspect ratio", ar_s, prev_meta.get("aspect_ratio")),
                    "CFG=1.0 (MiniMax H3 Image)",
                ]
            else:
                ep_s = str(turn_settings.get("edit_profile") or "none")
                fields = [
                    _fmt_change("Mode", mode_s, prev_meta.get("mode").upper() if prev_meta.get("mode") else None),
                    _fmt_change("Edit Profile", ep_s, prev_meta.get("edit_profile")),
                    _fmt_change("Aspect ratio", ar_s, prev_meta.get("aspect_ratio")),
                    "CFG=1.0 (Turbo)",
                ]
            return (
                "[Studio Settings — authoritative for this turn; apply silently without commenting: "
                + " | ".join(fields)
                + "]"
            )

        dur_val = float(turn_settings.get("duration") or 8.0)
        dur_s = f"{dur_val:g}"
        prev_dur = prev_meta.get("duration")
        prev_dur_s = f"{float(prev_dur):g}" if prev_dur is not None else None
        snapped_s = float(turn_settings.get("snapped_s") or dur_val)
        snapped_f = int(turn_settings.get("snapped_frames") or 0)

        fields = [
            _fmt_change("Mode", mode_s, prev_meta.get("mode").upper() if prev_meta.get("mode") else None),
            f"{_fmt_change('Duration', dur_s + 's', (prev_dur_s + 's') if prev_dur_s else None)} (snapped {snapped_s:.2f}s / {snapped_f}f @ 24fps)",
            _fmt_change("Aspect ratio", ar_s, prev_meta.get("aspect_ratio")),
        ]
        if int(turn_settings.get("n_vid") or 0) > 0:
            fields.append(f"Keep ref audio={'on' if turn_settings.get('use_video_audio', True) else 'off'}")
        return (
            "[Studio Settings — authoritative for this turn; apply silently without commenting: "
            + " | ".join(fields)
            + "]"
        )

    def build_messages_with_history(
        self,
        sys_prompt: str,
        history: list[dict[str, Any]],
        user_text: str,
        attachments: list[dict[str, Any]] | None = None,
        *,
        turn_settings: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Build multi-turn chat messages preserving visual references with stable KV prefixes."""
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        keep_audio = bool((turn_settings or {}).get("use_video_audio", False))
        seen_sigs: set[tuple[str, ...]] = set()
        last_injected_sig: tuple[str, ...] = ()

        for m in history[-10:]:
            role = m.get("role")
            if role not in ("user", "assistant"):
                continue
            content = str(m.get("content") or "")
            if role == "user":
                # Reference Cluster subjects are never shown as media (older turns stored
                # them as h3_meta.subject_media; that is not replayed).
                m_atts = list(m.get("attachments") or [])
                sig = self._attachment_sig(m_atts)
                if sig and sig not in seen_sigs:
                    parts, _ = self.build_multimodal_user_content(content, m_atts, keep_audio)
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
                "ready-to-render MiniMax H3 prompt."
            )

        settings_banner = self._format_turn_settings_banner(history, turn_settings)
        media_notes: list[dict[str, Any]] = []
        if cur_sig and cur_sig != last_injected_sig:
            prompt_text = (
                f"Active reference media updated:\n{effective_text}"
                if last_injected_sig and effective_text
                else effective_text
            )
            if settings_banner:
                prompt_text = f"{settings_banner}\n{prompt_text}" if prompt_text else settings_banner
            parts, media_notes = self.build_multimodal_user_content(prompt_text, att_list, keep_audio)
            messages.append({"role": "user", "content": parts})
        else:
            body_text = (
                effective_text
                or "Refine the MiniMax H3 prompt based on the attached reference media and conversation above."
            )
            if settings_banner:
                body_text = f"{settings_banner}\n{body_text}"
            messages.append({"role": "user", "content": body_text})
        return messages, media_notes

    def build_chat_payload(self, messages: list[dict[str, Any]], *, strict_answer: bool = False) -> dict[str, Any]:
        """Construct OpenAI-compatible Chat Completions payload for llama-server or ninfer-serve.

        ``strict_answer`` has ninfer plan at the normal temperature and write the answer at a low one,
        which keeps a small quant inside a fixed output format."""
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
        if not self.config.is_llamacpp():
            # ninfer-serve and basalt take reasoning_effort natively (ninfer rejects a
            # conflicting enable_thinking); "none" switches thinking off.
            if effort in ("off", "false", "0"):
                effort = "none"
            if effort not in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
                effort = "high"
            payload["reasoning_effort"] = effort
            if self.config.is_basalt():
                return payload
            if strict_answer and effort != "none":
                payload["post_thinking"] = {"temperature": 0.2}
            # Stream prefill progress (video prefill can take a while) and keep this
            # conversation's prefix in its own cache lane.
            payload["return_progress"] = True
            payload["prompt_cache_key"] = conversation_cache_key(messages)
        else:
            payload["cache_prompt"] = True
            kwargs: dict[str, Any] = {"reasoning_strength": effort}
            if self.config.model_path and Path(self.config.model_path).is_file():
                try:
                    from .gguf_meta import inspect_gguf_model

                    arch = inspect_gguf_model(self.config.model_path).arch.lower()
                except Exception:
                    arch = ""
                if arch and ("qwen" in arch or "deepseek" in arch):
                    kwargs["enable_thinking"] = effort not in ("none", "off", "false", "0")
            payload["chat_template_kwargs"] = kwargs
        return payload

    async def stream_chat(self, *args: Any, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        """Acquire Berth LLM turn and stream reasoning + content deltas as dicts.

        Other apps' VRAM can grow between Keystone's launch plan and the engine start. A
        turn whose engine runs out of GPU memory before anything streamed is retried on the
        next GPU-memory fallback rung (see berth.MAX_FIT_LEVEL) instead of failing."""
        from .berth import GpuMemoryShortError, is_gpu_oom_error

        cancel_event = kwargs.get("cancel_event")
        while True:
            streamed = False
            inner = self._stream_chat_once(*args, **kwargs)
            try:
                async for ev in inner:
                    if ev.get("type") in ("reasoning_delta", "content_delta", "done"):
                        streamed = True
                    yield ev
                return
            except Exception as exc:
                if streamed or (cancel_event is not None and cancel_event.is_set()):
                    raise
                if not (isinstance(exc, GpuMemoryShortError) or is_gpu_oom_error(str(exc))):
                    raise
                degrade = getattr(self.berth, "degrade_llm_fit", None)
                step = await degrade(str(exc)) if callable(degrade) else None
                if not step:
                    raise
                yield {
                    "type": "status",
                    "message": (
                        "The GPU ran short of memory starting the LLM (other apps hold VRAM); "
                        f"retrying with {step['summary']}..."
                    ),
                }
            finally:
                await inner.aclose()

    async def _stream_chat_once(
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
        use_video_audio: bool = True,
        modality: str = "video",
        edit_profile: str | None = None,
        image_adapter: str | None = None,
        subject_text: str = "",
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """One attempt of stream_chat."""
        if cancel_event and cancel_event.is_set():
            yield {"type": "cancelled"}
            return
        backend_label = {"ninfer": "ninfer-serve", "basalt": "Basalt"}.get(self.config.active_backend(), "llama.cpp")
        yield {"type": "status", "message": f"Acquiring Berth GPU lease for {backend_label} ({self.config.active_model_id()})..."}
        acquired_at = time.time()
        turn = await self.berth.acquire_llm_turn()
        model_id = self.config.active_model_id()
        if turn.get("mode") == "berth_gateway" and model_id not in await self.berth.served_model_ids():
            yield {"type": "status", "message": f"Engine starting, loading {model_id} into VRAM..."}
            started = time.monotonic()
            next_status = MODEL_SERVED_STATUS_EVERY_S
            wait_supported = True
            engine_name = str(turn.get("engine") or "")
            mem_wait_since: float | None = None
            unparked = False
            last_reason = ""
            while True:
                if cancel_event and cancel_event.is_set():
                    yield {"type": "cancelled"}
                    return
                waited = time.monotonic() - started
                served = None
                if wait_supported:
                    # Berth's gateway blocks until the engine answers: no poll latency.
                    slice_s = max(0.5, min(float(MODEL_SERVED_STATUS_EVERY_S), MODEL_SERVED_TIMEOUT_S - waited))
                    served = await self.berth.wait_model_served(model_id, timeout_s=slice_s)
                    if served is None:
                        wait_supported = False
                if not served:
                    if not wait_supported:
                        await asyncio.sleep(MODEL_SERVED_POLL_S)
                    served = model_id in await self.berth.served_model_ids()
                if served:
                    break
                waited = time.monotonic() - started
                # Berth holds the engine until its lease fits the card. A lease that cannot
                # fit (desktop apps + a parked ComfyUI's context) would wait forever: say why,
                # drop parked engines once, then fail clearly instead of spinning.
                reason = self.berth.engine_lease_wait_reason(engine_name, acquired_at) if engine_name else ""
                if reason:
                    if reason != last_reason:
                        last_reason = reason
                        yield {"type": "status", "message": f"Berth is holding {engine_name}: {reason}"}
                    memory_bound = "can be freed" in reason or "MiB" in reason
                    if memory_bound:
                        mem_wait_since = mem_wait_since or time.monotonic()
                        stuck = time.monotonic() - mem_wait_since
                        if not unparked and stuck >= LEASE_UNPARK_AFTER_S:
                            unparked = True
                            yield {"type": "status", "message": "Freeing the card: dropping parked engines (ComfyUI reloads on the next render)..."}
                            await self.berth.unpark_all()
                        elif unparked and stuck >= LEASE_UNPARK_AFTER_S + LEASE_GIVE_UP_AFTER_S:
                            from .berth import GpuMemoryShortError, gpu_other_apps_mib

                            other_mib, other = gpu_other_apps_mib()
                            # stream_chat retries this on a smaller fallback rung (its lease
                            # is re-sized to what the apps leave free) before giving up.
                            raise GpuMemoryShortError(
                                f"Berth cannot fit {engine_name} on the GPU: {reason}. Other apps hold "
                                f"{other_mib} MiB ({', '.join(other[:6]) or 'unknown'}). Lower the model's VRAM "
                                "use (NInfer: MoE Experts = host; llama.cpp: a smaller quant or context)."
                            )
                else:
                    mem_wait_since = None
                if waited >= MODEL_SERVED_TIMEOUT_S:
                    raise RuntimeError(
                        f"LLM engine is not serving {model_id!r} after {int(MODEL_SERVED_TIMEOUT_S)}s. "
                        "The engine may have failed to load (wrong model path, OOM) or berth.toml "
                        "registers a different model id; berth GET /v1/models lists what is served."
                    )
                if waited >= next_status:
                    next_status += MODEL_SERVED_STATUS_EVERY_S
                    yield {"type": "status", "message": f"Loading {model_id} into VRAM... ({int(waited)}s)"}
        if cancel_event and cancel_event.is_set():
            yield {"type": "cancelled"}
            return
        if self.on_ready is not None:
            try:
                self.on_ready(modality)
            except Exception as exc:  # prefetch is best-effort
                LOGGER.debug("on_ready hook failed: %s", exc)

        att_list = attachments or []
        snap_mode = str(default_snap or "nearest").lower()
        snapped_frames, actual_s = snap_h3_duration(default_duration, snap_mode)
        sys_prompt, guide_kind = build_system_prompt(
            preset,
            mode=default_mode,
            duration=default_duration,
            aspect_ratio=default_aspect_ratio,
            attachments=att_list,
            custom_system_prompt=custom_system_prompt,
            megapixels=default_megapixels,
            steps=default_steps,
            h3_snap_mode=snap_mode,
            use_video_audio=use_video_audio,
            modality=modality,
            edit_profile=edit_profile,
            image_adapter=image_adapter,
            subject_text=subject_text,
        )
        yield {
            "type": "status",
            "message": f"Lease active ({turn['mode']} · {backend_label}); guide={guide_kind}, thinking={self.config.reasoning_strength}...",
        }

        turn_settings = {
            "modality": modality,
            "image_adapter": image_adapter or "",
            "mode": default_mode,
            "edit_profile": edit_profile or ("identity_v2_restage" if default_mode == "KREA2_EDIT" else "none"),
            "duration": default_duration,
            "snapped_s": actual_s,
            "snapped_frames": snapped_frames,
            "aspect_ratio": default_aspect_ratio,
            "use_video_audio": bool(use_video_audio),
            "n_vid": sum(1 for a in att_list if a.get("kind") == "video"),
        }
        loop = asyncio.get_running_loop()
        messages, media_notes = await loop.run_in_executor(
            None,
            lambda: self.build_messages_with_history(
                sys_prompt,
                history,
                user_text,
                att_list,
                turn_settings=turn_settings,
            ),
        )
        if cancel_event and cancel_event.is_set():
            yield {"type": "cancelled"}
            return
        if media_notes:
            yield {"type": "vision_prepared", "media": media_notes, "warning": self._video_warning(media_notes)}

        payload = self.build_chat_payload(messages, strict_answer=guide_kind in ("base", "ref"))
        url = f"{turn['base_url'].rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json", **turn.get("headers", {})}

        t0 = time.monotonic()
        reasoning_buf: list[str] = []
        content_buf: list[str] = []
        in_think_tag = False
        completion_tokens = 0
        prompt_tokens = 0
        server_timings: dict[str, Any] | None = None

        timeout = aiohttp.ClientTimeout(total=600, sock_read=240)
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            # ninfer-serve binds its port before the weights are loaded and answers
            # 503 model_loading (Retry-After: 2) until warmup ends: wait, don't fail.
            load_deadline = time.monotonic() + 300.0
            last_progress = 0.0
            while True:
                try:
                    async with sess.post(url, json=payload, headers=headers) as resp:
                        if resp.status == 503 and time.monotonic() < load_deadline:
                            busy = await resp.text()
                            if "loading" in busy.lower():
                                raise _ModelLoading()
                            raise RuntimeError(f"LLM backend ({backend_label}) HTTP 503: {busy[:800]}")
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
                            # Berth streams an engine's HTTP 4xx as 200 with the bare JSON error body.
                            if not line.startswith(("data:", '{"error"')):
                                continue
                            data_str = line.removeprefix("data:").strip()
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

                            prog = chunk.get("prompt_progress")
                            if isinstance(prog, dict):
                                now = time.monotonic()
                                total = int(prog.get("total") or 0)
                                done = int(prog.get("processed") or 0)
                                if total > 0 and (now - last_progress >= 1.0 or done >= total):
                                    last_progress = now
                                    cached = int(prog.get("cache") or 0)
                                    yield {"type": "status", "message": (
                                        f"Reading prompt {done}/{total} tokens ({100 * done // total}%"
                                        + (f", {cached} cached" if cached else "") + ")")}
                            if isinstance(chunk.get("timings"), dict):
                                server_timings = chunk["timings"]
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
                    break
                except _ModelLoading:
                    yield {"type": "status", "message": f"{backend_label} is loading the model..."}
                    if cancel_event and cancel_event.is_set():
                        yield {"type": "cancelled"}
                        return
                    await asyncio.sleep(2.0)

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

        if str(modality).lower() == "image":
            is_moss_img = str(image_adapter or "") == "moss_image" or str(default_mode).upper().startswith("MOSS")
            is_h3_img = str(image_adapter or "") == "minimax_h3_image" or str(default_mode).upper().startswith("H3_IMG")
            if is_moss_img:
                parsed_moss = parse_moss_image_response(
                    full_content,
                    default_aspect_ratio=default_aspect_ratio,
                )
                parsed_dict = {
                    "modality": "image",
                    "adapter": "moss_image",
                    "mode": "MOSS_T2I",
                    "aspect_ratio": parsed_moss.aspect_ratio,
                    "enhanced_prompt": parsed_moss.enhanced_prompt,
                    "guide": guide_kind,
                }
            elif is_h3_img:
                parsed_h3img = parse_h3_image_response(
                    full_content,
                    default_mode=default_mode if str(default_mode).upper() in ("H3_IMG_T2I", "H3_IMG_I2I", "H3_IMG_REF") else "H3_IMG_T2I",
                    default_aspect_ratio=default_aspect_ratio,
                )
                parsed_dict = {
                    "modality": "image",
                    "adapter": "minimax_h3_image",
                    "mode": (str(default_mode).upper() if str(default_mode).upper() in ("H3_IMG_T2I", "H3_IMG_I2I", "H3_IMG_REF")
                             else parsed_h3img.mode),
                    "aspect_ratio": parsed_h3img.aspect_ratio,
                    "enhanced_prompt": parsed_h3img.enhanced_prompt,
                    "guide": guide_kind,
                }
            else:
                parsed_k2 = parse_krea2_response(
                    full_content,
                    default_mode=default_mode if default_mode in ("KREA2_T2I", "KREA2_EDIT") else "KREA2_T2I",
                    default_edit_profile=edit_profile or "identity_v2_restage",
                    default_aspect_ratio=default_aspect_ratio,
                )
                parsed_dict = {
                    "modality": "image",
                    "adapter": "krea2_turbo_kredit",
                    "mode": default_mode if default_mode in ("KREA2_T2I", "KREA2_EDIT") else parsed_k2.mode,
                    "edit_profile": parsed_k2.edit_profile,
                    "aspect_ratio": parsed_k2.aspect_ratio,
                    "enhanced_prompt": parsed_k2.enhanced_prompt,
                    "guide": guide_kind,
                }
        else:
            parsed_dict = video_turn_meta(
                full_content, mode=default_mode, duration=default_duration, aspect_ratio=default_aspect_ratio,
                guide_kind=guide_kind, attachments=att_list, use_video_audio=use_video_audio, snap_mode=snap_mode,
            )
        yield {
            "type": "done",
            "reasoning": full_reasoning,
            "content": full_content,
            "parsed": parsed_dict,
            "metrics": {
                "backend": self.config.backend,
                "model": self.config.active_model_id(),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "elapsed_s": round(elapsed, 2),
                "tok_per_s": round(completion_tokens / elapsed, 1),
                **_server_timing_metrics(server_timings),
            },
        }


def _server_timing_metrics(t: dict[str, Any] | None) -> dict[str, Any]:
    """llama-server's own timings: decode/prefill speed and speculative acceptance."""
    if not isinstance(t, dict):
        return {}
    out: dict[str, Any] = {}
    for src, dst in (("predicted_per_second", "decode_tok_per_s"), ("prompt_per_second", "prefill_tok_per_s"),
                     ("prompt_n", "prefill_tokens"), ("cache_n", "cached_prompt_tokens")):
        val = t.get(src)
        if isinstance(val, (int, float)):
            out[dst] = round(float(val), 1) if isinstance(val, float) else int(val)
    d_n, d_ok = t.get("draft_n"), t.get("draft_n_accepted")
    if isinstance(d_n, int) and d_n > 0 and isinstance(d_ok, int):
        out["draft_tokens"] = d_n
        out["draft_accepted"] = d_ok
        out["draft_accept_rate"] = round(d_ok / d_n, 3)
    return out


def load_vision_llm(config: LLMConfig, berth: BerthClient) -> VisionLLMClient:
    return VisionLLMClient(config=config, berth=berth)
