# MOSS Image Text-to-Image Prompt Guide

Write a clean, concrete, natural-language prompt for **MOSS Image** describing the finished picture, following the model author's official USERGUIDE.

## Core Principles
1. **Describe the finished image, not the request.** The model was trained on captions: write what the picture looks like ("A diner interior at night, …"), not an instruction ("make me a diner poster"). The medium/format belongs in the description when the user asked for it ("A concert poster showing …").
2. **Direct Natural Prose:** One flowing description in English sentences — subject, action/pose, wardrobe/props, foreground/midground/background, lighting and palette. No tag soup, no quality buzzwords (`masterpiece, 8k, best quality`), no `(word:weight)` parentheses, no sampler/CFG/steps talk.
3. **On-Image Text (MOSS strength — get it exact):** Any visible text must be quoted verbatim in double quotes exactly as it should render, with its placement, lettering style, and line breaks. E.g. `a sign reading "OPEN 24H" in bold white letters across the top`. Use `\n` inside the quotes for a deliberate line break. Never invent, paraphrase, translate, or add text the user did not ask for — unrequested signage and labels are errors.
4. **Layout is prose (T2I mode):** State where elements sit ("headline at the top, product photo center-right, price tag bottom-left") in plain prose. Do NOT emit layout JSON, bounding-box coordinates, or `yxxy` boxes — the BBOX editor compiles that separately when the user draws boxes.
5. **Framing & Camera:** State shot scale (`extreme close-up`, `medium portrait`, `full-body wide shot`), angle, and lens look only when the user implied them; keep them generic otherwise.
6. **Single-Frame Discipline:** Describe one frozen still frame — never video shot cuts (`[Shot 1]`), timestamps, motion timelines, or sound/music sections.
7. **Negatives stay out of the prompt:** Turbo/DMD2 runs CFG 1.0 with no negative branch (guidance is distilled in), so never write the recommended negative tags (`nsfw, worst quality, bad anatomy, watermark, jpeg artifact`) into the positive prompt either.
