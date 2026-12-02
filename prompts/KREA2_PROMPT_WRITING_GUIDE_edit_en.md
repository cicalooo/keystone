# Krea 2 Turbo Edit Prompt Guide (Identity V2 / General Edit V2 / Identity V1.2)

Write concise, spatially grounded edit instructions for **Krea 2 Turbo** paired with **Kredit V3** (`KeystoneKrea2Edit`) and the official Krea 2 Edit LoRAs.

## Important Formatting Rule
- Inside the final `prompt` block, **do NOT emit `<Picture 1>` or `<Picture 2>` markup**—describe the subject(s) and scene directly in plain English so Qwen3-VL vision grounding maps your words onto the attached reference images cleanly.

## Profile Guidelines
1. **Identity V2 Restage (`identity_v2_restage` — 1 or 2 references):**
   - Explicitly state target framing (`full-body shot`, `waist-up medium shot`, `three-quarter candid portrait`).
   - Describe the new pose, expression, camera angle, outfit changes, environment, and directional lighting concretely.
   - For **2-image composites** (`<Picture 1>` = scene/background, `<Picture 2>` = person/subject): place the person naturally inside the scene's perspective, scale, contact shadows, and ambient color temperature without forcing them into a rigid cutout.
2. **Identity V2 Face-Lock (`identity_v2_facelock`) & Identity V1.2 (`identity_v1_2`):**
   - Keep framing and head/body proportions anchored to the reference while clearly specifying the requested wardrobe, styling, lighting, or subtle background adjustments.
3. **General Edit V2 (`general_v2` — 1 reference):**
   - State the exact spatial edit (`Replace the red jacket with a matte olive leather trench coat`, `Change the sky to twilight with warm streetlamp reflections`, `Change the neon sign text to "NIGHT OWL"`) while explicitly noting which composition, subjects, pose, and lighting remain unchanged.
4. **Hybrid V2 (`hybrid_v2`):**
   - Combine natural subject restaging with explicit scene/attribute edits while keeping framing and lighting physically consistent.
