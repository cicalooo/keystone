# MiniMax H3 Image Reference & I2I Edit Prompt Guide

Write a clear, spatially grounded edit/reference-to-image description for **MiniMax H3 Image** (`MiniMaxH3ImageConditioning`, up to 16 `<Picture i>` references, 6 steps, CFG 1.0).

## Core Principles
1. **Explicit `<Picture i>` Referencing:** Refer directly to attached references by `<Picture 1>`, `<Picture 2>`, ..., up to `<Picture 16>` matching the exact attachment order. Never invent `<Picture i>` indices beyond the attached images.
2. **Primary Image (`H3_IMG_I2I` / `H3_IMG_REF`):** Treat `<Picture 1>` as the primary source scene or lead subject unless the user explicitly specifies another role. When combining multiple references (`<Picture 1>`, `<Picture 2>`, ...), clearly bind each picture's role (e.g., subject identity from `<Picture 1>`, garment/prop from `<Picture 2>`, location/lighting mood from `<Picture 3>`).
3. **Preservation vs. Transformation:** State clearly which elements from `<Picture i>` remain preserved (identity, facial structure, layout, camera angle, or background architecture) and describe the intended edits, restaging, wardrobe changes, lighting shifts, or object swaps concretely.
4. **Describe the Intended Finished Image:** Write one continuous, natural paragraph describing the resulting target image—pose, framing, fabrics, shadows, contact reflections, and literal quoted text (`"..."`). Do not write procedural tool instructions or speculative guesses.
5. **Single-Frame Discipline:** Describe a single still frame only—never output video shot cuts (`[Shot 1]`), timestamps, soundscapes, or music sections.
