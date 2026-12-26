<div align="center">
  <img src="web/assets/keystone-logo-readme.svg" alt="keystone logo" width="88" height="88" />
  <h1>keystone</h1>
  <p><strong>Local multimodal studio orchestrating <code>llama.cpp</code> or <code>NInfer</code> Vision-Language Models, <code>berth</code> GPU leasing, and ComfyUI (MiniMax H3 Video &amp; Image, Krea 2 Turbo &amp; Kredit V3, MOSS Image Turbo + live BBOX layout editor, <code>keystone_nodes</code>).</strong></p>
  <p>
    <a href="#whats-new">What's New</a> ·
    <a href="#features">Features</a> ·
    <a href="#architecture">Architecture</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#usage">Usage</a> ·
    <a href="#llm-engines">LLM Engines</a> ·
    <a href="#defaults">Defaults</a> ·
    <a href="#troubleshooting">Troubleshooting</a> ·
    <a href="#license">License</a>
  </p>
</div>

---

## What's New

- **Smart Sequence.** Turn on **Sequence** in the composer and say how many you want: "10 images of a photoshoot with a red-haired woman in a Japanese mall", "a dozen portraits", "a 6-panel comic" (2–50). Keystone writes that many prompts as one planned series, one per turn with the earlier ones in context, and **Create** renders them all once the last prompt is written. The chat folds the run into one turn: your request, a numbered contact sheet of the results, and the prompts folded away underneath.
- **Edit Sequence (Krea 2).** Pick **Edit Sequence** in the Krea 2 profile dropdown (it turns Sequence on). Image 1 renders first, then every later image is edited from it with **Identity V1.2** at boost 1.0, so the same person carries through the set. References you attach yourself anchor every image as before.
- **Color match for edits of renders.** Editing an image that is itself a Krea 2 render re-renders it through Turbo, which piles on contrast and saturation (the burnt look). The new `KeystoneColorMatch` node pulls the edit's brightness, contrast, colour cast and saturation back to the source. Edit Sequence always uses it; for other edits set **Sampling → Color match** (0–1, off by default, since a full match also undoes a deliberate relight or recolour). Restart ComfyUI once to load the node.
- **Sequence contracts.** Sequence switches the writer to the stack's sequence contract, **Sequence Batch** (Krea 2, H3 Image, MOSS Image) or **Video Sequence (H3)**. It plans the set as a whole (a photoshoot shot list, a story's beats, a process step by step) and restates subject, wardrobe, location, light and style in every prompt so the series stays consistent. Turning Sequence off restores the contract you had.
- **Video sequences chain and join.** Each clip after the first starts from the previous clip's last frame (`I2VA`, or `REF2VA` when you have reference media or subjects, which stay on every clip). When the last clip finishes, the clips are joined into one MP4 shown above the run; **Join again** redoes it.
- **Timeline tab.** The start of a video editor: drag renders from the bin onto a video track, reorder, trim edges, split at the playhead, undo and redo, scrub and play across clips, then **Export MP4**. The **Add to timeline** icon on chat videos, joined sequences and Output cards sends a clip there. The project saves automatically; design and roadmap are in [`web/timeline/README.md`](web/timeline/README.md).
- **LoRAs per stack.** Each stack keeps its own LoRA selection, so switching between H3 Video, H3 Image, Krea 2 and MOSS no longer carries LoRAs across.
- **UX pass.** Notifications instead of blocking browser alerts, an empty chat that follows the mode and offers starter prompts, card actions shown on hover, visible keyboard focus, reduced-motion support, a sidebar that collapses on narrow windows, and a confirmation before deleting a message.
- **New H3 Video contracts.** **Auto** keeps to what you wrote and adds only the camera, light and natural sound H3 needs: no added music, speech, text, people or events. **Cinematic**, **Action**, **Dialogue & Story**, **Music & Dance** and **Product & Promo** may each invent what their style implies. **H3 Swap Element** replaces one object or person in an attached video, from a picture or a text description, and tells H3 to keep everything else as it is. The writer gets short rules for the current mode only, and Keystone checks its reply: it writes the first/last-frame line, numbers the shots, fits the cut times, fills in missing sound sections and flags labels with no attachment. On NInfer the answer after thinking is written at temperature 0.2. The format is MiniMax's; craft rules draw on [Minimax-H3-Prompt-AgentSkill](https://github.com/benjiyaya/Minimax-H3-Prompt-AgentSkill), [OpenH3-IR](https://github.com/ruashots/open-h3-ir) and [ComfyUI-Continuity](https://github.com/roadmaus/ComfyUI-Continuity).
- **H3 Video clips are capped at 15 seconds**, the longest H3 is trained on (15.08 s on its frame grid). Use **Sequence** for longer videos.
- **H3 Image contracts built on MiniMax's own skill.** The writer now follows the official [`h3-image-prompt-writing`](https://github.com/MiniMax-AI/MiniMax-H3-Image/tree/40850901ab938303b5274122b5f305ebc5b75c80/skills) skill, with separate rules for text-to-image, reference-to-image and I2I. Five contracts replace the old ones: **Auto**, **Scene & Photo**, **Design & Text**, **Exact** and **Sequence Batch**. A saved H3 Image contract that no longer exists falls back to Auto.
- **Off The Rails contract.** The opposite of Auto Contract, for Krea 2 and MOSS Image. Type a few keywords ("fox, lantern, rain") and the writer invents the rest: a premise, characters, setting, props, light, palette and medium, in a 200–350 word prompt. Your keywords always stay in the picture; send them again for a completely different one.
- **MOSS Image (Turbo) stack + live BBOX editor.** A third image stack (`moss_image_studio`, T2I only) on native ComfyUI MOSS loaders: Qwen3.5 9B text encoder (`CLIPLoader` type `moss_image`), FLUX.2 VAE, `ModelSamplingAuraFlow`. Sampling follows the DMD2 card exactly — **LCM sampler, simple schedule, 8 steps, CFG 1.0, shift 4.4817, no negative prompt** — with the [**data-archetype DMD2 v2 LoRA**](https://huggingface.co/data-archetype/moss_image_base_dmd2) applied through `LoraLoaderBypassModelOnly` (the standard merging loader loses its small delta to bf16 rounding). Curated recipes `moss_image_turbo_int8` (CLIP + VAE required, official int8 base UNET optional — an existing local checkpoint binds automatically) and `moss_image_dmd2_lora` bind everything into the stack. The **BBOX button** in the composer opens a live layout editor: draw/resize boxes with per-box label/caption/render-text over a reference background (imported file, clipboard paste, or automatically the last generated chat image). The canvas is **locked to the selected sampling aspect/MP** — the background is only a placement reference and never resizes it — and boxes compile to MOSS's `abs_centralized`/`yxyx` layout JSON. Prompt contracts follow the OpenMOSS user guide (finished-image prose, quoted on-image text): `moss_auto` (faithful default), `moss_official`, `moss_literal`.
- **Krea 2 Auto Contract is faithful.** The default `krea2_auto` contract now completes the user's prose minimally instead of prettifying it: only the user's subjects/adjectives/negations/order survive, reworded solely for grammar/clarity, with detail added only where the request is incomplete or ambiguous.
- **2:3 vertical is the default aspect** for Krea 2, MOSS Image, MiniMax H3 Image, and MiniMax H3 Video (`generation`/`krea2`/`h3_image`/`moss_image` defaults; existing saved configs keep their value until changed in Settings).
- **Reference Cluster.** A **References** tab where you save subjects (people, objects, places, styles, voices) with their reference images, clips and audio. Each subject's media is compiled into its **RefMod**, and MiniMax H3 `REF2VA` renders use only the RefMod, never the media itself: compile it on the References page, or Keystone compiles it (and saves it) before the first render that needs it. In video chat, pick subjects with **Subjects** or type `@handle`; nothing is attached unless you add it. The LLM is told only about the subjects you added, by name, category and notes (it never sees the media), and writes their `@handle` into the prompt. The chat prompt keeps the `@handle`; the render binds it to the RefMod's stored references. Save a reference from the composer tray (☆) or an output from the Lightbox (**+ Subject**).
- **RefMods.** Compile a subject into a RefMod: its references encoded once by the H3 VAEs and saved as a `.safetensors` file, so later renders skip the VAE encode. **Full** keeps every latent; **Compressed** pools them into a compact grid. Clips and audio are supported, with a per-subject strength. Ported from [ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod) (MIT) as `KeystoneRefModCreate` / `KeystoneRefModLoad`; files keep the upstream v5 format, and upstream v4/v5 RefMods load too.
- **Second LLM engine: NInfer.** Pick **llama.cpp (GGUF)** or **NInfer (`.ninfer`)** in **LLM Engine & Vision**. NInfer runs Qwen4-35B-A3B (vision for images *and* native video, MTP, DFlash2, n-gram table) and Qwen3.x artifacts at roughly 90–100 tok/s decode on an RTX 3090, against 10–20 tok/s for 27B dense GGUFs. Prebuilt `sm_86` binaries: [cicalooo/ninfer-linux](https://github.com/cicalooo/ninfer-linux).
- **Automatic speculative decoding.** llama.cpp uses a model's own MTP/NextN heads when the GGUF has them (from its metadata, or a `-mtp` filename as fallback). NInfer picks the best mode for each artifact (MTP, adaptive MTP, DFlash2, DFlash, DSpark, DSpine or off), with MTP as the default. The UI shows decode / prefill tok/s and draft acceptance per turn.
- **Faster turns and engine handoffs.** Persistent NInfer prefix cache with a per-conversation cache key; prefill progress while long or video prompts load; chat waits through model loading instead of failing; Qwen3.5-family NInfer models suspend to RAM during renders and wake in about 2 s. RAM-guarded page-cache prefetch warms the next engine's weights, and ComfyUI parks in RAM between renders.
- **Keep Ref Audio done right.** A reference video's own soundtrack is encoded as a numbered `<Audio N>` reference and prompted per the MiniMax H3 reference guide (`fully_copy` / audio reuse), instead of being muxed.
- **Sparse attention `h3_auto`.** VSA on checkpoints distilled for it, training-free Sol-Attn otherwise, with QKV kept resident or chunked depending on clip size and VRAM. Old preset names migrate automatically.
- **Tooling.** `scripts/update_llama_cpp.sh` installs the latest prebuilt llama.cpp CUDA build (with `--rollback`); `scripts/bench_llm.py` measures time to first token, prefill and decode speed, and draft acceptance for either engine.

## Features

- **MiniMax H3 Video + Audio**: `T2VA`, `I2VA` (first/last-frame), `REF2VA`, and `V2V_GUIDE` with 19 aspect ratios, `0.1`–`2.0 MP` sizing, `17k+5` duration snapping, video-reference trimming, **Keep Ref Audio**, LoRA stacking, and 24fps TAEHV `KeystoneLivePreview`.
- **Reference Cluster & RefMods**: Saved subjects that render through per-subject RefMods (Full / Compressed, video + audio) compiled through ComfyUI, on demand or before the first render that needs one, and stored under `~/.local/share/keystone/refmods/keystone/`; `@handle` mentions with autocomplete.
- **MiniMax H3 Image**: Full `T2I`, `I2I`, and `Reference-to-Image` support with `local_bindings` so self-downloaded MiniMax H3 Video weights can be selected directly inside H3 Image stacks and Curated Recipes.
- **Krea 2 Turbo & Kredit V3 Edit**: Native ComfyUI loaders + `keystone_nodes/krea2_edit/` (`CFG 1.0`) supporting **Identity V2**, **General Edit V2**, **Identity V1.2**, and **Hybrid V2 (`0.6 + 0.6`)** LoRAs with per-profile `ref_boost`, hardened Edit LoRA auto-download/unassignment, and inline Image → Video chaining.
- **MOSS Image Turbo (T2I)**: Native loaders (`UNETLoader` / `CLIPLoader` type `moss_image` / `VAELoader`), DMD2 profile locked to LCM/simple/8 steps/CFG 1.0/shift 4.4817 with the DMD2 v2 LoRA bypass-loaded @1.0 (explicitly disabling that LoRA row runs the checkpoint standalone), plus the **live BBOX layout editor** (`web/bbox_editor.js`) compiling drawn boxes to the model-facing layout JSON at the selected sampling canvas size.
- **Sequences & Timeline**: Count-aware **Sequence** runs for every stack with dedicated continuity contracts, video clips chained by last frame and joined with ffmpeg, and a **Timeline** tab (bin, viewer, inspector, one video track; trim, split, reorder, undo, MP4 export).
- **4-Section Models Hub**: Manage **Installed** stacks & weights, **Curated Recipes** (with local weight binding), live **Hugging Face** search/repo inspection, and **Transfers & Storage** (resumable `.part` downloads, SHA-256 verification, external folder scanning).
- **Studio UX**: Lightbox full-view modal for generations, modality-separated live previews (inline & optional PiP switching cleanly between video player and static image), reference-card aspect-ratio **Sync** (`Synced`), mouse-wheel composer pills, 8 built-in themes + **Custom…** theme modal, sidebar **Open output folder**, Settings **Open Config Path**, and **Remove Data & Reset** (resets settings & chat history without deleting models or outputs; the Reference Cluster is kept unless you tick its box).
- **Two Vision-LLM Engines**: llama.cpp (GGUF + mmproj) or NInfer (`.ninfer`, native image and video input), both brokered with ComfyUI through Berth GPU leases, with automatic speculative decoding and per-turn speed metrics.
- **Hardware-Agnostic Memory & Encrypted Vault**: Automatic `ram_profile` (`--cache-ram` / `--cache-none` / `--disable-pinned-memory`), CurveAttn / VSA sparse attention presets, and AES-256-GCM SQLite vault (`secret-tool` / KWallet / GNOME Keyring) encrypting chat history, metadata, and optional `HF_TOKEN`.

## Architecture

```text
Web UI (web/) ──► aiohttp Server (server/app.py, :8190)
                       ├── Vault & SQLite Store (server/vault.py, server/store.py)
                       ├── HF Hub & Downloader (pipeline/hf_hub.py, server/downloads.py)
                       ├── VLM Client (pipeline/vision_llm.py) ──► llama-server (:8081) | ninfer-serve (:8082) | basalt (:8083)
                       ├── Berth Client (pipeline/berth.py) ──► berth (:9799) & proxy (:8189)
                       └── Workflows (h3_workflow.py, h3_image_workflow.py, krea2_workflow.py, moss_workflow.py)
                               └── ComfyUI (engine/comfyui/, :8188) + keystone_nodes/ (16 nodes)
```

Runtime state (DB, vault metadata, `stacks.json`, generated `berth.toml`, `extra_model_paths.yaml`, PID files, logs) defaults to `~/.local/share/keystone/`.

## Quick Start

**Prerequisites**: Linux (`x86_64`), NVIDIA CUDA (12+ GiB VRAM; 16–24+ GiB recommended) or ROCm GPU, 32+ GiB RAM, Python `3.11`–`3.13`, `ffmpeg`/`ffprobe`, `libsecret` (GNOME Keyring or KWallet), [`berth`](deploy/berth.toml.template), and [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`llama-server` on `PATH` or `~/.local/bin/`). Optional second engine: [NInfer](https://github.com/cicalooo/ninfer-linux) (`ninfer-serve` on `PATH` or `/opt/ninfer/`) for `.ninfer` artifacts (Qwen4 / Qwen3.x with vision, MTP, DFlash2), picked in **LLM Engine & Vision**.

```bash
# Arch Linux
sudo pacman -S --needed python ffmpeg libsecret git
# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip ffmpeg libsecret-tools git
# Fedora
sudo dnf install -y python3 ffmpeg libsecret git
```

```bash
git clone https://github.com/cicalooo/keystone.git
cd keystone
./scripts/setup_venv.sh
```

<details>
<summary>Optional build overrides &amp; manual <code>config.json</code> setup</summary>

`scripts/setup_venv.sh` picks CUDA 13.0 (`https://download.pytorch.org/whl/cu130`) on NVIDIA driver R580+ (required for Comfy Kitchen sparse/INT8 kernels) and CUDA 12.8 otherwise and pinned ComfyUI commit `42fcf290e` (v0.50.0+, includes LTX 2.5 support, the P-H3 Image text-encoder fix, H3 still tile-row decode batching and quantized-weight GEMM speedups). Override `TORCH_INDEX_URL`, `COMFYUI_REF`, `PYTHON_BIN`, or pass `--skip-torch` / `--skip-comfyui`:

```bash
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130 ./scripts/setup_venv.sh
TORCH_INDEX_URL=https://download.pytorch.org/whl/rocm6.3 ./scripts/setup_venv.sh
PYTHON_BIN=python3.12 ./scripts/setup_venv.sh
```

`config.json` is auto-created when saving settings in the Web UI (gitignored); to start from a template, run `cp config.example.json config.json`.

</details>

Place weights under `engine/comfyui/models/` (or download via **Models → Curated Recipes / Hugging Face**, or add existing directories in **Models → Transfers & Storage** or via `KEYSTONE_COMFY_MODELS_DIR` / `KEYSTONE_LLM_MODELS_DIR`):

```text
engine/comfyui/models/
├── diffusion_models/   # MiniMax H3, Krea 2 & MOSS Image UNET weights (.safetensors)
├── text_encoders/      # MiniMax H3 CLIP, Qwen3-VL 4B Krea 2 CLIP & Qwen3.5 9B MOSS CLIP (.safetensors)
├── vae/                # MiniMax H3 Video/Audio VAEs, Qwen Image VAE & FLUX.2 small VAE (MOSS) (.safetensors)
├── vae_approx/         # TAE lightweight live-preview decoders (.safetensors)
├── loras/              # MiniMax H3 & Krea 2 Edit LoRAs (Identity V2 / General V2 / Identity V1.2) & MOSS DMD2 v2 LoRA
└── llm/                # Vision-Language GGUF + mmproj-*.gguf, or .ninfer artifacts (+ n-gram table)
```

## Usage

```bash
./scripts/start_stack.sh            # Starts Berth, ComfyUI & UI at http://127.0.0.1:8190 (the LLM starts on first chat)
./scripts/start_stack.sh --verbose  # Stream full ComfyUI & server logs

./scripts/stop_stack.sh             # Stop everything: Studio, LLM engines, ComfyUI, Berth (--fast for bounded waits)
./scripts/stop_stack.sh --llm-only  # Stop only the Studio UI and LLM engines; leave ComfyUI & Berth up
```

Ctrl+C, closing the terminal running `start_stack.sh`, or `stop_stack.sh` from another terminal all tear down the whole stack: the Studio stops first, Berth then stops the LLM engine (NInfer saves its prefix cache) and ComfyUI, and a watchdog finishes the job if the terminal kills the script outright. `berth.toml` and `extra_model_paths.yaml` regenerate automatically on startup.

- **Composer & References**: Scroll the mouse wheel over **Resolution (`MP`)**, **Steps**, **Seconds (`s`)**, **Seed**, or **Batch** pills to adjust values; use **Sync** (`Synced`) on reference cards to lock aspect ratios or **Trim** to pin a looping `[start, end]` window.
- **MOSS Image & BBOX**: Pick the **MOSS Image (Turbo)** stack, write a finished-image description (quote any on-image text verbatim), and optionally click **BBOX** to draw layout boxes — label/caption/render-text per box — over an imported/pasted image or automatically the last generated chat image. The editor canvas follows the selected sampling aspect/MP (changing aspect rescales boxes proportionally); **Apply layout** stamps the compiled layout JSON + canvas size onto the next generation. Turn the `moss_image_base_dmd2_v2_bf16` LoRA row off in the LoRA panel to run the bound checkpoint standalone (Turbo sampling then no longer matches its training — expect degraded results).
- **Reference Cluster**: Create subjects in **References** (drop or paste (Ctrl+V) images, clips or audio, including files copied in a file manager; clip sound is split off as a separate audio item you can enable as the subject's voice). In video chat, use **Subjects** or type `@` to attach them; they stay with the conversation until removed. Any subject forces `REF2VA`. A subject renders only from its RefMod: **Compile RefMod** in its editor saves one ahead of time; otherwise **Generate** compiles it first (the render card shows *Compiling RefMod*) and saves it, so later renders reuse it. Editing the subject's media makes the next render recompile it. The chat LLM is shown no subject media: it works from the subject's name, category and notes and writes `@handle`, which the render binds to the RefMod's stored references. RefMods load from their compiled files, not the render's attachment slots, so any number of subjects can share a render (the 9 images, 3 clips and 3 audio limit applies to chat attachments and to the media one subject's RefMod is compiled from; every RefMod reference still adds sampling time).
- **Sequence**: Turn on **Sequence**, put the count in the prompt, then **Create** to write and render, or send (↑) to only write the prompts. Images render after every prompt is written (with **Edit Sequence** on Krea 2, image 1 renders first and the rest are edited from it with Identity V1.2; this needs the Identity Edit V1.2 LoRA); video clips render one at a time, each starting from the previous clip's last frame, then join into one MP4. Stopping ends the run: a stopped image run renders nothing, and the prompts it wrote keep their own **Create** buttons.
- **Timeline**: Add clips with the + in the bin, by dragging, or with **Add to timeline** in Chat and Output. Drag a clip's edge to trim it or its body to move it. Keys: **Space** play/pause, **S** split, **Delete** remove, **← / →** one frame (**Shift** one second), **Home / End**, **Ctrl+Z / Ctrl+Shift+Z**. **Export MP4** re-encodes the cut (H.264 + AAC) to `keystone_timeline_*.mp4` in the output `video/` folder.
- **Viewers & Previews**: Click any generated image or video in chat to open the **Lightbox** viewer; live previews run inline cleanly by modality (and optional PiP in **Settings → Live Preview**).
- **Models, Themes & Data**: Manage stacks/recipes in **Models**, customize colors in **Settings → Studio Theme → Customize…**, jump to folders via **Open output folder** / **Open Config Path**, or reset config & chat history safely with **Remove Data & Reset**.

## LLM Engines

Open **LLM Engine & Vision** (sidebar), choose an engine, pick the model, then **Apply & Switch LLM**.

| | llama.cpp | NInfer | Basalt |
| --- | --- | --- | --- |
| Models | `.gguf` + `mmproj-*.gguf` | `.ninfer` v3 artifacts (vision / MTP / DFlash2 components read from the header) | `.basalt` packs (architecture, vision and drafters read from the header) |
| Binary | `llama-server` on `PATH` or `~/.local/bin/` | `ninfer-serve` on `PATH` or `/opt/ninfer/` | `basalt` on `PATH` or `/opt/basalt/bin/` |
| Video input | sampled frames (`Video Vision FPS`) | native `video_url`, trimmed and downscaled by ffmpeg, sampled at the same FPS | native `video_url` for Qwen and Muse Glimmer packs, sampled frames for the others |
| Speculation | `auto` (model MTP heads), `mtp`, `ngram`, `off` | `auto`, `mtp`, `adaptive-mtp`, `dflash2`, `dflash`, `dspark`, `dspine`, `off` | the pack's own drafter |
| During renders | stopped by Berth | suspended to RAM (Qwen3.5 family), otherwise stopped; the prefix cache file survives restarts | stopped by Berth |

Muse Glimmer 1.5 packs need Basalt 0.10.0 or newer. Keystone asks the installed build before it switches, and keeps the current LLM when the build can't load the pack.

Qwen4 / Flash-Next artifacts need their n-gram table (for example `Qwen4-Engram-IQ4_NL.ninfer`). Put it in the same folder as the model and Keystone pairs it automatically, or choose it in the pane.

```bash
./scripts/update_llama_cpp.sh               # latest prebuilt llama.cpp (CUDA), keeps 3 builds
./scripts/update_llama_cpp.sh --rollback    # previous build
curl -fsSL https://github.com/cicalooo/ninfer-linux/releases/latest/download/install.sh | bash   # NInfer sm_86
.venv/bin/python scripts/bench_llm.py --url http://127.0.0.1:8082 --model <model-id> --engine ninfer
```

## Defaults

<details id="defaults">
<summary>Initial suggested defaults (hardware-agnostic, editable in Web UI)</summary>

| Setting | Default | Notes |
| --- | --- | --- |
| `active_modality` | `video` | Switches live between `video` (`minimax_h3_default`) and `image` (`krea2_turbo_studio` / `minimax_h3_image` / `moss_image_studio`) |
| `hardware.profile` / `comfy.ram_profile` | `auto` / `auto` | Auto-detects GPU VRAM & host RAM (`--cache-ram` / `--cache-none` / `--disable-pinned-memory`) |
| `generation.mode` / `aspect_ratio` / `duration` | `T2VA` / `2:3` / `5.0` | 19 ratios; switches mode automatically when media is attached |
| `cf3090.megapixels` / `steps` / `sampler_name` | `0.4` / `6` / `er_sde` | H3 Video baseline (`0.1`–`2.0 MP`, `power_shift` scheduler, `seed: 0`, `use_video_audio: true`) |
| `attention.preset` | `h3_auto` | Sparse CurveAttn: SLA 15% with the Turbo-SLA LoRA, VSA on gated checkpoints, Sol-Attn τ1.5 otherwise, no dense step; QKV resident for moderate clips, chunked for long/large ones. Also `h3_sol_quality`, `h3_sol_fast`, `h3_sla`, `h3_vsa`, `h3_dense`. Falls back to Kitchen INT8 dense without CUDA 13 kernels. Old preset names migrate automatically. |
| `live_preview.enabled` / `pip_auto_open` | `true` / `false` | MiniMax H3 24fps TAEHV previews; floating PiP off until enabled |
| `krea2.preferred_lora_rank` / `steps` / `megapixels` | `full` / `8` / `1.0` | Krea 2 Turbo (`euler` / `simple`, locked `CFG 1.0`, native `--preview-method auto`) |
| `krea2` / `h3_image` / `moss_image` `aspect_ratio` | `2:3` | Vertical default for all image stacks (and H3 Video `generation.aspect_ratio`) |
| `moss_image.steps` / `cfg` / `sampler_name` | `8` / `1.0` / `lcm` | MOSS DMD2 Turbo (`lcm` / `simple`, shift 4.4817, DMD2 v2 LoRA bypass-loaded @1.0, no negative prompt) |
| `llm.backend` | `llamacpp` | `ninfer` switches the chat engine (needs a `.ninfer` model) |
| `llm.context_length` / `ninfer_context_length` | `32768` | Balanced 32K VLM context window |
| `llm.speculation` / `ninfer_spec` | `auto` / `auto` | Model's own MTP heads when present; NInfer picks the best mode per artifact |
| `llm.ninfer_kv_dtype` / `ninfer_native_video` / `ninfer_suspend` | `int8` / `true` / `true` | KV cache type, native video input, suspend during renders where supported |

</details>

## Troubleshooting

<details id="troubleshooting">
<summary>Common issues &amp; diagnostics</summary>

- **`VaultLockedError` / keyring prompt**: Ensure GNOME Keyring or KWallet is unlocked and `secret-tool` works in your desktop session.
- **Berth lease error / LLM switch stalls**: Inspect `~/.local/share/keystone/logs/` and recycle cleanly with `./scripts/stop_stack.sh && ./scripts/start_stack.sh`.
- **Missing models or partial files**: Confirm `.safetensors` / `.gguf` extensions, add folders under **Models → Transfers & Storage**, and check for corrupted-header notices.
- **`sol_attn is not available on this GPU`**: Sparse CurveAttn needs CUDA PyTorch + `sm_80+` (RTX 30xx+) or WMMA HIP; otherwise `KeystoneCurveAttnSparse` falls back to dense attention. Verify with `.venv/bin/python -c "import torch,comfy_kitchen as ck; print(torch.__version__, torch.cuda.is_available(), ck.sol_attn_is_available())"`.
- **No live previews**: Enable **Settings → Live Preview → Enable KeystoneLivePreview** with a decoder in `vae_approx/` for MiniMax H3, or **Krea 2 ComfyUI Native Live Preview** (`--preview-method`) + ComfyUI restart for Krea 2.
- **LLM is slow or ignores MTP**: The apply status shows the speculation mode in use. For llama.cpp, `--spec-type draft-mtp` needs a recent build (`./scripts/update_llama_cpp.sh`); for NInfer, modes the artifact lacks fall back to off.
- **NInfer will not start**: Check `ninfer-serve --version`, that the Qwen4 n-gram table is next to the model, and the Keystone log. A cold load of a 20+ GiB artifact takes a minute or more; chat waits for it.
- **Other apps using VRAM (browser, Discord, games)**: Keystone plans LLM launches against the most VRAM those apps used in the last 2 minutes (NVML), including memory the driver charges to no process. llama.cpp starts with `-ngl auto`, so `--fit` places layers against the VRAM that is free at the moment it starts. If a launch still runs out of GPU memory, Keystone relaunches one fallback level lower instead of failing the chat: level 1 moves the llama.cpp vision projector, or NInfer's MoE experts and Vision tower, off the GPU; level 2 also drops the draft model (NInfer: speculation and Vision on CPU). The Berth tab shows **GPU Memory Fallback** while a level is active. A cold start 15 minutes later tries the full plan again, and so does applying LLM settings. A render that runs out of GPU memory is queued again automatically (up to 2 times). ComfyUI reuses the finished nodes and its DynamicVRAM re-plans against the free VRAM.
- **`Host not allowed` (HTTP 421)**: The Studio answers only to `localhost` and IP addresses (DNS-rebinding guard). To open it through a hostname (for example on your LAN), start it with `KEYSTONE_ALLOWED_HOSTS=studio.lan` (comma-separated).
- **RefMod compiled but the render cannot find it**: ComfyUI reads `extra_model_paths.yaml` only at startup. After the first start with this version, restart the stack once so the `keystone_refmods` folder is registered.
- **High System RAM on H3 ↔ Krea 2 switches**: Check **Settings → ComfyUI & Memory → RAM Safety Profile** (`conservative` uses `--cache-none`).
- **MOSS Image output is noise/blurry or the checkpoint fails to load**: MOSS Turbo sampling is trained for the DMD2 LoRA — confirm `moss_image_base_dmd2_v2_bf16.safetensors` is present in `loras/` (or download the `moss_image_dmd2_lora` recipe), the sampler reads **LCM**, and shift stays 4.4817 (`ModelSamplingAuraFlow`, never `ModelSamplingSD3`). If ComfyUI does not detect your checkpoint as `moss_image`, bind the recipe's `moss_image_base_int8_convrot.safetensors` UNET in the stack editor instead. Boxes that look offset against the BBOX background are expected when the background's aspect differs from the selected sampling aspect — the canvas follows sampling, the background only fills as a reference.

</details>

## Tests

```bash
.venv/bin/python tests/run_tests.py
node --test tests/test_frontend_logic.mjs
```

## License

Per-component licensing (see [`NOTICE`](NOTICE)):
- **Keystone Studio** (`pipeline/`, `server/`, `web/`, `scripts/`, `deploy/`, `tests/`, `config.example.json`, `README.md`): **[PolyForm Noncommercial License 1.0.0](LICENSE)** (commercial use requires a separate written license from `cicalooo`).
- **Keystone ComfyUI Nodes** (`keystone_nodes/`): **GNU General Public License v3.0** ([`keystone_nodes/LICENSE`](keystone_nodes/LICENSE)), incorporating GPL-3.0 code (`krea2_edit/` ported from Apache-2.0 Kredit, `refmod/` ported from MIT ComfyUI-MiniMaxH3Mod — see [`NOTICE`](NOTICE)).
- **ComfyUI** (`engine/comfyui/`) & **`prompts/`**: ComfyUI is cloned separately during setup under its **GPL-3.0** license; prompt guides remain subject to upstream MiniMax H3 terms. `prompts/h3-image-prompt-writing/` is an unmodified copy under the MiniMax-H3-Image Community License, which limits redistribution by territory; its `LICENSE` and `NOTICE` are in that folder.
