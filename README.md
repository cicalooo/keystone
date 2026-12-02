<div align="center">
  <img src="web/assets/keystone-logo.svg" alt="keystone logo" width="84" height="84" />
  <h1>keystone</h1>
  <p><strong>Standalone multimodal studio orchestrating local Vision-Language Models (<code>llama.cpp</code>), GPU-lease broker (<code>berth</code>), and ComfyUI (<code>MiniMax H3</code> + <code>Krea 2 Turbo &amp; Kredit V3</code> + <code>keystone_nodes</code>).</strong></p>
</div>

---

## Overview

**keystone** is a local-first web studio and Python orchestration pipeline for audio-video and still-image generation with **MiniMax H3** (`T2VA`, `I2VA`, `REF2VA`, `V2V_GUIDE`) and **Krea 2 Turbo** (Text-to-Image &amp; Edit via Kredit V3, locked `CFG 1.0`). It pairs a local multimodal Vision-Language Model (`llama.cpp`) with ComfyUI (cloned into `engine/comfyui/` during setup, with [`keystone_nodes/`](keystone_nodes) symlinked in) through **Berth** GPU leasing so single-GPU workstations seamlessly hand off VRAM between LLM reasoning and diffusion sampling.

### Key Features

- **Unified Local Orchestration**: Single launcher (`./scripts/start_stack.sh`) manages Berth gateway, ComfyUI (`engine/comfyui/`), LLM backend (`llama-server`), and the Keystone Web UI (`http://127.0.0.1:8190`), with dynamic hardware-agnostic ComfyUI RAM &amp; preview CLI flags resolved from `pipeline.berth`.
- **Multi-Turn Multimodal Chat &amp; Cross-Modal Chaining**: Switch live between **Video** (MiniMax H3) and **Image** (Krea 2 Turbo T2I / Edit) modes in the composer. Attach images, videos, or audio via **Media** (drag-and-drop / paste / file picker), generate still-frame portraits or scene assets with Krea 2, and pin them directly from the output card into MiniMax H3 (`<Picture i>` / `I2VA`) within the same conversation.
- **Native MiniMax H3 Video + Audio**: `T2VA`, `I2VA` (first/last-frame), `REF2VA`, and `V2V_GUIDE` (video edit that keeps motion/camera/sound while swapping a person or object) with 19 aspect-ratio presets, continuous resolution control (`0.1 MP`–`2.0 MP` in `0.1 MP` steps), `17k+5` duration snapping, `KeystoneLivePreview` (TAEHV 24fps), video-reference trimming, audio references, and LoRA stacking.
- **Krea 2 Turbo T2I &amp; Kredit V3 Edit**: Native ComfyUI loaders (`UNETLoader`, `CLIPLoader`, `VAELoader`, `LoraLoaderModelOnly`) paired with ported V3 [`keystone_nodes/krea2_edit/`](keystone_nodes/krea2_edit) nodes (`KeystoneKrea2Edit`, `KeystoneKrea2EditOptions`). Automatically binds and injects **Identity Edit V2** (Restage / Face-Lock), **General Edit V2**, **Identity V1.2**, or clamped **Hybrid V2 (`0.6 + 0.6`)** LoRAs (full-rank default, optional `r128`/`r64`) while bypassing Edit LoRAs cleanly in pure T2I mode.
- **Modality-Separated Live Previews**: MiniMax H3 streams custom `KeystoneLivePreview` TAEHV 24fps video frames (`live_preview.*`), while Krea 2 uses ComfyUI's native sampler WebSocket previews (`--preview-method` / `--preview-size` configured via `krea2.native_preview_*`). Floating PiP is off by default and auto-opens only when enabled in Settings.
- **Hardware-Agnostic Memory &amp; VRAM Profiles**: Auto-detects GPU telemetry and System RAM to compute safe ComfyUI launch flags (`ram_profile`: `auto` | `conservative` | `balanced` | `performance` | `custom`, bounding `--cache-ram` / `--cache-none` / `--cache-lru` and `--disable-pinned-memory` so H3 ↔ Krea 2 switches don't overload System RAM), alongside CurveAttn / VSA sparse attention chunked QKV presets for lower-VRAM cards.
- **Model Stacks &amp; In-Place Hugging Face Hub**: Store Video and Image stack blueprints in `~/.local/share/keystone/stacks.json`, create/edit/duplicate/delete stacks via the **Model Hub** or top-bar **Models** flyout, browse curated Krea 2 / MiniMax H3 recipes or search Hugging Face live, and run resumable `.part` downloads with SHA-256 verification and automatic stack wiring.
- **Encrypted Local Vault (including `HF_TOKEN`)**: Conversations, prompts, reasoning, metrics, job outputs, media metadata, and your optional Hugging Face token stored in SQLite are encrypted at rest with AES-256-GCM via your desktop Secret Service keyring (`secret-tool` / KWallet / GNOME Keyring). Idle auto-lock (30 min), unlock rate-limiting, and DEK rotation with DB re-encryption (`POST /api/vault/rotate`) included; file permissions hardened to `0600`/`0700`.
- **Zero-Rebuild Web UI &amp; Tabbed Settings**: Clean flyout pill controls (`Models`, `Attention`, `Sampling`, `LoRAs`, `LLM`), mouse-wheel adjustable composer pills, inline resizable media player, loop-locked trim timeline, tabbed **Settings** (`General & Hardware`, `Live Preview`, `ComfyUI & Memory`, `Models, HF & Vault`), and 8 built-in themes (`Keystone Dark`, `VFD Vacuum Tube`, `Raw E-Ink`, `Cyanotype Draft`, `FLIR Ironbow`, `Cast Brutalist`, `Risograph Duotone`, `Abyssal Sonar`).

---

## Architecture

```text
Web UI (web/) ──► aiohttp Server (server/app.py, :8190)
                       ├── Vault & SQLite Store (server/vault.py, server/store.py)
                       ├── HF Hub & Downloader (pipeline/hf_hub.py, server/downloads.py)
                       ├── VLM Client (pipeline/vision_llm.py) ──► llama-server
                       ├── Berth Client (pipeline/berth.py) ──► berth gateway (:9799) & Comfy proxy (:8189)
                       └── Stack & Workflow Builders (pipeline/stacks.py, h3_workflow.py, krea2_workflow.py)
                               └── ComfyUI (engine/comfyui/, :8188) + keystone_nodes/ (15 nodes)
```

Runtime state (SQLite DB, vault metadata, `stacks.json`, generated `berth.toml`, `extra_model_paths.yaml`, PID files, and logs) defaults to `~/.local/share/keystone/` so your source tree stays clean.

---

## Requirements

### Hardware & OS
- **OS**: Linux (tested on Arch Linux / modern x86_64 distributions with systemd / D-Bus Secret Service).
- **GPU**: NVIDIA CUDA GPU (12 GiB minimum; 16–24+ GiB recommended for concurrent/high-resolution MiniMax H3 + Qwen3-VL-32B workflows) or ROCm-supported PyTorch GPU.
- **System RAM**: 32 GiB minimum; 64 GiB recommended when offloading CLIP / MMProj to CPU.
- **Disk Space**: ~30–80 GiB depending on quantized UNET / CLIP / GGUF choices.

### Software Prerequisites
- **Python**: `3.11`, `3.12`, or `3.13` (with `venv` and `pip`).
- **System Binaries**:
  - `ffmpeg` and `ffprobe` (video/audio probing, reference frame extraction, live preview muxing).
  - `libsecret` / `secret-tool` plus an unlocked Secret Service daemon (GNOME Keyring or KWallet) for AES-256-GCM vault key storage.
- **Inference Engines**:
  - **Berth**: `berth` binary on `PATH` (or `$HOME/.local/bin/berth`) for dynamic GPU lease switching between ComfyUI and your LLM server. See [`deploy/berth.toml.template`](deploy/berth.toml.template).
  - **LLM Backend**:
    - [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`llama-server` on `PATH` or `~/.local/bin/llama-server`) with multimodal `mmproj` support.

---

## Installation

### 1. Install System Packages

**Arch Linux:**
```bash
sudo pacman -S --needed python ffmpeg libsecret git
```

**Ubuntu / Debian:**
```bash
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip ffmpeg libsecret-tools git
```

**Fedora:**
```bash
sudo dnf install -y python3 ffmpeg libsecret git
```

> **Note:** Ensure your desktop Secret Service keyring (GNOME Keyring or KWallet) is running and unlocked before launching if you use the encrypted chat vault.

### 2. Clone Repository & Create Virtual Environment

```bash
git clone https://github.com/cicalooo/keystone.git
cd keystone
./scripts/setup_venv.sh
```

`scripts/setup_venv.sh` auto-detects Python 3.11–3.13, creates `.venv/`, clones upstream ComfyUI (pinned commit `7c78b5641`, overridable via `COMFYUI_REF`) into `engine/comfyui/`, symlinks `keystone_nodes/` into `engine/comfyui/custom_nodes/keystone_nodes`, installs PyTorch + `requirements.txt`, and verifies core imports (`torch`, `aiohttp`, `av`, `cryptography`, `yaml`, `safetensors`, `PIL`, `comfy_kitchen`, `comfy_aimdo`, `transformers`, `pynvml`).

**Custom PyTorch Index / ComfyUI / Hardware Overrides:**
- Default PyTorch index is CUDA 12.8 (`https://download.pytorch.org/whl/cu128`).
- Override `TORCH_INDEX_URL`, `COMFYUI_REF`, `PYTHON_BIN`, or pass `--skip-torch` / `--skip-comfyui`:
```bash
# CUDA 13.0
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130 ./scripts/setup_venv.sh

# AMD ROCm 6.3
TORCH_INDEX_URL=https://download.pytorch.org/whl/rocm6.3 ./scripts/setup_venv.sh

# Specific Python interpreter
PYTHON_BIN=python3.12 ./scripts/setup_venv.sh
```

### 3. Prepare Configuration (Optional)

Keystone runs out of the box with built-in defaults (`config.json` is auto-created in the repo root when you save settings from the Web UI). If you want to start from an editable template:

```bash
cp config.example.json config.json
```

`config.json` is gitignored so local paths and hardware overrides are never committed accidentally.

### 4. Place or Point to Models

Place weights under `engine/comfyui/models/` (or download directly in **Models → Hugging Face**), or point to existing directories via `KEYSTONE_COMFY_MODELS_DIR`, `KEYSTONE_LLM_MODELS_DIR`, or the Web UI **Models → Transfers & Storage → Browse & Add Folder** picker:

```text
engine/comfyui/models/
├── diffusion_models/   # MiniMax H3 & Krea 2 UNET weights (.safetensors)
├── text_encoders/      # MiniMax H3 CLIP & Qwen3-VL 4B Krea 2 CLIP (.safetensors)
├── vae/                # MiniMax H3 Video/Audio VAEs & Qwen Image VAE (.safetensors)
├── vae_approx/         # TAE lightweight live-preview decoders (.safetensors)
├── loras/              # MiniMax H3 & Krea 2 Edit LoRAs (Identity V2 / General V2 / Identity V1.2)
└── llm/                # Vision-Language GGUF model + matching mmproj-*.gguf
```

Keystone automatically scans configured model directories, filters corrupt quantized `.safetensors` headers, and generates `~/.local/share/keystone/extra_model_paths.yaml` on startup.

### 5. Configure Berth & LLM Server

Ensure `berth` (`berth`, `berth-daemon`, `berth-gateway`) and `llama-server` are installed in `$PATH` or `~/.local/bin/`.

Keystone automatically regenerates `~/.local/share/keystone/berth.toml` from your active configuration every time `./scripts/start_stack.sh` runs. You can inspect [`deploy/berth.toml.template`](deploy/berth.toml.template) if setting up Berth manually or adjusting ports/timeouts.

---

## Usage

### Start the Full Stack

```bash
./scripts/start_stack.sh
# Verbose ComfyUI & server logs:
./scripts/start_stack.sh --verbose
```

Open **`http://127.0.0.1:8190`** in your browser.

### Stop Services

```bash
# Stop Studio UI server and unload active LLM engine
./scripts/stop_stack.sh

# Also stop ComfyUI, llama-server, and Berth gateway/daemon (plus any stale Studio/:8190 listeners)
./scripts/stop_stack.sh --all

# Fast bounded teardown (used automatically on terminal close)
./scripts/stop_stack.sh --all --fast
```

Closing the terminal running `start_stack.sh` tears down the full stack (`llama-server`, ComfyUI, Berth, and Studio) — including via a detached pipe/parent-death watchdog on abrupt terminal close.

### Keyboard & UI Tips
- **Composer Pills**: Hover over **Resolution (`MP`)**, **Steps**, **Seconds (`s`)**, **Seed**, or **Batch** pills in the composer bar and scroll your mouse wheel to adjust values quickly. Changes apply to the next turn without extra confirmation.
- **Models Flyout & Stack Editor**: Use the top-bar **Models** pill to switch between **Video** (MiniMax H3) and **Image** (Krea 2) stacks or tweak stack overrides inline, or open the **Models** tab to create, edit, duplicate, and download weights via curated recipes or Hugging Face search.
- **Separated Live Previews**: MiniMax H3 renders live 24fps TAEHV previews via `KeystoneLivePreview` (**Settings → Live Preview**), while Krea 2 uses ComfyUI's native `--preview-method` previews. Floating PiP stays off by default — enable **Auto-open floating preview** in Settings, or open manually with `PiP ⧉`.
- **ComfyUI RAM & HF Token Settings**: Configure ComfyUI memory safety (`ram_profile`: `auto` | `conservative` | `balanced` | `performance` | `custom`) under **Settings → ComfyUI & Memory**, and save an optional gated-repo `HF_TOKEN` inside the AES-256-GCM Vault under **Settings → Models, HF & Vault**.
- **Video Reference Trim**: Use **Trim** on a video reference to pin a `[start, end]` window; playback loops inside the green selection (greyed-out remainder excluded), and the window is used for both chat vision and the render graph.
- **Keep Ref Audio**: On by default for video references (toggle in the reference tray); `V2V_GUIDE` renders reuse the original audio as the motion guide track.

---

## Initial Suggested Defaults

Unlike specialized single-machine setups, the repository ships with neutral, hardware-agnostic defaults:

| Setting | Default Value | Notes |
| --- | --- | --- |
| `active_modality` | `video` | Switches live between `video` (`minimax_h3_default`) and `image` (`krea2_turbo_studio`) |
| `hardware.profile` | `auto` | Auto-detects GPU telemetry; switchable in UI for VRAM Guard presets |
| `comfy.ram_profile` | `auto` | Dynamically sets `--cache-ram` / `--cache-none` and `--disable-pinned-memory` from host RAM &amp; VRAM |
| `comfy.disable_pinned_memory` | `auto` | Disabled automatically when host RAM &lt;= 96 GiB (or RAM &lt; 4x VRAM) |
| `generation.mode` | `T2VA` | MiniMax H3 baseline; switches automatically when Media is attached |
| `generation.aspect_ratio` | `16:9` | Widescreen default (19 ratios available) |
| `cf3090.megapixels` | `0.4` | Balanced `0.4 MP` H3 target (`0.1`–`2.0 MP` range) |
| `generation.duration` | `5.0` | 5-second default H3 clip |
| `generation.steps` | `6` | 6-step distilled/turbo H3 baseline (`1`–`50`) |
| `generation.seed` | `0` | Fixed `0` seed by default (toggle lock/random in composer) |
| `generation.sampler_name` | `er_sde` | ER-SDE sampler (`power_shift` scheduler) |
| `generation.use_video_audio` | `true` | Keep reference video audio by default (toggle in the tray) |
| `attention.preset` | `curveattn_vsa_chunked` | Sparse CurveAttn + chunked QKV for peak VRAM efficiency |
| `live_preview.enabled` | `true` | MiniMax H3 `KeystoneLivePreview` (TAEHV 24fps on job cards) |
| `live_preview.pip_auto_open` | `false` | Floating PiP stays hidden until enabled in Settings or opened manually |
| `krea2.preferred_lora_rank` | `full` | Full-rank Edit LoRA default (`full` \| `r128` \| `r64`) |
| `krea2.steps` / `megapixels` | `8` / `1.0` | Krea 2 Turbo default (`euler` / `simple`, locked `CFG 1.0`) |
| `krea2.native_preview_enabled` | `true` | ComfyUI native `--preview-method auto --preview-size 512` for Krea 2 |
| `llm.context_length` | `32768` | Balanced 32K VLM context window |
| `generation.loras` | `[]` | Clean start with no pre-bound LoRAs |

Adjust these at any time through the top bar flyouts; changes save directly to your local gitignored `config.json`.

---

## Running Tests

Run the portable unit & integration test suite (no external GPU weights required):

```bash
.venv/bin/python tests/run_tests.py
```

---

## Troubleshooting

- **`VaultLockedError` / keyring prompt**: Ensure GNOME Keyring or KWallet is unlocked and `secret-tool` works in your desktop session.
- **Berth lease error (`no running engine named ...`)**: Check `~/.local/share/keystone/logs/` and verify `berth` is running (`./scripts/stop_stack.sh --all && ./scripts/start_stack.sh`).
- **Apply-and-switch LLM spins or reports `ok: false`**: switching recycles the berth daemon + gateway so the new model definition takes effect live; the first chat then loads the engine with progress. If apply says berth did not pick up the config, do a full `./scripts/stop_stack.sh --all && ./scripts/start_stack.sh` and retry.
- **No models showing in dropdowns**: Verify filenames use `.safetensors` (ComfyUI) or `.gguf` (LLM), click **Models → Folders** in the Web UI to add external paths, and check the skipped-corrupted notice if a partial download is present.
- **`sol_attn is not available on this GPU` / renders fall back to dense**: sparse CurveAttn presets need the compiled Comfy Kitchen `sol_attn` kernels — NVIDIA `sm_80+` (Ampere / RTX 30xx or newer) or WMMA HIP, a CUDA PyTorch build, and a visible GPU. When the probe fails, `KeystoneCurveAttnSparse` logs a warning and renders with dense attention instead of erroring, and the pipeline steps `curveattn_*` presets down to `dense_kitchen` (check workflow `notes`). On a supported GPU keep **Attention → Keystone VSA**; on older/iGPU/CPU-only hosts use **Attention → Dense Kitchen**.
- **No live preview frames**: For MiniMax H3, verify **Settings → Live Preview → Enable KeystoneLivePreview** is checked and a TAE decoder exists in `vae_approx/` (`tae_decoder: auto` picks one). For Krea 2, verify **Krea 2 ComfyUI Native Live Preview** (`--preview-method`) is enabled and restart ComfyUI if recently toggled.
- **High System RAM growth when switching between H3 / Krea 2 / LLM**: Check **Settings → ComfyUI & Memory → RAM Safety Profile** (`auto` limits `--cache-ram` and adds `--disable-pinned-memory` on &lt;=96 GiB RAM systems; switch to `conservative` for `--cache-none`).
- **Check your backend**: `.venv/bin/python -c "import torch,comfy_kitchen as ck; print(torch.__version__, torch.cuda.is_available(), ck.sol_attn_is_available())"` and `nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv` (needs `8.0+`). Fresh installs must install the CUDA torch first: `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 ./scripts/setup_venv.sh` (or `cu130` / `rocm6.3`).

---

## Implemented &amp; Upcoming Milestones

- **Shipped — Krea 2 Turbo (T2I &amp; Edit / Kredit V3)**: Native + `keystone_nodes/krea2_edit/` hybrid workflow with Identity V2 / General Edit V2 / Identity V1.2 / Hybrid V2 LoRA auto-binding, inline Image → Video chaining, Model Stacks, Hugging Face Hub &amp; Vault `HF_TOKEN`, and modality-separated live previews.
- **Next**: Optional Krea 2 Raw multi-step (`CFG > 1`) negative grounding preset and additional community image/video stack adapters.

---

## License

**keystone** uses explicit per-component licensing (see [`NOTICE`](NOTICE)):

- **Keystone Studio** (`pipeline/`, `server/`, `web/`, `scripts/`, `deploy/`, `tests/`, `config.example.json`, `README.md`): Licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)** (`LICENSE`). Commercial use is **not** permitted without a separate written license from `cicalooo`.
- **Keystone ComfyUI Nodes** (`keystone_nodes/`): Licensed under **GNU General Public License v3.0** ([`keystone_nodes/LICENSE`](keystone_nodes/LICENSE)), as this extension executes inside ComfyUI and incorporates GPL-3.0 code (`krea2_edit/` ported from Apache-2.0 Kredit — see [`NOTICE`](NOTICE)).
- **ComfyUI** (`engine/comfyui/`): Not vendored in this repository; cloned separately during setup (`./scripts/setup_venv.sh`) under ComfyUI's own **GPL-3.0** license.
- **Prompt Guides** (`prompts/`): Reference prompt-writing guides subject to their original upstream MiniMax H3 terms.
