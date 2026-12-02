<div align="center">
  <img src="web/assets/keystone-logo-readme.svg" alt="keystone logo" width="88" height="88" />
  <h1>keystone</h1>
  <p><strong>Local multimodal studio orchestrating <code>llama.cpp</code> Vision-Language Models, <code>berth</code> GPU leasing, and ComfyUI (MiniMax H3 Video &amp; Image, Krea 2 Turbo &amp; Kredit V3, <code>keystone_nodes</code>).</strong></p>
  <p>
    <a href="#features">Features</a> ·
    <a href="#architecture">Architecture</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#usage">Usage</a> ·
    <a href="#defaults">Defaults</a> ·
    <a href="#troubleshooting">Troubleshooting</a> ·
    <a href="#license">License</a>
  </p>
</div>

---

## Features

- **MiniMax H3 Video + Audio**: `T2VA`, `I2VA` (first/last-frame), `REF2VA`, and `V2V_GUIDE` with 19 aspect ratios, `0.1`–`2.0 MP` sizing, `17k+5` duration snapping, video-reference trimming, **Keep Ref Audio**, LoRA stacking, and 24fps TAEHV `KeystoneLivePreview`.
- **MiniMax H3 Image**: Full `T2I`, `I2I`, and `Reference-to-Image` support with `local_bindings` so self-downloaded MiniMax H3 Video weights can be selected directly inside H3 Image stacks and Curated Recipes.
- **Krea 2 Turbo & Kredit V3 Edit**: Native ComfyUI loaders + `keystone_nodes/krea2_edit/` (`CFG 1.0`) supporting **Identity V2**, **General Edit V2**, **Identity V1.2**, and **Hybrid V2 (`0.6 + 0.6`)** LoRAs with per-profile `ref_boost`, hardened Edit LoRA auto-download/unassignment, and inline Image → Video chaining.
- **4-Section Models Hub**: Manage **Installed** stacks & weights, **Curated Recipes** (with local weight binding), live **Hugging Face** search/repo inspection, and **Transfers & Storage** (resumable `.part` downloads, SHA-256 verification, external folder scanning).
- **Studio UX**: Lightbox full-view modal for generations, modality-separated live previews (inline & optional PiP switching cleanly between video player and static image), reference-card aspect-ratio **Sync** (`Synced`), mouse-wheel composer pills, 8 built-in themes + **Custom…** theme modal, sidebar **Open output folder**, Settings **Open Config Path**, and **Remove Data & Reset** (resets settings & chat history without deleting models or outputs).
- **Hardware-Agnostic Memory & Encrypted Vault**: Automatic `ram_profile` (`--cache-ram` / `--cache-none` / `--disable-pinned-memory`), CurveAttn / VSA sparse attention presets, and AES-256-GCM SQLite vault (`secret-tool` / KWallet / GNOME Keyring) encrypting chat history, metadata, and optional `HF_TOKEN`.

## Architecture

```text
Web UI (web/) ──► aiohttp Server (server/app.py, :8190)
                       ├── Vault & SQLite Store (server/vault.py, server/store.py)
                       ├── HF Hub & Downloader (pipeline/hf_hub.py, server/downloads.py)
                       ├── VLM Client (pipeline/vision_llm.py) ──► llama-server
                       ├── Berth Client (pipeline/berth.py) ──► berth (:9799) & proxy (:8189)
                       └── Workflows (h3_workflow.py, h3_image_workflow.py, krea2_workflow.py)
                               └── ComfyUI (engine/comfyui/, :8188) + keystone_nodes/ (15 nodes)
```

Runtime state (DB, vault metadata, `stacks.json`, generated `berth.toml`, `extra_model_paths.yaml`, PID files, logs) defaults to `~/.local/share/keystone/`.

## Quick Start

**Prerequisites**: Linux (`x86_64`), NVIDIA CUDA (12+ GiB VRAM; 16–24+ GiB recommended) or ROCm GPU, 32+ GiB RAM, Python `3.11`–`3.13`, `ffmpeg`/`ffprobe`, `libsecret` (GNOME Keyring or KWallet), [`berth`](deploy/berth.toml.template), and [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`llama-server` on `PATH` or `~/.local/bin/`).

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

`scripts/setup_venv.sh` defaults to CUDA 12.8 (`https://download.pytorch.org/whl/cu128`) and pinned ComfyUI commit `7c78b5641`. Override `TORCH_INDEX_URL`, `COMFYUI_REF`, `PYTHON_BIN`, or pass `--skip-torch` / `--skip-comfyui`:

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
├── diffusion_models/   # MiniMax H3 & Krea 2 UNET weights (.safetensors)
├── text_encoders/      # MiniMax H3 CLIP & Qwen3-VL 4B Krea 2 CLIP (.safetensors)
├── vae/                # MiniMax H3 Video/Audio VAEs & Qwen Image VAE (.safetensors)
├── vae_approx/         # TAE lightweight live-preview decoders (.safetensors)
├── loras/              # MiniMax H3 & Krea 2 Edit LoRAs (Identity V2 / General V2 / Identity V1.2)
└── llm/                # Vision-Language GGUF model + matching mmproj-*.gguf
```

## Usage

```bash
./scripts/start_stack.sh            # Starts Berth, ComfyUI, llama-server & UI at http://127.0.0.1:8190
./scripts/start_stack.sh --verbose  # Stream full ComfyUI & server logs

./scripts/stop_stack.sh             # Stop Studio UI and unload active LLM
./scripts/stop_stack.sh --all       # Stop all managed services & stale :8190 listeners (--fast for bounded exit)
```

Closing the terminal running `start_stack.sh` tears down the stack cleanly; `berth.toml` and `extra_model_paths.yaml` regenerate automatically on startup.

- **Composer & References**: Scroll the mouse wheel over **Resolution (`MP`)**, **Steps**, **Seconds (`s`)**, **Seed**, or **Batch** pills to adjust values; use **Sync** (`Synced`) on reference cards to lock aspect ratios or **Trim** to pin a looping `[start, end]` window.
- **Viewers & Previews**: Click any generated image or video in chat to open the **Lightbox** viewer; live previews run inline cleanly by modality (and optional PiP in **Settings → Live Preview**).
- **Models, Themes & Data**: Manage stacks/recipes in **Models**, customize colors in **Settings → Studio Theme → Customize…**, jump to folders via **Open output folder** / **Open Config Path**, or reset config & chat history safely with **Remove Data & Reset**.

## Defaults

<details id="defaults">
<summary>Initial suggested defaults (hardware-agnostic, editable in Web UI)</summary>

| Setting | Default | Notes |
| --- | --- | --- |
| `active_modality` | `video` | Switches live between `video` (`minimax_h3_default`) and `image` (`krea2_turbo_studio` / `minimax_h3_image`) |
| `hardware.profile` / `comfy.ram_profile` | `auto` / `auto` | Auto-detects GPU VRAM & host RAM (`--cache-ram` / `--cache-none` / `--disable-pinned-memory`) |
| `generation.mode` / `aspect_ratio` / `duration` | `T2VA` / `16:9` / `5.0` | 19 ratios; switches mode automatically when media is attached |
| `cf3090.megapixels` / `steps` / `sampler_name` | `0.4` / `6` / `er_sde` | H3 Video baseline (`0.1`–`2.0 MP`, `power_shift` scheduler, `seed: 0`, `use_video_audio: true`) |
| `attention.preset` | `curveattn_vsa_chunked` | Sparse CurveAttn + chunked QKV (falls back cleanly to dense on older GPUs) |
| `live_preview.enabled` / `pip_auto_open` | `true` / `false` | MiniMax H3 24fps TAEHV previews; floating PiP off until enabled |
| `krea2.preferred_lora_rank` / `steps` / `megapixels` | `full` / `8` / `1.0` | Krea 2 Turbo (`euler` / `simple`, locked `CFG 1.0`, native `--preview-method auto`) |
| `llm.context_length` | `32768` | Balanced 32K VLM context window |

</details>

## Troubleshooting

<details id="troubleshooting">
<summary>Common issues &amp; diagnostics</summary>

- **`VaultLockedError` / keyring prompt**: Ensure GNOME Keyring or KWallet is unlocked and `secret-tool` works in your desktop session.
- **Berth lease error / LLM switch stalls**: Inspect `~/.local/share/keystone/logs/` and recycle cleanly with `./scripts/stop_stack.sh --all && ./scripts/start_stack.sh`.
- **Missing models or partial files**: Confirm `.safetensors` / `.gguf` extensions, add folders under **Models → Transfers & Storage**, and check for corrupted-header notices.
- **`sol_attn is not available on this GPU`**: Sparse CurveAttn needs CUDA PyTorch + `sm_80+` (RTX 30xx+) or WMMA HIP; otherwise `KeystoneCurveAttnSparse` falls back to dense attention. Verify with `.venv/bin/python -c "import torch,comfy_kitchen as ck; print(torch.__version__, torch.cuda.is_available(), ck.sol_attn_is_available())"`.
- **No live previews**: Enable **Settings → Live Preview → Enable KeystoneLivePreview** with a decoder in `vae_approx/` for MiniMax H3, or **Krea 2 ComfyUI Native Live Preview** (`--preview-method`) + ComfyUI restart for Krea 2.
- **High System RAM on H3 ↔ Krea 2 switches**: Check **Settings → ComfyUI & Memory → RAM Safety Profile** (`conservative` uses `--cache-none`).

</details>

## Tests

```bash
.venv/bin/python tests/run_tests.py
```

## License

Per-component licensing (see [`NOTICE`](NOTICE)):
- **Keystone Studio** (`pipeline/`, `server/`, `web/`, `scripts/`, `deploy/`, `tests/`, `config.example.json`, `README.md`): **[PolyForm Noncommercial License 1.0.0](LICENSE)** (commercial use requires a separate written license from `cicalooo`).
- **Keystone ComfyUI Nodes** (`keystone_nodes/`): **GNU General Public License v3.0** ([`keystone_nodes/LICENSE`](keystone_nodes/LICENSE)), incorporating GPL-3.0 code (`krea2_edit/` ported from Apache-2.0 Kredit — see [`NOTICE`](NOTICE)).
- **ComfyUI** (`engine/comfyui/`) & **`prompts/`**: ComfyUI is cloned separately during setup under its **GPL-3.0** license; prompt guides remain subject to upstream MiniMax H3 terms.
