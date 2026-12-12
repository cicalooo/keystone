#!/usr/bin/env bash
set -euo pipefail

KEYSTONE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$KEYSTONE_DIR"

# ComfyUI disables Comfy Kitchen's CUDA kernels (sparse Sol-Attn, INT8 attention, fused
# quant ops) on PyTorch builds older than CUDA 13, so prefer cu130 whenever the NVIDIA
# driver can run it (R580+). Older drivers fall back to cu128 (dense attention only).
default_torch_index() {
  local drv major
  drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1 || true)"
  major="${drv%%.*}"
  if [[ "$major" =~ ^[0-9]+$ ]] && (( major >= 580 )); then
    echo "https://download.pytorch.org/whl/cu130"
  else
    echo "https://download.pytorch.org/whl/cu128"
  fi
}
TORCH_INDEX_URL="${TORCH_INDEX_URL:-$(default_torch_index)}"
COMFYUI_REPO="${COMFYUI_REPO:-https://github.com/comfyanonymous/ComfyUI.git}"
COMFYUI_REF="${COMFYUI_REF:-9e5ee7619}"
SKIP_TORCH=0
SKIP_COMFYUI=0

for arg in "$@"; do
  case "$arg" in
    --skip-torch) SKIP_TORCH=1 ;;
    --skip-comfyui) SKIP_COMFYUI=1 ;;
    *)
      echo "Unknown option: $arg" >&2
      echo "Usage: $0 [--skip-torch] [--skip-comfyui]" >&2
      exit 1
      ;;
  esac
done

pick_python() {
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    echo "$PYTHON_BIN"
    return
  fi
  for cand in python3.13 python3.12 python3.11 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c "import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)" 2>/dev/null; then
        echo "$cand"
        return
      fi
    fi
  done
  return 1
}

PY="$(pick_python || true)"
if [[ -z "$PY" ]]; then
  echo "Error: Python 3.11, 3.12, or 3.13 is required. Set PYTHON_BIN=/path/to/python3.12 and retry." >&2
  exit 1
fi

echo "[keystone] Using Python: $($PY --version)"
if [[ ! -d .venv ]]; then
  "$PY" -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip wheel

if [[ "$SKIP_TORCH" -eq 0 ]]; then
  echo "[keystone] Installing PyTorch from $TORCH_INDEX_URL ..."
  .venv/bin/python -m pip install --upgrade torch torchvision torchaudio --index-url "$TORCH_INDEX_URL"
  # torch, torchvision and torchaudio must share one CUDA build (a cu128 torch with a
  # cu130 torchaudio breaks H3 audio decode); report a mismatch instead of failing later.
  .venv/bin/python - <<'PY' || true
from importlib.metadata import version
builds = {p: version(p).partition("+")[2] or "cpu" for p in ("torch", "torchvision", "torchaudio")}
if len(set(builds.values())) > 1:
    print("WARNING: mixed PyTorch CUDA builds:", builds)
PY
fi

if [[ "$SKIP_COMFYUI" -eq 0 && ! -f "$KEYSTONE_DIR/engine/comfyui/main.py" ]]; then
  echo "[keystone] Cloning ComfyUI ($COMFYUI_REF) into engine/comfyui/ ..."
  mkdir -p "$KEYSTONE_DIR/engine"
  git clone "$COMFYUI_REPO" "$KEYSTONE_DIR/engine/comfyui"
  git -C "$KEYSTONE_DIR/engine/comfyui" checkout "$COMFYUI_REF"
elif [[ "$SKIP_COMFYUI" -eq 0 && -d "$KEYSTONE_DIR/engine/comfyui/.git" ]]; then
  # An existing checkout must match the pin: requirements.txt pins the Comfy Kitchen /
  # aimdo / frontend builds that this ComfyUI commit expects.
  CG=(git -C "$KEYSTONE_DIR/engine/comfyui")
  if ! "${CG[@]}" rev-parse -q --verify "$COMFYUI_REF^{commit}" >/dev/null; then
    "${CG[@]}" fetch --tags origin || true
  fi
  want="$("${CG[@]}" rev-parse -q --verify "$COMFYUI_REF^{commit}" || true)"
  have="$("${CG[@]}" rev-parse HEAD)"
  if [[ -z "$want" ]]; then
    echo "WARNING: ComfyUI ref $COMFYUI_REF not found in engine/comfyui; leaving it at ${have:0:9}." >&2
  elif [[ "$want" != "$have" ]]; then
    if [[ -z "$("${CG[@]}" status --porcelain --untracked-files=no)" ]]; then
      echo "[keystone] Moving ComfyUI from ${have:0:9} to pinned $COMFYUI_REF ..."
      "${CG[@]}" checkout -q "$COMFYUI_REF"
    else
      echo "WARNING: engine/comfyui has local changes; not moving it from ${have:0:9} to pinned $COMFYUI_REF." >&2
    fi
  fi
fi

if [[ -d "$KEYSTONE_DIR/engine/comfyui" ]]; then
  mkdir -p "$KEYSTONE_DIR/engine/comfyui/custom_nodes"
  CN_LINK="$KEYSTONE_DIR/engine/comfyui/custom_nodes/keystone_nodes"
  if [[ -L "$CN_LINK" || ! -e "$CN_LINK" ]]; then
    ln -sfn ../../../keystone_nodes "$CN_LINK"
  fi
fi

echo "[keystone] Installing Keystone & ComfyUI dependencies..."
.venv/bin/python -m pip install -r requirements.txt

echo "[keystone] Verifying core imports..."
.venv/bin/python - <<'PY'
import importlib
for mod in (
    "torch",
    "aiohttp",
    "av",
    "cryptography",
    "yaml",
    "safetensors",
    "PIL",
    "comfy_kitchen",
    "comfy_aimdo",
    "transformers",
    "pynvml",
):
    importlib.import_module(mod)
import torch
print("torch:", torch.__version__, "cuda available:", torch.cuda.is_available())
cuda = getattr(torch.version, "cuda", None)
if cuda and int(str(cuda).split(".")[0]) < 13:
    print("WARNING: PyTorch is built for CUDA", cuda, "- ComfyUI turns off Comfy Kitchen's CUDA "
          "kernels below CUDA 13, so Keystone sparse attention falls back to dense. "
          "Update the NVIDIA driver to R580+ and rerun with "
          "TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130.")
PY

echo "[keystone] Setup complete. Run tests with: .venv/bin/python tests/run_tests.py"
