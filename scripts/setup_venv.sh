#!/usr/bin/env bash
set -euo pipefail

KEYSTONE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$KEYSTONE_DIR"

TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
COMFYUI_REPO="${COMFYUI_REPO:-https://github.com/comfyanonymous/ComfyUI.git}"
COMFYUI_REF="${COMFYUI_REF:-7c78b5641}"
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
fi

if [[ "$SKIP_COMFYUI" -eq 0 && ! -f "$KEYSTONE_DIR/engine/comfyui/main.py" ]]; then
  echo "[keystone] Cloning ComfyUI ($COMFYUI_REF) into engine/comfyui/ ..."
  mkdir -p "$KEYSTONE_DIR/engine"
  git clone "$COMFYUI_REPO" "$KEYSTONE_DIR/engine/comfyui"
  git -C "$KEYSTONE_DIR/engine/comfyui" checkout "$COMFYUI_REF"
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
PY

echo "[keystone] Setup complete. Run tests with: .venv/bin/python tests/run_tests.py"
