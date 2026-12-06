#!/usr/bin/env bash
# Install the latest prebuilt llama.cpp (Ubuntu CUDA x64) and point llama-server on PATH at it.
#
#   scripts/update_llama_cpp.sh            # latest release
#   scripts/update_llama_cpp.sh b13024     # a specific build
#   scripts/update_llama_cpp.sh --rollback # back to the previously installed build
#
# Layout: ~/.local/opt/llama.cpp/llama-bNNNNN/   (one folder per build)
#         ~/.local/opt/llama.cpp/current -> llama-bNNNNN
#         ~/.local/bin/llama-server      -> current/llama-server
# Uses the system CUDA runtime (/opt/cuda) when its major version matches the build;
# otherwise also unpacks the matching cudart tarball next to the binaries.
set -euo pipefail

REPO="ggml-org/llama.cpp"
OPT="${LLAMA_CPP_OPT:-$HOME/.local/opt/llama.cpp}"
BIN_DIR="${LLAMA_CPP_BIN_DIR:-$HOME/.local/bin}"
KEEP="${LLAMA_CPP_KEEP:-3}"   # installed builds to keep

mkdir -p "$OPT" "$BIN_DIR"

if [[ "${1:-}" == "--rollback" ]]; then
  cur="$(readlink "$OPT/current" 2>/dev/null || true)"
  prev="$(ls -1d "$OPT"/llama-b* 2>/dev/null | xargs -n1 basename | sort -V | grep -vx "$cur" | tail -1 || true)"
  [[ -n "$prev" ]] || { echo "No other build installed to roll back to." >&2; exit 1; }
  ln -sfn "$prev" "$OPT/current"
  echo "llama-server -> $prev"; "$BIN_DIR/llama-server" --version 2>&1 | head -1
  exit 0
fi

command -v gh >/dev/null || { echo "Needs the GitHub CLI (gh)." >&2; exit 1; }

tag="${1:-$(gh release list -R "$REPO" -L 1 --json tagName -q '.[0].tagName')}"
[[ -n "$tag" ]] || { echo "Could not resolve the latest release." >&2; exit 1; }

# Pick the CUDA flavour that matches the installed toolkit/driver (13.x preferred).
sys_cuda_major=""
for lib in /opt/cuda/lib64/libcudart.so.* /usr/local/cuda/lib64/libcudart.so.* /usr/lib/libcudart.so.*; do
  [[ -e "$lib" ]] || continue
  v="${lib##*libcudart.so.}"; sys_cuda_major="${v%%.*}"; break
done
assets="$(gh release view "$tag" -R "$REPO" --json assets -q '.assets[].name')"
pick=""
for want in "${sys_cuda_major:-13}" 13 12; do
  pick="$(grep -E "^llama-${tag}-bin-ubuntu-cuda-${want}\.[0-9]+-x64\.tar\.gz$" <<<"$assets" | sort -V | tail -1 || true)"
  [[ -n "$pick" ]] && break
done
[[ -n "$pick" ]] || { echo "No Ubuntu CUDA x64 build in $tag." >&2; exit 1; }
cuda_ver="$(sed -E 's/.*cuda-([0-9]+\.[0-9]+)-x64.*/\1/' <<<"$pick")"

dest="$OPT/llama-$tag"
if [[ -x "$dest/llama-server" ]]; then
  echo "$tag already installed at $dest"
else
  tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
  echo "Downloading $pick ..."
  gh release download "$tag" -R "$REPO" -p "$pick" -D "$tmp"
  tar -xzf "$tmp/$pick" -C "$OPT"
  if [[ "${cuda_ver%%.*}" != "${sys_cuda_major:-none}" ]]; then
    rt="cudart-llama-${tag}-bin-ubuntu-cuda-${cuda_ver}-x64.tar.gz"
    echo "System CUDA runtime is ${sys_cuda_major:-missing}; fetching $rt ..."
    gh release download "$tag" -R "$REPO" -p "$rt" -D "$tmp"
    tar -xzf "$tmp/$rt" -C "$OPT"
  fi
fi

# Smoke test before switching: the binary must load its CUDA backend and see a GPU.
if ! "$dest/llama-server" --list-devices 2>&1 | grep -q "CUDA0"; then
  echo "New build does not see a CUDA device; keeping the current one." >&2
  "$dest/llama-server" --list-devices 2>&1 | tail -5 >&2
  exit 1
fi

ln -sfn "llama-$tag" "$OPT/current"
ln -sfn "$OPT/current/llama-server" "$BIN_DIR/llama-server"
echo "llama-server -> $dest"
"$BIN_DIR/llama-server" --version 2>&1 | head -1

# Prune old builds (never the active one).
ls -1d "$OPT"/llama-b* 2>/dev/null | sort -V | head -n "-$KEEP" | while read -r old; do
  [[ "$(basename "$old")" == "llama-$tag" ]] && continue
  rm -rf -- "$old"; echo "Removed $(basename "$old")"
done
echo "Restart the LLM (or the stack) to use it."
