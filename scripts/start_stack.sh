#!/usr/bin/env bash
set -euo pipefail

KEYSTONE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="$KEYSTONE_DIR/.venv/bin/python"
COMFY_DIR="$KEYSTONE_DIR/engine/comfyui"
BERTH_BIN="${BERTH_BIN:-$(command -v berth 2>/dev/null || echo "$HOME/.local/bin/berth")}"
STATE_DIR="$HOME/.local/share/keystone"
BERTH_CFG="$STATE_DIR/berth.toml"
EXTRA_YAML="$STATE_DIR/extra_model_paths.yaml"
KV_DIR="$HOME/.cache/berth/kv/keystone-llamacpp"
LOG_DIR="$STATE_DIR/logs"
PID_DIR="$STATE_DIR/pids"

VERBOSE=0
for arg in "$@"; do
  case "$arg" in
    -v|--verbose) VERBOSE=1 ;;
  esac
done

mkdir -p "$KV_DIR" "$STATE_DIR" "$LOG_DIR" "$PID_DIR"
chmod 700 "$KV_DIR" "$STATE_DIR" "$LOG_DIR" "$PID_DIR"
chmod 700 "$STATE_DIR/media" "$STATE_DIR/thumbs" 2>/dev/null || true
chmod 600 "$STATE_DIR/studio.db"* "$STATE_DIR/vault.json" 2>/dev/null || true

if [ ! -f "$COMFY_DIR/main.py" ]; then
  echo "[keystone] Missing ComfyUI checkout at $COMFY_DIR/main.py." >&2
  echo "[keystone] Run ./scripts/setup_venv.sh first to clone ComfyUI and set up .venv." >&2
  exit 1
fi
mkdir -p "$COMFY_DIR/custom_nodes"
if [ -L "$COMFY_DIR/custom_nodes/keystone_nodes" ] || [ ! -e "$COMFY_DIR/custom_nodes/keystone_nodes" ]; then
  ln -sfn ../../../keystone_nodes "$COMFY_DIR/custom_nodes/keystone_nodes"
fi

# Generate fresh berth.toml + extra_model_paths.yaml from keystone config.json
cd "$KEYSTONE_DIR"
"$VENV_PY" -m pipeline.berth --write-config >/dev/null
chmod 600 "$BERTH_CFG" 2>/dev/null || true

STARTED_PIDS=()
STARTED_NAMES=()
CLEANED_UP=0

register_pid() {
  local name="$1"
  local pid="$2"
  echo "$pid" >"$PID_DIR/$name.pid"
  STARTED_NAMES+=("$name")
  STARTED_PIDS+=("$pid")
}

stop_one_pid() {
  local pid="$1"
  if [ -z "$pid" ]; then
    return 0
  fi
  pkill -TERM -P "$pid" 2>/dev/null || true
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$pid" 2>/dev/null || return 0
      sleep 0.2
    done
    pkill -KILL -P "$pid" 2>/dev/null || true
    kill -KILL "$pid" 2>/dev/null || true
  fi
}

cleanup() {
  if [ "$CLEANED_UP" -eq 1 ]; then
    return
  fi
  CLEANED_UP=1
  trap - EXIT INT TERM HUP
  echo
  echo "[keystone] Shutting down..."

  local i
  for (( i=${#STARTED_PIDS[@]}-1; i>=0; i-- )); do
    local name="${STARTED_NAMES[$i]}"
    local pid="${STARTED_PIDS[$i]}"
    stop_one_pid "$pid"
    rm -f "$PID_DIR/$name.pid"
  done

  if [ -x "$BERTH_BIN" ]; then
    timeout 6 "$BERTH_BIN" stop keystone-llamacpp --wait >/dev/null 2>&1 || true
    timeout 6 "$BERTH_BIN" stop keystone-ninfer --wait >/dev/null 2>&1 || true
  fi
  echo "[keystone] Stopped."
}

trap cleanup EXIT INT TERM HUP

if [ -x "$BERTH_BIN" ]; then
  if ! CHECK_OUT="$("$BERTH_BIN" config check --strict --config "$BERTH_CFG" 2>&1)"; then
    echo "[keystone] Berth config check failed:" >&2
    echo "$CHECK_OUT" >&2
    exit 1
  fi
fi

if ss -tln 2>/dev/null | grep -q ":8190 "; then
  echo "[keystone] Port 8190 is already in use. Run stop_stack.sh first." >&2
  exit 1
fi

if [ -x "$BERTH_BIN" ]; then
  if pgrep -u "$USER" -f "berth daemon" >/dev/null 2>&1; then
    BERTH_D_STATE="running"
  else
    "$BERTH_BIN" daemon -config "$BERTH_CFG" >"$LOG_DIR/berth-daemon.log" 2>&1 &
    register_pid "berth-daemon" "$!"
    sleep 0.8
    BERTH_D_STATE="started"
  fi

  if pgrep -u "$USER" -f "berth gateway" >/dev/null 2>&1; then
    BERTH_GW_STATE="running"
  else
    "$BERTH_BIN" gateway -config "$BERTH_CFG" --listen 127.0.0.1:9799 --comfyui-listen 127.0.0.1:8189 >"$LOG_DIR/berth-gateway.log" 2>&1 &
    register_pid "berth-gateway" "$!"
    sleep 0.8
    BERTH_GW_STATE="started"
  fi
else
  BERTH_D_STATE="absent"
  BERTH_GW_STATE="absent"
fi

touch "$LOG_DIR/comfyui.log"
if ss -tln 2>/dev/null | grep -q ":8188 "; then
  COMFY_STATE="running"
  # A stale worker from another checkout (or pre-fix code) may own the port
  # while this stack believes ComfyUI is up. Flag it instead of silently
  # attaching to it.
  if ! pgrep -u "$USER" -f "base-directory $COMFY_DIR" >/dev/null 2>&1; then
    echo "[keystone] WARNING: :8188 is busy but no ComfyUI worker for $COMFY_DIR owns it (stale worker with old code?)." >&2
    echo "[keystone] Run ./scripts/stop_stack.sh --all from the checkout that owns it, then start again." >&2
    ss -tlnp 2>/dev/null | grep ":8188 " >&2 || true
  fi
else
  (
    cd "$COMFY_DIR"
    if [ -x "$BERTH_BIN" ]; then
      exec "$BERTH_BIN" run --as keystone-comfyui --priority foreground --drain-comfyui http://127.0.0.1:8188 --keep-comfyui-up -- \
        "$VENV_PY" "$COMFY_DIR/main.py" \
        --base-directory "$COMFY_DIR" \
        --extra-model-paths-config "$EXTRA_YAML" \
        --offline --disable-partner-nodes --disable-metadata --disable-manager-ui \
        --log-stdout --cache-ram 8 32 --disable-pinned-memory --vram-headroom 1 \
        --listen 127.0.0.1 --port 8188
    else
      exec "$VENV_PY" "$COMFY_DIR/main.py" \
        --base-directory "$COMFY_DIR" \
        --extra-model-paths-config "$EXTRA_YAML" \
        --offline --disable-partner-nodes --disable-metadata --disable-manager-ui \
        --log-stdout --cache-ram 8 32 --disable-pinned-memory --vram-headroom 1 \
        --listen 127.0.0.1 --port 8188
    fi
  ) >"$LOG_DIR/comfyui.log" 2>&1 &
  register_pid "comfyui" "$!"
  COMFY_STATE="starting"
  printf "[keystone] Waiting for bundled ComfyUI (:8188)..."
  for _ in $(seq 1 60); do
    if ss -tln 2>/dev/null | grep -q ":8188 "; then
      COMFY_STATE="ready"
      break
    fi
    sleep 0.5
  done
  echo " ${COMFY_STATE}."
fi

echo "keystone | WebUI: http://127.0.0.1:8190 | ComfyUI: :8188 (proxy :8189) | Berth: :9799"
echo "Services: berthd=${BERTH_D_STATE} gateway=${BERTH_GW_STATE} comfyui=${COMFY_STATE} | Logs: ${LOG_DIR}"
echo "Live ComfyUI generation, Keystone node status & progress below (Ctrl+C or close terminal to stop; -v for verbose)."
echo "--------------------------------------------------------------------------------"

"$VENV_PY" -u - "$LOG_DIR/comfyui.log" "$VERBOSE" <<'PY' &
import ctypes, os, re, signal, sys, time

try:
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)
except Exception:
    pass

log_path = sys.argv[1]
verbose = sys.argv[2] == "1"

KEEP_RE = re.compile(
    r"(got prompt|Prompt executed in|Keystone|CurveAttn|SmallBig|"
    r"compute dtype|allow_fp16_accumulation|Requested to load|"
    r"prepared for dynamic VRAM|berth:|ERROR|Error:|Exception|"
    r"Traceback|CUDA|OutOfMemory|OOM|WARNING)",
    re.I,
)
SKIP_RE = re.compile(
    r"(\[DEPRECATION WARNING\]|^\s*\d+%\|.*it/s\]|Import times for custom nodes)",
    re.I,
)

def open_at_end(path):
    f = open(path, "r", encoding="utf-8", errors="replace")
    f.seek(0, os.SEEK_END)
    return f, os.fstat(f.fileno()).st_ino

f, cur_ino = open_at_end(log_path)
last_line = ""
try:
    while True:
        line = f.readline()
        if not line:
            try:
                st = os.stat(log_path)
                if st.st_ino != cur_ino or st.st_size < f.tell():
                    f.close()
                    f, cur_ino = open_at_end(log_path)
            except OSError:
                pass
            time.sleep(0.15)
            continue
        if "\r" in line and not verbose:
            continue
        clean = line.strip()
        if not clean:
            continue
        if not verbose:
            if SKIP_RE.search(clean):
                continue
            if not KEEP_RE.search(clean):
                continue
            if clean == last_line:
                continue
        last_line = clean
        ts = time.strftime("%H:%M:%S")
        print(f"{ts} [comfyui] {clean}", flush=True)
except (KeyboardInterrupt, SystemExit):
    pass
finally:
    try:
        f.close()
    except Exception:
        pass
PY
register_pid "comfyui-log" "$!"

cd "$KEYSTONE_DIR"
export STUDIO_VERBOSE="$VERBOSE"
"$VENV_PY" -u -c '
import ctypes, runpy, signal
try:
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)
except Exception:
    pass
runpy.run_module("server.app", run_name="__main__")
' > >(tee -a "$LOG_DIR/studio.log") 2>&1 &
STUDIO_PID=$!
register_pid "studio" "$STUDIO_PID"

set +e
wait "$STUDIO_PID"
STATUS=$?
set -e
exit "$STATUS"
