#!/usr/bin/env bash
set -euo pipefail

KEYSTONE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="$KEYSTONE_DIR/.venv/bin/python"
COMFY_DIR="$KEYSTONE_DIR/engine/comfyui"
BERTH_BIN="${BERTH_BIN:-$(command -v berth 2>/dev/null || echo "$HOME/.local/bin/berth")}"
STATE_DIR="$HOME/.local/share/keystone"
BERTH_CFG="$STATE_DIR/berth.toml"
export BERTH_CONFIG="$BERTH_CFG"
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
  set +e
  trap '' EXIT INT TERM HUP PIPE
  echo 2>/dev/null || true
  echo "[keystone] Terminal closed / shutting down full stack..." 2>/dev/null || true

  # The watchdog stays armed until this teardown has finished: if this shell is killed
  # part-way (terminal closed while stopping), the watchdog completes the job.

  # Order matters: stop the Studio server first (no new LLM/ComfyUI work), then let
  # stop_stack.sh ask Berth to stop the LLM engines and ComfyUI while berthd and the
  # gateway are still alive (an engine whose broker is gone is orphaned, and ninfer
  # needs a clean SIGTERM to save its prefix cache). Only then sweep what is left.
  local name
  for name in studio comfyui-log; do
    local i
    for (( i=0; i<${#STARTED_NAMES[@]}; i++ )); do
      if [ "${STARTED_NAMES[$i]}" = "$name" ]; then
        stop_one_pid "${STARTED_PIDS[$i]}"
        rm -f "$PID_DIR/$name.pid"
      fi
    done
  done

  # Own session: a second Ctrl+C or the terminal's hang-up must not kill the teardown
  # half-way (that left Berth and ComfyUI running with no Studio).
  setsid --wait "$KEYSTONE_DIR/scripts/stop_stack.sh" --all --fast --from-start-stack \
    </dev/null >>"$LOG_DIR/watchdog.log" 2>&1 || true

  local i
  for (( i=${#STARTED_PIDS[@]}-1; i>=0; i-- )); do
    stop_one_pid "${STARTED_PIDS[$i]}"
    rm -f "$PID_DIR/${STARTED_NAMES[$i]}.pid"
  done

  # Teardown done: disarm the watchdog.
  if [ -f "$PID_DIR/watchdog.pid" ]; then
    local wd_pid
    wd_pid="$(cat "$PID_DIR/watchdog.pid" 2>/dev/null || true)"
    rm -f "$PID_DIR/watchdog.pid"
    if [ -n "$wd_pid" ] && kill -0 "$wd_pid" 2>/dev/null; then
      kill -TERM "$wd_pid" 2>/dev/null || true
    fi
  fi
  exec 9>&- 2>/dev/null || true
  echo "[keystone] Stopped." 2>/dev/null || true
}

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

trap cleanup EXIT INT TERM HUP

# Detached pipe-backed watchdog: if start_stack.sh is force-killed (SIGKILL on
# abrupt terminal close) and cleanup() never runs, pipe EOF / parent death
# triggers stop_stack.sh --all --fast automatically.
# IMPORTANT: pass code via -c so FD 0 stays attached to the exec 9> >(...) pipe
# (a heredoc on the same command replaces FD 0 and triggers immediate EOF teardown).
WD_PY_CODE="$(cat <<'WD_PY'
import os, selectors, signal, stat, subprocess, sys, time

os.setsid()
for sig in (signal.SIGHUP, signal.SIGPIPE, signal.SIGINT):
    signal.signal(sig, signal.SIG_IGN)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

stop_script, pid_file, parent_pid_s, log_path = sys.argv[1:5]
parent_pid = int(parent_pid_s)
with open(pid_file, "w", encoding="utf-8") as fh:
    fh.write(f"{os.getpid()}\n")

def parent_alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="replace") as fh:
            rest = fh.read().rsplit(")", 1)[-1].lstrip()
            return not rest.startswith("Z")
    except OSError:
        return False

is_pipe = stat.S_ISFIFO(os.fstat(0).st_mode)
sel = selectors.DefaultSelector() if is_pipe else None
if sel is not None:
    sel.register(0, selectors.EVENT_READ)
try:
    while True:
        if sel is not None:
            events = sel.select(timeout=0.5)
            if events:
                data = os.read(0, 64)
                if not data:
                    break
        else:
            time.sleep(0.5)
        if not parent_alive(parent_pid):
            break
    time.sleep(0.8)
    if os.path.isfile(pid_file):
        try:
            os.remove(pid_file)
        except OSError:
            pass
        with open(log_path, "ab") as lf:
            subprocess.run([stop_script, "--all", "--fast", "--from-start-stack"], stdout=lf, stderr=lf, check=False)
finally:
    if sel is not None:
        sel.close()
WD_PY
)"
exec 9> >("$VENV_PY" -u -c "$WD_PY_CODE" "$KEYSTONE_DIR/scripts/stop_stack.sh" "$PID_DIR/watchdog.pid" "$$" "$LOG_DIR/watchdog.log")

BERTH_SOCK="${BERTH_SOCKET:-/run/user/$(id -u)/berth.sock}"
if [ -x "$BERTH_BIN" ]; then
  if pgrep -u "$USER" -f "berth daemon" >/dev/null 2>&1; then
    BERTH_D_STATE="running"
  else
    "$BERTH_BIN" daemon -config "$BERTH_CFG" 9>&- >"$LOG_DIR/berth-daemon.log" 2>&1 &
    BERTH_D_PID="$!"
    register_pid "berth-daemon" "$BERTH_D_PID"
    for _ in $(seq 1 50); do
      [ -S "$BERTH_SOCK" ] && break
      kill -0 "$BERTH_D_PID" 2>/dev/null || break
      sleep 0.1
    done
    if [ ! -S "$BERTH_SOCK" ]; then
      echo "[keystone] WARNING: berth-daemon did not create $BERTH_SOCK — GPU leases will be UNPROTECTED; check $LOG_DIR/berth-daemon.log" >&2
    fi
    BERTH_D_STATE="started"
  fi

  if pgrep -u "$USER" -f "berth gateway" >/dev/null 2>&1; then
    BERTH_GW_STATE="running"
  else
    "$BERTH_BIN" gateway -config "$BERTH_CFG" --listen 127.0.0.1:9799 --comfyui-listen 127.0.0.1:8189 9>&- >"$LOG_DIR/berth-gateway.log" 2>&1 &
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
  mapfile -t COMFY_DYNAMIC_FLAGS < <("$VENV_PY" -m pipeline.berth --print-comfy-flags 2>/dev/null || printf '%s\n' --cache-ram 8 32 --disable-pinned-memory --vram-headroom 1 --preview-method auto --preview-size 512)
  (
    exec 9>&-
    cd "$COMFY_DIR"
    if [ -x "$BERTH_BIN" ]; then
      exec "$BERTH_BIN" run --as keystone-comfyui --priority foreground --drain-comfyui http://127.0.0.1:8188 --keep-comfyui-up --park hook -- \
        "$VENV_PY" "$COMFY_DIR/main.py" \
        --base-directory "$COMFY_DIR" \
        --extra-model-paths-config "$EXTRA_YAML" \
        --offline --disable-partner-nodes --disable-metadata --disable-manager-ui \
        --log-stdout "${COMFY_DYNAMIC_FLAGS[@]}" \
        --listen 127.0.0.1 --port 8188
    else
      exec "$VENV_PY" "$COMFY_DIR/main.py" \
        --base-directory "$COMFY_DIR" \
        --extra-model-paths-config "$EXTRA_YAML" \
        --offline --disable-partner-nodes --disable-metadata --disable-manager-ui \
        --log-stdout "${COMFY_DYNAMIC_FLAGS[@]}" \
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

"$VENV_PY" -u - "$LOG_DIR/comfyui.log" "$VERBOSE" 9>&- <<'PY' &
import ctypes, os, re, signal, sys, time

try:
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)
except Exception:
    pass

log_path = sys.argv[1]
verbose = sys.argv[2] == "1"

KEEP_RE = re.compile(
    r"(got prompt|Prompt executed in|Keystone|CurveAttn|"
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
export KEYSTONE_SUPERVISED=1
# The Studio UI's restart button drops $PID_DIR/studio.restart and exits; relaunch
# only the Studio on that marker. Any other exit (Ctrl+C, crash, stop_stack.sh)
# falls through to the EXIT trap teardown as before.
STUDIO_STATUS=0
while true; do
  rm -f "$PID_DIR/studio.restart"
  "$VENV_PY" -u -c '
import ctypes, runpy, signal
try:
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)
except Exception:
    pass
runpy.run_module("server.app", run_name="__main__")
' 9>&- > >(tee -a "$LOG_DIR/studio.log") 2>&1 &
  STUDIO_PID=$!
  register_pid "studio" "$STUDIO_PID"
  set +e
  wait "$STUDIO_PID"
  STUDIO_STATUS=$?
  set -e
  if [ -f "$PID_DIR/studio.restart" ]; then
    rm -f "$PID_DIR/studio.restart"
    echo "[keystone] Studio restart requested; relaunching (ComfyUI/Berth untouched)..."
    continue
  fi
  break
done
exit "$STUDIO_STATUS"
