#!/usr/bin/env bash
set -euo pipefail

BERTH_BIN="${BERTH_BIN:-$(command -v berth 2>/dev/null || echo "$HOME/.local/bin/berth")}"
PID_DIR="$HOME/.local/share/keystone/pids"
# Default: stop everything Keystone runs (Studio, LLM engines, ComfyUI, Berth).
#   --llm-only   stop only the Studio UI and the LLM engines (leave ComfyUI + Berth up)
#   --fast       bounded waits, for terminal-close teardown
#   --all        accepted for compatibility (same as the default)
STOP_ALL=1
FAST=0
FROM_START=0
for arg in "$@"; do
  case "$arg" in
    --all) STOP_ALL=1 ;;
    --llm-only) STOP_ALL=0 ;;
    --fast) FAST=1 ;;
    --from-start-stack) FROM_START=1 ;;
  esac
done

# A teardown must run to the end: ignore Ctrl+C / hang-up once started (re-run to retry).
trap '' INT HUP

# Cancel any UI-requested Studio restart so start_stack.sh does not relaunch it.
rm -f "$PID_DIR/studio.restart"

LLM_WAIT=15
COMFY_WAIT=30
# ninfer-serve writes its prefix-cache file on SIGTERM; never cut that short.
NINFER_WAIT=20
if [ "$FAST" -eq 1 ]; then
  LLM_WAIT=3
  COMFY_WAIT=4
  NINFER_WAIT=10
fi

# Run from another terminal while start_stack.sh is up: stopping the Studio makes
# start_stack.sh run its own full teardown, so let that finish instead of racing it.
if [ "$FROM_START" -eq 0 ] && [ "$STOP_ALL" -eq 1 ]; then
  start_pid="$(pgrep -u "$USER" -f "scripts/start_stack\.sh" 2>/dev/null | head -n1 || true)"
else
  start_pid=""
fi

stop_pid_tree() {
  local pid="$1"
  if [ -z "$pid" ]; then
    return 0
  fi
  pkill -TERM -P "$pid" 2>/dev/null || true
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.2
    done
    pkill -KILL -P "$pid" 2>/dev/null || true
    kill -KILL "$pid" 2>/dev/null || true
  fi
}

stop_pidfile() {
  local name="$1"
  local file="$PID_DIR/$name.pid"
  if [ -f "$file" ]; then
    local pid
    pid="$(cat "$file" 2>/dev/null || true)"
    if [ -n "$pid" ] && [ "$pid" != "$$" ] && [ "$pid" != "$PPID" ] && kill -0 "$pid" 2>/dev/null; then
      echo "[keystone] Stopping $name (pid=$pid)..."
      stop_pid_tree "$pid"
    fi
    if [ "$pid" != "$PPID" ]; then
      rm -f "$file"
    fi
  fi
}

# Belt-and-braces: `berth stop --wait` can miss its window (short `timeout`
# vs long queue drain + engine grace), leaving a stale worker serving :8188
# with old code while start_stack.sh silently reuses the port. Sweep anything
# still matching our supervised engines and report.
ensure_dead() {
    local pattern="$1" label="$2" grace="${3:-25}" pids=""
    pids="$(pgrep -u "$USER" -f "$pattern" 2>/dev/null || true)"
    if [ -z "$pids" ]; then
        return 0
    fi
    echo "[keystone] Stopping leftover $label (pids: $pids)..."
    # shellcheck disable=SC2086
    kill -TERM $pids 2>/dev/null || true
    local _i
    for _i in $(seq 1 "$grace"); do
        pids="$(pgrep -u "$USER" -f "$pattern" 2>/dev/null || true)"
        if [ -z "$pids" ]; then
            echo "[keystone] $label stopped."
            return 0
        fi
        sleep 0.2
    done
    # shellcheck disable=SC2086
    kill -KILL $pids 2>/dev/null || true
    sleep 0.5
    pids="$(pgrep -u "$USER" -f "$pattern" 2>/dev/null || true)"
    if [ -n "$pids" ]; then
        echo "[keystone] WARNING: $label still alive after KILL (pids: $pids)." >&2
    else
        echo "[keystone] $label stopped."
    fi
    return 0
}

stop_pidfile "studio"
stop_pidfile "comfyui-log"
stop_pidfile "watchdog"

if [ -x "$BERTH_BIN" ]; then
    timeout "$LLM_WAIT" "$BERTH_BIN" stop keystone-llamacpp --wait >/dev/null 2>&1 || true
    # ninfer-serve saves its prefix-cache file on stop: let it finish.
    timeout "$NINFER_WAIT" "$BERTH_BIN" stop keystone-ninfer --wait >/dev/null 2>&1 || true
    timeout "$NINFER_WAIT" "$BERTH_BIN" stop keystone-basalt --wait >/dev/null 2>&1 || true
fi

if [ -n "$start_pid" ] && kill -0 "$start_pid" 2>/dev/null; then
    echo "[keystone] Waiting for start_stack.sh (pid=$start_pid) to finish its teardown..."
    for _ in $(seq 1 300); do
        kill -0 "$start_pid" 2>/dev/null || break
        sleep 0.2
    done
fi

if [ "$STOP_ALL" -eq 1 ]; then
    if [ -x "$BERTH_BIN" ]; then
        # Draining a busy queue plus engine grace can take a while; --fast caps it
        # for terminal-close teardown before a terminal escalates to SIGKILL.
        timeout "$COMFY_WAIT" "$BERTH_BIN" stop keystone-comfyui --wait >/dev/null 2>&1 || true
    fi
    stop_pidfile "comfyui"
    stop_pidfile "berth-gateway"
    stop_pidfile "berth-daemon"
    ensure_dead "llama-server.*(keystone-llamacpp|--port 8081)" "stale llama-server"
    ensure_dead "ninfer(-serve|-multicall).*--port 8082" "stale ninfer-serve" 75
    ensure_dead "serve\.server.*--port 8083" "stale basalt" 75
    ensure_dead "berth run.*--as keystone-(llamacpp|ninfer|basalt)" "stale LLM supervisor" 75
    ensure_dead "berth run.*keystone-comfyui" "stale ComfyUI supervisor"
    ensure_dead "comfyui/main\.py.*keystone" "stale ComfyUI worker"
    ensure_dead "berth gateway" "stale berth gateway"
    ensure_dead "berth daemon" "stale berth daemon"
    ensure_dead "server\.app" "stale Studio server"
    # The Studio re-launches Berth on settings changes; never leave its pids behind.
    rm -f "$PID_DIR/berth-daemon.pid" "$PID_DIR/berth-gateway.pid" "$PID_DIR/comfyui.pid"
    if ss -tln 2>/dev/null | grep -q ":8190 "; then
        echo "[keystone] Port 8190 still busy; stopping listeners..." >&2
        pids8190="$(ss -tlnp 2>/dev/null | grep ":8190 " | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u || true)"
        for p in $pids8190; do
            if [ -n "$p" ] && [ "$p" != "$$" ]; then
                stop_pid_tree "$p"
            fi
        done
        if ss -tln 2>/dev/null | grep -q ":8190 "; then
            echo "[keystone] WARNING: port 8190 still busy after stop:" >&2
            ss -tlnp 2>/dev/null | grep ":8190 " >&2 || true
        fi
    fi
fi

echo "[keystone] Stopped."
