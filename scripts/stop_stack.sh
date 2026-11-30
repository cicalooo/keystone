#!/usr/bin/env bash
set -euo pipefail

BERTH_BIN="${BERTH_BIN:-$(command -v berth 2>/dev/null || echo "$HOME/.local/bin/berth")}"
PID_DIR="$HOME/.local/share/keystone/pids"
STOP_ALL="${1:-}"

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
    pid="$(cat "$file")"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      echo "[keystone] Stopping $name (pid=$pid)..."
      stop_pid_tree "$pid"
    fi
    rm -f "$file"
  fi
}

stop_pidfile "studio"
stop_pidfile "comfyui-log"

if [ -x "$BERTH_BIN" ]; then
  timeout 5 "$BERTH_BIN" stop keystone-llamacpp --wait >/dev/null 2>&1 || true
  timeout 5 "$BERTH_BIN" stop keystone-ninfer --wait >/dev/null 2>&1 || true
fi

if [ "$STOP_ALL" = "--all" ]; then
  if [ -x "$BERTH_BIN" ]; then
    timeout 5 "$BERTH_BIN" stop keystone-comfyui --wait >/dev/null 2>&1 || true
  fi
  stop_pidfile "comfyui"
  stop_pidfile "berth-gateway"
  stop_pidfile "berth-daemon"
fi

echo "[keystone] Stopped."
