#!/usr/bin/env bash
# Portable atomic GPU/MPS/MLX/Cycles lock for MacBook Air M4 16 GB swarm concurrency.
# Ensures only ONE heavy GPU/MPS/MLX/Blender-Cycles process executes at a time
# while multiple swarm workers edit code, research, and run lightweight CPU checks in parallel.
set -euo pipefail

LOCK_DIR="/tmp/pocket3d_gpu.lock"
PID_FILE="$LOCK_DIR/pid"
OWNER_FILE="$LOCK_DIR/owner"
MAX_STALE_SEC=2400

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <command> [args...]" >&2
    exit 2
fi

OWNER="${POCKET3D_LOCK_OWNER:-pid-$$}"

acquire_lock() {
    while ! mkdir "$LOCK_DIR" 2>/dev/null; do
        # Auto-recover stale lock if owning PID is dead or older than MAX_STALE_SEC
        if [ -f "$PID_FILE" ]; then
            OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
            if [ -n "$OLD_PID" ] && ! kill -0 "$OLD_PID" 2>/dev/null; then
                rm -rf "$LOCK_DIR" 2>/dev/null || true
                continue
            fi
        fi
        if [ -d "$LOCK_DIR" ]; then
            NOW="$(date +%s)"
            MTIME="$(stat -f %m "$LOCK_DIR" 2>/dev/null || echo "$NOW")"
            if [ $((NOW - MTIME)) -gt "$MAX_STALE_SEC" ]; then
                rm -rf "$LOCK_DIR" 2>/dev/null || true
                continue
            fi
        fi
        sleep 3
    done
    echo "$$" > "$PID_FILE"
    echo "$OWNER" > "$OWNER_FILE"
}

release_lock() {
    if [ -f "$PID_FILE" ] && [ "$(cat "$PID_FILE" 2>/dev/null || true)" = "$$" ]; then
        rm -rf "$LOCK_DIR" 2>/dev/null || true
    fi
}

acquire_lock
trap release_lock EXIT INT TERM

export HF_HOME="/Volumes/A/AI Workshop II/cache/hf"
export PIP_CACHE_DIR="/Volumes/A/AI Workshop II/cache/pip"
export TORCH_HOME="/Volumes/A/AI Workshop II/cache/torch"
export U2NET_HOME="/Volumes/A/AI Workshop II/cache/u2net"

"$@"
