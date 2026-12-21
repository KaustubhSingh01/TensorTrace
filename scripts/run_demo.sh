#!/usr/bin/env bash
# Start the demo producer (fake transformer) and the live TUI from one preset's build tree.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PRESET="${TENSORTRACE_PRESET:-release}"
BIN="$ROOT/build/$PRESET/bin"

for exe in tensortrace tensortrace_demo; do
    [ -x "$BIN/$exe" ] || { echo "missing $BIN/$exe — run ./scripts/build.sh --preset $PRESET first" >&2; exit 1; }
done

echo "[TensorTrace] starting demo producer..."
"$BIN/tensortrace_demo" &
DEMO_PID=$!
trap 'kill "$DEMO_PID" 2>/dev/null || true; wait "$DEMO_PID" 2>/dev/null || true' EXIT
sleep 0.4
"$BIN/tensortrace"
