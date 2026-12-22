#!/usr/bin/env bash
# Live demo without a GPU: the seeded 16-layer simulator (tensortrace_demo) publishes into a
# private shared-memory ring and the six-panel TUI attaches to it. Quit with q (or Ctrl+C);
# the producer is stopped and its ring removed on every exit path.
#
# usage: scripts/run_demo.sh [demo options]   e.g. --seed 7 --tokens-per-s 20 --layers 24
#        (see: build/<preset>/bin/tensortrace_demo --help)
#   TENSORTRACE_PRESET   build tree to use: release (default), debug, asan-ubsan, tsan
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PRESET="${TENSORTRACE_PRESET:-release}"
BIN="$ROOT/build/$PRESET/bin"
# The hook library of the same build tree (used by Python producers started from this shell).
export TENSORTRACE_LIB="$ROOT/build/$PRESET/lib/libtensortrace_hook.so"

for f in "$BIN/tensortrace" "$BIN/tensortrace_demo" "$TENSORTRACE_LIB"; do
    if [ ! -e "$f" ]; then
        echo "missing $f: run scripts/build.sh --preset $PRESET first" >&2
        exit 1
    fi
done
if [ ! -t 0 ] || [ ! -t 1 ]; then
    echo "run_demo.sh needs an interactive terminal" >&2
    exit 1
fi

RING="/tt_demo_$$"
DEMO_PID=""
LOG="$(mktemp "${TMPDIR:-/tmp}/tensortrace-demo.XXXXXX")"

cleanup() {
    if [ -n "$DEMO_PID" ]; then
        kill -TERM "$DEMO_PID" 2>/dev/null || true
        wait "$DEMO_PID" 2>/dev/null || true
    fi
    rm -f "/dev/shm$RING"
    if [ -s "$LOG" ]; then
        echo "tensortrace_demo:" >&2
        cat "$LOG" >&2
    fi
    rm -f "$LOG"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

"$BIN/tensortrace_demo" --name "$RING" --quiet "$@" 2>"$LOG" &
DEMO_PID=$!

# Wait up to 5 s for the ring; stop early if the producer fails.
for _ in $(seq 50); do
    [ -e "/dev/shm$RING" ] && break
    if ! kill -0 "$DEMO_PID" 2>/dev/null; then
        DEMO_PID=""
        echo "tensortrace_demo exited before creating $RING" >&2
        exit 1
    fi
    sleep 0.1
done

set +e
"$BIN/tensortrace" --session "$RING"
STATUS=$?
set -e
exit "$STATUS"
