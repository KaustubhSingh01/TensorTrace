#!/usr/bin/env bash
# Live demo without a GPU: `tensortrace demo` runs the seeded 16-layer simulator
# (tensortrace_demo) on a private shared-memory ring and attaches the six-panel TUI to it.
# Quit with q (or Ctrl+C); the producer is stopped and its ring removed on every exit path.
#
# usage: scripts/run_demo.sh [demo options]   e.g. --seed 7 --tokens-per-s 20 --layers 24
#        (see: build/<preset>/bin/tensortrace demo --help)
#   TENSORTRACE_PRESET   build tree to use: release (default), debug, asan-ubsan, tsan
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PRESET="${TENSORTRACE_PRESET:-release}"
BIN="$ROOT/build/$PRESET/bin"
# The hook library of the same build tree (Python producers started from this environment).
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

# exec keeps this shell's pid, so the ring is /tt_demo_$$ (an explicit --name in "$@" wins).
exec "$BIN/tensortrace" demo --name "/tt_demo_$$" "$@"
