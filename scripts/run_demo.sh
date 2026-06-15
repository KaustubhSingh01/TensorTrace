#!/usr/bin/env bash
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"
LIB="$BUILD/lib"

[ -f "$BUILD/bin/tensortrace" ] || { echo "run ./scripts/build.sh first"; exit 1; }

rm -f /dev/shm/tensortrace

echo "[TensorTrace] compiling demo runner..."
g++ -std=c++17 -O2 -I"$ROOT/include" \
    "$ROOT/scripts/demo_runner.cpp" \
    -L"$LIB" -ltensortrace_hook -Wl,-rpath,"$LIB" \
    -o /tmp/tensortrace_demo

echo "[TensorTrace] starting fake model..."
/tmp/tensortrace_demo &
DEMO_PID=$!
trap "kill $DEMO_PID 2>/dev/null; rm -f /dev/shm/tensortrace /tmp/tensortrace_demo" EXIT
sleep 0.4
"$BUILD/bin/tensortrace"
