#!/usr/bin/env bash
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"
ARGS="-DCMAKE_BUILD_TYPE=Release"
while [[ $# -gt 0 ]]; do
    case $1 in
        --with-llama) ARGS="$ARGS -DWITH_LLAMA_CPP=ON -DLLAMA_ROOT=$2"; shift;;
        --with-cuda)  ARGS="$ARGS -DWITH_CUDA=ON";;
        --debug)      ARGS="${ARGS/Release/Debug}";;
        *) echo "unknown: $1"; exit 1;;
    esac
    shift
done
mkdir -p "$BUILD" && cd "$BUILD"
cmake "$ROOT" $ARGS
make -j$(nproc)
echo ""
echo "  TUI  : $BUILD/bin/tensortrace"
echo "  Hook : $BUILD/lib/libtensortrace_hook.so
echo "  Tests: $BUILD/bin/test_ring"
