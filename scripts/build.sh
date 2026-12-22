#!/usr/bin/env bash
# Configure + build TensorTrace through CMake presets (see CMakePresets.json).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PRESET="release"
EXTRA=()

usage() {
    cat <<'EOF'
usage: scripts/build.sh [--preset NAME | --debug | --asan | --tsan] [--with-llama LLAMA_CPP_DIR]

  --preset NAME        CMake preset: debug, release (default), asan-ubsan, tsan, llama
  --debug              same as --preset debug
  --asan               same as --preset asan-ubsan
  --tsan               same as --preset tsan
  --with-llama DIR     build the optional llama.cpp bridge against the llama.cpp tree in DIR
                       (a checkout built with CMake in DIR/build, or an install prefix);
                       with --preset llama the build goes to build/llama
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --preset)     PRESET="${2:?--preset needs a value}"; shift 2 ;;
        --debug)      PRESET="debug"; shift ;;
        --asan)       PRESET="asan-ubsan"; shift ;;
        --tsan)       PRESET="tsan"; shift ;;
        --with-llama) EXTRA+=("-DTENSORTRACE_WITH_LLAMA=ON" "-DLLAMA_CPP_DIR=${2:?--with-llama needs a path}"); shift 2 ;;
        -h|--help)    usage; exit 0 ;;
        *)            echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

cd "$ROOT"
cmake --preset "$PRESET" "${EXTRA[@]}"
cmake --build --preset "$PRESET" -j "$(nproc)"

echo ""
echo "  TUI  : $ROOT/build/$PRESET/bin/tensortrace"
echo "  Hook : $ROOT/build/$PRESET/lib/libtensortrace_hook.so"
echo "  Tests: ctest --preset $PRESET"
