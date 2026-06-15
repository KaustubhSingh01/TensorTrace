#!/usr/bin/env bash
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"
rm -f /dev/shm/tensortrace
LD_LIBRARY_PATH="$BUILD/lib" "$BUILD/bin/test_ring"
