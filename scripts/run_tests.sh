#!/usr/bin/env bash
# Run the test suite for one CMake preset (default: release) plus shell syntax checks.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PRESET="${1:-release}"

cd "$ROOT"
for script in scripts/*.sh; do
    bash -n "$script"
done
echo "bash -n: scripts/*.sh OK"

ctest --preset "$PRESET"
