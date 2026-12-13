#!/usr/bin/env bash
# Configure and build programmersRAG on Linux/macOS (GCC or Clang + Ninja).
# Usage: scripts/build.sh [preset] [extra cmake --build args]
# Presets: release (default), debug, core (no llama.cpp)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
preset="${1:-release}"
if (($#)); then
  shift
fi
cmake --preset "$preset"
cmake --build --preset "$preset" "$@"
