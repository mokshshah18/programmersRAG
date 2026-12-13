#!/usr/bin/env bash
# Build and run the C++ and frontend tests without downloading models.
# Usage: scripts/test.sh [preset] [extra ctest args]
# Presets: core (default, no llama.cpp), release, debug
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
preset="${1:-core}"
if (($#)); then
  shift
fi

if ! command -v node >/dev/null 2>&1; then
  echo "error: Node.js is required for the frontend tests. Install Node.js 22 or newer." >&2
  exit 1
fi

scripts/build.sh "$preset"
ctest --preset "$preset" "$@"
node frontend/dev/test.js
