#!/usr/bin/env bash
# Thin wrapper (NEAT-AI-core#1059): the Deno pin check has one home,
# scripts/check-deno-pin.sh, copied from NEAT-AI-core. This name stays only
# because .github/workflows/ci.yml still calls it; delete this file once
# ci.yml calls scripts/check-deno-pin.sh directly.
#
# With no arguments it checks this repository, wherever it is run from.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -eq 0 ]]; then
  exec "$SCRIPT_DIR/check-deno-pin.sh" --root "$SCRIPT_DIR/.."
fi
exec "$SCRIPT_DIR/check-deno-pin.sh" "$@"
