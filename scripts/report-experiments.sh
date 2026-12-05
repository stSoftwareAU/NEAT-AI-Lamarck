#!/usr/bin/env bash
# Summarise Lamarck strategy economics from experiments.jsonl.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <experiments.jsonl>" >&2
  exit 2
fi

JOURNAL="$1"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${LAMARCK_BIN:-}"
if [[ -z "$BIN" ]]; then
  BIN="$(cd "$ROOT" && ./scripts/runlib.sh)"
fi

exec "${BIN}" report "${JOURNAL}"
