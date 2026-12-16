#!/usr/bin/env bash
# Require every `denoland/setup-deno` step to install the one Deno pinned in
# `.deno-version` (Deno migration phase 0, "freeze").
#
# Why this exists:
#   `deno-version: v2.x` installs whatever the newest Deno 2.x is on the day
#   CI runs, so the toolchain moves under a PR without anyone changing a line.
#   Hosts and CI read one file, `.deno-version` at the repo root, so the pin
#   lives in one place and moving Deno is a one-line, reviewed change.
#
# What the gate asserts:
#   1. Every `denoland/setup-deno` step in `.github/workflows/*.yml` and
#      `.github/actions/*/action.yml` sets `deno-version-file: .deno-version`.
#   2. None of them also sets `deno-version:`.
#   3. `.deno-version` holds exactly one exact 2.9.x version and a newline.
#
# Exit codes: 0 pinned, 1 a step or the pin file is wrong, 2 invalid usage.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
EXIT_CODE=0

usage() {
  cat <<'USAGE'
Usage: check-workflow-deno-pin.sh [--root DIR]

Fails unless every denoland/setup-deno step under DIR/.github (default: this
repository) reads `deno-version-file: .deno-version`, none sets
`deno-version:`, and DIR/.deno-version holds one exact 2.9.x version.

Exit codes: 0 pinned, 1 a step or the pin file is wrong, 2 invalid usage.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h | --help)
      usage
      exit 0
      ;;
    --root)
      if [[ $# -lt 2 ]]; then
        echo "FAIL: --root requires a directory argument" >&2
        exit 2
      fi
      REPO_ROOT="$2"
      shift 2
      ;;
    *)
      echo "FAIL: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -d "$REPO_ROOT/.github" ]]; then
  echo "FAIL: no .github directory under $REPO_ROOT" >&2
  exit 2
fi

# Print one FAIL line per bad setup-deno step in a workflow or action file.
# A step is the block from its `- ` line to the next line (not a comment)
# indented no deeper than that dash.
check_file() {
  awk -v file="$1" '
    function indent(s) { match(s, /^ */); return RLENGTH }
    { lines[NR] = $0 }
    END {
      for (i = 1; i <= NR; i++) {
        if (lines[i] !~ /^ *- /) continue
        d = indent(lines[i]); is_deno = 0; has_file = 0; has_version = 0
        for (j = i; j <= NR; j++) {
          l = lines[j]
          if (j > i && l ~ /[^ ]/ && l !~ /^ *#/ && indent(l) <= d) break
          if (l ~ /^ *(- )?uses: *["\047]?denoland\/setup-deno@/) { is_deno = 1; at = j }
          if (l ~ /^ *deno-version-file: *["\047]?\.deno-version["\047]? *(#.*)?$/) has_file = 1
          if (l ~ /^ *deno-version: /) has_version = 1
        }
        if (!is_deno) continue
        if (!has_file) printf "FAIL %s:%d: setup-deno must set `deno-version-file: .deno-version`\n", file, at
        if (has_version) printf "FAIL %s:%d: setup-deno must not set `deno-version:` (the pin lives in .deno-version)\n", file, at
      }
    }' "$2"
}

while IFS= read -r path; do
  failures="$(check_file "${path#"$REPO_ROOT"/}" "$path")"
  if [[ -n "$failures" ]]; then
    echo "$failures" >&2
    EXIT_CODE=1
  fi
done < <(find "$REPO_ROOT/.github/workflows" "$REPO_ROOT/.github/actions" \
  -type f \( -name '*.yml' -o -name '*.yaml' \) 2>/dev/null | sort)

VERSION_FILE="$REPO_ROOT/.deno-version"
EXACT_29=$'^2\\.9\\.[0-9]+\n$'
if [[ ! -f "$VERSION_FILE" ]]; then
  echo "FAIL .deno-version is missing" >&2
  EXIT_CODE=1
else
  # Append a sentinel so command substitution keeps the trailing newline.
  content="$(cat "$VERSION_FILE"; printf x)"
  if [[ ! "${content%x}" =~ $EXACT_29 ]]; then
    echo "FAIL .deno-version must hold exactly one 2.9.x version and a newline" >&2
    EXIT_CODE=1
  fi
fi

if [[ "$EXIT_CODE" -ne 0 ]]; then
  echo "check-workflow-deno-pin: FAILED" >&2
  exit 1
fi
echo "check-workflow-deno-pin: every setup-deno step installs Deno $(cat "$VERSION_FILE") from .deno-version"
