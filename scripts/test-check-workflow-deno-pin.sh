#!/usr/bin/env bash
# WHAT: check-workflow-deno-pin.sh is a real Deno pin gate (Deno migration
# phase 0). Since NEAT-AI-core#1059 it hands over to the shared
# scripts/check-deno-pin.sh, so these fixtures test that shared checker
# through the old name. This file stays only because ci.yml still calls it;
# delete it (and the wrapper) once ci.yml runs scripts/check-deno-pin.sh.
#
# Runs the real gate against throwaway repo fixtures and asserts exit codes:
# a `denoland/setup-deno` step must read `deno-version-file: .deno-version`,
# must not also set `deno-version:`, and `.deno-version` must hold exactly one
# 2.9.x version.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECK="$SCRIPT_DIR/check-workflow-deno-pin.sh"
FAILS=0

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

assert_exit() {
  local label="$1" expected="$2"
  shift 2
  set +e
  "$@" >/dev/null 2>&1
  local got=$?
  set -e
  if [[ "$got" -eq "$expected" ]]; then
    echo "OK   $label (exit $got)"
  else
    echo "FAIL $label (expected exit $expected, got $got)" >&2
    FAILS=$((FAILS + 1))
  fi
}

# fixture NAME VERSION_FILE_CONTENT STEP_WITH_LINES...
# Writes a repo with one workflow whose setup-deno step has the given `with:`
# lines. VERSION_FILE_CONTENT "-" means no `.deno-version` at all.
fixture() {
  local name="$1" version="$2"
  shift 2
  local root="$WORK/$name"
  mkdir -p "$root/.github/workflows"
  if [[ "$version" != "-" ]]; then
    printf '%b' "$version" > "$root/.deno-version"
  fi
  {
    printf 'jobs:\n  check:\n    steps:\n'
    printf '      - uses: actions/checkout@abc\n'
    printf '      - name: Install Deno\n'
    printf '        uses: denoland/setup-deno@def  # v2.0.5\n'
    printf '        with:\n'
    local line
    for line in "$@"; do
      printf '          %s\n' "$line"
    done
    printf '      - run: deno --version\n'
  } > "$root/.github/workflows/ci.yml"
  printf '%s' "$root"
}

pinned="$(fixture pinned '2.9.9\n' 'deno-version-file: .deno-version')"
assert_exit "setup-deno reads .deno-version holding 2.9.9" 0 "$CHECK" --root "$pinned"

floating="$(fixture floating '2.9.9\n' 'deno-version: v2.x')"
assert_exit "setup-deno with deno-version: v2.x fails" 1 "$CHECK" --root "$floating"

both="$(fixture both '2.9.9\n' 'deno-version-file: .deno-version' 'deno-version: 2.9.9')"
assert_exit "setup-deno with both inputs fails" 1 "$CHECK" --root "$both"

other_file="$(fixture other-file '2.9.9\n' 'deno-version-file: .tool-versions')"
assert_exit "setup-deno reading another file fails" 1 "$CHECK" --root "$other_file"

no_with="$(fixture no-with '2.9.9\n' 'cache: true')"
assert_exit "setup-deno with no version input fails" 1 "$CHECK" --root "$no_with"

missing="$(fixture missing - 'deno-version-file: .deno-version')"
assert_exit "missing .deno-version fails" 1 "$CHECK" --root "$missing"

range="$(fixture range 'v2.x\n' 'deno-version-file: .deno-version')"
assert_exit ".deno-version holding v2.x fails" 1 "$CHECK" --root "$range"

old="$(fixture old '2.8.1\n' 'deno-version-file: .deno-version')"
assert_exit ".deno-version holding 2.8.1 fails" 1 "$CHECK" --root "$old"

two="$(fixture two '2.9.9\n2.9.8\n' 'deno-version-file: .deno-version')"
assert_exit ".deno-version holding two versions fails" 1 "$CHECK" --root "$two"

# A composite action's setup-deno step is held to the same rule.
action="$(fixture action '2.9.9\n' 'deno-version-file: .deno-version')"
mkdir -p "$action/.github/actions/setup"
cat > "$action/.github/actions/setup/action.yml" <<'YML'
runs:
  using: composite
  steps:
    - uses: denoland/setup-deno@def
      with:
        deno-version: v2.x
YML
assert_exit "composite action with deno-version: v2.x fails" 1 "$CHECK" --root "$action"

# The shared checker also needs the checkout first: setup-deno reads
# .deno-version from the workspace.
no_checkout="$(fixture no-checkout '2.9.9\n' 'deno-version-file: .deno-version')"
sed -i '/actions\/checkout/d' "$no_checkout/.github/workflows/ci.yml"
assert_exit "setup-deno before any checkout fails" 1 "$CHECK" --root "$no_checkout"

assert_exit "unknown option is invalid usage" 2 "$CHECK" --bogus

assert_exit "this repository passes" 0 "$CHECK"

if [[ "$FAILS" -ne 0 ]]; then
  echo "check-workflow-deno-pin.sh: $FAILS assertion(s) failed" >&2
  exit 1
fi
echo "check-workflow-deno-pin.sh: all assertions passed"
