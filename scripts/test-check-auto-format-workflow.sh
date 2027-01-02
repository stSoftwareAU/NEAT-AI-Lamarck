#!/usr/bin/env bash
# WHAT: check-auto-format-workflow.sh gates the milestone branch filter (Issue #168).
#
# Milestone sub-issue PRs target `milestone/<slug>`, so the auto-format gate
# must list a milestone glob in its `pull_request.branches` filter. Runs the
# real validator against generated fixtures; asserts exit codes only.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECK="$SCRIPT_DIR/check-auto-format-workflow.sh"
WORKFLOW="$SCRIPT_DIR/../.github/workflows/auto-format.yml"
FAILS=0

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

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

# Baseline: the workflow this repo actually ships must satisfy every rule.
assert_exit "shipped auto-format.yml passes" 0 "$CHECK" "$WORKFLOW"

# Strip every milestone reference to build the regression fixture.
NO_MILESTONE="$TMP_DIR/no-milestone.yml"
grep -v 'milestone/' "$WORKFLOW" >"$NO_MILESTONE"
assert_exit "no milestone branch filter → fail" 1 "$CHECK" "$NO_MILESTONE"

# A prose mention is not a branch filter — comments must not satisfy the rule.
COMMENT_ONLY="$TMP_DIR/comment-only.yml"
{
  echo "# milestone/** PRs are handled elsewhere"
  cat "$NO_MILESTONE"
} >"$COMMENT_ONLY"
assert_exit "milestone only in a comment → fail" 1 "$CHECK" "$COMMENT_ONLY"

# Single-level glob in block sequence form is accepted.
SINGLE_STAR="$TMP_DIR/single-star.yml"
sed -E 's|^([[:space:]]*)- Develop$|\1- Develop\n\1- "milestone/*"|' "$NO_MILESTONE" >"$SINGLE_STAR"
assert_exit "block sequence 'milestone/*' → pass" 0 "$CHECK" "$SINGLE_STAR"

# Inline flow sequence form is accepted too.
INLINE="$TMP_DIR/inline.yml"
sed -E -e 's|^([[:space:]]*)branches:$|\1branches: [Develop, "milestone/**"]|' \
  -e '/^[[:space:]]*- Develop$/d' "$NO_MILESTONE" >"$INLINE"
assert_exit "inline flow sequence 'milestone/**' → pass" 0 "$CHECK" "$INLINE"

# Existing rules still bite — the validator is not milestone-only.
NO_FMT="$TMP_DIR/no-fmt.yml"
grep -v 'cargo fmt --all' "$WORKFLOW" >"$NO_FMT"
assert_exit "missing 'cargo fmt --all' → fail" 1 "$CHECK" "$NO_FMT"

# Moving the neat-core pin here would race family-sync.yml, which moves it and
# commits the matching Cargo.lock in one go (Issue #235).
# Every spelling of the move must fail, not just the one the workflow used to
# carry — the long `--package` form is what family-pins.sh itself runs.
insert_after_fmt() {
  awk -v line="          $1" '
    /^[[:space:]]*cargo fmt --all$/ { print; print line; next }
    { print }
  ' "$WORKFLOW"
}

MOVES_PIN="$TMP_DIR/moves-pin.yml"
insert_after_fmt "cargo update -p neat-core" >"$MOVES_PIN"
assert_exit "auto-format moves the neat-core pin → fail" 1 "$CHECK" "$MOVES_PIN"

MOVES_PIN_LONG="$TMP_DIR/moves-pin-long.yml"
insert_after_fmt "cargo update --package neat-core" >"$MOVES_PIN_LONG"
assert_exit "auto-format moves the pin with --package → fail" 1 "$CHECK" "$MOVES_PIN_LONG"

RUNS_FAMILY_PINS="$TMP_DIR/runs-family-pins.yml"
insert_after_fmt "./scripts/family-pins.sh" >"$RUNS_FAMILY_PINS"
assert_exit "auto-format runs family-pins.sh itself → fail" 1 "$CHECK" "$RUNS_FAMILY_PINS"

# The push goes through the shared bot-push action (core#1105); a workflow
# that swaps it for a hand-rolled push must fail.
HAND_ROLLED="$TMP_DIR/hand-rolled-push.yml"
sed -E 's|uses: stSoftwareAU/NEAT-AI-core/.github/actions/bot-push@.*|uses: ./.github/actions/my-own-push|' "$WORKFLOW" >"$HAND_ROLLED"
assert_exit "push not through the bot-push action → fail" 1 "$CHECK" "$HAND_ROLLED"

# A blanket write grant must fail.
WRITE_ALL="$TMP_DIR/write-all.yml"
sed -E 's|^permissions:$|permissions: write-all|; /^  contents: read$/d' "$WORKFLOW" >"$WRITE_ALL"
assert_exit "permissions: write-all → fail" 1 "$CHECK" "$WRITE_ALL"

# Unreadable path is an error, not a pass.
assert_exit "missing workflow file → error" 2 "$CHECK" "$TMP_DIR/absent.yml"

if [[ "$FAILS" -ne 0 ]]; then
  echo "FAIL: $FAILS assertion(s) failed" >&2
  exit 1
fi

echo "OK   all check-auto-format-workflow WHAT assertions passed"
exit 0
