#!/usr/bin/env bash
# WHAT: check-family-sync-workflow.sh refuses a misdeclared family-sync job
# (Issues #234 and #235).
#
# `scripts/runlib.sh` and `scripts/family-pins.sh` are byte-identical copies of
# NEAT-AI-core's canonical scripts, and the `neat-core` git-tag pin is moved to
# core's latest release by the second of them. The family-sync job is the only
# thing keeping all three current. Every rule below is a way that job can be
# broken while CI still looks green, so the validator must catch each one.
# These tests mutate the shipped workflow one rule at a time and assert the
# validator's exit code.
#
# Runs the real validator against generated fixtures; asserts exit codes only.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECK="$SCRIPT_DIR/check-family-sync-workflow.sh"
WORKFLOW="$SCRIPT_DIR/../.github/workflows/family-sync.yml"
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
assert_exit "shipped family-sync.yml passes" 0 "$CHECK" "$WORKFLOW"

# A missing file is an invocation error, not a rule failure.
assert_exit "missing workflow file → exit 2" 2 "$CHECK" "$TMP_DIR/absent.yml"

# Rule 1 — the trigger.
NO_PR="$TMP_DIR/no-pull-request.yml"
grep -v '^[[:space:]]*pull_request:' "$WORKFLOW" >"$NO_PR"
assert_exit "no pull_request trigger → fail" 1 "$CHECK" "$NO_PR"

PUSH_TRIGGER="$TMP_DIR/push-trigger.yml"
# awk, not `sed 's/…/\n/'`: a newline in a sed *replacement* is a GNU
# extension, and BSD/macOS sed emits a literal `n` — silently mangling the
# fixture so the assertion passes for the wrong reason.
awk '
  /^on:$/ { print; print "  push:"; print "    branches: [Develop]"; next }
  { print }
' "$WORKFLOW" >"$PUSH_TRIGGER"
assert_exit "push trigger → fail" 1 "$CHECK" "$PUSH_TRIGGER"

# Rule 2 — a paths filter would skip the PRs that do not touch scripts/, which
# is most of them; drift arrives from core regardless of this PR's diff.
PATHS_FILTER="$TMP_DIR/paths-filter.yml"
awk '
  /^      - "milestone\/\*\*"$/ {
    print
    print "    paths:"
    print "      - \"scripts/**\""
    next
  }
  { print }
' "$WORKFLOW" >"$PATHS_FILTER"
assert_exit "paths filter → fail" 1 "$CHECK" "$PATHS_FILTER"

# Rule 3 — the milestone glob, and prose about it is not a branch filter.
NO_MILESTONE="$TMP_DIR/no-milestone.yml"
grep -v 'milestone/' "$WORKFLOW" >"$NO_MILESTONE"
assert_exit "no milestone branch filter → fail" 1 "$CHECK" "$NO_MILESTONE"

COMMENT_ONLY="$TMP_DIR/comment-only.yml"
{
  echo "# milestone/** PRs are handled elsewhere"
  cat "$NO_MILESTONE"
} >"$COMMENT_ONLY"
assert_exit "milestone only in a comment → fail" 1 "$CHECK" "$COMMENT_ONLY"

INLINE_MILESTONE="$TMP_DIR/inline-milestone.yml"
sed -E 's|^([[:space:]]*)branches:$|\1branches: [Develop, "milestone/**"]|' "$NO_MILESTONE" >"$INLINE_MILESTONE"
assert_exit "inline flow sequence milestone glob → pass" 0 "$CHECK" "$INLINE_MILESTONE"

# Rule 4 — least privilege.
WRITE_ALL="$TMP_DIR/write-all.yml"
sed -E 's|^([[:space:]]*)contents: write$|\1permissions: write-all|' "$WORKFLOW" >"$WRITE_ALL"
assert_exit "permissions: write-all → fail" 1 "$CHECK" "$WRITE_ALL"

NO_WRITE="$TMP_DIR/no-write.yml"
sed -E 's|^([[:space:]]*)contents: write$|\1contents: read|' "$WORKFLOW" >"$NO_WRITE"
assert_exit "no contents: write → fail" 1 "$CHECK" "$NO_WRITE"

# Rule 5 — the fork guard.
NO_FORK_GUARD="$TMP_DIR/no-fork-guard.yml"
grep -v 'head\.repo\.full_name' "$WORKFLOW" >"$NO_FORK_GUARD"
assert_exit "no fork guard → fail" 1 "$CHECK" "$NO_FORK_GUARD"

# Rule 6 — checkout credential persistence.
PERSISTED="$TMP_DIR/persisted-credentials.yml"
sed -E 's|^([[:space:]]*)persist-credentials: false$|\1persist-credentials: true|' "$WORKFLOW" >"$PERSISTED"
assert_exit "persist-credentials: true → fail" 1 "$CHECK" "$PERSISTED"

# Rule 7 — SHA pins. A floating tag is the classic supply-chain hole.
FLOATING_TAG="$TMP_DIR/floating-tag.yml"
sed -E 's|uses: actions/checkout@[0-9a-f]{40}|uses: actions/checkout@v5|' "$WORKFLOW" >"$FLOATING_TAG"
assert_exit "floating action tag → fail" 1 "$CHECK" "$FLOATING_TAG"

# Rule 8 — the canonical source must be named in full.
WRONG_SOURCE="$TMP_DIR/wrong-source.yml"
sed -E 's|stSoftwareAU/NEAT-AI-core|stSoftwareAU/NEAT-AI-somewhere-else|g' "$WORKFLOW" >"$WRONG_SOURCE"
assert_exit "canonical repo not named → fail" 1 "$CHECK" "$WRONG_SOURCE"

# Rule 9 — a swallowed fetch error is the silent-failure shape this gate exists
# to refuse: a stale copy would be reported as in sync.
SWALLOWED="$TMP_DIR/swallowed-fetch.yml"
grep -v '^[[:space:]]*exit 1$' "$WORKFLOW" >"$SWALLOWED"
assert_exit "no non-zero exit on fetch error → fail" 1 "$CHECK" "$SWALLOWED"

# The rule must name the *fetch*: other failure paths also carry an `exit 1`,
# so a workflow that kept those but lost the fetch guard would otherwise pass.
NO_FETCH_ERROR="$TMP_DIR/no-fetch-error.yml"
grep -v '::error::could not fetch' "$WORKFLOW" >"$NO_FETCH_ERROR"
assert_exit "fetch error path removed but other exits kept → fail" 1 "$CHECK" "$NO_FETCH_ERROR"

# An empty fetch must not silently overwrite runlib.sh with nothing.
NO_EMPTY_CHECK="$TMP_DIR/no-empty-check.yml"
grep -v 'but it is empty' "$WORKFLOW" >"$NO_EMPTY_CHECK"
assert_exit "empty-fetch guard removed → fail" 1 "$CHECK" "$NO_EMPTY_CHECK"

# Rule 10 — byte comparison, not a grep or a timestamp.
NO_CMP="$TMP_DIR/no-cmp.yml"
sed -E 's|if cmp -s|if grep -q sentinel|' "$WORKFLOW" >"$NO_CMP"
assert_exit "no cmp byte comparison → fail" 1 "$CHECK" "$NO_CMP"

# Rule 11 — the idempotency guard; without it every PR gets an empty commit.
NO_GUARD="$TMP_DIR/no-guard.yml"
grep -vE "steps\.(compare|pins)\.outputs\.changed" "$WORKFLOW" >"$NO_GUARD"
assert_exit "no change-detection guard → fail" 1 "$CHECK" "$NO_GUARD"

# Losing the guard on the *pushing* step alone must still fail: the
# token-minting step keeps its own guard, so a rule that only asks whether any
# step is guarded would wave this through and commit an empty change per PR.
PUSH_UNGUARDED="$TMP_DIR/push-unguarded.yml"
awk '
  /^      - name: Commit and push the refreshed scripts and the moved pin$/ { in_push = 1; print; next }
  in_push && /^[[:space:]]*if: steps\.compare\.outputs\.changed/ { in_push = 0; next }
  { print }
' "$WORKFLOW" >"$PUSH_UNGUARDED"
assert_exit "push step loses its guard → fail" 1 "$CHECK" "$PUSH_UNGUARDED"

# A workflow that never pushes cannot sync anything.
NO_PUSH="$TMP_DIR/no-push.yml"
grep -v 'uses: ./.github/actions/bot-push' "$WORKFLOW" >"$NO_PUSH"
assert_exit "nothing pushes to origin → fail" 1 "$CHECK" "$NO_PUSH"

# Rule 12 — the push goes through the shared bot-push action (Issue #252),
# which rebases and owns the auth chain. A hand-rolled push that skips it —
# guarded, so rule 11 alone would pass — must still fail.
HAND_ROLLED="$TMP_DIR/hand-rolled-push.yml"
awk '
  /^        uses: \.\/\.github\/actions\/bot-push$/ {
    print "        run: |"
    print "          set -euo pipefail"
    print "          /usr/bin/git push origin \"HEAD:$PR_HEAD_REF\""
    skip = 1
    next
  }
  skip && /^        with:$/ { next }
  skip && /^          / { next }
  { skip = 0; print }
' "$WORKFLOW" >"$HAND_ROLLED"
assert_exit "hand-rolled push instead of the bot-push action → fail" 1 "$CHECK" "$HAND_ROLLED"

# Rule 13 — strict bash.
NO_STRICT="$TMP_DIR/no-strict.yml"
grep -v 'set -euo pipefail' "$WORKFLOW" >"$NO_STRICT"
assert_exit "no set -euo pipefail → fail" 1 "$CHECK" "$NO_STRICT"

# The commit subject is the idempotency grep target.
NO_SUBJECT="$TMP_DIR/no-subject.yml"
sed -E 's|chore: sync from NEAT-AI-core Develop|chore: update things|' "$WORKFLOW" >"$NO_SUBJECT"
assert_exit "missing sync commit subject → fail" 1 "$CHECK" "$NO_SUBJECT"

# Rule 8, second half — a job that fetches only runlib.sh leaves
# family-pins.sh free to drift, and with it the pin it is supposed to move.
# Dropping it from the fetch-target list alone must fail: the job still *runs*
# `./scripts/family-pins.sh`, so a rule that merely greps the whole file for
# the name would be satisfied by the copy it never refreshes.
NO_FAMILY_PINS="$TMP_DIR/no-family-pins.yml"
sed -E 's|CANONICAL_PATHS: "scripts/runlib.sh scripts/family-pins.sh scripts/cargo-build-cleanup.sh"|CANONICAL_PATHS: "scripts/runlib.sh"|' \
  "$WORKFLOW" >"$NO_FAMILY_PINS"
assert_exit "family-pins.sh never fetched → fail" 1 "$CHECK" "$NO_FAMILY_PINS"

# Rule 14 — the pin move itself. The script may still be fetched and kept in
# sync; if the job never runs it, the pin stays on whatever release the branch
# was cut at.
NO_PIN_MOVE="$TMP_DIR/no-pin-move.yml"
grep -v '^[[:space:]]*\./scripts/family-pins\.sh$' "$WORKFLOW" >"$NO_PIN_MOVE"
assert_exit "family-pins.sh fetched but never run → fail" 1 "$CHECK" "$NO_PIN_MOVE"

# Rule 15 — a moved pin that is not staged dies with the runner, and
# version-increment.yml never sees the Cargo.lock change that bumps the crate.
NO_PIN_STAGED="$TMP_DIR/no-pin-staged.yml"
# shellcheck disable=SC2016  # the workflow's own `$VAR` text, not an expansion
sed -E 's|add-paths: \$\{\{ env\.CANONICAL_PATHS \}\} \$\{\{ env\.PINNED_PATHS \}\}|add-paths: ${{ env.CANONICAL_PATHS }}|' \
  "$WORKFLOW" >"$NO_PIN_STAGED"
assert_exit "moved pin not staged → fail" 1 "$CHECK" "$NO_PIN_STAGED"

# Rule 16 — a push made with the default GITHUB_TOKEN starts no new workflow
# run, so a moved pin nothing compiles would merge with CI green.
NO_BUILD="$TMP_DIR/no-build.yml"
grep -v '^[[:space:]]*cargo test' "$WORKFLOW" >"$NO_BUILD"
assert_exit "moved pin never compiled → fail" 1 "$CHECK" "$NO_BUILD"

# A build parked in an unrelated always-run step runs *before* the move, so it
# must not satisfy the rule either.
BUILD_ELSEWHERE="$TMP_DIR/build-elsewhere.yml"
awk '
  /^[[:space:]]*cargo test --workspace/ { next }
  /^      - name: Move the neat-core pin to core.s latest release$/ {
    print "      - name: Build before anything moves"
    print "        run: |"
    print "          set -euo pipefail"
    print "          cargo build --workspace"
    print
    next
  }
  { print }
' "$WORKFLOW" >"$BUILD_ELSEWHERE"
assert_exit "build in an unrelated step → fail" 1 "$CHECK" "$BUILD_ELSEWHERE"

# Rule 15, robustness — an earlier step whose body merely contains the word
# "add" must not shadow the step that stages the moved pin.
DECOY_ADD="$TMP_DIR/decoy-add.yml"
awk '
  /^      - name: Move the neat-core pin to core.s latest release$/ {
    print "      - name: Decoy"
    print "        run: |"
    print "          set -euo pipefail"
    print "          echo add nothing"
    print
    next
  }
  { print }
' "$WORKFLOW" >"$DECOY_ADD"
assert_exit "a decoy 'add' line does not shadow the staging rule → pass" 0 "$CHECK" "$DECOY_ADD"

# Rule 17 — the gate step's CANONICAL_PATHS fallback. Missing, it stops on an
# unbound variable when replayed without the job's env:; stale, it checks a
# different script set from the one CI checks.
NO_FALLBACK="$TMP_DIR/no-fallback.yml"
# shellcheck disable=SC2016  # the workflow's own `$VAR` text, not an expansion
sed -E 's|gate_paths="\$\{CANONICAL_PATHS:-[^}]*\}"|gate_paths="$CANONICAL_PATHS"|' \
  "$WORKFLOW" >"$NO_FALLBACK"
assert_exit "gate step without a CANONICAL_PATHS fallback → fail" 1 "$CHECK" "$NO_FALLBACK"

STALE_FALLBACK="$TMP_DIR/stale-fallback.yml"
# shellcheck disable=SC2016  # the workflow's own `$VAR` text, not an expansion
sed -E 's|gate_paths="\$\{CANONICAL_PATHS:-[^}]*\}"|gate_paths="${CANONICAL_PATHS:-scripts/runlib.sh}"|' \
  "$WORKFLOW" >"$STALE_FALLBACK"
assert_exit "gate step fallback differs from CANONICAL_PATHS → fail" 1 "$CHECK" "$STALE_FALLBACK"

if [[ "$FAILS" -ne 0 ]]; then
  echo "test-check-family-sync-workflow: $FAILS failure(s)" >&2
  exit 1
fi
echo "test-check-family-sync-workflow: all assertions passed"
