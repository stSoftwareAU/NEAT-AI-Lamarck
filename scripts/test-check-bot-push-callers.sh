#!/usr/bin/env bash
# WHAT: check-bot-push-callers.sh keeps every push in NEAT-AI-core's shared
# bot-push action (Issue #252).
#
# Each case mutates a copy of the shipped workflows to break one rule and
# asserts the validator's exit code. Runs the real validator against generated
# fixtures; asserts exit codes only.
# The awk programs match literal text, not shell expansions.
# shellcheck disable=SC2016
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECK="$SCRIPT_DIR/check-bot-push-callers.sh"
WORKFLOWS="$SCRIPT_DIR/../.github/workflows"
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

FIXTURE_ID=0

# A copy of the shipped workflows with one file rewritten by an awk program.
workflows_case() {
  local label="$1" expected="$2" file="$3" program="$4"
  local dir="$TMP_DIR/workflows-$FIXTURE_ID"
  FIXTURE_ID=$((FIXTURE_ID + 1))
  mkdir -p "$dir"
  cp "$WORKFLOWS"/*.yml "$dir"/
  awk "$program" "$WORKFLOWS/$file" >"$dir/$file"
  if cmp -s "$dir/$file" "$WORKFLOWS/$file"; then
    echo "FAIL $label (the mutation did not change $file — fixture is stale)" >&2
    FAILS=$((FAILS + 1))
    return
  fi
  assert_exit "$label" "$expected" "$CHECK" "$dir"
}

# Baseline and invocation errors.
assert_exit "shipped workflows pass" 0 "$CHECK" "$WORKFLOWS"
assert_exit "missing workflows dir → exit 2" 2 "$CHECK" "$TMP_DIR/absent"

# Rule 1: an inline copy of the push logic in a workflow is the drift this
# gate exists to stop.
workflows_case "workflow grows an inline push → fail" 1 version-increment.yml '
  { print }
  /^[[:space:]]*set -euo pipefail$/ && !done { match($0, /^[[:space:]]*/); printf "%s/usr/bin/git push origin HEAD\n", substr($0, 1, RLENGTH); done = 1 }
'
workflows_case "workflow mints its own push token → fail" 1 auto-format.yml '
  /^      - name: Commit and push/ {
    print "      - name: Mint"
    print "        uses: actions/create-github-app-token@bcd2ba49218906704ab6c1aa796996da409d3eb1"
  }
  { print }
'
# Prose about the old pattern does not count as a copy of it.
workflows_case "push logic only in a comment → pass" 0 auto-format.yml '
  NR == 1 { print "# formerly: git push origin with an extraheader" }
  { print }
'

# Rule 2: a tag can be moved to other code; a commit cannot.
workflows_case "action pinned to a tag → fail" 1 auto-format.yml '
  { sub(/bot-push@[0-9a-f]+/, "bot-push@v0.50.0"); print }
'
workflows_case "action pinned to a short SHA → fail" 1 auto-format.yml '
  { sub(/bot-push@[0-9a-f]+/, "bot-push@6cecdd3"); print }
'

# Rule 3: a caller that drops a secret silently degrades to GITHUB_TOKEN.
workflows_case "caller drops push-pat → fail" 1 family-sync.yml '!/^[[:space:]]*push-pat:/'
workflows_case "caller drops the App client id → fail" 1 auto-format.yml '!/^[[:space:]]*app-client-id:/'
workflows_case "caller drops the App private key → fail" 1 version-increment.yml '!/^[[:space:]]*app-private-key:/'

# Rule 4: a caller with no patch made its change in the job holding the token.
workflows_case "caller commits its own working tree → fail" 1 version-increment.yml '!/^[[:space:]]*patch-artifact:/'

if [[ "$FAILS" -ne 0 ]]; then
  echo "test-check-bot-push-callers: $FAILS failure(s)" >&2
  exit 1
fi
echo "test-check-bot-push-callers: all assertions passed"
