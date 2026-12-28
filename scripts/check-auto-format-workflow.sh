#!/usr/bin/env bash
# Validate the auto-format PR workflow (Issue #33).
#
# The auto-format workflow must:
#   1. Run on `pull_request` events only.
#   2. Declare minimal permissions (`contents: write`).
#   3. Invoke `cargo fmt --all`.
#   4. NOT move the `neat-core` pin — in any spelling: `cargo update -p` /
#      `--package neat-core`, or `family-pins.sh` itself. Since Issue #235 the
#      dependency is a git-tag pin on a core release and `family-sync.yml` is
#      the one job that moves it, so a second mover here would race the commit
#      that carries the matching `Cargo.lock` bump.
#   5. Gate commit/push behind a change-detection output (idempotent).
#   6. Refuse to push onto a fork's PR branch.
#   7. Use strict bash (`set -euo pipefail`).
#   8. Push through NEAT-AI-core's `bot-push` action, which owns the App token
#      -> ACTIONS_PUSH -> GITHUB_TOKEN chain (NEAT-AI-core#1105;
#      `check-bot-push-callers.sh` validates its callers).
#   9. Include a `milestone/<slug>` glob in the branch filter so milestone
#      sub-issue PRs are gated too (Issue #168).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKFLOW="${1:-$REPO_ROOT/.github/workflows/auto-format.yml}"
EXIT_CODE=0

usage() {
  cat <<'EOF'
Usage: check-auto-format-workflow.sh [WORKFLOW_PATH]

Exits 0 when the workflow satisfies every rule listed in the script header.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ ! -f "$WORKFLOW" ]]; then
  echo "FAIL: workflow file not found: $WORKFLOW" >&2
  exit 2
fi

ok() { echo "OK   $WORKFLOW: $*"; }
fail() {
  echo "FAIL $WORKFLOW: $*" >&2
  EXIT_CODE=1
}

if grep -qE '^[[:space:]]*pull_request:' "$WORKFLOW"; then
  ok "pull_request trigger present"
else
  fail "no pull_request trigger — auto-format must only run on PRs"
fi

# A milestone glob must appear as a real branch entry — either a block
# sequence item (`- "milestone/**"`) or inside an inline flow sequence
# (`branches: [Develop, "milestone/**"]`). A prose mention in a comment does
# not gate anything, so comments deliberately do not satisfy this rule.
milestone_branch_filter_present() {
  grep -qE '^[[:space:]]*-[[:space:]]*"?'"'"'?milestone/\*\*?"?'"'"'?[[:space:]]*$' "$WORKFLOW" && return 0
  grep -qE '^[[:space:]]*branches:[[:space:]]*\[[^]]*milestone/\*' "$WORKFLOW" && return 0
  return 1
}

if milestone_branch_filter_present; then
  ok "milestone branch filter present — milestone/<slug> PRs are gated"
else
  fail "no 'milestone/*' branch filter — milestone sub-issue PRs skip this gate (Issue #168)"
fi

if grep -qE '^[[:space:]]*permissions:[[:space:]]*write-all' "$WORKFLOW"; then
  fail "'permissions: write-all' grants more than this job needs (use contents: write)"
elif grep -qE '^[[:space:]]*contents:[[:space:]]*write' "$WORKFLOW"; then
  ok "minimal write permission (contents: write) present"
else
  fail "no 'contents: write' permission — the job cannot push fixes"
fi

if grep -qE 'cargo[[:space:]]+fmt[[:space:]]+--all' "$WORKFLOW"; then
  ok "cargo fmt --all invocation present"
else
  fail "no 'cargo fmt --all' invocation"
fi

# Every spelling of "move the pin", not just the one this workflow used to
# carry: `-p` and `--package` are the same command, and `family-pins.sh` is the
# mover itself. Matching only the old spelling would wave the equivalents
# through.
if grep -qE '^[^#]*cargo[[:space:]]+update([[:space:]]+[^#]*)?[[:space:]](-p|--package)[[:space:]]+neat-core' "$WORKFLOW" \
  || grep -qE '^[^#]*family-pins\.sh' "$WORKFLOW"; then
  fail "moving the neat-core pin here would race family-sync.yml, the one job that moves it (Issue #235)"
else
  ok "the neat-core pin is left to family-sync.yml"
fi

if grep -qE '^[[:space:]]*if:[[:space:]]*steps\.[A-Za-z0-9_-]+\.outputs\.' "$WORKFLOW"; then
  ok "commit/push is conditional on change-detection output (idempotent guard)"
else
  fail "no conditional 'if: steps.*.outputs.*' guard — commit/push must be conditional"
fi

if grep -qE 'github\.event\.pull_request\.head\.repo\.full_name[[:space:]]*==' "$WORKFLOW" \
  || grep -qE 'github\.event\.pull_request\.head\.repo\.fork' "$WORKFLOW"; then
  ok "fork PRs are excluded from the push step"
else
  fail "no head.repo check — pushes onto forks will fail silently"
fi

if grep -qE 'set[[:space:]]+-euo[[:space:]]+pipefail' "$WORKFLOW"; then
  ok "strict bash (set -euo pipefail) present"
else
  fail "no 'set -euo pipefail' in run: blocks — failures may be swallowed"
fi

if grep -qE '^[[:space:]]*(-[[:space:]]+)?uses:[[:space:]]*"?stSoftwareAU/NEAT-AI-core/\.github/actions/bot-push@[0-9a-f]{40}([[:space:]"]|$)' "$WORKFLOW"; then
  ok "pushes through NEAT-AI-core's bot-push (App -> ACTIONS_PUSH -> GITHUB_TOKEN)"
else
  fail "the push does not go through NEAT-AI-core's bot-push at a pinned commit — a hand-rolled push drifts from the shared auth chain and rebase (NEAT-AI-core#1105)"
fi

exit "$EXIT_CODE"
