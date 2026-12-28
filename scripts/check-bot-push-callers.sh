#!/usr/bin/env bash
# Validate every workflow that pushes a commit (Issue #252).
#
# NEAT-AI-core's `bot-push` action is the one home of the mint-token + commit +
# push logic the family's bot workflows share (NEAT-AI-core#1105). Core tests
# the action itself; this gate keeps this repository's callers right.
#
# Every workflow must:
#   1. Carry no inline copy of the push logic (`create-github-app-token`,
#      `extraheader`, `push origin`) — it delegates to the action.
#   2. Pin the action to a 40-character commit SHA.
#   3. Pass the App secrets and ACTIONS_PUSH on every call to the action, so
#      no caller silently falls back to GITHUB_TOKEN (whose pushes start no
#      new workflow run).
#   4. Hand the action a patch on every call, so the scripts that made the
#      change run in another job, one without the push credentials.
#
# Exit codes: 0 every rule holds, 1 at least one rule is broken, 2 invalid
# invocation.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKFLOWS_DIR="${1:-$REPO_ROOT/.github/workflows}"
EXIT_CODE=0

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: check-bot-push-callers.sh [WORKFLOWS_DIR]"
  exit 0
fi

if [[ ! -d "$WORKFLOWS_DIR" ]]; then
  echo "FAIL: workflows directory not found: $WORKFLOWS_DIR" >&2
  exit 2
fi

ok() { echo "OK   bot-push: $*"; }
fail() {
  echo "FAIL bot-push: $*" >&2
  EXIT_CODE=1
}

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

# Comments removed: every rule is about what the file does, and prose that
# mentions a rule's pattern must not satisfy (or trip) it.
strip_comments() { sed 's/[[:space:]]*#.*$//' "$1"; }

shopt -s nullglob
workflows=("$WORKFLOWS_DIR"/*.yml "$WORKFLOWS_DIR"/*.yaml)
shopt -u nullglob
for workflow in ${workflows[@]+"${workflows[@]}"}; do
  name="$(basename "$workflow")"
  wf_body="$TMP_DIR/$name"
  strip_comments "$workflow" >"$wf_body"
  if grep -qE 'create-github-app-token|extraheader|(^|[^[:alnum:]_-])push[[:space:]]+origin' "$wf_body"; then
    fail "$name carries its own push logic — commit and push through stSoftwareAU/NEAT-AI-core/.github/actions/bot-push"
  fi
  # A step begins at `- name:` or `- uses:`; report each bot-push step that
  # is missing one of the secret inputs.
  while IFS= read -r missing; do
    [[ -n "$missing" ]] || continue
    fail "$name: $missing"
  done < <(awk '
    function pinned_ref(line) {
      sub(/^[^@]*@/, "", line)
      sub(/"?[[:space:]]*$/, "", line)
      return line
    }
    function report() {
      if (!bot) return
      if (!app_id) print "step \"" step "\" does not pass app-client-id: ${{ secrets.ACTIONS_PUSH_APP_CLIENT_ID }}"
      if (!app_key) print "step \"" step "\" does not pass app-private-key: ${{ secrets.ACTIONS_PUSH_APP_PRIVATE_KEY }}"
      if (!patch) print "step \"" step "\" passes no patch-artifact — run the scripts in a job without the push credentials"
      if (!pat) print "step \"" step "\" does not pass push-pat: ${{ secrets.ACTIONS_PUSH }}"
    }
    /^[[:space:]]*-[[:space:]]+(name|uses):/ {
      report()
      bot = 0; app_id = 0; app_key = 0; pat = 0; patch = 0; step = $0
      sub(/^[[:space:]]*-[[:space:]]+(name|uses):[[:space:]]*/, "", step)
    }
    /uses:[[:space:]]*"?stSoftwareAU\/NEAT-AI-core\/\.github\/actions\/bot-push/ {
      bot = 1
      if ($0 !~ /@[0-9a-f]+"?[[:space:]]*$/ || length(pinned_ref($0)) != 40) print "step \"" step "\" does not pin bot-push to a 40-character commit SHA"
    }
    /^[[:space:]]*app-client-id:[[:space:]]*\$\{\{[[:space:]]*secrets\.ACTIONS_PUSH_APP_CLIENT_ID[[:space:]]*\}\}/ { app_id = 1 }
    /^[[:space:]]*app-private-key:[[:space:]]*\$\{\{[[:space:]]*secrets\.ACTIONS_PUSH_APP_PRIVATE_KEY[[:space:]]*\}\}/ { app_key = 1 }
    /^[[:space:]]*push-pat:[[:space:]]*\$\{\{[[:space:]]*secrets\.ACTIONS_PUSH[[:space:]]*\}\}/ { pat = 1 }
    /^[[:space:]]*patch-artifact:[[:space:]]*[A-Za-z0-9_-]+[[:space:]]*$/ { patch = 1 }
    END { report() }
  ' "$wf_body")
done
if [[ "$EXIT_CODE" -eq 0 ]]; then
  ok "every workflow delegates its push to the action and passes the push secrets"
fi

exit "$EXIT_CODE"
