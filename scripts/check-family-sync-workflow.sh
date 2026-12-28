#!/usr/bin/env bash
# Validate the family-sync PR workflow (Issues #234 and #235).
#
# `scripts/runlib.sh` and `scripts/family-pins.sh` are byte-identical copies of
# NEAT-AI-core's canonical scripts, and the `neat-core` dependency is a git-tag
# pin on core's latest release. The family-sync job is what keeps all three
# current, so a misdeclared job means silent drift: the copies rot and the pin
# sticks while CI stays green. This gate fails the build instead.
#
# The workflow must:
#    1. Run on `pull_request` events, and not on `push`.
#    2. Run on *every* PR — no `paths:` filter. Drift arrives when core
#       changes, not when this PR touches scripts/.
#    3. Include a `milestone/<slug>` glob in the branch filter, so milestone
#       sub-issue PRs are synced too.
#    4. Declare `contents: write` and not `permissions: write-all`.
#    5. Refuse to push onto a fork's PR branch.
#    6. Disable checkout credential persistence.
#    7. Pin every `uses:` to a 40-character commit SHA.
#    8. Fetch both canonical copies from NEAT-AI-core's `Develop`.
#    9. Fail non-zero on a fetch error — never leave a stale copy reported as
#       in sync.
#   10. Compare byte-for-byte (`cmp`) rather than by mtime or by grep.
#   11. Gate commit/push behind a change-detection output (idempotent).
#   12. Push through NEAT-AI-core's `bot-push` action (NEAT-AI-core#1105),
#       which rebases before pushing and owns the App token -> ACTIONS_PUSH ->
#       GITHUB_TOKEN chain. `check-bot-push-callers.sh` validates that this
#       caller passes it the secrets.
#   13. Use strict bash (`set -euo pipefail`).
#   14. Run `scripts/family-pins.sh`, so the neat-core pin moves to core's
#       latest release before the push.
#   15. Stage `lamarck/Cargo.toml` and `Cargo.lock`, so a moved pin actually
#       reaches the PR branch — and, through the paths `version-increment.yml`
#       gates on, carries a crate version bump with it.
#   16. Compile and test a moved pin in this job: a push made with the default
#       GITHUB_TOKEN starts no new workflow run, so a breaking core release
#       would otherwise land on the branch with nothing having built it.
#   17. Give the refreshed-script gate step a CANONICAL_PATHS fallback equal to
#       the job's own list, so the step still checks both scripts when it is
#       replayed outside the job's `env:` (as a local pre-push check does).
#
# Exit codes: 0 the workflow satisfies every rule, 1 at least one rule is
# broken, 2 invalid invocation.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKFLOW="${1:-$REPO_ROOT/.github/workflows/family-sync.yml}"
EXIT_CODE=0

usage() {
  cat <<'EOF'
Usage: check-family-sync-workflow.sh [WORKFLOW_PATH]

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

ok() { echo "OK   $(basename "$WORKFLOW"): $*"; }
fail() {
  echo "FAIL $(basename "$WORKFLOW"): $*" >&2
  EXIT_CODE=1
}

# The workflow with comment lines removed. Every rule below is about what the
# workflow *does*, and a comment mentioning `paths:` or `push:` does not gate
# anything — matching prose would make the gate trivially satisfiable.
BODY="$(mktemp)"
trap 'rm -f "$BODY"' EXIT
sed 's/[[:space:]]*#.*$//' "$WORKFLOW" >"$BODY"

has() { grep -qE "$1" "$BODY"; }

# 1. pull_request only.
if has '^[[:space:]]*pull_request:'; then
  ok "pull_request trigger present"
else
  fail "no pull_request trigger — family-sync must run on PRs"
fi

if has '^[[:space:]]*push:'; then
  fail "a push trigger would re-sync after merge instead of before review — keep this on pull_request"
else
  ok "no push trigger"
fi

# 2. No paths filter: drift comes from core, not from this PR's own diff.
if has '^[[:space:]]*paths(-ignore)?:'; then
  fail "a 'paths:' filter would skip every PR that does not touch those paths, but runlib.sh drifts when NEAT-AI-core changes — remove the filter"
else
  ok "no paths filter — no PR is skipped for touching the wrong files"
fi

# 3. Milestone branch filter, as a real branch entry rather than prose.
milestone_branch_filter_present() {
  grep -qE '^[[:space:]]*-[[:space:]]*"?'"'"'?milestone/\*\*?"?'"'"'?[[:space:]]*$' "$BODY" && return 0
  grep -qE '^[[:space:]]*branches:[[:space:]]*\[[^]]*milestone/\*' "$BODY" && return 0
  return 1
}

if milestone_branch_filter_present; then
  ok "milestone branch filter present — milestone/<slug> PRs are synced"
else
  fail "no 'milestone/*' branch filter — milestone sub-issue PRs would merge a stale runlib.sh into the milestone branch"
fi

# 4. Least privilege.
if has '^[[:space:]]*permissions:[[:space:]]*write-all'; then
  fail "'permissions: write-all' grants more than this job needs (use contents: write)"
elif has '^[[:space:]]*contents:[[:space:]]*write'; then
  ok "minimal write permission (contents: write) present"
else
  fail "no 'contents: write' permission — the job cannot push the refreshed copy"
fi

# 5. Fork guard.
if has 'github\.event\.pull_request\.head\.repo\.full_name[[:space:]]*==' \
  || has 'github\.event\.pull_request\.head\.repo\.fork'; then
  ok "fork PRs are excluded from the push step"
else
  fail "no head.repo check — pushes onto forks will fail"
fi

# 6. Checkout credentials are not persisted.
if has '^[[:space:]]*persist-credentials:[[:space:]]*false'; then
  ok "checkout credential persistence disabled"
else
  fail "no 'persist-credentials: false' on checkout — the job must push with an explicitly minted token, not a persisted one"
fi

# 7. Every action pinned to a commit SHA.
unpinned=0
while IFS= read -r reference; do
  [[ -n "$reference" ]] || continue
  case "$reference" in
    ./*) continue ;; # a local composite action has no SHA to pin
  esac
  if [[ ! "$reference" =~ @[0-9a-f]{40}$ ]]; then
    fail "action '$reference' is not pinned to a 40-character commit SHA"
    unpinned=1
  fi
done < <(sed -n 's/^[[:space:]]*uses:[[:space:]]*//p' "$BODY" | tr -d '"'"'"'' | sed 's/[[:space:]]*$//')
if [[ "$unpinned" -eq 0 ]]; then
  ok "every action is pinned to a commit SHA"
fi

# 8. The canonical source is named, and both copied scripts with it as *fetch
# targets*. A job that names only one of them leaves the other free to drift —
# and merely running `./scripts/family-pins.sh` is not fetching it, so the
# search is narrowed to the lines that can declare a fetch target: a
# `contents/<path>` API reference, or a `KEY: …` declaration (the `env:` list
# the fetch loop walks).
fetch_target_declared() {
  grep -q "$1" < <(grep -E 'contents/|^[[:space:]]*[A-Za-z_][A-Za-z0-9_]*:' "$BODY")
}

if has 'stSoftwareAU/NEAT-AI-core' && has '(^|[^A-Za-z])Develop' \
  && fetch_target_declared 'scripts/runlib\.sh' \
  && fetch_target_declared 'scripts/family-pins\.sh' \
  && fetch_target_declared 'scripts/cargo-build-cleanup\.sh'; then
  ok "fetches all canonical scripts including cargo-build-cleanup.sh from stSoftwareAU/NEAT-AI-core Develop"
else
  fail "the canonical source is not fully named — the job must fetch scripts/runlib.sh, scripts/family-pins.sh and scripts/cargo-build-cleanup.sh from stSoftwareAU/NEAT-AI-core Develop"
fi

# 9. A *fetch* error specifically must fail the job. Asking only for some
# `exit 1` somewhere is too weak now that several failure paths carry one: the
# fetch is the path whose silent success would publish a stale copy.
if has '::error::could not fetch' && has '^[[:space:]]*exit 1[[:space:]]*$'; then
  ok "a fetch error exits non-zero"
else
  fail "no explicit non-zero exit on a fetch error — a swallowed fetch would report a stale copy as in sync"
fi

# 9b. An empty fetch is a failed fetch wearing a success exit code.
if has '::error::.*empty'; then
  ok "an empty fetch is rejected"
else
  fail "an empty fetched file is not rejected — a truncated fetch would overwrite runlib.sh with nothing"
fi

# 10. Byte comparison.
if has '(^|[^[:alnum:]_-])cmp([[:space:]]|$)'; then
  ok "the committed copy is compared byte-for-byte (cmp)"
else
  fail "no 'cmp' byte comparison — 'byte-identical' cannot be asserted by grep or by timestamp"
fi

# 11. The step that actually pushes must carry the change-detection guard.
# Checking only that *some* step has one is not enough: the token-minting step
# is guarded too, so a guard lost from the push step alone would slip through
# and commit an empty change on every PR. The guard may sit on the step or on
# its whole job (`needs.*.outputs.*`).
pushing_step_is_guarded() {
  awk '
    /^  [A-Za-z0-9_-]+:[[:space:]]*$/ {
      if (in_step && has_push) { print (has_guard ? "guarded" : "unguarded") }
      in_step = 0; job_guard = 0
      next
    }
    /^    if:[[:space:]]*.*needs\.[A-Za-z0-9_-]+\.outputs\./ { job_guard = 1 }
    # A step begins at a `- name:` entry; everything until the next one belongs
    # to it.
    /^[[:space:]]*-[[:space:]]*name:/ {
      if (in_step && has_push) { print (has_guard ? "guarded" : "unguarded") }
      in_step = 1; has_push = 0; has_guard = job_guard
      next
    }
    !in_step { next }
    /^[[:space:]]*if:[[:space:]]*.*steps\.[A-Za-z0-9_-]+\.outputs\./ { has_guard = 1 }
    /git[^|]*push[[:space:]]+origin|[[:space:]]push[[:space:]]+origin/ { has_push = 1 }
    /uses:[[:space:]]*"?stSoftwareAU\/NEAT-AI-core\/\.github\/actions\/bot-push@/ { has_push = 1 }
    END {
      if (in_step && has_push) { print (has_guard ? "guarded" : "unguarded") }
    }
  ' "$BODY"
}

verdicts="$(pushing_step_is_guarded)"
if [[ -z "$verdicts" ]]; then
  fail "no step pushes to origin — the refreshed copy would never reach the PR branch"
elif grep -q 'unguarded' <<<"$verdicts"; then
  fail "the step that pushes has no 'if: steps.*.outputs.*' or 'if: needs.*.outputs.*' change-detection guard — every PR would get an empty commit"
else
  ok "the pushing step is conditional on change-detection output (idempotent guard)"
fi

# 12. The push goes through the shared action, which rebases first and owns
# the auth chain — a hand-rolled push here would be a second copy.
if has '^[[:space:]]*(-[[:space:]]+)?uses:[[:space:]]*"?stSoftwareAU/NEAT-AI-core/\.github/actions/bot-push@[0-9a-f]{40}([[:space:]"]|$)'; then
  ok "pushes through NEAT-AI-core's bot-push (rebase + App -> ACTIONS_PUSH -> GITHUB_TOKEN)"
else
  fail "the push does not go through NEAT-AI-core's bot-push at a pinned commit — a hand-rolled push drifts from the shared rebase and auth chain"
fi

# 13. Strict bash.
if has 'set -euo pipefail'; then
  ok "strict bash (set -euo pipefail) present"
else
  fail "no 'set -euo pipefail' in workflow run steps"
fi

# The commit subject doubles as the idempotency grep target.
if has 'chore: sync from NEAT-AI-core Develop'; then
  ok "sync commit subject present"
else
  fail "missing the 'chore: sync from NEAT-AI-core Develop' commit subject"
fi

# 14. The pin move itself. Without this the job syncs the scripts and leaves
# `neat-core` pinned to whatever release it was pinned to when the branch was
# cut — the unmoved pin this repository stopped tolerating in Issue #235.
if has '\./scripts/family-pins\.sh'; then
  ok "runs scripts/family-pins.sh — the neat-core pin moves to core's latest release"
else
  fail "the job never runs ./scripts/family-pins.sh — the neat-core pin would never move off the release the branch was cut at"
fi

# 15. A moved pin has to be staged to reach the branch. It may be named
# literally on the `git add` / `add-paths:` line or through a variable
# (`$VAR` or `${{ env.VAR }}`), but that variable must itself name both the
# manifest carrying the pin and the lockfile that follows it.
pin_paths_staged() {
  local add_line var definition
  # Every staging line is considered, not just the first: a step whose body
  # merely contains the word "add" must not shadow the one that stages.
  while IFS= read -r add_line; do
    [[ -n "$add_line" ]] || continue
    if [[ "$add_line" == *"lamarck/Cargo.toml"* && "$add_line" == *"Cargo.lock"* ]]; then
      return 0
    fi
    # shellcheck disable=SC2016  # the `$`, `{` and `}` are literals to match/strip
    for var in $(printf '%s\n' "$add_line" \
      | grep -oE '\$\{?[A-Za-z_][A-Za-z0-9_]*\}?|env\.[A-Za-z_][A-Za-z0-9_]*' \
      | sed 's/^env\.//' | tr -d '${}'); do
      definition="$(grep -E "^[[:space:]]*${var}:" "$BODY" || true)"
      if [[ "$definition" == *"lamarck/Cargo.toml"* && "$definition" == *"Cargo.lock"* ]]; then
        return 0
      fi
    done
  done < <(grep -E '(^|[^[:alnum:]_-])add[[:space:]]|^[[:space:]]*add-paths:' "$BODY")
  return 1
}

if pin_paths_staged; then
  ok "lamarck/Cargo.toml and Cargo.lock are staged — a moved pin reaches the PR branch"
else
  fail "the commit does not stage lamarck/Cargo.toml and Cargo.lock — a moved pin would be discarded with the runner, and version-increment.yml would never see the bump"
fi

# 16. A moved pin must be compiled and tested *in the step that moves it*: a
# push made with the default GITHUB_TOKEN starts no new workflow run, so
# nothing else in this run would ever build it. A `cargo build` parked in some
# unrelated always-run step would not: it would run before the move.
pin_step_builds() {
  awk '
    /^[[:space:]]*-[[:space:]]*name:/ {
      if (in_step && moves) { print (builds ? "builds" : "unbuilt") }
      in_step = 1; moves = 0; builds = 0
      next
    }
    !in_step { next }
    /\.\/scripts\/family-pins\.sh/ { moves = 1 }
    /(^|[^[:alnum:]_-])cargo[[:space:]]+(test|build)([[:space:]]|$)/ { builds = 1 }
    END {
      if (in_step && moves) { print (builds ? "builds" : "unbuilt") }
    }
  ' "$BODY"
}

build_verdicts="$(pin_step_builds)"
if [[ -z "$build_verdicts" ]]; then
  fail "no step moves the pin — nothing to build (see the family-pins.sh rule above)"
elif grep -q 'unbuilt' <<<"$build_verdicts"; then
  fail "the step that moves the pin does not build it — a breaking neat-core release would land on the branch with CI already green"
else
  ok "the step that moves the pin compiles and tests it"
fi

# 17. The gate step's fallback is a second copy of CANONICAL_PATHS, so the two
# must agree: a stale fallback would check a different script set off-CI.
job_paths="$(sed -nE 's/^[[:space:]]*CANONICAL_PATHS:[[:space:]]*"([^"]*)"[[:space:]]*$/\1/p' "$BODY")"
fallback_paths="$(sed -nE 's/^[[:space:]]*gate_paths="\$\{CANONICAL_PATHS:-([^}]*)\}"[[:space:]]*$/\1/p' "$BODY")"
if [[ -z "$fallback_paths" ]]; then
  fail "the refreshed-script gate has no CANONICAL_PATHS fallback — replayed without the job's env:, it stops on an unbound variable"
elif [[ "$fallback_paths" != "$job_paths" ]]; then
  fail "the refreshed-script gate's fallback ($fallback_paths) differs from CANONICAL_PATHS ($job_paths)"
else
  ok "the refreshed-script gate falls back to the job's CANONICAL_PATHS"
fi

exit "$EXIT_CODE"
