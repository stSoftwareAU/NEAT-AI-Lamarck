#!/usr/bin/env bash
# Local gate — mirrors `.github/workflows/ci.yml` quality checks.
set -euo pipefail


if [ -f "$HOME/.cargo/env" ]; then
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi

# The canonical helper owns build output for this complete gate, including failures.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ "${NEAT_CARGO_CLEANUP_ROOT:-}" != "$REPO_ROOT" ]]; then
  exec bash "$REPO_ROOT/scripts/cargo-build-cleanup.sh" "$REPO_ROOT" -- bash "$REPO_ROOT/quality.sh" "$@"
fi

export RUSTFLAGS="-D warnings"
echo "Pre-deployment Quality Check (NEAT-AI-Lamarck)"
echo "=============================================="

echo "Checking bash script syntax..."
find . -name "*.sh" -type f -not -path "./target/*" -not -path "./.git/*" -exec bash -n {} \;

echo "Running shellcheck on bash scripts..."
if ! command -v shellcheck &>/dev/null; then
  echo "shellcheck is required — install: https://github.com/koalaman/shellcheck#installing"
  exit 1
fi
SHELLCHECK_FAILED=0
while IFS= read -r script; do
  echo "  shellcheck: $script"
  if ! shellcheck -x -s bash "$script"; then
    SHELLCHECK_FAILED=1
  fi
done < <(find . -name "*.sh" -type f -not -path "./target/*" -not -path "./.git/*")
if [[ "$SHELLCHECK_FAILED" -ne 0 ]]; then
  echo "shellcheck: FAILED"
  exit 1
fi
echo "shellcheck: all scripts passed"

echo "Checking the canonical scripts/runlib.sh contract (Issues #236, #234)..."
./scripts/test-runlib.sh

echo "Checking the canonical scripts/family-pins.sh contract (Issue #235)..."
./scripts/test-family-pins.sh

echo "WHAT: auto-format workflow validator behaviour (Issue #168)..."
./scripts/test-check-auto-format-workflow.sh

echo "Validating auto-format PR workflow (Issue #33)..."
./scripts/check-auto-format-workflow.sh

echo "WHAT: version-increment workflow validator behaviour (Issue #190)..."
./scripts/test-check-version-increment-workflow.sh

echo "Validating version-increment PR workflow (runlib / GRQ-taxation)..."
./scripts/check-version-increment-workflow.sh

echo "WHAT: bot-push caller validator behaviour (Issue #252)..."
./scripts/test-check-bot-push-callers.sh

echo "Validating that every workflow pushes through bot-push (Issue #252)..."
./scripts/check-bot-push-callers.sh

echo "WHAT: bot push credential validator behaviour (Issue #383)..."
python3 scripts/test-check-push-credentials.py

echo "Validating that bot pushes use only the push App's token (Issue #383)..."
python3 scripts/check-push-credentials.py

echo "WHAT: family-sync workflow validator behaviour (Issues #234, #235)..."
./scripts/test-check-family-sync-workflow.sh

echo "Validating the family-sync scripts/pin workflow (Issues #234, #235)..."
./scripts/check-family-sync-workflow.sh

echo "WHAT: workflow install pin gate behaviour (Issue #169)..."
./scripts/test-check-workflow-npm-pins.sh

echo "Refusing floating package installs in workflow run: blocks (Issue #169)..."
./scripts/check-workflow-npm-pins.sh

echo "WHAT: workflow container pin gate behaviour (Issue #212)..."
./scripts/test-check-workflow-container-pins.sh

echo "Requiring tag+digest pins on workflow container images (Issue #212)..."
./scripts/check-workflow-container-pins.sh

echo "Checking CI gating jobs and aggregator behaviour..."
python3 scripts/check-ci-gating.py
python3 scripts/test-ci-gating.py

echo "WHAT: cargo-quality trigger overlap gate behaviour (Issue #213)..."
./scripts/test-check-cargo-quality-overlap.sh

echo "Refusing a cargo-quality trigger that duplicates ci.yml (Issue #213)..."
./scripts/check-cargo-quality-overlap.sh

echo "WHAT: private repository reference gate behaviour (Issue #363)..."
python3 scripts/test-check-private-repo-refs.py

echo "Refusing a reference to a repository that is not public (Issue #363)..."
python3 scripts/check-private-repo-refs.py

echo "WHAT: benchmark scripts run on the made-up creature (Issue #363)..."
./scripts/test-public-fixture.sh

echo "WHAT: Dependabot advisory-channel gate behaviour (Issue #215)..."
./scripts/test-check-dependabot-config.sh

echo "Requiring a push-based Dependabot advisory channel for cargo (Issue #215)..."
./scripts/check-dependabot-config.sh

echo "WHAT: lamarck version order (no downgrade vs base)..."
./scripts/test-check-lamarck-version-order.sh

echo "Refuse neat_ai_lamarck version downgrade vs Develop (Issue #152)..."
./scripts/check-lamarck-version-no-downgrade.sh

echo "WHAT: failed-cache economics summariser (Issue #94)..."
./scripts/test-summarise-failed-cache-economics.sh

echo "Running codespell preflight..."
if ! ./scripts/spell-check.sh; then
  echo "spell-check: FAILED — fix the typos above or update .codespellrc"
  exit 1
fi

echo "Checking owned build cleanup..."
./scripts/test-build-cleanup.sh

echo "Running licence and dependency audit (cargo-deny)..."
if ! command -v cargo-deny &>/dev/null; then
  echo "cargo-deny is required — install: cargo install cargo-deny --locked"
  exit 1
fi
cargo deny check

echo "Checking formatting..."
cargo fmt --all -- --check

echo "Running linter..."
cargo clippy --workspace --all-targets --all-features -- \
  -D warnings \
  -D clippy::filter_next \
  -D clippy::collapsible_if

echo "Running tests..."
cargo test --workspace --all-features -- --test-threads=2

echo "Building documentation..."
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

echo "All quality checks passed!"
