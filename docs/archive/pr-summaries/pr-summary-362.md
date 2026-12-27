## Summary

Removed the placeholder TypeScript fixture generator, its validity gate and
obsolete Deno setup, pin checker and sync workflow. CI Required Checks now
aggregates the five remaining gates. CodeQL no longer analyses
`javascript-typescript`, because no JavaScript or TypeScript remains. The Rust
fixture command remains documented.

Closes #362

## Spec

### Intent and Rationale

- The placeholder generated no fixtures; the Rust parity harness already owns
  regeneration and comparison. Removing the unused toolchain removes its CI cost.
- Added a YAML-based CI gating validator and real aggregator execution tests to
  protect the revised dependency and result wiring.
- The deleted generator was the only JavaScript or TypeScript file, so the
  CodeQL `javascript-typescript` job failed with no source to analyse. The
  language is removed from the matrix in `.github/workflows/codeql.yml`; the
  `actions` and `rust` analyses are unchanged.

### Essential Design Decisions

- Preserve the existing aggregator contract: successful and skipped jobs pass;
  failed, cancelled and empty results block merging.
- Leave NEAT-AI-core unchanged. Remove the obsolete pin exception from this
  repository's ignore file along with the pin itself.
- A future JavaScript or TypeScript file needs `javascript-typescript` added back
  to the CodeQL matrix; the workflow header says so. The existing
  `js/insecure-randomness` exclusion stays in the CodeQL config for that case.
- Separate independent Spec and Standards reviewers assessed the branch diff
  against Develop (`831efd3fcc7a7492f5b275f55bb74088807c2b4b`). The Spec
  reviewer received only the diff and issue body. The Standards reviewer received
  the diff; `CODING-STANDARDS.md` is absent from both this repository and its
  base tree, so repository-specific standards could not be assessed. Both reviews
  predate the CodeQL matrix change and the later family-sync and version-increment
  commits, so their verdicts do not cover those.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@831efd3fcc7a — since 2026-12-27T02:35:07Z (issue opened) — NOT verified: `check-deno-pin.sh` is named without a directory and is not a file at the root of Develop, so it was not checked; `check-family-script-copies.sh` is named without a directory and is not a file at the root of Develop, so it was not checked; `ci.yml` is named without a directory and is not a file at the root of Develop, so it was not checked; `deno-pin-sync.yml` is named without a directory and is not a file at the root of Develop, so it was not checked; `typescript-check.sh` is named without a directory and is not a file at the root of Develop, so it was not checked
- Classification: **actionable**. Manually completed the API checks for the
  resolved named paths, README, parity harness, quality gate and INTENT.md since
  issue creation: no recent commits. INTENT.md is absent (API 404). The branch
  started clean at Develop commit `831efd3fcc7a7492f5b275f55bb74088807c2b4b`.
- Graft tools were not exposed; direct repository reads supplied the evidence.

## Evidence

Backend tooling and CI only; no visual surface changed.

```mermaid
flowchart LR
    V[validation] --> Q[quality]
    V --> S[security]
    V --> R[ci-required]
    Q --> R
    S --> R
    H[shell-checks] --> R
    P[spell-check] --> R
```

- `lamarck/tests/backprop_parity.rs`: four tests passed with regeneration, then
  four passed without regeneration; the committed golden files did not change.
- `scripts/test-ci-gating.py::test_remaining_jobs_gate_merge`: executes the real
  workflow bash with five result states for each of five gates.
- `scripts/test-ci-gating.py::test_validator`: missing jobs, dependencies and
  mappings, stale dependencies, misrouted results and missing unconditional
  execution are rejected; YAML layout and comment variants are accepted.
- CodeQL failure on `517414f`, job `Analyze (javascript-typescript)`: "CodeQL
  could not process any code written in JavaScript/TypeScript". Develop tracks one
  such file, `scripts/generate_backprop_parity_fixtures.ts`; this branch tracks
  none.
- #362: Delete the unused TypeScript generator and Deno (read through `gh`).

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — `cargo test` still makes and checks the fixtures. — evidence:
  README retains `LAMARCK_REGEN_BACKPROP_FIXTURES=1 cargo test -p neat_ai_lamarck --test backprop_parity`;
  the only parity-harness change removes obsolete helper documentation. The
  archived PR summary reports four passing regeneration tests and four passing
  comparison tests with unchanged goldens. — reviewer: partial — reason: those
  execution results are reported evidence; this diff-only review cannot
  independently verify them.
- **partial** — `git grep -iw deno` finds only history. — evidence: the diff
  deletes all named tooling and removes active references from CI, `quality.sh`,
  README, `.gitignore` and parity-test documentation. Added mentions occur in
  CHANGELOG and the archived PR summary. — reviewer: partial — reason: the diff
  cannot establish whether unchanged files contain additional matches; the
  summary reports a successful repository sweep, which was not independently
  verified by the reviewer.
- **met** — Delete the specified script, validity gate and test, pin checker,
  version file, sync workflow and CI/local Deno steps. — evidence: all requested
  file deletions and caller removals appear in the diff, including removal from
  the CI aggregator's dependencies, environment mappings and result checks.
  — reviewer: met
- **met** — Keep the Rust fixture-generation command in README and leave
  NEAT-AI-core alone. — evidence: the regeneration command remains in README
  context; no NEAT-AI-core modifications appear in the supplied diff.
  — reviewer: met
- **unrequested** — Add `scripts/check-ci-gating.py`, `scripts/test-ci-gating.py`
  and their CI/local invocations, plus supporting fixture stubs and prerequisite
  documentation. — evidence: these new files and integrations validate five
  remaining jobs and exercise aggregator result handling. — reviewer: unrequested
  — reason: issue #362 requests removing obsolete tooling; a new persistent CI
  validator is additional scope, although it supports the aggregator adjustment.
  Its reported passing tests were not independently rerun.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — Reviewed added and changed lines in `git diff origin/Develop...HEAD`
  for identifiable standards breaches; none found.
- **clean** — New Python scripts use descriptive names and module/function
  docstrings; workflow and local quality-gate additions invoke the same validator
  and tests.
- **clean** — Documentation and comments remove references to the deleted
  TypeScript/Deno tooling and document the Python/PyYAML prerequisite.
- **Not assessable** — `CODING-STANDARDS.md` is unavailable in both the repository
  and base tree, so repository-specific standards compliance could not be
  assessed. No substitute standards were assumed.

## Test Plan

- `LAMARCK_REGEN_BACKPROP_FIXTURES=1 cargo test -p neat_ai_lamarck --test backprop_parity`
  — passed, four tests; then the same command without the environment flag
  passed, four tests. Both ran through the existing Cargo cleanup wrapper.
- `python3 scripts/check-ci-gating.py` and `python3 scripts/test-ci-gating.py`
  — passed, including both unit tests.
- CI validator corpus: base ci.yml rejected the obsolete dependency set; head
  ci.yml accepted. Zero false positives and zero false negatives for this
  single-file scope. Markdown archives are outside this YAML validator's scope.
- `scripts/test-build-cleanup.sh` — passed after adding stubs for the two new
  independent Python checks. Existing success, failure, shared-target and
  journal-preservation assertions remain. The first quality attempt exposed the
  missing fixture stubs; the repaired fixture and full rerun passed.
- `lamarck/tests/readme_contract.rs` — its obsolete helper comment changed;
  assertions remain unchanged and its 40 tests passed in the full gate.
- Removed the obsolete TypeScript validity suite: valid, syntax/type-error,
  empty/excluded-root, repository-source, missing-root/toolchain and usage
  assertions exclusively protected the deleted gate. Its sole production input
  and both gate callers were removed, so no replacement TypeScript test is
  required. Rust fixture coverage remains in the parity harness.
- Existing auto-format, version-increment, family-sync, bot-push, install-pin,
  container-pin and cargo-quality-overlap workflow suites — passed.
- Bash syntax and ShellCheck across 47 remaining tracked shell scripts — passed.
- `actionlint .github/workflows/ci.yml .github/workflows/codeql.yml` and
  `git diff --check` — passed.
- `./quality.sh < /dev/null` — passed, including `cargo deny check`, formatting,
  Clippy, workspace tests (1111 passed, 0 failed, 1 ignored) and rustdoc.
  `cargo deny` emitted a permitted duplicate-syn warning.
- CodeQL was not run locally: downloading the CodeQL 2.27.7 release bundle
  returned `Forbidden` in the repair container. The CI run on the pushed head is
  the first check of the matrix change.
- Reference sweep: no active references to the removed generator, helper gates,
  pin or sync workflow. `git grep -iw deno` matches only historical records.

## Merge verification

Remote CI ran on `517414f`. The only failing check was
`Analyze (javascript-typescript)`, which the matrix change removes; the other
checks passed, were skipped or, for the CodeQL results check, were neutral.
Neither that job nor any other CodeQL job is in Develop's required status checks.
Remote CI for the matrix change and independent code review remain pending. The
Spec verdicts retain their diff-only evidence limits and the Standards review
records the unavailable standards file. Open code-scanning alerts could not be
listed (HTTP 403).
