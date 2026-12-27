## Summary

Removed the placeholder TypeScript fixture generator, its validity gate and
obsolete Deno setup, pin checker and sync workflow. CI Required Checks now
aggregates the five remaining gates. The Rust fixture command remains documented.

Closes #362

## Spec

### Intent and Rationale

- The placeholder generated no fixtures; the Rust parity harness already owns
  regeneration and comparison. Removing the unused toolchain removes its CI cost.
- Added a YAML-based CI gating validator and real aggregator execution tests to
  protect the revised dependency and result wiring.

### Essential Design Decisions

- Preserve the existing aggregator contract: successful and skipped jobs pass;
  failed, cancelled and empty results block merging.
- Leave NEAT-AI-core unchanged. Remove the obsolete pin exception from this
  repository's ignore file along with the pin itself.
- The executor explicitly prohibited delegation. No independent reviewer agents
  ran; the criteria below report local evidence without review provenance markers.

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
- #362: Delete the unused TypeScript generator and Deno (read through `gh`).

## Acceptance Criteria

- **met** — `cargo test` still makes and checks the fixtures. — evidence:
  `lamarck/tests/backprop_parity.rs`, regeneration and normal runs both passed.
- **met** — `git grep -iw deno` finds only history. — evidence: remaining hits
  are in CHANGELOG.md and archived PR summaries; no active tooling references.

## Standards Review

Independent review was not run because this executor was instructed not to
delegate. Local checks confirmed scoped deletions, retained Rust coverage,
unchanged aggregator result semantics and no staged credentials. No independent
review verdict is claimed.

## Test Plan

- `LAMARCK_REGEN_BACKPROP_FIXTURES=1 cargo test -p neat_ai_lamarck --test backprop_parity`
  — passed, four tests; then the same command without the environment flag
  passed, four tests. Both ran through the existing Cargo cleanup wrapper.
- `python3 scripts/check-ci-gating.py` and `python3 scripts/test-ci-gating.py`
  — passed. The new remaining-jobs assertion was observed failing on the base
  workflow because it still required the removed job.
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
- `actionlint .github/workflows/ci.yml` and `git diff --check` — passed.
- `./quality.sh < /dev/null` — passed after the fixture repair, including audit,
  formatting, Clippy, workspace tests and rustdoc. The audit emitted a permitted
  duplicate-syn warning; repository-defined ignored tests were not enabled.
- Reference sweep: no active references to the removed generator, helper gates,
  pin or sync workflow. `git grep -iw deno` matches only historical records.

## Merge verification

Remote CI and independent code review remain pending. No push was assigned to
this executor. Skipped: independent reviewer agents and existing ignored tests;
remaining risk: remote CI has not run on this branch.
