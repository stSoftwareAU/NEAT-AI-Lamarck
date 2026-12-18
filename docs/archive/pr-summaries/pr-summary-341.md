## Summary

PR #344 delivered the partial-selection quantiles, the differential tests for successful results and the release benchmarks. Its summary left one part of the first criterion open: no test compared error results with the pre-change behaviour. This PR adds that test, `error_results_match_the_pre_change_implementation`, to `lamarck/tests/observation_quantiles.rs` and records it in `docs/observation-quantiles.md` and the #341 CHANGELOG entry. No production code changes. Closes #341.

## Spec

### Intent and Rationale

- `sample_quantiles` and `OnlineMoment::finish` cannot fail, so the error results of statistics generation can only change if the change disturbs what is written or read around them. The test pins the three error paths a statistics run can reach after or around finalisation, so any such change goes red.
- The test is also run unchanged against the pre-change `observations.rs` (commit `8acebaa`), which is the before/after comparison the criterion asks for. The rest of the code on that path is unchanged, so no legacy copy of the whole generation path was added.

### Essential Design Decisions

- Each case compares against the closest real reference rather than an expectation typed from memory:
  - The JSON reload error is compared with the parse error of the document built from the legacy accumulator (line, column, class and text).
  - The post-finalisation I/O error is compared with the OS's own error for the same `File::create` call.
  - The malformed-corpus training error is pinned as literal text, with the path built by `Path::join` so it holds on any separator.
- The reload case uses a corpus with non-finite records, so it reaches the pre-existing #343 failure (NaN correlations serialised as `null`). The test pins that behaviour as it is; fixing it is #343's job, not #341's.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@e425ee6b02a5 — since 2026-12-17T23:22:10Z (issue opened) — 0 overlapping, 0 cited by an owner, 1 delivered by this issue. Classification: **partially superseded** — #344 (`f84aec1`) already delivers criteria 2 and 3 and most of criterion 1; this PR implements the remaining error comparison.
- The pre-change run needed a temporary `sample_quantiles` shim (`unimplemented!()`) appended to the base `observations.rs` so the test file compiles; only the new test was run, and the file was restored afterwards.

## Evidence

Backend/test-only change; no UI. Evidence is the test runs below. The benchmark evidence for criteria 2 and 3 is in `docs/observation-quantiles.md` from #344 and is unchanged.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Add deterministic Rust differential tests against the pre-change implementation kept in test or benchmark code. Compare all seven quantiles and every ScalarStats field, including cached statistics with fixed metadata. Test repeated and coincident ranks, constants, signed zeros, outliers, non-finite records, empty input, and sizes 9,999/10,000/10,001 and larger streams. Compare complete ordered results and errors exactly, including floating-point bit patterns wherever applicable. Use fixed seeds and identical inputs, worker counts and backend. Run the existing suite. — evidence: `lamarck/tests/observation_quantiles.rs` (six tests, the new one `error_results_match_the_pre_change_implementation`), `lamarck/examples/support/legacy_observations.rs`, the new test passing against the pre-change `observations.rs`, `./quality.sh` passing on the head — reviewer: met
- **met** — Add a reproducible release-mode Rust benchmark using synthetic fixtures. Measure 1, 100 and 1,000 columns at several sample sizes to the cap. Include complete uncached statistics generation and warm cache reuse. Report the command, hardware, toolchain, repeated before/after timings with variability, allocations and peak memory. Measure the affected operation and its enclosing workload separately. Keep wall-clock thresholds out of CI. — evidence: `lamarck/examples/observation_quantiles_bench.rs`, `lamarck/examples/observation_statistics_bench.rs`, `docs/observation-quantiles.md` (delivered by #344) — reviewer: met
- **met** — Include the evidence in the PR. Only retain changes with a reproducible benefit and no material regression on representative workloads. If the experiment loses, record the result and keep existing behaviour. Keep the change in Rust and preserve existing public contracts. — evidence: `docs/observation-quantiles.md` and the #344 PR body (delivered by #344); this PR adds Rust test code only — reviewer: met
- **unrequested** — the malformed-corpus case in `error_results_match_the_pre_change_implementation`, whose error is raised before any changed code runs — reviewer: unrequested — reason: the criterion asks for errors to be compared exactly; this is one of the three error results a statistics run can return, so it is pinned along with the other two.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — a test assertion that cannot fail: "no partial write" (`blocked.is_dir()` and an empty `read_dir`) after `File::create` over a directory, plus the matching "no partial file is left" doc claim — evidence: `lamarck/tests/observation_quantiles.rs:523` — reason: fixed in this diff (assertions and doc claim removed)
- **violation** — the test name, doc comment and CHANGELOG said errors were "compared exactly" with the legacy code, though only the JSON case uses the legacy accumulator — evidence: `CHANGELOG.md:372` — reason: fixed in this diff (wording now says which reference each case uses, and that the test passes unchanged on the pre-change code)
- **clean** — The repository has no `CODING-STANDARDS.md`; the review used `CONTRIBUTING.md` and the README "Build and quality gate" section, which name no review-only rule. Checked: no version bump needed (nothing under `lamarck/src/` changes), the CHANGELOG edit sits under `[Unreleased]`, no workflow, script or pin is touched, and the test named in the doc exists. Optional note addressed: the expected path no longer hard-codes `/`.

## Test Plan

- Added `error_results_match_the_pre_change_implementation` in `lamarck/tests/observation_quantiles.rs`. It reuses the existing fixtures (`corpus_columns`, `write_corpus`, `legacy_stats`, `assert_stats_bits_eq`). No existing test was edited.
  - JSON reload error after a 10,001-record corpus with non-finite records, compared with the legacy-built document's parse error; then `ensure_statistics` regenerates and every field matches the legacy statistics bit for bit.
  - I/O write error when a directory sits where the cache goes (10,000-record corpus, so selection runs at the cap), from both `generate_statistics` and `ensure_statistics`.
  - Malformed corpus (3 records plus 2 bytes): the training error text, and no statistics file is written.
- These pin behaviour, so they are expected to pass on the pre-change code too. `cargo test --test observation_quantiles error_results_match_the_pre_change_implementation` passed against the pre-change `observations.rs` (`8acebaa`, plus the temporary shim).
- `cargo test --test observation_quantiles`: 6 passed on the head.
- `./quality.sh < /dev/null` passed on the head.
