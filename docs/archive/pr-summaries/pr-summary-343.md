## Summary

Non-finite training records no longer make `observations.statistics` unreadable.
Each Pearson correlation (`inputTargetCorrelations`, and `inputCorrelations`
under `--compute-correlations`) now uses only the records where both of its
columns are finite. The per-column moments already skip non-finite values in
`OnlineMoment::push`, so the correlations now follow the same rule. No NaN
reaches the cache, so `load_statistics` reads it back and `ensure_statistics`
reuses it. The accumulation moved out of `generate_statistics` into a new
private module, `lamarck/src/observation_correlations.rs`. Closes #343.

## Spec

### Intent and Rationale

- The bug: raw NaN and ±Inf went into the Pearson sums, so the correlations
  came out NaN, serde wrote them as `null`, and every reload failed with
  `invalid type: null, expected f64`.
- Pairwise deletion is the per-pair version of what `OnlineMoment` does for
  each column. Listwise deletion (dropping any record with a non-finite value)
  was rejected: a single all-NaN column would then zero every correlation.

### Essential Design Decisions

- When every value in a record is finite, it goes through the original
  arithmetic in the original order. Only records holding a non-finite value go
  into per-pair sums, and those are allocated lazily (`SIMPLE-ON-PURPOSE`,
  about 48 B per pair). As a result an all-finite corpus produces bit-identical
  correlations, and the hot loop costs the same as before.
- `ALGORITHM_VERSION` stays `1.1.0`. The criterion asks for a bump only "if
  stored values change", and no readable cache changes:
  - All-finite output is bit-identical.
  - With two or more records, any non-finite value made the old correlations
    NaN, and that cache could not be loaded.
  - The only readable edge cases with non-finite values were ≤1 record or no
    correlation pairs, and both give the same values as before.
  - Bumping the version would force a full GRQ-scale rescan of every valid
    cache for no gain.
- A pair with fewer than two both-finite records reports `0`, matching the
  existing `n <= 1` guard.
- The derived covariance (`r · σ_a · σ_b`) is now documented as approximate
  for a pair with non-finite records: `r` and each `σ` count different record
  sets.

### Undiscoverable Facts

- The worker's intent revalidation record began: "Intent revalidation: review —
  reviewed Develop@e425ee6b02a5 — since 2026-12-18T00:28:25Z (issue opened) — 1
  overlapping, 0 cited by an owner, 0 delivered by this issue — INCOMPLETE".
  Classification: **actionable**.
  - The one overlapping commit is `f84aec1` (#344, Issue #341, quantile
    partial selection). It created the zero-substitution workaround that cites
    #343 and does not contradict this issue.
  - The INCOMPLETE item was `observations.statistics`. That is a runtime cache
    filename, not a tracked file, so there was nothing to check.

## Evidence

This is a backend/CLI change with no UI files.

```mermaid
flowchart LR
    R[record] --> F{all values finite?}
    F -- yes --> C[column sums + cross, as before]
    F -- no --> P[per-pair sums, both-finite pairs only]
    C --> M[pair total = column sums + pair sums]
    P --> M
    M --> Pe[pearson: n <= 1 or flat → 0]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — A corpus with non-finite records produces a cache that `load_statistics` reads back and `ensure_statistics` reuses. — evidence: `lamarck/src/observations.rs::non_finite_records_give_a_reloadable_cache_with_pairwise_correlations` (plants a sentinel `createdAtUnix` and asserts that `ensure_statistics` returns it), `lamarck/tests/observation_quantiles.rs::regenerating_gives_identical_statistics` — reviewer: met
- **met** — Correlations are defined consistently with the moment statistics for non-finite records (for example skip them as `OnlineMoment` does), with the cache `algorithmVersion` bumped if stored values change. — evidence: `lamarck/src/observation_correlations.rs`, `lamarck/src/observations.rs::pairwise_correlations_merge_finite_and_non_finite_records`. The version is unchanged because no readable cache's values change (see Essential Design Decisions). — reviewer: met
- **met** — A regression test seeds NaN/Inf records and asserts the reload succeeds. — evidence: `lamarck/src/observations.rs::non_finite_records_give_a_reloadable_cache_with_pairwise_correlations` — reviewer: met
- **unrequested** — The correlation accumulation moved into the new private module `lamarck/src/observation_correlations.rs`, which is also listed in the README layout tree. — reviewer: unrequested — reason: this is the code under fix, and it keeps `observations.rs` small; `readme_contract` requires every `lamarck/src` file to appear in the README tree.
- **unrequested** — Documentation changes: the README covariance caveat, the `input_covariance` doc comment, the CHANGELOG entry and the `docs/observation-quantiles.md` rewording. — reviewer: unrequested — reason: these statements were made false by the fix (the "exactly r·σ·σ" claim and the #343 workaround note), so they had to change.
- **unrequested** — Removed the zero-substitution workaround from `regenerating_gives_identical_statistics`. — reviewer: unrequested — reason: the workaround's comment said "Tracked in #343", and the test now covers the raw non-finite corpus.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The repository has no `CODING-STANDARDS.md`, so the reviewer used `CONTRIBUTING.md` and the README's development rules.

- **violation** — TDD: no test reached the merge of fully finite sums with partial pair sums, because both non-finite fixtures had an all-non-finite column. — evidence: `lamarck/src/observation_correlations.rs:174` — reason: fixed in this diff by adding `pairwise_correlations_merge_finite_and_non_finite_records`. Replacing the merge arm with `Some(p) => p` was observed to fail that test (`r(a,t) 0`).
- **clean** — The CHANGELOG entry is under Unreleased/Fixed. Named tests exist. The README layout tree and the covariance contract hold. The analysis stays a single streaming pass, and the input×input pair sums are allocated only under `--compute-correlations`. No dependencies, workflows or security surface changed. The new test's expected values were checked by hand. The standards mark no rules as enforced by review only. Optional note: the `lamarck/Cargo.toml` patch version is left to the `version-increment.yml` PR workflow, as CONTRIBUTING describes.

## Test Plan

- **Added** `lamarck/src/observations.rs::non_finite_records_give_a_reloadable_cache_with_pairwise_correlations`.
  - Fixture: NaN, +Inf and −Inf across two inputs and two targets, one of which is never finite.
  - Asserts hand-computed pairwise correlations: r(b,t) = −0.24206536647461385, and 0 for the never-finite target.
  - Asserts the `load_statistics` round trip, and cache reuse through a planted `createdAtUnix` sentinel.
  - Red on unfixed base: `panicked … r(a,t) NaN`.
- **Added** `lamarck/src/observations.rs::pairwise_correlations_merge_finite_and_non_finite_records`.
  - Fixture: three fully finite records and two partly non-finite ones.
  - The values separate the correct merge from two wrong rules: dropping the fully finite records would give 0, and complete-case deletion would give r(b,t) = 1.0.
- **Modified** `lamarck/tests/observation_quantiles.rs::regenerating_gives_identical_statistics`.
  - Change: it now uses `corpus_columns(10_001)` raw instead of zero-substituted values.
  - No assertion was removed or changed. The per-column bit comparisons (#341) and the reuse check stay.
  - Red on unfixed base: `Json(Error("invalid type: null, expected f64", line: 161, column: 8))`.
- **Modified** `lamarck/tests/observation_quantiles.rs::error_results_match_the_pre_change_implementation` (added on Develop by #348 after this PR started).
  - Change: case 1 pinned the #343 bug (a cache built from non-finite records failed to reload). It now asserts that this cache reloads and is reused (same `createdAtUnix`).
  - Obsolete base behaviour: a cache built from non-finite records fails to reload with `ObservationsError::Json` (the #343 bug, labelled "pre-existing, tracked in #343" on Develop). Remaining behaviour: a truncated cache still gives the JSON error and is regenerated. Covering test: `lamarck/tests/observation_quantiles.rs::error_results_match_the_pre_change_implementation`.
  - The reversal is required by this issue's first criterion (#343: a corpus with non-finite records produces a cache that `load_statistics` reads back and `ensure_statistics` reuses), filed before #348 and cited by the base's own "pre-existing, tracked in #343" labels.
  - The corrupt-cache path keeps its coverage with a fixture that does not depend on the bug: the cache is truncated, the `ObservationsError::Json` line, column, class, text and Display assertions are kept word for word from Develop (still using `legacy_err` as serde's reference error), and `ensure_statistics` regenerates it with stats bit-identical to the legacy scan.
- **Unchanged** `cached_statistics_match_the_pre_change_scan_field_for_field`: it still passes, and the ScalarStats stay bit-identical to the legacy scan.
- **Results on the final head:**
  - `cargo test --lib observations`: 13 passed.
  - `cargo test --test observation_quantiles`: 6 passed.
  - `./quality.sh < /dev/null`: exit 0, "All quality checks passed!".

**Not done / remaining risk:**

- No test asserts bit-identity of all-finite correlations against the old code. The claim rests on reading the code: the same operations in the same order, with `n` equal to `record_count`.
- Memory for the lazy pair sums on a very wide corpus with non-finite values was not measured.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
