## Summary

`OnlineMoment::finish` (`lamarck/src/observations.rs`) used to fully sort each column's reservoir sample (up to 10,000 values) to read seven quantiles. It now calls the new `sample_quantiles`, which works on a scratch copy. That function uses multi-rank partial selection: `select_nth_unstable_by` places the middle rank, then recurses into each side with only that side's ranks. A signed-zero fix-up then reproduces the old stable-sort order. The output is bit-identical to the old sort, so `ALGORITHM_VERSION` stays `1.1.0` and existing caches stay valid. Reservoir replacement, rank rounding, empty defaults and every moment calculation are unchanged. Part of [#341](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/341). The optimisation is delivered, but the exact before/after comparison of error results that the issue asks for is still outstanding, so the issue stays open.

## Spec

### Intent and Rationale

- Only seven order statistics are needed, so a full `n log n` stable sort per column is wasted work. Multi-rank selection costs about linear time and removes the stable sort's merge buffer.
- The issue required identical output. Selection does not keep the original order of equal values, and among finite `f32`s only ±0 can be equal with different bits. A fix-up is therefore exact: a stable sort puts rank `r` of the zero run at the `(r − L)`-th zero in original order, where `L` is the number of strictly negative values.

### Essential Design Decisions

- `sample_quantiles` is `pub` so the release benchmark can time the affected operation on its own. It takes `&[f32]` and selects on `to_vec()`, so the caller's sample is never reordered. Like the old sort, it expects finite input, which `push` already guarantees.
- `ALGORITHM_VERSION` is not bumped. The persisted shape and values are unchanged, and the differential test pins that.
- The pre-change code is kept verbatim in `lamarck/examples/support/legacy_observations.rs`. The differential test and the quantile benchmark both include it, so there is one reference copy.
- The change is retained. At the 10,000-value cap, which every column of a corpus with at least 10,000 records reaches, the quantile step is about 1.7× faster (1 column) to 2.6× faster (100–1,000 columns). Uncached generation at 1,000 inputs is about a third faster. The one slower case is 100-sample columns: 0.78–0.87× the old speed, about 0.1 µs per column. I judged that not material.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@8acebaa52616 — since 2026-12-17T23:22:10Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- The differential tests turned up a pre-existing bug, filed as #343 ("Non-finite records make observations.statistics unreadable (NaN correlations serialised as null)"). Any NaN or Inf record makes the Pearson correlations NaN. serde_json writes them as `null`, and the cache can then never be reloaded. This PR keeps that behaviour, because #341 requires identical output.
- Timings come from a shared aarch64 container: 9 vCPUs on an Apple-silicon host (CPU implementer 0x61), 15 GiB RAM, rustc 1.99.1. They are indicative only, and no wall-clock threshold is in CI.

## Evidence

The full tables are in `docs/observation-quantiles.md`. Commands, release profile (`opt-level=3`, fat LTO, `codegen-units=1`):

- Affected operation: `cargo run --release --example observation_quantiles_bench -- 15`. This interleaves the legacy and new arms, with 15 repeats after warm-up, and panics on any bit mismatch.
- Enclosing workload: `cargo run --release --example observation_statistics_bench -- 15 1000,5000,10000,20000`. This bench uses only the public API, so the same file was built and run on base `8acebaa` and on head. I ran base, head, base, head.

Affected operation (median ms of 15 repeats; stddev in parentheses):

| columns × samples | legacy sort | partial selection | speed-up | allocations / peak live bytes (legacy → new) |
|---|---:|---:|---:|---|
| 1 × 10,000 | 0.0838 (0.0036) | 0.0490 (0.0010) | 1.71× | 2 / 80,000 → 1 / 40,000 |
| 100 × 10,000 | 8.92 (0.33) | 3.43 (0.12) | 2.60× | 200 / 80,000 → 100 / 40,000 |
| 1,000 × 1,000 | 7.84 (0.31) | 4.27 (0.14) | 1.84× | 1,000 / 4,000 → unchanged |
| 1,000 × 5,000 | 43.29 (0.53) | 17.68 (0.33) | 2.45× | 2,000 / 40,000 → 1,000 / 20,000 |
| 1,000 × 10,000 | 89.97 (0.98) | 34.87 (0.56) | 2.58× | 2,000 / 80,000 → 1,000 / 40,000 |
| 1,000 × 100 | 0.669 (0.162) | 0.767 (0.028) | 0.87× | unchanged |

Enclosing workload: uncached `generate_statistics` at 1,000 inputs, median ms for run 1 / run 2:

| records | base | head |
|---:|---:|---:|
| 5,000 | 93.5 / 99.3 | 63.3 / 66.7 |
| 10,000 | 200.4 / 201.4 | 130.8 / 139.3 |
| 20,000 | 303.4 / 300.8 | 234.4 / 233.7 |

- Each output digest (FNV-1a over every `ScalarStats` float) is identical on base and head.
- Peak live bytes in generation are unchanged at 1,000 inputs. Bytes allocated fall by about 40 MB per 1,000 columns at the cap.
- Warm `ensure_statistics` reuse does not call `finish`. Its allocations and peak are identical on base and head, and its timings agree within run-to-run noise (about ±10%, roughly one stddev).

```mermaid
flowchart LR
    S[reservoir sample ≤ 10,000] --> C[scratch copy]
    C --> M["select middle rank<br/>select_nth_unstable_by"]
    M --> L[recurse left with lower ranks]
    M --> R[recurse right with upper ranks]
    L --> Z{selected value is ±0?}
    R --> Z
    Z -- no --> Q[quantile = selected value]
    Z -- yes --> F["(r − L)-th zero of the original sample"] --> Q
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — Add deterministic Rust differential tests against the pre-change implementation kept in test or benchmark code. Compare all seven quantiles and every ScalarStats field, including cached statistics with fixed metadata. Test repeated and coincident ranks, constants, signed zeros, outliers, non-finite records, empty input, and sizes 9,999/10,000/10,001 and larger streams. Compare complete ordered results and errors exactly, including floating-point bit patterns wherever applicable. Use fixed seeds and identical inputs, worker counts and backend. Run the existing suite. — evidence: `lamarck/tests/observation_quantiles.rs` (5 tests), `lamarck/examples/support/legacy_observations.rs`, `./quality.sh` passed on the head — outstanding: the exact before/after comparison of error results. All five differential tests compare successful results only. `sample_quantiles` and `OnlineMoment::finish` are infallible, and the legacy reference (`LegacyOnlineMoment`, `legacy_sample_quantiles`) returns no `Result`. `generate_statistics` does have a post-finish error path: it serialises the statistics and creates and writes the cache file after finalisation (for example, `observations.statistics` being a directory fails the file creation). That code is unchanged by this PR, but no test compares its error against a pre-change run. Existing stale-cache coverage is not a before/after exact error comparison. Completing that comparison needs a legacy copy of the whole generation path and is left for a follow-up on #341.
- **met** — Add a reproducible release-mode Rust benchmark using synthetic fixtures. Measure 1, 100 and 1,000 columns at several sample sizes to the cap. Include complete uncached statistics generation and warm cache reuse. Report the command, hardware, toolchain, repeated before/after timings with variability, allocations and peak memory. Measure the affected operation and its enclosing workload separately. Keep wall-clock thresholds out of CI. — evidence: `lamarck/examples/observation_quantiles_bench.rs`, `lamarck/examples/observation_statistics_bench.rs`, `docs/observation-quantiles.md` — reviewer: met
- **met** — Include the evidence in the PR. Only retain changes with a reproducible benefit and no material regression on representative workloads. If the experiment loses, record the result and keep existing behaviour. Keep the change in Rust and preserve existing public contracts. — evidence: this summary's Evidence section, `docs/observation-quantiles.md`; Rust only, `ScalarStats` and `ALGORITHM_VERSION` unchanged — reviewer: partial — reason: the reviewer could not see the PR body. The evidence is in this summary, which becomes the PR body, as well as in the repo doc.
- **unrequested** — new public `sample_quantiles` in `lamarck/src/observations.rs` — reviewer: unrequested — reason: this is what lets the release bench time the affected operation separately, as criterion 2 requires. It only adds to the API. `QUANTILE_PROBABILITIES` was made private after review.
- **unrequested** — `docs/observation-quantiles.md`, the README Phase 1 paragraph and the CHANGELOG entry — reviewer: unrequested — reason: these are the durable home for criterion 3's evidence, plus the repo's own docs and changelog rules for a behaviour-preserving change.
- **unrequested** — a Quick-mode (10,001-record prefix) comparison inside the cached-statistics test, and finite-only input in `regenerating_gives_identical_statistics` — reviewer: unrequested — reason: the first is extra coverage of the reservoir path. The second works around the pre-existing #343, and non-finite records are still compared against the legacy code in the cached-statistics test.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — The repo has no `CODING-STANDARDS.md`, so the review used `CONTRIBUTING.md` and the README "Build and quality gate" section, neither of which documents any review-only rule. Checked:
  - `select_ranks` offsets and duplicate ranks.
  - The ±0 fix-up, the empty case, and that the input is never reordered.
  - The CHANGELOG placement.
  - That the version is not behind `origin/Develop`; the `version-increment.yml` workflow bumps it.
  - That every named test and file exists, and that the doc claims match the tests.
- **optional (addressed in this diff)** — The duplicate comment in `regenerating_gives_identical_statistics` is removed. An assertion that could never fail ("must not reorder its input" on a `&[f32]` argument) is removed.

## Test Plan

- Added `lamarck/tests/observation_quantiles.rs`:
  - `sample_quantiles_match_the_stable_sort_bit_for_bit` covers sizes 0–32, 99–101, 1,000, 9,999, 10,000, 10,001 and 50,000. Shapes: uniform, constant, all +0, all −0, ±0 mixture, ±0 with negatives and positives, heavy duplicates, outliers, ascending, descending. Three fixed seeds.
  - `zero_quantiles_keep_the_stable_order_sign` checks literal sign bits on 101 alternating ±0 values.
  - `coincident_ranks_and_empty_input` has literal expectations for empty input, `[2.0, 1.0]` and a single value, plus a repeated-call identity check.
  - `cached_statistics_match_the_pre_change_scan_field_for_field` covers streams of 9,999, 10,000, 10,001 and 25,000 records. It includes non-finite records and an all-non-finite column (empty sample). Every `ScalarStats` field is compared by bits, and the on-disk cache text is compared byte for byte with fixed metadata. The Quick-mode prefix is compared too.
  - `regenerating_gives_identical_statistics` checks bit-identical regeneration and that warm reuse equals the reloaded file.
- These are equivalence tests, so they are expected to pass on base behaviour. They pin that the output did not change. No existing test was edited.
- `./quality.sh < /dev/null` passed on the head: cargo-deny, fmt, clippy `-D warnings`, the whole `cargo test` workspace with 41 suites `ok` and none failing, and `cargo doc -D warnings`.
- Both benches were run in release mode for the Evidence tables above. They print timings only and assert nothing about time.
