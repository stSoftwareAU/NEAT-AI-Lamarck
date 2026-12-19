## Summary

A constant column whose value has no exact binary form (such as `0.1f32`) no
longer makes a Pearson correlation NaN or `observations.statistics`
unreadable. The correlation sums are now taken over each column's values minus
that column's first finite value, so a constant column has exactly zero variance
and every correlation with it is `0`. `pearson` also treats any variance at or
below zero as a flat column instead of taking `sqrt` of a negative product.
Closes #347.

## Spec

### Intent and Rationale

- **Before:** `pearson` computed `va = Σa² − (Σa)²/n` from raw sums. For a
  constant `0.1f32` column the two terms are large and nearly equal, and
  rounding left `va` slightly negative (for 100 records `va = −2.66e−15`). With
  a positive `vb`, `sqrt(va · vb)` was NaN, the `denom <= f64::EPSILON` guard is
  false for NaN, serde wrote `null`, and `load_statistics` failed with
  `invalid type: null, expected f64`, so `ensure_statistics` regenerated the
  cache on every run. The corpus was all finite, so the #343 fix did not apply.
  The same arithmetic gave `r(a,a) = −1.0` for the constant column's diagonal,
  and when `va` rounded slightly positive the constant column got a spurious
  correlation of about `−3e−8`.
- **After:** a constant column reports `0` for every correlation, every stored
  correlation is finite, and the cache reads back and is reused.

### Essential Design Decisions

- **Shifted sums, not a tolerance.** Pearson correlation does not change when a
  column is shifted by a constant. Each column's shift is its first finite value
  in scan order, set the first time that column is summed, so every full-record
  and pairwise sum for the column uses the same shift. A constant column then
  sums exact zeros, its variance is exactly `0`, and the existing flat guard
  returns `0`. This is deterministic and needs no tuned relative tolerance, and
  it also removes most of the cancellation for near-constant columns.
- **Explicit non-positive variance guard.** `Σd² ≥ (Σd)²/n` holds exactly, so a
  variance at or below zero can only be a flat column or rounding of one whose
  spread is below f64 resolution. `pearson` returns the flat value `0` for it,
  documented at the guard. This is a deliberate edge case, not a fallback: the
  alternative is NaN, which cannot be serialised.
- **`ALGORITHM_VERSION` stays `1.1.0`.** Caches that held a NaN were unreadable
  and regenerate anyway. In readable caches the stored correlations change only
  by rounding, or from a spurious `~1e−8` to `0` for a constant column. A bump
  would force a full GRQ-scale rescan of every valid cache for those changes.
- **Logic stays in Lamarck.** NEAT-AI-core has no Pearson or correlation code,
  so there was nothing shared to reuse.

## Evidence

This is a backend/CLI change with no UI files.

```mermaid
flowchart LR
    V[value v of column c] --> S{shift of c set?}
    S -- no --> K[shift = v]
    S -- yes --> D
    K --> D[d = v − shift]
    D --> Sums[column, cross and pair sums of d]
    Sums --> P{variance <= 0?}
    P -- yes --> Z[r = 0]
    P -- no --> R[r = cov / sqrt of va·vb]
```

## Acceptance Criteria

- **met** — A non-positive or non-finite variance is treated as flat, and a
  constant column always reports `0`. — evidence:
  `lamarck/src/observation_correlations.rs` (`shifted`, `pearson`),
  `observation_correlations::tests::a_variance_rounded_below_zero_is_flat`.
- **met** — A regression test with a constant `0.1f32` input column beside a
  varying target asserts every stored correlation is finite and that
  `load_statistics` reads the cache back. — evidence:
  `observations::tests::constant_non_representable_column_gives_zero_correlations_and_a_reloadable_cache`.
- **met** — Decide whether `ALGORITHM_VERSION` needs a bump. — evidence: kept at
  `1.1.0`; see Essential Design Decisions.
- **unrequested** — README correlation paragraph, CHANGELOG entry and the
  `lamarck/Cargo.toml` patch bump to `0.1.87`, as CONTRIBUTING requires for a
  binary-affecting change.

## Test Plan

- **Added**
  `lamarck/src/observations.rs::constant_non_representable_column_gives_zero_correlations_and_a_reloadable_cache`.
  - Cases: constant `0.1` over 100, 1000 and 10001 records, and `0.3` over
    1000 records, each beside a varying input and target. Three of these gave
    NaN on the base; `0.1` over 1000 gave a spurious `r(a,t) ≈ −3.0e−8`.
  - Asserts every correlation is finite; `r(a,a)`, `r(a,b)` and `r(a,t)` are
    exactly `0`; `r(b,b)` is `1`; `r(b,t)` matches a two-pass Pearson computed
    in the test from the same values (tolerance `1e−12`); and the cache
    reloads equal to what was generated.
  - Red on the unfixed base: `constant 0.1 over 100 records: every stored
    correlation must be finite, got [-1.0, NaN, 1.0] and [NaN, 0.43…]`. With
    only the `0.1 × 1000` case on the base: `r(a,a)` assertion fails.
- **Added**
  `lamarck/src/observation_correlations.rs::a_variance_rounded_below_zero_is_flat`.
  - Builds unshifted sums of a constant `0.1f32` column over 100 records,
    asserts as a precondition that the variance rounds below zero, and asserts
    `pearson` returns `0` with the column on either side.
  - Red with the new guard removed: `left: NaN, right: 0.0`.
- **Results on the final head:**
  - `cargo test --workspace --all-features -- --test-threads=2`: 1109 passed,
    0 failed.
  - `cargo clippy --workspace --all-targets --all-features -- -D warnings -D
    clippy::filter_next -D clippy::collapsible_if`: clean.
  - `cargo fmt --all -- --check` and `RUSTDOCFLAGS="-D warnings" cargo doc
    --workspace --no-deps`: clean.
  - Version-order scripts (`test-check-lamarck-version-order.sh`,
    `check-lamarck-version-no-downgrade.sh`, `test-bump-lamarck-version.sh`):
    pass.

**Not done / remaining risk:**

- `./quality.sh` was not run to completion locally: `cargo-deny` and
  `codespell` are not installed here, and the local shellcheck (0.9.0) reports
  SC2015 in an existing script on the unchanged base too. CI runs the full gate.
- No test measures how far readable all-finite correlations move under the
  shift; the claim that they change only by rounding rests on the shift
  invariance of Pearson and on the two-pass agreement within `1e−12`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
