# Observation quantiles: partial selection instead of a full sort (Issue #341)

Issue [#341](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/341) — the
seven quantiles in `observations.statistics` came from a full stable sort of
each column's reservoir sample. They are now found by multi-rank partial
selection. This records what changed, why the output is the same, and what it
measured.

**The quantile output is bit-identical, so the #341 change alters nothing on
disk.** `ALGORITHM_VERSION` stays `1.1.0` and existing caches stay valid.

## What changed

`sample_quantiles` in `lamarck/src/observations.rs` returns the seven quantiles
of a column's reservoir sample.

- **Seven ranks.** Quantile `p` is the sample element at rank `round((n - 1) * p)`
  in ascending order, for p = 1, 5, 25, 50, 75, 95 and 99%. The reservoir is
  capped at 10,000 values, so no column sorts more than that.
- **Multi-rank selection.** `select_nth_unstable_by` places the middle rank,
  then recurses into each side with only the ranks that fall on that side. The
  expected cost is linear in the sample rather than `n log n`, and the stable
  sort's merge buffer is gone.
- **Zero fix-up.** For finite values, equal `f32`s have identical bits except
  for ±0. Selection does not keep the original order of equal values, but a
  stable sort does, so the sign of a zero quantile could differ. A stable sort
  puts rank `r` of the zero run at the `(r − L)`-th zero in original order,
  where `L` is the number of strictly negative values. The fix-up applies that
  rule.
- **Scratch copy.** Selection runs on a copy, so `samples` is never reordered
  and repeated calls give identical bits.
- **Version unchanged.** `ALGORITHM_VERSION` is still `1.1.0`, because the output
  is identical. Existing caches stay valid and are not regenerated.

## Correctness

The differential suite `lamarck/tests/observation_quantiles.rs` compares the new
code with the verbatim pre-change code in
`lamarck/examples/support/legacy_observations.rs`.

- **Quantiles.** The bit patterns of all seven quantiles and of every
  `ScalarStats` field match.
- **Cached statistics.** The cache text matches byte for byte, with fixed
  metadata.
- **Errors.** A truncated cache's JSON reload error is compared with serde's
  parse error for the same text (line, column, class and text), and the cache
  is then regenerated. A post-finalisation I/O write error is compared with the
  OS error for the same call. A malformed-corpus training error is pinned as
  literal text. Since #343 the test also asserts that a cache built from
  non-finite records reloads and is reused; the pre-change `observations.rs`
  (commit 8acebaa) fails that one assertion, because there the cache held NaN
  correlations written as null.
- **Sample sizes.** 0–32, 99–101, 1,000, 9,999, 10,000, 10,001 and 50,000.
- **Record streams.** 9,999, 10,000, 10,001 and 25,000 records.
- **Shapes**, each at the sizes above: uniform, constant, all +0.0, all −0.0,
  signed-zero mixtures, heavy duplicates, outliers, ascending and descending
  runs. Non-finite records and an empty sample are covered too.

Non-finite records are covered by the cached-statistics comparison.
`regenerating_gives_identical_statistics` now uses the raw columns, non-finite
records included. It used to replace them with zero, because a non-finite record
made the correlations NaN and the cache could not be reloaded. Since #343 each
correlation uses only the finite records of its pair, so the cache reloads and
the test needs no substitute.

The code path is single-threaded, so the worker count and backend are fixed by
construction.

The six tests are `sample_quantiles_match_the_stable_sort_bit_for_bit`,
`zero_quantiles_keep_the_stable_order_sign`,
`coincident_ranks_and_empty_input`,
`cached_statistics_match_the_pre_change_scan_field_for_field`,
`regenerating_gives_identical_statistics` and
`error_results_match_the_pre_change_implementation`.

## Reproduce

From `lamarck/`, the quantile micro-benchmark:

```bash
cargo run --release --example observation_quantiles_bench -- 15
```

The enclosing workload, before and after. The base is `8acebaa`, the parent of
the #341 change. The bench uses only the public API, so it compiles on the base.

```bash
git worktree add --detach /tmp/lamarck-base 8acebaa
cp lamarck/examples/observation_statistics_bench.rs /tmp/lamarck-base/lamarck/examples/
cd /tmp/lamarck-base/lamarck && cargo run --release --example observation_statistics_bench -- 15 1000,5000,10000,20000 2>/dev/null
cd <head-tree>/lamarck && cargo run --release --example observation_statistics_bench -- 15 1000,5000,10000,20000 2>/dev/null
```

Run both trees, alternating base and head, twice each.

## Environment

- aarch64 Linux container, 9 vCPUs, on an Apple-silicon host (CPU implementer
  `0x61`), 15 GiB RAM.
- rustc and cargo 1.99.1 (rustc `58cf8f9c3`, 2026-10-13).
- Release profile: `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`.
- The host runs other jobs. Timings are indicative only, and no wall-clock
  threshold is in CI.

## Results 1: the affected operation

`observation_quantiles_bench`: 15 interleaved repeats, one warm-up pass per
arm. Times are per pass.

| columns | sample size | arm | median ms | min ms | max ms | mean ms | stddev ms | allocations per pass | bytes allocated per pass | peak live bytes per pass | speed-up |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100 | legacy full sort | 0.0007 | 0.0006 | 0.0008 | 0.0007 | 0.0000 | 1 | 400 | 400 | 1.00x |
| 1 | 100 | partial selection | 0.0008 | 0.0008 | 0.0009 | 0.0008 | 0.0000 | 1 | 400 | 400 | 0.84x |
| 1 | 1000 | legacy full sort | 0.0070 | 0.0068 | 0.0073 | 0.0070 | 0.0001 | 1 | 4000 | 4000 | 1.00x |
| 1 | 1000 | partial selection | 0.0061 | 0.0060 | 0.0063 | 0.0061 | 0.0001 | 1 | 4000 | 4000 | 1.14x |
| 1 | 5000 | legacy full sort | 0.0395 | 0.0392 | 0.0403 | 0.0395 | 0.0003 | 2 | 40000 | 40000 | 1.00x |
| 1 | 5000 | partial selection | 0.0272 | 0.0271 | 0.0273 | 0.0272 | 0.0001 | 1 | 20000 | 20000 | 1.45x |
| 1 | 10000 | legacy full sort | 0.0838 | 0.0822 | 0.0962 | 0.0851 | 0.0036 | 2 | 80000 | 80000 | 1.00x |
| 1 | 10000 | partial selection | 0.0490 | 0.0487 | 0.0514 | 0.0497 | 0.0010 | 1 | 40000 | 40000 | 1.71x |
| 100 | 100 | legacy full sort | 0.0598 | 0.0587 | 0.0740 | 0.0612 | 0.0039 | 100 | 40000 | 400 | 1.00x |
| 100 | 100 | partial selection | 0.0768 | 0.0757 | 0.0903 | 0.0785 | 0.0040 | 100 | 40000 | 400 | 0.78x |
| 100 | 1000 | legacy full sort | 1.0110 | 0.7907 | 1.1355 | 0.9611 | 0.1120 | 100 | 400000 | 4000 | 1.00x |
| 100 | 1000 | partial selection | 0.5592 | 0.4838 | 0.6372 | 0.5691 | 0.0560 | 100 | 400000 | 4000 | 1.81x |
| 100 | 5000 | legacy full sort | 4.4123 | 4.2452 | 4.5710 | 4.4036 | 0.1249 | 200 | 4000000 | 40000 | 1.00x |
| 100 | 5000 | partial selection | 1.8217 | 1.7790 | 1.9360 | 1.8452 | 0.0647 | 100 | 2000000 | 20000 | 2.42x |
| 100 | 10000 | legacy full sort | 8.9159 | 8.5254 | 9.5426 | 8.9941 | 0.3318 | 200 | 8000000 | 80000 | 1.00x |
| 100 | 10000 | partial selection | 3.4335 | 3.2351 | 3.6161 | 3.4161 | 0.1248 | 100 | 4000000 | 40000 | 2.60x |
| 1000 | 100 | legacy full sort | 0.6685 | 0.6589 | 1.2998 | 0.7183 | 0.1624 | 1000 | 400000 | 400 | 1.00x |
| 1000 | 100 | partial selection | 0.7667 | 0.7482 | 0.8387 | 0.7743 | 0.0284 | 1000 | 400000 | 400 | 0.87x |
| 1000 | 1000 | legacy full sort | 7.8365 | 7.6324 | 8.7671 | 7.9472 | 0.3066 | 1000 | 4000000 | 4000 | 1.00x |
| 1000 | 1000 | partial selection | 4.2702 | 4.1996 | 4.7490 | 4.3106 | 0.1415 | 1000 | 4000000 | 4000 | 1.84x |
| 1000 | 5000 | legacy full sort | 43.2873 | 42.3360 | 43.8659 | 43.1741 | 0.5339 | 2000 | 40000000 | 40000 | 1.00x |
| 1000 | 5000 | partial selection | 17.6815 | 17.1659 | 18.2703 | 17.7467 | 0.3324 | 1000 | 20000000 | 20000 | 2.45x |
| 1000 | 10000 | legacy full sort | 89.9749 | 88.2671 | 91.7514 | 89.7378 | 0.9838 | 2000 | 80000000 | 80000 | 1.00x |
| 1000 | 10000 | partial selection | 34.8660 | 33.6745 | 35.5411 | 34.6785 | 0.5594 | 1000 | 40000000 | 40000 | 2.58x |

- **5,000–10,000 samples (the cap):** 1.45–2.60× faster. The 1.45× is the
  one-column, 5,000-sample row. The 100- and 1,000-column rows are 2.42–2.60×.
  Every column of a corpus with 10,000 or more records reaches the cap.
- **1,000 samples:** 1.14× for one column, about 1.8× for 100 and 1,000 columns.
- **100 samples:** 15–28% slower, about 0.1–0.2 µs per column, or about 0.1 ms
  over 1,000 columns. This is the only size where the new code is slower.
- **Memory:** at 5,000 samples and above, half the allocations and half the peak
  live bytes, because the stable sort's merge buffer is gone. At 100 and 1,000
  samples the counts are the same.

## Results 2: the enclosing workload

`observation_statistics_bench`: 15 repeats per arm, two alternating runs per
tree (base `8acebaa`, head this branch). Uncached generate scans the corpus and
writes the cache. Warm ensure reuses an existing cache. Times are median ms per
pass, and stddev is ms per pass. Allocations and peak live bytes are per pass,
and they are identical in both runs of each arm. Digest equal means the base and
head FNV-1a digests match.

### uncached generate

| inputs | records | base median ms (run 1 / run 2) | head median ms (run 1 / run 2) | base stddev ms (run 1 / run 2) | head stddev ms (run 1 / run 2) | allocations base→head | peak live bytes base→head | digest equal |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 1000 | 0.090 / 0.087 | 0.076 / 0.075 | 0.020 / 0.012 | 0.016 / 0.010 | 2086→2086 | 16846→16846 | yes |
| 1 | 5000 | 0.367 / 0.356 | 0.307 / 0.308 | 0.025 / 0.044 | 0.011 / 0.007 | 10094→10092 | 106304→86304 | yes |
| 1 | 10000 | 0.698 / 0.694 | 0.659 / 0.654 | 0.046 / 0.035 | 0.024 / 0.030 | 20096→20094 | 211840→171840 | yes |
| 1 | 20000 | 1.153 / 1.349 | 1.288 / 1.286 | 0.031 / 0.030 | 0.038 / 0.040 | 40097→40095 | 211840→171840 | yes |
| 100 | 1000 | 1.445 / 1.826 | 1.177 / 1.282 | 0.056 / 0.101 | 0.092 / 0.074 | 3083→3083 | 576978→576978 | yes |
| 100 | 5000 | 9.099 / 9.333 | 5.534 / 6.391 | 0.512 / 0.644 | 0.472 / 0.595 | 11486→11385 | 3472850→3472850 | yes |
| 100 | 10000 | 18.010 / 18.449 | 10.725 / 12.095 | 1.251 / 1.675 | 0.882 / 1.003 | 21587→21486 | 6782418→6782418 | yes |
| 100 | 20000 | 25.745 / 26.724 | 18.946 / 19.174 | 1.448 / 1.637 | 1.054 / 1.252 | 41587→41486 | 6782418→6782418 | yes |
| 1000 | 1000 | 17.079 / 18.529 | 13.837 / 14.298 | 1.418 / 1.204 | 0.761 / 1.019 | 12086→12086 | 5465290→5465290 | yes |
| 1000 | 5000 | 93.480 / 99.304 | 63.304 / 66.671 | 3.409 / 4.088 | 3.101 / 1.868 | 24090→23089 | 34165962→34165962 | yes |
| 1000 | 10000 | 200.389 / 201.399 | 130.845 / 139.279 | 5.610 / 6.287 | 5.485 / 5.455 | 35091→34090 | 66966730→66966730 | yes |
| 1000 | 20000 | 303.445 / 300.829 | 234.438 / 233.671 | 6.951 / 10.005 | 8.833 / 7.812 | 55091→54090 | 66966730→66966730 | yes |

### warm ensure

| inputs | records | base median ms (run 1 / run 2) | head median ms (run 1 / run 2) | base stddev ms (run 1 / run 2) | head stddev ms (run 1 / run 2) | allocations base→head | peak live bytes base→head | digest equal |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 1000 | 0.009 / 0.008 | 0.008 / 0.008 | 0.003 / 0.004 | 0.004 / 0.003 | 26→26 | 3082→3082 | yes |
| 1 | 5000 | 0.008 / 0.007 | 0.008 / 0.008 | 0.001 / 0.001 | 0.001 / 0.000 | 26→26 | 3086→3086 | yes |
| 1 | 10000 | 0.008 / 0.008 | 0.009 / 0.008 | 0.001 / 0.001 | 0.001 / 0.001 | 26→26 | 3087→3087 | yes |
| 1 | 20000 | 0.008 / 0.009 | 0.010 / 0.009 | 0.001 / 0.002 | 0.001 / 0.003 | 26→26 | 3086→3086 | yes |
| 100 | 1000 | 0.085 / 0.105 | 0.097 / 0.105 | 0.002 / 0.004 | 0.004 / 0.005 | 36→36 | 93074→93074 | yes |
| 100 | 5000 | 0.111 / 0.116 | 0.105 / 0.121 | 0.010 / 0.017 | 0.014 / 0.013 | 36→36 | 93174→93174 | yes |
| 100 | 10000 | 0.117 / 0.115 | 0.108 / 0.126 | 0.014 / 0.019 | 0.016 / 0.014 | 36→36 | 93404→93404 | yes |
| 100 | 20000 | 0.131 / 0.125 | 0.120 / 0.127 | 0.017 / 0.021 | 0.015 / 0.012 | 36→36 | 93413→93413 | yes |
| 1000 | 1000 | 0.866 / 0.948 | 0.925 / 1.005 | 0.112 / 0.107 | 0.084 / 0.081 | 42→42 | 871937→871937 | yes |
| 1000 | 5000 | 0.978 / 0.969 | 0.972 / 1.074 | 0.070 / 0.088 | 0.096 / 0.075 | 42→42 | 873409→873409 | yes |
| 1000 | 10000 | 1.011 / 0.997 | 1.048 / 1.091 | 0.062 / 0.087 | 0.061 / 0.109 | 42→42 | 875811→875811 | yes |
| 1000 | 20000 | 1.015 / 1.012 | 1.099 / 1.070 | 0.105 / 0.074 | 0.098 / 0.086 | 42→42 | 876331→876331 | yes |


- **Digests:** every digest matched, base against head, in both runs.
- **Uncached generate, 1,000 inputs:** drops by 31–35% at 5,000–10,000 records
  and by 22–23% at 20,000 records.
- **Uncached generate, 100 inputs:** drops by 18–40% at every record count.
- **Uncached generate, 1 input:** drops by 6–16% at 1,000–10,000 records. At
  20,000 records the two runs disagree (head is 12% slower in run 1 and 5%
  faster in run 2). The base arm also varies by 17% between its own runs, so
  that row is noise.
- **Warm ensure:** does not call `finish`, and allocations and peak bytes are
  identical. The 1-input medians are at the timer's resolution. At 100 inputs
  the deltas go both ways, from −8% to +14%. At 1,000 inputs head is higher in
  7 of 8 pairs (−1% to +11%), about one stddev of the run. The change does not
  touch that path, so this is most likely host noise, but it is not proven.

## Verdict

Retained. There is a reproducible benefit at the capped, representative sample
sizes and no material regression. The 100-sample case is the only slower one in
the quantile step, and it is noted above.
