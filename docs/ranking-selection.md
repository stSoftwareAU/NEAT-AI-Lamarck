# Ranking selection: partial selection versus full sorts (issue #342)

Issue #342 benchmarks partial selection (`select_nth_unstable_by`) against the
full sorts that rank sensitivities, CMA-ES samples and strategy trial counts.
Only `pick_influential` in `lamarck/src/weight_bench/objective.rs` changes; it
now selects the top `d` synapses by partial selection and sorts only those
indices. The two other candidates were measured in
`lamarck/examples/support/legacy_rankings.rs` and rejected, so their production
code is unchanged.

## Decision

- **`pick_influential` is retained.** It is 1.9–28.7× faster per call at every
  measured n from 100 to 100,000. From n = 1,000 it makes one allocation fewer
  (3 → 2), and its peak live bytes are 0.50–0.75 of the legacy figure (about
  half at small d). Output is identical to the pre-change full sort.
- **The enclosing sensitivity scan is unchanged in practice.** Ranking is at
  most 0.0344% of scan plus rank time at dimension 40 (0.0032% for the wide
  64×200×16 creature), so the scan timing does not move measurably.
- **CMA-ES top-mu candidate rejected.** At realistic lambda 12, 15 and 17 it is
  0.74×, 0.83× and 1.17× the legacy stable sort, and it adds three allocations
  per call where the legacy path has none. It wins only at stress lambda of
  1,000 or more (1.66×–3.95×). The weight-optimiser benchmark (`weight_bench`,
  whose dimensions are 20–100) never reaches those sizes, because
  lambda = 4 + ⌊3 ln n⌋ stays at 17 or below for n ≤ 100. Ranking is at most
  0.04% of a full `cma_es` run (0.0154% and 0.0113% measured).
- **Strategy coldest-remainder candidate rejected.** At the production 9 arms it
  is 1.00× and 1.01× (the small-budget case), with equal allocations. It wins
  only at stress arm counts of 1,000 or more (5.41× at 1,000 arms, 11.74× at
  100,000 arms).

## Correctness

The differential tests are in `lamarck/tests/ranking_selection.rs`. Each
compares the new code against the legacy implementation in
`lamarck/examples/support/legacy_rankings.rs`.

- `pick_influential_matches_the_full_sort` compares `pick_influential` with the
  legacy full sort for n ∈ {0, 1, 2, 3, 7, 100, 144, 1,000, 100,000}, three
  seeds and seven input shapes: uniform signed, all equal, nearly equal, signed
  zeros only, signed zeros mixed with positives, heavy duplicates, and
  non-finite entries. Cut points run from 0 up to and beyond n.
- `pick_influential_literal_cases` checks seven hand-written cases: ties, d = 0,
  d > n, signed zeros, a NaN, and an empty input.
- `flat_axes_and_built_problems_match_the_pre_change_pick` builds Tanh and
  SaturatedHardTanh problems at dimensions 20, 40 and 100 with seeds 1–3. It
  checks that the pick equals the legacy pick and the built `synapse_indices`,
  that the evaluation count and plateau-free axis count are unchanged, and that
  d = 0 and d = n + 1 are still rejected with the same message.
- `cma_top_mu_candidate_matches_the_stable_sort_over_seeded_generations` runs 20
  seeded generations for λ ∈ {6, 10, 12, 17, 24, 100}, μ ∈ {λ/2, 0, 1, λ} and
  seeds 1–3. It requires bit-identical top-mu losses and samples, weighted
  step, mean and RNG state. It also asserts that the fixture hit a tie at the
  cut and produced a zero loss.
- `reserved_slots_candidate_matches_the_legacy_sort` checks two literal cases,
  then a grid of arms, budget and floor (including NaN and negative floors)
  across four kinds of trial values.

## Reproduce

From `lamarck/`:

```sh
cargo run --release --example ranking_selection_bench -- 15
cargo test --test ranking_selection
```

The enclosing-workload rows (the scan tables and the CMA-ES run table, with
their standard deviations) come from a later re-run of the same command that
added the scan and run variability to the output. The host was slower on that
re-run, so those rows are not directly comparable with the per-call tables
from the earlier run. Each share uses the legacy ranking median from its own
run. The bench takes the number of repeats as its argument. The wide-creature scan
ran 3 repeats and the CMA-ES runs 5, as printed in the output.

## Environment

- Shared aarch64 container, 9 vCPUs, 15 GiB RAM.
- rustc 1.99.1, release profile with opt-level 3, fat LTO and codegen-units 1.
- The host is shared and runs parallel work, so timings are indicative only.
  CI has no timing assertions.

## Results

Source: output of `cargo run --release --example ranking_selection_bench -- 15`,
run from `lamarck/`.
Times are medians in milliseconds with the standard deviation in brackets.
Allocation and peak-byte columns show legacy → new.

### pick_influential (production head versus legacy full sort)

| n | d | Legacy median ms (sd) | New median ms (sd) | Speed-up | Allocations | Peak live bytes |
|---|---|-----------------------|--------------------|----------|-------------|-----------------|
| 100 | 1 | 0.00074 (0.00003) | 0.00011 (0.00000) | 7.04× | 2 → 2 | 1608 → 1608 |
| 100 | 10 | 0.00076 (0.00001) | 0.00022 (0.00000) | 3.40× | 2 → 2 | 1680 → 1680 |
| 100 | 20 | 0.00075 (0.00002) | 0.00019 (0.00001) | 3.95× | 2 → 2 | 1760 → 1760 |
| 100 | 50 | 0.00088 (0.00001) | 0.00032 (0.00001) | 2.71× | 2 → 2 | 2000 → 2000 |
| 100 | 100 | 0.00105 (0.00003) | 0.00008 (0.00000) | 12.99× | 2 → 2 | 2400 → 2400 |
| 144 | 1 | 0.00104 (0.00002) | 0.00016 (0.00000) | 6.61× | 2 → 2 | 2312 → 2312 |
| 144 | 14 | 0.00104 (0.00003) | 0.00024 (0.00001) | 4.37× | 2 → 2 | 2416 → 2416 |
| 144 | 20 | 0.00106 (0.00005) | 0.00026 (0.00001) | 4.04× | 2 → 2 | 2464 → 2464 |
| 144 | 72 | 0.00131 (0.00004) | 0.00051 (0.00001) | 2.55× | 2 → 2 | 2880 → 2880 |
| 144 | 100 | 0.00131 (0.00006) | 0.00068 (0.00003) | 1.93× | 2 → 2 | 3104 → 3104 |
| 144 | 144 | 0.00145 (0.00005) | 0.00012 (0.00000) | 12.25× | 2 → 2 | 3456 → 3456 |
| 1,000 | 1 | 0.00996 (0.00026) | 0.00086 (0.00002) | 11.62× | 3 → 2 | 32000 → 16008 |
| 1,000 | 20 | 0.01009 (0.00029) | 0.00110 (0.00004) | 9.18× | 3 → 2 | 32000 → 16160 |
| 1,000 | 100 | 0.01011 (0.00027) | 0.00133 (0.00005) | 7.62× | 3 → 2 | 32000 → 16800 |
| 1,000 | 500 | 0.01134 (0.00023) | 0.00348 (0.00007) | 3.26× | 3 → 2 | 32000 → 20000 |
| 1,000 | 1000 | 0.01465 (0.00046) | 0.00064 (0.00002) | 22.94× | 3 → 2 | 32000 → 24000 |
| 10,000 | 1 | 0.14803 (0.00351) | 0.01006 (0.00041) | 14.71× | 3 → 2 | 320000 → 160008 |
| 10,000 | 20 | 0.14696 (0.00734) | 0.01408 (0.00076) | 10.44× | 3 → 2 | 320000 → 160160 |
| 10,000 | 100 | 0.15190 (0.00397) | 0.01442 (0.00053) | 10.53× | 3 → 2 | 320000 → 160800 |
| 10,000 | 1000 | 0.14997 (0.00562) | 0.01865 (0.00071) | 8.04× | 3 → 2 | 320000 → 168000 |
| 10,000 | 5000 | 0.17072 (0.00546) | 0.04400 (0.00130) | 3.88× | 3 → 2 | 320000 → 200000 |
| 10,000 | 10000 | 0.21512 (0.00447) | 0.00749 (0.00017) | 28.71× | 3 → 2 | 320000 → 240000 |
| 100,000 | 1 | 2.27689 (0.06113) | 0.11809 (0.00874) | 19.28× | 3 → 2 | 3200000 → 1600008 |
| 100,000 | 20 | 2.09583 (0.10032) | 0.18233 (0.01613) | 11.49× | 3 → 2 | 3200000 → 1600160 |
| 100,000 | 100 | 2.11611 (0.08160) | 0.18706 (0.01055) | 11.31× | 3 → 2 | 3200000 → 1600800 |
| 100,000 | 10000 | 2.23239 (0.10774) | 0.26819 (0.01099) | 8.32× | 3 → 2 | 3200000 → 1680000 |
| 100,000 | 50000 | 2.47519 (0.08104) | 0.61323 (0.02316) | 4.04× | 3 → 2 | 3200000 → 2000000 |
| 100,000 | 100000 | 3.14574 (0.09736) | 0.12723 (0.00679) | 24.72× | 3 → 2 | 3200000 → 2400000 |

### Enclosing sensitivity scan

Per-call ranking cost, then the share of scan plus rank time spent ranking
(15 repeats for the dimension-40 case, 3 for the wide case).

| Case | Synapses | d | Legacy median ms (sd) | New median ms (sd) | Speed-up | Allocations | Peak live bytes |
|------|----------|---|-----------------------|--------------------|----------|-------------|-----------------|
| dimension40 | 144 | 40 | 0.00157 (0.00000) | 0.00052 (0.00000) | 3.00× | 2 → 2 | 2624 → 2624 |
| wide-64x200x16 | 3400 | 100 | 0.05432 (0.00003) | 0.00692 (0.00000) | 7.85× | 3 → 2 | 108800 → 55200 |

| Scan | Synapses | Evaluations | Repeats | Scan median ms (sd) | Legacy rank share | New rank share |
|------|----------|-------------|---------|---------------------|-------------------|----------------|
| dimension40 | 144 | 145 | 15 | 4.5591 (0.0150) | 0.0344% | 0.0115% |
| wide-64x200x16 | 3400 | 3401 | 3 | 1689.3470 (4.0074) | 0.0032% | 0.0004% |

### CMA-ES top-mu (candidate, rejected)

| Case | Dim | λ | μ | y length | Legacy median ms (sd) | New median ms (sd) | Speed-up | Allocations | Peak live bytes |
|------|-----|---|---|----------|-----------------------|--------------------|----------|-------------|-----------------|
| realistic | 20 | 12 | 6 | 20 | 0.00009 (0.00007) | 0.00013 (0.00008) | 0.74× | 0 → 3 | 0 → 288 |
| realistic | 40 | 15 | 7 | 40 | 0.00032 (0.00005) | 0.00039 (0.00005) | 0.83× | 0 → 3 | 0 → 360 |
| realistic | 100 | 17 | 8 | 100 | 0.00046 (0.00009) | 0.00039 (0.00004) | 1.17× | 0 → 3 | 0 → 408 |
| stress | — | 1,000 | 500 | 8 | 0.01313 (0.00088) | 0.00792 (0.00075) | 1.66× | 1 → 3 | 32000 → 24000 |
| stress | — | 10,000 | 5,000 | 8 | 0.32933 (0.02340) | 0.10052 (0.00819) | 3.28× | 1 → 3 | 320000 → 240000 |
| stress | — | 100,000 | 50,000 | 8 | 5.47533 (0.28940) | 1.38646 (0.10739) | 3.95× | 1 → 3 | 3200000 → 2400000 |

CMA-ES runs (rank share is the legacy rank cost as a fraction of the run):

| Dim | Budget | λ | Generations | Repeats | Run median ms (sd) | Legacy rank ms per call | Legacy rank share |
|-----|--------|---|-------------|---------|--------------------|-------------------------|-------------------|
| 20 | 600 | 12 | 49 | 5 | 23.2427 (0.0255) | 0.00007 | 0.0154% |
| 40 | 1200 | 15 | 79 | 5 | 80.2942 (1.3212) | 0.00012 | 0.0113% |

### Strategy coldest remainder (candidate, rejected)

| Case | Arms | Budget | Floor | Legacy median ms (sd) | New median ms (sd) | Speed-up | Allocations | Peak live bytes |
|------|------|--------|-------|-----------------------|--------------------|----------|-------------|-----------------|
| production | 9 | 100 | 0.2 | 0.00003 (0.00000) | 0.00003 (0.00000) | 1.00× | 2 → 2 | 144 → 144 |
| small-budget | 9 | 4 | 0.5 | 0.00004 (0.00000) | 0.00004 (0.00000) | 1.01× | 2 → 2 | 144 → 144 |
| stress | 1,000 | 3,500 | 1.0 | 0.01080 (0.00021) | 0.00200 (0.00004) | 5.41× | 3 → 2 | 24000 → 16000 |
| stress | 100,000 | 350,000 | 1.0 | 2.13506 (0.07076) | 0.18192 (0.00859) | 11.74× | 3 → 2 | 2400000 → 1600000 |

Enclosing `StrategyLedger::allocate` at the production shape (9 arms, budget
100, floor 0.2, 15 repeats): median 0.00046 ms, stddev 0.00041 ms.
