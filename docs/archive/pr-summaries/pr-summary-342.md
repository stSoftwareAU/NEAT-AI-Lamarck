## Summary

`pick_influential` (`lamarck/src/weight_bench/objective.rs`) now picks the `d` most sensitive synapses with partial selection (`select_nth_unstable_by`) instead of fully sorting every sensitivity. It then sorts only the chosen indices. The ordering key (value descending by `total_cmp`, then index ascending) is strict because indices are unique. The chosen set, the lower-index tie priority and the ascending output are therefore identical to the old full sort.

Partial-selection candidates for the CMA-ES top-mu ranking (`weight_bench/cmaes.rs`) and the strategy-allocation coldest remainder (`strategy_allocation.rs::reserved_slots`) were measured against the existing code and rejected. Their production code is unchanged. Closes #342.

## Spec

### Intent and Rationale

- `pick_influential` needs only the top `d` sensitivities, so an `n log n` sort of all `n` is wasted work. Selection costs about linear time.
- The issue asked for each site to be measured independently and kept only on a reproducible benefit. The two rejected candidates therefore live in example support code with their differential tests and benchmark rows, and the evidence records why they lost.

### Essential Design Decisions

- **`pick_influential` is retained.** Per call it is 1.9–28.7× faster from n = 100 to 100,000. From n = 1,000 it makes one allocation fewer and uses 0.50–0.75 of the legacy peak live bytes. The enclosing sensitivity scan does not move measurably: ranking is at most 0.0344% of scan plus rank time.
- **CMA-ES top-mu is rejected.** At realistic lambda (12, 15 and 17, for dimensions 20, 40 and 100) the candidate runs at 0.74×, 0.83× and 1.17× the speed of the stable sort, and adds three allocations. It wins only at lambda ≥ 1,000, which `weight_bench` (dimensions 20–100) never reaches. Ranking is at most 0.04% of a full `cma_es` run.
- **The strategy coldest remainder is rejected.** At the production nine arms the candidate is 1.00× (and 1.01× on a small budget). It wins only at 1,000 or more arms.
- **Full rankings stay intact where later stages consume every entry.** That includes `apportion` and the graft combination code; the diff touches no other ranking. Like the old code, `pick_influential` caps `d` at `changes.len()`. The `select_influential` errors for d = 0 and d > n are unchanged.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@8acebaa52616 — since 2026-12-17T23:22:11Z (issue opened). Classification: **actionable**. The worker could not resolve the bare paths in the issue. The real paths are `lamarck/src/weight_bench/cmaes.rs` and `lamarck/src/strategy_allocation.rs`, and `Develop` is at the issue-time head `8acebaa`, so no commit since the issue was opened touches them.
- Timings come from a shared aarch64 container (9 vCPUs, 15 GiB RAM, rustc 1.99.1) that runs other work in parallel. They are indicative only, and no timing threshold is in CI.

## Evidence

The full tables are in `docs/ranking-selection.md`. To reproduce, run `cargo run --release --example ranking_selection_bench -- 15` from `lamarck/`. The release profile is `opt-level=3`, fat LTO and `codegen-units=1`. Each case asserts that the legacy and new outputs are identical before it is timed. After a warm-up, the legacy and new arms run interleaved for 15 repeats. A counting global allocator reports allocations and peak live bytes per call.

Affected operations (median ms of 15 repeats; stddev in parentheses):

| case | legacy | new | speed-up | allocs / peak bytes (legacy → new) |
|---|---:|---:|---:|---|
| pick n=144 d=20 (built problem) | 0.00106 (0.00005) | 0.00026 (0.00001) | 4.04× | 2 / 2,464 → unchanged |
| pick n=1,000 d=100 | 0.01011 (0.00027) | 0.00133 (0.00005) | 7.62× | 3 / 32,000 → 2 / 16,800 |
| pick n=10,000 d=100 | 0.15190 (0.00397) | 0.01442 (0.00053) | 10.53× | 3 / 320,000 → 2 / 160,800 |
| pick n=100,000 d=100 | 2.11611 (0.08160) | 0.18706 (0.01055) | 11.31× | 3 / 3,200,000 → 2 / 1,600,800 |
| CMA top-mu λ=12 (dim 20), candidate | 0.00009 (0.00007) | 0.00013 (0.00008) | 0.74× | 0 / 0 → 3 / 288 |
| CMA top-mu λ=15 (dim 40), candidate | 0.00032 (0.00005) | 0.00039 (0.00005) | 0.83× | 0 / 0 → 3 / 360 |
| CMA top-mu λ=100,000 (stress), candidate | 5.47533 (0.28940) | 1.38646 (0.10739) | 3.95× | 1 / 3.2 MB → 3 / 2.4 MB |
| coldest, 9 arms (production), candidate | 0.00003 | 0.00003 | 1.00× | 2 / 144 → unchanged |
| coldest, 100,000 arms (stress), candidate | 2.13506 (0.07076) | 0.18192 (0.00859) | 11.74× | 3 / 2.4 MB → 2 / 1.6 MB |

Enclosing workloads, each timed separately from its ranking step:

- `scan_sensitivities`, 144 synapses and 145 evaluations, 15 repeats: 4.56 ms median (stddev 0.015 ms). Ranking takes 0.0344% (legacy) and 0.0115% (new).
- `scan_sensitivities`, 3,400 synapses and 3 repeats: 1,689.3 ms median (stddev 4.0 ms). Ranking takes 0.0032% (legacy) and 0.0004% (new).
- `cma_es` at dimension 20, budget 600, 49 generations, 5 repeats: 23.24 ms median (stddev 0.026 ms). The legacy ranking takes 0.015% of that.
- `cma_es` at dimension 40, budget 1,200, 79 generations, 5 repeats: 80.29 ms median (stddev 1.32 ms). The legacy ranking takes 0.011% of that.
- `StrategyLedger::allocate` with 9 arms, budget 100: 0.00046 ms per call.

```mermaid
flowchart LR
    S[sensitivities n] --> P["pair (index, value)"]
    P --> Q{"d < n?"}
    Q -- yes --> SEL["select_nth_unstable_by(d-1)<br/>value desc, index asc"]
    Q -- no --> T[take all]
    SEL --> T2["first d indices"]
    T --> O[sort indices ascending]
    T2 --> O
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Add deterministic Rust differential tests against the pre-change implementation kept in test or benchmark code. Check d=0, d>=n, all equal and nearly equal sensitivities, signed zeros, ties at mu, empty remainders, flat axes and uneven trial counts. Compare exact indices, evaluation counts, reserve allocation, RNG progression, weighted updates, losses and final scores over multiple seeded iterations. Compare complete ordered results and errors exactly, including floating-point bit patterns wherever applicable. Use fixed seeds and identical inputs, worker counts and backend. Run the existing suite. — evidence: `lamarck/tests/ranking_selection.rs` (5 tests), `lamarck/examples/support/legacy_rankings.rs`, and `./quality.sh` passed on the head — reviewer: met — reason: the reviewer noted the existing-suite run was not recorded. The full `./quality.sh` (the whole `cargo test` workspace) ran on the head and passed, as recorded in the Test Plan.
- **met** — Add a reproducible release-mode Rust benchmark using synthetic fixtures. Sweep 100 to 100K sensitivities and varying d. Include realistic small CMA-ES populations and arm counts as well as large stress cases. Measure the full sensitivity scan separately from ranking. Report the command, hardware, toolchain, repeated before/after timings with variability, allocations and peak memory. Measure the affected operation and its enclosing workload separately. Keep wall-clock thresholds out of CI. — evidence: `lamarck/examples/ranking_selection_bench.rs`, `docs/ranking-selection.md`. The bench now prints the standard deviation of the enclosing scan and full `cma_es` runs as well as the ranking microbenchmarks, and the doc and the Evidence section report them — reviewer: met
- **met** — Include the evidence in the PR. Only retain changes with a reproducible benefit and no material regression on representative workloads. If the experiment loses, record the result and keep existing behaviour. Keep the change in Rust and preserve existing public contracts. — evidence: this summary's Evidence section and `docs/ranking-selection.md`. Only `pick_influential` changed; `cmaes.rs` and `strategy_allocation.rs` are untouched, and the signature and doc contract are unchanged. — reviewer: met
- **unrequested** — the `CHANGELOG.md` entry under `[Unreleased]` → `### Changed` — reviewer: unrequested — reason: `CONTRIBUTING.md` requires a changelog entry for a change under `lamarck/src/`.
- **unrequested** — the counting global allocator in the bench, and the `candidate_*` functions in `lamarck/examples/support/legacy_rankings.rs` — reviewer: unrequested — reason: these are the measurement the issue asks for (allocations, peak memory, and each site measured independently). They live only in example and test code.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — The repo has no `CODING-STANDARDS.md`. The review used `CONTRIBUTING.md` and the README "Build and quality gate" section, and found no rule marked review-only. It checked:
  - the CHANGELOG placement under `[Unreleased]`;
  - that no build mechanics were added to `CONTRIBUTING.md`;
  - that every file and test the docs name exists;
  - the correctness of `pick_influential` (the `d` cap, the early return at `d == 0`, and the strict order);
  - that the `select_influential` error text is unchanged;
  - that no workflow, secret or shared-script change is present;
  - the `SAFETY` comment on the counting allocator.

  No existing test was edited.
- **optional (addressed in this diff)** — `docs/ranking-selection.md` cited an uncommitted `/tmp` results file. It now cites the reproduce command instead.
- **optional (not taken)** — the review suggested bumping `lamarck/Cargo.toml` locally. The `version-increment.yml` workflow bumps it for `lamarck/src/**` changes, as `CONTRIBUTING.md` documents.

## Test Plan

- Added `lamarck/tests/ranking_selection.rs`:
  - `pick_influential_matches_the_full_sort` compares production against legacy. It covers n ∈ {0, 1, 2, 3, 7, 100, 144, 1,000, 100,000}, with d from 0 to past n. Shapes: uniform, all equal, nearly equal (`next_up`/`next_down`), signed zeros only, signed zeros mixed with positives, heavy duplicates, and NaN/inf. Three fixed seeds.
  - `pick_influential_literal_cases` asserts literal expectations: lower-index ties at the cut, d = 0, d > n, and +0 ranked above −0.
  - `flat_axes_and_built_problems_match_the_pre_change_pick` checks built problems against the legacy pick: chosen indices, evaluation counts and plateau (flat-axis) counts. It also checks the `select_influential` error text for d = 0 and d > n.
  - `cma_top_mu_candidate_matches_the_stable_sort_over_seeded_generations` runs 20 seeded generations at several lambda values, with ties at mu and ±0 losses. It compares the selected losses and steps, the weighted update, the mean, the RNG's next draw and the best loss, all by bits.
  - `reserved_slots_candidate_matches_the_legacy_sort` covers uneven, equal, ±0 and duplicate trial counts, empty remainders, zero arms, and invalid floors, plus one literal case.
- These are equivalence tests, so they would also pass on the base code. They pin that the output is unchanged; they do not reproduce a defect.
- `cargo test -p neat_ai_lamarck --test ranking_selection`: 5 passed. `--test weight_bench`: 35 passed and 1 ignored (an existing `#[ignore]`). `--lib weight_bench`: 20 passed.
- `./quality.sh < /dev/null` passed on the code head `29b5a82` (exit 0, "All quality checks passed!"). It ran cargo-deny, fmt, clippy `-D warnings`, the whole `cargo test` workspace and `cargo doc -D warnings`. The only later change is a two-sentence doc wording fix, which passed markdownlint.
- The benchmark prints timings only and asserts nothing about time. The scan and full `cma_es` rows were re-run after the bench was changed to print their standard deviations; the host was slower on that re-run, so they are not directly comparable with the per-call rows.

Not done or not checked: the timings come from one shared host, and a quiet-machine rerun was not done. The CMA-ES differential test drives a test-local generation loop rather than production `cma_es`, because `cma_es` is unchanged.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
