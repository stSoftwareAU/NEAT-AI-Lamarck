## Summary

Everything for #266 that can be built in this repository was already merged on
Develop (PRs #274, #282, #283, #293, #294, #295). The one remaining step is the
representative run on a private production creature and corpus. This run
searched the host for such a pair again and found none. It then ran the
representative command end to end on a throwaway corpus to check it works. That
check found a defect, which this PR fixes:

- A corpus manifest whose dimensions exceed the creature's synapse count ran
  every arm for each dimension listed before the first oversized one, then
  stopped there and wrote nothing.
- `run_manifest` now checks every manifest dimension against the creature's
  synapse count right after it loads the corpus. If any do not fit, it refuses
  before any problem is built and names each one, for example
  `manifest dimensions [40, 100] exceed the creature's 36 synapses`.

The search result and the plumbing run are recorded in
`docs/weight-optimiser-routing.md`. The representative run on private data is still not done; it is an owner step
outside this public repository, and no optimisation benefit is claimed.

## Spec

### Intent and Rationale

- The representative run uses the predeclared D=20/40/100 manifest. Before this fix, a production creature with fewer than 100 synapses would spend the full D=20 (and maybe D=40) compute on a real corpus, then fail with no output. Refusing up front protects that private run.
- `BenchError::InvalidConfig` is documented as "A configuration was rejected before any work ran". In this case the error came after the work had run, so the fix brings the behaviour in line with that contract.

### Essential Design Decisions

- One owner for the rule: `suite::check_dimensions_fit`. `problem_from_corpus` calls it for its single dimension, so `--serve-reference` keeps its exact message (`dimension 40 exceeds the creature's 36 synapses`). `validation_phase` calls it once with every manifest dimension.
- The `--landscape` diagnosis is unchanged. By design it records a problem it cannot build as a failed row instead of stopping, and the routing doc now says so.
- No default, interface or committed evidence changes. Synthetic manifests have no corpus, so they never reach the new check.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@14670cc3ffc4 — since 2026-11-13T19:12:58Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable** (remaining scope: the representative run).
- On 4 December 2026, searches of `~/auto-issue-work`, `/workspace` and the rest of the root filesystem found no production creature/corpus pair. They found only the GRQ and NEAT-AI test creatures, a 16 KB GRQ training fixture, and no `.bin` corpus over 100 KB.
- The issue says private corpora and results stay private, so the representative campaign cannot run inside or be committed to this public checkout. Owner step: run `weight_router_bench OUT_DIR --creature FILE --training-data DIR --production-refine`, plus the AMM `--compare-reference` step, on a frozen private model/corpus pair, as the routing doc's How to run and Controls sections describe.

## Evidence

Backend/CLI only; no UI file touched.

```mermaid
flowchart LR
    L[load corpus] --> C{"every manifest dimension<br/>≤ creature synapses?"}
    C -- no --> E["InvalidConfig naming every offender<br/>(nothing built, no arm run)"]
    C -- yes --> F[fingerprint] --> P[build problems + run arms]
```

- **Plumbing run of the representative command** at Develop `14670cc` (crate 0.1.58, release build, not committed). It used a throwaway, non-representative creature (8 inputs, 16 tanh hidden neurons, 144 synapses) and 1,200 generated records, with `--screening-records 128 --held-out-records 256 --max-records 1200 --production-refine`. It printed `runs 324/324 completed (0 failed); 813208 evaluations` and `66922 record passes, 66814 of them network passes`, exit 0, 111 s wall clock on a shared host (indicative only).
- **Defect observed:** the same command on a 36-synapse creature scanned and ran the D=20 problems, then printed `weight_router_bench: invalid configuration: dimension 40 exceeds the creature's 36 synapses`, exited 1 and wrote no output directory.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Do not claim success before representative runs. — evidence: `docs/weight-optimiser-routing.md` (Status: "representative run ... has not been made", "the reported margins do not establish superiority"; Findings 1, 5, 6 framed as synthetic hypotheses or negatives; Controls: representative coverage "0 runs"; the 4 December plumbing check "is not evidence and its outputs are not committed"); this summary claims no optimisation benefit — reviewer: met
- **met** — Test plateaus/kinks and activation families, then full/held-out confirmation. — evidence: families `Family::{Tanh, Relu, HardTanh, SaturatedHardTanh}` in `lamarck/src/weight_bench/suite.rs`; two-sided axis classifier in `lamarck/src/weight_bench/landscape.rs`; `lamarck/tests/weight_bench_landscape.rs::tanh_axes_are_smooth_and_relu_and_hard_tanh_axes_kink`, `::classify_axis_on_hand_values`, `::diagnosis_finds_the_saturated_plateau`, `::saturated_hard_tanh_has_flat_axes_only_beyond_its_live_synapses`, `::committed_landscape_evidence_is_reproduced_and_shows_the_saturated_plateau`, `::saturated_family_runs_through_the_manifest_with_confirmation`; `lamarck/tests/weight_bench.rs::plateau_free_axes_count_only_the_flat_synapses_chosen`, `::confirmation_losses_are_measured_at_the_arms_best_point`; `lamarck/tests/weight_bench_reference.rs::committed_saturated_amm_evidence_is_reproduced_and_amm_loses_every_cell`; routing doc Findings 4–5 report full-window and held-out values per cell — reviewer: met (the plateau family and two-sided diagnosis were added after the predeclared run, as the doc states; the representative-data run is the separate owner step under Not done)

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The repository has no `CODING-STANDARDS.md`. As earlier summaries did, the reviewer used `CONTRIBUTING.md`, the README quality-gate section and the project's standing rules.

- **violation** — `CONTRIBUTING.md` › Version bumping: a change to `lamarck/src/` must bump the patch version in `lamarck/Cargo.toml` — evidence: `lamarck/Cargo.toml:3` is still `0.1.58` while `lamarck/src/weight_bench/suite.rs` and `experiment.rs` change — reason: not fixed in this diff. `scripts/bump-lamarck-version.sh --check` reports `WOULD bump 0.1.58 -> 0.1.59`, which the PR's version-increment workflow applies.
- **clean** — CHANGELOG entry under `[Unreleased]` › Fixed, with the quoted message matching the code; the routing doc matches the code (the check runs after the corpus loads and before any problem is built; `--landscape` records a failed row); fail-loudly (`InvalidConfig` naming every offender, with one owner for the rule); tests drive the public `run_manifest` on a real fixture, with positive, negative and boundary cases; Australian English and codespell are clean; `cargo fmt --check` passes; scope is small with no default changes. Minor wording note from the reviewer: "every smaller dimension" in the CHANGELOG would be exact as "every earlier dimension" (manifest order, not size).

## Test Plan

- Added `lamarck/tests/weight_bench.rs::corpus_run_refuses_every_oversized_dimension_before_any_arm_runs`. It uses the existing 36-synapse corpus fixture, and first asserts that the fixture has 36 synapses as a positive control. Then:
  - Dimensions `[20, 40, 100]` must give exactly `InvalidConfig("manifest dimensions [40, 100] exceed the creature's 36 synapses")`.
  - Dimensions `[20, 40]` must give exactly `InvalidConfig("dimension 40 exceeds the creature's 36 synapses")`.
  - The allowed boundary `[20, 36]` must run with 0 failed runs and full coverage.
- **Red before the fix:** the multi-offender assertion failed with `left: InvalidConfig("dimension 40 exceeds the creature's 36 synapses")`, which shows the run had reached D=40 problem-building after running D=20. It passes after the fix.
- No existing test was edited. The existing corpus and serve-reference tests pass unchanged, so the single-dimension message is preserved.
- On the final code commit: `./quality.sh < /dev/null` exited 0 with "All quality checks passed!" (1032 tests passed, 0 failed), including `cargo fmt --check` and `cargo clippy --all-targets`.

- Criteria evidence re-run in this pass (`cargo test --release --test weight_bench_landscape --test weight_bench -- <names>` with stdin from `/dev/null`): the six `weight_bench_landscape.rs` tests and the two `weight_bench.rs` tests named under Acceptance Criteria passed, as did `corpus_run_refuses_every_oversized_dimension_before_any_arm_runs` (6 and 3 passed, 0 failed). `weight_bench_reference.rs::committed_saturated_amm_evidence_is_reproduced_and_amm_loses_every_cell` was not re-run in this pass. This pass changed no code.

## Not done

- The representative run on a private production creature and corpus, for any arm (owner step above).
- `lamarck/Cargo.toml` patch bump (left to the version-increment workflow; see Standards Review).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
