# PR summary — Issue #306

## Summary

This adds an opt-in `--scorer-cohort off|screen|all` flag. It lets Lamarck use the scorer's existing `--cohort` mode (NEAT-AI-scorer #683, v1.1.117) for its near-clone screen and promote batches. Lamarck records which path the scorer actually took on every call. This PR also adds a paired A/B script, a public synthetic fixture generator, and a measured paired comparison of the three arms.

The default stays `off`, and the acceptance rule is the same in every arm. On the synthetic fixture, cohort mode cut scorer milliseconds per scored candidate by 34–43 % with identical acceptances. It did not raise score gain per wall-hour, so no default changes.

Closes #306.

## Spec

### Intent and Rationale

- Lamarck's only scorer invocation (`ExternalScorer` in `lamarck/src/scorer.rs`) ran in directory mode. The scorer already ships a cohort path for exactly these near-clones, so this reuses that flag and adds no new scorer.
- The switch sits at the scorer-invocation layer, under the screen/promote decision. Candidate slots (mirrored, follow-up #219), the failed-candidate cache, the noise-aware promote gate, deadlines and acceptance therefore run the same code in every arm.
- `screen` is the issue's "exact cohort ranking with ordinary paired winner verification" alternative. Cohort mode ranks screen candidates, and promote, Phase-0 and every full-corpus call stay on directory mode.

### Essential Design Decisions

- **`off` is the default.** It spawns the scorer with byte-for-byte today's arguments and inherited stderr.
- **Only an explicit status line counts as hosted.** When cohort mode is requested, Lamarck pipes the scorer's stderr through a reader thread. The thread forwards every line, survives non-UTF-8 lines and keeps the `[cohort]` lines. A call with no `[cohort]` line is `unreported` and logs a warning; it is never counted as hosted.
- **An old scorer fails loudly.** A scorer without `--cohort` exits non-zero, and that is the existing `ScorerError::Process` failure, counted as `failed` in the tally. Lamarck does not silently retry such a call in directory mode.
- **The arm is recorded in the journal.** `--scorer-cohort` is carried in `LamarckConfig::scorer_cohort` and written to the `runHeader` `config` as `scorerCohort` (`off`, `screen` or `all`) on every run, like the other A/B knobs. The mode changes which scorer path produces the recorded scores, so a journal must identify its arm and a replay must be able to select the same path. Journals written before the knob have no `scorerCohort`; they parse as `None` and ran `off`. The README `runHeader` field list names it.
- **Coordination with #305.** Its neutral-prune arm was already removed as a negative result (`docs/neutral-prune-economics.md`). This PR adds no prune or follow-up algorithm.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@739301e01d3d — since 2026-12-07T00:54:49Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- **Scorer contract.** It comes from NEAT-AI-scorer commit c6af5d9 (`rust_scorer/src/cli.rs` cohort branch, `rust_scorer/src/cohort.rs` `COHORT_LOG_PREFIX` and the `CohortStats` display). Hosted calls print `[cohort] hosted N creatures: …`, and unhostable ones print `[cohort] fallback to directory mode: <reason>`. Cohort mode hosts only MSE/RMSE cost and forward-only creatures with no HYPOT/HYPOTv2/MEAN, on CPU, with a union of at most 65 536 nodes.
- **Observed real fallback line.** A recurrent copy of the fixture gave `[cohort] fallback to directory mode: creature 'a' is recurrent (forwardOnly=false)`.
- **Production use needs a scorer upgrade.** No `rust_scorer` is installed on this host. The benchmark used a release build of the scorer at c6af5d9, so a production host needs scorer v1.1.117 or newer before it uses `screen` or `all`.

## Evidence

Backend/CLI change, so no UI. The full write-up is in `docs/scorer-cohort.md`, and the raw evidence is in `docs/evidence/scorer-cohort/` (`ab-table.txt`, six `*-report.json`, `call-cost.txt`).

The paired A/B used `SEEDS="1 2" ARM_SECONDS=75 scripts/run-scorer-cohort-ab.sh` on the `scripts/synthetic-cohort-fixture.py --seed 1` fixture. Timings come from a shared container host and are indicative only.

| seed | arm | experiments | accepts | scorer ms / candidate | hosted / fallback | gain per wall hour |
|------|-----|-------------|---------|-----------------------|-------------------|--------------------|
| 1 | off | 7 | 3 | 18.1 | – | 2.4903e-04 |
| 1 | screen | 8 | 3 | 10.7 | 8 / 0 | 2.4903e-04 |
| 1 | all | 8 | 3 | 10.3 | 17 / 0 | 2.4903e-04 |
| 2 | off | 12 | 3 | 15.3 | – | 1.9519e-04 |
| 2 | screen | 14 | 3 | 9.8 | 14 / 0 | 1.8464e-04 |
| 2 | all | 13 | 3 | 10.2 | 27 / 0 | 1.9519e-04 |

- **Setup cost.** In `scorer_call_cost_bench` with off and all alternating, the fixed cost was 6 ms per call with cohort mode against 6–11 ms without. The marginal cost fell from 18 ms to 10–11 ms per creature.
- **Fallback.** A Lamarck run with `--scorer-cohort all` on a recurrent creature logged `5 requested, 0 hosted, 5 fallback …` with the scorer's reason, plus the never-hosted warning.
- **Verification.** Under `screen`, the winner is verified by the same directory-mode promote call as `off`.

```mermaid
flowchart LR
    S[screen call] --> M{mode screen or all?}
    M -- yes --> C[rust_scorer --cohort]
    M -- no --> D[directory mode]
    C --> T[tally: hosted / fallback / unreported / failed]
    C --> MAP[same stem-keyed map]
    D --> MAP
    MAP --> P[promote decision, unchanged]
    P --> PC{mode all?}
    PC -- yes --> C2[promote call with --cohort]
    PC -- no --> D2[promote call, directory mode]
    C2 --> A[unchanged acceptance rule]
    D2 --> A
```

## Test Plan

- **New unit tests** in `lamarck/src/scorer.rs`. They drive `ExternalScorer` against a stub scorer script whose behaviour mirrors the scorer contract above:
  - `off_never_passes_cohort`, `all_hosted_is_tallied`, `all_fallback_is_tallied_with_reason` and `all_without_cohort_line_is_unreported`.
  - `screen_only_applies_to_subsample_calls`: the subsample call gets `--cohort`, and the full-corpus call does not.
  - `old_scorer_fails_loudly`: a non-zero exit is an error and is counted as `failed`.
  - `non_utf8_stderr_does_not_stop_the_reader`: observed failing with the reader that stopped at invalid UTF-8, and passing after the fix.
  - The hosted-line fixtures (`HOSTED` and `cohort_parser_reads_hosted_line`) give the neuron pair (40 of 120, 0.3333x) and the synapse pair (50 of 200, 0.2500x) different ratios. The tests assert `40.0 / 120.0`, so a parser that read the synapse pair would fail them.
  - `cohort_parser_reads_hosted_line`, `cohort_parser_tolerates_mangled_hosted_tail`, `cohort_parser_ignores_unrelated_lines` and `cohort_mode_parses_from_cli_values`.
- **Run-header test.** `lamarck/src/run.rs::run_header_records_the_scorer_cohort_arm` asserts `"scorerCohort":"off"` for the default config, `"scorerCohort":"screen"` and `"scorerCohort":"all"` for those configs (with a decode round-trip), and that a journal without the field still parses as `None`.
- **Stub lock.** The stub tests hold a module lock, because parallel tests otherwise hit `Text file busy` on exec; this was seen once before the lock. After the fix, `cargo test --lib scorer` passed 42/42 on 5 consecutive runs.
- **Existing tests.** No existing test was edited or removed. `lamarck/tests/readme_contract.rs` passes with the new README row.
- **Quality gate.** `./quality.sh < /dev/null` passed on commit `610ff1c` (1043 tests, 0 failed), before the run-header recording was added. After adding it, `cargo fmt`, `cargo clippy --all-targets -- -D warnings` and `cargo test` pass, including the new `run_header_records_the_scorer_cohort_arm` test and `lamarck/tests/readme_contract.rs`.

## Not done

- The paired comparison ran on a small public synthetic fixture: 2 seeds and 75 s per arm. A run at production scale, where scorer time dominates wall time, with more seeds and longer arms has not been done. `docs/scorer-cohort.md` gives the command for it.
- The six `docs/evidence/scorer-cohort/*-report.json` files were produced before `scorerCohort` was recorded, so their journals carry no cohort arm; the arm for each is identified by the file name and `ab-table.txt`. They were not regenerated.
- The GPU path was not exercised: Lamarck never passes `--gpu`, and the scorer's cohort mode is CPU-only.
- The old-scorer failure path is tested with a stub only. No pre-v1.1.117 scorer binary was run.
