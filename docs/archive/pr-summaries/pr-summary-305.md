## Summary

Built the opt-in `--neutral-prune` experiment and measured it with a paired A/B,
which came out negative. As issue #305 requires, the experiment code has been
removed and the negative result recorded in `docs/neutral-prune-economics.md`,
with raw evidence and reproduction scripts in `docs/evidence/neutral-prune/`.
The net code change against `Develop` is zero. The implementation remains on
this branch at commit `11204dd` (`lamarck/src/neutral_prune.rs`).

Part of #305

## Spec

### Intent and Rationale

- The arm reused perturbations the run had already scored, so it added no scan
  stage and no new random probes. A single-synapse perturbation that moved an
  edge materially (|Δw| × source std-dev or |mean| above `--min-improvement`)
  while leaving raw error within that floor in both directions nominated the
  edge once per incumbent. The removal itself was neat-core's `prune_synapse`
  with `PruneStats::mean`. Declines covered uncompensated aggregate or `IF`
  targets, new zero weights (core #908), core refusal and validation failure.
  Nominated removals took ordinary slots (at most `candidates/4`) and passed the
  normal screen, promote and full-corpus acceptance.
- The issue's own rule decided the outcome: keep the arm only on a repeatable
  positive score gain per hour, and otherwise record the negative result and
  remove the experiment-only code.

### Essential Design Decisions

- **A/B design:** each pair ran `off` (current Lamarck) against `on`
  (`--neutral-prune`). Both arms had `--timeout-seconds 120`, the same
  incumbent `creature.json`, the same corpus, the same `--seed` and
  `--candidates 24`. Both arms of a pair ran at the same time on the same box,
  so they shared the same load. Each run's final `best.json` was re-scored by
  `rust_scorer --gpu off` on the full corpus.
- **Result:** 9 valid pairs. `on` won only 4. The mean was −0.00049 score per
  run (≈ −0.015 score/hour), against a per-seed spread of −0.0046 to +0.0033.
  The strategy's own credited gain was 0 to +0.00026 per run, from 0–10 wins
  (`strategy.log`), and final synapse counts were not consistently lower. This is not a repeatable
  positive gain, so the code was removed.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@9721ca531479 — since 2026-12-07T00:52:09Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- The production creature and corpus are not on this box, and the issue asks
  for public synthetic fixtures only. The A/B therefore used a public synthetic
  benchmark built by `docs/evidence/neutral-prune/gen.py`. It has 24 000
  records with 10 inputs and 1 output, and the incumbent is a sparse
  24-hidden-neuron `TANH` creature with 171 synapses. Scoring used a real
  NEAT-AI-scorer release build.
- Seed 8 was excluded: an unrelated process deleted the scorer binary from disk
  mid-pair.

## Evidence

Backend experiment only, with no UI files.

- **Raw scores:** per-seed final scores are in
  `docs/evidence/neutral-prune/results.log`.
- **Strategy figures:** per-run `neutral_prune` wins, candidates and credited
  gain (from `neat_ai_lamarck report`) are in
  `docs/evidence/neutral-prune/strategy.log`.
- **Reproduce:** on a fresh workdir, first run
  `python3 -I docs/evidence/neutral-prune/gen.py <workdir>` (it writes `data/`
  and `creature.json`), then
  `docs/evidence/neutral-prune/ab.sh <lamarck> <rust_scorer> <workdir> 120 <seeds…>`
  with a `<lamarck>` built from `11204dd`. `ab.sh` creates `<workdir>/runs/`
  itself before launching either arm, and documents these steps in its header.
  After the runs, `ab.sh` was changed to abort on a failed arm (seed 8's
  failure had been caught by hand) and to create `runs/`.
- **Docs:** I read README "Open questions" and "Outstanding work". I added a
  one-paragraph pointer at the end of the open-questions section, plus a new
  `docs/neutral-prune-economics.md`, a CHANGELOG `[Unreleased]` entry and
  `docs/evidence/neutral-prune/{gen.py,ab.sh,results.log,strategy.log}`.
- **Cited issues:**
  - #305: Experiment: opportunistically prune a synapse after a scored
    substantial weight change leaves error unchanged.
  - NEAT-AI-core #908: Rust compaction must never create zero-weight synapses;
    eliminate all placeholder constructors and obsolete tests.

```mermaid
flowchart LR
    I[same incumbent, corpus, seed] --> OFF[off: current Lamarck, 120 s]
    I --> ON[on: --neutral-prune, 120 s]
    OFF --> S[full-corpus re-score of best.json]
    ON --> S
    S --> V{repeatable positive gain/h?}
    V -->|no: 4 of 9 pairs, mean −0.015/h| R[record negative result,<br/>remove experiment code]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Detect a neutral single-edge change from already-scored results (both directions, exclusions, mirrors, no scan) — evidence: `lamarck/src/neutral_prune.rs` at `11204dd` — reviewer: met — reason: implemented and tested, then removed under the failure rule
- **met** — Nominate once per incumbent within budget; source mean from native stats, never guessed; core `prune_synapse` with mean compensation; declines; acceptance gates kept — evidence: `lamarck/src/neutral_prune.rs`, `lamarck/src/run.rs` at `11204dd` — reviewer: met — reason: implemented and tested, then removed under the failure rule
- **partial** — A/B at equal elapsed budget against current Lamarck, identical incumbents/data/seeds — evidence: `docs/neutral-prune-economics.md`, `docs/evidence/neutral-prune/results.log` — reviewer: partial — reason: 9 valid paired runs (120 s, same incumbent/data/seed, real scorer), but the incumbent is a synthetic random-weight net trained from scratch rather than a converged production incumbent, with short runs and mixed load across seed groups
- **partial** — Log neutral hints, dedup, attempts, improvements, error/complexity deltas, marginal cost; charge follow-ups to budget — evidence: `docs/evidence/neutral-prune/results.log`, `docs/evidence/neutral-prune/strategy.log` — reviewer: partial — reason: the arm journalled these, but the committed evidence keeps only per-run score/error/synapses and strategy wins/candidates/gain, not the hint/dedup/decline journals
- **met** — Retain only if repeatable positive score gain per hour; record negative result and remove experiment-only code if it fails — evidence: `docs/neutral-prune-economics.md`, net-zero source diff vs Develop — reviewer: met — reason: 4/9 pairs won, mean −0.015 score/h; result recorded and code removed (resting on the partial A/B above)
- **partial** — Synthetic regressions: useful nonzero source mean; necessary synapse not pruned — evidence: `neutral_material_perturbation_hints_and_folds_mean_into_bias`, `necessary_edge_is_not_hinted` at `11204dd` — reviewer: partial — reason: the first regression was covered, but `necessary_edge_is_not_hinted` used fabricated errors (one neutral and one already harmful direction) and only asserted that no hint was emitted; no regression removed a necessary synapse after a neutral perturbation or showed the full-corpus acceptance gate keeping the incumbent when the removal is harmful, and the tests were removed with the code
- **met** — Public synthetic fixtures only; no private application references — evidence: `docs/evidence/neutral-prune/gen.py` — reviewer: met — reason: the new material (doc, fixtures, scripts and this summary) uses a public synthetic benchmark and names no private application

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — PR summary missing `Part of #305` with partial criteria — evidence: `docs/archive/pr-summaries/pr-summary-305.md:3` — reason: fixed in this diff
- **violation** — PR summary Evidence must list cited issues with titles and the doc sections read/updated — evidence: `docs/archive/pr-summaries/pr-summary-305.md` Evidence — reason: fixed in this diff
- **violation** — Test-plan result reported without its outcome — evidence: `docs/archive/pr-summaries/pr-summary-305.md` Test Plan — reason: fixed in this diff
- **violation** — Doc claims (per-run strategy wins/gain) not backed by committed evidence — evidence: `docs/neutral-prune-economics.md:19-23` — reason: fixed in this diff (`strategy.log` added; figures corrected to 0–10 wins, 0 to +0.00026)
- **violation** — Never Fail Silently: bare `wait` ignored a failed arm — evidence: `docs/evidence/neutral-prune/ab.sh:14` — reason: fixed in this diff
- **violation** — Insert location: README note split the open-questions list from its answer — evidence: `README.md:2048` — reason: fixed in this diff (moved after the answer paragraph)
- **violation** — Commit messages: `d04bbbc` and `11204dd` lack a #305 reference, and worker commits lack the run-id trailer — evidence: `git log origin/Develop..HEAD` — reason: not fixed; history is not rewritten here, and the PR is expected to be squash-merged
- **violation** — Replay fails on a fresh workdir: `ab.sh` redirected arm output to `runs/` before it existed, and the setup step was undocumented — evidence: `docs/evidence/neutral-prune/ab.sh` — reason: fixed in this diff (`mkdir -p runs`; usage and `gen.py` setup in the header and Evidence)
- **clean** — Australian spelling, no version bump needed (no source change), CHANGELOG under [Unreleased], markdownlint, shellcheck, no secrets, core #908 citation, Spec bullet limits, Mermaid present, doc numbers match `results.log`, new doc linked, public synthetic fixtures only

## Test Plan

- Paired A/B: `docs/evidence/neutral-prune/ab.sh`, with seeds 1–10 at 120 s per
  arm. Results are in `docs/evidence/neutral-prune/results.log`.
- Before the removal, the implementation's unit and end-to-end tests passed at
  `11204dd` (`lamarck/src/neutral_prune.rs`, plus
  `neutral_prune_arm_journals_its_record_and_keeps_the_batch_within_budget` in
  `run.rs`). Those tests left with the code.
- `./quality.sh < /dev/null`: the first run failed only on `architecture_pointer::no_top_level_doc_is_orphaned` because the new doc was unlinked. After linking it from the README, a full re-run passed ("All quality checks passed!"). That re-run covered every change except this summary file and the later `ab.sh` `runs/` fix.
- `shellcheck docs/evidence/neutral-prune/ab.sh` passes after the `runs/` fix. The
  fresh-workdir replay itself was not rerun, since the benchmark needs a release
  `rust_scorer` and a 120 s run per arm.
