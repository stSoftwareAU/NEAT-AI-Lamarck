## Summary

Built the opt-in `--neutral-prune` experiment and measured it with a paired A/B,
which came out negative. As issue #305 requires, the experiment code has been
removed and the negative result recorded in `docs/neutral-prune-economics.md`,
with raw evidence and reproduction scripts in `docs/evidence/neutral-prune/`.
The net code change against `Develop` is zero. The implementation remains on
this branch at commit `11204dd` (`lamarck/src/neutral_prune.rs`).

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
  The strategy's own credited gain was only +0.0001 to +0.00026 per run, and
  final synapse counts were not consistently lower. This is not a repeatable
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

Backend experiment only, with no UI files. Raw per-seed numbers are in
`docs/evidence/neutral-prune/results.log`. To reproduce, run
`docs/evidence/neutral-prune/ab.sh <lamarck> <rust_scorer> <workdir> 120 <seeds…>`.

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

REVIEWER_PLACEHOLDER

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

STANDARDS_PLACEHOLDER

## Test Plan

- Paired A/B: `docs/evidence/neutral-prune/ab.sh`, with seeds 1–10 at 120 s per
  arm. Results are in `docs/evidence/neutral-prune/results.log`.
- Before the removal, the implementation's unit and end-to-end tests passed at
  `11204dd` (`lamarck/src/neutral_prune.rs`, plus
  `neutral_prune_arm_journals_its_record_and_keeps_the_batch_within_budget` in
  `run.rs`). Those tests left with the code.
- `./quality.sh < /dev/null` was run on the final tree.
