## Summary

Adds the opt-in `--neutral-prune` experiment (off by default). Lamarck already scores single-synapse weight perturbations, including `structural_weaken`, `stats_weight`, random and mirrored pairs. When one of these materially moves an edge yet leaves paired raw error unchanged against the baseline in the same scorer batch, the edge is nominated once per incumbent for a compensated removal through neat-core's `prune_synapse`. The removal enters the next batch in an ordinary candidate slot. The paired A/B that decides whether the experiment is kept has not been run, so this is Part of #305.

## Spec

### Intent and Rationale

- The evidence is a by-product of scores the run has already paid for, so the change adds no scan stage and no new random probes.
- `neat_core::prune_synapse` with `PruneStats::mean` does the removal and compensation, so Lamarck runs no second pruning engine and does no local rewrite.

### Essential Design Decisions

- **Neutral:** |Δ raw error| ≤ the run's `--min-improvement` floor (the existing numerical floor), in both directions. Any single-edge trial on the same edge in the batch that moved error past the floor vetoes that edge. **Material:** |Δw| × the source's measured activation std-dev (or |mean| when the std-dev is 0) exceeds that same floor. This scales evidence with the perturbation instead of using a fixed weight threshold. Hints confirmed by both mirror directions rank first.
- **Source statistics:** the source mean comes only from the focus scan's existing `IncomingSourceStats` (edges into an analysed focus). Edges without them are never hinted, so the mean is never guessed. Incumbent edges with weight 0 are left to zero-weight compaction.
- **Declines:** a nomination is declined when core reports any `uncompensated` target (an aggregate or `IF`), when the result has more zero-weight synapses than the incumbent (NEAT-AI-core #908), when core refuses, or when validation fails. In every case the incumbent stays unchanged.
- **Budget and gates:** pending removals are used only when the next batch has the same incumbent id; otherwise they are dropped as stale. They take ordinary slots, at most `candidates/4`, and follow-ups stay additive. They go through the normal screen, promote and full-corpus acceptance. A full-corpus raw-error regression past the floor bars a removal. Removals are kept out of combos because `merge_candidate_deltas` cannot express a removed synapse; a removal wins as a single only when its gain is larger.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@9721ca531479 — since 2026-12-07T00:52:09Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- The A/B needs the NEAT-AI scorer and a training corpus, and neither is available in this container. Owner step: run paired journals at equal elapsed budget, identical incumbent, data and `--seed`, with and without `--neutral-prune`. Compare per-strategy `neutral_prune` gain per hour (`scripts/report-experiments.sh`) and the `neutralPrune` journal records. Keep the code only on a repeatable positive result; otherwise record the negative result and remove the experiment code.
- Lamarck has no frozen-synapse concept, so there was no frozen rule to apply. Coordination with core #895 and Discovery #2593 is by reuse: the prune itself is core's `prune_synapse`.

## Evidence

Backend/CLI change only, with no UI files.

```mermaid
flowchart LR
    S[screen batch scores] --> H{single-edge change,<br/>raw error within floor,<br/>material effective change}
    H -->|hint| N[nominate once per<br/>incumbent + edge]
    N --> P[neat-core prune_synapse<br/>with measured source mean]
    P -->|declined| K[keep incumbent]
    P -->|candidate| B[next batch, ordinary slot,<br/>same incumbent only]
    B --> G[screen / promote / full-corpus<br/>acceptance + no error regression]
```

## Acceptance Criteria

- **missing** — "A/B at equal elapsed budget against current Lamarck, identical incumbents/data/seeds" — reason: needs the NEAT-AI scorer and a corpus, which this container lacks. The arm and its journal fields (hints, dedup, declines, attempts, stale drops, error regressions, per-strategy cost) are in place for the owner run.
- **missing** — "Retain only if repeatable positive score gain per hour; record negative result and remove experiment-only code if it fails" — reason: depends on the A/B results above.

## Test Plan

- `lamarck/src/neutral_prune.rs`:
  - `neutral_material_perturbation_hints_and_folds_mean_into_bias` — a nonzero source mean of 0.8 gives a bias of 0.57 and the edge is removed.
  - `necessary_edge_is_not_hinted` — when one direction is neutral and the other moves error, the edge is not hinted.
  - `exclusions` — multi-change, no-op, failed, zero-weight, no-stats, tiny-perturbation and missing-baseline cases.
  - `ledger_dedups_per_incumbent_and_drops_stale`
  - `mirror_confirmed_sorts_first`
  - `aggregate_target_is_declined_as_uncompensated`
- `lamarck/src/run.rs`:
  - `neutral_prune_arm_journals_its_record_and_keeps_the_batch_within_budget` — runs end to end with the flag on and off.
  - `run_header_records_the_neutral_prune_arm` — the header round-trips, and a legacy header decodes as off.
- Existing `ExperimentRecord` / `UnacceptedJournal` literals gained `neutral_prune: None`. No assertions were removed.
- `./quality.sh < /dev/null` passed on the final code ("All quality checks passed!").
