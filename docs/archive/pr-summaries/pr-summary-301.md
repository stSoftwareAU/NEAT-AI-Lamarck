## Summary

Every creature Lamarck sends to the scorer now goes through one canonical finalisation step first, so no candidate is emitted carrying a redundant exact-zero synapse, whether the candidate introduced the zero or its edit made an inherited zero redundant. Zero edges that core would already prune from the incumbent itself are pre-existing clutter: they do not trigger compaction on their own (`incumbent_zero_edges_alone_do_not_trigger_compaction`), and compacting the incumbent is out of scope here (see #297). Zero edges core keeps in the incumbent because they are required (for example an output's only inbound edge) are re-judged by core for every candidate, because a completed edit can make them redundant (`inherited_required_zero_made_redundant_is_compacted`). The new owner, `Finaliser` in `lamarck/src/finalise.rs`, calls only neat-core's released contract: `prune_zero_weight_synapses`, which applies the exact, role-aware rule (#893, #908), then `cleanup_creature`, which does the recursive orphan cleanup (#894). It runs once per completed candidate, before the fingerprint, failed-cache key, batch file, score and promotion. It is wired into:

- the main batch;
- the failed-cache backfill;
- combination scoring;
- graft replay.

Closes #301.

## Spec

### Intent and Rationale

- `apply_graft` copies graft weights, combos sum deltas, and training writes weight updates, so a zero weight could reach the scorer from any of them as a dead edge. A zero can come from an input weight, from accumulated cancellation, or from a dead hidden branch. One owner, called at every producer's final step, closes all of these paths with one rule. The rule targets zero edges a candidate introduces and incumbent zeros that the candidate's edit makes redundant; redundant zero edges the incumbent already carried are not this issue's producers.
- Neat-core owns the rewrite (issue: "No local epsilon or competing graph rewrite"). Lamarck adds no threshold and no graph surgery of its own.

### Essential Design Decisions

- **Fast path.** At construction, the `Finaliser` runs core's `prune_zero_weight_synapses` once on an incumbent that has any exact-zero edge, and exempts only the incumbent zero edges core prunes (pre-existing clutter); the zeros core keeps are required and are not exempt. A candidate with no exact-zero edge (`weight == 0.0`, so `-0.0` counts too) outside the exempt set never calls core and is emitted unchanged, including any clutter zeros it inherited. A candidate that carries a new zero edge or a required inherited zero goes through core, whose rewrite prunes every redundant zero edge in the candidate, inherited clutter included; if core removes nothing the candidate is `Kept`. A batch of ordinary candidates against an incumbent with no zero edge costs one O(edges) scan each (`clean_batch_never_reaches_core`); an incumbent with a required zero adds one core call per candidate.
- **Outcomes.**
  - `Kept`: emitted as built. This includes zero edges core keeps on purpose: edges into MIN/MAX/MEAN, the last edge of an IF role, an output's last inbound edge, and back-edge reads.
  - `Compacted`: core's rewrite.
  - `Pointless`: equals the incumbent or its canonical form. It is dropped, never scored.
  - `Refused`: dropped with a `log::warn` that names the cause. Causes are a non-finite weight, a core cleanup error, a frozen edge that compaction would remove, or a validation or memetic failure.
- **Frozen edges are never removed.** If compaction would drop a frozen edge, or any edge touching a frozen neuron, the candidate is refused rather than rewritten. As a result, an incumbent carrying a frozen untyped zero edge refuses every candidate that needs compaction.
- **Graft replay.** A graft whose finalised single is `Pointless` is retired as `redundant-zero` and never scored. A `Refused` graft is skipped for that replay but not retired, because the cause is the host and not the graft.
- **Near-zero weights stay.** Non-zero tiny weights (`1e-9`, and even `1e-50`, which underflows `f32`) are kept. Score-gated near-zero pruning belongs to neat-core #895.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@9f80c43f4ed8 — since 2026-12-05T00:34:31Z (issue opened) — 0 overlapping. Classification: **actionable**.
- The dependency stSoftwareAU/NEAT-AI-core#908 is closed and released. The `neat-core` tag `v0.37.2` (commit 800c0fc) contains #908 (692f1c5), #893 (ab0da51), #894 (8317a39) and #895 (7ec879a), so no pin change was needed for this issue. The branch's pin is `v0.37.4` after a later sync from Develop.
- Migration #297 ("Compaction migration 4E: unify Lamarck structural compaction through core") is closed. This change calls core's API and adds no local rewrite, so it does not conflict with #297.
- The branch was one commit behind Develop when this run started. It was fast-forwarded to 9f80c43, and no earlier issue work existed on it.
- Producers audited. Training (backprop), local-rule-guided and weight-update candidates all leave the run loop through `generate_candidates` / `generate_candidate_batch`, so they are finalised at the batch step. `local_rules/` and `weight_bench/` are offline experiment harnesses: they write only manifest and summary files and never call the scorer.

## Evidence

Backend only, no UI files.

```mermaid
flowchart LR
    G[generate / follow-up / neutral-prune] --> F[Finaliser]
    B[failed-cache backfill] --> F
    C[combo merge + dampen] --> F
    R[graft apply] --> F
    F -->|Kept / Compacted| K[fingerprint → cache → batch file → score → promote]
    F -->|Pointless| X[dropped; graft retired redundant-zero]
    F -->|Refused| W[dropped with warn]
```

Call sites moved to the owner:

- `run.rs`: main batch, and the failed-cache backfill closure;
- `combos.rs::select_best_with_combinations`;
- `grafts.rs::replay_grafts`, through the singles write, the provisional best, the combo write and the combo winner rebuild (`build_single` / `build_combo`).

## Test Plan

New tests in `lamarck/src/finalise.rs` cover the owner with synthetic fixtures and literal expected values:

- `signed_zero_edge_alone_is_pointless`: `+0.0` and `-0.0`.
- `zero_edge_plus_real_change_is_compacted`
- `cancelled_weight_is_compacted`: `0.5 + -0.5`.
- `tiny_nonzero_weights_are_kept`: `1e-50` (f32 underflow) and `1e-9`, the score-gated approximate band left to #895.
- `orphan_cascade_is_pointless_or_compacted`: a grown hidden neuron removed by core cleanup.
- `compaction_leaves_predictions_bit_identical`: forward pass compared with `to_bits`.
- `zero_edge_into_aggregate_is_kept`: MEAN.
- `zero_edge_as_last_of_if_role_is_kept`
- `frozen_edge_guard_refuses_and_control_compacts`: frozen case plus a positive control.
- `incumbent_zero_edges_alone_do_not_trigger_compaction`: clutter zero inherited from the incumbent.
- `inherited_required_zero_made_redundant_is_compacted`: the incumbent's only output inbound is a zero; adding a nonzero inbound compacts the zero away with bit-identical predictions, and a control edit that leaves it required is `Kept` with the zero retained.
- `compacted_metadata_is_valid`: validation and memetic resolution.
- `finalising_twice_is_idempotent`
- `clean_batch_never_reaches_core`: performance shown by counted work, through the tally.
- `mixed_batch_tallies_and_keeps_order`

Wiring tests:

- `lamarck/src/combos.rs::combo_is_finalised_before_it_is_written`
- `lamarck/src/combos.rs::combo_that_collapses_to_the_incumbent_is_not_written`
- `lamarck/src/grafts.rs::zero_weight_graft_is_retired_and_never_scored`: includes a non-zero positive control.
- `lamarck/src/grafts.rs::graft_with_only_zero_edges_never_reaches_the_scorer`
- `lamarck/src/grafts.rs::grown_neuron_with_zero_outward_edge_is_retired`
- `lamarck/src/grafts.rs::refused_finalisation_does_not_retire_the_graft`: a frozen host versus the default control.
- `lamarck/src/grafts.rs::graft_that_makes_an_inherited_zero_redundant_is_compacted`: graft replay with a host whose required zero stays in the incumbent; the scorer receives the candidate without the zero, the graft's nonzero weight is preserved, and predictions match the unpruned candidate bit for bit.
- `lamarck/src/grafts.rs::graft_that_leaves_an_inherited_zero_required_keeps_it`: control where the zero remains required and reaches the scorer.

Existing tests:

- Every `ComboSelectRequest` / `GraftReplayRequest` in the existing tests gained `frozen: &FrozenEdges::default()`. No assertion was removed or changed.
- `lamarck/tests/readme_contract.rs::repository_layout_lists_every_lamarck_src_rs` failed on the first gate run because the new file was missing from the README tree. The README now lists `finalise.rs`.

Results:

- `./quality.sh < /dev/null` passed on the working tree for this fix ("All quality checks passed!"), including the two new graft-replay tests and the new finaliser test, which fail without the fix.

Not checked, and remaining risks:

- The run loop's main-batch and backfill call sites have no end-to-end test that goes red without them. The generator cannot be made to emit an exact-zero edge deterministically. Those two sites are one-line delegations to the tested `finalise_candidates`.
- Recurrent creatures were not exercised in a Lamarck test. Lamarck's validation gate is forward-only, and core keeps back-edge-read zero edges.
- No timing benchmark was taken. Cost evidence comes from counted work only.
