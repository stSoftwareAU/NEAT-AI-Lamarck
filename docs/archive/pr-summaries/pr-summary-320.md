## Summary

Lamarck now quantises every new or changed effective IF condition onto one grid factor per run, chosen before scoring. Nothing is frozen: any mutation may still move a condition, change its terms or land it on a finer or coarser grid. The new module `lamarck/src/condition_quantise.rs` owns the factor draw, the grid and the provenance tag. It runs as the first step of the existing finaliser (`Finaliser::decide` in `lamarck/src/finalise.rs`), so the quantised creature is the one that is fingerprinted, cached, scored and promoted, on every candidate path that goes through the finaliser: the main batch, failed-cache backfill, combinations and graft replay. The run's factor goes into the journal header on every run, and accepted changed or new IF neurons carry a `lamarck-quantise-factor` lineage tag.

Sharing the helpers through NEAT-AI-core is only started here: the core helpers are pushed on branch `lamarck-320-condition-quantise` for a PR, and Lamarck cannot use them until core releases them. Part of #320.

## Spec

### Intent and Rationale

- Quantisation limits the resolution of a proposed condition, not its ability to evolve (owner intent and NEAT-AI principle 14, comment on #320). Hooking it into the one finaliser every candidate already passes through covers statistics, random, structural, mirror, follow-up, combination and graft candidates with one rule, rather than one edit per generator.
- Core IF semantics: the branch is taken when `Σ activation·weight > 0` over `condition` synapses. The IF neuron's own bias is added only after the branch is chosen, and a constant neuron's activation is its bias. So the canonical condition is each condition term's effective coefficient (constant terms are `weight × bias`; a zero-bias constant activates to 0, so its term is 0 and its weight is left alone) divided by the largest |coefficient| of the non-constant terms, as in Forests. A positive scale keeps the predicate. Each non-constant coefficient is rounded to `k·factor` within [-1, 1], and a constant (threshold) term to the absolute grid `k·factor` at any size, so `x > 3.75` is on the 0.05 grid. Only a condition with no non-constant term takes its scale from the constants.

### Essential Design Decisions

- **Factor draw.** One factor per run is drawn from `FACTORS = [0.01, 0.025, 0.05, 0.10]` on its own salted `StdRng` stream from the run seed. The draw is always taken, so `--quantise-factor` (validated to (0, 1]) shifts no other stream. Accepting only up to 1 matches Forests' `validate_factor`.
- **Which conditions change.** Only conditions whose normalised form changed against the incumbent are rewritten; a pure positive rescale is not a change. A condition with a frozen condition synapse is left as built and its accepted change is tagged `unquantised=true` (lineage kept, no claim to the factor's grid). Unfrozen condition weights on a frozen IF neuron are not frozen values (#318), so they are quantised. A term that would round to an exact zero on frozen structure (a synapse into or out of a frozen neuron) keeps the smallest non-zero grid value of its sign, because compaction would otherwise remove a frozen synapse and the finaliser would refuse the candidate.
- **Neighbour moves and no-ops.** When a mutation rounds back to the incumbent's grid point, each moved term steps one grid value in the direction of the mutation. Only the candidate's scale term (the first non-constant term at exactly ±1) is skipped. A non-constant term never steps past |1|; a threshold term steps one absolute grid value either way. If nothing moves off the incumbent's own normalised condition, the incumbent's exact weights are kept, so a pure rescale is never scored.
- **Grid values.** The scale term stays exactly ±1. Every other non-constant term snaps to the nearest multiple of the factor within [-1, 1], or to ±1 when that is nearer. So an override such as 0.3, whose reciprocal is not an integer, still gives an on-grid condition that is tagged. A threshold snaps to the nearest multiple of the factor with no clamp, so thresholds above 1 are representable and a candidate such as `x > 50.3` stays `x > 50.3` rather than reversing the inequality.
- **Cost.** `IncumbentConditions` indexes the incumbent's IF conditions once in `Finaliser::new`. Each candidate is indexed in one pass (neurons by uuid, condition synapses by target), so quantising is linear in the candidate's size and a candidate with no changed condition is not cloned. Rewritten candidates that land on the same creature are deduplicated in `finalise_candidates`, and one equal to the incumbent is dropped as pointless. This deduplication also covers compacted (#301) survivors.
- **Graft replay and provenance.** Graft replay is re-quantised at the current factor, like any other candidate, because it changes this incumbent. Exact historical replay of a stored creature is not a candidate path. Lineage: a Forests-made condition keeps its `forests-quantise-factor` tag untouched, and the Lamarck tag records `origin=forests(<that value>)`. A later change keeps the first `origin` and `originCorpus`. A neuron that stops being IF loses the Lamarck tag. An accepted changed condition left unquantised keeps its lineage in a tag marked `unquantised=true`.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@c8d5792fbbb4 — since 2026-12-13T23:35:46Z (issue opened) — the worker could not resolve the bare file names. I checked the branch base myself: its head is c8d5792 and the recent merges (#319 frozen contract, #316 zero compaction, #321 literal migration) are built on rather than contradicted. Classification: **actionable**.
- NEAT-AI-core v0.38.2 has no quantisation helper. Forests #177 (closed, PR #178) wrote its own copy in `forests/src/quantise.rs`. The same factor list, `grid-v1` scheme and condition helpers are pushed to `stSoftwareAU/NEAT-AI-core` branch `lamarck-320-condition-quantise` (commit 1d58c33). The worker opens that PR from the marker in the final message. Moving Lamarck (and Forests) onto it waits for a core release, which a person must publish.
- No empirical claim is made about which factor wins.

## Evidence

Backend/CLI only: no UI files changed.

```mermaid
flowchart LR
    S[seed] -->|salted stream| F[run factor]
    F --> H[journal runHeader.quantise]
    G[batch / backfill / combos / graft replay] --> Q[Finaliser: quantise changed IF conditions]
    F --> Q
    Q --> Z[zero compaction + frozen + validation]
    Z --> D[dedup / pointless]
    D --> SC[fingerprint → cache → score → promote]
    SC -->|accept| T[stamp lamarck-quantise-factor on changed IF neurons]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Select one non-zero condition quantisation factor per invocation using the seeded run RNG (independent stream; deterministic replay) — evidence: `lamarck/src/condition_quantise.rs::resolve_is_deterministic_and_covers_all_factors` — reviewer: met
- **met** — initially sample the same experimental factors as Forests: 0.01, 0.025, 0.05, 0.10, equally likely. An explicit positive override is useful for reproducibility — evidence: `FACTORS`, `--quantise-factor`, `lamarck/src/run.rs::journal_header_records_the_quantise_factor` — reviewer: met
- **partial** — Share the quantisation convention and factor definitions through NEAT-AI-core rather than duplicate numerical logic — evidence: core branch `lamarck-320-condition-quantise` (commit 1d58c33) — reviewer: partial — reason: core v0.38.2 has no shared helper and the core branch is not released, so Lamarck keeps a local copy
- **met** — Allow all ordinary mutation strategies to propose condition changes, including finer/coarser grids than the originating factor — evidence: no generator is restricted; `lamarck/src/condition_quantise.rs::existing_quantised_condition_can_evolve_to_a_different_factor` — reviewer: met
- **met** — Quantise newly generated or modified effective hard IF conditions before scoring; leave unrelated/untouched conditions and ordinary continuous branch/synapse weights unchanged — evidence: `lamarck/src/finalise.rs::changed_if_condition_is_quantised_onto_the_grid`, `positive_branch_change_alone_is_kept`, `frozen_if_neuron_with_a_small_term_is_quantised_not_refused`, `lamarck/src/condition_quantise.rs::predicate_untouched_changes_are_ignored`, `frozen_neuron_alone_does_not_block_quantisation`, `term_on_frozen_structure_is_never_zeroed` — reviewer: partial — reason: the reviewer saw a changed condition skipped when its IF neuron alone was frozen. That was fixed after the review: only a frozen condition synapse now skips quantisation. A later review found a zeroed small term on a frozen IF neuron turned a scoreable candidate into a refusal; a term on frozen structure now keeps the smallest non-zero grid value
- **met** — Preserve actual existing frozen contracts, but do not introduce freezing for this experiment — evidence: `lamarck/src/condition_quantise.rs::frozen_condition_synapse_is_left_alone` — reviewer: met
- **met** — Work in a canonical positively normalised condition representation (including constant terms and any bias that actually participates in the predicate under core IF semantics) — evidence: `condition_terms` / `normalised_condition`, `lamarck/src/condition_quantise.rs::legacy_off_grid_condition_is_quantised`, `zero_bias_constant_takes_no_part_in_the_condition`, `constant_bias_other_than_one_is_applied_to_the_written_weight` — reviewer: partial — reason: core's `network.rs` IF arm sums only `Condition` synapses and adds the bias after the branch is chosen, so the IF bias does not take part in the predicate. The review then found a zero-bias constant counted at its raw weight and no test with a constant bias other than 1. Both were fixed: such a term is 0 and keeps its weight, and tests with bias 2.5 and -2.0 check the written `q / bias` and predicate parity with `weight * bias`
- **met** — Follow the same stable scales and grid semantics as Forests — evidence: `FACTORS`, zero-anchored `grid-v1` grid, scale from the largest non-constant coefficient and thresholds on the absolute grid as in Forests' `quantise_hyperplane` / `condition_on_grid`, `lamarck/src/condition_quantise.rs::thresholds_above_the_largest_coefficient_stay_on_the_absolute_grid` — reviewer: partial — reason: the review found the threshold included in the scale, so `x > 3.75` was off-grid and `x > 50.3` reversed. The scale now excludes constants and thresholds are unclamped, as in Forests
- **met** — Provide meaningful neighbouring-grid moves so a small scalar mutation rounded back to the same condition does not sterilise search; deduplicate no-ops — evidence: `lamarck/src/finalise.rs::mutation_rounding_back_to_the_incumbent_moves_to_a_neighbour`, `candidates_quantising_to_one_creature_yield_one_survivor`, `lamarck/src/condition_quantise.rs::nudge_never_pushes_a_coefficient_past_one`, `tie_at_one_sub_step_mutation_moves_to_a_neighbour`, `tie_at_two_never_emits_a_pure_rescale` — reviewer: met — reason: the re-review after the tie fix agrees: a tied non-constant term steps inward and a pure rescale is never scored
- **met** — For changes of squash or topology, apply the rule whenever a new/changed effective IF condition results — evidence: `lamarck/src/condition_quantise.rs::squash_change_to_if_quantises_the_new_condition`, `untouched_neuron_gets_no_tag_and_new_is_lamarck_new` — reviewer: met
- **met** — Cover all mutation/candidate paths, including statistics, random, structural, mirror, follow-up, combinations, grafts/replay and finalisation/compaction as appropriate — evidence: every candidate goes through `Finaliser::decide` (`run.rs` batch and backfill, `combos.rs`, `grafts.rs`) — reviewer: met
- **met** — keep exact historical replay distinct and do not mislabel preserved conditions — evidence: `frozen_condition_changed_neuron_is_tagged_unquantised`, `untouched_neuron_gets_no_tag_and_new_is_lamarck_new`; graft replay is stamped `mutation=graft-replay` — reviewer: met
- **met** — Score the actual quantised candidate using existing acceptance rules. Do not introduce extra promotion gates or globally quantise ordinary continuous weights — evidence: `lamarck/src/finalise.rs` returns the quantised creature to the unchanged score path — reviewer: met
- **met** — Record the chosen run factor even for runs with no accepts — evidence: `lamarck/src/run.rs::journal_header_records_the_quantise_factor` — reviewer: met
- **met** — For accepted changed/new IF neurons record the current effective factor, scheme/version, mutation identity, origin/current training data hash and enough lineage to distinguish the original Forests creation from Lamarck's subsequent changes — evidence: `lamarck/src/condition_quantise.rs::stamping_preserves_origin_and_cleans_up`, `later_change_keeps_first_origin_and_origin_corpus`, `factor_not_dividing_one_stays_on_grid_and_is_tagged`, `untagged_origin_gets_unknown_origin_corpus`, `forests_origin_uses_its_corpus_field`, `frozen_condition_changed_neuron_is_tagged_unquantised`, `lamarck/src/run.rs::accepted_condition_change_is_quantised_and_tagged_with_the_run_factor` — reviewer: partial — reason: a changed condition left unquantised (frozen condition synapse) got no tag, so nothing recorded that Lamarck changed it. It is now tagged `unquantised=true` with mutation and origin. Factors such as 0.3 stay on the grid and are tagged, and a later change keeps the first `origin`/`originCorpus`
- **met** — Preserve original provenance; do not claim the original condition survived unchanged if it was mutated. Update provenance only for the actual accepted changes. Keep current tags truthful after subsequent evolution — evidence: `lamarck/src/condition_quantise.rs::frozen_condition_changed_neuron_is_tagged_unquantised`, `stamping_preserves_origin_and_cleans_up` — reviewer: partial — reason: an unquantised accepted change used to leave the Forests tag reading as an unchanged Forests condition. It is now tagged `unquantised=true` (origin kept, `forests-quantise-factor` untouched), so the neuron reads as changed by Lamarck and not on the run grid
- **met** — Tests: same seed reproduces draw, each factor reachable, no off factor; existing quantised condition can evolve to a different threshold and a different factor; legacy untagged IF can evolve onto a grid; branch-only/ordinary weight changes do not alter predicate or its factor; effective condition parity, frozen contract, no-op avoidance — evidence: the `condition_quantise.rs` and `finalise.rs` tests listed in the Test Plan — reviewer: partial — reason: the reviewer's different-factor gap was filled after the review by `existing_quantised_condition_can_evolve_to_a_different_factor`. Parity is checked with a hand-computed `weight * bias` predicate (constant biases 1, 2.5 and -2.0), not core's evaluator
- **partial** — all mutation paths and tag lineage/roundtrip — evidence: `stamped_tags_survive_serialise_roundtrip`, `later_change_keeps_first_origin_and_origin_corpus`, `lamarck/src/run.rs::accepted_condition_change_is_quantised_and_tagged_with_the_run_factor` — reviewer: partial — reason: the run-level test drives the main batch path to an accepted `best.json`; no test is specific to the combo, graft or mirror/follow-up paths, which rely on the tested shared finaliser
- **missing** — Coordinate shared core helpers with Forests #177; avoid independent implementations — evidence: core branch `lamarck-320-condition-quantise` — reviewer: missing — reason: the shared helper is proposed in core but not released, so Lamarck and Forests still carry their own copies
- **unrequested** — the creature-level `lamarck-quantise-factor` run-summary tag on an accepted creature — reviewer: unrequested — reason: mirrors Forests #177's creature-level tag so the last run's factor is readable from the creature
- **unrequested** — deduplication in `finalise_candidates` also drops duplicate compacted survivors — reviewer: unrequested — reason: the same fingerprint check serves both rewritten kinds, and a duplicate compacted creature was a wasted scorer slot

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — CONTRIBUTING "Version bumping": every binary-affecting change must bump the patch version — evidence: `lamarck/Cargo.toml:3` — reason: fixed in this diff (0.1.73 → 0.1.75, matching Develop after the Develop sync via `scripts/bump-lamarck-version.sh --base-ref origin/Develop`)
- **clean** — The repo has no `CODING-STANDARDS.md`; the reviewer used `CONTRIBUTING.md` and README conventions. Checked: CHANGELOG under [Unreleased], README options table and layout tree, the README flag convention (an invalid value aborts and the value is recorded in `runHeader`), README invariants, the #318 frozen contract, documented claims against the code, and that no named test is missing. No review-only rules exist in those standards. The changed expectation in `finalise.rs::mixed_batch_tallies_and_keeps_order` (a `0 quantised` count in the summary) still guards the tally it is named for.

## Test Plan

New tests:

- `lamarck/src/condition_quantise.rs`:
  - `resolve_is_deterministic_and_covers_all_factors`
  - `legacy_off_grid_condition_is_quantised`
  - `neighbour_move_and_other_factor`
  - `predicate_untouched_changes_are_ignored`
  - `frozen_condition_synapse_is_left_alone`
  - `frozen_neuron_alone_does_not_block_quantisation`
  - `nudge_never_pushes_a_coefficient_past_one`
  - `existing_quantised_condition_can_evolve_to_a_different_factor`
  - `predicate_parity_away_from_boundary`
  - `term_rounding_to_zero_gets_zero_weight`
  - `stamping_preserves_origin_and_cleans_up`
  - `untouched_neuron_gets_no_tag_and_new_is_lamarck_new`
  - `frozen_condition_changed_neuron_is_tagged_unquantised`
  - `untagged_origin_gets_unknown_origin_corpus`
  - `forests_origin_uses_its_corpus_field`
  - `stamped_tags_survive_serialise_roundtrip`
  - `tie_at_one_sub_step_mutation_moves_to_a_neighbour`
  - `tie_at_two_never_emits_a_pure_rescale`
  - `factor_not_dividing_one_stays_on_grid_and_is_tagged`
  - `later_change_keeps_first_origin_and_origin_corpus`
  - `squash_change_to_if_quantises_the_new_condition`
  - `zero_bias_constant_takes_no_part_in_the_condition`
  - `constant_bias_other_than_one_is_applied_to_the_written_weight`
  - `thresholds_above_the_largest_coefficient_stay_on_the_absolute_grid`
  - `term_on_frozen_structure_is_never_zeroed`
- `lamarck/src/finalise.rs`:
  - `changed_if_condition_is_quantised_onto_the_grid`
  - `positive_branch_change_alone_is_kept`
  - `candidates_quantising_to_one_creature_yield_one_survivor`
  - `mutation_rounding_back_to_the_incumbent_moves_to_a_neighbour`
  - `frozen_if_neuron_with_a_small_term_is_quantised_not_refused`
- `lamarck/src/run.rs`:
  - `journal_header_records_the_quantise_factor`
  - `accepted_condition_change_is_quantised_and_tagged_with_the_run_factor` (an IF creature and a scorer that accepts a condition change under `--quantise-factor 0.05`: `best.json` carries the neuron tag with the header's factor and its condition is on that grid)

Existing tests edited:

- Every `Finaliser::new`, `ComboSelectRequest` and `GraftReplayRequest` in existing tests now passes `QuantisePolicy::set(0.05)`. None of those fixtures changes an IF condition, so their outcomes are unchanged.
- `finalise.rs` `FinaliseTally` literals gained `quantised: 0`, and the summary string in `mixed_batch_tallies_and_keeps_order` gained the `0 quantised,` segment. The compacted, pointless, refused and total counts are still asserted unchanged.

Results:

- `./quality.sh < /dev/null` ran on the working tree after the review fixes (formatter, clippy with `-D warnings`, all tests: 700 lib tests plus every integration target, docs) and printed "All quality checks passed!". The worker re-runs `quality.sh` on the pushed head.

Not checked, and remaining risks:

- No test drives a combo, graft-replay, mirror or follow-up candidate with an IF condition through to the scorer. They share the tested finaliser.
- The core branch was tested only with `cargo test -p neat-core --lib condition_quantise` and clippy; core's full gate was not run.
