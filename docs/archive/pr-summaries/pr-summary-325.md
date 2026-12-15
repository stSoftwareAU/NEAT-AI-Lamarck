## Summary

Structural add can now add a new term to an existing IF condition. When the focus neuron is IF, the structural-add opening offers the top-ranked source as a `condition`-typed synapse at the strategy's usual weight, straight after the untyped add. When it joins the batch it takes the slot of that source's doubled-scale untyped add. The finaliser quantises it like any other changed condition, and a graft recorded from an accepted condition-term add keeps its role under the id `edge:<from>-><to>[condition]`. Closes #325.

## Spec

### Intent and Rationale

- Before this change `add_synapse` always wrote an untyped synapse, which neat-core's IF arm reads as a positive-branch input. No ordinary strategy could add a condition term, only reweight existing ones (#323).
- `add_typed_synapse` sits beside `add_synapse`, which now calls it with no role. The ~30 existing `add_synapse` callers are unchanged.
- The generator does not quantise. A proposed term smaller than half a grid step survives because the finaliser's neighbour move steps it to one grid value. This is tested at weight 0.002, which normalises to 0.0025 against a 0.025 half-step.

### Essential Design Decisions

- **Role is part of synapse identity in three places, or the feature breaks:**
  - The insert sort key is `(from, to, role)`. neat-core rule 25 orders a repeated pair by `SynapseType`, so a condition edge must land before a `negative`/`positive` edge from the same source.
  - `candidate_fingerprint` hashes a synapse's role, but only when it has one. Without this, the batch dedup would drop the condition add as a copy of the untyped add with the same endpoints and weight. Untyped synapses hash exactly as before.
  - Graft extraction and presence look at the role too. Presence is role-blind for an untyped graft, as before, and role-exact for a typed one.
- **Old graft stores still work unchanged.** `GRAFT_STORE_VERSION` stays 1 and untyped ids stay `edge:<from>-><to>`. This follows the persisted-shape rule's "read the old shape" option, and a test seeds a hand-written pre-change store file.
- **"A source connected only through another role may be proposed" holds in the proposal gate.** `build_structural_add_scaled_gated` with `Some("condition")` is blocked only by an existing condition edge. The production ranking (`rank_unused_sources`) still lists only sources with no edge into the focus, which matches "a ranked unused source" in the acceptance criteria. I did not widen it: the issue words this as a permission, and widening the ranking would change every structural strategy on an IF focus. The Spec reviewer rated this bullet partial; this is why I departed from that.
- **Frozen criterion and the existing contract.** The criterion says the add "adds no `lamarck-quantise-factor` tag, as the existing frozen contract in `condition_quantise.rs` specifies". That contract (#318/#323) leaves a condition with a frozen synapse as built. At finalisation and scoring, no candidate carries the tag (tested). At acceptance, `stamp_conditions` still marks such a changed condition `unquantised=true` rather than claiming the factor. This run left that tagging unchanged and introduced no new freezing.

### Undiscoverable Facts

- Intent revalidation: `review — reviewed Develop@aacf614eca89, milestone/320-lamarck-if-condition-quantisation-follow-throu@cd5d1f1f9e82 — since 2026-12-15T02:14:04Z (issue opened) — 4 overlapping, 0 cited by an owner, 0 delivered by this issue — INCOMPLETE`.
  - Classification: **actionable**. The listed commits `32988e46574f` (#323) and `354532cd65eb` (#324), read through `gh api`, are the prerequisites this issue builds on, and neither delivers a condition-term add.
  - The record's NOT-checked item (`condition_quantise.rs` named without a directory) was checked here: the file is `lamarck/src/condition_quantise.rs` on the milestone branch. There is no INTENT.md.
- neat-core v0.40.1 `creature_validate` rule 26 allows a `(from, to)` pair to repeat only into an IF neuron with distinct roles, and rule 25 orders a repeated pair by `SynapseType` (Standard < Condition < Negative < Positive). I read this in the pinned checkout; it is not visible in this repository.
- Owner direction on #320 (principle 14: quantise new or changed predicates per experiment, never freeze) agrees with this change; nothing in the sub-issue was replaced.

## Evidence

Backend/CLI only; no UI files touched. The behaviour is covered by the tests listed under Test Plan.

```mermaid
flowchart LR
    R[ranked source 0] --> U[untyped add 1x]
    R --> C{focus is IF?}
    C -- yes --> K["condition add 1x<br/>takes the 2x slot when it joins"]
    C -- no --> D[untyped add 2x as before]
    K --> F[finaliser quantises the changed condition]
    F --> A[accepted]
    A --> G["graft edge:from->to[condition]"]
    G --> P[Phase G replay re-quantises on that run's grid]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — With an IF focus and a ranked unused source, the generated batch contains a candidate whose new edge has type `condition`. — evidence: `lamarck/src/candidates.rs::an_if_focus_proposes_a_condition_term` — reviewer: met
- **met** — With a non-IF focus and the same seed, the generated batch is identical to the batch before this change (no typed edge). — evidence: `lamarck/src/candidates.rs::a_non_if_focus_batch_is_unchanged_by_condition_terms` (pinned on the unchanged code, then passing after) — reviewer: met
- **met** — The batch size does not grow: the condition-term proposal takes a structural-add slot. — evidence: `lamarck/src/candidates.rs::a_condition_term_takes_a_structural_add_slot` — reviewer: met
- **met** — That candidate, once finalised, has its IF condition on the run grid, and is not dropped as pointless when the proposed term is smaller than half a grid step. — evidence: `lamarck/tests/condition_quantise_paths.rs::structural_add_of_a_condition_term_is_quantised` — reviewer: met
- **met** — A graft recorded from an accepted condition-term add round-trips through the graft store with its type; replaying it adds a `condition` synapse, and the replayed condition is on the current run's grid, not the grid it was recorded under. — evidence: `lamarck/tests/condition_quantise_paths.rs::replaying_a_condition_term_graft_requantises_on_the_run_grid`, `lamarck/src/grafts.rs::a_condition_term_graft_carries_its_role_and_id` — reviewer: met
- **met** — A graft store file in the pre-change shape loads and replays unchanged (the test seeds an old-shape store). — evidence: `lamarck/src/grafts.rs::a_pre_change_store_file_loads_and_replays_unchanged` — reviewer: met
- **met** — Adding a condition term to an IF whose condition already has a frozen synapse leaves the frozen synapse's weight unchanged and adds no `lamarck-quantise-factor` tag, as the existing frozen contract in `condition_quantise.rs` specifies. No new freezing is introduced. — evidence: `lamarck/tests/condition_quantise_paths.rs::a_condition_term_beside_a_frozen_condition_synapse_leaves_it_as_built` — reviewer: met — reason: the reviewer noted the no-tag check is weak because scored candidates never carry tags; the acceptance-time `unquantised=true` stamp is the existing contract and is unchanged (see Essential Design Decisions)
- **met** — `./quality.sh` passes. — evidence: `./quality.sh < /dev/null` run on head `66095b1`, exit 0, "All quality checks passed!" — reviewer: missing — reason: the reviewer saw only the diff and could not run the gate; it was run here and passed
- **unrequested** — `candidate_fingerprint` hashes a synapse's role — reviewer: unrequested — reason: without it the batch dedup drops the condition add as a copy of the untyped add with the same endpoints and weight
- **unrequested** — `synapse_sort_key` / `insert_synapse_ordered` order by `(from, to, role)` — reviewer: unrequested — reason: neat-core rule 25 requires it when a condition edge joins an existing edge of another role from the same source
- **unrequested** — `extract_structural_graft` diffs edges by role — reviewer: unrequested — reason: otherwise a condition term added beside an existing edge between the same neurons is not recorded as a graft
- **unrequested** — README text beyond one sentence (Phase G paragraph, rule-25 note, `structural_add` table row) — reviewer: unrequested — reason: required by the docs-change rule; each of those statements was made true or false by this change
- **unrequested** — a third integration case for the frozen criterion — reviewer: unrequested — reason: gives the frozen acceptance criterion its own evidence
- **unrequested** — the `[condition]` suffix in the structural-add mutation text — reviewer: unrequested — reason: the failed-candidate cache keys on the mutation text, so the two proposals must differ

## Standards Review

<!-- vibe-standards-review inputs="diff+CHANGELOG.md, CONTRIBUTING.md and README conventions (the repository has no CODING-STANDARDS.md)" -->

- **clean** — Areas checked and found compliant:
  - Version bump and changelog conventions.
  - TDD for behaviour changes.
  - Reuse of neat-core (`parse_synapse_type`, `SynapseType`) and `condition_quantise::is_if` instead of duplicating logic.
  - No new dependencies.
  - Creature validation gate and ordered insert.
  - Graft-store compatibility.
  - No existing test expectation changed.

  `CONTRIBUTING.md` marks no rule as enforced by review only. The reviewer's optional notes on the stale README rule-25 sentence and the `structural_add` table row were fixed in this diff. The combination-merge role confusion it raised is tracked by open #328.

## Test Plan

- Added in `lamarck/src/candidates.rs`:
  - `a_non_if_focus_batch_is_unchanged_by_condition_terms` pins the non-IF batch. It was captured and passing on the unchanged code before the production edits.
  - `an_if_focus_proposes_a_condition_term`
  - `a_condition_term_takes_a_structural_add_slot`: equal batch length and equal structural-add count. Positive control: the non-IF twin keeps the `scale=0.100` add and the IF batch replaces it.
  - `a_source_with_a_condition_synapse_is_not_proposed_again`
  - `a_source_connected_through_another_role_may_be_proposed`
- Added in `lamarck/src/structural.rs`:
  - `a_typed_condition_synapse_sorts_before_a_negative_one_and_validates`
  - `add_synapse_writes_an_untyped_synapse`
- Added in `lamarck/src/grafts.rs`:
  - `a_condition_term_graft_carries_its_role_and_id`
  - `an_untyped_edge_does_not_make_a_condition_graft_present`
  - `an_untyped_graft_id_and_presence_are_unchanged`
  - `a_pre_change_store_file_loads_and_replays_unchanged`: a hand-written pre-change store file.
- Added in `lamarck/tests/condition_quantise_paths.rs`, all using `check_conditions` or the frozen contract:
  - `structural_add_of_a_condition_term_is_quantised`
  - `replaying_a_condition_term_graft_requantises_on_the_run_grid`: recorded at 0.05, replayed at 0.1, with the control that the recorded condition is off the 0.1 grid.
  - `a_condition_term_beside_a_frozen_condition_synapse_leaves_it_as_built`
- Existing tests edited: none of their expectations. In `condition_quantise_paths.rs`, `incumbent()`, `generated_batch` and `finalise_each` now delegate to parameterised helpers with the same values, so the #324 tests keep their assertions.
- Branch outcomes in `fill_opening`:
  - IF focus with the proposal accepted (2x slot taken): `a_condition_term_takes_a_structural_add_slot`.
  - Non-IF focus: the pin test.
  - IF focus with the proposal not accepted (2x add kept): reached only when the batch turns the proposal away, because it is full or the #218 allocation quota is spent. Any source that refuses the condition gate also refuses the untyped add, so no generator fixture can reach this outcome on its own; it has no dedicated test.
- Fingerprint: the role hash is exercised by `an_if_focus_proposes_a_condition_term`; without it the condition add would be deduplicated away.
- Result: `./quality.sh < /dev/null` on head `66095b1` passed: fmt, clippy `-D warnings`, the full `cargo test -p neat_ai_lamarck`, and docs.

Not done / remaining risk:
- **Combination merge (#328, open).** It still keys synapses by endpoints alone. If an untyped add and a condition add from the same source both join one combination, the merge confuses them. This run left it to #328.
- **Production ranking.** It never proposes a source already linked to the focus through another role (see Essential Design Decisions).
- **CI.** Not yet observed on the pushed head.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
