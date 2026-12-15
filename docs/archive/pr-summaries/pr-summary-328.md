# PR Summary — Issue #328

## Summary

`combos::merge_candidate_deltas` now matches synapses by `(fromUUID, toUUID, type)` instead of endpoints alone, so a change to one IF role never overwrites another role's synapse from the same source. Combinations on creatures whose IF neuron takes two roles from one source are now scored instead of being dropped by validation. The same branch also carries the neat-core v0.40.1 → v0.44.1 pin move and the test changes core's `MEAN` removal and frozen-topology gate forced. Closes #328.

## Spec

### Intent and Rationale

- Every combo member is a near-clone of the incumbent, so the merge visits every synapse. The `x → h` positive synapse found the `x → h` negative one first (neat-core sorts by role), overwrote it, and the merged creature failed `IF_CONDITIONS`.
- Adding the role to `synapse_key` and using it for all three lookups (base, merged output, new-synapse check) is the smallest change. It keeps one owner for what "the same synapse" means inside the merge.

### Essential Design Decisions

- The conflict message is unchanged (`synapse {from}->{to} conflict across combo members (at variant {vi})`), as the issue requires. Two members moving different roles of one source are no longer a conflict, because they are different synapses.
- The `existing.synapse_type = …` copy is gone, because a key match now implies equal types. No Lamarck mutation retypes a synapse in place (`grep 'synapse_type = ' lamarck/src` finds none outside the old merge line). A retyped synapse would merge as a new one.
- The stack-dampening helpers (`new_synapse_contributor_counts`, `dampen_stacked_new_synapses`) still decide "new" by endpoints. That is separate work, filed as #332 (`idle-task`), and left unchanged here.

- The neat-core pin moves to v0.44.1 (`lamarck/Cargo.toml`, `Cargo.lock`), as `scripts/family-pins.sh` does in the Family Sync job. That job's `cargo test` failed on four tests, so it could not push the pin. Core 0.44.0 deliberately removed the `MEAN` squash (core #978/#982), and 0.44 added a frozen-topology gate to `prune_zero_weight_synapses`. The base decision is followed, not undone: the tests were adapted to it.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@aacf614eca89 — since 2026-12-15T04:49:57Z (issue opened) — NOT verified: `combos.rs` is named without a directory and is not a file at the root of Develop, so it was not checked. The worker's check was unverified, so I checked by hand. `gh api "repos/stSoftwareAU/NEAT-AI-Lamarck/commits?sha=Develop&since=2026-12-15T04:49:57Z&path=lamarck/src/combos.rs"` returned no commits. The same query for `INTENT.md` returned 0, and the file does not exist. Classification: **actionable**.
- Both reviewer sub-agents first failed with `You've reached your Fable limit … (HTTP 429)`. They were re-dispatched on another model and completed.

## Evidence

Backend-only change, so the evidence is the tests below. Issue numbers cited: #328 (Combo merge confuses same-source IF synapses with different roles), #324 (the path tests that found it, named in the issue), #332 (Combo stack-dampening treats a new IF role synapse from an existing source as existing — filed in this run).

```mermaid
flowchart LR
    V[variant synapse x→h positive] --> K{"synapse_key = (from, to, type)"}
    K -->|match base x→h positive| W[merge weight change]
    K -.->|old key: first x→h = negative| X[overwrite negative → two positives → IF_CONDITIONS fail]
```

## Reproduction

- **symptom** — a two-member combination on a creature whose IF branches both come from one source is skipped with `finalise: ValidationError(IF_CONDITIONS): 1000104) 'IF' should have a negative connection(s)`
- **status** — `verified` — with the new tests kept and `lamarck/src/combos.rs` production code restored from `origin/Develop`, all three regression tests failed. The integration test logged the exact error above and selected `member_indices: [0]` instead of the combo. All three pass after the fix.
- **regression test** — `lamarck/src/combos.rs::tests::merge_keeps_same_source_if_branches_when_condition_moves`, `lamarck/tests/condition_quantise_paths.rs::a_combination_on_same_source_if_branches_is_scored`

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — `synapse_key` (or the merge's lookups) include the synapse type. — evidence: `lamarck/src/combos.rs` `synapse_key` and its three uses in `merge_candidate_deltas` — reviewer: met
- **met** — A unit test in `combos.rs`: base IF with `x → h` negative and `x → h` positive, one variant moving the condition weight; the merge keeps both branch synapses unchanged and validates. — evidence: `lamarck/src/combos.rs::tests::merge_keeps_same_source_if_branches_when_condition_moves` — reviewer: met
- **met** — No change to how conflicts across members are reported. — evidence: `lamarck/src/combos.rs::tests::merge_still_reports_conflict_on_same_role` (exact message) and the existing `merge_rejects_weight_conflict` — reviewer: met
- **unrequested** — `CHANGELOG.md` Fixed entry and the `neat_ai_lamarck` 0.1.76 → 0.1.77 bump in `lamarck/Cargo.toml`/`Cargo.lock` — reviewer: unrequested — reason: CONTRIBUTING requires a changelog entry and a patch bump whenever `lamarck/src` changes
- **unrequested** — extra unit tests `merge_combines_condition_and_branch_moves_on_same_source` and `merge_still_reports_conflict_on_same_role` — reviewer: unrequested — reason: they cover a branch move beside a condition move on one source, and pin the conflict criterion
- **unrequested** — integration test `a_combination_on_same_source_if_branches_is_scored` and the reworded `incumbent()` doc comment in `lamarck/tests/condition_quantise_paths.rs` — reviewer: unrequested — reason: the test proves the issue's Expected line ("combinations on such creatures are scored instead of skipped"). The old comment said the merge keys by endpoints alone, which this fix makes false.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — Checked against CONTRIBUTING.md, because the repo has no `CODING-STANDARDS.md`: the version bump, the changelog placement, named tests that exist, and no stubs or workflow changes. Neither file names a rule as enforced by review only. Optional notes the reviewer raised and that are not acted on: the conflict message omits the role (kept, as the issue requires), and a retyped synapse would merge as a new one (no code path retypes).

## Test Plan

- Added `lamarck/src/combos.rs::tests::merge_keeps_same_source_if_branches_when_condition_moves`, `merge_combines_condition_and_branch_moves_on_same_source` and `merge_still_reports_conflict_on_same_role`.
- Added `lamarck/tests/condition_quantise_paths.rs::a_combination_on_same_source_if_branches_is_scored`, which drives `select_best_with_combinations` end to end.
- Red on base production code (new tests kept, `combos.rs` code restored from `origin/Develop`): `merge_keeps_…` failed with `input-0->h Some("negative") left: 0 right: 1`. `merge_combines_…` failed with an unexpected conflict `Err`. `a_combination_on_same_source_if_branches_is_scored` failed with `left: 1 right: 2` on `member_indices`, after logging the `IF_CONDITIONS` error. `merge_still_reports_conflict_on_same_role` passed on base: it guards the conflict criterion and is not a reproduction.
- Pin move and core 0.44 test changes, each against the base's obsolete behaviour:
  - Deleted `lamarck/src/propagate_layout.rs::tests::mean_output_propagates_blame_to_every_branch`. Obsolete behaviour: a `MEAN` output passes blame to every inward link. Remaining behaviour: `MINIMUM`, `MAXIMUM` and `IF` pass blame to the carrying links only. Covering tests: `lamarck/src/propagate_layout.rs::tests::minimum_output_propagates_blame_to_the_winning_branch` and `maximum_output_propagates_blame_to_the_winning_branch`. Core refuses the name `MEAN` at load (`retired_squash_names_are_rejected` in core).
  - Edited `lamarck/src/finalise.rs::tests::zero_edge_into_aggregate_is_kept` to use `MINIMUM`, an aggregate that still counts a zero term. The rule it pins (a zero edge into a zero-counting aggregate is kept) is unchanged.
  - Edited `lamarck/src/finalise.rs::tests::frozen_edge_guard_refuses_and_control_compacts` and `lamarck/src/grafts.rs::tests::refused_finalisation_does_not_retire_the_graft`. Obsolete behaviour: core compacted a creature that carried `frozen` flags, leaving only Lamarck's `FrozenEdges` to refuse. Remaining behaviour: core now declines to compact such a creature, and Lamarck's guard still refuses on its own. Both tests clear the `frozen` flags that core reads, so the guard is still the thing under test. In the graft test, both the guarded replay (with `FrozenEdges` parsed from the original flagged JSON) and the empty-`FrozenEdges` control replay the unflagged host, so compaction reaches Lamarck's refusal arm. The guarded replay asserts the zero graft stays in the store, and the control asserts it is retired as `redundant-zero`. Covering path::test for core's gate: `lamarck/src/finalise.rs::tests::core_frozen_topology_gate_leaves_the_candidate_uncompacted` (new).
  - Otherwise no existing test assertion was changed; the other edit to existing test code is the `incumbent()` doc comment.
- Red before the fix: `cargo test --workspace --all-features -- --test-threads=2` with the pin at v0.44.1 failed `finalise::tests::frozen_edge_guard_refuses_and_control_compacts`, `finalise::tests::zero_edge_into_aggregate_is_kept`, `grafts::tests::refused_finalisation_does_not_retire_the_graft` and `propagate_layout::tests::mean_output_propagates_blame_to_every_branch`. After the fix it passes, with 695 library tests.
- `./quality.sh < /dev/null` passed (`All quality checks passed!`) with the pin at v0.44.1 and the test changes above, including fmt, clippy `-D warnings`, the full test suite and docs.

Not done or not checked: the stack-dampening helpers still key by endpoints (filed as #332). Nothing else.
