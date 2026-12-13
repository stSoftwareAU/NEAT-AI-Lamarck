## Summary

Lamarck now leaves the input's frozen structure in place. Every creature it
scores (ordinary candidates, follow-ups, neutral-prune removals, combos and
graft replays) passes through `Finaliser::decide`. That method now refuses
any candidate that breaks the frozen contract against the incumbent, before
and after zero-weight compaction. The rule is owned by the new
`FrozenEdges::breach` in `lamarck/src/neutral_prune.rs`. The `frozen` field
already survives the write (issue #313). Closes #318

## Spec

### Intent and Rationale

- Since #313, a creature's `frozen` marks survive the write. Before this
  change Lamarck still mutated the topology they mark: a growth run grew
  three neurons around a frozen neuron and dropped its `h1 -> o1` synapse
  (see Test Plan).
- The finaliser is the single choke point every scored creature already
  passes, so the guard lives there and no generator needs a copy of it.

### Essential Design Decisions

- **Topology:** a frozen neuron keeps its uuid, `type` and `squash`. No
  synapse on frozen structure is added, removed or retargeted. That covers a
  frozen synapse and any synapse into or out of a frozen neuron (the existing
  `FrozenEdges::blocks` set). A synapse is identified by
  `(fromUUID, toUUID, type)`, so changing its type counts as retargeting it.
- **Frozen values:** the bias of a frozen neuron and the weight of a frozen
  synapse. The weight of an unfrozen synapse that merely touches a frozen
  neuron is not a frozen value: the issue fixes that synapse's topology, not
  its weight.
- **Refit (explicit, caller-supplied):** Lamarck's own optimisation never
  changes a frozen value: `FrozenEdges::breach` takes `refit: Option<&FrozenRefit>`
  and, with `None` (every ordinary, follow-up, neutral-prune, combo and graft
  candidate), refuses any candidate whose frozen bias or weight differs, to any
  value. A caller makes the issue's "explicit refit: one caller-supplied finite
  value per candidate" through `Finaliser::finalise_refit(candidate, &FrozenRefit
  { target, value })`, where `target` is `FrozenTarget::Bias(uuid)` or
  `FrozenTarget::Weight { from_uuid, to_uuid, synapse_type }`. The candidate
  must change exactly that frozen target to exactly `value` and nothing else
  frozen; a non-finite `value`, a target that is not a frozen value of the
  incumbent, a different value or target, or a second frozen change is refused.
  Each candidate is judged on its own, so refusing one never drops another.
  Lamarck has no CLI or run-loop request for a refit yet: `finalise_refit` is
  the library entry point, and the run loop only ever uses the no-refit path.
  The failed-candidate cache skips only values within its tolerance of one
  already rejected.
- **Replaced rule:** the old check refused only a compaction that removed a
  frozen edge. It is replaced by `breach` on the compacted creature, so
  compaction can no longer remove or alter any frozen structure either.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@14f8e61c72f1 — since 2026-12-12T23:22:32Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- The issue mirrors stSoftwareAU/NEAT-AI-core#964 (open), "Round-trip frozen
  neurons and synapses and keep their topology fixed". Core's contract is the
  same: a frozen synapse's weight stays as stored unless the caller passes
  one new finite value through an explicit refit.

## Evidence

This is a backend and CLI change only; there is no UI.

```mermaid
flowchart LR
    G["generators / follow-ups / neutral-prune<br/>combos / graft replay"] --> F["Finaliser::decide"]
    F -->|"FrozenEdges::breach(incumbent, candidate)"| R["Refused(reason)<br/>logged, not scored"]
    F -->|no breach| Z["zero-weight compaction"]
    Z -->|"breach on compacted creature"| R
    Z --> S["scorer"]
```

- `lamarck/src/neutral_prune.rs`: adds `FrozenEdges::breach`, `FrozenRefit`
  and `FrozenTarget`, and the `FrozenEdges` doc comment now names this use.
- `lamarck/src/finalise.rs`: `decide` calls `breach` first (no refit for `finalise`, the caller's refit
  for `finalise_refit`), then again on the compacted creature (replacing the old frozen-edge loop). The module header
  and the `Finalised::Refused` doc are updated.
- `README.md`: a new paragraph after the finalisation paragraph states the
  contract, and the `finalise.rs` layout comment names the guard.
  `CHANGELOG.md`: a `### Fixed` entry.
- A refused candidate is logged through the existing paths: a run candidate
  as `finalise: dropped candidate '…': <reason>`, and a graft as
  `graft …: not replayed: <reason>`. A refused graft stays in the store, as
  with any finaliser refusal.

## Test Plan

- `lamarck/src/run.rs::frozen_topology_survives_a_growth_run` (new, end to
  end): runs `run_optimisation` with `GrowthScorer`, which rewards any
  candidate with more neurons.
  - Control: with no frozen flags, `acceptances >= 1` and `best.json` grew.
  - Guarded run: with every neuron frozen, `best.json` has exactly the input's
    neurons (uuid, type, squash) and synapse keys.
  - Red run: with `lamarck/src/finalise.rs` and `lamarck/src/neutral_prune.rs`
    restored to `origin/Develop`, the test failed at
    `assert_eq!(topology_of(&best), topology_of(&input))`. The best creature
    had five neurons (three grown, squash ABSOLUTE) and had lost `h1 -> o1`.
    It passes at the head.
- `lamarck/src/run.rs::ordinary_run_leaves_frozen_values_unchanged` (new,
  end to end, review fix): `ValueChangeScorer` rewards any candidate that
  changes `h1`'s bias or the `h1 -> o1` weight. Control without frozen flags
  changes a value; with `h1` and `h1 -> o1` frozen, the best creature keeps
  both exactly. Red run: with the no-refit branch of `breach` returning `None`,
  the test failed at `frozen weight of h1 -> o1` (the weight became
  1.0044593408108171), so ordinary generated candidates did change frozen
  values; it passes at the head.
- New `lamarck/src/finalise.rs` tests drive the real `Finaliser`. Each refusal
  test asserts the specific reason and checks that the same candidate is
  `Kept` with no frozen set:
  - `frozen_neuron_removal_is_refused`
  - `frozen_neuron_squash_and_type_changes_are_refused`
  - `synapse_added_on_frozen_neuron_is_refused`
  - `synapse_retargeted_off_frozen_neuron_is_refused`
  - `unfrozen_weight_touching_frozen_neuron_is_not_a_frozen_value` (kept)
  - `ordinary_candidate_cannot_change_a_frozen_value` (one frozen weight, then
    one frozen bias, both finite: refused as `outside an explicit refit`, also
    through `finalise_candidates`)
  - `explicit_refit_of_the_named_value_is_scored` (weight, then bias: `Kept`)
  - `refit_must_match_the_requested_target_and_value` (wrong value, wrong
    target, unfrozen target)
  - `refit_may_not_carry_a_second_change` (and topology is still guarded)
  - `non_finite_refit_is_refused` (infinity, negative infinity and NaN, weight
    and bias)
  - `refused_refit_does_not_drop_another`: refit A, a two-value refit and refit
    B give `Kept`, `Refused`, `Kept`, and the tally records one refusal.
- Existing tests left unedited that cover the replaced rule:
  `frozen_edge_guard_refuses_and_control_compacts` (the compaction refusal
  still names `frozen`), `grafts::tests::refused_finalisation_does_not_retire_the_graft`,
  `neutral_prune_never_removes_a_frozen_edge_end_to_end` and
  `best_json_and_winners_preserve_frozen_flags`. All pass. No existing test
  was edited.
- `lamarck/tests/readme_contract.rs::readme_glosses_squash_where_it_is_first_used`
  failed on the first gate run, because the new paragraph became the first
  use of `squash`. The paragraph now glosses it, and the test passes.
- `./quality.sh < /dev/null` passed on the review-fix working tree ("All
  quality checks passed!"), including `cargo fmt`, clippy with
  `-D warnings`, the unit tests and markdownlint.

## Not done

No CLI flag or run-loop request produces a refit yet: `Finaliser::finalise_refit`
is the library entry point for a caller, and the run loop uses only the
no-refit path, so ordinary optimisation cannot change a frozen value. GitHub CI
has not been observed on the review-fix head yet.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
