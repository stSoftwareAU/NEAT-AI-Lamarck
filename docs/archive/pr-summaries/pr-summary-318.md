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
- **Refit (assumption):** Lamarck has no separate refit command. A candidate
  that changes exactly one frozen value, to a finite value, is treated as the
  issue's "explicit refit: one caller-supplied finite value per candidate";
  Lamarck scores it like any other candidate. A candidate that changes two or
  more frozen values, or sets one to a non-finite value, is refused. Each
  candidate is judged on its own, so refusing one value never drops another.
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

- `lamarck/src/neutral_prune.rs`: adds `FrozenEdges::breach`, and the
  `FrozenEdges` doc comment now names this use.
- `lamarck/src/finalise.rs`: `decide` calls `breach` first, then again on the
  compacted creature (replacing the old frozen-edge loop). The module header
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
- New `lamarck/src/finalise.rs` tests drive the real `Finaliser`. Each refusal
  test asserts the specific reason and checks that the same candidate is
  `Kept` with no frozen set:
  - `frozen_neuron_removal_is_refused`
  - `frozen_neuron_squash_and_type_changes_are_refused`
  - `synapse_added_on_frozen_neuron_is_refused`
  - `synapse_retargeted_off_frozen_neuron_is_refused`
  - `unfrozen_weight_touching_frozen_neuron_is_not_a_frozen_value` (kept)
  - `single_finite_refit_is_kept` (one weight, then one bias)
  - `two_frozen_values_in_one_candidate_are_refused`
  - `non_finite_refit_is_refused` (infinity and NaN, weight and bias)
  - `refused_refit_does_not_drop_another`: a batch of refit A, a two-value
    candidate and refit B keeps A and B in order, and the tally records one
    refusal.
- Existing tests left unedited that cover the replaced rule:
  `frozen_edge_guard_refuses_and_control_compacts` (the compaction refusal
  still names `frozen`), `grafts::tests::refused_finalisation_does_not_retire_the_graft`,
  `neutral_prune_never_removes_a_frozen_edge_end_to_end` and
  `best_json_and_winners_preserve_frozen_flags`. All pass. No existing test
  was edited.
- `lamarck/tests/readme_contract.rs::readme_glosses_squash_where_it_is_first_used`
  failed on the first gate run, because the new paragraph became the first
  use of `squash`. The paragraph now glosses it, and the test passes.
- `./quality.sh < /dev/null` passed on `ad74996` ("All quality checks
  passed!").

## Not done

None. GitHub CI has not been observed on this branch yet.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
