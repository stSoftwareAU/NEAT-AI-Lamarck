## Summary

Creatures Lamarck writes after an accept now keep the input's `frozen` flags.
`CreatureMeta` carries the input's frozen set, reusing the `FrozenEdges` parse
that `--neutral-prune` already has. `creature_value_with_meta` re-attaches
`"frozen": true` by identity to each neuron and synapse still present. That
covers `best.json`, `winners/winner-NNNN.json` and each batch's
`baseline.json`. Closes #313

## Spec

### Intent and Rationale

- neat-core's `CreatureExport`, `NeuronExport` and `SynapseExport` have no
  `frozen` field. Before this change the flag was lost from every write after
  the first accept. A later neat-core compaction or `--neutral-prune` run
  would then treat that structure as eligible.
- The fix follows the existing `neurons[].tags` pattern (issue #187): read the
  flags once from the source JSON, then re-attach them by identity on write.

### Essential Design Decisions

- There is one frozen parser. `FrozenEdges::from_creature_json` in
  `lamarck/src/neutral_prune.rs` owns it. New `is_frozen_neuron` and
  `is_frozen_synapse` own exact membership, and `blocks` now calls them.
- A neuron is identified by `uuid` and a synapse by
  `(fromUUID, toUUID, type)`, never by position. Only structure still present
  in the written creature is marked. Removed structure is never re-created,
  and nothing the source did not freeze gains a `frozen` key.
- As before, only a boolean `true` counts as frozen. This is the rule
  `FrozenEdges` already applied for `--neutral-prune`.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@b65aec468e6c — since 2026-12-10T04:32:25Z (issue opened) — 1 overlapping, 0 cited by an owner, 0 delivered by this issue — INCOMPLETE. Classification: **actionable**. The one overlapping commit, `5d94440` (#311), only adds the `NeutralPrune` arm to `strategy_emoji` in `lamarck/src/tags.rs` (read with `gh api …/commits/5d94440a6132`), so nothing in it contradicts this issue. The paths the record left unchecked (`best.json`, `creature.rs`, `run.rs`, `winners/…`) are runtime outputs or files resolved here to `lamarck/src/run.rs` and neat-core's `creature.rs`. Neither has a commit since the issue that touches frozen handling.
- neat-core v0.37.6 (the pinned tag) accepts two synapses with the same
  endpoints that differ only by `type`. The tags fixture relies on that to show
  the flag follows the type.

## Evidence

Backend/CLI change only, so there is no UI to capture.

```mermaid
flowchart LR
    S["source creature.json<br/>frozen on neurons[] / synapses[]"] --> F["FrozenEdges::from_creature_json"]
    F --> M["CreatureMeta.frozen"]
    S --> C["CreatureExport<br/>(no frozen field)"]
    C --> W["creature_value_with_meta"]
    M -->|reattach_frozen_flags by identity| W
    W --> B["best.json / winners/ / baseline.json"]
```

- `lamarck/src/tags.rs`: new `frozen` field on `CreatureMeta`, new
  `reattach_frozen_flags`, and updated module and function doc comments.
- `lamarck/src/neutral_prune.rs`: `FrozenEdges` now derives `Eq` and gains
  `is_frozen_neuron` and `is_frozen_synapse`. Its doc comment covers both
  uses.
- `README.md`: the **Provenance survives the write** section and its diagram
  now cover frozen flags. `CHANGELOG.md` has a `### Fixed` entry.

## Test Plan

- `lamarck/src/run.rs::best_json_and_winners_preserve_frozen_flags` (new,
  end to end):
  - **Fixture:** an input freezes neuron `h1` and synapse `h1 -> o1`.
    `run_optimisation` runs with `ScriptedScorer`.
  - **Positive control:** the test asserts `acceptances >= 1`, so `best.json`
    is a rewrite and not the verbatim source copy.
  - **Assertions:** `best.json` and the `winners/` copy carry
    `"frozen": true` on `h1` and on `h1 -> o1`. They carry no `frozen` on
    `o1` or on `input-0 -> h1`.
  - **Red run:** with `tags.rs` and `neutral_prune.rs` restored to
    `origin/Develop`, the test failed at `run.rs:4756` (`left: Null`,
    `right: true`). It passes at the head.
- New `lamarck/src/tags.rs` tests:
  - `serialize_reattaches_frozen_flags_by_identity` checks the pretty and
    compact forms. The frozen neuron and the frozen untyped `input-1 -> o1`
    are marked. The same-endpoint `type: positive` synapse and every other
    neuron or synapse get no key. The output parses back to the same creature.
  - `frozen_flags_survive_reordering` reverses the neurons and synapses, and
    the flags follow identity.
  - `frozen_flags_do_not_resurrect_removed_structure` drops the frozen
    synapse. It is not re-created, and no survivor gains a `frozen` key.
  - `creatures_without_frozen_flags_gain_none` uses unfrozen inputs, and no
    `frozen` key appears. It is a no-regression guard and was green on base
    too.
  - The other three tests failed on the unfixed code with `left: Null`,
    `right: true`.
- The existing `neutral_prune` tests (13) and `finalise` tests (16) pass. They
  cover `blocks`, which now calls the new membership methods.
- No existing test was edited.
- `./quality.sh < /dev/null` passed on the code commit `84dd55a` ("All quality
  checks passed!", 1092 tests passed, 0 failed).

## Not done

None.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
