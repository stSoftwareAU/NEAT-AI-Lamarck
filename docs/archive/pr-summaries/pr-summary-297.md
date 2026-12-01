# PR Summary — Issue #297

## Summary

Compaction migration 4E for Lamarck. This PR records an audit showing that
Lamarck has no structural compaction of its own, so there was nothing to route
to core. It also moves the `neat-core` pin to `v0.27.0`, the release that
publishes the shared `compact_creature` entry point (NEAT-AI-core#779, closed
2026-12-01). No source changes. Closes #297.

## Spec

### Intent and Rationale

- The parent contract (NEAT-AI-core#775) says a repository that does not
  compact must not gain new runtime compaction. Its job is to audit and verify
  compatibility. The audit below found no duplicate compaction, so the
  deliverable is the pin plus this record.
- The pin moved through `scripts/family-pins.sh`, the family's normal pin
  path. It is a released tag, not an unmerged PR or a pre-release.

### Essential Design Decisions

- No `compact_creature` call site was added. Lamarck optimises weights and
  grows structure, and it never compacts. Adding a call would be the "new
  compaction call site" the issue forbids.
- The `lamarck/Cargo.toml` `version` is left for `version-increment.yml`.
  `scripts/bump-lamarck-version.sh` compares `origin/Develop...HEAD`, so CI
  bumps the patch on the PR as it does for every pin move.

### Undiscoverable Facts

- The core diff from `v0.26.5` to `v0.27.0` touches one source file,
  `neat-core/src/prune_cleanup.rs` (the `cleanup_creature` engine). Core
  reaches that file only from its compaction and prune modules, and Lamarck
  imports none of them.
- NEAT-AI-core#779 landed through PRs #812, #813, #816, #824, #840 and #852,
  and was released as `v0.27.0` (commit `b957a34`).

## Evidence

Purely backend and dependency work, so there is no UI evidence.

### Audit: structural, graft, follow-up and memetic code

Every place where production Lamarck code removes structure, checked at the
head commit:

| Site | What it does | Compaction? |
|---|---|---|
| `lamarck/src/structural.rs:989` | Undoes a neuron insert when the bridge would break forward-only order | No: rollback of Lamarck's own mutation |
| `lamarck/src/structural.rs:1022`–`1023` | Undoes a whole bridge that `validate_creature` refused | No: rollback |
| `lamarck/src/structural.rs:1060` | `split_incoming_synapse` replaces one edge with a neuron and two edges, then calls `prune_memetic` | No: a mutation that grows structure |
| `lamarck/src/memetic.rs:51` | `prune_memetic` calls `CreatureExport::prune_memetic` in `neat_core::creature_validate` | Already in core |
| `lamarck/src/grafts.rs:256` | Retires a graft from the graft *store* | No: memory bookkeeping, not creature structure |
| `lamarck/src/followup.rs:972` | `synapses.remove` | Test-only: inside `#[cfg(test)]` from line 541 |

Core's compaction rules (complement bypass, identity-chain fold, constant `IF`
collapse, constant folding and merging, parallel-bridge merge, backward-synapse
removal, large-weight simplification, zero-weight prune, orphan and
dead-subgraph cleanup, and unused-neuron removal) have no counterpart in
`lamarck/`. A search of `lamarck/src`, `lamarck/examples` and `lamarck/tests`
for those rule and primitive names found no implementation. Every "compact" in
`candidates.rs`, `tags.rs` and `run.rs` means one-line JSON output
(issue #114), not structural compaction.

### Pin and compatibility

- `lamarck/Cargo.toml:34`:
  `neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.27.0" }`.
- `Cargo.lock` resolves to
  `git+https://github.com/stSoftwareAU/NEAT-AI-core?tag=v0.27.0#b957a343cb97ef972739842798efb77e1f509c9b`.
  The neat-core entry is the only lock change. No other package or transitive
  dependency moved.
- Memetic handling: `CreatureExport::prune_memetic` and
  `MemeticExport::prune_to` are unchanged between the two tags. The memetic
  tests (`lamarck/tests/memetic_prune.rs`, `lamarck/src/memetic.rs` unit tests)
  pass on `v0.27.0`.
- Performance: no regression is possible from this change. No code that
  Lamarck reaches changed between the tags: the propagate, compile, training
  data, validation and memetic paths are byte-identical in source, and the one
  changed file is reachable only through compaction and prune entry points
  that Lamarck does not call. I took no timing comparison, because the source
  diff already settles it.

```mermaid
flowchart LR
    L[Lamarck mutations] -->|split edge| M[prune_memetic]
    M --> C[neat_core CreatureExport::prune_memetic]
    L -.->|no call| K[neat_core::compact_creature]
```

## Test Plan

No tests were added or changed. The existing suite is the compatibility check
for the new pin.

- `./quality.sh < /dev/null` on the head commit `3471bbe`: passed ("All quality checks
  passed!"). Its 41 `cargo test` result lines total 1031 passed, 0 failed and
  1 ignored.
- `cargo clippy --all-targets -- -D warnings`: passed against
  `neat-core v0.27.0`.

Not checked: CI on the PR, including the version bump from
`version-increment.yml`. No timing benchmark was run, for the reason given
under Performance.
