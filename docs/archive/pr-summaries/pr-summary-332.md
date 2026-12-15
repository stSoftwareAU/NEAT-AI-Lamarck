## Summary

Combo stack-dampening now uses the combination merge's own idea of "new".
`new_synapse_contributor_counts` and `dampen_stacked_new_synapses` in
`lamarck/src/combos.rs` used to decide "absent from base" by
`(fromUUID, toUUID)`. They now use the merge's `synapse_key`
`(fromUUID, toUUID, type)`. A member that adds a new IF role synapse
(say `x → h` as `positive`) from a source that already feeds `h` in another
role (`condition`) is now counted as a contributor and dampened. Before, the
merge added it as new but dampening treated it as existing. Closes #332.

## Spec

### Intent and Rationale

- Since #328, the merge keys synapses by role. The dampening helpers still used
  the old two-part key, so "new" meant different things in the merge and in the
  dampening. Reusing the private `synapse_key` gives one owner for synapse
  identity instead of a second copy.

### Essential Design Decisions

- One key decides "new" for both helpers and the merge: `synapse_key` in
  `lamarck/src/combos.rs`. A later change to synapse identity changes all three
  together.
- The graft replay path (`lamarck/src/grafts.rs`) calls the same helpers, so it
  gets the same role-aware dampening with no further change.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@8ae0dbd3b9d5 — since 2026-12-15T11:39:32Z (issue opened) — 1 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**. The one listed commit, #333 (Issue #328), added the role-aware merge key that this issue builds on. It leaves both dampening helpers keyed by `(from, to)`, so nothing in it supersedes this issue.
- The independent reviewers were first dispatched as the defined `spec-reviewer` / `standards-reviewer` agents. Both failed with `You've reached your Fable limit` (HTTP 429). They were re-run as general-purpose sub-agents with the same briefs and inputs.

## Evidence

Backend-only change; no UI files touched. Evidence is the regression test and
the quality gate.

```mermaid
flowchart LR
    K["synapse_key (from, to, type)"] --> M[merge_candidate_deltas]
    K --> C[new_synapse_contributor_counts]
    K --> D[dampen_stacked_new_synapses]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Both helpers decide "absent from base" with `synapse_key`. — evidence: `lamarck/src/combos.rs` (`new_synapse_contributor_counts`, `dampen_stacked_new_synapses` build `base_keys` from `synapse_key`) — reviewer: met
- **met** — A unit test: base IF with `x → h` condition; two members each add a new `x → h` branch role or another new edge into `h`; the role synapse is counted and dampened. — evidence: `lamarck/src/combos.rs::tests::dampen_counts_new_if_roles_from_an_existing_source` — reviewer: met
- **unrequested** — CHANGELOG `### Fixed` entry for #332 and the doc-comment wording on both helpers — reviewer: unrequested — reason: the repository keeps a changelog entry per fix, and the doc comments described "new" with the old meaning

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — Standards source: the repository has no `CODING-STANDARDS.md`, so `CONTRIBUTING.md` was used. Checked and found compliant: the changelog entry is under Unreleased › Fixed; there is no version downgrade; the diff touches only `CHANGELOG.md` and `lamarck/src/combos.rs`; both helpers now agree with the merge key; the doc comments have no private intra-doc link; no existing test expectation changed. CONTRIBUTING marks no rule as review-only. Optional note: the patch version was not bumped here, because `version-increment.yml` bumps it on the PR.

## Test Plan

- Added `lamarck/src/combos.rs::tests::dampen_counts_new_if_roles_from_an_existing_source`. The base is an IF `h` with `input-0 → h` as `condition`. Member A adds `input-0 → h` as `positive` (0.05) and member B adds it as `negative` (0.08). The test asserts:
  - `h` has 2 contributors;
  - the report has one target `h` with `k = 2` and a pre-scaling weight sum of 0.13;
  - both role weights are scaled by `stack_dampen_scale(2)`;
  - the existing `condition` weight stays at 0.5 (the negative control: an existing role is not dampened).
- Red on unfixed code: `assertion left == right failed  left: None  right: Some(2)` at the contributor-count assertion. Green after the fix. The independent Standards reviewer reproduced the red result by reverting only the production hunks.
- Existing dampening tests are unchanged and pass. They cover an untyped new edge, a multi-edge single member, different targets, bias-only changes and a weight change on an existing edge: `cargo test --lib combos` gave 23 passed and `cargo test --lib grafts` gave 18 passed. `grafts::tests::graft_combo_dampens_stacked_same_target_weights` covers the graft caller.
- `./quality.sh < /dev/null` on the final code head: passed (`All quality checks passed!`).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
