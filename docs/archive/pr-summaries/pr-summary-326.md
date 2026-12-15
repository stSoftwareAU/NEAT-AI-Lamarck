# Adopt neat-core's shared IF-condition quantisation helpers (Issue #326)

## Summary

Lamarck now uses neat-core's IF-condition quantisation convention instead of keeping its own copy. The pin moves from neat-core `v0.40.1` to `v0.44.1`, the release that shipped stSoftwareAU/NEAT-AI-core#983. `FACTORS`, `SCHEME`, `validate_factor`, `round_to_grid`, `on_grid`, `condition_terms` and `normalised_condition` in `lamarck/src/condition_quantise.rs` are now re-exports of neat-core items under their old names. Lamarck keeps only policy: the seeded draw and its salt, the changed-condition decision, snapping and neighbour moves, the frozen skip and the tags. A literal seed → factor test was committed before the swap, and it shows the draw did not move. The new pin also brings two core contract changes. For #977 the tests and docs were updated. For #964 the finaliser now hands core a copy with the `frozen` marks cleared, so frozen-marked candidates are still pruned of new redundant exact-zero synapses (see Essential Design Decisions). Closes #326.

## Spec

### Intent and Rationale

- The NEAT-AI family should have one owner for the factor list, scheme, factor validation, grid rounding, condition terms and normalised form. neat-core `v0.44.1` exports them (`neat_core::condition_quantise`), so Lamarck re-exports them instead of keeping copies.
- Core's `condition_terms` and `normalised_condition` scan the whole creature they are given on every call. Lamarck's private `Index` now hands them a small view holding one IF neuron, its condition synapses and their source neurons (`Index::view`). Per-condition work stays linear in the condition's size, while the coefficients and normalisation come from core.

### Essential Design Decisions

- Core's validator does not know Lamarck's CLI flag, so `resolve` adds it to the error: `--quantise-factor: <core's reason>`. In `resolve_is_deterministic_and_covers_all_factors`, the check that the message contains `--quantise-factor` moved from `validate_factor(bad)` to `resolve(Some(bad), 1)`. The expected text is unchanged.
- Two small parts of the rule stay local, because core's public API does not expose them. `Index::const_bias` gives a constant's bias, which Lamarck needs to turn a snapped value back into a weight and to spot a zero-bias constant. `thresholds_set_scale` says whether core took the scale from all terms. Both follow core's documented rule, a `constant` neuron with a finite bias and a fallback only when no non-constant term is non-zero and finite. The existing grid and zero-bias tests would fail if they drifted.
- The pin bump brings neat-core #977, so `MEAN` is now rejected on load. In `finalise.rs`, `zero_edge_into_aggregate_is_kept` now uses `MAXIMUM`, another aggregate where a zero term counts. The `MEAN` backprop test in `propagate_layout.rs` is deleted because that behaviour no longer exists. The README aggregate section and the `propagate_layout` module doc no longer list `MEAN`.
- The pin bump also brings neat-core #964. `prune_zero_weight_synapses` and `cleanup_creature` now return a frozen-marked creature unchanged when pruning would break its frozen topology, and `parse_creature_json` now keeps `frozen` marks, so candidates cloned from a production incumbent carry them. Left alone, that would send a frozen-marked candidate with a new redundant exact-zero synapse to the scorer uncompacted, breaking the README promise that no scored creature adds one. To keep the base contract, `finalise.rs` now hands core a copy with its `frozen` marks cleared (`prune_zero_weight_synapses` / `cleanup_creature` wrappers), so core prunes as it did at `v0.40.1`. It then copies the marks back onto the structure that survives (`restore_frozen_marks`), and Lamarck's own `FrozenEdges::breach` check after compaction decides, refusing as on the base. The frozen-guard tests in `finalise.rs` and `grafts.rs` use frozen-marked candidates and hosts again, as on the base, with unchanged assertions.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@aacf614eca89, milestone/320-lamarck-if-condition-quantisation-follow-throu@38efb40f1e55. Classification: **actionable**. The listed commits are #323 (adds `condition_quantise.rs`, the precondition), #324 (the constant-term rule core now matches), #325 and family syncs. None of them supersedes adopting core's helpers. The two paths the record marked NOT checked are in other repositories: I read `neat-core/src/condition_quantise.rs` at tag `v0.44.1` directly, and Forests was not changed.
- stSoftwareAU/NEAT-AI-core#983, opened by an earlier run of this issue, merged on 2026-12-15 at 12:07 UTC and was released as `v0.44.1` at 12:08 UTC. That release unblocked Step 2. `v0.44.1` is core's newest release tag.
- Core's `round_to_condition_grid` returns `x` unchanged once `|x / factor| >= 2^52`, where the old local code cast to `i64`. No condition coefficient in Lamarck's range reaches that, and no test does.
- Owner direction on #320 (Engineering Principle 14) asks Lamarck to use shared Rust/core numerical helpers and to keep factor selection as experiment policy. This change does that, and it conflicts with nothing in the sub-issue.

## Evidence

Backend/library change; no UI files touched.

```mermaid
flowchart LR
    C["neat-core v0.44.1<br/>factors, scheme, validate,<br/>grid rounding, terms, normalised"] --> V["Index::view<br/>(one IF condition)"]
    V --> L["Lamarck policy<br/>seeded draw + salt, changed-condition,<br/>snap / neighbour, frozen skip, tags"]
```

- `lamarck/src/condition_quantise.rs::tests::resolve_draws_pinned_factors_for_fixed_seeds`: seeds 0, 1, 2, 3, 7, 42, 12345 and `u64::MAX` map to 0.025, 0.025, 0.01, 0.1, 0.01, 0.01, 0.05 and 0.025. It was committed in `3c1856d` before the swap and passes unchanged at the head.
- `grep -rnE 'const (FACTORS|SCHEME)\b|fn (validate_factor|round_to_grid|on_grid|condition_terms|normalised_condition)\b' lamarck/src` prints nothing at the head.
- Issues cited in the diff: neat-core#964 "Round-trip frozen neurons and synapses and keep their topology fixed"; neat-core#977 "Reject the MEAN squash on load (phase 2 of #975)"; #326 "Adopt neat-core's shared IF-condition quantisation helpers".

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — `lamarck/src/` contains no definition of `const FACTORS`, `const SCHEME`, `fn validate_factor`, `fn round_to_grid`, `fn on_grid`, `fn condition_terms` or `fn normalised_condition`; each is a `neat_core` item, imported or re-exported — evidence: `lamarck/src/condition_quantise.rs` (`pub use neat_core::{CONDITION_QUANTISE_FACTORS as FACTORS, …}`), grep above prints nothing — reviewer: met
- **met** — Every existing test in `lamarck/src/condition_quantise.rs`, `lamarck/src/finalise.rs` and `lamarck/tests/condition_quantise_paths.rs` passes with its expected values unchanged (the same grid points and the same tag strings) — evidence: `./quality.sh` on the head; `lamarck/tests/condition_quantise_paths.rs` is untouched and no grid point or tag string changed — reviewer: partial — reason: the reviewer counted three edited tests. The `--quantise-factor` check moved from `validate_factor` to `resolve` with the same expected text, and the `finalise.rs` fixture edits answer core #977 and #964, not quantisation. No expected value changed; the frozen-guard test only gained assertions, so I departed from the reviewer's verdict.
- **met** — The seed → factor literal test passes before and after the swap — evidence: `lamarck/src/condition_quantise.rs::tests::resolve_draws_pinned_factors_for_fixed_seeds`, run green at `3c1856d` (before the swap) and on the head — reviewer: met
- **met** — `lamarck/Cargo.toml` pins a released neat-core tag (not a branch, revision or path) — evidence: `lamarck/Cargo.toml` `tag = "v0.44.1"`, `Cargo.lock` `tag=v0.44.1#fedfe41` — reviewer: met
- **met** — `./quality.sh` passes — evidence: run on the final head, exit 0, "All quality checks passed!" — reviewer: missing — reason: the reviewer could not run the gate; I ran it here on the head and it passed.
- **unrequested** — The `MEAN` test is deleted and `MEAN` is removed from the README aggregate section and the `propagate_layout` module doc — reviewer: unrequested — reason: the required `v0.44.1` pin brings neat-core #977, which rejects `MEAN` on load.
- **unrequested** — `Finaliser` hands neat-core's pruning and cleanup a copy with the `frozen` marks cleared, copies them back afterwards, and adds tests for this — reviewer: unrequested — reason: the required pin brings neat-core #964, which would otherwise leave a frozen-marked candidate's redundant zero edge unpruned; this keeps the base finalisation contract. (Added after the reviewer pass, in answer to the pre-PR verifier.)
- **unrequested** — An invalid `--quantise-factor` error now reads `--quantise-factor: <core's reason>` — reviewer: unrequested — reason: this follows from using core's validator, which the issue requires.
- **unrequested** — `Index::view` builds a per-condition creature view — reviewer: unrequested — reason: it keeps core's whole-creature scan linear in the condition's size; this is an implementation detail with no behaviour change.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`. The reviewer was given `CONTRIBUTING.md` and the README sections it points to.

- **violation** — An edited test no longer failed without the code it is named for: the frozen half of `refused_finalisation_does_not_retire_the_graft` still replayed onto the frozen-flagged host, so core #964 rather than Lamarck's guard kept the graft — evidence: `lamarck/src/grafts.rs:1551` — reason: fixed in this diff. The finaliser now prunes with the `frozen` marks cleared, so core #964 no longer keeps the graft and the test is back to its base form, replaying onto the frozen-marked host. Its second half, with `FrozenEdges::default()`, retires the graft as `redundant-zero`, so the first half's refusal comes from Lamarck's guard.
- **clean** — Checked and compliant: the version bump (0.1.77 → 0.1.78, lockfile matches), the CHANGELOG entry under `[Unreleased]` (a review-only rule), the single-line neat-core tag pin, docs following the code (no "no shared helper" text left, MEAN removed), and the edited tests' dependence on their code (`resolve_is_deterministic_and_covers_all_factors`, `zero_edge_into_aggregate_is_kept`, `frozen_edge_guard_refuses_and_control_compacts`). Optional notes: (1) the reviewer worried about an infinite coefficient in `thresholds_set_scale`. That case cannot arise, because core's normalisation returns `None` there, exactly as the old `scale_of` did, so the predicate is never consulted. (2) It flagged the core 2^52 rounding edge, recorded above. (3) It noted a stale README `v0.22.5` example; that text predates this diff.

## Test Plan

- Added `lamarck/src/condition_quantise.rs::tests::resolve_draws_pinned_factors_for_fixed_seeds`, which pins seed → factor. It was written and run green against the pre-swap code.
- Added `lamarck/src/finalise.rs::tests::frozen_marked_candidate_still_reaches_core_pruning`. Core alone removes nothing from the frozen-marked candidate (#964), but the finaliser's wrapper prunes its zero edge.
- Added `lamarck/src/finalise.rs::tests::compaction_keeps_frozen_marks_on_surviving_structure`. A compacted candidate keeps the `frozen` mark on its surviving frozen neuron.
- Edited `resolve_is_deterministic_and_covers_all_factors`. It still asserts `validate_factor(bad)` is an error for 0, -1, NaN and 1.5. The `--quantise-factor` text is now asserted on `resolve(Some(bad), 1)`, which owns the flag. No assertion was lost.
- Edited `zero_edge_into_aggregate_is_kept`: `MEAN` → `MAXIMUM`, because core #977 made `MEAN` unloadable. It still asserts `Kept` for a zero edge into an aggregate where a zero term counts.
- Edited `frozen_edge_guard_refuses_and_control_compacts`. The candidate is the frozen-marked clone, as on the base. It asserts the candidate carries a mark, gets `Refused` with the guard and `Compacted` without it (the zero edge gone), and the shared builder `frozen_candidate` was extracted.
- `lamarck/src/grafts.rs::tests::refused_finalisation_does_not_retire_the_graft` is back to its base form (frozen-marked host) and passes.
- Red check: with the wrappers calling neat-core directly on the marked creature and `restore_frozen_marks` skipped, `frozen_edge_guard_refuses_and_control_compacts`, `frozen_marked_candidate_still_reaches_core_pruning` and `compaction_keeps_frozen_marks_on_surviving_structure` all failed. Restoring the code made them pass.
- Removed `lamarck/src/propagate_layout.rs::tests::mean_output_propagates_blame_to_every_branch`. `MEAN` creatures no longer load in neat-core `v0.44.1` (#977), so that behaviour is gone. The `MINIMUM` and `MAXIMUM` aggregate tests remain.
- `./quality.sh < /dev/null` on the final head: passed (exit 0, "All quality checks passed!", no failed tests).

Not done or not checked: I did not open a PR in NEAT-AI-Forests (out of scope; Forests keeps its own copy). I did not measure runtime for `Index::view`. Marks are copied back by neuron UUID and by synapse `(fromUUID, toUUID, type)`. If a candidate has duplicate rows for one key with different marks, the last one wins.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
