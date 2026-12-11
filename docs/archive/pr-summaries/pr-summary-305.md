## Summary

Restored the opt-in `--neutral-prune` arm (default off, crate 0.1.66) and
recorded a second paired A/B. PR #310 measured the arm from a random synthetic
incumbent, where it lost (4 of 9 pairs), and removed the code. This PR measured
it from a pre-trained incumbent, which is the late-stage case the hint targets.
There the arm gained in 6 of 6 pairs, a mean of +0.00032 full-corpus score per
240 s run (about +0.0048 per hour), with lower error in every pair and never
more synapses. That is the issue's retain condition, so the code removed in
`8a24005` comes back unchanged. One fix is added: when nominated removals take
ordinary slots, a mirrored ±δ pair cut in half is now unpaired, not left
half-recorded. A follow-up pass moved the full-corpus error gate into
`neutral_prune::gate_prune_scores`. Each round's journal now lists every scored
removal's error, score and synapse-count deltas, together with confirmed
improvements and the removals' marginal scorer cost. A synthetic regression
shows a necessary synapse with a nonzero source mean being refused end to end.
A synapse the creature file marks `frozen`, or one touching a `frozen` neuron,
is now never hinted or removed. Several criteria remain partial (below). Part
of #305

## Spec

### Intent and Rationale

- The hint fires when a scored perturbation moves an edge materially but leaves
  raw error unchanged. In a creature still training from random weights, few
  perturbations are neutral and ordinary strategies dominate, so the first A/B
  could not test the hypothesis. A pre-trained incumbent can.
- The code is restored exactly as it was before the removal: the reverse of
  `8a24005`'s `lamarck/src` changes, applied cleanly to `Develop`. That keeps
  the measured binary and the shipped code the same implementation.

### Essential Design Decisions

- The arm stays opt-in and the default is unchanged. The evidence is one
  synthetic incumbent, so turning it on by default needs a production
  measurement first.
- The pre-trained incumbent was chosen after the first A/B failed. Both A/Bs
  are recorded side by side in `docs/neutral-prune-economics.md`, and neither
  is hidden.
- Confound check: the gain is not explained by smaller batches running faster.
  `on` ran 866–897 experiments per 240 s run against 854–874 for `off`. Total
  acceptances were higher in `on` (36–81 against 24–45), while `neutral_prune`
  itself won only 2–4 times per run. So part of the gain is downstream of the
  pruned incumbents, and the mechanism split is not measured.
- Frozen edges: `CreatureExport` carries no `frozen` flag and neat-core
  v0.31.11's `prune_synapse` has no frozen check, so Lamarck reads the flags
  itself. `neutral_prune::FrozenEdges::from_creature_json` takes the `frozen`
  keys on `neurons[]` and `synapses[]` from the input creature's raw JSON (the
  same keys neat-core's compaction tags parse) once at run start. The
  `NeutralPruneLedger` holds it. `detect_neutral_hints` skips a blocked edge and
  `build_prune_candidate` declines it with `PruneDecline::Frozen`. An edge is
  blocked when it is frozen under `(fromUUID, toUUID, type)`, or when either
  endpoint neuron is frozen. The set is not re-read after an acceptance, since
  UUIDs are stable and an accepted creature's export drops the flag.
- The mirror fix follows `push_mirror`'s convention ("a full batch … leaves an
  honest, unpaired candidate"): a kept half whose twin was cut gets
  `mirror: None`.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@739301e01d3d — since 2026-12-07T00:52:09Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**. PR #310 (merged, `Part of #305`) had already delivered the implementation, the first A/B and its removal.
- Both A/B binaries were built from `11204dd` (the pre-removal commit) and a
  NEAT-AI-scorer `Develop` release build, both without LTO to fit the run
  budget. The A/B was not re-run on this branch's head.
- The production creature and corpus are not on this host. The issue asks for
  public synthetic fixtures only, so `docs/evidence/neutral-prune/gen.py` is the
  benchmark.

## Evidence

Backend experiment, with no UI files.

- **Pre-trained A/B:** the incumbent was `gen.py`'s creature after 600 s of
  current Lamarck (`--seed 305 --candidates 24`): 0.984845 score, 353 synapses.
  Pairs ran `ab.sh … 240` for seeds 1–6, two pairs at a time. Raw scores are in
  `docs/evidence/neutral-prune/results-pretrained.log`.

  | Seed | On − off (per run) | Synapses off / on |
  |------|--------------------|-------------------|
  | 1 | +0.0000189 | 358 / 353 |
  | 2 | +0.0001303 | 354 / 350 |
  | 3 | +0.0006413 | 354 / 351 |
  | 4 | +0.0005323 | 353 / 353 |
  | 5 | +0.0005818 | 356 / 352 |
  | 6 | +0.0000328 | 357 / 353 |

- **Journal figures:** each `on` run's `neutralPrune` records summed:
  1112–1187 hints, 989–1067 deduplicated, 83–175 nominated, 82–174 attempts,
  0–3 stale, 3–9 error regressions barred, 0 declined. They are in
  `docs/evidence/neutral-prune/journal-pretrained.log`, together with
  `report`'s `neutral_prune` wins and total acceptances.
- **Per-attempt journal fields:** `NeutralPruneRecord` gains
  `attemptOutcomes` (`PruneAttempt`: stem, mutation, full-corpus `errorDelta`,
  `scoreDelta`, `synapseDelta`, `barred`), `confirmedImprovements` (a removal
  accepted as the winner) and `marginalCostMs`. That is scorer time ×
  removals ÷ batch size, which charges each removal its share of the round
  because it takes an ordinary slot. These fields were added after the A/B, so
  the committed journal logs do not carry them.
- **Docs:**
  - The README regains its "Neutral-perturbation pruning" section, flag row and
    layout entry. Its status paragraph and the open-questions pointer now
    describe the retained arm.
  - `docs/neutral-prune-economics.md` records both A/Bs.
  - The CHANGELOG `[Unreleased]` entry is rewritten.
  - `ab.sh`'s header documents the pre-trained replay.
- **Cited issues:**
  - #305: Experiment: opportunistically prune a synapse after a scored
    substantial weight change leaves error unchanged.
  - #203: mirrored (antithetic) sampling, cited in the new trim function's doc
    comment.

```mermaid
flowchart LR
    G[gen.py creature] --> T[600 s current Lamarck]
    T --> I[pre-trained incumbent]
    I --> OFF[off: 240 s]
    I --> ON[on: --neutral-prune, 240 s]
    OFF --> S[full-corpus re-score]
    ON --> S
    S --> V{6 of 6 positive}
    V --> R[restore code, opt-in]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — At existing native candidate result handling, identify a genuinely evaluated single-edge change vs its exact incumbent (same records, cost and scorer). Use raw error and existing numerical noise policy, both directions; exclude no-op, failed, multi-change, stale, frozen or invalid trials — evidence: `lamarck/src/neutral_prune.rs::exclusions`, `frozen_edges_are_neither_hinted_nor_pruned`, `mirror_confirmed_sorts_first`, `necessary_synapse_neutral_on_screen_is_barred_by_the_full_corpus_gate`, `lamarck/src/run.rs::neutral_prune_never_removes_a_frozen_edge_end_to_end` — reviewer: met — reason: frozen synapses and edges touching frozen neurons are read from the creature JSON and excluded at hinting and at nomination; the noise floor is the `--min-improvement` acceptance floor
- **met** — Within the ordinary candidate/time budget, nominate that edge (from UUID, to UUID, role) once per relevant incumbent context … Call existing neat-core `prune_synapse` with mean compensation, no local rewrite … decline unsupported cases. Do not bypass screen/promote, authoritative full-corpus same-basis scoring or current acceptance — evidence: `lamarck/src/neutral_prune.rs::aggregate_target_is_declined_as_uncompensated`, `frozen_edges_are_neither_hinted_nor_pruned`, `lamarck/src/run.rs::neutral_prune_arm_journals_its_record_and_keeps_the_batch_within_budget` (requires a removal in a batch filled exactly to budget) — reviewer: met
- **partial** — A/B at equal elapsed budget against current Lamarck, identical incumbents/data/seeds — evidence: `docs/evidence/neutral-prune/results-pretrained.log`, `docs/neutral-prune-economics.md` — reviewer: partial — reason: the binary was built from `11204dd`, so it covers neither the head's slot trimming nor the new gate code; one synthetic incumbent, 6 pairs
- **partial** — log neutral hints, dedup, attempts, confirmed improvements, error/complexity deltas and marginal cost. Charge every follow-up to the budget — evidence: `NeutralPruneRecord`/`PruneAttempt` in `lamarck/src/neutral_prune.rs`, `held_removal_is_eligible_and_marginal_cost_is_its_share`, `lamarck/src/run.rs::neutral_prune_confirmed_improvements_count_only_a_removal_winner`, `docs/evidence/neutral-prune/journal-pretrained.log` — reviewer: partial — reason: every field is now journalled and removals take ordinary slots, but no A/B run has recorded the new per-attempt deltas or marginal cost yet
- **partial** — Retain only if repeatable positive score gain per hour; record negative result and remove experiment-only code if it fails — evidence: `docs/neutral-prune-economics.md`, `docs/evidence/neutral-prune/results-pretrained.log` — reviewer: partial — reason: retained default-off on a 6/6 positive pre-trained A/B with the negative random-start A/B recorded, but the gain rests on one synthetic incumbent and no second incumbent or production run repeats it
- **met** — Synthetic regressions with useful nonzero source mean and a neutral perturbation of a necessary synapse that must not be pruned — evidence: `lamarck/src/neutral_prune.rs::necessary_synapse_neutral_on_screen_is_barred_by_the_full_corpus_gate`, `neutral_material_perturbation_hints_and_folds_mean_into_bias` — reviewer: met
- **met** — Public synthetic fixtures only; no private application references — evidence: `docs/evidence/neutral-prune/gen.py`, inline JSON fixtures in `lamarck/src/neutral_prune.rs` — reviewer: met
- **unrequested** — `NeutralPrune` tag reuses `structural_weaken`'s "✂️" emoji in `lamarck/src/tags.rs` — reviewer: unrequested — reason: restored unchanged from the original implementation; display only
- **unrequested** — A prune candidate that beats the combo selection outright replaces it, and prune candidates are excluded from combo merging (`lamarck/src/run.rs`) — reviewer: unrequested — reason: restored unchanged; merging a removal with another edit would score a different creature than the one nominated
- **unrequested** — The first A/B's verdict is reworded as not deciding the question (`docs/neutral-prune-economics.md`) — reviewer: unrequested — reason: its numbers are kept verbatim; the wording now reflects the second A/B
- **unrequested** — Crate version bump 0.1.65 → 0.1.66 (`lamarck/Cargo.toml`, `Cargo.lock`) — reviewer: unrequested — reason: the repository bumps the version on any source change

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — Mirrored-sampling contract: truncating ordinary candidates by position could split a ±δ pair and leave the kept half recorded as paired — evidence: `lamarck/src/run.rs:2398` — reason: fixed in this diff (`trim_ordinary_keeping_pairs_honest`, matching a twin on axis, role and opposite step; tests `trim_ordinary_unpairs_a_half_whose_twin_was_cut`, `trim_ordinary_keeps_an_intact_pair_on_the_same_axis_paired`)
- **violation** — Check where you insert: `observe_neutral_batch` sat between `handle_scorer_failure`'s doc comment and its `fn` — evidence: `lamarck/src/run.rs:3817` — reason: fixed in this diff
- **clean** — Checked against `CONTRIBUTING.md` and the README's rules, as the repository has no `CODING-STANDARDS.md` and names no review-only rule:
  - The version bump is not behind `Develop`, and the CHANGELOG entry is under `[Unreleased]`.
  - Safety invariants 1–8: prune candidates pass screen, promote, full-corpus scoring and the #113 re-score.
  - The flag is opt-in and off by default. A legacy header decodes as off.
  - Journal fields use `serde(default)`.
  - Every file named in the docs exists.
  - Existing tests changed only by adding `neutral_prune: None` to struct literals. No expected value moved.

## Test Plan

- Added `necessary_synapse_neutral_on_screen_is_barred_by_the_full_corpus_gate`
  (`lamarck/src/neutral_prune.rs`). The fixture is the synthetic regression
  `y = 0.25 + 1.5·x0 + 0.4·x1`, where `x0` has mean 2. A screen record with
  `x0 = 0` makes a real perturbation of the necessary `input-0` edge look
  neutral. The test then checks four things: the edge is hinted; the removal
  folds the mean into the bias (3.25); the test's own MSE scorer gives it a
  higher full-corpus error; and `gate_prune_scores` bars it and keeps the
  incumbent. Red-checked: with the gate forced open it fails with "the
  necessary synapse must not be pruned".
- Added `held_removal_is_eligible_and_marginal_cost_is_its_share`: a removal
  that keeps its error stays eligible with `synapseDelta = -1`, and
  `marginal_cost_ms(1200, 3, 12) = 300`.
- Added `trim_ordinary_unpairs_a_half_whose_twin_was_cut` (`lamarck/src/run.rs`).
  It failed against a truncate-only body (`assertion failed:
  ordinary[2].provenance.mirror.is_none()`) and passes with the fix.
- A twin is now matched on axis, opposite role and opposite signed step
  (`(o.delta + pair.delta).abs() < 1e-12`), the key `mirror.rs` uses. Matching
  on axis and role alone treated a cut half of a different pair on the same
  axis as the twin. Added
  `trim_ordinary_keeps_an_intact_pair_on_the_same_axis_paired`: two pairs on
  one axis with steps ±0.01 and ±0.2, cut at 3, assert the ±0.01 pair keeps
  both records and only the ±0.2 pair's kept half becomes `mirror: None`.
  It fails with the axis-and-role match.
- Tightened `neutral_prune_arm_journals_its_record_and_keeps_the_batch_within_budget`
  (`lamarck/src/run.rs`). With the arm on, at least one record must hold a
  `neutral_prune` candidate with `attempts >= 1`. For each such record, the
  non-follow-up candidates equal `config.candidates` exactly and
  `batch_limit` is `Budget`, so a removal takes a slot and does not extend the
  batch. Red-checked: passing `config.candidates` unreduced to the trim fails
  the test's budget assertion.
- Added `frozen_edges_are_neither_hinted_nor_pruned`
  (`lamarck/src/neutral_prune.rs`). The fixture marks an edge frozen, then
  marks the neuron it points into frozen. For each, the edge is not hinted,
  `build_prune_candidate` returns `PruneDecline::Frozen`, and
  `NeutralPruneLedger::nominate` declines it and leaves nothing pending. A
  frozen edge of a different role on the same endpoints does not block the
  unfrozen one, and unparsable JSON freezes nothing.
- Added `neutral_prune_never_removes_a_frozen_edge_end_to_end`
  (`lamarck/src/run.rs`). A scorer rewards any removal. Unfrozen, a removal
  reaches a batch; with `"frozen":true` on every synapse in the creature file,
  no `neutral_prune` candidate appears in any record. Red-checked: building the
  ledger with an empty `FrozenEdges` fails it.
- Added `neutral_prune_confirmed_improvements_count_only_a_removal_winner`
  (`lamarck/src/run.rs`). The `RemovalScorer` gives a removal an improving
  full-corpus score and every ordinary candidate the baseline score. Run
  through `run_optimisation`, at least one record has
  `neutralPrune.confirmedImprovements == 1` with `attempts >= 1` and a
  non-barred attempt with a positive `scoreDelta`. With removals not rewarded
  (they are still scored), the sum of `confirmedImprovements` is 0. Red-checked:
  with the increment in the run loop made a no-op, it fails.
- Restored tests, all passing on the head
  (`cargo test -p neat_ai_lamarck --lib -- trim_ordinary neutral_prune`: 15
  passed, which includes the new tests for the trim, the removal, the frozen
  exclusion, the confirmed-improvement count and the necessary synapse):
  - six in `lamarck/src/neutral_prune.rs`, including
    `ledger_dedups_per_incumbent_and_drops_stale`;
  - in `lamarck/src/run.rs`, `run_header_records_the_neutral_prune_arm` and
    `neutral_prune_arm_journals_its_record_and_keeps_the_batch_within_budget`.
- Existing tests in `failed_cache/rebuild.rs`, `promote_gate.rs`, `report.rs`,
  `screen_calibration.rs` and `run.rs` gained only `neutral_prune: None` in
  struct literals. No assertion changed.
- On the head with the review fixes, `cargo test -p neat_ai_lamarck
  < /dev/null` passed 1047 tests (1 ignored), and `cargo clippy --all-targets
  -- -D warnings` and `cargo fmt --all` were clean.
- `./quality.sh < /dev/null` on `f7aa440`: "All quality checks passed!" (1041
  tests passed, 0 failed). On `b79b0a4`, `cargo test -p neat_ai_lamarck
  < /dev/null` passed 1043 tests with 0 failed, and `cargo clippy
  --all-targets` was clean.
- `shellcheck docs/evidence/neutral-prune/ab.sh`, markdownlint and
  `scripts/spell-check.sh` were clean.
- The A/B was run once in this session, as described under Evidence. Timings
  are indicative, from a shared host.

## Not done

- The A/B was not re-run on this branch's head build. A second incumbent and
  the production creature were not measured.
- The necessary-synapse regression drives `gate_prune_scores` directly with
  a test MSE scorer, not a full `run_optimisation` against the external
  scorer.
- The A/B predates the new journal fields, so no measured per-attempt deltas
  or marginal costs are recorded. The noise tolerance is still
  `--min-improvement`, not the screen noise estimate.
- The frozen set is read from the input creature file only. A creature
  handed to a later run keeps its `frozen` flags only if Lamarck's written
  output preserves them, which this PR does not change.
