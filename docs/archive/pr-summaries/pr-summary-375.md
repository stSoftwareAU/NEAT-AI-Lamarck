## Summary

The `[Unreleased]` changelog no longer names an out-of-date `neat-core` and
`neat-cli` pin: it says the pins move from v0.49.2 to v0.50.2 or later, and
that `lamarck/Cargo.toml` holds the exact release. A new entry says that
learning signals, and so proposed candidates, can change for creatures with
Mish or LogSigmoid neurons.

This PR also changes the built dependency. The family-sync job moved both core
pins from v0.50.8 to v0.50.13 (NEAT-AI-core#1127 to #1131) in
`lamarck/Cargo.toml` and `Cargo.lock`, and the crate version is now 0.1.108.

Closes #375

## Spec

### Intent and Rationale

- An operator comparing runs from before and after the pin move could not learn
  from this changelog why a creature with Mish neurons trains differently.
- The new entry is separate from the focus-statistics one because the learning
  pass takes these slopes through NEAT-AI-core's own error calculation.

### Essential Design Decisions

- The issue asks to correct the pin version, v0.50.6 when it was filed. The
  family-sync job has since moved the pin twice (to v0.50.8 in #374, to v0.50.13
  in this PR) and can move it again on any push. So the entry gives a lower
  bound, v0.50.2, which carries both slope corrections, and points to
  `lamarck/Cargo.toml` for the exact release.
- The new entry names the core release that carries each correction, not the
  current pin, so a later pin move does not make it wrong.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@4e50b6ad5366 — since
  2026-12-28T22:29:55Z (issue opened) — 2 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**. #373 and #374 move
  the pin or the crate version and leave `CHANGELOG.md` alone.
- GitHub's compare API shows core v0.50.0 is the merge commit of
  NEAT-AI-core#1110 and v0.50.2 is the merge commit of NEAT-AI-core#1122.
  Neither is in v0.49.2. The issue only placed the second "by v0.50.3".

## Evidence

- `lamarck/Cargo.toml` and `Cargo.lock` pin v0.50.13.
- The v0.50.8 to v0.50.13 compare adds crossover and parent-choice modules, adds
  a second synapse input to core's creature loader for them, and changes
  `synthetic_connections` to leave out backward connections on forward-only
  creatures. Lamarck imports neither core's `Creature` type, nor `mutate`, nor
  `synthetic_connections`, so no behaviour change for Lamarck is expected.
- At core v0.50.8, `apply_calculate_error` in `neat-core/src/error.rs` reads the
  slope for both squashes, and the compare above leaves that file unchanged.
  Mish on its falling piece uses an exact inverse instead, and LogSigmoid used
  to fall back to its inverse when the slope was NaN. Hence "can differ" in the
  entry.
- NEAT-AI-core#1110: fix(squash)!: use Mish's true slope
- NEAT-AI-core#1122: Give LogSigmoid a slope of 1, not NaN, far below zero
- No screenshot: no UI file changes.

## Test Plan

- No test added: the hand-written change is changelog and summary text, and the
  pin and version changes come from the PR's bot commits.
- `./quality.sh` passed at v0.50.13 with the new changelog wording, including
  the workspace tests, clippy and `cargo deny check`.
- `markdownlint-cli2` reports no problems.
- Not checked: no before and after training run was made. The effect is taken
  from core's source and pull requests.
