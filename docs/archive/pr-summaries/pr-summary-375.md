## Summary

The `[Unreleased]` changelog now gives the current `neat-core` and `neat-cli`
pin, v0.50.8. A new entry says that learning signals, and so proposed
candidates, can change for creatures with Mish or LogSigmoid neurons.
Documentation only.

Closes #375

## Spec

### Intent and Rationale

- An operator comparing runs from before and after the pin move could not learn
  from this changelog why a creature with Mish neurons trains differently.
- The new entry is separate from the focus-statistics one because the learning
  pass takes these slopes through NEAT-AI-core's own error calculation.

### Essential Design Decisions

- The issue asks for v0.50.6, the pin when it was filed. #374 has since moved
  both pins to v0.50.8, so the entry says v0.50.8.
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

- `lamarck/Cargo.toml` and `Cargo.lock` pin v0.50.8.
- At core v0.50.8, `apply_calculate_error` in `neat-core/src/error.rs` reads the
  slope for both squashes. Mish on its falling piece uses an exact inverse
  instead, and LogSigmoid used to fall back to its inverse when the slope was
  NaN. Hence "can differ" in the entry.
- NEAT-AI-core#1110: fix(squash)!: use Mish's true slope
- NEAT-AI-core#1122: Give LogSigmoid a slope of 1, not NaN, far below zero
- No screenshot: no UI file changes.

## Test Plan

- No test added: only changelog text changes, and nothing in the code does.
- `./quality.sh` passed with the changelog edit committed.
- `markdownlint-cli2` and `./scripts/spell-check.sh` report no problems.
- Not checked: no before and after training run was made. The effect is taken
  from core's source and the two core pull requests.
