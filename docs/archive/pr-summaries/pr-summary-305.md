## Summary

Ran the third paired A/B for the opt-in `--neutral-prune` arm and recorded it.
This is the first A/B on a build that carries the per-attempt journal fields,
and it covers two pre-trained incumbents. On incumbent A (the same recipe as
PR #311's A/B) the arm won 4 of 4 pairs, a mean of +0.00044 per 240 s run.
Incumbent B, trained the same way with `--seed 306`, did not repeat it: 1 of 4
pairs positive, a mean of −0.000027 per run, with fewer synapses in every pair.
The gain is therefore incumbent-dependent. The arm stays opt-in and off by
default, and this PR changes no code. The economics doc, README, CHANGELOG and
`ab.sh` header now record the result. The retain-or-remove decision the issue
asks for is still open (below). Part of #305

## Spec

### Intent and Rationale

- PR #311 left three things partial. Its A/B used an older build (`11204dd`)
  that did not journal the new fields. It measured one incumbent. Nothing yet
  showed whether the gain repeats. This run measures the head build on two
  incumbents.
- Incumbent B uses the same corpus and training recipe as A, with only the
  training seed changed. So the two incumbents differ only in where training
  ended, which makes A and B a direct test of whether the gain repeats.

### Essential Design Decisions

- The code is kept as it is: opt-in, default off. Pooled over all pre-trained
  pairs the arm was positive in 11 of 14, and a flag that is off has no effect
  on default runs. The issue says to keep the arm only on a repeatable gain,
  and that has not been shown across incumbents. So this run neither removes
  the code nor claims the condition is met. That criterion is recorded as
  `missing` below.
- Most of the gain on A comes after the removals, not from them. Confirmed
  removals are 0–5 per run, and the mean full-corpus score delta per removal is
  slightly negative, yet `on` accepted more rounds on A (59–117 against 46–63).
  The doc reports this split rather than crediting all of the gain to the
  removals.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@5d94440a6132 — since 2026-12-07T00:52:09Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**. PRs #310 and #311 (both merged, `Part of #305`) delivered the implementation and the first two A/Bs.
- Binaries: `neat_ai_lamarck` from `5d94440` and NEAT-AI-scorer `Develop`
  `c6af5d9`, both release builds with LTO off to fit the run budget. The
  incumbents were pre-trained while `./quality.sh` ran on the same host. That
  affects only how far each incumbent trained; the paired arms ran without the
  gate competing for CPU.
- The production creature and corpus are not on this host, and the issue
  requires public synthetic fixtures, so `gen.py`'s corpus is the benchmark.

## Evidence

Backend experiment with docs only. No UI files and no Rust changes.

- `docs/evidence/neutral-prune/results-head.log`: full-corpus re-scores
  (`rust_scorer --gpu off` on each `best.json`) for 8 pairs. Each arm ran
  240 s with `--candidates 24`, seeds 1–4 on each incumbent, two pairs at a
  time.

  | Incumbent | On − off per run (seeds 1–4) | Mean per hour | Synapses on ≤ off |
  |-----------|------------------------------|---------------|-------------------|
  | A (0.984948, 358 syn) | +0.000502, +0.000552, +0.000001, +0.000689 | +0.0065 | 4 of 4 |
  | B (0.982293, 342 syn) | −0.000010, −0.000024, −0.000118, +0.000044 | −0.0004 | 4 of 4 (fewer in all 4) |

- `docs/evidence/neutral-prune/journal-head.log`: each run's summed
  `neutralPrune` journal figures, including the per-attempt fields. Each `on`
  run scored 9–20 removals on the full corpus (`attemptOutcomes`), the error
  gate barred 2–7 of them, 0–5 were `confirmedImprovements`, and synapse Δ was
  −9 to −20. `marginalCostMs` was 99–208 ms against 65–69 s of scorer time,
  0.15–0.30% of it. The file also has the `neutral_prune` row from
  `neat_ai_lamarck report`.
- `docs/neutral-prune-economics.md`: the verdict is rewritten and a "Third
  A/B" section adds the pair table, the journal table and a reproduction step.
  The Limits section now covers both incumbents.
- `README.md`: the **Journal.** paragraph now lists `attemptOutcomes`,
  `confirmedImprovements` and `marginalCostMs`. The **Status.** paragraph and
  the open-questions note now give the incumbent-dependent result.
- `CHANGELOG.md` `[Unreleased]`: the #305 entry adds the third A/B.
- Issue cited: #305: Experiment: opportunistically prune a synapse after a
  scored substantial weight change leaves error unchanged.

```mermaid
flowchart LR
    G[gen.py corpus + creature] --> TA[600 s train, seed 305]
    G --> TB[600 s train, seed 306]
    TA --> A[incumbent A]
    TB --> B[incumbent B]
    A --> ABA[ab.sh 240 s, seeds 1-4]
    B --> ABB[ab.sh 240 s, seeds 1-4]
    ABA --> RA[4 of 4 positive]
    ABB --> RB[1 of 4 positive]
    RA --> V{repeatable across incumbents?}
    RB --> V
    V -- no --> K[keep opt-in, default off; decision open]
```

## Acceptance Criteria

- **missing** — Retain only if repeatable positive score gain per hour; record negative result and remove experiment-only code if it fails — reason: the gain repeats on incumbent A (10 of 10 pairs over two builds) but not on incumbent B (1 of 4, mean −0.000027 per run), so neither the retain nor the remove condition is cleanly met; more pre-trained incumbents (for example `--seed 307` and `308` with the same recipe) would settle it

## Test Plan

- No code or test changed. `./quality.sh < /dev/null` passed on `5d94440`,
  which has the same code as the head: "All quality checks passed!", 1059
  tests passed and 0 failed.
- After the doc edits, `npx --no-install markdownlint-cli2` reported 0 issues
  over the repository's 98 Markdown files, `scripts/spell-check.sh` found no
  typos, and `shellcheck docs/evidence/neutral-prune/ab.sh` was clean.
- The A/B ran once, as described under Evidence. The host was shared, so
  timings are indicative.

## Not done

- The retain-or-remove decision (the `missing` entry above).
- No production incumbent was measured; the issue limits fixtures to public
  synthetic ones.
- The noise tolerance is still `--min-improvement`, the existing acceptance
  floor, not the screen noise estimate.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
