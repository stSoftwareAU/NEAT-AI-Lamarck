# Scorer cohort mode (issue #306)

Lamarck's scorer call (`ExternalScorer` in
[`lamarck/src/scorer.rs`](../lamarck/src/scorer.rs)) ran the scorer in directory
mode only: the locked two-argument form, plus `--sample-rate` and
`--sample-phase` on screen calls. NEAT-AI-scorer #683 (v1.1.117) added
`--cohort`, which hash-conses near-clones into one union network and activates
shared sub-graphs once per record. Each creature's result is bit-identical to
scoring it alone, and within 1e-6 relative of a larger directory-mode run.

This issue reuses that existing flag. There is no new scorer.

`--scorer-cohort off|screen|all` is opt-in and the default stays `off`.

## The three arms

| Mode | Cohort mode is used on | Directory mode stays on |
|------|------------------------|-------------------------|
| `off` | Nothing | Every call (today's run) |
| `screen` | Screen subsample calls only | Promote, Phase-0 and every full-corpus call |
| `all` | Every scorer call | Nothing |

The change sits at the scorer-invocation layer, under the screen/promote
decision. Candidate generation and slots (mirrored, follow-up #219), the
failed-candidate cache, the noise-aware promote gate, deadlines and the
acceptance rule are the same code in every arm. #305's neutral-weight
prune arm was removed after its negative A/B
([docs/neutral-prune-economics.md](neutral-prune-economics.md)), and this change
adds no prune or follow-up algorithm of its own: follow-up (#219), combination
and graft-replay batches reach the scorer through the same call, so `all` hosts
them as cohorts too, while `screen` leaves those full-corpus calls on directory
mode.

```mermaid
flowchart TD
    S["screen call"] --> M{"mode screen or all?"}
    M -- yes --> C["scorer --cohort"]
    M -- no --> D["directory mode"]
    C --> R{"hosted?"}
    R -- hosted --> MAP["same stem map"]
    R -- "fallback (reason)" --> MAP
    D --> MAP
    MAP --> P["promote decision"]
    P --> PC{"mode all?"}
    PC -- yes --> PCO["promote call: cohort"]
    PC -- no --> PD["promote call: directory"]
    PCO --> A["unchanged acceptance rule"]
    PD --> A
```

## Path reporting

Lamarck forwards the scorer's stderr and classifies each cohort call as
**hosted**, **fallback** (with the reason), **unreported** or **failed**. One
line is logged at the end of the run:
`scorer cohort mode <mode>: N requested, H hosted, F fallback, U unreported, X
failed; mean activation ratio R`. A warning is raised when cohort mode was
requested but never hosted.

The scorer hosts only:

- MSE or RMSE cost;
- forward-only creatures;
- no `HYPOT`, `HYPOTv2` or `MEAN` activation function;
- a union of at most 65 536 nodes;
- CPU. `--cohort` is rejected with `--gpu on`, which Lamarck never passes.

Anything else prints `[cohort] fallback to directory mode: <reason>` and is
scored in directory mode.

## Method

- Public synthetic fixture from `scripts/synthetic-cohort-fixture.py --seed 1`
  (defaults: 64 inputs, hidden 128,128, 1 output, 20 000 records, forward-only
  TANH layered creature).
- Scorer built from the NEAT-AI-scorer commit c6af5d9 (v1.1.117) release.
- Lamarck release build of this branch.
- `SEEDS="1 2" ARM_SECONDS=75 scripts/run-scorer-cohort-ab.sh` on a shared
  container host. Timings are indicative only, not a gate.

Raw evidence is in
[`docs/evidence/scorer-cohort/`](evidence/scorer-cohort/): the script's table
(`ab-table.txt`) and each arm's `report.json`.

## Results

| seed | arm | experiments | accepts | scorer ms | candidates scored (promote + screen) | scorer ms per candidate | cohort calls hosted / fallback | mean activation ratio | score gain | gain per wall hour |
|------|-----|-------------|---------|-----------|--------------------------------------|-------------------------|--------------------------------|-----------------------|------------|--------------------|
| 1 | off | 7 | 3 | 15 332 | 147 + 700 | 18.1 | – | – | 5.049748e-06 | 2.4903e-04 |
| 1 | screen | 8 | 3 | 10 334 | 162 + 800 | 10.7 | 8 / 0 | 0.2642x | 5.049748e-06 | 2.4903e-04 |
| 1 | all | 8 | 3 | 9 922 | 162 + 800 | 10.3 | 17 / 0 | 0.3241x | 5.049777e-06 | 2.4903e-04 |
| 2 | off | 12 | 3 | 22 313 | 260 + 1 200 | 15.3 | – | – | 3.795446e-06 | 1.9519e-04 |
| 2 | screen | 14 | 3 | 16 732 | 316 + 1 400 | 9.8 | 14 / 0 | 0.1230x | 3.795446e-06 | 1.8464e-04 |
| 2 | all | 13 | 3 | 16 047 | 281 + 1 300 | 10.2 | 27 / 0 | 0.1814x | 3.795436e-06 | 1.9519e-04 |

Wall time was about 70–74 s in every arm. There were 0 unreported and 0 failed
calls, and every requested cohort call was hosted with no fallback.

## Findings

1. **Scorer cost per candidate fell.** Scorer milliseconds per scored candidate
   fell about 34–43 % with cohort mode on (`screen` and `all`), consistent with
   the activation ratios.
2. **Acceptance was unchanged.** Acceptances were identical (3 per arm) and the
   accepted gain matched to about 3e-11 absolute. `all` scores differ from
   directory mode only by the scorer's documented f32 regrouping, while
   `screen` keeps acceptance on directory mode and its gains equal `off`
   exactly.
3. **Score gain per wall hour did not improve on this fixture.** Runs are
   time-boxed, scorer time was only about 14–32 % of wall on so small a creature
   (analysis dominates), and the extra experiments the saved scorer time bought
   did not find extra accepts within 75 s.

**Conclusion: no default change; the flag stays opt-in.**

Setup, fallback and verification costs are covered in the next section.

## Setup, fallback and verification cost

The example `lamarck/examples/scorer_call_cost_bench.rs` was run with `COHORT`
off and all, alternating, on the same fixture
([evidence](evidence/scorer-cohort/call-cost.txt)). Its candidates are the
creature with one neuron bias nudged each.

- **Setup.** The fixed per-call cost (the regression intercept: process start,
  corpus open and, under cohort mode, building the union plan) was 6 ms with
  cohort mode against 6–11 ms without, so cohort setup adds no measurable
  per-call cost at this size. The marginal cost per creature fell from 18 ms to
  10–11 ms (mean activation ratio 0.758 for these one-bias near-clones).
- **Fallback.** With a recurrent creature the real scorer printed
  `[cohort] fallback to directory mode: creature 'baseline' is recurrent (forwardOnly=false)`
  on every call. Lamarck counted 5 of 5 calls as fallback with that reason and
  warned that cohort mode was never hosted. A fallback call is an ordinary
  directory-mode call, decided by the scorer before any training data is read.
- **Verification.** Under `screen` the winner's acceptance is decided by the
  same full-corpus directory-mode promote call as `off`, so it costs nothing
  extra. Under `all` that call is itself a cohort call.

Timings are from a shared container host and indicative only.

## Outstanding

A paired run on a production-scale creature, where scorer time dominates wall
(the Lamarck README cites about 83 %), with more seeds and longer arms, is still
needed before any default change:

```sh
CREATURE=<creature.json> TRAIN_DATA=<data-dir> \
  SEEDS="1 2 3" ARM_SECONDS=2700 scripts/run-scorer-cohort-ab.sh
```
