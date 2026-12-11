# Neutral-synapse pruning: economics (issue #305)

Issue [#305](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/305) asked
for an opt-in `--neutral-prune` arm. A single-synapse weight perturbation the run
had already scored could move an edge materially while leaving raw error within
the `--min-improvement` floor. That edge was then nominated, once per incumbent,
for a compensated removal through neat-core's `prune_synapse` with
`PruneStats::mean`. The issue's rule was to keep the arm only on a repeatable
positive score gain per hour.

Two paired A/Bs were run. The first, from a random incumbent, was negative. The
second, from a pre-trained incumbent, was positive in every pair. This document
is the record of both.

## Verdict

**Retained as an opt-in flag, default off.** The hint targets late-stage
weights, where perturbations go neutral because the creature is already well
trained. A pre-trained incumbent is that case, and there the arm gained in
**6 of 6 pairs**: a mean of **+0.00032 full-corpus score per 240 s run
(about +0.0048 score per hour)**, with lower error in every
pair and never more synapses (fewer in 5 of 6). From a random start (first A/B) ordinary strategies dominate and the
arm lost 5 of 9 pairs, so that result does not decide the question. No default
is changed. The evidence is one synthetic incumbent, so enabling it by default
needs a production measurement.

## First A/B: random incumbent (negative)

In 9 valid pairs at an equal elapsed budget, the arm beat the control in only 4.
The mean paired difference was **−0.00049 full-corpus score per 120 s run
(about −0.015 score per hour)**. The per-seed spread (−0.0046 to +0.0033) is far
larger than the arm's own contribution. That contribution is the `neutral_prune`
strategy's credited gain in `report`: 0 to +0.00026 per run, from 0–10 wins.
Seeds 1–5 ran 257–358 `neutral_prune` candidates each; the more heavily loaded
seeds 6–10 ran only 29–54. Final synapse counts were not consistently lower in
the `on` arm.

This does not decide the question. The incumbent was a random-weight creature
trained largely from scratch, so the weights were far from neutral and ordinary
strategies dominated. The arm spent candidate slots that those strategies would
otherwise have used.

| Seed | Off score | On score | On − off | Per hour |
|------|-----------|----------|----------|----------|
| 1 | 0.978369 | 0.977855 | −0.00051 | −0.015 |
| 2 | 0.979570 | 0.978146 | −0.00142 | −0.043 |
| 3 | 0.976990 | 0.977567 | +0.00058 | +0.017 |
| 4 | 0.976180 | 0.976868 | +0.00069 | +0.021 |
| 5 | 0.977455 | 0.979093 | +0.00164 | +0.049 |
| 6 | 0.963936 | 0.962069 | −0.00187 | −0.056 |
| 7 | 0.966699 | 0.964535 | −0.00216 | −0.065 |
| 9 | 0.968341 | 0.963762 | −0.00458 | −0.137 |
| 10 | 0.958570 | 0.961843 | +0.00327 | +0.098 |

Seed 8 is excluded: an unrelated process deleted the scorer binary from disk
part-way through that pair, so the pair is invalid.

### Method

- **Paired arms:** `neat_ai_lamarck` built from commit `11204dd`. `off` is
  Lamarck without the flag (the default) and `on` adds `--neutral-prune`.
  Nothing else differs.
- **Equal elapsed budget:** `--timeout-seconds 120` for both arms. Both arms of a
  pair ran at the same time on the same 7-core box, so they shared the same load.
  Seeds 1–5 ran one pair at a time and seeds 6–10 ran two pairs at a time, which
  explains their lower absolute scores.
- **Identical incumbent, data and seed:** the same `creature.json`, the same
  training directory and the same `--seed N` in both arms, with
  `--candidates 24`.
- **Measurement:** the final `best.json` of every run, re-scored by
  `rust_scorer --gpu off` on the full corpus.
- **Scorer:** a NEAT-AI-scorer release build, CPU directory mode.
- **Corpus and incumbent:** the production creature and corpus are not
  available on the box that ran this, so the benchmark is synthetic and was built
  by [`gen.py`](evidence/neutral-prune/gen.py).
  - The corpus has 24 000 records over 4 files, with 10 inputs and 1 output.
    Each target is a smooth sum of six `tanh` projections plus Gaussian noise.
  - The incumbent is a sparse 24-hidden-neuron `TANH` creature with 171 synapses
    and random weights, scoring 0.64434. The runs therefore train it largely
    from scratch, up to about 0.96–0.98.

Raw scores are in [`results.log`](evidence/neutral-prune/results.log), and the
per-run strategy figures are in
[`strategy.log`](evidence/neutral-prune/strategy.log).

## Second A/B: pre-trained incumbent (positive)

The incumbent is the `gen.py` creature trained for 600 s by current Lamarck
(`--seed 305 --candidates 24`, no `--neutral-prune`): full-corpus score
0.984844752153628, error 0.015149313110305705, 353 synapses (it started at
0.6443400717 with 171 synapses). Each pair ran 240 s per arm, seeds 1–6.

| Seed | Off score | On score | On − off | Per hour | Synapses off / on |
|------|-----------|----------|----------|----------|-------------------|
| 1 | 0.9849275534 | 0.9849464956 | +0.0000189 | +0.00028 | 358 / 353 |
| 2 | 0.9849088851 | 0.9850392124 | +0.0001303 | +0.00195 | 354 / 350 |
| 3 | 0.9849404131 | 0.9855816860 | +0.0006413 | +0.00962 | 354 / 351 |
| 4 | 0.9848888385 | 0.9854211705 | +0.0005323 | +0.00798 | 353 / 353 |
| 5 | 0.9849422288 | 0.9855239804 | +0.0005818 | +0.00873 | 356 / 352 |
| 6 | 0.9848983916 | 0.9849312224 | +0.0000328 | +0.00049 | 357 / 353 |

Per hour is the per-run delta × 15. All 6 pairs are positive, with a mean of
+0.00032 per run (about +0.0048 per hour). Final error is lower in the `on` arm
in every pair, and the `on` synapse count is never larger.

### Journal figures

Per `on` run, summed over `experiments.jsonl` plus the `neutral_prune` row of
`neat_ai_lamarck report`:

| Seed | Hints | Dedup | Nominated | Attempts | Stale dropped | Error regressions | Declined | Wins | Acceptances on / off |
|------|-------|-------|-----------|----------|---------------|-------------------|----------|------|----------------------|
| 1 | 1150 | 1067 | 83 | 82 | 1 | 3 | 0 | 2 | 43 / 40 |
| 2 | 1155 | 1040 | 115 | 114 | 1 | 4 | 0 | 3 | 61 / 31 |
| 3 | 1145 | 1011 | 134 | 131 | 3 | 9 | 0 | 4 | 76 / 45 |
| 4 | 1136 | 989 | 147 | 147 | 0 | 3 | 0 | 4 | 77 / 24 |
| 5 | 1187 | 1012 | 175 | 174 | 1 | 8 | 0 | 4 | 81 / 42 |
| 6 | 1112 | 1025 | 87 | 86 | 1 | 5 | 0 | 2 | 36 / 25 |

No nomination was declined. `errorRegressions` counts pruned candidates barred
for regressing full-corpus error (3–9 per run). The `neutral_prune` strategy
itself won 2–4 times per run. Raw files:
[`results-pretrained.log`](evidence/neutral-prune/results-pretrained.log) and
[`journal-pretrained.log`](evidence/neutral-prune/journal-pretrained.log).

### Method

As the first A/B, with these differences: the incumbent above, `240` s per arm,
and seeds 1–3 and 4–6 run as two concurrent `ab.sh` invocations (two pairs at a
time, both arms of a pair equally loaded). The `<lamarck>` binary was built from
`11204dd`, the pre-removal implementation identical to the restored code.

## Limits

- Synthetic public benchmark only. The production creature and corpus are not
  available.
- One incumbent, six seeds, 240 s runs. Per-hour figures are the per-run delta
  scaled by 15, not measured over an hour.
- The host was shared (two pairs at a time), so timings are indicative.
- The gain is small in absolute terms (about +0.0048 score per hour).
- No default change: the flag stays off until a production incumbent shows a
  repeatable positive paired gain.

## Reproduce

1. Run `python3 -I docs/evidence/neutral-prune/gen.py <workdir>`. It writes
   `data/` and `creature.json`.
2. For the first A/B, run
   [`ab.sh`](evidence/neutral-prune/ab.sh)
   `<lamarck> <rust_scorer> <workdir> 120 1 2 3 …`.
3. For the second A/B, train the incumbent first: run `neat_ai_lamarck` on
   `creature.json` and `data` with `--timeout-seconds 600 --seed 305
   --candidates 24`, then copy its `best.json` over `creature.json`. Then run
   `ab.sh <lamarck> <rust_scorer> <workdir> 240 1 2 3` and `… 4 5 6`.

`<lamarck>` is a `neat_ai_lamarck` built from this branch (commit `11204dd` is
the pre-removal implementation and behaves identically).
