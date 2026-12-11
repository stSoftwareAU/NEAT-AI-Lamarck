# Neutral-synapse pruning: economics (issue #305)

Issue [#305](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/305) asked
for an opt-in `--neutral-prune` arm. A single-synapse weight perturbation the run
had already scored could move an edge materially while leaving raw error within
the `--min-improvement` floor. That edge was then nominated, once per incumbent,
for a compensated removal through neat-core's `prune_synapse` with
`PruneStats::mean`. The issue's rule was to keep the arm only on a repeatable
positive score gain per hour.

Three paired A/Bs were run. The first, from a random incumbent, was negative. The
second, from a pre-trained incumbent, was positive in every pair. The third, on
the head build from two pre-trained incumbents, was positive on one (4 of 4
pairs) and not repeated on the other (1 of 4). This document is the record of
all three.

## Verdict

**Retained as an opt-in flag, default off; the gain is incumbent-dependent and
not yet repeatable across incumbents.** Across the second and third A/Bs, all
pre-trained pairs (14) show **11 positive**. Incumbent A (seed-305 training,
both builds) was positive in **10 of 10 pairs**. Incumbent B (seed-306
training, third A/B) was positive in **1 of 4 pairs**, with a mean of
**−0.0000269 per 240 s run (about −0.0004 per hour)**, and `on` ended with
fewer synapses in all 4 pairs. The removals themselves are cheap: 0.15–0.30% of
scorer time per run (`marginalCostMs` ÷ `scorerMs`). From a random start (first
A/B) ordinary strategies dominate and the arm lost 5 of 9 pairs, so that result
does not decide the question. No default is changed. Enabling by default needs
a repeatable gain across incumbents.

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

## Third A/B: head build, two pre-trained incumbents (mixed)

- **Paired arms:** `neat_ai_lamarck` built from `5d94440` (this branch's base
  head, which carries the per-attempt journal fields), NEAT-AI-scorer `Develop`
  `c6af5d9`, both release builds without LTO. The same `gen.py` corpus is used.
- **Incumbent A:** the `gen.py` creature trained for 600 s by current Lamarck
  (`--seed 305 --candidates 24`), scoring 0.9849483560 with 358 synapses. This is
  the same recipe as the second A/B. It differs slightly from that incumbent
  because training is time-bounded and the host was loaded.
- **Incumbent B:** the same, with `--seed 306`, scoring 0.9822927941 with 342
  synapses. Both incumbents were trained concurrently.
- **Budget:** 240 s per arm, seeds 1–4, `--candidates 24`. Incumbents A and B ran
  as two concurrent `ab.sh` invocations (two pairs at a time, both arms of a pair
  equally loaded).

| Incumbent | Seed | Off score | On score | On − off | Per hour | Synapses off / on |
|-----------|------|-----------|----------|----------|----------|-------------------|
| A | 1 | 0.9850566764 | 0.9855581417 | +0.0005015 | +0.00752 | 364 / 358 |
| A | 2 | 0.9850904725 | 0.9856422734 | +0.0005518 | +0.00828 | 362 / 359 |
| A | 3 | 0.9851245677 | 0.9851258205 | +0.0000013 | +0.00002 | 361 / 361 |
| A | 4 | 0.9851147828 | 0.9858041313 | +0.0006893 | +0.01034 | 360 / 360 |
| B | 1 | 0.9823611646 | 0.9823511300 | −0.0000100 | −0.00015 | 345 / 341 |
| B | 2 | 0.9823941451 | 0.9823706081 | −0.0000235 | −0.00035 | 343 / 342 |
| B | 3 | 0.9824493718 | 0.9823310836 | −0.0001183 | −0.00177 | 346 / 343 |
| B | 4 | 0.9823186479 | 0.9823627946 | +0.0000441 | +0.00066 | 346 / 345 |

Per hour is the per-run delta × 15. Means: incumbent A **+0.0004360 per run
(+0.0065 per hour)**; incumbent B **−0.0000269 per run (−0.0004 per hour)**.
Final error moves opposite to score in every pair.

### Journal figures (per-attempt fields)

Per `on` run, from
[`journal-head.log`](evidence/neutral-prune/journal-head.log):

| Run | Hints | Dedup | Nominated | Attempts | Full-corpus removals | Barred | Confirmed | Synapse Δ (sum) | Marginal cost ms / scorer ms |
|-----|-------|-------|-----------|----------|----------------------|--------|-----------|-----------------|------------------------------|
| A1 | 1925 | 1783 | 142 | 140 | 15 | 5 | 5 | −15 | 187 / 65578 |
| A2 | 1950 | 1851 | 99 | 98 | 9 | 3 | 2 | −9 | 141 / 65409 |
| A3 | 1998 | 1868 | 130 | 130 | 14 | 7 | 0 | −14 | 185 / 65882 |
| A4 | 2098 | 1927 | 171 | 170 | 15 | 6 | 5 | −15 | 200 / 67797 |
| B1 | 1736 | 1659 | 77 | 77 | 13 | 2 | 2 | −13 | 121 / 67757 |
| B2 | 1859 | 1775 | 84 | 83 | 10 | 3 | 2 | −10 | 99 / 67924 |
| B3 | 1859 | 1704 | 155 | 154 | 15 | 3 | 2 | −15 | 197 / 67845 |
| B4 | 1880 | 1730 | 150 | 150 | 20 | 4 | 2 | −20 | 208 / 69302 |

"Attempts" counts removals scored at all (screen included). "Full-corpus
removals" counts `attemptOutcomes` entries, and "Barred" are those the error
gate refused. "Confirmed" is `confirmedImprovements`. No nomination was declined,
and 0–1 were dropped stale per run. Confirmed removals are few (0–5 per run), so
most of A's gain is downstream: `on` accepted 59–117 rounds against 46–63 for
`off` on A, while B's acceptances were 17–27 `on` against 10–46 `off`. The mean
full-corpus score delta per removal was slightly negative on every run except
B1 (range −1.4e-5 to +4.8e-7). Raw files:
[`results-head.log`](evidence/neutral-prune/results-head.log) and
[`journal-head.log`](evidence/neutral-prune/journal-head.log).

## Limits

- Synthetic public benchmark only. The production creature and corpus are not
  available.
- Two incumbents (A in two A/Bs, B in one), 14 pre-trained pairs, 240 s runs.
  Per-hour figures are the per-run delta scaled by 15, not measured over an hour.
- The host was shared (two pairs at a time), so timings are indicative.
- The gain is small in absolute terms: about +0.0048 to +0.0065 score per hour on incumbent A, and none on incumbent B.
- No default change: the flag stays off until the gain repeats across
  incumbents. A production incumbent is still unmeasured.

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
4. For the third A/B, train two incumbents in separate workdirs from the same
   `gen.py` output, one with `--seed 305` and one with `--seed 306`. Then run
   `ab.sh <lamarck> <rust_scorer> <workdir> 240 1 2 3 4` in each workdir.

`<lamarck>` is a `neat_ai_lamarck` built from this branch (the third A/B used
`5d94440`; commit `11204dd` is the pre-removal implementation and behaves
identically).
