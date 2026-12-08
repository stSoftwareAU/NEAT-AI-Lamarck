# Neutral-synapse pruning: negative result (issue #305)

Issue [#305](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/305) asked
for an opt-in `--neutral-prune` arm. A single-synapse weight perturbation the run
had already scored could move an edge materially while leaving raw error within
the `--min-improvement` floor. That edge was then nominated, once per incumbent,
for a compensated removal through neat-core's `prune_synapse` with
`PruneStats::mean`. The issue's rule was to keep the arm only on a repeatable
positive score gain per hour. If the A/B failed, the rule was to record the
negative result and remove the experiment-only code.

The A/B failed, so the code was removed. This document is the record.

## Verdict

**Not retained.** In 9 valid pairs at an equal elapsed budget, the arm beat the
control in only 4. The mean paired difference was **−0.00049 full-corpus score
per 120 s run (≈ −0.015 score per hour)**. The per-seed spread (−0.0046 to
+0.0033) is far larger than the arm's own contribution. That contribution is the
`neutral_prune` strategy's credited gain in `report`: 0 to +0.00026 per run,
from 0–10 wins. Seeds 1–5 ran 257–358 `neutral_prune` candidates each; the
more heavily loaded seeds 6–10 ran only 29–54. The arm also did not
make the result smaller. Final synapse counts were not consistently lower in the
`on` arm.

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

## Method

- **Paired arms:** `neat_ai_lamarck` built from this branch before the removal
  (commit `11204dd`). `off` is current Lamarck (the flag's default) and `on` adds
  `--neutral-prune`. Nothing else differs.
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
    from scratch, up to about 0.96–0.98. That is not the converged, evolved
    incumbent the hypothesis is about.
- **Reproduce:** run [`ab.sh`](evidence/neutral-prune/ab.sh)
  `<lamarck> <rust_scorer> <workdir> 120 <seeds…>`. The `<lamarck>` binary
  must be built from commit `11204dd`, because `--neutral-prune` no longer
  exists on `Develop`. Raw scores are in
  [`results.log`](evidence/neutral-prune/results.log), and the per-run
  strategy figures are in [`strategy.log`](evidence/neutral-prune/strategy.log).

## Caveat

This is a small, synthetic benchmark, not a production creature. The arm
earned its few wins by deleting an edge in a candidate slot that an ordinary
strategy would otherwise have used. On this evidence the trade is neutral to
negative. A future attempt should start from the removed implementation:
`lamarck/src/neutral_prune.rs` at commit `11204dd` on the #305 pull request
branch. It must show a repeatable positive paired gain on the production
incumbent before it returns.
