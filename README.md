# NEAT-AI-Lamarck

![NEAT-AI-Lamarck — the NEAT-AI mark beside a giraffe nibbling a leaf, captioned "Learned traits passed to the next generation"](https://raw.githubusercontent.com/stSoftwareAU/NEAT-AI/Develop/docs/brand/social-previews/neat-ai-lamarck.png)

> Experimental: teaching evolved NEAT-AI creatures that what they learn in life can be inherited. Adventurous mutations, sceptical scorer — Lamarck would be proud.

NEAT-AI-Lamarck is an experimental Rust optimiser for already-fit [NEAT-AI](https://github.com/stSoftwareAU/NEAT-AI) creatures.
NEAT is [NeuroEvolution of Augmenting Topologies](https://en.wikipedia.org/wiki/Neuroevolution_of_augmenting_topologies),
the algorithm that evolves a network's weights *and* its topology; NEAT-AI is
the TypeScript trainer that implements it here.

It does **not** replace normal NEAT evolution. It takes the current fittest
creature, studies how that creature behaves across the training data, generates
small statistically informed / backpropagation-informed / exploratory variants,
and asks the existing [NEAT-AI-scorer](https://github.com/stSoftwareAU/NEAT-AI-scorer)
to decide whether any candidate is genuinely fitter.

The experiment is intentionally conservative: candidate generation may be
adventurous, but acceptance is not.

## Status

The optimiser described below is **built and running** against production
GRQ-scale creatures — GRQ is the private production system whose evolved
trading models (the *creatures* here) this optimiser tunes; nothing in this
repository needs access to it. The whole spine exists — Phase-0 parity gate,
observations cache, focus selection, backprop learning signals, nine candidate strategies,
two-phase screen/promote scoring, candidate combos, structural graft memory,
the experiment journal and the `report` subcommand.

Measured economics from a 45-minute production run live in
[`docs/baseline-economics.md`](docs/baseline-economics.md).

This document describes what the code does today. Known gaps are listed under
[Outstanding work](#outstanding-work), each with an issue.

## Core principle

```mermaid
flowchart TD
    FIT(["current fittest creature"]) --> FOCUS["analyse the selected neuron(s)<br/>(--focus-count, default 1)"]

    FOCUS --> STAT["statistical<br/>candidates"]
    FOCUS --> BACK["backprop<br/>candidates"]
    FOCUS --> STRUCT["structural<br/>candidates"]
    FOCUS --> RAND["random<br/>candidates"]

    STAT --> POP[["candidate population"]]
    BACK --> POP
    STRUCT --> POP
    RAND --> POP

    POP --> SCREEN{"screen: NEAT-AI-scorer<br/>on a subsample"}
    SCREEN -- "nothing on the sample" --> DROP["dropped without<br/>a full-corpus score"]
    SCREEN -- "sample improvement<br/>above threshold" --> PROMOTE["promote: NEAT-AI-scorer<br/>full corpus (+ combos)"]

    PROMOTE --> GATE{"improvement ≥ threshold?"}
    GATE -- yes --> WIN(["new incumbent"])
    GATE -- no --> KEEP(["keep incumbent"])

    WIN --> REPEAT((("repeat")))
    KEEP --> REPEAT
    REPEAT --> FIT

    classDef creature fill:#dbeafe,stroke:#1d4ed8,stroke-width:2px,color:#0b2545
    classDef source fill:#cffafe,stroke:#0e7490,stroke-width:2px,color:#083344
    classDef pool fill:#ede9fe,stroke:#6d28d9,stroke-width:2px,color:#2e1065
    classDef stage fill:#fef3c7,stroke:#b45309,stroke-width:2px,color:#451a03
    classDef win fill:#dcfce7,stroke:#15803d,stroke-width:2px,color:#052e16
    classDef reject fill:#fee2e2,stroke:#b91c1c,stroke-width:2px,color:#450a0a

    class FIT,FOCUS creature
    class STAT,BACK,STRUCT,RAND source
    class POP,REPEAT pool
    class SCREEN,PROMOTE,GATE stage
    class WIN win
    class DROP,KEEP reject
```

Only the standard scorer may declare a winner, and only on the full corpus:
screening filters cheaply, it never accepts. `--screen-sample-rate 1` collapses
the two phases back into a single full-corpus batch.

## Why "Lamarck"?

The name is deliberately playful rather than biologically literal. The
experiment starts with an evolved creature, lets it "experience" its training
environment, and converts useful acquired information into heritable changes to
the creature.

## Where this sits in the literature

The joke is also the citation. Writing what a creature learns in life back into
the creature its descendants inherit is *Lamarckian* evolution, and that is a
named research programme in evolutionary computation with forty years of
results behind it — not a metaphor this project invented. Each strand of the
design below has a home in that literature, and naming the home is the honest
way to say what is already known about the trade-off we have taken on.

### Lamarckian vs Baldwinian learning

The founding comparison is Hinton & Nowlan (1987),
[*How Learning Can Guide Evolution*](https://www.complex-systems.com/abstracts/v01_i03_a06/)
(*Complex Systems* 1, 495–502) — the **Baldwin effect**: lifetime learning
reshapes the fitness landscape and so changes what evolution finds, without the
learned values ever being written back into the genome. Whitley, Gordon &
Mathias (1994),
[*Lamarckian Evolution, the Baldwin Effect and Function Optimization*](https://doi.org/10.1007/3-540-58484-6_245)
(PPSN III, LNCS 866, 5–15) is the decisive empirical study, and its headline
finding is the one that matters here: **Lamarckian write-back usually converges
faster, but loses population diversity sooner than Baldwinian learning.**

Lamarck sits on the **Lamarckian side**, without hedging. An accepted candidate
in Phase 5 *becomes* the incumbent (`lamarck/src/run.rs`), learned weights and
all, and the next experiment's candidates are generated from that creature — the
learning is inherited, not merely a guide. So we buy the fast convergence, and
we buy the diversity loss along with it.

For us that half of the finding is not an academic footnote. Every optimiser in
this family is accept-only against a **single** incumbent: there is no
population to keep diverse, so the diversity that Whitley et al. measured
draining away is, here, already down to one creature before the run starts.
**Premature convergence** — the run settling into a local optimum around the
first incumbent and then proposing endless small changes it cannot accept — is
therefore the failure mode we are most exposed to, and most of what looks like
inefficiency in the generator is a deliberate counterweight to it:

- `--focus-policy weighted` re-draws which neuron is worked on every experiment,
  weighted by error influence and accept history, rather than sticking to the
  strongest one (`lamarck/src/focus.rs`); `high-error` is the greedy policy and
  the README tells you not to run it in production for exactly this reason.
- Phase 4 walks its candidate grids in **weighted-random** order, so an unlikely
  pairing keeps a nonzero chance of an early draw every batch, and the `random`
  strategy has no quota to cut — random accidents are accepted if they win.
- Structural grafts (`lamarck/src/grafts.rs`) replay changes that worked on a
  *previous* incumbent, which is the closest thing this design has to
  remembering a lineage rather than only its last member.

That we cannot cite a Baldwinian arm of our own is a real gap, not a claim of
superiority: the Whitley comparison was run against a population, and reproducing
it here would mean building one.

### Memetic algorithms

Evolution plus local search is a **memetic algorithm** — Moscato (1989),
*On Evolution, Search, Optimization, Genetic Algorithms and Martial Arts:
Towards Memetic Algorithms* (Caltech Concurrent Computation Program, C3P Report
826). That is what this repository is: NEAT-AI does the evolution elsewhere,
Lamarck is the local search bolted onto its champion.

Choosing *which* local search to apply is itself a studied problem — Ong & Keane
(2004),
[*Meta-Lamarckian Learning in Memetic Algorithms*](https://doi.org/10.1109/TEVC.2003.819944)
(*IEEE Trans. Evol. Comput.* 8(2), 99–110) — and Krasnogor & Smith (2005),
[*A Tutorial for Competent Memetic Algorithms: Model, Taxonomy, and Design
Issues*](https://doi.org/10.1109/TEVC.2005.850260)
(*IEEE Trans. Evol. Comput.* 9(5), 474–488), give the taxonomy. Lamarck's
version of that choice is deliberately coarse: nine strategies round-robin under
a shared budget and the journal records which of them earn their cost, so the
selection is *measured* but not yet *adaptive*. The one place it does adapt is
the focus selector, which boosts a focus that produced a winner and dampens the
sterile ones — meta-Lamarckian in spirit, over focuses rather than over
operators.

### Backpropagation-informed variants

Seeding evolutionary proposals with gradient information is mainstream
memetic/hybrid EA territory rather than a novelty; the interesting question is
how much authority the gradient is given. The modern comparison points are Such
et al. (2017), [*Deep Neuroevolution: Genetic Algorithms Are a Competitive
Alternative for Training Deep Neural Networks for Reinforcement
Learning*](https://arxiv.org/abs/1712.06567), and Salimans et al. (2017),
[*Evolution Strategies as a Scalable Alternative to Reinforcement
Learning*](https://arxiv.org/abs/1703.03864) — the gradient-free direction the
field largely moved to.

Lamarck gives the gradient the least authority it can: the learning signal
(`lamarck/src/backprop.rs`) only *proposes*, capped at a `0.01` absolute weight
delta, and the `backprop` strategy is skipped outright when no blame reached the
focus. Nothing a gradient suggests is accepted without a full-corpus score.

### Statistically informed variants

Building offspring from measured statistics rather than from crossover is the
**estimation-of-distribution algorithm** (EDA) family — Larrañaga & Lozano
(2002), [*Estimation of Distribution Algorithms: A New Tool for Evolutionary
Computation*](https://doi.org/10.1007/978-1-4615-1539-5) (Kluwer), with Pelikan,
Goldberg & Cantú-Paz (1999), *BOA: The Bayesian Optimization Algorithm*
(GECCO-99, 525–532) as the canonical model-building instance.

The `stats_*` strategies are an EDA move in shape: the observations cache
(`lamarck/src/observations.rs`) measures the distribution the creature is
actually operating in, and candidates are drawn from those moments — mean,
standard deviation, skewness, kurtosis, correlation with the error — rather than
from arbitrary deltas. It is fair to borrow the framing and unfair to claim the
algorithm: an EDA fits a probabilistic model over a *population* of good
solutions and samples the next population from it, with BOA learning the
variable linkages as well. Lamarck fits marginals of one incumbent's behaviour,
changes one neuron at a time, and models no linkage at all.

### Adventurous proposal, sceptical acceptance

Cheap proxy proposes, expensive true evaluation accepts: that is the
**surrogate-assisted EA** pattern, surveyed in Jin (2011),
[*Surrogate-assisted evolutionary computation: Recent advances and future
challenges*](https://doi.org/10.1016/j.swevo.2011.05.001) (*Swarm and
Evolutionary Computation* 1(2), 61–70). The two-phase screen/promote gate
(`lamarck/src/promote_gate.rs`) is exactly that shape — the screen scores a
subsample and may only *drop* a candidate, while the full-corpus promote score is
the sole thing allowed to declare a winner.

Our surrogate is a low-fidelity evaluation of the true objective rather than a
learned model of it, which makes its error measurable directly instead of
estimable: [`docs/screen-calibration.md`](docs/screen-calibration.md) is the
screen-Δ-versus-full-Δ calibration that a surrogate-assisted design owes its
reader, and the noise-aware gate is what that measurement bought.

The same framing describes the sibling optimisers — [NEAT-AI-Forests](https://github.com/stSoftwareAU/NEAT-AI-Forests),
[NEAT-AI-Ockham](https://github.com/stSoftwareAU/NEAT-AI-Ockham) and
[NEAT-AI-Rebase](https://github.com/stSoftwareAU/NEAT-AI-Rebase) — each proposes
adventurously by its own cheap criterion and defers acceptance to the same
authoritative scorer.

## Related repositories

- [NEAT-AI](https://github.com/stSoftwareAU/NEAT-AI) — TypeScript evolutionary trainer and current backpropagation implementation.
- [NEAT-AI-core](https://github.com/stSoftwareAU/NEAT-AI-core) — shared Rust creature/network implementation used by this project. Generic Lamarck code may migrate there later, but only after the experiment proves useful and its interfaces stabilise.
- [NEAT-AI-scorer](https://github.com/stSoftwareAU/NEAT-AI-scorer) — authoritative Rust scorer. Its directory/batch scoring path evaluates Lamarck candidate populations, and it alone decides whether a candidate is fitter: Lamarck must not duplicate this authority.

This repository follows the Rust workspace/tooling conventions of
NEAT-AI-scorer where practical.

## Scope

Lamarck answers one practical question:

> Can information gathered from the training observations, the current
> creature's internal behaviour, and conventional backpropagation produce useful
> mutations faster than ordinary evolutionary search alone?

A successful mutation may come from statistics, backpropagation, a structural
hypothesis, or dumb luck. Lamarck only cares that the authoritative score
improves, and records enough to tell which strategies actually earn their cost.

It is **not**:

- a replacement for the normal NEAT evolutionary process;
- a wholesale rewrite of NEAT-AI training;
- an optimiser allowed to accept predicted improvements without full scoring;
- an online/live trading optimiser;
- an attempt to modify many unrelated areas of a creature at once.

## Runtime model

Lamarck runs alongside the normal evolutionary system on other machines, so the
supplied creature is **perishable**: while Lamarck works, evolution may discover
a new global champion elsewhere. The default wall-clock budget is therefore
**45 minutes** (`--timeout-seconds 2700`), and cheap repeatable experiments are
preferred over one expensive analysis that eats the window. That is the design
bias throughout: an analysis earns its place only when its expected value
justifies the share of the run budget it consumes.

### Creature scale is read, not assumed

Lamarck optimises a creature that keeps evolving, so no dimension of any
particular creature is a design target here. Every run reads the dimensions of
the creature it was handed and records them — with the budgets it resolved from
them — in the journal `runHeader`, so a reader never has to infer the scale a
run worked at (issue #223):

```mermaid
flowchart LR
    C["supplied creature<br/>inputs / neurons / synapses"] --> S["CreatureScale"]
    T["--timeout-seconds<br/>--candidates"] --> B
    S --> B["ResolvedBudgets<br/>(lamarck/src/scale.rs)"]
    B --> H["journal runHeader<br/>creature + budgets"]
    B --> R["focus count,<br/>residual limits,<br/>Phase-G budget"]
```

Under the default `--scale-budgets fixed` those budgets are the literals the
crate shipped with; under `--scale-budgets derived` the size-dependent ones are
derived from the creature's own width and the run's wall clock. Which constants
are dimensionless, which are measured and which are size-dependent is
inventoried in
[`docs/scale-sensitivity.md`](docs/scale-sensitivity.md).

Streaming statistics, the 45-minute budget and cheap candidate proposals exist
so a run stays viable at whatever scale it is handed.

**Historical example, October 2025.** The production champion
then measured about `2511` inputs, `1` output, `~1590` hidden neurons, `~21k`
synapses, `forwardOnly: true`, and the measured economics throughout this
README were taken at that shape. It is dated evidence
of one creature, not the current target — the same champion has since been
observed near `7363` neurons and `49k` synapses. Cite it as a benchmark, never
as a size the code may assume.

## Usage

```bash
neat_ai_lamarck <creature.json> <training-data-dir> [OPTIONS]
neat_ai_lamarck report <experiments.jsonl>
```

A production-shaped invocation:

```bash
neat_ai_lamarck \
  creature.json \
  .lamarck/train-data \
  --scorer ../NEAT-AI-scorer/target/release/rust_scorer \
  --output-dir .lamarck \
  --timeout-seconds 2700 --candidates 100 --seed 1 \
  --focus-policy weighted --screen-sample-rate 0.05 \
  --grafts-path ~/.lamarck/grafts.json
```

### Required positional arguments

The run cannot start without them:

- current fittest creature JSON;
- training-data directory.

### Required, but defaulted

The run always uses these; the flag only overrides the value.

| Flag | Default | Purpose |
|------|---------|---------|
| `--scorer` | `rust_scorer` on `PATH` | NEAT-AI-scorer binary. Scoring is **mandatory** — safety invariant 3 lets only the scorer declare a candidate fitter, so a run that cannot spawn the binary aborts, at the Phase-0 gate or after 3 consecutive scorer failures when `--skip-phase0` is passed. |
| `--output-dir` | `.` | Holds `best.json`, `experiments.jsonl`, `winners/` and per-experiment working directories. |
| `--candidates` | `100` | Candidates generated per experiment. |
| `--scale-budgets` | `fixed` | Whether scale-sensitive budgets are fixed literals or derived from the supplied creature (issue #223). `fixed` is the pre-#223 run: the focus count and the structural residual limits are literals calibrated against a historical creature. `derived` resolves them from the creature this run was handed — sublinear in its width, bounded by the candidate budget and the wall clock — so an evolving creature is not optimised to the shape of an older one; under it the resolved focus count replaces `--focus-count`. Opt-in until a paired benchmark on score improvement per wall hour justifies moving the default, and `fixed` is the arm it is measured against. Any other value aborts the run. Resolved budgets are recorded in the journal `runHeader` under `budgets` on **both** arms. See [Creature scale is read, not assumed](#creature-scale-is-read-not-assumed) and [`docs/scale-sensitivity.md`](docs/scale-sensitivity.md). |
| `--timeout-seconds` | `2700` | Wall-clock budget (45 minutes). |
| `--strategy-priors` | `off` | Whether the run carries operator priors across runs (issue #221). `seed` reads `strategy-priors.json` at startup, discounts it for age and source/corpus drift, seeds the strategy ledger with it, and writes this run's own decayed evidence back at the end; `off` — the default — neither reads nor writes it and is the cold-start arm `seed` is measured against. Any other value aborts the run. See [Transferable operator priors](#transferable-operator-priors). |
| `--strategy-priors-path` | `<output-dir>/strategy-priors.json` | Priors file read at startup and written at the end under `--strategy-priors seed`. Point consecutive runs at one path to carry a single chain of evidence across output directories. |
| `--strategy-priors-half-life-hours` | `24` | Half-life of prior confidence: the persisted evidence is scaled by `0.5 ^ (age / half-life)`, and by zero once it is older than the 168h (7-day) maximum age. Must be finite, greater than `0` and no more than that maximum; anything else aborts the run instead of reverting to the default. Recorded in the journal `runHeader` under `seed`. |
| `--min-improvement` | `1e-6` | Absolute score delta required to accept, strict `>`. |
| `--screen-sample-rate` | `0.05` | Scorer subsample for the screen phase. `1` (or `>= 1`) disables screening. |
| `--screen-promote-threshold` | `1e-6` | Minimum sample-score Δ before a candidate earns a full-corpus score. Stays in force under `--screen-promote-gate noise-aware` as that gate's absolute floor. |
| `--screen-promote-gate` | `absolute` | Promote gate (issue #111). `absolute` is the pre-#111 run: promote on a bare `--screen-promote-threshold`. `noise-aware` prices the batch's own screen-Δ spread first and promotes on `Δ > max(k · σ̂, --screen-promote-threshold)`, so it can only ever promote a **subset** of what `absolute` does. Opt-in until a paired benchmark on accepts per wall-clock hour justifies moving the default — see [The promote gate](#the-promote-gate). Any other value aborts the run. |
| `--screen-promote-sigma-k` | `3` | σ̂ multiplier `k` for `--screen-promote-gate noise-aware`; ignored under `absolute`. Must be `> 0` — a non-positive or non-finite value aborts the run instead of reverting to the default. Recorded in the journal `runHeader` so an A/B arm is identifiable. |
| `--screen-threshold-mode` | `shared` | Screen threshold per candidate family (issue #220). `shared` is the pre-#220 run: one promote threshold for every strategy. `per-strategy` scales that threshold per strategy from the journal's own measured screen-versus-full-corpus history, and falls back to the shared threshold wherever the evidence is thin. Acceptance is untouched — the full-corpus scorer stays the only gate. Opt-in until a paired benchmark on score improvement per wall hour justifies moving the default, and `shared` is the arm it is measured against. Any other value aborts the run. See [Per-strategy screen thresholds](#per-strategy-screen-thresholds). |
| `--screen-control-rate` | `0.02` | Minimum share of **below-threshold** candidates a calibrated run promotes anyway, so the false negatives its thresholds create stay measurable. Rounded up, so any rejected batch buys at least one control. Must be `>= 0` and `< 1`, and `> 0` under `--screen-threshold-mode per-strategy` — a calibrated run with no control sample aborts rather than tightening a gate it cannot falsify. Ignored under `shared`, and recorded in the journal `runHeader` only under `per-strategy`, where a control sample is actually promoted. |
| `--scorer-cohort` | `off` | When to use the scorer's cohort mode (`rust_scorer --cohort`, issue #306), which scores a directory of creatures in one shared forward pass instead of one by one. `off` is today's run: scorer directory mode on every call. `screen` uses cohort mode only on screen subsample calls (exact cohort ranking for the screen); promote, Phase-0 and every full-corpus call that decides acceptance stay on directory mode, so the winner is verified by the ordinary full-corpus path. `all` uses it on every call. Acceptance policy is unchanged by any mode. Needs NEAT-AI-scorer v1.1.117+ for `screen` and `all`; an older scorer rejects the unknown flag and the call fails loudly. The scorer hosts only MSE/RMSE cost, forward-only creatures, no `HYPOT`/`HYPOTv2`/`MEAN` activation function, a union of at most 65 536 nodes, on CPU; otherwise it prints `[cohort] fallback to directory mode: <reason>` and scores in directory mode. Lamarck forwards that stderr, classifies each cohort call as hosted, fallback (with reason), unreported or failed, logs one `scorer cohort mode <mode>: N requested, H hosted, F fallback, U unreported, X failed; mean activation ratio R` line at the end of the run, and warns when cohort mode was requested but never hosted. Opt-in until a paired benchmark justifies moving the default: `scripts/run-scorer-cohort-ab.sh` runs `off`, `screen` and `all` per seed with the same `--seed` and tabulates wall seconds, `scoreImprovementPerWallHour` and hosted/fallback counts. Any other value aborts the run. Results: [docs/scorer-cohort.md](docs/scorer-cohort.md). |
| `--strategy-allocation` | `fixed` | How the candidate budget is split across the nine strategies (issue #218). `fixed` is the pre-#218 run: fixed opening quotas then round-robin. `adaptive` allocates each strategy slots from its decayed measured return — full-corpus score gain per second of scorer time. Opt-in until a paired benchmark on score improvement per wall hour justifies moving the default, and `fixed` is the arm it is measured against. Any other value aborts the run. See [Adaptive strategy allocation](#adaptive-strategy-allocation). |
| `--strategy-exploration-floor` | `0.2` | Share of the candidate budget `--strategy-allocation adaptive` reserves for exploration, spread evenly across every enabled strategy before value is consulted — the anti-monoculture guardrail. Must be between `0` and `1`; anything else aborts the run instead of reverting to the default. Recorded in the journal `runHeader`. |
| `--strategy-evidence-decay` | `0.9` | Per-experiment decay applied to measured strategy evidence (half-life ≈ 7 experiments), on top of the ×`0.25` an accept applies when it replaces the incumbent the evidence was measured against. Must be in `(0, 1]`; anything else aborts the run. Recorded in the journal `runHeader` under **both** modes, so a report replays either A/B arm with the decay that run used. |
| `--focus-policy` | `weighted` | `weighted` \| `high-error` \| `random` \| `unsaturated`. |
| `--baseline-reverify-interval` | `0` | Promote calls served from the run's **remembered** full-corpus baseline before one scores the incumbent again (issue #113). `0` is the pre-#113 run: every promote call carries the incumbent. A value `N >= 1` omits it from up to `N` consecutive promote calls — ≈20% of a promote call's creature-scores — then re-scores it and checks it against `--baseline-drift-epsilon`. Any accept off a remembered baseline is re-decided against a freshly scored pair before the incumbent is swapped. Recorded in the journal `runHeader`. See [The remembered baseline](#the-remembered-baseline). |
| `--baseline-drift-epsilon` | *auto* | Absolute baseline-score drift that **aborts the run** when baseline reuse is enabled (issue #113). **Omitted by default** — Lamarck auto-tunes from corpus size and Phase-0 error (`ε_f32 · error · log₂(N) · headroom`, clamped to `[1e-6, 1e-3]`). Pass an absolute value only for expert / A/B overrides; hosts (e.g. GRQ) must not ship a competing default. With the default `--baseline-reverify-interval 0` the canary is inactive (every promote is already self-paired). Accept safety is the paired re-score, not this epsilon. |
| `--focus-count` | `1` | Focus neurons an experiment proposes against (issue #109). The creature-wide learning and output-residual passes run **once per experiment** whatever this is, so `K > 1` amortises them over `K` focuses and splits `--candidates` between them. `0` aborts the run; `--focus-neuron` pins the focus and caps this at 1. `--focus-neighbourhood-neurons` adds the primary focus's region members on top of this set (issue #222). See [Phase 2](#phase-2--select-the-focus-neurons). |
| `--quick-sample-records` | `25000` | Record cap for `--quick` observations / focus / learning scans. |
| `--analysis-memo-entries` | `16` | Focus-dependent entries the cross-experiment analysis memo may hold. `0` disables memoisation; every entry is dropped whenever the incumbent changes. See [Memoised analysis across experiments](#memoised-analysis-across-experiments). |
| `--analysis-threads` | `4` | Worker threads folding record chunks in the two analysis scans. The analysis is **bit-identical at every thread count** — only the wall clock moves. `0` aborts the run. Not `num_cpus` on purpose: the scorer owns the box whenever it runs. See [Parallel analysis scans](#parallel-analysis-scans). |

### Genuinely optional

Leaving these unset changes behaviour.

| Flag | Effect when set |
|------|-----------------|
| `--seed` | Deterministic RNG seed. When unset a seed is drawn from OS entropy and recorded in the journal `runHeader`, so the run stays replayable. |
| `--max-experiments` | Stop after this many experiments, whichever of it and `--timeout-seconds` comes first. Unset = wall-clock bounded only. |
| `--focus-neuron` | Pin every experiment to one neuron UUID (debug / smoke); overrides `--focus-policy`. With `--focus-neighbourhood-neurons` set, the pinned neuron is the root the region is derived from, so the batch is also aimed at its members — see [Focus-neighbourhood expansion](#focus-neighbourhood-expansion). |
| `--structural-only` | Generate only synapse/neuron growth candidates. |
| `--no-mirrored-sampling` | Score signed perturbation candidates alone instead of beside their `−δ` mirror (issue #203). Mirrored pairs are **on** by default; this is the A/B arm the journal's `mirrorWinRate` is read against. See [Mirrored (antithetic) sampling](#mirrored-antithetic-sampling). |
| `--quantise-factor` | Grid factor for quantising new or changed IF conditions, in `(0, 1]` (issue #320). Overrides the per-run draw from 0.01, 0.025, 0.05, 0.10. A value outside `(0, 1]` (or non-finite) aborts the run. The resolved factor is recorded in the journal `runHeader` under `quantise`. See [Quantised IF conditions](#quantised-if-conditions-issue-320). |
| `--neutral-prune` | Opportunistically prune a synapse whose already-scored weight perturbation left raw error unchanged (issue #305). Off by default; opt-in arm. See [Neutral-perturbation pruning](#neutral-perturbation-pruning). |
| `--followup-candidates` | Follow-up candidates one accepted win may spend probing its own neighbourhood (issue #219). Default `0` — **off**, the arm the burst is measured against. The probes join the ordinary batch and face the same screen and full-corpus gate; `report` prices them against the ordinary trials they ran beside. See [Local follow-up search after an accept](#local-follow-up-search-after-an-accept). |
| `--followup-experiments` | Experiments one follow-up burst may span before it is dropped (issue #219). Default `2`; the candidate cap is spread across them, so this is what bounds a burst's wall-clock. Must be `>= 1` when `--followup-candidates` is set — `0` aborts the run rather than silently disabling the arm it was set for. |
| `--focus-neighbourhood-neurons` | Adjacent neurons a repeatedly successful focus may expand into (issue #222). Default `0` — **off**, the isolated-focus arm the expansion is measured against. The members share the same `--candidates` budget and every candidate records the root focus and the member it targeted. See [Focus-neighbourhood expansion](#focus-neighbourhood-expansion). |
| `--focus-neighbourhood-edges` | Edges one region expansion may traverse (issue #222). Default `4`. A neuron an accepted structural mutation grew is taken first; the rest are ranked by `\|weight\|`, so the region follows the highest-impact incoming and outgoing structure. An edge into an input neuron is skipped rather than charged against this budget — an input can never be a focus, so spending the budget there would let a first-layer focus never expand at all. Must be `>= 1` when expansion is on — `0` aborts the run rather than silently deriving an unreachable region. |
| `--focus-neighbourhood-radius` | Graph hops a region may reach from its root (issue #222). Default `1` — direct predecessors and successors only. Must be `>= 1` when expansion is on. |
| `--focus-neighbourhood-accepts` | Acceptances a focus must earn before its region is derived (issue #222). Default `1` — the measured-success trigger. `0` is the explicit-policy arm that expands every drawn focus, kept as the arm the trigger is compared against. |
| `--focus-neighbourhood-experiments` | Experiments one root may steer per accept it earned (issue #222). Default `2`. This is what stops a productive region monopolising the run: the allowance is renewed by a further acceptance and by nothing else. Must be `>= 1` when expansion is on. |
| `--fixed-candidate-quotas` | Use the legacy fixed per-phase quotas instead of scaling them with `--candidates` (issue #108). Caps a batch at ~33 distinct candidates on the production creature whatever `--candidates` says; kept only for A/B benchmarking against pre-#108 runs. Scaled quotas are the default (`--scale-candidate-quotas` is accepted as a no-op for older scripts), so the budget binds until the generator is genuinely exhausted. |
| `--quick` | Use the sampled `observations-quick.statistics` cache and cap focus/learning scans. Acceptance still uses the full corpus. |
| `--compute-correlations` | Compute the expensive input×input correlation matrix in observations. |
| `--skip-phase0` | Skip the Phase-0 parity gate. |
| `--preserve-losers` | Keep rejected candidate, promote, combo and graft working directories instead of deleting them. |
| `--grafts-path` | JSON store for structural graft memory; enables Phase-G replay and recording. Keep it outside any wiped work directory. |
| `--graft-replay-budget-seconds` | Wall-clock budget for Phase-G replay. Default: 10% of `--timeout-seconds`. |
| `--backprop-learning-rate` | Learning rate for `backprop` candidate proposals. Default: `0.01` (the NEAT-AI port value). Must be `> 0` — a non-positive or non-finite value aborts the run instead of reverting to the default. Recorded in the journal `runHeader` so an A/B arm is identifiable. |
| `--backprop-max-bias-adjustment-scale` | ± cap on one `backprop` bias step (`BackpropConfig::maximum_bias_adjustment_scale`). Default: `10`. On a focus whose blame mass saturates the cap the step is cap-bound at every learning rate, so this is the knob that resizes it — see [`docs/followup-economics.md`](docs/followup-economics.md). Must be `> 0`; a non-positive or non-finite value aborts the run. Recorded in the journal `runHeader`. |
| `--failed-cache` | Skip candidates a previous experiment or run already scored as failures, and backfill the batch so the scorer still runs at full width. **Off by default** until the feature proves it saves more scorer time than it costs. The cache is rebuilt at startup from `experiments.jsonl` (or its `failed-candidates.cache.json` snapshot), so it survives across runs. Turning it on adds RNG draws during backfill; with it off the run's RNG stream and journal are unchanged. |
| `--failed-cache-max-entries` | Size cap on the failed-candidate cache; the oldest entries are evicted past it. Default: `50000`, a worst case of ~25 MiB resident. `0` disables the cache. |
| `--failed-cache-max-age-seconds` | Drop failed-candidate entries older than this. Entries age from insertion, not from last use. Default: `604800` (7 days). `0` keeps entries until the size cap evicts them. |
| `--failed-cache-tolerance-abs` | Absolute bound for treating two candidate values as the same proposal: they match when their difference is within `max(abs, rel × largest magnitude)`. Default: `1e-9`; this is the bound that matches deltas passing through zero, where a relative bound has no scale to work with. |
| `--failed-cache-tolerance-rel` | Relative bound for the same comparison, which carries the match at large magnitudes. Default: `1e-6`. Changing either tolerance invalidates an existing cache snapshot, which is then rebuilt from the journal. |
| `--failed-cache-stand-down-margin-ms` | Milliseconds the overhead inside the stand-down window must exceed the savings inside it by before the cache is stood down. Default: `1000` — below a second of wasted run time the estimate's own noise is the larger term. |
| `--failed-cache-stand-down-window` | Experiments in the rolling window the guardrail judges the cache over; a losing window stands the cache down for the rest of the run (logged, journalled as a `cacheStandDown` line, run continues). Default: `20`, long enough that a cold cache — which pays lookup cost before it holds anything to hit on — is not stood down before it can warm up. `0` disables the guardrail. |
| `--failed-cache-max-bytes` | Resident-footprint ceiling in bytes, enforced by evicting oldest-first and logged whenever it bites. Default: `25600000` (~25 MiB), the entry cap's own worst case. `0` disables the ceiling; `--failed-cache-max-entries` still bounds the cache. |

## How a run works

```mermaid
flowchart TD
    SEED[Seed: use --seed or draw one; write runHeader to experiments.jsonl] --> P0
    P0[Phase 0: scorer baseline + parity gate] --> OBS[Phase 1: observations.statistics cache]
    OBS --> G[Phase G: replay stored structural grafts]
    G --> LOOP{budget left, cap not reached, not cancelled?}
    LOOP -- no --> OUT[best.json + experiments.jsonl + winners/]
    LOOP -- yes --> LRN[accumulate creature learning signal]
    LRN --> F[Phase 2: select focus neuron]
    F --> AN[Phase 3: focus + incoming-source statistics]
    AN --> GEN[Phase 4: generate candidates]
    GEN --> CAN{cancelled during analysis?}
    CAN -- yes --> OUT
    CAN -- no --> SCR[Phase 5a: screen on scorer subsample]
    SCR --> PRO[Phase 5b: full-corpus score baseline + promoted]
    PRO --> CMB[Phase 5c: score combos of improving candidates]
    CMB --> ACC{score delta > min-improvement?}
    ACC -- yes --> NEW[new incumbent, stamp best.json + winners/]
    ACC -- no --> KEEP[keep incumbent]
    NEW --> J[append experiments.jsonl]
    KEEP --> J
    J --> LOOP
```

### Phase 0 — authoritative baseline and parity

Before optimisation starts Lamarck scores the supplied creature with the
scorer (finite `score`/`error` required), computes its own whole-creature mean
squared error over the same training directory through the compiled network, and
compares the overlapping quantities within documented epsilon
(`lamarck/src/parity.rs`):

- **error:** abs `1e-6` or rel `1e-5`;
- **unpenalized score** `1 - error` vs `scorer.score + complexityPenalty`:
  abs `1e-5` or rel `1e-4`.

Unexplained disagreement aborts the run, which stops Lamarck optimising a subtly
different metric. `--skip-phase0` disables the gate.

### Phase 1 — `observations.statistics`

The training-data directory holds a one-time statistics cache,
`observations.statistics`. If it is absent, Lamarck scans the complete corpus
and writes it. `--quick` builds/reuses a sampled
`observations-quick.statistics` from the first `--quick-sample-records` records
(default `25000`) so smoke runs finish in minutes rather than about an hour on
GRQ-scale data. Full caches remain the production default.

The file is human-readable **JSON** carrying semver format and algorithm
versions plus enough identity metadata to reject stale caches: input observation
count, output count, record count, a deterministic corpus identity, creation
timestamp, and the cache mode. A statistics file for different training data is
never silently reused.

For every raw input observation, and every target, it records: count; mean;
variance and standard deviation; minimum and maximum; zero, non-zero and
non-finite counts; mean absolute value; RMS; population skewness and *excess*
kurtosis; and approximate 1/5/25/50/75/95/99% quantiles from a capped reservoir
sample.

The quantiles are found by multi-rank partial selection over the (up to
10,000-value) reservoir rather than a full sort
([#341](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/341)). The output
is bit-identical to the sort, so `algorithmVersion` is unchanged and existing
caches stay valid; see [`docs/observation-quantiles.md`](docs/observation-quantiles.md).

Skewness (`m3 / m2^1.5`) and excess kurtosis (`m4 / m2² − 3`, so `0` for a
Gaussian column) come free from the same streaming pass — the Welford
accumulator carries the third and fourth central moments. Both report `0` for a
constant or empty column, where distribution shape is undefined. They are
consumed by the `stats_skew_bias` candidate strategy below; the cache
`algorithmVersion` is `1.1.0` since they were added, so a pre-`1.1.0` cache is
rejected as stale and regenerated.

Relationships: observation/target Pearson correlations are always collected. The
expensive input×input correlation matrix is opt-in via `--compute-correlations`
(default off, after [#22](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/22)
removed fields nothing consumed). Each correlation is pairwise-finite: it uses
only the records where both of its columns are finite, the same rule the
per-column moments follow, so one non-finite record can no longer make it NaN
([#343](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/343)). A pair with
fewer than two such records reports `0`. The sums are taken over each column's
values minus a shift taken from a record the pair uses (never one it excludes),
so a constant column has exactly zero
variance and every correlation with it is `0`; summed unshifted, a constant
`0.1` column could round to a negative variance and a NaN correlation that left
the cache unreadable
([#347](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/347)).

**Covariances are derived, never stored.** For an all-finite pair a covariance
is exactly `r · σ_a · σ_b` from fields the cache already writes, so storing it
would duplicate data with nothing extra to say — the same trap #22 cleared. For
a pair with non-finite records it is an approximation: `r` counts only records
where both values are finite, while each σ counts its own column's finite values
([#343](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/343)). Callers
that want one use `ObservationsStatistics::input_covariance` (input×input,
`None` unless `--compute-correlations` ran) or `input_target_covariance`
(input×target), which apply that identity to the stored correlation and standard
deviations.

### Phase G — structural graft memory

With `--grafts-path` set, Lamarck keeps a local JSON store of structural changes
that previously won: added synapses and added hidden-neuron bridges, each with
its attachment requirements and a helpful/harmful tally.

Before the experiment loop it classifies every stored graft against the opening
fittest (present / applicable / inapplicable), retires the inapplicable ones,
scores each applicable graft as a single, then scores dampened combinations of
the helpful ones, and applies the best accepted result. Persistently harmful
grafts are retired. New structural accepts are recorded back into the store —
for a combo accept, each structural member is recorded at its **solo** weights,
never the dampened merge, so replay cannot double-dampen. A graft recorded from a condition-term add keeps its role: its id is `edge:<from>-><to>[condition]`, while untyped ids stay `edge:<from>-><to>`, and it counts as present only when an edge with that role exists. Replay re-quantises it on the replaying run's grid (issue #325).

Every creature sent to the scorer (candidates, combos and graft replays) is first finalised through neat-core's zero-weight pruning, so none introduces a new redundant exact-zero synapse; a graft that finalises to nothing is retired as `redundant-zero`. Zero edges inherited unchanged from the incumbent do not by themselves trigger compaction and are left alone (unifying incumbent compaction is out of scope here; see #297).

The finaliser also guards the input creature's `"frozen": true` structure (issue #318). It refuses, with a logged reason and without scoring, any candidate that breaks the contract against the incumbent: a frozen neuron is not removed and keeps its `type` and `squash` (its activation, or "squashing", function); no synapse into or out of a frozen neuron, and no frozen synapse, is added, removed or retargeted (identity is `fromUUID`, `toUUID`, `type`). A frozen value (a frozen neuron's bias or a frozen synapse's weight) never changes in ordinary optimisation: every candidate the run generates is refused if it changes one, whatever the value. It changes only in an explicit caller-supplied refit (`Finaliser::finalise_refit`), which names one frozen target and one finite value; the refit candidate must change that target to exactly that value and nothing else frozen, and is then scored like any other candidate. A refit that is non-finite, names a value that is not frozen, or arrives with a different or second frozen change is refused. Weights of unfrozen synapses touching a frozen neuron are not frozen values. Each candidate is judged alone, so refusing one candidate or refit never drops another, and the failed-candidate cache only skips a value within its tolerance of one already rejected. The same check runs on the compacted creature after zero-weight compaction (core compacts a copy with the `frozen` marks cleared, since neat-core's own frozen check would otherwise leave the redundant zero in place, and the marks are copied back onto what survives), and a graft whose replay is refused this way is kept in the store, as with any finaliser refusal.

### Quantised IF conditions (issue #320)

Each run uses one quantisation factor. By default the seed draws it from 0.01, 0.025, 0.05 and 0.10 on its own salted stream, so an override never shifts any other random draw. `--quantise-factor` overrides the draw with any finite value in `(0, 1]`. The factor list, the `grid-v1` scheme and grid rounding come from NEAT-AI-core's shared condition-quantisation helpers (the same list NEAT-AI-Forests uses); the draw stays Lamarck's policy. No factor is claimed to win.

The finaliser quantises every new or changed effective IF condition before the candidate is fingerprinted, cached, scored or promoted, on every candidate path (batch, backfill, combinations and graft replay):

- The condition is the set of condition-role synapses into the IF neuron. A constant neuron's term counts as `weight * bias`, so thresholds are ordinary terms; a zero-bias constant activates to 0, so its term is 0 and its weight is left alone. The IF bias does not take part in the predicate.
- Quantisation works on the positively normalised form, which keeps the predicate's sign. As in Forests, the scale is the largest absolute coefficient of the non-constant terms. The scale term stays exactly ±1 and every other non-constant coefficient snaps to the nearest multiple of the factor within `[-1, 1]`, or to ±1 when that is nearer, so a factor whose reciprocal is not an integer (such as 0.3) still lands on the grid and is tagged. A constant (threshold) term stays on the absolute grid `k * factor` at any size, so `x > 3.75` is on the 0.05 grid. A condition with no non-constant term takes its scale from the constants. Positive rescaling alone is not a change.
- Untouched conditions, branch weights and all other weights are left alone.
- A change that would round back to the incumbent's condition moves to the neighbouring grid point instead, so small mutations are not sterilised. Every moved term except the scale term steps one grid value in the direction of its change (a non-constant term never passes magnitude 1). If nothing can move, the incumbent's exact weights are kept, so a pure rescale of the incumbent is never scored. Candidates that then collapse to the same creature are deduplicated.
- Nothing is frozen: the grid limits resolution, not evolvability. A condition with any frozen condition synapse is left exactly as it is; a frozen IF neuron alone does not block it, because the weights of its unfrozen synapses are not frozen values (issue #318). A changed condition left off the grid this way is tagged `unquantised=true` rather than claiming the factor. A term on frozen structure (a synapse into or out of a frozen neuron) is never rounded to an exact zero, which compaction would remove and the finaliser would refuse; it keeps the smallest non-zero grid value of its sign.
- Structural add can propose a condition term. When the focus is an IF neuron, the opening batch offers the top-ranked unused source as a new `condition` synapse at the strategy's usual weight, in the slot of that source's doubled-scale untyped edge (only when the condition proposal joins the batch), and the finaliser quantises it like any other changed condition (issue #325). A source that already holds a condition synapse into the focus is not proposed.

Provenance:

- The journal `runHeader` records `quantise {factor, source, scheme}` on every run (`source` is `drawn` or `set`; `scheme` is `grid-v1`).
- Each accepted changed or new IF neuron gets the neuron tag `lamarck-quantise-factor` = `factor=…,scheme=grid-v1,source=…,seed=…,[unquantised=true,]corpus=…,originCorpus=…,mutation=…,experiment=…,origin=…`. `unquantised=true` marks an accepted changed condition left as built (a frozen condition synapse), so it is not on the factor's grid. `origin` is `forests(<original forests-quantise-factor value>)`, `lamarck-new` or `untagged`, and is kept across later changes. `originCorpus` is the `corpus=` field of the Forests tag when present, else `unknown` (also for `untagged`); `lamarck-new` uses the current corpus.
- The Forests `forests-quantise-factor` tag is never rewritten.
- A neuron that stops being IF loses the Lamarck tag.
- The accepted creature gets a creature-level `lamarck-quantise-factor` run summary.

### Creature validation gate

`neat_core::creature_validate` is the single definition of a valid creature —
shared with NEAT-AI over WASM and called natively here. Lamarck changes creature
structure, so it certifies its **own** output: every creature it assembles is
validated after the structure is final and before the value escapes, so a
violation is attributed to the graft or edit that caused it rather than to a
later consumer.

```mermaid
flowchart LR
    H[host creature] --> A["apply_graft / apply_grafts<br/>structural::add_neuron_bridge<br/>structural::split_incoming_synapse"]
    A --> V{"neat_core::creature_validate<br/>forward_only = true"}
    V -->|Ok| OUT([certified creature returned])
    V -->|ValidationFailure| ERR([Err: graft id + reason + message + index])

    classDef step fill:#dbeafe,stroke:#1d4ed8,stroke-width:2px,color:#0b2545
    classDef gate fill:#fef3c7,stroke:#b45309,stroke-width:2px,color:#451a03
    classDef good fill:#dcfce7,stroke:#15803d,stroke-width:2px,color:#052e16
    classDef bad fill:#fee2e2,stroke:#b91c1c,stroke-width:2px,color:#450a0a

    class H,A step
    class V gate
    class OUT good
    class ERR bad
```

The gate runs **at output, never on load**: an externally supplied host creature
is not this repo's bug to report, and load-time validation would cost on every
read. A failure is folded into the existing `Result<_, String>` channel carrying
the `ValidationFailure` reason, message and neuron / synapse index — never
swallowed, never degraded to a debug log. A refused structural edit rolls itself
back, so no caller is handed a half-rewired creature.

`ValidateOptions` are chosen deliberately (`lamarck/src/validate.rs`):
`forward_only: true`, because Lamarck only ever emits feed-forward creatures and
already refuses a backward edge at the point of insertion; `neurons` and
`connections` stay `None`, because Lamarck grows structure and has no fixed
expected counts.

Rule 25 of the shared rules requires synapses sorted by their compiled
`(from, to, role)` index triple (the role is the synapse type, and an untyped
synapse sorts as standard), so new edges are **inserted in canonical order** rather
than appended (`structural::insert_synapse_ordered`).

### Memetic records survive structure changes (issues #197, #199)

A creature's optional `memetic` record holds per-neuron bias deltas and
per-synapse weight deltas keyed to a **specific** structure — it is what a
Backprop or fine-tuning stage leaves behind. Rule 31 (`MEMETIC`) of the shared
rules checks referential integrity, not just shape, so a delta naming structure
that is gone fails the whole creature.

The rule Lamarck follows, in `lamarck/src/memetic.rs`:

| Pass | `memetic` |
|------|-----------|
| Removes a neuron or a synapse (`structural::split_incoming_synapse`) | **pruned** — dangling keys dropped |
| Appends structure (`add_synapse`, `apply_graft`, combo merges) | **kept** — every key still resolves |
| Tags only (`tags::serialize_creature_with_meta`) | **untouched**, along with `uuid` |

Pruning drops only what dangles: `MemeticExport::extra` (`generation`, `score`,
`ancestry`), every bias whose neuron survives and every weight whose edge
survives are kept, so `memetic = None` is never the fix. A rolled-back edit
restores the record it pruned.

Both boundaries are thin wrappers over `neat_core`'s
`CreatureExport::prune_memetic` / `MemeticExport::prune_to`, which live beside
rule 31 itself — so what Lamarck prunes and what Lamarck refuses cannot drift
from what the rule accepts. That matters for the one key shape Lamarck could
not resolve on its own: a neuron declaring no `id` still has one, the
deterministic hash of its uuid folded into `[1_000_000, 2_000_000_000)`. Lamarck
used to treat every numeric key in that range as unverifiable — neither pruned
nor refused — which left the original silent-candidate-loss reachable for a
memetic keyed by a derived id. Delegating closes that gap.

```mermaid
flowchart LR
    R["synapses.remove()"] --> P["memetic::prune_memetic<br/>→ neat_core CreatureExport::prune_memetic"]
    P --> V{"neat_core::creature_validate<br/>rule 31 MEMETIC"}
    V -->|Ok| W["memetic::assert_memetic_resolves<br/>→ same prune, names what it would drop"]
    V -->|refused| RB([roll back edge + memetic])
    W -->|resolves| D([best.json / batch files])
    W -->|dangling| E([Err: names the reference])

    classDef step fill:#dbeafe,stroke:#1d4ed8,stroke-width:2px,color:#0b2545
    classDef gate fill:#fef3c7,stroke:#b45309,stroke-width:2px,color:#451a03
    classDef good fill:#dcfce7,stroke:#15803d,stroke-width:2px,color:#052e16
    classDef bad fill:#fee2e2,stroke:#b91c1c,stroke-width:2px,color:#450a0a

    class R,P step
    class V,W gate
    class D good
    class RB,E bad
```

Before this, the split removed an edge without pruning, rule 31 refused the
bridge, and `candidates.rs` swallowed the error — so `structural_add_neuron`
**silently produced nothing** on every creature carrying a memetic weight for
the chosen edge. The write-path guard closes the other half: a dangling memetic
is now impossible to *write*, not merely impossible to construct through one
helper.

### Phase 2 — select the focus neurons

Each iteration focuses on `--focus-count` non-input neurons (default 1). The
default policy (`--focus-policy weighted`) draws weighted-random by **error
influence**: output residual L1 mass, or hidden `|total blame|` decayed by
distance to the nearest output, so deep diluted neurons rarely win. Outputs are
usually strongest but are not chosen every time, and zero-signal neurons are
never selected. The selector also folds in each neuron's own accept history.

`high-error` always picks the single strongest neuron and sticks there — avoid
it in production. `random` and `unsaturated` remain available for A/B work, and
`--focus-neuron` pins a UUID for debug and smoke runs.

#### Several focuses per experiment (`--focus-count`)

Most of the analysis phase is not focus-specific: the backprop learning signal
and the output-residual scan describe the **whole creature**, and the
improvement-signal ranking scores every eligible neuron. Spending all of that on
one focus amortises it over a single neuron — and if that neuron is saturated
with a dead gradient, over nothing at all.

`--focus-count K` draws `K` distinct focuses from the same ranking, runs the
focus-specific work (focus stats, incoming sources, residual refine) once per
focus, and merges the per-focus batches into one scored population.
`--candidates` is split between the focuses, largest share first.

```mermaid
flowchart TD
    S1["scan 1 — pre-focus (once per experiment)<br/>learning signal + output MAE"] --> RANK(["rank every eligible neuron"])
    RANK --> F1["focus 1<br/>focus scan + candidates"]
    RANK --> F2["focus 2<br/>focus scan + candidates"]
    RANK --> FK["focus K<br/>focus scan + candidates"]
    F1 --> POP[["one merged candidate batch"]]
    F2 --> POP
    FK --> POP
    POP --> SCORE{"screen / promote scoring"}
    SCORE --> WIN(["winner names its own focus"])
    WIN --> HIST["boost that focus;<br/>dampen the sterile ones"]

    classDef shared fill:#dbeafe,stroke:#1d4ed8,stroke-width:2px,color:#0b2545
    classDef focus fill:#cffafe,stroke:#0e7490,stroke-width:2px,color:#083344
    classDef pool fill:#ede9fe,stroke:#6d28d9,stroke-width:2px,color:#2e1065
    classDef outcome fill:#dcfce7,stroke:#15803d,stroke-width:2px,color:#052e16

    class S1,RANK shared
    class F1,F2,FK focus
    class POP,SCORE pool
    class WIN,HIST outcome
```

`K = 1` is the default and reproduces the pre-#109 run exactly, down to the
candidate stream for a given seed: the extra focuses are drawn only when they
are asked for, so the rng stream is untouched at `K = 1`.

Attribution follows the issue #74 member rule. Each candidate's provenance names
the focus it was proposed for, so an accepted winner boosts only **that**
focus's history in the weighted selector, and every other focus in the set is
dampened as sterile on its own candidates' full-corpus Δ.

### Phase 3 — creature-specific analysis

Static observation statistics describe the dataset; hidden-neuron behaviour
depends on the incumbent and is measured against that creature. For the selected
neuron Lamarck collects streaming pre-activation and post-activation statistics
(mean, variance, standard deviation, min/max, near-zero and saturation
fractions) plus, for each incoming connection, source statistics and the
source's relationship with the neuron's learning/error signal. Raw observation
sources reuse `observations.statistics` where mathematically equivalent; hidden
sources are measured from the current creature.

#### Two scans per experiment

The analysis work is grouped by what it depends on, so an experiment walks the
training sample **twice**, not once per measurement (`lamarck/src/analysis.rs`):

```mermaid
flowchart LR
    A["scan 1 — pre-focus<br/>learning signal + output MAE"] --> F(["choose focus neuron"])
    F --> B["scan 2 — post-focus<br/>focus stats + incoming sources<br/>+ residual source ranking"]
    B --> GEN(["candidate generation"])

    classDef scan fill:#dbeafe,stroke:#1d4ed8,stroke-width:2px,color:#0b2545
    classDef step fill:#ede9fe,stroke:#6d28d9,stroke-width:2px,color:#2e1065
    class A,B scan
    class F,GEN step
```

Scan 1 is focus-independent; scan 2 needs the focus that the first scan's
signals select — everything in a group shares one activation per record. Each
measurement
keeps its own streaming accumulator, and the standalone `collect_*` / `refine_*`
functions drive those same accumulators, so a fused result is bit-identical to
the per-pass one. The residual ranking streams the sample rather than
materialising it as activation probes.

#### Parallel analysis scans

Both scans are read-only reductions: each record contributes independently to a
set of accumulators. They therefore fold record chunks on `--analysis-threads`
workers (default 4, `lamarck/src/chunks.rs`).

Determinism comes from the **partition**, not the schedule. The sample is cut
into fixed 2048-record chunks — a function of the sample alone, never of the
thread count, the core count or the host — and the per-chunk partials are merged
in ascending **chunk order**, whichever worker finished first. One thread and
eight threads therefore fold the same partials in the same order and produce
bit-identical accumulators; `--seed` replay is unaffected. Every RNG draw
(`select_sparse`) happens on the calling thread before the workers start.

```mermaid
flowchart LR
    S["sample<br/>N records"] --> C1["chunk 0"] & C2["chunk 1"] & C3["chunk k"]
    C1 --> W["workers<br/>(--analysis-threads)"]
    C2 --> W
    C3 --> W
    W --> M["merge in chunk order<br/>0 → 1 → … → k"]
    M --> R(["one accumulator set<br/>identical at 1, 2, 8 threads"])

    classDef scan fill:#dbeafe,stroke:#1d4ed8,stroke-width:2px,color:#0b2545
    classDef step fill:#ede9fe,stroke:#6d28d9,stroke-width:2px,color:#2e1065
    classDef out fill:#dcfce7,stroke:#15803d,stroke-width:2px,color:#052e16
    class C1,C2,C3,W scan
    class S,M step
    class R out
```

A creature that is not `forwardOnly` carries activation state from one record to
the next, so it is folded as a **single chunk** — correctness before speed.

Measured on the 10-core M4 host with a production-shaped sample (25 000 records
× 2 511 inputs, `cargo run --release --example analysis_threads_bench`): the
analysis phase runs 1.9× faster at 2 threads, 3.1× at the default 4, and 4.1× at
8. The thread count in force is recorded in the journal `runHeader` as
`analysisThreads`, so a parallel arm that turned out *slower* than a serial one
is identifiable from its journal alone.

#### Memoised analysis across experiments

The incumbent only changes when an experiment is **accepted**, and accepts are
rare — `docs/followup-economics.md` records 0 accepts in 118 experiments. So for
almost every experiment the creature that scan 2 describes is byte-identical to
the one the previous experiment described, and a repeated focus makes the whole
scan redundant. Lamarck memoises the two incumbent-invariant results
(`lamarck/src/memo.rs`):

| Cached | Key | Effect on a hit |
|--------|-----|-----------------|
| Focus stats + incoming sources + ranked sources | `(incumbent, focus, sample)` | Scan 2 is skipped entirely. |
| Per-output MAE | `(incumbent, sample)` | Scan 1 still runs for the learning signal; only the residual accumulation is skipped. |

The learning signal is **never** cached: it is driven by a per-experiment seeded
RNG (`select_sparse`) and is deliberately different every experiment.

```mermaid
flowchart TD
    START(["experiment N"]) --> KEY["scope = content hash of incumbent<br/>+ analysis sample config"]
    KEY --> CHECK{"same scope as<br/>the held entries?"}
    CHECK -- no --> DROP["drop every entry"] --> MISS
    CHECK -- yes --> LOOK{"focus cached?"}
    LOOK -- no --> MISS["scan 2 runs, result stored<br/>with its measured ms"]
    LOOK -- yes --> HIT["memo hit — no training scan"]
    MISS --> J["journal memoHits / memoMisses / memoMsSaved"]
    HIT --> J

    classDef scan fill:#dbeafe,stroke:#1d4ed8,stroke-width:2px,color:#0b2545
    classDef step fill:#ede9fe,stroke:#6d28d9,stroke-width:2px,color:#2e1065
    classDef drop fill:#fee2e2,stroke:#b91c1c,stroke-width:2px,color:#450a0a
    class MISS,HIT scan
    class START,KEY,J step
    class DROP drop
```

The scope is a **content** hash of the creature, not the journal's coarse
`incumbentId` (which counts neurons and synapses only): a weight-only accept
leaves that id unchanged, so keying on it would serve stale analysis to the very
experiment after an accept. Any incumbent change — an accepted candidate, a
Phase-G graft, a changed `--quick-sample-records` — is a changed scope, and a
changed scope drops every entry before the next lookup is answered. Debug builds
additionally assert the held scope still matches the incumbent at use time.

Memory is bounded by `--analysis-memo-entries` (default 16), evicted
least-recently-used; each entry holds one focus's statistics, incoming rows and
ranked sources, so the bound is the focus fan-in, never the creature's neuron
count. `memoHits`, `memoMisses` and `memoMsSaved` are journalled per experiment
and totalled by `report`, so the memo's value is auditable — and a hit rate that
stays at 100% across an accept is the signature of a stale cache.

### Backpropagation

Lamarck ports NEAT-AI backprop behaviour by wiring creatures through neat-core's
`propagate_topological_loop_with_roles`, then folding the result into an
analyse-without-apply `LearningSignal`.

- Config / limits / learning signals: neat-core `backprop_signal`
- Learning rate and applying a signal: `lamarck/src/backprop.rs`
- Creature → `PropagateInput` layout + sparse selection: neat-core `propagate_layout`
- Training-data scan + sparse RNG: `lamarck/src/propagate_layout.rs`
- Apply (optional): `apply_learnings` clones the creature and writes proposed
  bias/weight updates — optimisation still accepts only via the scorer
- Defaults use fixed `generations: 1.0` and `sparse_ratio: 1.0` for
  deterministic full-network signals under a seeded RNG

A hidden neuron has no natural target — blame comes from the propagated learning
signal, never an invented `expected_hidden - actual_hidden`.

#### Aggregate neurons (MINIMUM / MAXIMUM / IF)

A neuron's *squash* is its activation ("squashing") function — `TANH` on a
typical hidden neuron; `MINIMUM`, `MAXIMUM` and `IF` are squashes too.

Lamarck passes each synapse's role (condition / positive / negative / standard)
to neat-core's `propagate_topological_loop_with_roles` (neat-core #929). For
each record the loop presents an aggregate neuron as an `IDENTITY` sum over
exactly the links that produced that record's activation (issue #83 moved into
neat-core). The `MEAN` squash no longer exists in neat-core (removed in
0.44.0; neat-core v0.44 rejects it on load, neat-core #977), so there is no
every-link case.

```mermaid
flowchart LR
    subgraph record["per training record"]
        A["aggregate neuron<br/>MINIMUM / MAXIMUM / IF"] --> B{"select carrying links"}
        B -->|MIN / MAX| C["single winning link"]
        B -->|IF| D["taken branch links<br/>(condition gates, never carries)"]
        C --> E["present as IDENTITY sum<br/>over the selection"]
        D --> E
        E --> F["neat-core standard path:<br/>bias + weight deltas, error upstream"]
    end
```

Without this, an aggregate output ends the reverse-topo walk before anything is
accumulated: on the production GRQ creature (`MINIMUM` output) the whole
learning signal was empty — 0 of 1600 neurons and 0 of 21 889 synapses carried
any blame.

Parity fixtures live under `lamarck/tests/fixtures/backprop/` (tolerances about
`1e-9`–`1e-6`). Regenerate goldens:

```bash
LAMARCK_REGEN_BACKPROP_FIXTURES=1 cargo test -p neat_ai_lamarck --test backprop_parity
```

### Phase 4 — candidate generation

Every candidate is a descendant of the current incumbent carrying a small,
interpretable change. `--candidates` (default `100`) sets the population size,
sized to keep a ~10-core scorer box saturated. The generator front-loads
structural probes, then round-robins the remaining budget across the strategies
below; `--structural-only` restricts it to growth candidates.

Those opening phases carry **fixed** quotas, and the round-robin fill that
follows them contributes at most three candidates per strategy, so on their own
they top out at ~33 on the production creature whatever `--candidates` says.
By default (issue #108) generation keeps going after them, sweeping the
ranked-source × weight-scale and ranked-source × squash grids a slice of every
family at a time, until the budget is met or the generator is genuinely
exhausted; `--fixed-candidate-quotas` reproduces the legacy ceiling for A/B
benchmarking. Each grid is visited in **weighted-random order** — a seeded
exponential race weighted by residual-correlation score (floored so unmeasured
sources stay drawable) — so the obvious pairings almost surely go first, yet
every pairing keeps a nonzero chance of an early draw each batch. Repeated
experiments therefore cover the whole grid in expectation with no cross-run
cursor to invalidate when an accept changes the incumbent. **Every** batch — default or scaled — drops duplicate proposals
rather than counting them, and the freed slot falls through to the next
strategy, so a batch of *N* is *N* distinct hypotheses (issue #119). Every
experiment logs — and journals, as `candidatesRequested` / `batchLimit` — which
of the three limits bound it:

```mermaid
flowchart LR
    OPEN["fixed opening quotas"] --> FULL{"budget met?"}
    FULL -- yes --> BUDGET(["budget reached"])
    FULL -- "no, --fixed-candidate-quotas" --> CEIL(["fixed quota ceiling"])
    FULL -- "no (default)" --> ROUND["round: adds x scales,<br/>growths x squashes,<br/>one of each weight strategy"]
    ROUND --> NEW{"anything new,<br/>or grid left?"}
    NEW -- yes --> FULL
    NEW -- no --> DRY(["generator exhausted"])

    classDef stage fill:#fef3c7,stroke:#b45309,stroke-width:2px,color:#451a03
    classDef stop fill:#dcfce7,stroke:#15803d,stroke-width:2px,color:#052e16
    classDef warn fill:#fee2e2,stroke:#b91c1c,stroke-width:2px,color:#450a0a

    class OPEN,ROUND stage
    class BUDGET stop
    class CEIL,DRY warn
```

| Journal tag | What it proposes |
|-------------|------------------|
| `backprop` | Bias, or the strongest incoming weight, stepped by the accumulated learning signal (absolute weight delta capped at `0.01`). Skipped entirely when no blame reached the focus — the batch slot goes to a strategy that can clear `--min-improvement` (issue #83). |
| `mean_error_bias` | Output-focus `bias += mean((target - post) * derivative)`, damped to a tenth and skipped when the neuron is saturated. |
| `stats_weight` | Weight nudge on the best incoming source, direction from its correlation with the error, magnitude scaled by the source's standard deviation. |
| `stats_bias` | Bias step scaled by the measured pre-activation spread, pushed away from saturation. |
| `stats_skew_bias` | Output-focus bias stepped a quarter of the way from the target's mean towards its median when `\|skewness\| ≥ 0.25`, damped by the target's excess kurtosis and skipped when the neuron is saturated. |
| `structural_add` | New upstream synapse from a residual-ranked unused source, weight from a fraction of the residual OLS coefficient. On an IF focus it also proposes the top-ranked source as a new `condition` term (issue #325). |
| `structural_add_neuron` | New hidden neuron bridging top residual sources into the focus, squash chosen from the residual sign and observation scale; falls back to splitting the strongest incoming synapse. |
| `structural_weaken` | Halves the weight of the smallest-magnitude incoming synapse. |
| `random` | Random bias or weight delta within ±0.05. |

There is no fixed quota for random controls — random accidents are valid
improvements and are accepted if they win. Candidate changes use measured source
scale and neuron behaviour rather than arbitrary absolute deltas, and each
strategy produces alternatives around its preferred direction instead of trusting
a single estimated optimum.

Every candidate records the strategy, a full-precision description of the exact
mutation, and the old/new value for scalar changes.

### Adaptive strategy allocation

That round-robin is *measured* — the journal names the strategy behind every
candidate and every accept — but it is not *adaptive*: the nine strategies above
share the budget however they perform. `--strategy-allocation adaptive`
(issue #218) allocates each strategy a share of `--candidates` from its decayed
**measured return**, and `--strategy-allocation fixed` — the default — keeps the
round-robin split as the arm it is measured against.

The return is authoritative full-corpus improvement per unit measured cost,
never screen score:

```text
reward_units = max(accepted full-corpus Δ, 0) / --min-improvement + 0.05 × screen→promote conversions
value        = reward_units / (scorer seconds the strategy's own candidates caused + 10)
```

Screen milliseconds are shared across every candidate in the batch and promote /
combo milliseconds across the candidates that were promoted, both read from the
experiment's own `scorerCalls`, so a `report` reproduces exactly what the run
computed. A strategy that has cost time and returned nothing is worth zero,
never negative: a rejection is evidence about one proposal, not a debt. The
`+ 10` is a shrinkage prior of ten scorer seconds — roughly one full-corpus
creature score — which prices a thin sample honestly and is what makes decay
reach the allocation rather than only the ledger: a bare `reward / cost` ratio
is scale-invariant, so discounting an arm would not move a single slot.

Four things stop this becoming a `structural_add` monoculture:

- `--strategy-exploration-floor` (default `0.2`) is reserved **before** value is
  consulted and spread evenly, the odd slots going to the arms tried least, so
  every enabled strategy keeps whole slots however well one is doing. Where a
  focus share is too small to seat every arm at once, that reserve rotates
  through the coldest arms instead of stranding any of them.
- Arms that have been tried least are lifted by a UCB bonus towards one
  imagined improvement at the accept bar, priced against the pool's average
  measured cost so it means the same thing at any batch size. It is zero before
  anything has been tried, so an unmeasured pool is split **evenly** — note that
  this is not the same batch the fixed allocation generates, whose opening
  quotas deliberately front-load structural probes.
- `--strategy-evidence-decay` (default `0.9`, half-life ≈ 7 experiments)
  discounts every arm each experiment, and an accept discounts the whole ledger
  again by `0.25`: the evidence describes a creature that has just been
  replaced.
- A proposal over its strategy's slots is **held back, not dropped**, and is
  admitted at the end if nothing fresher could fill the budget — each leftover
  slot going to the strategy least over its share, so the refill follows the
  allocation rather than proposal order. An allocation reorders a batch; it
  never scores a short one. A strategy the allocation does not name is uncapped
  rather than silenced.

The slots, and the value each strategy was worth when they were drawn, are
journalled per experiment as `strategyAllocation` and totalled by `report`. The
mechanism and the paired A/B protocol —
`scripts/run-strategy-allocation-ab.sh`, compared on score improvement per wall
hour — are [`docs/strategy-allocation.md`](docs/strategy-allocation.md).

### Transferable operator priors

Lamarck runs are deliberately short, because the champion they are handed goes
stale — so every run re-discovers which mutation families are currently
productive, even though earlier journals already measured that.
`--strategy-priors seed` (issue #221) carries the **operator-level** half of
that knowledge forward: one decayed evidence row per strategy — trials,
screen→promote conversions, accepts, full-corpus score gain and measured scorer
cost — persisted to `strategy-priors.json` and used to initialise the next run's
strategy ledger. `--strategy-priors off` — the default — starts cold and is the
arm the seeded run is measured against.

This is not graft replay and not the failed-candidate cache: the file carries no
creature, no mutation, no focus neuron and no scalar, so **no historical
candidate can be replayed even in principle**. Every candidate is still
generated, screened and scored exactly as it would be on a cold start; what
transfers is which *kinds* of experiment have paid.

A prior is folded in scaled by a confidence, the product of three discounts:

- **Age** — `0.5 ^ (age / --strategy-priors-half-life-hours)`, and exactly zero
  beyond the 168h maximum age.
- **Corpus** — the training-data fingerprint must match, or the evidence keeps
  `0.25`. A corpus that could not be fingerprinted at either end counts as a
  mismatch: unconfirmed is not confirmed.
- **Source creature** — the same creature keeps full confidence, the same
  topology with different weights keeps `0.5`, and a drifted topology keeps
  `0.25`.

The scaled mass is then capped at **25 trials per arm**, so however long the
history behind a prior is it is worth a fraction of one batch of the run's own
measurement. From there the ordinary `--strategy-evidence-decay` discounts the
prior alongside everything else once per experiment, so its share of an arm's
standing falls geometrically as the run measures its own evidence — which is
what lets a handful of contradicting experiments take the allocation back. The
exploration floor is untouched and still mandatory.

Priors move slots, so they act **only under `--strategy-allocation adaptive`**;
a seeded run under the default fixed split warns and changes nothing. At the end
of the run the file is replaced by what that run itself measured — the inherited
rows are subtracted back out, so a nightly chain cannot re-stamp week-old
evidence as fresh — unless the file already there could not be read, in which
case it is refused and left untouched rather than overwritten with less history.

What was seeded, and the confidence behind it, is journalled once as a
`strategyPriors` line and reported by `report` under `strategyAllocation.priors`
with a per-strategy `priorTrials` / `priorShare` split, so prior-driven standing
is never read as fresh evidence. The mechanism and the paired A/B protocol —
`scripts/run-strategy-priors-ab.sh`, compared on score improvement per wall hour
— are [`docs/strategy-priors.md`](docs/strategy-priors.md).

### Mirrored (antithetic) sampling

Salimans et al. 2017 evaluates every perturbation `ε` together with its negation
`−ε`. The two evaluations are negatively correlated, so their difference prices
the local slope with far less noise than two independent draws — which matters
here, where a fleet win lands around `1e-04` and an unpaired estimate at that
scale is as likely to discard a win as to find one. Mirrored pairs are **on** by
default; `--no-mirrored-sampling` is the arm they are measured against.

A candidate qualifies when it moves **exactly one scalar** of the incumbent —
one neuron bias or one synapse weight — and changes nothing else. That is the
whole signed-perturbation family: `backprop`, `mean_error_bias`, `stats_weight`,
`stats_bias`, `stats_skew_bias`, `structural_weaken` and the scalar half of
`random`. Structural candidates (a grown neuron, an added synapse, a grafted
subtree) change the shape of the creature, have no meaningful negation, and are
never mirrored. Follow-up probes (issue #219) are the one further exemption:
they join the batch after generation and are already planned in both directions
— a step further along the winning move and a partial back-off — so mirroring
them would spend the burst's own cap on a twin it has effectively already
proposed. They do respect a retired axis, exactly as the generator does.

The `−δ` twin joins the **same** batch, so both halves are written into one
scoring directory and priced by one scorer call against identical records — the
only comparison [Phase 5](#phase-5--authoritative-candidate-scoring) permits. A
twin the hard bias/weight limit would clamp is not emitted at all: a clamped
`−δ` is no longer the antithesis of `+δ`, and a pair that is not exactly
opposite cannot cancel the noise it exists to cancel. Both halves carry a
`mirror` provenance entry naming the `axis` (`bias:<uuid>`,
`weight:<from>-><to>`, or `weight:<from>-><to>[<type>]` for a typed synapse
such as an `IF` neuron's `condition` input), the signed `delta` and the `role`
(`original` / `mirror`), which is what lets `report` re-pair them from a journal alone.

```mermaid
flowchart TD
    PROP["strategy proposes a candidate"] --> ONE{"moves exactly<br/>one scalar?"}
    ONE -- "no (structural)" --> SOLO(["batch: unpaired"])
    ONE -- yes --> DEAD{"axis retired<br/>this incumbent?"}
    DEAD -- yes --> HOLD["held back"]
    HOLD --> SHORT{"budget unmet<br/>at the end?"}
    SHORT -- yes --> PAIR
    SHORT -- no --> DROP(["not proposed"])
    DEAD -- no --> PAIR["emit −δ twin"]
    PAIR --> SCORE["one scorer call,<br/>one baseline, same records"]
    SCORE --> BOTH{"did either<br/>direction win?"}
    BOTH -- yes --> WIN(["the winner competes to accept"])
    BOTH -- no --> RETIRE(["axis retired:<br/>journalled as mirrorAxisFailures"])

    classDef stage fill:#fef3c7,stroke:#b45309,stroke-width:2px,color:#451a03
    classDef stop fill:#dcfce7,stroke:#15803d,stroke-width:2px,color:#052e16
    classDef warn fill:#fee2e2,stroke:#b91c1c,stroke-width:2px,color:#450a0a

    class PROP,PAIR,SCORE,HOLD stage
    class SOLO,WIN stop
    class DROP,RETIRE warn
```

A pair where **both** sides lose is a measurement, not a non-result: both
directions were priced against identical records and neither improved, so the
incumbent sits at a local optimum along that axis. The axis is journalled as a
`mirrorAxisFailures` entry and the generator stops leading with it until an
accept moves the incumbent, which re-opens every axis at once. Retirement
**deprioritises** an axis rather than banning it: a held-back proposal is
admitted at the end of generation if the rest of the generator could not fill
the budget, because an empty batch slot buys nothing at all. Turning mirroring
off retires nothing — with no pair there is no evidence to retire an axis on.

Note that mirroring suppresses re-proposals at the source, which is the same
work the opt-in [failed-candidate cache](#failed-candidate-cache-economics) does
one experiment later. On a run with both on, the cache sees fewer repeats to
skip; its stand-down guardrail prices that and disables it if it stops paying.

### Neutral-perturbation pruning

Experiment, **off by default** (`--neutral-prune`, issue #305). The hypothesis,
not yet proven, is that a single-synapse weight perturbation the run has
already scored (any strategy, including `structural_weaken` and mirrored pairs)
which materially changed the edge's effective contribution, yet left paired raw
prediction error unchanged against the incumbent `baseline` in the same scorer
batch, marks a synapse whose removal can be compensated. There is no dedicated
scan and no new random probe. This differs from magnitude-based compaction
(zero-weight incumbent edges are excluded) and from harmful-synapse discovery.

**Detection.** Only candidates differing from the incumbent in exactly one
synapse weight, with a finite score in the same batch as the `baseline`, count.
*Neutral* means |Δ raw error| ≤ the run's `--min-improvement` floor, in both
directions: any single-edge trial on the same edge in the batch that moved error
beyond the floor vetoes the edge. *Material* means |Δw| × the source's measured
activation standard deviation (from the focus scan's incoming-source statistics;
|mean| when the deviation is zero) exceeds that floor. Edges without measured
source statistics are never hinted; the source mean is never guessed. An edge
the creature file marks `frozen`, or one into or out of a `frozen` neuron, is
never hinted either. Hints confirmed by both sides of a mirrored pair rank
first.

**Nomination.** Each edge (from UUID, to UUID, role) is nominated once per
incumbent. The pruned creature comes from neat-core's `prune_synapse`, with the
measured source mean as compensation (no local rewrite). The nomination is
declined, and the incumbent kept unchanged, when the core reports an
uncompensated target (aggregate or `IF`), when the result carries more
zero-weight synapses than the incumbent (no fabricated zeros, see
NEAT-AI-core #908), when the creature fails validation, or when the edge is
frozen.

**Budget and gates.** Nominated candidates join the next experiment only if the
incumbent is unchanged (otherwise dropped as stale). They occupy ordinary
candidate slots, at most a quarter of `--candidates`, so the batch stays within
the ordinary budget. They face the same screen, promote, full-corpus scoring and
acceptance; additionally, a pruned candidate whose full-corpus raw error
regresses beyond the floor cannot win.

```mermaid
flowchart LR
    S["screen scores"] --> H["neutral hint"]
    H --> N["nominate once<br/>per incumbent"]
    N --> P["core prune_synapse"]
    P --> B["next batch slot"]
    B --> A["screen / promote / accept"]
```

**Journal.** With the flag on, each experiment carries `neutralPrune`
(`hints`, `deduplicated`, `declined`, `nominated`, `attempts`, `staleDropped`,
`errorRegressions`, `attemptOutcomes`, `confirmedImprovements`,
`marginalCostMs`) and the header records `neutralPrune`. `attemptOutcomes`
lists each full-corpus-scored removal's error, score and synapse-count deltas,
and whether it was barred. `marginalCostMs` is the removals' share of the
round's scorer time. Wins and cost are attributed to strategy `neutral_prune`
in the per-strategy economics report.

**Status.** Retained as an opt-in flag, default off. Paired A/Bs on a synthetic
benchmark: negative from a random incumbent (4 of 9 pairs), positive from
pre-trained incumbent A (10 of 10 pairs over two builds) but not repeated on a
second pre-trained incumbent B (1 of 4 pairs, mean −0.00003 per 240 s run). The
gain is incumbent-dependent, and the default is unchanged. See
[`docs/neutral-prune-economics.md`](docs/neutral-prune-economics.md).

### Local follow-up search after an accept

> **Not to be confused** with the #75 *follow-up economics campaign*
> ([`docs/followup-economics.md`](docs/followup-economics.md),
> `scripts/run-followup-economics.sh`), which is a set of measurement arms run
> from the shell. This section is the in-run search described below; the two
> share only the English word.

An accepted candidate is stronger evidence than a merely useful focus: the
authoritative scorer has just confirmed real gradient or structure at one place
in the creature. With `--followup-candidates` set, that win emits a **bounded
local search plan** — nearby weight scales around the winning move, an alternate
squash for a neuron it grew, a partial back-off of the winning step — which the
next experiment adds to its ordinary batch. Off by default: the probes occupy
scorer slots the ordinary batch would otherwise not have paid for, and whether
they earn them is exactly what the on/off A/B measures.

The burst is exploitation, not acceptance. A probe is an ordinary member of the
batch: written into the same scoring directory, screened by the same gate, and
accepted only by the same full-corpus scorer call. There is no path from a
follow-up to an acceptance that any other candidate does not take.

```mermaid
flowchart TD
    WIN(["accepted winner"]) --> DIFF["diff vs the creature it replaced:<br/>new synapses, grown neurons, moved scalars"]
    DIFF --> PLAN["bounded plan:<br/>weight scales, squashes, bias steps"]
    PLAN --> NEXT["next experiment's batch"]
    MIX["ordinary strategy mix<br/>(random controls included)"] --> NEXT
    NEXT --> DEDUP{"already proposed,<br/>or known-failed?"}
    DEDUP -- yes --> DROP(["dropped, slot not spent"])
    DEDUP -- no --> GATE["same screen + full-corpus gate"]
    GATE --> ACCEPT(["accept, or reject"])
    PLAN --> CAP{"cap spent, or<br/>burst expired?"}
    CAP -- yes --> BROAD(["back to the broad mix"])

    classDef stage fill:#fef3c7,stroke:#b45309,stroke-width:2px,color:#451a03
    classDef stop fill:#dcfce7,stroke:#15803d,stroke-width:2px,color:#052e16
    classDef warn fill:#fee2e2,stroke:#b91c1c,stroke-width:2px,color:#450a0a

    class DIFF,PLAN,NEXT,GATE,MIX stage
    class WIN,ACCEPT,BROAD stop
    class DROP warn
```

Four guardrails bound it:

- **Hard caps.** `--followup-candidates` caps the probes one win may spend and
  `--followup-experiments` caps the experiments its burst may span; whichever
  binds first ends the burst. The next accept plans its own, replacing whatever
  is left of the old one — its parent is no longer the incumbent.
- **Exploration is retained.** Probes are *added* to the batch rather than
  displacing it, so the broad strategy mix — random controls included — is still
  proposed. They raise the batch target by their own count, so a `--failed-cache`
  run still backfills the ordinary batch to the full `--candidates` width beside
  them. A winner's neighbourhood is not assumed smooth.
- **Deduplicated.** A probe reproducing a candidate the generator already put in
  the batch is dropped before it costs a scorer slot; a probe on an axis
  [mirrored sampling](#mirrored-antithetic-sampling) has retired is not
  proposed at all, because both its directions already lost against this
  incumbent; and the opt-in
  [failed-candidate cache](#failed-candidate-cache-economics) filters probes
  exactly as it filters everything else. A probe whose target has since gone, or
  whose step would breach the hard bias/weight limit, is dropped rather than
  clamped into a different hypothesis.
- **Separately reported.** Probes carry the `follow_up` strategy and a
  `followUp` provenance link naming the parent winner, so the journal and
  `report` price the burst apart from the ordinary trials it ran beside.

### Focus-neighbourhood expansion

A focus the scorer keeps rewarding may not be a useful *neuron* so much as one
neuron of a useful local *subgraph*. With `--focus-neighbourhood-neurons` set, a
focus that has earned `--focus-neighbourhood-accepts` measured acceptances
derives a **bounded region** — itself and the neighbours reached along its
highest-impact incoming and outgoing edges, with any neuron an accepted
structural mutation recently grew taken ahead of them — and the ordinary
generator proposes against each member in turn. Growth is a ranking preference,
not an exemption: a grown neuron still has to lie inside the region's radius to
join it. Off by default: a region costs a focus scan per member and
splits `--candidates` across them, and whether aiming the batch at adjacent
structure earns that is exactly what the on/off A/B measures.

The root is whichever focus the experiment drew — or the one `--focus-neuron`
pinned. Under `--focus-count K > 1` only the primary focus expands, so the
region is one bounded addition to the set rather than one per focus.

Expansion changes *where* the batch is aimed, never how a candidate is accepted.
A candidate proposed against a member is an ordinary member of the batch, faces
the same screen and the same full-corpus gate, and carries a `neighbourhood`
provenance link naming the root focus and the member it actually targeted.

```mermaid
flowchart TD
    DRAW(["focus drawn by --focus-policy<br/>(random / control draw unchanged)"]) --> TRIGGER{"accepts >= trigger,<br/>and allowance left?"}
    TRIGGER -- no --> ISOLATED["isolated focus:<br/>the whole batch aims at it"]
    TRIGGER -- yes --> REGION["derive region:<br/>root + ranked neighbours + grown neurons"]
    REGION --> LIMITS{"neuron / edge /<br/>radius caps"}
    LIMITS --> MEMBERS["root and members share --candidates"]
    MEMBERS --> STAMP["each candidate stamped with<br/>rootFocus + member + role"]
    ISOLATED --> GATE["same screen + full-corpus gate"]
    STAMP --> GATE
    GATE --> ACCEPT(["accept, or reject"])
    ACCEPT --> RENEW["allowance renewed only by a further accept"]

    classDef stage fill:#fef3c7,stroke:#b45309,stroke-width:2px,color:#451a03
    classDef stop fill:#dcfce7,stroke:#15803d,stroke-width:2px,color:#052e16

    class REGION,MEMBERS,STAMP,ISOLATED,GATE,LIMITS stage
    class DRAW,ACCEPT,RENEW stop
```

Four guardrails bound it:

- **Evidence, not domain knowledge.** The trigger is the run's own measured
  accept count for that focus. `--focus-neighbourhood-accepts 0` is the explicit
  policy arm — expand every drawn focus — kept as the arm the measured trigger is
  compared against.
- **Hard caps.** `--focus-neighbourhood-neurons`, `--focus-neighbourhood-edges`
  and `--focus-neighbourhood-radius` bound the members, the edges the region
  spans and the graph hops it reaches. All three bind at once, so a region stays
  a region rather than becoming a section of the network. An edge into an input
  neuron is skipped rather than charged against the edge budget: an input can
  never be a focus, so spending the budget there would let a focus fed by
  several strong inputs — exactly the shape this feature is for — exhaust it
  before reaching one targetable neighbour and silently never expand.
- **No monopoly.** A root may steer only `--focus-neighbourhood-experiments`
  experiments per accept it earned; the allowance is renewed by a further
  acceptance and by nothing else. The root itself is still drawn by the ordinary
  focus policy every experiment, so random / control focus selection happens
  exactly as it did before.
- **Separately reported.** The journal records the region on the experiment and
  the root/member link on every candidate, so `report` prices the neighbourhood
  arm against the isolated one on **wins per wall hour** and states whether the
  follow-on wins of an expanded experiment landed on the original focus or on
  adjacent structure.

A member is an ordinary focus for the experiment it is proposed against, so it
feeds the [weighted focus history](#phase-2--select-the-focus-neurons) exactly as
a drawn focus does: a member that wins is credited and becomes likelier to be
drawn on its own later — the local-subgraph hypothesis, tested by the selector
rather than asserted — and a member that proposes nothing useful is dampened as
sterile just as any barren focus is.

### Phase 5 — authoritative candidate scoring

The incumbent plus all candidates are written to a temporary directory:

```text
candidates-exp-7/
    baseline.json
    candidate-000.json
    candidate-001.json
    ...
```

Those files are **compact** JSON: `rust_scorer` is their only reader, and on the
production creature the pretty-printer's indentation is ≈30% of the ~87 MB a
batch writes and the scorer then parses. The promote directory hard-links the
promoted files from the screen directory rather than copying them, falling back
to a copy when the link cannot be made. `best.json`, `winners/` and every other
human-facing artefact stay pretty-printed. What that was worth — including the
wall-clock null result — is measured in
[`docs/compact-batch-io.md`](docs/compact-batch-io.md).

Scoring runs in three steps:

1. **Screen** the full candidate directory with
   `rust_scorer --sample-rate 0.05 --sample-phase <n> …`. The sample phase
   rotates per experiment. What a screen call costs against a full-corpus one —
   fixed per call, marginal per creature — is measured in
   [`docs/scorer-call-cost.md`](docs/scorer-call-cost.md), the source of truth
   for both.
2. **Promote** only stems the promote gate admits into a full-corpus batch, so
   full-corpus time is not spent on sample noise. An empty screen ends the
   experiment without a full-corpus call. Which gate is in force is
   `--screen-promote-gate` — see [The promote gate](#the-promote-gate).
3. **Combine** — when two or more promoted candidates each beat the baseline,
   their mutation deltas are merged into combination creatures (all pairs, then
   triples, budget-capped) and scored in one further full-corpus batch **with
   the incumbent**, and each combo is judged against that incumbent score rather
   than the promote call's (see [Same-call deltas](#same-call-deltas)).
   Synapses newly stacked into the same target by `k` members are scaled by
   `k^-0.5` so a merge is not louder than the sum of its evidence. Conflicting
   edits to the same neuron or edge are skipped.

How well that screen predicts the full-corpus verdict is measured, from the
journals already in hand, in
[`docs/screen-calibration.md`](docs/screen-calibration.md): over 244 promotions
the rank correlation between screen Δ and full-corpus Δ is **-0.55**, and the
`1e-6` threshold sits at about **one** standard deviation of the screen's own
sampling noise.

#### The promote gate

`--screen-promote-gate` chooses how step 2 decides. **The default is unchanged
by issue #111** — `absolute` is exactly the pre-#111 run:

```mermaid
flowchart LR
    SCREEN[["screen Δ per candidate"]] --> GATE{"--screen-promote-gate"}
    GATE -->|"absolute (default)"| ABS["Δ > --screen-promote-threshold"]
    GATE -->|"noise-aware"| SIGMA["σ̂ = q25(|Δ|) / 0.3186"]
    SIGMA --> NA["Δ > max(k · σ̂, --screen-promote-threshold)"]
    ABS --> FULL[["full-corpus promote batch"]]
    NA --> FULL
    ABS -.->|"below the bar"| DROP["dropped — no full-corpus score"]
    NA -.->|"below the bar"| DROP
```

σ̂ is the **lower quartile of the batch's own absolute screen deltas**, rescaled
as if that quartile came from a half-normal. A low quantile is used on purpose:
a candidate batch is bimodal — structural proposals routinely move the score by
`5e-2` while weight/bias nudges move it by `~1e-8` — so the median or the
standard deviation would measure *proposal dispersion* rather than the
resolution floor the gate cares about. The `--screen-sample-rate` is **not**
applied a second time: σ̂ is measured on scores the run produced at its own rate,
so the rate is already inside the estimate.

Two properties hold whatever the batch looks like, both pinned by tests in
`lamarck/src/promote_gate.rs`:

- **Never weaker than `absolute`.** The threshold is a `max` with the floor, so
  the noise-aware gate promotes a subset of what the absolute gate promotes.
  Nothing here can make a candidate acceptable on sampled evidence — acceptance
  stays on the full corpus at `--min-improvement`.
- **A degenerate batch falls back rather than misfiring.** Fewer than four
  candidates, a non-finite delta, or a batch whose lower quartile is exactly
  zero yields no estimate, and the gate reverts to the absolute floor instead of
  dividing by zero or promoting everything.

Because a lost accept is invisible in production — nothing journals the
acceptance that never happened — the gate is replayed **offline** against the
journals in `docs/screen-calibration.md` before it can cost a run anything.
`lamarck/tests/promote_gate_replay.rs` asserts that both of the accepts issue #8
ever earned (`+1.11e-6` and `+1.00e-6`, each barely over the bar) would still
have been promoted, at every `k` from 1 to 5. A gate that drops either fails
`cargo test`.

#### Per-strategy screen thresholds

The gate above is one number for every candidate family, and the families are
not alike: a tiny weight perturbation, a structural add and a backprop step do
not share a relationship between sampled Δ and full-corpus Δ. A shared gate
therefore buys full-corpus calls for families that never convert while dropping
families whose sample signal is weak but whose promoted precision is good.

`--screen-threshold-mode per-strategy` (issue #220) scales the threshold the
batch gate just resolved, per strategy, from the journal's own paired
observations. **The default is unchanged**: `shared` is exactly the pre-#220
run.

```mermaid
flowchart LR
    JOURNAL[["journalled (screen Δ, full Δ)<br/>per strategy, last 128"]] --> EVID{"pairs >= 8?"}
    EVID -->|no| SHARED["multiplier 1.0<br/>the shared threshold"]
    EVID -->|"yes, family has a win"| WIN["0.5 x weakest winning screen Δ"]
    EVID -->|"yes, no win, >= 8 losses"| LOSS["median losing screen Δ,<br/>capped by 0.5 x weakest improving Δ"]
    WIN --> CLAMP["clamp to [floor/8, floor x 8]"]
    LOSS --> CLAMP
    CLAMP --> APPLY["threshold = batch gate Δ x multiplier"]
    SHARED --> APPLY
    APPLY --> PROMOTE[["full-corpus promote batch"]]
    APPLY -.->|"below the bar"| CONTROL{"control sample<br/>--screen-control-rate"}
    CONTROL -->|"drawn"| PROMOTE
    CONTROL -->|"not drawn"| DROP["dropped — no full-corpus score"]
```

Three properties hold whatever the evidence says, each pinned by tests in
`lamarck/src/screen_thresholds.rs` and `lamarck/tests/screen_thresholds.rs`:

- **Calibration never makes the screen authoritative.** It only decides which
  candidates are worth a full-corpus score. Acceptance stays on the full corpus
  at `--min-improvement`, and nothing in the calibration can accept a candidate.
- **Insufficient evidence changes nothing.** Below eight paired observations, or
  with no usable statistic, a strategy runs on the shared threshold exactly — so
  the opening experiments of a calibrated run gate as the shared arm does.
- **The adjustment is bounded.** The multiplier is clamped to `[1/8, 8]`, so a
  thin window can neither silence a family nor open the gate until the screen
  stops screening. The loss branch carries a second bound: its sample holds only
  what the gate already promoted, so the bar it sets is capped by half the
  weakest screen Δ the family has ever *improved* on, and is declined outright
  when the screen scored that improvement at or below zero.

The **control sample** is what keeps the calibration falsifiable. A rejected
candidate is never full-corpus scored, so a tightened threshold cannot otherwise
be shown to be wrong — `docs/screen-calibration.md` records exactly that limit.
Under calibration, `--screen-control-rate` of the below-threshold candidates are
promoted anyway, drawn uniformly at random from the rejected set using the run's
seeded rng. A control that the full corpus then puts above the accept bar is a
**measured false negative**, and it is also the only way a winner with a weak
screen Δ can enter the evidence and pull its family's threshold down.

Every candidate is journalled with the threshold it faced and the calibration
model version that produced it (`screenThresholds`), and `report` breaks the
calibration down per strategy and prices the calibrated gate against the shared
one on the same experiments (`screenCalibration.byStrategy`,
`screenThresholdReplay`). The mechanism, the guardrails and the paired A/B
protocol — `scripts/run-screen-threshold-ab.sh`, compared on score improvement
per wall hour — are
[`docs/screen-thresholds.md`](docs/screen-thresholds.md).

Scorer argv is the locked two-argument form plus the screen sampling flags and,
only under `--scorer-cohort screen` or `all` (issue #306), the scorer's cohort
mode (see the `--scorer-cohort` option); the default `off` never passes it.
Lamarck never passes `--gpu` or `--cost`, so scorer defaults decide backend and
loss. Pass `--screen-sample-rate 1` to disable screening.

The incumbent is included in every scored batch by default, so a candidate is
never compared against a stale score. `--baseline-reverify-interval` trades part
of that pairing for throughput under an explicit guard — see
[The remembered baseline](#the-remembered-baseline). Acceptance uses the scorer JSON **`score`**
field (**larger-is-better**) from the **full-corpus** score only — never `error`
alone:

```text
candidate.score - baseline.score > 1e-6
```

(default absolute threshold, strict greater-than). GRQ `costOfGrowth` is `1e-7`,
so `1e-6` sits deliberately above growth noise.

#### Same-call deltas

Both scores in that subtraction must come from the **same** scorer call. The
scorer partitions a creature's records by how many creatures share the call, so
the same creature on the same corpus scores differently in a directory of one,
two or three — `1.755e-7` relative on the production creature, a sizeable
fraction of a `1e-6` bar, and it moves the incumbent and the candidate by
different amounts (issue #130).

Every phase therefore scores the incumbent in its own call and subtracts locally:
the screen gate against the screen baseline, a promoted single against the
promote baseline, a combo against the incumbent re-scored **in the combo call**,
and the remembered-baseline accept against a freshly scored pair. A combo call
that returns no `baseline` fails loudly rather than borrowing the promote call's
number. The artefact, the rule and the upstream fix are recorded in
[`docs/scorer-batch-composition.md`](docs/scorer-batch-composition.md).

#### The remembered baseline

Between accepts the incumbent does not change, so its full-corpus score is a
constant the run already holds — established by the Phase-0 gate and by the last
accept. Scoring it again in every promote call is ≈20% of that call's
creature-scores, on the expensive tier. `--baseline-reverify-interval N` lets
the run reuse the number it knows (issue #113):

```mermaid
flowchart TD
    START[["promote batch to score"]] --> VALID{"remembered score valid?<br/>same creature, same corpus,<br/>fewer than N calls since fresh"}
    VALID -->|no| PAIRED["score baseline + candidates"]
    VALID -->|yes| SOLO["score candidates only<br/>(baseline omitted)"]
    PAIRED --> DRIFT{"|fresh - remembered|<br/>> --baseline-drift-epsilon?"}
    DRIFT -->|yes| ABORT(["abort the run"])
    DRIFT -->|no| DECIDE
    SOLO --> ACCEPTS{"a candidate clears<br/>--min-improvement?"}
    ACCEPTS -->|no| DECIDE["reject — no incumbent change"]
    ACCEPTS -->|yes| VERIFY["re-score winner + incumbent<br/>together, full corpus"]
    VERIFY --> DRIFT
    DECIDE --> SWAP(["accept: swap the incumbent,<br/>forget the remembered score"])

    classDef gate fill:#fef3c7,stroke:#b45309,stroke-width:2px,color:#451a03
    classDef work fill:#dbeafe,stroke:#1d4ed8,stroke-width:2px,color:#0c1e4e
    classDef out fill:#dcfce7,stroke:#15803d,stroke-width:2px,color:#052e16
    classDef bad fill:#fee2e2,stroke:#b91c1c,stroke-width:2px,color:#450a0a
    class VALID,DRIFT,ACCEPTS gate
    class START,PAIRED,SOLO,VERIFY,DECIDE work
    class SWAP out
    class ABORT bad
```

The pairing a promote call gives up is a guard as well as a cost — candidate and
baseline are otherwise scored by the same binary, on the same corpus, in the
same process, at the same moment — so three rules hold, each pinned by tests in
`lamarck/src/run.rs`:

- **The remembered score is keyed to what could invalidate it.** The creature's
  coarse `incumbentId` *and* its content fingerprint (a weight-only accept
  leaves the shape id untouched), plus a fingerprint of every `*.bin` in the
  training directory with its size and mtime. `docs/baseline-economics.md`
  records the corpus being deleted mid-run by GRQ `node.sh`, so "the data
  changed under the run" is history here, not a hypothetical.
- **Any accept is verified before the swap.** A winner proposed against a
  remembered baseline is re-scored *beside the incumbent* in one full-corpus
  call, and only that fresh pair can change `best.json`. A margin that exists
  only against the remembered number is withdrawn.
- **Drift aborts the run.** Whenever a fresh baseline lands while a remembered
  one is held — on the re-verification interval or on the accept path — the two
  are compared, and a disagreement beyond the (auto-tuned)
  `--baseline-drift-epsilon` stops the run rather than deciding anything. With
  `--baseline-reverify-interval 0` no score is remembered between promotes, so
  the canary is inactive; every promote is already self-paired.

The screen phase is deliberately untouched: its sample phase rotates per
experiment, so each screen scores the incumbent on a different stratum and that
sampled score is genuinely new information.

[`docs/baseline-reuse.md`](docs/baseline-reuse.md) measures what this is worth:
in the paired benchmark a promote call drops from 5.86 to 4.91 creature-scores
(**-16%**) and from 28.8 to 24.2 ms (**-16%**) at an unchanged cost per
creature-score, for **+4.9%** experiments completed in a fixed budget.
Projected onto a production run with the per-call costs #112 fitted, that is
≈6% of scorer time.

An accepted winner becomes the incumbent immediately: `best.json` is rewritten
with the creature's `tags` and `frozen` flags re-attached and a run-summary
`lamarck` tag, a copy is kept under `winners/`, structural accepts are recorded
into the graft store, and creature-specific analysis is recomputed next
iteration.

**Provenance survives the write.** `CreatureExport` carries neither the
creature's `tags` nor `neurons[].tags`, so both are read off the source JSON
once at start-up and re-attached to every check-in document Lamarck writes —
`best.json`, `winners/`, and the scorer-facing `baseline.json` of each batch.
Per-neuron tags are keyed by neuron `uuid`, never by position, because growth
inserts and reorders neurons between writes; a neuron the source never tagged
gains no `tags` key. Neurons **Lamarck itself grows** have no source provenance
to keep, so they carry their own `lamarck` tag naming the strategy that grew
them, the focus neuron they were grown for and the experiment that accepted
them — e.g. `🦒 Lamarck · grown by 🧩 structural_add_neuron · 🎯 o1 · exp 42`.
Neurons inherited from the source are never restamped: another program's
`discovered` / `discovery-comment` / `intelligentDesign` tags are its own.

The `frozen` flags survive the same way (issue #313). The export types have no
`frozen` field either, so the source's frozen set — neurons by `uuid`, synapses
by `(fromUUID, toUUID, type)`, only a boolean `true` counting — is read once and
`"frozen": true` is re-attached by identity to each neuron and synapse still
present in the written creature. Removed structure is not re-created, and
nothing the source did not freeze gains a `frozen` key.

**The creature-level `uuid` does not survive the write** (issue #196). That uuid
is a v5 content hash over the neurons and synapses, and restructuring the
creature is Lamarck's entire job — add a neuron, split a synapse or nudge a
weight and the source's uuid no longer describes the creature it is attached to.
Because NEAT-AI's `makeUUID` short-circuits on a uuid that is already present,
a stale one is never recomputed and would let a restructured creature inherit a
score it never earned through uuid-keyed dedupe. So Lamarck writes **no**
creature `uuid` and lets the consumer derive it from the content it actually
received. Per-neuron `uuid` is a different concept — a stable identity label and
the key per-neuron tags are stored under — and is preserved exactly.

```mermaid
flowchart LR
    S["source creature.json<br/>uuid + tags + neurons[].tags + frozen flags"] --> M["CreatureMeta<br/>tags + neuron_tags{uuid → tags} + frozen{neurons, synapses}"]
    S -.->|creature uuid dropped| X(["no creature uuid written<br/>(consumer re-derives it)"])
    S --> C["CreatureExport<br/>(uuid, tags + frozen stripped)"]
    C --> G["growth adds a neuron"]
    G -->|stamp origin| M
    C --> W["serialize_creature_with_meta"]
    M -->|re-attach by uuid| W
    W --> B["best.json / winners/ / baseline.json"]
```

### Phase 6 — repeat until a stopping rule fires

The loop keeps selecting neurons and testing candidates until the first of four
stopping rules fires. A failed experiment simply moves on to another attempt.

| Stopping rule | Trigger | Reported as |
|---------------|---------|-------------|
| Wall-clock timeout | `--timeout-seconds` elapsed, checked between experiments. | `timeout` |
| Experiment cap | `--max-experiments N` experiments completed. Unset = wall-clock bounded only. | `max-experiments` |
| Cancellation | `SIGINT` (Ctrl-C) or `SIGTERM`. | `cancelled` |
| Scorer failure | Three consecutive scorer batches fail (`--skip-phase0` runs). | Run aborts with an error |

The stopping rule that ended the run is printed in the run summary as
`stopped on:`.

**Graceful cancellation.** `SIGINT`/`SIGTERM` only set a flag; the loop polls it
and stops through the normal exit path, so `best.json` is still re-stamped with
the run-summary `lamarck` tag and the summary is still printed. A signal that
arrives during analysis abandons the in-flight experiment before its scorer
batch (no working directory is written for it); one that arrives during scoring
stops the loop after that experiment has been journalled. Either way no
`candidates-exp-N/` directory is left behind, and the process exits `0`. A
**second** signal force-quits immediately with exit code `130`, for a run wedged
inside a long scorer batch.

```mermaid
sequenceDiagram
    participant U as Operator
    participant S as Signal handler
    participant L as Optimisation loop
    U->>S: SIGINT
    S->>S: set cancel flag (no I/O)
    L->>S: poll before scoring
    S-->>L: cancelled
    L->>L: abandon experiment, clean working dirs
    L->>L: re-stamp best.json + print run summary
    L-->>U: exit 0
    U->>S: second SIGINT
    S-->>U: force quit (exit 130)
```

The optimisation path is cumulative:

```text
C0 -> C1 -> C2 -> C3 -> ...
```

Every edge is an independently full-corpus-scored improvement.

## Outputs

Written under `--output-dir`:

```text
best.json           # best verified creature, tagged with the run summary
experiments.jsonl   # machine-readable experiment journal
winners/            # winner-NNNN.json per accepted improvement
```

Per-experiment working directories (`candidates-exp-N/`, `promote-exp-N/`,
`combos-exp-N/`, `phase0-baseline/`, `graft-replay/`) are deleted as the run
proceeds unless `--preserve-losers` is passed. The supplied creature file is
never modified: `best.json` starts as a verbatim copy of it.

## Experiment journal

`experiments.jsonl` is one JSON object per line, and is part of the experiment
rather than debug logging.

The **first line of each run** is a `runHeader` record carrying the
reproducibility contract (issue #71) — everything needed to replay the run:

| Field | Meaning |
|-------|---------|
| `record` | Always `runHeader`; absent on experiment records. |
| `timestampUnix` | Run start. |
| `seed` | Effective RNG seed — pass it back as `--seed` to replay. |
| `seedSource` | `supplied` (`--seed` given) or `drawn` (from OS entropy). |
| `version` | Lamarck version that wrote the journal. |
| `config` | Run knobs: `creature`, `trainingData`, `scorerPath`, `timeoutSeconds`, `maxExperiments`, `candidates`, `minImprovement`, `screenSampleRate`, `screenPromoteThreshold`, `screenPromoteGate`, `screenPromoteSigmaK`, `baselineReverifyInterval`, `baselineDriftEpsilon`, `focusNeuron`, `focusPolicy`, `focusCount`, `statsMode`, `quickSampleRecords`, `computeCorrelations`, `structuralOnly`, `followupCandidates`, `followupExperiments` (`0` on the off arm), `focusNeighbourhoodNeurons` (`0` on the isolated arm) and — only when expansion is on — `focusNeighbourhoodEdges`, `focusNeighbourhoodRadius`, `focusNeighbourhoodAccepts`, `focusNeighbourhoodExperiments`, `phase0Parity`, `preserveLosers`, `maxConsecutiveScorerFailures`, `graftsPath`, `graftReplayBudgetSeconds`, `backpropLearningRate`, `backpropMaxBiasAdjustmentScale`, `analysisMemoEntries`, `analysisThreads`, `strategyAllocation`, `strategyExplorationFloor`, `strategyEvidenceDecay`, `scaleBudgets`, `scorerCohort` (`off`, `screen` or `all`; absent in journals written before `--scorer-cohort`, which ran `off`). |
| `creature` | Dimensions of the creature the run was handed (issue #223): `input`, `output`, `nonInputNeurons`, `neurons`, `synapses`, `forwardOnly`. Absent only in journals written before #223. |
| `quantise` | IF-condition quantisation the run used (issue #320): `factor`, `source` (`drawn` or `set`) and `scheme` (`grid-v1`). Present on every run. |
| `budgets` | Budgets the run resolved from those dimensions and its wall clock (issue #223): `scaleBudgets`, `candidates`, `focusCount`, `residualShortlist`, `residualHiddenExtra`, `syntheticProbeRows`, `graftReplayMs`, `timeoutSeconds`. These are the numbers the run used, so a default resolved from the clock is recorded as its value rather than as an absent override. |

When `--grafts-path` is set, the Phase-G replay writes one `graftReplay` record
before the first experiment (issue #74). A replay can improve the incumbent with
no candidate stem at all, so it needs its own line or `report` cannot see it:

| Field | Meaning |
|-------|---------|
| `record` | Always `graftReplay`. |
| `timestampUnix`, `elapsedMs` | When the phase finished and how long it took. |
| `graftsApplied`, `accepted` | Grafts merged into the incumbent, and whether the incumbent improved. |
| `baselineScore`, `score`, `improvement` | Score before, score after, and the accepted Δ. |
| `scorerSuccesses`, `scorerFailures` | Scorer batches run during the phase. |
| `scorerCalls[]` | Every scorer invocation the phase made, in the shape described for an experiment below (issue #112). |
| `replayError` | Present when the phase aborted instead of completing. |

Scorer calls that belong to no experiment get their own line, so the per-call
cost model is fitted to **every** call a run made rather than to the subset the
experiment loop owns (issue #112). The Phase-0 baseline call is the standing
example — it runs before the first experiment:

| Field | Meaning |
|-------|---------|
| `record` | Always `scorerCalls`. |
| `timestampUnix` | When the line was written. |
| `stage` | Which part of the run made them: `phase0`, or `trailing` for a call left over when a run stopped mid-experiment. |
| `calls[]` | The calls themselves, in the shape described for an experiment below. |

Every following line is one experiment:

| Field | Meaning |
|-------|---------|
| `experimentNumber`, `timestampUnix` | Sequence and wall-clock position. |
| `seed` | Effective run seed (matches the header). |
| `incumbentId` | Incumbent shape identity (`in…-out…-n…-s…`). |
| `baselineScore` | Authoritative baseline for this experiment. |
| `focusNeuron` | Primary focus neuron UUID (the first of `focusNeurons`). |
| `focusNeurons` | Every focus this experiment proposed against (issue #109). Omitted for a single-focus experiment — `focusNeuron` already says it — and absent from journals written before the field existed. Each entry of `candidates[]` names its own `focusNeuron`, so a winner is attributable to one member of this set — with one exception: a follow-up probe (issue #219) carries the focus of the win it explores, which this experiment need not have drawn, so a follow-up winner's focus can lie outside this set. |
| `focusStats` | The focus scan of the **primary** focus (issue #70) — structure (`squash`, `incomingCount`), activation statistics (`preMean`, `preVariance`, `preMin`, `preMax`, `postMean`, `postVariance`, `nearZeroFraction`, `saturationFraction`, `recordCount`), output residuals (`meanError`, `meanAbsError`, `meanAdjustedError`, `meanDerivative`) and backprop blame (`meanBlame`, `meanAbsBlame`, `blameCount`, `blameNoChange`). Error and blame fields are omitted when the scan produced none; the whole object is absent from journals written before the field existed. |
| `candidates[]` | Per candidate: `strategy`, `focusNeuron`, `mutation`, `oldValue`, `newValue`, `followUp` on a follow-up probe (issue #219) — `parentExperiment`, `parentWinner`, `parentStrategy` and the `probe` it tests — `neighbourhood` on every candidate of an expanded experiment (issue #222) — `rootFocus`, the `member` actually targeted, its `hops` from the root and its `role` (`root` / `predecessor` / `successor`) — and `mirror` on each half of an antithetic pair (issue #203) — `axis`, the signed `delta` and the `role` (`original` / `mirror`). Omitted for structural candidates, for a perturbation whose twin could not join the batch, and from journals written before the field existed; in each of those the candidate stood alone. |
| `followUp` | The follow-up burst this experiment carried (issue #219): `parentExperiment`, `parentWinner` (the accepted stem it explores around), `candidates` added to this batch and `remaining` budget. Present on every experiment a burst contributed to — including one whose probes all deduplicated away, so a burst that bought nothing is as visible as one that bought a win. Omitted with `--followup-candidates 0`, when no burst was live, and from journals written before the field existed. See [Local follow-up search after an accept](#local-follow-up-search-after-an-accept). |
| `neighbourhood` | The focus region this experiment proposed into (issue #222): `rootFocus`, the `accepts` that triggered it, the adjacent `members` it holds, which of them an accepted structural mutation `grown` (omitted when none were), the `edges` it spans, its achieved `radius` and the expansions `remaining` to that root on the evidence it has. Present only on an experiment whose focus expanded. Omitted with `--focus-neighbourhood-neurons 0`, when the drawn focus did not qualify, and from journals written before the field existed. See [Focus-neighbourhood expansion](#focus-neighbourhood-expansion). |
| `mirrorAxisFailures` | Perturbation axes whose mirrored pair lost in **both** directions this experiment (issue #203). Both halves were scored in one call against identical records and neither improved, so the incumbent is at a local optimum along the axis and the generator stops leading with it until it accepts. Omitted when the experiment retired no axis, and absent from journals written before the field existed. See [Mirrored (antithetic) sampling](#mirrored-antithetic-sampling). |
| `candidatesRequested`, `batchLimit` | The `--candidates` budget this experiment asked for, and why the batch stopped growing (issue #108): `budget` (the budget bound it), `quota_ceiling` (the fixed opening quotas ran out — only under `--fixed-candidate-quotas`) or `exhausted` (every ranked source and squash was proposed). The achieved batch size is `candidates[].length`. Absent from journals written before the fields existed. |
| `strategyAllocation` | Candidate slots each strategy was allocated this experiment (issue #218): the `explorationFloor` in force, the `slots` per strategy, and the `value` — reward units per scorer second — each was worth when they were drawn. A multi-focus experiment records the slots summed across its focuses. Present only under `--strategy-allocation adaptive`, and absent from journals written before the field existed; in both cases the batch was split by the fixed quotas and the round-robin fill. See [Adaptive strategy allocation](#adaptive-strategy-allocation). |
| `screenScores`, `scores` | Sample-phase and full-corpus scores by stem. |
| `screenTiers` | What the screen tier and the promote gate did this experiment (issue #111): the `gate` in force, `screened` candidates, `promoted` candidates, the `threshold` they had to clear, and the `sigma` estimated for the batch (omitted under the absolute gate and when the batch was too degenerate to price its own noise). Under `--screen-threshold-mode per-strategy` (issue #220) `promoted` is the **post-calibration** count — per-strategy thresholds plus the control draw — while `threshold` stays the shared threshold the batch gate resolved; `screenThresholds` records what each candidate actually faced. Absent when no screen phase ran, and from journals written before the field existed. |
| `screenThresholds` | The threshold and calibration model version every candidate in this batch faced (issue #220): the `modelVersion`, the `mode`, the `sharedThreshold` the batch gate resolved before calibration, the `controlRate` in force, the applied `thresholds` and `basis` per strategy, the `controls` promoted below threshold, and one `candidates[]` entry per screened candidate carrying its own `stem`, `strategy`, `threshold`, `modelVersion`, whether it was `promoted` and whether it was a `control`. Present only under `--screen-threshold-mode per-strategy`, and absent from journals written before the field existed; in both cases every candidate faced the one shared threshold `screenTiers` records. See [Per-strategy screen thresholds](#per-strategy-screen-thresholds). |
| `baselineSource` | Which baseline decided this experiment's promote call (issue #113): `fresh` (the call carried the incumbent and scored it), `remembered` (it reused the run's carried full-corpus score) or `rememberedVerified` (it reused it *and* proposed an accept, so the winner and the incumbent were re-scored together before the swap). Omitted when no promote call ran, and absent from journals written before the field existed — so any accept is traceable to the baseline that decided it. |
| `winner`, `improvement`, `accepted` | Outcome of the experiment. |
| `analysisMs`, `scorerMs` | Where the time went. |
| `scorerCalls[]` | Every scorer invocation this experiment made (issue #112): `phase` (`screen` / `promote` / `combo`), `creatures` handed over, `sampleRate` when the call sampled, `elapsedMs`, and `failed` on a call that did not complete. `scorerMs` sums calls of different sizes, so it cannot be regressed on its own; the per-call creature count is what recovers the fixed per-call and marginal per-creature cost. Absent from journals written before the field existed. |
| `memoHits`, `memoMisses`, `memoMsSaved` | Analysis-memo accounting for this experiment (issue #106): lookups served from the memo, lookups recomputed, and the training-scan milliseconds the hits avoided. `memoMsSaved` counts whole scans skipped, measured on the miss that stored the entry — a cached output-MAE map saves only the residual accumulation inside a scan that still runs for the learning signal, so it is deliberately not counted. Journals written before the field existed read as `0`. |
| `scorerError` | Present when the batch failed. |
| `comboMembers`, `combosScored`, `combosDampened`, `comboDampen` | Combination-scoring detail. |
| `comboMemberIndices` | Indices into `candidates[]` of the accepted winner's members — one entry for a single, several for a merged `combo-NNN-kM`. Present only on an acceptance, and absent from journals written before issue #74. |
| `cacheSkipped`, `cacheBackfilled` | Proposals dropped by a failed-candidate cache hit, and replacement proposals accepted to refill the batch. Omitted unless `--failed-cache` is on. |
| `cacheDeduplicated` | Proposals dropped as near-duplicates of one already in the same batch. Counted apart from `cacheSkipped` because the cache is not what suppressed them, so the cache's savings cannot absorb them. |
| `cacheRebuildMs` | What loading or rebuilding the cache cost at startup, recorded once on the first experiment that ran with the cache on. A run cost, not an experiment cost, but part of what the cache has to earn back. |
| `cacheSize`, `cacheLookupMs`, `cacheMaintenanceMs` | Live cache entries after the experiment, time spent filtering and backfilling, and time spent in the cache's most recent age sweep. Omitted unless `--failed-cache` is on. |
| `cacheSavedMs`, `cacheSpentMs`, `cacheNetCumulativeMs`, `cacheResidentBytes` | The experiment's cache ledger: estimated scorer time its skips avoided, measured lookup + maintenance overhead, the run's cumulative saved − spent, and the resident footprint afterwards. Omitted unless `--failed-cache` is on. |

A `cacheStandDown` line is written if the cache stops paying — see
[Failed-candidate cache economics](#failed-candidate-cache-economics).

A `strategyPriors` line is written once, before the first experiment, whenever
`--strategy-priors seed` is in force — including when nothing usable was found,
so a refused prior is never mistaken for a cold start. See
[Transferable operator priors](#transferable-operator-priors).

Summarise strategy economics from a journal with the `report` subcommand:

```bash
neat_ai_lamarck report experiments.jsonl
# or: scripts/report-experiments.sh experiments.jsonl
```

It emits per-strategy appearances/wins/acceptance rate, focus history,
improvement series, candidates per scorer-minute and per screen-minute,
analysis-time fraction, projected batches per 45 minutes, and combo totals.

The `candidateBatch` bucket reports the achieved batch size (issue #108):
`meanGenerated`, `minGenerated`, `maxGenerated`, the `requested` budget when
every experiment agreed on one, and how many experiments stopped at the
`quotaCeiling` or ran the generator `exhausted`. A journal written before those
fields existed still reports the sizes, with `requested` `null`.

`openingBaselineScore` is anchored on a **full-corpus** score only (issue #84):
the `scores.baseline` of the first experiment that actually promoted, which is
the score Phase-0 measured when it ran, because the incumbent cannot change
before the first acceptance. An experiment whose batch screened empty recorded
only a subsample baseline — that baseline swings by ~5e-3 between experiments,
thousands of times the accept threshold, so it is never used as the anchor. Both
`openingBaselineScore` and `totalScoreImprovement` (and with them
`relativeScoreImprovement`) are `null` until a full-corpus baseline exists,
rather than reporting a difference between two different quantities.

`focusHistory[]` counts every focus an experiment served, so at
`--focus-count K` one experiment contributes to `K` rows. Accepts and
`cumulativeImprovement` are credited to the focus the **winner** was proposed
against, read from `comboMemberIndices` → `candidates[].focusNeuron`; a win
spanning several focuses splits its Δ evenly between them. A journal with no
focus set, or one whose members cannot be resolved, falls back to `focusNeuron`
— so pre-#109 journals report exactly what they always did.

Wins are attributed from `comboMemberIndices`, so a merged combo win counts once
for **every** member strategy and is also carried in that row's `comboWins`
(issue #74). The `wins` column therefore sums to more than `acceptances` whenever
combos win. A combo win in a journal written before `comboMemberIndices` existed
names no members, so it cannot be attributed at all — those are counted in
`comboAcceptancesUnattributed` rather than silently dropped.

The `baselineReuse` bucket prices the remembered baseline (issue #113):
`freshPromoteCalls`, `rememberedPromoteCalls`, `verifiedAccepts`,
`baselineScoresSaved` (one full-corpus creature-score per omitted baseline),
`verificationCreatureScores` (two per verified accept — the pair) and
`netCreatureScoresSaved`, which subtracts the second from the first so the
saving is never over-claimed. A pre-#113 journal, or a run left at
`--baseline-reverify-interval 0`, reports every promote call as `fresh`.

The `mirror` bucket is what mirrored sampling is judged on (issue #203):
`pairsScored` (pairs whose halves were both priced by one call), `originalLost`,
`mirrorWonWhenOriginalLost`, `bothLost`, `axesRetired` (journalled
`mirrorAxisFailures` entries) and — the headline —
`mirrorWinRate = mirrorWonWhenOriginalLost / originalLost`, the share of losing
proposals whose `−δ` twin improved instead. That is improvement an unmirrored
run would have had to draw independently, later, if at all. Pairs are read from
`screenScores` where a screen ran and from `scores` otherwise, so both halves
always come from one scorer call; a half that reached only the promote map is
not paired with a screen-phase score. A `--no-mirrored-sampling` journal, or one
written before the field existed, reports zeros — it scored no pairs.

The `followUp` bucket is what a local follow-up burst is judged on
(issue #219): `bursts` (accepted wins that emitted one, counted once each) and
`burstExperiments` (the experiments they spanned), `followupCandidates` against
`ordinaryCandidates`,
`followupAccepts` against `ordinaryAccepts`, and — the headline pair —
`followupGainPerWallHour` against `ordinaryGainPerWallHour`. Every candidate an
experiment scored belongs to one arm, and the experiment's measured work
(`analysisMs` + `scorerMs`) is apportioned between them pro rata by candidate
count. That charges probes for a focus scan they did not cause, which is
deliberately conservative *against* the burst: a follow-up arm that still wins
on this pair has not been flattered by the accounting. The whole-run question —
whether a burst beats simply starting the next ordinary experiment — is the
on/off `--followup-candidates` pair compared on `scoreImprovementPerWallHour`,
the same way every other arm in this README is. An accept is credited to an arm only when **every** member of the
winner came from it; a combo spanning both counts in `mixedAccepts` and its
improvement is credited to neither. An arm that never ran reports `null` rather
than `0.0`, because "not measured" is not "measured and worthless". A
`--followup-candidates 0` journal, or one written before the field existed,
reports the whole batch as ordinary.

The `neighbourhood` bucket is what focus-region expansion is judged on
(issue #222): `expansions` (experiments that derived a region) over `roots`
(the distinct focuses that expanded — one root against many expansions is a run
pinned to one region, which the per-root allowance exists to prevent),
`neighbourhoodCandidates` against `isolatedCandidates`,
`neighbourhoodAccepts` against `isolatedAccepts`, and — the headline pair —
`neighbourhoodWinsPerWallHour` against `isolatedWinsPerWallHour`, with
`neighbourhoodGainPerWallHour` against `isolatedGainPerWallHour` beside them.
Every candidate an experiment scored falls in one of three buckets — aimed at
adjacent structure, aimed at an isolated focus (the root's own candidates, any
other drawn focus, and every candidate of an unexpanded experiment), or a
[follow-up probe](#local-follow-up-search-after-an-accept), which stays in that
feature's arm and is counted in `excludedCandidates` rather than folded into
either of these. The experiment's measured work (`analysisMs` + `scorerMs`) is
apportioned across all three pro rata by candidate count, exactly as the
`followUp` pair is, and only the two arms' shares are priced. That charges
the neighbourhood arm for a share of the creature-wide analysis it did not cause,
which is deliberately conservative *against* expansion. `rootAccepts` against
`adjacentAccepts` answers the separate question the expansion was built to ask:
within the experiments that expanded, did the follow-on wins land on the original
focus or on the adjacent structure? Both require **every** winning member to
carry the region link that says so, so a probe — or a candidate from another
drawn focus — is counted in neither rather than assumed to be the root's. An
accept is credited to an arm only when every member of the winner came from it; a
combo spanning both counts in `mixedAccepts`, and one whose members include a
follow-up probe in `excludedAccepts`. An arm that never ran reports `null` rather than `0.0`. A
`--focus-neighbourhood-neurons 0` journal, or one written before the field
existed, reports the whole batch as isolated.

The `strategyAllocation` bucket is what adaptive allocation is judged on
(issue #218), and it is emitted for **every** journal — fixed and adaptive alike
— so the two A/B arms are read off the same numbers. It carries the header's
`mode`, `explorationFloor` and `evidenceDecay`, the `allocatedExperiments` count
(`0` under the fixed allocation, which allocates no slots), and one
`strategies[]` row per strategy: `allocatedSlots`, `trials`, `promotions`,
`accepts`, `scoreGain`, `costMs` and `estimatedValue`. The counts and sums are
the journal's own undecayed totals — what happened — while `estimatedValue` is
the decayed value the allocator would hold at the end of the journal, computed
by replaying the journal through the same ledger the run used, so a report never
disagrees with the allocation it describes. The mechanism, the guardrails and
the A/B protocol are
[`docs/strategy-allocation.md`](docs/strategy-allocation.md).

The `analysisMemo` report bucket totals the memo columns — `hits`, `misses`,
`msSaved`, `hitRate` and `analysisMsSavedFraction` (saved milliseconds as a share
of analysis + saved time). A pre-memo journal, or a run started with
`--analysis-memo-entries 0`, reports zeros. Keep this accounting separate from
the candidate-level economics: the memo caches *incumbent analysis*, never a
candidate outcome, so no saving is counted twice.

Phase-G replay gets its own `graftReplay` bucket — `replays`, `accepts`,
`graftsApplied`, `cumulativeImprovement`, `scorerFailures` and `replayErrors` —
which is `null` for a journal with no replay line.

The `screenCalibration` bucket measures the screen against the full corpus from
the two score maps the journal already holds (issue #110). Every candidate
scored on **both** sides becomes a paired (screen Δ, full Δ) point, from which it
reports the Spearman rank correlation (`spearman`, plus `spearmanDistinct` over
`distinctPairs` — the same mutation re-proposed against the same focus is one
hypothesis, not several), the promote gate's precision (`promotionPrecision`,
`promotedImproved` / `promotedWorse` / `promotedClearingAcceptBar` /
`promotedMateriallyWorse`), the `fullDelta` spread of what was promoted, the
`screenNoise` floor (screen Δ among candidates the full corpus scored flat), the
`baselineSampleGap` (the same creature scored on the subsample and the corpus),
and the screen Δ of every `acceptedCandidates` entry. Only the intersection of
the two stem sets is paired: the remainder is counted in `screenOnlyCandidates`
(screened, never promoted) and `fullOnlyCandidates`, never dropped silently, and
`baseline` is excluded from both sides because it is the anchor the deltas are
measured against. A journal with screening disabled reports
`screenEnabled: false` and a `null` correlation rather than a fabricated one.
Run it over several journals with
`scripts/summarise-screen-calibration.sh JOURNAL...`; the measured result for
the journals in hand is
[`docs/screen-calibration.md`](docs/screen-calibration.md).

The `scorerCallCost` bucket decomposes scorer time into a **fixed** per-call cost
and a **marginal** per-creature cost (issue #112), fitted by least squares from
the journal's own `scorerCalls`: `calls`, `failedCalls`, `creaturesScored`, and a
`byPhase` map whose rows carry `calls`, `distinctSizes`, `meanCreatures`,
`meanMs`, `fixedMs` (the intercept), `marginalMsPerCreature` (the slope),
`rSquared` and `fixedMsShareAtMean`. Phases are **never** pooled: a sampled
screen call and a full-corpus promote call have different marginal costs, so one
line through both would report neither. A phase whose calls were all the same
size reports its means with a `null` decomposition rather than an intercept
invented from one point, and a journal written before `scorerCalls` existed
reports an empty bucket. The measured result on the production creature and
corpus — and the go/no-go it decided — is
[`docs/scorer-call-cost.md`](docs/scorer-call-cost.md).

The `promoteGateReplay` bucket answers "what would the noise-aware gate have
done to this journal?" without spending any box time (issue #111). It replays
`--screen-promote-gate noise-aware` at the default `k` over the journal's own
`screenScores`, reporting the gate the run actually used (`gateAsRun`, `null`
for a pre-#111 journal or a concatenation of arms that disagree), the
`replaySigmaK` and `replayFloor` it replayed with, `screened`, `promotedAsRun`
against `promotedUnderGate`, the `promotionsAvoided` between them, and — the
number that decides whether the gate is safe — `acceptsKept` against
`acceptsDropped`, with every accepted winner listed in `accepts[]` beside the Δ
it had and the Δ the gate demanded. The measured result for the journals in hand
is [`docs/promote-gate.md`](docs/promote-gate.md).

The `screenCalibration.byStrategy` rows and the `screenThresholdReplay` bucket
are the same question asked per candidate family (issue #220). Each row carries
what that strategy `screened` and `paired`, its `promotionPrecision`, the
`fullDelta` spread its promotions earned, the `promoteMs` its calls cost, the
`controlPromotions` it bought and the `controlFalseNegatives` among them, and
the `recommendedMultiplier` / `recommendedThreshold` its own evidence implies
with the `basis` that produced them. The replay then prices the calibrated gate
against the shared one the run applied: `promotedAsRun` against
`promotedUnderCalibration`, the `promotionsAvoided` and `promotionsAdded`
between them (`controlPromotions` included), `acceptsKept` against
`acceptsDropped`, the `promoteSecondsSaved` those calls are worth at the
journal's own measured `promoteMsPerCreature`, and
`scoreImprovementPerWallHourAsRun` beside
`projectedScoreImprovementPerWallHour`. The projection assumes every kept accept
still lands and moves the wall clock only by the promote time saved, so it must
be read beside `acceptsDropped`: an arm that drops an accept changed which
creature the run was optimising, and no replay can price that.

`focusStats` is aggregated into a `focusStats` report object with three buckets —
`all`, `accepted` and `rejected` — each carrying `experiments`,
`meanIncomingCount`, `meanSaturationFraction`, `meanNearZeroFraction`,
`meanPostVariance`, `meanAbsBlame` (magnitudes, so signs cannot cancel out; null
when no experiment in the bucket recorded blame) and `squashCounts`. Comparing
`accepted` against `rejected` is how a finished run answers experimental
questions 4 and 6 below. The object is `null` for a journal with no focus
statistics.

## Failed-candidate cache economics

The cache must not spend more time than it saves, and must not grow without
bound. Both are enforced in the code rather than asserted in a report: every
cache-on run keeps a ledger, and stands the cache down when it stops paying
(issue #92). Issues [#94](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/94)
and [#158](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/158) measured
production pairs and **left the flag off by default** — the powered 45-minute
pair matched accepts and Δ across arms, so improvement-per-hour did not move.
See [`docs/failed-candidate-cache-economics.md`](docs/failed-candidate-cache-economics.md).

```mermaid
flowchart TD
    START[Startup rebuild: journal or snapshot] -->|rebuild ms| SPENT
    FILTER[Filter batch against the cache] -->|lookup ms| SPENT
    SWEEP[Age sweep and ceiling eviction] -->|maintenance ms| SPENT
    SNAP[Snapshot write at the end of the run] -->|write ms + disk bytes| SPENT
    SCREEN[Measured screen cost per creature this run] --> SAVED
    SKIP[Candidates skipped by a cache hit] --> SAVED
    PROMO[Skips whose entry had reached promote] --> SAVED
    SAVED[Estimated ms of redundant scoring avoided] --> NET{window spend exceeds<br/>window savings by the margin?}
    SPENT[Measured ms spent] --> NET
    NET -->|no| KEEP[Cache stays on]
    NET -->|yes| DOWN[Warn, journal cacheStandDown,<br/>disable the cache, run continues]
    KEEP --> SUMMARY[End-of-run summary line]
    DOWN --> SUMMARY
```

**Savings are estimated, spend is measured.** A skipped candidate was never
scored, so its cost is priced from this run's own measured screen phase —
`skipped × mean screen ms per scored creature` — never from a constant. The mean
divides by every creature the batch scored, the baseline included, so the
baseline's own cost cannot inflate it. In a run with screening off, the single
full-corpus batch *is* that first phase and is priced as such. Promote-phase
time is claimed only for a skip whose cache entry records that the candidate had
actually reached the promote phase; every other skip is priced at screen cost
only, which under-claims rather than over-claims. Only a genuine **cache hit**
counts as a skip — a proposal dropped for repeating one already in the same
batch is the generator's doing and is counted separately. Spend is accumulated
in microseconds because a whole-millisecond lookup timer truncates to zero on a
small batch, and an overhead that rounds to zero would let a losing cache look
free.

**`savedMs` is redundant scoring avoided, not wall clock removed.** The batch is
backfilled to full width, so a replaced skip converts redundant scoring into
fresh exploration rather than shortening the batch. `savedMs` is the quantity in
which issue #69's constraint is stated ("we spend more time than it saves in
redundant scoring") and is what the guardrail judges; the part that shortened
the scorer's work — the skips backfill could not replace — is reported
separately as `wallClockSavedMs` so the two are never confused.

**Stand-down.** The guardrail judges a **rolling window** of the most recent
`--failed-cache-stand-down-window` experiments: when the spend inside that
window exceeds the savings inside it by
`--failed-cache-stand-down-margin-ms`, Lamarck logs a warning, writes a
`cacheStandDown` journal line and disables the cache for the rest of the run.
The run continues and no snapshot is written: a cache that does not earn its
keep degrades to the cache-off behaviour instead of degrading the run. One-off
costs (the startup rebuild, the snapshot write) count in the run's cumulative
`netMs` but not in the window — they are sunk before the window opens, and
disabling a currently-profitable cache cannot un-spend them.

**Byte ceiling.** `--failed-cache-max-bytes` bounds the resident footprint. Past
it the cache evicts oldest-first — the ceiling is a bound, not a target — and
every bite is logged, because a silently truncated cache reads as a working one.

**End-of-run summary.** Every cache-on run ends with one parseable line:

```text
● failed-cache economics: entries=1240 hitRate=0.1832 savedMs=48210.5 wallClockSavedMs=0.0 spentMs=311.2 netMs=47899.3 peakMemoryBytes=634880 diskBytes=98304 standDown=false ceilingBites=0
```

## Safety invariants

These rules are non-negotiable:

1. The supplied fittest creature is never modified in place.
2. Lamarck's custom analysis cannot declare a creature fitter.
3. Every accepted candidate must be scored against the normal complete training dataset by NEAT-AI-scorer.
4. The incumbent is included in each candidate scoring batch as a control.
5. A candidate must improve by more than the configured meaningful-improvement threshold.
6. A failed experiment leaves the incumbent unchanged.
7. Creature topology/serialization must remain compatible with NEAT-AI-core and NEAT-AI-scorer.
8. The original creature is always recoverable.

## Reproducibility

All Lamarck-controlled randomness comes from one **effective seed**: the main
RNG is seeded from it, and the per-experiment backprop RNG is derived from it
deterministically. When `--seed` is omitted the effective seed is drawn from OS
entropy, logged (`seed … (drawn from OS entropy; replay this run with --seed …)`)
and recorded, so every run is replayable.

The effective seed and the run configuration are written as the first line of
`experiments.jsonl` — the `runHeader` record described in
[Experiment journal](#experiment-journal) — and the effective seed is repeated on
every experiment record. To replay a run, take `seed` from its header and pass it
as `--seed` with the same creature, training data and configuration.

The contract: given an identical starting creature, training data,
`observations.statistics`, configuration, software version and effective seed,
the RNG stream — and therefore candidate generation — repeats. One caveat
remains: the experiment count is wall-clock bounded and the screen phase is
derived from the experiment index, so a differently timed replay may run a
different number of experiments and reach a different point in that identical
stream.

`--analysis-threads` is deliberately **outside** that contract's inputs: the
analysis scans partition the sample into fixed record chunks and merge the
partials in chunk order, so the accumulators — and every candidate derived from
them — are bit-identical at any thread count (see
[Parallel analysis scans](#parallel-analysis-scans)). A replay may use a
different thread count than the run it replays. The value in force is recorded
in `runHeader.config.analysisThreads` anyway, because the wall clock is not
identical and a slow arm must be diagnosable after the fact.

## What we have learnt so far

From the 45-minute production-budget baseline in
[`docs/baseline-economics.md`](docs/baseline-economics.md) (single seed, GRQ
champion, 75 experiments):

- accepts are thin — 2 in 75 experiments, both from `random`, cumulative
  Δ ≈ `+2.11e-6`;
- scorer time dominates at ≈83% of the run, so full focused analysis before each
  batch is affordable;
- screening empties most batches (49/75), which is the point: expensive
  full-corpus promotes are skipped when the sample shows nothing;
- no strategy has earned removal — the sample is far too small to disable one.

And from the per-call scorer measurement in
[`docs/scorer-call-cost.md`](docs/scorer-call-cost.md) (issue #112): a scorer call
costs ≈9.9 s **before it scores its first creature** on a 5% sample, against
0.45 s per creature after that, so the fixed per-call cost is **24–29% of a
45-minute run**. Sampled calls carry five times the fixed cost of a full-corpus
call while doing a twentieth of the work — because the scorer read and decoded
the whole corpus before dropping 95% of the records. Issue #123 removed that:
[`docs/scorer-fixed-cost.md`](docs/scorer-fixed-cost.md).

The open experimental questions the journal is designed to answer:

1. Do statistically informed candidates beat ordinary random mutation often enough to justify their analysis cost?
2. How useful is conventional backpropagation when its proposed changes must survive whole-corpus evolutionary scoring?
3. Which mutation classes produce accepted improvements most often?
4. Are saturated/dead neurons particularly good targets?
5. Are observation correlations useful when adding or removing connections?
6. Does the propagated neuron blame/sensitivity predict successful mutation direction?
7. As the incumbent improves, how quickly does the hit rate fall?
8. Given the 45-minute useful-life constraint, how much analysis is economically justified before trying another candidate batch?

Questions 1–3 and 8 have a first single-seed answer. The follow-up campaign
for #75 — an output-focus slice, a backprop step A/B and a batch-size A/B,
118 further experiments — is written up in
[`docs/followup-economics.md`](docs/followup-economics.md). Its headline: **no
strategy has earned removal**, `--candidates` above ~29 bought nothing on this
creature under the then-default fixed quotas (scaled quotas, now the default,
lift that ceiling — their paired benchmark is still to run), and `backprop` fails on a saturated
step cap rather than on its learning rate. Questions 4–7 need the arms wired up by
[#96](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/96) and still to be
run under [#98](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/98).

The opt-in neutral-synapse pruning arm (#305) is kept as an opt-in flag
(default off). Its paired A/Bs were negative from a random incumbent, positive
on one pre-trained incumbent (10 of 10 pairs), and not repeated on a second
(1 of 4 pairs). The gain is incumbent-dependent. All are recorded in
[`docs/neutral-prune-economics.md`](docs/neutral-prune-economics.md).

## Outstanding work

| Issue | Gap |
|-------|-----|
| Failed-candidate cache ([#94](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/94) / [#158](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/158)) | Shipped **opt-in** (`--failed-cache`, off by default). The #158 45-minute pair recorded **2 accepts on both arms** and the same Δ; treatment did not improve `scoreImprovementPerWallHour`. [`docs/failed-candidate-cache-economics.md`](docs/failed-candidate-cache-economics.md). |
| [#98](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/98) | Five economics arms are wired up (`multi-seed`, `output-neuron`, `backprop-cap`, `candidate-quotas`, `focus-count` in `scripts/run-followup-economics.sh`) but still **unmeasured on an idle exclusive-box run**: each needs the production creature and exclusive use of the scorer. A shared-box **local calibration campaign** already has journals for an output-0 slice, a backprop-cap arm and a second seed — mined for screen/promote pairing only; see [`docs/screen-calibration.md`](docs/screen-calibration.md) and the campaign disambiguation in [`docs/followup-economics.md`](docs/followup-economics.md). |
| Adaptive strategy allocation ([#218](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/218)) | Shipped **opt-in** (`--strategy-allocation adaptive`, `fixed` by default). The paired A/B is scripted (`scripts/run-strategy-allocation-ab.sh`) but **not yet run**: it needs exclusive box time on the production creature and corpus, so no `scoreImprovementPerWallHour` comparison exists yet. [`docs/strategy-allocation.md`](docs/strategy-allocation.md). |
| Per-strategy screen thresholds ([#220](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/220)) | Shipped **opt-in** (`--screen-threshold-mode per-strategy`, `shared` by default). The offline comparison is in `report` (`screenThresholdReplay`) and the paired A/B is scripted (`scripts/run-screen-threshold-ab.sh`), but **not yet run**: it needs exclusive box time on the production creature and corpus, so no measured `scoreImprovementPerWallHour` comparison exists yet, and no false-negative rate has been measured on a production creature. [`docs/screen-thresholds.md`](docs/screen-thresholds.md). |
| Creature-scale budgets ([#223](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/223)) | Shipped **opt-in** (`--scale-budgets derived`, `fixed` by default). The analysis-side cost is measured ([`docs/scale-sensitivity.md`](docs/scale-sensitivity.md): a shortlist widened from 0.65 % to 2.3 % of a 7 363-neuron creature's ranked sources costs under 1 % more scan time), but the **run** economics are not: no paired A/B script exists yet, the derived focus count is unbenchmarked, and it multiplies with the derived shortlist because the post-focus scan runs per focus. Journalled creature dimensions and resolved budgets ship on **both** arms. |
| Transferable operator priors ([#221](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/221)) | Shipped **opt-in** (`--strategy-priors seed`, `off` by default). The paired cold-start-vs-seeded A/B is scripted (`scripts/run-strategy-priors-ab.sh`) but **not yet run**: it needs exclusive box time on the production creature and corpus, so no `scoreImprovementPerWallHour` comparison exists yet. [`docs/strategy-priors.md`](docs/strategy-priors.md). |
| Local weight-optimiser routing ([#266](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/266)) | Offline experiment only; nothing in the optimisation loop calls it and no default changed. On the synthetic suite CMA-ES beat a simplified random-axis surrogate in 18 of 27 cells with the current code (20 of 27 in the earlier router-era run; not the production candidate pipeline), but the budget-aware router never beat CMA-ES alone (it always routed to it), so the router and its probes were removed. The AMM method was run as an offline reference arm and lost in all 27 cells; nothing is ported. Paired with the production arm too, AMM was worse in 23 of 27 cells and inconclusive in 4. An opt-in `production-refine` arm drives the real production generator `generate_candidate_batch` restricted to the selected weights; on the synthetic suite it was the weakest arm (worse than the surrogate in 26 of 27 cells, inconclusive in 1, and worse than CMA-ES in all 27; Finding 6 of the linked doc), a negative synthetic finding with no default change. **Not yet run:** the representative comparison on the production creature and corpus (the corpus mode of the `weight_router_bench` example), which should include the production arm. [`docs/weight-optimiser-routing.md`](docs/weight-optimiser-routing.md). |
| [#123](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/123) | **Fixed, pending release.** A sampled scorer call used to read and decode the whole corpus to score a twentieth of it; it now fetches only the records it scores, cutting the fixed cost of a screen call from **10 693 ms to 3 423 ms** ([`docs/scorer-fixed-cost.md`](docs/scorer-fixed-cost.md)). The change lives in NEAT-AI-core (`issue-scorer-sampled-read`) and NEAT-AI-scorer (`issue-lamarck-123-sampled-read`); a human must open those two PRs and cut a scorer release before a run picks it up ([#141](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/141)). The whole-run `scorerCallCost` re-measure on an idle box is owed then. |

## Repository layout

```text
NEAT-AI-Lamarck/
├── Cargo.toml
├── rust-toolchain.toml
├── quality.sh
├── deny.toml
├── SECURITY.md
├── .github/workflows/   # scorer-aligned quality gates
├── .github/dependabot.yml  # push-based cargo advisory feed (issue #215)
├── scripts/
├── docs/                # … measurement docs — see links throughout this README
├── lamarck/examples/    # paired benches; support/mod.rs is their shared fixture (issue #138)
└── lamarck/src/
    ├── lib.rs
    ├── main.rs              # CLI (optimise + report subcommand)
    ├── config.rs            # defaults and run options
    ├── scale.rs             # creature-scale budgets and resolved-budget record (issue #223)
    ├── analysis.rs          # the two fused per-experiment training scans
    ├── chunks.rs            # deterministic analysis chunking (issue #107)
    ├── memo.rs              # cross-experiment analysis memo (issue #106)
    ├── parity.rs            # Phase-0 scorer parity gate
    ├── baseline.rs          # remembered full-corpus baseline (issue #113)
    ├── observations.rs      # observations.statistics cache
    ├── observation_correlations.rs # pairwise-finite Pearson sums for the cache (issue #343)
    ├── focus.rs             # focus-neuron selection policies
    ├── backprop.rs
    ├── learning.rs
    ├── propagate_layout.rs
    ├── candidates.rs
    ├── strategy_allocation.rs # adaptive candidate-budget allocation (issue #218)
    ├── strategy_priors.rs   # operator priors carried across runs (issue #221)
    ├── mirror.rs             # mirrored (antithetic) ±δ pairs (issue #203)
    ├── followup.rs          # bounded local search after an accept (issue #219)
    ├── neutral_prune.rs     # neutral-perturbation pruning experiment (issue #305)
    ├── neighbourhood.rs     # bounded focus-region expansion (issue #222)
    ├── structural.rs        # graph mutation primitives + residual ranking
    ├── combos.rs            # candidate merging and stacked-synapse dampening
    ├── finalise.rs          # zero-weight finalisation + frozen guard before scoring (#301, #318)
    ├── condition_quantise.rs # per-run grid quantisation of new or changed IF conditions (#320)
    ├── grafts.rs            # structural graft store and phase-G replay
    ├── scorer.rs
    ├── scorer_cost.rs      # fixed vs marginal per-call scorer cost (issue #112)
    ├── run.rs
    ├── report.rs
    ├── failed_cache/        # opt-in unsuccessful-candidate cache (issues #88–#94)
    ├── promote_gate.rs      # screen promote gate, incl. noise-aware (issue #111)
    ├── screen_calibration.rs # screen Δ vs full-corpus Δ (issue #110)
    ├── screen_thresholds.rs # per-strategy screen thresholds (issue #220)
    ├── tags.rs
    ├── validate.rs          # neat_core::creature_validate output gate (issue #192)
    ├── memetic.rs           # memetic prune + write-path guard (issues #197, #199)
    ├── width.rs             # input/output observation-width guard (issue #165)
    └── weight_bench/        # offline weight-optimiser routing experiment (issue #266)
```

`docs/` holds the measurement write-ups linked throughout this README; the one
exception is [`docs/architecture.md`](docs/architecture.md), a pointer back
here, because this README is the single source of truth for the architecture
(Issue #173).

## Development rules

- Rust edition 2024.
- Pin the Rust toolchain to the NEAT-AI family floor (`1.99.0`, NEAT-AI-core#747) and keep `rust-version` in `lamarck/Cargo.toml` equal to it.
- Use TDD for behaviour changes.
- Keep dependencies modest and justified.
- Prefer streaming training-data analysis; the corpus is large.
- Preserve compatibility with NEAT-AI-core/NEAT-AI-scorer rather than duplicating their stable functionality.

## Build and quality gate

This section is the single source of truth for building and gating the
repository; [`CONTRIBUTING.md`](./CONTRIBUTING.md) links here rather than
keeping a second copy (Issue #136).

No sibling checkout is needed. `neat-core` is a **git dependency pinned to a
released tag** in [`lamarck/Cargo.toml`](./lamarck/Cargo.toml) (Issue #235):

```toml
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.22.5" }
```

Cargo resolves it from the tag and records the exact commit in `Cargo.lock`, so
`cargo build` works in a bare clone of this repository alone. The pin moves only
through this repository's own PR — see
[Canonical scripts and the family-sync job](#canonical-scripts-and-the-family-sync-job-issues-234-and-235)
— and `deny.toml` allows that one git source, leaving every other denied.

### Prerequisites

- **Rust** — pinned in [`rust-toolchain.toml`](./rust-toolchain.toml)
- **Python 3 with PyYAML** — parses CI workflows for the gating validator
- **shellcheck** — lints bash scripts
- **cargo-deny** — `cargo install cargo-deny --locked`
- **codespell** — `pip install --user codespell`

### Cargo profiles (Issue #153)

Dev and release optimise for opposite goals:

| Profile | Goal | Settings |
| ------- | ---- | -------- |
| `dev` | Fast compile | `debug = "line-tables-only"` (panic file:line without full DWARF) |
| `release` | Fastest binary | `opt-level = 3`, `lto = "fat"`, `codegen-units = 1` |

Release binaries built and run on the same host also get
`-C target-cpu=native` from [`.cargo/config.toml`](./.cargo/config.toml)
(skipped for `wasm32`). An exported `RUSTFLAGS` — as in `./quality.sh` and CI —
replaces those config flags entirely, so the quality gate keeps
`-D warnings` without forcing `native` on CI runners.

```bash
cargo build                  # fast rebuilds while developing
cargo build --release        # production / GRQ host binary
```

Fleet hosts do not run `cargo build` on every Lamarck stage.
[`scripts/runlib.sh`](./scripts/runlib.sh) (Issues #236, #234) installs the CLI
to `~/.cargo/bin/neat_ai_lamarck`, writes the version stamp
`~/.cargo/bin/.neat_ai_lamarck.version` beside it, prints that install path on
stdout, and removes `target/` after a successful install. A second run on the
same crate version prints `[neat_ai_lamarck] already installed v<x>` on stderr
and runs **no** cargo command at all — not even `cargo metadata`. It builds
`--bin neat_ai_lamarck` only. `CARGO_HOME` is honoured, so the install path
follows it when set.

There is no force flag: delete the stamp to force a rebuild.

When it does build, the canonical script checks the toolchain first
(NEAT-AI-core#699, #700, #701): with no `rustc` on `PATH` it installs rustup
from a digest-pinned `rustup-init`, and a `rustc` below the highest
`rust-version` in the resolved dependency graph is moved forward with
`rustup update` (or, for an exact `rust-toolchain.toml` pin, the required
version is installed and used for that one build without editing the pin).
The already-installed path never touches the toolchain. `scripts/test-runlib.sh`
stubs `rustc` and `rustup`, so the tests reach neither the real toolchain nor
the network.

```bash
path="$(./scripts/runlib.sh)"   # stdout is the binary path, nothing else
"$path" --help
```

#### Canonical scripts and the family-sync job (Issues #234 and #235)

`scripts/runlib.sh` and `scripts/family-pins.sh` each have **one home** — the
same path on [NEAT-AI-core](https://github.com/stSoftwareAU/NEAT-AI-core)
`Develop` (NEAT-AI-core#680 and #681). Every Rust sibling carries a
byte-for-byte copy, so behaviour changes are made in core and copied outward,
**never** edited here. A downstream edit is reverted by the next sync.

[`.github/workflows/family-sync.yml`](./.github/workflows/family-sync.yml) is
what keeps both copies honest. On every PR into `Develop` or a `milestone/**`
branch it fetches core's `Develop` copies and compares them byte-for-byte; when
a committed file differs it rewrites it, re-lints it and re-runs its contract
tests where the new bytes arrive. A fetch error — or an empty fetch — fails the
job; a swallowed fetch would leave a stale copy reported as in sync.

The same job then runs `scripts/family-pins.sh`, which resolves core's newest
released `v<major>.<minor>.<patch>` tag, rewrites the pin in
`lamarck/Cargo.toml` when it is behind, and runs a scoped `cargo update` so
`Cargo.lock` follows. A moved pin is **compiled and tested in this
job**, so a breaking core release fails this job instead of reaching the
branch. Everything that changed — refreshed scripts, moved pin, updated lockfile
— travels in one commit, pushed onto the PR branch.

```mermaid
flowchart TD
    PR([PR opened / synchronised]) --> Fetch["Fetch scripts/runlib.sh and<br/>scripts/family-pins.sh from<br/>NEAT-AI-core Develop"]
    Fetch -->|fetch error or empty| Fail["Job fails<br/>(never reported as in sync)"]
    Fetch -->|fetched| Cmp{"cmp against the<br/>committed copies"}
    Cmp -->|identical| Pins
    Cmp -->|differs| Refresh["Rewrite the copy,<br/>shellcheck + contract tests"]
    Refresh --> Pins["Run scripts/family-pins.sh"]
    Pins -->|pin already latest| Clean{"anything changed?"}
    Pins -->|pin moved| Build["cargo test the moved pin"]
    Build --> Clean
    Clean -->|no| Pass([No commit — already in sync])
    Clean -->|yes| Rebase["Rebase onto origin/&lt;head&gt;"]
    Rebase --> Push["Push 'chore: sync from<br/>NEAT-AI-core Develop'"]
    Push --> Bump["version-increment.yml sees<br/>lamarck/Cargo.toml + Cargo.lock<br/>→ patch bump"]
    Bump --> Review([PR carries the canonical copies<br/>and core's latest release])
```

The job carries **no `paths:` filter**: drift arrives when core changes, not
when this PR touches `scripts/`, so no PR is skipped for touching the wrong
files. Its branch filter follows the repository convention used by `ci.yml` and
`version-increment.yml` — `Develop` and `milestone/**` — so a PR into any other
base branch is not synced. It pushes through the shared
[bot-push action](#shared-bot-push-action) like the other bot jobs, skips
forks, and rebases before pushing so a concurrent `version-increment` push is
not clobbered; a rebase conflict fails the job rather than force-pushing.
Because `version-increment.yml` is paths-filtered to `lamarck/src/**`,
`lamarck/Cargo.toml` and `Cargo.lock`, a script refresh alone does **not** bump
the crate version, while a moved pin does — so the pin never moves at an
unchanged version.

[`scripts/check-family-sync-workflow.sh`](./scripts/check-family-sync-workflow.sh)
fails CI when the job is misdeclared — a lost fork guard, a `paths:` filter, an
unpinned action, a swallowed fetch error, a push that is no longer gated on the
change-detection output, a pin that is never moved or never staged, or a moved
pin that nothing compiles.
[`scripts/test-family-pins.sh`](./scripts/test-family-pins.sh) pins the contract
the copied `family-pins.sh` must keep: a non-family or commented-out
declaration is left byte-for-byte alone, and a pin it cannot rewrite fails loud
instead of reading as "already current".

> **Note** — `lamarck/Cargo.toml` deliberately carries no `[[bin]]` table.
> Cargo already auto-discovers `src/main.rs` as a bin target named after the
> package, so the table would restate the default. The canonical script reads
> one `[[bin]]` table that names the crate without running cargo
> (NEAT-AI-core#690); any other shape — several tables, a table naming
> something else, an `autobins` key — falls back to `cargo metadata` on every
> fleet invocation, and `scripts/test-runlib.sh` runs the already-installed
> case against this repository's own manifests so that regression fails CI.

Local gate (mirrors CI) — run it before opening a PR, with the prerequisites
above installed:

```bash
./quality.sh < /dev/null
```

It runs shellcheck, the `runlib.sh` install and `family-pins.sh` pin-rewrite
contract tests, the CI gating validator and aggregator tests, the auto-format,
version-increment and family-sync workflow validators, the workflow install-pin and container pin gates, the Dependabot
advisory-channel gate, codespell, cargo-deny, fmt `--check`, clippy with
warnings denied, the tests, and rustdoc.

CI runs on pull requests to `Develop` and includes fmt/clippy/tests/docs,
cargo-deny, gitleaks, cargo-audit, dependency-review, Semgrep, markdownlint,
actionlint, SBOM, shellcheck, and codespell. Advisories published between those
runs arrive through the
[Dependabot advisory channel](#dependabot-advisory-channel-issue-215). Branch
protection should require the aggregator check **CI Required Checks**.

### Workflow install-pin gate (Issue #169)

`uses:` references are SHA-pinned by policy (Issues #24 and #100), but a `run:`
block is not a manifest, so no dependency-quarantine tool covers it. A floating
`npm install -g markdownlint-cli2` would run whatever the registry serves at
that instant — a hijacked release executes on the runner, with the workflow's
`GITHUB_TOKEN` in scope, the moment it is published.
`scripts/check-workflow-npm-pins.sh` therefore requires every package installed
from a `run:` block to carry an exact version, so a compromised upload cannot
reach CI until a human bumps the pin in a reviewed PR.

```bash
./scripts/check-workflow-npm-pins.sh              # .github/workflows
./scripts/check-workflow-npm-pins.sh --verbose    # list every install found
./scripts/check-workflow-npm-pins.sh --dir <dir>  # a different directory
```

Exact SemVer (`markdownlint-cli2@0.23.2`, `@scope/pkg@2.6.1`) passes; ranges
(`^0.23.0`), dist-tags (`@latest`), workflow expressions and bare package names
fail. `npm ci` and a bare `npm install` are lockfile installs and are left
alone. A deliberate float is suppressed in-source, on or above the line:

```yaml
# best-practice-ignore: BP-CI-INSTALL-PIN-npm-<package> — <reason>
```

Exit codes: `0` everything pinned, `1` a floating install was found, `2`
invalid invocation. The gate runs from `./quality.sh` and from the CI
**Project Validation** job; `scripts/test-check-workflow-npm-pins.sh` pins its
behaviour against throwaway workflow fixtures.

```mermaid
flowchart LR
    A["run: npm install -g pkg"] --> B{"exact pkg@x.y.z?"}
    B -- yes --> C["pass — reviewed bump only"]
    B -- no --> D{"best-practice-ignore<br/>comment?"}
    D -- yes --> C
    D -- no --> E["fail loud — CI blocked"]
```

Bumping the pin is an ordinary dependency change landed in a reviewed PR. The
markdownlint-cli2 pin itself now lives in NEAT-AI-core's shared Markdown lint
action (NEAT-AI-core#1079), which `.github/workflows/markdown-lint.yml` calls
pinned to a core commit SHA: bump it in core, and when core releases it
Dependabot opens a PR here that moves that SHA (NEAT-AI-core#1081). The SHA's
trailing comment names the core release it is (`# v0.47.15`), which is the shape
Dependabot rewrites. The repository runs no Renovate app, and the Dependabot
config's `github-actions` entry is allowed only `stSoftwareAU/NEAT-AI-core*`, so
nothing else bumps an action pin behind your back.

### Workflow container pin gate (Issue #212)

Container images carry the same risk as `uses:` references, and the two halves
of a pin do different jobs. The `sha256:` digest makes the image immutable, so a
compromised namespace cannot re-push a tag under CI. The tag is what identifies
the release: dependency updaters resolve a bump from it and rewrite the digest
beside it, and a human reading the workflow can see which version runs. A bare
digest — `semgrep/semgrep@sha256:a9ea…` — reads as hardened but is frozen
forever, because there is nothing to resolve a newer release from.
`scripts/check-workflow-container-pins.sh` therefore requires both halves on
every `image:` value in `.github/workflows`.

```bash
./scripts/check-workflow-container-pins.sh              # .github/workflows
./scripts/check-workflow-container-pins.sh --verbose    # list every image found
./scripts/check-workflow-container-pins.sh --dir <dir>  # a different directory
```

`semgrep/semgrep:1.86.0@sha256:a9ea…` passes; a bare digest, a bare tag, a
malformed digest and a tag supplied by a workflow expression all fail. Docker
resolves `name:tag@digest` by digest and ignores the tag, so adding the tag
changes nothing about which bytes run. A deliberate exception is suppressed
in-source, on or above the line:

```yaml
# best-practice-ignore: BP-CONTAINER-PIN-<image> — <reason>
```

Exit codes: `0` everything pinned, `1` a bad pin was found, `2` invalid
invocation. The gate runs from `./quality.sh` and from the CI **Project
Validation** job; `scripts/test-check-workflow-container-pins.sh` pins its
behaviour against throwaway workflow fixtures.

```mermaid
flowchart LR
    A["image: name…"] --> B{"digest present?"}
    B -- no --> E["fail loud — mutable tag"]
    B -- yes --> C{"tag present?"}
    C -- no --> F["fail loud — never bumped"]
    C -- yes --> G["pass — immutable and bumpable"]
```

Bumping a container image is the same reviewed change as any other pin: update
the tag, the digest and the version-label comment in lockstep, then re-run
`./quality.sh`. No workflow here runs a container of its own at present: the
Semgrep scan moved into NEAT-AI-core's shared action
(NEAT-AI-core#1106), whose pin Dependabot moves.

### Dependabot advisory channel (Issue #215)

Every other supply-chain gate here is *pull*-based. `cargo audit` runs on each
PR and on a weekly Monday cron, `rustsec/audit-check` runs on PRs inside
`security.yml`, and `dependency-review.yml` diffs the PR's manifest. None of
them hears about an advisory published against a dependency **already** pinned
in `Cargo.lock`: the lockfile does not change, only the RustSec database does,
so detection waits for the next PR or the next cron — up to ~6 days.
[`.github/dependabot.yml`](./.github/dependabot.yml) registers the cargo
ecosystem, which activates GitHub's native advisory feed and closes that window;
it complements the workflows above and replaces none of them.

A Dependabot alert is seen only by maintainers, so
`.github/workflows/cargo-advisory-tracking.yml` also keeps one open issue per
advisory and crate: each week it updates the issue when a fix is published, and
closes it once the advisory no longer applies. It is the same file across the
family's Rust repositories.

```mermaid
flowchart LR
    A["RustSec advisory published"] --> B["Dependabot alert — immediate"]
    A --> C["cargo audit on next PR"]
    A --> D["cargo audit weekly cron — up to ~6 days"]
    B --> E["fix raised while the window is open"]
    C --> E
    D --> E
```

`scripts/check-dependabot-config.sh` keeps that registration from being deleted
or reduced to a stub GitHub would reject: it requires the config to exist where
GitHub reads it, to declare `version: 2`, and to carry a
`package-ecosystem: "cargo"` entry naming a `directory` (or `directories`) and a
`schedule.interval` Dependabot accepts. The same file's `github-actions` entry,
allowed only `stSoftwareAU/NEAT-AI-core*` with no cooldown for our own modules
(NEAT-AI-Backpropagation#261), moves the Markdown lint and Semgrep pins to each
new core release (NEAT-AI-core#1081).

```bash
./scripts/check-dependabot-config.sh                 # .github/dependabot.yml
./scripts/check-dependabot-config.sh --verbose       # report each requirement
./scripts/check-dependabot-config.sh --config <file> # a different config
```

Exit codes: `0` configured, `1` missing or unusable, `2` invalid invocation. A
missing config is a failure, not a usage error — the absent advisory channel is
the finding. The gate runs from `./quality.sh` and from the CI **Project
Validation** job; `scripts/test-check-dependabot-config.sh` pins its behaviour
against throwaway config fixtures.

PRs also run an auto-format / housekeeping job
(`.github/workflows/auto-format.yml`, Issue #33). The job runs
`cargo fmt --all`; if the working tree changes, the fix is committed and pushed
back. It deliberately does **not** touch the `neat-core` pin — `family-sync.yml`
is the one job that moves it, so the move always arrives with the `Cargo.lock`
change `version-increment.yml` gates on, and the validator fails CI if a
`cargo update -p neat-core` reappears here (Issue #235). It fires on PRs into
`Develop` **and** `milestone/**`, so milestone sub-issue PRs are formatted
before they merge into the milestone branch rather than only at the rollup
PR (Issue #168). The workflow is validated by
`scripts/check-auto-format-workflow.sh` (invoked from `quality.sh`), whose own
behaviour — including the milestone filter rule — is exercised by
`scripts/test-check-auto-format-workflow.sh`.

A second PR job (`.github/workflows/version-increment.yml`) bumps the
`lamarck/Cargo.toml` patch version when what the crate builds from changes —
its sources, its manifest, or the resolved dependency set in `Cargo.lock` — so
remote `runlib`-style installs rebuild. The lockfile counts because a moved
`neat-core` pin changes only the manifest and the lockfile (Issue #235): the
pin must never move at an unchanged version, or remotes keep the stale
binary. Like auto-format it fires on PRs into `Develop` **and**
`milestone/**`, and it diffs against the branch the PR actually targets rather
than a hardcoded `origin/Develop` — otherwise the second and later sub-issue
PRs on a milestone branch read "already ahead of base" and merge under an
unchanged version, leaving remotes on the stale binary (Issue #190). A version
*behind* the base is a downgrade and fails the job (Issue #152), and re-running
after a bump is a no-op. The skip decides on versions, not on an earlier bot
commit, so a PR whose base caught up to its earlier bump is bumped again
(Issue #286). `scripts/check-version-increment-workflow.sh` validates the
workflow from `quality.sh`; its own behaviour is exercised by
`scripts/test-check-version-increment-workflow.sh`. The bump itself is
`scripts/auto-version.sh`, a byte-for-byte copy of NEAT-AI-core's, whose tests
live there.

```mermaid
flowchart TD
    PR["PR touches lamarck/src/**,<br/>lamarck/Cargo.toml or Cargo.lock"] --> Filter{"base branch is<br/>Develop or milestone/**?"}
    Filter -->|no| Skip["workflow does not run"]
    Filter -->|yes| Fetch["fetch origin/&lt;PR base ref&gt;<br/>(fails loud if missing)"]
    Fetch --> Bump["auto-version.sh<br/>--base-ref origin/&lt;PR base ref&gt;"]
    Bump -->|behind base| Fail["exit 2 — downgrade refused"]
    Bump -->|already ahead / no build-input change| Noop["exit 1 — skip, idempotent"]
    Bump -->|equal to base| Patch["patch++ in Cargo.toml + Cargo.lock"]
    Patch --> Push["commit + push to the PR head branch"]
    Push --> Remote["remote runlib install sees a new version → rebuilds"]
```

### Shared bot-push action

`auto-format.yml`, `version-increment.yml` and `family-sync.yml` all commit
their changes back to the PR branch through NEAT-AI-core's
[`bot-push`](https://github.com/stSoftwareAU/NEAT-AI-core/blob/Develop/.github/actions/bot-push/action.yml)
action, pinned to a commit, which the whole family shares (NEAT-AI-core#1105).
The action mints a GitHub App token for this repository, then commits the paths
it is given and pushes with that token and no other (see
[Bot push credential](#bot-push-credential)). It runs `git` from its absolute
path and disables hooks. It gives `git` the token through a per-command
credential helper over a pipe, so the token is never in `git`'s arguments, on
disk or in the log.

The scripts these workflows run (some of them fetched from NEAT-AI-core before
anyone here has reviewed them) run in a job that can only read the repository and
is given no secret. That job hands its change over as a patch artifact, and a
second job, `commit`, calls the action, which applies only the parts of the patch
under the paths the caller names and runs none of it. In Auto Format that job
first brings the runner's Ubuntu packages up to their security fixes with
`.github/scripts/ensure-ubuntu-security-floors.sh`, which is given no credential. That
script is stSoftwareAU/VibeCoder's, copied unchanged, and CODEOWNERS covers it
like the workflows. A head branch deleted mid-run is skipped, but an
unreachable origin fails the job. The commit is rebased onto whatever another
bot job pushed in the meantime, never force-pushed.
`scripts/check-bot-push-callers.sh` (run from `quality.sh` and CI) fails when a
workflow grows its own push logic back, calls the action without pinning it to
a 40-character commit SHA, or makes a call without a patch.
`scripts/test-check-bot-push-callers.sh` exercises each rule. The action's own
tests live beside it in NEAT-AI-core.

```mermaid
sequenceDiagram
    participant W as Bot workflow (auto-format / version-increment / family-sync)
    participant C as its commit job
    participant A as NEAT-AI-core bot-push
    participant O as origin (PR head branch)
    W->>W: make changes, resolve commit message (no token in scope)
    W->>C: change.patch, commit SHA, commit message
    C->>A: branch, commit-message, patch-artifact, add-paths, App secrets
    A->>A: mint App token for this repository (none → fail, nothing pushed)
    A->>A: git apply (add-paths only) + commit
    A->>O: ls-remote (exit 2 → branch gone, skip — other → fail)
    A->>O: fetch, rebase onto origin/branch (conflict → abort, fail)
    A->>O: push HEAD:branch (never forced)
```

#### Bot push credential

`auto-format.yml`, `family-sync.yml` and `version-increment.yml` push to pull
request branches without anyone starting or approving them. Each calls
NEAT-AI-core's shared `bot-push` action with the push App's client id and
private key. The action mints a GitHub App token for each push, limited to this
repository and to writing its contents. GitHub expires the token within the
hour, so there is no token to renew. A push made with it starts the pull
request's checks, which a push with `GITHUB_TOKEN` would not. No job in these
workflows has a write scope.

There is no second credential. When the App's secrets are missing, or GitHub
refuses the token, a job with something to push fails and nothing is pushed.
The exception is a run Dependabot started: GitHub withholds the secrets there,
so the action leaves the change out with a warning and the job passes. A later
pull request carries it.

[`scripts/check-push-credentials.py`](./scripts/check-push-credentials.py) runs
from `quality.sh` and CI, and
[`scripts/test-check-push-credentials.py`](./scripts/test-check-push-credentials.py)
tests it. It fails when:

- a workflow or local composite action reads the shared `ACTIONS_PUSH` token,
  or passes on secrets it does not name;
- a `bot-push` step lacks the App inputs, allows a fallback token, can be
  skipped by a step `if:` or has its failure hidden by `continue-on-error`;
- a workflow that pushes has a job with a write scope;
- one of these three workflows stops running on opened, synchronised or
  reopened pull requests.

An administrator sets this up once:

1. Use a GitHub App with **Contents: read and write** and no other write
   permission. Install it only on the repositories whose bot jobs use it.
2. Store its client id and private key as the Actions secrets
   `ACTIONS_PUSH_APP_CLIENT_ID` and `ACTIONS_PUSH_APP_PRIVATE_KEY`, available to
   this repository.

To see whether both names are there, without reading any value:

```bash
repo=stSoftwareAU/NEAT-AI-Lamarck
gh api "repos/$repo/actions/secrets" --jq '.secrets[].name'
gh api "repos/$repo/actions/organization-secrets" --jq '.secrets[].name'
```

Until both secrets are there, you can make the bot's change yourself. First copy
`scripts/runlib.sh`, `scripts/family-pins.sh` and
`scripts/cargo-build-cleanup.sh` from NEAT-AI-core `Develop` if they differ. The
version script only sees committed changes, so commit before you run it, then
commit the bump. Use your pull request's base branch if it is not `Develop`.

```bash
cargo fmt --all
./scripts/family-pins.sh
git commit -am "chore: format and sync from NEAT-AI-core"
git fetch origin Develop
./scripts/auto-version.sh --base-ref origin/Develop --lockfile Cargo.lock \
  lamarck/Cargo.toml lamarck/src lamarck/Cargo.toml Cargo.lock
```

### neat-core release pin

`neat-core` is pinned to a released `v<semver>` tag (Issue #235), so head is
never tracked blindly and no `NEAT-AI-core` checkout is needed beside this
repository. `family-sync.yml` moves the pin to core's latest release on every
PR and **compiles and tests the moved pin in that same job**, so a breaking core
release turns the PR red where it arrives rather than after merge. The baseline
file `neat-core.expected-version` and its gate `check-neat-core-version.sh` are
gone with the path dependency they guarded.

### Automatic Rust build cleanup

`scripts/runlib.sh` and `scripts/cargo-build-cleanup.sh` are canonical
[NEAT-AI-core helpers](https://github.com/stSoftwareAU/NEAT-AI-core/tree/Develop/scripts),
refreshed together without downstream edits. Target resolution requires `jq`;
active builds are protected with `flock` or Perl. Install and local quality runs
use private, locked build output and reclaim it after success, failure or a
handled interruption. A later run reclaims up to 32 abandoned owned runs;
active descendants retain their lock. Installed binaries, explicit Cargo targets,
configured shared targets, unmarked existing targets, training data and checkpoints
are preserved. Cleanup reports reclaimed bytes or why output was retained.
Direct manual `cargo` commands remain caller-owned; use the helper wrapper for
the same lifecycle: `bash scripts/cargo-build-cleanup.sh "$PWD" -- cargo test`.
