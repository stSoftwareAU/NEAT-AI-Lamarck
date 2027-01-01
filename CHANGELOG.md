# Changelog

All notable changes to NEAT-AI-Lamarck are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Security

- **Bot jobs push only with a short-lived GitHub App token (#383).** Auto
  Format, Family Sync and Version Increment no longer read the shared
  `ACTIONS_PUSH` token or fall back to `GITHUB_TOKEN`, and none of their jobs
  can write with the repository's own token. Without the App's secrets a job
  that has something to push fails. `scripts/check-push-credentials.py` enforces
  this in CI.
- **Known advisories get a tracking issue, and privileged jobs update the
  runner's packages first (#380, #381).** The weekly
  `cargo-advisory-tracking.yml` keeps one open issue per RustSec advisory and
  crate in `Cargo.lock`, and closes it once the advisory no longer applies.
  Auto Format's `commit` job and the security job now bring the Ubuntu
  runner's packages up to their security fixes before they do anything else.
- **The secret scan is now NEAT-AI-core's shared one (NEAT-AI-core#1116).**
  `gitleaks.yml` calls core's action, so the whole family runs one pinned
  gitleaks version (now 8.30.1) and Dependabot moves it. A scan that cannot see
  the pull request's commits, or that has no rules, fails.

### Changed

- **Focus statistics take each squash's slope from NEAT-AI-core**
  (NEAT-AI-core#1103) instead of a table of nine names that gave every other
  squash a slope of 1. **Bias proposals change for most squashes**: they now
  move the right way on a squash that falls as its input rises (`COMPLEMENT`,
  `COSINE`, the negative side of `SQUARE`), where they used to move the wrong
  way. `meanDerivative` in the journal can now be negative. The `neat-core` and
  `neat-cli` pins move from v0.49.2 to v0.50.2 or later;
  `lamarck/Cargo.toml` holds the exact release.
- **Learning signals change for creatures with Mish neurons, and for some with
  LogSigmoid neurons.** NEAT-AI-core v0.50.0 gives Mish its true slope
  (NEAT-AI-core#1110), and v0.50.2 gives LogSigmoid a slope of 1 instead of NaN
  for inputs between about -88.73 and -709 (NEAT-AI-core#1122). The learning
  pass uses that slope to work out a neuron's error, so the errors passed back
  through those neurons can differ from earlier versions, and so can the
  candidates Lamarck proposes.
- **Bot commits go through NEAT-AI-core's shared `bot-push` action
  (NEAT-AI-core#1105).** Lamarck's own `.github/actions/bot-push` is removed.
  `scripts/check-bot-push-callers.sh` replaces `check-bot-push-action.sh` and
  checks the workflows that call it.
- **The Semgrep check now runs NEAT-AI-core's shared scan (NEAT-AI-core#1106).**
  Semgrep moves from 1.86.0 to the family's 1.175.0, and the scan covers the
  whole repository. Later versions arrive as Dependabot bumps of the action.
- **The learning layout, learning signals, `%g` formatting, cancel signals and
  run log now come from NEAT-AI-core (NEAT-AI-core#1104).** Lamarck's own copies
  are deleted, so a fix in core reaches it. `scripts/spell-check.sh`,
  `scripts/test-build-cleanup.sh` and `scripts/auto-version.sh` are now core's
  files byte for byte, and `auto-version.sh` replaces
  `scripts/bump-lamarck-version.sh`. A creature whose declared input width is
  impossible is now refused before the learning pass sizes anything from it.
- **Lamarck uses `NEAT-AI-core`'s corpus identity**
  (stSoftwareAU/NEAT-AI-core#1107) instead of its own formula, so the family's
  tools agree on "same corpus". **Saved observation statistics are rebuilt
  once**, because their stored identity no longer matches.
- **The benchmark scripts run from a clean clone (Issue #363).** The
  failed-cache, follow-up, screen-threshold, strategy-allocation and
  strategy-priors scripts now default to a small made-up creature and corpus,
  generated on first use by `scripts/public-fixture.sh`. Set `CREATURE` and
  `TRAIN_DATA` together to measure your own; one without the other is refused.
- `scripts/synthetic-cohort-fixture.py` names output neurons `output-<index>`,
  as NEAT-AI does.
- `scripts/check-private-repo-refs.py` refuses a reference to a repository that
  is not public, by file and line, without naming it.

### Removed

- Removed the unused TypeScript fixture placeholder and Deno tooling (Issue #362).
  Backprop goldens are still regenerated and checked by the Rust parity tests;
  CI Required Checks now aggregates the five remaining gating jobs, and CodeQL
  no longer analyses `javascript-typescript`, which has no source left.

### Security

- **CodeQL scans PRs into milestone branches (NEAT-AI-Discovery#2651).**
  `codeql.yml` ran only on PRs into `Develop`, so a milestone's sub-issue PRs
  were first scanned at the rollup. Its filter now includes `milestone/*`.
- **A crashed Semgrep scan now fails its check (NEAT-AI#4425).** `semgrep ci`
  exits 0 by default when Semgrep itself fails, so the check could pass without a
  completed scan. `semgrep.yml` now passes `--no-suppress-errors`.
- **Push credentials are kept away from the scripts the bot jobs run.**
  `family-sync.yml`, `version-increment.yml` and `auto-format.yml` now run their
  scripts in a job with read-only access and no secret; a second job commits the
  patch it hands over, limited to the paths each workflow owns. The base64 form
  of the push credential is masked in the log, `codespell` is hash-pinned in CI
  (`.github/requirements/codespell-requirements.txt`), and the Semgrep job no
  longer receives `SEMGREP_APP_TOKEN`, which makes `semgrep ci` refuse
  `--config`.

### Added

- **Structural add can propose an IF condition term (Issue #325).** When the
  focus neuron is IF, `fill_opening` now offers the top-ranked source as a
  `condition`-typed structural add straight after its untyped add, at the same
  weight (`structural add <from> -> <focus>[condition] w=...`). It takes the
  slot of that source's 2x-scale untyped add, but only when the condition
  proposal joins the batch, and is skipped for a source that
  already holds a condition synapse into the focus; a source linked only
  through another role is still proposed. `add_typed_synapse` writes the role,
  the synapse sort key is now `(from, to, role)`, the batch dedup fingerprint
  (`candidate_fingerprint`) hashes a synapse's role, and graft edge presence
  checks the role of a typed graft edge, so the new synapse lands in validator order beside an
  existing edge of another role. A recorded graft keeps `synapse_type` and the
  id `edge:<from>-><to>[condition]` (untyped ids are unchanged); a typed graft
  is present only when an edge with that role exists, and replay re-quantises
  it on the replaying run's grid. `GRAFT_STORE_VERSION` is unchanged, so
  existing stores load as before. Tests: unit tests in `structural`, `grafts`
  and `candidates`, and three new cases in `condition_quantise_paths` covering
  quantisation of the add, graft replay on a different grid, and a frozen
  condition synapse leaving the condition as built.

- **Every candidate path is proven to keep IF conditions on the run grid
  (Issue #324).** A new integration test drives statistics-weight, random,
  structural-weaken, a mirrored twin and a follow-up probe through
  `generate_candidates` and the finaliser, two condition moves through
  `select_best_with_combinations`, and an untyped structural graft through
  `replay_grafts`, and checks one shared rule: each IF condition is either the
  incumbent's or on the grid, and no non-condition weight or bias moved. A
  negative case shows the rule fails for a candidate that skipped the
  finaliser. Unit tests cover the zero-bias constant (coefficient 0, no tag)
  and finite weights for every constant bias, and the run-level test now
  shows the quantise tag survives reloading the written creature. Synthetic
  fixtures only; no factor is claimed to win.

- **IF conditions are quantised with a random per-run factor (Issue #320).**
  Each run draws one factor from 0.01, 0.025, 0.05 and 0.10 on a salted seed
  stream (mirroring NEAT-AI-Forests, as NEAT-AI-core has no shared helper yet;
  no factor is claimed to win), or takes `--quantise-factor` in `(0, 1]`. The
  finaliser snaps every new or changed effective IF condition, in its
  positively normalised form, onto that grid before fingerprinting, caching,
  scoring and promotion on every candidate path. As in Forests the scale is
  the largest non-constant coefficient and a threshold stays on the absolute
  grid at any size (`x > 3.75` is on the 0.05 grid); a zero-bias constant
  takes no part in the condition and keeps its weight. Sub-step changes move
  to the neighbouring grid point, and nothing is frozen. A condition with a
  frozen condition synapse is left as built and tagged `unquantised=true`; a
  frozen IF neuron whose condition synapses are unfrozen is still quantised,
  and a term on frozen structure is never rounded to an exact zero (which
  compaction would remove and the finaliser would refuse). The scale term
  stays exactly ±1, so override
  factors whose reciprocal is not an integer still land on the grid. The
  incumbent's conditions are indexed once per batch, so the pass is linear in
  the candidate's size. The journal header records
  `quantise {factor, source, scheme}`, accepted IF neurons carry a
  `lamarck-quantise-factor` provenance tag (the Forests tag is never
  rewritten), and the accepted creature gets a run summary tag.

- **Candidates are finalised before they reach the scorer (Issue #301).**
  A new `finalise` module runs once per completed candidate and, when the
  candidate introduces an exact-zero (`+0.0` or `-0.0`) synapse the incumbent
  did not already carry, or carries a zero the incumbent needs (core keeps it
  there) that the edit may have made redundant, drops the redundant zero synapses using neat-core's
  canonical `prune_zero_weight_synapses` followed by `cleanup_creature`, which
  also removes the neurons the zero edges stranded. There is no local epsilon
  and no hand-written graph rewrite. Edges that core keeps (aggregate, IF role and
  output semantics) are left alone, a compaction that would remove a `frozen`
  edge is refused, and a candidate that collapses back to the incumbent is
  dropped as pointless. Redundant zero edges the incumbent already carried do
  not by themselves trigger compaction and are left alone (see #297).
  Near-zero weights that are not exactly zero are left to neat-core #895.


- **Opt-in neutral-synapse pruning arm retained (Issue #305).**
  `--neutral-prune` (off by default, crate 0.1.66) nominates an edge for a
  mean-compensated `prune_synapse` removal when an already-scored
  single-synapse perturbation moved it materially but left raw error unchanged.
  Paired A/Bs at equal elapsed budget: negative from a random incumbent (4 of 9
  pairs, mean −0.00049 per 120 s run), positive from a pre-trained incumbent
  (6 of 6 pairs, mean +0.00032 per 240 s run, about +0.0048 score per hour).
  A third A/B, on the head build from two pre-trained incumbents, was positive
  on one (4 of 4 pairs) but not repeated on the other (1 of 4 pairs), so the
  gain does not yet repeat across incumbents.
  Synthetic benchmark only; see `docs/neutral-prune-economics.md`. The
  `docs/evidence/neutral-prune/results-head.log` and `journal-head.log` files
  record it with the per-attempt fields.
  Each round's `neutralPrune` journal record now lists every scored removal
  (`attemptOutcomes`: full-corpus error, score and synapse-count deltas, and
  whether the error gate barred it). It also counts `confirmedImprovements`
  (removals accepted as the winner) and charges `marginalCostMs`, the
  removals' share of the round's scorer time. A synapse the creature marks
  `frozen`, or one touching a `frozen` neuron, is never hinted or removed.
- **Opt-in `--scorer-cohort <off|screen|all>` (Issue #306).** Default `off` keeps
  the scorer's directory mode on every call. `screen` uses the scorer's cohort
  mode only on screen subsample calls; promote, Phase-0 and every full-corpus
  call that decides acceptance stay on directory mode. `all` uses it on every
  call. Acceptance policy is unchanged. Needs NEAT-AI-scorer v1.1.117+
  (stSoftwareAU/NEAT-AI-scorer#683); the scorer falls back to directory mode,
  with a stated reason, for unsupported creatures. Lamarck forwards the scorer's
  stderr, tallies each cohort call as hosted, fallback, unreported or failed,
  logs one `scorer cohort mode` summary at the end of the run and warns when
  cohort mode was requested but never hosted. The run-header `config` records the
  arm as `scorerCohort`. `scorer_call_cost_bench` takes an
  optional seventh `COHORT` argument. Adds `scripts/run-scorer-cohort-ab.sh`
  (paired off/screen/all A/B) and `scripts/synthetic-cohort-fixture.py` (public
  synthetic creature and corpus). On the public synthetic fixture cohort mode cut
  scorer ms per candidate by about 34–43 % with identical acceptances, but did
  not raise score gain per wall hour, so the default stays `off`. Crate 0.1.66.

- **Neutral-synapse pruning experiment recorded as a negative result (Issue #305).**
  An opt-in `--neutral-prune` arm was built and measured with a paired A/B: equal
  elapsed budget, identical incumbent, data and `--seed`, real NEAT-AI-scorer. It
  won only 4 of 9 pairs, with a mean of −0.00049 score per 120 s run. That is no
  repeatable gain per hour, so, as the issue requires, the experiment code was
  removed and the evidence kept in `docs/neutral-prune-economics.md`.


- **Opt-in production-refine arm for the #266 weight bench (Issue #266).**
  `Arm::ProductionRefine` (`lamarck/src/weight_bench/production.rs`) drives the
  real `generate_candidate_batch` pipeline, with statistics from the production
  focus and observation helpers over the objective's screening records, instead
  of the random-axis surrogate. Only candidates that change the selected weights
  alone are evaluated (`PRODUCTION_BATCH` = 16 per round, round-robin over the
  focus neurons); a full cycle with none admissible ends the run with budget
  unused. It runs only when `Manifest::production_refine` is set
  (`weight_router_bench --production-refine`), adding production-vs-refine and
  production-vs-CMA-ES comparisons. The field is omitted when false, so default
  manifests, rows and the committed evidence are unchanged. Crate 0.1.55. On the
  synthetic suite the arm was the weakest of the three (worse than
  lamarck-refine in 26 of 27 cells and than CMA-ES in all 27); evidence in
  `docs/evidence/weight-router-production/`. With `productionRefine` set,
  `summarise_reference` (`--compare-reference`) also pairs AMM with the
  production arm; on the committed AMM rows AMM was worse in 23 of 27 cells and
  inconclusive in 4 (`weight-router-production/reference-summary.json`).
  The arm's scans of the screening records are counted apart from loss
  evaluations: each run row of the arm carries `statisticsCost`
  (`recordPasses`, `networkPasses`) and `summary.json` the total (348,611 record
  passes, 348,287 of them network passes, over the 324 production runs); the
  field is omitted when zero, so default rows and summaries are unchanged, and
  rounds with no admissible candidate are charged too. The campaign was re-run at
  `128436a` to record it, with every loss figure unchanged.

- **Plateau and kink diagnosis for the #266 weight bench, plus a saturated
  hard-tanh family (Issue #266).** `lamarck/src/weight_bench/landscape.rs`
  classifies each chosen free axis from `f(x±h)` and `f(x±h/2)` (`h` = 0.05) as
  flat, edge, kinked, smooth or indeterminate (`classify_axis`,
  `CURVATURE_REL_TOL` 1e-9, `KINK_RATIO_REL_TOL` 0.25), and
  `weight_router_bench --landscape` writes `landscape.jsonl` and
  `landscape-summary.json`. The summary also counts the selection scan that
  builds each problem (`preparationEvaluations`, 145 per problem) alongside the
  diagnosis's own evaluations, so `totalEvaluations` (51 744 for the committed
  run) is every evaluation the command runs; the selection scan is charged to no
  arm's budget (every arm shares it), and the diagnosis now draws from the
  tightest arm budget (see Changed). A
  problem that fails is recorded with its `error` and the evaluations it spent,
  and the run goes on. The summary (`formatVersion` 4, regenerated at crate
  0.1.50 with a 10D `budget` on every row) reports coverage
  (planned, completed and failed problems), and each cell counts its
  `failures`. The committed run covered 144 of 144 problems, 0 failed.
  The new `saturated-hard-tanh` family clamps 14 of 16 hidden units with a ±12
  bias, so only 32 axes are live and D=40/D=100 must choose flat ones. The
  predeclared manifest, the other families' problems and
  `docs/evidence/weight-router/` are unchanged. In
  `docs/evidence/weight-router-landscape/`, the predeclared families have no
  flat or edge axis, relu and hard-tanh have many kinked axes (349 and 428 of
  1200 at D=100), and tanh has one rounding-level false-positive kink in 1920
  axes. On `saturated-hard-tanh` (96 flat axes at D=40, 816 at D=100) CMA-ES is
  worse than the refine surrogate in every 30D and 100D cell, with full-window
  and held-out agreement. This reverses the plain hard-tanh result, and it holds
  at D=20, which has no flat axis. See Finding 5 in
  `docs/weight-optimiser-routing.md`. The pinned AMM reference (0.7.0, preset
  `c46`) was also run on `saturated-hard-tanh`: 108 of 108 runs, 0 failed,
  285,000 evaluations, and AMM is worse than both refine and CMA-ES in all 18
  comparisons (`docs/evidence/weight-router-landscape/saturated/reference-summary.json`).

- **Sparse symbolic local update rules are tested as an opt-in research harness, with a negative synthetic verdict (Issue #268).**
  `lamarck/src/local_rules/` discovers one sparse rule per activation family on
  calibration tasks only, then scores it on untouched validation tasks against
  Lamarck's sparse backprop and a derivative-free search built on Lamarck's
  mirrored signed-perturbation helpers (`lamarck/src/mirror.rs`) at an equal record
  budget, with the meta-search cost charged in full. Nothing in
  `run_optimisation` or the CLI calls it, so defaults are unchanged. On the
  synthetic fixtures (`docs/evidence/local-rules/summary.json`) the overall verdict
  is `negative`: the rules are worse than both primary baselines at every step
  count once the meta-search is included. Every report also carries
  `successClaim`. A synthetic run is always `not-claimable-synthetic`, and a
  files run that earns its place is only `pending-owner-review`, so no success
  is claimed before a representative run. A comparison needs at least 8 paired
  tasks (`minPairedTasks`) and goes `inconclusive` if any run behind it failed.
  The example runner stamps every report with `versions.sourceCommit` and
  `versions.sourceTreeDirty` as well as the crate version (both `null` when the
  library is called without the runner, or when git is unavailable).
  Files mode refuses validation creatures that duplicate each other (same
  fingerprint) and refuses to run without an explicit `OUT_DIR`. Reproduce with
  `cargo run --release --example local_rules_bench`; the method, protocol and
  results were in `docs/local-rules.md` (since removed).
- **Opt-in offline easy-record skipping experiment (Issue #267).** Adds
  `lamarck/src/record_skip/` (difficulty EWMA schedule with rare-stratum
  protection and revisits, matched random-skip control, paired bootstrap
  verdicts), the `record_skip_bench` example and `lamarck/tests/record_skip.rs`.
  Nothing in the optimisation loop calls it and no default changes. The
  synthetic suite (252 runs) found no easy-skip arm better than matched random
  skipping under the rare-stratum guard, or better than full data; the
  representative corpus run is outstanding. Evidence is in
  `docs/evidence/record-skip/`; see `docs/easy-record-skipping.md`. The
  harness chooses the learning rate in a counted preparation phase (training
  MSE only), refuses any manifest whose planned record passes exceed the
  predeclared `maxRecordPasses`, uses manifest version 2, and `summary.json`
  now carries `versions.gitCommit` and per-arm means in `arms`. The sweep only
  considers rates that completed every calibration seed, and a failed run still
  charges the passes it spent before failing, and a run that stops early
  (`run_manifest` returns an `AbortedRun`) keeps its rows and cost, which the
  example writes. The
  test-only `record_skip::schedule::output_strata` wrapper and
  `DifficultyTracker::ewma` accessor are removed; use
  `StratumEdges::from_values` and `StratumEdges::assign`. The method pin in
  the doc now also covers the authors' HyenaDNA (accuracy and perplexity)
  and Nucleotide Transformer scripts. The planned compute bound now uses
  checked arithmetic and a bound that overflows `u64` is refused before any
  run. Held-out records are read only by validation-phase runs, so they can no
  longer steer the learning rate or schedule, and `runs.jsonl` preparation and
  calibration rows now carry null validation fields (`finalValidationMse`,
  `rareStratumValidationMse`) and an empty `strataValidationMse`. Audit (measurement) passes are now counted in
  `auditPasses` per run and phase and in `compute.actualAuditPasses`, apart
  from the record passes `maxRecordPasses` governs. `versions.gitCommit` now
  comes from the shared `weight_bench::provenance::git_state` probe, so
  untracked files also mark it `-dirty`.
- **Offline benchmark of budget-aware routing between local weight optimisers
  (Issue #266).** New `lamarck/src/weight_bench/` module and
  `weight_router_bench` example compare a simplified random-axis surrogate and
  an in-repo CMA-ES under explicit evaluation budgets, on a predeclared
  synthetic suite of paired validation seeds. A probe-then-route rule and its
  landscape probes were measured in an earlier run (crate 0.1.46) and then removed, because
  the router never beat CMA-ES alone.
  Opt-in and offline: nothing in the optimisation loop calls it and no default
  changed. The surrogate does not call the production candidate pipeline.
  Duplicate trials are refused, failed rows cannot enter paired comparisons,
  and failed confirmation attempts retain their costs. The AMM driver records
  process startup/non-zero-exit failures, drains verbose stderr safely and keeps
  a failed run's real row and costs when the server exits before `done`.
  On the synthetic suite CMA-ES beat the refine surrogate in 18 of 27 cells in
  format 3 (19 of 27 in format 2; 20 of 27 in the earlier run, one cell on the
  interval boundary), but the router always routed to CMA-ES and never beat it,
  so it was removed.
  The AMM method (arXiv 2611.06879) was run as an offline reference arm
  through its authors' pinned implementation (scratch Python environment, no new
  dependency, never in CI) and lost in all 27 cells against refine, CMA-ES and
  the router; nothing is ported. The representative run on the production corpus
  has not been made. With no calibration phase left, corpus mode screens on the
  first records of the loaded window and holds out its last records. The
  committed `manifest.json`, `summary.json` and `reference-summary.json` are
  regenerated by the current code. Output `formatVersion` 2 drops
  `calibratedRule`, `routedTo` and `probeEvaluations`, and a manifest with an
  unknown field such as `calibrationSeeds` is refused. A corpus run records
  `corpusFingerprint` (FNV-1a hashes of the creature file and the loaded
  records, and the record count) so its model and data are identified.
  Write-up and
  committed evidence:
  `docs/weight-optimiser-routing.md`, `docs/evidence/weight-router/`.
- **Issue #266 benchmark, output `formatVersion` 3 (crate 0.1.49).** Each
  comparison adds a full-window column, and a `-better` verdict now also needs
  its full-window mean to be non-positive; two verdicts changed, and the
  intervals of later cells moved because the bootstrap stream changed. Each
  problem counts its flat chosen axes against `PLATEAU_REL_TOL`; none were found
  in the synthetic suite (0 in every run and cell). Summaries record the git
  commit, dirty flag, neat-core source and wall-clock seconds, and `runs.jsonl`
  is now committed. The format 3 synthetic run (648 of 648 runs, 0 failed) gives
  CMA-ES better in 18 of 27 cells, worse in none and inconclusive in 9. The AMM
  campaign (324 of 324 runs, 0 failed) and the AMM method check were regenerated
  at commit `f0a7b4c` (crate 0.1.49); later commits add the `saturated-hard-tanh` family (`suite.rs`), the landscape diagnosis (`landscape.rs`) and the `--landscape` command, and crate 0.1.53 (commit `5c9ba38`) changes the refine arm's twin and probe construction, with both committed suites re-run with identical rows (648 of 648 and 216 of 216); the predeclared families, the CMA-ES arm and the dependencies pinned in `Cargo.lock` are unchanged (only the crate's own version moves). AMM remains worse in all 54 comparisons, and the
  method check's v0.3.0 and v0.7.0 runs (27 rows each) are identical.

- **`neat-core` is pinned to a released git tag, and the pin is refreshed on
  every PR (Issue #235, NEAT-AI-core#681).** `lamarck/Cargo.toml` replaces the
  `path = "../../NEAT-AI-core/neat-core"` dependency with
  `{ git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.22.5" }`,
  so the workspace builds in a bare clone with no `NEAT-AI-core` checkout
  beside it. `scripts/family-pins.sh` — a byte-for-byte copy of core's
  canonical script, kept in sync exactly as `runlib.sh` is — resolves core's
  newest released `v<major>.<minor>.<patch>` tag, rewrites a lagging pin and
  lets `Cargo.lock` follow. The `family-sync` job now syncs both canonical
  scripts and runs `family-pins.sh` before pushing, so the pin moves only
  through this repository's own PR; a moved pin is compiled and tested in that
  same job, and the `Cargo.lock` it changes is one of the paths
  `version-increment.yml` gates on, so the pin never moves at an unchanged
  crate version — `scripts/bump-lamarck-version.sh` now triggers on
  `lamarck/Cargo.toml` and `Cargo.lock` as well as `lamarck/src`, the same
  paths `version-increment.yml` already filtered on, because a pin move touches
  only the first two. `deny.toml` allows that one git source and keeps every
  other denied, and `.github/dependabot.yml` excludes `neat-core` so nothing
  else moves the pin. Coverage: `scripts/test-family-pins.sh` (15 hermetic
  assertions on the copied script's rewrite contract), four new rules and seven
  fixtures in `scripts/check-family-sync-workflow.sh` /
  `scripts/test-check-family-sync-workflow.sh` (both canonical scripts fetched,
  the pin actually moved, the manifest and lockfile staged, the moved pin built
  in the step that moves it), and a moved-pin bump case in
  `scripts/test-bump-lamarck-version.sh`.

- **`scripts/runlib.sh` installs `~/.cargo/bin/neat_ai_lamarck` only on a
  version change (Issue #236).** The fleet worker started calling this script
  and every Lamarck host died because Develop had no file. The script stamps
  `.neat_ai_lamarck.version`, prints the bin path on stdout, skips
  `cargo build` when already installed, builds `--bin neat_ai_lamarck` only,
  and removes `target/` after a successful install. Superseded below by the
  canonical copy (Issue #234), which runs *no* cargo command on the
  already-installed path. Hermetic coverage: `scripts/test-runlib.sh`.

- **`scripts/runlib.sh` is now the canonical NEAT-AI-core copy, kept in sync by
  CI (Issue #234, NEAT-AI-core#680).** The script has one home —
  `scripts/runlib.sh` on NEAT-AI-core `Develop` — and every Rust sibling
  carries a byte-for-byte copy, so behaviour changes are made in core and
  copied outward, never edited downstream. The new `family-sync` job
  (`.github/workflows/family-sync.yml`) fetches core's `Develop` copy on every
  PR into `Develop` or `milestone/**`, compares it with `cmp`, and rewrites,
  rebases and pushes a refresh when it differs; a fetch error, an empty fetch,
  a `diff` fault, an unreachable origin or a rebase conflict all fail the job
  rather than reporting a stale copy as in sync. The already-installed path now
  runs **no** cargo command at all — not even `cargo metadata`.
  `lamarck/Cargo.toml` drops its explicit `[[bin]]` table, which restated
  cargo's auto-discovery default (the canonical script reads a single
  `[[bin]]` naming the crate since NEAT-AI-core#690, so the table was
  redundant rather than costly). Target discovery is unchanged. The copy
  carries core's toolchain bootstrap and gate (NEAT-AI-core#699-#701): with no
  `rustc` it installs rustup from a digest-pinned installer, and a `rustc`
  below the dependency graph's highest `rust-version` is moved forward with
  rustup before the one build; the already-installed path never touches the
  toolchain. Coverage: `scripts/test-runlib.sh` (26 assertions, with `rustc`
  and `rustup` stubbed so no test reaches the real toolchain or the network),
  `scripts/check-family-sync-workflow.sh` and
  `scripts/test-check-family-sync-workflow.sh` (25 fixtures).

- **Acknowledges neat-core 0.14.0 through 0.17.0.** Lamarck does not name the
  0.16.0 `PruneResult` fields or the 0.17.0 `prune_neuron` `IF` rewrite
  (those are the Ockham pruning surface). `cargo check -p neat_ai_lamarck`
  against sibling 0.17.0 is clean. `neat-core.expected-version` moves to
  0.17.0 so the breaking-bump gate can pass and this install script can land.

### Changed

- **Dependabot moves the Markdown lint pin to each core release
  (NEAT-AI-core#1081).** `.github/dependabot.yml` gains a `github-actions` entry
  that runs weekly, allowed only NEAT-AI-core, with no cooldown for
  `stSoftwareAU` modules (NEAT-AI-Backpropagation#261); the cargo entry is
  unchanged. The pin's trailing comment now names the core release the SHA is
  (`v0.47.15`), so Dependabot rewrites the SHA and the comment together instead
  of someone editing them by hand.

- **The Markdown lint calls NEAT-AI-core's shared action
  (NEAT-AI-core#1079).** `markdown-lint.yml` keeps its `markdownlint` job,
  triggers and draft gate, and its own checkout, Node setup and
  markdownlint-cli2 install become
  `stSoftwareAU/NEAT-AI-core/.github/actions/markdown-lint`, pinned to a core
  commit SHA as the organisation requires for every action, which
  runs markdownlint-cli2 0.23.3 (was 0.23.2) on Node 26.15.1 against this
  repository's `.markdownlint-cli2.yaml`. `scripts/test-check-workflow-npm-pins.sh`
  no longer asserts the install line that moved into core; the gate itself
  still scans every workflow here.

- **The Deno pin is refreshed from NEAT-AI-core on every PR (NEAT-AI-core#1059).**
  `.github/workflows/deno-pin-sync.yml` calls core's reusable Deno pin sync
  workflow, and CI's Project Validation runs `scripts/check-deno-pin.sh`
  directly. The two wrapper scripts kept by #350, `check-workflow-deno-pin.sh`
  and its test, are removed.

- **The Deno pin has one home in NEAT-AI-core (NEAT-AI-core#1059).**
  `scripts/check-deno-pin.sh` is now a byte-for-byte copy of core's canonical
  checker (it adds composite actions, checkout-before-setup-deno and a
  no-setup-deno-found failure to the old rules), `.deno-version` matches core's
  2.9.9, and `quality.sh` runs the copied checker. `check-workflow-deno-pin.sh`
  is now a thin wrapper that hands over to it, and its test runs the old pin
  fixtures (plus a checkout-before-setup-deno case) against the shared checker,
  so `ci.yml` needs no change. Both old names go once `ci.yml` calls
  `check-deno-pin.sh` directly.

- **`pick_influential` selects by partial selection (Issue #342).** The
  sensitivity ranking now takes the top `d` synapses with
  `select_nth_unstable_by` on the same strict order (value descending, index
  ascending) and sorts only the chosen indices, instead of fully sorting every
  synapse. The output is identical to the old full sort, including tie order
  and signed zeros. Per call it is 1.9–28.7× faster from n = 100 to 100,000,
  with one allocation fewer from n = 1,000; the enclosing sensitivity scan is
  effectively unchanged, as ranking is at most 0.0344% of scan plus rank time.
  Two candidates were measured and rejected, and their production code is
  unchanged: partial selection for the CMA-ES top-mu ranking is 0.74× to 1.17×
  at realistic lambda and only wins at lambda of 1,000 or more, and for the
  strategy coldest remainder it is 1.00× to 1.01× at the production nine arms
  and only wins at 1,000 or more arms. See
  [`docs/ranking-selection.md`](docs/ranking-selection.md) and
  [issue #342](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/342).
- **Observation quantiles use partial selection (Issue #341).** The seven
  quantiles in `observations.statistics` are now found by multi-rank partial
  selection over the reservoir sample, not a full stable sort. The output is
  bit-identical, so `ALGORITHM_VERSION` stays `1.1.0` and existing caches stay
  valid. At the 5,000–10,000-sample cap the quantile step is 1.45–2.6× faster,
  and uncached generation at 1,000 inputs is about a third faster; it is slower
  only for 100-sample columns. Measurements are in
  [`docs/observation-quantiles.md`](docs/observation-quantiles.md). The
  differential test `lamarck/tests/observation_quantiles.rs` checks the new code
  against the pre-change code bit for bit and pins its error results to the pre-change behaviour, and the
  `observation_quantiles_bench` and `observation_statistics_bench` examples
  measure it.
- **neat-core pin moves to v0.44.1, which removes the `MEAN` squash.** The
  family-sync job moved the pin from v0.40.1 and its `cargo test` run failed
  on four tests. The `MEAN` backprop test is deleted, because core no longer
  has the squash. The zero-edge-into-aggregate finaliser test now uses
  `MINIMUM`. Core 0.44 declines to compact a creature that carries `frozen`
  flags, so the two frozen-edge guard tests clear those flags to keep
  exercising Lamarck's own guard. A new test pins core's gate. The README's
  aggregate section no longer lists `MEAN`.
- **Adopt neat-core's shared IF-condition quantisation helpers (Issue #326).**
  The neat-core pin moves to v0.44.1. `FACTORS`, `SCHEME`, `validate_factor`,
  `round_to_grid`, `on_grid`, `condition_terms` and `normalised_condition` in
  `condition_quantise` are now re-exports of neat-core items instead of local
  copies. Quantisation behaviour is unchanged: the same grid points, tags and
  seed to factor draw, the last pinned by
  `resolve_draws_pinned_factors_for_fixed_seeds`.
  An invalid `--quantise-factor` error now reads
  `--quantise-factor: <core's reason>`.

  The v0.44.1 pin also brings neat-core #977 (the `MEAN` squash is rejected on
  load; Lamarck's `MEAN` backprop test is removed and the README aggregate
  section updated) and neat-core #964 (`prune_zero_weight_synapses` and
  `cleanup_creature` return a frozen-marked creature unchanged when pruning
  would break its frozen topology). The finaliser hands core a copy with its
  `frozen` marks cleared and copies them back onto what survives, so every
  scored creature is still pruned of new redundant exact-zero synapses and
  Lamarck's own `FrozenEdges` guard refuses a compaction that breaks the frozen
  contract, as before.

- Backprop calls neat-core's `propagate_topological_loop_with_roles`
  (neat-core #929), which trains `IF` / `MINIMUM` / `MAXIMUM` / `MEAN`
  neurons through the links that carried each record. Lamarck no longer
  linearises aggregates itself: `PropagateLayout` keeps each neuron's own
  squash and gains `synapse_roles`. For `IF` / `MINIMUM` / `MAXIMUM` the
  learning signal is bit-for-bit what it was
  (`aggregates_train_exactly_as_they_did_when_linearised_in_this_crate`).
  `MEAN` now passes blame to every inward link, as NEAT-AI-Backpropagation
  does; before, the loop stopped at a `MEAN` neuron and nothing upstream of
  it trained. The loop is neat-core's fail-loud one, so a record whose
  backprop meets a fault, such as a non-finite value, now fails the scan
  naming the neuron instead of quietly contributing nothing (neat-core #930).
  The neat-core pin moves from `v0.31.13` to `v0.37.2`, the first release
  with that loop.

- Reclaim owned Rust build output after install, quality and scripted build runs,
  while retaining shared targets and installed executables.

- Pin the shared core to released v0.30.2 for the family compaction migration.
  Graph rewrites remain owned by core; this consumer adds no compaction rules.

- **The landscape diagnosis now accepts a corpus manifest, so it can run on a
  representative problem (Issue #266).** `weight_bench::landscape::diagnose_manifest`
  (crate 0.1.54) no longer refuses a manifest with `corpus` set. It builds each
  problem exactly as the arm run does (same creature, screening, held-out and
  full split, and influential-weight selection) and returns
  `LandscapeDiagnosis { rows, corpus_fingerprint }`, where the fingerprint is
  `None` for a synthetic manifest. Only an invalid manifest or a corpus that
  cannot be loaded is an error; a failing problem is still recorded on its row.
  `weight_router_bench --landscape` takes `--creature FILE --training-data DIR`
  (with the usual record flags) or a `--manifest` that declares `corpus`, and
  still refuses `--smoke` and the reference flags. With a corpus,
  `landscape-summary.json` also carries `corpusFingerprint`; synthetic output
  is unchanged (format 4). No representative run has been made.
- **The weight bench's refinement arm now calls the production mirror and
  follow-up helpers (Issue #266).** `lamarck-refine` (`weight_bench/refine.rs`,
  crate 0.1.53, commit `5c9ba38`) builds its `-delta` twin with
  `mirror::signed_perturbation` and `mirror::mirror_candidate`, and its
  follow-up probes with `followup::plan_probes` and `followup::probe_candidate`,
  instead of hand-written copies. It inherits their refusals: a twin or probe
  the hard weight limit (`limit_weight_scale`, 100000 by default) would clamp,
  or whose step is below `plank_constant` (1e-7), is not evaluated, and a round
  whose twin is refused spends one evaluation instead of two
  (`the_refine_arm_skips_a_refused_twin` and
  `the_refine_arm_skips_a_refused_follow_up_probe` in
  `lamarck/tests/weight_bench.rs`). The twin is also skipped when
  `signed_perturbation` finds no single-weight change. There is no
  repeated-pair guard: since issue #285 the follow-up helpers identify a synapse
  by source, target and role (`synapse_type`) and the mirror pairs synapses by
  index, so a creature in which one source feeds an `IF` neuron in two roles is
  refined on the right synapse
  (`follow_up_steps_only_the_role_synapse_that_moved`, a unit test in
  `lamarck/src/weight_bench/refine.rs`), and
  `lamarck_refine` returns only errors from `obj.eval`. At `5c9ba38` (clean
  tree), `cargo run --release --example weight_router_bench -- /tmp/wrb-266/main`
  finished 648/648 runs, 0 failed, 1,631,615 evaluations, and its `runs.jsonl`
  equals the committed `docs/evidence/weight-router/runs.jsonl` row by row as
  parsed JSON (648 of 648); `--manifest
  docs/evidence/weight-router-landscape/saturated/manifest.json` finished
  216/216, 0 failed, 543,852 evaluations, with 216 of 216 rows equal to
  `docs/evidence/weight-router-landscape/saturated/runs.jsonl`. No committed
  evidence file or reported number changes
  (`the_refine_arm_reproduces_its_committed_rows` pins 8 of the 324 committed
  refine rows; the full 648/216 reproduction was a manual re-run). The arm
  remains a simplified random-axis surrogate, not `generate_candidate_batch`
  nor the focus, statistics and backprop pipeline; the CMA-ES arm, the
  predeclared families and the dependencies pinned in `Cargo.lock` are
  unchanged.
- **The landscape diagnosis now draws its probes from the tightest arm budget
  (Issue #266).** `diagnose` and `axis_shapes` take a budget and
  `diagnose_specs` a budget multiple (times each problem's dimension), and the
  probes go through the same
  `BudgetedObjective` the arms use. `diagnose_manifest` uses the manifest's
  smallest budget multiple times the dimension (10D for the predeclared
  manifest), so a diagnose-then-optimise router would have `budget -
  evaluations` left. A diagnosis needing more than the budget (`1 + 4D`) records
  `BudgetExhausted` as its row's `error`. `LandscapeRow` and `LandscapeCell` gain
  `budget` (absent in older evidence, read as `None` and 0), and the summary
  gains `diagnosisBudgetMultiple`. The committed evidence in
  `docs/evidence/weight-router-landscape/` was regenerated in format 4: every
  row carries `budget` = 10D, every diagnosis fits within it, and apart from
  `budget` the rows are identical to the format 3 rows. The selection scan stays
  counted separately because every arm shares it.

- **The security workflow no longer compiles cargo-audit on every run (Issue
  #253).** `security.yml` now installs a prebuilt, version-pinned
  `cargo-audit@0.22.2` via `taiki-e/install-action` before
  `rustsec/audit-check`. The action only runs `cargo install cargo-audit` when
  the tool is missing from PATH, so the ~3 min from-source compile no longer
  runs. There is no cache involved, so nothing can go stale or be poisoned.
- **One shared bot-push action replaces three copies (Issue #252).**
  `auto-format.yml`, `version-increment.yml` and `family-sync.yml` each carried
  their own "mint push token" and "commit and push" steps. They now call
  `.github/actions/bot-push`, which holds the App token → `ACTIONS_PUSH` →
  `GITHUB_TOKEN` chain and the push hardening in one place. As a result, all
  three jobs now get the rebase-before-push and the
  deleted-branch-versus-unreachable-origin handling that only `family-sync`
  used to have. `scripts/check-bot-push-action.sh` (and its behaviour test
  `scripts/test-check-bot-push-action.sh`) validates the action and refuses a
  workflow that grows its own push logic back.

- **`rand` moves from 0.9 to 0.10 (Issue #244, PR #243).** Dependabot's bump was
  a breaking one: rand 0.10 renamed `RngCore` to `Rng` and moved the generator
  helpers (`random`, `random_range`, `random_bool`) onto a new `RngExt` trait,
  so every draw in `analysis.rs`, `candidates.rs`, `focus.rs`, `learning.rs`,
  `promote_gate.rs`, `propagate_layout.rs`, `screen_thresholds.rs` and
  `structural.rs` failed to resolve. The `impl Rng` bounds are unchanged —
  `RngExt` is blanket-implemented for every `Rng` — so only the imports moved.
  `StdRng` now draws through `chacha20` with the same output, and the suite
  (including the seed-stability tests) passes unchanged. New coverage:
  `structural::tests::random_uuid_v4_is_rfc4122_shaped_and_seed_reproducible`
  pins the uuid contract across the trait move.

### Removed

- **The local-rules and easy-record skipping experiments (Issues #268, #267).**
  Both were opt-in, offline harnesses that nothing in `run_optimisation` or the
  CLI called, and both recorded a negative synthetic result: the sparse
  symbolic local update rules lost to sparse backprop at every step count once
  the meta-search was counted (overall verdict `negative`), and no easy-skip arm
  beat matched random skipping under the rare-stratum guard, or full data.
  Deleted: `lamarck/src/local_rules/`, `lamarck/src/record_skip/`, the
  `local_rules_bench` and `record_skip_bench` examples, their integration tests,
  `docs/local-rules.md`, `docs/easy-record-skipping.md` and their evidence under
  `docs/evidence/`. The Added entries for #268 and #267 above keep the
  findings; the deleted docs are in git history.

- `AggregateKind`, `AggregateNeuron`, `PropagateLayout::aggregates` and
  `PropagateLayout::linearise_aggregates`; neat-core owns aggregate selection.

- **The sibling `NEAT-AI-core` checkout and the breaking-bump baseline
  (Issue #235).** The `.github/actions/setup-neat-core` composite is retired
  from `ci.yml`, `auto-format.yml`, `cargo-quality.yml`, `security.yml` and
  `sbom.yml`; `scripts/check-neat-core-version.sh` and
  `neat-core.expected-version` are deleted with the unpinned path dependency
  they guarded. Tracking head is no longer possible, and a breaking core
  release is now caught where the pin moves: the family-sync job compiles and
  tests it. `auto-format.yml` no longer runs `cargo update -p neat-core` —
  `check-auto-format-workflow.sh` now fails CI if it reappears, because a
  second mover would race the commit that carries the matching `Cargo.lock`
  bump.

### Fixed

- **A constant column no longer makes a correlation NaN or the cache unreadable (Issue #347).**
  The Pearson sums cancelled two large, nearly equal values, so a constant
  column whose value has no exact binary form (such as `0.1f32`) could round to
  a slightly negative variance. `sqrt` of the negative product gave NaN, serde
  wrote `null`, and `ensure_statistics` regenerated the cache on every run; when
  the variance rounded slightly positive instead, the column got a spurious
  correlation of about `1e-8`. Each column is now summed as its value minus a shift
  taken from a record the pair includes (the first fully finite record, or the
  pair's own first accepted record), so a record a pair excludes cannot flatten
  its correlation, a constant column has exactly zero variance and reports `0`,
  and `pearson` treats any non-finite or non-positive variance as a flat
  column. `algorithmVersion` stays `1.1.0`: readable caches change only by
  rounding, or from a spurious `~1e-8` to `0` for a constant column. Tests:
  `constant_non_representable_column_gives_zero_correlations_and_a_reloadable_cache`
  `a_variance_rounded_below_zero_is_flat`, `a_non_finite_variance_is_flat` and
  `an_excluded_extreme_record_does_not_flatten_a_pairwise_correlation`.
- **Non-finite records no longer make `observations.statistics` unreadable (Issue #343).**
  The input and target correlations summed NaN and ±Inf, so one non-finite
  record wrote `null` into the cache and it could not be reloaded. Each
  correlation now uses only the records where both columns are finite (pairwise,
  as the per-column moments already do), and a pair with fewer than two reports
  `0`. `algorithmVersion` stays `1.1.0`: all-finite output is bit-identical, and
  any cache the old code could read back held no non-finite record. Tests:
  `non_finite_records_give_a_reloadable_cache_with_pairwise_correlations`, and
  `regenerating_gives_identical_statistics` now uses the raw non-finite columns.
- **Combination merge keeps new synapses in validator order (Issue #320).**
  `merge_candidate_deltas` now inserts each new synapse at its canonical
  `(from, to, role)` position instead of appending it, so a combination of the
  opening's untyped and `condition` adds into an IF focus is no longer refused
  by the shared validator with `SORT_FAILURE` before scoring. A behavioural
  test drives both generated adds through `select_best_with_combinations` and
  checks the scored roles, member attribution and `k = 2` dampening.
- **Combo stack-dampening counts a new IF role synapse as new (Issue #332).**
  Contributor counting and dampening now decide "new" with the merge's
  `(fromUUID, toUUID, type)` key, so a member adding a new role synapse from a
  source the incumbent already feeds into that IF is counted and scaled.
- **Combination merge keeps each IF role's synapse (Issue #328).** The merge
  keys synapses by `(fromUUID, toUUID, type)`, so a change to one role never
  overwrites another role's synapse from the same source, and combinations on
  such creatures are scored instead of being skipped by validation.
- **Frozen neurons and synapses stay in place (Issue #318).** Every creature
  sent to the scorer (candidates, follow-ups, neutral-prune removals, combos
  and graft replays) now passes a frozen-contract check in the finaliser,
  using `FrozenEdges::breach`, and a breach is dropped with a logged reason
  instead of being scored. A frozen neuron is not removed and keeps its `type`
  and `squash`; no synapse into or out of it, and no frozen synapse, is added,
  removed or retargeted. A frozen value (a frozen neuron's bias or a frozen
  synapse's weight) never changes in ordinary optimisation: a generated
  candidate that changes one is refused. It changes only in an explicit
  caller-supplied refit (`Finaliser::finalise_refit`) that names one frozen
  target and one finite value; the candidate must change exactly that target
  to exactly that value. A non-finite or unfrozen target, a different value or
  a second frozen change is refused.
  Each candidate is judged alone, so one refused refit never drops another,
  and the failed-candidate cache only skips a value within its tolerance of
  one already rejected. The same check runs on the compacted creature, so
  zero-weight compaction cannot remove frozen structure either. A graft whose
  replay is refused this way stays in the store.
- **Frozen flags survive the check-in write (Issue #313).** neat-core's export
  types carry no `frozen` field, so a `"frozen": true` on `neurons[]` or
  `synapses[]` of the input creature was silently dropped from `best.json`,
  `winners/winner-NNNN.json` and each batch's `baseline.json` after the first
  accept. `CreatureMeta` now holds the input's frozen set, parsed once from the
  source JSON the same way `--neutral-prune` does (neurons by `uuid`, synapses
  by `(fromUUID, toUUID, type)`, only a boolean `true` counts), and every write
  re-attaches `"frozen": true` by identity, never by position, to each neuron
  and synapse still present. Structure the creature no longer carries is not
  re-created, and nothing the source did not mark frozen gains a `frozen` key.
  Without this, a later neat-core compaction or `--neutral-prune` run would
  treat the formerly frozen structure as eligible.
- **Follow-up probes and mirror axes identify a synapse by source, target and
  role (Issue #285).** An `IF` neuron fed twice by one source is now probed on
  the synapse that actually moved, and retiring one role's axis no longer
  retires the other's. Untyped synapses keep the `weight:<from>-><to>` axis
  name; typed ones read `weight:<from>-><to>[<type>]`.
- **Corpus weight-bench runs refuse oversized dimensions up front (Issue #266).**
  `run_manifest` checks every manifest dimension against the corpus creature's
  synapse count before building any problem, and names every dimension that
  does not fit (`manifest dimensions [40, 100] exceed the creature's 36
  synapses`). Previously the run spent every smaller dimension's arms first and
  then stopped at the first oversized one.
- **A PR whose base caught up to its earlier version bump is bumped again
  (Issue #286).** `scripts/bump-lamarck-version.sh` skipped whenever the branch
  held an earlier `chore: auto-increment versions for changed projects` commit.
  A PR that merged a base another PR had bumped to the same version then
  shipped changed crate sources under an unchanged version. The script now
  skips only when the version is ahead of base, and a base whose manifest
  version cannot be read fails with exit 2 rather than bumping on every run.
  The new cases in `scripts/test-bump-lamarck-version.sh` cover both.

- **The Rust jobs install their toolchain through a local action, so the Vibe
  Coder pre-push gate can replay their cargo checks (Issue #268).** The
  `ci.yml`'s `quality` job, `cargo-quality.yml` and the `family-sync` job now
  use `./.github/actions/rust-toolchain`, which wraps the same pinned
  `dtolnay/rust-toolchain` step with `rustfmt, clippy`. The gate read that
  step's commit-SHA ref as a toolchain and ran `cargo +29eef336… --version`,
  which exits 101 on a host without rustup, so every Rust change was refused
  before it could be pushed. CI still compiles with the toolchain
  `rust-toolchain.toml` pins; the other workflows keep their inline step.

- **The breaking-bump gate is green against neat-core 0.22.5 (PR #239).** Core
  `Develop` moved 0.17.0 -> 0.22.5 while this branch was open, so
  `scripts/check-neat-core-version.sh` failed on every PR in the repository.
  Reviewed: 0.18.0 / 0.19.0 (core #684, #685) change pruning and
  `compile_creature`, whose only public-surface change is the new
  `CreatureError::UnknownTargetUuid` variant; 0.19.1 is a `wasm-bench` dev
  dependency and 0.20.0 (core #689) touches only `scripts/runlib.sh`; 0.21.0
  (core #698, the Scan 20260911 milestone roll-up) reshapes `safe_zone` and
  `range` around a crate-private `squash_profile` table and changes no public
  item; 0.22.0 (core #703, Issue #688) adds `spliced_neurons` to
  `CleanupOutcome`, `PruneResult` and `PruneResponse`, a
  `CleanupOptions::splice_identity` field and the
  `MAX_NET_NEW_SYNAPSES_PER_SPLICE` constant; 0.22.1-0.22.5
  touch only `wasm-bench/Cargo.lock` and `scripts/runlib.sh`. Lamarck names
  none of those items and matches on no `CreatureError` variant, so no Lamarck
  code change is needed; `neat-core.expected-version` records 0.22.5 as
  handled, with `cargo clippy --workspace --all-targets --all-features` and
  `cargo test --workspace --all-features` clean against the sibling at 0.22.5.

- **Builds against neat-core 0.13.0 — `CompiledNetwork`'s fields went private
  (neat-core #625 / #633; GRQ #4724).** neat-core 0.12.0 made every
  `CompiledNetwork` field private behind borrow-only accessors (neat-core #625 /
  #633) and 0.13.0 followed the same day. Every GRQ host builds the Rust
  consumers from the sibling neat-core at head, so `rust_scorer` failed to
  compile fleet-wide within minutes and, with no fallback engine, the fleet
  stopped scoring ([GRQ
  #4724](https://github.com/stSoftwareAU/GRQ/issues/4724)). Lamarck was next in
  line: `focus.rs` read `num_neurons` and `propagate_layout.rs` read
  `activations` / `hint_values_buffer` directly. Those reads now go through
  `num_neurons()`, `activations()` and `hint_values()`;
  `neat-core.expected-version` acknowledges 0.13.0.

### Security

- **The secret scan's `.gitleaks.toml` now loads and runs the default rule set
  (Issue #266).** `gitleaks.yml` runs `gitleaks detect --source .` with no
  `--config`, so it reads this file. The old file held only an empty
  `[allowlist]` (`commits = []`), which gitleaks 8.30.1 refuses to load, and it
  had no `[extend]`, so no default rules were enabled. The file is now
  `[extend] useDefault = true` with no allowlist, so nothing is exempted;
  `gitleaks detect --config .gitleaks.toml` over this PR's commits reports no
  leaks.

- **`rustix` 1.1.4 → 1.1.6 for RUSTSEC-2026-0486 (Issue #266).** The dependency
  audit flagged 1.1.4; only `Cargo.lock` moves.

- **A push-based advisory channel now covers the cargo dependencies
  (Issue #215).** Every supply-chain gate here was pull-based — `cargo audit` on
  each PR and a weekly Monday cron, `rustsec/audit-check` on PRs, and
  `dependency-review` against the PR manifest — so an advisory published against
  a dependency already pinned in `Cargo.lock` went unseen for up to ~6 days: the
  lockfile does not change, only the RustSec database does. The new
  `.github/dependabot.yml` registers the cargo ecosystem, activating GitHub's
  native advisory feed, and `scripts/check-dependabot-config.sh` keeps that
  registration from being deleted or reduced to a stub GitHub would reject
  (config present, `version: 2`, a cargo entry with a directory and an accepted
  `schedule.interval`). It runs from `./quality.sh` and the CI **Project
  Validation** job; `scripts/test-check-dependabot-config.sh` pins the gate's own
  behaviour.

- **CI installs are pinned to an exact version (Issue #169).**
  `.github/workflows/markdown-lint.yml` installed `markdownlint-cli2` with no
  version, so the job ran whatever the registry served at that instant — a
  hijacked release would have executed on the runner with the workflow's
  `GITHUB_TOKEN` in scope, with no quarantine window (`uses:` SHA-pinning does
  not cover `run:` blocks). The install is now pinned to
  `markdownlint-cli2@0.23.2`, and the new
  `scripts/check-workflow-npm-pins.sh` gate fails any workflow that installs a
  package without an exact version, allowing a deliberate float only behind an
  in-source `# best-practice-ignore: BP-CI-INSTALL-PIN-…` comment. It runs from
  `./quality.sh` and the CI **Project Validation** job;
  `scripts/test-check-workflow-npm-pins.sh` pins the gate's own behaviour.

### Added

- **Creature-scale budgets, and an inventory of what actually moves with size
  (Issue #223).** The README described a production creature of ~2 511 inputs
  and ~1 590 hidden neurons as the design target, while the same champion has
  since been observed near 7 363 neurons and 49 000 synapses — so budgets
  calibrated at the older shape were quietly covering less and less of it. The
  new `lamarck/src/scale.rs` reads the supplied creature's dimensions
  (`CreatureScale`) and resolves the run's budgets from them
  (`ResolvedBudgets`); **every** run now journals both in the `runHeader` under
  `creature` and `budgets`, including the resolved Phase-G graft-replay budget,
  which previously read `null` whenever the default fraction was used. The new
  `--scale-budgets derived` arm derives the focus count and the structural
  residual limits from the creature's own width and the run's wall clock,
  sublinearly and bounded at both ends; `fixed` — the default — reproduces the
  pre-#223 literals exactly and is the arm `derived` is measured against.
  `docs/scale-sensitivity.md` inventories every scale-sensitive constant as
  dimensionless, measured or size-dependent, and records the paired benchmark:
  widening the shortlist from 0.65 % to 2.3 % of a 7 363-neuron creature's
  ranked sources costs 0.6 % more analysis time, because the scan is dominated
  by the per-record forward pass. The README's GRQ dimensions are now a dated
  historical example rather than a design target.

- **Transferable operator priors across runs (Issue #221).**
  Lamarck runs are deliberately short because the supplied champion goes stale,
  so every run re-discovered which mutation families are currently productive
  even though earlier journals already measured it. `--strategy-priors seed`
  now persists one decayed evidence row per strategy — trials, screen→promote
  conversions, accepts, full-corpus score gain and measured scorer cost — to a
  versioned `strategy-priors.json`, and uses it to initialise the next run's
  strategy ledger. Confidence is the product of an age half-life
  (`--strategy-priors-half-life-hours`, default 24h, zero past the 168h maximum
  age), a corpus-fingerprint match and a source-creature match, and the seeded
  mass is capped at 25 trials per arm, so the ordinary per-experiment decay
  hands the allocation back to the run's own evidence within a few experiments.
  The format carries no creature, mutation, focus neuron or scalar, so no
  historical candidate can be replayed; every candidate is still screened and
  scored as on a cold start, and the exploration floor is untouched. `off`
  stays the default and is the cold-start A/B arm
  (`scripts/run-strategy-priors-ab.sh`). `report` separates inherited from
  fresh evidence under `strategyAllocation.priors` and per-strategy
  `priorTrials` / `priorShare`. See `docs/strategy-priors.md`.

- **Bounded focus-neighbourhood expansion (Issue #222).**
  A focus the scorer keeps rewarding may be one neuron of a useful local
  subgraph, but the run treated every focus as an isolated scalar target and
  could reach the structure beside it only by drawing it independently. With
  `--focus-neighbourhood-neurons` set, a focus that has earned
  `--focus-neighbourhood-accepts` measured acceptances now derives a bounded
  region (`lamarck/src/neighbourhood.rs`) — itself and the neighbours reached
  along its highest-impact edges, with any neuron an accepted structural
  mutation recently grew taken first — and the ordinary generator proposes
  against each member in turn, sharing the same `--candidates` budget.
  `--focus-neighbourhood-edges` and `--focus-neighbourhood-radius` bound the
  edges the region spans and the hops it reaches; an edge into an input neuron
  is skipped rather than charged, so a focus fed by strong inputs cannot
  silently fail to expand. `--focus-neighbourhood-experiments` bounds how many
  experiments one root may steer per accept it earned — renewed by a further
  acceptance and by nothing else — and the root itself is still drawn by the
  ordinary focus policy every experiment, so random / control selection is
  untouched. Expansion changes only where the batch is aimed: every candidate
  faces the same screen and full-corpus gate, and carries a `neighbourhood`
  provenance link naming the root focus and the member it actually targeted.
  The journal records the region on the experiment, and `report` gains a
  `neighbourhood` bucket pricing the adjacent arm against the isolated one on
  wins and score gain per wall hour, plus `rootAccepts` against
  `adjacentAccepts` — whether an expanded experiment's follow-on wins landed on
  the original focus or beside it. The default is unchanged: with
  `--focus-neighbourhood-neurons 0` no region is derived and no field is
  written. See
  [Focus-neighbourhood expansion](README.md#focus-neighbourhood-expansion).

- **Per-strategy screen thresholds (Issue #220).**
  Lamarck screened every candidate family against one shared
  `--screen-promote-threshold`, but a weight nudge, a structural add and a
  backprop step do not share a relationship between sampled Δ and full-corpus
  Δ — so one gate over-buys full-corpus calls for the noisy families and drops
  the ones whose sample signal is weak but whose promoted precision is good.
  With `--screen-threshold-mode per-strategy`, each family's threshold is now
  scaled from its own journalled `(screen Δ, full Δ)` window
  (`lamarck/src/screen_thresholds.rs`): half the weakest winning screen Δ where
  the family has won, the median losing screen Δ — capped by half the weakest
  screen Δ it has ever *improved* on, because that loss sample only holds what
  the gate already promoted — where it has only ever wasted promote calls, and
  the **shared threshold unchanged** below eight paired observations. The multiplier is clamped to `[1/8, 8]` and applied to whatever
  the batch's own promote gate resolved, so it composes with the absolute and
  noise-aware gates rather than replacing either. Calibration never makes the
  screen authoritative: the full-corpus scorer remains the only acceptance gate.
  `--screen-control-rate` (default `0.02`, and required to be `> 0` under
  calibration) promotes that minimum share of **below-threshold** candidates
  anyway, drawn uniformly at random, so the false negatives a tightened
  threshold creates stay measurable — the limit `docs/screen-calibration.md`
  recorded as structural. Every candidate is journalled with the threshold and
  calibration model version it faced (`screenThresholds`), `report` gains
  per-strategy calibration rows (`screenCalibration.byStrategy`) and an offline
  `screenThresholdReplay` pricing the calibrated gate against the shared one on
  full-corpus calls saved and score improvement per wall hour, and
  `scripts/run-screen-threshold-ab.sh` scripts the paired production A/B. The
  default is unchanged: a `shared` run journals no calibration record, promotes
  no controls and gates exactly as before. See
  [`docs/screen-thresholds.md`](docs/screen-thresholds.md).

- **Bounded local follow-up search after an accept (Issue #219).**
  An accepted candidate identifies a local region and mutation family the
  authoritative scorer has just confirmed, but the run returned straight to the
  broad strategy mix and could only reach that neighbourhood again by chance.
  With `--followup-candidates` set, an accept now emits a bounded plan of
  neighbouring hypotheses (`lamarck/src/followup.rs`) — nearby weight scales
  around the winning move, alternate squashes for a neuron it grew, a partial
  back-off of the winning step — which the next experiment **adds** to its
  ordinary batch. `--followup-experiments` bounds how long the burst may run;
  the caps are hard, and the next accept replaces whatever is left. Probes are
  ordinary batch members: same screen, same full-corpus gate, and no path to an
  acceptance any other candidate does not take. They are deduplicated against
  the batch and the failed-candidate cache, dropped rather than clamped when a
  step would breach a hard bias/weight limit, and stamped with a `followUp`
  provenance link naming the parent winner. `report` gains a `followUp` bucket
  pricing the burst against the ordinary trials it ran beside —
  `followupGainPerWallHour` against `ordinaryGainPerWallHour`, with an accept
  credited to an arm only when every member of the winner came from it.
  Off by default (`--followup-candidates 0`), which is the arm the on-run is
  measured against.

- **Adaptive candidate-budget allocation by measured strategy return
  (Issue #218).** Nine candidate strategies shared the budget through fixed
  opening quotas and a round-robin fill, however each performed — the journal
  measured which strategy earned its cost, but nothing acted on it.
  `--strategy-allocation adaptive` (new module
  `lamarck/src/strategy_allocation.rs`) now allocates each strategy slots from
  its decayed measured return: accepted **full-corpus** score Δ (in multiples
  of `--min-improvement`, split evenly across a combo's members) plus a small
  screen→promote conversion credit, divided by the scorer seconds its own
  candidates caused — screen time shared across the batch, promote and combo
  time across what was promoted, all read from the experiment's own
  `scorerCalls`. `--strategy-allocation fixed` remains the default and the A/B
  arm it is measured against. Four guardrails stop it becoming a
  `structural_add` monoculture: a `--strategy-exploration-floor` (default
  `0.2`) reserved *before* value is consulted and spread evenly, its odd slots
  rotating to the least-tried arms so the guarantee holds at any budget; a UCB
  bonus priced against the pool's average measured cost, so it means the same
  thing on a nine-candidate test batch and a hundred-candidate production one,
  and is zero before anything has been tried (an unmeasured pool is split
  evenly); `--strategy-evidence-decay` (default `0.9`) plus an extra ×`0.25`
  whenever an accept replaces the incumbent the evidence was measured against,
  reaching the allocation and not merely the ledger because value is shrunk by
  a ten-scorer-second prior; and a generator that **holds back** an over-quota
  proposal rather than dropping it — admitted at the end, least-over-share
  first, if nothing fresher could fill the budget, so an allocation reorders a
  batch and never scores a short one. A strategy the allocation does not name is uncapped, not
  silenced. Slots and the value behind them are journalled per experiment as
  `strategyAllocation`, the header records the knobs, and `report` gains a
  `strategyAllocation` bucket — allocated slots, trials, promotions, accepts,
  score gain, cost and estimated value per strategy — emitted for fixed and
  adaptive journals alike so the two arms are read off the same numbers.
  `scripts/run-strategy-allocation-ab.sh` /
  `scripts/summarise-strategy-allocation.sh` run and fold the paired production
  A/B on score improvement per wall hour; that A/B is **not yet run**, which
  `docs/strategy-allocation.md` states and
  `lamarck/tests/strategy_allocation_doc.rs` enforces.

- **Mirrored (antithetic) sampling for signed perturbations (Issue #203).**
  A weight nudge or bias shift was scored only in the direction the strategy
  guessed, so half of every local slope went unmeasured and the estimate
  carried the full noise of a single unpaired draw — at effect sizes around
  `1e-04` that is the difference between finding a win and discarding it.
  Following Salimans et al. 2017, every candidate that moves exactly one scalar
  now enters the batch beside its `−δ` twin (`lamarck/src/mirror.rs`), so both
  halves are priced by **one** scorer call against identical records.
  Structural candidates have no meaningful negation and are never mirrored, and
  a twin the hard bias/weight limit would clamp is not emitted at all. Both
  halves carry a `mirror` provenance entry (`axis`, signed `delta`, `role`); a
  pair that loses in **both** directions is journalled as a
  `mirrorAxisFailures` axis-level failure and the generator stops leading with
  that axis until an accept moves the incumbent — while still admitting a
  held-back proposal rather than leaving a batch slot empty. `report` gains a
  `mirror` bucket whose `mirrorWinRate` states how often the twin won a batch
  its original lost. On by default; `--no-mirrored-sampling` is the A/B arm.
  `lamarck/tests/mirrored_sampling.rs` drives a real run and reads the journal
  back for each of those claims.

- **README cites the literature the project is named after (Issue #202).** The
  README made the Lamarck joke without the citation, so a reader had no way to
  learn that Lamarckian inheritance is a named forty-year-old research
  programme with a known cost. A new **Where this sits in the literature**
  section places each strand of the design — Lamarckian vs Baldwinian learning
  (Hinton & Nowlan 1987; Whitley, Gordon & Mathias 1994), memetic algorithms
  (Moscato 1989; Ong & Keane 2004; Krasnogor & Smith 2005),
  backpropagation-informed variants (Such et al. 2017; Salimans et al. 2017),
  EDAs (Larrañaga & Lozano 2002; Pelikan et al. 1999) and surrogate-assisted
  EAs (Jin 2011) — and states the Whitley finding explicitly: Lamarckian
  write-back converges faster but sheds diversity sooner. Lamarck is on the
  Lamarckian side, so premature convergence around a single incumbent is named
  as our exposure, together with the counterweights already in the generator.
  `lamarck/tests/literature_citations.rs` pins the section, its citations and
  the giraffe.

- **TypeScript basic-validity gate (Issue #167).** CI never type-checked the
  repository's TypeScript helper scripts, so a syntax or type error in
  `scripts/generate_backprop_parity_fixtures.ts` could land on `Develop`
  unnoticed. New `scripts/typescript-check.sh` runs `deno check` over every
  `.ts` source (skipping `target/`, `node_modules/` and `.git/`) and fails
  loudly when Deno is absent instead of reporting a vacuous pass. It runs from
  `./quality.sh` and from the new **TypeScript Validity** CI job, which is
  gated by the **CI Required Checks** aggregator.
  `scripts/test-typescript-check.sh` pins the gate's own behaviour — broken
  sources fail, valid sources pass.

### Fixed

- **fmt + clippy no longer run twice on Develop / milestone PRs (Issue #213).**
  `.github/workflows/cargo-quality.yml` exists to cover the feature-branch PRs
  `ci.yml` skips, but its `branches: ["**"]` filter is a genuine wildcard that
  also re-matched `Develop` and `milestone/**` — the branches `ci.yml`'s
  `quality` job already gates — so the majority of PRs here ran the same
  `cargo fmt --all -- --check` and a near-identical clippy lint twice for zero
  extra coverage. The trigger is now
  `branches-ignore: [Develop, "milestone/**"]`; `ci.yml` stays the
  authoritative gate on that path (it feeds `ci-required`). The new
  `scripts/check-cargo-quality-overlap.sh` reads both workflows' own
  `pull_request` filters and fails if they overlap again — or if the exclusion
  is widened until no feature branch is covered at all. It runs from
  `./quality.sh` and the CI **Project Validation** job;
  `scripts/test-check-cargo-quality-overlap.sh` pins the gate's own behaviour.

- **Memetic pruning is now neat-core's, so it cannot drift from rule 31
  (Issue #199).** `lamarck/src/memetic.rs` re-derived rule 31's resolution
  vocabulary, but it could only reproduce the derivable half: a neuron
  declaring no `id` still has one — the deterministic hash of its uuid folded
  into `[1_000_000, 2_000_000_000)` — and that hash lives in neat-core. Lamarck
  therefore treated every numeric key in that range as *unverifiable*, neither
  pruning nor refusing it, which left the Issue #197 silent-candidate-loss
  reachable for a memetic keyed by a derived id. `prune_memetic` and
  `assert_memetic_resolves` now delegate to neat-core 0.10.5's
  `CreatureExport::prune_memetic` / `MemeticExport::prune_to`, which sit beside
  rule 31, so such a key is resolved exactly: kept when it names a neuron,
  pruned and refused when it names nothing. `StructureIndex` and `KeyTarget`
  are gone; `neat-core.expected-version` records 0.10.5.

- **Check-in writes no longer re-stamp the input creature's `uuid` onto a
  restructured incumbent (Issue #196).** The creature-level `uuid` is a v5
  content hash over the neurons and synapses, but `creature_value_with_meta`
  re-attached the uuid read once off the input file to every check-in document
  — `best.json`, `winners/winner-NNNN.json` and the scorer-facing
  `candidates-exp-N/baseline.json` — long after growth, grafts and weight edits
  had changed the content it describes. NEAT-AI's `makeUUID` short-circuits on
  a present uuid so the stale value was never recomputed, and `Fitness`
  deduplicates its evaluation queue by uuid, so a restructured creature could be
  handed its parent's score without ever being evaluated. Lamarck now writes no
  creature-level `uuid` at all and lets the consumer derive it from the content
  it actually received, matching every other write path in the crate.
  Creature `tags`, `neurons[].tags` and per-neuron `uuid` are untouched
  (Issue #187).

- **Every source-changing PR gets a version bump, milestone PRs included
  (Issue #190).** `.github/workflows/version-increment.yml` fired only on PRs
  into `Develop` and always diffed against `origin/Develop`, so milestone
  sub-issue PRs — which merge into `milestone/<slug>` and never touch Develop
  — shipped source changes under an unchanged `neat_ai_lamarck` version, and
  remote `runlib`-style installs kept serving the stale binary. The workflow
  now also runs on `milestone/**` and compares against the branch the PR
  actually targets (`github.event.pull_request.base.ref`), so the second and
  later sub-issue PRs on a milestone branch no longer read "already ahead of
  base" and skip the bump. The base-branch fetch fails loudly instead of
  swallowing the error behind `|| true`.
  `scripts/check-version-increment-workflow.sh` gates both rules;
  `scripts/test-check-version-increment-workflow.sh` and
  `scripts/test-bump-lamarck-version.sh` pin the validator's and the bump
  script's own behaviour.

- **Lamarck builds again against neat-core 0.9.9 (Issue #190).** neat-core
  0.9.9 added `NeuronExport::id` and `CreatureExport::memetic` (its Issue
  #559), and because Lamarck builds both types with struct literals every
  target stopped compiling — `cargo clippy` and `./quality.sh` failed on
  `E0063: missing field` before any check could run, so no PR could go green.
  Neurons Lamarck grows (`structural`, `grafts`) are identified by `uuid` and
  now set `id: None`, which serialises away entirely; merging a variant's
  neuron onto the base (`combos`) is a faithful copy and carries the variant's
  `id` through instead of dropping it.

- **Per-neuron tags survive the check-in write (Issue #187).** `best.json`,
  the `winners/` copies and the scorer-facing batch baseline were rebuilt from
  `neat_core::CreatureExport`, which carries no `NeuronExport.tags`, so a
  source creature's per-neuron `discovered` / `discovery-comment` /
  `intelligentDesign` provenance was silently dropped — a GRQ-sampler creature
  with two tagged neurons came back out of Lamarck with none. `CreatureMeta`
  now keeps `neurons[].tags` keyed by neuron `uuid` (never by position, since
  growth inserts and reorders neurons) and `serialize_creature_with_meta` /
  `…_compact` re-attach them on every write; a neuron the source never tagged
  gains no `tags` key. Neurons **Lamarck itself grows** — a `structural_add` /
  `structural_add_neuron` accept, or a Phase-G graft replay — are stamped with
  their own `lamarck` origin tag naming the strategy, the focus neuron and the
  experiment (`🦒 Lamarck · grown by 🧩 structural_add_neuron · 🎯 o1 · exp 42`),
  while inherited neurons are never restamped.

- **`docs/promote-gate.md` links the measured scorer costs instead of
  restating them (Issue #183).** *The two gates* priced the full-corpus call at
  "~11 s per creature against ~1 s at 5%" and its Mermaid diagram labelled the
  full-corpus node `~11 s/creature` — both pre-#112 figures, roughly double the
  452 ms screen and 5 490 ms promote marginal costs `docs/scorer-call-cost.md`
  measured on 2026-08-12. The inline figures are gone and the section points at
  that document, as #172 did for the README's Phase 5. The same "no timing the
  measurement contradicts" check now guards this section from
  `lamarck/tests/promote_gate_doc.rs`, sharing its Result-table parsing with
  `lamarck/tests/readme_scorer_cost_consistency.rs` through the new
  `lamarck/tests/common/mod.rs`.

- **Phase 5 links the measured scorer costs instead of restating them (Issue
  #172).** The README's screen step quoted "≈0.7–1s/creature on GRQ against
  ≈11s full", written in #76 before the #112 fixed/marginal decomposition
  existed — roughly double the 452 ms screen and 5 490 ms promote marginal
  costs that `docs/scorer-call-cost.md` measured on 2026-08-12 and that the
  README itself cites further down the page. The inline figures are gone and
  the step points at that document, the source of truth for both phases. New
  `lamarck/tests/readme_scorer_cost_consistency.rs` re-derives the per-phase
  fits from that document's own Result table and fails if Phase 5 drops the
  link or states any timing the measurement does not support — whichever side
  drifts next.

- **`docs/architecture.md` is a pointer instead of a rival architecture doc
  (Issue #173).** Its *Responsibilities*, *Iteration lifecycle* and *Locked
  contracts* sections restated — thinner, undiagrammed and linked from nowhere
  — what the README's *Related repositories*, *How a run works* and *Safety
  invariants* already own, so the two copies drifted with nothing to catch it.
  The two notes that lived only there (generic code may migrate to NEAT-AI-core
  once its interfaces stabilise; Lamarck must not duplicate the scorer's
  authority) and the design-bias framing are folded into the README, the file
  is now a one-paragraph pointer, and the README's *Repository layout* links
  it. New `lamarck/tests/architecture_pointer.rs` fails if the pointer regrows
  sections, loses its README link, if the folded notes disappear, or if any
  top-level `docs/*.md` becomes orphaned again.

- **Archived PR summary 86's diagram screenshots resolve again (Issue #137).**
  `docs/archive/pr-summaries/pr-summary-86.md` embedded the light/dark Mermaid
  renderings with repo-root paths (`docs/evidence/…`), which resolve against
  the summary's own directory and so pointed at a non-existent
  `docs/archive/pr-summaries/docs/evidence/…`; both are now `../../evidence/…`.
  New `lamarck/tests/docs_link_targets.rs` walks every markdown file in the
  repo and fails on any relative link or image target that does not resolve
  from its own file.

- **The synthetic bench fixture is defined once instead of six times (Issue
  #138).** `creature_json()` was copy-pasted into six example benches,
  `write_sample()` into five and the in-process `LocalMseScorer` into two, so a
  change to the measured creature or to the deterministic xorshift corpus had
  to land identically on every copy or the arms compared in
  `docs/followup-economics.md`, `docs/baseline-reuse.md` and the README's
  thread-scaling table would silently stop being comparable. All three now live
  in `lamarck/examples/support/mod.rs`, which each bench pulls in with
  `mod support;`. New `lamarck/tests/bench_support.rs` pins the fixture's
  output — the creature shape and the corpus bytes — so drift fails a test
  rather than the numbers.

- **`CONTRIBUTING.md` no longer maintains the build/gate instructions a second
  time (Issue #136).** The sibling-clone layout, prerequisites, `./quality.sh`
  gate, cargo profiles and the Auto Format / Version Increment workflow
  descriptions lived in both `CONTRIBUTING.md` and the README's *Build and
  quality gate* section, with nothing keeping the two in step. The README is
  now the single copy — it absorbed the `neat-core` path-dependency resolution
  and the prerequisites list — and `CONTRIBUTING.md` links into it, keeping
  only the contributor-specific version-bump and CHANGELOG habits. New
  `lamarck/tests/contributing_contract.rs` fails on any restated prose, shared
  fenced block, README-owned build fact or dangling README anchor.
- **`input < 1` / `output < 1` creatures are refused on load and on write
  (Issue #165).** The top-level `input` / `output` integers are the observation
  width and cannot be re-derived — `neurons` lists only non-input neurons — so
  an `input: 0` creature used to reach `TrainingDataConfig::new(input, output)`
  and mis-frame the corpus silently. New `lamarck/src/width.rs`:
  `load_creature` (parse + reject with the NEAT-AI TS `CreatureValidate.ts`
  wording, "Must have at least one input neurons was: 0") guards every load
  path — the run loads the source before it creates the output directory, so
  a rejected creature writes nothing, and the CLI exits non-zero — and the
  accepted-winner reload asserts the width is unchanged; every write path
  (`best.json` / `winners/` check-in documents, scorer batch files, combo and
  graft work dirs, accept-verify and Phase-0 baselines) asserts the written
  creature carries the source's `>= 1` width. Local guard, independent of
  NEAT-AI-core#550. Regression tests in `width.rs`, `tags.rs`,
  `candidates.rs`, `run.rs` and `lamarck/tests/creature_width.rs`.
- **README repository-layout tree omitted five `lamarck/src/` modules (Issue
  #133).** `baseline.rs`, `cancel.rs`, `chunks.rs`, `memo.rs` and
  `promote_gate.rs` were in the tree on disk — and three of them already cited
  in the README prose — but missing from the layout map, which listed 21 of 26
  source files with no elision marker. The five files are in the tree with the
  same one-line comments as their neighbours; `docs/` is explicitly elided
  (`…`) so archive / evidence / brand files cannot rot the map file-by-file.
  `lamarck/tests/readme_contract.rs` now fails if a new `lamarck/src/*.rs`
  file or source subdirectory is absent from the layout section, or if the
  `docs/` branch lists files without listing every top-level `docs/*.md`
  and also omits the elision marker.

### Changed

- **One helper journals every scorer-batch failure (Issue #139).** Screen,
  promote and the legacy full-corpus path encoded the same
  increment/warn/dampen/journal/cleanup/abort sequence, including a ~35-field
  rejected `ExperimentRecord`. A new journal field had to be copied onto all
  three (and the screen-empty write). `ExperimentRecord::unaccepted` defaults
  the rejected outcome fields; `handle_scorer_failure` is the one policy call.
  Accept-verification failures stay on their own path — they do not journal a
  rejected experiment.

- **`--failed-cache` stays off by default after the #158 45-minute pair.**
  Seed 1 at production knobs (`2700` s, same GRQ creature and corpus as #8)
  recorded **2 accepts on both arms** and the same full-corpus Δ
  (`+3.610e-6`). Treatment `scoreImprovementPerWallHour` was 4.878e-6 vs
  control 4.899e-6 — a null on the primary gate. Secondary evidence stayed
  healthy (19.5% hit rate, ≈502 s estimated savings vs 3 s spend, peak
  ≈1.3 MiB, guardrail silent). Seeds 2–3 were aborted when a GRQ sampler
  took the shared scorer. Write-up:
  [`docs/failed-candidate-cache-economics.md`](docs/failed-candidate-cache-economics.md).

- **Disambiguate the two #75-era follow-up campaigns (Issue #132).** The
  scripted #75 write-up (`docs/followup-economics.md`, seeds 11 / 21 / 31) and
  the local calibration journals (`~/.lamarck-followup-75`, mostly seed 1)
  mined by screen-calibration / promote-gate are named and scoped separately,
  so “unrun” / “seven #75 arms” / README #98 no longer contradict each other.

- **Refuse `neat_ai_lamarck` version downgrades vs Develop (Issue #152).** A PR
  whose `lamarck/Cargo.toml` version is strictly behind `origin/Develop` fails
  CI instead of being treated as “already bumped”. Equal versions may still
  auto-patch-bump; ahead versions skip. Covered by
  `scripts/check-lamarck-version-order.sh` and a WHAT test.

- **Rust build profiles follow the fleet split (Issue #153 /
  [VibeCoding#4159](https://github.com/stSoftwareAU/VibeCoding/issues/4159)).**
  Dev keeps `opt-level = 0` / incremental and now uses
  `debug = "line-tables-only"` so rebuilds stay fast while panics still print
  file:line. Release is workspace-wide `opt-level = 3`, `lto = "fat"`,
  `codegen-units = 1` (no longer scoped only to `neat_ai_lamarck`), and
  `.cargo/config.toml` adds `-C target-cpu=native` for host-built binaries
  (not wasm32; an exported `RUSTFLAGS` still replaces config flags, as CI
  and `./quality.sh` rely on).

- **The default candidate batch is duplicate-free (Issue #119).** Duplicate
  rejection — the structural fingerprint that normalises a grown neuron's
  random UUID away — ran only on the opt-in `--scale-candidate-quotas` path, so
  a default batch of 27 on the production creature carried just **22 distinct**
  hypotheses: five creatures per experiment were screened, and sometimes
  promoted, twice. It now runs on every batch, and a rejected proposal passes
  its slot to the next strategy rather than shrinking the batch: the
  round-robin fill's `8 x 3` budget counts candidates that *joined* the batch
  instead of attempts made. On the production-shaped creature
  (`cargo run --release --example candidate_quota_bench`) `--candidates 29` now
  yields **29 candidates, all distinct** (was 27 / 22 distinct), and the ceiling
  above it is 33 distinct (was 27 / 22). Priced with the screen fit in
  `docs/scorer-call-cost.md`, that is +2 screened creatures for +7 distinct
  hypotheses — **1.00 s → 0.79 s of screen time per distinct hypothesis
  (-21%)** — for 2 ms more generation per experiment. See
  `docs/followup-economics.md` Arm 5.

- **Self-tune `--baseline-drift-epsilon` (and stop canarying when reuse is
  off).** The old fixed `1e-9` assumed successive full-corpus scores of an
  unchanged creature were bit-identical. Directory-mode scoring re-associates
  `f32` activations across parallel / SIMD partitions; GRQ-10 observed
  `|Δ| ≈ 2.1e-8` and aborted a healthy run — even though
  `--baseline-reverify-interval` stayed at the default `0`. Two fixes, both
  owned by Lamarck (no GRQ tuning knobs): (1) with reuse off, do not retain a
  cross-promote drift canary — every promote already scores the incumbent in
  the same batch; (2) when reuse is enabled and the flag is omitted, auto-tune
  from corpus size and Phase-0 error
  (`ε_f32 · error · log₂(N) · headroom`, clamped to `[1e-6, 1e-3]`). Accept
  safety remains the paired re-score path, not this epsilon.

- **Scorer-facing batch files are compact, and promote directories are
  hard-linked (Issue #114).** `write_candidate_batch` writes `baseline.json` and
  every `candidate-NNN.json` without pretty-printing — `rust_scorer` is their
  only reader — and `write_promote_batch` presents the promoted files as hard
  links into the screen directory instead of copying them, falling back to a
  copy when the link cannot be made (existing destination, different filesystem,
  no link support). A missing source still fails loudly. Human-facing artefacts
  are untouched: `best.json` and `winners/` stay pretty. Measured on a
  production-shaped batch (baseline + 29 candidates, 2511 inputs, 23 479
  synapses): **87.0 MB → 61.1 MB written per experiment (-29.8%)**, ≈25 ms less
  serialisation and ≈15 ms less scorer-side read-plus-parse, plus 8.1 MB of
  promote copies no longer written. The wall-clock effect is **well under 0.2%
  of a 36–65 s experiment** — far below the 1%–4% the issue projected, and
  recorded as a null timing result in
  [`docs/compact-batch-io.md`](docs/compact-batch-io.md) rather than dressed up.

### Added

- **Failed-candidate cache, still off by default (Issues #88–#94 / #69).**
  `--failed-cache` skips candidates a previous experiment already scored as
  failures and backfills the batch; a snapshot and journal rebuild survive
  across runs; a rolling-window ledger stands the cache down when spend beats
  savings (#92). Repeated merges from Develop had dropped the config / journal
  / run-loop wiring while leaving the `failed_cache` module in tree — this
  restores it on the current experiment loop. Issue #94's practical production
  pair (seed 1, 600 s, same GRQ creature and corpus as #8) was **underpowered
  on the primary gate** (0 accepts on both arms, opening scores paired at
  `0.35175391064496747`) so **`--failed-cache` does not flip to on-by-default**.
  Secondary evidence on the priced treatment arm: 16.4% hit rate, ≈156 s of
  estimated redundant scoring avoided vs 0.7 s spend, peak footprint ≪ 25 MiB,
  rebuild from a 75-experiment journal in 1 ms, guardrail silent. Follow-up:
  [#158](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/158). Write-up:
  [`docs/failed-candidate-cache-economics.md`](docs/failed-candidate-cache-economics.md).

- **An opt-in noise-aware promote gate (Issue #111).**
  `--screen-promote-gate noise-aware` prices each screened batch's own spread
  before deciding what earns an ~11 s full-corpus score: it promotes on
  `Δ > max(k · σ̂, --screen-promote-threshold)`, with `k` set by
  `--screen-promote-sigma-k` (default `3`) and σ̂ the lower quartile of the
  batch's absolute screen deltas rescaled from a half-normal — a low quantile
  because a candidate batch is bimodal, so the standard deviation and the MAD
  measure proposal dispersion rather than the screen's resolution floor. Taking
  the `max` with the existing threshold means the gate can only ever promote a
  **subset** of what the absolute gate promotes; acceptance is untouched and
  stays on the full corpus at `--min-improvement`. A degenerate batch (fewer
  than four candidates, a non-finite delta, a zero lower quartile) yields no
  estimate and falls back to the absolute floor instead of dividing by zero or
  promoting everything. **The default is unchanged** — `absolute` is the
  pre-#111 run, pinned by tests. The gate and its `k` are recorded in the
  journal `runHeader` (`screenPromoteGate` / `screenPromoteSigmaK`) and each
  experiment records its tier admissions (`screenTiers`: gate, screened,
  promoted, threshold, σ̂). `report` gains a `promoteGateReplay` bucket that
  replays the gate offline over any journal, so it can be priced — and its
  effect on the accepts actually earned checked — without box time. Replayed
  over the journals in hand (6805 screened candidates, 244 promotions, **2**
  accepts): **161 of 244 promotions avoided (66%) with both accepts kept**, at
  every `k` from 1 to 5, asserted as a hard `cargo test` failure in
  `lamarck/tests/promote_gate_replay.rs`. Written up with its limits in
  `docs/promote-gate.md`, reproducible via `scripts/summarise-promote-gate.sh`
  and the `promote-gate` arm of `scripts/run-followup-economics.sh`.

- **`report` measures the screen against the full corpus (Issue #110).** A new
  `screenCalibration` section pairs every candidate that carries **both** a
  `screenScores` and a `scores` entry into a (screen Δ, full Δ) point and
  reports the Spearman rank correlation, the promote gate's precision, the
  full-corpus spread of what it promoted, the screen's empirical noise floor,
  the subsample-versus-corpus baseline gap and the screen Δ of every accepted
  candidate. Only the intersection of the two stem sets is paired — the
  remainder is counted (`screenOnlyCandidates` / `fullOnlyCandidates`), never
  dropped — `baseline` is excluded from both sides, a journal with no screen
  phase reports `screenEnabled: false` instead of a fabricated correlation, and
  a score map missing its `baseline` anchor fails loudly. `distinctPairs` and
  `spearmanDistinct` expose repeated proposals so a sample size cannot be
  overstated. Measured over the journals in hand (222 experiments, 6805 screened
  candidates, 244 promotions, 136 distinct points, **2** accepts): rank
  correlation **-0.55**, promote precision **15.2%**, and a `1e-6` threshold
  sitting at ~1σ of the screen's own noise — written up with its limits in
  `docs/screen-calibration.md`, reproducible via
  `scripts/summarise-screen-calibration.sh`. No default flag changes; the
  promote gate itself is issue #111.

- **The candidate generator's per-phase quotas can scale with the budget (Issue
  #108).** `--scale-candidate-quotas` keeps generating after the fixed opening
  quotas are spent, sweeping the ranked-source × weight-scale and
  ranked-source × squash grids a slice of every strategy family per round, so
  `--candidates N` binds until the generator is genuinely exhausted instead of
  topping out at ~29. Duplicate proposals are rejected rather than counted, and
  each batch reports whether the **budget**, the **fixed quota ceiling** or
  genuine **exhaustion** bound it — logged per experiment and journalled as
  `candidatesRequested` / `batchLimit`, with `report` summarising the achieved
  size in a `candidateBatch` bucket. On a production-shaped creature (2511
  inputs) the budget now binds at every count measured up to 240, at ~0.08 ms
  per candidate (`cargo run --release --example candidate_quota_bench`); the
  fixed quotas stopped at 27, of which only 22 were distinct — the duplicates
  are gone from the default path too under #119 above. The flag is
  **opt-in**: no default changes until the paired `candidate-quotas` arm of
  `scripts/run-followup-economics.sh` prices a bigger batch in promote-scores
  per scorer-minute — see `docs/followup-economics.md` Arm 5.

- **The per-experiment analysis scans fold record chunks across cores (Issue
  #107).** Both scans are read-only reductions, so they now run on
  `--analysis-threads` workers (default `4`, `0` aborts the run). Determinism
  comes from the partition rather than the schedule: the sample is cut into
  fixed 2048-record chunks — a function of the sample alone, never of the thread
  count or the host — and the per-chunk partials are merged in ascending chunk
  order, so 1, 2 and 8 threads produce **bit-identical** accumulators and
  `--seed` replay is unaffected. Every RNG draw (`select_sparse`) stays on the
  calling thread, ahead of the parallel region, and a creature that is not
  `forwardOnly` is folded as a single chunk because its activations carry state
  between records. Measured on the 10-core M4 host at production sample shape:
  the analysis phase is **1.9× faster at 2 threads, 3.1× at the default 4 and
  4.1× at 8** (`cargo run --release --example analysis_threads_bench`). The
  thread count in force is recorded in the journal `runHeader` as
  `analysisThreads`.

- **The three exclusive-box economics arms are wired up (Issue #96).**
  `scripts/run-followup-economics.sh` gains an `output-neuron` arm (pins
  `--focus-neuron output-0`, the slice `--focus-policy high-error` cannot reach
  on a fine-tuned creature) and a `backprop-cap` arm (a cap ladder on one seed).
  Neither is in the default arm set: like `multi-seed` they need the production
  creature and exclusive use of the scorer. The cap arm needed a knob that did
  not exist — `--backprop-max-bias-adjustment-scale` overrides
  `BackpropConfig::maximum_bias_adjustment_scale` (default `10`), mirroring
  `--backprop-learning-rate`: non-positive or non-finite aborts the run rather
  than silently reverting to the default, and the cap in force is recorded in
  the journal `runHeader` so an arm is identifiable from its journal alone. The
  measurements themselves remain unrun — they need ~4.5 hours of exclusive time
  on the production box.

- **The #8 baseline's follow-up economics experiments were run (Issue #75).**
  `docs/followup-economics.md` records 118 further experiments across three
  arms: an output-focus slice, a backprop step A/B and a batch-size A/B.
  `--backprop-learning-rate` is a new validated CLI knob (non-positive or
  non-finite aborts the run rather than silently reverting to `0.01`) and is
  recorded in the journal `runHeader`. `scripts/run-followup-economics.sh`
  drives the arms one at a time and `scripts/summarise-followup-economics.sh`
  turns their reports into the document's tables. **No strategy is disabled**;
  two findings explain why `backprop` and larger batches never paid: the
  backprop bias step saturates `maximum_bias_adjustment_scale` at any learning
  rate, and candidate generation has a fixed per-phase ceiling (~29 on the GRQ
  creature) so `--candidates` above it buys nothing.

- **Combo and graft wins are attributed to a strategy (Issue #74).** An
  acceptance now journals `comboMemberIndices` — the candidate indices behind
  the winner — so `report` can credit a merged `combo-NNN-kM` win to *every*
  member strategy instead of dropping it. Each `strategies[]` row carries the
  subset earned in a merge as `comboWins`, and a pre-#74 combo win (which names
  no members) is counted in `comboAcceptancesUnattributed` rather than silently
  ignored. Phase-G replay writes its own `graftReplay` journal line — grafts
  applied, baseline/after score, Δ, elapsed, scorer counters and any
  `replayError` — which `report` surfaces as a `graftReplay` bucket (`null` for
  journals without one), so a graft accept with no candidate stem is no longer
  invisible.

- **`--max-experiments` and graceful cancellation (Issue #72).** The loop now
  stops on the first of four rules instead of two: the wall-clock timeout, the
  new `--max-experiments N` cap (recorded in the journal `runHeader` as
  `maxExperiments`), `SIGINT`/`SIGTERM`, or three consecutive scorer failures.
  The signal handler only sets an `AtomicBool`; the loop polls it before the
  next experiment and again before the expensive scoring phase, so a signal
  during analysis abandons the in-flight experiment without leaving a
  `candidates-exp-N/` directory behind, and either way `best.json` is still
  re-stamped with the run-summary tag before the process exits `0`. A second
  signal force-quits with exit code `130`. `RunResult` carries the
  `stopReason`, which the run summary prints as `stopped on:`.

- **The focus neuron's structure, statistics and blame are journalled (Issue
  #70).** Every experiment record now carries an optional `focusStats` object —
  the focus scan the loop already computed: squash and incoming-connection
  count, pre/post activation statistics (mean, variance, min/max, near-zero and
  saturation fractions, records scanned), output residuals and the backprop
  blame attached to the focus. `report` aggregates it into `all` / `accepted` /
  `rejected` buckets (mean incoming count, saturation and near-zero fractions,
  post-activation variance, mean |blame| and per-squash counts), and the run
  summary prints the same split, so experimental questions 4 (are
  saturated/dead neurons good targets?) and 6 (does propagated blame predict a
  successful direction?) survive the process exiting. Journals written before
  the field omit it and report `focusStats: null`.

- **Distribution shape in `observations.statistics`, with a consumer (Issue
  #73).** Every input and target column now carries population `skewness` and
  `excessKurtosis`, computed in the same streaming pass (the Welford accumulator
  gained third/fourth central moments); a constant column reports `0` rather
  than `NaN`. The new `stats_skew_bias` candidate strategy consumes them: for an
  output focus whose target has `|skewness| ≥ 0.25`, it steps the bias a quarter
  of the way from the target's mean towards its median — the hypothesis that a
  squared-error fit centres on the wrong statistic under a skewed target —
  damped by the target's excess kurtosis and skipped when the neuron is
  saturated. `ALGORITHM_VERSION` is `1.1.0`, so a pre-existing cache is rejected
  as stale and regenerated. Covariances are **not** stored: they are exactly
  `r · σ_a · σ_b` from fields already written, and the new
  `ObservationsStatistics::input_covariance` /
  `input_target_covariance` accessors derive them on demand instead of
  duplicating them on disk.

- **Effective seed and run configuration are journalled (Issue #71).** When
  `--seed` is omitted Lamarck now draws an explicit `u64` seed, logs it
  (`replay this run with --seed …`) and uses it for both the main and
  per-experiment backprop RNGs, so an unseeded run is replayable. Every run
  writes a one-off `runHeader` line to `experiments.jsonl` carrying the effective
  seed, its source (`supplied` / `drawn`), the Lamarck version and the run knobs
  (candidate count, minimum improvement, screen rate/threshold, focus policy and
  pinned neuron, stats mode and quick sample size, `structuralOnly`, grafts path,
  creature and training-data paths). Experiment records now carry the effective
  seed instead of `null`. `report` skips the header line.

### Fixed

- **`report` anchored the opening baseline on a 5% screen sample (Issue #84).**
  An experiment whose candidate batch screened empty journals the subsample
  baseline, not a full-corpus score. With `--skip-phase0` that sampled number
  became `openingBaselineScore`, so `totalScoreImprovement` subtracted two
  different quantities and could report a negative total for a run that only
  ever accepted improvements (the `batch-020` arm reported `-4.473e-04` against
  two accepts of `+1.322e-6` and `+1.724e-6`). `openingBaselineScore` is now the
  `scores.baseline` of the first experiment that actually promoted — the score
  Phase-0 measures when it runs, since the incumbent cannot change before the
  first acceptance — and it, `totalScoreImprovement` and
  `relativeScoreImprovement` are `null` until such a full-corpus score exists.

- **README read as a project plan rather than the built system (Issue #40).**
  Rewritten in the present tense against the code: status section, full CLI flag
  tables (including the previously undocumented `--preserve-losers`,
  `--screen-promote-threshold`, `--grafts-path` and
  `--graft-replay-budget-seconds`), Phase-G graft memory, the eight candidate
  strategies with their journal tags, combo scoring, the journal fields actually
  written, and the real outputs. Gaps between the old spec and the code are now
  an **Outstanding work** table pointing at Issues #39, #69, #70-#75. New
  `lamarck/tests/readme_contract.rs` fails the build if README and `--help`
  drift apart again.

- **README input list called the scorer optional (Issue #37).** The scorer
  binary is mandatory — only the `--scorer` path override has a default
  (`rust_scorer` on `PATH`). The **Inputs** section now separates required
  positionals, required-but-defaulted settings (scorer, output directory,
  candidates, timeout, minimum improvement) and genuinely optional ones (seed,
  mutation-strategy flags), with each flag name and default matching `--help`.

- **Combo dampen / graft follow-ups after #63.** Scale by how many combo members
  contribute new synapses to a target (not raw new-edge count), so a multi-edge
  single candidate is not self-dampened when merged with an unrelated improver.
  Combo accepts record each structural member's solo-sized graft weights, not
  the dampened merge (`0.1.2`).

### Changed

- **README core-principle diagram is a Mermaid flowchart (Issue #86).** The
  mutate → screen → promote loop was a plain ASCII `text` block; it now renders
  as a colour-coded Mermaid flowchart (candidate sources, scoring stages and
  outcomes each get their own `classDef`), matching the README's other
  diagrams. Same steps and branches — nothing was dropped in the conversion.

- **Run-level `lamarck` check-in tag (Issue #35).** The creature tag used by GRQ
  check-in now summarises the whole run (`N accepts / M exps`, last strategy /
  focus, and `score: <%.6g> improved by <%.3g>` vs opening) instead of only the
  last accept’s micro-step. Score appears once at 6 significant figures so GRQ
  can take the tag as the commit subject without appending another score clause.
  Final `best.json` is restamped with the full experiment count at loop exit.

### Added

- **CI auto-increments `lamarck/Cargo.toml` patch on src PRs.** Matches the
  GRQ-taxation / `runlib.sh` contract so remote hosts rebuild when the crate
  version changes without relying on a manual bump every time.
- **Smart combo dampening (Issue #63).** After screened singles improve, combo
  merges (experiments + Phase-G grafts) scale newly stacked synapses into the
  same target by `k.powf(-STACK_DAMPEN_EXPONENT)` (default `1/√k`). Journal and
  run-summary fields (`combosScored`, `combosDampened`, `comboDampen`, …) expose
  enough signal to retune the exponent after production runs. Bump crate to
  `0.1.1` so remote `runlib`-style installs rebuild.
- **PR auto-format syncs `Cargo.lock` to latest neat-core (Issue #33).** New
  auto-format job runs `cargo fmt --all` and `cargo update -p neat-core` on
  every PR to `Develop`, committing lock drift against the checked-out
  NEAT-AI-core path dependency so workers stop reprinting
  `Updating neat-core vX -> vY` after `model_fetch`. Does not auto-bump
  `neat-core.expected-version`.
- Repository quality gates aligned with NEAT-AI-scorer (CI, gitleaks, deny,
  codespell, markdownlint, SBOM, and related workflows).
- Locked experiment contracts for score-based acceptance against GRQ-scale
  creatures.
- Algorithm spine modules: backprop learning signals, `observations.statistics`
  JSON cache, focus-neuron tracing, candidate generation, scorer integration
  (`score` + `1e-6` threshold, no `--gpu`), 45-minute optimisation loop with
  `experiments.jsonl`, and journal economics reporting.
- `--quick` mode writes/reuses `observations-quick.statistics` (default sample
  25k records) plus coloured stderr progress for interactive runs.
- Coloured end-of-run summary (experiments, score delta, analysis/scorer time,
  paths).
- `--focus-neuron <uuid>` locks experiments to a chosen non-input neuron (e.g.
  `output-0`); `--quick` also caps focus-stat scans to the sample size.
- Output focus scans measure mean/`mae`/squash-aware adjusted error; a
  `mean_error_bias` candidate applies `bias += mean((target-post)*deriv)`.
- Real focus `LearningSignal` accumulation wired into the loop; backprop
  candidates propose from accumulated bias/weight signals.
- Incoming-source stats, structural add/weaken candidates, focus policies,
  Phase-0 scorer gate, scorer-failure abort/logging, lean observations
  (correlations opt-in), and richer journal economics reporting.
