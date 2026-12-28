//! NEAT-AI-Lamarck CLI entry point.

use clap::{Parser, Subcommand};
use neat_ai_lamarck::focus::FocusPolicy;
use neat_ai_lamarck::observations::{DEFAULT_QUICK_SAMPLE_RECORDS, StatsMode};
use neat_ai_lamarck::scale::ScaleBudgetMode;
use neat_ai_lamarck::screen_thresholds::{DEFAULT_SCREEN_CONTROL_RATE, ScreenThresholdMode};
use neat_ai_lamarck::strategy_allocation::{
    DEFAULT_STRATEGY_EVIDENCE_DECAY, DEFAULT_STRATEGY_EXPLORATION_FLOOR, StrategyAllocationMode,
};
use neat_ai_lamarck::strategy_priors::{
    DEFAULT_STRATEGY_PRIORS_HALF_LIFE_HOURS, StrategyPriorsMode,
};
use neat_ai_lamarck::{
    CancelToken, DEFAULT_ANALYSIS_MEMO_ENTRIES, DEFAULT_ANALYSIS_THREADS,
    DEFAULT_CACHE_MAX_RESIDENT_BYTES, DEFAULT_CACHE_STAND_DOWN_MARGIN_MS,
    DEFAULT_CACHE_STAND_DOWN_WINDOW, DEFAULT_CANDIDATE_COUNT, DEFAULT_FAILED_CACHE_MAX_AGE_SECONDS,
    DEFAULT_FAILED_CACHE_MAX_ENTRIES, DEFAULT_FAILED_CACHE_TOLERANCE_ABS,
    DEFAULT_FAILED_CACHE_TOLERANCE_REL, DEFAULT_FOCUS_COUNT, DEFAULT_FOCUS_NEIGHBOURHOOD_ACCEPTS,
    DEFAULT_FOCUS_NEIGHBOURHOOD_EDGES, DEFAULT_FOCUS_NEIGHBOURHOOD_EXPERIMENTS,
    DEFAULT_FOCUS_NEIGHBOURHOOD_NEURONS, DEFAULT_FOCUS_NEIGHBOURHOOD_RADIUS,
    DEFAULT_FOLLOWUP_CANDIDATES, DEFAULT_FOLLOWUP_EXPERIMENTS, DEFAULT_MIN_IMPROVEMENT,
    DEFAULT_SCREEN_PROMOTE_SIGMA_K, DEFAULT_SCREEN_PROMOTE_THRESHOLD, DEFAULT_SCREEN_SAMPLE_RATE,
    DEFAULT_TIMEOUT_SECONDS, ExternalScorer, LamarckConfig, PromoteGateMode, ScorerCohortMode, log,
    print_run_summary, report_from_journal, run_optimisation_cancellable,
};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

#[derive(Debug, Parser)]
#[command(name = "neat_ai_lamarck")]
#[command(about = "Experimental optimiser for already-fit NEAT-AI creatures")]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Current fittest creature JSON.
    #[arg(global = true)]
    creature: Option<PathBuf>,

    /// NEAT-AI training-data directory.
    #[arg(global = true)]
    training_data: Option<PathBuf>,

    /// Wall-clock budget in seconds.
    #[arg(long, default_value_t = DEFAULT_TIMEOUT_SECONDS)]
    timeout_seconds: u64,

    /// Stop after this many experiments (in addition to the wall-clock budget).
    #[arg(long)]
    max_experiments: Option<u64>,

    /// Candidate creatures generated per experiment.
    #[arg(long, default_value_t = DEFAULT_CANDIDATE_COUNT)]
    candidates: usize,

    /// Scale the generator's per-phase quotas with `--candidates` (issue #108).
    ///
    /// On by default; accepted as a no-op for older scripts.
    #[arg(long, default_value_t = true)]
    scale_candidate_quotas: bool,

    /// Use the legacy fixed per-phase quotas instead of scaling with
    /// `--candidates`. Caps a batch at ~33 distinct candidates whatever the
    /// budget says; kept only for A/B benchmarking against pre-#108 runs.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "scale_candidate_quotas"
    )]
    fixed_candidate_quotas: bool,

    /// Scale-sensitive budgets: fixed (default) | derived (issue #223).
    ///
    /// `fixed` is the pre-#223 run: every scale-sensitive budget is a literal
    /// calibrated against a historical creature. `derived` resolves the focus
    /// count and the structural residual limits from the creature this run was
    /// actually handed and from its wall-clock budget, so an evolving creature
    /// is not optimised to the shape of an older one. Under `derived` the
    /// resolved focus count replaces `--focus-count`. Opt-in until a paired
    /// benchmark on score improvement per wall hour justifies moving the
    /// default, and `fixed` is the arm it is measured against.
    #[arg(long, default_value = "fixed")]
    scale_budgets: String,

    /// Candidate-budget allocation: fixed (default) | adaptive (issue #218).
    ///
    /// `fixed` is the pre-#218 split — fixed opening quotas, then round-robin
    /// across every enabled strategy. `adaptive` allocates each strategy slots
    /// from its decayed measured return: full-corpus score gain per second of
    /// scorer time. Opt-in until a paired benchmark on score improvement per
    /// wall hour justifies moving the default, and `fixed` is the arm it is
    /// measured against.
    #[arg(long, default_value = "fixed")]
    strategy_allocation: String,

    /// Share of the candidate budget reserved for exploration under
    /// `--strategy-allocation adaptive`, split evenly across every enabled
    /// strategy. Must be between 0 and 1.
    ///
    /// This is the anti-monoculture guardrail: it keeps `random` and a
    /// temporarily cold operator reachable however well one strategy is doing.
    #[arg(long, default_value_t = DEFAULT_STRATEGY_EXPLORATION_FLOOR)]
    strategy_exploration_floor: f64,

    /// Per-experiment decay applied to measured strategy evidence under
    /// `--strategy-allocation adaptive`. Must be in `(0, 1]`.
    ///
    /// Evidence is discounted again whenever an accept replaces the incumbent
    /// it was measured against, so an operator that worked on an older
    /// incumbent cannot fund itself forever.
    #[arg(long, default_value_t = DEFAULT_STRATEGY_EVIDENCE_DECAY)]
    strategy_evidence_decay: f64,

    /// Operator priors carried across runs: off (default) | seed (issue #221).
    ///
    /// `seed` reads `strategy-priors.json` at startup, discounts it for age and
    /// source/corpus drift, and uses it to initialise the strategy ledger the
    /// adaptive allocator draws from — then writes this run's own decayed
    /// evidence back at the end. Only operator-level aggregates travel: no
    /// historical candidate is ever replayed, and every candidate is still
    /// screened and scored as it would be on a cold start. `off` is the
    /// cold-start arm the seeded run is measured against.
    #[arg(long, default_value = "off")]
    strategy_priors: String,

    /// Priors file to read at startup and write at the end (issue #221).
    ///
    /// Defaults to `strategy-priors.json` inside `--output-dir`. Point
    /// consecutive runs at one path to carry a single chain of evidence.
    #[arg(long)]
    strategy_priors_path: Option<PathBuf>,

    /// Half-life of prior confidence in hours under `--strategy-priors seed`.
    ///
    /// Confidence is `0.5 ^ (age / half-life)`, and zero once the priors are
    /// older than the 168h maximum age, so stale history defunds itself.
    #[arg(long, default_value_t = DEFAULT_STRATEGY_PRIORS_HALF_LIFE_HOURS)]
    strategy_priors_half_life_hours: f64,

    /// Minimum absolute score improvement (strict `>`).
    #[arg(long, default_value_t = DEFAULT_MIN_IMPROVEMENT)]
    min_improvement: f64,

    /// Optional deterministic random seed.
    #[arg(long)]
    seed: Option<u64>,

    /// Quantisation factor for new or changed IF conditions; overrides the seeded per-run draw from 0.01, 0.025, 0.05, 0.10 (issue #320).
    #[arg(long)]
    quantise_factor: Option<f64>,

    /// Path to the `rust_scorer` binary.
    #[arg(long, default_value = "rust_scorer")]
    scorer: PathBuf,

    /// When to ask the scorer to host a batch as one cohort (`--cohort`).
    ///
    /// `off` (default) uses directory mode on every call. `screen` passes
    /// `--cohort` only on screen subsample calls; promote, Phase-0 and every
    /// full-corpus call that decides acceptance stay on directory mode. `all`
    /// passes `--cohort` on every call. Acceptance policy is unchanged by any
    /// mode. Needs scorer v1.1.117 or newer: an older scorer fails the call
    /// loudly on the unknown flag. The scorer hosts only MSE/RMSE cost,
    /// forward-only creatures, no HYPOT/HYPOTv2/MEAN squash, a union of at most
    /// 65 536 nodes, on CPU; otherwise it falls back to directory mode, which
    /// Lamarck records and reports at the end of the run.
    #[arg(long, value_enum, default_value_t = ScorerCohortMode::Off)]
    scorer_cohort: ScorerCohortMode,

    /// Output directory for best.json / experiments.jsonl.
    #[arg(long, default_value = ".")]
    output_dir: PathBuf,

    /// Preserve rejected candidate directories.
    #[arg(long, default_value_t = false)]
    preserve_losers: bool,

    /// Use sampled `observations-quick.statistics` instead of a full-corpus cache.
    ///
    /// Analysis (focus/learning) uses the sample; the authoritative scorer still
    /// evaluates the full training corpus.
    #[arg(long, default_value_t = false)]
    quick: bool,

    /// Max records for `--quick` observations / focus / learning sampling.
    #[arg(long, default_value_t = DEFAULT_QUICK_SAMPLE_RECORDS)]
    quick_sample_records: u64,

    /// Lock focus to this neuron UUID (overrides `--focus-policy`).
    #[arg(long)]
    focus_neuron: Option<String>,

    /// Focus selection policy: weighted (default) | high-error | random | unsaturated.
    ///
    /// Weighted draws ∝ error-influence mass (output residual L1, depth-decayed
    /// hidden blame). Prefer this over high-error, which always sticks on one
    /// neuron. Zero-signal neurons are never selected.
    #[arg(long, default_value = "weighted")]
    focus_policy: String,

    /// Focus neurons proposed against per experiment (issue #109). Must be >= 1.
    ///
    /// The creature-wide learning and output-residual passes run once per
    /// experiment whatever this is, so `K > 1` amortises them over `K` focuses
    /// and splits `--candidates` between them. `--focus-neuron` pins the focus
    /// and caps this at 1.
    #[arg(long, default_value_t = DEFAULT_FOCUS_COUNT)]
    focus_count: usize,

    /// Adjacent neurons a repeatedly successful focus may expand into (#222).
    /// `0` (default) keeps every focus an isolated scalar target.
    ///
    /// The region's members are proposed against in turn, sharing the same
    /// `--candidates` budget, and every candidate records the root focus and the
    /// member it actually targeted.
    #[arg(long, default_value_t = DEFAULT_FOCUS_NEIGHBOURHOOD_NEURONS)]
    focus_neighbourhood_neurons: usize,

    /// Edges one focus-region expansion may traverse (issue #222).
    ///
    /// A neuron an accepted structural mutation grew is taken first; the rest
    /// are ranked by `|weight|`, so the region follows the highest-impact
    /// incoming and outgoing structure. An edge into an input neuron is skipped
    /// rather than charged here — an input can never be a focus. Must be >= 1
    /// when expansion is on.
    #[arg(long, default_value_t = DEFAULT_FOCUS_NEIGHBOURHOOD_EDGES)]
    focus_neighbourhood_edges: usize,

    /// Graph hops a focus region may reach from its root (issue #222).
    ///
    /// `1` (default) is direct predecessors and successors only. Must be >= 1
    /// when expansion is on.
    #[arg(long, default_value_t = DEFAULT_FOCUS_NEIGHBOURHOOD_RADIUS)]
    focus_neighbourhood_radius: usize,

    /// Acceptances a focus must earn before its region is derived (issue #222).
    ///
    /// `1` (default) is the measured-success trigger; `0` is the explicit-policy
    /// arm that expands every drawn focus.
    #[arg(long, default_value_t = DEFAULT_FOCUS_NEIGHBOURHOOD_ACCEPTS)]
    focus_neighbourhood_accepts: u32,

    /// Experiments one root may steer per accept it earned (issue #222).
    ///
    /// What stops a productive region monopolising the run: the allowance is
    /// renewed by a further acceptance and by nothing else. Must be >= 1 when
    /// expansion is on.
    #[arg(long, default_value_t = DEFAULT_FOCUS_NEIGHBOURHOOD_EXPERIMENTS)]
    focus_neighbourhood_experiments: usize,

    /// Compute expensive input×input correlations in observations.
    #[arg(long, default_value_t = false)]
    compute_correlations: bool,

    /// Skip Phase-0 baseline scorer gate.
    #[arg(long, default_value_t = false)]
    skip_phase0: bool,

    /// Only propose synapse/neuron growth candidates (skip weight/bias strategies).
    #[arg(long, default_value_t = false)]
    structural_only: bool,

    /// Score signed perturbation candidates alone instead of beside their −δ
    /// mirror (issue #203). The mirrored pair is on by default.
    #[arg(long, default_value_t = false)]
    no_mirrored_sampling: bool,

    /// Experiment (issue #305): prune an edge whose scored perturbation
    /// materially changed its weight yet left the error unchanged, folding its
    /// mean contribution into the target bias. Off by default.
    #[arg(long, default_value_t = false)]
    neutral_prune: bool,

    /// Follow-up candidates each accepted win may probe its own neighbourhood
    /// with (issue #219). `0` (default) returns straight to the broad mix.
    ///
    /// The probes join the ordinary batch and are accepted only by the same
    /// full-corpus scorer gate; nothing here can bypass it. `report` prices the
    /// burst against the ordinary trials it ran beside.
    #[arg(long, default_value_t = DEFAULT_FOLLOWUP_CANDIDATES)]
    followup_candidates: usize,

    /// Experiments one follow-up burst may span before it is dropped (#219).
    ///
    /// The candidate cap is spread across them, so this is what bounds a
    /// burst's wall-clock. Must be >= 1 when `--followup-candidates` is set.
    #[arg(long, default_value_t = DEFAULT_FOLLOWUP_EXPERIMENTS)]
    followup_experiments: usize,

    /// Screen candidates on a scorer subsample before full-corpus promote scoring
    /// (issue #24). Values in `(0, 1)` enable screening; `1` (or `>=1`) disables
    /// and scores the full batch on the full corpus only.
    #[arg(long, default_value_t = DEFAULT_SCREEN_SAMPLE_RATE)]
    screen_sample_rate: f64,

    /// Minimum sample-score Δ to promote a candidate to full-corpus scoring.
    ///
    /// Stays in force under `--screen-promote-gate noise-aware` as that gate's
    /// absolute floor, so the noise-aware gate is never the weaker of the two.
    #[arg(long, default_value_t = DEFAULT_SCREEN_PROMOTE_THRESHOLD)]
    screen_promote_threshold: f64,

    /// Promote gate: absolute (default) | noise-aware (issue #111).
    ///
    /// `absolute` is the pre-#111 run: promote on a bare
    /// `--screen-promote-threshold`. `noise-aware` prices the batch's own
    /// screen-Δ spread first and promotes on
    /// `Δ > max(k · σ̂, --screen-promote-threshold)`. Opt-in until a paired
    /// benchmark on accepts per wall-clock hour justifies moving the default.
    #[arg(long, default_value = "absolute")]
    screen_promote_gate: String,

    /// σ̂ multiplier `k` for `--screen-promote-gate noise-aware`. Must be > 0.
    ///
    /// Ignored under the absolute gate. `docs/screen-calibration.md` measured
    /// the screen's noise floor and recommended 3σ.
    #[arg(long, default_value_t = DEFAULT_SCREEN_PROMOTE_SIGMA_K)]
    screen_promote_sigma_k: f64,

    /// Screen threshold: shared (default) | per-strategy (issue #220).
    ///
    /// `shared` is the pre-#220 run: one promote threshold for every candidate
    /// family. `per-strategy` scales that threshold per strategy from the
    /// journal's own measured screen-versus-full-corpus history, falling back
    /// to the shared threshold wherever the evidence is thin. The full-corpus
    /// scorer stays the only acceptance gate under either mode.
    #[arg(long, default_value = "shared")]
    screen_threshold_mode: String,

    /// Minimum share of below-threshold candidates promoted as controls under
    /// `--screen-threshold-mode per-strategy`. Must be >= 0 and < 1.
    ///
    /// A rejected candidate is never full-corpus scored, so a calibrated gate
    /// cannot otherwise see the winners it is throwing away. Must be > 0 when
    /// calibration is on; ignored under the shared threshold.
    #[arg(long, default_value_t = DEFAULT_SCREEN_CONTROL_RATE)]
    screen_control_rate: f64,

    /// Promote calls served from the remembered full-corpus baseline before one
    /// scores it fresh again (issue #113). `0` (default) disables reuse.
    ///
    /// Between accepts the incumbent's full-corpus score is a constant the run
    /// already knows, so a promote call that reuses it drops ≈20% of its
    /// creature-scores. That also drops the pairing that makes a promote call
    /// self-verifying, so every Nth call re-scores the incumbent and checks it
    /// against `--baseline-drift-epsilon`, and any accept is re-decided against
    /// a freshly scored pair before the incumbent is swapped.
    #[arg(long, default_value_t = 0)]
    baseline_reverify_interval: u64,

    /// Absolute baseline-score drift that aborts the run (issue #113).
    ///
    /// Omit to auto-tune from corpus size and Phase-0 error (directory-scorer
    /// `f32` association model). Pass an absolute value only for expert / A/B
    /// overrides — hosts should not ship a competing default. Accept safety is
    /// the paired re-score, not this epsilon.
    #[arg(long)]
    baseline_drift_epsilon: Option<f64>,

    /// Local JSON store for structural graft memory (phase-G replay).
    ///
    /// When set, Lamarck replays missing applicable grafts onto the opening
    /// fittest before the experiment loop, and records new structural accepts.
    /// Keep this outside any wiped work directory (e.g. GRQ `.lamarck-sampler`).
    #[arg(long)]
    grafts_path: Option<PathBuf>,

    /// Wall-clock seconds for phase-G graft replay (default: 10% of --timeout-seconds).
    #[arg(long)]
    graft_replay_budget_seconds: Option<u64>,

    /// Backprop learning rate used when proposing `backprop` candidates
    /// (default: 0.01, the NEAT-AI port value). Must be > 0.
    #[arg(long)]
    backprop_learning_rate: Option<f64>,

    /// Focus-dependent entries the cross-experiment analysis memo may hold
    /// (issue #106).
    ///
    /// While the incumbent is unchanged, the focus stats / incoming-source /
    /// residual-ranking scan is a pure function of `(incumbent, focus, sample)`,
    /// so a repeated focus is served from the memo and skips a whole training
    /// scan. `0` disables memoisation. Every entry is dropped whenever the
    /// incumbent changes.
    #[arg(long, default_value_t = DEFAULT_ANALYSIS_MEMO_ENTRIES)]
    analysis_memo_entries: usize,

    /// Worker threads folding record chunks in the two per-experiment analysis
    /// scans (issue #107). Must be >= 1.
    ///
    /// The sample is cut into fixed-size record chunks and the per-chunk
    /// partials are merged in chunk order, so the analysis is bit-identical at
    /// every thread count — only the wall clock moves. Deliberately not "all
    /// cores": the scorer owns the box whenever it runs.
    #[arg(long, default_value_t = DEFAULT_ANALYSIS_THREADS)]
    analysis_threads: usize,

    /// Cap on one `backprop` bias step, overriding
    /// `BackpropConfig::maximum_bias_adjustment_scale` (default: 10). Must be > 0.
    ///
    /// On a focus carrying a saturating blame mass the proposal hits this cap
    /// at every learning rate, so this — not `--backprop-learning-rate` — is
    /// the knob that resizes the step (issue #96).
    #[arg(long)]
    backprop_max_bias_adjustment_scale: Option<f64>,

    /// Skip candidates a previous experiment or run already scored as failures
    /// (issue #69), backfilling the batch so the scorer still runs at full
    /// width. Off by default until the feature proves it saves more scorer time
    /// than it costs.
    #[arg(long, default_value_t = false)]
    failed_cache: bool,

    /// Size cap on the failed-candidate cache. `0` disables the cache.
    #[arg(long, default_value_t = DEFAULT_FAILED_CACHE_MAX_ENTRIES)]
    failed_cache_max_entries: usize,

    /// Drop failed-candidate entries older than this many seconds. `0` keeps
    /// entries until the size cap evicts them.
    #[arg(long, default_value_t = DEFAULT_FAILED_CACHE_MAX_AGE_SECONDS)]
    failed_cache_max_age_seconds: u64,

    /// Absolute bound for treating two candidate values as the same proposal.
    #[arg(long, default_value_t = DEFAULT_FAILED_CACHE_TOLERANCE_ABS)]
    failed_cache_tolerance_abs: f64,

    /// Relative bound for treating two candidate values as the same proposal.
    #[arg(long, default_value_t = DEFAULT_FAILED_CACHE_TOLERANCE_REL)]
    failed_cache_tolerance_rel: f64,

    /// Milliseconds the failed-candidate cache's cumulative overhead must
    /// exceed its cumulative estimated savings by before an experiment counts
    /// as net-negative (issue #92).
    #[arg(long, default_value_t = DEFAULT_CACHE_STAND_DOWN_MARGIN_MS)]
    failed_cache_stand_down_margin_ms: f64,

    /// Consecutive net-negative experiments before the cache stands down for
    /// the rest of the run. `0` disables the guardrail.
    #[arg(long, default_value_t = DEFAULT_CACHE_STAND_DOWN_WINDOW)]
    failed_cache_stand_down_window: usize,

    /// Resident-footprint ceiling in bytes, enforced by evicting oldest-first.
    /// `0` disables the ceiling; the entry cap still bounds the cache.
    #[arg(long, default_value_t = DEFAULT_CACHE_MAX_RESIDENT_BYTES)]
    failed_cache_max_bytes: usize,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Summarise strategy economics from an experiments.jsonl journal.
    Report {
        /// Path to experiments.jsonl.
        journal: PathBuf,
    },
}

fn main() -> ExitCode {
    log::init("LAMARCK_NO_COLOR");
    let cli = Cli::parse();

    if let Some(Commands::Report { journal }) = cli.command {
        match report_from_journal(&journal) {
            Ok(report) => match serde_json::to_string_pretty(&report) {
                Ok(text) => {
                    println!("{text}");
                    return ExitCode::SUCCESS;
                }
                Err(e) => {
                    eprintln!("failed to serialise report: {e}");
                    return ExitCode::FAILURE;
                }
            },
            Err(e) => {
                eprintln!("report failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    let (Some(creature), Some(training_data)) = (cli.creature, cli.training_data) else {
        eprintln!("creature and training_data positional arguments are required for optimisation");
        eprintln!("see --help");
        return ExitCode::FAILURE;
    };

    let focus_policy = FocusPolicy::parse(&cli.focus_policy).unwrap_or_else(|| {
        eprintln!(
            "unknown --focus-policy '{}'; expected weighted|high-error|random|unsaturated",
            cli.focus_policy
        );
        std::process::exit(2);
    });

    let scale_budgets = ScaleBudgetMode::parse(&cli.scale_budgets).unwrap_or_else(|| {
        eprintln!(
            "unknown --scale-budgets '{}'; expected fixed|derived",
            cli.scale_budgets
        );
        std::process::exit(2);
    });

    let strategy_allocation = StrategyAllocationMode::parse(&cli.strategy_allocation)
        .unwrap_or_else(|| {
            eprintln!(
                "unknown --strategy-allocation '{}'; expected fixed|adaptive",
                cli.strategy_allocation
            );
            std::process::exit(2);
        });

    let screen_promote_gate =
        PromoteGateMode::parse(&cli.screen_promote_gate).unwrap_or_else(|| {
            eprintln!(
                "unknown --screen-promote-gate '{}'; expected absolute|noise-aware",
                cli.screen_promote_gate
            );
            std::process::exit(2);
        });

    let screen_threshold_mode = ScreenThresholdMode::parse(&cli.screen_threshold_mode)
        .unwrap_or_else(|| {
            eprintln!(
                "unknown --screen-threshold-mode '{}'; expected shared|per-strategy",
                cli.screen_threshold_mode
            );
            std::process::exit(2);
        });

    let strategy_priors = StrategyPriorsMode::parse(&cli.strategy_priors).unwrap_or_else(|| {
        eprintln!(
            "unknown --strategy-priors '{}'; expected off|seed",
            cli.strategy_priors
        );
        std::process::exit(2);
    });

    let config = LamarckConfig {
        creature,
        training_data,
        timeout: Duration::from_secs(cli.timeout_seconds),
        max_experiments: cli.max_experiments,
        candidates: cli.candidates,
        scale_candidate_quotas: cli.scale_candidate_quotas && !cli.fixed_candidate_quotas,
        scale_budgets,
        strategy_allocation,
        strategy_exploration_floor: cli.strategy_exploration_floor,
        strategy_evidence_decay: cli.strategy_evidence_decay,
        strategy_priors,
        strategy_priors_path: cli.strategy_priors_path.clone(),
        strategy_priors_half_life_hours: cli.strategy_priors_half_life_hours,
        min_improvement: cli.min_improvement,
        seed: cli.seed,
        quantise_factor: cli.quantise_factor,
        scorer_path: cli.scorer.clone(),
        output_dir: cli.output_dir,
        preserve_losers: cli.preserve_losers,
        stats_mode: if cli.quick {
            StatsMode::Quick
        } else {
            StatsMode::Full
        },
        quick_sample_records: cli.quick_sample_records,
        focus_neuron: cli.focus_neuron,
        focus_policy,
        focus_count: cli.focus_count,
        focus_neighbourhood_neurons: cli.focus_neighbourhood_neurons,
        focus_neighbourhood_edges: cli.focus_neighbourhood_edges,
        focus_neighbourhood_radius: cli.focus_neighbourhood_radius,
        focus_neighbourhood_accepts: cli.focus_neighbourhood_accepts,
        focus_neighbourhood_experiments: cli.focus_neighbourhood_experiments,
        compute_correlations: cli.compute_correlations,
        max_consecutive_scorer_failures: neat_ai_lamarck::DEFAULT_MAX_CONSECUTIVE_SCORER_FAILURES,
        phase0_parity: !cli.skip_phase0,
        structural_only: cli.structural_only,
        mirrored_sampling: !cli.no_mirrored_sampling,
        neutral_prune: cli.neutral_prune,
        followup_candidates: cli.followup_candidates,
        followup_experiments: cli.followup_experiments,
        screen_sample_rate: if cli.screen_sample_rate > 0.0 && cli.screen_sample_rate < 1.0 {
            Some(cli.screen_sample_rate)
        } else {
            None
        },
        screen_promote_threshold: cli.screen_promote_threshold,
        screen_promote_gate,
        screen_promote_sigma_k: cli.screen_promote_sigma_k,
        screen_threshold_mode,
        screen_control_rate: cli.screen_control_rate,
        baseline_reverify_interval: cli.baseline_reverify_interval,
        baseline_drift_epsilon: cli.baseline_drift_epsilon,
        grafts_path: cli.grafts_path,
        graft_replay_budget: cli.graft_replay_budget_seconds.map(Duration::from_secs),
        backprop_learning_rate: cli.backprop_learning_rate,
        analysis_memo_entries: cli.analysis_memo_entries,
        backprop_max_bias_adjustment_scale: cli.backprop_max_bias_adjustment_scale,
        analysis_threads: cli.analysis_threads,
        failed_cache: cli.failed_cache,
        failed_cache_max_entries: cli.failed_cache_max_entries,
        failed_cache_max_age_seconds: cli.failed_cache_max_age_seconds,
        failed_cache_tolerance_abs: cli.failed_cache_tolerance_abs,
        failed_cache_tolerance_rel: cli.failed_cache_tolerance_rel,
        failed_cache_stand_down_margin_ms: cli.failed_cache_stand_down_margin_ms,
        failed_cache_stand_down_window: cli.failed_cache_stand_down_window,
        failed_cache_max_bytes: cli.failed_cache_max_bytes,
        scorer_cohort: cli.scorer_cohort,
    };

    // Fail before spawning the scorer rather than deep inside the run.
    if let Err(e) = config.backprop_config() {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    if let Err(e) = config.analysis_threads() {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    if let Err(e) = config.focus_count() {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    if let Err(e) = config.focus_neighbourhood_limits() {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    if let Err(e) = config.promote_gate() {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    if let Err(e) = config.screen_threshold_policy() {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    if let Err(e) = config.strategy_allocation_policy() {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    if let Err(e) = config.strategy_priors_policy() {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    // Validate an explicit override early; auto-tune is resolved once the
    // corpus size is known inside the optimisation loop.
    if let Err(e) = config.baseline_reuse_policy(2, 1.0) {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }

    let cohort_mode = config.scorer_cohort;
    let scorer = ExternalScorer::new(cli.scorer).with_cohort(cohort_mode);

    // SIGINT/SIGTERM must stop the run gracefully (issue #72): the loop polls
    // the token, so the final best.json stamp and run summary still happen. A
    // handler that cannot be installed is fatal — cancellation would otherwise
    // look wired up while silently killing the run mid-experiment.
    let cancel = CancelToken::new();
    #[cfg(unix)]
    if let Err(e) = neat_ai_lamarck::cancel::install_cancel_signals(&cancel) {
        eprintln!("failed to install cancellation signal handlers: {e}");
        return ExitCode::FAILURE;
    }

    let outcome = run_optimisation_cancellable(&config, &scorer, &cancel);
    if cohort_mode != ScorerCohortMode::Off {
        let tally = scorer.cohort_tally();
        log::info(&tally.summary_line(cohort_mode));
        if tally.requested_calls > 0 && tally.hosted_calls == 0 {
            log::warn(
                "--scorer-cohort was requested but the scorer never hosted a cohort; every call used directory mode or failed",
            );
        }
    }
    match outcome {
        Ok(result) => {
            print_run_summary(&result);
            if result.experiments > 0 && result.scorer_successes == 0 {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(e) => {
            eprintln!("Lamarck failed: {e}");
            ExitCode::FAILURE
        }
    }
}
