//! Shared Lamarck configuration defaults and run options.

use crate::backprop::BackpropConfig;
#[cfg(test)]
use crate::backprop::BiasSignal;
use crate::baseline::{BaselineReusePolicy, resolve_baseline_drift_epsilon};
use crate::chunks::DEFAULT_ANALYSIS_THREADS;
use crate::failed_cache::{
    CacheEconomicsConfig, DEFAULT_CACHE_MAX_RESIDENT_BYTES, DEFAULT_CACHE_STAND_DOWN_MARGIN_MS,
    DEFAULT_CACHE_STAND_DOWN_WINDOW, DEFAULT_FAILED_CACHE_MAX_AGE_SECONDS,
    DEFAULT_FAILED_CACHE_MAX_ENTRIES, DEFAULT_FAILED_CACHE_TOLERANCE_ABS,
    DEFAULT_FAILED_CACHE_TOLERANCE_REL,
};
use crate::focus::FocusPolicy;
use crate::followup::FollowUpBudget;
use crate::memo::DEFAULT_ANALYSIS_MEMO_ENTRIES;
use crate::neighbourhood::NeighbourhoodLimits;
use crate::observations::{DEFAULT_QUICK_SAMPLE_RECORDS, StatsMode};
use crate::promote_gate::{DEFAULT_SCREEN_PROMOTE_SIGMA_K, PromoteGate, PromoteGateMode};
use crate::scale::ScaleBudgetMode;
use crate::scorer::ScorerCohortMode;
use crate::screen_thresholds::{
    DEFAULT_SCREEN_CONTROL_RATE, ScreenThresholdMode, ScreenThresholdPolicy,
};
use crate::strategy_allocation::{
    AllocationPolicy, DEFAULT_STRATEGY_EVIDENCE_DECAY, DEFAULT_STRATEGY_EXPLORATION_FLOOR,
    StrategyAllocationMode,
};
use crate::strategy_priors::{
    DEFAULT_STRATEGY_PRIORS_HALF_LIFE_HOURS, PriorsPolicy, STRATEGY_PRIORS_MAX_AGE_HOURS,
    StrategyPriorsMode, priors_path,
};
use std::path::PathBuf;
use std::time::Duration;

/// Default wall-clock budget for one Lamarck run, in seconds.
pub const DEFAULT_TIMEOUT_SECONDS: u64 = 45 * 60;

/// Default number of candidate creatures generated per experiment.
///
/// Tuned for **score improvement per hour** on a ~10-core GRQ box that can stay
/// at full CPU for the run budget. Production creature ≈11s/creature full-corpus
/// directory score, ≈1s/creature at 5% sample. Prefer a large screen batch so the
/// scorer stays saturated; promote cost is bounded by
/// [`DEFAULT_SCREEN_PROMOTE_THRESHOLD`].
pub const DEFAULT_CANDIDATE_COUNT: usize = 100;

/// Default follow-up candidates per accepted win (issue #219).
///
/// `0` — follow-up bursts are opt-in. They spend scorer slots on a region the
/// ordinary generator would have reached only by chance, and whether that trade
/// pays is exactly what the on/off A/B measures.
pub const DEFAULT_FOLLOWUP_CANDIDATES: usize = 0;

/// Default experiments one follow-up burst may span (issue #219).
///
/// Two: the win's own neighbourhood is explored while the evidence is fresh,
/// and the run is back on the broad strategy mix immediately afterwards.
pub const DEFAULT_FOLLOWUP_EXPERIMENTS: usize = 2;

/// Default absolute score improvement required for acceptance (strict `>`).
///
/// GRQ `costOfGrowth` is `1e-7`; this threshold is deliberately larger.
pub const DEFAULT_MIN_IMPROVEMENT: f64 = 1e-6;

/// Default scorer subsample rate for the screen phase (issue #24).
///
/// On GRQ-scale directory batches, `0.05` ≈ 0.7–1s/creature vs ≈11s full.
/// Slightly stabler ranking than `0.02` at similar IO-bound cost for small N;
/// use `1.0` to disable screening.
pub const DEFAULT_SCREEN_SAMPLE_RATE: f64 = 0.05;

/// Default minimum sample-score Δ to promote to full-corpus scoring.
///
/// Matched to [`DEFAULT_MIN_IMPROVEMENT`]: only burn ~11s/creature full scores
/// on candidates that already look acceptable on the sample. Sub-threshold
/// sample noise (~1e-7–1e-6) previously dominated promote time without
/// producing accepts — bad for improvement/hour.
pub const DEFAULT_SCREEN_PROMOTE_THRESHOLD: f64 = DEFAULT_MIN_IMPROVEMENT;

/// Abort after this many consecutive scorer failures.
pub const DEFAULT_MAX_CONSECUTIVE_SCORER_FAILURES: u32 = 3;

/// Default focus neurons proposed against per experiment (issue #109).
///
/// `1` is the pre-#109 behaviour: one focus per experiment, paying the whole
/// creature-wide analysis for a single neuron. Raising it amortises that
/// analysis over several focuses and diversifies the batch, which is a batch
/// economics change the paired benchmark has to justify before it moves.
pub const DEFAULT_FOCUS_COUNT: usize = 1;

/// Default adjacent neurons a focus region may hold (issue #222).
///
/// `0` — expansion is off, and a focus is treated as the isolated scalar target
/// it was before #222. The region costs a focus scan per member and splits the
/// candidate budget across them, so whether targeting adjacent structure earns
/// that is exactly what the on/off A/B measures.
pub const DEFAULT_FOCUS_NEIGHBOURHOOD_NEURONS: usize = 0;

/// Default edges one focus-region expansion may traverse (issue #222).
pub const DEFAULT_FOCUS_NEIGHBOURHOOD_EDGES: usize = 4;

/// Default graph radius of a focus region (issue #222).
///
/// One hop: direct predecessors and successors only. Anything wider stops being
/// a local region and starts being a section of the network.
pub const DEFAULT_FOCUS_NEIGHBOURHOOD_RADIUS: usize = 1;

/// Default acceptances a focus must earn before its region is derived (#222).
///
/// One measured accept — the scorer has confirmed something real there. `0` is
/// the explicit-policy arm: expand every drawn focus.
pub const DEFAULT_FOCUS_NEIGHBOURHOOD_ACCEPTS: u32 = 1;

/// Default experiments one root may steer per accept it earned (issue #222).
///
/// Two, so a successful region is explored while the evidence is fresh and the
/// run is back on ordinary focus draws immediately afterwards.
pub const DEFAULT_FOCUS_NEIGHBOURHOOD_EXPERIMENTS: usize = 2;

/// Run-time knobs for a Lamarck optimisation session.
#[derive(Debug, Clone)]
pub struct LamarckConfig {
    /// Path to the supplied incumbent creature JSON (never modified in place).
    pub creature: PathBuf,
    /// Training-data directory containing `.bin` files.
    pub training_data: PathBuf,
    /// Wall-clock budget.
    pub timeout: Duration,
    /// Stop after this many experiments. `None` = wall-clock bounded only.
    pub max_experiments: Option<u64>,
    /// Candidates per focus-neuron experiment.
    pub candidates: usize,
    /// Scale the candidate generator's per-phase quotas with [`Self::candidates`]
    /// (issue #108), so the budget binds until the generator is exhausted.
    ///
    /// On by default: the legacy fixed quotas top out at ~33 distinct
    /// candidates whatever the budget says. `false` reproduces that fixed
    /// ceiling (`--fixed-candidate-quotas`), kept only for A/B benchmarking.
    pub scale_candidate_quotas: bool,
    /// Whether scale-sensitive budgets are fixed literals or derived from the
    /// supplied creature and the wall-clock budget (issue #223).
    ///
    /// `Fixed` is the pre-#223 run. `Derived` resolves the focus count and the
    /// structural residual limits from the creature the run was handed, so a
    /// creature that has outgrown the literals is not optimised to the shape of
    /// a historical one. See [`crate::scale`].
    pub scale_budgets: ScaleBudgetMode,
    /// How the candidate budget is split across strategies (issue #218).
    ///
    /// [`StrategyAllocationMode::Fixed`] — the default — is the pre-#218 run:
    /// fixed opening quotas then round-robin, whatever each strategy returns.
    /// Adaptive allocation is opt-in until a paired benchmark on score
    /// improvement per wall hour justifies moving the default, and `fixed`
    /// stays available as the arm it is measured against.
    pub strategy_allocation: StrategyAllocationMode,
    /// Share of the candidate budget reserved for exploration under adaptive
    /// allocation, split evenly across every enabled strategy (issue #218).
    pub strategy_exploration_floor: f64,
    /// Per-experiment decay applied to measured strategy evidence (issue #218).
    pub strategy_evidence_decay: f64,
    /// Whether the run seeds its allocation from persisted priors (issue #221).
    ///
    /// [`StrategyPriorsMode::Off`] — the default — neither reads nor writes
    /// them, and is the cold-start arm the seeded run is measured against.
    pub strategy_priors: StrategyPriorsMode,
    /// Priors file read at startup and written at the end (issue #221).
    ///
    /// `None` uses `strategy-priors.json` inside [`Self::output_dir`]. Set it
    /// to carry one chain of evidence across runs that write elsewhere.
    pub strategy_priors_path: Option<PathBuf>,
    /// Half-life of prior confidence in hours (issue #221).
    pub strategy_priors_half_life_hours: f64,
    /// Absolute score delta required for acceptance (`candidate - baseline`).
    pub min_improvement: f64,
    /// Optional deterministic RNG seed.
    pub seed: Option<u64>,
    /// Quantisation factor for new or changed IF conditions (issue #320).
    /// `None` draws one per run from the seed; `Some(f)` overrides the draw.
    pub quantise_factor: Option<f64>,
    /// Optional path to the `rust_scorer` binary.
    pub scorer_path: PathBuf,
    /// Directory for `best.json`, `experiments.jsonl`, and optional winners.
    pub output_dir: PathBuf,
    /// When true, keep rejected candidate JSON files.
    pub preserve_losers: bool,
    /// Observations cache mode (`full` or `quick` sample).
    pub stats_mode: StatsMode,
    /// Max records for quick-mode observations (ignored in full mode).
    pub quick_sample_records: u64,
    /// When set, always focus this neuron UUID instead of policy selection.
    pub focus_neuron: Option<String>,
    /// Focus selection policy when `focus_neuron` is unset.
    pub focus_policy: FocusPolicy,
    /// Focus neurons proposed against per experiment (issue #109).
    ///
    /// The creature-wide learning and output-residual passes run once per
    /// experiment whatever this is, so `K > 1` amortises them over `K` focuses
    /// and splits [`Self::candidates`] between them. `--focus-neuron` pins the
    /// focus, so it caps this at 1.
    pub focus_count: usize,
    /// Adjacent neurons a repeatedly successful focus may expand into (#222).
    ///
    /// `0` — the default — is the pre-#222 run: every focus is an isolated
    /// scalar target. A positive value lets a focus that has earned
    /// [`Self::focus_neighbourhood_accepts`] acceptances derive a bounded local
    /// region, whose members the ordinary generator then proposes against in
    /// turn. The candidate budget is split across them, so the batch does not
    /// grow; what changes is where it is aimed.
    pub focus_neighbourhood_neurons: usize,
    /// Edges one region expansion may traverse (issue #222).
    pub focus_neighbourhood_edges: usize,
    /// Graph hops a region may reach from its root focus (issue #222).
    pub focus_neighbourhood_radius: usize,
    /// Acceptances a focus must have earned before it expands (issue #222).
    ///
    /// `0` expands every drawn focus — the explicit-policy arm the measured
    /// trigger is compared against.
    pub focus_neighbourhood_accepts: u32,
    /// Experiments one root may steer per accept it earned (issue #222).
    ///
    /// What stops a productive region monopolising the run: the allowance is
    /// renewed by a further acceptance and by nothing else.
    pub focus_neighbourhood_experiments: usize,
    /// Compute expensive input×input correlations in observations.
    pub compute_correlations: bool,
    /// Abort after this many consecutive scorer failures.
    pub max_consecutive_scorer_failures: u32,
    /// Run Phase-0 baseline score gate before optimising.
    pub phase0_parity: bool,
    /// When true, only generate synapse/neuron growth candidates (no weight/bias nudges).
    pub structural_only: bool,
    /// Score every signed perturbation candidate beside its `−δ` mirror (#203).
    ///
    /// On by default: the pair is the variance-reduction device of Salimans et
    /// al. 2017, and the mirror is free to construct. `--no-mirrored-sampling`
    /// turns it off, which is the A/B arm the journal's mirror win rate is read
    /// against.
    pub mirrored_sampling: bool,
    /// Opt-in experiment (issue #305): nominate a compensated removal for an
    /// edge whose scored perturbation left the error unchanged.
    pub neutral_prune: bool,
    /// Follow-up candidates one accepted win may spend (issue #219).
    ///
    /// `0` — the default — is the pre-#219 run: an accept returns straight to
    /// the broad strategy mix. A positive value lets each accepted winner emit
    /// that many probes of its own neighbourhood, spread over
    /// [`Self::followup_experiments`] experiments and scored by the ordinary
    /// screen/promote path. Opt-in, because the probes occupy scorer slots the
    /// ordinary batch would otherwise not have paid for, and the A/B this
    /// on/off pair defines is what decides whether they earn them.
    pub followup_candidates: usize,
    /// Experiments a follow-up burst may span before it is dropped (issue #219).
    ///
    /// The candidate cap is spread across these experiments, so the burst is
    /// bounded in wall-clock as well as in proposals. Ignored when
    /// [`Self::followup_candidates`] is `0`.
    pub followup_experiments: usize,
    /// When set in `(0, 1)`, screen the candidate batch on a scorer subsample first
    /// (issue #24). `None` or `Some(1.0)` = full-corpus score only.
    pub screen_sample_rate: Option<f64>,
    /// Minimum sample-score Δ to promote a candidate to full-corpus scoring.
    ///
    /// Under [`PromoteGateMode::NoiseAware`] this stays in force as the gate's
    /// absolute floor, so the noise-aware gate is never weaker than this one.
    pub screen_promote_threshold: f64,
    /// Promote gate in force (issue #111).
    ///
    /// [`PromoteGateMode::Absolute`] by default — the pre-#111 run. The
    /// noise-aware gate is opt-in until a paired benchmark on accepts per
    /// wall-clock hour justifies moving the default.
    pub screen_promote_gate: PromoteGateMode,
    /// σ̂ multiplier for [`PromoteGateMode::NoiseAware`]; ignored otherwise.
    pub screen_promote_sigma_k: f64,
    /// Screen threshold mode in force (issue #220).
    ///
    /// [`ScreenThresholdMode::Shared`] — the default — is the pre-#220 run:
    /// one threshold for every candidate family. Per-strategy calibration is
    /// opt-in until a paired benchmark on score improvement per wall hour
    /// justifies moving the default, and `shared` stays available as the arm it
    /// is measured against.
    pub screen_threshold_mode: ScreenThresholdMode,
    /// Minimum share of below-threshold candidates promoted as controls under
    /// per-strategy calibration (issue #220).
    ///
    /// The false-negative measurement the calibration rests on: without it a
    /// tightened threshold is unfalsifiable, because a rejected candidate is
    /// never full-corpus scored. Ignored under the shared threshold.
    pub screen_control_rate: f64,
    /// Promote calls served from the remembered full-corpus baseline before one
    /// must score it fresh again (issue #113).
    ///
    /// `0` — the default — is the pre-#113 run: every promote call carries the
    /// incumbent and re-derives a score the run already knows. Reusing that
    /// score removes ≈20% of a promote call's creature-scores but also removes
    /// the pairing that makes a promote call self-verifying, so it is opt-in and
    /// guarded by [`Self::baseline_drift_epsilon`].
    pub baseline_reverify_interval: u64,
    /// Absolute baseline-score drift that aborts the run (issue #113).
    ///
    /// `None` (the default) auto-tunes from corpus size and Phase-0 error via
    /// [`crate::baseline::tuned_baseline_drift_epsilon`] — Lamarck owns the
    /// tolerance so hosts never need a competing override. `Some(ε)` forces an
    /// absolute value (expert / A/B only). Accept safety is the paired re-score
    /// path, not this epsilon.
    pub baseline_drift_epsilon: Option<f64>,
    /// Local structural graft store path. `None` disables phase-G replay / recording.
    pub grafts_path: Option<PathBuf>,
    /// Wall-clock budget for phase-G graft replay. `None` → 10% of [`Self::timeout`].
    pub graft_replay_budget: Option<Duration>,
    /// Backprop learning-rate override for candidate proposal (issue #75 A/B).
    /// `None` keeps the [`BackpropConfig::default`] rate.
    pub backprop_learning_rate: Option<f64>,
    /// Focus-dependent entries the cross-experiment analysis memo may hold
    /// (issue #106). `0` disables memoisation and recomputes every experiment.
    pub analysis_memo_entries: usize,
    /// Override for [`BackpropConfig::maximum_bias_adjustment_scale`], the ±cap
    /// on one `backprop` bias proposal (issue #96 A/B).
    ///
    /// On a creature whose focus carries a saturating blame mass the proposal
    /// hits this cap at every learning rate, so the cap — not the rate — is the
    /// knob that moves the step. `None` keeps the [`BackpropConfig::default`]
    /// cap of `10.0`.
    pub backprop_max_bias_adjustment_scale: Option<f64>,
    /// Worker threads folding record chunks in the two analysis scans
    /// (issue #107). The result does not depend on this value — the chunk
    /// partition and merge order are fixed — but the wall clock does.
    pub analysis_threads: usize,
    /// Skip candidates already known to have failed (issue #69).
    ///
    /// **Off by default.** The feature has to prove it saves more scorer time
    /// than it costs before it becomes the default.
    pub failed_cache: bool,
    /// Size cap on the failed-candidate cache (`0` disables the cache).
    pub failed_cache_max_entries: usize,
    /// Age bound on failed-candidate entries (`0` = no age bound).
    pub failed_cache_max_age_seconds: u64,
    /// Absolute bound for near-duplicate candidate matching.
    pub failed_cache_tolerance_abs: f64,
    /// Relative bound for near-duplicate candidate matching.
    pub failed_cache_tolerance_rel: f64,
    /// Milliseconds cumulative cache overhead must exceed cumulative estimated
    /// savings by before an experiment counts as net-negative (issue #92).
    pub failed_cache_stand_down_margin_ms: f64,
    /// Consecutive net-negative experiments before the cache stands down for
    /// the rest of the run. `0` disables the guardrail.
    pub failed_cache_stand_down_window: usize,
    /// Resident-footprint ceiling in bytes, enforced by eviction. `0` disables
    /// the ceiling; the entry cap still bounds the cache.
    pub failed_cache_max_bytes: usize,
    /// Whether Lamarck asks the scorer to host a batch as one cohort
    /// (`--scorer-cohort`, issue #306).
    ///
    /// Opt-in: [`ScorerCohortMode::Off`] is today's directory mode on every
    /// call and the arm the cohort modes are measured against. The mode only
    /// selects which scorer code path produces the numbers; it is carried here
    /// so the run header can record the arm.
    pub scorer_cohort: ScorerCohortMode,
}

impl LamarckConfig {
    /// Worker threads for the analysis scans, validated.
    ///
    /// Zero workers is a configuration fault, reported rather than silently
    /// clamped to one: a run that quietly ignored the flag would invalidate the
    /// A/B it was set for.
    pub fn analysis_threads(&self) -> Result<usize, String> {
        if self.analysis_threads == 0 {
            return Err("--analysis-threads must be at least 1 (got 0)".to_string());
        }
        Ok(self.analysis_threads)
    }

    /// Focus neurons per experiment, validated (issue #109).
    ///
    /// Zero focuses is a configuration fault, reported rather than silently
    /// clamped to one: an experiment with no focus has nothing to propose
    /// against, and a run that quietly ignored the flag would invalidate the
    /// A/B it was set for.
    pub fn focus_count(&self) -> Result<usize, String> {
        if self.focus_count == 0 {
            return Err("--focus-count must be at least 1 (got 0)".to_string());
        }
        Ok(self.focus_count)
    }

    /// Follow-up budget for this run, validated (issue #219).
    ///
    /// `None` when follow-ups are off. A positive candidate cap with a zero
    /// experiment span is a configuration fault, reported rather than clamped:
    /// a burst that may span no experiment can never emit anything, and a run
    /// that quietly ignored the flag would invalidate the A/B it was set for.
    pub fn followup_budget(&self) -> Result<Option<FollowUpBudget>, String> {
        if self.followup_candidates == 0 {
            return Ok(None);
        }
        if self.followup_experiments == 0 {
            return Err(
                "--followup-experiments must be at least 1 when --followup-candidates is set (got 0)"
                    .to_string(),
            );
        }
        Ok(Some(FollowUpBudget {
            candidates: self.followup_candidates,
            experiments: self.followup_experiments,
        }))
    }

    /// Focus-neighbourhood limits for this run, validated (issue #222).
    ///
    /// `None` when expansion is off. A positive neuron cap with a zero edge
    /// budget, a zero radius or a zero experiment allowance is a configuration
    /// fault, reported rather than clamped: each of those makes the region
    /// unreachable, and a run that quietly ignored the flag would invalidate the
    /// A/B it was set for.
    pub fn focus_neighbourhood_limits(&self) -> Result<Option<NeighbourhoodLimits>, String> {
        if self.focus_neighbourhood_neurons == 0 {
            return Ok(None);
        }
        for (value, flag) in [
            (
                self.focus_neighbourhood_edges,
                "--focus-neighbourhood-edges",
            ),
            (
                self.focus_neighbourhood_radius,
                "--focus-neighbourhood-radius",
            ),
            (
                self.focus_neighbourhood_experiments,
                "--focus-neighbourhood-experiments",
            ),
        ] {
            if value == 0 {
                return Err(format!(
                    "{flag} must be at least 1 when --focus-neighbourhood-neurons is set (got 0)"
                ));
            }
        }
        Ok(Some(NeighbourhoodLimits {
            neurons: self.focus_neighbourhood_neurons,
            edges: self.focus_neighbourhood_edges,
            radius: self.focus_neighbourhood_radius,
            accepts: self.focus_neighbourhood_accepts,
            experiments: self.focus_neighbourhood_experiments,
        }))
    }

    /// Promote gate for this run, validated (issue #111).
    ///
    /// A σ̂ multiplier that is not finite and strictly positive is a
    /// configuration fault, reported rather than silently reverting to the
    /// default: a run that quietly ignored the flag would invalidate the
    /// paired benchmark it was set for.
    pub fn promote_gate(&self) -> Result<PromoteGate, String> {
        match self.screen_promote_gate {
            PromoteGateMode::Absolute => Ok(PromoteGate::absolute(self.screen_promote_threshold)),
            PromoteGateMode::NoiseAware => {
                let k = self.screen_promote_sigma_k;
                if !k.is_finite() || k <= 0.0 {
                    return Err(format!(
                        "--screen-promote-sigma-k must be finite and greater than 0 (got {k})"
                    ));
                }
                Ok(PromoteGate::noise_aware(self.screen_promote_threshold, k))
            }
        }
    }

    /// Screen-threshold policy for this run, validated (issue #220).
    ///
    /// A control rate outside `[0, 1)` is a configuration fault, and so is a
    /// **zero** rate under per-strategy calibration: the control sample is what
    /// makes a tightened threshold falsifiable, so a calibrated run that
    /// promotes no controls cannot measure the false negatives it is creating.
    /// Both are reported rather than silently replaced by the default — a run
    /// that quietly ignored the flag would invalidate the A/B it was set for.
    pub fn screen_threshold_policy(&self) -> Result<ScreenThresholdPolicy, String> {
        let rate = self.screen_control_rate;
        if !rate.is_finite() || !(0.0..1.0).contains(&rate) {
            return Err(format!(
                "--screen-control-rate must be at least 0 and less than 1 (got {rate})"
            ));
        }
        if self.screen_threshold_mode.is_per_strategy() && rate <= 0.0 {
            return Err("--screen-control-rate must be greater than 0 under \
                 --screen-threshold-mode per-strategy: without control promotions the \
                 calibrated thresholds cannot measure their own false negatives"
                .to_string());
        }
        Ok(ScreenThresholdPolicy {
            mode: self.screen_threshold_mode,
            control_rate: rate,
        })
    }

    /// Strategy-allocation policy for this run, validated (issue #218).
    ///
    /// An exploration floor outside `[0, 1]` or a decay outside `(0, 1]` is a
    /// configuration fault, reported rather than silently replaced by the
    /// default: a run that quietly ignored the flag would invalidate the A/B it
    /// was set for. Both are validated whatever the mode, so a typo in an
    /// adaptive knob cannot hide behind a fixed-mode run.
    pub fn strategy_allocation_policy(&self) -> Result<AllocationPolicy, String> {
        let floor = self.strategy_exploration_floor;
        if !floor.is_finite() || !(0.0..=1.0).contains(&floor) {
            return Err(format!(
                "--strategy-exploration-floor must be between 0 and 1 (got {floor})"
            ));
        }
        let decay = self.strategy_evidence_decay;
        if !decay.is_finite() || decay <= 0.0 || decay > 1.0 {
            return Err(format!(
                "--strategy-evidence-decay must be greater than 0 and at most 1 (got {decay})"
            ));
        }
        Ok(AllocationPolicy {
            mode: self.strategy_allocation,
            exploration_floor: floor,
            evidence_decay: decay,
        })
    }

    /// Operator-prior policy for this run, validated (issue #221).
    ///
    /// A half-life that is not finite and positive, or that exceeds the maximum
    /// age past which a prior carries nothing, is a configuration fault. It is
    /// reported rather than silently replaced: a run that quietly ignored the
    /// knob would invalidate the A/B it was set for. Validated under both
    /// modes, so a typo cannot hide behind a cold-start run.
    pub fn strategy_priors_policy(&self) -> Result<PriorsPolicy, String> {
        let half_life = self.strategy_priors_half_life_hours;
        if !half_life.is_finite() || half_life <= 0.0 {
            return Err(format!(
                "--strategy-priors-half-life-hours must be finite and greater than 0 (got {half_life})"
            ));
        }
        if half_life > STRATEGY_PRIORS_MAX_AGE_HOURS {
            return Err(format!(
                "--strategy-priors-half-life-hours must be at most the {STRATEGY_PRIORS_MAX_AGE_HOURS}h maximum prior age (got {half_life})"
            ));
        }
        Ok(PriorsPolicy {
            mode: self.strategy_priors,
            path: self
                .strategy_priors_path
                .clone()
                .unwrap_or_else(|| priors_path(&self.output_dir)),
            half_life_hours: half_life,
        })
    }

    /// Baseline-reuse policy for this run, validated (issue #113).
    ///
    /// When [`Self::baseline_drift_epsilon`] is `None`, the epsilon is
    /// auto-tuned from `records` and `error_scale` (pass the Phase-0 error when
    /// known; otherwise a prior of `1.0`). An explicit non-finite or negative
    /// override is a configuration fault — never silently replaced.
    pub fn baseline_reuse_policy(
        &self,
        records: u64,
        error_scale: f64,
    ) -> Result<BaselineReusePolicy, String> {
        Ok(BaselineReusePolicy {
            interval: self.baseline_reverify_interval,
            drift_epsilon: resolve_baseline_drift_epsilon(
                self.baseline_drift_epsilon,
                records,
                error_scale,
            )?,
        })
    }

    /// Backprop configuration for this run, with the CLI overrides applied.
    ///
    /// An override that is not finite and strictly positive is a configuration
    /// fault, reported as an error rather than silently reverting to the
    /// default — a run that quietly ignored the flag would invalidate the A/B
    /// it was set for.
    pub fn backprop_config(&self) -> Result<BackpropConfig, String> {
        let mut backprop = BackpropConfig::default();
        if let Some(rate) = self.backprop_learning_rate {
            if !rate.is_finite() || rate <= 0.0 {
                return Err(format!(
                    "--backprop-learning-rate must be finite and greater than 0 (got {rate})"
                ));
            }
            backprop.learning_rate = rate;
            backprop.initial_learning_rate = rate;
        }
        if let Some(cap) = self.backprop_max_bias_adjustment_scale {
            if !cap.is_finite() || cap <= 0.0 {
                return Err(format!(
                    "--backprop-max-bias-adjustment-scale must be finite and greater than 0 (got {cap})"
                ));
            }
            backprop.maximum_bias_adjustment_scale = cap;
        }
        Ok(backprop)
    }

    /// Guardrail knobs for the failed-candidate cache's economics (issue #92).
    pub fn cache_economics_config(&self) -> CacheEconomicsConfig {
        CacheEconomicsConfig {
            stand_down_margin_ms: self.failed_cache_stand_down_margin_ms,
            stand_down_window: self.failed_cache_stand_down_window,
            max_resident_bytes: self.failed_cache_max_bytes,
        }
    }
}

impl Default for LamarckConfig {
    fn default() -> Self {
        Self {
            creature: PathBuf::from("creature.json"),
            training_data: PathBuf::from("training"),
            timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECONDS),
            max_experiments: None,
            candidates: DEFAULT_CANDIDATE_COUNT,
            scale_candidate_quotas: true,
            // Opt-in: the fixed literals are the arm derived budgets have to
            // beat on improvement per wall hour (issue #223).
            scale_budgets: ScaleBudgetMode::Fixed,
            // Opt-in: the pre-#218 round-robin split is the arm adaptive
            // allocation has to beat on improvement per wall hour.
            strategy_allocation: StrategyAllocationMode::Fixed,
            strategy_exploration_floor: DEFAULT_STRATEGY_EXPLORATION_FLOOR,
            strategy_evidence_decay: DEFAULT_STRATEGY_EVIDENCE_DECAY,
            // Opt-in: a cold start is the arm prior-seeded runs are measured
            // against, so nothing is read or written until it is asked for.
            strategy_priors: StrategyPriorsMode::Off,
            strategy_priors_path: None,
            strategy_priors_half_life_hours: DEFAULT_STRATEGY_PRIORS_HALF_LIFE_HOURS,
            min_improvement: DEFAULT_MIN_IMPROVEMENT,
            seed: None,
            quantise_factor: None,
            scorer_path: PathBuf::from("rust_scorer"),
            output_dir: PathBuf::from("."),
            preserve_losers: false,
            // Full observations once/day is fine for GRQ; `--quick` is smoke-only.
            stats_mode: StatsMode::Full,
            quick_sample_records: DEFAULT_QUICK_SAMPLE_RECORDS,
            focus_neuron: None,
            focus_policy: FocusPolicy::Weighted,
            focus_count: DEFAULT_FOCUS_COUNT,
            focus_neighbourhood_neurons: DEFAULT_FOCUS_NEIGHBOURHOOD_NEURONS,
            focus_neighbourhood_edges: DEFAULT_FOCUS_NEIGHBOURHOOD_EDGES,
            focus_neighbourhood_radius: DEFAULT_FOCUS_NEIGHBOURHOOD_RADIUS,
            focus_neighbourhood_accepts: DEFAULT_FOCUS_NEIGHBOURHOOD_ACCEPTS,
            focus_neighbourhood_experiments: DEFAULT_FOCUS_NEIGHBOURHOOD_EXPERIMENTS,
            compute_correlations: false,
            max_consecutive_scorer_failures: DEFAULT_MAX_CONSECUTIVE_SCORER_FAILURES,
            phase0_parity: true,
            structural_only: false,
            mirrored_sampling: true,
            neutral_prune: false,
            // Opt-in: follow-up probes buy scorer slots the ordinary batch did
            // not ask for, so the pre-#219 run is the default arm.
            followup_candidates: DEFAULT_FOLLOWUP_CANDIDATES,
            followup_experiments: DEFAULT_FOLLOWUP_EXPERIMENTS,
            screen_sample_rate: Some(DEFAULT_SCREEN_SAMPLE_RATE),
            screen_promote_threshold: DEFAULT_SCREEN_PROMOTE_THRESHOLD,
            screen_promote_gate: PromoteGateMode::Absolute,
            screen_promote_sigma_k: DEFAULT_SCREEN_PROMOTE_SIGMA_K,
            // Opt-in: the pre-#220 run gates every family on one threshold, and
            // that is the arm per-strategy calibration has to beat.
            screen_threshold_mode: ScreenThresholdMode::Shared,
            screen_control_rate: DEFAULT_SCREEN_CONTROL_RATE,
            // Opt-in: the pre-#113 run pairs every promote call with a freshly
            // scored incumbent, and that pairing is a guard as well as a cost.
            baseline_reverify_interval: 0,
            baseline_drift_epsilon: None,
            grafts_path: None,
            graft_replay_budget: None,
            backprop_learning_rate: None,
            analysis_memo_entries: DEFAULT_ANALYSIS_MEMO_ENTRIES,
            backprop_max_bias_adjustment_scale: None,
            analysis_threads: DEFAULT_ANALYSIS_THREADS,
            failed_cache: false,
            failed_cache_max_entries: DEFAULT_FAILED_CACHE_MAX_ENTRIES,
            failed_cache_max_age_seconds: DEFAULT_FAILED_CACHE_MAX_AGE_SECONDS,
            failed_cache_tolerance_abs: DEFAULT_FAILED_CACHE_TOLERANCE_ABS,
            failed_cache_tolerance_rel: DEFAULT_FAILED_CACHE_TOLERANCE_REL,
            failed_cache_stand_down_margin_ms: DEFAULT_CACHE_STAND_DOWN_MARGIN_MS,
            failed_cache_stand_down_window: DEFAULT_CACHE_STAND_DOWN_WINDOW,
            failed_cache_max_bytes: DEFAULT_CACHE_MAX_RESIDENT_BYTES,
            scorer_cohort: ScorerCohortMode::Off,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Issue #109: the default is one focus per experiment — the pre-#109 run.
    #[test]
    fn focus_count_defaults_to_one_and_rejects_zero() {
        let config = LamarckConfig::default();
        assert_eq!(config.focus_count, DEFAULT_FOCUS_COUNT);
        assert_eq!(config.focus_count(), Ok(1));

        let three = LamarckConfig {
            focus_count: 3,
            ..LamarckConfig::default()
        };
        assert_eq!(three.focus_count(), Ok(3));

        // Zero focuses proposes nothing at all, so it is a fault, not a clamp.
        let none = LamarckConfig {
            focus_count: 0,
            ..LamarckConfig::default()
        };
        let err = none.focus_count().expect_err("zero is rejected");
        assert!(err.contains("--focus-count"), "error names the flag: {err}");
    }

    /// Issue #222: focus-neighbourhood expansion is off by default, and a
    /// region nothing can reach is a fault rather than a silent disabling.
    #[test]
    fn focus_neighbourhood_expansion_is_off_by_default_and_rejects_dead_limits() {
        let off = LamarckConfig::default();
        assert_eq!(
            off.focus_neighbourhood_neurons,
            DEFAULT_FOCUS_NEIGHBOURHOOD_NEURONS
        );
        assert_eq!(off.focus_neighbourhood_limits(), Ok(None));

        let on = LamarckConfig {
            focus_neighbourhood_neurons: 3,
            ..LamarckConfig::default()
        };
        assert_eq!(
            on.focus_neighbourhood_limits(),
            Ok(Some(NeighbourhoodLimits {
                neurons: 3,
                edges: DEFAULT_FOCUS_NEIGHBOURHOOD_EDGES,
                radius: DEFAULT_FOCUS_NEIGHBOURHOOD_RADIUS,
                accepts: DEFAULT_FOCUS_NEIGHBOURHOOD_ACCEPTS,
                experiments: DEFAULT_FOCUS_NEIGHBOURHOOD_EXPERIMENTS,
            }))
        );

        for (config, flag) in [
            (
                LamarckConfig {
                    focus_neighbourhood_neurons: 3,
                    focus_neighbourhood_edges: 0,
                    ..LamarckConfig::default()
                },
                "--focus-neighbourhood-edges",
            ),
            (
                LamarckConfig {
                    focus_neighbourhood_neurons: 3,
                    focus_neighbourhood_radius: 0,
                    ..LamarckConfig::default()
                },
                "--focus-neighbourhood-radius",
            ),
            (
                LamarckConfig {
                    focus_neighbourhood_neurons: 3,
                    focus_neighbourhood_experiments: 0,
                    ..LamarckConfig::default()
                },
                "--focus-neighbourhood-experiments",
            ),
        ] {
            let err = config
                .focus_neighbourhood_limits()
                .expect_err("a region nothing can reach is rejected");
            assert!(err.contains(flag), "error names the flag: {err}");
        }
    }

    /// A zero accept trigger is legitimate — it is the explicit-policy arm.
    #[test]
    fn a_zero_accept_trigger_is_accepted_as_the_policy_arm() {
        let policy = LamarckConfig {
            focus_neighbourhood_neurons: 2,
            focus_neighbourhood_accepts: 0,
            ..LamarckConfig::default()
        };
        let limits = policy
            .focus_neighbourhood_limits()
            .expect("a zero trigger is a policy, not a fault")
            .expect("expansion is on");
        assert_eq!(limits.accepts, 0);
    }

    /// Issue #219: follow-ups are off by default, and a burst that may span no
    /// experiment is a fault rather than a silent disabling of the arm.
    #[test]
    fn the_follow_up_budget_is_off_by_default_and_rejects_a_zero_span() {
        let off = LamarckConfig::default();
        assert_eq!(off.followup_candidates, DEFAULT_FOLLOWUP_CANDIDATES);
        assert_eq!(off.followup_budget(), Ok(None));

        let on = LamarckConfig {
            followup_candidates: 6,
            followup_experiments: 3,
            ..LamarckConfig::default()
        };
        assert_eq!(
            on.followup_budget(),
            Ok(Some(FollowUpBudget {
                candidates: 6,
                experiments: 3,
            }))
        );

        // A zero span with a positive cap can emit nothing at all.
        let broken = LamarckConfig {
            followup_candidates: 6,
            followup_experiments: 0,
            ..LamarckConfig::default()
        };
        let err = broken
            .followup_budget()
            .expect_err("a zero span is a configuration fault");
        assert!(
            err.contains("--followup-experiments"),
            "error names the flag: {err}"
        );

        // A zero cap disables the feature whatever the span says.
        let disabled = LamarckConfig {
            followup_candidates: 0,
            followup_experiments: 0,
            ..LamarckConfig::default()
        };
        assert_eq!(disabled.followup_budget(), Ok(None));
    }

    /// Issue #111: the opt-in property. With no new flag set the run gets the
    /// pre-#111 absolute gate at the pre-#111 threshold.
    #[test]
    fn the_promote_gate_defaults_to_the_pre_111_absolute_one() {
        let config = LamarckConfig::default();
        assert_eq!(config.screen_promote_gate, PromoteGateMode::Absolute);
        let gate = config.promote_gate().expect("the default is valid");
        assert_eq!(gate.label(), "absolute");
        assert_eq!(gate.floor(), DEFAULT_SCREEN_PROMOTE_THRESHOLD);
        assert_eq!(gate.sigma_k(), None);
    }

    #[test]
    fn the_noise_aware_gate_carries_the_threshold_as_its_floor() {
        let config = LamarckConfig {
            screen_promote_gate: PromoteGateMode::NoiseAware,
            screen_promote_sigma_k: 4.0,
            screen_promote_threshold: 2e-6,
            ..LamarckConfig::default()
        };
        let gate = config.promote_gate().expect("4.0 is valid");
        assert_eq!(gate.label(), "noise-aware");
        assert_eq!(gate.sigma_k(), Some(4.0));
        assert_eq!(gate.floor(), 2e-6);
    }

    #[test]
    fn a_non_positive_or_non_finite_sigma_k_is_rejected_loudly() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let config = LamarckConfig {
                screen_promote_gate: PromoteGateMode::NoiseAware,
                screen_promote_sigma_k: bad,
                ..LamarckConfig::default()
            };
            let err = config
                .promote_gate()
                .expect_err("invalid k must not fall back to the default");
            assert!(
                err.contains("--screen-promote-sigma-k"),
                "error should name the flag: {err}"
            );
        }
    }

    /// An invalid `k` under the default gate is inert — the flag is unused, so
    /// it must not fail a run that never opted in.
    #[test]
    fn an_unused_sigma_k_does_not_fail_the_absolute_gate() {
        let config = LamarckConfig {
            screen_promote_sigma_k: -1.0,
            ..LamarckConfig::default()
        };
        assert!(config.promote_gate().is_ok());
    }

    /// Issue #113: with no new flag set the run pairs every promote call with a
    /// freshly scored incumbent, exactly as it did before the knob existed.
    #[test]
    fn baseline_reuse_is_off_by_default() {
        let config = LamarckConfig::default();
        assert_eq!(config.baseline_reverify_interval, 0);
        assert!(config.baseline_drift_epsilon.is_none(), "default is auto");
        let policy = config
            .baseline_reuse_policy(2_262_277, 0.65)
            .expect("the default is valid");
        assert!(!policy.is_enabled());
        assert!(
            policy.drift_epsilon >= crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON,
            "auto epsilon must clear the Phase-0 floor"
        );
    }

    #[test]
    fn a_reverify_interval_enables_reuse_and_carries_the_epsilon() {
        let config = LamarckConfig {
            baseline_reverify_interval: 10,
            baseline_drift_epsilon: Some(1e-8),
            ..LamarckConfig::default()
        };
        let policy = config
            .baseline_reuse_policy(1_000, 0.5)
            .expect("10 / 1e-8 is valid");
        assert!(policy.is_enabled());
        assert_eq!(policy.interval, 10);
        assert_eq!(policy.drift_epsilon, 1e-8);
    }

    #[test]
    fn a_negative_or_non_finite_drift_epsilon_is_rejected_loudly() {
        for bad in [-1e-9, f64::NAN, f64::INFINITY] {
            let config = LamarckConfig {
                baseline_reverify_interval: 5,
                baseline_drift_epsilon: Some(bad),
                ..LamarckConfig::default()
            };
            let err = config
                .baseline_reuse_policy(1_000, 0.5)
                .expect_err("invalid epsilon must not fall back to the default");
            assert!(
                err.contains("--baseline-drift-epsilon"),
                "error should name the flag: {err}"
            );
        }
    }

    #[test]
    fn backprop_config_keeps_the_port_default_rate_when_unset() {
        let config = LamarckConfig::default();
        let backprop = config.backprop_config().expect("default rate is valid");
        assert_eq!(
            backprop.learning_rate,
            BackpropConfig::default().learning_rate
        );
    }

    #[test]
    fn backprop_config_applies_the_override_to_both_rate_fields() {
        let config = LamarckConfig {
            backprop_learning_rate: Some(0.001),
            ..LamarckConfig::default()
        };
        let backprop = config.backprop_config().expect("0.001 is valid");
        assert_eq!(backprop.learning_rate, 0.001);
        // Decay/adaptive schedules start from `initial_learning_rate`, so an
        // override that moved only `learning_rate` would silently be undone.
        assert_eq!(backprop.initial_learning_rate, 0.001);
    }

    #[test]
    fn a_larger_rate_proposes_a_proportionally_larger_bias_step() {
        let signal = BiasSignal {
            count: 1.0,
            total_adjusted_bias: 0.5,
            ..BiasSignal::default()
        };
        let small = LamarckConfig {
            backprop_learning_rate: Some(0.001),
            ..LamarckConfig::default()
        }
        .backprop_config()
        .unwrap();
        let large = LamarckConfig {
            backprop_learning_rate: Some(0.01),
            ..LamarckConfig::default()
        }
        .backprop_config()
        .unwrap();
        let small_step = signal.propose(0.0, &small, small.learning_rate) - 0.0;
        let large_step = signal.propose(0.0, &large, large.learning_rate) - 0.0;
        assert!(
            large_step.abs() > small_step.abs() * 5.0,
            "10x rate should move the bias far further: {small_step} vs {large_step}"
        );
    }

    #[test]
    fn backprop_config_keeps_the_port_default_bias_cap_when_unset() {
        let config = LamarckConfig::default();
        let backprop = config.backprop_config().expect("default cap is valid");
        assert_eq!(
            backprop.maximum_bias_adjustment_scale,
            BackpropConfig::default().maximum_bias_adjustment_scale
        );
    }

    #[test]
    fn backprop_config_applies_the_bias_cap_override() {
        let config = LamarckConfig {
            backprop_max_bias_adjustment_scale: Some(0.001),
            ..LamarckConfig::default()
        };
        let backprop = config.backprop_config().expect("0.001 is valid");
        assert_eq!(backprop.maximum_bias_adjustment_scale, 0.001);
        // The cap override must not disturb the weight cap: the #96 A/B varies
        // the bias step alone, and a moved weight cap would confound it.
        assert_eq!(
            backprop.maximum_weight_adjustment_scale,
            BackpropConfig::default().maximum_weight_adjustment_scale
        );
    }

    #[test]
    fn a_smaller_cap_shrinks_a_blame_saturated_bias_step() {
        // Blame mass far above the cap: the step is cap-bound, not rate-bound
        // (issue #96 item 3 — the knob the #75 A/B actually needed).
        let signal = BiasSignal {
            count: 6.0,
            total_adjusted_bias: 6.0 * 2.3e13,
            ..BiasSignal::default()
        };
        let step_at = |cap: f64| {
            let backprop = LamarckConfig {
                backprop_max_bias_adjustment_scale: Some(cap),
                ..LamarckConfig::default()
            }
            .backprop_config()
            .expect("positive cap is valid");
            (signal.propose(0.0, &backprop, backprop.learning_rate) - 0.0).abs()
        };
        for cap in [10.0, 0.01, 1e-6] {
            let step = step_at(cap);
            assert!(
                (step - cap).abs() < cap * 1e-9,
                "saturating blame should pin the step at the ±{cap} cap, got {step}"
            );
        }
    }

    #[test]
    fn a_non_positive_or_non_finite_cap_is_rejected_loudly() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let config = LamarckConfig {
                backprop_max_bias_adjustment_scale: Some(bad),
                ..LamarckConfig::default()
            };
            let err = config
                .backprop_config()
                .expect_err("invalid cap must not fall back to the default");
            assert!(
                err.contains("--backprop-max-bias-adjustment-scale"),
                "error should name the flag: {err}"
            );
        }
    }

    /// Issue #69: the cache must prove itself before it becomes the default, so
    /// an untouched configuration has to leave it off.
    #[test]
    fn failed_cache_is_off_by_default() {
        let config = LamarckConfig::default();
        assert!(!config.failed_cache);
        // The bounds are still populated, so turning the flag on needs no
        // other knob and can never run unbounded.
        assert_eq!(
            config.failed_cache_max_entries,
            DEFAULT_FAILED_CACHE_MAX_ENTRIES
        );
        assert_eq!(
            config.failed_cache_max_age_seconds,
            DEFAULT_FAILED_CACHE_MAX_AGE_SECONDS
        );
        assert_eq!(
            config.failed_cache_tolerance_abs,
            DEFAULT_FAILED_CACHE_TOLERANCE_ABS
        );
        assert_eq!(
            config.failed_cache_tolerance_rel,
            DEFAULT_FAILED_CACHE_TOLERANCE_REL
        );
    }

    /// Issue #92: the guardrail is part of the feature, so turning the cache on
    /// must never leave the run without a stand-down rule or a byte ceiling.
    #[test]
    fn the_economics_guardrail_is_configured_by_default() {
        let guard = LamarckConfig::default().cache_economics_config();
        assert_eq!(
            guard.stand_down_margin_ms,
            DEFAULT_CACHE_STAND_DOWN_MARGIN_MS
        );
        assert_eq!(guard.stand_down_window, DEFAULT_CACHE_STAND_DOWN_WINDOW);
        assert_eq!(guard.max_resident_bytes, DEFAULT_CACHE_MAX_RESIDENT_BYTES);
        assert!(guard.stand_down_window > 0 && guard.max_resident_bytes > 0);
    }

    #[test]
    fn the_default_analysis_thread_count_is_the_documented_one() {
        let threads = LamarckConfig::default()
            .analysis_threads()
            .expect("the default must be valid");
        assert_eq!(threads, DEFAULT_ANALYSIS_THREADS);
        assert!(
            threads >= 1,
            "a run must always have at least one analysis worker"
        );
    }

    #[test]
    fn a_zero_analysis_thread_count_is_rejected_loudly() {
        let config = LamarckConfig {
            analysis_threads: 0,
            ..LamarckConfig::default()
        };
        let err = config
            .analysis_threads()
            .expect_err("zero workers must not fall back to the default");
        assert!(
            err.contains("--analysis-threads"),
            "error names the flag: {err}"
        );
    }

    #[test]
    fn a_non_positive_or_non_finite_rate_is_rejected_loudly() {
        for bad in [0.0, -0.01, f64::NAN, f64::INFINITY] {
            let config = LamarckConfig {
                backprop_learning_rate: Some(bad),
                ..LamarckConfig::default()
            };
            let err = config
                .backprop_config()
                .expect_err("invalid rate must not fall back to the default");
            assert!(
                err.contains("--backprop-learning-rate"),
                "error should name the flag: {err}"
            );
        }
    }
}
