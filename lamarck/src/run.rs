//! End-to-end Lamarck optimisation loop and experiment journal.

use crate::analysis::{ScanBudget, scan_post_focus, scan_pre_focus};
use crate::baseline::{
    BaselineKey, BaselineSource, RememberedBaseline, estimate_corpus_records, training_data_key,
};
use crate::cancel::CancelToken;
use crate::candidates::{
    BatchLimit, Candidate, CandidateBudget, CandidateGenContext, CandidateProvenance,
    CandidateStrategy, candidate_fingerprint, generate_candidate_batch, generate_candidates,
    strategy_mix_summary, write_candidate_batch,
};
use crate::combos::{
    ComboSelectRequest, ComboSelection, StackDampenReport, select_best_with_combinations,
};
use crate::config::LamarckConfig;
use crate::failed_cache::{
    CacheEconomics, EconomicsSummary, ExperimentCost, ExperimentEconomics, FailedCandidateCache,
    Tolerance, filter_and_backfill, insert_failures, load_or_rebuild, scored_candidate_indices,
    snapshot_path, write_snapshot,
};
use crate::focus::{
    FixedFocusSelector, FocusChoice, FocusNeuronStats, FocusPolicy, FocusSelector,
    HighErrorFocusSelector, RandomFocusSelector, UnsaturatedFocusSelector, WeightedFocusSelector,
    attach_focus_blame, attach_learning_to_incoming, build_improvement_signals,
    select_highest_signal, select_highest_signal_excluding, select_random_excluding,
    select_unsaturated_excluding,
};
use crate::followup::{
    BatchContext as FollowUpBatchContext, FollowUpBurst, FollowUpParent, FollowUpPlan,
};
use crate::grafts::{GraftReplayRequest, GraftStore, record_structural_acceptance, replay_grafts};
use crate::log;
use crate::memo::{AnalysisMemo, MemoScope};
use crate::mirror::{MirrorPolicy, axis_failures};
use crate::neighbourhood::{FocusNeighbourhood, NeighbourhoodExpansion, NeighbourhoodLedger};
use crate::observations::ensure_statistics;
use crate::parity::{check_phase0_parity, compute_local_mse};
#[cfg(test)]
use crate::promote_gate::DEFAULT_SCREEN_PROMOTE_SIGMA_K;
use crate::promote_gate::PromoteGateMode;
use crate::scale::{CreatureScale, ResolvedBudgets};
use crate::scorer::improvement;
use crate::scorer::{
    DirectoryScorer, RecordingScorer, ScoreResult, ScoreSample, accepts_improvement,
    log_scorer_batch_stats_against, log_scorer_batch_stats_labeled, screen_promote_decision,
    write_promote_batch, write_promote_batch_without_baseline,
};
use crate::scorer_cost::{ScorerCallPhase, ScorerCallRecord};
use crate::screen_thresholds::{
    ScreenThresholdLedger, ScreenThresholdRecord, ScreenedCandidate, calibrate_screen_batch,
};
use crate::strategy_allocation::{StrategyAllocation, StrategyEvidence, StrategyLedger};
use crate::strategy_priors::{
    PriorConfidence, PriorSeed, PriorSource, PriorsPolicy, StrategyPriors, load_priors,
    write_priors,
};
use crate::structural::{is_input_source, rank_unused_sources};
use crate::tags::{CreatureMeta, LamarckProgress, NeuronOrigin, serialize_creature_with_meta};
use crate::width::{assert_same_width, checked_creature_json_pretty, load_creature};
use neat_core::{TrainingDataConfig, compile_creature};
use rand::SeedableRng;
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// One journal line written to `experiments.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExperimentRecord {
    /// Monotonic experiment number.
    pub experiment_number: u64,
    /// Unix timestamp.
    pub timestamp_unix: u64,
    /// RNG seed for this run (if any).
    pub seed: Option<u64>,
    /// Incumbent creature checksum (uuid or hash).
    pub incumbent_id: String,
    /// Baseline authoritative score.
    pub baseline_score: f64,
    /// Primary focus neuron UUID (the first of [`Self::focus_neurons`]).
    pub focus_neuron: String,
    /// Every focus neuron this experiment proposed against (issue #109).
    ///
    /// Omitted for a single-focus experiment — the pre-#109 shape, where
    /// [`Self::focus_neuron`] already says everything — and absent from
    /// journals written before the field existed. Each candidate's provenance
    /// names the focus it was proposed for, so a winner is attributable to one
    /// member of this set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_neurons: Option<Vec<String>>,
    /// Focus-neuron structure, activation statistics and backprop blame (#70).
    ///
    /// Omitted only when the focus scan did not run for this experiment (and on
    /// journals written before the field existed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_stats: Option<FocusNeuronStats>,
    /// Candidate provenances.
    pub candidates: Vec<CandidateProvenance>,
    /// Candidates the run asked the generator for (`--candidates`).
    ///
    /// Recorded with [`Self::batch_limit`] so `report` can show the achieved
    /// batch size against the budget and say which limit bound it (issue #108).
    /// Absent from journals written before the fields existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidates_requested: Option<usize>,
    /// Why the batch stopped growing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_limit: Option<BatchLimit>,
    /// Candidate slots each strategy was allocated this experiment (#218).
    ///
    /// Present only under `--strategy-allocation adaptive`, and absent from
    /// journals written before the knob existed — in both cases the batch was
    /// split by the fixed quotas and the round-robin fill. A multi-focus
    /// experiment records the slots summed across its focuses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strategy_allocation: Option<StrategyAllocation>,
    /// Authoritative (full-corpus) scores by stem when a promote/full score ran.
    pub scores: std::collections::BTreeMap<String, f64>,
    /// Perturbation axes whose mirrored pair lost in **both** directions (#203).
    ///
    /// Both halves were scored in one call against identical records and
    /// neither improved, so the incumbent is at a local optimum along the axis
    /// and the run stops proposing there until it accepts. Omitted when the
    /// experiment retired no axis, and absent from journals written before the
    /// field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirror_axis_failures: Option<Vec<String>>,
    /// The follow-up burst this experiment carried, when one was live (#219).
    ///
    /// Present on every experiment a burst contributed candidates to — including
    /// one where every probe deduplicated away, so a burst that bought nothing
    /// is as visible as one that bought a win. Omitted when follow-ups are off
    /// (`--followup-candidates 0`), when no burst was live, and from journals
    /// written before the field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow_up: Option<FollowUpBurst>,
    /// The neutral-prune experiment's evidence for this round (issue #305).
    ///
    /// Present only under `--neutral-prune`; absent otherwise and from journals
    /// written before the field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neutral_prune: Option<crate::neutral_prune::NeutralPruneRecord>,
    /// The focus region this experiment proposed into, when one was derived
    /// (issue #222).
    ///
    /// Present only on an experiment whose focus expanded — the root, the
    /// members, the edges the region spans, the accepts that triggered it and
    /// the allowance left. Omitted when expansion is off
    /// (`--focus-neighbourhood-neurons 0`), when the drawn focus did not
    /// qualify, and from journals written before the field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neighbourhood: Option<NeighbourhoodExpansion>,
    /// Screen-phase (subsample) scores by stem when two-phase scoring is enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_scores: Option<std::collections::BTreeMap<String, f64>>,
    /// What the screen tier and the promote gate did this experiment (#111).
    ///
    /// Omitted when no screen phase ran, and absent from journals written
    /// before the field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_tiers: Option<ScreenTierRecord>,
    /// The threshold and calibration model version every candidate in this
    /// batch faced (issue #220).
    ///
    /// Present only under `--screen-threshold-mode per-strategy`, and absent
    /// from journals written before the knob existed — in both cases every
    /// candidate faced the one shared threshold `screenTiers` already records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_thresholds: Option<ScreenThresholdRecord>,
    /// Which baseline decided this experiment's promote call (issue #113).
    ///
    /// `fresh` when the call carried the incumbent and scored it, `remembered`
    /// when it reused the run's carried full-corpus score. Omitted when no
    /// promote call ran, and absent from journals written before the field
    /// existed — so any accept can be traced to the baseline that decided it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_source: Option<BaselineSource>,
    /// Winning stem if accepted.
    pub winner: Option<String>,
    /// Absolute score improvement when accepted.
    pub improvement: Option<f64>,
    /// Whether a candidate was accepted.
    pub accepted: bool,
    /// Analysis elapsed milliseconds.
    pub analysis_ms: u128,
    /// Analysis-memo lookups served from the memo this experiment (issue #106).
    #[serde(default)]
    pub memo_hits: u64,
    /// Analysis-memo lookups that had to be recomputed this experiment.
    #[serde(default)]
    pub memo_misses: u64,
    /// Training-scan milliseconds avoided by memo hits this experiment.
    ///
    /// Counts whole scans skipped, measured on the miss that stored the entry.
    /// A cached output-MAE map saves only the error accumulation inside a scan
    /// that still has to run for the (uncached) learning signal, so it is
    /// deliberately not counted here — this number never over-claims.
    #[serde(default)]
    pub memo_ms_saved: u128,
    /// Scorer elapsed milliseconds (screen + promote when both ran).
    pub scorer_ms: u128,
    /// Every scorer call this experiment made, with its creature count (#112).
    ///
    /// `scorerMs` alone cannot be regressed into a fixed per-call cost and a
    /// marginal per-creature cost, because it sums calls of different sizes.
    /// The per-call breakdown makes that decomposition reproducible from any
    /// journal. Absent from journals written before the field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scorer_calls: Option<Vec<ScorerCallRecord>>,
    /// Scorer error message when the batch failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scorer_error: Option<String>,
    /// Member count of the selected combo (`None` / omitted for pure singles).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combo_members: Option<usize>,
    /// Indices into `candidates` of the accepted winner's members (issue #74).
    ///
    /// Recorded for every acceptance — a single is a one-member list — so the
    /// report can attribute a merged `combo-NNN-kM` win to each member's
    /// strategy. Omitted when nothing was accepted, and absent from journals
    /// written before the field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combo_member_indices: Option<Vec<usize>>,
    /// Combination creatures scored during selection (for dampen tuning).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combos_scored: Option<usize>,
    /// How many scored combos applied stacked-synapse dampening.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combos_dampened: Option<usize>,
    /// Per-target dampen detail for the accepted winner (when any).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combo_dampen: Option<StackDampenReport>,
    /// Proposals dropped this experiment by a failed-candidate cache hit (#91).
    ///
    /// This and the other `cache*` fields are omitted when `--failed-cache` is
    /// off, and are absent from journals written before the cache existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_skipped: Option<usize>,
    /// Proposals dropped as near-duplicates of one already in the batch (#93).
    ///
    /// Held apart from [`Self::cache_skipped`] because the cache is not what
    /// suppressed these — the generator proposed the same mutation twice — and
    /// crediting them to the cache would overstate what it saved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_deduplicated: Option<usize>,
    /// Replacement proposals accepted into the batch to refill it (#91).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_backfilled: Option<usize>,
    /// Live cache entries after this experiment (#91).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_size: Option<usize>,
    /// Milliseconds spent filtering and backfilling the batch (#91).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_lookup_ms: Option<u128>,
    /// Milliseconds spent in the cache's most recent age sweep (#91).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_maintenance_ms: Option<u128>,
    /// Scorer milliseconds this experiment's cache skips are estimated to have
    /// saved (#92).
    ///
    /// Estimated from this run's own measured screen cost — see
    /// [`crate::failed_cache::economics`] for the method and its conservatism.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_saved_ms: Option<f64>,
    /// Milliseconds this experiment spent on cache lookups and maintenance (#92).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_spent_ms: Option<f64>,
    /// Cumulative saved minus spent for the run so far (#92).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_net_cumulative_ms: Option<f64>,
    /// Resident cache bytes after this experiment (#92).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_resident_bytes: Option<usize>,
    /// Milliseconds the startup cache load or journal rebuild cost (#93).
    ///
    /// A one-off run cost rather than an experiment cost, recorded on the first
    /// experiment that ran with the cache on because the run header is written
    /// before the cache is loaded. It belongs in the run's spend total: a
    /// rebuild the cache never earns back is the whole point of the #92
    /// guardrail, so a report that omitted it would flatter the cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_rebuild_ms: Option<u128>,
}

/// Per-experiment admission counts for the screen tier (issue #111).
///
/// Recorded so `report` can price a gate change from the journal alone: an
/// over- or under-promoting gate is visible in the first few experiments of a
/// run rather than at the end of a 45-minute budget.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScreenTierRecord {
    /// Promote gate in force (`absolute` / `noise-aware`).
    pub gate: String,
    /// Candidates the screen tier scored (baseline excluded).
    pub screened: u64,
    /// Candidates admitted to full-corpus scoring.
    ///
    /// Under `--screen-threshold-mode per-strategy` (issue #220) this is the
    /// **post-calibration** count — per-strategy thresholds plus the control
    /// draw — while [`Self::threshold`] stays the shared threshold the batch
    /// gate resolved. `screenThresholds` records what each candidate actually
    /// faced, so the two are read together rather than against each other.
    pub promoted: u64,
    /// Screen Δ a candidate had to clear in this batch.
    ///
    /// The **shared** threshold the batch's gate resolved. Under per-strategy
    /// calibration a candidate faced this scaled by its strategy's multiplier;
    /// `screenThresholds.candidates[].threshold` is the number that judged it.
    pub threshold: f64,
    /// σ̂ estimated for this batch; omitted under the absolute gate and when
    /// the batch was too degenerate to price its own noise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
}

/// Marks a journal line as the one-off run header (issue #71).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RunHeaderKind {
    /// This line is a run header, not an experiment.
    RunHeader,
}

/// Marks a journal line as a Phase-G graft-replay outcome (issue #74).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GraftReplayKind {
    /// This line is a graft-replay outcome, not an experiment.
    GraftReplay,
}

/// One journal line recording the Phase-G graft-replay outcome (issue #74).
///
/// Phase-G runs before the experiment loop and can improve the incumbent
/// without any candidate stem, so its accepts have no experiment record to live
/// on. Journalling them keeps `report` from silently dropping the improvement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GraftReplayRecord {
    /// Discriminates this line from an [`ExperimentRecord`].
    pub record: GraftReplayKind,
    /// Unix timestamp when the phase finished.
    pub timestamp_unix: u64,
    /// Grafts accepted into the incumbent (0 when the replay changed nothing).
    pub grafts_applied: usize,
    /// Whether the replay improved the incumbent.
    pub accepted: bool,
    /// Incumbent score before the replay, when it was scored.
    pub baseline_score: Option<f64>,
    /// Incumbent score after the replay, when it was scored.
    pub score: Option<f64>,
    /// Absolute score improvement when accepted.
    pub improvement: Option<f64>,
    /// Wall-clock milliseconds spent in the phase.
    pub elapsed_ms: u128,
    /// Scorer batches that succeeded during the phase.
    pub scorer_successes: u64,
    /// Scorer batches that failed during the phase.
    pub scorer_failures: u64,
    /// Every scorer call the phase made, with its creature count (#112).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scorer_calls: Option<Vec<ScorerCallRecord>>,
    /// Failure message when the phase aborted instead of completing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_error: Option<String>,
}

/// Marks a journal line as scorer calls made outside any experiment (#112).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ScorerCallsKind {
    /// This line carries scorer calls, not an experiment.
    ScorerCalls,
}

/// One journal line carrying scorer calls that belong to no experiment (#112).
///
/// The Phase-0 baseline call is the standing example: it runs before the first
/// experiment, so it has no experiment record to live on. Journalling it on its
/// own line is what lets the fixed-cost regression be fitted to *every* call a
/// run made rather than to the subset the experiment loop happened to own.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScorerCallsRecord {
    /// Discriminates this line from an [`ExperimentRecord`].
    pub record: ScorerCallsKind,
    /// Unix timestamp when the line was written.
    pub timestamp_unix: u64,
    /// Which part of the run made these calls (`phase0` / `trailing`).
    pub stage: String,
    /// The calls themselves, in the order they were made.
    pub calls: Vec<ScorerCallRecord>,
}

/// Where the effective RNG seed came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SeedSource {
    /// The seed was supplied by the caller (`--seed`).
    Supplied,
    /// The seed was drawn from OS entropy and recorded for replay.
    Drawn,
}

/// Run knobs recorded in the journal header so a run can be replayed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RunConfigRecord {
    /// Supplied incumbent creature path.
    pub creature: PathBuf,
    /// Training-data directory.
    pub training_data: PathBuf,
    /// Scorer binary path.
    pub scorer_path: PathBuf,
    /// Wall-clock budget in seconds.
    pub timeout_seconds: u64,
    /// Experiment cap when one was configured (`--max-experiments`).
    #[serde(default)]
    pub max_experiments: Option<u64>,
    /// Candidates generated per experiment.
    pub candidates: usize,
    /// Scale-sensitive budget mode in force (`fixed` / `derived`, issue #223).
    ///
    /// `None` in journals written before the knob existed — those ran the fixed
    /// literals, which are still the default.
    #[serde(default)]
    pub scale_budgets: Option<String>,
    /// Strategy allocation in force (`fixed` / `adaptive`, issue #218).
    ///
    /// `None` in journals written before the knob existed — those ran the
    /// fixed round-robin split, which is still the default.
    #[serde(default)]
    pub strategy_allocation: Option<String>,
    /// Exploration floor the adaptive allocator reserved; `None` under fixed,
    /// where nothing is reserved because nothing is allocated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strategy_exploration_floor: Option<f64>,
    /// Per-experiment evidence decay in force.
    ///
    /// Recorded under **both** modes: the strategy ledger accumulates on a
    /// fixed-allocation run too, so a report replaying that journal has to
    /// decay it exactly as the run did or the two A/B arms are priced on
    /// different estimators. `None` only in journals written before the knob
    /// existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strategy_evidence_decay: Option<f64>,
    /// Operator-prior mode in force (`off` / `seed`, issue #221).
    ///
    /// `None` in journals written before the knob existed — those started
    /// cold, which is still the default.
    #[serde(default)]
    pub strategy_priors: Option<String>,
    /// Half-life of prior confidence in hours; `None` under `off`, where
    /// nothing is read and so nothing is discounted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strategy_priors_half_life_hours: Option<f64>,
    /// Absolute score delta required for acceptance.
    pub min_improvement: f64,
    /// Screen subsample rate (`None` = full-corpus scoring only).
    pub screen_sample_rate: Option<f64>,
    /// Minimum sample-score delta to promote to full-corpus scoring.
    ///
    /// Under the noise-aware gate this is the gate's absolute floor.
    pub screen_promote_threshold: f64,
    /// Promote gate in force (`absolute` / `noise-aware`, issue #111).
    ///
    /// `None` in journals written before the gate was a knob — those ran the
    /// absolute gate, which is still the default.
    #[serde(default)]
    pub screen_promote_gate: Option<String>,
    /// σ̂ multiplier the noise-aware gate used; `None` under the absolute gate.
    #[serde(default)]
    pub screen_promote_sigma_k: Option<f64>,
    /// Screen threshold mode in force (`shared` / `per-strategy`, issue #220).
    ///
    /// `None` in journals written before the knob existed — those ran the one
    /// shared threshold, which is still the default.
    #[serde(default)]
    pub screen_threshold_mode: Option<String>,
    /// Minimum control-promotion rate; `None` under the shared threshold,
    /// where nothing is calibrated and so nothing needs a control sample.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_control_rate: Option<f64>,
    /// Promote calls served from a remembered baseline before one is scored
    /// fresh (`--baseline-reverify-interval`, issue #113).
    ///
    /// `0` — the default, and what a journal written before the knob existed
    /// reports — means every promote call carried the incumbent.
    #[serde(default)]
    pub baseline_reverify_interval: u64,
    /// Baseline score drift that aborts the run (effective value after auto-tune).
    #[serde(default)]
    pub baseline_drift_epsilon: f64,
    /// True when the drift epsilon was auto-tuned (flag omitted).
    #[serde(default)]
    pub baseline_drift_epsilon_auto: bool,
    /// Pinned focus neuron UUID when set.
    pub focus_neuron: Option<String>,
    /// Focus selection policy label.
    pub focus_policy: String,
    /// Focus neurons proposed against per experiment (`--focus-count`, #109).
    ///
    /// `0` in journals written before the knob existed; a real run always
    /// records at least 1. This is the **configured** flag: under
    /// `--scale-budgets derived` the run resolves its own focus count from the
    /// creature and records that separately under `budgets.focusCount` (issue
    /// #223), so an A/B arm stays identifiable from the configuration alone.
    #[serde(default)]
    pub focus_count: usize,
    /// Adjacent neurons a focus region could hold (`0` = off, issue #222).
    ///
    /// `0` — the default, and what a journal written before the knob existed
    /// reports — is the isolated-focus arm: no focus expanded into a region.
    #[serde(default)]
    pub focus_neighbourhood_neurons: usize,
    /// Edges one region expansion could traverse (issue #222).
    ///
    /// This and the three knobs below are recorded only when expansion was on,
    /// so a journal never implies a region the run could not have derived.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_neighbourhood_edges: Option<usize>,
    /// Graph radius a region could reach (issue #222).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_neighbourhood_radius: Option<usize>,
    /// Acceptances a focus had to earn before expanding (issue #222).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_neighbourhood_accepts: Option<u32>,
    /// Experiments one root could steer per accept it earned (issue #222).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_neighbourhood_experiments: Option<usize>,
    /// Observations mode label (`full` / `quick`).
    pub stats_mode: String,
    /// Record cap for quick-mode analysis sampling.
    pub quick_sample_records: u64,
    /// Whether input×input correlations were computed.
    pub compute_correlations: bool,
    /// Whether only structural growth candidates were generated.
    pub structural_only: bool,
    /// Follow-up candidates each accepted win could spend (issue #219).
    ///
    /// `0` — the default, and what a journal written before the knob existed
    /// reports — is the off arm: no accept emitted a local follow-up search.
    #[serde(default)]
    pub followup_candidates: usize,
    /// Experiments one follow-up burst could span (issue #219).
    #[serde(default)]
    pub followup_experiments: usize,
    /// Whether the neutral-prune experiment was on (issue #305).
    #[serde(default)]
    pub neutral_prune: bool,
    /// Whether the Phase-0 parity gate ran.
    pub phase0_parity: bool,
    /// Whether rejected candidate directories were kept.
    pub preserve_losers: bool,
    /// Consecutive scorer failures tolerated before aborting.
    pub max_consecutive_scorer_failures: u32,
    /// Structural graft store path when phase-G was enabled.
    pub grafts_path: Option<PathBuf>,
    /// Explicit phase-G replay budget in seconds when set.
    pub graft_replay_budget_seconds: Option<u64>,
    /// Backprop learning rate in force for this run (issue #75 A/B arms).
    #[serde(default)]
    pub backprop_learning_rate: Option<f64>,
    /// Backprop bias-step cap in force for this run (issue #96 A/B arm).
    #[serde(default)]
    pub backprop_max_bias_adjustment_scale: Option<f64>,
    /// Analysis-memo entry cap in force for this run (`0` = memo off, #106).
    #[serde(default)]
    pub analysis_memo_entries: usize,
    /// Analysis worker threads in force for this run (issue #107).
    ///
    /// The scans are bit-identical at every thread count, so this identifies a
    /// wall-clock arm — a parallel run that is *slower* than serial is visible
    /// from the journal alone, without guessing what the host chose.
    #[serde(default)]
    pub analysis_threads: usize,
    /// Whether the failed-candidate cache was on (issue #69).
    #[serde(default, skip_serializing_if = "is_false")]
    pub failed_cache: bool,
    /// Failed-candidate size cap when the cache was on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_cache_max_entries: Option<usize>,
    /// Failed-candidate age bound in seconds when the cache was on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_cache_max_age_seconds: Option<u64>,
    /// Near-duplicate absolute tolerance when the cache was on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_cache_tolerance_abs: Option<f64>,
    /// Near-duplicate relative tolerance when the cache was on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_cache_tolerance_rel: Option<f64>,
    /// Net-negative margin the stand-down guardrail used (issue #92).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_cache_stand_down_margin_ms: Option<f64>,
    /// Consecutive net-negative experiments the guardrail allowed (issue #92).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_cache_stand_down_window: Option<usize>,
    /// Resident-footprint ceiling in bytes when the cache was on (issue #92).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_cache_max_bytes: Option<usize>,
    /// `--scorer-cohort` arm in force (`off`, `screen` or `all`; issue #306).
    ///
    /// The mode changes which scorer code path produces the recorded scores, so
    /// the journal must identify the arm. `None` — what a journal written
    /// before the knob existed reports — ran with the scorer's directory mode,
    /// i.e. `off`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scorer_cohort: Option<String>,
}

/// `skip_serializing_if` helper for a flag that is omitted when unset.
fn is_false(value: &bool) -> bool {
    !*value
}

impl RunConfigRecord {
    /// Capture the reproducible knobs of a [`LamarckConfig`].
    ///
    /// `drift_epsilon` is the effective tolerance after auto-tune (or the
    /// explicit override). Journal readers always see the number the run used.
    pub fn from_config(config: &LamarckConfig, drift_epsilon: f64) -> Self {
        let neighbourhood_on = config.focus_neighbourhood_neurons > 0;
        Self {
            creature: config.creature.clone(),
            training_data: config.training_data.clone(),
            scorer_path: config.scorer_path.clone(),
            timeout_seconds: config.timeout.as_secs(),
            max_experiments: config.max_experiments,
            candidates: config.candidates,
            scale_budgets: Some(config.scale_budgets.label().to_string()),
            strategy_allocation: Some(config.strategy_allocation.label().to_string()),
            // Recorded only when they are actually in force, so a journal never
            // implies a knob the run did not use.
            strategy_exploration_floor: config
                .strategy_allocation
                .is_adaptive()
                .then_some(config.strategy_exploration_floor),
            strategy_evidence_decay: Some(config.strategy_evidence_decay),
            strategy_priors: Some(config.strategy_priors.label().to_string()),
            strategy_priors_half_life_hours: config
                .strategy_priors
                .is_enabled()
                .then_some(config.strategy_priors_half_life_hours),
            min_improvement: config.min_improvement,
            screen_sample_rate: config.screen_sample_rate,
            screen_promote_threshold: config.screen_promote_threshold,
            screen_promote_gate: Some(config.screen_promote_gate.label().to_string()),
            // Recorded only when it is actually in force, so a journal never
            // implies a knob the run did not use.
            screen_promote_sigma_k: match config.screen_promote_gate {
                PromoteGateMode::Absolute => None,
                PromoteGateMode::NoiseAware => Some(config.screen_promote_sigma_k),
            },
            screen_threshold_mode: Some(config.screen_threshold_mode.label().to_string()),
            // Recorded only when calibration is in force, so a journal never
            // implies a control sample the run did not promote.
            screen_control_rate: config
                .screen_threshold_mode
                .is_per_strategy()
                .then_some(config.screen_control_rate),
            baseline_reverify_interval: config.baseline_reverify_interval,
            baseline_drift_epsilon: drift_epsilon,
            baseline_drift_epsilon_auto: config.baseline_drift_epsilon.is_none(),
            focus_neuron: config.focus_neuron.clone(),
            focus_policy: config.focus_policy.label().to_string(),
            focus_count: config.focus_count,
            focus_neighbourhood_neurons: config.focus_neighbourhood_neurons,
            focus_neighbourhood_edges: neighbourhood_on.then_some(config.focus_neighbourhood_edges),
            focus_neighbourhood_radius: neighbourhood_on
                .then_some(config.focus_neighbourhood_radius),
            focus_neighbourhood_accepts: neighbourhood_on
                .then_some(config.focus_neighbourhood_accepts),
            focus_neighbourhood_experiments: neighbourhood_on
                .then_some(config.focus_neighbourhood_experiments),
            stats_mode: config.stats_mode.label().to_string(),
            quick_sample_records: config.quick_sample_records,
            compute_correlations: config.compute_correlations,
            structural_only: config.structural_only,
            followup_candidates: config.followup_candidates,
            // Recorded only when follow-ups are on, so a journal never implies
            // a burst length the run could not have used.
            followup_experiments: if config.followup_candidates > 0 {
                config.followup_experiments
            } else {
                0
            },
            neutral_prune: config.neutral_prune,
            phase0_parity: config.phase0_parity,
            preserve_losers: config.preserve_losers,
            max_consecutive_scorer_failures: config.max_consecutive_scorer_failures,
            grafts_path: config.grafts_path.clone(),
            graft_replay_budget_seconds: config.graft_replay_budget.map(|d| d.as_secs()),
            backprop_learning_rate: config.backprop_learning_rate,
            backprop_max_bias_adjustment_scale: config.backprop_max_bias_adjustment_scale,
            analysis_memo_entries: config.analysis_memo_entries,
            analysis_threads: config.analysis_threads,
            failed_cache: config.failed_cache,
            failed_cache_max_entries: config
                .failed_cache
                .then_some(config.failed_cache_max_entries),
            failed_cache_max_age_seconds: config
                .failed_cache
                .then_some(config.failed_cache_max_age_seconds),
            failed_cache_tolerance_abs: config
                .failed_cache
                .then_some(config.failed_cache_tolerance_abs),
            failed_cache_tolerance_rel: config
                .failed_cache
                .then_some(config.failed_cache_tolerance_rel),
            failed_cache_stand_down_margin_ms: config
                .failed_cache
                .then_some(config.failed_cache_stand_down_margin_ms),
            failed_cache_stand_down_window: config
                .failed_cache
                .then_some(config.failed_cache_stand_down_window),
            failed_cache_max_bytes: config.failed_cache.then_some(config.failed_cache_max_bytes),
            scorer_cohort: Some(config.scorer_cohort.label().to_string()),
        }
    }
}

/// One-off header line written to `experiments.jsonl` at the start of a run.
///
/// The header pins the reproducibility contract: the effective seed (drawn from
/// OS entropy when `--seed` was omitted) plus the run configuration. Replaying
/// with the recorded seed reproduces the RNG stream; because the experiment
/// count is wall-clock bounded and the screen phase is derived from the
/// experiment index, a differently timed replay may still run a different number
/// of experiments.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RunHeaderRecord {
    /// Discriminates this line from an [`ExperimentRecord`].
    pub record: RunHeaderKind,
    /// Unix timestamp at run start.
    pub timestamp_unix: u64,
    /// Effective RNG seed for the run.
    pub seed: u64,
    /// Whether the seed was supplied or drawn.
    pub seed_source: SeedSource,
    /// Lamarck version that wrote the journal.
    pub version: String,
    /// Run configuration knobs.
    pub config: RunConfigRecord,
    /// Dimensions of the creature the run was handed (issue #223).
    ///
    /// `None` only in journals written before #223 — every run since records
    /// them, so a reader never has to infer the scale a run worked at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creature: Option<CreatureDimensionsRecord>,
    /// Budgets resolved from those dimensions and the wall clock (issue #223).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budgets: Option<ResolvedBudgetsRecord>,
    /// IF-condition quantisation the run used (issue #320). `None` only in
    /// journals written before #320.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantise: Option<QuantiseRecord>,
}

/// The per-run IF-condition quantisation factor, how it was chosen and the
/// scheme it belongs to (issue #320).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QuantiseRecord {
    /// Grid factor applied to new or changed IF conditions.
    pub factor: f64,
    /// Whether the factor was drawn from the seed or set by the caller.
    pub source: crate::condition_quantise::FactorSource,
    /// Quantisation scheme identifier.
    pub scheme: String,
}

/// Dimensions of the creature a run was handed (issue #223).
///
/// Journalled for every run so a reader can tell what scale the run worked at
/// without opening the creature file, which may since have been replaced by the
/// evolutionary system that produced it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CreatureDimensionsRecord {
    /// Observation width.
    pub input: usize,
    /// Output width.
    pub output: usize,
    /// Non-input neurons (hidden plus output).
    pub non_input_neurons: usize,
    /// Total neurons, inputs included.
    pub neurons: usize,
    /// Synapse count.
    pub synapses: usize,
    /// Whether the creature is strictly feed-forward.
    pub forward_only: bool,
}

impl From<CreatureScale> for CreatureDimensionsRecord {
    fn from(scale: CreatureScale) -> Self {
        Self {
            input: scale.inputs,
            output: scale.outputs,
            non_input_neurons: scale.non_input_neurons,
            neurons: scale.neurons(),
            synapses: scale.synapses,
            forward_only: scale.forward_only,
        }
    }
}

/// Budgets a run resolved before its first experiment (issue #223).
///
/// These are the numbers the run actually used, not the flags it was given: a
/// default resolved from the wall-clock budget or from the creature's own size
/// is recorded here as the value, never as an absent override.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolvedBudgetsRecord {
    /// Mode the budgets were resolved under (`fixed` / `derived`).
    pub scale_budgets: String,
    /// Candidates generated per experiment.
    pub candidates: usize,
    /// Focus neurons the run was **configured** with (`--focus-count`).
    ///
    /// Under `--scale-budgets derived` the run resolves its own focus count
    /// from the creature, and that resolved value is recorded separately under
    /// `budgets.focusCount` (issue #223) — this field stays the flag, so an
    /// A/B arm remains identifiable from the configuration alone.
    pub focus_count: usize,
    /// Head of the prior ranking re-scored by residual correlation.
    pub residual_shortlist: usize,
    /// Extra unused non-input sources folded in beyond the head.
    pub residual_hidden_extra: usize,
    /// Synthetic probe rows drawn when the corpus has fewer than two records.
    pub synthetic_probe_rows: usize,
    /// Resolved Phase-G graft-replay budget, in milliseconds.
    pub graft_replay_ms: u64,
    /// Wall-clock budget in seconds.
    pub timeout_seconds: u64,
}

impl From<ResolvedBudgets> for ResolvedBudgetsRecord {
    fn from(budgets: ResolvedBudgets) -> Self {
        Self {
            scale_budgets: budgets.mode.label().to_string(),
            candidates: budgets.candidates,
            focus_count: budgets.focus_count,
            residual_shortlist: budgets.residual.shortlist,
            residual_hidden_extra: budgets.residual.hidden_extra,
            synthetic_probe_rows: budgets.residual.synthetic_probes,
            graft_replay_ms: budgets.graft_replay_ms,
            timeout_seconds: budgets.timeout_seconds,
        }
    }
}

impl RunHeaderRecord {
    /// Build a header for the effective seed and captured configuration.
    pub fn new(
        seed: u64,
        seed_source: SeedSource,
        config: RunConfigRecord,
        timestamp_unix: u64,
    ) -> Self {
        Self {
            record: RunHeaderKind::RunHeader,
            timestamp_unix,
            seed,
            seed_source,
            version: env!("CARGO_PKG_VERSION").to_string(),
            config,
            creature: None,
            budgets: None,
            quantise: None,
        }
    }

    /// Record the run's IF-condition quantisation policy (issue #320).
    pub fn with_quantise(mut self, policy: crate::condition_quantise::QuantisePolicy) -> Self {
        self.quantise = Some(QuantiseRecord {
            factor: policy.factor,
            source: policy.source,
            scheme: crate::condition_quantise::SCHEME.to_string(),
        });
        self
    }

    /// Record the creature the run was handed and the budgets it resolved.
    ///
    /// Called on every real run (issue #223): a header without them is a
    /// pre-#223 journal, never a run that chose not to say.
    pub fn with_scale(mut self, scale: CreatureScale, budgets: ResolvedBudgets) -> Self {
        self.creature = Some(scale.into());
        self.budgets = Some(budgets.into());
        self
    }
}

/// Discriminator for a failed-cache stand-down journal line (issue #92).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CacheStandDownKind {
    /// This line is a cache stand-down event, not an experiment.
    CacheStandDown,
}

/// One journal line recording that the failed-candidate cache stopped paying
/// and was taken out of play for the rest of the run (issue #92).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CacheStandDownRecord {
    /// Discriminates this line from an [`ExperimentRecord`].
    pub record: CacheStandDownKind,
    /// Unix timestamp the guardrail fired at.
    pub timestamp_unix: u64,
    /// Experiment the guardrail fired on.
    pub experiment_number: u64,
    /// Cumulative estimated scorer milliseconds saved at that point.
    pub saved_ms: f64,
    /// Cumulative measured milliseconds of cache overhead at that point.
    pub spent_ms: f64,
    /// `saved_ms - spent_ms`.
    pub net_ms: f64,
    /// Consecutive net-negative experiments that triggered the stand-down.
    pub window_experiments: usize,
    /// Margin the net had to be worse than to count as net-negative.
    pub margin_ms: f64,
    /// Live entries the cache gave up.
    pub entries: usize,
    /// The warning line that was logged.
    pub message: String,
}

impl CacheStandDownRecord {
    /// Journal line for a stand-down the economics ledger decided on.
    pub fn new(stand_down: &crate::failed_cache::StandDown, timestamp_unix: u64) -> Self {
        Self {
            record: CacheStandDownKind::CacheStandDown,
            timestamp_unix,
            experiment_number: stand_down.experiment_number,
            saved_ms: stand_down.saved_ms,
            spent_ms: stand_down.spent_ms,
            net_ms: stand_down.net_ms,
            window_experiments: stand_down.window_experiments,
            margin_ms: stand_down.margin_ms,
            entries: stand_down.entries,
            message: stand_down.message(),
        }
    }
}

/// Discriminator for an operator-priors journal line (issue #221).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum StrategyPriorsKind {
    /// This line is a priors seeding event, not an experiment.
    StrategyPriors,
}

/// One journal line recording the operator priors a run opened with (#221).
///
/// Written once, before the first experiment, whenever `--strategy-priors seed`
/// is in force — including when there was nothing usable to seed, which is what
/// makes a cold-looking run distinguishable from one whose priors were refused.
/// `report` replays this line to separate prior-driven evidence from what the
/// run measured for itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StrategyPriorsRecord {
    /// Discriminates this line from an [`ExperimentRecord`].
    pub record: StrategyPriorsKind,
    /// Unix timestamp the priors were read at.
    pub timestamp_unix: u64,
    /// Format version of the file that was read; `None` when none was.
    #[serde(default)]
    pub format_version: Option<String>,
    /// Unix timestamp the priors were written at; `None` when none was read.
    #[serde(default)]
    pub written_unix: Option<u64>,
    /// Confidence applied, and the age / corpus / source factors behind it.
    pub confidence: PriorConfidence,
    /// Evidence actually folded into the ledger, by strategy label.
    pub seeded: BTreeMap<String, StrategyEvidence>,
    /// Arm labels in the file this build does not recognise.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unknown_arms: Vec<String>,
    /// Why no priors were seeded, when a file was present but unusable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected: Option<String>,
}

impl StrategyPriorsRecord {
    /// Journal line for priors that were read and seeded.
    pub fn new(
        priors: &StrategyPriors,
        confidence: &PriorConfidence,
        seed: &PriorSeed,
        timestamp_unix: u64,
    ) -> Self {
        Self {
            record: StrategyPriorsKind::StrategyPriors,
            timestamp_unix,
            format_version: Some(priors.format_version.clone()),
            written_unix: Some(priors.written_unix),
            confidence: *confidence,
            seeded: seed
                .arms
                .iter()
                .map(|(strategy, evidence)| (strategy.label().to_string(), *evidence))
                .collect(),
            unknown_arms: seed.unknown.clone(),
            rejected: None,
        }
    }

    /// Journal line for a run that seeded nothing, and why.
    ///
    /// A missing file is a legitimate cold start; an unreadable or
    /// version-mismatched one is a fault. Both are recorded rather than left to
    /// look like a run that simply had no history.
    pub fn rejected(reason: String, timestamp_unix: u64) -> Self {
        Self {
            record: StrategyPriorsKind::StrategyPriors,
            timestamp_unix,
            // Nothing was read, so nothing is claimed: a file refused *because*
            // its version was wrong must not be reported as this version.
            format_version: None,
            written_unix: None,
            confidence: PriorConfidence {
                age_hours: 0.0,
                age: 0.0,
                corpus: 0.0,
                source: 0.0,
                confidence: 0.0,
            },
            seeded: BTreeMap::new(),
            unknown_arms: Vec::new(),
            rejected: Some(reason),
        }
    }
}

/// One line of `experiments.jsonl`: run header, graft replay or experiment.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum JournalLine {
    /// Run header written once at the start of a run.
    Header(Box<RunHeaderRecord>),
    /// Phase-G graft-replay outcome written once before the loop (issue #74).
    GraftReplay(Box<GraftReplayRecord>),
    /// Scorer calls made outside any experiment (issue #112).
    ScorerCalls(Box<ScorerCallsRecord>),
    /// Failed-cache stand-down event (issue #92).
    CacheStandDown(Box<CacheStandDownRecord>),
    /// Operator priors the run opened with (issue #221).
    StrategyPriors(Box<StrategyPriorsRecord>),
    /// One experiment outcome.
    Experiment(Box<ExperimentRecord>),
}

impl JournalLine {
    /// Parse one journal line, dispatching on the `record` discriminator.
    ///
    /// A line that is none of a valid header, graft replay or experiment is an
    /// error — a malformed journal must never be read as an empty run.
    pub fn parse(line: &str) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct Probe {
            #[serde(default)]
            record: Option<String>,
        }
        let probe: Probe = serde_json::from_str(line).map_err(|e| e.to_string())?;
        match probe.record.as_deref() {
            Some("runHeader") => {
                let header = serde_json::from_str(line).map_err(|e| e.to_string())?;
                Ok(Self::Header(Box::new(header)))
            }
            Some("graftReplay") => {
                let replay = serde_json::from_str(line).map_err(|e| e.to_string())?;
                Ok(Self::GraftReplay(Box::new(replay)))
            }
            Some("scorerCalls") => {
                let calls = serde_json::from_str(line).map_err(|e| e.to_string())?;
                Ok(Self::ScorerCalls(Box::new(calls)))
            }
            Some("cacheStandDown") => {
                let stand_down = serde_json::from_str(line).map_err(|e| e.to_string())?;
                Ok(Self::CacheStandDown(Box::new(stand_down)))
            }
            Some("strategyPriors") => {
                let priors = serde_json::from_str(line).map_err(|e| e.to_string())?;
                Ok(Self::StrategyPriors(Box::new(priors)))
            }
            Some(other) => Err(format!("unknown journal record kind: {other}")),
            None => {
                let record = serde_json::from_str(line).map_err(|e| e.to_string())?;
                Ok(Self::Experiment(Box::new(record)))
            }
        }
    }
}

/// Why the optimisation loop stopped (issue #72).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum StopReason {
    /// The wall-clock budget expired.
    Timeout,
    /// The configured experiment cap was reached.
    MaxExperiments,
    /// `SIGINT`/`SIGTERM` (or a programmatic cancel) asked the run to stop.
    Cancelled,
}

impl StopReason {
    /// Stable lower-case label for logs and journals.
    pub fn label(self) -> &'static str {
        match self {
            Self::Timeout => "timeout",
            Self::MaxExperiments => "max-experiments",
            Self::Cancelled => "cancelled",
        }
    }
}

/// Result of a completed Lamarck run.
#[derive(Debug)]
pub struct RunResult {
    /// Path to `best.json`.
    pub best_path: PathBuf,
    /// Path to `experiments.jsonl`.
    pub journal_path: PathBuf,
    /// Final best score.
    pub best_score: f64,
    /// Experiments attempted.
    pub experiments: u64,
    /// Accepted improvements.
    pub acceptances: u64,
    /// Scorer batch failures.
    pub scorer_failures: u64,
    /// Successful scorer batches.
    pub scorer_successes: u64,
    /// Opening Phase-0 baseline score when recorded.
    pub opening_baseline_score: Option<f64>,
    /// Effective RNG seed used by the run (drawn when `--seed` was omitted).
    pub seed: u64,
    /// Which stopping rule ended the loop.
    pub stop_reason: StopReason,
    /// Failed-candidate cache ledger when the cache was on (issue #92).
    pub cache_economics: Option<EconomicsSummary>,
}

/// The focus selectors an optimisation run keeps across experiments.
///
/// Grouped so the multi-focus draw (issue #109) is one call rather than a
/// policy `match` repeated per focus.
struct FocusSelectors {
    random: RandomFocusSelector,
    unsaturated: UnsaturatedFocusSelector,
    high_error: HighErrorFocusSelector,
    weighted: WeightedFocusSelector,
    fixed: Option<FixedFocusSelector>,
}

impl FocusSelectors {
    /// Select up to `focus_count` distinct focus neurons for one experiment.
    ///
    /// The first focus is drawn exactly as the single-focus path always drew
    /// it, so `focus_count == 1` consumes the same rng stream as before #109.
    /// A pinned `--focus-neuron` yields exactly that neuron. Fewer than
    /// `focus_count` focuses is legitimate — a creature can run out of neurons
    /// carrying a non-zero improvement signal.
    fn select_focus_set(
        &mut self,
        creature: &neat_core::CreatureExport,
        policy: FocusPolicy,
        focus_count: usize,
        signals: &std::collections::HashMap<String, f64>,
        rng: &mut StdRng,
    ) -> Result<Vec<String>, String> {
        if let Some(selector) = self.fixed.as_mut() {
            let uuid = selector.select(creature, rng).ok_or_else(|| {
                format!(
                    "focus neuron '{}' not found (or is an input)",
                    selector.uuid
                )
            })?;
            log::detail(&format!("focus neuron: {uuid} (pinned)"));
            return Ok(vec![uuid]);
        }

        let mut chosen = vec![self.select_primary(creature, policy, signals, rng)?];
        while chosen.len() < focus_count {
            let Some(choice) = self.select_additional(creature, policy, signals, &chosen, rng)
            else {
                log::detail(&format!(
                    "focus set: {} of {focus_count} focuses available on this creature",
                    chosen.len()
                ));
                break;
            };
            log::detail(&format!(
                "focus neuron {}: {} ({})",
                chosen.len() + 1,
                choice.uuid,
                choice.reason
            ));
            chosen.push(choice.uuid);
        }
        Ok(chosen)
    }

    /// Draw the experiment's primary focus (the pre-#109 selection).
    fn select_primary(
        &mut self,
        creature: &neat_core::CreatureExport,
        policy: FocusPolicy,
        signals: &std::collections::HashMap<String, f64>,
        rng: &mut StdRng,
    ) -> Result<String, String> {
        match policy {
            FocusPolicy::Weighted => {
                let choice = self
                    .weighted
                    .select_weighted(creature, signals, rng)
                    .or_else(|| {
                        log::warn("no non-zero improvement signal; falling back to first output");
                        self.high_error
                            .select(creature, rng)
                            .map(|uuid| FocusChoice {
                                uuid,
                                weight: 0.0,
                                reason: "fallback_first_output".into(),
                            })
                    })
                    .ok_or_else(|| "no focus neuron available".to_string())?;
                log::detail(&format!(
                    "focus neuron: {} (weight={:.2}, {})",
                    choice.uuid, choice.weight, choice.reason
                ));
                Ok(choice.uuid)
            }
            FocusPolicy::HighError => {
                let choice = select_highest_signal(signals).or_else(|| {
                    log::warn("no non-zero improvement signal; falling back to first output");
                    self.high_error
                        .select(creature, rng)
                        .map(|uuid| FocusChoice {
                            uuid,
                            weight: 0.0,
                            reason: "fallback_first_output".into(),
                        })
                });
                let choice = choice.ok_or_else(|| "no focus neuron available".to_string())?;
                log::detail(&format!(
                    "focus neuron: {} ({})",
                    choice.uuid, choice.reason
                ));
                Ok(choice.uuid)
            }
            FocusPolicy::Random => {
                let uuid = self
                    .random
                    .select(creature, rng)
                    .ok_or_else(|| "no focus neuron available".to_string())?;
                log::detail(&format!("focus neuron: {uuid}"));
                Ok(uuid)
            }
            FocusPolicy::Unsaturated => {
                let uuid = self
                    .unsaturated
                    .select(creature, rng)
                    .ok_or_else(|| "no focus neuron available".to_string())?;
                log::detail(&format!("focus neuron: {uuid}"));
                Ok(uuid)
            }
        }
    }

    /// Draw one further focus under `policy`, skipping the already-chosen set.
    fn select_additional(
        &mut self,
        creature: &neat_core::CreatureExport,
        policy: FocusPolicy,
        signals: &std::collections::HashMap<String, f64>,
        chosen: &[String],
        rng: &mut StdRng,
    ) -> Option<FocusChoice> {
        match policy {
            FocusPolicy::Weighted => self
                .weighted
                .select_weighted_excluding(creature, signals, chosen, rng),
            FocusPolicy::HighError => select_highest_signal_excluding(signals, chosen),
            FocusPolicy::Random => {
                select_random_excluding(creature, chosen, rng).map(|uuid| FocusChoice {
                    uuid,
                    weight: 0.0,
                    reason: "random".into(),
                })
            }
            FocusPolicy::Unsaturated => {
                select_unsaturated_excluding(creature, chosen, rng).map(|uuid| FocusChoice {
                    uuid,
                    weight: 0.0,
                    reason: "unsaturated".into(),
                })
            }
        }
    }
}

/// Split a candidate budget across `focuses`, largest shares first.
///
/// A single focus keeps the whole budget, so `K = 1` proposes exactly the batch
/// it did before #109. Any remainder goes to the earliest (highest-ranked)
/// focuses rather than being dropped.
fn split_candidate_budget(count: usize, focuses: usize) -> Vec<usize> {
    if focuses == 0 {
        return Vec::new();
    }
    let base = count / focuses;
    let remainder = count % focuses;
    (0..focuses)
        .map(|i| base + usize::from(i < remainder))
        .collect()
}

/// Why a merged multi-focus batch stopped growing (issue #109).
///
/// The batch is one journal line, so the per-focus limits collapse to the one
/// that actually bound it: budget only when every focus filled its share, and
/// otherwise the strictest ceiling any focus hit. A generator that ran dry for
/// one focus must not be reported as a satisfied budget.
fn merge_batch_limits(limits: &[BatchLimit]) -> BatchLimit {
    if limits.contains(&BatchLimit::QuotaCeiling) {
        BatchLimit::QuotaCeiling
    } else if limits.contains(&BatchLimit::Exhausted) {
        BatchLimit::Exhausted
    } else {
        BatchLimit::Budget
    }
}

/// Index of a `candidate-NNN` stem, or `None` for any other stem.
pub(crate) fn candidate_stem_index(stem: &str) -> Option<usize> {
    stem.strip_prefix("candidate-")?.parse().ok()
}

/// The screened batch as the calibrated gate sees it (issue #220).
///
/// One entry per scored candidate — `baseline` is the anchor every Δ is
/// measured against, never a candidate — carrying the strategy its stem
/// indexes. A stem with no resolvable provenance keeps its `None` strategy and
/// is gated on the shared threshold.
///
/// A batch with no `baseline` is a fault, not an empty batch: every Δ here is
/// measured against it, so returning "nothing to promote" would silently drop
/// the whole batch. It is the same loud failure
/// [`crate::screen_thresholds::ScreenThresholdReplayAccumulator::push_experiment`]
/// and [`crate::promote_gate`] make on the same condition.
fn screened_candidates(
    screen_scores: &BTreeMap<String, ScoreResult>,
    candidates: &[Candidate],
) -> Result<Vec<ScreenedCandidate>, String> {
    let baseline = screen_scores
        .get("baseline")
        .ok_or_else(|| "screen scores have no baseline to measure deltas against".to_string())?;
    Ok(screen_scores
        .iter()
        .filter(|(stem, _)| stem.as_str() != "baseline")
        .map(|(stem, score)| ScreenedCandidate {
            stem: stem.clone(),
            strategy: candidate_stem_index(stem)
                .and_then(|index| candidates.get(index))
                .map(|candidate| candidate.provenance.strategy),
            screen_delta: improvement(score.score, baseline.score),
        })
        .collect())
}

/// One-line rendering of the calibrated thresholds for the run log.
fn threshold_summary(record: &ScreenThresholdRecord) -> String {
    record
        .thresholds
        .iter()
        .map(|(strategy, threshold)| format!("{strategy}={threshold:.3e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Run the Lamarck optimisation loop with no external cancellation.
///
/// Equivalent to [`run_optimisation_cancellable`] with a token that is never
/// cancelled: the run stops on the wall-clock budget or the experiment cap.
pub fn run_optimisation(
    config: &LamarckConfig,
    scorer: &impl DirectoryScorer,
) -> Result<RunResult, String> {
    run_optimisation_cancellable(config, scorer, &CancelToken::new())
}

/// Run the Lamarck optimisation loop until a stopping rule fires (issue #72).
///
/// The loop ends on the first of: `cancel` being set (`SIGINT`/`SIGTERM` when
/// the caller installed the handlers), the configured experiment cap, or the
/// wall-clock budget. Cancellation abandons the in-flight experiment before its
/// scorer batch rather than killing the process, so `best.json` is still
/// re-stamped with the run summary and the run summary is still returned.
pub fn run_optimisation_cancellable(
    config: &LamarckConfig,
    scorer: &impl DirectoryScorer,
    cancel: &CancelToken,
) -> Result<RunResult, String> {
    // Validate before the expensive Phase-0 gate: a bad learning rate must stop
    // the run, never be silently replaced by the default mid-A/B.
    let backprop = config.backprop_config()?;
    let analysis_threads = config.analysis_threads()?;
    let configured_focus_count = config.focus_count()?;
    let promote_gate = config.promote_gate()?;
    let followup_budget = config.followup_budget()?;
    let neighbourhood_limits = config.focus_neighbourhood_limits()?;
    let allocation_policy = config.strategy_allocation_policy()?;
    let priors_policy = config.strategy_priors_policy()?;
    let screen_threshold_policy = config.screen_threshold_policy()?;
    // Load and validate the creature before anything is written (issue #165):
    // an `input < 1` / `output < 1` creature has no observation width, cannot
    // frame a training record, and must stop the run here — no output dir, no
    // best.json copy, no journal.
    let original_text = fs::read_to_string(&config.creature).map_err(|e| e.to_string())?;
    let mut incumbent =
        load_creature(&original_text).map_err(|e| format!("{}: {e}", config.creature.display()))?;
    // Tags/uuid are stripped by CreatureExport — keep them for check-in writes.
    let mut creature_meta = CreatureMeta::from_creature_json(&original_text);
    // Every scale-sensitive budget is resolved here, from the creature this run
    // was handed rather than from a historical one (issue #223), and both the
    // dimensions and the resolved budgets go into the journal header below.
    let creature_scale = CreatureScale::from_creature(&incumbent);
    let resolved_budgets = ResolvedBudgets::resolve(config, creature_scale)?;
    let focus_count = resolved_budgets.focus_count;
    log::info(&format!(
        "creature scale: inputs={} outputs={} neurons={} synapses={} (forwardOnly={})",
        creature_scale.inputs,
        creature_scale.outputs,
        creature_scale.neurons(),
        creature_scale.synapses,
        creature_scale.forward_only
    ));
    if resolved_budgets.mode.is_derived() {
        log::info(&format!(
            "scale-budgets derived: focus-count={focus_count}, residual shortlist={} (+{} hidden), synthetic probes={}",
            resolved_budgets.residual.shortlist,
            resolved_budgets.residual.hidden_extra,
            resolved_budgets.residual.synthetic_probes
        ));
        if resolved_budgets.focus_count_superseded() {
            log::info(&format!(
                "--focus-count {configured_focus_count} superseded: --scale-budgets derived resolves the focus count from the creature ({focus_count})"
            ));
        }
    }
    // Measure every scorer call at the boundary (issue #112): the wrapper sees
    // Phase-0, Phase-G, screen, promote and combo batches alike, so the journal
    // can never be fitted to a subset of the calls a run actually made.
    let recorder = RecordingScorer::new(scorer);
    let scorer = &recorder;
    fs::create_dir_all(&config.output_dir).map_err(|e| e.to_string())?;
    let journal_path = config.output_dir.join("experiments.jsonl");
    let best_path = config.output_dir.join("best.json");
    let winners_dir = config.output_dir.join("winners");

    // Draw an explicit seed when none was supplied so the run is replayable
    // (issue #71) — an unrecorded OS-entropy seed cannot be replayed.
    let (seed, seed_source) = match config.seed {
        Some(seed) => (seed, SeedSource::Supplied),
        None => (rand::random::<u64>(), SeedSource::Drawn),
    };
    match seed_source {
        SeedSource::Supplied => log::info(&format!("seed {seed} (supplied)")),
        SeedSource::Drawn => log::info(&format!(
            "seed {seed} (drawn from OS entropy; replay this run with --seed {seed})"
        )),
    }
    let quantise = crate::condition_quantise::resolve(config.quantise_factor, seed)?;
    log::info(&format!(
        "condition quantise factor {} ({})",
        quantise.factor,
        quantise.source.label()
    ));

    // Never modify the supplied file — work from in-memory / output copies.
    fs::write(&best_path, &original_text).map_err(|e| e.to_string())?;

    let train_cfg = TrainingDataConfig::new(incumbent.input, incumbent.output);
    // Auto-tune the drift canary from the corpus before the journal header so
    // the recorded epsilon is the one the run will use (refined after Phase-0).
    let approx_records =
        estimate_corpus_records(&config.training_data, train_cfg.bytes_per_record())?;
    let mut baseline_policy = config.baseline_reuse_policy(approx_records, 1.0)?;
    if config.baseline_drift_epsilon.is_none() {
        log::info(&format!(
            "baseline-drift-epsilon={:.6e} (auto from ~{approx_records} records; refined after Phase-0)",
            baseline_policy.drift_epsilon
        ));
    } else {
        log::info(&format!(
            "baseline-drift-epsilon={:.6e} (explicit override)",
            baseline_policy.drift_epsilon
        ));
    }
    append_journal_line(
        &journal_path,
        &RunHeaderRecord::new(
            seed,
            seed_source,
            RunConfigRecord::from_config(config, baseline_policy.drift_epsilon),
            unix_now(),
        )
        .with_scale(creature_scale, resolved_budgets)
        .with_quantise(quantise),
    )?;
    log::info(&format!(
        "ensuring observations-{} (inputs={} outputs={})",
        config.stats_mode.label(),
        incumbent.input,
        incumbent.output
    ));
    if matches!(config.stats_mode, crate::observations::StatsMode::Quick) {
        log::warn(&format!(
            "quick mode: analysis uses first {} records; scorer still evaluates the full corpus",
            config.quick_sample_records
        ));
    }
    let sample_limit = match config.stats_mode {
        crate::observations::StatsMode::Quick => Some(config.quick_sample_records),
        crate::observations::StatsMode::Full => None,
    };
    let observations = ensure_statistics(
        &config.training_data,
        &train_cfg,
        config.stats_mode,
        sample_limit,
        config.compute_correlations,
    )
    .map_err(|e| e.to_string())?;

    let mut opening_baseline_score = None;
    // The authoritative full-corpus baseline the run carries (issue #113).
    // Established here by Phase-0 and re-established by every fresh promote
    // call; only ever handed to a promote call whose creature and corpus still
    // match the key it was measured under.
    let mut remembered_baseline: Option<RememberedBaseline> = None;
    if config.phase0_parity {
        log::info("Phase-0: scoring incumbent baseline via authoritative scorer");
        scorer.set_phase(ScorerCallPhase::Phase0);
        let phase0_dir = config.output_dir.join("phase0-baseline");
        match score_single_creature_dir(&incumbent, &config.training_data, scorer, &phase0_dir) {
            Ok(baseline) => {
                if !baseline.score.is_finite() || !baseline.error.is_finite() {
                    return Err(format!(
                        "Phase-0 parity failed: non-finite score/error (score={} error={})",
                        baseline.score, baseline.error
                    ));
                }
                log::ok(&format!(
                    "Phase-0 scorer baseline score={:.12} error={:.12} complexity={:.12}",
                    baseline.score, baseline.error, baseline.complexity_penalty
                ));
                log::detail("Phase-0: computing Lamarck local MSE for parity check...");
                let mut phase0_net = compile_creature(&incumbent).map_err(|e| e.to_string())?;
                let (local_error, local_count) =
                    compute_local_mse(&incumbent, &mut phase0_net, &config.training_data)?;
                log::detail(&format!(
                    "Phase-0 local MSE={local_error:.12} over {local_count} records"
                ));
                check_phase0_parity(
                    local_error,
                    baseline.error,
                    baseline.score,
                    baseline.complexity_penalty,
                )?;
                log::ok("Phase-0 Lamarck ↔ scorer parity within documented epsilon");
                opening_baseline_score = Some(baseline.score);
                // Refine the auto-tuned canary with the true record count and
                // the scorer's error scale — still owned by Lamarck, never GRQ.
                if config.baseline_drift_epsilon.is_none() {
                    let refined = config.baseline_reuse_policy(local_count, baseline.error)?;
                    if (refined.drift_epsilon - baseline_policy.drift_epsilon).abs() > 0.0 {
                        log::info(&format!(
                            "baseline-drift-epsilon={:.6e} (auto refined: {local_count} records, error={:.6})",
                            refined.drift_epsilon, baseline.error
                        ));
                    }
                    baseline_policy = refined;
                }
                // Phase-0 scored the incumbent on the full corpus, so the run
                // starts already knowing the number every promote call would
                // otherwise re-derive (issue #113). Only carry it when reuse is
                // enabled — with the default interval=0 each promote is already
                // self-paired, and retaining a canary across promotes false-
                // aborted healthy GRQ runs on directory-scorer association noise.
                if baseline_policy.is_enabled()
                    && let Some(key) = baseline_key(&incumbent, &config.training_data)
                {
                    remembered_baseline = Some(RememberedBaseline::new(key, baseline.clone()));
                }
                creature_meta.upsert("score", format!("{}", baseline.score));
                creature_meta.upsert("error", format!("{}", baseline.error));
                if !config.preserve_losers {
                    let _ = fs::remove_dir_all(&phase0_dir);
                }
            }
            Err(e) => {
                return Err(format!("Phase-0 parity gate failed (scorer): {e}"));
            }
        }
        // The Phase-0 call belongs to no experiment, so it gets its own journal
        // line — otherwise the fixed-cost regression misses it (issue #112).
        journal_scorer_calls(&journal_path, "phase0", scorer.drain())?;
    }

    let mut rng = StdRng::seed_from_u64(seed);
    let mut selectors = FocusSelectors {
        random: RandomFocusSelector,
        unsaturated: UnsaturatedFocusSelector,
        high_error: HighErrorFocusSelector,
        weighted: WeightedFocusSelector::default(),
        fixed: config
            .focus_neuron
            .as_ref()
            .map(|uuid| FixedFocusSelector { uuid: uuid.clone() }),
    };
    let focus_sample_limit = match config.stats_mode {
        crate::observations::StatsMode::Quick => Some(config.quick_sample_records),
        crate::observations::StatsMode::Full => None,
    };

    // Cross-experiment analysis memo (issue #106). The sample key pins every
    // input the cached scans read besides the creature itself, so a run that
    // changed `--quick-sample-records` mid-flight could never hit a stale entry.
    let analysis_sample_key = format!(
        "{}:{}:{}:{}",
        config.stats_mode.label(),
        focus_sample_limit.map_or_else(|| "all".to_string(), |n| n.to_string()),
        config.training_data.display(),
        config.compute_correlations
    );
    let mut analysis_memo = AnalysisMemo::new(config.analysis_memo_entries);
    if analysis_memo.is_enabled() {
        log::detail(&format!(
            "analysis memo: up to {} focus entries per incumbent",
            analysis_memo.capacity()
        ));
    } else {
        log::detail("analysis memo: disabled (--analysis-memo-entries 0)");
    }
    log::detail(&format!(
        "analysis scans: {analysis_threads} worker thread(s), {} records per chunk",
        crate::chunks::ANALYSIS_CHUNK_RECORDS
    ));

    let deadline = Instant::now() + config.timeout;
    let mut experiments = 0u64;
    let mut acceptances = 0u64;
    let mut consecutive_scorer_failures = 0u32;
    let mut best_score = opening_baseline_score.unwrap_or(f64::NEG_INFINITY);
    // Axes whose mirrored pair lost in both directions against the *current*
    // incumbent (issue #203). Both directions were measured on identical
    // records and neither improved, so the incumbent sits at a local optimum
    // along them; an accept moves the incumbent and re-opens every one of them.
    let mut dead_axes: Vec<String> = Vec::new();
    // Bounded local search around the most recent accepted winner (issue #219).
    // `None` whenever no burst is live: follow-ups are opt-in, expire with their
    // budget, and are replaced outright by the next accept's own plan.
    let mut followup_plan: Option<FollowUpPlan> = None;
    // Compensated-removal nominations carried between batches (issue #305).
    // Only ever populated under `--neutral-prune`.
    let mut neutral_prune = crate::neutral_prune::NeutralPruneLedger::new(
        crate::neutral_prune::FrozenEdges::from_creature_json(&original_text),
    );
    let frozen = neutral_prune.frozen().clone();
    // Focus-region expansion around repeatedly successful focuses (issue #222).
    // `None` when expansion is off, which is the isolated-focus arm the feature
    // is measured against.
    let mut neighbourhood_ledger = neighbourhood_limits.map(NeighbourhoodLedger::new);
    // Neurons accepted structural mutations grew, newest first. They are the
    // strongest local evidence a region can be built from — the scorer has
    // already paid for them — so an expansion prefers them over an equally
    // weighted plain neighbour.
    let mut grown_neurons: Vec<String> = Vec::new();
    // Measured per-strategy return, fed by every journalled experiment and
    // consulted before each batch under `--strategy-allocation adaptive`
    // (issue #218). The ledger accumulates under the fixed allocation too, so
    // an A/B arm's journal carries the same evidence the adaptive arm acted on.
    let mut strategy_ledger = allocation_policy.ledger(config.min_improvement);
    // Operator priors carried from an earlier run (issue #221). Seeded once,
    // before the first experiment, and discounted for age and source/corpus
    // drift on the way in; from there the ordinary per-experiment decay is
    // what lets this run's own evidence take the ledger back.
    // Priors reach the batch only through the adaptive allocator, so a seeded
    // fixed-allocation run would read, journal and write evidence that could
    // not move a single slot. Say so rather than letting the knob look live.
    if priors_policy.is_enabled() && !allocation_policy.is_adaptive() {
        log::warn(
            "strategy-priors: seeding a run under --strategy-allocation fixed — the priors are \
             journalled and written, but the fixed round-robin split consults no ledger, so they \
             cannot change the batch. Pass --strategy-allocation adaptive to act on them.",
        );
    }
    let priors_write_back = seed_strategy_priors(
        &priors_policy,
        &mut strategy_ledger,
        &incumbent,
        &config.training_data,
        &journal_path,
        unix_now(),
    )?;
    // Measured screen-versus-full-corpus evidence per strategy, consulted
    // before each screen batch under `--screen-threshold-mode per-strategy`
    // (issue #220). Every journalled experiment feeds it under both modes, so
    // there is one journal path and `report` — which rebuilds this ledger from
    // the journal alone — derives exactly what a calibrated run would apply.
    let mut screen_ledger =
        ScreenThresholdLedger::new(config.screen_promote_threshold, config.min_improvement);
    // Last-accept details for the final run-summary stamp (Issue #35).
    let mut last_accept_focus = String::new();
    let mut last_accept_strategy = CandidateStrategy::Random;
    let mut last_accept_error = f64::NAN;

    // Phase-G: replay local structural grafts onto the opening fittest.
    let mut graft_store = if let Some(path) = &config.grafts_path {
        match GraftStore::load(path) {
            Ok(store) => Some((path.clone(), store)),
            Err(e) => {
                log::warn(&format!(
                    "grafts: failed to load {}: {e}; starting empty",
                    path.display()
                ));
                Some((path.clone(), GraftStore::new()))
            }
        }
    } else {
        None
    };

    if let Some((grafts_path, store)) = graft_store.take() {
        let budget = resolved_budgets.graft_replay_budget();
        let remaining = deadline.saturating_duration_since(Instant::now());
        let graft_deadline = Instant::now() + budget.min(remaining);
        log::info(&format!(
            "Phase-G: graft replay (budget={}ms, store={})",
            budget.min(remaining).as_millis(),
            grafts_path.display()
        ));
        let baseline_hint = opening_baseline_score.map(|score| {
            let error = creature_meta
                .tags
                .iter()
                .find(|t| t.name == "error")
                .and_then(|t| t.value.parse().ok())
                .unwrap_or(f64::NAN);
            ScoreResult {
                score,
                error,
                complexity_penalty: 0.0,
            }
        });
        let work = config.output_dir.join("graft-replay");
        let graft_start = Instant::now();
        scorer.set_phase(ScorerCallPhase::GraftReplay);
        match replay_grafts(
            scorer,
            GraftReplayRequest {
                host: &incumbent,
                frozen: &frozen,
                store,
                training_data: &config.training_data,
                work_dir: &work,
                deadline: graft_deadline,
                min_improvement: config.min_improvement,
                baseline_hint: baseline_hint.as_ref(),
                quantise,
            },
        ) {
            Ok(replay) => {
                let mut graft_accepted = false;
                if replay.grafts_applied > 0 {
                    let pre_graft = std::mem::replace(&mut incumbent, replay.creature);
                    // A replayed graft's neurons are Lamarck's own growth, so
                    // they carry their own provenance tag (issue #187).
                    creature_meta.stamp_new_neurons(
                        &pre_graft,
                        &incumbent,
                        &NeuronOrigin {
                            strategy: CandidateStrategy::StructuralAdd,
                            focus_neuron: "(graft-replay)",
                            experiment: experiments,
                        },
                    );
                    crate::condition_quantise::stamp_conditions(
                        &mut creature_meta,
                        &pre_graft,
                        &incumbent,
                        &crate::condition_quantise::ConditionStamp {
                            policy: quantise,
                            seed,
                            corpus: &observations.corpus_identity,
                            mutation: "graft-replay",
                            experiment: experiments as usize,
                        },
                    );
                    // Phase-G rewrites the incumbent before the loop starts —
                    // anything cached against the pre-graft creature is stale.
                    analysis_memo.invalidate();
                    if let (Some(score), Some(error)) = (replay.score, replay.error) {
                        best_score = score;
                        last_accept_error = error;
                        last_accept_focus = "(graft-replay)".into();
                        last_accept_strategy = CandidateStrategy::StructuralAdd;
                        acceptances += 1;
                        graft_accepted = true;
                        creature_meta.upsert("score", format!("{score}"));
                        creature_meta.upsert("error", format!("{error}"));
                        let tagged = serialize_creature_with_meta(&incumbent, &creature_meta)?;
                        fs::write(&best_path, &tagged).map_err(|e| e.to_string())?;
                        log::ok(&format!(
                            "Phase-G: applied {} graft(s); incumbent score={score:.12}",
                            replay.grafts_applied
                        ));
                    }
                } else if let Some(score) = replay.score
                    && best_score.is_infinite()
                {
                    best_score = score;
                }
                // Phase-G accepts have no candidate stem, so they need their own
                // journal line or the report drops them entirely (issue #74).
                let improvement = match (graft_accepted, replay.score, replay.baseline_score) {
                    (true, Some(score), Some(base)) => Some(score - base),
                    _ => None,
                };
                append_journal_line(
                    &journal_path,
                    &GraftReplayRecord {
                        record: GraftReplayKind::GraftReplay,
                        timestamp_unix: unix_now(),
                        grafts_applied: replay.grafts_applied,
                        accepted: graft_accepted,
                        baseline_score: replay.baseline_score,
                        score: replay.score,
                        improvement,
                        elapsed_ms: graft_start.elapsed().as_millis(),
                        scorer_successes: replay.scorer_successes,
                        scorer_failures: replay.scorer_failures,
                        scorer_calls: journal_calls(scorer.drain()),
                        replay_error: None,
                    },
                )?;
                if let Err(e) = replay.store.save(&grafts_path) {
                    log::warn(&format!(
                        "grafts: failed to save {}: {e}",
                        grafts_path.display()
                    ));
                }
                graft_store = Some((grafts_path, replay.store));
            }
            Err(e) => {
                log::warn(&format!("Phase-G: graft replay failed: {e}"));
                append_journal_line(
                    &journal_path,
                    &GraftReplayRecord {
                        record: GraftReplayKind::GraftReplay,
                        timestamp_unix: unix_now(),
                        grafts_applied: 0,
                        accepted: false,
                        baseline_score: opening_baseline_score,
                        score: None,
                        improvement: None,
                        elapsed_ms: graft_start.elapsed().as_millis(),
                        scorer_successes: 0,
                        scorer_failures: 0,
                        scorer_calls: journal_calls(scorer.drain()),
                        replay_error: Some(e.message.clone()),
                    },
                )?;
                if let Err(save_e) = e.store.save(&grafts_path) {
                    log::warn(&format!(
                        "grafts: failed to save {}: {save_e}",
                        grafts_path.display()
                    ));
                }
                graft_store = Some((grafts_path, e.store));
            }
        }
        if !config.preserve_losers {
            let _ = fs::remove_dir_all(config.output_dir.join("graft-replay"));
        }
    }

    log::info(&format!(
        "starting optimisation loop (timeout={}s, candidates={}, max_experiments={})",
        config.timeout.as_secs(),
        config.candidates,
        config
            .max_experiments
            .map_or_else(|| "unlimited".to_string(), |max| max.to_string())
    ));
    if let Some(uuid) = &config.focus_neuron {
        log::detail(&format!("focus locked to {uuid}"));
        if focus_count > 1 {
            log::warn(&format!(
                "--focus-count {focus_count} ignored: --focus-neuron pins the experiment to one focus"
            ));
        }
    } else {
        log::detail(&format!(
            "focus policy: {} ({focus_count} focus neuron(s) per experiment)",
            config.focus_policy.label()
        ));
    }

    // Failed-candidate cache (issue #69), off by default. Rebuilt from this
    // output directory's journal — or its snapshot — so rejections survive
    // across runs. Rebuild cost is overhead the cache has to earn back, so it
    // is logged rather than assumed negligible.
    let mut cache_economics = config
        .failed_cache
        .then(|| CacheEconomics::new(config.cache_economics_config()));
    // Held until the first cache-on experiment journals it (issue #93): the run
    // header is written before the cache loads, so the rebuild cost has nowhere
    // else to land.
    let mut pending_cache_rebuild_ms = None;
    let mut failed_cache = if config.failed_cache {
        let (mut cache, report) = load_or_rebuild(
            &config.output_dir,
            Tolerance::new(
                config.failed_cache_tolerance_abs,
                config.failed_cache_tolerance_rel,
            ),
            config.failed_cache_max_entries,
            config.failed_cache_max_age_seconds,
            unix_now(),
        );
        if let Some(reason) = &report.snapshot_rejected {
            log::warn(&format!("failed-cache: ignoring snapshot — {reason}"));
        }
        // Rebuild cost is spend the cache has to earn back, so it opens the
        // ledger rather than being waved through as a one-off. The replay's own
        // age sweeps are already inside `elapsed_ms`, so the counter they left
        // behind is discarded rather than charged a second time to the first
        // experiment (issue #92).
        let _ = cache.take_maintenance_micros();
        if let Some(economics) = cache_economics.as_mut() {
            economics.record_startup_rebuild(report.elapsed_ms);
        }
        pending_cache_rebuild_ms = Some(report.elapsed_ms);
        // A rebuild can land above the ceiling — a snapshot written under a
        // larger one, say — so the bound is applied before the loop rather than
        // waiting for the first insert to notice (issue #92).
        enforce_cache_ceiling(cache_economics.as_mut(), &mut cache);
        log::info(&format!(
            "failed-cache: {} entr(ies) from {} in {}ms (cap={}, max_age={}s, worst case {} bytes)",
            report.entries,
            report.source.label(),
            report.elapsed_ms,
            cache.max_entries(),
            cache.max_age_seconds(),
            cache.worst_case_bytes()
        ));
        Some(cache)
    } else {
        None
    };

    let stop_reason = loop {
        // A cache that stopped paying is taken out of play before the next
        // experiment can spend anything more on it (issue #92).
        apply_pending_stand_down(
            cache_economics.as_mut(),
            &mut failed_cache,
            &journal_path,
            unix_now(),
        )?;

        // Stopping rules, cheapest and most urgent first.
        if cancel.is_cancelled() {
            log::warn("cancellation requested — stopping before the next experiment");
            break StopReason::Cancelled;
        }
        if let Some(max) = config.max_experiments
            && experiments >= max
        {
            log::info(&format!("experiment cap reached ({max}) — stopping"));
            break StopReason::MaxExperiments;
        }
        if Instant::now() >= deadline {
            break StopReason::Timeout;
        }
        experiments += 1;
        let remaining = deadline.saturating_duration_since(Instant::now());
        log::info(&format!(
            "experiment {experiments} ({}s remaining, acceptances={acceptances})",
            remaining.as_secs()
        ));
        let analysis_start = Instant::now();
        let mut network = compile_creature(&incumbent).map_err(|e| e.to_string())?;
        // Memo scope for this experiment's incumbent (issue #106). Building it
        // fresh from the creature every experiment is what makes a missed
        // invalidation impossible: a changed creature is a changed scope, and a
        // changed scope drops every entry before the first lookup is answered.
        let memo_scope = MemoScope::new(incumbent_id(&incumbent), &incumbent, &analysis_sample_key);
        let memo_before = analysis_memo.stats();

        // Learning + output MAE first so weighted/high-error can rank by
        // improvement chance and skip zero-error / zero-blame neurons. Both are
        // focus-independent, so one scan feeds them (issue #105).
        let needs_signals = selectors.fixed.is_none()
            && matches!(
                config.focus_policy,
                FocusPolicy::Weighted | FocusPolicy::HighError
            );
        // The output MAE is a pure function of `(incumbent, sample)`; the
        // learning signal is rng-driven and deliberately never cached, so the
        // scan still runs — the hit skips the per-record error accumulation.
        let cached_output_errors = if needs_signals {
            analysis_memo.output_errors(&memo_scope)
        } else {
            None
        };
        log::detail("pre-focus scan: creature learning signal + output residuals...");
        let learn_start = Instant::now();
        let mut learn_rng = StdRng::seed_from_u64(
            seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(experiments),
        );
        let pre_focus = scan_pre_focus(
            &incumbent,
            &mut network,
            &config.training_data,
            &backprop,
            ScanBudget::new(focus_sample_limit, analysis_threads),
            &mut learn_rng,
            needs_signals && cached_output_errors.is_none(),
        )?;
        let learning = pre_focus.learning;
        log::ok(&format!(
            "learning signal in {}ms (bias_count={:.0}, weight_count={:.0})",
            learn_start.elapsed().as_millis(),
            learning.biases.iter().map(|b| b.count).sum::<f64>(),
            learning.weights.iter().map(|w| w.count).sum::<f64>()
        ));
        let output_errors = match cached_output_errors {
            Some(cached) => {
                log::detail("memo hit: output residuals reused from the last experiment");
                cached
            }
            None => {
                if needs_signals {
                    analysis_memo.store_output_errors(
                        &memo_scope,
                        pre_focus.output_errors.clone(),
                        0,
                    );
                }
                pre_focus.output_errors
            }
        };

        let improvement_signals = if needs_signals {
            let signals = build_improvement_signals(&incumbent, &output_errors, &learning);
            log::detail(&format!(
                "error-influence signals: {} eligible neurons",
                signals.len()
            ));
            signals
        } else {
            std::collections::HashMap::new()
        };

        // Focus set for this experiment (issue #109). The creature-wide passes
        // above ran once; each focus below pays only its own focus-specific
        // scan, so K focuses amortise the expensive analysis over K proposals
        // instead of one.
        let mut focus_set = selectors.select_focus_set(
            &incumbent,
            config.focus_policy,
            focus_count,
            &improvement_signals,
            &mut rng,
        )?;
        let focus = focus_set
            .first()
            .cloned()
            .ok_or_else(|| "no focus neuron available".to_string())?;
        // A focus the scorer has repeatedly rewarded may be one neuron of a
        // useful local subgraph (issue #222). Expand around it — bounded by
        // every limit at once — and let the ordinary generator propose against
        // the members in turn. The draw above is untouched, so random / control
        // focus selection still happens every experiment whatever the region
        // does, and each root's allowance expires until it earns another accept.
        let neighbourhood: Option<FocusNeighbourhood> =
            neighbourhood_ledger.as_mut().and_then(|ledger| {
                let accepts = selectors
                    .weighted
                    .history
                    .get(&focus)
                    .map_or(0, |history| history.accepts);
                ledger.expand(&incumbent, &focus, accepts, &grown_neurons)
            });
        if let Some(region) = &neighbourhood {
            log::detail(&format!(
                "focus region around {}: {} member(s) [{}] across {} edge(s), {} expansion(s) left",
                region.root(),
                region.members().len(),
                region
                    .members()
                    .iter()
                    .map(|member| member.uuid.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                region.edges().len(),
                region.record().remaining
            ));
            for member in region.members() {
                if !focus_set.contains(&member.uuid) {
                    focus_set.push(member.uuid.clone());
                }
            }
        }
        let neighbourhood_record = neighbourhood.as_ref().map(FocusNeighbourhood::record);
        // Runtime key check: whatever the memo still holds must describe the
        // creature about to be analysed. In a debug/test build a missed
        // invalidation panics here instead of quietly proposing against the
        // wrong creature.
        if let Some(scope) = analysis_memo.scope() {
            debug_assert_eq!(
                scope.incumbent_id,
                incumbent_id(&incumbent),
                "analysis memo is keyed to a different incumbent"
            );
            debug_assert_eq!(
                scope.fingerprint,
                crate::memo::creature_fingerprint(&incumbent),
                "analysis memo is keyed to a different creature revision"
            );
        }
        let lr = crate::backprop::calculate_learning_rate(&backprop, experiments, None);
        if config.structural_only {
            log::detail("structural-only: synapse/neuron growth candidates only");
        }
        let budgets = split_candidate_budget(config.candidates, focus_set.len());
        // One allocation per focus share, from the evidence the run has now
        // (issue #218). Under the fixed allocation this is `None` at every
        // focus and the generator proposes exactly the pre-#218 batch.
        let focus_allocations: Vec<Option<StrategyAllocation>> = budgets
            .iter()
            .map(|budget| {
                allocation_policy.allocate(&strategy_ledger, config.structural_only, *budget)
            })
            .collect();
        let mut experiment_allocation: Option<StrategyAllocation> = None;
        for allocation in focus_allocations.iter().flatten() {
            experiment_allocation
                .get_or_insert_with(StrategyAllocation::default)
                .merge(allocation);
        }
        if let Some(allocation) = &experiment_allocation {
            log::detail(&format!(
                "adaptive allocation (floor {:.0}%): {}",
                allocation.exploration_floor * 100.0,
                allocation.summary()
            ));
        }
        let mut candidates: Vec<Candidate> = Vec::with_capacity(config.candidates);
        let mut focus_limits: Vec<BatchLimit> = Vec::with_capacity(focus_set.len());
        let mut primary_focus_stats: Option<FocusNeuronStats> = None;
        let mut primary_incoming: Option<Vec<crate::focus::IncomingSourceStats>> = None;
        let mut primary_ranked_sources: Option<Vec<crate::structural::RankedSource>> = None;
        let mut primary_focus_uuid: Option<String> = None;
        let mut edge_source_stats = crate::neutral_prune::SourceStatsMap::new();
        let mut generate_ms = 0u128;
        for (index, focus_uuid) in focus_set.iter().enumerate() {
            // Focus stats, incoming-source stats and the residual source ranking
            // all need the focus uuid and nothing else — one scan feeds all
            // three (#105). All three are pure functions of
            // `(incumbent, focus, sample)`, so a repeated focus on an unchanged
            // incumbent skips this scan outright (issue #106).
            let prior_sources = rank_unused_sources(&incumbent, focus_uuid, &observations);
            let focus_scan_start = Instant::now();
            let (post_focus, post_focus_from_memo) =
                match analysis_memo.post_focus(&memo_scope, focus_uuid) {
                    Some(cached) => (cached, true),
                    None => {
                        log::detail(
                            "post-focus scan: focus stats + incoming sources + residual ranking...",
                        );
                        let scan = scan_post_focus(
                            &incumbent,
                            &mut network,
                            &config.training_data,
                            focus_uuid,
                            ScanBudget::new(focus_sample_limit, analysis_threads)
                                .with_residual(resolved_budgets.residual),
                            Some(&observations),
                            &prior_sources,
                        )?;
                        analysis_memo.store_post_focus(
                            &memo_scope,
                            focus_uuid,
                            scan.clone(),
                            focus_scan_start.elapsed().as_millis(),
                        );
                        (scan, false)
                    }
                };
            let mut focus_stats = post_focus.focus_stats;
            let mut incoming = post_focus.incoming;
            let ranked_sources = post_focus.ranked_sources;
            let focus_scan_ms = focus_scan_start.elapsed().as_millis();
            if post_focus_from_memo {
                log::ok(&format!(
                    "memo hit: focus scan for {focus_uuid} reused ({} records, no training scan)",
                    focus_stats.record_count
                ));
            } else {
                log::ok(&format!(
                    "focus scan {focus_uuid}: {} records in {focus_scan_ms}ms",
                    focus_stats.record_count
                ));
            }
            match (
                focus_stats.mean_error,
                focus_stats.mean_abs_error,
                focus_stats.mean_adjusted_error,
                focus_stats.mean_derivative,
            ) {
                (Some(me), Some(mae), Some(madj), Some(md)) => log::detail(&format!(
                    "focus error: mean={me:.6e}  mae={mae:.6e}  adj={madj:.6e}  deriv={md:.4}  sat={:.3}",
                    focus_stats.saturation_fraction
                )),
                _ => log::detail(&format!(
                    "focus (no target error): post_mean={:.6e}  pre_mean={:.6e}",
                    focus_stats.post_mean, focus_stats.pre_mean
                )),
            }
            if matches!(config.stats_mode, crate::observations::StatsMode::Quick) {
                log::detail(&format!(
                    "analysis sample={} records; acceptance uses full-corpus scorer",
                    focus_stats.record_count
                ));
            }

            log::detail(&format!("incoming sources: {}", incoming.len()));

            // Surface focus blame + incoming weight signals from real backprop (#4).
            attach_focus_blame(&mut focus_stats, &incumbent, &learning);
            attach_learning_to_incoming(&mut incoming, &learning, &backprop, lr);
            if let Some(blame) = focus_stats.mean_blame {
                log::detail(&format!(
                    "focus blame: mean={blame:.6e}  count={:.0}  no_change={}",
                    focus_stats.blame_count.unwrap_or(0.0),
                    focus_stats.blame_no_change.unwrap_or(false)
                ));
            }
            let linked = incoming
                .iter()
                .filter(|s| s.proposed_weight_delta.is_some())
                .count();
            if linked > 0 {
                log::detail(&format!("incoming weight-signals attached: {linked}"));
            }

            if let Some(best) = ranked_sources.first() {
                log::detail(&format!(
                    "best unused source {} residual|corr|={:.4}",
                    best.from_uuid, best.score
                ));
            }
            if let Some(best_hidden) = ranked_sources
                .iter()
                .find(|s| !is_input_source(&s.from_uuid))
            {
                log::detail(&format!(
                    "best unused hidden {} residual|corr|={:.4}",
                    best_hidden.from_uuid, best_hidden.score
                ));
            }

            let gen_ctx = CandidateGenContext {
                incumbent: &incumbent,
                focus_uuid,
                focus_stats: &focus_stats,
                incoming: &incoming,
                observations: &observations,
                ranked_sources: Some(&ranked_sources),
                learning: Some(&learning),
                backprop: &backprop,
                structural_only: config.structural_only,
                mirror: MirrorPolicy {
                    enabled: config.mirrored_sampling,
                    dead_axes: &dead_axes,
                },
            };
            let gen_start = Instant::now();
            let batch = generate_candidate_batch(
                &gen_ctx,
                CandidateBudget {
                    count: budgets[index],
                    scale_quotas: config.scale_candidate_quotas,
                    allocation: focus_allocations[index].as_ref(),
                },
                &mut rng,
            );
            generate_ms += gen_start.elapsed().as_millis();
            if focus_set.len() > 1 {
                log::detail(&format!(
                    "focus {focus_uuid}: {} of {} candidates — {}",
                    batch.candidates.len(),
                    budgets[index],
                    batch.limit.label()
                ));
            }
            focus_limits.push(batch.limit);
            if config.neutral_prune {
                for source in &incoming {
                    edge_source_stats.insert(
                        (source.from_uuid.clone(), focus_uuid.clone()),
                        crate::neutral_prune::EdgeSourceStats {
                            mean: source.mean,
                            std_dev: source.std_dev,
                        },
                    );
                }
            }
            candidates.extend(batch.candidates);
            if index == 0 {
                primary_focus_stats = Some(focus_stats.clone());
                primary_incoming = Some(incoming.clone());
                primary_ranked_sources = Some(ranked_sources.clone());
                primary_focus_uuid = Some(focus_uuid.clone());
            }
        }
        let batch_limit = merge_batch_limits(&focus_limits);
        let focus_stats = primary_focus_stats
            .ok_or_else(|| "no focus neuron produced an analysis".to_string())?;
        let strategy_mix = strategy_mix_summary(&candidates);
        let analysis_ms = analysis_start.elapsed().as_millis();
        // Journalled so the memo's value is auditable from experiments.jsonl,
        // the same way the scan and scorer economics already are (issue #106).
        let memo_delta = analysis_memo.stats().since(memo_before);
        if analysis_memo.is_enabled() {
            log::detail(&format!(
                "analysis memo: {} hit(s), {} miss(es), {}ms saved ({} entries)",
                memo_delta.hits,
                memo_delta.misses,
                memo_delta.ms_saved,
                analysis_memo.len()
            ));
        }
        log::ok(&format!(
            "generated {} of {} requested candidates across {} focus neuron(s) in {generate_ms}ms — {} (analysis total {analysis_ms}ms)",
            candidates.len(),
            config.candidates,
            focus_set.len(),
            batch_limit.label()
        ));
        log::detail(&format!("batch strategy mix: {strategy_mix}"));
        // An under-filled batch says which limit bound it, so a generator that
        // quietly runs dry is visible in the log rather than inferred (#108).
        if candidates.len() < config.candidates {
            match batch_limit {
                BatchLimit::QuotaCeiling => log::warn(&format!(
                    "candidate budget {} unmet: the fixed per-phase quotas topped out at {} \
                     — drop --fixed-candidate-quotas to let the budget bind",
                    config.candidates,
                    candidates.len()
                )),
                BatchLimit::Exhausted => log::warn(&format!(
                    "candidate budget {} unmet: the generator is exhausted at {} \
                     (every ranked source and squash proposed)",
                    config.candidates,
                    candidates.len()
                )),
                BatchLimit::Budget => {}
            }
        }

        // Exploit the last accepted win with a bounded local search (#219).
        // The probes join the ordinary batch rather than displacing it, so the
        // broad strategy mix — random controls included — is still proposed,
        // and every probe faces the same screen and full-corpus gate.
        let mut followup_burst: Option<FollowUpBurst> = None;
        let mut followup_probes = 0usize;
        if let Some(plan) = followup_plan.as_mut() {
            let incumbent_uuids: std::collections::HashSet<String> = incumbent
                .neurons
                .iter()
                .map(|neuron| neuron.uuid.clone())
                .collect();
            let mut seen: std::collections::HashSet<u64> = candidates
                .iter()
                .map(|candidate| candidate_fingerprint(&incumbent_uuids, &candidate.creature))
                .collect();
            let probes = plan.emit(
                &incumbent,
                &backprop,
                &mut FollowUpBatchContext {
                    incumbent_uuids: &incumbent_uuids,
                    seen: &mut seen,
                    dead_axes: &dead_axes,
                },
            );
            log::detail(&format!(
                "follow-up: {} probe(s) around {} (accepted experiment {}), {} left in budget",
                probes.len(),
                plan.parent().winner_stem,
                plan.parent().experiment,
                plan.remaining()
            ));
            followup_probes = probes.len();
            followup_burst = Some(plan.burst(probes.len()));
            candidates.extend(probes);
            if plan.is_exhausted() {
                // Spent or expired: the run is back on the broad mix until the
                // next accept plans its own burst.
                followup_plan = None;
            }
        }

        // The identity every candidate in this batch was proposed against.
        // Captured *before* any acceptance swaps the incumbent: a post-accept
        // id would key the batch's rejections to a creature they were never
        // proposed for (issue #91).
        let experiment_incumbent_id = incumbent_id(&incumbent);

        // Compensated removals nominated by an earlier batch's neutral probes
        // occupy ordinary slots inside the budget (issue #305); follow-ups stay
        // additive.
        let mut neutral_record: Option<crate::neutral_prune::NeutralPruneRecord> =
            config.neutral_prune.then(Default::default);
        if config.neutral_prune {
            let (pruned, stale) = neutral_prune.take_for(&experiment_incumbent_id);
            if let Some(record) = neutral_record.as_mut() {
                record.stale_dropped = stale;
                record.attempts = pruned.len();
            }
            if !pruned.is_empty() {
                let mut ordinary: Vec<Candidate> = Vec::new();
                let mut probes: Vec<Candidate> = Vec::new();
                for candidate in candidates.drain(..) {
                    if candidate.provenance.follow_up.is_some() {
                        probes.push(candidate);
                    } else {
                        ordinary.push(candidate);
                    }
                }
                trim_ordinary_keeping_pairs_honest(
                    &mut ordinary,
                    config.candidates.saturating_sub(pruned.len()),
                );
                log::detail(&format!(
                    "neutral-prune: {} compensated removal(s) take ordinary slot(s)",
                    pruned.len()
                ));
                ordinary.extend(pruned);
                ordinary.extend(probes);
                candidates = ordinary;
            }
        }
        // Finalise once per completed candidate, before fingerprint, cache key and scoring.
        let mut finaliser = crate::finalise::Finaliser::new(&incumbent, &frozen, quantise);
        candidates = finaliser.finalise_candidates(candidates);
        let mut cache_skipped = None;
        let mut cache_deduplicated = None;
        let mut cache_backfilled = None;
        let mut cache_lookup_ms = None;
        let mut cache_cost = ExperimentCost::default();
        if let Some(cache) = failed_cache.as_ref() {
            let backfill_focus = primary_focus_uuid
                .as_deref()
                .ok_or_else(|| "no focus neuron produced an analysis".to_string())?;
            let backfill_incoming = primary_incoming
                .as_deref()
                .ok_or_else(|| "no focus neuron produced an analysis".to_string())?;
            let backfill_ranked = primary_ranked_sources.as_deref();
            let gen_ctx = CandidateGenContext {
                incumbent: &incumbent,
                focus_uuid: backfill_focus,
                focus_stats: &focus_stats,
                incoming: backfill_incoming,
                observations: &observations,
                ranked_sources: backfill_ranked,
                learning: Some(&learning),
                backprop: &backprop,
                structural_only: config.structural_only,
                mirror: MirrorPolicy {
                    enabled: config.mirrored_sampling,
                    dead_axes: &dead_axes,
                },
            };
            // Follow-up probes are additive (issue #219): they raise the
            // target rather than occupying ordinary slots, so a cache-skipped
            // ordinary candidate is still backfilled to the full `--candidates`
            // width beside them.
            let filtered = filter_and_backfill(
                cache,
                &experiment_incumbent_id,
                candidates,
                config.candidates.saturating_add(followup_probes),
                unix_now(),
                cancel,
                |wanted| {
                    finaliser.finalise_candidates(generate_candidates(&gen_ctx, wanted, &mut rng))
                },
            );
            if filtered.short_batch && !filtered.cancelled {
                log::warn(&format!(
                    "failed-cache: SHORT BATCH — scoring {} of {} candidates after {} cache skip(s) and {} repeat(s) of this batch, {} backfill(s) from {} proposal(s); the generator can only re-propose known-failed candidates",
                    filtered.candidates.len(),
                    config.candidates,
                    filtered.skipped,
                    filtered.duplicates,
                    filtered.backfilled,
                    filtered.proposals
                ));
            } else if filtered.skipped > 0 || filtered.duplicates > 0 {
                log::detail(&format!(
                    "failed-cache: skipped {} known-failed candidate(s) and {} repeat(s) of this batch, backfilled {} in {}ms",
                    filtered.skipped, filtered.duplicates, filtered.backfilled, filtered.lookup_ms
                ));
            }
            cache_skipped = Some(filtered.skipped);
            cache_deduplicated = Some(filtered.duplicates);
            cache_backfilled = Some(filtered.backfilled);
            cache_lookup_ms = Some(filtered.lookup_ms);
            cache_cost = ExperimentCost {
                proposals: filtered.proposals,
                skipped: filtered.skipped,
                skipped_previously_promoted: filtered.skipped_previously_promoted,
                backfilled: filtered.backfilled,
                lookup_micros: filtered.lookup_micros,
                ..ExperimentCost::default()
            };
            candidates = filtered.candidates;
        }
        if let Some(summary) = finaliser.summary() {
            log::detail(&summary);
        }
        // Journal the probes the batch actually carries: the cache or finalisation
        // can drop one, and a burst record that counted it would name a missing candidate.
        if let Some(burst) = followup_burst.as_mut() {
            burst.candidates = candidates
                .iter()
                .filter(|candidate| candidate.provenance.follow_up.is_some())
                .count();
        }

        // Every candidate of an expanded experiment says which region it came
        // from and which member it targeted — the root's own candidates
        // included, as [`NeighbourhoodRole::Root`] — so a win is attributable to
        // the original focus or to the adjacent structure the expansion reached
        // rather than to the region as a whole (issue #222). Stamped once the
        // batch is final, so a cache backfill (issue #91) carries it too.
        // Follow-up probes are left alone: they belong to the #219 arm, and
        // their focus is the win they explore rather than a region member.
        if let Some(region) = &neighbourhood {
            for candidate in &mut candidates {
                if candidate.provenance.follow_up.is_some() {
                    continue;
                }
                candidate.provenance.neighbourhood =
                    region.link(&candidate.provenance.focus_neuron);
            }
        }

        // Scoring dominates an experiment, so poll here: a signal arriving
        // during analysis abandons this experiment before any working
        // directory is written, instead of waiting out a full scorer batch.
        if cancel.is_cancelled() {
            log::warn(&format!(
                "cancellation requested — abandoning experiment {experiments} before scoring"
            ));
            experiments = experiments.saturating_sub(1);
            break StopReason::Cancelled;
        }

        let batch_dir = config
            .output_dir
            .join(format!("candidates-exp-{experiments}"));
        write_candidate_batch(&batch_dir, &incumbent, &candidates, Some(&creature_meta))?;

        // Shared by the three scorer-failure paths and the screen-empty write
        // so a new journal field has one construction site (issue #139).
        let mut unaccepted = UnacceptedJournal {
            experiment_number: experiments,
            seed: Some(seed),
            incumbent_id: experiment_incumbent_id.clone(),
            baseline_score: best_score,
            focus_neuron: focus.clone(),
            focus_neurons: journal_focus_set(&focus_set),
            focus_stats: Some(focus_stats.clone()),
            candidates: candidates.iter().map(|c| c.provenance.clone()).collect(),
            candidates_requested: Some(config.candidates),
            batch_limit: Some(batch_limit),
            follow_up: followup_burst.clone(),
            neutral_prune: neutral_record.clone(),
            neighbourhood: neighbourhood_record.clone(),
            strategy_allocation: experiment_allocation.clone(),
            analysis_ms,
            memo_hits: memo_delta.hits,
            memo_misses: memo_delta.misses,
            memo_ms_saved: memo_delta.ms_saved,
            cache_skipped,
            cache_deduplicated,
            cache_backfilled,
            cache_lookup_ms,
        };

        let screen_rate = config.screen_sample_rate.filter(|r| *r > 0.0 && *r < 1.0);
        let scorer_start = Instant::now();
        let mut screen_score_map: Option<std::collections::BTreeMap<String, f64>> = None;
        let mut screen_tiers: Option<ScreenTierRecord> = None;
        let mut screen_threshold_record: Option<ScreenThresholdRecord> = None;
        let mut promote_dir: Option<PathBuf> = None;
        // Identity any remembered baseline must still match this experiment
        // (issue #113): a changed creature or a changed corpus invalidates it.
        let baseline_scope = baseline_key(&incumbent, &config.training_data);
        let mut promote_reuse: Option<ScoreResult> = None;
        let mut experiment_scorer_error: Option<String> = None;

        let scores = if let Some(rate) = screen_rate {
            // --- Screen phase (cheap subsample) ---
            let sample = ScoreSample {
                rate,
                phase: experiments.saturating_sub(1),
            };
            log::detail(&format!(
                "screen: scoring baseline + {} candidates at sample-rate={rate} phase={} via {}",
                candidates.len(),
                sample.phase,
                config.scorer_path.display()
            ));
            scorer.set_phase(ScorerCallPhase::Screen);
            let screen_scores =
                match scorer.score_directory_sampled(&batch_dir, &config.training_data, sample) {
                    Ok(s) => s,
                    Err(e) => {
                        handle_scorer_failure(ScorerFailure {
                            consecutive: &mut consecutive_scorer_failures,
                            ledger: &mut strategy_ledger,
                            screen_ledger: &mut screen_ledger,
                            max_consecutive: config.max_consecutive_scorer_failures,
                            err: e.to_string(),
                            warn_label: "screen scorer failed",
                            selector: &mut selectors.weighted,
                            focus_set: &focus_set,
                            min_improvement: config.min_improvement,
                            journal_path: &journal_path,
                            cleanup: &[&batch_dir],
                            preserve_losers: config.preserve_losers,
                            screen_scores: None,
                            screen_tiers: None,
                            screen_thresholds: None,
                            cache_economics: cache_economics.as_mut(),
                            failed_cache: failed_cache.as_mut(),
                            cache_cost,
                            journal: &unaccepted,
                            scorer_ms: scorer_start.elapsed().as_millis(),
                            scorer_calls: journal_calls(scorer.drain()),
                            pending_cache_rebuild_ms: &mut pending_cache_rebuild_ms,
                        })?;
                        continue;
                    }
                };
            let screen_ms = scorer_start.elapsed().as_millis();
            let decision = screen_promote_decision(&screen_scores, &promote_gate)
                .map_err(|e| e.to_string())?;
            // The screen phase is where a skipped candidate would have been
            // scored, so its measured per-creature cost prices every skip.
            if let Some(economics) = cache_economics.as_mut() {
                economics.observe_screen(screen_ms, screen_scores.len());
            }
            // Report the batch against the threshold the shared gate resolved.
            // Under `--screen-threshold-mode per-strategy` that is not the last
            // word — the per-strategy thresholds and the control draw below
            // decide the promoted set, and the line they log is what states it.
            log_scorer_batch_stats_labeled(&screen_scores, screen_ms, decision.threshold, "screen");
            consecutive_scorer_failures = 0;
            if config.neutral_prune {
                observe_neutral_batch(
                    &mut neutral_prune,
                    neutral_record.as_mut(),
                    &experiment_incumbent_id,
                    &incumbent,
                    &candidates,
                    &screen_scores,
                    &edge_source_stats,
                    config,
                );
                unaccepted.neutral_prune = neutral_record.clone();
            }
            screen_score_map = Some(
                screen_scores
                    .iter()
                    .map(|(k, v)| (k.clone(), v.score))
                    .collect(),
            );

            // Per-strategy calibration scales the threshold this batch's own
            // gate resolved, and promotes a control sample below it (#220).
            // Under the shared mode nothing here changes the gate's verdict.
            let promote_stems = match screen_threshold_policy.mode.is_per_strategy() {
                false => decision.stems.clone(),
                true => {
                    let calibrated = calibrate_screen_batch(
                        &screened_candidates(&screen_scores, &candidates)?,
                        decision.threshold,
                        &screen_ledger,
                        &screen_threshold_policy,
                        &mut rng,
                    );
                    log::detail(&format!(
                        "screen thresholds ({}): {} — promoted {} of {} \
                         incl. {} control promotion(s) below threshold",
                        calibrated.record.model_version,
                        threshold_summary(&calibrated.record),
                        calibrated.stems.len(),
                        decision.screened,
                        calibrated.record.controls,
                    ));
                    screen_threshold_record = Some(calibrated.record);
                    calibrated.stems
                }
            };
            screen_tiers = Some(ScreenTierRecord {
                gate: promote_gate.label().to_string(),
                screened: decision.screened as u64,
                promoted: promote_stems.len() as u64,
                threshold: decision.threshold,
                sigma: decision.sigma,
            });
            if promote_stems.is_empty() {
                log::detail("screen empty: no sample improvers → skipping full-corpus score");
                // Sterile focus: dampen so weighted draw explores elsewhere.
                for focus_uuid in &focus_set {
                    selectors.weighted.record_outcome(
                        focus_uuid,
                        false,
                        Some(0.0),
                        false,
                        config.min_improvement,
                    );
                }
                let mut cache_size = None;
                let mut cache_maintenance_ms = None;
                if let Some(cache) = failed_cache.as_mut() {
                    let screened = scored_candidate_indices(
                        screen_score_map
                            .iter()
                            .flat_map(|scores| scores.keys())
                            .map(String::as_str),
                    );
                    insert_failures(
                        cache,
                        &experiment_incumbent_id,
                        &candidates,
                        screened,
                        false,
                        unix_now(),
                    );
                    enforce_cache_ceiling(cache_economics.as_mut(), cache);
                    cache_size = Some(cache.len());
                    cache_maintenance_ms = Some(cache.last_maintenance_ms());
                }
                let economics = account_for_experiment(
                    cache_economics.as_mut(),
                    failed_cache.as_mut(),
                    experiments,
                    cache_cost,
                );
                // Nothing cleared the screen, so every mirrored pair in this
                // batch lost twice: their axes are retired (issue #203).
                let mirror_axis_failures = screen_score_map
                    .as_ref()
                    .map(|scores| axis_failures(&unaccepted.candidates, scores))
                    .unwrap_or_default();
                retire_dead_axes(&mut dead_axes, &mirror_axis_failures, false);
                journal_experiment(
                    &journal_path,
                    &mut strategy_ledger,
                    &mut screen_ledger,
                    &ExperimentRecord::unaccepted(
                        &unaccepted,
                        UnacceptedOutcome {
                            baseline_score: screen_scores
                                .get("baseline")
                                .map(|b| b.score)
                                .unwrap_or(best_score),
                            mirror_axis_failures: (!mirror_axis_failures.is_empty())
                                .then_some(mirror_axis_failures),
                            screen_scores: screen_score_map,
                            screen_tiers,
                            screen_thresholds: screen_threshold_record.clone(),
                            scorer_ms: screen_ms,
                            scorer_calls: journal_calls(scorer.drain()),
                            scorer_error: None,
                            cache_size,
                            cache_maintenance_ms,
                            economics,
                            cache_rebuild_ms: pending_cache_rebuild_ms.take(),
                        },
                    ),
                )?;
                if !config.preserve_losers {
                    let _ = fs::remove_dir_all(&batch_dir);
                }
                continue;
            }

            log::detail(&format!(
                "promote: {} of {} candidate(s) cleared the {} screen gate (Δ > {:.6e}{}) → full corpus",
                promote_stems.len(),
                decision.screened,
                promote_gate.label(),
                decision.threshold,
                match decision.sigma {
                    Some(sigma) => format!(", σ̂ {sigma:.6e}"),
                    None => String::new(),
                }
            ));
            let pdir = config.output_dir.join(format!("promote-exp-{experiments}"));
            // Issue #113: between accepts the incumbent's full-corpus score is
            // a constant the run already holds, so a promote call with a valid
            // remembered score spends the whole call on candidates.
            promote_reuse = match (&remembered_baseline, &baseline_scope) {
                (Some(remembered), Some(scope)) if remembered.may_serve(scope, baseline_policy) => {
                    Some(remembered.result().clone())
                }
                _ => None,
            };
            match &promote_reuse {
                Some(remembered) => {
                    log::detail(&format!(
                        "promote: reusing the remembered full-corpus baseline score={:.12} \
                         (not re-scored this call)",
                        remembered.score
                    ));
                    write_promote_batch_without_baseline(&pdir, &batch_dir, &promote_stems)?;
                }
                None => write_promote_batch(&pdir, &batch_dir, &promote_stems)?,
            }
            promote_dir = Some(pdir.clone());

            let promote_start = Instant::now();
            scorer.set_phase(ScorerCallPhase::Promote);
            match scorer.score_directory(&pdir, &config.training_data) {
                Ok(s) => {
                    let promote_ms = promote_start.elapsed().as_millis();
                    log_scorer_batch_stats_against(
                        &s,
                        s.get("baseline").or(promote_reuse.as_ref()),
                        promote_ms,
                        config.min_improvement,
                        "promote",
                    );
                    if let Some(economics) = cache_economics.as_mut() {
                        economics.observe_promote(promote_ms, s.len());
                    }
                    s
                }
                Err(e) => {
                    handle_scorer_failure(ScorerFailure {
                        consecutive: &mut consecutive_scorer_failures,
                        ledger: &mut strategy_ledger,
                        screen_ledger: &mut screen_ledger,
                        max_consecutive: config.max_consecutive_scorer_failures,
                        err: e.to_string(),
                        warn_label: "promote scorer failed",
                        selector: &mut selectors.weighted,
                        focus_set: &focus_set,
                        min_improvement: config.min_improvement,
                        journal_path: &journal_path,
                        cleanup: &[&batch_dir, &pdir],
                        preserve_losers: config.preserve_losers,
                        screen_scores: screen_score_map,
                        screen_tiers,
                        screen_thresholds: screen_threshold_record.clone(),
                        cache_economics: cache_economics.as_mut(),
                        failed_cache: failed_cache.as_mut(),
                        cache_cost,
                        journal: &unaccepted,
                        scorer_ms: scorer_start.elapsed().as_millis(),
                        scorer_calls: journal_calls(scorer.drain()),
                        pending_cache_rebuild_ms: &mut pending_cache_rebuild_ms,
                    })?;
                    continue;
                }
            }
        } else {
            // --- Single full-corpus score (legacy path) ---
            log::detail(&format!(
                "scoring baseline + {} candidates via {}",
                candidates.len(),
                config.scorer_path.display()
            ));
            scorer.set_phase(ScorerCallPhase::Promote);
            match scorer.score_directory(&batch_dir, &config.training_data) {
                Ok(s) => {
                    let full_ms = scorer_start.elapsed().as_millis();
                    log_scorer_batch_stats_labeled(&s, full_ms, config.min_improvement, "scorer");
                    // With screening off this single batch is the phase a
                    // skipped candidate would have been scored in, so it is
                    // what prices a skip — and nothing here is "promoted", so
                    // no skip may claim a second phase back (issue #92).
                    if let Some(economics) = cache_economics.as_mut() {
                        economics.observe_screen(full_ms, s.len());
                    }
                    s
                }
                Err(e) => {
                    handle_scorer_failure(ScorerFailure {
                        consecutive: &mut consecutive_scorer_failures,
                        ledger: &mut strategy_ledger,
                        screen_ledger: &mut screen_ledger,
                        max_consecutive: config.max_consecutive_scorer_failures,
                        err: e.to_string(),
                        warn_label: "scorer failed",
                        selector: &mut selectors.weighted,
                        focus_set: &focus_set,
                        min_improvement: config.min_improvement,
                        journal_path: &journal_path,
                        cleanup: &[&batch_dir],
                        preserve_losers: config.preserve_losers,
                        screen_scores: None,
                        screen_tiers: None,
                        screen_thresholds: None,
                        cache_economics: cache_economics.as_mut(),
                        failed_cache: failed_cache.as_mut(),
                        cache_cost,
                        journal: &unaccepted,
                        scorer_ms: scorer_start.elapsed().as_millis(),
                        scorer_calls: journal_calls(scorer.drain()),
                        pending_cache_rebuild_ms: &mut pending_cache_rebuild_ms,
                    })?;
                    continue;
                }
            }
        };

        if config.neutral_prune && screen_rate.is_none() {
            observe_neutral_batch(
                &mut neutral_prune,
                neutral_record.as_mut(),
                &experiment_incumbent_id,
                &incumbent,
                &candidates,
                &scores,
                &edge_source_stats,
                config,
            );
            unaccepted.neutral_prune = neutral_record.clone();
        }

        consecutive_scorer_failures = 0;
        // Screen + promote, as before #113; the accept-path verification call
        // is added to it below when it runs.
        let mut scorer_ms = scorer_start.elapsed().as_millis();

        // Resolve the full-corpus baseline this experiment is judged against
        // (issue #113). A fresh score is also the re-verification of any score
        // the run was carrying: two different numbers for the same creature on
        // the same corpus is the state that lands a false accept, so it aborts
        // the run rather than deciding anything.
        let (mut baseline, mut baseline_source) = match scores.get("baseline") {
            Some(fresh) => {
                // Drift canary + remembered update only when reuse is enabled.
                // Default interval=0 scores the incumbent in every promote batch
                // (self-verifying); carrying a cross-promote canary there is a
                // footgun against directory-scorer f32 association noise.
                if baseline_policy.is_enabled() {
                    if let (Some(remembered), Some(scope)) = (&remembered_baseline, &baseline_scope)
                        && remembered.is_valid_for(scope)
                    {
                        let drift = remembered.drift(fresh);
                        if drift > baseline_policy.drift_epsilon {
                            return Err(baseline_drift_error(
                                drift,
                                remembered.result().score,
                                fresh.score,
                                baseline_policy.drift_epsilon,
                                "promote re-verification",
                            ));
                        }
                    }
                    remembered_baseline = baseline_scope
                        .clone()
                        .map(|scope| RememberedBaseline::new(scope, fresh.clone()));
                } else {
                    remembered_baseline = None;
                }
                (fresh.clone(), BaselineSource::Fresh)
            }
            None => {
                // Reached only when this run deliberately omitted the baseline;
                // a scorer that silently dropped it must never be read as a
                // score of zero, which would promote everything.
                let remembered = promote_reuse.clone().ok_or_else(|| {
                    "baseline missing from scorer results and no remembered score is valid"
                        .to_string()
                })?;
                if let Some(carried) = remembered_baseline.as_mut() {
                    carried.note_reuse();
                }
                (remembered, BaselineSource::Remembered)
            }
        };
        if best_score.is_infinite() {
            best_score = baseline.score;
        }
        if opening_baseline_score.is_none() {
            opening_baseline_score = Some(baseline.score);
        }

        let source_dir = promote_dir.as_ref().unwrap_or(&batch_dir);
        let combo_dir = config.output_dir.join(format!("combos-exp-{experiments}"));
        scorer.set_phase(ScorerCallPhase::Combo);
        // Compensated removals are never combo members: the delta merge cannot
        // express a removed synapse (issue #305). They compete as singles
        // below, and only when the full-corpus error did not regress.
        let mut prune_scores: BTreeMap<String, ScoreResult> = BTreeMap::new();
        let mut prune_stems: Vec<String> = Vec::new();
        let select_scores_owned: Option<BTreeMap<String, ScoreResult>> =
            config.neutral_prune.then(|| {
                let (rest, eligible, attempts) = crate::neutral_prune::gate_prune_scores(
                    &incumbent,
                    &candidates,
                    &scores,
                    &baseline,
                    config.min_improvement,
                );
                for attempt in attempts.iter().filter(|a| a.barred) {
                    log::detail(&format!(
                        "neutral-prune: {} barred, full-corpus error regressed by {:.6e}",
                        attempt.stem, attempt.error_delta
                    ));
                }
                prune_stems = attempts.iter().map(|a| a.stem.clone()).collect();
                if let Some(record) = neutral_record.as_mut() {
                    record.error_regressions += attempts.iter().filter(|a| a.barred).count();
                    record.attempt_outcomes = attempts;
                }
                prune_scores = eligible;
                rest
            });
        let select_scores = select_scores_owned.as_ref().unwrap_or(&scores);
        let mut selection = match select_best_with_combinations(
            scorer,
            ComboSelectRequest {
                training_data: &config.training_data,
                incumbent: &incumbent,
                candidates: &candidates,
                scores: select_scores,
                baseline: &baseline,
                min_improvement: config.min_improvement,
                source_dir,
                combo_work_dir: &combo_dir,
                frozen: &frozen,
                quantise,
            },
        ) {
            Ok(s) => s,
            Err(e) => {
                log::warn(&format!(
                    "combo selection failed: {e}; using best improving single if any"
                ));
                crate::combos::collect_improvers_against(
                    select_scores,
                    &baseline,
                    config.min_improvement,
                )
                .into_iter()
                .next()
                .map(|best| ComboSelection {
                    creature_path: source_dir.join(format!("{}.json", best.stem)),
                    stem: best.stem,
                    result: best.result,
                    delta: best.delta,
                    member_indices: vec![best.index],
                    dampen: StackDampenReport::default(),
                    combos_scored: 0,
                    combos_dampened: 0,
                })
            }
        };

        // A compensated removal that held its full-corpus error may still win
        // as a single when it beats whatever the ordinary selection found.
        if let Some(best) = crate::combos::collect_improvers_against(
            &prune_scores,
            &baseline,
            config.min_improvement,
        )
        .into_iter()
        .next()
            && selection.as_ref().is_none_or(|sel| best.delta > sel.delta)
        {
            selection = Some(ComboSelection {
                creature_path: source_dir.join(format!("{}.json", best.stem)),
                stem: best.stem,
                result: best.result,
                delta: best.delta,
                member_indices: vec![best.index],
                dampen: StackDampenReport::default(),
                combos_scored: 0,
                combos_dampened: 0,
            });
        }

        // Issue #113: an accept proposed against a remembered baseline is never
        // swapped in on that number. The winner and the incumbent are re-scored
        // together — same binary, same corpus, same call — so the decision that
        // changes the incumbent is always made from a self-consistent pair.
        if baseline_source == BaselineSource::Remembered
            && selection
                .as_ref()
                .is_some_and(|sel| sel.accepts(config.min_improvement))
        {
            let verify_dir = config.output_dir.join(format!("verify-exp-{experiments}"));
            let winner_path = selection
                .as_ref()
                .map(|sel| sel.creature_path.clone())
                .expect("checked above");
            let verify_start = Instant::now();
            scorer.set_phase(ScorerCallPhase::Promote);
            let verified = verify_accept_pair(
                scorer,
                &incumbent,
                &winner_path,
                &config.training_data,
                &verify_dir,
            );
            scorer_ms = scorer_ms.saturating_add(verify_start.elapsed().as_millis());
            if !config.preserve_losers {
                let _ = fs::remove_dir_all(&verify_dir);
            }
            match verified {
                Ok(pair) => {
                    if let Some(remembered) = &remembered_baseline {
                        let drift = remembered.drift(&pair.baseline);
                        if drift > baseline_policy.drift_epsilon {
                            return Err(baseline_drift_error(
                                drift,
                                remembered.result().score,
                                pair.baseline.score,
                                baseline_policy.drift_epsilon,
                                "accept verification",
                            ));
                        }
                    }
                    let fresh_delta = improvement(pair.winner.score, pair.baseline.score);
                    if accepts_improvement(
                        pair.winner.score,
                        pair.baseline.score,
                        config.min_improvement,
                    ) {
                        log::ok(&format!(
                            "accept verified against a freshly scored baseline: Δ {fresh_delta:+.6e}"
                        ));
                        if let Some(sel) = selection.as_mut() {
                            sel.result = pair.winner.clone();
                            sel.delta = fresh_delta;
                        }
                    } else {
                        log::warn(&format!(
                            "accept withdrawn: the freshly scored pair rejects {} (Δ {fresh_delta:+.6e} ≤ {:.6e})",
                            selection
                                .as_ref()
                                .map(|sel| sel.stem.clone())
                                .unwrap_or_default(),
                            config.min_improvement
                        ));
                        selection = None;
                    }
                    baseline = pair.baseline.clone();
                    remembered_baseline = if baseline_policy.is_enabled() {
                        baseline_scope
                            .clone()
                            .map(|scope| RememberedBaseline::new(scope, pair.baseline))
                    } else {
                        None
                    };
                    baseline_source = BaselineSource::RememberedVerified;
                }
                Err(e) => {
                    // No fresh pair, no swap: a verification that could not run
                    // is a rejected accept, never an unverified one.
                    consecutive_scorer_failures += 1;
                    log::warn(&format!("accept verification failed: {e}; not accepting"));
                    experiment_scorer_error = Some(e.clone());
                    selection = None;
                    if consecutive_scorer_failures >= config.max_consecutive_scorer_failures {
                        return Err(format!(
                            "aborting after {consecutive_scorer_failures} consecutive scorer failures; last error: {e}"
                        ));
                    }
                }
            }
        }

        let (combo_members, combos_scored, combos_dampened, combo_dampen) = match &selection {
            Some(sel) if sel.combos_scored > 0 || sel.member_indices.len() > 1 => (
                (sel.member_indices.len() > 1).then_some(sel.member_indices.len()),
                Some(sel.combos_scored),
                Some(sel.combos_dampened),
                (!sel.dampen.is_empty()).then(|| sel.dampen.clone()),
            ),
            _ => (None, None, None, None),
        };

        let mut accepted = false;
        let mut improvement = None;
        let mut winner_stem = None;
        let mut winner_member_indices = None;
        // Focuses credited with the accept. Only these are boosted; the rest of
        // the focus set is dampened as sterile, exactly as a losing single-focus
        // experiment always was (issue #109, following the #74 member rule).
        let mut accepted_focuses: std::collections::BTreeSet<String> =
            std::collections::BTreeSet::new();
        // Issue #130: the gate reads the selection's own Δ, which was formed
        // inside the call that scored the winner. Re-subtracting the promote
        // call's baseline would compare a combo winner against a number
        // measured beside a different set of creatures.
        if let Some(sel) = selection
            && sel.accepts(config.min_improvement)
        {
            if screen_rate.is_some() {
                log::detail(
                    "accepting on full-corpus promote score (screen used a scorer subsample)",
                );
            } else if matches!(config.stats_mode, crate::observations::StatsMode::Quick) {
                log::detail(
                    "accepting on full-corpus scorer (analysis used a quick sample; directions may differ)",
                );
            }
            let strategy = sel
                .member_indices
                .first()
                .and_then(|i| candidates.get(*i).map(|c| c.provenance.strategy))
                .unwrap_or(CandidateStrategy::Random);
            // Every member of the winner names the focus it was proposed for,
            // so a K > 1 accept credits the focus that earned it rather than
            // whichever focus happened to be drawn first (issue #109).
            accepted_focuses = winning_focuses(&sel.member_indices, &candidates);
            let winner_focus = accepted_focuses
                .iter()
                .next()
                .cloned()
                .unwrap_or_else(|| focus.clone());
            let delta = sel.delta;
            log::ok(&format!(
                "🏆 accepted {}: score={} (+{delta:.3e}, {} member(s))",
                sel.stem,
                sel.result.score,
                sel.member_indices.len()
            ));
            let winner_json = fs::read_to_string(&sel.creature_path).map_err(|e| e.to_string())?;
            let previous = incumbent.clone();
            incumbent = load_creature(&winner_json)
                .map_err(|e| format!("{}: {e}", sel.creature_path.display()))?;
            // An accepted winner is a mutation of the incumbent: its
            // observation width must be the one the run started with (#165).
            assert_same_width(&previous, &incumbent)
                .map_err(|e| format!("{}: {e}", sel.creature_path.display()))?;
            // The analysis the memo holds describes the creature we just
            // replaced — every entry is stale from here (issue #106). So is the
            // remembered baseline: it scores the old incumbent, and the next
            // promote call must establish the new one's score fresh (#113).
            analysis_memo.invalidate();
            remembered_baseline = None;
            let opening = opening_baseline_score.unwrap_or(baseline.score);
            last_accept_focus = winner_focus.clone();
            last_accept_strategy = strategy;
            last_accept_error = sel.result.error;
            creature_meta.stamp_acceptance(&LamarckProgress {
                acceptances: acceptances + 1,
                score: sel.result.score,
                error: sel.result.error,
                opening_score: opening,
                focus_neuron: &winner_focus,
                strategy,
                experiments,
            });
            // Neurons this win grew are the strongest local evidence a focus
            // region can be built from, so remember them for the next expansion
            // (issue #222). Bounded by the region's own neuron cap: an older
            // growth has long since been proposed against.
            if let Some(ledger) = &neighbourhood_ledger {
                let previous_uuids: std::collections::HashSet<&str> =
                    previous.neurons.iter().map(|n| n.uuid.as_str()).collect();
                for neuron in &incumbent.neurons {
                    if !previous_uuids.contains(neuron.uuid.as_str()) {
                        grown_neurons.insert(0, neuron.uuid.clone());
                    }
                }
                grown_neurons.truncate(ledger.limits().neurons);
            }
            // Neurons the winner grew are Lamarck's, so they get their own
            // provenance tag; the ones it inherited keep theirs (issue #187).
            creature_meta.stamp_new_neurons(
                &previous,
                &incumbent,
                &NeuronOrigin {
                    strategy,
                    focus_neuron: &winner_focus,
                    experiment: experiments,
                },
            );
            let winning_mutation = {
                let names: Vec<&str> = sel
                    .member_indices
                    .iter()
                    .filter_map(|&i| candidates.get(i))
                    .map(|c| c.provenance.mutation.as_str())
                    .collect();
                if names.is_empty() {
                    sel.stem.clone()
                } else {
                    names.join("+")
                }
            };
            crate::condition_quantise::stamp_conditions(
                &mut creature_meta,
                &previous,
                &incumbent,
                &crate::condition_quantise::ConditionStamp {
                    policy: quantise,
                    seed,
                    corpus: &observations.corpus_identity,
                    mutation: &winning_mutation,
                    experiment: experiments as usize,
                },
            );
            let tagged = serialize_creature_with_meta(&incumbent, &creature_meta)?;
            log::detail(&format!(
                "🏷️  {}",
                creature_meta
                    .tags
                    .iter()
                    .find(|t| t.name == "lamarck")
                    .map(|t| t.value.as_str())
                    .unwrap_or("(no lamarck tag)")
            ));
            fs::write(&best_path, &tagged).map_err(|e| e.to_string())?;
            fs::create_dir_all(&winners_dir).map_err(|e| e.to_string())?;
            fs::write(
                winners_dir.join(format!("winner-{experiments:04}.json")),
                &tagged,
            )
            .map_err(|e| e.to_string())?;
            best_score = sel.result.score;
            accepted = true;
            acceptances += 1;
            // The scorer has just confirmed useful structure or gradient at one
            // place in the creature. Plan a bounded local search there before
            // returning to the broad mix (issue #219); the plan replaces any
            // burst still live, whose parent is no longer the incumbent.
            followup_plan = followup_budget.and_then(|budget| {
                FollowUpPlan::from_accept(
                    &previous,
                    &incumbent,
                    FollowUpParent {
                        experiment: experiments,
                        winner_stem: sel.stem.clone(),
                        strategy,
                        focus_neuron: winner_focus.clone(),
                    },
                    budget,
                )
            });
            improvement = Some(delta);
            winner_stem = Some(sel.stem.clone());
            winner_member_indices = Some(sel.member_indices.clone());

            // Record structural improvements into the local graft store.
            // Combo accepts must persist each member's solo-sized delta — never
            // the dampened merged creature (replay would then double-dampen).
            if let Some((grafts_path, store)) = graft_store.as_mut() {
                let mut recorded_any = false;
                let structural_members: Vec<&Candidate> = if sel.member_indices.len() <= 1 {
                    sel.member_indices
                        .first()
                        .and_then(|i| candidates.get(*i))
                        .filter(|c| {
                            matches!(
                                c.provenance.strategy,
                                CandidateStrategy::StructuralAdd
                                    | CandidateStrategy::StructuralAddNeuron
                            )
                        })
                        .into_iter()
                        .collect()
                } else {
                    sel.member_indices
                        .iter()
                        .filter_map(|i| candidates.get(*i))
                        .filter(|c| {
                            matches!(
                                c.provenance.strategy,
                                CandidateStrategy::StructuralAdd
                                    | CandidateStrategy::StructuralAddNeuron
                            )
                        })
                        .collect()
                };
                for member in structural_members {
                    // Solo weights from the member candidate (not dampened incumbent).
                    if let Some(id) =
                        record_structural_acceptance(store, &previous, &member.creature)
                    {
                        log::detail(&format!("grafts: recorded structural accept {id}"));
                        recorded_any = true;
                    }
                }
                if recorded_any && let Err(e) = store.save(grafts_path) {
                    log::warn(&format!(
                        "grafts: failed to save {}: {e}",
                        grafts_path.display()
                    ));
                }
            }
        } else {
            log::detail("no candidate met the acceptance threshold");
        }

        let mut cache_size = None;
        let mut cache_maintenance_ms = None;
        if let Some(cache) = failed_cache.as_mut() {
            let mut promoted = if screen_score_map.is_some() {
                scored_candidate_indices(scores.keys().map(String::as_str))
            } else {
                BTreeSet::new()
            };
            let mut screened = scored_candidate_indices(
                scores.keys().map(String::as_str).chain(
                    screen_score_map
                        .iter()
                        .flat_map(|screen| screen.keys())
                        .map(String::as_str),
                ),
            );
            for index in winner_member_indices.iter().flatten() {
                promoted.remove(index);
                screened.remove(index);
            }
            screened.retain(|index| !promoted.contains(index));
            insert_failures(
                cache,
                &experiment_incumbent_id,
                &candidates,
                promoted,
                true,
                unix_now(),
            );
            insert_failures(
                cache,
                &experiment_incumbent_id,
                &candidates,
                screened,
                false,
                unix_now(),
            );
            enforce_cache_ceiling(cache_economics.as_mut(), cache);
            cache_size = Some(cache.len());
            cache_maintenance_ms = Some(cache.last_maintenance_ms());
        }
        let economics = account_for_experiment(
            cache_economics.as_mut(),
            failed_cache.as_mut(),
            experiments,
            cache_cost,
        );

        record_focus_outcomes(
            &mut selectors.weighted,
            &focus_set,
            &accepted_focuses,
            &scores,
            &baseline,
            &candidates,
            config.min_improvement,
        );

        // Issue #305: credit a removal that won, and charge the removals their
        // share of this round's scorer time.
        if let Some(record) = neutral_record.as_mut() {
            if accepted
                && winner_stem
                    .as_ref()
                    .is_some_and(|stem| prune_stems.contains(stem))
            {
                record.confirmed_improvements += 1;
            }
            record.marginal_cost_ms = crate::neutral_prune::marginal_cost_ms(
                scorer_ms,
                record.attempts,
                candidates.len(),
            );
        }

        // A promote call that omitted the baseline still journals the score the
        // experiment was judged against, so `scores.baseline` means the same
        // thing to every reader; `baselineSource` says where it came from.
        let mut score_map: std::collections::BTreeMap<String, f64> =
            scores.iter().map(|(k, v)| (k.clone(), v.score)).collect();
        score_map.insert("baseline".to_string(), baseline.score);
        // Both halves of a mirrored pair must be priced by one call: the screen
        // map covers the whole batch, the promote map only what it promoted, so
        // the screen map is preferred wherever it exists (issue #203).
        let mirror_axis_failures = axis_failures(
            &unaccepted.candidates,
            screen_score_map.as_ref().unwrap_or(&score_map),
        );
        retire_dead_axes(&mut dead_axes, &mirror_axis_failures, accepted);
        journal_experiment(
            &journal_path,
            &mut strategy_ledger,
            &mut screen_ledger,
            &ExperimentRecord {
                experiment_number: experiments,
                timestamp_unix: unix_now(),
                seed: Some(seed),
                incumbent_id: incumbent_id(&incumbent),
                baseline_score: baseline.score,
                focus_neuron: focus.clone(),
                focus_neurons: journal_focus_set(&focus_set),
                focus_stats: Some(focus_stats.clone()),
                candidates: candidates.iter().map(|c| c.provenance.clone()).collect(),
                candidates_requested: Some(config.candidates),
                batch_limit: Some(batch_limit),
                follow_up: followup_burst,
                neutral_prune: neutral_record,
                neighbourhood: neighbourhood_record,
                strategy_allocation: experiment_allocation,
                scores: score_map,
                mirror_axis_failures: (!mirror_axis_failures.is_empty())
                    .then_some(mirror_axis_failures),
                screen_scores: screen_score_map,
                screen_tiers,
                screen_thresholds: screen_threshold_record,
                baseline_source: Some(baseline_source),
                winner: winner_stem,
                improvement,
                accepted,
                analysis_ms,
                memo_hits: memo_delta.hits,
                memo_misses: memo_delta.misses,
                memo_ms_saved: memo_delta.ms_saved,
                scorer_ms,
                scorer_calls: journal_calls(scorer.drain()),
                scorer_error: experiment_scorer_error,
                combo_members,
                combo_member_indices: winner_member_indices,
                combos_scored,
                combos_dampened,
                combo_dampen,
                cache_skipped,
                cache_deduplicated,
                cache_backfilled,
                cache_size,
                cache_lookup_ms,
                cache_maintenance_ms,
                cache_saved_ms: economics.map(|e| e.saved_ms),
                cache_spent_ms: economics.map(|e| e.spent_ms),
                cache_net_cumulative_ms: economics.map(|e| e.net_cumulative_ms),
                cache_resident_bytes: economics.map(|e| e.resident_bytes),
                cache_rebuild_ms: pending_cache_rebuild_ms.take(),
            },
        )?;

        if !config.preserve_losers {
            let _ = fs::remove_dir_all(&batch_dir);
            if let Some(pdir) = &promote_dir {
                let _ = fs::remove_dir_all(pdir);
            }
            let _ = fs::remove_dir_all(&combo_dir);
        }
    };

    // Any call not already journalled on an experiment or replay line — a run
    // cancelled mid-experiment leaves one behind — still has to reach the
    // journal, or the fixed-cost regression is fitted to a subset (issue #112).
    journal_scorer_calls(&journal_path, "trailing", scorer.drain())?;
    let scorer_successes = scorer.successes();
    let scorer_failures = scorer.failures();

    if experiments > 0 && scorer_successes == 0 {
        return Err(format!(
            "no successful scorer batches ({scorer_failures} failures); check rust_scorer path/binary"
        ));
    }

    // Final check-in tag: full run experiment count (may exceed last-accept exp).
    if acceptances > 0 {
        let opening = opening_baseline_score.unwrap_or(best_score);
        let error = if last_accept_error.is_finite() {
            last_accept_error
        } else {
            creature_meta
                .tags
                .iter()
                .find(|t| t.name == "error")
                .and_then(|t| t.value.parse().ok())
                .unwrap_or(f64::NAN)
        };
        creature_meta.stamp_acceptance(&LamarckProgress {
            acceptances,
            score: best_score,
            error,
            opening_score: opening,
            focus_neuron: &last_accept_focus,
            strategy: last_accept_strategy,
            experiments,
        });
        let tagged = serialize_creature_with_meta(&incumbent, &creature_meta)?;
        log::detail(&format!(
            "🏷️  final {}",
            creature_meta
                .tags
                .iter()
                .find(|t| t.name == "lamarck")
                .map(|t| t.value.as_str())
                .unwrap_or("(no lamarck tag)")
        ));
        fs::write(&best_path, &tagged).map_err(|e| e.to_string())?;
    }

    // Snapshot the cache so the next run does not have to replay the journal.
    // A failed write is a warning, never a failed run: the journal remains the
    // source of truth and the next startup can always rebuild from it.
    // A stand-down decided by the final experiment still has to be journalled,
    // even though the loop is already over.
    apply_pending_stand_down(
        cache_economics.as_mut(),
        &mut failed_cache,
        &journal_path,
        unix_now(),
    )?;

    // Carry this run's decayed operator evidence to the next run (issue #221).
    // Keyed to the incumbent the run *ends* on, which is the creature the
    // evidence was last measured against.
    write_strategy_priors(
        &priors_policy,
        priors_write_back,
        &strategy_ledger,
        &incumbent,
        &config.training_data,
        config.min_improvement,
        unix_now(),
    );

    if let Some(cache) = failed_cache.as_ref() {
        let snapshot_start = Instant::now();
        match write_snapshot(&config.output_dir, cache, unix_now()) {
            Ok(bytes) => {
                if let Some(economics) = cache_economics.as_mut() {
                    economics.record_snapshot(snapshot_start.elapsed().as_millis(), bytes);
                }
                log::info(&format!(
                    "failed-cache: wrote {} entr(ies) ({bytes} bytes) to {}",
                    cache.len(),
                    snapshot_path(&config.output_dir).display()
                ));
            }
            Err(e) => log::warn(&format!("failed-cache: could not write snapshot: {e}")),
        }
    }

    // One line, every field: what the cache saved, what it cost, and how big it
    // got. Downstream tooling parses this, so it is emitted for every cache-on
    // run — including one that stood down (issue #92).
    let cache_summary = cache_economics.as_ref().map(CacheEconomics::summary);
    if let Some(summary) = &cache_summary {
        log::info(&summary.summary_line());
    }

    Ok(RunResult {
        best_path,
        journal_path,
        best_score,
        experiments,
        acceptances,
        scorer_failures,
        scorer_successes,
        opening_baseline_score,
        seed,
        stop_reason,
        cache_economics: cache_summary,
    })
}

/// Best full-corpus Δ vs baseline among the candidates proposed for `focus`.
///
/// With one focus every scored stem belongs to it, so this is the whole-batch
/// best Δ the focus history has always been fed. With several, each focus is
/// judged only on what it actually proposed (issue #109).
fn best_focus_delta(
    scores: &std::collections::BTreeMap<String, ScoreResult>,
    baseline: &ScoreResult,
    candidates: &[Candidate],
    focus: &str,
) -> Option<f64> {
    scores
        .iter()
        .filter(|(stem, _)| stem.as_str() != "baseline")
        .filter(|(stem, _)| {
            candidate_stem_index(stem)
                .and_then(|i| candidates.get(i))
                .is_some_and(|c| c.provenance.focus_neuron == focus)
        })
        .map(|(_, r)| improvement(r.score, baseline.score))
        .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
}

/// Focuses that produced the accepted winner's members (issue #109).
///
/// A merged combo can span more than one focus, so every member's focus is
/// credited — the same rule issue #74 applied to member strategies.
fn winning_focuses(
    member_indices: &[usize],
    candidates: &[Candidate],
) -> std::collections::BTreeSet<String> {
    member_indices
        .iter()
        .filter_map(|i| candidates.get(*i))
        .map(|c| c.provenance.focus_neuron.clone())
        .collect()
}

/// Feed a scored experiment back into the weighted focus history (issue #109).
///
/// Each focus is judged on its **own** candidates: the focus that produced the
/// winner is boosted, and a focus whose proposals went nowhere is dampened as
/// sterile even when the experiment as a whole accepted. With one focus this is
/// exactly the pre-#109 single call — the whole batch is that focus's.
///
/// A follow-up probe carries the focus of the win it explores (issue #219),
/// which the experiment need not have drawn. That focus is recorded too when it
/// earned the accept: dropping it would dampen every drawn focus for a win and
/// boost nothing, teaching the selector the opposite of what happened.
fn record_focus_outcomes(
    selector: &mut WeightedFocusSelector,
    focus_set: &[String],
    accepted_focuses: &std::collections::BTreeSet<String>,
    scores: &std::collections::BTreeMap<String, ScoreResult>,
    baseline: &ScoreResult,
    candidates: &[Candidate],
    min_improvement: f64,
) {
    let credited_outside_set = accepted_focuses
        .iter()
        .filter(|focus| !focus_set.contains(focus));
    for focus_uuid in focus_set.iter().chain(credited_outside_set) {
        selector.record_outcome(
            focus_uuid,
            accepted_focuses.contains(focus_uuid),
            best_focus_delta(scores, baseline, candidates, focus_uuid),
            false,
            min_improvement,
        );
    }
}

/// Journal fields known before scoring, shared by every unaccepted write.
///
/// Outcome fields (`scores`, `winner`, `improvement`, `accepted`, combo
/// reports, `baseline_source`) are the rejected defaults on
/// [`ExperimentRecord::unaccepted`] — one site, so a new journal field cannot
/// land on three of four unaccepted writes and miss the fourth (issue #139).
struct UnacceptedJournal {
    experiment_number: u64,
    seed: Option<u64>,
    incumbent_id: String,
    baseline_score: f64,
    focus_neuron: String,
    focus_neurons: Option<Vec<String>>,
    focus_stats: Option<FocusNeuronStats>,
    candidates: Vec<CandidateProvenance>,
    candidates_requested: Option<usize>,
    batch_limit: Option<BatchLimit>,
    follow_up: Option<FollowUpBurst>,
    neutral_prune: Option<crate::neutral_prune::NeutralPruneRecord>,
    neighbourhood: Option<NeighbourhoodExpansion>,
    strategy_allocation: Option<StrategyAllocation>,
    analysis_ms: u128,
    memo_hits: u64,
    memo_misses: u64,
    memo_ms_saved: u128,
    cache_skipped: Option<usize>,
    cache_deduplicated: Option<usize>,
    cache_backfilled: Option<usize>,
    cache_lookup_ms: Option<u128>,
}

/// Fields that differ across unaccepted journal writes (issue #139).
struct UnacceptedOutcome {
    baseline_score: f64,
    mirror_axis_failures: Option<Vec<String>>,
    screen_scores: Option<BTreeMap<String, f64>>,
    screen_tiers: Option<ScreenTierRecord>,
    screen_thresholds: Option<ScreenThresholdRecord>,
    scorer_ms: u128,
    scorer_calls: Option<Vec<ScorerCallRecord>>,
    scorer_error: Option<String>,
    cache_size: Option<usize>,
    cache_maintenance_ms: Option<u128>,
    economics: Option<ExperimentEconomics>,
    cache_rebuild_ms: Option<u128>,
}

impl ExperimentRecord {
    /// A finished experiment that did not accept — scorer failure or screen-empty.
    fn unaccepted(journal: &UnacceptedJournal, outcome: UnacceptedOutcome) -> Self {
        Self {
            experiment_number: journal.experiment_number,
            timestamp_unix: unix_now(),
            seed: journal.seed,
            incumbent_id: journal.incumbent_id.clone(),
            baseline_score: outcome.baseline_score,
            focus_neuron: journal.focus_neuron.clone(),
            focus_neurons: journal.focus_neurons.clone(),
            focus_stats: journal.focus_stats.clone(),
            candidates: journal.candidates.clone(),
            candidates_requested: journal.candidates_requested,
            batch_limit: journal.batch_limit,
            follow_up: journal.follow_up.clone(),
            neutral_prune: journal.neutral_prune.clone(),
            neighbourhood: journal.neighbourhood.clone(),
            strategy_allocation: journal.strategy_allocation.clone(),
            scores: BTreeMap::new(),
            mirror_axis_failures: outcome.mirror_axis_failures,
            screen_scores: outcome.screen_scores,
            screen_tiers: outcome.screen_tiers,
            screen_thresholds: outcome.screen_thresholds,
            baseline_source: None,
            winner: None,
            improvement: None,
            accepted: false,
            analysis_ms: journal.analysis_ms,
            memo_hits: journal.memo_hits,
            memo_misses: journal.memo_misses,
            memo_ms_saved: journal.memo_ms_saved,
            scorer_ms: outcome.scorer_ms,
            scorer_calls: outcome.scorer_calls,
            scorer_error: outcome.scorer_error,
            combo_members: None,
            combo_member_indices: None,
            combos_scored: None,
            combos_dampened: None,
            combo_dampen: None,
            cache_skipped: journal.cache_skipped,
            cache_deduplicated: journal.cache_deduplicated,
            cache_backfilled: journal.cache_backfilled,
            cache_size: outcome.cache_size,
            cache_lookup_ms: journal.cache_lookup_ms,
            cache_maintenance_ms: outcome.cache_maintenance_ms,
            cache_saved_ms: outcome.economics.map(|e| e.saved_ms),
            cache_spent_ms: outcome.economics.map(|e| e.spent_ms),
            cache_net_cumulative_ms: outcome.economics.map(|e| e.net_cumulative_ms),
            cache_resident_bytes: outcome.economics.map(|e| e.resident_bytes),
            cache_rebuild_ms: outcome.cache_rebuild_ms,
        }
    }
}

/// Retire the axes whose mirrored pair lost in both directions (issue #203).
///
/// `accepted` says the incumbent changed this experiment: every retired axis
/// was measured against the creature that has just been replaced — including
/// the ones this batch found — so the set is cleared rather than extended.
fn retire_dead_axes(dead_axes: &mut Vec<String>, failures: &[String], accepted: bool) {
    if accepted {
        dead_axes.clear();
        return;
    }
    for axis in failures {
        if !dead_axes.contains(axis) {
            dead_axes.push(axis.clone());
        }
    }
}

/// Inputs to the one scorer-batch-failure policy (issue #139).
struct ScorerFailure<'a> {
    consecutive: &'a mut u32,
    ledger: &'a mut StrategyLedger,
    screen_ledger: &'a mut ScreenThresholdLedger,
    max_consecutive: u32,
    err: String,
    warn_label: &'a str,
    selector: &'a mut WeightedFocusSelector,
    focus_set: &'a [String],
    min_improvement: f64,
    journal_path: &'a Path,
    cleanup: &'a [&'a Path],
    preserve_losers: bool,
    screen_scores: Option<BTreeMap<String, f64>>,
    screen_tiers: Option<ScreenTierRecord>,
    screen_thresholds: Option<ScreenThresholdRecord>,
    cache_economics: Option<&'a mut CacheEconomics>,
    failed_cache: Option<&'a mut FailedCandidateCache>,
    cache_cost: ExperimentCost,
    journal: &'a UnacceptedJournal,
    scorer_ms: u128,
    scorer_calls: Option<Vec<ScorerCallRecord>>,
    pending_cache_rebuild_ms: &'a mut Option<u128>,
}

/// Detect neutral hints in a scored batch and nominate compensated removals for
/// the next one (issue #305).
#[allow(clippy::too_many_arguments)]
fn observe_neutral_batch(
    ledger: &mut crate::neutral_prune::NeutralPruneLedger,
    record: Option<&mut crate::neutral_prune::NeutralPruneRecord>,
    incumbent_id: &str,
    incumbent: &neat_core::CreatureExport,
    candidates: &[Candidate],
    scores: &BTreeMap<String, ScoreResult>,
    source_stats: &crate::neutral_prune::SourceStatsMap,
    config: &LamarckConfig,
) {
    let hints = crate::neutral_prune::detect_neutral_hints(
        incumbent,
        candidates,
        scores,
        source_stats,
        ledger.frozen(),
        config.min_improvement,
    );
    let outcome = ledger.nominate(
        incumbent_id,
        incumbent,
        hints,
        source_stats,
        (config.candidates / 4).max(1),
    );
    log::detail(&format!(
        "neutral-prune: {} hint(s), {} deduplicated, {} declined, {} nominated",
        outcome.hints.len(),
        outcome.deduplicated,
        outcome.declined.len(),
        outcome.nominated
    ));
    if let Some(record) = record {
        record.hints = outcome.hints;
        record.deduplicated = outcome.deduplicated;
        record.declined = outcome.declined;
        record.nominated = outcome.nominated;
    }
}

/// Cut `ordinary` to `keep` and unpair any kept half whose twin was cut, so a
/// half without its twin in the batch carries `mirror: None` (issues #305, #203).
fn trim_ordinary_keeping_pairs_honest(ordinary: &mut Vec<Candidate>, keep: usize) {
    let cut = ordinary.split_off(keep.min(ordinary.len()));
    for candidate in ordinary.iter_mut() {
        let Some(pair) = candidate.provenance.mirror.as_ref() else {
            continue;
        };
        let twin_cut = cut.iter().any(|other| {
            other.provenance.mirror.as_ref().is_some_and(|o| {
                // A pair is keyed on axis and step: one axis can carry
                // several pairs of different step sizes in a batch.
                o.axis == pair.axis && o.role != pair.role && (o.delta + pair.delta).abs() < 1e-12
            })
        });
        if twin_cut {
            candidate.provenance.mirror = None;
        }
    }
}

/// Apply the one scorer-batch-failure policy (issue #139).
///
/// Increments the consecutive-failure counter, warns, dampens every focus,
/// journals an unaccepted record, deletes work dirs unless `--preserve-losers`,
/// and aborts once `max_consecutive` is hit. A scorer crash is not mutation
/// evidence, so nothing is inserted into the failed-candidate cache — but
/// work the cache already saved this experiment is still accounted.
///
/// Accept-verification failures stay on their own path: they do not journal a
/// rejected experiment or `continue`.
fn handle_scorer_failure(failure: ScorerFailure<'_>) -> Result<(), String> {
    *failure.consecutive += 1;
    log::warn(&format!("{}: {}", failure.warn_label, failure.err));
    record_focus_failure(failure.selector, failure.focus_set, failure.min_improvement);
    let cache_size = failure
        .failed_cache
        .as_deref()
        .map(FailedCandidateCache::len);
    let cache_maintenance_ms = failure
        .failed_cache
        .as_deref()
        .map(FailedCandidateCache::last_maintenance_ms);
    let economics = account_for_experiment(
        failure.cache_economics,
        failure.failed_cache,
        failure.journal.experiment_number,
        failure.cache_cost,
    );
    journal_experiment(
        failure.journal_path,
        failure.ledger,
        failure.screen_ledger,
        &ExperimentRecord::unaccepted(
            failure.journal,
            UnacceptedOutcome {
                baseline_score: failure.journal.baseline_score,
                // A batch that never scored measured no pair (issue #203).
                mirror_axis_failures: None,
                screen_scores: failure.screen_scores,
                screen_tiers: failure.screen_tiers,
                screen_thresholds: failure.screen_thresholds,
                scorer_ms: failure.scorer_ms,
                scorer_calls: failure.scorer_calls,
                scorer_error: Some(failure.err.clone()),
                cache_size,
                cache_maintenance_ms,
                economics,
                cache_rebuild_ms: failure.pending_cache_rebuild_ms.take(),
            },
        ),
    )?;
    if !failure.preserve_losers {
        for path in failure.cleanup {
            let _ = fs::remove_dir_all(path);
        }
    }
    if *failure.consecutive >= failure.max_consecutive {
        return Err(format!(
            "aborting after {} consecutive scorer failures; last error: {}",
            failure.consecutive, failure.err
        ));
    }
    Ok(())
}

/// Record a scorer failure against every focus the experiment proposed against.
fn record_focus_failure(
    selector: &mut WeightedFocusSelector,
    focus_set: &[String],
    min_improvement: f64,
) {
    for focus_uuid in focus_set {
        selector.record_outcome(focus_uuid, false, None, true, min_improvement);
    }
}

/// The focus set a journal line records.
///
/// `None` for a single focus, so a `--focus-count 1` journal keeps its
fn account_for_experiment(
    economics: Option<&mut CacheEconomics>,
    cache: Option<&mut FailedCandidateCache>,
    experiment_number: u64,
    cost: ExperimentCost,
) -> Option<ExperimentEconomics> {
    let economics = economics?;
    if economics.stood_down() {
        return None;
    }
    let (maintenance_micros, entries) = match cache {
        Some(cache) => (cache.take_maintenance_micros(), cache.len()),
        None => (0, 0),
    };
    Some(economics.record_experiment(
        experiment_number,
        ExperimentCost {
            maintenance_micros,
            entries,
            ..cost
        },
    ))
}

/// Evict down to the byte ceiling, logging the bite: a bound that truncates the
/// cache silently reads as a working cache (issue #92).
fn enforce_cache_ceiling(economics: Option<&mut CacheEconomics>, cache: &mut FailedCandidateCache) {
    let Some(economics) = economics else {
        return;
    };
    if let Some(bite) = economics.enforce_ceiling(cache) {
        log::warn(&bite.message());
    }
}

/// Journal a decided stand-down and take the cache out of play for the rest of
/// the run.
fn apply_pending_stand_down(
    economics: Option<&mut CacheEconomics>,
    failed_cache: &mut Option<FailedCandidateCache>,
    journal_path: &Path,
    timestamp_unix: u64,
) -> Result<(), String> {
    let Some(economics) = economics else {
        return Ok(());
    };
    let Some(stand_down) = economics.take_stand_down() else {
        return Ok(());
    };
    log::warn(&stand_down.message());
    append_journal_line(
        journal_path,
        &CacheStandDownRecord::new(&stand_down, timestamp_unix),
    )?;
    *failed_cache = None;
    Ok(())
}

/// pre-#109 shape and every existing reader stays correct.
fn journal_focus_set(focus_set: &[String]) -> Option<Vec<String>> {
    (focus_set.len() > 1).then(|| focus_set.to_vec())
}

fn incumbent_id(creature: &neat_core::CreatureExport) -> String {
    format!(
        "in{}-out{}-n{}-s{}",
        creature.input,
        creature.output,
        creature.neurons.len(),
        creature.synapses.len()
    )
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Journal one experiment and fold it into the strategy ledger (issue #218).
///
/// Every journalled experiment updates the ledger, including the ones that
/// accepted nothing: scorer time spent for no return is evidence too, and a
/// ledger fed only the experiments that promoted would price every strategy
/// off its best day. One site, so a new journal write cannot quietly stop
/// feeding the allocator.
fn journal_experiment(
    path: &Path,
    ledger: &mut StrategyLedger,
    screen_ledger: &mut ScreenThresholdLedger,
    record: &ExperimentRecord,
) -> Result<(), String> {
    ledger.observe(record);
    screen_ledger.observe(record);
    append_journal(path, record)
}

fn append_journal(path: &Path, record: &ExperimentRecord) -> Result<(), String> {
    append_journal_line(path, record)
}

/// Append one serialisable journal line (header or experiment) to the journal.
fn append_journal_line(path: &Path, line: &impl Serialize) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    let encoded = serde_json::to_string(line).map_err(|e| e.to_string())?;
    writeln!(file, "{encoded}").map_err(|e| e.to_string())?;
    Ok(())
}

/// Journal field for a drained set of scorer calls (issue #112).
///
/// An empty set is omitted rather than written as `[]`, so a journal line only
/// carries the field when the phase it describes actually called the scorer.
fn journal_calls(calls: Vec<ScorerCallRecord>) -> Option<Vec<ScorerCallRecord>> {
    (!calls.is_empty()).then_some(calls)
}

/// Write scorer calls that belong to no experiment on their own line (#112).
///
/// A no-op when nothing was recorded; a blank line would say the run made calls
/// it did not.
fn journal_scorer_calls(
    path: &Path,
    stage: &str,
    calls: Vec<ScorerCallRecord>,
) -> Result<(), String> {
    if calls.is_empty() {
        return Ok(());
    }
    append_journal_line(
        path,
        &ScorerCallsRecord {
            record: ScorerCallsKind::ScorerCalls,
            timestamp_unix: unix_now(),
            stage: stage.to_string(),
            calls,
        },
    )
}

/// Fingerprints the operator priors of this run are keyed to (issue #221).
///
/// A corpus that cannot be fingerprinted yields `None`, which the confidence
/// model reads as a mismatch — unconfirmed is not confirmed — and the run says
/// so rather than trusting history it cannot key.
fn prior_source(incumbent: &neat_core::CreatureExport, training_data: &Path) -> PriorSource {
    let training_key = match training_data_key(training_data) {
        Ok(key) => Some(key),
        Err(e) => {
            log::warn(&format!(
                "strategy-priors: training data could not be fingerprinted: {e}; \
                 priors are discounted as if the corpus had changed"
            ));
            None
        }
    };
    PriorSource {
        incumbent_id: incumbent_id(incumbent),
        creature_fingerprint: crate::memo::creature_fingerprint(incumbent),
        training_key,
    }
}

/// Seed `ledger` from persisted operator priors and journal what was applied.
///
/// One line is written whatever happens under `--strategy-priors seed`: the
/// priors that were folded in, or the reason none were. A run that silently
/// seeded nothing would be indistinguishable from the cold-start arm it is
/// being measured against.
fn seed_strategy_priors(
    policy: &PriorsPolicy,
    ledger: &mut StrategyLedger,
    incumbent: &neat_core::CreatureExport,
    training_data: &Path,
    journal_path: &Path,
    now: u64,
) -> Result<PriorsWriteBack, String> {
    if !policy.is_enabled() {
        return Ok(PriorsWriteBack::Disabled);
    }
    let source = prior_source(incumbent, training_data);
    let mut write_back = PriorsWriteBack::Allowed;
    let record = match load_priors(&policy.path) {
        Ok(Some(priors)) => {
            let confidence = priors.confidence(&source, now, policy.half_life_hours);
            let seed = priors.seed(confidence.confidence);
            for label in &seed.unknown {
                log::warn(&format!(
                    "strategy-priors: ignoring unknown arm `{label}` — \
                     written by a newer Lamarck than this build"
                ));
            }
            ledger.seed_priors(&seed.arms);
            log::info(&format!(
                "strategy-priors: seeded {} arm(s), {:.1} trials from {} \
                 (age={:.1}h, confidence={:.3} = age {:.3} x corpus {:.3} x source {:.3})",
                seed.arms.len(),
                seed.total_trials(),
                policy.path.display(),
                confidence.age_hours,
                confidence.confidence,
                confidence.age,
                confidence.corpus,
                confidence.source,
            ));
            StrategyPriorsRecord::new(&priors, &confidence, &seed, now)
        }
        Ok(None) => {
            log::info(&format!(
                "strategy-priors: no priors at {} — starting cold",
                policy.path.display()
            ));
            StrategyPriorsRecord::rejected("no priors file".to_string(), now)
        }
        Err(reason) => {
            log::warn(&format!(
                "strategy-priors: ignoring priors at {} — {reason}; \
                 leaving the file untouched",
                policy.path.display()
            ));
            // A file this build cannot read may be a newer chain's. Overwriting
            // it with our own evidence would destroy history to replace it with
            // less, so this run reads and writes nothing.
            write_back = PriorsWriteBack::RefusedUnusableFile;
            StrategyPriorsRecord::rejected(reason, now)
        }
    };
    append_journal_line(journal_path, &record)?;
    Ok(write_back)
}

/// Whether the end of the run may overwrite the priors file (issue #221).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PriorsWriteBack {
    /// `--strategy-priors off`: nothing was read and nothing is written.
    Disabled,
    /// The file was absent or usable, so this run's evidence replaces it.
    Allowed,
    /// A file was present but unreadable, malformed or of another version.
    RefusedUnusableFile,
}

/// Persist this run's decayed operator evidence for the next run (issue #221).
///
/// A failed write is a warning, never a failed run: priors are an optimisation,
/// and the next run starting cold costs time rather than correctness.
fn write_strategy_priors(
    policy: &PriorsPolicy,
    write_back: PriorsWriteBack,
    ledger: &StrategyLedger,
    incumbent: &neat_core::CreatureExport,
    training_data: &Path,
    min_improvement: f64,
    now: u64,
) {
    match write_back {
        PriorsWriteBack::Allowed => {}
        PriorsWriteBack::Disabled => return,
        PriorsWriteBack::RefusedUnusableFile => {
            log::warn(&format!(
                "strategy-priors: not writing to {} — the file already there could not be read, \
                 and replacing it would destroy a chain this build cannot see",
                policy.path.display()
            ));
            return;
        }
    }
    let priors = StrategyPriors::from_ledger(
        ledger,
        prior_source(incumbent, training_data),
        min_improvement,
        now,
    );
    match write_priors(&policy.path, &priors) {
        Ok(bytes) => log::info(&format!(
            "strategy-priors: wrote {} arm(s) ({bytes} bytes) to {}",
            priors.arms.len(),
            policy.path.display()
        )),
        Err(e) => log::warn(&format!("strategy-priors: could not write priors: {e}")),
    }
}

/// Identity a remembered baseline must still match to be reused (issue #113).
///
/// `None` when the training corpus cannot be fingerprinted: the run then scores
/// a fresh baseline in every promote call, which costs work rather than
/// correctness, and says so in the log rather than reusing a score it cannot
/// key.
fn baseline_key(
    incumbent: &neat_core::CreatureExport,
    training_data: &Path,
) -> Option<BaselineKey> {
    match training_data_key(training_data) {
        Ok(training) => Some(BaselineKey {
            // The coarse shape id alone would survive a weight-only accept, so
            // the content fingerprint is what actually guards reuse.
            incumbent_id: incumbent_id(incumbent),
            fingerprint: crate::memo::creature_fingerprint(incumbent),
            training,
        }),
        Err(e) => {
            log::warn(&format!(
                "baseline reuse disabled for this experiment: {e}; scoring a fresh baseline"
            ));
            None
        }
    }
}

/// The abort message for a baseline that moved beyond the documented epsilon.
fn baseline_drift_error(
    drift: f64,
    remembered: f64,
    fresh: f64,
    epsilon: f64,
    stage: &str,
) -> String {
    format!(
        "baseline drift at {stage}: the incumbent scored {fresh:.12} now against the \
         remembered {remembered:.12} (|Δ| {drift:.6e} > --baseline-drift-epsilon {epsilon:.6e}). \
         Beyond known directory-scorer association noise this usually means the \
         training data, the scorer binary, or the incumbent changed under the run — \
         aborting rather than deciding an acceptance against a stale score."
    )
}

/// A winner and the incumbent, scored together in one full-corpus call (#113).
struct VerifiedPair {
    /// Freshly scored incumbent.
    baseline: ScoreResult,
    /// Freshly scored proposed winner.
    winner: ScoreResult,
}

/// Re-score a proposed winner beside the incumbent, full corpus, in one call.
///
/// This is what makes an accept off a remembered baseline safe: both creatures
/// are scored by the same binary, on the same corpus, in the same process, at
/// the same moment — the pairing the promote call gave up.
fn verify_accept_pair(
    scorer: &impl DirectoryScorer,
    incumbent: &neat_core::CreatureExport,
    winner_path: &Path,
    training_data: &Path,
    work_dir: &Path,
) -> Result<VerifiedPair, String> {
    if work_dir.exists() {
        fs::remove_dir_all(work_dir).map_err(|e| e.to_string())?;
    }
    fs::create_dir_all(work_dir).map_err(|e| e.to_string())?;
    let json = checked_creature_json_pretty(incumbent)?;
    fs::write(work_dir.join("baseline.json"), json).map_err(|e| e.to_string())?;
    fs::copy(winner_path, work_dir.join("winner.json"))
        .map_err(|e| format!("copy winner from {} failed: {e}", winner_path.display()))?;
    let scores = scorer
        .score_directory(work_dir, training_data)
        .map_err(|e| e.to_string())?;
    let baseline = scores
        .get("baseline")
        .cloned()
        .ok_or_else(|| "accept verification returned no baseline".to_string())?;
    let winner = scores
        .get("winner")
        .cloned()
        .ok_or_else(|| "accept verification returned no winner".to_string())?;
    Ok(VerifiedPair { baseline, winner })
}

/// Score the supplied creature once for Phase-0 baseline recording.
pub fn score_single_creature_dir(
    creature: &neat_core::CreatureExport,
    training_data: &Path,
    scorer: &impl DirectoryScorer,
    work_dir: &Path,
) -> Result<ScoreResult, String> {
    fs::create_dir_all(work_dir).map_err(|e| e.to_string())?;
    let json = checked_creature_json_pretty(creature)?;
    fs::write(work_dir.join("baseline.json"), json).map_err(|e| e.to_string())?;
    let results = scorer
        .score_directory(work_dir, training_data)
        .map_err(|e| e.to_string())?;
    results
        .get("baseline")
        .cloned()
        .ok_or_else(|| "baseline missing".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ScorerCohortMode;
    use crate::scorer::ScoreResult;
    use crate::validate::LAMARCK_VALIDATE_OPTIONS;
    use neat_core::parse_creature_json;
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;
    use tempfile::tempdir;

    struct ScriptedScorer {
        calls: Arc<Mutex<usize>>,
    }

    impl DirectoryScorer for ScriptedScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            _sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            let mut calls = self.calls.lock().unwrap();
            *calls += 1;
            // Matches tiny_setup local MSE: pred=1.1, target=0.5 → error=0.36.
            const BASE_ERROR: f64 = 0.36;
            const BASE_SCORE: f64 = 1.0 - BASE_ERROR;
            let mut map = BTreeMap::new();
            map.insert(
                "baseline".into(),
                ScoreResult {
                    score: BASE_SCORE,
                    error: BASE_ERROR,
                    complexity_penalty: 0.0,
                },
            );
            if let Ok(rd) = fs::read_dir(candidates_dir) {
                for entry in rd.flatten() {
                    let name = entry.file_name().to_string_lossy().to_string();
                    if let Some(stem) = name.strip_suffix(".json") {
                        if stem == "baseline" {
                            continue;
                        }
                        let score = if *calls <= 2 && stem == "candidate-000" {
                            BASE_SCORE + 2e-6
                        } else {
                            BASE_SCORE
                        };
                        map.insert(
                            stem.to_string(),
                            ScoreResult {
                                score,
                                error: 1.0 - score,
                                complexity_penalty: 0.0,
                            },
                        );
                    }
                }
            }
            Ok(map)
        }
    }

    struct FailingScorer;

    impl DirectoryScorer for FailingScorer {
        fn score_directory_sampled(
            &self,
            _candidates_dir: &Path,
            _training_data: &Path,
            _sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            Err(crate::scorer::ScorerError::Process("boom".into()))
        }
    }

    fn tiny_setup(dir: &Path) -> (PathBuf, PathBuf) {
        let creature_path = dir.join("creature.json");
        let training = dir.join("data");
        fs::create_dir_all(&training).unwrap();
        fs::write(
            training.join("0.bin"),
            [1.0f32, 0.5f32]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        fs::write(
            &creature_path,
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
              "neurons":[
                {"type":"hidden","uuid":"h1","bias":0.1,"squash":"IDENTITY"},
                {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
              ],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
                {"fromUUID":"h1","toUUID":"o1","weight":1.0}
              ]
            }"#,
        )
        .unwrap();
        (creature_path, training)
    }

    /// Default run config over `tiny_setup`, for tests that only vary a knob.
    fn base_config(
        creature: PathBuf,
        training_data: PathBuf,
        output_dir: PathBuf,
    ) -> LamarckConfig {
        LamarckConfig {
            creature,
            training_data,
            timeout: Duration::from_millis(500),
            max_experiments: None,
            candidates: 4,
            scale_candidate_quotas: false,
            min_improvement: 1e-6,
            seed: Some(1),
            scorer_path: PathBuf::from("rust_scorer"),
            output_dir,
            preserve_losers: true,
            stats_mode: crate::observations::StatsMode::Quick,
            quick_sample_records: 8,
            focus_neuron: Some("o1".into()),
            focus_policy: FocusPolicy::Random,
            focus_count: crate::config::DEFAULT_FOCUS_COUNT,
            compute_correlations: false,
            max_consecutive_scorer_failures: 3,
            phase0_parity: true,
            structural_only: false,
            screen_sample_rate: None,
            screen_promote_threshold: 0.0,
            screen_promote_gate: PromoteGateMode::Absolute,
            screen_promote_sigma_k: DEFAULT_SCREEN_PROMOTE_SIGMA_K,
            baseline_reverify_interval: 0,
            baseline_drift_epsilon: Some(crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON),
            grafts_path: None,
            graft_replay_budget: None,
            backprop_learning_rate: None,
            backprop_max_bias_adjustment_scale: None,
            analysis_memo_entries: crate::memo::DEFAULT_ANALYSIS_MEMO_ENTRIES,
            analysis_threads: crate::chunks::DEFAULT_ANALYSIS_THREADS,
            ..LamarckConfig::default()
        }
    }

    /// Issue #165: an `input: 0` / `output: 0` creature has no observation
    /// width. The run must refuse it before anything is written — no output
    /// directory, no `best.json` copy, no journal — with the TS wording.
    #[test]
    fn rejects_zero_width_creature_before_writing_anything() {
        for (input, output, expected) in [
            (
                0usize,
                1usize,
                "Must have at least one input neurons was: 0",
            ),
            (1, 0, "Must have at least one output neurons was: 0"),
            (0, 0, "Must have at least one input neurons was: 0"),
        ] {
            let dir = tempdir().unwrap();
            let (creature_path, training) = tiny_setup(dir.path());
            let text = fs::read_to_string(&creature_path).unwrap();
            let text = text
                .replacen("\"input\":1", &format!("\"input\":{input}"), 1)
                .replacen("\"output\":1", &format!("\"output\":{output}"), 1);
            fs::write(&creature_path, text).unwrap();
            let out = dir.path().join("out");
            let config = base_config(creature_path, training, out.clone());
            let scorer = ScriptedScorer {
                calls: Arc::new(Mutex::new(0)),
            };
            let err = run_optimisation(&config, &scorer)
                .expect_err("zero-width creature must be refused");
            assert!(
                err.contains(expected),
                "input={input} output={output}: {err}"
            );
            assert!(
                !out.exists(),
                "input={input} output={output}: nothing may be written after a width rejection"
            );
            assert_eq!(
                *scorer.calls.lock().unwrap(),
                0,
                "scorer must not be called"
            );
        }
    }

    /// Issue #165: a valid source's `input` / `output` reach `best.json`
    /// byte-identically after a full run (check-in write path).
    #[test]
    fn best_json_preserves_source_width() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let out = dir.path().join("out");
        let config = LamarckConfig {
            max_experiments: Some(2),
            ..base_config(creature_path.clone(), training, out)
        };
        let scorer = ScriptedScorer {
            calls: Arc::new(Mutex::new(0)),
        };
        let result = run_optimisation(&config, &scorer).unwrap();
        let source: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&creature_path).unwrap()).unwrap();
        let best: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&result.best_path).unwrap()).unwrap();
        assert_eq!(best["input"], source["input"]);
        assert_eq!(best["output"], source["output"]);
        assert_eq!(best["input"], 1);
        assert_eq!(best["output"], 1);
    }

    /// `tiny_setup` with discovery / intelligentDesign provenance on both
    /// neurons — the shape a GRQ-sampler creature arrives in (issue #187).
    fn tiny_neuron_tagged_setup(dir: &Path) -> (PathBuf, PathBuf) {
        let (creature_path, training) = tiny_setup(dir);
        fs::write(
            &creature_path,
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
              "neurons":[
                {"type":"hidden","uuid":"h1","bias":0.1,"squash":"IDENTITY","tags":[
                  {"name":"discovered","value":"2026-07-01"},
                  {"name":"discovery-comment","value":"split of input-0"}
                ]},
                {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY","tags":[
                  {"name":"intelligentDesign","value":"Tacit Knowledge"}
                ]}
              ],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
                {"fromUUID":"h1","toUUID":"o1","weight":1.0}
              ],
              "tags":[{"name":"name","value":"Yara Richardson"}]
            }"#,
        )
        .unwrap();
        (creature_path, training)
    }

    /// Tags of the neuron `uuid` in a written creature document.
    fn written_neuron_tags(text: &str, uuid: &str) -> Vec<(String, String)> {
        let value: serde_json::Value = serde_json::from_str(text).unwrap();
        value["neurons"]
            .as_array()
            .unwrap()
            .iter()
            .find(|n| n["uuid"] == uuid)
            .unwrap_or_else(|| panic!("no neuron {uuid} in written creature"))
            .get("tags")
            .and_then(|t| t.as_array())
            .map(|tags| {
                tags.iter()
                    .map(|t| {
                        (
                            t["name"].as_str().unwrap().to_string(),
                            t["value"].as_str().unwrap().to_string(),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Issue #187: an accept rewrites `best.json` and the `winners/` copy from
    /// the `CreatureExport`, which carries no per-neuron tags — the source's
    /// discovery / intelligentDesign provenance must still be there.
    #[test]
    fn best_json_and_winners_preserve_per_neuron_tags() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_neuron_tagged_setup(dir.path());
        let out = dir.path().join("out");
        let config = LamarckConfig {
            max_experiments: Some(2),
            ..base_config(creature_path, training, out.clone())
        };
        let scorer = ScriptedScorer {
            calls: Arc::new(Mutex::new(0)),
        };
        let result = run_optimisation(&config, &scorer).unwrap();
        assert!(
            result.acceptances >= 1,
            "the run must accept, or best.json is only the verbatim source copy"
        );

        let best = fs::read_to_string(&result.best_path).unwrap();
        assert_eq!(
            written_neuron_tags(&best, "h1"),
            vec![
                ("discovered".to_string(), "2026-07-01".to_string()),
                (
                    "discovery-comment".to_string(),
                    "split of input-0".to_string()
                ),
            ],
        );
        assert_eq!(
            written_neuron_tags(&best, "o1"),
            vec![(
                "intelligentDesign".to_string(),
                "Tacit Knowledge".to_string()
            )],
        );
        // Creature-level tags are still upserted alongside them.
        let value: serde_json::Value = serde_json::from_str(&best).unwrap();
        let tags = value["tags"].as_array().unwrap();
        assert!(tags.iter().any(|t| t["name"] == "lamarck"));
        assert!(tags.iter().any(|t| t["name"] == "name"));

        let winner = fs::read_dir(out.join("winners"))
            .unwrap()
            .flatten()
            .next()
            .expect("an accept writes a winners/ copy");
        let winner_text = fs::read_to_string(winner.path()).unwrap();
        assert_eq!(written_neuron_tags(&winner_text, "h1").len(), 2);
        assert_eq!(
            written_neuron_tags(&winner_text, "o1")[0].0,
            "intelligentDesign"
        );
    }

    /// `tiny_neuron_tagged_setup` shape with neuron `h1` and synapse
    /// `h1 -> o1` marked `"frozen":true` (issue #313).
    fn tiny_frozen_setup(dir: &Path) -> (PathBuf, PathBuf) {
        let (creature_path, training) = tiny_setup(dir);
        fs::write(
            &creature_path,
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
              "neurons":[
                {"type":"hidden","uuid":"h1","bias":0.1,"squash":"IDENTITY","frozen":true},
                {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
              ],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
                {"fromUUID":"h1","toUUID":"o1","weight":1.0,"frozen":true}
              ],
              "tags":[{"name":"name","value":"Yara Richardson"}]
            }"#,
        )
        .unwrap();
        (creature_path, training)
    }

    /// Assert the frozen flags of `tiny_frozen_setup` in a written creature.
    fn assert_frozen_flags_written(text: &str) {
        let value: serde_json::Value = serde_json::from_str(text).unwrap();
        let neuron = |uuid: &str| {
            value["neurons"]
                .as_array()
                .unwrap()
                .iter()
                .find(|n| n["uuid"] == uuid)
                .unwrap_or_else(|| panic!("no neuron {uuid}"))
                .clone()
        };
        let synapse = |from: &str, to: &str| {
            value["synapses"]
                .as_array()
                .unwrap()
                .iter()
                .find(|s| s["fromUUID"] == from && s["toUUID"] == to)
                .unwrap_or_else(|| panic!("no synapse {from} -> {to}"))
                .clone()
        };
        assert_eq!(neuron("h1")["frozen"], true);
        assert!(neuron("o1").get("frozen").is_none());
        assert_eq!(synapse("h1", "o1")["frozen"], true);
        assert!(synapse("input-0", "h1").get("frozen").is_none());
    }

    /// Issue #313: an accept rewrites `best.json` and the `winners/` copy from
    /// the `CreatureExport`, which carries no `frozen` — the source's flags must
    /// still be there.
    #[test]
    fn best_json_and_winners_preserve_frozen_flags() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_frozen_setup(dir.path());
        let out = dir.path().join("out");
        let config = LamarckConfig {
            max_experiments: Some(2),
            ..base_config(creature_path, training, out.clone())
        };
        let scorer = ScriptedScorer {
            calls: Arc::new(Mutex::new(0)),
        };
        let result = run_optimisation(&config, &scorer).unwrap();
        assert!(
            result.acceptances >= 1,
            "the run must accept, or best.json is only the verbatim source copy"
        );

        assert_frozen_flags_written(&fs::read_to_string(&result.best_path).unwrap());
        let winner = fs::read_dir(out.join("winners"))
            .unwrap()
            .flatten()
            .next()
            .expect("an accept writes a winners/ copy");
        assert_frozen_flags_written(&fs::read_to_string(winner.path()).unwrap());
    }

    /// Rewards structural growth: a candidate with more neurons than the
    /// baseline scores better, so the accepted winner is one Lamarck grew.
    struct GrowthScorer;

    impl GrowthScorer {
        fn neuron_count(path: &Path) -> usize {
            let text = fs::read_to_string(path).unwrap_or_default();
            parse_creature_json(&text)
                .map(|c| c.neurons.len())
                .unwrap_or(0)
        }
    }

    impl DirectoryScorer for GrowthScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            _sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            const BASE_SCORE: f64 = 0.64;
            let baseline_neurons = Self::neuron_count(&candidates_dir.join("baseline.json"));
            let mut map = BTreeMap::new();
            for entry in fs::read_dir(candidates_dir).into_iter().flatten().flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                let Some(stem) = name.strip_suffix(".json") else {
                    continue;
                };
                let grew = Self::neuron_count(&entry.path()) > baseline_neurons;
                let score = if grew { BASE_SCORE + 1e-3 } else { BASE_SCORE };
                map.insert(
                    stem.to_string(),
                    ScoreResult {
                        score,
                        error: 1.0 - score,
                        complexity_penalty: 0.0,
                    },
                );
            }
            Ok(map)
        }
    }

    /// Issue #318: the tiny creature with every neuron `"frozen":true` when
    /// `frozen` is set, and no frozen flag at all otherwise.
    fn write_tiny_creature(dir: &Path, frozen: bool) -> (PathBuf, PathBuf) {
        let (creature_path, training) = tiny_setup(dir);
        let flag = if frozen { r#","frozen":true"# } else { "" };
        fs::write(
            &creature_path,
            format!(
                r#"{{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
              "neurons":[
                {{"type":"hidden","uuid":"h1","bias":0.1,"squash":"IDENTITY"{flag}}},
                {{"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"{flag}}}
              ],
              "synapses":[
                {{"fromUUID":"input-0","toUUID":"h1","weight":1.0}},
                {{"fromUUID":"h1","toUUID":"o1","weight":1.0}}
              ]
            }}"#
            ),
        )
        .unwrap();
        (creature_path, training)
    }

    /// Neuron `(uuid, type, squash)` and synapse `(from, to, type)` keys of a
    /// written creature, sorted.
    #[allow(clippy::type_complexity)]
    fn topology_of(
        text: &str,
    ) -> (
        Vec<(String, String, Option<String>)>,
        Vec<(String, String, Option<String>)>,
    ) {
        let c = parse_creature_json(text).unwrap();
        let mut neurons: Vec<_> = c
            .neurons
            .iter()
            .map(|n| (n.uuid.clone(), n.neuron_type.clone(), n.squash.clone()))
            .collect();
        let mut synapses: Vec<_> = c
            .synapses
            .iter()
            .map(|s| {
                (
                    s.from_uuid.clone(),
                    s.to_uuid.clone(),
                    s.synapse_type.clone(),
                )
            })
            .collect();
        neurons.sort();
        synapses.sort();
        (neurons, synapses)
    }

    /// Issue #318: a run that rewards growth still leaves a fully frozen
    /// creature's neurons and synapses exactly as they were; the control
    /// without frozen flags does grow.
    #[test]
    fn frozen_topology_survives_a_growth_run() {
        let run = |frozen: bool| {
            let dir = tempdir().unwrap();
            let (creature_path, training) = write_tiny_creature(dir.path(), frozen);
            let input = fs::read_to_string(&creature_path).unwrap();
            let config = LamarckConfig {
                max_experiments: Some(3),
                timeout: Duration::from_secs(5),
                candidates: 12,
                ..base_config(creature_path, training, dir.path().join("out"))
            };
            let result = run_optimisation(&config, &GrowthScorer).unwrap();
            let best = fs::read_to_string(&result.best_path).unwrap();
            (input, best, result.acceptances)
        };

        let (input, best, acceptances) = run(false);
        assert!(acceptances >= 1, "the unfrozen control must accept growth");
        assert!(
            topology_of(&best).0.len() > topology_of(&input).0.len(),
            "the unfrozen control must grow: {best}"
        );

        let (input, best, _) = run(true);
        assert_eq!(topology_of(&best), topology_of(&input), "{best}");
    }

    /// Rewards any candidate that changes the bias of `h1` or the weight of
    /// `h1 -> o1` (the values `tiny_frozen_setup` freezes), so an unguarded run
    /// accepts a changed frozen value.
    struct ValueChangeScorer;

    impl ValueChangeScorer {
        fn values(path: &Path) -> Vec<f64> {
            let text = fs::read_to_string(path).unwrap_or_default();
            parse_creature_json(&text)
                .map(|c| {
                    c.neurons
                        .iter()
                        .map(|n| n.bias)
                        .chain(c.synapses.iter().map(|s| s.weight))
                        .collect()
                })
                .unwrap_or_default()
        }
    }

    impl DirectoryScorer for ValueChangeScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            _sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            const BASE_SCORE: f64 = 0.64;
            let baseline = Self::values(&candidates_dir.join("baseline.json"));
            let mut map = BTreeMap::new();
            for entry in fs::read_dir(candidates_dir).into_iter().flatten().flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                let Some(stem) = name.strip_suffix(".json") else {
                    continue;
                };
                let values = Self::values(&entry.path());
                let changed = values.len() == baseline.len()
                    && (values[0] != baseline[0] || values[3] != baseline[3]);
                let score = if changed {
                    BASE_SCORE + 1e-3
                } else {
                    BASE_SCORE
                };
                map.insert(
                    stem.to_string(),
                    ScoreResult {
                        score,
                        error: 1.0 - score,
                        complexity_penalty: 0.0,
                    },
                );
            }
            Ok(map)
        }
    }

    /// Issue #318: ordinary optimisation carries no explicit refit, so a run
    /// that rewards any value change still leaves the frozen bias of `h1` and
    /// the frozen weight of `h1 -> o1` exactly as the input stored them; the
    /// control without frozen flags changes them.
    #[test]
    fn ordinary_run_leaves_frozen_values_unchanged() {
        let run = |frozen: bool| {
            let dir = tempdir().unwrap();
            let (creature_path, training) = if frozen {
                tiny_frozen_setup(dir.path())
            } else {
                tiny_setup(dir.path())
            };
            let config = LamarckConfig {
                max_experiments: Some(3),
                timeout: Duration::from_secs(5),
                candidates: 12,
                ..base_config(creature_path, training, dir.path().join("out"))
            };
            let result = run_optimisation(&config, &ValueChangeScorer).unwrap();
            let values = ValueChangeScorer::values(&result.best_path);
            (result.acceptances, values)
        };

        // Values are [h1 bias, o1 bias, input->h1 weight, h1->o1 weight].
        let input = [0.1, 0.0, 1.0, 1.0];
        let (acceptances, values) = run(false);
        assert!(
            acceptances >= 1,
            "the unfrozen control must accept a change"
        );
        assert!(
            values[0] != input[0] || values[3] != input[3],
            "the unfrozen control must change a value: {values:?}"
        );

        let (_, values) = run(true);
        assert_eq!(values[0], input[0], "frozen bias of h1: {values:?}");
        assert_eq!(values[3], input[3], "frozen weight of h1 -> o1: {values:?}");
    }

    /// Issue #218: an adaptive run journals the slots it allocated, and the
    /// header records the knobs that drew them — so the A/B arm a journal came
    /// from is identifiable from the journal alone.
    #[test]
    fn an_adaptive_run_journals_its_allocation_and_its_knobs() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_neuron_tagged_setup(dir.path());
        let out = dir.path().join("out");
        let config = LamarckConfig {
            max_experiments: Some(3),
            timeout: Duration::from_secs(5),
            candidates: 12,
            strategy_allocation: crate::strategy_allocation::StrategyAllocationMode::Adaptive,
            ..base_config(creature_path, training, out)
        };
        let result = run_optimisation(&config, &GrowthScorer).unwrap();

        let header = journal_lines(&result.journal_path)
            .into_iter()
            .find_map(|line| match line {
                JournalLine::Header(header) => Some(*header),
                _ => None,
            })
            .expect("the journal carries a header");
        assert_eq!(
            header.config.strategy_allocation.as_deref(),
            Some("adaptive")
        );
        assert_eq!(
            header.config.strategy_exploration_floor,
            Some(config.strategy_exploration_floor)
        );
        assert_eq!(
            header.config.strategy_evidence_decay,
            Some(config.strategy_evidence_decay)
        );

        let experiments: Vec<ExperimentRecord> = journal_lines(&result.journal_path)
            .into_iter()
            .filter_map(|line| match line {
                JournalLine::Experiment(record) => Some(*record),
                _ => None,
            })
            .collect();
        assert!(!experiments.is_empty(), "the run journalled no experiment");
        for record in &experiments {
            let allocation = record.strategy_allocation.as_ref().unwrap_or_else(|| {
                panic!("experiment {} has no allocation", record.experiment_number)
            });
            assert_eq!(
                allocation.total_slots(),
                config.candidates,
                "the allocation must spend the whole budget"
            );
            assert!(
                allocation.slots.len() >= 2,
                "every enabled strategy is an arm: {:?}",
                allocation.slots
            );
        }
    }

    /// Issue #218: the default run is untouched — no allocation is drawn, and
    /// the journal says so rather than recording an empty one.
    #[test]
    fn a_fixed_run_journals_no_allocation_at_all() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_neuron_tagged_setup(dir.path());
        let out = dir.path().join("out");
        let config = LamarckConfig {
            max_experiments: Some(2),
            timeout: Duration::from_secs(5),
            ..base_config(creature_path, training, out)
        };
        let result = run_optimisation(&config, &GrowthScorer).unwrap();
        let record = first_experiment(&result.journal_path);
        assert!(record.strategy_allocation.is_none());
        let line = fs::read_to_string(&result.journal_path).unwrap();
        assert!(
            !line.contains("strategyAllocation\":{"),
            "a fixed run must journal no allocation object"
        );
    }

    /// Issue #187: a neuron Lamarck grew has no source provenance to keep, so
    /// it carries its own — which strategy grew it, for which focus, and at
    /// which experiment.
    #[test]
    fn grown_neurons_carry_their_own_origin_tag() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_neuron_tagged_setup(dir.path());
        let out = dir.path().join("out");
        let config = LamarckConfig {
            max_experiments: Some(4),
            timeout: Duration::from_secs(5),
            ..base_config(creature_path, training, out)
        };
        let result = run_optimisation(&config, &GrowthScorer).unwrap();
        assert!(result.acceptances >= 1, "growth must be accepted");

        let best = fs::read_to_string(&result.best_path).unwrap();
        let value: serde_json::Value = serde_json::from_str(&best).unwrap();
        let grown: Vec<String> = value["neurons"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n["uuid"].as_str().unwrap().to_string())
            .filter(|uuid| uuid != "h1" && uuid != "o1")
            .collect();
        assert!(
            !grown.is_empty(),
            "the accepted winner should have grown a neuron: {best}"
        );
        for uuid in &grown {
            let tags = written_neuron_tags(&best, uuid);
            let origin = tags
                .iter()
                .find(|(name, _)| name == "lamarck")
                .unwrap_or_else(|| panic!("grown neuron {uuid} has no origin tag: {tags:?}"));
            assert!(origin.1.contains("grown by"), "{}", origin.1);
            assert!(origin.1.contains("🎯"), "{}", origin.1);
            assert!(origin.1.contains("exp "), "{}", origin.1);
        }
        // The inherited neurons keep their source provenance, unstamped.
        assert_eq!(written_neuron_tags(&best, "h1").len(), 2);
        assert!(
            !written_neuron_tags(&best, "o1")
                .iter()
                .any(|(name, _)| name == "lamarck"),
            "an inherited neuron must not be restamped as Lamarck's own"
        );
    }

    /// `tiny_setup`'s topology, fine-tuned: the creature carries a `memetic`
    /// record whose weight row names the `input-0 -> h1` edge — the edge the
    /// `structural_add_neuron` split removes (issue #197).
    fn tiny_memetic_setup(dir: &Path) -> (PathBuf, PathBuf) {
        let (creature_path, training) = tiny_setup(dir);
        fs::write(
            &creature_path,
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
              "neurons":[
                {"type":"hidden","uuid":"h1","bias":0.1,"squash":"IDENTITY"},
                {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
              ],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
                {"fromUUID":"h1","toUUID":"o1","weight":1.0}
              ],
              "memetic":{
                "biases":{"h1":0.01},
                "weights":[
                  {"fromUUID":"input-0","toUUID":"h1","weight":0.9},
                  {"fromUUID":"h1","toUUID":"o1","weight":1.1}
                ],
                "generation":7,
                "ancestry":["backprop"]
              }
            }"#,
        )
        .unwrap();
        (creature_path, training)
    }

    /// Rewards growth like [`GrowthScorer`], and certifies every creature file
    /// it is handed against the shared rules — so any creature Lamarck writes
    /// with a dangling memetic (or any other rule break) is caught on the bytes
    /// that actually reached disk.
    struct ValidatingGrowthScorer {
        /// `file: failure` for every batch file the shared validator refused.
        failures: Arc<Mutex<Vec<String>>>,
        /// Creature files inspected, so a silent no-op run cannot pass.
        seen: Arc<Mutex<usize>>,
    }

    impl DirectoryScorer for ValidatingGrowthScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            _sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            const BASE_SCORE: f64 = 0.64;
            let baseline_neurons =
                GrowthScorer::neuron_count(&candidates_dir.join("baseline.json"));
            let mut map = BTreeMap::new();
            for entry in fs::read_dir(candidates_dir).into_iter().flatten().flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                let Some(stem) = name.strip_suffix(".json") else {
                    continue;
                };
                let text = fs::read_to_string(entry.path()).unwrap();
                *self.seen.lock().unwrap() += 1;
                match parse_creature_json(&text) {
                    Ok(creature) => {
                        if let Err(failure) =
                            neat_core::creature_validate(&creature, &LAMARCK_VALIDATE_OPTIONS)
                        {
                            self.failures
                                .lock()
                                .unwrap()
                                .push(format!("{name}: {failure}"));
                        }
                    }
                    Err(e) => self.failures.lock().unwrap().push(format!("{name}: {e}")),
                }
                let grew = GrowthScorer::neuron_count(&entry.path()) > baseline_neurons;
                let score = if grew { BASE_SCORE + 1e-3 } else { BASE_SCORE };
                map.insert(
                    stem.to_string(),
                    ScoreResult {
                        score,
                        error: 1.0 - score,
                        complexity_penalty: 0.0,
                    },
                );
            }
            Ok(map)
        }
    }

    /// Issue #197: the write boundary. A full run over a fine-tuned creature
    /// must write only creatures the shared validator accepts — every batch
    /// file it hands the scorer, and `best.json` at the end. This is the test
    /// that catches *any* future removal path that forgets to prune `memetic`,
    /// not just the split that prompted it.
    #[test]
    fn every_creature_written_for_a_memetic_creature_is_valid() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_memetic_setup(dir.path());
        let out = dir.path().join("out");
        let config = LamarckConfig {
            max_experiments: Some(4),
            timeout: Duration::from_secs(5),
            ..base_config(creature_path, training, out)
        };
        let failures = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::new(Mutex::new(0));
        let scorer = ValidatingGrowthScorer {
            failures: Arc::clone(&failures),
            seen: Arc::clone(&seen),
        };

        let result = run_optimisation(&config, &scorer).unwrap();
        assert!(
            *seen.lock().unwrap() > 1,
            "the run must have written creatures for the scorer to inspect"
        );
        assert!(
            failures.lock().unwrap().is_empty(),
            "every creature written must satisfy the shared rules: {:?}",
            failures.lock().unwrap()
        );
        assert!(
            result.acceptances >= 1,
            "growth must be accepted, or best.json is only the verbatim source copy"
        );

        let best_text = fs::read_to_string(&result.best_path).unwrap();
        let best = parse_creature_json(&best_text).unwrap();
        neat_core::creature_validate(&best, &LAMARCK_VALIDATE_OPTIONS)
            .expect("best.json must satisfy the shared rules, memetic rule 31 included");
        // The fine-tuning history is still there — pruning is not clearing.
        let memetic = best.memetic.as_ref().expect("best.json keeps memetic");
        assert_eq!(
            memetic.extra.get("generation").and_then(|v| v.as_i64()),
            Some(7),
            "a prune must keep every extra memetic key"
        );
    }

    #[test]
    fn loop_accepts_winner_and_writes_journal() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let out = dir.path().join("out");
        let config = LamarckConfig {
            creature: creature_path,
            training_data: training,
            timeout: Duration::from_millis(500),
            max_experiments: None,
            candidates: 4,
            scale_candidate_quotas: false,
            min_improvement: 1e-6,
            seed: Some(1),
            scorer_path: PathBuf::from("rust_scorer"),
            output_dir: out.clone(),
            preserve_losers: true,
            stats_mode: crate::observations::StatsMode::Quick,
            quick_sample_records: 8,
            focus_neuron: Some("o1".into()),
            focus_policy: FocusPolicy::Random,
            focus_count: crate::config::DEFAULT_FOCUS_COUNT,
            compute_correlations: false,
            max_consecutive_scorer_failures: 3,
            phase0_parity: true,
            structural_only: false,
            screen_sample_rate: None,
            screen_promote_threshold: 0.0,
            screen_promote_gate: PromoteGateMode::Absolute,
            screen_promote_sigma_k: DEFAULT_SCREEN_PROMOTE_SIGMA_K,
            baseline_reverify_interval: 0,
            baseline_drift_epsilon: Some(crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON),
            grafts_path: None,
            graft_replay_budget: None,
            backprop_learning_rate: None,
            backprop_max_bias_adjustment_scale: None,
            analysis_memo_entries: crate::memo::DEFAULT_ANALYSIS_MEMO_ENTRIES,
            analysis_threads: crate::chunks::DEFAULT_ANALYSIS_THREADS,
            ..LamarckConfig::default()
        };
        let scorer = ScriptedScorer {
            calls: Arc::new(Mutex::new(0)),
        };
        let result = run_optimisation(&config, &scorer).unwrap();
        assert!(result.journal_path.is_file());
        assert!(result.best_path.is_file());
        assert!(result.experiments >= 1);
        assert!(result.scorer_successes >= 1);
        assert_eq!(
            result.stop_reason,
            StopReason::Timeout,
            "an uncapped, uncancelled run stops on the wall clock"
        );
        let journal = fs::read_to_string(&result.journal_path).unwrap();
        let mut lines = journal.lines();
        // Line 1 is the run header (issue #71); line 2 carries the Phase-0
        // scorer call, which belongs to no experiment (issue #112); experiments
        // follow.
        assert!(lines.next().unwrap().contains("\"record\":\"runHeader\""));
        assert!(lines.next().unwrap().contains("\"record\":\"scorerCalls\""));
        assert!(lines.next().unwrap().contains("experimentNumber"));
        if result.acceptances > 0 {
            let best = fs::read_to_string(&result.best_path).unwrap();
            let value: serde_json::Value = serde_json::from_str(&best).unwrap();
            let tags = value["tags"].as_array().expect("tags");
            let lamarck = tags
                .iter()
                .find(|t| t["name"] == "lamarck")
                .expect("lamarck tag")["value"]
                .as_str()
                .unwrap();
            assert!(
                lamarck.contains("accept") && lamarck.contains("score:"),
                "run-summary tag missing accepts/score: {lamarck}"
            );
            assert!(
                !lamarck.contains("accept #") && !lamarck.contains("🏆"),
                "tag should not use legacy last-accept wording: {lamarck}"
            );
        }
    }

    /// Issue #114: the scorer's files are compact, the human's stay pretty, and
    /// a promote file is a hard link to the screen file rather than a copy.
    #[test]
    fn batch_files_are_compact_while_best_and_winners_stay_pretty() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let out = dir.path().join("out");
        let config = LamarckConfig {
            max_experiments: Some(1),
            // Screen then promote, so the promote directory is written from the
            // screen batch — the copy this issue replaces with a link.
            screen_sample_rate: Some(0.5),
            phase0_parity: false,
            ..base_config(creature_path, training, out.clone())
        };
        let result = run_optimisation(
            &config,
            &ScriptedScorer {
                calls: Arc::new(Mutex::new(0)),
            },
        )
        .unwrap();
        assert_eq!(
            result.acceptances, 1,
            "the scripted winner must be accepted"
        );

        // Scorer-facing batch files: one line each, no indentation.
        let batch = out.join("candidates-exp-1");
        for name in ["baseline.json", "candidate-000.json"] {
            let text = fs::read_to_string(batch.join(name)).unwrap();
            assert!(
                !text.contains('\n'),
                "{name} must be compact for the scorer, got:\n{text}"
            );
            // Still a creature the scorer can parse.
            neat_core::parse_creature_json(&text).unwrap();
        }

        // Human-facing artefacts: still pretty-printed.
        for path in [
            out.join("best.json"),
            out.join("winners").join("winner-0001.json"),
        ] {
            let text = fs::read_to_string(&path).unwrap();
            assert!(
                text.contains("\n  \""),
                "{} must stay pretty-printed for a human reader",
                path.display()
            );
        }

        // Promote directory: the same bytes at a second path, not a second copy.
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let promote = out.join("promote-exp-1");
            let promoted = fs::read_dir(&promote)
                .unwrap()
                .flatten()
                .map(|e| e.file_name().to_string_lossy().to_string())
                .filter(|n| n.ends_with(".json"))
                .collect::<Vec<_>>();
            assert!(!promoted.is_empty(), "expected a promote batch");
            for name in promoted {
                let source = fs::metadata(batch.join(&name)).unwrap();
                let linked = fs::metadata(promote.join(&name)).unwrap();
                assert_eq!(
                    (source.dev(), source.ino()),
                    (linked.dev(), linked.ino()),
                    "{name} must be hard-linked from the screen batch"
                );
            }
        }
    }

    /// Screen subsample finds no improvers → skip full score (issue #24).
    struct NegativeScreenScorer;

    impl DirectoryScorer for NegativeScreenScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            // Subsample screen: every candidate worse than baseline.
            // Full corpus must not be reached in this test.
            assert!(
                sample.is_subsample(),
                "empty-screen test should only invoke subsample scoring"
            );
            let mut map = BTreeMap::new();
            map.insert(
                "baseline".into(),
                ScoreResult {
                    score: 0.5,
                    error: 0.5,
                    complexity_penalty: 0.0,
                },
            );
            if let Ok(rd) = fs::read_dir(candidates_dir) {
                for entry in rd.flatten() {
                    let name = entry.file_name().to_string_lossy().to_string();
                    if let Some(stem) = name.strip_suffix(".json")
                        && stem != "baseline"
                    {
                        map.insert(
                            stem.to_string(),
                            ScoreResult {
                                score: 0.5 - 1e-4,
                                error: 0.5 + 1e-4,
                                complexity_penalty: 0.0,
                            },
                        );
                    }
                }
            }
            Ok(map)
        }
    }

    #[test]
    fn screen_empty_skips_full_corpus_score() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let out = dir.path().join("out");
        let config = LamarckConfig {
            creature: creature_path,
            training_data: training,
            timeout: Duration::from_millis(800),
            max_experiments: None,
            candidates: 4,
            scale_candidate_quotas: false,
            min_improvement: 1e-6,
            seed: Some(1),
            scorer_path: PathBuf::from("rust_scorer"),
            output_dir: out.clone(),
            preserve_losers: true,
            stats_mode: crate::observations::StatsMode::Quick,
            quick_sample_records: 8,
            focus_neuron: Some("o1".into()),
            focus_policy: FocusPolicy::Random,
            focus_count: crate::config::DEFAULT_FOCUS_COUNT,
            compute_correlations: false,
            max_consecutive_scorer_failures: 3,
            phase0_parity: false,
            structural_only: false,
            screen_sample_rate: Some(0.1),
            screen_promote_threshold: 0.0,
            screen_promote_gate: PromoteGateMode::Absolute,
            screen_promote_sigma_k: DEFAULT_SCREEN_PROMOTE_SIGMA_K,
            baseline_reverify_interval: 0,
            baseline_drift_epsilon: Some(crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON),
            grafts_path: None,
            graft_replay_budget: None,
            backprop_learning_rate: None,
            backprop_max_bias_adjustment_scale: None,
            analysis_memo_entries: crate::memo::DEFAULT_ANALYSIS_MEMO_ENTRIES,
            analysis_threads: crate::chunks::DEFAULT_ANALYSIS_THREADS,
            ..LamarckConfig::default()
        };
        let result = run_optimisation(&config, &NegativeScreenScorer).unwrap();
        assert!(result.experiments >= 1);
        assert_eq!(result.acceptances, 0);
        // Skip the run header (issue #71) — the first experiment follows it.
        let first = journal_lines(&result.journal_path)
            .into_iter()
            .find_map(|l| match l {
                JournalLine::Experiment(record) => Some(*record),
                JournalLine::Header(_)
                | JournalLine::GraftReplay(_)
                | JournalLine::ScorerCalls(_)
                | JournalLine::CacheStandDown(_)
                | JournalLine::StrategyPriors(_) => None,
            })
            .expect("at least one experiment");
        assert!(first.screen_scores.is_some());
        assert!(first.scores.is_empty());
        assert!(!first.accepted);
        assert!(!out.join("promote-exp-1").exists());
    }

    /// Screen scorer producing one clear improver in a sea of sampling wobble
    /// (issue #111): the shape the noise-aware gate exists to separate.
    struct BimodalScreenScorer;

    impl DirectoryScorer for BimodalScreenScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            let mut stems: Vec<String> = fs::read_dir(candidates_dir)
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|e| {
                    let name = e.file_name().to_string_lossy().to_string();
                    name.strip_suffix(".json")
                        .filter(|stem| *stem != "baseline")
                        .map(str::to_string)
                })
                .collect();
            stems.sort();
            let mut map = BTreeMap::new();
            let score = |delta: f64| ScoreResult {
                score: 0.5 + delta,
                error: 0.5 - delta,
                complexity_penalty: 0.0,
            };
            map.insert("baseline".to_string(), score(0.0));
            for (index, stem) in stems.iter().enumerate() {
                let delta = match (sample.is_subsample(), index) {
                    // One real improver, far above the batch's own wobble.
                    (true, 0) => 5e-5,
                    // Wobble: alternating, all comfortably over the 1e-6 floor.
                    (true, _) if index % 2 == 0 => 1.4e-6,
                    (true, _) => -1.3e-6,
                    // The full corpus contradicts every promotion, so the run
                    // never accepts and keeps screening.
                    (false, _) => -1e-4,
                };
                map.insert(stem.clone(), score(delta));
            }
            Ok(map)
        }
    }

    fn bimodal_screen_config(dir: &Path, gate: PromoteGateMode) -> (LamarckConfig, PathBuf) {
        let (creature_path, training) = tiny_setup(dir);
        let out = dir.join(match gate {
            PromoteGateMode::Absolute => "out-absolute",
            PromoteGateMode::NoiseAware => "out-noise-aware",
        });
        let config = LamarckConfig {
            creature: creature_path,
            training_data: training,
            timeout: Duration::from_millis(800),
            max_experiments: Some(1),
            candidates: 12,
            scale_candidate_quotas: true,
            min_improvement: 1e-6,
            seed: Some(1),
            scorer_path: PathBuf::from("rust_scorer"),
            output_dir: out.clone(),
            preserve_losers: true,
            stats_mode: crate::observations::StatsMode::Quick,
            quick_sample_records: 8,
            focus_neuron: Some("o1".into()),
            focus_policy: FocusPolicy::Random,
            focus_count: crate::config::DEFAULT_FOCUS_COUNT,
            compute_correlations: false,
            max_consecutive_scorer_failures: 3,
            phase0_parity: false,
            structural_only: false,
            screen_sample_rate: Some(0.1),
            screen_promote_threshold: 1e-6,
            screen_promote_gate: gate,
            screen_promote_sigma_k: DEFAULT_SCREEN_PROMOTE_SIGMA_K,
            baseline_reverify_interval: 0,
            baseline_drift_epsilon: Some(crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON),
            grafts_path: None,
            graft_replay_budget: None,
            backprop_learning_rate: None,
            backprop_max_bias_adjustment_scale: None,
            analysis_memo_entries: crate::memo::DEFAULT_ANALYSIS_MEMO_ENTRIES,
            analysis_threads: crate::chunks::DEFAULT_ANALYSIS_THREADS,
            ..LamarckConfig::default()
        };
        (config, out)
    }

    /// Every scorer call the journal recorded, whichever line kind carries it.
    fn journalled_scorer_calls(path: &Path) -> Vec<ScorerCallRecord> {
        journal_lines(path)
            .into_iter()
            .flat_map(|line| match line {
                JournalLine::Experiment(record) => record.scorer_calls.unwrap_or_default(),
                JournalLine::GraftReplay(replay) => replay.scorer_calls.unwrap_or_default(),
                JournalLine::ScorerCalls(calls) => calls.calls,
                JournalLine::Header(_)
                | JournalLine::CacheStandDown(_)
                | JournalLine::StrategyPriors(_) => Vec::new(),
            })
            .collect()
    }

    /// Issue #112: the journal accounts for **every** scorer invocation a run
    /// made — Phase-0, screen, promote and combo alike. An intercept fitted to a
    /// subset of the calls is the mis-measurement a go/no-go must not rest on,
    /// so the count is pinned against the run's own success/failure totals.
    #[test]
    fn every_scorer_call_reaches_the_journal_with_its_creature_count() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let out = dir.path().join("out-call-cost");
        let config = LamarckConfig {
            creature: creature_path,
            training_data: training,
            timeout: Duration::from_millis(2000),
            max_experiments: Some(2),
            candidates: 6,
            scale_candidate_quotas: false,
            min_improvement: 1e-6,
            seed: Some(1),
            scorer_path: PathBuf::from("rust_scorer"),
            output_dir: out.clone(),
            preserve_losers: true,
            stats_mode: crate::observations::StatsMode::Quick,
            quick_sample_records: 8,
            focus_neuron: Some("o1".into()),
            focus_policy: FocusPolicy::Random,
            focus_count: crate::config::DEFAULT_FOCUS_COUNT,
            compute_correlations: false,
            max_consecutive_scorer_failures: 3,
            // Phase-0 runs, so a call is made before the first experiment.
            phase0_parity: true,
            structural_only: false,
            screen_sample_rate: Some(0.1),
            screen_promote_threshold: 0.0,
            screen_promote_gate: PromoteGateMode::Absolute,
            screen_promote_sigma_k: DEFAULT_SCREEN_PROMOTE_SIGMA_K,
            baseline_reverify_interval: 0,
            baseline_drift_epsilon: Some(crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON),
            grafts_path: None,
            graft_replay_budget: None,
            backprop_learning_rate: None,
            backprop_max_bias_adjustment_scale: None,
            analysis_memo_entries: crate::memo::DEFAULT_ANALYSIS_MEMO_ENTRIES,
            analysis_threads: crate::chunks::DEFAULT_ANALYSIS_THREADS,
            ..LamarckConfig::default()
        };
        let scorer = ScriptedScorer {
            calls: Arc::new(Mutex::new(0)),
        };
        let result = run_optimisation(&config, &scorer).unwrap();

        let calls = journalled_scorer_calls(&result.journal_path);
        assert_eq!(
            calls.len() as u64,
            result.scorer_successes + result.scorer_failures,
            "journalled calls must account for every scorer invocation: {calls:?}"
        );
        assert!(
            calls.iter().all(|call| call.creatures >= 1),
            "every call names the creatures it scored: {calls:?}"
        );

        let phases: std::collections::BTreeSet<ScorerCallPhase> =
            calls.iter().map(|call| call.phase).collect();
        assert!(
            phases.contains(&ScorerCallPhase::Phase0),
            "the Phase-0 baseline call is journalled on its own line: {phases:?}"
        );
        assert!(phases.contains(&ScorerCallPhase::Screen), "{phases:?}");
        assert!(phases.contains(&ScorerCallPhase::Promote), "{phases:?}");

        // A screen call is sampled and scores the whole batch; a promote call is
        // full corpus over the survivors — the distinction the fit needs.
        let screen = calls
            .iter()
            .find(|call| call.phase == ScorerCallPhase::Screen)
            .expect("a screen call");
        assert_eq!(screen.sample_rate, Some(0.1));
        assert!(
            screen.creatures > 1,
            "the screen call scores baseline + candidates: {screen:?}"
        );
        let promote = calls
            .iter()
            .find(|call| call.phase == ScorerCallPhase::Promote)
            .expect("a promote call");
        assert_eq!(promote.sample_rate, None, "promote is full corpus");

        // The same journal the run wrote is what `report` regresses (issue #112).
        let report = crate::report::report_from_journal(&result.journal_path).unwrap();
        assert_eq!(report.scorer_call_cost.calls as usize, calls.len());
        assert!(report.scorer_call_cost.by_phase.contains_key("screen"));
    }

    fn first_experiment(path: &Path) -> ExperimentRecord {
        journal_lines(path)
            .into_iter()
            .find_map(|l| match l {
                JournalLine::Experiment(record) => Some(*record),
                JournalLine::Header(_)
                | JournalLine::GraftReplay(_)
                | JournalLine::ScorerCalls(_)
                | JournalLine::CacheStandDown(_)
                | JournalLine::StrategyPriors(_) => None,
            })
            .expect("at least one experiment")
    }

    fn run_header(path: &Path) -> RunHeaderRecord {
        journal_lines(path)
            .into_iter()
            .find_map(|l| match l {
                JournalLine::Header(header) => Some(*header),
                JournalLine::Experiment(_)
                | JournalLine::GraftReplay(_)
                | JournalLine::ScorerCalls(_)
                | JournalLine::CacheStandDown(_)
                | JournalLine::StrategyPriors(_) => None,
            })
            .expect("a run header")
    }

    /// Issue #111 end to end: the noise-aware gate promotes the improver alone,
    /// journals its tier counts, and records itself in the run header.
    #[test]
    fn the_noise_aware_gate_promotes_only_the_improver_and_journals_the_tiers() {
        let dir = tempdir().unwrap();
        let (config, _out) = bimodal_screen_config(dir.path(), PromoteGateMode::NoiseAware);
        let result = run_optimisation(&config, &BimodalScreenScorer).unwrap();

        let header = run_header(&result.journal_path);
        assert_eq!(
            header.config.screen_promote_gate.as_deref(),
            Some("noise-aware")
        );
        assert_eq!(
            header.config.screen_promote_sigma_k,
            Some(DEFAULT_SCREEN_PROMOTE_SIGMA_K)
        );

        let record = first_experiment(&result.journal_path);
        let tiers = record.screen_tiers.expect("the screen tier is journalled");
        assert_eq!(tiers.gate, "noise-aware");
        assert!(tiers.screened >= 4, "batch too small to price: {tiers:?}");
        assert_eq!(tiers.promoted, 1, "only the improver should be bought");
        assert!(tiers.sigma.is_some_and(|s| s > 0.0));
        assert!(tiers.threshold > 1e-6, "the gate rose above the floor");
        // The full corpus scored exactly what the gate admitted, plus baseline.
        assert_eq!(record.scores.len(), 2);
    }

    /// The opt-in property, end to end: with no new flag set the same batch
    /// promotes everything over the bare threshold, exactly as before #111.
    #[test]
    fn the_default_gate_still_promotes_every_candidate_over_the_threshold() {
        let dir = tempdir().unwrap();
        let (config, _out) = bimodal_screen_config(dir.path(), PromoteGateMode::Absolute);
        let result = run_optimisation(&config, &BimodalScreenScorer).unwrap();

        let header = run_header(&result.journal_path);
        assert_eq!(
            header.config.screen_promote_gate.as_deref(),
            Some("absolute")
        );
        assert_eq!(header.config.screen_promote_sigma_k, None);

        let record = first_experiment(&result.journal_path);
        let tiers = record.screen_tiers.expect("the screen tier is journalled");
        assert_eq!(tiers.gate, "absolute");
        assert_eq!(tiers.threshold, 1e-6);
        assert_eq!(tiers.sigma, None);
        // Every wobble above the floor is bought, which is the cost #111 measures.
        assert!(
            tiers.promoted > 1,
            "the absolute gate should buy the wobble too: {tiers:?}"
        );
        assert_eq!(record.scores.len() as u64, tiers.promoted + 1);
    }

    /// Phase-G replays a stored synapse graft onto the opening fittest.
    struct GraftAwareScorer;

    impl DirectoryScorer for GraftAwareScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            _sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            let base = 0.64; // 1 - 0.36 for phase0-ish parity if needed
            let mut map = BTreeMap::new();
            for entry in fs::read_dir(candidates_dir).into_iter().flatten().flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                let Some(stem) = name.strip_suffix(".json") else {
                    continue;
                };
                let text = fs::read_to_string(entry.path()).unwrap_or_default();
                let has_edge = parse_creature_json(&text)
                    .map(|c| {
                        c.synapses
                            .iter()
                            .any(|s| s.from_uuid == "input-1" && s.to_uuid == "h1")
                    })
                    .unwrap_or(false);
                let score = if stem == "baseline" {
                    base
                } else if has_edge {
                    base + 2e-6
                } else {
                    base
                };
                map.insert(
                    stem.to_string(),
                    ScoreResult {
                        score,
                        error: 1.0 - score,
                        complexity_penalty: 0.0,
                    },
                );
            }
            Ok(map)
        }
    }

    /// Run with a graft store holding one helpful synapse graft for phase G.
    fn graft_replay_run(dir: &Path) -> (RunResult, PathBuf) {
        use crate::grafts::{GraftStore, graft_from_add_synapse};

        let creature_path = dir.join("creature.json");
        let training = dir.join("data");
        fs::create_dir_all(&training).unwrap();
        fs::write(
            training.join("0.bin"),
            [1.0f32, 0.0f32, 0.5f32]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        fs::write(
            &creature_path,
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":2,"output":1,
              "neurons":[
                {"type":"hidden","uuid":"h1","bias":0.1,"squash":"IDENTITY"},
                {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
              ],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
                {"fromUUID":"h1","toUUID":"o1","weight":1.0}
              ]
            }"#,
        )
        .unwrap();

        let grafts_path = dir.join("grafts.json");
        let mut store = GraftStore::new();
        store.upsert(graft_from_add_synapse("input-1", "h1", 0.05));
        store.save(&grafts_path).unwrap();

        let out = dir.join("out");
        let config = LamarckConfig {
            creature: creature_path,
            training_data: training,
            timeout: Duration::from_millis(500),
            max_experiments: None,
            candidates: 2,
            scale_candidate_quotas: false,
            min_improvement: 1e-6,
            seed: Some(1),
            scorer_path: PathBuf::from("rust_scorer"),
            output_dir: out,
            preserve_losers: true,
            stats_mode: crate::observations::StatsMode::Quick,
            quick_sample_records: 8,
            focus_neuron: Some("o1".into()),
            focus_policy: FocusPolicy::Random,
            focus_count: crate::config::DEFAULT_FOCUS_COUNT,
            compute_correlations: false,
            max_consecutive_scorer_failures: 3,
            phase0_parity: false,
            structural_only: false,
            screen_sample_rate: None,
            screen_promote_threshold: 0.0,
            screen_promote_gate: PromoteGateMode::Absolute,
            screen_promote_sigma_k: DEFAULT_SCREEN_PROMOTE_SIGMA_K,
            baseline_reverify_interval: 0,
            baseline_drift_epsilon: Some(crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON),
            grafts_path: Some(grafts_path.clone()),
            // Explicit budget so phase-G is not starved by a sub-second run timeout.
            graft_replay_budget: Some(Duration::from_secs(5)),
            backprop_learning_rate: None,
            backprop_max_bias_adjustment_scale: None,
            analysis_memo_entries: crate::memo::DEFAULT_ANALYSIS_MEMO_ENTRIES,
            analysis_threads: crate::chunks::DEFAULT_ANALYSIS_THREADS,
            ..LamarckConfig::default()
        };
        let result = run_optimisation(&config, &GraftAwareScorer).unwrap();
        (result, grafts_path)
    }

    #[test]
    fn phase_g_replays_stored_graft_before_loop() {
        use crate::grafts::GraftStore;

        let dir = tempdir().unwrap();
        let (result, grafts_path) = graft_replay_run(dir.path());
        assert!(result.acceptances >= 1, "phase-G should accept the graft");
        let best = parse_creature_json(&fs::read_to_string(result.best_path).unwrap()).unwrap();
        assert!(
            best.synapses
                .iter()
                .any(|s| s.from_uuid == "input-1" && s.to_uuid == "h1"),
            "best creature should carry replayed graft edge"
        );
        let stored = GraftStore::load(&grafts_path).unwrap();
        assert!(
            stored.get("edge:input-1->h1").is_some(),
            "helpful graft remains in store"
        );
    }

    /// Issue #74: a phase-G accept is journalled so `report` can bucket it.
    #[test]
    fn phase_g_accept_is_journalled_as_a_graft_replay_record() {
        let dir = tempdir().unwrap();
        let (result, _) = graft_replay_run(dir.path());

        let replay = journal_lines(&result.journal_path)
            .into_iter()
            .find_map(|l| match l {
                JournalLine::GraftReplay(record) => Some(*record),
                _ => None,
            })
            .expect("phase-G writes a graftReplay journal line");
        assert!(replay.accepted, "the helpful graft was accepted");
        assert!(replay.grafts_applied >= 1);
        assert!(
            replay.improvement.is_some_and(|d| d > 0.0),
            "an accepted replay records its score Δ"
        );
        assert!(replay.baseline_score.is_some() && replay.score.is_some());

        // The report must bucket it rather than drop it (issue #74).
        let grafts = crate::report::report_from_journal(&result.journal_path)
            .unwrap()
            .graft_replay
            .expect("report carries the graft-replay bucket");
        assert_eq!(grafts.accepts, 1);
        assert!(grafts.cumulative_improvement > 0.0);

        // The record must survive the journal encoding under its camelCase name.
        let encoded = fs::read_to_string(&result.journal_path).unwrap();
        assert!(encoded.contains("\"record\":\"graftReplay\""));
        assert!(encoded.contains("\"graftsApplied\""));
    }

    /// Issue #219: an accept plans a bounded local follow-up search, and every
    /// probe it emits is scored by the ordinary gate rather than around it.
    #[test]
    fn an_accept_emits_follow_up_probes_that_face_the_normal_gate() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let config = LamarckConfig {
            max_experiments: Some(2),
            phase0_parity: false,
            followup_candidates: 3,
            followup_experiments: 1,
            ..base_config(creature_path, training, dir.path().join("out"))
        };
        let result = run_optimisation(
            &config,
            &ScriptedScorer {
                calls: Arc::new(Mutex::new(0)),
            },
        )
        .unwrap();
        assert!(result.acceptances >= 1, "the scripted winner is accepted");

        let records = experiment_records(&result.journal_path);
        let second = records.get(1).expect("a second experiment ran");
        let burst = second
            .follow_up
            .as_ref()
            .expect("the accept in experiment 1 planned a burst for experiment 2");
        assert_eq!(burst.parent_experiment, 1);
        assert_eq!(
            burst.candidates, 3,
            "the burst spends its whole cap at once"
        );

        let probes: Vec<(usize, &CandidateProvenance)> = second
            .candidates
            .iter()
            .enumerate()
            .filter(|(_, prov)| prov.follow_up.is_some())
            .collect();
        assert_eq!(probes.len(), 3, "three probes joined the batch");
        for (index, prov) in &probes {
            let link = prov.follow_up.as_ref().expect("filtered on Some");
            assert_eq!(link.parent_experiment, 1);
            assert_eq!(
                Some(link.parent_winner.as_str()),
                records[0].winner.as_deref(),
                "the probe names the winner it explores around"
            );
            assert_eq!(prov.strategy, CandidateStrategy::FollowUp);
            // The gate, not the plan, decides: every probe was scored by the
            // authoritative full-corpus call like any other candidate.
            assert!(
                second.scores.contains_key(&format!("candidate-{index:03}")),
                "probe {index} must be scored by the full-corpus gate"
            );
        }
        // The ordinary strategy mix is still proposed beside the burst.
        assert!(
            second.candidates.len() > probes.len(),
            "follow-ups join the batch rather than replacing it"
        );

        // And the burst is bounded: one experiment, then back to the broad mix.
        let encoded = fs::read_to_string(&result.journal_path).unwrap();
        assert!(
            encoded.contains("\"followUp\""),
            "the link survives encoding"
        );
    }

    /// Issue #222: a focus the scorer has rewarded expands into a bounded
    /// region, and the batch is aimed at its members with full provenance.
    #[test]
    fn a_rewarded_focus_expands_into_a_bounded_neighbourhood() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let config = LamarckConfig {
            max_experiments: Some(2),
            phase0_parity: false,
            focus_neighbourhood_neurons: 2,
            focus_neighbourhood_accepts: 1,
            focus_neighbourhood_experiments: 2,
            ..base_config(creature_path, training, dir.path().join("out"))
        };
        let result = run_optimisation(
            &config,
            &ScriptedScorer {
                calls: Arc::new(Mutex::new(0)),
            },
        )
        .unwrap();
        assert!(result.acceptances >= 1, "the scripted winner is accepted");

        let records = experiment_records(&result.journal_path);
        assert!(
            records[0].neighbourhood.is_none(),
            "an unproven focus is still an isolated target"
        );
        let second = records.get(1).expect("a second experiment ran");
        let region = second
            .neighbourhood
            .as_ref()
            .expect("the accept in experiment 1 earned an expansion");
        assert_eq!(region.root_focus, "o1");
        assert_eq!(region.accepts, 1, "the measured evidence is recorded");
        assert_eq!(region.members, vec!["h1".to_string()]);
        assert_eq!(region.radius, 1);
        assert_eq!(region.remaining, 1, "one of two expansions spent");
        assert!(
            second
                .focus_neurons
                .as_ref()
                .is_some_and(|set| set.contains(&"h1".to_string())),
            "the region member is proposed against: {:?}",
            second.focus_neurons
        );

        // Provenance names the root and the member actually targeted.
        let mut roots = 0;
        let mut adjacent = 0;
        for prov in &second.candidates {
            let link = prov
                .neighbourhood
                .as_ref()
                .expect("every candidate of an expanded experiment is attributed");
            assert_eq!(link.root_focus, "o1");
            match link.role {
                crate::neighbourhood::NeighbourhoodRole::Root => {
                    assert_eq!(link.member, "o1");
                    assert_eq!(link.hops, 0);
                    roots += 1;
                }
                crate::neighbourhood::NeighbourhoodRole::Predecessor => {
                    assert_eq!(link.member, "h1");
                    assert_eq!(link.hops, 1);
                    adjacent += 1;
                }
                crate::neighbourhood::NeighbourhoodRole::Successor => {
                    panic!("o1 is an output; it has no successor")
                }
            }
            assert_eq!(
                prov.focus_neuron, link.member,
                "the link names the focus the candidate was proposed for"
            );
        }
        assert!(roots > 0, "the root keeps a share of the batch");
        assert!(adjacent > 0, "the member is genuinely targeted");

        let encoded = fs::read_to_string(&result.journal_path).unwrap();
        assert!(
            encoded.contains("\"neighbourhood\"") && encoded.contains("\"rootFocus\""),
            "the region survives the journal encoding"
        );
    }

    /// Issue #222: expansion is off by default — every focus stays isolated.
    #[test]
    fn focus_neighbourhood_expansion_is_off_by_default() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let config = LamarckConfig {
            max_experiments: Some(2),
            phase0_parity: false,
            ..base_config(creature_path, training, dir.path().join("out"))
        };
        let result = run_optimisation(
            &config,
            &ScriptedScorer {
                calls: Arc::new(Mutex::new(0)),
            },
        )
        .unwrap();
        assert!(result.acceptances >= 1, "the scripted winner is accepted");
        for record in experiment_records(&result.journal_path) {
            assert!(record.neighbourhood.is_none(), "no region without the flag");
            assert!(
                record
                    .candidates
                    .iter()
                    .all(|prov| prov.neighbourhood.is_none()),
                "no candidate claims a region that was never derived"
            );
        }
        let encoded = fs::read_to_string(&result.journal_path).unwrap();
        assert!(
            !encoded.contains("\"neighbourhood\""),
            "the off arm writes no region field at all"
        );
    }

    /// Issue #219: the off arm plans nothing at all.
    #[test]
    fn follow_ups_are_off_by_default() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let config = LamarckConfig {
            max_experiments: Some(2),
            phase0_parity: false,
            ..base_config(creature_path, training, dir.path().join("out"))
        };
        let result = run_optimisation(
            &config,
            &ScriptedScorer {
                calls: Arc::new(Mutex::new(0)),
            },
        )
        .unwrap();
        assert!(result.acceptances >= 1, "the scripted winner is accepted");
        for record in experiment_records(&result.journal_path) {
            assert!(record.follow_up.is_none(), "no burst without the flag");
            assert!(
                record
                    .candidates
                    .iter()
                    .all(|prov| prov.follow_up.is_none()),
                "no probe without the flag"
            );
        }
    }

    /// Issue #74: an accepted winner journals the candidate indices behind it.
    #[test]
    fn an_accepted_winner_journals_its_member_indices() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let config = LamarckConfig {
            creature: creature_path,
            training_data: training,
            timeout: Duration::from_millis(500),
            max_experiments: Some(1),
            candidates: 4,
            scale_candidate_quotas: false,
            min_improvement: 1e-6,
            seed: Some(1),
            scorer_path: PathBuf::from("rust_scorer"),
            output_dir: dir.path().join("out"),
            preserve_losers: false,
            stats_mode: crate::observations::StatsMode::Quick,
            quick_sample_records: 8,
            focus_neuron: Some("o1".into()),
            focus_policy: FocusPolicy::Random,
            focus_count: crate::config::DEFAULT_FOCUS_COUNT,
            compute_correlations: false,
            max_consecutive_scorer_failures: 3,
            phase0_parity: false,
            structural_only: false,
            screen_sample_rate: None,
            screen_promote_threshold: 0.0,
            screen_promote_gate: PromoteGateMode::Absolute,
            screen_promote_sigma_k: DEFAULT_SCREEN_PROMOTE_SIGMA_K,
            baseline_reverify_interval: 0,
            baseline_drift_epsilon: Some(crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON),
            grafts_path: None,
            graft_replay_budget: None,
            backprop_learning_rate: None,
            backprop_max_bias_adjustment_scale: None,
            analysis_memo_entries: crate::memo::DEFAULT_ANALYSIS_MEMO_ENTRIES,
            analysis_threads: crate::chunks::DEFAULT_ANALYSIS_THREADS,
            ..LamarckConfig::default()
        };
        let scorer = ScriptedScorer {
            calls: Arc::new(Mutex::new(0)),
        };
        let result = run_optimisation(&config, &scorer).unwrap();
        let record = journal_lines(&result.journal_path)
            .into_iter()
            .find_map(|l| match l {
                JournalLine::Experiment(record) if record.accepted => Some(*record),
                _ => None,
            })
            .expect("at least one accepted experiment");
        let indices = record
            .combo_member_indices
            .expect("an accepted winner records its member indices");
        assert!(!indices.is_empty(), "a winner has at least one member");
        assert!(
            indices.iter().all(|i| *i < record.candidates.len()),
            "member indices address the journalled candidates"
        );
    }

    fn reproducibility_config(creature: PathBuf, training: PathBuf, out: PathBuf) -> LamarckConfig {
        LamarckConfig {
            creature,
            training_data: training,
            timeout: Duration::from_millis(400),
            max_experiments: None,
            candidates: 4,
            scale_candidate_quotas: false,
            min_improvement: 1e-6,
            seed: None,
            scorer_path: PathBuf::from("rust_scorer"),
            output_dir: out,
            preserve_losers: false,
            stats_mode: crate::observations::StatsMode::Quick,
            quick_sample_records: 8,
            focus_neuron: Some("o1".into()),
            focus_policy: FocusPolicy::Random,
            focus_count: crate::config::DEFAULT_FOCUS_COUNT,
            compute_correlations: false,
            max_consecutive_scorer_failures: 3,
            phase0_parity: false,
            structural_only: false,
            screen_sample_rate: None,
            screen_promote_threshold: 0.0,
            screen_promote_gate: PromoteGateMode::Absolute,
            screen_promote_sigma_k: DEFAULT_SCREEN_PROMOTE_SIGMA_K,
            baseline_reverify_interval: 0,
            baseline_drift_epsilon: Some(crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON),
            grafts_path: None,
            graft_replay_budget: None,
            backprop_learning_rate: None,
            backprop_max_bias_adjustment_scale: None,
            analysis_memo_entries: crate::memo::DEFAULT_ANALYSIS_MEMO_ENTRIES,
            analysis_threads: crate::chunks::DEFAULT_ANALYSIS_THREADS,
            ..LamarckConfig::default()
        }
    }

    fn journal_lines(path: &Path) -> Vec<JournalLine> {
        fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| JournalLine::parse(l).expect("journal line parses"))
            .collect()
    }

    /// Issue #320: the header records the quantisation factor, drawn or set.
    #[test]
    fn journal_header_records_the_quantise_factor() {
        use crate::condition_quantise::FactorSource;
        let header_for = |factor: Option<f64>| {
            let dir = tempdir().unwrap();
            let (creature_path, training) = tiny_setup(dir.path());
            let mut config =
                reproducibility_config(creature_path, training, dir.path().join("out"));
            config.quantise_factor = factor;
            let scorer = ScriptedScorer {
                calls: Arc::new(Mutex::new(0)),
            };
            let result = run_optimisation(&config, &scorer).unwrap();
            let lines = journal_lines(&result.journal_path);
            let JournalLine::Header(header) = &lines[0] else {
                panic!("first journal line must be the run header");
            };
            header.quantise.clone().expect("header records quantise")
        };
        let drawn = header_for(None);
        assert!(
            [0.01, 0.025, 0.05, 0.1].contains(&drawn.factor),
            "{drawn:?}"
        );
        assert_eq!(drawn.source, FactorSource::Drawn);
        assert_eq!(drawn.scheme, crate::condition_quantise::SCHEME);
        let set = header_for(Some(0.2));
        assert_eq!(set.factor, 0.2);
        assert_eq!(set.source, FactorSource::Set);
    }

    /// Scores a candidate above the baseline when any of its IF condition
    /// weights differs from the source creature's.
    struct ConditionScorer;

    impl DirectoryScorer for ConditionScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            _sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            const BASE_ERROR: f64 = 0.36;
            let result = |score: f64| ScoreResult {
                score,
                error: 1.0 - score,
                complexity_penalty: 0.0,
            };
            let conditions = |text: &str| -> Vec<(String, f64)> {
                let v: serde_json::Value = serde_json::from_str(text).unwrap();
                v["synapses"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|s| s["type"] == "condition")
                    .map(|s| {
                        (
                            s["fromUUID"].as_str().unwrap().to_string(),
                            s["weight"].as_f64().unwrap(),
                        )
                    })
                    .collect()
            };
            let mut map = BTreeMap::new();
            map.insert("baseline".into(), result(1.0 - BASE_ERROR));
            let original =
                conditions(&fs::read_to_string(candidates_dir.join("baseline.json")).unwrap());
            for entry in fs::read_dir(candidates_dir).unwrap().flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                let Some(stem) = name.strip_suffix(".json") else {
                    continue;
                };
                if stem == "baseline" {
                    continue;
                }
                let changed = conditions(&fs::read_to_string(entry.path()).unwrap()) != original;
                let score = 1.0 - BASE_ERROR + if changed { 0.05 } else { 0.0 };
                map.insert(stem.to_string(), result(score));
            }
            Ok(map)
        }
    }

    /// Run wiring of issue #320: an accepted condition change carries the
    /// neuron tag with the header's factor, and its condition is on that grid.
    #[test]
    fn accepted_condition_change_is_quantised_and_tagged_with_the_run_factor() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        fs::write(
            &creature_path,
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
              "neurons":[
                {"type":"constant","uuid":"c1","bias":1.0},
                {"type":"hidden","uuid":"h","bias":0.0,"squash":"IF"},
                {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
              ],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h","weight":1.0,"type":"condition"},
                {"fromUUID":"input-0","toUUID":"h","weight":1.0,"type":"negative"},
                {"fromUUID":"input-0","toUUID":"h","weight":1.0,"type":"positive"},
                {"fromUUID":"c1","toUUID":"h","weight":-0.35,"type":"condition"},
                {"fromUUID":"h","toUUID":"o1","weight":1.0}
              ]
            }"#,
        )
        .unwrap();
        let mut config = reproducibility_config(creature_path, training, dir.path().join("out"));
        config.seed = Some(5);
        config.max_experiments = Some(30);
        config.focus_neuron = Some("h".into());
        config.quantise_factor = Some(0.05);
        let result = run_optimisation(&config, &ConditionScorer).unwrap();
        let lines = journal_lines(&result.journal_path);
        let JournalLine::Header(header) = &lines[0] else {
            panic!("first journal line must be the run header");
        };
        let factor = header
            .quantise
            .clone()
            .expect("header records quantise")
            .factor;
        assert_eq!(factor, 0.05);

        let best_text = fs::read_to_string(&result.best_path).unwrap();
        let best = parse_creature_json(&best_text).unwrap();
        let tags = CreatureMeta::from_creature_json(&best_text);
        let tag = tags
            .neuron_tags
            .get("h")
            .and_then(|t| {
                t.iter()
                    .find(|t| t.name == crate::condition_quantise::QUANTISE_TAG)
            })
            .expect("the accepted IF neuron carries the quantise tag")
            .value
            .clone();
        assert!(
            tag.starts_with(&format!("factor={factor},scheme=grid-v1,source=set,")),
            "{tag}"
        );
        assert!(!tag.contains("unquantised"), "{tag}");
        assert!(crate::condition_quantise::condition_on_grid(
            &best, "h", factor
        ));

        // Reload the written creature as a later run would and write it back:
        // the tag and the on-grid condition both survive the round trip.
        let reloaded_text = serialize_creature_with_meta(&best, &tags).unwrap();
        let reloaded = parse_creature_json(&reloaded_text).unwrap();
        let reloaded_tag = CreatureMeta::from_creature_json(&reloaded_text)
            .neuron_tags
            .get("h")
            .and_then(|t| {
                t.iter()
                    .find(|t| t.name == crate::condition_quantise::QUANTISE_TAG)
            })
            .map(|t| t.value.clone());
        assert_eq!(reloaded_tag.as_deref(), Some(tag.as_str()));
        assert!(crate::condition_quantise::condition_on_grid(
            &reloaded, "h", factor
        ));
    }

    /// Issue #71: an unseeded run must draw, log and record an effective seed.
    #[test]
    fn unseeded_run_records_effective_seed() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let config = reproducibility_config(creature_path, training, dir.path().join("out"));
        let scorer = ScriptedScorer {
            calls: Arc::new(Mutex::new(0)),
        };
        let result = run_optimisation(&config, &scorer).unwrap();

        let lines = journal_lines(&result.journal_path);
        let JournalLine::Header(header) = &lines[0] else {
            panic!("first journal line must be the run header");
        };
        assert_eq!(
            header.seed, result.seed,
            "header seed is the effective seed"
        );
        assert_eq!(header.seed_source, SeedSource::Drawn);
        let experiments: Vec<&ExperimentRecord> = lines
            .iter()
            .filter_map(|l| match l {
                JournalLine::Experiment(record) => Some(record.as_ref()),
                JournalLine::Header(_)
                | JournalLine::GraftReplay(_)
                | JournalLine::ScorerCalls(_)
                | JournalLine::CacheStandDown(_)
                | JournalLine::StrategyPriors(_) => None,
            })
            .collect();
        assert!(!experiments.is_empty(), "run wrote at least one experiment");
        for record in experiments {
            assert_eq!(
                record.seed,
                Some(result.seed),
                "every record carries the effective seed"
            );
        }
    }

    /// Issue #70: every experiment journals the focus scan that drove it.
    #[test]
    fn experiment_records_the_focus_structure_statistics_and_blame() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let config = reproducibility_config(creature_path, training, dir.path().join("out"));
        let scorer = ScriptedScorer {
            calls: Arc::new(Mutex::new(0)),
        };
        let result = run_optimisation(&config, &scorer).unwrap();

        let experiments: Vec<ExperimentRecord> = journal_lines(&result.journal_path)
            .into_iter()
            .filter_map(|l| match l {
                JournalLine::Experiment(record) => Some(*record),
                JournalLine::Header(_)
                | JournalLine::GraftReplay(_)
                | JournalLine::ScorerCalls(_)
                | JournalLine::CacheStandDown(_)
                | JournalLine::StrategyPriors(_) => None,
            })
            .collect();
        assert!(!experiments.is_empty(), "run wrote at least one experiment");
        for record in &experiments {
            let stats = record
                .focus_stats
                .as_ref()
                .expect("every experiment carries the focus scan");
            // Structure: the scanned neuron is the journalled focus.
            assert_eq!(stats.neuron_uuid, record.focus_neuron);
            assert_eq!(stats.neuron_uuid, "o1");
            assert_eq!(stats.squash.as_deref(), Some("IDENTITY"));
            assert_eq!(stats.incoming_count, 1, "o1 has one incoming synapse");
            // Statistics: the scan actually ran over training records.
            assert!(stats.record_count > 0, "focus scan saw records");
            assert!(stats.mean_abs_error.is_some(), "output focus has an error");
            assert!((0.0..=1.0).contains(&stats.saturation_fraction));
            // Blame: backprop attached a bias signal for the focus.
            assert!(stats.mean_blame.is_some(), "focus blame is journalled");
        }

        // The field must survive the journal encoding, under its camelCase name.
        let encoded = fs::read_to_string(&result.journal_path).unwrap();
        assert!(encoded.contains("\"focusStats\""));
    }

    /// Issue #305: the neutral-prune arm journals its record and stays within
    /// the batch budget; with the flag off nothing is journalled.
    #[test]
    fn neutral_prune_arm_journals_its_record_and_keeps_the_batch_within_budget() {
        let run = |enabled: bool| {
            let dir = tempdir().unwrap();
            let (creature_path, training) = tiny_setup(dir.path());
            let mut config =
                reproducibility_config(creature_path, training, dir.path().join("out"));
            config.neutral_prune = enabled;
            let scorer = ScriptedScorer {
                calls: Arc::new(Mutex::new(0)),
            };
            let result = run_optimisation(&config, &scorer).unwrap();
            let header = journal_lines(&result.journal_path)
                .into_iter()
                .find_map(|line| match line {
                    JournalLine::Header(header) => Some(*header),
                    _ => None,
                })
                .expect("the journal carries a header");
            let records = experiment_records(&result.journal_path);
            let encoded = fs::read_to_string(&result.journal_path).unwrap();
            (config, header, records, encoded)
        };

        let (config, header, records, _) = run(true);
        assert!(header.config.neutral_prune, "the header records the arm");
        assert!(!records.is_empty(), "run wrote at least one experiment");
        for record in &records {
            assert!(record.neutral_prune.is_some(), "every record carries it");
            let burst = record.follow_up.as_ref().map(|b| b.candidates).unwrap_or(0);
            assert!(
                record.candidates.len() <= config.candidates + burst,
                "pruning must not push the batch past its budget"
            );
        }
        // A removal must actually reach a batch and take an ordinary slot, so
        // the budget trim at the slot-taking call is pinned.
        let with_removal: Vec<&ExperimentRecord> = records
            .iter()
            .filter(|record| {
                record
                    .candidates
                    .iter()
                    .any(|c| c.strategy == CandidateStrategy::NeutralPrune)
            })
            .collect();
        assert!(
            !with_removal.is_empty(),
            "the scripted neutral scores must nominate a removal that reaches a batch"
        );
        for record in with_removal {
            let attempts = record
                .neutral_prune
                .as_ref()
                .map(|n| n.attempts)
                .unwrap_or(0);
            assert!(
                attempts >= 1,
                "a batch holding a removal records its attempt"
            );
            let removals = record
                .candidates
                .iter()
                .filter(|c| c.strategy == CandidateStrategy::NeutralPrune)
                .count();
            let burst = record.follow_up.as_ref().map(|b| b.candidates).unwrap_or(0);
            assert_eq!(
                record.candidates.len() - burst,
                config.candidates,
                "removals ({removals}) take ordinary slots: the batch is filled to \
                 the budget, not extended past it"
            );
            assert_eq!(record.batch_limit, Some(BatchLimit::Budget));
        }

        let (_, header, records, encoded) = run(false);
        assert!(!header.config.neutral_prune);
        assert!(!records.is_empty());
        for record in &records {
            assert!(record.neutral_prune.is_none());
        }
        assert!(!encoded.contains("neutralPrune\":{"));
    }

    /// Scores every candidate at the baseline, except that a candidate with
    /// fewer synapses than the baseline (a removal) improves on it when
    /// `reward_removals` is set. Ordinary candidates are therefore always
    /// neutral, so a removal is the only thing that can win.
    struct RemovalScorer {
        reward_removals: bool,
    }

    impl DirectoryScorer for RemovalScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            _sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            const BASE_SCORE: f64 = 0.64;
            let synapses = |stem: &str| -> usize {
                let text = fs::read_to_string(candidates_dir.join(format!("{stem}.json")))
                    .expect("candidate file");
                load_creature(&text)
                    .expect("candidate parses")
                    .synapses
                    .len()
            };
            let baseline_synapses = synapses("baseline");
            let mut map = BTreeMap::new();
            for entry in fs::read_dir(candidates_dir).unwrap().flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                let Some(stem) = name.strip_suffix(".json") else {
                    continue;
                };
                let removal = synapses(stem) < baseline_synapses;
                let score = if self.reward_removals && removal {
                    BASE_SCORE + 0.01
                } else {
                    BASE_SCORE
                };
                map.insert(
                    stem.to_string(),
                    ScoreResult {
                        score,
                        error: 1.0 - score,
                        complexity_penalty: 0.0,
                    },
                );
            }
            Ok(map)
        }
    }

    /// Issue #305: a removal that wins the round is journalled as a confirmed
    /// improvement; an ordinary winner, or a round with no winner, is not.
    #[test]
    fn neutral_prune_confirmed_improvements_count_only_a_removal_winner() {
        let run = |reward_removals: bool| {
            let dir = tempdir().unwrap();
            let (creature_path, training) = tiny_setup(dir.path());
            let mut config =
                reproducibility_config(creature_path, training, dir.path().join("out"));
            config.neutral_prune = true;
            let result = run_optimisation(&config, &RemovalScorer { reward_removals }).unwrap();
            experiment_records(&result.journal_path)
        };

        let confirmed = |records: &[ExperimentRecord]| -> usize {
            records
                .iter()
                .filter_map(|r| r.neutral_prune.as_ref())
                .map(|n| n.confirmed_improvements)
                .sum()
        };

        let records = run(true);
        let winning: Vec<&ExperimentRecord> = records
            .iter()
            .filter(|r| {
                r.neutral_prune
                    .as_ref()
                    .is_some_and(|n| n.confirmed_improvements > 0)
            })
            .collect();
        assert!(
            !winning.is_empty(),
            "a removal with an improving full-corpus score must be confirmed"
        );
        for record in winning {
            let n = record.neutral_prune.as_ref().unwrap();
            assert_eq!(n.confirmed_improvements, 1, "one winner per round");
            assert!(n.attempts >= 1);
            assert!(
                n.attempt_outcomes
                    .iter()
                    .any(|a| !a.barred && a.score_delta > 0.0),
                "the winning removal improved on the baseline"
            );
        }

        let records = run(false);
        assert!(
            records
                .iter()
                .any(|r| r.neutral_prune.as_ref().is_some_and(|n| n.attempts >= 1)),
            "removals were still scored"
        );
        assert_eq!(
            confirmed(&records),
            0,
            "no removal won, so none is confirmed"
        );

        // An ordinary winner must not be credited. ScriptedScorer lets the
        // ordinary candidate-000 win the opening round, and the arm journals
        // that round, so a 0 here pins the prune_stems filter in the
        // confirmed-improvements increment: dropping that filter would turn
        // this into a 1.
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let mut config = reproducibility_config(creature_path, training, dir.path().join("out"));
        config.neutral_prune = true;
        let result = run_optimisation(
            &config,
            &ScriptedScorer {
                calls: Arc::new(Mutex::new(0)),
            },
        )
        .unwrap();
        let records = experiment_records(&result.journal_path);
        let ordinary_winners: Vec<&ExperimentRecord> = records
            .iter()
            .filter(|r| {
                r.accepted
                    && r.winner.as_ref().is_some_and(|stem| {
                        candidate_stem_index(stem)
                            .and_then(|i| r.candidates.get(i))
                            .is_some_and(|c| c.strategy != CandidateStrategy::NeutralPrune)
                    })
            })
            .collect();
        assert!(
            !ordinary_winners.is_empty(),
            "the scripted ordinary candidate must win an accepted round"
        );
        for record in ordinary_winners {
            let n = record
                .neutral_prune
                .as_ref()
                .expect("the arm journals every round");
            assert_eq!(
                n.confirmed_improvements, 0,
                "an ordinary winner is not a confirmed removal"
            );
        }
    }

    /// Issue #305: an edge the creature file marks frozen is never nominated
    /// for removal, end to end: the same run that removes an edge when it is
    /// free reaches no removal when every synapse is frozen.
    #[test]
    fn neutral_prune_never_removes_a_frozen_edge_end_to_end() {
        let run = |frozen: bool| {
            let dir = tempdir().unwrap();
            let (creature_path, training) = tiny_setup(dir.path());
            if frozen {
                let text = fs::read_to_string(&creature_path).unwrap();
                fs::write(
                    &creature_path,
                    text.replace(r#""weight":1.0"#, r#""weight":1.0,"frozen":true"#),
                )
                .unwrap();
            }
            let mut config =
                reproducibility_config(creature_path, training, dir.path().join("out"));
            config.neutral_prune = true;
            let scorer = RemovalScorer {
                reward_removals: true,
            };
            let result = run_optimisation(&config, &scorer).unwrap();
            let records = experiment_records(&result.journal_path);
            let removals = records
                .iter()
                .flat_map(|r| &r.candidates)
                .filter(|c| c.strategy == CandidateStrategy::NeutralPrune)
                .count();
            let declined = records
                .iter()
                .filter_map(|r| r.neutral_prune.as_ref())
                .flat_map(|n| &n.declined)
                .filter(|d| d.contains("frozen"))
                .count();
            (removals, declined)
        };
        let (free_removals, free_declined) = run(false);
        assert!(free_removals > 0, "unfrozen, a removal reaches a batch");
        assert_eq!(free_declined, 0);
        let (frozen_removals, _) = run(true);
        assert_eq!(frozen_removals, 0, "a frozen edge is never removed");
    }

    /// Issue #108: every experiment records the budget it asked for and why the
    /// batch stopped, so an under-filled generator is visible in `report`.
    #[test]
    fn experiment_records_the_requested_budget_and_batch_limit() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let mut config = reproducibility_config(creature_path, training, dir.path().join("out"));
        // Far past what a two-neuron creature can propose.
        config.candidates = 64;
        config.scale_candidate_quotas = true;
        let scorer = ScriptedScorer {
            calls: Arc::new(Mutex::new(0)),
        };
        let result = run_optimisation(&config, &scorer).unwrap();

        let experiments: Vec<ExperimentRecord> = journal_lines(&result.journal_path)
            .into_iter()
            .filter_map(|l| match l {
                JournalLine::Experiment(record) => Some(*record),
                JournalLine::Header(_)
                | JournalLine::GraftReplay(_)
                | JournalLine::ScorerCalls(_)
                | JournalLine::CacheStandDown(_)
                | JournalLine::StrategyPriors(_) => None,
            })
            .collect();
        assert!(!experiments.is_empty(), "run wrote at least one experiment");
        for record in &experiments {
            assert_eq!(record.candidates_requested, Some(64));
            let limit = record.batch_limit.expect("batch limit is journalled");
            if record.candidates.len() < 64 {
                assert_eq!(
                    limit,
                    BatchLimit::Exhausted,
                    "an under-filled scaled batch must name exhaustion"
                );
            } else {
                assert_eq!(limit, BatchLimit::Budget);
            }
        }

        // The fields must survive the journal encoding, under their camelCase names.
        let encoded = fs::read_to_string(&result.journal_path).unwrap();
        assert!(encoded.contains("\"candidatesRequested\""));
        assert!(encoded.contains("\"batchLimit\""));
    }

    /// Issue #71: the run header carries the knobs needed to replay the run.
    #[test]
    fn run_header_records_run_configuration() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let mut config = reproducibility_config(
            creature_path.clone(),
            training.clone(),
            dir.path().join("out"),
        );
        config.seed = Some(7);
        config.structural_only = true;
        config.screen_sample_rate = Some(0.25);
        config.screen_promote_threshold = 1e-7;
        let scorer = ScriptedScorer {
            calls: Arc::new(Mutex::new(0)),
        };
        let result = run_optimisation(&config, &scorer).unwrap();

        let lines = journal_lines(&result.journal_path);
        let JournalLine::Header(header) = &lines[0] else {
            panic!("first journal line must be the run header");
        };
        assert_eq!(header.seed, 7);
        assert_eq!(header.seed_source, SeedSource::Supplied);
        assert_eq!(header.version, env!("CARGO_PKG_VERSION"));
        let cfg = &header.config;
        assert_eq!(cfg.creature, creature_path);
        assert_eq!(cfg.training_data, training);
        assert_eq!(cfg.timeout_seconds, config.timeout.as_secs());
        assert_eq!(cfg.candidates, 4);
        assert_eq!(cfg.min_improvement, 1e-6);
        assert_eq!(cfg.screen_sample_rate, Some(0.25));
        assert_eq!(cfg.screen_promote_threshold, 1e-7);
        assert_eq!(cfg.focus_neuron.as_deref(), Some("o1"));
        assert_eq!(cfg.focus_policy, "random");
        assert_eq!(cfg.stats_mode, "quick");
        assert_eq!(cfg.quick_sample_records, 8);
        assert!(cfg.structural_only);
        assert!(!cfg.phase0_parity);
        assert_eq!(cfg.grafts_path, None);
        assert_eq!(cfg.max_consecutive_scorer_failures, 3);

        // The header must survive a round-trip through the journal encoding.
        let encoded = serde_json::to_string(header.as_ref()).unwrap();
        assert!(encoded.contains("\"record\":\"runHeader\""));
    }

    /// Issue #96: the backprop cap A/B is only readable from its journal if the
    /// cap in force is recorded, exactly as the learning rate already is.
    #[test]
    fn run_header_records_the_analysis_thread_count() {
        let config = LamarckConfig {
            analysis_threads: 8,
            ..LamarckConfig::default()
        };
        let record =
            RunConfigRecord::from_config(&config, crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON);
        assert_eq!(record.analysis_threads, 8);

        // Without this field a parallel arm and a serial arm are
        // indistinguishable from their journals, so a run that was *slower*
        // than serial could not be diagnosed after the fact (issue #107).
        let encoded = serde_json::to_string(&record).unwrap();
        assert!(
            encoded.contains("\"analysisThreads\":8"),
            "thread count missing from the encoded header: {encoded}"
        );
        let decoded: RunConfigRecord = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.analysis_threads, 8);

        // Journals written before the knob existed must still parse.
        let legacy = encoded.replace(",\"analysisThreads\":8", "");
        let legacy: RunConfigRecord = serde_json::from_str(&legacy).unwrap();
        assert_eq!(legacy.analysis_threads, 0);
    }

    /// Issue #305: the header records the neutral-prune arm; a legacy header
    /// without the field decodes as off.
    #[test]
    fn run_header_records_the_neutral_prune_arm() {
        let on = RunConfigRecord::from_config(
            &LamarckConfig {
                neutral_prune: true,
                ..LamarckConfig::default()
            },
            crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON,
        );
        let encoded = serde_json::to_string(&on).unwrap();
        assert!(encoded.contains("\"neutralPrune\":true"), "{encoded}");
        let decoded: RunConfigRecord = serde_json::from_str(&encoded).unwrap();
        assert!(decoded.neutral_prune);
        let legacy = encoded.replace("\"neutralPrune\":true,", "");
        assert!(!legacy.contains("neutralPrune"));
        let legacy: RunConfigRecord = serde_json::from_str(&legacy).unwrap();
        assert!(!legacy.neutral_prune);
    }

    /// Issue #219: the header identifies the follow-up arm the journal came
    /// from — without it an on-run and an off-run are indistinguishable.
    #[test]
    fn run_header_records_the_follow_up_arm() {
        let on = RunConfigRecord::from_config(
            &LamarckConfig {
                followup_candidates: 6,
                followup_experiments: 3,
                ..LamarckConfig::default()
            },
            crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON,
        );
        assert_eq!(on.followup_candidates, 6);
        assert_eq!(on.followup_experiments, 3);
        let encoded = serde_json::to_string(&on).unwrap();
        assert!(
            encoded.contains("\"followupCandidates\":6")
                && encoded.contains("\"followupExperiments\":3"),
            "follow-up arm missing from the encoded header: {encoded}"
        );
        let decoded: RunConfigRecord = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.followup_candidates, 6);
        assert_eq!(decoded.followup_experiments, 3);

        // Off arm: the span is recorded as 0 rather than as a burst length the
        // run could never have used.
        let off = RunConfigRecord::from_config(
            &LamarckConfig {
                followup_candidates: 0,
                followup_experiments: 3,
                ..LamarckConfig::default()
            },
            crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON,
        );
        assert_eq!(off.followup_candidates, 0);
        assert_eq!(
            off.followup_experiments, 0,
            "an off arm reports no burst length"
        );

        // Journals written before the knobs existed must still parse.
        let legacy = encoded
            .replace(",\"followupCandidates\":6", "")
            .replace(",\"followupExperiments\":3", "");
        let legacy: RunConfigRecord = serde_json::from_str(&legacy).unwrap();
        assert_eq!(legacy.followup_candidates, 0);
        assert_eq!(legacy.followup_experiments, 0);
    }

    /// Issue #306: the header identifies the `--scorer-cohort` arm — the mode
    /// changes the recorded scores, so without it an `all` run and an `off`
    /// run are indistinguishable and a replay cannot select the same path.
    #[test]
    fn run_header_records_the_scorer_cohort_arm() {
        let default = RunConfigRecord::from_config(
            &LamarckConfig::default(),
            crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON,
        );
        assert_eq!(default.scorer_cohort.as_deref(), Some("off"));
        let encoded_default = serde_json::to_string(&default).unwrap();
        assert!(
            encoded_default.contains("\"scorerCohort\":\"off\""),
            "default arm missing from the encoded header: {encoded_default}"
        );

        for (mode, label) in [
            (ScorerCohortMode::Screen, "screen"),
            (ScorerCohortMode::All, "all"),
        ] {
            let record = RunConfigRecord::from_config(
                &LamarckConfig {
                    scorer_cohort: mode,
                    ..LamarckConfig::default()
                },
                crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON,
            );
            let encoded = serde_json::to_string(&record).unwrap();
            assert!(
                encoded.contains(&format!("\"scorerCohort\":\"{label}\"")),
                "{label} arm missing from the encoded header: {encoded}"
            );
            let decoded: RunConfigRecord = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded.scorer_cohort.as_deref(), Some(label));
        }

        // Journals written before the knob existed ran off and must still parse.
        let legacy = encoded_default.replace(",\"scorerCohort\":\"off\"", "");
        assert!(!legacy.contains("scorerCohort"));
        let legacy: RunConfigRecord = serde_json::from_str(&legacy).unwrap();
        assert_eq!(legacy.scorer_cohort, None);
    }

    /// Seed replay must survive parallel analysis at every thread count (#107).
    #[test]
    fn recorded_seed_replays_the_candidate_stream_at_every_thread_count() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let candidates_at = |threads: usize, label: &str, seed: Option<u64>| -> (u64, String) {
            let mut config = reproducibility_config(
                creature_path.clone(),
                training.clone(),
                dir.path().join(label),
            );
            config.analysis_threads = threads;
            config.seed = seed;
            let result = run_optimisation(
                &config,
                &ScriptedScorer {
                    calls: Arc::new(Mutex::new(0)),
                },
            )
            .unwrap();
            let experiment = journal_lines(&result.journal_path)
                .into_iter()
                .find_map(|l| match l {
                    JournalLine::Experiment(record) => Some(*record),
                    JournalLine::Header(_)
                    | JournalLine::GraftReplay(_)
                    | JournalLine::ScorerCalls(_)
                    | JournalLine::CacheStandDown(_)
                    | JournalLine::StrategyPriors(_) => None,
                })
                .expect("at least one experiment");
            (
                result.seed,
                format!(
                    "{}|{}",
                    experiment.focus_neuron,
                    serde_json::to_string(&experiment.candidates).unwrap()
                ),
            )
        };

        let (seed, baseline) = candidates_at(1, "threads-1", None);
        for threads in [2, 8] {
            let (replay_seed, replayed) =
                candidates_at(threads, &format!("threads-{threads}"), Some(seed));
            assert_eq!(replay_seed, seed);
            assert_eq!(
                baseline, replayed,
                "the recorded seed must regenerate the same candidate stream at {threads} threads"
            );
        }
    }

    #[test]
    fn run_header_records_the_backprop_bias_cap() {
        let config = LamarckConfig {
            backprop_learning_rate: Some(0.001),
            backprop_max_bias_adjustment_scale: Some(1e-6),
            ..LamarckConfig::default()
        };
        let record =
            RunConfigRecord::from_config(&config, crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON);
        assert_eq!(record.backprop_max_bias_adjustment_scale, Some(1e-6));
        assert_eq!(record.backprop_learning_rate, Some(0.001));

        // Round-trip through the journal encoding: an arm is identified from
        // its journal alone, so the field has to survive read-back.
        let encoded = serde_json::to_string(&record).unwrap();
        assert!(
            encoded.contains("\"backpropMaxBiasAdjustmentScale\":1e-6"),
            "cap missing from the encoded header: {encoded}"
        );
        let decoded: RunConfigRecord = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.backprop_max_bias_adjustment_scale, Some(1e-6));

        // Older journals predate the field and must still parse (fail loud on
        // a real fault, not on a header written before the knob existed).
        let legacy = encoded.replace(",\"backpropMaxBiasAdjustmentScale\":1e-6", "");
        let legacy: RunConfigRecord = serde_json::from_str(&legacy).unwrap();
        assert_eq!(legacy.backprop_max_bias_adjustment_scale, None);
    }

    /// Issue #71: replaying the recorded seed reproduces the candidate stream.
    #[test]
    fn recorded_seed_replays_the_candidate_stream() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let first_config = reproducibility_config(
            creature_path.clone(),
            training.clone(),
            dir.path().join("out-1"),
        );
        let first = run_optimisation(
            &first_config,
            &ScriptedScorer {
                calls: Arc::new(Mutex::new(0)),
            },
        )
        .unwrap();

        let mut replay_config =
            reproducibility_config(creature_path, training, dir.path().join("out-2"));
        replay_config.seed = Some(first.seed);
        let replay = run_optimisation(
            &replay_config,
            &ScriptedScorer {
                calls: Arc::new(Mutex::new(0)),
            },
        )
        .unwrap();

        let first_experiment = |result: &RunResult| -> ExperimentRecord {
            journal_lines(&result.journal_path)
                .into_iter()
                .find_map(|l| match l {
                    JournalLine::Experiment(record) => Some(*record),
                    JournalLine::Header(_)
                    | JournalLine::GraftReplay(_)
                    | JournalLine::ScorerCalls(_)
                    | JournalLine::CacheStandDown(_)
                    | JournalLine::StrategyPriors(_) => None,
                })
                .expect("at least one experiment")
        };
        let a = first_experiment(&first);
        let b = first_experiment(&replay);
        assert_eq!(a.focus_neuron, b.focus_neuron);
        assert_eq!(
            serde_json::to_string(&a.candidates).unwrap(),
            serde_json::to_string(&b.candidates).unwrap(),
            "same seed must regenerate the same candidate stream"
        );
    }

    /// Issue #105: an experiment fuses its five analysis passes into two scans.
    #[test]
    fn each_experiment_opens_at_most_two_training_scans() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let mut config = reproducibility_config(creature_path, training, dir.path().join("out"));
        config.max_experiments = Some(2);
        config.timeout = Duration::from_secs(30);
        // Weighted focus exercises the output-MAE pass fused into scan one.
        config.focus_neuron = None;
        config.focus_policy = FocusPolicy::Weighted;
        // The #105 contract is "two scans per *computed* experiment"; issue #106
        // then removes scan two on a memo hit, so the memo is off here and the
        // count below stays the pre-memo one.
        config.analysis_memo_entries = 0;

        crate::analysis::reset_training_scan_count();
        let result = run_optimisation(
            &config,
            &ScriptedScorer {
                calls: Arc::new(Mutex::new(0)),
            },
        )
        .unwrap();

        assert!(result.experiments >= 1, "expected at least one experiment");
        assert_eq!(
            crate::analysis::training_scans_opened(),
            2 * result.experiments,
            "each experiment must open exactly two analysis training scans"
        );
        for record in experiment_records(&result.journal_path) {
            assert_eq!(
                (record.memo_hits, record.memo_misses, record.memo_ms_saved),
                (0, 0, 0),
                "a disabled memo journals zeros, never a phantom saving"
            );
        }
    }

    /// Every `ExperimentRecord` in a journal, in order.
    fn experiment_records(path: &Path) -> Vec<ExperimentRecord> {
        journal_lines(path)
            .into_iter()
            .filter_map(|line| match line {
                JournalLine::Experiment(record) => Some(*record),
                JournalLine::Header(_)
                | JournalLine::GraftReplay(_)
                | JournalLine::ScorerCalls(_)
                | JournalLine::CacheStandDown(_)
                | JournalLine::StrategyPriors(_) => None,
            })
            .collect()
    }

    /// Never improves anything, so the incumbent survives the whole run.
    struct FlatScorer;

    impl DirectoryScorer for FlatScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            _sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            const BASE_SCORE: f64 = 0.64;
            let mut map = BTreeMap::new();
            map.insert(
                "baseline".into(),
                ScoreResult {
                    score: BASE_SCORE,
                    error: 1.0 - BASE_SCORE,
                    complexity_penalty: 0.0,
                },
            );
            for entry in fs::read_dir(candidates_dir).into_iter().flatten().flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if let Some(stem) = name.strip_suffix(".json")
                    && stem != "baseline"
                {
                    map.insert(
                        stem.to_string(),
                        ScoreResult {
                            score: BASE_SCORE,
                            error: 1.0 - BASE_SCORE,
                            complexity_penalty: 0.0,
                        },
                    );
                }
            }
            Ok(map)
        }
    }

    /// Improves `candidate-000` on exactly one scorer batch, so the run has one
    /// accept in a known place.
    struct AcceptOnceScorer {
        accept_on_call: usize,
        calls: Arc<Mutex<usize>>,
    }

    impl DirectoryScorer for AcceptOnceScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            _sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            let mut calls = self.calls.lock().unwrap();
            *calls += 1;
            let accepting = *calls == self.accept_on_call;
            const BASE_SCORE: f64 = 0.64;
            let mut map = BTreeMap::new();
            map.insert(
                "baseline".into(),
                ScoreResult {
                    score: BASE_SCORE,
                    error: 1.0 - BASE_SCORE,
                    complexity_penalty: 0.0,
                },
            );
            for entry in fs::read_dir(candidates_dir).into_iter().flatten().flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if let Some(stem) = name.strip_suffix(".json")
                    && stem != "baseline"
                {
                    let score = if accepting && stem == "candidate-000" {
                        BASE_SCORE + 2e-6
                    } else {
                        BASE_SCORE
                    };
                    map.insert(
                        stem.to_string(),
                        ScoreResult {
                            score,
                            error: 1.0 - score,
                            complexity_penalty: 0.0,
                        },
                    );
                }
            }
            Ok(map)
        }
    }

    /// Issue #106: an unchanged incumbent on a repeated focus reuses the whole
    /// post-focus scan — experiment 2 opens no scan for it and reports the same
    /// numbers experiment 1 measured.
    #[test]
    fn an_unchanged_incumbent_reuses_the_focus_scan() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let mut config = reproducibility_config(creature_path, training, dir.path().join("out"));
        config.max_experiments = Some(3);
        config.timeout = Duration::from_secs(30);
        config.seed = Some(1);
        config.focus_neuron = Some("o1".into());

        crate::analysis::reset_training_scan_count();
        let result = run_optimisation(&config, &FlatScorer).unwrap();
        let records = experiment_records(&result.journal_path);
        assert_eq!(records.len() as u64, result.experiments);
        assert!(result.experiments >= 2, "need a second experiment to reuse");
        assert_eq!(result.acceptances, 0, "FlatScorer never improves anything");

        assert_eq!(
            crate::analysis::training_scans_opened(),
            result.experiments + 1,
            "only the first experiment scans twice; later ones reuse the focus scan \
             and open just the (uncacheable) learning scan"
        );

        let first = &records[0];
        assert_eq!(first.memo_hits, 0, "the first experiment cannot hit");
        assert!(first.memo_misses >= 1);
        for record in &records[1..] {
            assert_eq!(
                record.memo_hits, 1,
                "experiment {} reuses the focus scan",
                record.experiment_number
            );
            assert_eq!(record.memo_misses, 0);
        }

        // The reused numbers are the measured ones, not a fresh approximation.
        let scan_fields = |record: &ExperimentRecord| {
            let stats = record.focus_stats.clone().expect("focus stats journalled");
            format!(
                "{}|{}|{}|{:?}|{:?}|{}",
                stats.record_count,
                stats.pre_mean,
                stats.post_mean,
                stats.mean_abs_error,
                stats.mean_derivative,
                stats.saturation_fraction
            )
        };
        assert_eq!(
            scan_fields(&records[0]),
            scan_fields(&records[1]),
            "a memo hit must reproduce the scan it replaced"
        );
    }

    /// Issue #106: memoisation is an optimisation, not a behaviour change — the
    /// same seed must produce the same experiments with the memo off and on.
    #[test]
    fn the_memo_does_not_move_the_candidate_stream() {
        let run = |entries: usize, out: PathBuf| {
            let dir = tempdir().unwrap();
            let (creature_path, training) = tiny_setup(dir.path());
            let mut config = reproducibility_config(creature_path, training, out);
            config.max_experiments = Some(3);
            config.timeout = Duration::from_secs(30);
            config.seed = Some(9);
            config.focus_neuron = None;
            config.focus_policy = FocusPolicy::Weighted;
            config.analysis_memo_entries = entries;
            let result = run_optimisation(&config, &FlatScorer).unwrap();
            // The tempdir must outlive the run, so return the journal contents.
            experiment_records(&result.journal_path)
        };

        let out = tempdir().unwrap();
        let without = run(0, out.path().join("off"));
        let with = run(
            crate::memo::DEFAULT_ANALYSIS_MEMO_ENTRIES,
            out.path().join("on"),
        );

        assert_eq!(without.len(), with.len(), "same cap, same experiment count");
        for (a, b) in without.iter().zip(with.iter()) {
            assert_eq!(a.focus_neuron, b.focus_neuron, "focus choice must not move");
            assert_eq!(
                serde_json::to_string(&a.candidates).unwrap(),
                serde_json::to_string(&b.candidates).unwrap(),
                "experiment {} proposed a different candidate stream with the memo on",
                a.experiment_number
            );
            assert_eq!(
                serde_json::to_string(&a.focus_stats).unwrap(),
                serde_json::to_string(&b.focus_stats).unwrap(),
                "experiment {} journalled different focus statistics",
                a.experiment_number
            );
        }
        assert!(
            with.iter().any(|r| r.memo_hits > 0),
            "the memo arm must actually have hit, or this proves nothing"
        );
    }

    /// Issue #106: accepting a winner invalidates the memo, so the experiment
    /// after an accept recomputes everything against the new incumbent.
    #[test]
    fn an_accept_invalidates_the_memo_for_the_next_experiment() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let mut config = reproducibility_config(creature_path, training, dir.path().join("out"));
        config.max_experiments = Some(4);
        config.timeout = Duration::from_secs(30);
        config.seed = Some(1);
        config.focus_neuron = Some("o1".into());

        // Accept on the second batch: experiment 2 changes the incumbent, so
        // experiment 3 must miss even though it uses the same focus.
        let result = run_optimisation(
            &config,
            &AcceptOnceScorer {
                accept_on_call: 2,
                calls: Arc::new(Mutex::new(0)),
            },
        )
        .unwrap();
        let records = experiment_records(&result.journal_path);
        assert_eq!(result.acceptances, 1, "exactly one accept");
        let accept_at = records
            .iter()
            .position(|r| r.accepted)
            .expect("one experiment accepted");
        assert!(
            records.len() > accept_at + 1,
            "need an experiment after the accept"
        );

        let after = &records[accept_at + 1];
        assert_eq!(
            after.memo_hits, 0,
            "the experiment after an accept analyses a new creature — no hits"
        );
        assert!(after.memo_misses >= 1, "it recomputes the focus scan");
        assert_eq!(after.memo_ms_saved, 0);
        // The winner here is a weight/bias nudge, so neuron and synapse counts
        // are untouched and the coarse journal id cannot see the change. Only
        // the content fingerprint invalidated the memo — which is the whole
        // reason the scope is not keyed on `incumbentId` alone.
        assert_eq!(
            after.incumbent_id, records[accept_at].incumbent_id,
            "a weight-only accept leaves the coarse incumbentId unchanged"
        );
    }

    /// Issue #106: a Phase-G graft rewrites the incumbent before the loop, so
    /// the first experiment must analyse the grafted creature from scratch.
    #[test]
    fn phase_g_graft_leaves_the_memo_cold_for_the_first_experiment() {
        let dir = tempdir().unwrap();
        let (result, _) = graft_replay_run(dir.path());
        assert!(result.acceptances >= 1, "phase-G applied the graft");

        let records = experiment_records(&result.journal_path);
        let first = records.first().expect("at least one experiment ran");
        assert_eq!(
            first.memo_hits, 0,
            "nothing cached against the pre-graft creature may be served"
        );
        assert!(first.memo_misses >= 1);
        assert!(
            first.incumbent_id.ends_with("-s3"),
            "experiments analyse the grafted creature (3 synapses), got {}",
            first.incumbent_id
        );
    }

    /// Cancels the run from inside the first scorer batch, as `SIGINT` would.
    struct CancellingScorer {
        token: CancelToken,
    }

    impl DirectoryScorer for CancellingScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            _sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            self.token.cancel();
            const BASE_SCORE: f64 = 0.64;
            let mut map = BTreeMap::new();
            map.insert(
                "baseline".into(),
                ScoreResult {
                    score: BASE_SCORE,
                    error: 1.0 - BASE_SCORE,
                    complexity_penalty: 0.0,
                },
            );
            for entry in fs::read_dir(candidates_dir).into_iter().flatten().flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if let Some(stem) = name.strip_suffix(".json")
                    && stem != "baseline"
                {
                    let score = if stem == "candidate-000" {
                        BASE_SCORE + 2e-6
                    } else {
                        BASE_SCORE
                    };
                    map.insert(
                        stem.to_string(),
                        ScoreResult {
                            score,
                            error: 1.0 - score,
                            complexity_penalty: 0.0,
                        },
                    );
                }
            }
            Ok(map)
        }
    }

    /// Working directories the loop creates per experiment.
    fn experiment_work_dirs(output_dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(output_dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| {
                n.starts_with("candidates-exp-")
                    || n.starts_with("promote-exp-")
                    || n.starts_with("combos-exp-")
            })
            .collect();
        names.sort();
        names
    }

    /// Issue #72: `--max-experiments` stops the loop inside the time budget.
    #[test]
    fn max_experiments_caps_the_loop() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let out = dir.path().join("out");
        let mut config = reproducibility_config(creature_path, training, out.clone());
        // Generous budget: only the cap can end this run.
        config.timeout = Duration::from_secs(300);
        config.seed = Some(1);
        config.max_experiments = Some(2);

        let result = run_optimisation(
            &config,
            &ScriptedScorer {
                calls: Arc::new(Mutex::new(0)),
            },
        )
        .unwrap();

        assert_eq!(result.experiments, 2, "the cap bounds the experiment count");
        assert_eq!(result.stop_reason, StopReason::MaxExperiments);
        let lines = journal_lines(&result.journal_path);
        let experiments: Vec<&ExperimentRecord> = lines
            .iter()
            .filter_map(|l| match l {
                JournalLine::Experiment(record) => Some(record.as_ref()),
                JournalLine::Header(_)
                | JournalLine::GraftReplay(_)
                | JournalLine::ScorerCalls(_)
                | JournalLine::CacheStandDown(_)
                | JournalLine::StrategyPriors(_) => None,
            })
            .collect();
        assert_eq!(
            experiments.len(),
            2,
            "every capped experiment is journalled"
        );
        let JournalLine::Header(header) = &lines[0] else {
            panic!("first journal line must be the run header");
        };
        assert_eq!(
            header.config.max_experiments,
            Some(2),
            "the cap is part of the replay contract"
        );
        assert!(result.best_path.is_file());
    }

    /// Issue #72: a cap of zero is a legitimate no-op, not an underflow.
    #[test]
    fn a_zero_experiment_cap_runs_nothing() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let out = dir.path().join("out");
        let mut config = reproducibility_config(creature_path, training, out.clone());
        config.timeout = Duration::from_secs(300);
        config.max_experiments = Some(0);

        let result = run_optimisation(
            &config,
            &ScriptedScorer {
                calls: Arc::new(Mutex::new(0)),
            },
        )
        .unwrap();

        assert_eq!(result.experiments, 0);
        assert_eq!(result.acceptances, 0);
        assert_eq!(result.stop_reason, StopReason::MaxExperiments);
        assert!(experiment_work_dirs(&out).is_empty());
    }

    /// Issue #72: cancellation ends the run through the normal exit path — the
    /// journal, the `best.json` run-summary stamp and the cleanup all survive.
    #[test]
    fn cancellation_stops_the_loop_and_still_stamps_best() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let out = dir.path().join("out");
        let mut config = reproducibility_config(creature_path, training, out.clone());
        // Generous budget: only the cancellation can end this run promptly.
        config.timeout = Duration::from_secs(300);
        config.seed = Some(1);

        let cancel = CancelToken::new();
        let result = run_optimisation_cancellable(
            &config,
            &CancellingScorer {
                token: cancel.clone(),
            },
            &cancel,
        )
        .unwrap();

        assert_eq!(result.stop_reason, StopReason::Cancelled);
        assert_eq!(
            result.experiments, 1,
            "the in-flight experiment finishes, and no further one starts"
        );
        assert_eq!(
            journal_lines(&result.journal_path)
                .into_iter()
                .filter(|l| matches!(l, JournalLine::Experiment(_)))
                .count(),
            1,
            "the finished experiment is journalled before exiting"
        );
        assert!(result.acceptances >= 1, "the winner was accepted");
        let best: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&result.best_path).unwrap()).unwrap();
        let lamarck = best["tags"]
            .as_array()
            .expect("tags")
            .iter()
            .find(|t| t["name"] == "lamarck")
            .expect("lamarck tag")["value"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(
            lamarck.contains("accept") && lamarck.contains("score:"),
            "cancelled run must still re-stamp best.json: {lamarck}"
        );
        assert!(
            experiment_work_dirs(&out).is_empty(),
            "cancellation must not leave working directories behind: {:?}",
            experiment_work_dirs(&out)
        );
    }

    /// Issue #72: a token already set stops the run before any experiment.
    #[test]
    fn cancellation_before_the_first_experiment_runs_none() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let out = dir.path().join("out");
        let mut config = reproducibility_config(creature_path.clone(), training, out.clone());
        config.timeout = Duration::from_secs(300);

        let cancel = CancelToken::new();
        cancel.cancel();
        let result = run_optimisation_cancellable(
            &config,
            &ScriptedScorer {
                calls: Arc::new(Mutex::new(0)),
            },
            &cancel,
        )
        .unwrap();

        assert_eq!(result.experiments, 0);
        assert_eq!(result.stop_reason, StopReason::Cancelled);
        assert!(experiment_work_dirs(&out).is_empty());
        // best.json is still the verbatim copy of the supplied creature.
        assert_eq!(
            fs::read_to_string(&result.best_path).unwrap(),
            fs::read_to_string(&creature_path).unwrap()
        );
    }

    /// Issue #109: one focus keeps the whole budget; several split it with the
    /// remainder going to the earliest (highest-ranked) focuses.
    #[test]
    fn a_candidate_budget_splits_across_the_focus_set() {
        assert_eq!(split_candidate_budget(100, 1), vec![100]);
        assert_eq!(split_candidate_budget(100, 3), vec![34, 33, 33]);
        assert_eq!(split_candidate_budget(6, 3), vec![2, 2, 2]);
        assert_eq!(split_candidate_budget(2, 3), vec![1, 1, 0]);
        assert_eq!(split_candidate_budget(0, 2), vec![0, 0]);
        assert!(split_candidate_budget(10, 0).is_empty());
        // Nothing is dropped: the shares always add back up to the budget.
        for count in [0usize, 1, 7, 29, 100] {
            for focuses in 1..=5 {
                assert_eq!(
                    split_candidate_budget(count, focuses).iter().sum::<usize>(),
                    count,
                    "budget {count} over {focuses} focuses lost candidates"
                );
            }
        }
    }

    /// Issue #109: a merged batch reports the limit that actually bound it — a
    /// focus whose generator ran dry must not be reported as budget-satisfied.
    #[test]
    fn a_merged_batch_reports_the_strictest_limit() {
        assert_eq!(
            merge_batch_limits(&[BatchLimit::Budget, BatchLimit::Budget]),
            BatchLimit::Budget
        );
        assert_eq!(
            merge_batch_limits(&[BatchLimit::Budget, BatchLimit::Exhausted]),
            BatchLimit::Exhausted
        );
        assert_eq!(
            merge_batch_limits(&[BatchLimit::Exhausted, BatchLimit::QuotaCeiling]),
            BatchLimit::QuotaCeiling
        );
        // An empty focus set never reaches here; an empty list is "nothing
        // stopped it short", which is the budget.
        assert_eq!(merge_batch_limits(&[]), BatchLimit::Budget);
    }

    /// Issue #109: a single-focus journal keeps its pre-change shape.
    #[test]
    fn only_a_multi_focus_experiment_journals_a_focus_set() {
        assert_eq!(journal_focus_set(&["o1".to_string()]), None);
        assert_eq!(
            journal_focus_set(&["o1".to_string(), "h1".to_string()]),
            Some(vec!["o1".to_string(), "h1".to_string()])
        );
    }

    fn scored(entries: &[(&str, f64)]) -> BTreeMap<String, ScoreResult> {
        entries
            .iter()
            .map(|(stem, score)| {
                (
                    (*stem).to_string(),
                    ScoreResult {
                        score: *score,
                        error: 1.0 - *score,
                        complexity_penalty: 0.0,
                    },
                )
            })
            .collect()
    }

    /// Candidates whose provenance names `focus`, in stem order.
    fn candidates_for(focuses: &[&str]) -> Vec<Candidate> {
        let creature = parse_creature_json(
            r#"{"semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
                "neurons":[{"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}],
                "synapses":[{"fromUUID":"input-0","toUUID":"o1","weight":1.0}]}"#,
        )
        .unwrap();
        focuses
            .iter()
            .map(|focus| Candidate {
                creature: creature.clone(),
                provenance: CandidateProvenance {
                    strategy: CandidateStrategy::Random,
                    focus_neuron: (*focus).to_string(),
                    mutation: "test".into(),
                    old_value: None,
                    new_value: None,
                    mirror: None,
                    follow_up: None,
                    neighbourhood: None,
                },
            })
            .collect()
    }

    /// Issue #305 / #203: cutting between a pair's halves must not leave the
    /// kept half claiming a twin that is no longer in the batch.
    #[test]
    fn trim_ordinary_keeps_an_intact_pair_on_the_same_axis_paired() {
        use crate::mirror::MirrorRole::{Mirror, Original};
        let pair = |delta: f64, role| {
            Some(crate::mirror::MirrorPair {
                axis: "weight:h1->o1".to_string(),
                delta,
                role,
            })
        };
        // Two pairs of different step sizes share one axis; the cut at 3
        // removes only the large pair's mirror half.
        let mut ordinary = candidates_for(&["a", "a", "a", "a"]);
        ordinary[0].provenance.mirror = pair(0.01, Original);
        ordinary[1].provenance.mirror = pair(-0.01, Mirror);
        ordinary[2].provenance.mirror = pair(0.2, Original);
        ordinary[3].provenance.mirror = pair(-0.2, Mirror);

        trim_ordinary_keeping_pairs_honest(&mut ordinary, 3);

        assert_eq!(ordinary.len(), 3);
        assert!(ordinary[0].provenance.mirror.is_some(), "intact pair kept");
        assert!(ordinary[1].provenance.mirror.is_some(), "intact pair kept");
        assert!(
            ordinary[2].provenance.mirror.is_none(),
            "only the split pair's kept half is unpaired"
        );
    }

    #[test]
    fn trim_ordinary_unpairs_a_half_whose_twin_was_cut() {
        let pair = |axis: &str, delta: f64, role: crate::mirror::MirrorRole| {
            Some(crate::mirror::MirrorPair {
                axis: axis.to_string(),
                delta,
                role,
            })
        };
        let mut ordinary = candidates_for(&["a", "a", "b", "b"]);
        ordinary[0].provenance.mirror = pair("x", 0.1, crate::mirror::MirrorRole::Original);
        ordinary[1].provenance.mirror = pair("x", -0.1, crate::mirror::MirrorRole::Mirror);
        ordinary[2].provenance.mirror = pair("y", 0.1, crate::mirror::MirrorRole::Original);
        ordinary[3].provenance.mirror = pair("y", -0.1, crate::mirror::MirrorRole::Mirror);

        trim_ordinary_keeping_pairs_honest(&mut ordinary, 3);

        assert_eq!(ordinary.len(), 3);
        assert!(ordinary[0].provenance.mirror.is_some());
        assert!(ordinary[1].provenance.mirror.is_some());
        assert!(ordinary[2].provenance.mirror.is_none());
    }

    /// Issue #109: each focus is judged on its own candidates, never on the
    /// best of the whole batch.
    #[test]
    fn a_focus_is_scored_on_its_own_candidates() {
        let candidates = candidates_for(&["a", "a", "b"]);
        let scores = scored(&[
            ("baseline", 0.5),
            ("candidate-000", 0.5 + 1e-3),
            ("candidate-001", 0.5),
            ("candidate-002", 0.5 - 1e-3),
        ]);

        let baseline = scores
            .get("baseline")
            .expect("the fixture carries one")
            .clone();
        let a = best_focus_delta(&scores, &baseline, &candidates, "a").expect("focus a scored");
        let b = best_focus_delta(&scores, &baseline, &candidates, "b").expect("focus b scored");
        assert!((a - 1e-3).abs() < 1e-12, "focus a takes its own best: {a}");
        assert!(b < 0.0, "focus b must not inherit focus a's winner: {b}");
        assert_eq!(
            best_focus_delta(&scores, &baseline, &candidates, "unseen"),
            None,
            "a focus with no scored candidate has no delta"
        );
    }

    /// Issue #109: an accept in a K=3 batch boosts only the winner's focus; the
    /// other two are dampened as sterile, exactly as a losing experiment is.
    /// Issue #219: a follow-up probe carries its parent's focus, which this
    /// experiment need not have drawn. A win there must still boost it.
    #[test]
    fn a_follow_up_winner_boosts_the_focus_it_inherited() {
        let mut selector = WeightedFocusSelector::default();
        let focus_set = vec!["drawn".to_string()];
        let mut candidates = candidates_for(&["drawn"]);
        candidates.push(Candidate {
            creature: candidates[0].creature.clone(),
            provenance: CandidateProvenance {
                strategy: CandidateStrategy::FollowUp,
                focus_neuron: "parent".into(),
                mutation: "follow-up weight:h1->o1 1 -> 1.1".into(),
                old_value: Some(1.0),
                new_value: Some(1.1),
                mirror: None,
                neighbourhood: None,
                follow_up: Some(crate::followup::FollowUpLink {
                    parent_experiment: 1,
                    parent_winner: "candidate-000".into(),
                    parent_strategy: CandidateStrategy::StructuralAdd,
                    probe: "weight:h1->o1 step 1".into(),
                }),
            },
        });
        let scores = scored(&[
            ("baseline", 0.5),
            ("candidate-000", 0.5),
            ("candidate-001", 0.5 + 1e-3),
        ]);
        let winners = winning_focuses(&[1], &candidates);
        assert_eq!(winners, ["parent".to_string()].into_iter().collect());

        record_focus_outcomes(
            &mut selector,
            &focus_set,
            &winners,
            &scores,
            scores.get("baseline").expect("the fixture carries one"),
            &candidates,
            1e-6,
        );

        let history = |uuid: &str| selector.history.get(uuid).cloned().unwrap_or_default();
        assert_eq!(
            history("parent").accepts,
            1,
            "the focus that earned the win is boosted even though it was not drawn"
        );
        assert_eq!(
            history("drawn").accepts,
            0,
            "the drawn focus proposed nothing that won"
        );
    }

    #[test]
    fn an_accept_boosts_only_the_winning_focus() {
        let focus_set = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let candidates = candidates_for(&["a", "b", "c"]);
        let scores = scored(&[
            ("baseline", 0.5),
            ("candidate-000", 0.5),
            ("candidate-001", 0.5 + 1e-3),
            ("candidate-002", 0.5),
        ]);
        let winners = winning_focuses(&[1], &candidates);
        assert_eq!(winners, ["b".to_string()].into_iter().collect());

        let mut selector = WeightedFocusSelector::default();
        record_focus_outcomes(
            &mut selector,
            &focus_set,
            &winners,
            &scores,
            scores.get("baseline").expect("the fixture carries one"),
            &candidates,
            1e-6,
        );

        let history = |uuid: &str| selector.history.get(uuid).cloned().unwrap_or_default();
        assert_eq!(history("b").accepts, 1, "the winner's focus is boosted");
        assert_eq!(history("b").hard_fails, 0);
        for sterile in ["a", "c"] {
            assert_eq!(
                history(sterile).accepts,
                0,
                "focus {sterile} produced no winner"
            );
            assert_eq!(
                history(sterile).hard_fails,
                1,
                "a focus whose candidates went nowhere is dampened"
            );
        }
    }

    /// Issue #109: a combo winner spanning two focuses credits both.
    #[test]
    fn a_combo_winner_credits_every_member_focus() {
        let candidates = candidates_for(&["a", "b", "c"]);
        let winners = winning_focuses(&[0, 2], &candidates);
        assert_eq!(
            winners,
            ["a".to_string(), "c".to_string()].into_iter().collect()
        );
        assert!(
            winning_focuses(&[9], &candidates).is_empty(),
            "an out-of-range member credits nothing rather than guessing"
        );
    }

    /// Issue #109: a scorer failure dampens every focus the batch served, not
    /// just the primary — none of them produced a scored candidate.
    #[test]
    fn a_scorer_failure_dampens_the_whole_focus_set() {
        let mut selector = WeightedFocusSelector::default();
        let focus_set = vec!["a".to_string(), "b".to_string()];
        record_focus_failure(&mut selector, &focus_set, 1e-6);
        for uuid in &focus_set {
            assert_eq!(
                selector.history.get(uuid).map(|h| h.hard_fails),
                Some(1),
                "focus {uuid} carried the scorer failure"
            );
        }
    }

    fn unaccepted_journal(experiment_number: u64) -> UnacceptedJournal {
        UnacceptedJournal {
            experiment_number,
            seed: Some(1),
            incumbent_id: "inc".into(),
            baseline_score: 0.5,
            focus_neuron: "f".into(),
            focus_neurons: None,
            focus_stats: None,
            candidates: vec![],
            candidates_requested: Some(4),
            batch_limit: Some(BatchLimit::Budget),
            follow_up: None,
            neutral_prune: None,
            neighbourhood: None,
            strategy_allocation: None,
            analysis_ms: 10,
            memo_hits: 1,
            memo_misses: 2,
            memo_ms_saved: 3,
            cache_skipped: Some(0),
            cache_deduplicated: Some(0),
            cache_backfilled: Some(0),
            cache_lookup_ms: Some(0),
        }
    }

    /// Issue #139: rejected outcome fields have one default site.
    #[test]
    fn unaccepted_experiment_defaults_the_rejected_outcome_fields() {
        let record = ExperimentRecord::unaccepted(
            &unaccepted_journal(7),
            UnacceptedOutcome {
                baseline_score: 0.42,
                mirror_axis_failures: None,
                screen_scores: None,
                screen_tiers: None,
                screen_thresholds: None,
                scorer_ms: 99,
                scorer_calls: None,
                scorer_error: Some("boom".into()),
                cache_size: Some(0),
                cache_maintenance_ms: Some(0),
                economics: None,
                cache_rebuild_ms: None,
            },
        );
        assert_eq!(record.experiment_number, 7);
        assert_eq!(record.baseline_score, 0.42);
        assert_eq!(record.scorer_ms, 99);
        assert_eq!(record.scorer_error.as_deref(), Some("boom"));
        assert!(!record.accepted);
        assert!(record.winner.is_none());
        assert!(record.improvement.is_none());
        assert!(record.scores.is_empty());
        assert!(record.baseline_source.is_none());
        assert!(record.combo_members.is_none());
        assert!(record.combo_member_indices.is_none());
        assert!(record.combos_scored.is_none());
        assert!(record.combos_dampened.is_none());
        assert!(record.combo_dampen.is_none());
        assert_eq!(record.memo_hits, 1);
        assert_eq!(record.candidates_requested, Some(4));
    }

    /// Issue #139: the one policy call journals, cleans up, and aborts at the cap.
    #[test]
    fn handle_scorer_failure_journals_cleans_up_and_aborts_at_the_cap() {
        let dir = tempdir().unwrap();
        let journal_path = dir.path().join("experiments.jsonl");
        let work = dir.path().join("work");
        fs::create_dir_all(&work).unwrap();
        let mut consecutive = 0;
        let mut selector = WeightedFocusSelector::default();
        let focus_set = vec!["a".to_string()];
        let mut rebuild = None;
        let journal = unaccepted_journal(1);
        let mut ledger = StrategyLedger::totals(1e-6);
        let mut screen_ledger = ScreenThresholdLedger::new(1e-6, 1e-6);
        let err = handle_scorer_failure(ScorerFailure {
            consecutive: &mut consecutive,
            ledger: &mut ledger,
            screen_ledger: &mut screen_ledger,
            max_consecutive: 1,
            err: "boom".into(),
            warn_label: "scorer failed",
            selector: &mut selector,
            focus_set: &focus_set,
            min_improvement: 1e-6,
            journal_path: &journal_path,
            cleanup: &[&work],
            preserve_losers: false,
            screen_scores: None,
            screen_tiers: None,
            screen_thresholds: None,
            cache_economics: None,
            failed_cache: None,
            cache_cost: ExperimentCost::default(),
            journal: &journal,
            scorer_ms: 5,
            scorer_calls: None,
            pending_cache_rebuild_ms: &mut rebuild,
        })
        .unwrap_err();
        assert!(
            err.contains("aborting after 1 consecutive scorer failures"),
            "{err}"
        );
        assert!(err.contains("boom"), "{err}");
        assert!(!work.exists(), "work dir is removed unless preserve-losers");
        assert_eq!(consecutive, 1);
        assert_eq!(
            selector.history.get("a").map(|h| h.hard_fails),
            Some(1),
            "the focus carried the scorer failure"
        );
        let line = fs::read_to_string(&journal_path).unwrap();
        let record: ExperimentRecord = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(record.scorer_error.as_deref(), Some("boom"));
        assert!(!record.accepted);
        assert_eq!(record.scorer_ms, 5);
    }

    #[test]
    fn consecutive_scorer_failures_abort() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let config = LamarckConfig {
            creature: creature_path,
            training_data: training,
            timeout: Duration::from_secs(30),
            max_experiments: None,
            candidates: 2,
            scale_candidate_quotas: false,
            min_improvement: 1e-6,
            seed: Some(1),
            scorer_path: PathBuf::from("rust_scorer"),
            output_dir: dir.path().join("out"),
            preserve_losers: true,
            stats_mode: crate::observations::StatsMode::Quick,
            quick_sample_records: 8,
            focus_neuron: Some("o1".into()),
            focus_policy: FocusPolicy::Random,
            focus_count: crate::config::DEFAULT_FOCUS_COUNT,
            compute_correlations: false,
            max_consecutive_scorer_failures: 2,
            phase0_parity: false,
            structural_only: false,
            screen_sample_rate: None,
            screen_promote_threshold: 0.0,
            screen_promote_gate: PromoteGateMode::Absolute,
            screen_promote_sigma_k: DEFAULT_SCREEN_PROMOTE_SIGMA_K,
            baseline_reverify_interval: 0,
            baseline_drift_epsilon: Some(crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON),
            grafts_path: None,
            graft_replay_budget: None,
            backprop_learning_rate: None,
            backprop_max_bias_adjustment_scale: None,
            analysis_memo_entries: crate::memo::DEFAULT_ANALYSIS_MEMO_ENTRIES,
            analysis_threads: crate::chunks::DEFAULT_ANALYSIS_THREADS,
            ..LamarckConfig::default()
        };
        let err = run_optimisation(&config, &FailingScorer).unwrap_err();
        assert!(err.contains("consecutive scorer failures") || err.contains("no successful"));
    }

    // ---------------------------------------------------------------------
    // Issue #113 — remembered full-corpus baseline
    // ---------------------------------------------------------------------

    /// One batch a probe scorer was handed: its stems, and whether the call
    /// sampled (screen) or scored the full corpus (Phase-0 / promote / verify).
    type ProbedBatch = (Vec<String>, bool);

    /// Scores tiny_setup batches while recording exactly which creatures each
    /// call was handed, so a test can assert what the promote directory held.
    ///
    /// Baseline error/score match `tiny_setup`'s local MSE so the Phase-0
    /// parity gate passes; the second and later full-corpus calls can report a
    /// moved baseline, which is the drift these tests exist to catch.
    struct BaselineProbeScorer {
        batches: Arc<Mutex<Vec<ProbedBatch>>>,
        /// Baseline score for the first full-corpus call (Phase-0).
        baseline_first: f64,
        /// Baseline score for every full-corpus call after it.
        baseline_after: f64,
        /// Candidate Δ vs `baseline_first` on a sampled (screen) call.
        screen_delta: f64,
        /// Candidate Δ vs `baseline_first` on a full-corpus call.
        promote_delta: f64,
    }

    impl BaselineProbeScorer {
        fn rejecting() -> Self {
            Self {
                batches: Arc::new(Mutex::new(Vec::new())),
                baseline_first: 0.64,
                baseline_after: 0.64,
                // Promoted by the screen, rejected on the full corpus: the
                // overwhelmingly common shape, and the one the saving is for.
                screen_delta: 1e-4,
                promote_delta: -1e-4,
            }
        }

        /// Full-corpus batches, in call order (Phase-0 first).
        fn full_batches(&self) -> Vec<Vec<String>> {
            self.batches
                .lock()
                .unwrap()
                .iter()
                .filter(|(_, sampled)| !sampled)
                .map(|(stems, _)| stems.clone())
                .collect()
        }
    }

    impl DirectoryScorer for BaselineProbeScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            let mut stems: Vec<String> = fs::read_dir(candidates_dir)
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .strip_suffix(".json")
                        .map(str::to_string)
                })
                .collect();
            stems.sort();
            let sampled = sample.is_subsample();
            let full_calls_before = self
                .batches
                .lock()
                .unwrap()
                .iter()
                .filter(|(_, s)| !s)
                .count();
            self.batches.lock().unwrap().push((stems.clone(), sampled));

            let baseline = if sampled || full_calls_before == 0 {
                self.baseline_first
            } else {
                self.baseline_after
            };
            let delta = if sampled {
                self.screen_delta
            } else {
                self.promote_delta
            };
            let mut map = BTreeMap::new();
            for stem in stems {
                let score = if stem == "baseline" {
                    baseline
                } else {
                    self.baseline_first + delta
                };
                map.insert(
                    stem,
                    ScoreResult {
                        score,
                        error: 1.0 - score,
                        complexity_penalty: 0.0,
                    },
                );
            }
            Ok(map)
        }
    }

    /// Config for the #113 probes: screen + promote, one pinned focus, and the
    /// reuse knobs under test.
    fn reuse_config(
        creature: PathBuf,
        training: PathBuf,
        out: PathBuf,
        interval: u64,
        epsilon: f64,
        max_experiments: u64,
    ) -> LamarckConfig {
        LamarckConfig {
            creature,
            training_data: training,
            timeout: Duration::from_secs(20),
            max_experiments: Some(max_experiments),
            candidates: 3,
            scale_candidate_quotas: false,
            min_improvement: 1e-6,
            seed: Some(7),
            scorer_path: PathBuf::from("rust_scorer"),
            output_dir: out,
            preserve_losers: false,
            stats_mode: crate::observations::StatsMode::Quick,
            quick_sample_records: 8,
            focus_neuron: Some("o1".into()),
            focus_policy: FocusPolicy::Random,
            focus_count: crate::config::DEFAULT_FOCUS_COUNT,
            compute_correlations: false,
            max_consecutive_scorer_failures: 3,
            phase0_parity: true,
            structural_only: false,
            screen_sample_rate: Some(0.1),
            screen_promote_threshold: 0.0,
            screen_promote_gate: PromoteGateMode::Absolute,
            screen_promote_sigma_k: DEFAULT_SCREEN_PROMOTE_SIGMA_K,
            baseline_reverify_interval: interval,
            baseline_drift_epsilon: Some(epsilon),
            grafts_path: None,
            graft_replay_budget: None,
            backprop_learning_rate: None,
            backprop_max_bias_adjustment_scale: None,
            analysis_memo_entries: crate::memo::DEFAULT_ANALYSIS_MEMO_ENTRIES,
            analysis_threads: crate::chunks::DEFAULT_ANALYSIS_THREADS,
            ..LamarckConfig::default()
        }
    }

    /// The saving itself: with a valid remembered score, promote calls carry
    /// candidates only — and the run still rejects them correctly.
    #[test]
    fn promote_calls_omit_the_baseline_when_a_remembered_score_is_valid() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let scorer = BaselineProbeScorer::rejecting();
        let config = reuse_config(
            creature_path,
            training,
            dir.path().join("out"),
            10,
            crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON,
            3,
        );
        let result = run_optimisation(&config, &scorer).unwrap();
        assert_eq!(
            result.acceptances, 0,
            "the probe promotes but never accepts"
        );

        let full = scorer.full_batches();
        assert!(
            full.len() >= 3,
            "expected Phase-0 + promote calls: {full:?}"
        );
        assert_eq!(full[0], vec!["baseline".to_string()], "Phase-0 scores it");
        for batch in &full[1..] {
            assert!(
                !batch.contains(&"baseline".to_string()),
                "a promote call still carried the incumbent: {batch:?}"
            );
            assert!(!batch.is_empty(), "the promote call scored nothing");
        }

        let records = experiment_records(&result.journal_path);
        assert!(!records.is_empty());
        for record in &records {
            assert_eq!(
                record.baseline_source,
                Some(BaselineSource::Remembered),
                "experiment {} did not journal the remembered baseline",
                record.experiment_number
            );
            // The journal still names the score the experiment was judged
            // against, so every existing reader stays correct.
            assert!((record.scores["baseline"] - 0.64).abs() < 1e-12);
        }
    }

    /// The pre-#113 default: every promote call carries the incumbent.
    #[test]
    fn the_default_run_still_pairs_every_promote_call_with_a_fresh_baseline() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let scorer = BaselineProbeScorer::rejecting();
        let config = reuse_config(
            creature_path,
            training,
            dir.path().join("out"),
            0,
            crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON,
            2,
        );
        let result = run_optimisation(&config, &scorer).unwrap();
        for batch in scorer.full_batches() {
            assert!(
                batch.contains(&"baseline".to_string()),
                "the default run dropped the paired baseline: {batch:?}"
            );
        }
        for record in experiment_records(&result.journal_path) {
            assert_eq!(record.baseline_source, Some(BaselineSource::Fresh));
        }
    }

    /// The guard the reuse removes, put back: a baseline that has moved beyond
    /// the epsilon by the time it is re-scored aborts the run.
    #[test]
    fn a_drifted_baseline_aborts_the_run() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let mut scorer = BaselineProbeScorer::rejecting();
        // Every full-corpus call after Phase-0 reports a moved incumbent — the
        // training data or the scorer changed under the run.
        scorer.baseline_after = 0.64 + 1e-3;
        let config = reuse_config(
            creature_path,
            training,
            dir.path().join("out"),
            // One reuse, then a fresh baseline: the re-verification.
            1,
            crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON,
            4,
        );
        let err = run_optimisation(&config, &scorer)
            .expect_err("a moved baseline must stop the run, not be scored against");
        assert!(err.contains("baseline drift"), "{err}");
        assert!(err.contains("--baseline-drift-epsilon"), "{err}");
    }

    /// The worst outcome this issue could cause, made impossible: a margin that
    /// exists only against the remembered score is withdrawn by the fresh pair.
    #[test]
    fn an_accept_whose_margin_needs_the_stale_baseline_is_withdrawn() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let mut scorer = BaselineProbeScorer::rejecting();
        // The candidate beats the remembered 0.64 by 2e-6 …
        scorer.promote_delta = 2e-6;
        // … but the incumbent is really worth 5e-6 more than that now, so the
        // freshly scored pair rejects it. The movement is inside this run's
        // documented epsilon, so it is a withdrawal, not an abort.
        scorer.baseline_after = 0.64 + 5e-6;
        let config = reuse_config(creature_path, training, dir.path().join("out"), 10, 1e-3, 1);
        let result = run_optimisation(&config, &scorer).unwrap();
        assert_eq!(
            result.acceptances, 0,
            "the stale margin must never reach best.json"
        );
        let records = experiment_records(&result.journal_path);
        let promoted = records
            .iter()
            .find(|r| r.baseline_source.is_some_and(|s| s.omitted_baseline()))
            .expect("an experiment promoted off the remembered baseline");
        assert!(!promoted.accepted);
        assert_eq!(
            promoted.baseline_source,
            Some(BaselineSource::RememberedVerified),
            "an accept off a remembered baseline is always verified"
        );
        // The verification call is the pair, scored together.
        let verify = scorer
            .full_batches()
            .into_iter()
            .find(|batch| batch.contains(&"winner".to_string()))
            .expect("the accept was verified against a freshly scored pair");
        assert!(verify.contains(&"baseline".to_string()), "{verify:?}");
    }

    /// The positive control: a real improver survives verification, is swapped
    /// in, and invalidates the remembered score for the new incumbent.
    #[test]
    fn a_real_improver_survives_verification_and_invalidates_the_remembered_score() {
        let dir = tempdir().unwrap();
        let (creature_path, training) = tiny_setup(dir.path());
        let mut scorer = BaselineProbeScorer::rejecting();
        scorer.promote_delta = 2e-5;
        let config = reuse_config(
            creature_path,
            training,
            dir.path().join("out"),
            10,
            crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON,
            2,
        );
        let result = run_optimisation(&config, &scorer).unwrap();
        assert!(
            result.acceptances >= 1,
            "a genuine improver must be accepted"
        );

        let records = experiment_records(&result.journal_path);
        let accepted = records
            .iter()
            .find(|r| r.accepted)
            .expect("an accepted experiment");
        assert_eq!(
            accepted.baseline_source,
            Some(BaselineSource::RememberedVerified)
        );
        assert!(accepted.improvement.is_some_and(|d| d > 1e-6));

        // The accept changed the incumbent, so the promote call after it can no
        // longer reuse the score — it carries the baseline again.
        let full = scorer.full_batches();
        let verify_at = full
            .iter()
            .position(|batch| batch.contains(&"winner".to_string()))
            .expect("the accept was verified");
        if let Some(next) = full.get(verify_at + 1) {
            assert!(
                next.contains(&"baseline".to_string()),
                "the promote call after an accept reused a score of the old incumbent: {next:?}"
            );
        }
    }
}
