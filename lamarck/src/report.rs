//! Benchmark / strategy economics reporting from `experiments.jsonl`.

use crate::baseline::BaselineSource;
use crate::candidates::{BatchLimit, CandidateProvenance, CandidateStrategy};
use crate::config::DEFAULT_MIN_IMPROVEMENT;
use crate::log;
use crate::mirror::{MirrorStats, pair_outcomes};
use crate::promote_gate::{PromoteGateReplay, PromoteGateReplayAccumulator};
use crate::run::{ExperimentRecord, JournalLine, RunConfigRecord, RunResult, StrategyPriorsRecord};
use crate::scorer_cost::{ScorerCallCost, ScorerCallCostAccumulator};
use crate::screen_calibration::{ScreenCalibration, ScreenCalibrationAccumulator};
use crate::screen_thresholds::{ScreenThresholdReplay, ScreenThresholdReplayAccumulator};
use crate::strategy_allocation::{
    DEFAULT_STRATEGY_EVIDENCE_DECAY, StrategyEvidence, StrategyLedger,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Aggregated strategy hit-rate row.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StrategyStats {
    /// Strategy name.
    pub strategy: String,
    /// Times this strategy appeared on an accepted winner provenance.
    ///
    /// A merged combo win counts once for *every* member strategy (issue #74),
    /// so the column sums to more than [`JournalReport::acceptances`] whenever
    /// combos win.
    pub wins: u64,
    /// Subset of [`Self::wins`] earned as a member of a merged combo winner.
    pub combo_wins: u64,
    /// Times this strategy appeared among candidates across all experiments.
    pub appearances_total: u64,
    /// Times this strategy appeared among candidates in accepted experiments.
    pub appearances_in_accepted: u64,
    /// `wins / appearances_total` (0 when no appearances).
    pub acceptance_rate: f64,
}

/// Phase-G graft-replay bucket (issue #74).
///
/// Graft replay runs before the experiment loop and accepts without any
/// candidate stem, so its outcomes are reported separately from experiment
/// acceptances rather than being dropped.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GraftReplayStats {
    /// Graft-replay phases recorded in the journal.
    pub replays: u64,
    /// Replays that improved the incumbent.
    pub accepts: u64,
    /// Grafts applied across accepting replays.
    pub grafts_applied: u64,
    /// Cumulative accepted score Δ from graft replay.
    pub cumulative_improvement: f64,
    /// Scorer batches that failed during replay.
    pub scorer_failures: u64,
    /// Replays that aborted with an error instead of completing.
    pub replay_errors: u64,
}

/// Per-focus hit / failure history.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FocusHistory {
    /// Focus neuron UUID.
    pub focus_neuron: String,
    /// Experiments that selected this focus.
    pub experiments: u64,
    /// Accepted improvements while focused here.
    pub accepts: u64,
    /// Cumulative accepted score Δ while focused here.
    pub cumulative_improvement: f64,
}

/// Aggregated focus-neuron analysis over a bucket of experiments (issue #70).
///
/// Averages are over the experiments in the bucket that carried `focusStats`.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FocusStatsAggregate {
    /// Experiments in this bucket carrying focus statistics.
    pub experiments: u64,
    /// Mean incoming-connection count of the focus neuron.
    pub mean_incoming_count: f64,
    /// Mean saturated-activation fraction.
    pub mean_saturation_fraction: f64,
    /// Mean near-zero ("dead") activation fraction.
    pub mean_near_zero_fraction: f64,
    /// Mean post-activation variance.
    pub mean_post_variance: f64,
    /// Mean absolute backprop blame over the experiments that recorded one.
    pub mean_abs_blame: Option<f64>,
    /// Experiment count per focus squash name.
    pub squash_counts: BTreeMap<String, u64>,
}

/// Focus-neuron aggregates split by experiment outcome (issue #70).
///
/// Comparing `accepted` against `rejected` is what answers the journal's
/// experimental questions 4 (are saturated/dead neurons good targets?) and 6
/// (does propagated blame predict a successful direction?).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FocusStatsSummary {
    /// Every experiment carrying focus statistics.
    pub all: FocusStatsAggregate,
    /// Experiments that accepted a candidate.
    pub accepted: FocusStatsAggregate,
    /// Experiments that accepted nothing.
    pub rejected: FocusStatsAggregate,
}

/// Streaming accumulator behind one [`CacheReport`] (issue #93).
///
/// Tracks whether the journal said anything about the cache at all, so a
/// pre-cache journal ends with no section rather than an empty one.
#[derive(Debug, Default)]
struct CacheAccumulator {
    header_seen: bool,
    enabled: bool,
    max_entries: Option<usize>,
    max_age_seconds: Option<u64>,
    tolerance_abs: Option<f64>,
    tolerance_rel: Option<f64>,
    max_bytes: Option<usize>,
    standdown_window: Option<usize>,
    standdown_margin: Option<f64>,
    experiments_with_cache: u64,
    proposals_examined: u64,
    cache_hits: u64,
    deduplicated: u64,
    backfilled: u64,
    batch_candidates: u64,
    final_cache_size: Option<usize>,
    peak_cache_size: Option<usize>,
    estimated_saved_ms: f64,
    experiment_spent_ms: f64,
    rebuild_ms: u128,
    stood_down_at_experiment: Option<u64>,
    stood_down_reason: Option<String>,
}

impl CacheAccumulator {
    /// Record the cache knobs the #71 run header declares.
    fn push_header(&mut self, config: &RunConfigRecord) {
        self.header_seen = true;
        self.enabled = config.failed_cache;
        self.max_entries = config.failed_cache_max_entries;
        self.max_age_seconds = config.failed_cache_max_age_seconds;
        self.tolerance_abs = config.failed_cache_tolerance_abs;
        self.tolerance_rel = config.failed_cache_tolerance_rel;
        self.max_bytes = config.failed_cache_max_bytes;
        self.standdown_window = config.failed_cache_stand_down_window;
        self.standdown_margin = config.failed_cache_stand_down_margin_ms;
    }

    /// Fold in one experiment's cache activity.
    ///
    /// An experiment with no `cacheSkipped` never consulted the cache — either
    /// the run had it off, or the #92 guardrail had already stood it down — so
    /// it contributes nothing but is still counted out of
    /// [`CacheReport::experiments_with_cache`].
    fn push_experiment(&mut self, record: &crate::run::ExperimentRecord) {
        self.rebuild_ms = self
            .rebuild_ms
            .saturating_add(record.cache_rebuild_ms.unwrap_or(0));

        let Some(hits) = record.cache_skipped else {
            return;
        };
        self.experiments_with_cache += 1;
        self.cache_hits += hits as u64;
        self.deduplicated += record.cache_deduplicated.unwrap_or(0) as u64;
        self.backfilled += record.cache_backfilled.unwrap_or(0) as u64;
        self.batch_candidates += record.candidates.len() as u64;
        // Proposals are not journalled directly, and do not need to be: the
        // filter examined everything it kept plus everything it rejected, and
        // `candidates[]` is the batch it kept.
        self.proposals_examined +=
            (record.candidates.len() + hits + record.cache_deduplicated.unwrap_or(0)) as u64;
        self.estimated_saved_ms += record.cache_saved_ms.unwrap_or(0.0);
        self.experiment_spent_ms += record.cache_spent_ms.unwrap_or_else(|| {
            // A journal from before #92 priced nothing, but still recorded
            // the timings the price is made of.
            (record.cache_lookup_ms.unwrap_or(0) + record.cache_maintenance_ms.unwrap_or(0)) as f64
        });
        if let Some(size) = record.cache_size {
            self.final_cache_size = Some(size);
            self.peak_cache_size = Some(self.peak_cache_size.map_or(size, |peak| peak.max(size)));
        }
    }

    /// Record a #92 stand-down journal line.
    fn push_stand_down(&mut self, record: &crate::run::CacheStandDownRecord) {
        self.stood_down_at_experiment = Some(record.experiment_number);
        self.stood_down_reason = Some(record.message.clone());
    }

    /// The finished section, or `None` when the journal says nothing about a
    /// cache at all.
    fn finish(self) -> Option<CacheReport> {
        let mentioned = self.enabled
            || self.experiments_with_cache > 0
            || self.stood_down_at_experiment.is_some();
        if !mentioned {
            return None;
        }
        let spent_ms = self.experiment_spent_ms + self.rebuild_ms as f64;
        let hit_rate = if self.proposals_examined > 0 {
            self.cache_hits as f64 / self.proposals_examined as f64
        } else {
            0.0
        };
        Some(CacheReport {
            enabled: self.enabled,
            max_entries: self.max_entries,
            max_age_seconds: self.max_age_seconds,
            tolerance_abs: self.tolerance_abs,
            tolerance_rel: self.tolerance_rel,
            max_bytes: self.max_bytes,
            standdown_window: self.standdown_window,
            standdown_margin: self.standdown_margin,
            experiments_with_cache: self.experiments_with_cache,
            proposals_examined: self.proposals_examined,
            cache_hits: self.cache_hits,
            deduplicated: self.deduplicated,
            backfilled: self.backfilled,
            batch_candidates: self.batch_candidates,
            hit_rate,
            final_cache_size: self.final_cache_size,
            peak_cache_size: self.peak_cache_size,
            estimated_saved_ms: self.estimated_saved_ms,
            spent_ms,
            rebuild_ms: self.rebuild_ms,
            net_ms: self.estimated_saved_ms - spent_ms,
            stood_down_at_experiment: self.stood_down_at_experiment,
            stood_down_reason: self.stood_down_reason,
        })
    }
}

/// Streaming accumulator behind one [`FocusStatsAggregate`].
#[derive(Debug, Default)]
struct FocusStatsAccumulator {
    experiments: u64,
    incoming_count: f64,
    saturation_fraction: f64,
    near_zero_fraction: f64,
    post_variance: f64,
    abs_blame: f64,
    blame_records: u64,
    squash_counts: BTreeMap<String, u64>,
}

impl FocusStatsAccumulator {
    fn push(&mut self, stats: &crate::focus::FocusNeuronStats) {
        self.experiments += 1;
        self.incoming_count += stats.incoming_count as f64;
        self.saturation_fraction += stats.saturation_fraction;
        self.near_zero_fraction += stats.near_zero_fraction;
        self.post_variance += stats.post_variance;
        if let Some(blame) = stats.mean_abs_blame.or(stats.mean_blame.map(f64::abs)) {
            self.abs_blame += blame;
            self.blame_records += 1;
        }
        let squash = stats.squash.clone().unwrap_or_else(|| "unknown".into());
        *self.squash_counts.entry(squash).or_default() += 1;
    }

    fn finish(self) -> FocusStatsAggregate {
        let n = self.experiments as f64;
        let mean = |total: f64| if self.experiments > 0 { total / n } else { 0.0 };
        FocusStatsAggregate {
            experiments: self.experiments,
            mean_incoming_count: mean(self.incoming_count),
            mean_saturation_fraction: mean(self.saturation_fraction),
            mean_near_zero_fraction: mean(self.near_zero_fraction),
            mean_post_variance: mean(self.post_variance),
            mean_abs_blame: (self.blame_records > 0)
                .then_some(self.abs_blame / self.blame_records as f64),
            squash_counts: self.squash_counts,
        }
    }
}

/// One point on the improvement-vs-fitness series.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ImprovementPoint {
    /// Experiment number.
    pub experiment_number: u64,
    /// Incumbent baseline score at experiment start.
    pub baseline_score: f64,
    /// Absolute improvement when accepted.
    pub improvement: Option<f64>,
    /// Whether a candidate was accepted.
    pub accepted: bool,
}

/// Failed-candidate cache economics for one run journal (issue #93).
///
/// #69's go/no-go is decided from journals, so this states what the cache cost
/// against what it saved, without needing the run that produced it.
///
/// # Attribution
///
/// Three mechanisms keep a proposal out of a scorer batch, and this section
/// credits the cache with exactly one of them:
///
/// * [`Self::cache_hits`] — the cache recognised a known-failed candidate.
///   This, and only this, is the cache's saving.
/// * [`Self::deduplicated`] — the generator proposed the same mutation twice in
///   one batch and the filter dropped the repeat. Real avoided work, reported
///   separately so it cannot inflate the cache's account.
/// * Generation-time gating, such as `backprop` declining to propose on a focus
///   with no accumulated blame (issue #83). Those candidates never become
///   proposals, so they are absent from [`Self::proposals_examined`] entirely
///   and cannot be double-counted here. What they do change is batch size,
///   which is why [`Self::batch_candidates`] is reported rather than assumed
///   to be `--candidates`.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CacheReport {
    /// Whether the run header says the cache was on.
    ///
    /// `false` with cache activity present means the journal is inconsistent;
    /// `false` with no activity is simply a cache-off arm.
    pub enabled: bool,
    /// Size cap in force, from the run header.
    pub max_entries: Option<usize>,
    /// Age bound in seconds, from the run header.
    pub max_age_seconds: Option<u64>,
    /// Near-duplicate absolute tolerance, from the run header.
    pub tolerance_abs: Option<f64>,
    /// Near-duplicate relative tolerance, from the run header.
    pub tolerance_rel: Option<f64>,
    /// Resident byte ceiling, from the run header (issue #92).
    pub max_bytes: Option<usize>,
    /// Stand-down window in experiments, from the run header (issue #92).
    pub standdown_window: Option<usize>,
    /// Stand-down margin, from the run header (issue #92).
    pub standdown_margin: Option<f64>,
    /// Experiments that ran with the cache in service.
    ///
    /// Below the run's experiment count when the cache stood down mid-run.
    pub experiments_with_cache: u64,
    /// Proposals the filter examined, kept and rejected alike.
    pub proposals_examined: u64,
    /// Proposals rejected because the cache knew they fail.
    pub cache_hits: u64,
    /// Proposals dropped as near-duplicates within one batch.
    pub deduplicated: u64,
    /// Replacement proposals accepted to refill a batch.
    pub backfilled: u64,
    /// Candidates that reached a scorer batch across cache-on experiments.
    pub batch_candidates: u64,
    /// `cache_hits / proposals_examined`, `0.0` when nothing was examined.
    pub hit_rate: f64,
    /// Live cache entries after the last cache-on experiment.
    pub final_cache_size: Option<usize>,
    /// Largest live entry count seen across the run.
    pub peak_cache_size: Option<usize>,
    /// Estimated scorer milliseconds the cache's hits avoided.
    ///
    /// Summed from the per-experiment `cacheSavedMs` the run itself computed;
    /// see [`crate::failed_cache::economics`] for the estimator and its
    /// deliberate conservatism.
    pub estimated_saved_ms: f64,
    /// Milliseconds the cache cost: lookups, maintenance and the one-off
    /// startup rebuild.
    pub spent_ms: f64,
    /// Milliseconds of that spend attributable to the startup rebuild.
    pub rebuild_ms: u128,
    /// [`Self::estimated_saved_ms`] less [`Self::spent_ms`]; negative means the
    /// cache lost the run time.
    pub net_ms: f64,
    /// Experiment number at which the #92 guardrail stood the cache down.
    pub stood_down_at_experiment: Option<u64>,
    /// Why the guardrail fired.
    pub stood_down_reason: Option<String>,
}

/// What one strategy was allocated, tried, earned and cost (issue #218).
///
/// Counts and sums are the journal's own totals — undecayed, so the row says
/// what happened. `estimated_value` is the decayed value the adaptive allocator
/// would hold at the end of the journal, computed by replaying the same records
/// through the same ledger the run used, so a report never disagrees with the
/// allocation it is describing.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StrategyAllocationRow {
    /// Strategy label.
    pub strategy: String,
    /// Candidate slots allocated to it across the journal (`0` under the fixed
    /// allocation, which allocates no slots).
    pub allocated_slots: u64,
    /// Candidates it contributed to a scored batch.
    pub trials: u64,
    /// Candidates that converted from screen to a full-corpus promote.
    pub promotions: u64,
    /// Accepted full-corpus improvements credited to it.
    pub accepts: u64,
    /// Accepted full-corpus score Δ credited to it.
    pub score_gain: f64,
    /// Scorer milliseconds its candidates caused.
    pub cost_ms: f64,
    /// Decayed reward units per scorer second at the end of the journal.
    pub estimated_value: f64,
    /// Trials this arm inherited from persisted priors (issue #221).
    ///
    /// Counted apart from [`Self::trials`], which is what the journal's own
    /// experiments measured, so prior-driven standing is never read as fresh
    /// evidence. `0` on a cold-start journal.
    pub prior_trials: f64,
    /// Share of the arm's **decayed** trials still coming from the prior.
    ///
    /// Falls as the run measures its own evidence, so it says how much of the
    /// allocator's current opinion the run inherited rather than earned.
    pub prior_share: f64,
}

/// The operator priors a run opened with (issue #221).
///
/// Present only when the journal carries a `strategyPriors` line — a
/// cold-start journal reports `None` rather than a prior of zero confidence,
/// because "started cold" and "seeded nothing" are different runs.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StrategyPriorsReport {
    /// Prior format version that was read; `None` when nothing was read.
    pub format_version: Option<String>,
    /// Age of the priors when they were read, in hours.
    pub age_hours: f64,
    /// Confidence applied to the persisted evidence.
    pub confidence: f64,
    /// Age factor behind [`Self::confidence`].
    pub age_confidence: f64,
    /// Corpus-fingerprint factor behind [`Self::confidence`].
    pub corpus_confidence: f64,
    /// Source-creature factor behind [`Self::confidence`].
    pub source_confidence: f64,
    /// Trials seeded across every arm, after confidence and capping.
    pub seeded_trials: f64,
    /// Arms seeded.
    pub seeded_arms: usize,
    /// Arm labels in the file this build does not recognise, and therefore
    /// could not seed — reported rather than dropped, because a shortfall with
    /// no signal reads as a prior that simply had less to give.
    pub unknown_arms: Vec<String>,
    /// Why nothing was seeded, when a file was present but unusable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rejected: Option<String>,
}

/// Strategy-allocation economics for one run journal (issue #218).
///
/// Reported for every journal, not just an adaptive one: the fixed arm of the
/// A/B has to be priced on the same numbers as the adaptive arm, and the
/// per-strategy return is measurable either way.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StrategyAllocationReport {
    /// Allocation mode from the run header (`fixed` / `adaptive`).
    pub mode: Option<String>,
    /// Exploration floor from the run header; `None` under fixed allocation.
    pub exploration_floor: Option<f64>,
    /// Evidence decay from the run header, recorded under both modes; `None`
    /// only for a journal written before the knob existed.
    pub evidence_decay: Option<f64>,
    /// Experiments that recorded an adaptive allocation.
    pub allocated_experiments: u64,
    /// Operator-prior mode from the run header (`off` / `seed`, issue #221).
    pub priors_mode: Option<String>,
    /// What the run inherited from persisted priors; `None` on a cold start.
    pub priors: Option<StrategyPriorsReport>,
    /// One row per strategy, in label order.
    pub strategies: Vec<StrategyAllocationRow>,
}

/// Streaming accumulator behind one [`StrategyAllocationReport`] (issue #218).
#[derive(Debug, Default)]
struct StrategyAllocationAccumulator {
    mode: Option<String>,
    exploration_floor: Option<f64>,
    evidence_decay: Option<f64>,
    min_improvement: Option<f64>,
    allocated_experiments: u64,
    allocated_slots: BTreeMap<String, u64>,
    ledgers: Option<(StrategyLedger, StrategyLedger)>,
    priors_mode: Option<String>,
    priors: Option<StrategyPriorsReport>,
    priors_seeded: BTreeMap<CandidateStrategy, StrategyEvidence>,
}

impl StrategyAllocationAccumulator {
    fn push_header(&mut self, config: &RunConfigRecord) {
        self.mode = config.strategy_allocation.clone();
        self.exploration_floor = config.strategy_exploration_floor;
        self.evidence_decay = config.strategy_evidence_decay;
        self.min_improvement = Some(config.min_improvement);
        self.priors_mode = config.strategy_priors.clone();
    }

    /// Replay the priors line: seed both ledgers exactly as the run did (#221).
    ///
    /// The evidence in the record is what was *applied* — already discounted
    /// and capped — so the report inherits the run's arithmetic rather than
    /// re-deriving it from a confidence it would have to guess.
    fn push_priors(&mut self, record: &StrategyPriorsRecord) {
        let mut seeded: BTreeMap<CandidateStrategy, StrategyEvidence> = BTreeMap::new();
        let mut unknown_arms = record.unknown_arms.clone();
        for (label, evidence) in &record.seeded {
            match CandidateStrategy::parse(label) {
                Some(strategy) => *seeded.entry(strategy).or_default() = *evidence,
                // The run journalled an arm this build cannot name. Saying so
                // is the whole point of the field: a silently smaller replay
                // would look like a prior that had less to give.
                None => unknown_arms.push(label.clone()),
            }
        }
        unknown_arms.sort();
        unknown_arms.dedup();
        // Only the decayed ledger is seeded. It is the one the allocator drew
        // on, so it must carry the prior; the totals ledger is what the row's
        // trials / accepts / gain / cost are read from, and those columns
        // report what this journal's experiments measured — never what the run
        // inherited, which has its own `priorTrials` column.
        self.priors_seeded = seeded.clone();
        let (_totals, decayed) = self.ledgers();
        decayed.seed_priors(&seeded);
        self.priors = Some(StrategyPriorsReport {
            format_version: record.format_version.clone(),
            unknown_arms,
            age_hours: record.confidence.age_hours,
            confidence: record.confidence.confidence,
            age_confidence: record.confidence.age,
            corpus_confidence: record.confidence.corpus,
            source_confidence: record.confidence.source,
            seeded_trials: seeded.values().map(|evidence| evidence.trials).sum(),
            seeded_arms: seeded.len(),
            rejected: record.rejected.clone(),
        });
    }

    /// Totals and decayed ledgers, built on first use from the header's knobs.
    ///
    /// A journal with no header — or one written before the knobs existed —
    /// falls back to the documented defaults, which is what its run used.
    fn ledgers(&mut self) -> &mut (StrategyLedger, StrategyLedger) {
        let min_improvement = self.min_improvement.unwrap_or(DEFAULT_MIN_IMPROVEMENT);
        let decay = self
            .evidence_decay
            .unwrap_or(DEFAULT_STRATEGY_EVIDENCE_DECAY);
        self.ledgers.get_or_insert_with(|| {
            (
                StrategyLedger::totals(min_improvement),
                StrategyLedger::new(decay, min_improvement),
            )
        })
    }

    fn push_experiment(&mut self, record: &ExperimentRecord) {
        if let Some(allocation) = &record.strategy_allocation {
            self.allocated_experiments += 1;
            for (strategy, slots) in &allocation.slots {
                *self.allocated_slots.entry(strategy.clone()).or_default() += *slots as u64;
            }
        }
        let (totals, decayed) = self.ledgers();
        totals.observe(record);
        decayed.observe(record);
    }

    fn finish(self) -> StrategyAllocationReport {
        let mut strategies = Vec::new();
        if let Some((totals, decayed)) = &self.ledgers {
            let mut labels: BTreeSet<String> = totals
                .strategies()
                .map(|strategy| strategy.label().to_string())
                .collect();
            labels.extend(self.allocated_slots.keys().cloned());
            for strategy in totals.strategies() {
                let evidence = totals.evidence(strategy);
                labels.remove(strategy.label());
                strategies.push(StrategyAllocationRow {
                    strategy: strategy.label().to_string(),
                    allocated_slots: self
                        .allocated_slots
                        .get(strategy.label())
                        .copied()
                        .unwrap_or(0),
                    trials: evidence.trials.round() as u64,
                    promotions: evidence.promotions.round() as u64,
                    accepts: evidence.accepts.round() as u64,
                    score_gain: evidence.score_gain,
                    cost_ms: evidence.cost_ms,
                    estimated_value: decayed.value(strategy),
                    prior_trials: self
                        .priors_seeded
                        .get(&strategy)
                        .map(|evidence| evidence.trials)
                        .unwrap_or(0.0),
                    prior_share: decayed.prior_share(strategy),
                });
            }
            // A strategy that was allocated slots but proposed nothing is still
            // reported: an arm funded and silent is exactly what a reader of
            // an adaptive journal needs to see.
            for strategy in labels {
                strategies.push(StrategyAllocationRow {
                    allocated_slots: self.allocated_slots.get(&strategy).copied().unwrap_or(0),
                    strategy,
                    ..StrategyAllocationRow::default()
                });
            }
            strategies.sort_by(|a, b| a.strategy.cmp(&b.strategy));
        }
        StrategyAllocationReport {
            mode: self.mode,
            exploration_floor: self.exploration_floor,
            evidence_decay: self.evidence_decay,
            allocated_experiments: self.allocated_experiments,
            priors_mode: self.priors_mode,
            priors: self.priors,
            strategies,
        }
    }
}

/// Summary report for a Lamarck run journal.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct JournalReport {
    /// Experiments attempted.
    pub experiments: u64,
    /// Accepted improvements.
    pub acceptances: u64,
    /// Scorer batch failures recorded in the journal.
    pub scorer_failures: u64,
    /// Opening incumbent score, anchored on a **full-corpus** baseline (#84).
    ///
    /// This is the `scores.baseline` of the first experiment that actually
    /// promoted to full-corpus scoring — the same number Phase-0 measured when
    /// it ran, because the incumbent cannot change before the first acceptance.
    /// It is `None` until such an experiment exists: an experiment whose
    /// candidate batch screened empty only ever recorded a subsample baseline,
    /// which is not comparable with an authoritative score.
    pub opening_baseline_score: Option<f64>,
    /// Time to first acceptance (sum of analysis+scorer ms until first accept).
    pub time_to_first_acceptance_ms: Option<u128>,
    /// Total analysis milliseconds.
    pub total_analysis_ms: u128,
    /// Total scorer milliseconds.
    pub total_scorer_ms: u128,
    /// Wall duration from first→last `timestampUnix` when available (ms).
    pub wall_duration_ms: Option<u128>,
    /// Promote-phase candidates scored (excludes baseline stems; excludes failures).
    pub candidates_scored: u64,
    /// Screen-phase candidate stems counted when `screenScores` present.
    pub screen_candidates_scored: u64,
    /// Promote candidates scored per minute of scorer wall time.
    pub candidates_per_scorer_minute: f64,
    /// Screen + promote candidate stems per minute of scorer wall time.
    pub candidates_per_screen_minute: f64,
    /// Promote candidates per wall-clock minute (when timestamps span > 0).
    pub candidates_per_wall_minute: Option<f64>,
    /// Analysis share of (analysis+scorer) time.
    pub analysis_time_fraction: f64,
    /// Absolute improvement from [`Self::opening_baseline_score`] to the last
    /// accepted score; `None` until both anchors are full-corpus scores (#84).
    pub total_score_improvement: Option<f64>,
    /// Relative improvement `total / opening` when opening > 0.
    pub relative_score_improvement: Option<f64>,
    /// #69's gate metric: full-corpus score improvement per wall-clock hour.
    ///
    /// `None` whenever the journal cannot support it — no full-corpus anchor
    /// (issue #84), or no wall-clock span between the first and last
    /// experiment. A cache-on and a cache-off journal are compared on this
    /// number, so reporting `0.0` for "unknown" would decide the go/no-go on a
    /// value nobody measured.
    pub score_improvement_per_wall_hour: Option<f64>,
    /// Mean experiment duration (analysis+scorer ms).
    pub mean_experiment_ms: f64,
    /// Projected batches completable in a 45-minute budget from mean duration.
    pub projected_batches_per_45_min: f64,
    /// Focus neurons seen (uuid → experiment count).
    pub focus_counts: BTreeMap<String, u64>,
    /// Focus hit/failure history.
    pub focus_history: Vec<FocusHistory>,
    /// Focus structure / statistics / blame aggregates, split by outcome.
    ///
    /// `None` when no experiment in the journal recorded `focusStats`.
    pub focus_stats: Option<FocusStatsSummary>,
    /// Improvement-vs-fitness series (one point per experiment).
    pub improvement_series: Vec<ImprovementPoint>,
    /// Per-strategy win / appearance / acceptance-rate rows.
    pub strategies: Vec<StrategyStats>,
    /// Sum of `combosScored` across experiments (combo batch size for #63 tuning).
    pub combos_scored_total: u64,
    /// Sum of `combosDampened` across experiments.
    pub combos_dampened_total: u64,
    /// Acceptances whose winner was a multi-member combo.
    pub combo_acceptances: u64,
    /// Combo acceptances that also recorded a non-empty `comboDampen`.
    pub combo_acceptances_with_dampen: u64,
    /// Combo acceptances whose members could not be attributed to a strategy.
    ///
    /// A journal written before `comboMemberIndices` existed (issue #74) names
    /// only the merged `combo-NNN-kM` stem, so its members are unknowable.
    pub combo_acceptances_unattributed: u64,
    /// Phase-G graft-replay bucket; `None` when the journal has no replay line.
    pub graft_replay: Option<GraftReplayStats>,
    /// Cross-experiment analysis-memo economics (issue #106).
    pub analysis_memo: AnalysisMemoStats,
    /// Achieved candidate batch size per experiment (issue #108).
    pub candidate_batch: CandidateBatchStats,
    /// How well the 5% screen predicted the full-corpus score (issue #110).
    pub screen_calibration: ScreenCalibration,
    /// Promote-call baseline economics (issue #113).
    ///
    /// How many promote calls reused the run's remembered full-corpus baseline
    /// instead of re-scoring the incumbent, what that saved in creature-scores,
    /// and how many accepts were re-decided against a freshly scored pair.
    pub baseline_reuse: BaselineReuseStats,
    /// Fixed vs marginal scorer cost per call, fitted per phase (issue #112).
    ///
    /// The intercept of call time against creature count is what a persistent
    /// scoring session could save; the slope is what it could not. Fitted from
    /// the journal's own `scorerCalls`, so any run reproduces the measurement.
    pub scorer_call_cost: ScorerCallCost,
    /// What mirrored (antithetic) sampling bought (issue #203).
    ///
    /// `mirrorWinRate` is the number the feature is judged on: the share of
    /// pairs whose `−δ` twin improved on a batch where the `+δ` proposal did
    /// not — improvement that an unmirrored run would have had to draw
    /// independently, later, if at all. A journal from a run with
    /// `--no-mirrored-sampling`, or one written before the field existed,
    /// reports zeros: it scored no pairs, which is exactly what zero means.
    pub mirror: MirrorStats,
    /// What bounded local follow-up search bought (issue #219).
    ///
    /// The A/B this feature is judged on: score gain per wall hour for the
    /// follow-up probes against the ordinary candidates they ran beside. A
    /// journal from a run with `--followup-candidates 0`, or one written before
    /// the field existed, reports the whole batch as ordinary and no follow-up
    /// rate at all — it ran no probes, which is what that means.
    pub follow_up: FollowUpStats,
    /// What focus-neighbourhood expansion bought (issue #222).
    ///
    /// The A/B this feature is judged on: wins and score gain per wall hour for
    /// the candidates aimed at adjacent structure against the isolated-focus
    /// candidates they ran beside, plus where the follow-on wins of an expanded
    /// experiment actually landed. A journal from a run with
    /// `--focus-neighbourhood-neurons 0`, or one written before the field
    /// existed, reports the whole batch as isolated and no neighbourhood rate at
    /// all — it derived no region, which is what that means.
    pub neighbourhood: NeighbourhoodStats,
    /// Failed-candidate cache economics (issue #93). `None` on a cache-off journal.
    pub cache: Option<CacheReport>,
    /// Per-strategy allocation, return and cost (issue #218).
    ///
    /// What each strategy was allocated, tried, accepted, gained and cost, plus
    /// the decayed value the adaptive allocator would put on it now. Reported
    /// for a fixed-allocation journal too, so the A/B arms are read off the
    /// same numbers.
    pub strategy_allocation: StrategyAllocationReport,
    /// What per-strategy screen calibration would have done to this journal
    /// (issue #220).
    ///
    /// Replayed offline from the journal's own `screenScores`, so the shared
    /// gate the run applied and the calibrated thresholds it did not are priced
    /// on the same experiments: full-corpus calls avoided, accepts kept and
    /// dropped, and what that does to score improvement per wall hour.
    pub screen_threshold_replay: ScreenThresholdReplay,
    /// What the noise-aware promote gate would have done to this journal (#111).
    ///
    /// Replayed offline from the journal's own `screenScores`, at the default
    /// σ̂ multiplier, so a gate change can be priced — and its effect on the
    /// accepts that were actually earned checked — without any box time.
    pub promote_gate_replay: PromoteGateReplay,
}

/// What local follow-up bursts bought against ordinary trials (issue #219).
///
/// The two arms are priced the same way. Every candidate an experiment scored
/// is either a follow-up probe (its provenance names the parent winner) or an
/// ordinary proposal, and the experiment's measured work — analysis plus scorer
/// milliseconds — is apportioned between them **pro rata by candidate count**.
/// Scorer time is the dominant, per-creature cost. The shared per-experiment
/// analysis is split the same way, which charges probes for a scan they did not
/// cause — deliberately conservative *against* the burst, so a follow-up arm
/// that still wins on [`Self::followup_gain_per_wall_hour`] has not been
/// flattered by the accounting. What the pair prices is each arm's return per
/// unit of measured work; the whole-run question — whether a follow-up run
/// beats one that simply started the next ordinary experiment — is the on/off
/// `--followup-candidates` pair compared on `scoreImprovementPerWallHour`.
///
/// An accept is credited to an arm only when **every** member of the winner
/// came from it. A combo that merged a follow-up probe with an ordinary
/// proposal counts in [`Self::mixed_accepts`] and its improvement is credited
/// to neither: attributing it to one arm would over-claim for a win the other
/// arm helped earn.
#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FollowUpStats {
    /// Accepted wins that emitted a burst, counted once each.
    ///
    /// A burst spanning several experiments is one win, so this is *not* the
    /// number of journal lines carrying a `followUp` record — that is
    /// [`Self::burst_experiments`].
    pub bursts: u64,
    /// Experiments a burst contributed candidates to.
    pub burst_experiments: u64,
    /// Follow-up probes scored across the journal.
    pub followup_candidates: u64,
    /// Ordinary candidates scored across the journal.
    pub ordinary_candidates: u64,
    /// Accepts every member of which was a follow-up probe.
    pub followup_accepts: u64,
    /// Accepts every member of which was an ordinary candidate.
    pub ordinary_accepts: u64,
    /// Accepts whose members span both arms; credited to neither.
    pub mixed_accepts: u64,
    /// Accepts whose members could not be resolved (a pre-#74 journal).
    pub unattributed_accepts: u64,
    /// Score improvement earned by follow-up-only accepts.
    pub followup_improvement: f64,
    /// Score improvement earned by ordinary-only accepts.
    pub ordinary_improvement: f64,
    /// Milliseconds apportioned to follow-up probes.
    pub followup_ms: f64,
    /// Milliseconds apportioned to ordinary candidates.
    pub ordinary_ms: f64,
    /// Follow-up improvement per wall hour of the time it was apportioned.
    ///
    /// `None` when the arm was never exercised — reporting `0.0` for "not
    /// measured" would read as a measured failure.
    pub followup_gain_per_wall_hour: Option<f64>,
    /// Ordinary improvement per wall hour of the time it was apportioned.
    pub ordinary_gain_per_wall_hour: Option<f64>,
}

impl FollowUpStats {
    /// Fold one experiment in.
    ///
    /// `parents` carries the wins already counted, so a burst spread over
    /// several experiments is one burst rather than one per experiment.
    fn push(
        &mut self,
        record: &crate::run::ExperimentRecord,
        parents: &mut std::collections::BTreeSet<(u64, String)>,
    ) {
        if let Some(burst) = &record.follow_up {
            self.burst_experiments += 1;
            if parents.insert((burst.parent_experiment, burst.parent_winner.clone())) {
                self.bursts += 1;
            }
        }
        let followups = record
            .candidates
            .iter()
            .filter(|prov| prov.follow_up.is_some())
            .count() as u64;
        let ordinary = record.candidates.len() as u64 - followups;
        self.followup_candidates += followups;
        self.ordinary_candidates += ordinary;

        // Apportion the experiment's measured work by candidate count.
        let total = (followups + ordinary) as f64;
        if total > 0.0 {
            let work = (record.analysis_ms + record.scorer_ms) as f64;
            self.followup_ms += work * followups as f64 / total;
            self.ordinary_ms += work * ordinary as f64 / total;
        }

        if !record.accepted {
            return;
        }
        let members = winner_member_indices(record);
        let resolved: Vec<bool> = members
            .iter()
            .filter_map(|idx| record.candidates.get(*idx))
            .map(|prov| prov.follow_up.is_some())
            .collect();
        if resolved.len() != members.len() || resolved.is_empty() {
            self.unattributed_accepts += 1;
            return;
        }
        let improvement = record.improvement.unwrap_or(0.0);
        if resolved.iter().all(|is_followup| *is_followup) {
            self.followup_accepts += 1;
            self.followup_improvement += improvement;
        } else if resolved.iter().all(|is_followup| !*is_followup) {
            self.ordinary_accepts += 1;
            self.ordinary_improvement += improvement;
        } else {
            self.mixed_accepts += 1;
        }
    }

    /// Rates, once every experiment has been folded in.
    fn finish(mut self) -> Self {
        self.followup_gain_per_wall_hour = gain_per_wall_hour(
            self.followup_improvement,
            self.followup_ms,
            self.followup_candidates,
        );
        self.ordinary_gain_per_wall_hour = gain_per_wall_hour(
            self.ordinary_improvement,
            self.ordinary_ms,
            self.ordinary_candidates,
        );
        self
    }
}

/// Score improvement per wall hour, or `None` when the arm was never run.
fn gain_per_wall_hour(improvement: f64, ms: f64, candidates: u64) -> Option<f64> {
    per_wall_hour(improvement, ms, candidates)
}

/// Accepts per wall hour, or `None` when the arm was never run.
fn wins_per_wall_hour(accepts: u64, ms: f64, candidates: u64) -> Option<f64> {
    per_wall_hour(accepts as f64, ms, candidates)
}

/// `value` per wall hour of `ms`, or `None` when the arm was never run.
///
/// An arm that scored no candidate, or that was apportioned no measurable time,
/// has no rate at all — `0.0` would read as a measured failure rather than as
/// the absence of a measurement.
fn per_wall_hour(value: f64, ms: f64, candidates: u64) -> Option<f64> {
    if candidates == 0 || ms <= 0.0 {
        return None;
    }
    Some(value / (ms / 3_600_000.0))
}

/// What focus-neighbourhood expansion bought against isolated focuses (#222).
///
/// The two arms are priced exactly as the #219 pair is. Every candidate an
/// experiment scored falls in one of three buckets: a **neighbourhood** trial —
/// its provenance names an adjacent member of a derived region — an **isolated**
/// one — aimed at the root focus itself, at another drawn focus, or proposed in
/// an unexpanded experiment — or a follow-up probe (issue #219), which belongs
/// to that feature's own arm and is held in [`Self::excluded_candidates`] rather
/// than folded into either of these. Leaving probes in would let the #219 burst
/// decide this A/B. The experiment's measured work, analysis plus scorer
/// milliseconds, is apportioned across all three pro rata by candidate count,
/// and only the two arms' shares are priced. That charges the neighbourhood arm
/// for a share of the creature-wide analysis it did not cause, which is
/// deliberately conservative *against* expansion: an arm that still wins on
/// [`Self::neighbourhood_wins_per_wall_hour`] has not been flattered by the
/// accounting.
///
/// An accept is credited to an arm only when **every** member of the winner came
/// from it; a combo spanning both counts in [`Self::mixed_accepts`], one whose
/// members include a follow-up probe in [`Self::excluded_accepts`], and neither
/// contributes improvement to an arm. [`Self::root_accepts`] and
/// [`Self::adjacent_accepts`] answer the separate question the expansion was
/// built to ask: within the experiments that expanded, did the follow-on wins
/// land on the original focus or on the adjacent structure? Both require every
/// winning member to carry the region link that says so, so a probe — or a
/// candidate from another drawn focus — is counted in neither rather than
/// assumed to be the root's.
#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NeighbourhoodStats {
    /// Experiments that derived a region.
    pub expansions: u64,
    /// Distinct root focuses that expanded — the anti-monopoly reading.
    ///
    /// One root against many expansions is a run pinned to one region; the
    /// allowance in [`crate::neighbourhood::NeighbourhoodLedger`] is what stops
    /// that, and this is where it is checked.
    pub roots: u64,
    /// Adjacent members summed across expansions.
    pub members: u64,
    /// Candidates aimed at adjacent structure.
    pub neighbourhood_candidates: u64,
    /// Candidates aimed at an isolated focus (the root's own included).
    pub isolated_candidates: u64,
    /// Follow-up probes (issue #219), priced in neither arm.
    pub excluded_candidates: u64,
    /// Accepts every member of which targeted adjacent structure.
    pub neighbourhood_accepts: u64,
    /// Accepts every member of which targeted an isolated focus.
    pub isolated_accepts: u64,
    /// Accepts whose members span both arms; credited to neither.
    pub mixed_accepts: u64,
    /// Accepts whose members include a follow-up probe; credited to neither.
    pub excluded_accepts: u64,
    /// Accepts whose members could not be resolved (a pre-#74 journal).
    pub unattributed_accepts: u64,
    /// Accepts in an **expanded** experiment that landed on the root focus.
    pub root_accepts: u64,
    /// Accepts in an **expanded** experiment that landed on adjacent structure.
    pub adjacent_accepts: u64,
    /// Score improvement earned by neighbourhood-only accepts.
    pub neighbourhood_improvement: f64,
    /// Score improvement earned by isolated-only accepts.
    pub isolated_improvement: f64,
    /// Milliseconds apportioned to neighbourhood candidates.
    pub neighbourhood_ms: f64,
    /// Milliseconds apportioned to isolated candidates.
    pub isolated_ms: f64,
    /// Milliseconds apportioned to follow-up probes, priced in neither arm.
    pub excluded_ms: f64,
    /// Neighbourhood accepts per wall hour of the time it was apportioned.
    ///
    /// `None` when the arm was never exercised — reporting `0.0` for "not
    /// measured" would read as a measured failure.
    pub neighbourhood_wins_per_wall_hour: Option<f64>,
    /// Isolated accepts per wall hour of the time it was apportioned.
    pub isolated_wins_per_wall_hour: Option<f64>,
    /// Neighbourhood improvement per wall hour of its apportioned time.
    pub neighbourhood_gain_per_wall_hour: Option<f64>,
    /// Isolated improvement per wall hour of its apportioned time.
    pub isolated_gain_per_wall_hour: Option<f64>,
}

impl NeighbourhoodStats {
    /// Fold one experiment in.
    ///
    /// `roots` carries the root focuses already counted, so the distinct-root
    /// tally survives a root expanding across several experiments.
    fn push(
        &mut self,
        record: &crate::run::ExperimentRecord,
        roots: &mut std::collections::BTreeSet<String>,
    ) {
        if let Some(expansion) = &record.neighbourhood {
            self.expansions += 1;
            self.members += expansion.members.len() as u64;
            if roots.insert(expansion.root_focus.clone()) {
                self.roots += 1;
            }
        }
        let arms: Vec<Arm> = record.candidates.iter().map(arm_of).collect();
        let count = |wanted: Arm| arms.iter().filter(|arm| **arm == wanted).count() as u64;
        let adjacent = count(Arm::Adjacent);
        let isolated = count(Arm::Isolated);
        let excluded = count(Arm::Excluded);
        self.neighbourhood_candidates += adjacent;
        self.isolated_candidates += isolated;
        self.excluded_candidates += excluded;

        let total = arms.len() as f64;
        if total > 0.0 {
            let work = (record.analysis_ms + record.scorer_ms) as f64;
            self.neighbourhood_ms += work * adjacent as f64 / total;
            self.isolated_ms += work * isolated as f64 / total;
            self.excluded_ms += work * excluded as f64 / total;
        }

        if !record.accepted {
            return;
        }
        let members = winner_member_indices(record);
        let winners: Vec<&CandidateProvenance> = members
            .iter()
            .filter_map(|idx| record.candidates.get(*idx))
            .collect();
        if winners.len() != members.len() || winners.is_empty() {
            self.unattributed_accepts += 1;
            return;
        }
        let improvement = record.improvement.unwrap_or(0.0);
        let expanded = record.neighbourhood.is_some();
        let every = |wanted: Arm| winners.iter().all(|prov| arm_of(prov) == wanted);
        if winners.iter().any(|prov| arm_of(prov) == Arm::Excluded) {
            // A #219 probe won, alone or in a combo. It is that feature's
            // result, not this one's, and crediting it to either arm would
            // hand this A/B to the burst.
            self.excluded_accepts += 1;
        } else if every(Arm::Adjacent) {
            self.neighbourhood_accepts += 1;
            self.neighbourhood_improvement += improvement;
            if expanded {
                self.adjacent_accepts += 1;
            }
        } else if every(Arm::Isolated) {
            self.isolated_accepts += 1;
            self.isolated_improvement += improvement;
            // Only a winner every member of which names the root as its
            // target landed *on the root*. A candidate from another drawn
            // focus is an isolated trial too, and counting it here would
            // report a follow-on win on a neuron the region never held.
            if expanded && winners.iter().all(|prov| targets_root(prov)) {
                self.root_accepts += 1;
            }
        } else {
            self.mixed_accepts += 1;
        }
    }

    /// Rates, once every experiment has been folded in.
    fn finish(mut self) -> Self {
        self.neighbourhood_wins_per_wall_hour = wins_per_wall_hour(
            self.neighbourhood_accepts,
            self.neighbourhood_ms,
            self.neighbourhood_candidates,
        );
        self.isolated_wins_per_wall_hour = wins_per_wall_hour(
            self.isolated_accepts,
            self.isolated_ms,
            self.isolated_candidates,
        );
        self.neighbourhood_gain_per_wall_hour = gain_per_wall_hour(
            self.neighbourhood_improvement,
            self.neighbourhood_ms,
            self.neighbourhood_candidates,
        );
        self.isolated_gain_per_wall_hour = gain_per_wall_hour(
            self.isolated_improvement,
            self.isolated_ms,
            self.isolated_candidates,
        );
        self
    }
}

/// Which arm of the #222 A/B a candidate belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arm {
    /// Aimed at adjacent structure inside a derived region.
    Adjacent,
    /// Aimed at a focus treated as an isolated scalar target.
    Isolated,
    /// A follow-up probe (issue #219) — that feature's own arm.
    Excluded,
}

/// Classify one candidate.
///
/// A candidate carrying no region link was proposed in an unexpanded
/// experiment, or against a focus outside the region; it is an isolated trial
/// either way, the same arm the root's own candidates sit in.
fn arm_of(prov: &CandidateProvenance) -> Arm {
    if prov.follow_up.is_some() {
        return Arm::Excluded;
    }
    match &prov.neighbourhood {
        Some(link) if link.role != crate::neighbourhood::NeighbourhoodRole::Root => Arm::Adjacent,
        _ => Arm::Isolated,
    }
}

/// Whether a candidate names the region's root as the neuron it targeted.
fn targets_root(prov: &CandidateProvenance) -> bool {
    prov.neighbourhood
        .as_ref()
        .is_some_and(|link| link.role == crate::neighbourhood::NeighbourhoodRole::Root)
}

/// Achieved candidate batch size across a journal (issue #108).
///
/// A journal written before the generator recorded its budget reports the
/// achieved sizes with `requested` `None`: the batches are real, only the
/// budget they were measured against is unknown.
#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CandidateBatchStats {
    /// Mean candidates actually generated per experiment.
    pub mean_generated: f64,
    /// Smallest batch generated.
    pub min_generated: usize,
    /// Largest batch generated.
    pub max_generated: usize,
    /// `--candidates` recorded by the experiments, when they agree on one value.
    pub requested: Option<usize>,
    /// Experiments whose batch stopped at the fixed pre-#108 quota ceiling.
    pub quota_ceiling_experiments: u64,
    /// Experiments whose generator ran genuinely dry.
    pub exhausted_experiments: u64,
}

/// Promote-call baseline economics summed over a journal (issue #113).
///
/// A journal written before the field existed — or a run with reuse off —
/// reports every promote call as `fresh`, which is exactly what it was.
#[derive(Debug, Clone, Copy, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BaselineReuseStats {
    /// Promote calls that carried the incumbent and scored it.
    pub fresh_promote_calls: u64,
    /// Promote calls that omitted the incumbent and reused a known score.
    pub remembered_promote_calls: u64,
    /// Accepts re-decided against a freshly scored baseline + winner pair.
    pub verified_accepts: u64,
    /// Full-corpus creature-scores the omitted baselines saved (one each).
    pub baseline_scores_saved: u64,
    /// Creature-scores the accept verifications cost (baseline + winner each).
    pub verification_creature_scores: u64,
    /// Saved minus verification cost — never an over-claim.
    pub net_creature_scores_saved: i64,
    /// Share of promote calls that reused a remembered baseline.
    pub remembered_fraction: f64,
}

/// Cross-experiment analysis-memo economics summed over a journal (issue #106).
///
/// A journal written before the memo existed reports zeros: its experiments
/// recomputed everything, which is exactly what zero hits and zero saved
/// milliseconds mean.
#[derive(Debug, Clone, Copy, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AnalysisMemoStats {
    /// Analysis lookups served from the memo.
    pub hits: u64,
    /// Analysis lookups that had to be recomputed.
    pub misses: u64,
    /// Training-scan milliseconds avoided by the hits.
    pub ms_saved: u128,
    /// `hits / (hits + misses)`; `0.0` when nothing was looked up.
    pub hit_rate: f64,
    /// Saved milliseconds as a share of analysis + saved time.
    pub analysis_ms_saved_fraction: f64,
}

/// Consume `experiments.jsonl` and produce an economics report.
pub fn report_from_journal(path: &Path) -> Result<JournalReport, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let reader = BufReader::new(file);
    let mut experiments = 0u64;
    let mut acceptances = 0u64;
    let mut scorer_failures = 0u64;
    let mut total_analysis_ms = 0u128;
    let mut total_scorer_ms = 0u128;
    let mut memo_hits = 0u64;
    let mut memo_misses = 0u64;
    let mut memo_ms_saved = 0u128;
    let mut candidates_scored = 0u64;
    let mut screen_candidates_scored = 0u64;
    let mut time_to_first = None;
    let mut elapsed = 0u128;
    let mut first_baseline = None;
    let mut last_best = None;
    let mut first_ts: Option<u64> = None;
    let mut last_ts: Option<u64> = None;
    let mut wins: BTreeMap<String, u64> = BTreeMap::new();
    let mut combo_wins: BTreeMap<String, u64> = BTreeMap::new();
    let mut appearances_total: BTreeMap<String, u64> = BTreeMap::new();
    let mut appearances_in_accepted: BTreeMap<String, u64> = BTreeMap::new();
    let mut focus_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut focus_accepts: BTreeMap<String, u64> = BTreeMap::new();
    let mut focus_delta: BTreeMap<String, f64> = BTreeMap::new();
    let mut improvement_series = Vec::new();
    let mut combos_scored_total = 0u64;
    let mut combos_dampened_total = 0u64;
    let mut combo_acceptances = 0u64;
    let mut combo_acceptances_with_dampen = 0u64;
    let mut combo_acceptances_unattributed = 0u64;
    let mut graft_replay: Option<GraftReplayStats> = None;
    let mut batch_generated_total = 0u64;
    let mut batch_min: Option<usize> = None;
    let mut batch_max = 0usize;
    let mut batch_requested: Option<usize> = None;
    let mut batch_requested_mixed = false;
    let mut batch_quota_ceiling = 0u64;
    let mut batch_exhausted = 0u64;
    let mut baseline_reuse = BaselineReuseStats::default();
    let mut scorer_call_cost = ScorerCallCostAccumulator::default();
    let mut screen_calibration = ScreenCalibrationAccumulator::default();
    let mut promote_gate_replay = PromoteGateReplayAccumulator::default();
    let mut screen_threshold_replay = ScreenThresholdReplayAccumulator::default();
    let mut focus_all = FocusStatsAccumulator::default();
    let mut focus_accepted = FocusStatsAccumulator::default();
    let mut focus_rejected = FocusStatsAccumulator::default();
    let mut cache = CacheAccumulator::default();
    let mut mirror = MirrorStats::default();
    let mut follow_up = FollowUpStats::default();
    let mut follow_up_parents: std::collections::BTreeSet<(u64, String)> =
        std::collections::BTreeSet::new();
    let mut neighbourhood = NeighbourhoodStats::default();
    let mut neighbourhood_roots: std::collections::BTreeSet<String> =
        std::collections::BTreeSet::new();
    let mut strategy_allocation = StrategyAllocationAccumulator::default();

    for line in reader.lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        // The run header (issue #71) is run metadata, not an experiment; the
        // graft-replay line (issue #74) is its own bucket.
        let record = match JournalLine::parse(&line)? {
            JournalLine::Header(header) => {
                screen_calibration.push_header(&header.config);
                promote_gate_replay.push_header(&header.config);
                screen_threshold_replay.push_header(&header.config);
                cache.push_header(&header.config);
                strategy_allocation.push_header(&header.config);
                continue;
            }
            JournalLine::ScorerCalls(calls) => {
                // Calls made outside any experiment — the Phase-0 baseline —
                // are part of the cost model too (issue #112).
                scorer_call_cost.push_all(&calls.calls);
                continue;
            }
            JournalLine::GraftReplay(replay) => {
                if let Some(calls) = &replay.scorer_calls {
                    scorer_call_cost.push_all(calls);
                }
                let bucket = graft_replay.get_or_insert_with(GraftReplayStats::default);
                bucket.replays += 1;
                bucket.scorer_failures += replay.scorer_failures;
                if replay.replay_error.is_some() {
                    bucket.replay_errors += 1;
                }
                if replay.accepted {
                    bucket.accepts += 1;
                    bucket.grafts_applied += replay.grafts_applied as u64;
                    bucket.cumulative_improvement += replay.improvement.unwrap_or(0.0);
                }
                continue;
            }
            JournalLine::CacheStandDown(stand_down) => {
                cache.push_stand_down(&stand_down);
                continue;
            }
            JournalLine::StrategyPriors(priors) => {
                strategy_allocation.push_priors(&priors);
                continue;
            }
            JournalLine::Experiment(record) => *record,
        };
        experiments += 1;
        screen_calibration.push_experiment(&record)?;
        promote_gate_replay.push_experiment(&record)?;
        screen_threshold_replay.push_experiment(&record)?;
        memo_hits += record.memo_hits;
        memo_misses += record.memo_misses;
        memo_ms_saved = memo_ms_saved.saturating_add(record.memo_ms_saved);
        total_analysis_ms += record.analysis_ms;
        total_scorer_ms += record.scorer_ms;
        if let Some(calls) = &record.scorer_calls {
            scorer_call_cost.push_all(calls);
        }
        match record.baseline_source {
            Some(BaselineSource::Fresh) => baseline_reuse.fresh_promote_calls += 1,
            Some(source) => {
                baseline_reuse.remembered_promote_calls += 1;
                if source == BaselineSource::RememberedVerified {
                    baseline_reuse.verified_accepts += 1;
                }
            }
            // No promote call ran (the screen was empty, or the batch failed).
            None => {}
        }
        elapsed += record.analysis_ms + record.scorer_ms;
        first_ts = Some(first_ts.map_or(record.timestamp_unix, |t| t.min(record.timestamp_unix)));
        last_ts = Some(last_ts.map_or(record.timestamp_unix, |t| t.max(record.timestamp_unix)));
        // An experiment serves every focus in its set (issue #109); a
        // pre-#109 journal has no set and names exactly one focus.
        for focus in record_focus_set(&record) {
            *focus_counts.entry(focus).or_default() += 1;
        }

        if let Some(stats) = &record.focus_stats {
            focus_all.push(stats);
            if record.accepted {
                focus_accepted.push(stats);
            } else {
                focus_rejected.push(stats);
            }
        }

        for prov in &record.candidates {
            let key = strategy_name(prov.strategy);
            *appearances_total.entry(key).or_default() += 1;
        }
        cache.push_experiment(&record);
        strategy_allocation.push_experiment(&record);

        // Both halves of a pair have to come from one scorer call, so the pair
        // is read off whichever map covered the whole batch: the screen map
        // where two-phase scoring ran, the promote map otherwise (issue #203).
        for outcome in pair_outcomes(
            &record.candidates,
            record.screen_scores.as_ref().unwrap_or(&record.scores),
        ) {
            mirror.push(&outcome);
        }
        if let Some(axes) = &record.mirror_axis_failures {
            mirror.push_axis_failures(axes);
        }

        follow_up.push(&record, &mut follow_up_parents);
        neighbourhood.push(&record, &mut neighbourhood_roots);

        batch_generated_total += record.candidates.len() as u64;
        batch_min = Some(batch_min.map_or(record.candidates.len(), |n: usize| {
            n.min(record.candidates.len())
        }));
        batch_max = batch_max.max(record.candidates.len());
        if let Some(requested) = record.candidates_requested {
            match batch_requested {
                None => batch_requested = Some(requested),
                // Journals from an A/B with several budgets have no single one.
                Some(seen) if seen != requested => batch_requested_mixed = true,
                Some(_) => {}
            }
        }
        match record.batch_limit {
            Some(BatchLimit::QuotaCeiling) => batch_quota_ceiling += 1,
            Some(BatchLimit::Exhausted) => batch_exhausted += 1,
            Some(BatchLimit::Budget) | None => {}
        }

        if record.scorer_error.is_some() {
            scorer_failures += 1;
        } else {
            candidates_scored += record.scores.len().saturating_sub(1) as u64;
            if let Some(screen) = &record.screen_scores {
                screen_candidates_scored += screen.len().saturating_sub(1) as u64;
            }
        }
        // Anchor the opening baseline on a full-corpus score only (issue #84).
        // An experiment whose batch screened empty records the subsample
        // baseline, which swings by ~5e-3 between experiments — thousands of
        // times the accept threshold — so anchoring on it makes
        // `totalScoreImprovement` subtract two different quantities and can
        // report a negative total for a run that only ever improved.
        if first_baseline.is_none()
            && let Some(full_corpus_baseline) = record.scores.get("baseline")
        {
            first_baseline = Some(*full_corpus_baseline);
        }

        improvement_series.push(ImprovementPoint {
            experiment_number: record.experiment_number,
            baseline_score: record.baseline_score,
            improvement: record.improvement,
            accepted: record.accepted,
        });

        if let Some(n) = record.combos_scored {
            combos_scored_total += n as u64;
        }
        if let Some(n) = record.combos_dampened {
            combos_dampened_total += n as u64;
        }

        if record.accepted {
            acceptances += 1;
            if time_to_first.is_none() {
                time_to_first = Some(elapsed);
            }
            if record.combo_members.is_some_and(|m| m > 1) {
                combo_acceptances += 1;
                if record.combo_dampen.as_ref().is_some_and(|d| !d.is_empty()) {
                    combo_acceptances_with_dampen += 1;
                }
            }
            if let Some(delta) = record.improvement {
                let base = last_best.unwrap_or(record.baseline_score);
                last_best = Some(base + delta);
                // Credit the focus the winner was actually proposed against,
                // not whichever focus the experiment drew first (issue #109).
                let credited = accepted_focuses(&record);
                let share = delta / credited.len() as f64;
                for focus in credited {
                    *focus_accepts.entry(focus.clone()).or_default() += 1;
                    *focus_delta.entry(focus).or_default() += share;
                }
            }
            for prov in &record.candidates {
                let key = strategy_name(prov.strategy);
                *appearances_in_accepted.entry(key).or_default() += 1;
            }
            // Attribute the win to every member of the winner: a merged combo
            // (`combo-NNN-kM`) has no single owning strategy (issue #74).
            let members = winner_member_indices(&record);
            let is_combo = members.len() > 1;
            let mut attributed = 0u64;
            for idx in members {
                let Some(prov) = record.candidates.get(idx) else {
                    continue;
                };
                let key = strategy_name(prov.strategy);
                *wins.entry(key.clone()).or_default() += 1;
                if is_combo {
                    *combo_wins.entry(key).or_default() += 1;
                }
                attributed += 1;
            }
            // A pre-#74 journal names only the merged stem, so its member
            // strategies are unknowable — count the gap rather than hide it.
            if attributed == 0 && record.winner.is_some() {
                combo_acceptances_unattributed += 1;
            }
        }
    }

    let mut strategies: Vec<StrategyStats> = appearances_total
        .iter()
        .map(|(strategy, &total)| {
            let w = *wins.get(strategy).unwrap_or(&0);
            let in_acc = *appearances_in_accepted.get(strategy).unwrap_or(&0);
            StrategyStats {
                strategy: strategy.clone(),
                wins: w,
                combo_wins: *combo_wins.get(strategy).unwrap_or(&0),
                appearances_total: total,
                appearances_in_accepted: in_acc,
                acceptance_rate: if total > 0 {
                    w as f64 / total as f64
                } else {
                    0.0
                },
            }
        })
        .collect();
    strategies.sort_by(|a, b| {
        b.wins
            .cmp(&a.wins)
            .then_with(|| a.strategy.cmp(&b.strategy))
    });

    let focus_history: Vec<FocusHistory> = focus_counts
        .iter()
        .map(|(uuid, &exps)| FocusHistory {
            focus_neuron: uuid.clone(),
            experiments: exps,
            accepts: *focus_accepts.get(uuid).unwrap_or(&0),
            cumulative_improvement: *focus_delta.get(uuid).unwrap_or(&0.0),
        })
        .collect();

    let focus_stats = (focus_all.experiments > 0).then(|| FocusStatsSummary {
        all: focus_all.finish(),
        accepted: focus_accepted.finish(),
        rejected: focus_rejected.finish(),
    });

    let total_score_improvement = match (first_baseline, last_best) {
        (Some(first), Some(last)) => Some(last - first),
        _ => None,
    };
    let relative_score_improvement = match (first_baseline, total_score_improvement) {
        (Some(open), Some(delta)) if open.abs() > f64::EPSILON => Some(delta / open),
        _ => None,
    };
    let total_ms = (total_analysis_ms + total_scorer_ms) as f64;
    let analysis_time_fraction = if total_ms > 0.0 {
        total_analysis_ms as f64 / total_ms
    } else {
        0.0
    };
    let candidates_per_scorer_minute = if total_scorer_ms > 0 {
        candidates_scored as f64 / (total_scorer_ms as f64 / 60_000.0)
    } else {
        0.0
    };
    let screen_total = screen_candidates_scored + candidates_scored;
    let candidates_per_screen_minute = if total_scorer_ms > 0 {
        screen_total as f64 / (total_scorer_ms as f64 / 60_000.0)
    } else {
        0.0
    };
    let wall_duration_ms = match (first_ts, last_ts) {
        (Some(a), Some(b)) if b > a => Some(((b - a) as u128).saturating_mul(1000)),
        _ => None,
    };
    let candidates_per_wall_minute = wall_duration_ms.and_then(|wall| {
        if wall > 0 {
            Some(candidates_scored as f64 / (wall as f64 / 60_000.0))
        } else {
            None
        }
    });
    let memo_lookups = memo_hits + memo_misses;
    let analysis_memo = AnalysisMemoStats {
        hits: memo_hits,
        misses: memo_misses,
        ms_saved: memo_ms_saved,
        hit_rate: if memo_lookups > 0 {
            memo_hits as f64 / memo_lookups as f64
        } else {
            0.0
        },
        // What the analysis phase would have cost without the memo is its
        // measured cost plus what the memo saved.
        analysis_ms_saved_fraction: if total_analysis_ms + memo_ms_saved > 0 {
            memo_ms_saved as f64 / (total_analysis_ms + memo_ms_saved) as f64
        } else {
            0.0
        },
    };
    let mean_experiment_ms = if experiments > 0 {
        total_ms / experiments as f64
    } else {
        0.0
    };
    let projected_batches_per_45_min = if mean_experiment_ms > 0.0 {
        (45.0 * 60_000.0) / mean_experiment_ms
    } else {
        0.0
    };
    // #69's gate metric. Both anchors have to be real: the improvement is only
    // computed from full-corpus scores (#84), and a journal with no wall-clock
    // span cannot support a per-hour rate at all.
    let score_improvement_per_wall_hour = match (total_score_improvement, wall_duration_ms) {
        (Some(delta), Some(wall)) if wall > 0 => Some(delta / (wall as f64 / 3_600_000.0)),
        _ => None,
    };

    Ok(JournalReport {
        experiments,
        acceptances,
        scorer_failures,
        opening_baseline_score: first_baseline,
        time_to_first_acceptance_ms: time_to_first,
        total_analysis_ms,
        total_scorer_ms,
        wall_duration_ms,
        candidates_scored,
        screen_candidates_scored,
        candidates_per_scorer_minute,
        candidates_per_screen_minute,
        candidates_per_wall_minute,
        analysis_time_fraction,
        total_score_improvement,
        relative_score_improvement,
        score_improvement_per_wall_hour,
        mean_experiment_ms,
        projected_batches_per_45_min,
        focus_counts,
        focus_history,
        focus_stats,
        improvement_series,
        strategies,
        combos_scored_total,
        combos_dampened_total,
        combo_acceptances,
        combo_acceptances_with_dampen,
        combo_acceptances_unattributed,
        graft_replay,
        analysis_memo,
        candidate_batch: CandidateBatchStats {
            mean_generated: if experiments > 0 {
                batch_generated_total as f64 / experiments as f64
            } else {
                0.0
            },
            min_generated: batch_min.unwrap_or(0),
            max_generated: batch_max,
            requested: batch_requested.filter(|_| !batch_requested_mixed),
            quota_ceiling_experiments: batch_quota_ceiling,
            exhausted_experiments: batch_exhausted,
        },
        baseline_reuse: {
            let promote_calls =
                baseline_reuse.fresh_promote_calls + baseline_reuse.remembered_promote_calls;
            baseline_reuse.baseline_scores_saved = baseline_reuse.remembered_promote_calls;
            baseline_reuse.verification_creature_scores = baseline_reuse.verified_accepts * 2;
            baseline_reuse.net_creature_scores_saved = baseline_reuse.baseline_scores_saved as i64
                - baseline_reuse.verification_creature_scores as i64;
            baseline_reuse.remembered_fraction = if promote_calls > 0 {
                baseline_reuse.remembered_promote_calls as f64 / promote_calls as f64
            } else {
                0.0
            };
            baseline_reuse
        },
        screen_calibration: screen_calibration.finish(),
        scorer_call_cost: scorer_call_cost.finish(),
        promote_gate_replay: promote_gate_replay.finish(),
        screen_threshold_replay: screen_threshold_replay
            .finish(wall_duration_ms, total_score_improvement),
        strategy_allocation: strategy_allocation.finish(),
        mirror,
        follow_up: follow_up.finish(),
        neighbourhood: neighbourhood.finish(),
        cache: cache.finish(),
    })
}

/// Candidate indices behind an accepted winner (issue #74).
///
/// `comboMemberIndices` is authoritative when present — it is the only thing
/// that names the members of a merged `combo-NNN-kM` winner. Journals written
/// before that field fall back to parsing a `candidate-NNN` stem, which is all
/// a single-candidate win ever needed.
fn winner_member_indices(record: &crate::run::ExperimentRecord) -> Vec<usize> {
    if let Some(indices) = &record.combo_member_indices
        && !indices.is_empty()
    {
        return indices.clone();
    }
    record
        .winner
        .as_deref()
        .and_then(|stem| stem.strip_prefix("candidate-"))
        .and_then(|s| s.parse::<usize>().ok())
        .map(|idx| vec![idx])
        .unwrap_or_default()
}

/// Every focus neuron an experiment proposed against (issue #109).
///
/// A journal written before the focus set existed names one focus, which is
/// exactly the set it served.
fn record_focus_set(record: &crate::run::ExperimentRecord) -> Vec<String> {
    match &record.focus_neurons {
        Some(set) if !set.is_empty() => set.clone(),
        _ => vec![record.focus_neuron.clone()],
    }
}

/// Focuses credited with an acceptance (issue #109).
///
/// Derived from the winner's members, each of which names the focus it was
/// proposed for. Falls back to the record's primary focus when the members
/// cannot be resolved — a pre-#74 journal names only a merged combo stem.
fn accepted_focuses(record: &crate::run::ExperimentRecord) -> Vec<String> {
    let mut focuses: Vec<String> = winner_member_indices(record)
        .into_iter()
        .filter_map(|idx| record.candidates.get(idx))
        .map(|prov| prov.focus_neuron.clone())
        .collect();
    focuses.sort();
    focuses.dedup();
    if focuses.is_empty() {
        focuses.push(record.focus_neuron.clone());
    }
    focuses
}

fn strategy_name(strategy: CandidateStrategy) -> String {
    strategy.label().to_string()
}

fn format_ms(ms: u128) -> String {
    if ms >= 60_000 {
        let secs = ms as f64 / 1000.0;
        format!("{secs:.1}s")
    } else if ms >= 1000 {
        format!("{:.1}s", ms as f64 / 1000.0)
    } else {
        format!("{ms}ms")
    }
}

/// One-line rendering of a focus aggregate for the human run summary.
fn format_focus(aggregate: &FocusStatsAggregate) -> String {
    let squashes = aggregate
        .squash_counts
        .iter()
        .map(|(squash, n)| format!("{squash}×{n}"))
        .collect::<Vec<_>>()
        .join(" ");
    let blame = match aggregate.mean_abs_blame {
        Some(blame) => format!("{blame:.3e}"),
        None => "n/a".to_string(),
    };
    format!(
        "{} exp  incoming {:.1}  sat {:.3}  dead {:.3}  postVar {:.3e}  |blame| {blame}  [{squashes}]",
        aggregate.experiments,
        aggregate.mean_incoming_count,
        aggregate.mean_saturation_fraction,
        aggregate.mean_near_zero_fraction,
        aggregate.mean_post_variance,
    )
}

/// Print a coloured human summary of a completed optimisation run to stderr.
pub fn print_run_summary(result: &RunResult) {
    log::info("run summary");
    log::detail(&format!(
        "experiments:  {}  (accepted {}  scorer_ok {}  scorer_fail {})",
        result.experiments, result.acceptances, result.scorer_successes, result.scorer_failures
    ));
    log::detail(&format!(
        "seed:          {}  (replay with --seed {})",
        result.seed, result.seed
    ));
    log::detail(&format!("stopped on:    {}", result.stop_reason.label()));

    if let Ok(report) = report_from_journal(&result.journal_path) {
        let open = result
            .opening_baseline_score
            .or(report.opening_baseline_score);
        if let Some(open) = open {
            let delta = result.best_score - open;
            if result.acceptances == 0 {
                log::detail(&format!(
                    "best score:    {}  (no improvement over opening {})",
                    result.best_score, open
                ));
            } else {
                log::detail(&format!(
                    "best score:    {}  (opening {}  Δ {delta:+.6e})",
                    result.best_score, open
                ));
            }
        } else {
            log::detail(&format!("best score:    {}", result.best_score));
        }

        let total_ms = report.total_analysis_ms + report.total_scorer_ms;
        log::detail(&format!(
            "time:          analysis {}  + scorer {}  = {}  (analysis {:.0}%)",
            format_ms(report.total_analysis_ms),
            format_ms(report.total_scorer_ms),
            format_ms(total_ms),
            report.analysis_time_fraction * 100.0
        ));
        log::detail(&format!(
            "throughput:    {:.1} promote/scorer-min ({} scored); ~{:.1} batches/45min",
            report.candidates_per_scorer_minute,
            report.candidates_scored,
            report.projected_batches_per_45_min
        ));
        let batch = &report.candidate_batch;
        if report.experiments > 0 {
            let requested = match batch.requested {
                Some(n) => format!("{n} requested"),
                None => "budget unrecorded".to_string(),
            };
            log::detail(&format!(
                "batch size:    mean {:.1} generated ({}–{} range, {requested}); \
                 quota-ceiling {}  exhausted {}",
                batch.mean_generated,
                batch.min_generated,
                batch.max_generated,
                batch.quota_ceiling_experiments,
                batch.exhausted_experiments
            ));
        }
        let memo = &report.analysis_memo;
        if memo.hits + memo.misses > 0 {
            log::detail(&format!(
                "analysis memo: {} hit / {} miss ({:.0}% hit rate)  saved {}  ({:.0}% of analysis)",
                memo.hits,
                memo.misses,
                memo.hit_rate * 100.0,
                format_ms(memo.ms_saved),
                memo.analysis_ms_saved_fraction * 100.0
            ));
        }
        let reuse = &report.baseline_reuse;
        if reuse.remembered_promote_calls > 0 {
            log::detail(&format!(
                "baseline:      {} remembered / {} fresh promote call(s) ({:.0}%); \
                 {} creature-score(s) saved net, {} accept(s) verified",
                reuse.remembered_promote_calls,
                reuse.fresh_promote_calls,
                reuse.remembered_fraction * 100.0,
                reuse.net_creature_scores_saved,
                reuse.verified_accepts
            ));
        }
        let cost = &report.scorer_call_cost;
        for (phase, fit) in &cost.by_phase {
            match (fit.fixed_ms, fit.marginal_ms_per_creature) {
                (Some(fixed), Some(marginal)) => log::detail(&format!(
                    "scorer {phase:<8}{} call(s)  fixed {}/call  marginal {}/creature  ({:.0}% fixed at {:.1} creatures)",
                    fit.calls,
                    format_ms(fixed.max(0.0) as u128),
                    format_ms(marginal.max(0.0) as u128),
                    fit.fixed_ms_share_at_mean.unwrap_or(0.0) * 100.0,
                    fit.mean_creatures
                )),
                // One batch size cannot separate fixed from marginal cost;
                // report the means rather than invent an intercept (#112).
                _ => log::detail(&format!(
                    "scorer {phase:<8}{} call(s)  mean {} over {:.1} creatures  (one batch size — no split)",
                    fit.calls,
                    format_ms(fit.mean_ms as u128),
                    fit.mean_creatures
                )),
            }
        }
        let screen = &report.screen_calibration;
        if screen.paired_candidates > 0 {
            let rho = match screen.spearman {
                Some(rho) => format!("{rho:+.2}"),
                None => "n/a".to_string(),
            };
            log::detail(&format!(
                "screen gate:   {} paired (of {} screened)  rank ρ {rho}  precision {}",
                screen.paired_candidates,
                screen.paired_candidates + screen.screen_only_candidates,
                match screen.promotion_precision {
                    Some(p) => format!("{:.0}%", p * 100.0),
                    None => "n/a".to_string(),
                }
            ));
        }
        // Per-strategy calibration (issue #220): what each family's own screen
        // evidence says its threshold should be, and what the calibrated gate
        // would have bought or avoided against the shared one.
        for row in screen.by_strategy.iter().filter(|row| row.paired > 0) {
            log::detail(&format!(
                "screen {:<12}{} paired  precision {}  controls {} ({} false neg)  threshold {}",
                row.strategy,
                row.paired,
                match row.promotion_precision {
                    Some(p) => format!("{:.0}%", p * 100.0),
                    None => "n/a".to_string(),
                },
                row.control_promotions,
                row.control_false_negatives,
                match row.recommended_threshold {
                    Some(threshold) => format!("{threshold:.3e} ({})", row.basis),
                    None => "shared (insufficient evidence)".to_string(),
                }
            ));
        }
        let thresholds = &report.screen_threshold_replay;
        if thresholds.screened > 0 {
            log::detail(&format!(
                "screen calib:  {} promoted as run vs {} calibrated  ({} avoided, {} added incl. {} controls)  accepts kept {}/{}",
                thresholds.promoted_as_run,
                thresholds.promoted_under_calibration,
                thresholds.promotions_avoided,
                thresholds.promotions_added,
                thresholds.control_promotions,
                thresholds.accepts_kept,
                thresholds.accepts_kept + thresholds.accepts_dropped
            ));
        }
        if let Some(ms) = report.time_to_first_acceptance_ms {
            log::detail(&format!("first accept:  {}", format_ms(ms)));
        }
        if report.combos_scored_total > 0 || report.combo_acceptances > 0 {
            log::detail(&format!(
                "combos:        scored {}  dampened {}  accepts {}  (with dampen {})  exponent={}",
                report.combos_scored_total,
                report.combos_dampened_total,
                report.combo_acceptances,
                report.combo_acceptances_with_dampen,
                crate::combos::STACK_DAMPEN_EXPONENT
            ));
        }
        let follow_up = &report.follow_up;
        if follow_up.bursts > 0 || follow_up.followup_candidates > 0 {
            let rate = |gain: Option<f64>| match gain {
                Some(gain) => format!("{gain:+.3e}/h"),
                None => "n/a".to_string(),
            };
            log::detail(&format!(
                "follow-up:     {} burst(s) over {} experiment(s)  {} probe(s) vs {} ordinary  \
                 accepts {} vs {} (mixed {}, unattributed {})",
                follow_up.bursts,
                follow_up.burst_experiments,
                follow_up.followup_candidates,
                follow_up.ordinary_candidates,
                follow_up.followup_accepts,
                follow_up.ordinary_accepts,
                follow_up.mixed_accepts,
                follow_up.unattributed_accepts
            ));
            log::detail(&format!(
                "follow-up A/B: gain/wall-hour {} (follow-up, {}) vs {} (ordinary, {})",
                rate(follow_up.followup_gain_per_wall_hour),
                format_ms(follow_up.followup_ms.round() as u128),
                rate(follow_up.ordinary_gain_per_wall_hour),
                format_ms(follow_up.ordinary_ms.round() as u128)
            ));
        }
        let region = &report.neighbourhood;
        if region.expansions > 0 || region.neighbourhood_candidates > 0 {
            let wins = |rate: Option<f64>| match rate {
                Some(rate) => format!("{rate:.2}/h"),
                None => "n/a".to_string(),
            };
            let gain = |gain: Option<f64>| match gain {
                Some(gain) => format!("{gain:+.3e}/h"),
                None => "n/a".to_string(),
            };
            log::detail(&format!(
                "focus region:  {} expansion(s) over {} root(s)  {} member(s)  \
                 {} adjacent vs {} isolated candidate(s)  accepts {} vs {} \
                 (mixed {}, follow-up {}, unattributed {})",
                region.expansions,
                region.roots,
                region.members,
                region.neighbourhood_candidates,
                region.isolated_candidates,
                region.neighbourhood_accepts,
                region.isolated_accepts,
                region.mixed_accepts,
                region.excluded_accepts,
                region.unattributed_accepts
            ));
            log::detail(&format!(
                "region A/B:    wins/wall-hour {} (neighbourhood, {}) vs {} (isolated, {})  \
                 gain/wall-hour {} vs {}",
                wins(region.neighbourhood_wins_per_wall_hour),
                format_ms(region.neighbourhood_ms.round() as u128),
                wins(region.isolated_wins_per_wall_hour),
                format_ms(region.isolated_ms.round() as u128),
                gain(region.neighbourhood_gain_per_wall_hour),
                gain(region.isolated_gain_per_wall_hour)
            ));
            log::detail(&format!(
                "region wins:   {} on the original focus vs {} on adjacent structure",
                region.root_accepts, region.adjacent_accepts
            ));
        }
        if let Some(cache) = &report.cache {
            log::detail(&format!(
                "failed cache:  hits {}/{} ({:.1}%)  backfilled {}  dedup {}  entries {} (peak {})",
                cache.cache_hits,
                cache.proposals_examined,
                cache.hit_rate * 100.0,
                cache.backfilled,
                cache.deduplicated,
                cache.final_cache_size.unwrap_or(0),
                cache.peak_cache_size.unwrap_or(0)
            ));
            log::detail(&format!(
                "cache economy: saved ~{}  spent {} (rebuild {})  net {:+.0}ms{}",
                format_ms(cache.estimated_saved_ms.round() as u128),
                format_ms(cache.spent_ms.round() as u128),
                format_ms(cache.rebuild_ms),
                cache.net_ms,
                match cache.stood_down_at_experiment {
                    Some(n) => format!("  STOOD DOWN at experiment {n}"),
                    None => String::new(),
                }
            ));
        }
        if let Some(grafts) = &report.graft_replay {
            log::detail(&format!(
                "graft replay:  {} phase(s)  accepts {}  grafts {}  Δ {:+.3e}  (scorer_fail {}  errors {})",
                grafts.replays,
                grafts.accepts,
                grafts.grafts_applied,
                grafts.cumulative_improvement,
                grafts.scorer_failures,
                grafts.replay_errors
            ));
        }
        if !report.focus_history.is_empty() {
            let focuses = report
                .focus_history
                .iter()
                .map(|h| {
                    format!(
                        "{}×{} (accepts={} Δ={:+.3e})",
                        h.focus_neuron, h.experiments, h.accepts, h.cumulative_improvement
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            log::detail(&format!("focus history: {focuses}"));
        }
        if let Some(focus) = &report.focus_stats {
            log::detail(&format!("focus stats:   {}", format_focus(&focus.all)));
            if focus.accepted.experiments > 0 {
                log::detail(&format!("  accepted:    {}", format_focus(&focus.accepted)));
                log::detail(&format!("  rejected:    {}", format_focus(&focus.rejected)));
            }
        }
        if !report.strategies.is_empty() {
            let wins = report
                .strategies
                .iter()
                .filter(|s| s.wins > 0 || s.appearances_total > 0)
                .map(|s| {
                    let combo = if s.combo_wins > 0 {
                        format!(" [{} in combo]", s.combo_wins)
                    } else {
                        String::new()
                    };
                    format!(
                        "{}×{}{combo}/{} ({:.0}%)",
                        s.strategy,
                        s.wins,
                        s.appearances_total,
                        s.acceptance_rate * 100.0
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            log::detail(&format!("strategies:    {wins}"));
        }
    } else {
        log::detail(&format!("best score:    {}", result.best_score));
    }

    log::detail(&format!("best.json:     {}", result.best_path.display()));
    log::detail(&format!("journal:       {}", result.journal_path.display()));
    if result.scorer_failures > 0 {
        log::warn(&format!(
            "scorer failures during run: {}",
            result.scorer_failures
        ));
    }
    if result.acceptances > 0 {
        log::ok(&format!(
            "finished with {} acceptance(s)",
            result.acceptances
        ));
    } else {
        log::warn("finished with no acceptances");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::candidates::CandidateProvenance;
    use crate::run::ExperimentRecord;
    use crate::scorer_cost::{ScorerCallPhase, ScorerCallRecord};
    use std::collections::BTreeMap;
    use std::io::Write;
    use tempfile::NamedTempFile;

    fn prov(strategy: CandidateStrategy) -> CandidateProvenance {
        CandidateProvenance {
            strategy,
            focus_neuron: "h1".into(),
            mutation: "x".into(),
            old_value: Some(0.0),
            new_value: Some(0.1),
            mirror: None,
            follow_up: None,
            neighbourhood: None,
        }
    }

    /// Minimal focus statistics for the aggregate tests (issue #70).
    fn focus_stats(
        squash: &str,
        incoming: usize,
        saturation: f64,
        blame: Option<f64>,
    ) -> crate::focus::FocusNeuronStats {
        crate::focus::FocusNeuronStats {
            neuron_uuid: "h1".into(),
            squash: Some(squash.into()),
            incoming_count: incoming,
            post_variance: 0.25,
            near_zero_fraction: 0.5 - saturation / 2.0,
            saturation_fraction: saturation,
            mean_blame: blame,
            mean_abs_blame: blame.map(f64::abs),
            record_count: 10,
            ..Default::default()
        }
    }

    fn experiment(number: u64, accepted: bool) -> ExperimentRecord {
        ExperimentRecord {
            experiment_number: number,
            timestamp_unix: 1000 + number,
            seed: Some(1),
            incumbent_id: "x".into(),
            baseline_score: 0.4,
            focus_neuron: "h1".into(),
            focus_neurons: None,
            focus_stats: None,
            candidates: vec![prov(CandidateStrategy::Random)],
            candidates_requested: None,
            batch_limit: None,
            strategy_allocation: None,
            scores: BTreeMap::new(),
            mirror_axis_failures: None,
            follow_up: None,
            neutral_prune: None,
            neighbourhood: None,
            screen_scores: None,
            screen_tiers: None,
            screen_thresholds: None,
            baseline_source: None,
            winner: accepted.then(|| "candidate-000".to_string()),
            improvement: accepted.then_some(1e-6),
            accepted,
            analysis_ms: 1,
            memo_hits: 0,
            memo_misses: 0,
            memo_ms_saved: 0,
            scorer_ms: 2,
            scorer_calls: None,
            scorer_error: None,
            combo_members: None,
            combo_member_indices: accepted.then(|| vec![0]),
            combos_scored: None,
            combos_dampened: None,
            combo_dampen: None,
            cache_skipped: None,
            cache_deduplicated: None,
            cache_backfilled: None,
            cache_size: None,
            cache_lookup_ms: None,
            cache_maintenance_ms: None,
            cache_saved_ms: None,
            cache_spent_ms: None,
            cache_net_cumulative_ms: None,
            cache_resident_bytes: None,
            cache_rebuild_ms: None,
        }
    }

    fn journal_of(records: &[ExperimentRecord]) -> NamedTempFile {
        let mut file = NamedTempFile::new().unwrap();
        for record in records {
            writeln!(file, "{}", serde_json::to_string(record).unwrap()).unwrap();
        }
        file
    }

    /// One journalled scorer call (issue #112).
    fn call(phase: ScorerCallPhase, creatures: u64, elapsed_ms: u128) -> ScorerCallRecord {
        ScorerCallRecord {
            phase,
            creatures,
            sample_rate: matches!(phase, ScorerCallPhase::Screen).then_some(0.05),
            elapsed_ms,
            failed: false,
        }
    }

    /// Issue #112: the per-call creature counts a run journals recover the fixed
    /// and marginal scorer cost exactly, and screen and promote are fitted apart
    /// — pooling them would fit one line through two different populations.
    #[test]
    fn report_recovers_the_fixed_and_marginal_scorer_cost_per_phase() {
        // Screen: 800 ms fixed + 40 ms/creature. Promote: 9000 + 11 000 ms.
        let mut first = experiment(1, false);
        first.scorer_calls = Some(vec![
            call(ScorerCallPhase::Screen, 1, 840),
            call(ScorerCallPhase::Promote, 2, 31_000),
        ]);
        let mut second = experiment(2, false);
        second.scorer_calls = Some(vec![
            call(ScorerCallPhase::Screen, 30, 2000),
            call(ScorerCallPhase::Promote, 4, 53_000),
        ]);
        let file = journal_of(&[first, second]);

        let report = report_from_journal(file.path()).unwrap();
        let cost = &report.scorer_call_cost;
        assert_eq!(cost.calls, 4);
        assert_eq!(cost.failed_calls, 0);
        assert_eq!(cost.creatures_scored, 37);

        let screen = &cost.by_phase["screen"];
        assert_eq!(screen.calls, 2);
        assert!((screen.fixed_ms.expect("screen fixed") - 800.0).abs() < 1e-6);
        assert!((screen.marginal_ms_per_creature.expect("screen slope") - 40.0).abs() < 1e-9);

        let promote = &cost.by_phase["promote"];
        assert_eq!(promote.calls, 2);
        assert!((promote.fixed_ms.expect("promote fixed") - 9000.0).abs() < 1e-6);
        assert!((promote.marginal_ms_per_creature.expect("promote slope") - 11_000.0).abs() < 1e-9);
    }

    /// Issue #112: Phase-0 and Phase-G calls live on their own journal lines,
    /// and both belong in the cost model — an intercept fitted to the experiment
    /// loop alone is fitted to a subset of the run.
    #[test]
    fn report_folds_phase0_and_graft_replay_calls_into_the_cost_model() {
        let mut file = NamedTempFile::new().unwrap();
        let phase0 = crate::run::ScorerCallsRecord {
            record: crate::run::ScorerCallsKind::ScorerCalls,
            timestamp_unix: 900,
            stage: "phase0".into(),
            calls: vec![call(ScorerCallPhase::Phase0, 1, 10_000)],
        };
        writeln!(file, "{}", serde_json::to_string(&phase0).unwrap()).unwrap();
        let replay = crate::run::GraftReplayRecord {
            record: crate::run::GraftReplayKind::GraftReplay,
            timestamp_unix: 950,
            grafts_applied: 0,
            accepted: false,
            baseline_score: Some(0.4),
            score: None,
            improvement: None,
            elapsed_ms: 5,
            scorer_successes: 2,
            scorer_failures: 0,
            scorer_calls: Some(vec![
                call(ScorerCallPhase::GraftReplay, 2, 12_000),
                call(ScorerCallPhase::GraftReplay, 5, 15_000),
            ]),
            replay_error: None,
        };
        writeln!(file, "{}", serde_json::to_string(&replay).unwrap()).unwrap();
        let mut experiment = experiment(1, false);
        experiment.scorer_calls = Some(vec![call(ScorerCallPhase::Screen, 30, 2000)]);
        writeln!(file, "{}", serde_json::to_string(&experiment).unwrap()).unwrap();

        let report = report_from_journal(file.path()).unwrap();
        let cost = &report.scorer_call_cost;
        assert_eq!(cost.calls, 4, "every call in the journal is counted");
        // One Phase-0 call is one batch size: reported, but not decomposed.
        let phase0_fit = &cost.by_phase["phase0"];
        assert_eq!(phase0_fit.calls, 1);
        assert_eq!(phase0_fit.fixed_ms, None);
        assert!((phase0_fit.mean_ms - 10_000.0).abs() < 1e-9);
        let graft_fit = &cost.by_phase["graftReplay"];
        assert!((graft_fit.fixed_ms.expect("graft fixed") - 10_000.0).abs() < 1e-6);
        assert!((graft_fit.marginal_ms_per_creature.expect("graft slope") - 1000.0).abs() < 1e-9);
    }

    /// Issue #112: a journal written before per-call records existed reports no
    /// cost model rather than a fabricated one.
    #[test]
    fn report_reports_no_call_cost_for_a_pre_change_journal() {
        let file = journal_of(&[experiment(1, false), experiment(2, true)]);
        let report = report_from_journal(file.path()).unwrap();
        assert_eq!(report.scorer_call_cost, ScorerCallCost::default());
        assert!(report.scorer_call_cost.by_phase.is_empty());
    }

    /// Provenance naming a specific focus (issue #109).
    fn prov_for(focus: &str) -> CandidateProvenance {
        CandidateProvenance {
            focus_neuron: focus.into(),
            ..prov(CandidateStrategy::Random)
        }
    }

    /// Issue #109: `focusHistory` counts every focus an experiment served, and
    /// credits the accept to the focus the winner was proposed against.
    #[test]
    fn report_renders_focus_history_for_a_multi_focus_journal() {
        let mut record = experiment(1, true);
        record.focus_neuron = "a".into();
        record.focus_neurons = Some(vec!["a".into(), "b".into(), "c".into()]);
        record.candidates = vec![prov_for("a"), prov_for("b"), prov_for("c")];
        // The winner is candidate 1 — focus `b`, not the primary.
        record.winner = Some("candidate-001".into());
        record.combo_member_indices = Some(vec![1]);
        record.improvement = Some(2e-6);
        let file = journal_of(&[record]);

        let report = report_from_journal(file.path()).unwrap();
        assert_eq!(report.focus_counts.get("a"), Some(&1));
        assert_eq!(report.focus_counts.get("b"), Some(&1));
        assert_eq!(report.focus_counts.get("c"), Some(&1));
        let credited: Vec<&str> = report
            .focus_history
            .iter()
            .filter(|h| h.accepts > 0)
            .map(|h| h.focus_neuron.as_str())
            .collect();
        assert_eq!(credited, vec!["b"], "only the winner's focus is credited");
        let b = report
            .focus_history
            .iter()
            .find(|h| h.focus_neuron == "b")
            .expect("focus b in history");
        assert!((b.cumulative_improvement - 2e-6).abs() < 1e-15);
    }

    /// Issue #109: a single-focus journal reports exactly what it always did.
    #[test]
    fn report_renders_focus_history_for_a_single_focus_journal() {
        let file = journal_of(&[experiment(1, true), experiment(2, false)]);
        let report = report_from_journal(file.path()).unwrap();
        assert_eq!(report.focus_counts, [("h1".to_string(), 2)].into());
        assert_eq!(report.focus_history.len(), 1);
        assert_eq!(report.focus_history[0].focus_neuron, "h1");
        assert_eq!(report.focus_history[0].accepts, 1);
    }

    /// Issue #109: a journal written before the focus set existed — and before
    /// `comboMemberIndices` did — still attributes to the one focus it names.
    #[test]
    fn report_reads_a_pre_change_journal_with_no_focus_set() {
        let mut record = experiment(1, true);
        record.focus_neurons = None;
        // Pre-#74: a merged combo stem with no member indices.
        record.winner = Some("combo-001-k2".into());
        record.combo_member_indices = None;
        let file = journal_of(&[record]);

        let report = report_from_journal(file.path()).unwrap();
        assert_eq!(report.focus_counts, [("h1".to_string(), 1)].into());
        assert_eq!(report.focus_history[0].focus_neuron, "h1");
        assert_eq!(
            report.focus_history[0].accepts, 1,
            "an unattributable winner still credits the experiment's focus"
        );
    }

    /// Issue #108: the achieved batch size per experiment is reportable, and
    /// an under-filled batch says which limit bound it.
    #[test]
    fn report_summarises_the_achieved_candidate_batch_size() {
        let mut small = experiment(1, false);
        small.candidates = vec![prov(CandidateStrategy::Random); 29];
        small.candidates_requested = Some(100);
        small.batch_limit = Some(BatchLimit::QuotaCeiling);
        let mut large = experiment(2, false);
        large.candidates = vec![prov(CandidateStrategy::Random); 61];
        large.candidates_requested = Some(100);
        large.batch_limit = Some(BatchLimit::Exhausted);
        let file = journal_of(&[small, large]);

        let batch = report_from_journal(file.path()).unwrap().candidate_batch;
        assert!((batch.mean_generated - 45.0).abs() < 1e-12);
        assert_eq!(batch.min_generated, 29);
        assert_eq!(batch.max_generated, 61);
        assert_eq!(batch.requested, Some(100));
        assert_eq!(batch.quota_ceiling_experiments, 1);
        assert_eq!(batch.exhausted_experiments, 1);
    }

    /// A journal written before the generator recorded its budget still reports
    /// the achieved sizes — only the budget behind them is unknown.
    #[test]
    fn a_journal_without_batch_fields_still_reports_the_sizes() {
        let file = journal_of(&[experiment(1, false), experiment(2, false)]);
        let batch = report_from_journal(file.path()).unwrap().candidate_batch;
        assert!((batch.mean_generated - 1.0).abs() < 1e-12);
        assert_eq!(batch.requested, None);
        assert_eq!(batch.quota_ceiling_experiments, 0);
        assert_eq!(batch.exhausted_experiments, 0);
    }

    /// Issue #70: focus structure/statistics/blame aggregate, split by outcome.
    #[test]
    fn report_aggregates_focus_stats_by_outcome() {
        let mut accepted = experiment(1, true);
        accepted.focus_stats = Some(focus_stats("TANH", 4, 0.8, Some(-2e-3)));
        let mut rejected = experiment(2, false);
        rejected.focus_stats = Some(focus_stats("IDENTITY", 2, 0.2, Some(1e-4)));
        let file = journal_of(&[accepted, rejected]);

        let summary = report_from_journal(file.path())
            .unwrap()
            .focus_stats
            .expect("journal carries focus statistics");

        assert_eq!(summary.all.experiments, 2);
        assert!((summary.all.mean_incoming_count - 3.0).abs() < 1e-12);
        assert!((summary.all.mean_saturation_fraction - 0.5).abs() < 1e-12);
        assert!((summary.all.mean_near_zero_fraction - 0.25).abs() < 1e-12);
        assert!((summary.all.mean_post_variance - 0.25).abs() < 1e-12);
        assert_eq!(summary.all.squash_counts.get("TANH"), Some(&1));
        assert_eq!(summary.all.squash_counts.get("IDENTITY"), Some(&1));

        assert_eq!(summary.accepted.experiments, 1);
        assert!((summary.accepted.mean_saturation_fraction - 0.8).abs() < 1e-12);
        assert!((summary.accepted.mean_incoming_count - 4.0).abs() < 1e-12);
        // Blame is aggregated as a magnitude so signs cannot cancel out.
        assert!((summary.accepted.mean_abs_blame.unwrap() - 2e-3).abs() < 1e-12);

        assert_eq!(summary.rejected.experiments, 1);
        assert!((summary.rejected.mean_saturation_fraction - 0.2).abs() < 1e-12);
        assert!((summary.rejected.mean_abs_blame.unwrap() - 1e-4).abs() < 1e-12);
    }

    /// A focus without a learning signal must not fabricate a blame average.
    #[test]
    fn report_reports_no_blame_when_none_was_recorded() {
        let mut record = experiment(1, false);
        record.focus_stats = Some(focus_stats("LOGISTIC", 1, 0.0, None));
        let file = journal_of(&[record]);

        let summary = report_from_journal(file.path())
            .unwrap()
            .focus_stats
            .unwrap();
        assert_eq!(summary.all.experiments, 1);
        assert_eq!(summary.all.mean_abs_blame, None);
        assert_eq!(summary.accepted, FocusStatsAggregate::default());
    }

    /// Journals written before issue #70 have no focus statistics to summarise.
    #[test]
    fn report_omits_focus_stats_for_a_legacy_journal() {
        let mut file = NamedTempFile::new().unwrap();
        let legacy = serde_json::to_value(experiment(1, false)).unwrap();
        assert!(
            legacy.get("focusStats").is_none(),
            "an absent focus scan must not be serialised"
        );
        writeln!(file, "{legacy}").unwrap();

        let report = report_from_journal(file.path()).unwrap();
        assert_eq!(report.experiments, 1);
        assert_eq!(report.focus_stats, None);
    }

    /// Issue #71: the run-header line is metadata, not an experiment.
    #[test]
    fn report_skips_the_run_header_line() {
        use crate::run::{RunConfigRecord, RunHeaderRecord, SeedSource};

        let mut file = NamedTempFile::new().unwrap();
        let header = RunHeaderRecord::new(
            42,
            SeedSource::Drawn,
            RunConfigRecord::from_config(
                &crate::config::LamarckConfig::default(),
                crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON,
            ),
            1000,
        );
        let experiment = ExperimentRecord {
            experiment_number: 1,
            timestamp_unix: 1000,
            seed: Some(42),
            incumbent_id: "x".into(),
            baseline_score: 0.4,
            focus_neuron: "h1".into(),
            focus_neurons: None,
            focus_stats: None,
            candidates: vec![prov(CandidateStrategy::Random)],
            candidates_requested: None,
            batch_limit: None,
            strategy_allocation: None,
            scores: BTreeMap::new(),
            mirror_axis_failures: None,
            follow_up: None,
            neutral_prune: None,
            neighbourhood: None,
            screen_scores: None,
            screen_tiers: None,
            screen_thresholds: None,
            baseline_source: None,
            winner: None,
            improvement: None,
            accepted: false,
            analysis_ms: 1,
            memo_hits: 0,
            memo_misses: 0,
            memo_ms_saved: 0,
            scorer_ms: 2,
            scorer_calls: None,
            scorer_error: None,
            combo_members: None,
            combo_member_indices: None,
            combos_scored: None,
            combos_dampened: None,
            combo_dampen: None,
            cache_skipped: None,
            cache_deduplicated: None,
            cache_backfilled: None,
            cache_size: None,
            cache_lookup_ms: None,
            cache_maintenance_ms: None,
            cache_saved_ms: None,
            cache_spent_ms: None,
            cache_net_cumulative_ms: None,
            cache_resident_bytes: None,
            cache_rebuild_ms: None,
        };
        writeln!(file, "{}", serde_json::to_string(&header).unwrap()).unwrap();
        writeln!(file, "{}", serde_json::to_string(&experiment).unwrap()).unwrap();
        let report = report_from_journal(file.path()).unwrap();
        assert_eq!(report.experiments, 1, "header must not count as experiment");
    }

    /// Issue #74: a merged combo win belongs to every member strategy.
    #[test]
    fn report_attributes_a_combo_win_to_every_member_strategy() {
        let mut record = experiment(1, true);
        record.candidates = vec![
            prov(CandidateStrategy::Random),
            prov(CandidateStrategy::Backprop),
            prov(CandidateStrategy::StatsBias),
        ];
        record.winner = Some("combo-000-k2".into());
        record.combo_members = Some(2);
        record.combo_member_indices = Some(vec![0, 1]);
        record.combos_scored = Some(3);
        let file = journal_of(&[record]);

        let report = report_from_journal(file.path()).unwrap();
        let row = |name: &str| {
            report
                .strategies
                .iter()
                .find(|s| s.strategy == name)
                .unwrap_or_else(|| panic!("{name} row"))
                .clone()
        };
        assert_eq!(report.combo_acceptances, 1);
        assert_eq!(report.combo_acceptances_unattributed, 0);
        assert_eq!(row("random").wins, 1, "member strategy wins with the combo");
        assert_eq!(row("random").combo_wins, 1);
        assert_eq!(row("backprop").wins, 1);
        assert_eq!(row("backprop").combo_wins, 1);
        assert_eq!(
            row("stats_bias").wins,
            0,
            "a non-member must not inherit the win"
        );
        assert!((row("random").acceptance_rate - 1.0).abs() < 1e-12);
    }

    /// A single-candidate win is attributed to exactly one strategy, once.
    #[test]
    fn report_attributes_a_single_win_to_one_strategy() {
        let mut record = experiment(1, true);
        record.candidates = vec![
            prov(CandidateStrategy::Random),
            prov(CandidateStrategy::Backprop),
        ];
        record.winner = Some("candidate-001".into());
        record.combo_member_indices = Some(vec![1]);
        let file = journal_of(&[record]);

        let report = report_from_journal(file.path()).unwrap();
        let backprop = report
            .strategies
            .iter()
            .find(|s| s.strategy == "backprop")
            .unwrap();
        assert_eq!(backprop.wins, 1);
        assert_eq!(backprop.combo_wins, 0, "a single is not a combo win");
        assert_eq!(
            report
                .strategies
                .iter()
                .find(|s| s.strategy == "random")
                .unwrap()
                .wins,
            0
        );
    }

    /// A pre-#74 combo win names no members, so the gap is reported, not hidden.
    #[test]
    fn report_counts_an_unattributable_legacy_combo_win() {
        let mut record = experiment(1, true);
        record.candidates = vec![
            prov(CandidateStrategy::Random),
            prov(CandidateStrategy::Backprop),
        ];
        record.winner = Some("combo-000-k2".into());
        record.combo_members = Some(2);
        record.combo_member_indices = None;
        let file = journal_of(&[record]);

        let report = report_from_journal(file.path()).unwrap();
        assert_eq!(report.acceptances, 1);
        assert_eq!(report.combo_acceptances, 1);
        assert_eq!(report.combo_acceptances_unattributed, 1);
        assert!(
            report.strategies.iter().all(|s| s.wins == 0),
            "unknown members must not be guessed at"
        );
    }

    /// Issue #74: Phase-G accepts get their own bucket instead of being dropped.
    #[test]
    fn report_buckets_graft_replay_accepts() {
        use crate::run::{GraftReplayKind, GraftReplayRecord};

        let replay = GraftReplayRecord {
            record: GraftReplayKind::GraftReplay,
            timestamp_unix: 999,
            grafts_applied: 2,
            accepted: true,
            baseline_score: Some(0.40),
            score: Some(0.4000030),
            improvement: Some(3e-6),
            elapsed_ms: 120,
            scorer_successes: 2,
            scorer_failures: 1,
            scorer_calls: None,
            replay_error: None,
        };
        let mut file = NamedTempFile::new().unwrap();
        writeln!(file, "{}", serde_json::to_string(&replay).unwrap()).unwrap();
        writeln!(
            file,
            "{}",
            serde_json::to_string(&experiment(1, false)).unwrap()
        )
        .unwrap();

        let report = report_from_journal(file.path()).unwrap();
        assert_eq!(report.experiments, 1, "a replay line is not an experiment");
        let grafts = report.graft_replay.expect("graft replay bucket");
        assert_eq!(grafts.replays, 1);
        assert_eq!(grafts.accepts, 1);
        assert_eq!(grafts.grafts_applied, 2);
        assert!((grafts.cumulative_improvement - 3e-6).abs() < 1e-15);
        assert_eq!(grafts.scorer_failures, 1);
        assert_eq!(grafts.replay_errors, 0);
    }

    /// A failed replay is surfaced in the bucket rather than passing as clean.
    #[test]
    fn report_surfaces_a_failed_graft_replay() {
        use crate::run::{GraftReplayKind, GraftReplayRecord};

        let replay = GraftReplayRecord {
            record: GraftReplayKind::GraftReplay,
            timestamp_unix: 999,
            grafts_applied: 0,
            accepted: false,
            baseline_score: Some(0.4),
            score: None,
            improvement: None,
            elapsed_ms: 5,
            scorer_successes: 0,
            scorer_failures: 0,
            scorer_calls: None,
            replay_error: Some("graft singles: baseline missing".into()),
        };
        let mut file = NamedTempFile::new().unwrap();
        writeln!(file, "{}", serde_json::to_string(&replay).unwrap()).unwrap();

        let grafts = report_from_journal(file.path())
            .unwrap()
            .graft_replay
            .expect("graft replay bucket");
        assert_eq!(grafts.replays, 1);
        assert_eq!(grafts.accepts, 0);
        assert_eq!(grafts.replay_errors, 1);
        assert_eq!(grafts.cumulative_improvement, 0.0);
    }

    /// A journal with no Phase-G line reports no bucket at all.
    #[test]
    fn report_omits_the_graft_bucket_without_a_replay_line() {
        let file = journal_of(&[experiment(1, false)]);
        assert_eq!(report_from_journal(file.path()).unwrap().graft_replay, None);
    }

    /// A screen-empty experiment: subsample baseline only, no full-corpus score.
    fn screened_empty(number: u64, screen_baseline: f64) -> ExperimentRecord {
        let mut record = experiment(number, false);
        record.scores = BTreeMap::new();
        record.screen_scores = Some({
            let mut m = BTreeMap::new();
            m.insert("baseline".into(), screen_baseline);
            m.insert("candidate-000".into(), screen_baseline - 1e-3);
            m
        });
        record
    }

    /// An experiment that promoted to full-corpus scoring.
    fn promoted(number: u64, baseline: f64, improvement: Option<f64>) -> ExperimentRecord {
        let mut record = experiment(number, improvement.is_some());
        record.baseline_score = baseline;
        record.improvement = improvement;
        record.scores = {
            let mut m = BTreeMap::new();
            m.insert("baseline".into(), baseline);
            m.insert(
                "candidate-000".into(),
                baseline + improvement.unwrap_or(-1e-6),
            );
            m
        };
        record
    }

    /// Issue #113: the report counts which baseline decided each promote call
    /// and never over-claims the saving — the verification call is subtracted.
    #[test]
    fn report_counts_remembered_promote_calls_and_nets_off_verification() {
        let mut fresh = promoted(1, 0.3470, None);
        fresh.baseline_source = Some(BaselineSource::Fresh);
        let mut remembered = promoted(2, 0.3470, None);
        remembered.baseline_source = Some(BaselineSource::Remembered);
        let mut verified = promoted(3, 0.3470, Some(2e-6));
        verified.baseline_source = Some(BaselineSource::RememberedVerified);
        // An experiment whose screen was empty made no promote call at all.
        let empty = screened_empty(4, 0.3475);
        let file = journal_of(&[fresh, remembered, verified, empty]);

        let reuse = report_from_journal(file.path()).unwrap().baseline_reuse;
        assert_eq!(reuse.fresh_promote_calls, 1);
        assert_eq!(reuse.remembered_promote_calls, 2);
        assert_eq!(reuse.verified_accepts, 1);
        assert_eq!(reuse.baseline_scores_saved, 2);
        assert_eq!(reuse.verification_creature_scores, 2);
        assert_eq!(reuse.net_creature_scores_saved, 0);
        assert!((reuse.remembered_fraction - 2.0 / 3.0).abs() < 1e-12);
    }

    /// A journal written before the field existed reports every promote call as
    /// what it was: paired with a freshly scored baseline.
    #[test]
    fn a_pre_113_journal_reports_no_remembered_baselines() {
        let file = journal_of(&[promoted(1, 0.3470, None), promoted(2, 0.3470, None)]);
        let reuse = report_from_journal(file.path()).unwrap().baseline_reuse;
        assert_eq!(reuse.remembered_promote_calls, 0);
        assert_eq!(reuse.net_creature_scores_saved, 0);
        assert_eq!(reuse.remembered_fraction, 0.0);
    }

    /// Issue #84: the opening anchor must never be a 5% screen-sample baseline.
    ///
    /// With `--skip-phase0` the first experiments can all screen empty, and each
    /// records the subsample baseline. Anchoring there subtracts two different
    /// quantities and reports a negative total for a run that only improved.
    #[test]
    fn report_anchors_the_opening_baseline_on_a_full_corpus_score() {
        let file = journal_of(&[
            screened_empty(1, 0.3475),
            promoted(2, 0.3470, None),
            promoted(3, 0.3470, Some(1.322e-6)),
            promoted(4, 0.3470 + 1.322e-6, Some(1.724e-6)),
        ]);

        let report = report_from_journal(file.path()).unwrap();
        let opening = report.opening_baseline_score.expect("full-corpus anchor");
        assert!(
            (opening - 0.3470).abs() < 1e-12,
            "anchored on {opening}, expected the first promoted full-corpus baseline"
        );
        let total = report.total_score_improvement.expect("total improvement");
        assert!(
            (total - 3.046e-6).abs() < 1e-12,
            "total {total} must be the accepted gain, not a sampling artefact"
        );
        assert!(
            total > 0.0,
            "two accepted improvements cannot total negative"
        );
        assert!(report.relative_score_improvement.unwrap() > 0.0);
    }

    /// No full-corpus score anywhere: report `null` rather than a sampled score.
    #[test]
    fn report_leaves_the_opening_baseline_null_without_a_full_corpus_score() {
        let file = journal_of(&[screened_empty(1, 0.3475), screened_empty(2, 0.3480)]);

        let report = report_from_journal(file.path()).unwrap();
        assert_eq!(report.experiments, 2);
        assert_eq!(
            report.opening_baseline_score, None,
            "a screen-sample baseline is not an opening baseline"
        );
        assert_eq!(report.total_score_improvement, None);
        assert_eq!(report.relative_score_improvement, None);
    }

    /// A scorer failure records the incumbent score but no full-corpus batch.
    #[test]
    fn report_skips_a_scorer_failure_when_anchoring_the_opening_baseline() {
        let mut failed = experiment(1, false);
        failed.scorer_error = Some("scorer exited 1".into());
        let file = journal_of(&[failed, promoted(2, 0.3470, Some(2e-6))]);

        let report = report_from_journal(file.path()).unwrap();
        assert_eq!(report.scorer_failures, 1);
        assert!((report.opening_baseline_score.unwrap() - 0.3470).abs() < 1e-12);
        assert!((report.total_score_improvement.unwrap() - 2e-6).abs() < 1e-12);
    }

    #[test]
    fn report_counts_acceptances_and_strategy_rates() {
        let mut file = NamedTempFile::new().unwrap();
        let accepted = ExperimentRecord {
            experiment_number: 1,
            timestamp_unix: 1000,
            seed: Some(1),
            incumbent_id: "x".into(),
            baseline_score: 0.4,
            focus_neuron: "h1".into(),
            focus_neurons: None,
            focus_stats: None,
            candidates: vec![
                prov(CandidateStrategy::Random),
                prov(CandidateStrategy::Backprop),
            ],
            candidates_requested: None,
            batch_limit: None,
            strategy_allocation: None,
            scores: {
                let mut m = BTreeMap::new();
                m.insert("baseline".into(), 0.4);
                m.insert("candidate-000".into(), 0.400002);
                m
            },
            mirror_axis_failures: None,
            follow_up: None,
            neutral_prune: None,
            neighbourhood: None,
            screen_scores: Some({
                let mut m = BTreeMap::new();
                m.insert("baseline".into(), 0.4);
                m.insert("candidate-000".into(), 0.41);
                m.insert("candidate-001".into(), 0.39);
                m
            }),
            screen_tiers: None,
            screen_thresholds: None,
            baseline_source: None,
            winner: Some("candidate-000".into()),
            improvement: Some(2e-6),
            accepted: true,
            analysis_ms: 10,
            memo_hits: 2,
            memo_misses: 0,
            memo_ms_saved: 40,
            scorer_ms: 20,
            scorer_calls: None,
            scorer_error: None,
            combo_members: None,
            combo_member_indices: None,
            combos_scored: None,
            combos_dampened: None,
            combo_dampen: None,
            cache_skipped: None,
            cache_deduplicated: None,
            cache_backfilled: None,
            cache_size: None,
            cache_lookup_ms: None,
            cache_maintenance_ms: None,
            cache_saved_ms: None,
            cache_spent_ms: None,
            cache_net_cumulative_ms: None,
            cache_resident_bytes: None,
            cache_rebuild_ms: None,
        };
        let rejected = ExperimentRecord {
            experiment_number: 2,
            timestamp_unix: 1060,
            seed: Some(1),
            incumbent_id: "x".into(),
            baseline_score: 0.400002,
            focus_neuron: "h1".into(),
            focus_neurons: None,
            focus_stats: None,
            candidates: vec![prov(CandidateStrategy::Random)],
            candidates_requested: None,
            batch_limit: None,
            strategy_allocation: None,
            scores: {
                let mut m = BTreeMap::new();
                m.insert("baseline".into(), 0.400002);
                m.insert("candidate-000".into(), 0.400001);
                m
            },
            mirror_axis_failures: None,
            follow_up: None,
            neutral_prune: None,
            neighbourhood: None,
            screen_scores: None,
            screen_tiers: None,
            screen_thresholds: None,
            baseline_source: None,
            winner: None,
            improvement: None,
            accepted: false,
            analysis_ms: 5,
            memo_hits: 0,
            memo_misses: 2,
            memo_ms_saved: 0,
            scorer_ms: 15,
            scorer_calls: None,
            scorer_error: None,
            combo_members: None,
            combo_member_indices: None,
            combos_scored: None,
            combos_dampened: None,
            combo_dampen: None,
            cache_skipped: None,
            cache_deduplicated: None,
            cache_backfilled: None,
            cache_size: None,
            cache_lookup_ms: None,
            cache_maintenance_ms: None,
            cache_saved_ms: None,
            cache_spent_ms: None,
            cache_net_cumulative_ms: None,
            cache_resident_bytes: None,
            cache_rebuild_ms: None,
        };
        writeln!(file, "{}", serde_json::to_string(&accepted).unwrap()).unwrap();
        writeln!(file, "{}", serde_json::to_string(&rejected).unwrap()).unwrap();
        let report = report_from_journal(file.path()).unwrap();
        assert_eq!(report.experiments, 2);
        assert_eq!(report.acceptances, 1);
        assert_eq!(report.screen_candidates_scored, 2);
        assert_eq!(report.candidates_scored, 2); // 1 + 1 promote candidates
        assert!(report.projected_batches_per_45_min > 0.0);
        assert_eq!(report.improvement_series.len(), 2);
        assert_eq!(report.focus_history.len(), 1);
        assert_eq!(report.focus_history[0].accepts, 1);
        let random = report
            .strategies
            .iter()
            .find(|s| s.strategy == "random")
            .unwrap();
        assert_eq!(random.appearances_total, 2);
        assert_eq!(random.wins, 1);
        assert!((random.acceptance_rate - 0.5).abs() < 1e-12);
        let backprop = report
            .strategies
            .iter()
            .find(|s| s.strategy == "backprop")
            .unwrap();
        assert_eq!(backprop.wins, 0);
        assert_eq!(backprop.appearances_total, 1);
        assert_eq!(backprop.appearances_in_accepted, 1);
    }

    /// Issue #110: `report` carries the screen-versus-full-corpus calibration,
    /// paired from the two score maps the journal already holds.
    #[test]
    fn report_calibrates_the_screen_against_the_full_corpus() {
        let mut promoted = experiment(1, false);
        promoted.screen_scores = Some({
            let mut m = BTreeMap::new();
            m.insert("baseline".into(), 0.40);
            m.insert("candidate-000".into(), 0.40 + 1e-5);
            m.insert("candidate-001".into(), 0.40 + 2e-5);
            // Screened, never promoted: no full score to pair with.
            m.insert("candidate-002".into(), 0.40 - 1e-5);
            m
        });
        promoted.scores = {
            let mut m = BTreeMap::new();
            m.insert("baseline".into(), 0.50);
            m.insert("candidate-000".into(), 0.50 + 2e-6);
            m.insert("candidate-001".into(), 0.50 - 3e-6);
            m
        };
        let file = journal_of(&[promoted, screened_empty(2, 0.3475)]);

        let calibration = report_from_journal(file.path()).unwrap().screen_calibration;
        assert!(calibration.screen_enabled);
        assert_eq!(calibration.experiments_screened, 2);
        assert_eq!(calibration.paired_candidates, 2);
        // candidate-002 plus the screen-empty experiment's own candidate.
        assert_eq!(calibration.screen_only_candidates, 2);
        assert_eq!(calibration.full_only_candidates, 0);
        assert_eq!(calibration.promoted_improved, 1);
        assert_eq!(calibration.promoted_worse, 1);
        assert!((calibration.promotion_precision.unwrap() - 0.5).abs() < 1e-12);
        // Two pairs is below the three the coefficient needs.
        assert_eq!(calibration.spearman, None);
        assert_eq!(calibration.pairs.len(), 2);
        assert!((calibration.pairs[0].screen_delta - 1e-5).abs() < 1e-15);
        assert!((calibration.pairs[0].full_delta - 2e-6).abs() < 1e-15);
    }

    /// A journal with screening disabled reports "not applicable", not a
    /// fabricated correlation — and `report` still produces every other field.
    #[test]
    fn report_reads_a_journal_with_no_screen_phase() {
        let file = journal_of(&[promoted(1, 0.3470, Some(2e-6))]);

        let report = report_from_journal(file.path()).unwrap();
        assert_eq!(report.experiments, 1);
        let calibration = report.screen_calibration;
        assert!(!calibration.screen_enabled);
        assert_eq!(calibration.experiments_without_screen, 1);
        assert_eq!(calibration.spearman, None);
        assert_eq!(calibration.promotion_precision, None);
        assert!(calibration.pairs.is_empty());
    }

    /// Issue #110: the run header's knobs are quoted beside the calibration, so
    /// a threshold recommendation names the gate it was measured under.
    #[test]
    fn report_quotes_the_screen_knobs_from_the_run_header() {
        use crate::run::{RunConfigRecord, RunHeaderRecord, SeedSource};

        let mut file = NamedTempFile::new().unwrap();
        let header = RunHeaderRecord::new(
            42,
            SeedSource::Drawn,
            RunConfigRecord::from_config(
                &crate::config::LamarckConfig::default(),
                crate::baseline::DEFAULT_BASELINE_DRIFT_EPSILON,
            ),
            1000,
        );
        writeln!(file, "{}", serde_json::to_string(&header).unwrap()).unwrap();
        writeln!(
            file,
            "{}",
            serde_json::to_string(&experiment(1, false)).unwrap()
        )
        .unwrap();

        let calibration = report_from_journal(file.path()).unwrap().screen_calibration;
        assert_eq!(
            calibration.screen_sample_rate,
            Some(crate::config::DEFAULT_SCREEN_SAMPLE_RATE)
        );
        assert_eq!(
            calibration.promote_threshold,
            Some(crate::config::DEFAULT_SCREEN_PROMOTE_THRESHOLD)
        );
        assert_eq!(
            calibration.accept_bar,
            Some(crate::config::DEFAULT_MIN_IMPROVEMENT)
        );
    }

    /// Issue #106: the memo's value is auditable from the journal.
    #[test]
    fn report_totals_the_analysis_memo_economics() {
        // 2 hits saving 40ms in experiment one, 2 misses in experiment two.
        let mut hitting = experiment(1, false);
        hitting.analysis_ms = 60;
        hitting.memo_hits = 2;
        hitting.memo_ms_saved = 40;
        let mut missing = experiment(2, false);
        missing.analysis_ms = 100;
        missing.memo_misses = 2;
        let file = journal_of(&[hitting, missing]);

        let memo = report_from_journal(file.path()).unwrap().analysis_memo;
        assert_eq!(memo.hits, 2);
        assert_eq!(memo.misses, 2);
        assert_eq!(memo.ms_saved, 40);
        assert!((memo.hit_rate - 0.5).abs() < 1e-12);
        // 40 saved against 160 measured + 40 saved.
        assert!((memo.analysis_ms_saved_fraction - 0.2).abs() < 1e-12);
    }

    /// A journal written before the memo existed must report zeros, not fail.
    #[test]
    fn report_reads_a_pre_memo_journal_as_zero_savings() {
        let mut line = serde_json::to_value(experiment(1, false)).unwrap();
        let map = line.as_object_mut().unwrap();
        map.remove("memoHits");
        map.remove("memoMisses");
        map.remove("memoMsSaved");
        let mut file = NamedTempFile::new().unwrap();
        writeln!(file, "{line}").unwrap();

        let memo = report_from_journal(file.path()).unwrap().analysis_memo;
        assert_eq!(memo.hits, 0);
        assert_eq!(memo.misses, 0);
        assert_eq!(memo.ms_saved, 0);
        assert_eq!(memo.hit_rate, 0.0);
    }

    /// One half of a mirrored pair, as the generator stamps it (issue #203).
    fn mirrored(axis: &str, delta: f64, role: crate::mirror::MirrorRole) -> CandidateProvenance {
        CandidateProvenance {
            mirror: Some(crate::mirror::MirrorPair {
                axis: axis.into(),
                delta,
                role,
            }),
            ..prov(CandidateStrategy::StatsBias)
        }
    }

    /// An experiment whose batch is one mirrored pair, screened together.
    fn paired_experiment(
        number: u64,
        axis: &str,
        original_delta: f64,
        mirror_delta: f64,
    ) -> ExperimentRecord {
        use crate::mirror::MirrorRole;
        let mut record = experiment(number, false);
        record.candidates = vec![
            mirrored(axis, 0.05, MirrorRole::Original),
            mirrored(axis, -0.05, MirrorRole::Mirror),
        ];
        record.screen_scores = Some(BTreeMap::from([
            ("baseline".to_string(), 0.5),
            ("candidate-000".to_string(), 0.5 + original_delta),
            ("candidate-001".to_string(), 0.5 + mirror_delta),
        ]));
        record
    }

    /// Issue #203 acceptance: `report` states how often the `−δ` twin won a
    /// batch the `+δ` proposal lost — the direct measure of what mirroring
    /// bought, without which the change cannot be judged on its own evidence.
    #[test]
    fn report_states_the_mirror_win_rate_and_axis_retirements() {
        // The mirror rescues the first pair; the second loses in both
        // directions and retires its axis; the third is won outright by the
        // original, so it is not a rescue opportunity at all.
        let rescued = paired_experiment(1, "bias:h1", -0.01, 0.02);
        let mut dead = paired_experiment(2, "weight:h1->o1", -0.01, -0.02);
        dead.mirror_axis_failures = Some(vec!["weight:h1->o1".to_string()]);
        let won = paired_experiment(3, "bias:o1", 0.03, -0.03);
        let file = journal_of(&[rescued, dead, won]);

        let mirror = report_from_journal(file.path()).unwrap().mirror;
        assert_eq!(mirror.pairs_scored, 3);
        assert_eq!(mirror.original_lost, 2);
        assert_eq!(mirror.mirror_won_when_original_lost, 1);
        assert_eq!(mirror.both_lost, 1);
        assert!((mirror.mirror_win_rate - 0.5).abs() < 1e-12);
        assert_eq!(mirror.axes_retired, 1);
    }

    /// A follow-up probe, as the plan stamps it (issue #219).
    fn probe(parent_experiment: u64) -> CandidateProvenance {
        CandidateProvenance {
            neighbourhood: None,
            follow_up: Some(crate::followup::FollowUpLink {
                parent_experiment,
                parent_winner: "candidate-000".into(),
                parent_strategy: CandidateStrategy::StructuralAdd,
                probe: "weight:h1->o1 step 1".into(),
            }),
            ..prov(CandidateStrategy::FollowUp)
        }
    }

    /// Issue #219 acceptance: the report prices the burst against the ordinary
    /// trials it ran beside, so the A/B can be read off one journal.
    #[test]
    fn report_separates_follow_up_trials_from_ordinary_ones() {
        // Experiment 1: four ordinary candidates, one wins.
        let mut ordinary = experiment(1, true);
        ordinary.candidates = vec![prov(CandidateStrategy::Random); 4];
        ordinary.improvement = Some(4e-6);
        ordinary.analysis_ms = 100;
        ordinary.scorer_ms = 300;

        // Experiment 2: two ordinary candidates plus a two-probe burst, and a
        // probe wins.
        let mut burst = experiment(2, true);
        burst.candidates = vec![
            prov(CandidateStrategy::Random),
            prov(CandidateStrategy::Random),
            probe(1),
            probe(1),
        ];
        burst.follow_up = Some(crate::followup::FollowUpBurst {
            parent_experiment: 1,
            parent_winner: "candidate-000".into(),
            candidates: 2,
            remaining: 0,
        });
        burst.winner = Some("candidate-002".into());
        burst.combo_member_indices = Some(vec![2]);
        burst.improvement = Some(1e-6);
        burst.analysis_ms = 100;
        burst.scorer_ms = 300;

        let file = journal_of(&[ordinary, burst]);
        let follow_up = report_from_journal(file.path()).unwrap().follow_up;

        assert_eq!(follow_up.bursts, 1);
        assert_eq!(follow_up.burst_experiments, 1);
        assert_eq!(follow_up.followup_candidates, 2);
        assert_eq!(follow_up.ordinary_candidates, 6);
        assert_eq!(follow_up.followup_accepts, 1);
        assert_eq!(follow_up.ordinary_accepts, 1);
        assert_eq!(follow_up.mixed_accepts, 0);
        assert!((follow_up.followup_improvement - 1e-6).abs() < 1e-18);
        assert!((follow_up.ordinary_improvement - 4e-6).abs() < 1e-18);
        // Experiment 2 apportions its 400ms half and half; experiment 1's 400ms
        // is all ordinary.
        assert!((follow_up.followup_ms - 200.0).abs() < 1e-9);
        assert!((follow_up.ordinary_ms - 600.0).abs() < 1e-9);
        // The A/B: gain per wall hour, each arm against its own apportioned time.
        let followup_rate = follow_up
            .followup_gain_per_wall_hour
            .expect("the follow-up arm ran");
        let ordinary_rate = follow_up
            .ordinary_gain_per_wall_hour
            .expect("the ordinary arm ran");
        assert!((followup_rate - 1e-6 / (200.0 / 3_600_000.0)).abs() < 1e-9);
        assert!((ordinary_rate - 4e-6 / (600.0 / 3_600_000.0)).abs() < 1e-9);
    }

    /// A burst spread over two experiments is one burst, not two (issue #219).
    #[test]
    fn a_burst_spanning_two_experiments_counts_once() {
        let slice = |number: u64, remaining: usize| {
            let mut record = experiment(number, false);
            record.candidates = vec![probe(1)];
            record.follow_up = Some(crate::followup::FollowUpBurst {
                parent_experiment: 1,
                parent_winner: "candidate-000".into(),
                candidates: 1,
                remaining,
            });
            record
        };
        let file = journal_of(&[slice(2, 1), slice(3, 0)]);

        let follow_up = report_from_journal(file.path()).unwrap().follow_up;
        assert_eq!(follow_up.bursts, 1, "one win, one burst");
        assert_eq!(
            follow_up.burst_experiments, 2,
            "spread over two experiments"
        );
    }

    /// A combo spanning both arms is credited to neither (issue #219).
    #[test]
    fn a_mixed_winner_is_credited_to_neither_arm() {
        let mut mixed = experiment(1, true);
        mixed.candidates = vec![prov(CandidateStrategy::Random), probe(0)];
        mixed.winner = Some("combo-000-k2".into());
        mixed.combo_member_indices = Some(vec![0, 1]);
        mixed.improvement = Some(3e-6);

        let follow_up = report_from_journal(journal_of(&[mixed]).path())
            .unwrap()
            .follow_up;
        assert_eq!(follow_up.mixed_accepts, 1);
        assert_eq!(follow_up.followup_accepts, 0);
        assert_eq!(follow_up.ordinary_accepts, 0);
        assert_eq!(follow_up.followup_improvement, 0.0);
        assert_eq!(follow_up.ordinary_improvement, 0.0);
    }

    /// An accept whose members cannot be resolved is credited to neither arm.
    #[test]
    fn an_unresolvable_winner_is_counted_as_unattributed() {
        // A pre-#74 journal names only a merged combo stem: no member indices,
        // so neither arm can claim it.
        let mut legacy = experiment(1, true);
        legacy.candidates = vec![prov(CandidateStrategy::Random), probe(0)];
        legacy.winner = Some("combo-000-k2".into());
        legacy.combo_member_indices = None;
        legacy.improvement = Some(2e-6);

        let follow_up = report_from_journal(journal_of(&[legacy]).path())
            .unwrap()
            .follow_up;
        assert_eq!(follow_up.unattributed_accepts, 1);
        assert_eq!(follow_up.followup_accepts, 0);
        assert_eq!(follow_up.ordinary_accepts, 0);
        assert_eq!(follow_up.followup_improvement, 0.0);
        assert_eq!(follow_up.ordinary_improvement, 0.0);
    }

    /// A journal from `--followup-candidates 0` — or from before #219 — reports
    /// every candidate as ordinary and no follow-up rate at all.
    #[test]
    fn report_reads_a_journal_without_follow_ups_as_the_off_arm() {
        let line = serde_json::to_value(experiment(1, true)).unwrap();
        assert!(
            line.get("followUp").is_none(),
            "an off-arm experiment writes no followUp field"
        );
        let mut file = NamedTempFile::new().unwrap();
        writeln!(file, "{line}").unwrap();

        let follow_up = report_from_journal(file.path()).unwrap().follow_up;
        assert_eq!(follow_up.bursts, 0);
        assert_eq!(follow_up.followup_candidates, 0);
        assert_eq!(follow_up.ordinary_candidates, 1);
        assert_eq!(follow_up.ordinary_accepts, 1);
        assert!(
            follow_up.followup_gain_per_wall_hour.is_none(),
            "an arm that never ran has no rate, not a zero one"
        );
    }

    /// A candidate aimed at a region member, as the run stamps it (#222).
    fn adjacent_candidate(root: &str, member: &str) -> CandidateProvenance {
        CandidateProvenance {
            focus_neuron: member.into(),
            neighbourhood: Some(crate::neighbourhood::NeighbourhoodLink {
                root_focus: root.into(),
                member: member.into(),
                hops: 1,
                role: crate::neighbourhood::NeighbourhoodRole::Predecessor,
            }),
            ..prov(CandidateStrategy::StatsWeight)
        }
    }

    /// A candidate aimed at the root of a derived region (issue #222).
    fn root_candidate(root: &str) -> CandidateProvenance {
        CandidateProvenance {
            focus_neuron: root.into(),
            neighbourhood: Some(crate::neighbourhood::NeighbourhoodLink {
                root_focus: root.into(),
                member: root.into(),
                hops: 0,
                role: crate::neighbourhood::NeighbourhoodRole::Root,
            }),
            ..prov(CandidateStrategy::StatsWeight)
        }
    }

    /// Issue #222 acceptance: the report prices the neighbourhood arm against
    /// the isolated one on wins per wall hour, and says where the follow-on
    /// wins of an expanded experiment actually landed.
    #[test]
    fn report_compares_neighbourhood_focus_against_isolated_focus() {
        // Experiment 1: four isolated candidates, one wins.
        let mut isolated = experiment(1, true);
        isolated.candidates = vec![prov(CandidateStrategy::Random); 4];
        isolated.improvement = Some(4e-6);
        isolated.analysis_ms = 100;
        isolated.scorer_ms = 300;

        // Experiment 2: the focus expanded — two candidates on the root, two on
        // an adjacent member, and the adjacent structure wins.
        let mut expanded = experiment(2, true);
        expanded.candidates = vec![
            root_candidate("o1"),
            root_candidate("o1"),
            adjacent_candidate("o1", "h1"),
            adjacent_candidate("o1", "h1"),
        ];
        expanded.neighbourhood = Some(crate::neighbourhood::NeighbourhoodExpansion {
            root_focus: "o1".into(),
            accepts: 1,
            members: vec!["h1".into()],
            grown: Vec::new(),
            edges: 1,
            radius: 1,
            remaining: 1,
        });
        expanded.winner = Some("candidate-002".into());
        expanded.combo_member_indices = Some(vec![2]);
        expanded.improvement = Some(1e-6);
        expanded.analysis_ms = 100;
        expanded.scorer_ms = 300;

        let file = journal_of(&[isolated, expanded]);
        let region = report_from_journal(file.path()).unwrap().neighbourhood;

        assert_eq!(region.expansions, 1);
        assert_eq!(region.roots, 1);
        assert_eq!(region.members, 1);
        assert_eq!(region.neighbourhood_candidates, 2);
        assert_eq!(region.isolated_candidates, 6);
        assert_eq!(region.neighbourhood_accepts, 1);
        assert_eq!(region.isolated_accepts, 1);
        assert_eq!(region.mixed_accepts, 0);
        // Where the follow-on landed: adjacent structure, not the root.
        assert_eq!(region.adjacent_accepts, 1);
        assert_eq!(region.root_accepts, 0);
        // Experiment 2 apportions its 400ms half and half; experiment 1's is
        // all isolated.
        assert!((region.neighbourhood_ms - 200.0).abs() < 1e-9);
        assert!((region.isolated_ms - 600.0).abs() < 1e-9);
        // The A/B: wins and gain per wall hour, each arm on its own time.
        let adjacent_wins = region
            .neighbourhood_wins_per_wall_hour
            .expect("the neighbourhood arm ran");
        let isolated_wins = region
            .isolated_wins_per_wall_hour
            .expect("the isolated arm ran");
        assert!((adjacent_wins - 1.0 / (200.0 / 3_600_000.0)).abs() < 1e-6);
        assert!((isolated_wins - 1.0 / (600.0 / 3_600_000.0)).abs() < 1e-6);
        let adjacent_gain = region
            .neighbourhood_gain_per_wall_hour
            .expect("the neighbourhood arm ran");
        assert!((adjacent_gain - 1e-6 / (200.0 / 3_600_000.0)).abs() < 1e-9);
    }

    /// A win on the root of an expanded experiment is reported as such (#222).
    #[test]
    fn a_win_on_the_original_focus_is_reported_separately() {
        let mut expanded = experiment(1, true);
        expanded.candidates = vec![root_candidate("o1"), adjacent_candidate("o1", "h1")];
        expanded.neighbourhood = Some(crate::neighbourhood::NeighbourhoodExpansion {
            root_focus: "o1".into(),
            accepts: 2,
            members: vec!["h1".into()],
            grown: Vec::new(),
            edges: 1,
            radius: 1,
            remaining: 0,
        });
        expanded.winner = Some("candidate-000".into());
        expanded.combo_member_indices = Some(vec![0]);
        expanded.improvement = Some(2e-6);

        let region = report_from_journal(journal_of(&[expanded]).path())
            .unwrap()
            .neighbourhood;
        assert_eq!(region.root_accepts, 1);
        assert_eq!(region.adjacent_accepts, 0);
        assert_eq!(region.isolated_accepts, 1, "the root is the isolated arm");
    }

    /// A combo merging a root candidate with an adjacent one is credited to
    /// neither arm (issue #222).
    #[test]
    fn a_winner_spanning_root_and_adjacent_members_is_credited_to_neither() {
        let mut mixed = experiment(1, true);
        mixed.candidates = vec![root_candidate("o1"), adjacent_candidate("o1", "h1")];
        mixed.winner = Some("combo-000-k2".into());
        mixed.combo_member_indices = Some(vec![0, 1]);
        mixed.improvement = Some(3e-6);

        let region = report_from_journal(journal_of(&[mixed]).path())
            .unwrap()
            .neighbourhood;
        assert_eq!(region.mixed_accepts, 1);
        assert_eq!(region.neighbourhood_accepts, 0);
        assert_eq!(region.isolated_accepts, 0);
        assert_eq!(region.neighbourhood_improvement, 0.0);
        assert_eq!(region.isolated_improvement, 0.0);
    }

    /// A follow-up probe (issue #219) is priced in neither #222 arm.
    ///
    /// A probe carries no region link, so folding it into the isolated arm
    /// would credit the #219 burst's win — and charge its scorer time — to the
    /// arm this A/B is judging.
    #[test]
    fn a_follow_up_probe_is_excluded_from_both_arms() {
        let mut expanded = experiment(1, true);
        expanded.candidates = vec![
            root_candidate("o1"),
            adjacent_candidate("o1", "h1"),
            probe(0),
            probe(0),
        ];
        expanded.neighbourhood = Some(crate::neighbourhood::NeighbourhoodExpansion {
            root_focus: "o1".into(),
            accepts: 1,
            members: vec!["h1".into()],
            grown: Vec::new(),
            edges: 1,
            radius: 1,
            remaining: 0,
        });
        expanded.winner = Some("candidate-002".into());
        expanded.combo_member_indices = Some(vec![2]);
        expanded.improvement = Some(5e-6);
        expanded.analysis_ms = 100;
        expanded.scorer_ms = 300;

        let region = report_from_journal(journal_of(&[expanded]).path())
            .unwrap()
            .neighbourhood;
        assert_eq!(region.excluded_candidates, 2);
        assert_eq!(region.neighbourhood_candidates, 1);
        assert_eq!(region.isolated_candidates, 1);
        assert_eq!(region.excluded_accepts, 1, "the probe's win is its own");
        assert_eq!(region.neighbourhood_accepts, 0);
        assert_eq!(region.isolated_accepts, 0);
        assert_eq!(region.root_accepts, 0, "the win did not land on the root");
        assert_eq!(region.adjacent_accepts, 0);
        assert_eq!(region.neighbourhood_improvement, 0.0);
        assert_eq!(region.isolated_improvement, 0.0);
        // The probes' half of the 400ms is charged to neither arm.
        assert!((region.excluded_ms - 200.0).abs() < 1e-9);
        assert!((region.neighbourhood_ms - 100.0).abs() < 1e-9);
        assert!((region.isolated_ms - 100.0).abs() < 1e-9);
    }

    /// A win by another drawn focus is not reported as a win on the root.
    ///
    /// Under `--focus-count K > 1` an expanded experiment also carries
    /// candidates from focuses outside the region. They are isolated trials,
    /// but they did not land on the root, and saying they did would answer the
    /// issue's follow-on question with a neuron the region never held.
    #[test]
    fn a_win_by_another_drawn_focus_is_not_credited_to_the_root() {
        let mut expanded = experiment(1, true);
        let other_focus = CandidateProvenance {
            focus_neuron: "h9".into(),
            ..prov(CandidateStrategy::StatsBias)
        };
        expanded.candidates = vec![root_candidate("o1"), other_focus];
        expanded.neighbourhood = Some(crate::neighbourhood::NeighbourhoodExpansion {
            root_focus: "o1".into(),
            accepts: 1,
            members: vec!["h1".into()],
            grown: Vec::new(),
            edges: 1,
            radius: 1,
            remaining: 0,
        });
        expanded.winner = Some("candidate-001".into());
        expanded.combo_member_indices = Some(vec![1]);
        expanded.improvement = Some(2e-6);

        let region = report_from_journal(journal_of(&[expanded]).path())
            .unwrap()
            .neighbourhood;
        assert_eq!(region.isolated_accepts, 1, "still an isolated trial");
        assert_eq!(
            region.root_accepts, 0,
            "the win landed on a neuron the region never held"
        );
        assert_eq!(region.adjacent_accepts, 0);
    }

    /// One root expanding twice is one root: the anti-monopoly reading (#222).
    #[test]
    fn a_root_expanding_across_experiments_counts_once() {
        let slice = |number: u64, remaining: usize| {
            let mut record = experiment(number, false);
            record.candidates = vec![adjacent_candidate("o1", "h1")];
            record.neighbourhood = Some(crate::neighbourhood::NeighbourhoodExpansion {
                root_focus: "o1".into(),
                accepts: 1,
                members: vec!["h1".into()],
                grown: Vec::new(),
                edges: 1,
                radius: 1,
                remaining,
            });
            record
        };
        let region = report_from_journal(journal_of(&[slice(2, 1), slice(3, 0)]).path())
            .unwrap()
            .neighbourhood;
        assert_eq!(region.expansions, 2);
        assert_eq!(region.roots, 1, "one root, twice");
    }

    /// A journal from `--focus-neighbourhood-neurons 0` — or from before #222 —
    /// reports every candidate as isolated and no neighbourhood rate at all.
    #[test]
    fn report_reads_a_journal_without_regions_as_the_isolated_arm() {
        let line = serde_json::to_value(experiment(1, true)).unwrap();
        assert!(
            line.get("neighbourhood").is_none(),
            "an off-arm experiment writes no neighbourhood field"
        );
        let mut file = NamedTempFile::new().unwrap();
        writeln!(file, "{line}").unwrap();

        let region = report_from_journal(file.path()).unwrap().neighbourhood;
        assert_eq!(region.expansions, 0);
        assert_eq!(region.neighbourhood_candidates, 0);
        assert_eq!(region.isolated_candidates, 1);
        assert_eq!(region.isolated_accepts, 1);
        assert!(
            region.neighbourhood_wins_per_wall_hour.is_none(),
            "an arm that never ran has no rate, not a zero one"
        );
    }

    /// A journal from `--no-mirrored-sampling` — or from before #203 — carries
    /// no pair metadata, and must report zeros rather than fail to parse.
    #[test]
    fn report_reads_an_unmirrored_journal_as_zero_pairs() {
        let line = serde_json::to_value(experiment(1, false)).unwrap();
        let object = line.as_object().unwrap();
        assert!(
            object.get("mirrorAxisFailures").is_none(),
            "an experiment that retired no axis must not write the field"
        );
        assert!(
            !object["candidates"][0]
                .as_object()
                .unwrap()
                .contains_key("mirror"),
            "an unpaired candidate must not write pair metadata"
        );
        let mut file = NamedTempFile::new().unwrap();
        writeln!(file, "{line}").unwrap();

        let mirror = report_from_journal(file.path()).unwrap().mirror;
        assert_eq!(mirror, crate::mirror::MirrorStats::default());
        assert_eq!(mirror.mirror_win_rate, 0.0);
    }
}
