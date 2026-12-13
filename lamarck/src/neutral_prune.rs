//! Neutral-perturbation pruning experiment (issue #305, opt-in `--neutral-prune`).
//!
//! Hypothesis: when an already-scored single-synapse weight perturbation (any
//! strategy, including mirrored pairs) materially changes an edge's weight yet
//! leaves the paired raw prediction `error` unchanged against the exact
//! incumbent baseline in the same scorer batch, the edge may be redundant. It
//! becomes a suspect for a *compensated* removal: `neat_core::prune_synapse`
//! folds the edge's mean contribution into the target bias.
//!
//! No new scan stage and no new random probes are involved: the evidence is a
//! by-product of scores the run has already paid for. Nothing here bypasses the
//! screen, the promote gate, or the acceptance rule; a nominated removal is one
//! ordinary candidate that must still win on the full corpus.
//!
//! An edge with no native source statistics is never hinted: a zero mean is
//! never guessed.

use crate::candidates::{Candidate, CandidateProvenance, CandidateStrategy};
use crate::scorer::ScoreResult;
use neat_core::{CreatureExport, PruneStats, SynapseKey, parse_synapse_type, prune_synapse};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

/// Native activation statistics of one edge's source neuron.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeSourceStats {
    /// Source activation mean.
    pub mean: f64,
    /// Source activation standard deviation.
    pub std_dev: f64,
}

/// Source statistics keyed by `(from_uuid, to_uuid)`.
pub type SourceStatsMap = HashMap<(String, String), EdgeSourceStats>;

/// The creature's frozen set: frozen neurons and frozen synapses.
///
/// Used to keep frozen structure out of removal (issue #305: [`Self::blocks`]
/// covers frozen synapses and any synapse into or out of a frozen neuron) and
/// to re-attach `"frozen": true` to written creatures (issue #313), and to
/// refuse any candidate that breaks the frozen contract ([`Self::breach`],
/// issue #318).
///
/// `CreatureExport` carries no `frozen` flag, so the set is read once from the
/// raw creature JSON, using the same `frozen` keys on `neurons[]` and
/// `synapses[]` that neat-core's compaction tags honour. Edges are identified
/// by `(fromUUID, toUUID, type)` and neurons by uuid, both stable across a run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FrozenEdges {
    neurons: HashSet<String>,
    synapses: HashSet<(String, String, Option<String>)>,
}

impl FrozenEdges {
    /// Parse the frozen flags from raw creature JSON (missing or unparsable →
    /// nothing frozen).
    pub fn from_creature_json(text: &str) -> Self {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(text) else {
            return Self::default();
        };
        let flagged =
            |v: &serde_json::Value| v.get("frozen").and_then(|f| f.as_bool()) == Some(true);
        let text_of = |v: &serde_json::Value, key: &str| {
            v.get(key).and_then(|s| s.as_str()).map(str::to_string)
        };
        let mut out = Self::default();
        if let Some(neurons) = value.get("neurons").and_then(|v| v.as_array()) {
            for n in neurons.iter().filter(|n| flagged(n)) {
                if let Some(uuid) = text_of(n, "uuid") {
                    out.neurons.insert(uuid);
                }
            }
        }
        if let Some(synapses) = value.get("synapses").and_then(|v| v.as_array()) {
            for s in synapses.iter().filter(|s| flagged(s)) {
                if let (Some(from), Some(to)) = (text_of(s, "fromUUID"), text_of(s, "toUUID")) {
                    out.synapses.insert((from, to, text_of(s, "type")));
                }
            }
        }
        out
    }

    /// True when the edge is frozen or touches a frozen neuron.
    pub fn blocks(&self, from_uuid: &str, to_uuid: &str, synapse_type: &Option<String>) -> bool {
        self.is_frozen_neuron(from_uuid)
            || self.is_frozen_neuron(to_uuid)
            || self.is_frozen_synapse(from_uuid, to_uuid, synapse_type)
    }

    /// True when the neuron with this uuid is itself flagged frozen.
    pub fn is_frozen_neuron(&self, uuid: &str) -> bool {
        self.neurons.contains(uuid)
    }

    /// True when exactly this `(from, to, type)` synapse is flagged frozen.
    pub fn is_frozen_synapse(
        &self,
        from_uuid: &str,
        to_uuid: &str,
        synapse_type: &Option<String>,
    ) -> bool {
        self.synapses.contains(&(
            from_uuid.to_string(),
            to_uuid.to_string(),
            synapse_type.clone(),
        ))
    }

    /// True when nothing is frozen.
    pub fn is_empty(&self) -> bool {
        self.neurons.is_empty() && self.synapses.is_empty()
    }

    /// Why `candidate` breaks the frozen contract against `incumbent`, or `None` (issue #318).
    ///
    /// A frozen neuron stays, with its type and squash. No synapse on frozen
    /// structure ([`Self::blocks`]) is added, removed or retargeted. A frozen
    /// value (a frozen neuron's bias or a frozen synapse's weight) changes only
    /// in an explicit caller-supplied `refit`: exactly one finite value, on
    /// the target the caller named, equal to the value the caller supplied.
    /// With `refit == None` (ordinary optimisation) no frozen value may change.
    pub fn breach(
        &self,
        incumbent: &CreatureExport,
        candidate: &CreatureExport,
        refit: Option<&FrozenRefit>,
    ) -> Option<String> {
        if let Some(r) = refit {
            if !r.value.is_finite() {
                return Some(format!("refit of {} is non-finite", r.target));
            }
            if !self.holds_value(incumbent, &r.target) {
                return Some(format!("refit targets {}, which is not frozen", r.target));
            }
        }
        if self.is_empty() {
            return None;
        }
        let cand_neurons: HashMap<&str, &neat_core::NeuronExport> = candidate
            .neurons
            .iter()
            .map(|n| (n.uuid.as_str(), n))
            .collect();
        let mut changed: Vec<(FrozenTarget, f64)> = Vec::new();
        let mut note = |target: FrozenTarget, before: f64, after: f64| {
            if !(before == after) {
                changed.push((target, after));
            }
        };
        for n in incumbent
            .neurons
            .iter()
            .filter(|n| self.is_frozen_neuron(&n.uuid))
        {
            let Some(c) = cand_neurons.get(n.uuid.as_str()) else {
                return Some(format!("removes frozen neuron {}", n.uuid));
            };
            if c.neuron_type != n.neuron_type {
                return Some(format!("changes the type of frozen neuron {}", n.uuid));
            }
            if c.squash != n.squash {
                return Some(format!("changes the squash of frozen neuron {}", n.uuid));
            }
            note(FrozenTarget::Bias(n.uuid.clone()), n.bias, c.bias);
        }

        let guarded = |s: &'_ neat_core::SynapseExport| {
            self.blocks(&s.from_uuid, &s.to_uuid, &s.synapse_type)
        };
        let key = |s: &'_ neat_core::SynapseExport| -> (String, String, Option<String>) {
            (
                s.from_uuid.clone(),
                s.to_uuid.clone(),
                s.synapse_type.clone(),
            )
        };
        let cand_edges: HashMap<(String, String, Option<String>), f64> = candidate
            .synapses
            .iter()
            .filter(|s| guarded(s))
            .map(|s| (key(s), s.weight))
            .collect();
        let mut inc_edges: HashSet<(String, String, Option<String>)> = HashSet::new();
        for s in incumbent.synapses.iter().filter(|s| guarded(s)) {
            let k = key(s);
            match cand_edges.get(&k) {
                None => {
                    return Some(format!(
                        "removes or retargets synapse {} -> {} on frozen structure",
                        s.from_uuid, s.to_uuid
                    ));
                }
                Some(&after) => {
                    if self.is_frozen_synapse(&s.from_uuid, &s.to_uuid, &s.synapse_type) {
                        note(
                            FrozenTarget::Weight {
                                from_uuid: s.from_uuid.clone(),
                                to_uuid: s.to_uuid.clone(),
                                synapse_type: s.synapse_type.clone(),
                            },
                            s.weight,
                            after,
                        );
                    }
                }
            }
            inc_edges.insert(k);
        }
        for s in candidate.synapses.iter().filter(|s| guarded(s)) {
            if !inc_edges.contains(&key(s)) {
                return Some(format!(
                    "adds synapse {} -> {} on frozen structure",
                    s.from_uuid, s.to_uuid
                ));
            }
        }

        let Some(refit) = refit else {
            return changed
                .first()
                .map(|(target, _)| format!("changes {target} outside an explicit refit"));
        };
        match changed.as_slice() {
            [] => None,
            [(target, after)] if *target == refit.target && *after == refit.value => None,
            [(target, _)] => Some(format!(
                "changes {target}, not the requested refit of {} to {}",
                refit.target, refit.value
            )),
            many => Some(format!(
                "changes {} frozen values in one candidate; a refit carries one",
                many.len()
            )),
        }
    }

    /// True when `target` names a frozen value that `incumbent` holds.
    fn holds_value(&self, incumbent: &CreatureExport, target: &FrozenTarget) -> bool {
        match target {
            FrozenTarget::Bias(uuid) => {
                self.is_frozen_neuron(uuid) && incumbent.neurons.iter().any(|n| &n.uuid == uuid)
            }
            FrozenTarget::Weight {
                from_uuid,
                to_uuid,
                synapse_type,
            } => {
                self.is_frozen_synapse(from_uuid, to_uuid, synapse_type)
                    && incumbent.synapses.iter().any(|s| {
                        &s.from_uuid == from_uuid
                            && &s.to_uuid == to_uuid
                            && &s.synapse_type == synapse_type
                    })
            }
        }
    }
}

/// One frozen value: a frozen neuron's bias or a frozen synapse's weight.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrozenTarget {
    /// The bias of the frozen neuron with this uuid.
    Bias(String),
    /// The weight of the frozen synapse `(from, to, type)`.
    Weight {
        /// Source neuron uuid.
        from_uuid: String,
        /// Target neuron uuid.
        to_uuid: String,
        /// Synapse role label, when the edge carries one.
        synapse_type: Option<String>,
    },
}

impl fmt::Display for FrozenTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FrozenTarget::Bias(uuid) => write!(f, "bias of frozen neuron {uuid}"),
            FrozenTarget::Weight {
                from_uuid, to_uuid, ..
            } => write!(f, "weight of frozen synapse {from_uuid} -> {to_uuid}"),
        }
    }
}

/// An explicit caller-supplied refit of one frozen value (issue #318): the
/// target and the one finite value the caller wants it set to. Ordinary
/// optimisation never carries one, so it can never change a frozen value.
#[derive(Debug, Clone, PartialEq)]
pub struct FrozenRefit {
    /// The frozen value the caller chose.
    pub target: FrozenTarget,
    /// The finite value the caller supplied.
    pub value: f64,
}

/// An edge suspected redundant by a neutral, material perturbation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NeutralHint {
    /// Candidate stem that supplied the evidence.
    pub stem: String,
    /// Source neuron uuid.
    pub from_uuid: String,
    /// Target neuron uuid.
    pub to_uuid: String,
    /// Synapse role label, when the edge carries one.
    pub synapse_type: Option<String>,
    /// Weight on the incumbent.
    pub incumbent_weight: f64,
    /// Weight in the neutral probe.
    pub probe_weight: f64,
    /// Probe error minus baseline error.
    pub error_delta: f64,
    /// `|Δw|` scaled by the source's spread: how large the change was in
    /// activation units.
    pub effective_change: f64,
    /// True when perturbations in both directions were neutral.
    pub mirror_confirmed: bool,
}

/// Why a hint could not become a prune candidate.
#[derive(Debug, Clone, PartialEq)]
pub enum PruneDecline {
    /// No native statistics for the edge.
    NoSourceStats,
    /// `neat_core::prune_synapse` refused.
    Core(String),
    /// The target is an aggregate or `IF` the core cannot compensate.
    Uncompensated,
    /// The prune would fabricate a new zero-weight synapse.
    NewZeroWeight,
    /// The result failed validation.
    Invalid(String),
    /// The edge is frozen, or touches a frozen neuron.
    Frozen,
}

impl fmt::Display for PruneDecline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PruneDecline::NoSourceStats => write!(f, "no source statistics"),
            PruneDecline::Core(m) => write!(f, "core refused: {m}"),
            PruneDecline::Uncompensated => write!(f, "target cannot be compensated"),
            PruneDecline::NewZeroWeight => write!(f, "would add a zero-weight synapse"),
            PruneDecline::Invalid(m) => write!(f, "invalid result: {m}"),
            PruneDecline::Frozen => write!(f, "edge is frozen"),
        }
    }
}

/// `(index, old, new)` when `candidate` differs from `incumbent` by exactly one
/// finite synapse weight and nothing else.
pub fn single_weight_change(
    incumbent: &CreatureExport,
    candidate: &CreatureExport,
) -> Option<(usize, f64, f64)> {
    if incumbent.neurons != candidate.neurons
        || incumbent.synapses.len() != candidate.synapses.len()
    {
        return None;
    }
    let mut found = None;
    for (i, (a, b)) in incumbent
        .synapses
        .iter()
        .zip(&candidate.synapses)
        .enumerate()
    {
        if a.from_uuid != b.from_uuid || a.to_uuid != b.to_uuid || a.synapse_type != b.synapse_type
        {
            return None;
        }
        if a.weight != b.weight {
            if found.is_some() || !a.weight.is_finite() || !b.weight.is_finite() {
                return None;
            }
            found = Some((i, a.weight, b.weight));
        }
    }
    found
}

type EdgeKey = (String, String, Option<String>);

/// Hints from a scored batch. See the module documentation.
pub fn detect_neutral_hints(
    incumbent: &CreatureExport,
    candidates: &[Candidate],
    scores: &BTreeMap<String, ScoreResult>,
    source_stats: &SourceStatsMap,
    frozen: &FrozenEdges,
    error_tolerance: f64,
) -> Vec<NeutralHint> {
    let Some(base) = scores.get("baseline").map(|s| s.error) else {
        return Vec::new();
    };
    if !base.is_finite() {
        return Vec::new();
    }
    let mut trials: BTreeMap<EdgeKey, Vec<NeutralHint>> = BTreeMap::new();
    let mut moved: HashSet<EdgeKey> = HashSet::new();
    for (i, cand) in candidates.iter().enumerate() {
        if cand.provenance.strategy == CandidateStrategy::NeutralPrune {
            continue;
        }
        let stem = format!("candidate-{i:03}");
        let Some(score) = scores.get(&stem) else {
            continue;
        };
        if !score.error.is_finite() {
            continue;
        }
        let Some((idx, old, new)) = single_weight_change(incumbent, &cand.creature) else {
            continue;
        };
        let syn = &incumbent.synapses[idx];
        let key: EdgeKey = (
            syn.from_uuid.clone(),
            syn.to_uuid.clone(),
            syn.synapse_type.clone(),
        );
        if frozen.blocks(&key.0, &key.1, &key.2) {
            continue;
        }
        let delta = score.error - base;
        if delta.abs() > error_tolerance {
            moved.insert(key);
            continue;
        }
        if old == 0.0 {
            continue;
        }
        let Some(stats) = source_stats.get(&(syn.from_uuid.clone(), syn.to_uuid.clone())) else {
            continue;
        };
        let spread = if stats.std_dev.is_finite() && stats.std_dev > 0.0 {
            stats.std_dev
        } else {
            stats.mean.abs()
        };
        let effective = (new - old).abs() * spread;
        if !effective.is_finite() || effective <= error_tolerance {
            continue;
        }
        trials.entry(key.clone()).or_default().push(NeutralHint {
            stem,
            from_uuid: key.0.clone(),
            to_uuid: key.1.clone(),
            synapse_type: key.2.clone(),
            incumbent_weight: old,
            probe_weight: new,
            error_delta: delta,
            effective_change: effective,
            mirror_confirmed: false,
        });
    }
    let mut hints: Vec<NeutralHint> = trials
        .into_iter()
        .filter(|(key, _)| !moved.contains(key))
        .filter_map(|(_, list)| {
            let up = list.iter().any(|h| h.probe_weight > h.incumbent_weight);
            let down = list.iter().any(|h| h.probe_weight < h.incumbent_weight);
            let mut best = list.into_iter().max_by(|a, b| {
                a.effective_change
                    .partial_cmp(&b.effective_change)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })?;
            best.mirror_confirmed = up && down;
            Some(best)
        })
        .collect();
    hints.sort_by(|a, b| {
        b.mirror_confirmed.cmp(&a.mirror_confirmed).then(
            b.effective_change
                .partial_cmp(&a.effective_change)
                .unwrap_or(std::cmp::Ordering::Equal),
        )
    });
    hints
}

fn zero_weights(c: &CreatureExport) -> usize {
    c.synapses.iter().filter(|s| s.weight == 0.0).count()
}

/// Build the compensated-removal candidate for `hint`.
pub fn build_prune_candidate(
    incumbent: &CreatureExport,
    hint: &NeutralHint,
    stats: &EdgeSourceStats,
    frozen: &FrozenEdges,
) -> Result<Candidate, PruneDecline> {
    if frozen.blocks(&hint.from_uuid, &hint.to_uuid, &hint.synapse_type) {
        return Err(PruneDecline::Frozen);
    }
    if !stats.mean.is_finite() {
        return Err(PruneDecline::NoSourceStats);
    }
    let key = SynapseKey {
        from_uuid: hint.from_uuid.clone(),
        to_uuid: hint.to_uuid.clone(),
        role: parse_synapse_type(hint.synapse_type.as_deref()),
    };
    let result = prune_synapse(incumbent, &key, Some(&PruneStats::mean(stats.mean)))
        .map_err(|e| PruneDecline::Core(e.to_string()))?;
    if !result.uncompensated.is_empty() {
        return Err(PruneDecline::Uncompensated);
    }
    let mut creature = result.creature;
    if zero_weights(&creature) > zero_weights(incumbent) {
        return Err(PruneDecline::NewZeroWeight);
    }
    crate::memetic::prune_memetic(&mut creature);
    crate::validate::validate_creature(&creature, "neutral-prune")
        .map_err(PruneDecline::Invalid)?;
    Ok(Candidate {
        creature,
        provenance: CandidateProvenance {
            strategy: CandidateStrategy::NeutralPrune,
            focus_neuron: hint.to_uuid.clone(),
            mutation: format!("neutral-prune {}->{}", hint.from_uuid, hint.to_uuid),
            old_value: Some(hint.incumbent_weight),
            new_value: None,
            mirror: None,
            follow_up: None,
            neighbourhood: None,
        },
    })
}

/// What one nomination round did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NominationOutcome {
    /// Hints offered.
    pub hints: Vec<NeutralHint>,
    /// Hints skipped because the edge was already nominated for this incumbent.
    pub deduplicated: usize,
    /// Reasons for hints that could not be built.
    pub declined: Vec<String>,
    /// Candidates now pending.
    pub nominated: usize,
}

/// Remembers what was nominated and holds it for the next batch.
#[derive(Debug, Default)]
pub struct NeutralPruneLedger {
    frozen: FrozenEdges,
    nominated: HashSet<(String, String, String, Option<String>)>,
    pending: Option<(String, Vec<Candidate>)>,
}

impl NeutralPruneLedger {
    /// A ledger that never nominates an edge in `frozen`.
    pub fn new(frozen: FrozenEdges) -> Self {
        Self {
            frozen,
            ..Self::default()
        }
    }

    /// The frozen edges this run must leave alone.
    pub fn frozen(&self) -> &FrozenEdges {
        &self.frozen
    }

    /// Nominate removals for `hints`, at most `max` pending in total.
    pub fn nominate(
        &mut self,
        incumbent_id: &str,
        incumbent: &CreatureExport,
        hints: Vec<NeutralHint>,
        source_stats: &SourceStatsMap,
        max: usize,
    ) -> NominationOutcome {
        let mut out = NominationOutcome::default();
        let mut pending = match self.pending.take() {
            Some((id, list)) if id == incumbent_id => list,
            _ => Vec::new(),
        };
        for hint in &hints {
            if pending.len() >= max {
                break;
            }
            let key = (
                incumbent_id.to_string(),
                hint.from_uuid.clone(),
                hint.to_uuid.clone(),
                hint.synapse_type.clone(),
            );
            if self.nominated.contains(&key) {
                out.deduplicated += 1;
                continue;
            }
            let Some(stats) = source_stats.get(&(hint.from_uuid.clone(), hint.to_uuid.clone()))
            else {
                out.declined.push(format!(
                    "{}->{}: {}",
                    hint.from_uuid,
                    hint.to_uuid,
                    PruneDecline::NoSourceStats
                ));
                continue;
            };
            self.nominated.insert(key);
            match build_prune_candidate(incumbent, hint, stats, &self.frozen) {
                Ok(c) => pending.push(c),
                Err(e) => out
                    .declined
                    .push(format!("{}->{}: {e}", hint.from_uuid, hint.to_uuid)),
            }
        }
        out.nominated = pending.len();
        out.hints = hints;
        if !pending.is_empty() {
            self.pending = Some((incumbent_id.to_string(), pending));
        }
        out
    }

    /// Pending candidates for `incumbent_id`; any held for another incumbent
    /// are dropped as stale and counted.
    pub fn take_for(&mut self, incumbent_id: &str) -> (Vec<Candidate>, usize) {
        match self.pending.take() {
            Some((id, list)) if id == incumbent_id => (list, 0),
            Some((_, list)) => (Vec::new(), list.len()),
            None => (Vec::new(), 0),
        }
    }
}

/// What happened to one scored compensated removal (issue #305).
#[derive(Serialize, Deserialize, Default, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PruneAttempt {
    /// Candidate stem the removal was scored under.
    pub stem: String,
    /// The `neutral-prune from->to` mutation label.
    pub mutation: String,
    /// Full-corpus error minus the incumbent baseline's error.
    pub error_delta: f64,
    /// Full-corpus score minus the incumbent baseline's score.
    pub score_delta: f64,
    /// Synapse count minus the incumbent's (the complexity delta).
    pub synapse_delta: i64,
    /// True when the full-corpus error regressed and the removal was barred.
    pub barred: bool,
}

/// Remove compensated removals from `scores` and split them by the full-corpus
/// error gate (issue #305).
///
/// Returns `(rest, eligible, attempts)`: `rest` is every other score, for the
/// ordinary combo selection; `eligible` holds the removals whose full-corpus
/// error did not regress past `baseline.error + min_improvement`, which may
/// compete only as singles; `attempts` describes every scored removal.
pub fn gate_prune_scores(
    incumbent: &CreatureExport,
    candidates: &[Candidate],
    scores: &BTreeMap<String, ScoreResult>,
    baseline: &ScoreResult,
    min_improvement: f64,
) -> (
    BTreeMap<String, ScoreResult>,
    BTreeMap<String, ScoreResult>,
    Vec<PruneAttempt>,
) {
    let mut rest = scores.clone();
    let mut eligible = BTreeMap::new();
    let mut attempts = Vec::new();
    for (i, candidate) in candidates.iter().enumerate() {
        if candidate.provenance.strategy != CandidateStrategy::NeutralPrune {
            continue;
        }
        let stem = format!("candidate-{i:03}");
        let Some(result) = rest.remove(&stem) else {
            continue;
        };
        let barred = result.error.is_nan() || result.error > baseline.error + min_improvement;
        attempts.push(PruneAttempt {
            stem: stem.clone(),
            mutation: candidate.provenance.mutation.clone(),
            error_delta: result.error - baseline.error,
            score_delta: result.score - baseline.score,
            synapse_delta: candidate.creature.synapses.len() as i64
                - incumbent.synapses.len() as i64,
            barred,
        });
        if !barred {
            eligible.insert(stem, result);
        }
    }
    (rest, eligible, attempts)
}

/// The removals' share of a round's scorer time: `scorer_ms × attempts ÷
/// batch`, zero when nothing was scored.
pub fn marginal_cost_ms(scorer_ms: u128, attempts: usize, batch: usize) -> u64 {
    if batch == 0 || attempts == 0 {
        return 0;
    }
    let share = scorer_ms.saturating_mul(attempts.min(batch) as u128) / batch as u128;
    u64::try_from(share).unwrap_or(u64::MAX)
}

/// Journal record of the experiment for one experiment round.
#[derive(Serialize, Deserialize, Default, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct NeutralPruneRecord {
    /// Hints detected this round.
    pub hints: Vec<NeutralHint>,
    /// Hints skipped as already nominated.
    pub deduplicated: usize,
    /// Reasons nominations were declined.
    pub declined: Vec<String>,
    /// Candidates nominated for the next batch.
    pub nominated: usize,
    /// Pruned candidates scored this round.
    pub attempts: usize,
    /// Pending candidates dropped because the incumbent changed.
    pub stale_dropped: usize,
    /// Pruned candidates barred for regressing the full-corpus error.
    pub error_regressions: usize,
    /// Every scored removal: its error, score and synapse-count deltas.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attempt_outcomes: Vec<PruneAttempt>,
    /// Removals accepted as this round's winner: confirmed improvements.
    #[serde(default)]
    pub confirmed_improvements: usize,
    /// The removals' share of this round's scorer time, in milliseconds:
    /// scorer time × removals scored ÷ candidates scored. Each removal takes an
    /// ordinary slot, so this is what the follow-ups cost the budget.
    #[serde(default)]
    pub marginal_cost_ms: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use neat_core::parse_creature_json;

    fn creature(out_squash: &str) -> CreatureExport {
        parse_creature_json(&format!(
            r#"{{
  "input":2,"output":1,"forwardOnly":true,
  "neurons":[
    {{"type":"hidden","uuid":"h1","bias":0.1,"squash":"TANH"}},
    {{"type":"output","uuid":"output-0","bias":0.25,"squash":"{out_squash}"}}
  ],
  "synapses":[
    {{"weight":1.0,"fromUUID":"input-0","toUUID":"h1"}},
    {{"weight":0.5,"fromUUID":"h1","toUUID":"output-0"}},
    {{"weight":0.4,"fromUUID":"input-1","toUUID":"output-0"}}
  ]
}}"#
        ))
        .unwrap()
    }

    fn cand(base: &CreatureExport, idx: usize, w: f64) -> Candidate {
        let mut c = base.clone();
        c.synapses[idx].weight = w;
        Candidate {
            creature: c,
            provenance: CandidateProvenance {
                strategy: CandidateStrategy::Random,
                focus_neuron: "output-0".into(),
                mutation: "t".into(),
                old_value: None,
                new_value: None,
                mirror: None,
                follow_up: None,
                neighbourhood: None,
            },
        }
    }

    fn score(e: f64) -> ScoreResult {
        ScoreResult {
            score: -e,
            error: e,
            complexity_penalty: 0.0,
        }
    }

    fn stats() -> SourceStatsMap {
        let mut m = SourceStatsMap::new();
        m.insert(
            ("input-1".into(), "output-0".into()),
            EdgeSourceStats {
                mean: 0.8,
                std_dev: 0.5,
            },
        );
        m.insert(
            ("h1".into(), "output-0".into()),
            EdgeSourceStats {
                mean: 0.3,
                std_dev: 0.2,
            },
        );
        m
    }

    fn scores(pairs: &[(&str, f64)]) -> BTreeMap<String, ScoreResult> {
        pairs
            .iter()
            .map(|(k, e)| (k.to_string(), score(*e)))
            .collect()
    }

    const TOL: f64 = 1e-4;

    #[test]
    fn neutral_material_perturbation_hints_and_folds_mean_into_bias() {
        let inc = creature("IDENTITY");
        let cands = vec![cand(&inc, 2, 0.6)];
        let s = scores(&[("baseline", 1.0), ("candidate-000", 1.0)]);
        let hints = detect_neutral_hints(&inc, &cands, &s, &stats(), &FrozenEdges::default(), TOL);
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].from_uuid, "input-1");
        let c = build_prune_candidate(
            &inc,
            &hints[0],
            &stats()[&("input-1".to_string(), "output-0".to_string())],
            &FrozenEdges::default(),
        )
        .unwrap();
        assert_eq!(c.creature.synapses.len(), 2);
        assert!(!c.creature.synapses.iter().any(|s| s.from_uuid == "input-1"));
        let out = c
            .creature
            .neurons
            .iter()
            .find(|n| n.uuid == "output-0")
            .unwrap();
        // 0.25 + 0.4 * 0.8
        assert!((out.bias - 0.57).abs() < 1e-9, "bias {}", out.bias);
        assert_eq!(c.provenance.strategy, CandidateStrategy::NeutralPrune);
    }

    #[test]
    fn necessary_edge_is_not_hinted() {
        let inc = creature("IDENTITY");
        let cands = vec![cand(&inc, 2, 0.5), cand(&inc, 2, 0.3)];
        let s = scores(&[
            ("baseline", 1.0),
            ("candidate-000", 1.0),
            ("candidate-001", 1.2),
        ]);
        assert!(
            detect_neutral_hints(&inc, &cands, &s, &stats(), &FrozenEdges::default(), TOL)
                .is_empty()
        );
        let s = scores(&[
            ("baseline", 1.0),
            ("candidate-000", 1.2),
            ("candidate-001", 1.0),
        ]);
        assert!(
            detect_neutral_hints(&inc, &cands, &s, &stats(), &FrozenEdges::default(), TOL)
                .is_empty()
        );
    }

    #[test]
    fn exclusions() {
        let inc = creature("IDENTITY");
        let ok = scores(&[("baseline", 1.0), ("candidate-000", 1.0)]);
        // multi-change
        let mut multi = cand(&inc, 2, 0.6);
        multi.creature.synapses[1].weight = 0.9;
        assert!(
            detect_neutral_hints(&inc, &[multi], &ok, &stats(), &FrozenEdges::default(), TOL)
                .is_empty()
        );
        // no-op
        assert!(
            detect_neutral_hints(
                &inc,
                &[cand(&inc, 2, 0.4)],
                &ok,
                &stats(),
                &FrozenEdges::default(),
                TOL
            )
            .is_empty()
        );
        // missing score
        let only_base = scores(&[("baseline", 1.0)]);
        assert!(
            detect_neutral_hints(
                &inc,
                &[cand(&inc, 2, 0.6)],
                &only_base,
                &stats(),
                &FrozenEdges::default(),
                TOL
            )
            .is_empty()
        );
        // zero incumbent weight
        let mut zero = inc.clone();
        zero.synapses[2].weight = 0.0;
        assert!(
            detect_neutral_hints(
                &zero,
                &[cand(&zero, 2, 0.6)],
                &ok,
                &stats(),
                &FrozenEdges::default(),
                TOL
            )
            .is_empty()
        );
        // no stats
        assert!(
            detect_neutral_hints(
                &inc,
                &[cand(&inc, 2, 0.6)],
                &ok,
                &SourceStatsMap::new(),
                &FrozenEdges::default(),
                TOL
            )
            .is_empty()
        );
        // tiny perturbation
        assert!(
            detect_neutral_hints(
                &inc,
                &[cand(&inc, 2, 0.4 + 1e-6)],
                &ok,
                &stats(),
                &FrozenEdges::default(),
                TOL
            )
            .is_empty()
        );
        // missing baseline
        let nb = scores(&[("candidate-000", 1.0)]);
        assert!(
            detect_neutral_hints(
                &inc,
                &[cand(&inc, 2, 0.6)],
                &nb,
                &stats(),
                &FrozenEdges::default(),
                TOL
            )
            .is_empty()
        );
    }

    #[test]
    fn ledger_dedups_per_incumbent_and_drops_stale() {
        let inc = creature("IDENTITY");
        let cands = vec![cand(&inc, 2, 0.6)];
        let s = scores(&[("baseline", 1.0), ("candidate-000", 1.0)]);
        let hints = detect_neutral_hints(&inc, &cands, &s, &stats(), &FrozenEdges::default(), TOL);
        let mut l = NeutralPruneLedger::default();
        let o = l.nominate("a", &inc, hints.clone(), &stats(), 4);
        assert_eq!((o.nominated, o.deduplicated), (1, 0));
        let o = l.nominate("a", &inc, hints.clone(), &stats(), 4);
        assert_eq!(o.deduplicated, 1);
        let (got, stale) = l.take_for("a");
        assert_eq!((got.len(), stale), (1, 0));
        let o = l.nominate("b", &inc, hints.clone(), &stats(), 4);
        assert_eq!((o.nominated, o.deduplicated), (1, 0));
        let (got, stale) = l.take_for("c");
        assert_eq!((got.len(), stale), (0, 1));
    }

    #[test]
    fn frozen_edges_are_neither_hinted_nor_pruned() {
        let inc = creature("IDENTITY");
        let cands = vec![cand(&inc, 2, 0.6)];
        let s = scores(&[("baseline", 1.0), ("candidate-000", 1.0)]);
        let open = FrozenEdges::default();
        let hints = detect_neutral_hints(&inc, &cands, &s, &stats(), &open, TOL);
        assert_eq!(hints.len(), 1, "unfrozen, the neutral edge is hinted");
        let stat = stats()[&("input-1".to_string(), "output-0".to_string())];

        // A frozen synapse, and a frozen neuron the edge points into, both
        // block it; a frozen role other than the edge's own does not.
        let json = |frozen_synapse: &str, frozen_neuron: &str| {
            format!(
                r#"{{"neurons":[
                  {{"uuid":"h1"}},
                  {{"uuid":"output-0","frozen":{frozen_neuron}}}],
                "synapses":[
                  {{"fromUUID":"input-1","toUUID":"output-0","frozen":{frozen_synapse}}},
                  {{"fromUUID":"h1","toUUID":"output-0","frozen":true,"type":"NEGATIVE_CONDITION"}}]}}"#
            )
        };
        for (synapse, neuron) in [("true", "false"), ("false", "true")] {
            let frozen = FrozenEdges::from_creature_json(&json(synapse, neuron));
            assert!(
                detect_neutral_hints(&inc, &cands, &s, &stats(), &frozen, TOL).is_empty(),
                "frozen synapse={synapse} neuron={neuron} must not be hinted"
            );
            assert_eq!(
                build_prune_candidate(&inc, &hints[0], &stat, &frozen).err(),
                Some(PruneDecline::Frozen)
            );
            let mut ledger = NeutralPruneLedger::new(frozen);
            let o = ledger.nominate("a", &inc, hints.clone(), &stats(), 4);
            assert_eq!(o.nominated, 0);
            assert_eq!(o.declined.len(), 1);
            assert!(o.declined[0].contains("frozen"), "{:?}", o.declined);
            assert!(ledger.take_for("a").0.is_empty());
        }

        let neither = FrozenEdges::from_creature_json(&json("false", "false"));
        assert!(!neither.is_empty(), "the other-role edge is still recorded");
        assert_eq!(
            detect_neutral_hints(&inc, &cands, &s, &stats(), &neither, TOL).len(),
            1,
            "a frozen edge of another role does not block this one"
        );
        assert!(FrozenEdges::from_creature_json("not json").is_empty());
    }

    #[test]
    fn mirror_confirmed_sorts_first() {
        let inc = creature("IDENTITY");
        let cands = vec![cand(&inc, 2, 0.6), cand(&inc, 2, 0.2), cand(&inc, 1, 0.55)];
        let s = scores(&[
            ("baseline", 1.0),
            ("candidate-000", 1.0),
            ("candidate-001", 1.0),
            ("candidate-002", 1.0),
        ]);
        let mut st = stats();
        // Make the h1 edge's effective change much larger.
        st.insert(
            ("h1".into(), "output-0".into()),
            EdgeSourceStats {
                mean: 0.3,
                std_dev: 50.0,
            },
        );
        let hints = detect_neutral_hints(&inc, &cands, &s, &st, &FrozenEdges::default(), TOL);
        assert_eq!(hints.len(), 2);
        assert!(hints[0].mirror_confirmed);
        assert_eq!(hints[0].from_uuid, "input-1");
        assert!(!hints[1].mirror_confirmed);
    }

    #[test]
    fn aggregate_target_is_declined_as_uncompensated() {
        let inc = creature("MAXIMUM");
        let hint = NeutralHint {
            stem: "candidate-000".into(),
            from_uuid: "input-1".into(),
            to_uuid: "output-0".into(),
            synapse_type: None,
            incumbent_weight: 0.4,
            probe_weight: 0.6,
            error_delta: 0.0,
            effective_change: 0.1,
            mirror_confirmed: false,
        };
        let r = build_prune_candidate(
            &inc,
            &hint,
            &stats()[&("input-1".into(), "output-0".into())],
            &FrozenEdges::default(),
        );
        assert_eq!(r.err(), Some(PruneDecline::Uncompensated));
    }

    /// Mean squared error of an input→output-only IDENTITY creature over
    /// `rows` of `(inputs, target)`: a public, self-contained regression scorer.
    fn regression_error(c: &CreatureExport, rows: &[([f64; 2], f64)]) -> f64 {
        let out = c.neurons.iter().find(|n| n.uuid == "output-0").unwrap();
        let mut total = 0.0;
        for (x, y) in rows {
            let mut v = out.bias;
            for syn in &c.synapses {
                assert_eq!(syn.to_uuid, "output-0", "fixture is input→output only");
                let i: usize = syn.from_uuid.trim_start_matches("input-").parse().unwrap();
                v += syn.weight * x[i];
            }
            total += (v - y) * (v - y);
        }
        total / rows.len() as f64
    }

    fn scored_on(
        c: &[(&str, &CreatureExport)],
        rows: &[([f64; 2], f64)],
    ) -> BTreeMap<String, ScoreResult> {
        c.iter()
            .map(|(k, cr)| (k.to_string(), score(regression_error(cr, rows))))
            .collect()
    }

    /// Issue #305 end to end on a synthetic regression: `y = 0.25 + 1.5·x0 +
    /// 0.4·x1`, where `x0` has a useful nonzero mean (2) and varies. A screen
    /// subsample with `x0 = 0` makes a material perturbation of the necessary
    /// `input-0` edge look neutral, so it is hinted and a mean-compensated
    /// removal is built. The full-corpus gate must bar it and keep the
    /// incumbent, while journalling the attempt's error and complexity deltas.
    #[test]
    fn necessary_synapse_neutral_on_screen_is_barred_by_the_full_corpus_gate() {
        let inc = parse_creature_json(
            r#"{
  "input":2,"output":1,"forwardOnly":true,
  "neurons":[{"type":"output","uuid":"output-0","bias":0.25,"squash":"IDENTITY"}],
  "synapses":[
    {"weight":1.5,"fromUUID":"input-0","toUUID":"output-0"},
    {"weight":0.4,"fromUUID":"input-1","toUUID":"output-0"}
  ]
}"#,
        )
        .unwrap();
        let target = |x0: f64, x1: f64| 0.25 + 1.5 * x0 + 0.4 * x1;
        let full: Vec<([f64; 2], f64)> = [(0.0, 3.0), (2.0, 1.0), (4.0, 2.0)]
            .into_iter()
            .map(|(a, b)| ([a, b], target(a, b)))
            .collect();
        let screen = vec![full[0]];
        let mut source = SourceStatsMap::new();
        source.insert(
            ("input-0".into(), "output-0".into()),
            EdgeSourceStats {
                mean: 2.0,
                std_dev: (8.0f64 / 3.0).sqrt(),
            },
        );

        // A genuinely evaluated single-edge change, neutral on the screen.
        let probe = cand(&inc, 0, 2.5);
        let screen_scores = scored_on(
            &[("baseline", &inc), ("candidate-000", &probe.creature)],
            &screen,
        );
        assert_eq!(screen_scores["candidate-000"].error, 0.0);
        let hints = detect_neutral_hints(
            &inc,
            &[probe],
            &screen_scores,
            &source,
            &FrozenEdges::default(),
            TOL,
        );
        assert_eq!(
            hints.len(),
            1,
            "the screen makes the necessary edge look neutral"
        );
        assert_eq!(hints[0].from_uuid, "input-0");

        // The removal folds the nonzero mean into the bias: 0.25 + 1.5·2.
        let pruned = build_prune_candidate(
            &inc,
            &hints[0],
            &source[&("input-0".into(), "output-0".into())],
            &FrozenEdges::default(),
        )
        .unwrap();
        assert_eq!(pruned.creature.synapses.len(), 1);
        let bias = pruned.creature.neurons[0].bias;
        assert!((bias - 3.25).abs() < 1e-12, "bias {bias}");

        // Full corpus: the incumbent is exact, the removal is not.
        let batch = vec![cand(&inc, 1, 0.4 + 1e-3), pruned];
        let full_scores = scored_on(
            &[
                ("baseline", &inc),
                ("candidate-000", &batch[0].creature),
                ("candidate-001", &batch[1].creature),
            ],
            &full,
        );
        let baseline = full_scores["baseline"].clone();
        let (rest, eligible, attempts) =
            gate_prune_scores(&inc, &batch, &full_scores, &baseline, 1e-6);
        assert!(
            eligible.is_empty(),
            "the necessary synapse must not be pruned"
        );
        assert!(!rest.contains_key("candidate-001"), "never a combo member");
        assert!(rest.contains_key("candidate-000"));
        assert_eq!(attempts.len(), 1);
        assert!(attempts[0].barred);
        assert!(attempts[0].error_delta > 1.0, "{:?}", attempts[0]);
        assert_eq!(attempts[0].synapse_delta, -1);
        assert!(attempts[0].score_delta < 0.0);
        // Nothing beats the exact incumbent: it is kept.
        assert!(
            crate::combos::collect_improvers_against(&eligible, &baseline, 1e-6).is_empty()
                && crate::combos::collect_improvers_against(&rest, &baseline, 1e-6).is_empty()
        );
    }

    /// A removal that holds its full-corpus error stays eligible and journals
    /// its complexity delta; marginal cost is the removals' share of the batch.
    #[test]
    fn held_removal_is_eligible_and_marginal_cost_is_its_share() {
        let inc = creature("IDENTITY");
        let mut pruned = cand(&inc, 0, 1.0);
        pruned.creature.synapses.remove(2);
        pruned.provenance.strategy = CandidateStrategy::NeutralPrune;
        let batch = vec![cand(&inc, 2, 0.6), pruned];
        let s = scores(&[
            ("baseline", 1.0),
            ("candidate-000", 1.1),
            ("candidate-001", 1.0),
        ]);
        let (rest, eligible, attempts) = gate_prune_scores(&inc, &batch, &s, &s["baseline"], 1e-6);
        assert_eq!(eligible.keys().collect::<Vec<_>>(), vec!["candidate-001"]);
        assert!(rest.contains_key("candidate-000") && !rest.contains_key("candidate-001"));
        assert_eq!(attempts.len(), 1);
        assert!(!attempts[0].barred);
        assert_eq!(attempts[0].synapse_delta, -1);
        assert_eq!(attempts[0].error_delta, 0.0);

        assert_eq!(marginal_cost_ms(1200, 3, 12), 300);
        assert_eq!(marginal_cost_ms(1200, 0, 12), 0);
        assert_eq!(marginal_cost_ms(1200, 3, 0), 0);
    }
}
