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
}

impl fmt::Display for PruneDecline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PruneDecline::NoSourceStats => write!(f, "no source statistics"),
            PruneDecline::Core(m) => write!(f, "core refused: {m}"),
            PruneDecline::Uncompensated => write!(f, "target cannot be compensated"),
            PruneDecline::NewZeroWeight => write!(f, "would add a zero-weight synapse"),
            PruneDecline::Invalid(m) => write!(f, "invalid result: {m}"),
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
) -> Result<Candidate, PruneDecline> {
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
    nominated: HashSet<(String, String, String, Option<String>)>,
    pending: Option<(String, Vec<Candidate>)>,
}

impl NeutralPruneLedger {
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
            match build_prune_candidate(incumbent, hint, stats) {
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
        let hints = detect_neutral_hints(&inc, &cands, &s, &stats(), TOL);
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].from_uuid, "input-1");
        let c = build_prune_candidate(
            &inc,
            &hints[0],
            &stats()[&("input-1".to_string(), "output-0".to_string())],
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
        assert!(detect_neutral_hints(&inc, &cands, &s, &stats(), TOL).is_empty());
        let s = scores(&[
            ("baseline", 1.0),
            ("candidate-000", 1.2),
            ("candidate-001", 1.0),
        ]);
        assert!(detect_neutral_hints(&inc, &cands, &s, &stats(), TOL).is_empty());
    }

    #[test]
    fn exclusions() {
        let inc = creature("IDENTITY");
        let ok = scores(&[("baseline", 1.0), ("candidate-000", 1.0)]);
        // multi-change
        let mut multi = cand(&inc, 2, 0.6);
        multi.creature.synapses[1].weight = 0.9;
        assert!(detect_neutral_hints(&inc, &[multi], &ok, &stats(), TOL).is_empty());
        // no-op
        assert!(detect_neutral_hints(&inc, &[cand(&inc, 2, 0.4)], &ok, &stats(), TOL).is_empty());
        // missing score
        let only_base = scores(&[("baseline", 1.0)]);
        assert!(
            detect_neutral_hints(&inc, &[cand(&inc, 2, 0.6)], &only_base, &stats(), TOL).is_empty()
        );
        // zero incumbent weight
        let mut zero = inc.clone();
        zero.synapses[2].weight = 0.0;
        assert!(detect_neutral_hints(&zero, &[cand(&zero, 2, 0.6)], &ok, &stats(), TOL).is_empty());
        // no stats
        assert!(
            detect_neutral_hints(
                &inc,
                &[cand(&inc, 2, 0.6)],
                &ok,
                &SourceStatsMap::new(),
                TOL
            )
            .is_empty()
        );
        // tiny perturbation
        assert!(
            detect_neutral_hints(&inc, &[cand(&inc, 2, 0.4 + 1e-6)], &ok, &stats(), TOL).is_empty()
        );
        // missing baseline
        let nb = scores(&[("candidate-000", 1.0)]);
        assert!(detect_neutral_hints(&inc, &[cand(&inc, 2, 0.6)], &nb, &stats(), TOL).is_empty());
    }

    #[test]
    fn ledger_dedups_per_incumbent_and_drops_stale() {
        let inc = creature("IDENTITY");
        let cands = vec![cand(&inc, 2, 0.6)];
        let s = scores(&[("baseline", 1.0), ("candidate-000", 1.0)]);
        let hints = detect_neutral_hints(&inc, &cands, &s, &stats(), TOL);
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
        let hints = detect_neutral_hints(&inc, &cands, &s, &st, TOL);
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
        );
        assert_eq!(r.err(), Some(PruneDecline::Uncompensated));
    }
}
