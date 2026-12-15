//! Canonical finalisation of a candidate before UUID, cache, score and
//! promotion (issue #301).
//!
//! This module owns the decision: a candidate that carries a redundant
//! exact-zero synapse is rewritten by neat-core's canonical contract
//! (`prune_zero_weight_synapses` then `cleanup_creature`) and by nothing else.
//! It runs once per completed candidate (a structural edit or a weight-update
//! batch), never per edge, and never scans the corpus.
//!
//! It also refuses any candidate that breaks the frozen contract (issue #318)
//! against the incumbent, before and after compaction: a frozen neuron is
//! never removed or changed in type or squash, no synapse on frozen structure
//! is added, removed or retargeted, and a frozen value (a frozen bias or
//! weight) changes only in an explicit caller-supplied refit
//! ([`Finaliser::finalise_refit`]): one finite value on the target the caller
//! named. Ordinary candidates carry no refit, so they never change a frozen
//! value. The rule is owned by `FrozenEdges::breach`. Core is handed the
//! candidate with its `frozen` marks cleared (since neat-core #964 it would
//! otherwise return a frozen-marked creature whole, redundant zeros and all),
//! and the marks are copied back onto what survives compaction.
//!
//! A zero edge the incumbent carries only trips compaction when core keeps it
//! there on purpose (a *required* zero): whether it stays required depends on
//! the rest of the candidate, so the completed edit has to be re-judged by
//! core. Zero edges core would already prune from the incumbent are
//! pre-existing clutter and never trigger compaction (issue #297).
//!
//! Quantisation of new or changed IF conditions onto the run's grid (issue
//! #320) also happens here, first, so the quantised creature is the one that
//! is fingerprinted, cached, scored and promoted. A candidate that changes no
//! effective IF condition is untouched by it.
//!
//! Near-zero weights that are not exactly `±0.0` are not this module's concern:
//! score-gated near-zero pruning belongs to neat-core #895.

use std::collections::{HashMap, HashSet};

use neat_core::{CleanupOutcome, CreatureExport, ZeroWeightPrune};

use crate::candidates::{Candidate, candidate_fingerprint};
use crate::condition_quantise::{IncumbentConditions, QuantisePolicy, quantise_against};
use crate::neutral_prune::{FrozenEdges, FrozenRefit};

type EdgeKey = (String, String, Option<String>);

/// Outcome of finalising one candidate.
#[derive(Debug, Clone, PartialEq)]
pub enum Finalised {
    /// The candidate carries no exact-zero edge that is new or required in the
    /// incumbent, or core keeps every one it carries: emit as built.
    Kept,
    /// An effective IF condition was moved onto the run's grid (issue #320);
    /// no zero compaction was needed.
    Quantised(CreatureExport),
    /// Core pruned the redundant zero edges and cleaned up what they stranded.
    Compacted(CreatureExport),
    /// Once finalised the candidate is the incumbent again: nothing to score.
    Pointless,
    /// No emittable creature (including a frozen-contract breach, issue #318);
    /// the reason names the cause.
    Refused(String),
}

/// Running count of finalisation outcomes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FinaliseTally {
    /// Candidates emitted as built.
    pub kept: usize,
    /// Candidates whose IF conditions were moved onto the run's grid.
    pub quantised: usize,
    /// Candidates rewritten by neat-core.
    pub compacted: usize,
    /// Candidates that collapsed back to the incumbent.
    pub pointless: usize,
    /// Candidates dropped with a reason.
    pub refused: usize,
}

/// Finalises candidates against one incumbent and its frozen edges.
pub struct Finaliser<'a> {
    incumbent: &'a CreatureExport,
    frozen: &'a FrozenEdges,
    quantise_factor: f64,
    /// The incumbent's IF conditions, indexed once for the whole batch.
    incumbent_conditions: IncumbentConditions,
    incumbent_uuids: HashSet<String>,
    /// Incumbent exact-zero edges core would prune from it (pre-existing clutter).
    incumbent_zero_edges: HashSet<EdgeKey>,
    incumbent_fingerprint: Option<u64>,
    canonical_fingerprint: Option<Option<u64>>,
    tally: FinaliseTally,
}

fn edge_key(from: &str, to: &str, synapse_type: &Option<String>) -> EdgeKey {
    (from.to_string(), to.to_string(), synapse_type.clone())
}

/// `creature` with every `frozen` mark cleared, or `None` when it carries none.
fn without_frozen_marks(creature: &CreatureExport) -> Option<CreatureExport> {
    if !creature.neurons.iter().any(|n| n.frozen.is_some())
        && !creature.synapses.iter().any(|s| s.frozen.is_some())
    {
        return None;
    }
    let mut out = creature.clone();
    for n in &mut out.neurons {
        n.frozen = None;
    }
    for s in &mut out.synapses {
        s.frozen = None;
    }
    Some(out)
}

/// neat-core's zero-weight pruning, blind to `frozen` marks.
///
/// Since neat-core #964 core returns a frozen-marked creature whole when a
/// prune would break its frozen topology, which would send a redundant
/// exact-zero synapse to the scorer. The frozen contract is Lamarck's to
/// enforce here (`FrozenEdges::breach`, after compaction), so core prunes as it
/// did before #964 and the finaliser judges the result.
fn prune_zero_weight_synapses(creature: &CreatureExport) -> ZeroWeightPrune {
    match without_frozen_marks(creature) {
        Some(unmarked) => neat_core::prune_zero_weight_synapses(&unmarked),
        None => neat_core::prune_zero_weight_synapses(creature),
    }
}

/// neat-core's cleanup, blind to `frozen` marks for the same reason as
/// [`prune_zero_weight_synapses`].
fn cleanup_creature(creature: &CreatureExport) -> Result<CleanupOutcome, neat_core::CleanupError> {
    match without_frozen_marks(creature) {
        Some(unmarked) => neat_core::cleanup_creature(&unmarked),
        None => neat_core::cleanup_creature(creature),
    }
}

/// Copy `source`'s `frozen` marks onto the structure of `target` that survived
/// compaction (neurons by UUID, synapses by `fromUUID`, `toUUID`, `type`), so
/// a compacted creature keeps the marks it was given.
fn restore_frozen_marks(source: &CreatureExport, target: &mut CreatureExport) {
    let neurons: HashMap<&str, bool> = source
        .neurons
        .iter()
        .filter_map(|n| n.frozen.map(|f| (n.uuid.as_str(), f)))
        .collect();
    let synapses: HashMap<EdgeKey, bool> = source
        .synapses
        .iter()
        .filter_map(|s| {
            s.frozen
                .map(|f| (edge_key(&s.from_uuid, &s.to_uuid, &s.synapse_type), f))
        })
        .collect();
    if neurons.is_empty() && synapses.is_empty() {
        return;
    }
    for n in &mut target.neurons {
        if let Some(&f) = neurons.get(n.uuid.as_str()) {
            n.frozen = Some(f);
        }
    }
    for s in &mut target.synapses {
        if let Some(&f) = synapses.get(&edge_key(&s.from_uuid, &s.to_uuid, &s.synapse_type)) {
            s.frozen = Some(f);
        }
    }
}

impl<'a> Finaliser<'a> {
    /// Build a finaliser for `incumbent`. Its redundant exact-zero edges (the
    /// ones core would prune from it) never trigger compaction; the zero edges
    /// core keeps as required still do, since a completed edit can make them
    /// redundant.
    pub fn new(
        incumbent: &'a CreatureExport,
        frozen: &'a FrozenEdges,
        quantise: QuantisePolicy,
    ) -> Self {
        let incumbent_uuids = incumbent.neurons.iter().map(|n| n.uuid.clone()).collect();
        let mut incumbent_zero_edges: HashSet<EdgeKey> = incumbent
            .synapses
            .iter()
            .filter(|s| s.weight == 0.0)
            .map(|s| edge_key(&s.from_uuid, &s.to_uuid, &s.synapse_type))
            .collect();
        if !incumbent_zero_edges.is_empty() {
            // Zeros core keeps in the incumbent are required there; they are
            // not exempt because a candidate can make them redundant.
            for s in &prune_zero_weight_synapses(incumbent).creature.synapses {
                if s.weight == 0.0 {
                    incumbent_zero_edges.remove(&edge_key(
                        &s.from_uuid,
                        &s.to_uuid,
                        &s.synapse_type,
                    ));
                }
            }
        }
        Self {
            incumbent,
            frozen,
            quantise_factor: quantise.factor,
            incumbent_conditions: IncumbentConditions::new(incumbent),
            incumbent_uuids,
            incumbent_zero_edges,
            incumbent_fingerprint: None,
            canonical_fingerprint: None,
            tally: FinaliseTally::default(),
        }
    }

    /// Finalise one candidate; each call counts exactly one outcome.
    pub fn finalise(&mut self, candidate: &CreatureExport) -> Finalised {
        self.finalise_with(candidate, None)
    }

    /// Finalise one explicit caller-supplied refit of a frozen value (issue
    /// #318). `candidate` may change only the frozen value `refit` names, to
    /// the value it carries; anything else is refused. The caller scores the
    /// result; a refusal here never affects another candidate.
    pub fn finalise_refit(&mut self, candidate: &CreatureExport, refit: &FrozenRefit) -> Finalised {
        self.finalise_with(candidate, Some(refit))
    }

    fn finalise_with(
        &mut self,
        candidate: &CreatureExport,
        refit: Option<&FrozenRefit>,
    ) -> Finalised {
        let outcome = self.decide(candidate, refit);
        match &outcome {
            Finalised::Kept => self.tally.kept += 1,
            Finalised::Quantised(_) => self.tally.quantised += 1,
            Finalised::Compacted(_) => self.tally.compacted += 1,
            Finalised::Pointless => self.tally.pointless += 1,
            Finalised::Refused(_) => self.tally.refused += 1,
        }
        outcome
    }

    fn decide(&mut self, candidate: &CreatureExport, refit: Option<&FrozenRefit>) -> Finalised {
        // Quantise first (issue #320); everything below judges the result.
        let quantised = quantise_against(
            &self.incumbent_conditions,
            candidate,
            self.quantise_factor,
            self.frozen,
        )
        .map(|o| o.creature);
        let was_quantised = quantised.is_some();
        let candidate = quantised.as_ref().unwrap_or(candidate);
        if let Some(reason) = self.frozen.breach(self.incumbent, candidate, refit) {
            return Finalised::Refused(reason);
        }
        // Fast path: no new or required exact-zero edge, so no core call.
        let introduces_zero = candidate.synapses.iter().any(|s| {
            s.weight == 0.0
                && !self.incumbent_zero_edges.contains(&edge_key(
                    &s.from_uuid,
                    &s.to_uuid,
                    &s.synapse_type,
                ))
        });
        if !introduces_zero {
            return self.settle_uncompacted(candidate, was_quantised);
        }

        let pruned = prune_zero_weight_synapses(candidate);
        if pruned.repaired_non_finite > 0 {
            return Finalised::Refused("candidate carries a non-finite weight".to_string());
        }
        if pruned.removed_zero_synapses == 0 {
            return self.settle_uncompacted(candidate, was_quantised);
        }

        let mut cleaned = match cleanup_creature(&pruned.creature) {
            Ok(outcome) => outcome,
            Err(e) => {
                return Finalised::Refused(format!(
                    "neat-core cleanup refused the compacted candidate: {e}"
                ));
            }
        };
        restore_frozen_marks(candidate, &mut cleaned.creature);

        if let Some(reason) = self.frozen.breach(self.incumbent, &cleaned.creature, refit) {
            return Finalised::Refused(format!("compaction {reason}"));
        }

        let mut out = cleaned.creature;
        crate::memetic::prune_memetic(&mut out);
        if let Err(e) = crate::memetic::assert_memetic_resolves(&out) {
            return Finalised::Refused(e);
        }
        if let Err(e) = crate::validate::validate_creature(&out, "finalise") {
            return Finalised::Refused(e);
        }

        if self.is_incumbent(&out) {
            return Finalised::Pointless;
        }
        Finalised::Compacted(out)
    }

    /// Whether `creature` fingerprints as the incumbent or its canonical form.
    fn is_incumbent(&mut self, creature: &CreatureExport) -> bool {
        let fingerprint = candidate_fingerprint(&self.incumbent_uuids, creature);
        let incumbent_fp = *self
            .incumbent_fingerprint
            .get_or_insert_with(|| candidate_fingerprint(&self.incumbent_uuids, self.incumbent));
        if fingerprint == incumbent_fp {
            return true;
        }
        let canonical_fp = *self.canonical_fingerprint.get_or_insert_with(|| {
            cleanup_creature(&prune_zero_weight_synapses(self.incumbent).creature)
                .ok()
                .map(|c| candidate_fingerprint(&self.incumbent_uuids, &c.creature))
        });
        canonical_fp == Some(fingerprint)
    }

    /// No compaction happened: a candidate as built is `Kept`; a quantised one
    /// is validated and judged against the incumbent before it is emitted.
    fn settle_uncompacted(&mut self, candidate: &CreatureExport, was_quantised: bool) -> Finalised {
        if !was_quantised {
            return Finalised::Kept;
        }
        if let Err(e) = crate::validate::validate_creature(candidate, "finalise") {
            return Finalised::Refused(e);
        }
        if self.is_incumbent(candidate) {
            return Finalised::Pointless;
        }
        Finalised::Quantised(candidate.clone())
    }

    /// Finalise every candidate: kept pass through, compacted replace their
    /// creature, pointless and refused are dropped (refusals are logged).
    /// Order of survivors is preserved.
    pub fn finalise_candidates(&mut self, candidates: Vec<Candidate>) -> Vec<Candidate> {
        let mut out = Vec::with_capacity(candidates.len());
        // Rewritten survivors that quantise or compact to one creature are
        // one candidate; only rewritten ones are fingerprinted.
        let mut rewritten: HashSet<u64> = HashSet::new();
        for mut candidate in candidates {
            match self.finalise(&candidate.creature) {
                Finalised::Kept => out.push(candidate),
                Finalised::Quantised(creature) | Finalised::Compacted(creature) => {
                    let fp = candidate_fingerprint(&self.incumbent_uuids, &creature);
                    if !rewritten.insert(fp) {
                        continue;
                    }
                    candidate.creature = creature;
                    out.push(candidate);
                }
                Finalised::Pointless => {}
                Finalised::Refused(reason) => crate::log::warn(&format!(
                    "finalise: dropped candidate '{}': {reason}",
                    candidate.provenance.mutation
                )),
            }
        }
        out
    }

    /// Finalise a bare creature (combos, graft replay). `None` means there is
    /// nothing to emit; `context` prefixes any refusal warning.
    pub fn finalised_creature(
        &mut self,
        candidate: &CreatureExport,
        context: &str,
    ) -> Option<CreatureExport> {
        match self.finalise(candidate) {
            Finalised::Kept => Some(candidate.clone()),
            Finalised::Quantised(creature) | Finalised::Compacted(creature) => Some(creature),
            Finalised::Pointless => None,
            Finalised::Refused(reason) => {
                crate::log::warn(&format!("{context}: {reason}"));
                None
            }
        }
    }

    /// Outcomes counted so far.
    pub fn tally(&self) -> FinaliseTally {
        self.tally
    }

    /// One-line summary for logs, or `None` when nothing was compacted,
    /// pointless or refused.
    pub fn summary(&self) -> Option<String> {
        let t = self.tally;
        if t.quantised + t.compacted + t.pointless + t.refused == 0 {
            return None;
        }
        Some(format!(
            "finalise: {} quantised, {} compacted, {} pointless, {} refused of {}",
            t.quantised,
            t.compacted,
            t.pointless,
            t.refused,
            t.kept + t.quantised + t.compacted + t.pointless + t.refused
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::candidates::{CandidateProvenance, CandidateStrategy};
    use crate::neutral_prune::FrozenTarget;
    use neat_core::{compile_creature, parse_creature_json};

    fn syn(from: &str, to: &str, w: &str) -> String {
        format!(r#"{{"fromUUID":"{from}","toUUID":"{to}","weight":{w}}}"#)
    }

    fn json(neurons: &[&str], synapses: &[String], extra: &str) -> String {
        format!(
            r#"{{"semanticVersion":"4.0.0","forwardOnly":true,"input":2,"output":1,
            "neurons":[{}],"synapses":[{}]{extra}}}"#,
            neurons.join(","),
            synapses.join(",")
        )
    }

    const H1: &str = r#"{"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"}"#;
    const H2: &str = r#"{"type":"hidden","uuid":"h2","bias":0.0,"squash":"IDENTITY"}"#;
    const O1: &str = r#"{"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}"#;

    fn base_synapses() -> Vec<String> {
        vec![syn("input-0", "h1", "1.0"), syn("h1", "o1", "1.0")]
    }

    fn incumbent() -> CreatureExport {
        parse_creature_json(&json(&[H1, O1], &base_synapses(), "")).unwrap()
    }

    fn with(extra_syn: &[String], h1_o1: &str) -> CreatureExport {
        let mut s = vec![syn("input-0", "h1", "1.0"), syn("h1", "o1", h1_o1)];
        s.extend_from_slice(extra_syn);
        parse_creature_json(&json(&[H1, O1], &s, "")).unwrap()
    }

    fn weight(c: &CreatureExport, from: &str, to: &str) -> Option<f64> {
        c.synapses
            .iter()
            .find(|s| s.from_uuid == from && s.to_uuid == to)
            .map(|s| s.weight)
    }

    fn policy() -> QuantisePolicy {
        QuantisePolicy::set(0.05)
    }

    fn no_frozen() -> FrozenEdges {
        FrozenEdges::default()
    }

    fn candidate(creature: CreatureExport, mutation: &str) -> Candidate {
        Candidate {
            creature,
            provenance: CandidateProvenance {
                strategy: CandidateStrategy::Random,
                focus_neuron: "o1".to_string(),
                mutation: mutation.to_string(),
                old_value: None,
                new_value: None,
                mirror: None,
                follow_up: None,
                neighbourhood: None,
            },
        }
    }

    fn outputs(c: &CreatureExport, inputs: &[f32]) -> Vec<u32> {
        let mut network = compile_creature(c).unwrap();
        let trace = network.activate_and_trace(inputs, c.output);
        // The trace lists every neuron; the outputs are its last `c.output` values.
        trace[trace.len() - c.output..]
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    #[test]
    fn signed_zero_edge_alone_is_pointless() {
        let inc = incumbent();
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        let plus = with(&[syn("input-1", "h1", "0.0")], "1.0");
        let minus = with(&[syn("input-1", "h1", "-0.0")], "1.0");
        assert!(minus.synapses[2].weight.is_sign_negative());
        assert_eq!(f.finalise(&plus), Finalised::Pointless);
        assert_eq!(f.finalise(&minus), Finalised::Pointless);
        assert_eq!(
            f.tally(),
            FinaliseTally {
                quantised: 0,
                kept: 0,
                compacted: 0,
                pointless: 2,
                refused: 0
            }
        );
    }

    #[test]
    fn zero_edge_plus_real_change_is_compacted() {
        let inc = incumbent();
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        let cand = with(&[syn("input-1", "h1", "0.0")], "1.5");
        let Finalised::Compacted(out) = f.finalise(&cand) else {
            panic!("expected Compacted");
        };
        assert_eq!(out.synapses.len(), 2);
        assert!(out.synapses.iter().all(|s| s.weight != 0.0));
        assert_eq!(weight(&out, "h1", "o1"), Some(1.5));
        assert_eq!(weight(&out, "input-1", "h1"), None);
    }

    #[test]
    fn cancelled_weight_is_compacted() {
        let inc = incumbent();
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        let mut cand = with(&[syn("input-1", "h1", "0.25")], "1.5");
        cand.synapses[2].weight = 0.5 + (-0.5);
        assert_eq!(cand.synapses[2].weight, 0.0);
        let Finalised::Compacted(out) = f.finalise(&cand) else {
            panic!("expected Compacted");
        };
        assert_eq!(out.synapses.len(), 2);
        assert_eq!(weight(&out, "input-1", "h1"), None);
        assert_eq!(weight(&out, "h1", "o1"), Some(1.5));
    }

    #[test]
    fn tiny_nonzero_weights_are_kept() {
        let inc = incumbent();
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        let underflow = with(&[syn("input-1", "h1", "1e-50")], "1.0");
        assert!(underflow.synapses[2].weight != 0.0);
        assert!(underflow.synapses[2].weight as f32 == 0.0);
        let small = with(&[syn("input-1", "h1", "1e-9")], "1.0");
        assert_eq!(f.finalise(&underflow), Finalised::Kept);
        assert_eq!(f.finalise(&small), Finalised::Kept);
        assert_eq!(f.tally().kept, 2);
    }

    const IF_H1: &str = r#"{"type":"hidden","uuid":"h1","bias":0.0,"squash":"IF"}"#;

    fn typed_syn(from: &str, kind: &str, w: &str) -> String {
        format!(r#"{{"fromUUID":"{from}","toUUID":"h1","weight":{w},"type":"{kind}"}}"#)
    }

    /// IF neuron with conditions on the 0.05 grid; `cond` and `positive` set
    /// the second condition and the positive-branch weight. Conditions are
    /// judged normalised by the largest coefficient (input-0, fixed at 1.0).
    fn if_creature(cond: &str, positive: &str) -> CreatureExport {
        let s = vec![
            typed_syn("input-0", "condition", "1.0"),
            typed_syn("input-0", "negative", "1.0"),
            typed_syn("input-0", "positive", positive),
            typed_syn("input-1", "condition", cond),
            syn("h1", "o1", "1.0"),
        ];
        parse_creature_json(&json(&[IF_H1, O1], &s, "")).unwrap()
    }

    fn typed_weight(c: &CreatureExport, from: &str, kind: &str) -> f64 {
        c.synapses
            .iter()
            .find(|s| s.from_uuid == from && s.synapse_type.as_deref() == Some(kind))
            .map(|s| s.weight)
            .unwrap()
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn changed_if_condition_is_quantised_onto_the_grid() {
        let inc = if_creature("0.5", "1.0");
        let cand = if_creature("0.53", "1.37");
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        let Finalised::Quantised(out) = f.finalise(&cand) else {
            panic!("expected Quantised");
        };
        assert!(close(typed_weight(&out, "input-0", "condition"), 1.0));
        assert!(close(typed_weight(&out, "input-1", "condition"), 0.55));
        assert_eq!(typed_weight(&out, "input-0", "positive"), 1.37);
        assert_eq!(f.tally().quantised, 1);
    }

    #[test]
    fn positive_branch_change_alone_is_kept() {
        let inc = if_creature("0.5", "1.0");
        let cand = if_creature("0.5", "1.37");
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        assert_eq!(f.finalise(&cand), Finalised::Kept);
    }

    #[test]
    fn candidates_quantising_to_one_creature_yield_one_survivor() {
        let inc = if_creature("0.5", "1.0");
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        let out = f.finalise_candidates(vec![
            candidate(if_creature("0.53", "1.0"), "a"),
            candidate(if_creature("0.52", "1.0"), "b"),
        ]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].provenance.mutation, "a");
        assert!(close(
            typed_weight(&out[0].creature, "input-1", "condition"),
            0.55
        ));
    }

    #[test]
    fn mutation_rounding_back_to_the_incumbent_moves_to_a_neighbour() {
        let inc = if_creature("0.5", "1.0");
        let cand = if_creature("0.51", "1.0");
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        let Finalised::Quantised(out) = f.finalise(&cand) else {
            panic!("expected Quantised, not Pointless");
        };
        assert!(close(typed_weight(&out, "input-1", "condition"), 0.55));
    }

    /// IF neuron `h1` with conditions on input-0, input-1 and a constant `c1`
    /// (bias 1.0) whose weight is a threshold term below half a grid step.
    fn if_with_small_threshold(w1: &str) -> CreatureExport {
        const C1: &str = r#"{"type":"constant","uuid":"c1","bias":1.0}"#;
        let s = vec![
            typed_syn("input-0", "condition", "1.0"),
            typed_syn("input-0", "negative", "1.0"),
            typed_syn("input-0", "positive", "1.0"),
            typed_syn("input-1", "condition", w1),
            typed_syn("c1", "condition", "0.01"),
            syn("h1", "o1", "1.0"),
        ];
        parse_creature_json(&json(&[C1, IF_H1, O1], &s, "")).unwrap()
    }

    #[test]
    fn frozen_if_neuron_with_a_small_term_is_quantised_not_refused() {
        let inc = if_with_small_threshold("-0.35");
        let cand = if_with_small_threshold("-0.42");
        let text = r#"{"neurons":[{"uuid":"h1","frozen":true}]}"#;
        let frozen = FrozenEdges::from_creature_json(text);
        let mut f = Finaliser::new(&inc, &frozen, policy());
        let outcome = f.finalise(&cand);
        let Finalised::Quantised(out) = outcome else {
            panic!(
                "a frozen IF neuron must not turn a scoreable candidate into a refusal: {outcome:?}"
            );
        };
        assert!(close(typed_weight(&out, "input-1", "condition"), -0.40));
        // The small term keeps the smallest non-zero grid value, not an exact zero.
        assert!(close(typed_weight(&out, "c1", "condition"), 0.05));
        // Without frozen structure the same term is zeroed and compacted away.
        let none = no_frozen();
        let mut f = Finaliser::new(&inc, &none, policy());
        assert!(matches!(f.finalise(&cand), Finalised::Compacted(_)));
    }

    fn orphan(h1_o1: &str) -> CreatureExport {
        let s = vec![
            syn("input-0", "h1", "1.0"),
            syn("h1", "o1", h1_o1),
            syn("input-0", "h2", "0.7"),
            syn("h2", "o1", "0.0"),
        ];
        parse_creature_json(&json(&[H1, H2, O1], &s, "")).unwrap()
    }

    #[test]
    fn orphan_cascade_is_pointless_or_compacted() {
        let inc = incumbent();
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        assert_eq!(f.finalise(&orphan("1.0")), Finalised::Pointless);
        let Finalised::Compacted(out) = f.finalise(&orphan("1.5")) else {
            panic!("expected Compacted");
        };
        assert!(out.neurons.iter().all(|n| n.uuid != "h2"));
        assert!(
            out.synapses
                .iter()
                .all(|s| s.from_uuid != "h2" && s.to_uuid != "h2")
        );
        assert_eq!(weight(&out, "h1", "o1"), Some(1.5));
        assert_eq!(out.synapses.len(), 2);
    }

    #[test]
    fn compaction_leaves_predictions_bit_identical() {
        let inc = incumbent();
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        let cand = orphan("1.5");
        let Finalised::Compacted(out) = f.finalise(&cand) else {
            panic!("expected Compacted");
        };
        for inputs in [[0.5f32, -1.25], [-3.0, 2.0], [0.0, 0.0], [7.5, -0.125]] {
            assert_eq!(outputs(&cand, &inputs), outputs(&out, &inputs));
        }
    }

    #[test]
    fn zero_edge_into_aggregate_is_kept() {
        let max = r#"{"type":"hidden","uuid":"h1","bias":0.0,"squash":"MAXIMUM"}"#;
        let inc = parse_creature_json(&json(&[max, O1], &base_synapses(), "")).unwrap();
        let mut s = base_synapses();
        s.push(syn("input-1", "h1", "0.0"));
        let cand = parse_creature_json(&json(&[max, O1], &s, "")).unwrap();
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        assert_eq!(f.finalise(&cand), Finalised::Kept);
    }

    #[test]
    fn zero_edge_as_last_of_if_role_is_kept() {
        let if_neuron = r#"{"type":"hidden","uuid":"h1","bias":0.0,"squash":"IF"}"#;
        let typed = |from: &str, kind: &str, w: &str| {
            format!(r#"{{"fromUUID":"{from}","toUUID":"h1","weight":{w},"type":"{kind}"}}"#)
        };
        let base = vec![
            typed("input-0", "condition", "1.0"),
            typed("input-0", "positive", "1.0"),
            syn("h1", "o1", "1.0"),
        ];
        let inc = parse_creature_json(&json(&[if_neuron, O1], &base, "")).unwrap();
        let mut s = base.clone();
        s.push(typed("input-1", "negative", "0.0"));
        let cand = parse_creature_json(&json(&[if_neuron, O1], &s, "")).unwrap();
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        assert_eq!(f.finalise(&cand), Finalised::Kept);
    }

    fn frozen_incumbent_json() -> String {
        let mut s = base_synapses();
        s.push(r#"{"fromUUID":"input-1","toUUID":"o1","weight":0.0,"frozen":true}"#.to_string());
        json(&[H1, O1], &s, "")
    }

    /// Frozen incumbent plus an edit that leaves a redundant zero edge to compact.
    fn frozen_candidate(inc: &CreatureExport) -> CreatureExport {
        let mut c = inc.clone();
        c.synapses[1].weight = 1.5;
        c.synapses.push(neat_core::SynapseExport {
            weight: 0.0,
            ..c.synapses[0].clone()
        });
        c.synapses[3].from_uuid = "input-1".to_string();
        c.synapses[3].to_uuid = "h1".to_string();
        c
    }

    #[test]
    fn frozen_edge_guard_refuses_and_control_compacts() {
        let text = frozen_incumbent_json();
        let inc = parse_creature_json(&text).unwrap();
        // The candidate is a clone of the incumbent, so it carries the frozen
        // marks neat-core v0.44.1 now parses (core #964); core still prunes it,
        // and Lamarck's own `FrozenEdges` guard is what refuses.
        let cand = frozen_candidate(&inc);
        assert!(cand.synapses.iter().any(|s| s.is_frozen()));
        let frozen = FrozenEdges::from_creature_json(&text);
        let mut f = Finaliser::new(&inc, &frozen, policy());
        match f.finalise(&cand) {
            Finalised::Refused(reason) => assert!(reason.contains("frozen"), "{reason}"),
            other => panic!("expected Refused, got {other:?}"),
        }
        let none = no_frozen();
        let mut f = Finaliser::new(&inc, &none, policy());
        match f.finalise(&cand) {
            Finalised::Compacted(out) => assert_eq!(weight(&out, "input-1", "o1"), None),
            other => panic!("expected Compacted, got {other:?}"),
        }
    }

    // Core #964 would return a frozen-marked creature whole; the finaliser
    // prunes it regardless, so no redundant exact-zero synapse reaches the scorer.
    #[test]
    fn frozen_marked_candidate_still_reaches_core_pruning() {
        let text = frozen_incumbent_json();
        let inc = parse_creature_json(&text).unwrap();
        let cand = frozen_candidate(&inc);
        let core = neat_core::prune_zero_weight_synapses(&cand);
        assert_eq!(core.removed_zero_synapses, 0, "core #964 leaves it whole");
        let pruned = prune_zero_weight_synapses(&cand);
        assert!(pruned.removed_zero_synapses > 0);
    }

    #[test]
    fn compaction_keeps_frozen_marks_on_surviving_structure() {
        let mut s = base_synapses();
        s.push(syn("input-1", "o1", "0.0"));
        let inc = parse_creature_json(&json(&[H1_FROZEN, O1], &base_synapses(), "")).unwrap();
        let mut cand = parse_creature_json(&json(&[H1_FROZEN, O1], &s, "")).unwrap();
        cand.synapses[1].weight = 1.5;
        let none = no_frozen();
        let mut f = Finaliser::new(&inc, &none, policy());
        match f.finalise(&cand) {
            Finalised::Compacted(out) => {
                assert_eq!(weight(&out, "input-1", "o1"), None);
                let h = out.neurons.iter().find(|n| n.uuid == "h1").unwrap();
                assert!(h.is_frozen());
            }
            other => panic!("expected Compacted, got {other:?}"),
        }
    }

    #[test]
    fn incumbent_zero_edges_alone_do_not_trigger_compaction() {
        let mut s = base_synapses();
        s.push(syn("input-1", "h1", "0.0"));
        let inc = parse_creature_json(&json(&[H1, O1], &s, "")).unwrap();
        let mut cand = inc.clone();
        cand.synapses[1].weight = 1.25;
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        assert_eq!(f.finalise(&cand), Finalised::Kept);
        assert_eq!(f.summary(), None);
    }

    #[test]
    fn inherited_required_zero_made_redundant_is_compacted() {
        // The incumbent's only inbound edge into the output is a zero: required.
        let inc_syn = vec![syn("input-0", "h1", "1.0"), syn("h1", "o1", "0.0")];
        let inc = parse_creature_json(&json(&[H1, O1], &inc_syn, "")).unwrap();
        let mut cand_syn = inc_syn.clone();
        cand_syn.push(syn("input-0", "o1", "0.5"));
        let cand = parse_creature_json(&json(&[H1, O1], &cand_syn, "")).unwrap();
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        let Finalised::Compacted(out) = f.finalise(&cand) else {
            panic!("expected Compacted");
        };
        assert_eq!(out.synapses.len(), 1);
        assert_eq!(weight(&out, "input-0", "o1"), Some(0.5));
        for inputs in [[0.5f32, -1.25], [-3.0, 2.0], [0.0, 0.0]] {
            assert_eq!(outputs(&cand, &inputs), outputs(&out, &inputs));
        }

        // Control: an edit that leaves the zero required is emitted as built.
        let mut other_syn = inc_syn.clone();
        other_syn.push(syn("input-1", "h1", "0.3"));
        let other = parse_creature_json(&json(&[H1, O1], &other_syn, "")).unwrap();
        assert_eq!(f.finalise(&other), Finalised::Kept);
        assert_eq!(weight(&other, "h1", "o1"), Some(0.0));
    }

    #[test]
    fn compacted_metadata_is_valid() {
        let memetic = r#","memetic":{"biases":{"h1":0.01},"weights":[
            {"fromUUID":"input-1","toUUID":"h1","weight":0.3}],"generation":2}"#;
        let mut s = base_synapses();
        s[1] = syn("h1", "o1", "1.5");
        s.push(syn("input-1", "h1", "0.0"));
        let cand = parse_creature_json(&json(&[H1, O1], &s, memetic)).unwrap();
        let inc = incumbent();
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        let Finalised::Compacted(out) = f.finalise(&cand) else {
            panic!("expected Compacted");
        };
        crate::validate::validate_creature(&out, "test").unwrap();
        crate::memetic::assert_memetic_resolves(&out).unwrap();
        let record = out.memetic.as_ref().expect("record survives");
        assert!(record.biases.contains_key("h1"));
        match &record.weights {
            neat_core::MemeticWeights::Rows(rows) => assert!(rows.is_empty()),
            _ => panic!("expected row-keyed weights"),
        }
    }

    #[test]
    fn finalising_twice_is_idempotent() {
        let inc = incumbent();
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        let cand = with(&[syn("input-1", "h1", "0.0")], "1.5");
        let Finalised::Compacted(out) = f.finalise(&cand) else {
            panic!("expected Compacted");
        };
        assert_eq!(f.finalise(&out), Finalised::Kept);
    }

    #[test]
    fn clean_batch_never_reaches_core() {
        let inc = incumbent();
        let frozen = no_frozen();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        let batch: Vec<Candidate> = (0..20)
            .map(|i| candidate(with(&[], &format!("{}", 1.0 + f64::from(i) * 0.1)), "w"))
            .collect();
        let out = f.finalise_candidates(batch);
        assert_eq!(out.len(), 20);
        assert_eq!(
            f.tally(),
            FinaliseTally {
                quantised: 0,
                kept: 20,
                compacted: 0,
                pointless: 0,
                refused: 0
            }
        );
        assert_eq!(f.summary(), None);
    }

    #[test]
    fn mixed_batch_tallies_and_keeps_order() {
        let text = json(
            &[H1, O1],
            &[
                r#"{"fromUUID":"input-0","toUUID":"h1","weight":1.0,"frozen":true}"#.to_string(),
                syn("h1", "o1", "1.0"),
            ],
            "",
        );
        let inc = parse_creature_json(&text).unwrap();
        let frozen = FrozenEdges::from_creature_json(&text);
        let mut f = Finaliser::new(&inc, &frozen, policy());

        let new_zero = || syn("input-1", "h1", "0.0");
        let pointless = with(&[new_zero()], "1.0");
        let compacted = with(&[new_zero()], "1.5");
        let kept = with(&[], "2.0");
        // Zeroing the frozen edge makes core prune it, so it is refused.
        let mut refused = with(&[], "2.5");
        refused.synapses[0].weight = 0.0;

        let batch = vec![
            candidate(pointless, "pointless"),
            candidate(compacted, "compacted"),
            candidate(kept, "kept"),
            candidate(refused, "refused"),
        ];
        let out = f.finalise_candidates(batch);
        let names: Vec<&str> = out.iter().map(|c| c.provenance.mutation.as_str()).collect();
        assert_eq!(names, vec!["compacted", "kept"]);
        assert_eq!(out[0].creature.synapses.len(), 2);
        assert_eq!(weight(&out[0].creature, "h1", "o1"), Some(1.5));
        assert_eq!(
            f.tally(),
            FinaliseTally {
                quantised: 0,
                kept: 1,
                compacted: 1,
                pointless: 1,
                refused: 1
            }
        );
        assert_eq!(
            f.summary().as_deref(),
            Some("finalise: 0 quantised, 1 compacted, 1 pointless, 1 refused of 4")
        );
    }

    // Issue #318: the frozen contract.

    const H1_FROZEN: &str =
        r#"{"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY","frozen":true}"#;

    fn contract_text() -> String {
        let mut s = base_synapses();
        s.push(r#"{"fromUUID":"input-1","toUUID":"o1","weight":0.5,"frozen":true}"#.to_string());
        json(&[H1_FROZEN, O1], &s, "")
    }

    /// Parsed incumbent and its frozen set.
    fn contract() -> (CreatureExport, FrozenEdges) {
        let text = contract_text();
        (
            parse_creature_json(&text).unwrap(),
            FrozenEdges::from_creature_json(&text),
        )
    }

    /// Assert the candidate is refused with `needle` under the frozen set and
    /// kept (the control) without it.
    fn assert_refused_with_control(cand: &CreatureExport, needle: &str) {
        let (inc, frozen) = contract();
        match Finaliser::new(&inc, &frozen, policy()).finalise(cand) {
            Finalised::Refused(reason) => assert!(reason.contains(needle), "{reason}"),
            other => panic!("expected Refused({needle}), got {other:?}"),
        }
        let none = no_frozen();
        assert_eq!(
            Finaliser::new(&inc, &none, policy()).finalise(cand),
            Finalised::Kept
        );
    }

    fn assert_kept_with_control(cand: &CreatureExport) {
        let (inc, frozen) = contract();
        assert_eq!(
            Finaliser::new(&inc, &frozen, policy()).finalise(cand),
            Finalised::Kept
        );
        let none = no_frozen();
        assert_eq!(
            Finaliser::new(&inc, &none, policy()).finalise(cand),
            Finalised::Kept
        );
    }

    #[test]
    fn frozen_neuron_removal_is_refused() {
        let (inc, _) = contract();
        let mut cand = inc.clone();
        cand.neurons.retain(|n| n.uuid != "h1");
        cand.synapses
            .retain(|s| s.from_uuid != "h1" && s.to_uuid != "h1");
        assert_refused_with_control(&cand, "removes frozen neuron h1");
    }

    #[test]
    fn frozen_neuron_squash_and_type_changes_are_refused() {
        let (inc, _) = contract();
        let mut squash = inc.clone();
        squash.neurons[0].squash = Some("TANH".to_string());
        assert_refused_with_control(&squash, "squash");
        let mut kind = inc.clone();
        kind.neurons[0].neuron_type = "constant".to_string();
        assert_refused_with_control(&kind, "type");
    }

    #[test]
    #[allow(clippy::needless_update)]
    fn synapse_added_on_frozen_neuron_is_refused() {
        let (inc, _) = contract();
        let mut cand = inc.clone();
        cand.synapses.push(neat_core::SynapseExport {
            from_uuid: "input-1".to_string(),
            to_uuid: "h1".to_string(),
            weight: 0.5,
            synapse_type: None,
            ..Default::default()
        });
        assert_refused_with_control(&cand, "adds synapse");
    }

    #[test]
    fn synapse_retargeted_off_frozen_neuron_is_refused() {
        let (inc, _) = contract();
        let mut cand = inc.clone();
        cand.synapses[1].from_uuid = "input-0".to_string();
        assert_refused_with_control(&cand, "removes or retargets");
    }

    #[test]
    fn unfrozen_weight_touching_frozen_neuron_is_not_a_frozen_value() {
        let (inc, _) = contract();
        let mut cand = inc.clone();
        cand.synapses[0].weight = 2.0;
        cand.synapses[1].weight = -3.0;
        assert_kept_with_control(&cand);
    }

    fn weight_target() -> FrozenTarget {
        FrozenTarget::Weight {
            from_uuid: "input-1".to_string(),
            to_uuid: "o1".to_string(),
            synapse_type: None,
        }
    }

    fn bias_target() -> FrozenTarget {
        FrozenTarget::Bias("h1".to_string())
    }

    fn refit(target: FrozenTarget, value: f64) -> FrozenRefit {
        FrozenRefit { target, value }
    }

    fn refit_outcome(cand: &CreatureExport, r: &FrozenRefit) -> Finalised {
        let (inc, frozen) = contract();
        Finaliser::new(&inc, &frozen, policy()).finalise_refit(cand, r)
    }

    fn assert_refit_refused(cand: &CreatureExport, r: &FrozenRefit, needle: &str) {
        match refit_outcome(cand, r) {
            Finalised::Refused(reason) => assert!(reason.contains(needle), "{reason}"),
            other => panic!("expected Refused({needle}), got {other:?}"),
        }
    }

    /// Ordinary optimisation carries no refit, so changing any frozen value is
    /// refused, whatever the value (the reviewed bypass: a generated candidate
    /// that changes one frozen bias or weight to a finite value).
    #[test]
    fn ordinary_candidate_cannot_change_a_frozen_value() {
        let (inc, _) = contract();
        let mut weight = inc.clone();
        weight.synapses[2].weight = 0.75;
        assert_refused_with_control(&weight, "outside an explicit refit");
        let mut bias = inc.clone();
        bias.neurons[0].bias = 0.25;
        assert_refused_with_control(&bias, "outside an explicit refit");
        // The same refusal on the batch path production uses.
        let (inc, frozen) = contract();
        let mut f = Finaliser::new(&inc, &frozen, policy());
        assert!(
            f.finalise_candidates(vec![candidate(weight, "w"), candidate(bias, "b")])
                .is_empty()
        );
        assert_eq!(f.tally().refused, 2);
    }

    #[test]
    fn explicit_refit_of_the_named_value_is_scored() {
        let (inc, _) = contract();
        let mut weight = inc.clone();
        weight.synapses[2].weight = 0.75;
        assert_eq!(
            refit_outcome(&weight, &refit(weight_target(), 0.75)),
            Finalised::Kept
        );
        let mut bias = inc.clone();
        bias.neurons[0].bias = 0.25;
        assert_eq!(
            refit_outcome(&bias, &refit(bias_target(), 0.25)),
            Finalised::Kept
        );
    }

    #[test]
    fn refit_must_match_the_requested_target_and_value() {
        let (inc, _) = contract();
        let mut weight = inc.clone();
        weight.synapses[2].weight = 0.75;
        // Right change, wrong requested value; and right value, other target.
        assert_refit_refused(&weight, &refit(weight_target(), 0.8), "not the requested");
        assert_refit_refused(&weight, &refit(bias_target(), 0.75), "not the requested");
        // An unfrozen or missing target cannot be named.
        let unfrozen = FrozenTarget::Bias("o1".to_string());
        assert_refit_refused(&weight, &refit(unfrozen, 0.75), "not frozen");
    }

    #[test]
    fn refit_may_not_carry_a_second_change() {
        let (inc, _) = contract();
        let mut cand = inc.clone();
        cand.synapses[2].weight = 0.75;
        cand.neurons[0].bias = 0.25;
        assert_refit_refused(&cand, &refit(weight_target(), 0.75), "a refit carries one");
        // Topology is still guarded under a refit.
        let mut topo = inc.clone();
        topo.synapses[2].weight = 0.75;
        topo.neurons[0].squash = Some("TANH".to_string());
        assert_refit_refused(&topo, &refit(weight_target(), 0.75), "squash");
    }

    #[test]
    fn non_finite_refit_is_refused() {
        let (inc, _) = contract();
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let mut weight = inc.clone();
            weight.synapses[2].weight = bad;
            assert_refit_refused(&weight, &refit(weight_target(), bad), "non-finite");
            let mut bias = inc.clone();
            bias.neurons[0].bias = bad;
            assert_refit_refused(&bias, &refit(bias_target(), bad), "non-finite");
            // A finite request is not met by a non-finite candidate.
            assert_refit_refused(&weight, &refit(weight_target(), 0.75), "not the requested");
        }
    }

    /// Rejecting one refit leaves another available: each is judged alone.
    #[test]
    fn refused_refit_does_not_drop_another() {
        let (inc, frozen) = contract();
        let mut a = inc.clone();
        a.synapses[2].weight = 0.75;
        let mut both = inc.clone();
        both.synapses[2].weight = 0.9;
        both.neurons[0].bias = 0.25;
        let mut b = inc.clone();
        b.neurons[0].bias = -0.5;
        let mut f = Finaliser::new(&inc, &frozen, policy());
        let outcomes = [
            f.finalise_refit(&a, &refit(weight_target(), 0.75)),
            f.finalise_refit(&both, &refit(weight_target(), 0.9)),
            f.finalise_refit(&b, &refit(bias_target(), -0.5)),
        ];
        assert_eq!(outcomes[0], Finalised::Kept);
        assert!(matches!(outcomes[1], Finalised::Refused(_)));
        assert_eq!(outcomes[2], Finalised::Kept);
        assert_eq!(f.tally().refused, 1);
        assert_eq!(f.tally().kept, 2);
    }
}
