//! Path-level proof of issue #324: every candidate producer emits IF
//! conditions that are either the incumbent's own or on the run's grid, and
//! quantisation never touches a non-condition weight or a bias.
//!
//! One synthetic creature carries an IF neuron `h` whose condition has two
//! input terms and a constant threshold term with bias 2.5, plus positive and
//! negative branch synapses. Each producer is driven through its public API and
//! its own finalisation; [`check_conditions`] is the one shared invariant.
//!
//! Issue #325 adds the condition-term cases: a structural add that proposes a
//! new `condition` synapse is quantised by the finaliser, its recorded graft
//! keeps its role and is re-quantised on the replaying run's grid, and a
//! frozen condition synapse leaves the whole condition as built.
//! Synthetic fixtures only: nothing here claims one factor beats another.

use neat_ai_lamarck::backprop::{BackpropConfig, LearningSignal, WeightSignal};
use neat_ai_lamarck::candidates::{
    Candidate, CandidateGenContext, CandidateStrategy, generate_candidates,
};
use neat_ai_lamarck::combos::{
    ComboSelectRequest, merge_candidate_deltas, select_best_with_combinations,
};
use neat_ai_lamarck::condition_quantise::{
    QUANTISE_TAG, QuantisePolicy, condition_on_grid, is_if, normalised_condition,
    quantise_conditions,
};
use neat_ai_lamarck::finalise::Finaliser;
use neat_ai_lamarck::focus::{FocusNeuronStats, IncomingSourceStats};
use neat_ai_lamarck::followup::{FollowUpParent, plan_probes, probe_candidate};
use neat_ai_lamarck::grafts::{
    GraftReplayRequest, GraftStore, apply_graft, graft_from_add_synapse,
    record_structural_acceptance, replay_grafts,
};
use neat_ai_lamarck::mirror::MirrorPolicy;
use neat_ai_lamarck::neutral_prune::FrozenEdges;
use neat_ai_lamarck::observations::{ObservationsStatistics, ScalarStats, StatsMode};
use neat_ai_lamarck::scorer::{DirectoryScorer, ScoreResult, ScoreSample, ScorerError};
use neat_ai_lamarck::structural::RankedSource;
use neat_core::{CreatureExport, parse_creature_json};
use rand::{SeedableRng, rngs::StdRng};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

const FACTOR: f64 = 0.05;

/// The IF neuron `h`: condition `0.8·x0 − 0.45·x1 + (−0.1 × 2.5)` (off the
/// 0.05 grid once normalised, as a legacy creature would be), branches on x2
/// and x3.
fn incumbent() -> CreatureExport {
    parse_creature_json(INCUMBENT_JSON).unwrap()
}

const INCUMBENT_JSON: &str = r#"{
      "semanticVersion":"4.0.0","forwardOnly":true,"input":4,"output":1,
      "neurons":[
        {"type":"constant","uuid":"c1","bias":2.5},
        {"type":"hidden","uuid":"h","bias":0.0,"squash":"IF"},
        {"type":"output","uuid":"o","bias":0.0,"squash":"IDENTITY"}
      ],
      "synapses":[
        {"fromUUID":"input-0","toUUID":"h","weight":0.8,"type":"condition"},
        {"fromUUID":"input-1","toUUID":"h","weight":-0.45,"type":"condition"},
        {"fromUUID":"input-2","toUUID":"h","weight":-0.5,"type":"negative"},
        {"fromUUID":"input-3","toUUID":"h","weight":0.5,"type":"positive"},
        {"fromUUID":"c1","toUUID":"h","weight":-0.1,"type":"condition"},
        {"fromUUID":"h","toUUID":"o","weight":1.0}
      ]
    }"#;

/// The same creature with the constant's condition synapse marked frozen.
fn frozen_incumbent_json() -> String {
    let marked = INCUMBENT_JSON.replace(
        r#"{"fromUUID":"c1","toUUID":"h","weight":-0.1,"type":"condition"}"#,
        r#"{"fromUUID":"c1","toUUID":"h","weight":-0.1,"type":"condition","frozen":true}"#,
    );
    assert_ne!(marked, INCUMBENT_JSON);
    marked
}

type SynapseKey = (String, String, Option<String>);

fn synapse_weights(c: &CreatureExport) -> BTreeMap<SynapseKey, f64> {
    c.synapses
        .iter()
        .map(|s| {
            (
                (
                    s.from_uuid.clone(),
                    s.to_uuid.clone(),
                    s.synapse_type.clone(),
                ),
                s.weight,
            )
        })
        .collect()
}

fn same_condition(a: Option<Vec<(String, f64)>>, b: Option<Vec<(String, f64)>>) -> bool {
    let to_map = |v: Option<Vec<(String, f64)>>| -> Option<BTreeMap<String, f64>> {
        v.map(|v| v.into_iter().collect())
    };
    match (to_map(a), to_map(b)) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.get(k).is_some_and(|w| (v - w).abs() <= 1e-9))
        }
        _ => false,
    }
}

/// The shared invariant. For every IF neuron of `finalised`, the normalised
/// condition equals the incumbent's or every coefficient is on the run grid;
/// and against `built` (the producer's output before finalisation) no
/// non-condition synapse weight and no bias moved.
fn check_conditions(
    incumbent: &CreatureExport,
    built: &CreatureExport,
    finalised: &CreatureExport,
    factor: f64,
) -> Result<(), String> {
    for n in finalised.neurons.iter().filter(|n| is_if(n)) {
        let kept = same_condition(
            normalised_condition(incumbent, &n.uuid),
            normalised_condition(finalised, &n.uuid),
        );
        if !kept && !condition_on_grid(finalised, &n.uuid, factor) {
            return Err(format!(
                "IF {} changed its condition off the {factor} grid: {:?}",
                n.uuid,
                normalised_condition(finalised, &n.uuid)
            ));
        }
    }
    let built_weights = synapse_weights(built);
    for s in finalised
        .synapses
        .iter()
        .filter(|s| s.synapse_type.as_deref() != Some("condition"))
    {
        let key = (
            s.from_uuid.clone(),
            s.to_uuid.clone(),
            s.synapse_type.clone(),
        );
        match built_weights.get(&key) {
            Some(w) if w.to_bits() == s.weight.to_bits() => {}
            other => {
                return Err(format!(
                    "non-condition synapse {key:?} moved: {other:?} -> {}",
                    s.weight
                ));
            }
        }
    }
    for n in &finalised.neurons {
        match built.neurons.iter().find(|b| b.uuid == n.uuid) {
            Some(b) if b.bias.to_bits() == n.bias.to_bits() => {}
            other => {
                return Err(format!(
                    "bias of {} moved: {:?} -> {}",
                    n.uuid,
                    other.map(|b| b.bias),
                    n.bias
                ));
            }
        }
    }
    Ok(())
}

fn condition_changed(incumbent: &CreatureExport, c: &CreatureExport) -> bool {
    !same_condition(
        normalised_condition(incumbent, "h"),
        normalised_condition(c, "h"),
    )
}

fn scalar() -> ScalarStats {
    ScalarStats {
        count: 10,
        mean: 0.0,
        variance: 1.0,
        std_dev: 1.0,
        min: -1.0,
        max: 1.0,
        zero_count: 0,
        non_zero_count: 10,
        non_finite_count: 0,
        mean_abs: 0.5,
        rms: 1.0,
        skewness: 0.0,
        excess_kurtosis: 0.0,
        quantiles: [0.0; 7],
    }
}

fn observations() -> ObservationsStatistics {
    ObservationsStatistics {
        format_version: "1.0.0".into(),
        algorithm_version: "1.0.0".into(),
        mode: StatsMode::Full,
        sample_record_limit: None,
        input_count: 4,
        output_count: 1,
        record_count: 10,
        corpus_identity: "condition-paths".into(),
        created_at_unix: 0,
        inputs: vec![scalar(), scalar(), scalar(), scalar()],
        outputs: vec![scalar()],
        input_correlations: vec![],
        input_target_correlations: vec![],
    }
}

/// A mirrored batch focused on `h`, whose condition synapses are its incoming
/// sources, so the weight strategies move condition terms.
fn generated_batch(incumbent: &CreatureExport) -> Vec<Candidate> {
    generated_batch_with(incumbent, None)
}

fn generated_batch_with(
    incumbent: &CreatureExport,
    ranked_sources: Option<&[RankedSource]>,
) -> Vec<Candidate> {
    let focus = FocusNeuronStats {
        neuron_uuid: "h".into(),
        squash: Some("IF".into()),
        incoming_count: 5,
        pre_variance: 0.04,
        ..FocusNeuronStats::default()
    };
    let incoming: Vec<IncomingSourceStats> = incumbent
        .synapses
        .iter()
        .enumerate()
        .filter(|(_, s)| s.to_uuid == "h" && s.synapse_type.as_deref() == Some("condition"))
        .map(|(i, s)| IncomingSourceStats {
            synapse_index: i,
            from_uuid: s.from_uuid.clone(),
            weight: s.weight,
            is_input: s.from_uuid.starts_with("input-"),
            input_index: s
                .from_uuid
                .strip_prefix("input-")
                .and_then(|x| x.parse().ok()),
            mean: 0.0,
            variance: 1.0,
            std_dev: 1.0,
            correlation_with_error: Some(0.4),
            weight_signal_count: Some(4.0),
            proposed_weight_delta: Some(0.03),
            mean_weight_sensitivity: Some(0.2),
        })
        .collect();
    let observations = observations();
    let backprop = BackpropConfig::default();
    let mut learning = LearningSignal::new(incumbent.neurons.len(), incumbent.synapses.len());
    learning.weights.fill(WeightSignal {
        count: 4.0,
        total_positive_activation: 2.0,
        count_positive: 4.0,
        total_positive_adjusted_value: 1.0,
        ..WeightSignal::default()
    });
    let ctx = CandidateGenContext {
        incumbent,
        focus_uuid: "h",
        focus_stats: &focus,
        incoming: &incoming,
        observations: &observations,
        ranked_sources,
        learning: Some(&learning),
        backprop: &backprop,
        structural_only: false,
        mirror: MirrorPolicy {
            enabled: true,
            dead_axes: &[],
        },
    };
    generate_candidates(&ctx, 64, &mut StdRng::seed_from_u64(7))
}

/// Finalise `built` one by one, pairing each survivor with what it was built as.
fn finalise_each(incumbent: &CreatureExport, built: Vec<Candidate>) -> Vec<(Candidate, Candidate)> {
    finalise_each_frozen(incumbent, built, &FrozenEdges::default())
}

fn finalise_each_frozen(
    incumbent: &CreatureExport,
    built: Vec<Candidate>,
    frozen: &FrozenEdges,
) -> Vec<(Candidate, Candidate)> {
    let mut finaliser = Finaliser::new(incumbent, frozen, QuantisePolicy::set(FACTOR));
    built
        .into_iter()
        .filter_map(|b| {
            let out = finaliser.finalise_candidates(vec![b.clone()]);
            out.into_iter().next().map(|f| (b, f))
        })
        .collect()
}

#[test]
fn every_generated_strategy_emits_kept_or_on_grid_conditions() {
    let inc = incumbent();
    let pairs = finalise_each(&inc, generated_batch(&inc));
    let mut covered = BTreeMap::new();
    for (built, finalised) in &pairs {
        check_conditions(&inc, &built.creature, &finalised.creature, FACTOR)
            .unwrap_or_else(|e| panic!("{}: {e}", built.provenance.mutation));
        if condition_changed(&inc, &built.creature) {
            assert!(
                condition_on_grid(&finalised.creature, "h", FACTOR),
                "{}",
                built.provenance.mutation
            );
            let mirrored = built.provenance.mutation.starts_with("mirror ");
            *covered
                .entry((format!("{:?}", built.provenance.strategy), mirrored))
                .or_insert(0) += 1;
        }
    }
    for (strategy, mirrored) in [
        ("StatsWeight", false),
        ("Random", false),
        ("StructuralWeaken", false),
        ("StatsWeight", true),
    ] {
        assert!(
            covered.contains_key(&(strategy.to_string(), mirrored)),
            "no finalised {strategy} (mirrored={mirrored}) candidate moved the condition: {covered:?}"
        );
    }
}

#[test]
fn follow_up_probes_emit_kept_or_on_grid_conditions() {
    let inc = incumbent();
    // The accepted winner: a finalised condition change.
    let (_, winner) = finalise_each(&inc, generated_batch(&inc))
        .into_iter()
        .find(|(b, _)| {
            b.provenance.strategy == CandidateStrategy::StatsWeight
                && condition_changed(&inc, &b.creature)
        })
        .expect("a statistics-weight condition change to follow up");
    let parent = FollowUpParent {
        experiment: 1,
        winner_stem: "candidate-000".into(),
        strategy: winner.provenance.strategy,
        focus_neuron: "h".into(),
    };
    let backprop = BackpropConfig::default();
    let probes: Vec<Candidate> = plan_probes(&inc, &winner.creature)
        .iter()
        .filter_map(|p| probe_candidate(&winner.creature, p, &backprop, &parent))
        .collect();
    assert!(
        probes
            .iter()
            .any(|p| p.provenance.strategy == CandidateStrategy::FollowUp
                && condition_changed(&winner.creature, &p.creature)),
        "a follow-up probe must move the condition"
    );
    let pairs = finalise_each(&winner.creature, probes);
    assert!(!pairs.is_empty());
    for (built, finalised) in &pairs {
        check_conditions(
            &winner.creature,
            &built.creature,
            &finalised.creature,
            FACTOR,
        )
        .unwrap_or_else(|e| panic!("{}: {e}", built.provenance.mutation));
    }
}

#[test]
fn the_invariant_fails_for_a_condition_change_that_skipped_the_finaliser() {
    let inc = incumbent();
    let built = generated_batch(&inc)
        .into_iter()
        .find(|c| condition_changed(&inc, &c.creature))
        .expect("a condition-changing candidate");
    let err = check_conditions(&inc, &built.creature, &built.creature, FACTOR)
        .expect_err("an unfinalised condition change is off the grid");
    assert!(err.contains("off the 0.05 grid"), "{err}");
}

/// Scores every creature in a directory: the incumbent at 0.5, a
/// combination at 0.7, anything else at 0.6. Keeps what it was shown.
#[derive(Default)]
struct RecordingScorer {
    seen: Mutex<Vec<(String, String)>>,
}

impl DirectoryScorer for RecordingScorer {
    fn score_directory_sampled(
        &self,
        candidates_dir: &Path,
        _training_data: &Path,
        _sample: ScoreSample,
    ) -> Result<BTreeMap<String, ScoreResult>, ScorerError> {
        let mut map = BTreeMap::new();
        for entry in fs::read_dir(candidates_dir).unwrap().flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            let Some(stem) = name.strip_suffix(".json") else {
                continue;
            };
            let score = if stem == "baseline" {
                0.5
            } else if stem.starts_with("combo-") {
                0.7
            } else {
                0.6
            };
            self.seen
                .lock()
                .unwrap()
                .push((stem.to_string(), fs::read_to_string(entry.path()).unwrap()));
            map.insert(stem.to_string(), result(score));
        }
        Ok(map)
    }
}

fn result(score: f64) -> ScoreResult {
    ScoreResult {
        score,
        error: 1.0 - score,
        complexity_penalty: 0.0,
    }
}

fn with_weight(c: &CreatureExport, from: &str, weight: f64) -> CreatureExport {
    let mut out = c.clone();
    out.synapses
        .iter_mut()
        .find(|s| s.from_uuid == from && s.synapse_type.as_deref() == Some("condition"))
        .unwrap()
        .weight = weight;
    out
}

#[test]
fn a_combination_of_two_condition_moves_is_quantised() {
    let dir = tempfile::tempdir().unwrap();
    let inc = incumbent();
    // Each member moves a different term of the same condition, off the grid.
    let members: Vec<Candidate> = generated_batch(&inc)
        .into_iter()
        .take(2)
        .zip([("input-1", -0.4237), ("c1", -0.1263)])
        .map(|(mut c, (from, w))| {
            c.creature = with_weight(&inc, from, w);
            c
        })
        .collect();
    let scores: BTreeMap<String, ScoreResult> = [
        ("candidate-000".to_string(), result(0.6)),
        ("candidate-001".to_string(), result(0.6)),
    ]
    .into();
    let frozen = FrozenEdges::default();
    let scorer = RecordingScorer::default();
    let combo_dir = dir.path().join("combos");
    let selection = select_best_with_combinations(
        &scorer,
        ComboSelectRequest {
            training_data: dir.path(),
            incumbent: &inc,
            candidates: &members,
            scores: &scores,
            baseline: &result(0.5),
            min_improvement: 1e-6,
            source_dir: dir.path(),
            combo_work_dir: &combo_dir,
            frozen: &frozen,
            quantise: QuantisePolicy::set(FACTOR),
        },
    )
    .unwrap()
    .expect("the combination improves");
    assert_eq!(selection.member_indices.len(), 2, "{selection:?}");
    let combined =
        parse_creature_json(&fs::read_to_string(&selection.creature_path).unwrap()).unwrap();
    let merged =
        merge_candidate_deltas(&inc, &[&members[0].creature, &members[1].creature]).unwrap();
    assert!(condition_changed(&inc, &merged));
    assert!(
        !condition_on_grid(&merged, "h", FACTOR),
        "the raw merge is off the grid"
    );
    check_conditions(&inc, &merged, &combined, FACTOR).unwrap();
    assert!(condition_on_grid(&combined, "h", FACTOR));
}

#[test]
fn a_combination_on_same_source_if_branches_is_scored() {
    let dir = tempfile::tempdir().unwrap();
    // Both branches come from input-2; input-3 is unused (#328).
    let mut inc = incumbent();
    inc.synapses
        .iter_mut()
        .find(|s| s.from_uuid == "input-3")
        .unwrap()
        .from_uuid = "input-2".into();
    let members: Vec<Candidate> = generated_batch(&inc)
        .into_iter()
        .take(2)
        .zip([("input-1", -0.4237), ("c1", -0.1263)])
        .map(|(mut c, (from, w))| {
            c.creature = with_weight(&inc, from, w);
            c
        })
        .collect();
    assert_eq!(members.len(), 2);
    let scores: BTreeMap<String, ScoreResult> = [
        ("candidate-000".to_string(), result(0.6)),
        ("candidate-001".to_string(), result(0.6)),
    ]
    .into();
    let frozen = FrozenEdges::default();
    let scorer = RecordingScorer::default();
    let combo_dir = dir.path().join("combos");
    let selection = select_best_with_combinations(
        &scorer,
        ComboSelectRequest {
            training_data: dir.path(),
            incumbent: &inc,
            candidates: &members,
            scores: &scores,
            baseline: &result(0.5),
            min_improvement: 1e-6,
            source_dir: dir.path(),
            combo_work_dir: &combo_dir,
            frozen: &frozen,
            quantise: QuantisePolicy::set(FACTOR),
        },
    )
    .unwrap()
    .expect("the combination improves");
    assert_eq!(selection.member_indices.len(), 2, "{selection:?}");
    let combined =
        parse_creature_json(&fs::read_to_string(&selection.creature_path).unwrap()).unwrap();
    let weights = synapse_weights(&combined);
    for (ty, w) in [("negative", -0.5), ("positive", 0.5)] {
        let key = ("input-2".to_string(), "h".to_string(), Some(ty.to_string()));
        assert_eq!(weights.get(&key), Some(&w), "{ty} branch");
    }
}

#[test]
fn replaying_an_untyped_structural_graft_leaves_the_condition_alone() {
    let dir = tempfile::tempdir().unwrap();
    let host = incumbent();
    let mut store = GraftStore::new();
    store.upsert(graft_from_add_synapse("input-2", "o", 0.25));
    let frozen = FrozenEdges::default();
    let scorer = RecordingScorer::default();
    let replay = replay_grafts(
        &scorer,
        GraftReplayRequest {
            host: &host,
            store,
            training_data: dir.path(),
            work_dir: &dir.path().join("grafts"),
            deadline: Instant::now() + Duration::from_secs(60),
            min_improvement: 1e-6,
            baseline_hint: None,
            frozen: &frozen,
            quantise: QuantisePolicy::set(FACTOR),
        },
    )
    .unwrap_or_else(|e| panic!("{}", e.message));
    assert_eq!(replay.grafts_applied, 1);
    assert!(
        replay
            .creature
            .synapses
            .iter()
            .any(|s| s.from_uuid == "input-2" && s.to_uuid == "o")
    );
    // The IF's condition weights are byte-identical; nothing else moved either.
    let before: Vec<u64> = host
        .synapses
        .iter()
        .filter(|s| s.synapse_type.as_deref() == Some("condition"))
        .map(|s| s.weight.to_bits())
        .collect();
    let after: Vec<u64> = replay
        .creature
        .synapses
        .iter()
        .filter(|s| s.synapse_type.as_deref() == Some("condition"))
        .map(|s| s.weight.to_bits())
        .collect();
    assert_eq!(before, after);
    check_conditions(&host, &replay.creature, &replay.creature, FACTOR).unwrap();
    // No creature the replay scored was tagged as a quantised condition.
    let seen = scorer.seen.lock().unwrap();
    assert!(seen.iter().any(|(stem, _)| stem != "baseline"));
    for (stem, text) in seen.iter() {
        assert!(
            !text.contains(QUANTISE_TAG),
            "{stem} carries {QUANTISE_TAG}"
        );
    }
}

/// The ranked source for the condition-term cases: input-2 reaches `h` only
/// through its negative term. 0.002 normalises to 0.0025, under half the 0.05
/// grid step, so quantising must move it.
fn condition_source() -> Vec<RankedSource> {
    vec![RankedSource {
        from_uuid: "input-2".into(),
        score: 0.5,
        direction: 1.0,
        weight_scale: 0.002,
        ols_weight: None,
    }]
}

fn is_condition_add(c: &Candidate) -> bool {
    c.provenance.strategy == CandidateStrategy::StructuralAdd
        && c.creature.synapses.iter().any(|s| {
            s.from_uuid == "input-2"
                && s.to_uuid == "h"
                && s.synapse_type.as_deref() == Some("condition")
        })
}

fn condition_add_weight(c: &CreatureExport) -> f64 {
    c.synapses
        .iter()
        .find(|s| {
            s.from_uuid == "input-2"
                && s.to_uuid == "h"
                && s.synapse_type.as_deref() == Some("condition")
        })
        .expect("a condition synapse input-2 -> h")
        .weight
}

fn c1_condition_bits(c: &CreatureExport) -> u64 {
    c.synapses
        .iter()
        .find(|s| s.from_uuid == "c1" && s.synapse_type.as_deref() == Some("condition"))
        .unwrap()
        .weight
        .to_bits()
}

fn built_condition_add(inc: &CreatureExport) -> Candidate {
    let ranked = condition_source();
    generated_batch_with(inc, Some(&ranked))
        .into_iter()
        .find(is_condition_add)
        .expect("a structural add of a condition term input-2 -> h")
}

#[test]
fn structural_add_of_a_condition_term_is_quantised() {
    let inc = incumbent();
    let built = built_condition_add(&inc);
    assert!(
        built.provenance.mutation.contains("[condition]"),
        "{}",
        built.provenance.mutation
    );
    assert_eq!(condition_add_weight(&built.creature), 0.002);

    let pairs = finalise_each(&inc, vec![built.clone()]);
    let (_, finalised) = pairs
        .first()
        .expect("the condition add survives finalising");
    check_conditions(&inc, &built.creature, &finalised.creature, FACTOR).unwrap();
    assert!(condition_on_grid(&finalised.creature, "h", FACTOR));

    let weight = condition_add_weight(&finalised.creature);
    assert_ne!(weight, 0.0);
    let coef = normalised_condition(&finalised.creature, "h")
        .unwrap()
        .into_iter()
        .find(|(k, _)| k == "input-2")
        .map(|(_, v)| v)
        .expect("input-2 is a condition term");
    assert!((coef.abs() - 0.05).abs() < 1e-9, "coefficient {coef}");
    neat_ai_lamarck::validate::validate_creature(&finalised.creature, "test").unwrap();
}

#[test]
fn replaying_a_condition_term_graft_requantises_on_the_run_grid() {
    let dir = tempfile::tempdir().unwrap();
    let inc = incumbent();
    let built = built_condition_add(&inc);
    let pairs = finalise_each(&inc, vec![built]);
    let accepted = &pairs.first().expect("survives").1.creature;
    assert!(condition_on_grid(accepted, "h", 0.05));
    assert!(!condition_on_grid(accepted, "h", 0.1));

    let mut store = GraftStore::new();
    let id = record_structural_acceptance(&mut store, &inc, accepted);
    assert_eq!(id.as_deref(), Some("edge:input-2->h[condition]"));
    let path = dir.path().join("grafts.json");
    store.save(&path).unwrap();
    let store = GraftStore::load(&path).unwrap();
    let graft = store
        .get("edge:input-2->h[condition]")
        .expect("loaded graft")
        .clone();
    assert_eq!(graft.synapses.len(), 1);
    assert_eq!(graft.synapses[0].synapse_type.as_deref(), Some("condition"));

    let frozen = FrozenEdges::default();
    let scorer = RecordingScorer::default();
    let replay = replay_grafts(
        &scorer,
        GraftReplayRequest {
            host: &inc,
            store,
            training_data: dir.path(),
            work_dir: &dir.path().join("grafts-work"),
            deadline: Instant::now() + Duration::from_secs(60),
            min_improvement: 1e-6,
            baseline_hint: None,
            frozen: &frozen,
            quantise: QuantisePolicy::set(0.1),
        },
    )
    .unwrap_or_else(|e| panic!("{}", e.message));
    assert_eq!(replay.grafts_applied, 1);
    assert!(
        replay
            .creature
            .synapses
            .iter()
            .any(|s| s.from_uuid == "input-2"
                && s.to_uuid == "h"
                && s.synapse_type.as_deref() == Some("condition"))
    );
    assert!(condition_on_grid(&replay.creature, "h", 0.1));
    let applied = apply_graft(&inc, &graft).unwrap();
    check_conditions(&inc, &applied, &replay.creature, 0.1).unwrap();
    let seen = scorer.seen.lock().unwrap();
    for (stem, text) in seen.iter() {
        assert!(
            !text.contains(QUANTISE_TAG),
            "{stem} carries {QUANTISE_TAG}"
        );
    }
}

#[test]
fn a_condition_term_beside_a_frozen_condition_synapse_leaves_it_as_built() {
    let dir = tempfile::tempdir().unwrap();
    let text = frozen_incumbent_json();
    let inc = parse_creature_json(&text).unwrap();
    let frozen = FrozenEdges::from_creature_json(&text);
    let built = built_condition_add(&inc);

    let pairs = finalise_each_frozen(&inc, vec![built.clone()], &frozen);
    let (_, finalised) = pairs
        .first()
        .expect("the condition add survives finalising");
    assert_eq!(
        c1_condition_bits(&finalised.creature),
        c1_condition_bits(&inc)
    );
    assert_eq!(
        condition_add_weight(&finalised.creature).to_bits(),
        condition_add_weight(&built.creature).to_bits()
    );
    assert!(quantise_conditions(&inc, &built.creature, FACTOR, &frozen).is_none());

    let mut store = GraftStore::new();
    let id = record_structural_acceptance(&mut store, &inc, &finalised.creature);
    assert_eq!(id.as_deref(), Some("edge:input-2->h[condition]"));
    let scorer = RecordingScorer::default();
    let replay = replay_grafts(
        &scorer,
        GraftReplayRequest {
            host: &inc,
            store,
            training_data: dir.path(),
            work_dir: &dir.path().join("grafts"),
            deadline: Instant::now() + Duration::from_secs(60),
            min_improvement: 1e-6,
            baseline_hint: None,
            frozen: &frozen,
            quantise: QuantisePolicy::set(FACTOR),
        },
    )
    .unwrap_or_else(|e| panic!("{}", e.message));
    assert_eq!(replay.grafts_applied, 1);
    assert_eq!(c1_condition_bits(&replay.creature), c1_condition_bits(&inc));
    let seen = scorer.seen.lock().unwrap();
    for (stem, text) in seen.iter() {
        assert!(
            !text.contains(QUANTISE_TAG),
            "{stem} carries {QUANTISE_TAG}"
        );
    }
}
