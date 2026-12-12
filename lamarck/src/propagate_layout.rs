//! Build [`PropagateInput`] from a [`CreatureExport`] and fold reverse-topo
//! backprop into an export-indexed [`LearningSignal`].
//!
//! The reverse-topological loop itself lives in neat-core
//! ([`neat_core::propagate_topological_loop_with_roles`]), which also trains the
//! aggregate squashes (`IF` / `MINIMUM` / `MAXIMUM` / `MEAN`) through the links
//! that carried each record's activation (neat-core #929). This module is the
//! Lamarck creature/training-data bridge (issue #2).

use crate::backprop::{BackpropConfig, LearningSignal};
use neat_core::{
    CompiledNetwork, CreatureExport, NEURON_TYPE_CONSTANT, NEURON_TYPE_HIDDEN, NEURON_TYPE_INPUT,
    NEURON_TYPE_OUTPUT, NeuronInput, PropagateInput, SquashType, SynapseInput, SynapseType,
    TrainingDataConfig, apply_get_range, parse_squash_name, parse_synapse_type,
    propagate_topological_loop_with_roles,
};
use rand::{Rng, RngExt};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

/// Topology caches reused across training records for one creature.
#[derive(Debug, Clone)]
pub struct PropagateLayout {
    /// Virtual inputs + export neurons.
    pub neuron_count: usize,
    /// `creature.input`.
    pub input_count: usize,
    /// `creature.output`.
    pub output_count: usize,
    /// Squash / type / range templates (activations filled per record).
    pub neuron_templates: Vec<NeuronTemplate>,
    /// Synapses in export order.
    pub synapse_templates: Vec<SynapseTemplate>,
    /// Inward adjacency starts (per propagate neuron index).
    pub inward_starts: Vec<u32>,
    /// Inward adjacency counts.
    pub inward_counts: Vec<u32>,
    /// Flat inward synapse indices (export synapse ids).
    pub inward_synapse_indices: Vec<u32>,
    /// Reverse topological order (non-input indices, outputs first for forward-only).
    pub reverse_topo_order: Vec<u32>,
    /// UUID → propagate neuron index.
    pub uuid_to_prop: HashMap<String, usize>,
    /// One role per export synapse, in export order: neat-core selects each
    /// aggregate's carrying links from these per record.
    pub synapse_roles: Vec<SynapseType>,
}

/// Static per-neuron fields (activation filled per record).
#[derive(Debug, Clone)]
pub struct NeuronTemplate {
    /// The creature's own squash discriminant. neat-core presents an aggregate
    /// squash as `IDENTITY` over its carrying links itself.
    pub squash_type: u8,
    /// Neuron category code.
    pub neuron_type: u8,
    /// Bias snapshot from the creature (inputs use 0).
    pub bias: f64,
    /// Range low for target clamping.
    pub range_low: f32,
    /// Range high for target clamping.
    pub range_high: f32,
}

/// Static per-synapse fields (weights filled per record from creature).
#[derive(Debug, Clone)]
pub struct SynapseTemplate {
    /// Source propagate index.
    pub from: u32,
    /// Destination propagate index.
    pub to: u32,
    /// Export weight.
    pub weight: f64,
}

/// Sparse selection flags for one accumulate pass.
#[derive(Debug, Clone)]
pub struct SparseSelection {
    /// Neurons that accumulate weight/bias updates (`updateNeeded`).
    pub update_needed: HashSet<usize>,
    /// Neurons that participate in error distribution (`propagateNeeded`).
    pub propagate_needed: HashSet<usize>,
}

impl PropagateLayout {
    /// Build layout caches from a creature export.
    pub fn from_creature(creature: &CreatureExport) -> Result<Self, String> {
        let input_count = creature.input;
        let output_count = creature.output;
        let neuron_count = input_count + creature.neurons.len();

        let mut uuid_to_prop: HashMap<String, usize> = HashMap::new();
        for i in 0..input_count {
            uuid_to_prop.insert(format!("input-{i}"), i);
        }
        for (i, n) in creature.neurons.iter().enumerate() {
            uuid_to_prop.insert(n.uuid.clone(), input_count + i);
        }

        let mut neuron_templates = Vec::with_capacity(neuron_count);
        for i in 0..input_count {
            let _ = i;
            let (lo, hi) = apply_get_range(SquashType::Identity);
            neuron_templates.push(NeuronTemplate {
                squash_type: SquashType::Identity as u8,
                neuron_type: NEURON_TYPE_INPUT,
                bias: 0.0,
                range_low: lo,
                range_high: hi,
            });
        }
        for n in &creature.neurons {
            let squash = match n.squash.as_deref() {
                None => SquashType::Identity,
                Some(name) => parse_squash_name(name).map_err(|e| e.to_string())?,
            };
            let (lo, hi) = apply_get_range(squash);
            let neuron_type = match n.neuron_type.as_str() {
                "output" => NEURON_TYPE_OUTPUT,
                "constant" => NEURON_TYPE_CONSTANT,
                _ => NEURON_TYPE_HIDDEN,
            };
            neuron_templates.push(NeuronTemplate {
                squash_type: squash as u8,
                neuron_type,
                bias: n.bias,
                range_low: lo,
                range_high: hi,
            });
        }

        let mut synapse_templates = Vec::with_capacity(creature.synapses.len());
        let mut synapse_roles = Vec::with_capacity(creature.synapses.len());
        for s in &creature.synapses {
            let from = *uuid_to_prop
                .get(&s.from_uuid)
                .ok_or_else(|| format!("unknown synapse from {}", s.from_uuid))?;
            let to = *uuid_to_prop
                .get(&s.to_uuid)
                .ok_or_else(|| format!("unknown synapse to {}", s.to_uuid))?;
            synapse_templates.push(SynapseTemplate {
                from: from as u32,
                to: to as u32,
                weight: s.weight,
            });
            synapse_roles.push(parse_synapse_type(s.synapse_type.as_deref()));
        }

        let mut inward_lists: Vec<Vec<u32>> = vec![Vec::new(); neuron_count];
        for (syn_idx, syn) in synapse_templates.iter().enumerate() {
            inward_lists[syn.to as usize].push(syn_idx as u32);
        }
        let mut inward_starts = Vec::with_capacity(neuron_count);
        let mut inward_counts = Vec::with_capacity(neuron_count);
        let mut inward_synapse_indices = Vec::new();
        for list in &inward_lists {
            inward_starts.push(inward_synapse_indices.len() as u32);
            inward_counts.push(list.len() as u32);
            inward_synapse_indices.extend_from_slice(list);
        }

        // Forward-only creatures keep export order ≈ activation order; reverse
        // non-input indices so outputs (at the end) are visited first.
        let reverse_topo_order: Vec<u32> = (input_count..neuron_count)
            .rev()
            .map(|i| i as u32)
            .collect();

        Ok(Self {
            neuron_count,
            input_count,
            output_count,
            neuron_templates,
            synapse_templates,
            inward_starts,
            inward_counts,
            inward_synapse_indices,
            reverse_topo_order,
            uuid_to_prop,
            synapse_roles,
        })
    }
}

/// Select sparse neurons with injectable RNG (TS `SparseConfig` / `chooseNeurons`).
///
/// When `sparse_ratio >= 1.0`, every hidden/output neuron is selected.
pub fn select_sparse(
    creature: &CreatureExport,
    layout: &PropagateLayout,
    config: &BackpropConfig,
    rng: &mut impl Rng,
) -> SparseSelection {
    let eligible: Vec<usize> = creature
        .neurons
        .iter()
        .enumerate()
        .filter(|(_, n)| n.neuron_type == "hidden" || n.neuron_type == "output")
        .map(|(i, _)| layout.input_count + i)
        .collect();

    let mut update_needed = HashSet::new();
    if config.sparse_ratio >= 1.0 - f64::EPSILON || eligible.is_empty() {
        update_needed.extend(eligible.iter().copied());
    } else {
        let target = ((eligible.len() as f64) * config.sparse_ratio.clamp(0.0, 1.0))
            .ceil()
            .max(1.0) as usize;
        let mut pool = eligible.clone();
        // Fisher–Yates with injected RNG.
        for i in (1..pool.len()).rev() {
            let j = rng.random_range(0..=i);
            pool.swap(i, j);
        }
        update_needed.extend(pool.into_iter().take(target));
    }

    // Paths-to-output: BFS forward from selected neurons along outgoing edges.
    let mut outgoing: HashMap<usize, Vec<usize>> = HashMap::new();
    for syn in &layout.synapse_templates {
        outgoing
            .entry(syn.from as usize)
            .or_default()
            .push(syn.to as usize);
    }
    let mut propagate_needed = update_needed.clone();
    let mut queue: VecDeque<usize> = update_needed.iter().copied().collect();
    while let Some(cur) = queue.pop_front() {
        if let Some(nexts) = outgoing.get(&cur) {
            for &n in nexts {
                if propagate_needed.insert(n) {
                    queue.push_back(n);
                }
            }
        }
    }

    SparseSelection {
        update_needed,
        propagate_needed,
    }
}

/// Build the per-record propagate neuron inputs.
///
/// The layout and sparse selection arrive as plain parameters on purpose: read
/// through `&mut self` fields instead, this loop measured ~40% slower on a
/// 2 500-neuron creature (the per-neuron hash-set lookups stop being hoisted).
/// It is the hottest loop in the learning pass — keep it reading locals.
#[inline(always)]
fn build_neuron_inputs(
    layout: &PropagateLayout,
    sparse: &SparseSelection,
    network: &CompiledNetwork,
) -> Vec<NeuronInput> {
    let mut neurons: Vec<NeuronInput> = Vec::with_capacity(layout.neuron_count);
    for (prop_idx, tmpl) in layout.neuron_templates.iter().enumerate() {
        let activation = network.activations().get(prop_idx).copied().unwrap_or(0.0);
        let hint = if prop_idx < layout.input_count {
            activation
        } else {
            let rel = prop_idx - layout.input_count;
            network
                .hint_values()
                .get(rel)
                .copied()
                .unwrap_or(activation)
        };
        neurons.push(NeuronInput {
            squash_type: tmpl.squash_type,
            neuron_type: tmpl.neuron_type,
            propagate_needed: sparse.propagate_needed.contains(&prop_idx),
            update_needed: sparse.update_needed.contains(&prop_idx),
            hint_value: hint,
            range_low: tmpl.range_low,
            range_high: tmpl.range_high,
            adjusted_activation: activation,
            adjusted_bias: tmpl.bias as f32,
        });
    }
    neurons
}

/// Per-creature caches every chunk accumulator of one learning scan shares.
///
/// The sparse selection is drawn from the run's RNG, so it is built **once**,
/// on the calling thread, before any parallel region starts (issue #107) — a
/// draw inside a worker would scramble the stream and break `--seed` replay.
/// Everything here is immutable for the life of the scan, so the per-chunk
/// accumulators borrow it instead of rebuilding the topology.
pub(crate) struct LearningPlan {
    layout: PropagateLayout,
    sparse: SparseSelection,
    /// Record-independent: weights come from the creature, not the record.
    synapses: Vec<SynapseInput>,
    neuron_count: usize,
    synapse_count: usize,
    plank_constant: f32,
    normalise_gradients: bool,
}

impl LearningPlan {
    /// Build the caches, drawing the sparse selection from `rng`.
    pub(crate) fn new(
        creature: &CreatureExport,
        config: &BackpropConfig,
        rng: &mut impl Rng,
    ) -> Result<Self, String> {
        let layout = PropagateLayout::from_creature(creature)?;
        let sparse = select_sparse(creature, &layout, config, rng);
        let synapses: Vec<SynapseInput> = layout
            .synapse_templates
            .iter()
            .map(|s| SynapseInput {
                from: s.from,
                to: s.to,
                original_weight: s.weight as f32,
                adjusted_weight: s.weight as f32,
                is_self_loop: s.from == s.to,
            })
            .collect();
        Ok(Self {
            layout,
            sparse,
            synapses,
            neuron_count: creature.neurons.len(),
            synapse_count: creature.synapses.len(),
            plank_constant: config.plank_constant as f32,
            normalise_gradients: config.normalise_gradients,
        })
    }

    /// Fresh accumulator for one record chunk, borrowing these caches.
    pub(crate) fn scan(&self) -> LearningScan<'_> {
        LearningScan {
            learning: LearningSignal::new(self.neuron_count, self.synapse_count),
            plan: self,
        }
    }
}

/// Streaming accumulator for a creature-wide [`LearningSignal`].
///
/// Holds the per-creature topology caches so one already-activated record can
/// be folded in at a time. [`accumulate_creature_learning`] drives it over its
/// own scan; [`crate::analysis::scan_pre_focus`] drives one per record chunk
/// over the fused analysis scan (issues #105, #107). Both share this
/// arithmetic, so the numbers cannot drift apart.
pub(crate) struct LearningScan<'a> {
    plan: &'a LearningPlan,
    learning: LearningSignal,
}

impl LearningScan<'_> {
    /// Fold one record whose activation already sits in `network`.
    ///
    /// The caller must have run `activate_and_trace` for this record. A record
    /// whose backprop meets a fault (a non-finite value, say) is refused with
    /// neat-core's reason, naming the neuron, rather than skipped.
    #[inline(always)]
    pub(crate) fn observe(
        &mut self,
        network: &CompiledNetwork,
        expected: &[f32],
    ) -> Result<(), String> {
        // Destructured so the hot per-neuron loop reads plain locals rather
        // than fields behind `&mut self` (measurably faster on wide creatures).
        let Self { plan, learning } = self;
        let layout = &plan.layout;
        let sparse = &plan.sparse;
        let synapses = &plan.synapses;
        let plank_constant = &plan.plank_constant;
        let normalise_gradients = &plan.normalise_gradients;

        let neurons = build_neuron_inputs(layout, sparse, network);

        let input = PropagateInput {
            neurons: &neurons,
            synapses,
            inward_starts: &layout.inward_starts,
            inward_counts: &layout.inward_counts,
            inward_synapse_indices: &layout.inward_synapse_indices,
            reverse_topo_order: &layout.reverse_topo_order,
            expected,
            input_count: layout.input_count as u32,
            output_count: layout.output_count as u32,
            plank_constant: *plank_constant,
            normalise_gradients: *normalise_gradients,
        };

        let (output, _) = propagate_topological_loop_with_roles(&input, &layout.synapse_roles)
            .map_err(|e| format!("backprop refused a training record: {e}"))?;
        learning.accumulate_propagate_output(&output, layout.input_count);
        Ok(())
    }

    /// Consume the accumulator and hand back the learning signal.
    pub(crate) fn finish(self) -> LearningSignal {
        self.learning
    }
}

impl std::fmt::Debug for LearningScan<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LearningScan")
            .field("learning", &self.learning)
            .finish_non_exhaustive()
    }
}

/// Accumulate a full-creature [`LearningSignal`] over training records.
///
/// Analyse-without-apply: the creature and network weights are not mutated.
pub fn accumulate_creature_learning(
    creature: &CreatureExport,
    network: &mut CompiledNetwork,
    training_data: &Path,
    config: &BackpropConfig,
    max_records: Option<u64>,
    rng: &mut impl Rng,
) -> Result<LearningSignal, String> {
    let plan = LearningPlan::new(creature, config, rng)?;
    let mut scan = plan.scan();

    let td_cfg = TrainingDataConfig::new(creature.input, creature.output);
    let mut iter = crate::analysis::open_training_scan(training_data, td_cfg)?;
    let mut count = 0u64;

    while let Some(record) = iter.next_record().map_err(|e| e.to_string())? {
        if let Some(limit) = max_records
            && count >= limit
        {
            break;
        }
        let _traced = network.activate_and_trace(&record.inputs, creature.output);
        count += 1;
        scan.observe(network, &record.outputs)?;
    }

    Ok(scan.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backprop::{apply_learnings, calculate_learning_rate};
    use neat_core::{compile_creature, parse_creature_json};
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::io::Write;
    use tempfile::tempdir;

    const TINY_CHAIN: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 1,
      "output": 1,
      "neurons": [
        {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
        {"fromUUID":"h1","toUUID":"o1","weight":1.0}
      ]
    }"#;

    /// Two hidden branches (`h1` value 1, `h2` value 2) feeding an aggregate
    /// output. `{SQUASH}` is substituted per test.
    const AGGREGATE_OUTPUT: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 1,
      "output": 1,
      "neurons": [
        {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"h2","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o1","bias":0.0,"squash":"{SQUASH}"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
        {"fromUUID":"input-0","toUUID":"h2","weight":2.0},
        {"fromUUID":"h1","toUUID":"o1","weight":1.0},
        {"fromUUID":"h2","toUUID":"o1","weight":1.0}
      ]
    }"#;

    /// Condition / positive / negative branches feeding an `IF` output.
    const IF_OUTPUT: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 1,
      "output": 1,
      "neurons": [
        {"type":"hidden","uuid":"cond","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"pos","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"neg","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o1","bias":0.0,"squash":"IF"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"cond","weight":1.0},
        {"fromUUID":"input-0","toUUID":"pos","weight":2.0},
        {"fromUUID":"input-0","toUUID":"neg","weight":3.0},
        {"fromUUID":"cond","toUUID":"o1","weight":1.0,"type":"condition"},
        {"fromUUID":"pos","toUUID":"o1","weight":1.0,"type":"positive"},
        {"fromUUID":"neg","toUUID":"o1","weight":1.0,"type":"negative"}
      ]
    }"#;

    fn write_records(dir: &Path, pairs: &[(f32, f32)]) {
        let mut f = std::fs::File::create(dir.join("0.bin")).unwrap();
        for &(x, y) in pairs {
            f.write_all(&x.to_le_bytes()).unwrap();
            f.write_all(&y.to_le_bytes()).unwrap();
        }
    }

    /// Accumulate one record of learning for `json` against `input → target`.
    fn learn_one(json: &str, input: f32, target: f32) -> (CreatureExport, LearningSignal) {
        let dir = tempdir().unwrap();
        write_records(dir.path(), &[(input, target)]);
        let creature = parse_creature_json(json).unwrap();
        let mut network = compile_creature(&creature).unwrap();
        let cfg = BackpropConfig::default();
        let mut rng = StdRng::seed_from_u64(7);
        let learning = accumulate_creature_learning(
            &creature,
            &mut network,
            dir.path(),
            &cfg,
            Some(1),
            &mut rng,
        )
        .unwrap();
        (creature, learning)
    }

    fn bias_count(creature: &CreatureExport, learning: &LearningSignal, uuid: &str) -> f64 {
        let idx = creature
            .neurons
            .iter()
            .position(|n| n.uuid == uuid)
            .expect("neuron");
        learning.biases[idx].count
    }

    fn weight_count(creature: &CreatureExport, learning: &LearningSignal, from: &str) -> f64 {
        let idx = creature
            .synapses
            .iter()
            .position(|s| s.from_uuid == from && s.to_uuid == "o1")
            .expect("synapse");
        learning.weights[idx].count
    }

    /// `IF` / `MINIMUM` / `MAXIMUM` around standard neurons, two inputs,
    /// records that flip the `IF` branch and the `MINIMUM` / `MAXIMUM` winners.
    const MIXED_AGGREGATES: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 2,
      "output": 1,
      "neurons": [
        {"type":"hidden","uuid":"c","bias":0.05,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"p","bias":-0.1,"squash":"TANH"},
        {"type":"hidden","uuid":"n","bias":0.2,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"iff","bias":0.0,"squash":"IF"},
        {"type":"hidden","uuid":"mn","bias":0.15,"squash":"MINIMUM"},
        {"type":"hidden","uuid":"mx","bias":-0.05,"squash":"MAXIMUM"},
        {"type":"hidden","uuid":"me","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o1","bias":0.1,"squash":"TANH"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"c","weight":1.0},
        {"fromUUID":"input-1","toUUID":"p","weight":0.7},
        {"fromUUID":"input-0","toUUID":"p","weight":0.2},
        {"fromUUID":"input-1","toUUID":"n","weight":-1.3},
        {"fromUUID":"c","toUUID":"iff","weight":1.1,"type":"condition"},
        {"fromUUID":"p","toUUID":"iff","weight":0.8,"type":"positive"},
        {"fromUUID":"n","toUUID":"iff","weight":0.6,"type":"negative"},
        {"fromUUID":"input-1","toUUID":"iff","weight":0.35},
        {"fromUUID":"p","toUUID":"mn","weight":1.2},
        {"fromUUID":"n","toUUID":"mn","weight":0.9},
        {"fromUUID":"input-0","toUUID":"mn","weight":0.5},
        {"fromUUID":"p","toUUID":"mx","weight":-0.7},
        {"fromUUID":"n","toUUID":"mx","weight":0.45},
        {"fromUUID":"c","toUUID":"mx","weight":0.25},
        {"fromUUID":"iff","toUUID":"me","weight":0.6},
        {"fromUUID":"mn","toUUID":"me","weight":-0.8},
        {"fromUUID":"me","toUUID":"o1","weight":0.9},
        {"fromUUID":"mx","toUUID":"o1","weight":-0.4},
        {"fromUUID":"c","toUUID":"o1","weight":0.3}
      ]
    }"#;

    /// The learning signal `MIXED_AGGREGATES` accumulated over its six records
    /// with the pre-#929 trainer (`IF` / `MINIMUM` / `MAXIMUM` linearised in
    /// this crate before the loop), printed with `{:?}`. Moving the selection
    /// into neat-core must not change it: every count and flag matches
    /// exactly, and every number within float rounding (see
    /// [`assert_debug_close`]).
    const MIXED_AGGREGATES_SIGNAL: &str = "LearningSignal { biases: [BiasSignal { count: 6.0, total_adjusted_bias: -48.846315428614616, no_change: false }, BiasSignal { count: 5.0, total_adjusted_bias: -0.6352668926119804, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: 11.603973925113678, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: -11.074091508984566, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: 11.919941678643227, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: 0.919307429343462, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: -15.46040853485465, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: -1.5457128919661045, no_change: false }], weights: [WeightSignal { count: 6.0, total_positive_activation: 3.4000000059604645, total_negative_activation: 1.8000000268220901, count_positive: 3.0, count_negative: 3.0, total_positive_adjusted_value: -44.923723101615906, total_negative_adjusted_value: -2.622591719031334 }, WeightSignal { count: 5.0, total_positive_activation: 2.5, total_negative_activation: 1.199999988079071, count_positive: 3.0, count_negative: 2.0, total_positive_adjusted_value: -1.131298005580902, total_negative_adjusted_value: -0.84486024081707 }, WeightSignal { count: 5.0, total_positive_activation: 3.4000000059604645, total_negative_activation: 1.600000023841858, count_positive: 3.0, count_negative: 2.0, total_positive_adjusted_value: -4.489792913198471, total_negative_adjusted_value: -0.3434373289346695 }, WeightSignal { count: 6.0, total_positive_activation: 3.600000023841858, total_negative_activation: 1.199999988079071, count_positive: 4.0, count_negative: 2.0, total_positive_adjusted_value: 7.957085192203522, total_negative_adjusted_value: -0.6731109321117401 }, WeightSignal { count: 0.0, total_positive_activation: 0.0, total_negative_activation: 0.0, count_positive: 0.0, count_negative: 0.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: 0.0 }, WeightSignal { count: 3.0, total_positive_activation: 1.2959522306919098, total_negative_activation: 0.5716699957847595, count_positive: 2.0, count_negative: 1.0, total_positive_adjusted_value: -1.8493642807006836, total_negative_adjusted_value: -0.4568251967430115 }, WeightSignal { count: 3.0, total_positive_activation: 0.5900000333786011, total_negative_activation: 1.6799998879432678, count_positive: 1.0, count_negative: 2.0, total_positive_adjusted_value: 0.28459590673446655, total_negative_adjusted_value: -0.7401097416877747 }, WeightSignal { count: 3.0, total_positive_activation: 2.0, total_negative_activation: 0.8999999761581421, count_positive: 2.0, count_negative: 1.0, total_positive_adjusted_value: -7.688227832317352, total_negative_adjusted_value: -0.31373393535614014 }, WeightSignal { count: 2.0, total_positive_activation: 0.0, total_negative_activation: 0.9769912958145142, count_positive: 0.0, count_negative: 2.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: -1.1260296702384949 }, WeightSignal { count: 3.0, total_positive_activation: 0.0, total_negative_activation: 3.4299997687339783, count_positive: 0.0, count_negative: 3.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: 7.8845409750938416 }, WeightSignal { count: 1.0, total_positive_activation: 0.0, total_negative_activation: 1.0, count_positive: 0.0, count_negative: 1.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: -0.4979584813117981 }, WeightSignal { count: 2.0, total_positive_activation: 0.049958374351263046, total_negative_activation: 0.40532130002975464, count_positive: 1.0, count_negative: 1.0, total_positive_adjusted_value: -0.03193144127726555, total_negative_adjusted_value: 0.3257347345352173 }, WeightSignal { count: 1.0, total_positive_activation: 1.3700000047683716, total_negative_activation: 0.0, count_positive: 1.0, count_negative: 0.0, total_positive_adjusted_value: -0.33634674549102783, total_negative_adjusted_value: 0.0 }, WeightSignal { count: 3.0, total_positive_activation: 3.0999999046325684, total_negative_activation: 0.15000000596046448, count_positive: 2.0, count_negative: 1.0, total_positive_adjusted_value: 2.9737926721572876, total_negative_adjusted_value: -0.10918775945901871 }, WeightSignal { count: 6.0, total_positive_activation: 2.0907617807388306, total_negative_activation: 1.7803359925746918, count_positive: 3.0, count_negative: 3.0, total_positive_adjusted_value: -5.551798775792122, total_negative_adjusted_value: -0.9064013659954071 }, WeightSignal { count: 6.0, total_positive_activation: 0.0, total_negative_activation: 3.8593893349170685, count_positive: 0.0, count_negative: 6.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: -5.728441819548607 }, WeightSignal { count: 6.0, total_positive_activation: 3.3083653301000595, total_negative_activation: 0.034598350524902344, count_positive: 5.0, count_negative: 1.0, total_positive_adjusted_value: -10.938260540366173, total_negative_adjusted_value: -0.029716860502958298 }, WeightSignal { count: 6.0, total_positive_activation: 1.4752248227596283, total_negative_activation: 0.17247086763381958, count_positive: 4.0, count_negative: 2.0, total_positive_adjusted_value: -1.1052721962332726, total_negative_adjusted_value: 0.09644768387079239 }, WeightSignal { count: 6.0, total_positive_activation: 3.549999922513962, total_negative_activation: 1.6500000059604645, count_positive: 3.0, count_negative: 3.0, total_positive_adjusted_value: -16.070669442415237, total_negative_adjusted_value: -0.6557522118091583 }] }";

    #[test]
    fn aggregates_train_exactly_as_they_did_when_linearised_in_this_crate() {
        let dir = tempdir().unwrap();
        let records: [([f32; 2], f32); 6] = [
            ([1.0, 0.5], 0.3),
            ([-1.0, 0.5], -0.2),
            ([0.4, -0.9], 0.6),
            ([-0.6, -0.3], 0.1),
            ([2.0, 1.5], -0.5),
            ([-0.2, 1.1], 0.8),
        ];
        let mut f = std::fs::File::create(dir.path().join("0.bin")).unwrap();
        for (inputs, output) in records {
            for x in inputs {
                f.write_all(&x.to_le_bytes()).unwrap();
            }
            f.write_all(&output.to_le_bytes()).unwrap();
        }
        drop(f);
        let creature = parse_creature_json(MIXED_AGGREGATES).unwrap();
        let mut network = compile_creature(&creature).unwrap();
        let mut rng = StdRng::seed_from_u64(11);
        let learning = accumulate_creature_learning(
            &creature,
            &mut network,
            dir.path(),
            &BackpropConfig::default(),
            Some(6),
            &mut rng,
        )
        .unwrap();
        let printed = format!("{learning:?}");
        assert_debug_close(&printed, MIXED_AGGREGATES_SIGNAL);
    }

    /// Split a `{:?}` dump into its text with every number replaced by `#`,
    /// and the numbers in order.
    fn split_numbers(dump: &str) -> (String, Vec<f64>) {
        let mut skeleton = String::new();
        let mut numbers = Vec::new();
        let mut chars = dump.char_indices().peekable();
        while let Some((start, c)) = chars.next() {
            let starts_number = c.is_ascii_digit()
                || (c == '-' && chars.peek().is_some_and(|(_, n)| n.is_ascii_digit()));
            if !starts_number {
                skeleton.push(c);
                continue;
            }
            let mut end = start + c.len_utf8();
            while let Some(&(i, n)) = chars.peek() {
                if !(n.is_ascii_digit() || matches!(n, '.' | 'e' | 'E' | '-' | '+')) {
                    break;
                }
                end = i + n.len_utf8();
                chars.next();
            }
            numbers.push(dump[start..end].parse().expect("a number in the dump"));
            skeleton.push('#');
        }
        (skeleton, numbers)
    }

    /// The two `{:?}` dumps have the same shape and the same numbers within
    /// float rounding.
    ///
    /// The signal runs through TANH, whose `f32` result can differ in its
    /// last bit between platforms' maths libraries, so a bit-exact golden
    /// passes on one machine and fails on another. A real change to how
    /// aggregates are trained moves these sums far more than 1e-5.
    fn assert_debug_close(actual: &str, expected: &str) {
        let (actual_shape, actual_numbers) = split_numbers(actual);
        let (expected_shape, expected_numbers) = split_numbers(expected);
        assert_eq!(actual_shape, expected_shape, "the dumps differ in shape");
        assert_eq!(actual_numbers.len(), expected_numbers.len());
        for (index, (a, e)) in actual_numbers.iter().zip(&expected_numbers).enumerate() {
            let tolerance = 1e-6 + 1e-5 * a.abs().max(e.abs());
            assert!(
                (a - e).abs() <= tolerance,
                "number {index} differs: {a} vs {e}\nactual: {actual}"
            );
        }
    }

    #[test]
    fn assert_debug_close_tells_rounding_from_a_real_change() {
        let golden = "S { count: 6.0, total: -13.571812763810158, flag: false }";
        assert_debug_close(
            "S { count: 6.0, total: -13.571820393204689, flag: false }",
            golden,
        );
        for changed in [
            "S { count: 6.0, total: -13.58, flag: false }",
            "S { count: 5.0, total: -13.571812763810158, flag: false }",
            "S { count: 6.0, total: -13.571812763810158, flag: true }",
            "S { count: 6.0, total: 1e-3, flag: false }",
        ] {
            let caught = std::panic::catch_unwind(|| assert_debug_close(changed, golden));
            assert!(caught.is_err(), "{changed} passed as rounding");
        }
    }

    #[test]
    fn minimum_output_propagates_blame_to_the_winning_branch() {
        // o1 = min(h1=1, h2=2) = 1; target 2 ⇒ error 1 routed through h1.
        let (creature, learning) =
            learn_one(&AGGREGATE_OUTPUT.replace("{SQUASH}", "MINIMUM"), 1.0, 2.0);
        assert!(
            bias_count(&creature, &learning, "o1") > 0.0,
            "aggregate output must accumulate a bias signal"
        );
        assert!(
            bias_count(&creature, &learning, "h1") > 0.0,
            "the winning branch must receive propagated blame"
        );
        assert_eq!(
            bias_count(&creature, &learning, "h2"),
            0.0,
            "the losing branch must not receive blame"
        );
        assert!(weight_count(&creature, &learning, "h1") > 0.0);
        assert_eq!(weight_count(&creature, &learning, "h2"), 0.0);
    }

    #[test]
    fn maximum_output_propagates_blame_to_the_winning_branch() {
        // o1 = max(h1=1, h2=2) = 2; target 3 ⇒ error 1 routed through h2.
        let (creature, learning) =
            learn_one(&AGGREGATE_OUTPUT.replace("{SQUASH}", "MAXIMUM"), 1.0, 3.0);
        assert!(bias_count(&creature, &learning, "o1") > 0.0);
        assert!(
            bias_count(&creature, &learning, "h2") > 0.0,
            "the winning branch must receive propagated blame"
        );
        assert_eq!(bias_count(&creature, &learning, "h1"), 0.0);
    }

    #[test]
    fn if_output_propagates_blame_to_the_taken_branch_only() {
        // cond = 1 > 0 ⇒ positive branch (pos=2) is taken; target 4 ⇒ error 2.
        let (creature, learning) = learn_one(IF_OUTPUT, 1.0, 4.0);
        assert!(bias_count(&creature, &learning, "o1") > 0.0);
        assert!(
            bias_count(&creature, &learning, "pos") > 0.0,
            "the taken branch must receive propagated blame"
        );
        assert_eq!(bias_count(&creature, &learning, "neg"), 0.0);
        assert_eq!(
            bias_count(&creature, &learning, "cond"),
            0.0,
            "condition links gate the branch, they do not carry its error"
        );
    }

    #[test]
    fn if_output_propagates_blame_to_the_negative_branch_when_the_condition_is_not_positive() {
        // input -1 ⇒ cond = -1, so the negative branch (neg = -3) is taken;
        // target 0 ⇒ error 3.
        let (creature, learning) = learn_one(IF_OUTPUT, -1.0, 0.0);
        assert!(bias_count(&creature, &learning, "o1") > 0.0);
        assert!(
            bias_count(&creature, &learning, "neg") > 0.0,
            "the taken negative branch must receive propagated blame"
        );
        assert_eq!(bias_count(&creature, &learning, "pos"), 0.0);
        assert_eq!(bias_count(&creature, &learning, "cond"), 0.0);
        assert!(weight_count(&creature, &learning, "neg") > 0.0);
        assert_eq!(weight_count(&creature, &learning, "pos"), 0.0);
    }

    #[test]
    fn an_aggregate_fed_by_an_aggregate_routes_blame_down_the_winning_path() {
        // h1 = 1 and h2 = 2 feed both a MINIMUM (m = 1) and a MAXIMUM (x = 2);
        // o1 = max(m, x) = 2 picks the MAXIMUM, which picks h2. Only that path
        // may train.
        const NESTED: &str = r#"{
          "semanticVersion": "4.0.0",
          "forwardOnly": true,
          "input": 1,
          "output": 1,
          "neurons": [
            {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
            {"type":"hidden","uuid":"h2","bias":0.0,"squash":"IDENTITY"},
            {"type":"hidden","uuid":"m","bias":0.0,"squash":"MINIMUM"},
            {"type":"hidden","uuid":"x","bias":0.0,"squash":"MAXIMUM"},
            {"type":"output","uuid":"o1","bias":0.0,"squash":"MAXIMUM"}
          ],
          "synapses": [
            {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
            {"fromUUID":"input-0","toUUID":"h2","weight":2.0},
            {"fromUUID":"h1","toUUID":"m","weight":1.0},
            {"fromUUID":"h2","toUUID":"m","weight":1.0},
            {"fromUUID":"h1","toUUID":"x","weight":1.0},
            {"fromUUID":"h2","toUUID":"x","weight":1.0},
            {"fromUUID":"m","toUUID":"o1","weight":1.0},
            {"fromUUID":"x","toUUID":"o1","weight":1.0}
          ]
        }"#;
        let (creature, learning) = learn_one(NESTED, 1.0, 3.0);
        assert!(bias_count(&creature, &learning, "o1") > 0.0);
        assert!(bias_count(&creature, &learning, "x") > 0.0);
        assert!(bias_count(&creature, &learning, "h2") > 0.0);
        assert_eq!(bias_count(&creature, &learning, "m"), 0.0);
        assert_eq!(bias_count(&creature, &learning, "h1"), 0.0);
    }

    #[test]
    fn mean_output_propagates_blame_to_every_branch() {
        // o1 = mean(h1=1, h2=2) = 1.5; target 3 ⇒ both branches carry blame.
        let (creature, learning) =
            learn_one(&AGGREGATE_OUTPUT.replace("{SQUASH}", "MEAN"), 1.0, 3.0);
        assert!(
            bias_count(&creature, &learning, "o1") > 0.0,
            "MEAN output must accumulate a bias signal"
        );
        assert!(bias_count(&creature, &learning, "h1") > 0.0);
        assert!(bias_count(&creature, &learning, "h2") > 0.0);
        assert!(weight_count(&creature, &learning, "h1") > 0.0);
        assert!(weight_count(&creature, &learning, "h2") > 0.0);
    }

    #[test]
    fn hidden_neuron_receives_propagated_blame() {
        let dir = tempdir().unwrap();
        // activation path: input=1 → h1=1 → o1=1; target=2 ⇒ error at output.
        write_records(dir.path(), &[(1.0, 2.0)]);
        let creature = parse_creature_json(TINY_CHAIN).unwrap();
        let mut network = compile_creature(&creature).unwrap();
        let cfg = BackpropConfig::default();
        let mut rng = StdRng::seed_from_u64(1);
        let learning = accumulate_creature_learning(
            &creature,
            &mut network,
            dir.path(),
            &cfg,
            Some(1),
            &mut rng,
        )
        .unwrap();
        // export index 0 = h1, 1 = o1
        assert!(
            learning.biases[0].count > 0.0,
            "hidden must receive propagated bias signal"
        );
        assert!(
            learning.biases[1].count > 0.0,
            "output must accumulate bias signal"
        );
        assert!(learning.weights.iter().any(|w| w.count > 0.0));
    }

    #[test]
    fn sparse_ratio_one_selects_all_eligible() {
        let creature = parse_creature_json(TINY_CHAIN).unwrap();
        let layout = PropagateLayout::from_creature(&creature).unwrap();
        let cfg = BackpropConfig::default();
        let mut rng = StdRng::seed_from_u64(2);
        let sparse = select_sparse(&creature, &layout, &cfg, &mut rng);
        assert!(sparse.update_needed.contains(&1)); // h1
        assert!(sparse.update_needed.contains(&2)); // o1
        assert!(!sparse.update_needed.contains(&0)); // input
    }

    #[test]
    fn apply_from_accumulated_signal_moves_output_bias() {
        let dir = tempdir().unwrap();
        write_records(dir.path(), &[(1.0, 2.0)]);
        let creature = parse_creature_json(TINY_CHAIN).unwrap();
        let mut network = compile_creature(&creature).unwrap();
        let cfg = BackpropConfig::default();
        let mut rng = StdRng::seed_from_u64(3);
        let learning = accumulate_creature_learning(
            &creature,
            &mut network,
            dir.path(),
            &cfg,
            Some(1),
            &mut rng,
        )
        .unwrap();
        let lr = calculate_learning_rate(&cfg, 0, None);
        let applied = apply_learnings(&creature, &learning, &cfg, lr);
        assert_ne!(applied.neurons[1].bias, creature.neurons[1].bias);
    }
}
