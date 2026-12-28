//! Lamarck's learning pass: folds reverse-topo backprop over the training data
//! into an export-indexed [`LearningSignal`].
//!
//! The per-creature topology caches, the sparse selection and the per-record
//! propagate step are neat-core's ([`PropagateLayout`], [`select_sparse`],
//! NEAT-AI-core#1007), shared with the other trainers. This module holds what
//! is Lamarck's own: the training-data scan, the RNG and the chunked
//! accumulators (issue #107).

use crate::backprop::{BackpropConfig, LearningSignal};
use neat_core::propagate_layout::{PropagateLayout, SparseSelection, select_sparse};
use neat_core::{CompiledNetwork, CreatureExport, SynapseInput, TrainingDataConfig};
use rand::{Rng, RngExt};
use std::path::Path;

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
    config: BackpropConfig,
}

impl LearningPlan {
    /// Build the caches, drawing the sparse selection from `rng`.
    pub(crate) fn new(
        creature: &CreatureExport,
        config: &BackpropConfig,
        rng: &mut impl Rng,
    ) -> Result<Self, String> {
        let layout = PropagateLayout::from_creature(creature)?;
        let sparse = select_sparse(creature, &layout, config, |i| rng.random_range(0..=i));
        let synapses = layout.synapse_inputs();
        Ok(Self {
            layout,
            sparse,
            synapses,
            neuron_count: creature.neurons.len(),
            synapse_count: creature.synapses.len(),
            config: config.clone(),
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
        let Self { plan, learning } = self;
        let layout = &plan.layout;
        let neurons = layout.neuron_inputs(&plan.sparse, network);
        let output = layout
            .propagate(&neurons, &plan.synapses, expected, &plan.config)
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

    fn write_records(dir: &Path, pairs: &[(f32, f32)]) {
        let mut f = std::fs::File::create(dir.join("0.bin")).unwrap();
        for &(x, y) in pairs {
            f.write_all(&x.to_le_bytes()).unwrap();
            f.write_all(&y.to_le_bytes()).unwrap();
        }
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
