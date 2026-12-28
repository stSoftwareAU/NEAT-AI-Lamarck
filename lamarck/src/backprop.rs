//! NEAT-AI backpropagation learning rates and learning application.
//!
//! The reverse-topological loop, the configuration and the accumulated learning
//! signals live in neat-core ([`neat_core::backprop_signal`],
//! NEAT-AI-core#995) and are shared with the other trainers; they are
//! re-exported here. This module keeps Lamarck's own learning-rate schedule and
//! the step that applies a signal to a creature.
//!
//! The defaults use fixed `generations: 1.0` (not the TS random 1–10 draw) so
//! optimisation runs stay deterministic under a seeded RNG.

use neat_core::CreatureExport;
pub use neat_core::backprop_signal::{
    BackpropConfig, BiasSignal, LearningRateStrategy, LearningSignal, WeightSignal,
};

/// Floating-point absolute tolerance used by parity-style unit tests.
pub const FLOAT_ABS_TOL: f64 = 1e-9;

/// Floating-point relative tolerance used by parity-style unit tests.
pub const FLOAT_REL_TOL: f64 = 1e-6;

/// Compute the learning rate for an iteration using the configured strategy.
pub fn calculate_learning_rate(
    config: &BackpropConfig,
    iteration: u64,
    error_feedback: Option<(f64, f64)>,
) -> f64 {
    match config.learning_rate_strategy {
        LearningRateStrategy::Fixed => config.learning_rate,
        LearningRateStrategy::Decay => {
            config.initial_learning_rate * config.learning_rate_decay.powi(iteration as i32)
        }
        LearningRateStrategy::WarmRestart => {
            let cycle = 10u64;
            let pos = iteration % cycle;
            config.initial_learning_rate * config.learning_rate_decay.powi(pos as i32)
        }
        LearningRateStrategy::Adaptive => {
            let mut lr = config.initial_learning_rate;
            if let Some((prev, curr)) = error_feedback
                && prev > 0.0
            {
                let ratio = curr / prev;
                if ratio < 0.95 {
                    lr *= 1.1;
                } else if ratio >= 1.0 {
                    lr *= 1.3;
                } else {
                    lr *= ratio.max(0.5);
                }
            }
            lr.clamp(1e-8, 1.0)
        }
    }
}

/// Apply accumulated learning proposals to a cloned creature (analyse ≠ apply).
///
/// Skips neurons/synapses with zero accumulation count and changes smaller than
/// `plank_constant`. Does not mutate `creature`.
pub fn apply_learnings(
    creature: &CreatureExport,
    signal: &LearningSignal,
    config: &BackpropConfig,
    learning_rate: f64,
) -> CreatureExport {
    let mut out = creature.clone();
    for (i, neuron) in out.neurons.iter_mut().enumerate() {
        let Some(bias_sig) = signal.biases.get(i) else {
            continue;
        };
        if bias_sig.count <= 0.0 {
            continue;
        }
        let proposed = bias_sig.propose(neuron.bias, config, learning_rate);
        if (proposed - neuron.bias).abs() >= config.plank_constant {
            neuron.bias = proposed;
        }
    }
    for (i, syn) in out.synapses.iter_mut().enumerate() {
        let Some(w_sig) = signal.weights.get(i) else {
            continue;
        };
        if w_sig.count <= 0.0 {
            continue;
        }
        let proposed = w_sig.propose(syn.weight, config, learning_rate);
        if (proposed - syn.weight).abs() >= config.plank_constant {
            syn.weight = proposed;
        }
    }
    out
}

/// Compare two floats with ordinary absolute/relative tolerances.
pub fn nearly_equal(a: f64, b: f64) -> bool {
    let diff = (a - b).abs();
    if diff <= FLOAT_ABS_TOL {
        return true;
    }
    let scale = a.abs().max(b.abs()).max(1.0);
    diff <= FLOAT_REL_TOL * scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_learning_rate_is_constant() {
        let cfg = BackpropConfig::default();
        assert!(nearly_equal(calculate_learning_rate(&cfg, 0, None), 0.01));
        assert!(nearly_equal(calculate_learning_rate(&cfg, 100, None), 0.01));
    }

    #[test]
    fn decay_learning_rate_shrinks() {
        let cfg = BackpropConfig {
            learning_rate_strategy: LearningRateStrategy::Decay,
            initial_learning_rate: 0.1,
            learning_rate_decay: 0.5,
            ..Default::default()
        };
        let lr0 = calculate_learning_rate(&cfg, 0, None);
        let lr2 = calculate_learning_rate(&cfg, 2, None);
        assert!(nearly_equal(lr0, 0.1));
        assert!(nearly_equal(lr2, 0.025));
    }

    #[test]
    fn apply_learnings_updates_bias_without_touching_source() {
        use neat_core::parse_creature_json;
        let creature = parse_creature_json(
            r#"{
              "input":1,"output":1,"forwardOnly":true,
              "neurons":[{"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}],
              "synapses":[{"fromUUID":"input-0","toUUID":"o1","weight":1.0}]
            }"#,
        )
        .unwrap();
        let mut signal = LearningSignal::new(1, 1);
        signal.biases[0] = BiasSignal {
            count: 10.0,
            total_adjusted_bias: 5.0,
            no_change: false,
        };
        let cfg = BackpropConfig::default();
        let applied = apply_learnings(&creature, &signal, &cfg, 0.01);
        assert!((creature.neurons[0].bias - 0.0).abs() < 1e-15);
        assert!((applied.neurons[0].bias - creature.neurons[0].bias).abs() > cfg.plank_constant);
    }
}
