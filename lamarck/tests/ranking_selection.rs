//! Differential tests for issue #342: partial selection must reproduce the
//! pre-change full sort exactly, including tie order and signed zeros.

#[path = "../examples/support/legacy_rankings.rs"]
mod legacy_rankings;

use legacy_rankings::{
    candidate_reserved_slots, candidate_top_mu, legacy_pick_influential, legacy_reserved_slots,
    legacy_top_mu,
};
use neat_ai_lamarck::weight_bench::objective::{
    count_plateau_axes, pick_influential, scan_sensitivities,
};
use neat_ai_lamarck::weight_bench::suite::{Family, ProblemSpec, build_problem};
use neat_ai_lamarck::weight_bench::{BenchError, select_influential};

/// xorshift64: a fixed-seed stream with no external state.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

const SHAPES: usize = 7;

/// Sensitivity vectors of length `n`, one shape per `kind`:
/// 0 uniform signed, 1 all equal, 2 nearly equal, 3 signed zeros only,
/// 4 signed zeros mixed with positives, 5 heavy duplicates, 6 non-finite entries.
fn shape(kind: usize, n: usize, rng: &mut Rng) -> Vec<f64> {
    let mut v: Vec<f64> = match kind {
        0 => (0..n).map(|_| rng.unit() * 4.0 - 2.0).collect(),
        1 => vec![1.5; n],
        2 => (0..n)
            .map(|_| {
                let mut x = 1.0f64;
                for _ in 0..rng.below(8) {
                    x = if rng.below(2) == 0 {
                        x.next_up()
                    } else {
                        x.next_down()
                    };
                }
                x
            })
            .collect(),
        3 => (0..n)
            .map(|_| if rng.below(2) == 0 { 0.0 } else { -0.0 })
            .collect(),
        4 => {
            let pool = [0.0, -0.0, 1.0, 2.0, -0.0];
            (0..n).map(|_| pool[rng.below(pool.len())]).collect()
        }
        5 => {
            let pool = [0.5, 1.0, 2.0];
            (0..n).map(|_| pool[rng.below(pool.len())]).collect()
        }
        _ => (0..n).map(|_| rng.unit() * 4.0 - 2.0).collect(),
    };
    if kind == 6 {
        let special = [f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        for value in special {
            if n > 0 {
                let i = rng.below(n);
                v[i] = value;
            }
        }
    }
    v
}

/// The cut points checked for length `n`; invalid and duplicate ones dropped.
fn cut_points(n: usize) -> Vec<usize> {
    let mut ds = if n >= 100_000 {
        vec![1, n / 2, n]
    } else {
        vec![0, 1, 2, n / 2, n.saturating_sub(1), n, n + 5]
    };
    ds.sort_unstable();
    ds.dedup();
    ds
}

#[test]
fn pick_influential_matches_the_full_sort() {
    for n in [0usize, 1, 2, 3, 7, 100, 144, 1000, 100_000] {
        for seed in [1u64, 2, 3] {
            for kind in 0..SHAPES {
                let mut rng = Rng::new(seed ^ ((n as u64) << 8) ^ ((kind as u64) << 40));
                let changes = shape(kind, n, &mut rng);
                for d in cut_points(n) {
                    assert_eq!(
                        pick_influential(&changes, d),
                        legacy_pick_influential(&changes, d),
                        "n={n} seed={seed} shape={kind} d={d}"
                    );
                }
            }
        }
    }
}

#[test]
fn pick_influential_literal_cases() {
    let cases: [(&[f64], usize, Vec<usize>); 7] = [
        (&[1.0, 3.0, 3.0, 2.0], 2, vec![1, 2]),
        (&[5.0, 5.0, 5.0], 2, vec![0, 1]),
        (&[1.0, 2.0], 0, vec![]),
        (&[3.0, 1.0, 2.0], 7, vec![0, 1, 2]),
        (&[-0.0, 0.0], 1, vec![1]),
        (&[1.0, f64::NAN, 2.0], 1, vec![1]),
        (&[], 0, vec![]),
    ];
    for (changes, d, expected) in cases {
        assert_eq!(pick_influential(changes, d), expected, "d={d}");
        assert_eq!(
            legacy_pick_influential(changes, d),
            expected,
            "legacy d={d}"
        );
    }
}

#[test]
fn flat_axes_and_built_problems_match_the_pre_change_pick() {
    for family in [Family::Tanh, Family::SaturatedHardTanh] {
        for dimension in [20usize, 40, 100] {
            for seed in [1u64, 2, 3] {
                let problem = build_problem(&ProblemSpec {
                    family,
                    dimension,
                    seed,
                })
                .unwrap();
                let (base, changes, evaluations) =
                    scan_sensitivities(&problem.creature, &problem.screening).unwrap();
                let legacy_pick = legacy_pick_influential(&changes, dimension);
                assert_eq!(
                    legacy_pick, problem.synapse_indices,
                    "{family:?} {dimension} {seed}"
                );
                assert_eq!(
                    pick_influential(&changes, dimension),
                    problem.synapse_indices
                );
                assert_eq!(evaluations, problem.preparation_evaluations);
                assert_eq!(
                    count_plateau_axes(&legacy_pick, &changes, base),
                    problem.plateau_free_axes
                );
            }
        }
    }

    let problem = build_problem(&ProblemSpec {
        family: Family::Tanh,
        dimension: 20,
        seed: 1,
    })
    .unwrap();
    let n = problem.creature.synapses.len();
    for d in [0, n + 1] {
        let Err(BenchError::InvalidConfig(message)) =
            select_influential(&problem.creature, &problem.screening, d)
        else {
            panic!("d={d} should be rejected");
        };
        assert_eq!(message, format!("cannot select {d} synapses from {n}"));
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn hansen_weights(mu: usize) -> Vec<f64> {
    let raw: Vec<f64> = (1..=mu)
        .map(|i| ((mu as f64) + 0.5).ln() - (i as f64).ln())
        .collect();
    let total: f64 = raw.iter().sum();
    raw.iter().map(|w| w / total).collect()
}

/// One generation of samples around `mean`. Losses are quantised so ties are
/// common, and zero losses get either sign.
fn draw_generation(rng: &mut Rng, mean: &[f64], lambda: usize) -> Vec<(f64, Vec<f64>)> {
    (0..lambda)
        .map(|_| {
            let y: Vec<f64> = (0..mean.len()).map(|_| rng.unit() * 2.0 - 1.0).collect();
            let f: f64 = mean.iter().zip(&y).map(|(m, yi)| (m + yi) * (m + yi)).sum();
            let mut loss = (f * 2.0).round() / 2.0 - 1.0;
            if loss == 0.0 && rng.below(2) == 0 {
                loss = -loss;
            }
            (loss, y)
        })
        .collect()
}

fn weighted_step(top: &[(f64, Vec<f64>)], weights: &[f64], dim: usize) -> Vec<f64> {
    let mut y_w = vec![0.0; dim];
    for (w, (_, y)) in weights.iter().zip(top) {
        for (acc, yi) in y_w.iter_mut().zip(y) {
            *acc += w * yi;
        }
    }
    y_w
}

fn best_loss(best: f64, sampled: &[(f64, Vec<f64>)]) -> f64 {
    sampled.iter().fold(
        best,
        |b, (l, _)| {
            if l.total_cmp(&b).is_lt() { *l } else { b }
        },
    )
}

/// Returns `(cut ties, zero losses)` seen, for the fixture's sanity check.
fn run_cma_arms(lambda: usize, mu: usize, seed: u64, generations: usize) -> (usize, usize) {
    const DIM: usize = 5;
    let neg_zero = (-0.0f64).to_bits();
    let weights = hansen_weights(mu);
    let mut rng_legacy = Rng::new(seed);
    let mut rng_candidate = Rng::new(seed);
    let mut mean_legacy = vec![0.0; DIM];
    let mut mean_candidate = vec![0.0; DIM];
    let mut best_legacy = f64::INFINITY;
    let mut best_candidate = f64::INFINITY;
    let mut cut_ties = 0;
    let mut zero_losses = 0;

    for _ in 0..generations {
        let mut sampled_legacy = draw_generation(&mut rng_legacy, &mean_legacy, lambda);
        let mut sampled_candidate = draw_generation(&mut rng_candidate, &mean_candidate, lambda);
        legacy_top_mu(&mut sampled_legacy, mu);
        candidate_top_mu(&mut sampled_candidate, mu);

        let (top_legacy, top_candidate) = (&sampled_legacy[..mu], &sampled_candidate[..mu]);
        assert_eq!(top_legacy.len(), top_candidate.len());
        for (a, b) in top_legacy.iter().zip(top_candidate) {
            assert_eq!(a.0.to_bits(), b.0.to_bits(), "loss lambda={lambda} mu={mu}");
            assert_eq!(bits(&a.1), bits(&b.1), "y lambda={lambda} mu={mu}");
        }
        if mu > 0
            && mu < lambda
            && sampled_legacy[mu - 1].0.to_bits() == sampled_legacy[mu].0.to_bits()
        {
            cut_ties += 1;
        }
        zero_losses += sampled_legacy
            .iter()
            .filter(|(l, _)| l.to_bits() == neg_zero || *l == 0.0)
            .count();

        let y_legacy = weighted_step(top_legacy, &weights, DIM);
        let y_candidate = weighted_step(top_candidate, &weights, DIM);
        assert_eq!(bits(&y_legacy), bits(&y_candidate));
        for (m, s) in mean_legacy.iter_mut().zip(&y_legacy) {
            *m += 0.5 * s;
        }
        for (m, s) in mean_candidate.iter_mut().zip(&y_candidate) {
            *m += 0.5 * s;
        }
        best_legacy = best_loss(best_legacy, &sampled_legacy);
        best_candidate = best_loss(best_candidate, &sampled_candidate);
    }

    assert_eq!(
        bits(&mean_legacy),
        bits(&mean_candidate),
        "mean lambda={lambda} mu={mu}"
    );
    assert_eq!(
        rng_legacy.next_u64(),
        rng_candidate.next_u64(),
        "rng lambda={lambda} mu={mu}"
    );
    assert_eq!(best_legacy.to_bits(), best_candidate.to_bits());
    (cut_ties, zero_losses)
}

#[test]
fn cma_top_mu_candidate_matches_the_stable_sort_over_seeded_generations() {
    let mut cut_ties = 0;
    let mut zero_losses = 0;
    for lambda in [6usize, 10, 12, 17, 24, 100] {
        for mu in [lambda / 2, 0, 1, lambda] {
            for seed in [1u64, 2, 3] {
                let (ties, zeros) = run_cma_arms(lambda, mu, seed, 20);
                cut_ties += ties;
                zero_losses += zeros;
            }
        }
    }
    assert!(cut_ties > 0, "fixture never tied at the cut");
    assert!(zero_losses > 0, "fixture never produced a zero loss");
}

#[test]
fn reserved_slots_candidate_matches_the_legacy_sort() {
    assert_eq!(
        legacy_reserved_slots(&[3.0, 1.0, 1.0, 0.0], 6, 1.0),
        vec![1, 2, 1, 2]
    );
    assert_eq!(
        candidate_reserved_slots(&[3.0, 1.0, 1.0, 0.0], 6, 1.0),
        vec![1, 2, 1, 2]
    );

    for arms in [0usize, 1, 3, 9, 50, 1000] {
        for budget in [0usize, 1, 4, 9, 17, 100, 1000] {
            for floor in [0.0, 0.2, 0.5, 1.0, -1.0, f64::NAN] {
                for kind in 0..4 {
                    let mut rng = Rng::new(7 + (arms * 31 + budget) as u64 + kind as u64);
                    let trials: Vec<f64> = (0..arms)
                        .map(|_| match kind {
                            0 => rng.unit() * 10.0,
                            1 => 3.0,
                            2 => [0.0, -0.0, 1.0][rng.below(3)],
                            _ => [0.0, 1.0][rng.below(2)],
                        })
                        .collect();
                    assert_eq!(
                        candidate_reserved_slots(&trials, budget, floor),
                        legacy_reserved_slots(&trials, budget, floor),
                        "arms={arms} budget={budget} floor={floor} kind={kind}"
                    );
                }
            }
        }
    }
}
