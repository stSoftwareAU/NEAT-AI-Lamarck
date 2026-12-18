//! Benchmark for issue #342: partial selection against the pre-change full
//! sort. `pick_influential` is the production change; the CMA-ES top-mu and the
//! strategy coldest remainder are candidates measured only, not in production.
//!
//! Usage (release build only; debug timings are meaningless):
//!
//! ```text
//! cargo run --release --example ranking_selection_bench -- [REPEATS=15]
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use neat_ai_lamarck::config::DEFAULT_MIN_IMPROVEMENT;
use neat_ai_lamarck::strategy_allocation::{
    DEFAULT_STRATEGY_EVIDENCE_DECAY, StrategyLedger, adaptive_strategies,
};
use neat_ai_lamarck::weight_bench::objective::{
    WeightObjective, pick_influential, scan_sensitivities,
};
use neat_ai_lamarck::weight_bench::suite::{Family, ProblemSpec, build_problem};
use neat_ai_lamarck::weight_bench::{BudgetedObjective, CMA_SIGMA0, cma_es};
use neat_core::{CreatureExport, parse_creature_json};

#[path = "support/legacy_rankings.rs"]
mod legacy_rankings;
use legacy_rankings::{
    candidate_reserved_slots, candidate_top_mu, legacy_pick_influential, legacy_reserved_slots,
    legacy_top_mu,
};

mod support;
use support::creature_json_with_fan_in;

/// Counts every allocation and tracks live and peak bytes.
struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grew(size: usize) {
    ALLOCS.fetch_add(1, Relaxed);
    BYTES.fetch_add(size, Relaxed);
    let live = LIVE.fetch_add(size, Relaxed) + size;
    PEAK.fetch_max(live, Relaxed);
}

// SAFETY: every call is forwarded unchanged to `System`; only counters change.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            LIVE.fetch_sub(layout.size(), Relaxed);
            grew(new_size);
        }
        p
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Allocation count, bytes allocated, and peak live bytes above the start
/// level, for one call.
#[derive(Clone, Copy)]
struct Mem {
    allocs: usize,
    bytes: usize,
    peak: usize,
}

fn measure(f: impl FnOnce()) -> Mem {
    let base = LIVE.load(Relaxed);
    PEAK.store(base, Relaxed);
    ALLOCS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    f();
    Mem {
        allocs: ALLOCS.load(Relaxed),
        bytes: BYTES.load(Relaxed),
        peak: PEAK.load(Relaxed).saturating_sub(base),
    }
}

/// Median and population standard deviation, in milliseconds.
#[derive(Clone, Copy)]
struct Summary {
    median: f64,
    stddev: f64,
}

fn summarise(samples: &mut [f64]) -> Summary {
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    let mid = n / 2;
    let median = if n.is_multiple_of(2) {
        (samples[mid - 1] + samples[mid]) / 2.0
    } else {
        samples[mid]
    };
    let mean = samples.iter().sum::<f64>() / n as f64;
    let variance = samples.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / n as f64;
    Summary {
        median,
        stddev: variance.sqrt(),
    }
}

/// xorshift64, for the synthetic fixtures.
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
}

/// Time one call of `run` and choose a batch so one sample lasts about 1 ms.
fn batch_for<T>(make: &dyn Fn() -> T, run: &dyn Fn(&mut T)) -> usize {
    let mut input = make();
    let start = Instant::now();
    run(&mut input);
    let one = start.elapsed().as_secs_f64().max(1e-9);
    ((1e-3 / one).ceil() as usize).clamp(1, 100_000)
}

/// Per-call milliseconds for one sample of `batch` calls. Inputs are built
/// before the clock starts.
fn sample_ms<T>(make: &dyn Fn() -> T, run: &dyn Fn(&mut T), batch: usize) -> f64 {
    let mut inputs: Vec<T> = (0..batch).map(|_| make()).collect();
    let start = Instant::now();
    for input in &mut inputs {
        run(input);
    }
    start.elapsed().as_secs_f64() * 1e3 / batch as f64
}

/// Time a whole call per sample (no batching), e.g. a full CMA-ES run.
fn time_repeats(repeats: usize, run: &dyn Fn()) -> Summary {
    run();
    let mut samples = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let start = Instant::now();
        run();
        samples.push(start.elapsed().as_secs_f64() * 1e3);
    }
    summarise(&mut samples)
}

/// Time `legacy` and `head` interleaved per repeat after one warm-up, measure
/// their allocations once each, and print one line for the case.
fn bench_pair<T>(
    label: &str,
    repeats: usize,
    make: &dyn Fn() -> T,
    legacy: &dyn Fn(&mut T),
    head: &dyn Fn(&mut T),
) -> (Summary, Summary) {
    let batch = batch_for(make, legacy).max(batch_for(make, head));
    sample_ms(make, legacy, batch);
    sample_ms(make, head, batch);
    let mut legacy_ms = Vec::with_capacity(repeats);
    let mut head_ms = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        legacy_ms.push(sample_ms(make, legacy, batch));
        head_ms.push(sample_ms(make, head, batch));
    }
    let legacy_s = summarise(&mut legacy_ms);
    let head_s = summarise(&mut head_ms);
    let legacy_mem = {
        let mut input = make();
        measure(|| legacy(&mut input))
    };
    let head_mem = {
        let mut input = make();
        measure(|| head(&mut input))
    };
    println!(
        "case={label} legacy_ms={:.5} legacy_sd={:.5} new_ms={:.5} new_sd={:.5} speedup={:.2}x \
         legacy_allocs={} new_allocs={} legacy_bytes={} new_bytes={} legacy_peak={} new_peak={} batch={batch}",
        legacy_s.median,
        legacy_s.stddev,
        head_s.median,
        head_s.stddev,
        legacy_s.median / head_s.median,
        legacy_mem.allocs,
        head_mem.allocs,
        legacy_mem.bytes,
        head_mem.bytes,
        legacy_mem.peak,
        head_mem.peak,
    );
    (legacy_s, head_s)
}

fn pick_section(repeats: usize) {
    println!("== 1. pick_influential (production head vs legacy full sort) ==");
    for n in [100usize, 144, 1_000, 10_000, 100_000] {
        let mut rng = Rng::new(0x5EED ^ n as u64);
        let changes: Vec<f64> = (0..n).map(|_| (rng.unit() * 2.0 - 1.0).abs()).collect();
        let mut ds: Vec<usize> = [1, 20, 100, n / 10, n / 2, n]
            .into_iter()
            .filter(|&d| (1..=n).contains(&d))
            .collect();
        ds.sort_unstable();
        ds.dedup();
        for d in ds {
            assert_eq!(
                pick_influential(&changes, d),
                legacy_pick_influential(&changes, d),
                "n={n} d={d}"
            );
            bench_pair(
                &format!("pick n={n} d={d}"),
                repeats,
                &|| (),
                &|_: &mut ()| {
                    black_box(legacy_pick_influential(&changes, d));
                },
                &|_: &mut ()| {
                    black_box(pick_influential(&changes, d));
                },
            );
        }
    }
}

/// Scan, then rank with both pickers; report the ranking share of scan+rank.
fn scan_report(label: &str, creature: &CreatureExport, records: &[f32], d: usize, repeats: usize) {
    let (_, changes, evaluations) = scan_sensitivities(creature, records).unwrap();
    assert_eq!(
        legacy_pick_influential(&changes, d),
        pick_influential(&changes, d),
        "{label}"
    );
    let scan = time_repeats(repeats, &|| {
        black_box(scan_sensitivities(creature, records).unwrap());
    });
    let (legacy, head) = bench_pair(
        &format!("rank {label} d={d} synapses={}", changes.len()),
        repeats,
        &|| (),
        &|_: &mut ()| {
            black_box(legacy_pick_influential(&changes, d));
        },
        &|_: &mut ()| {
            black_box(pick_influential(&changes, d));
        },
    );
    let share = |rank: f64| rank / (scan.median + rank) * 100.0;
    println!(
        "scan case={label} synapses={} evaluations={evaluations} repeats={repeats} \
         scan_ms={:.4} scan_stddev_ms={:.4} legacy_rank_share={:.4}% new_rank_share={:.4}%",
        changes.len(),
        scan.median,
        scan.stddev,
        share(legacy.median),
        share(head.median),
    );
}

fn scan_section(repeats: usize) {
    println!("== 2. sensitivity scan (enclosing workload of pick) ==");
    let problem = build_problem(&ProblemSpec {
        family: Family::Tanh,
        dimension: 40,
        seed: 1,
    })
    .unwrap();
    scan_report(
        "dimension40",
        &problem.creature,
        &problem.screening,
        40,
        repeats,
    );

    let wide = parse_creature_json(&creature_json_with_fan_in(64, 200, 16)).unwrap();
    let mut rng = Rng::new(0xFA57);
    let records: Vec<f32> = (0..32 * 65)
        .map(|_| (rng.unit() * 2.0 - 1.0) as f32)
        .collect();
    scan_report("wide-64x200x16", &wide, &records, 100, repeats.min(3));
}

fn cma_population(lambda: usize, len: usize, seed: u64) -> Vec<(f64, Vec<f64>)> {
    let mut rng = Rng::new(seed);
    (0..lambda)
        .map(|_| {
            let y: Vec<f64> = (0..len).map(|_| rng.unit() * 2.0 - 1.0).collect();
            (rng.unit() * 10.0, y)
        })
        .collect()
}

fn prefix_bits(top: &[(f64, Vec<f64>)]) -> Vec<(u64, Vec<u64>)> {
    top.iter()
        .map(|(l, y)| (l.to_bits(), y.iter().map(|v| v.to_bits()).collect()))
        .collect()
}

fn cma_pair(
    label: &str,
    repeats: usize,
    base: &[(f64, Vec<f64>)],
    mu: usize,
) -> (Summary, Summary) {
    let mut legacy = base.to_vec();
    let mut candidate = base.to_vec();
    legacy_top_mu(&mut legacy, mu);
    candidate_top_mu(&mut candidate, mu);
    assert_eq!(
        prefix_bits(&legacy[..mu]),
        prefix_bits(&candidate[..mu]),
        "{label}"
    );
    let make = || base.to_vec();
    bench_pair(
        label,
        repeats,
        &make,
        &|s: &mut Vec<(f64, Vec<f64>)>| {
            legacy_top_mu(s, mu);
            black_box(&s[0]);
        },
        &|s: &mut Vec<(f64, Vec<f64>)>| {
            candidate_top_mu(s, mu);
            black_box(&s[0]);
        },
    )
}

fn cma_section(repeats: usize) {
    println!("== 3. CMA-ES top-mu (candidate, not in production) ==");
    let mut legacy_rank_ms = Vec::new();
    for dim in [20usize, 40, 100] {
        let lambda = 4 + (3.0 * (dim as f64).ln()).floor() as usize;
        let base = cma_population(lambda, dim, dim as u64);
        let mu = lambda / 2;
        let (legacy, _) = cma_pair(
            &format!("cma dim={dim} lambda={lambda} mu={mu} y_len={dim}"),
            repeats,
            &base,
            mu,
        );
        legacy_rank_ms.push((dim, lambda, legacy.median));
    }
    for lambda in [1_000usize, 10_000, 100_000] {
        let base = cma_population(lambda, 8, lambda as u64);
        cma_pair(
            &format!("cma stress lambda={lambda} mu={} y_len=8", lambda / 2),
            repeats,
            &base,
            lambda / 2,
        );
    }

    for (dim, lambda, legacy_ms) in legacy_rank_ms.into_iter().filter(|(d, _, _)| *d <= 40) {
        let problem = build_problem(&ProblemSpec {
            family: Family::Tanh,
            dimension: dim,
            seed: 1,
        })
        .unwrap();
        let objective = WeightObjective::new(
            problem.creature.clone(),
            problem.synapse_indices.clone(),
            &problem.screening,
        )
        .unwrap();
        let budget = 30 * dim;
        let generations = (budget - 1) / lambda;
        let run_repeats = repeats.min(5);
        let cma = time_repeats(run_repeats, &|| {
            let mut obj = BudgetedObjective::new(&objective, budget);
            cma_es(&mut obj, 1, CMA_SIGMA0).unwrap();
        });
        println!(
            "cma run dim={dim} budget={budget} lambda={lambda} generations={generations} \
             repeats={run_repeats} run_ms={:.4} run_stddev_ms={:.4} \
             legacy_rank_ms_per_call={legacy_ms:.5} legacy_rank_share={:.4}%",
            cma.median,
            cma.stddev,
            legacy_ms * generations as f64 / cma.median * 100.0,
        );
    }
}

fn strategy_section(repeats: usize) {
    println!("== 4. strategy coldest remainder (candidate, not in production) ==");
    let cases = [
        (
            "arms=9 budget=100 floor=0.2 production",
            9usize,
            100usize,
            0.2f64,
        ),
        ("arms=9 budget=4 floor=0.5 small-budget", 9, 4, 0.5),
        ("arms=1000 budget=3500 floor=1.0 stress", 1_000, 3_500, 1.0),
        (
            "arms=100000 budget=350000 floor=1.0 stress",
            100_000,
            350_000,
            1.0,
        ),
    ];
    for (label, arms, budget, floor) in cases {
        let mut rng = Rng::new(arms as u64 ^ budget as u64);
        let trials: Vec<f64> = (0..arms).map(|_| rng.unit() * 10.0).collect();
        assert_eq!(
            candidate_reserved_slots(&trials, budget, floor),
            legacy_reserved_slots(&trials, budget, floor),
            "{label}"
        );
        bench_pair(
            &format!("coldest {label}"),
            repeats,
            &|| (),
            &|_: &mut ()| {
                black_box(legacy_reserved_slots(&trials, budget, floor));
            },
            &|_: &mut ()| {
                black_box(candidate_reserved_slots(&trials, budget, floor));
            },
        );
    }

    let ledger = StrategyLedger::new(DEFAULT_STRATEGY_EVIDENCE_DECAY, DEFAULT_MIN_IMPROVEMENT);
    let allocate = time_repeats(repeats, &|| {
        black_box(ledger.allocate(adaptive_strategies(false), 100, 0.2));
    });
    println!(
        "enclosing StrategyLedger::allocate arms=9 budget=100 floor=0.2 repeats={repeats} median_ms={:.5} stddev_ms={:.5}",
        allocate.median, allocate.stddev
    );
}

fn main() {
    let repeats: usize = std::env::args()
        .nth(1)
        .map(|s| s.parse().expect("REPEATS must be a positive integer"))
        .unwrap_or(15)
        .max(1);
    println!(
        "command: cargo run --release --example ranking_selection_bench -- {repeats}\nrepeats={repeats}"
    );
    pick_section(repeats);
    scan_section(repeats);
    cma_section(repeats);
    strategy_section(repeats);
}
