//! Enclosing-workload benchmark for the Issue #341 quantile change.
//!
//! Times the whole observations statistics path on a real `.bin` corpus: an
//! uncached `generate_statistics` (full scan, moments, quantiles, JSON write)
//! and a warm `ensure_statistics` that reuses the cache just written. Each
//! repeat deletes the cache first, so every uncached call starts cold.
//!
//! This file uses the public API only, so it compiles unchanged against the
//! pre-#341 base commit. That is what lets a base run and a head run be
//! compared. Each row carries an FNV-1a digest over the `to_bits` of every
//! float in every column's `ScalarStats`, so identical output can be checked
//! across the two runs. The digest covers floats only, as the change touches
//! floats only.
//!
//! Allocation counts and byte totals are deterministic and are taken from the
//! first repeat. Peak live bytes are the high-water mark above the live bytes at
//! the start of the call. The counting allocator is always active. Wall-clock
//! numbers are printed only; nothing asserts on time. `generate_statistics`
//! logs to stderr, which is expected.
//!
//! Usage (release build; debug timings are meaningless):
//!
//! ```text
//! cargo run --release --example observation_statistics_bench -- [REPEATS] [RECORDS_CSV]
//! ```
//!
//! Defaults: `REPEATS=5`, `RECORDS_CSV=1000,5000,10000`. Columns (inputs) are
//! always 1, 100 and 1000.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use neat_ai_lamarck::observations::{
    ObservationsStatistics, ScalarStats, StatsMode, ensure_statistics, generate_statistics,
    statistics_path,
};
use neat_core::TrainingDataConfig;

mod support;
use support::write_sample;

/// Counts allocations, bytes allocated, and live and peak live bytes.
struct CountingAlloc;

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static BYTES_ALLOCATED: AtomicU64 = AtomicU64::new(0);
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);

fn grow_live(bytes: usize) {
    let live = LIVE_BYTES.fetch_add(bytes, Relaxed) + bytes;
    PEAK_LIVE_BYTES.fetch_max(live, Relaxed);
}

fn shrink_live(bytes: usize) {
    LIVE_BYTES.fetch_sub(bytes, Relaxed);
}

/// Sets the peak to the current live bytes, so a call measures its own high-water mark.
fn reset_peak() {
    PEAK_LIVE_BYTES.store(LIVE_BYTES.load(Relaxed), Relaxed);
}

// SAFETY: every method forwards to `System` unchanged and only adds counters.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            ALLOCATIONS.fetch_add(1, Relaxed);
            BYTES_ALLOCATED.fetch_add(layout.size() as u64, Relaxed);
            grow_live(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        shrink_live(layout.size());
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            ALLOCATIONS.fetch_add(1, Relaxed);
            BYTES_ALLOCATED.fetch_add(new_size as u64, Relaxed);
            shrink_live(layout.size());
            grow_live(new_size);
        }
        new_ptr
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// Allocation cost of one call.
#[derive(Clone, Copy)]
struct CallCost {
    allocations: u64,
    bytes: u64,
    peak_live: usize,
}

/// Runs `call` once, returning its wall-clock milliseconds, allocation cost and result.
fn measure<T>(call: impl FnOnce() -> T) -> (f64, CallCost, T) {
    ALLOCATIONS.store(0, Relaxed);
    BYTES_ALLOCATED.store(0, Relaxed);
    reset_peak();
    let baseline = LIVE_BYTES.load(Relaxed);
    let start = Instant::now();
    let out = call();
    let elapsed_ms = start.elapsed().as_secs_f64() * 1e3;
    let cost = CallCost {
        allocations: ALLOCATIONS.load(Relaxed),
        bytes: BYTES_ALLOCATED.load(Relaxed),
        peak_live: PEAK_LIVE_BYTES.load(Relaxed).saturating_sub(baseline),
    };
    (elapsed_ms, cost, out)
}

struct Summary {
    median: f64,
    min: f64,
    max: f64,
    mean: f64,
    stddev: f64,
}

fn summarise(values: &[f64]) -> Summary {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    };
    let mean = values.iter().sum::<f64>() / n as f64;
    let stddev = if n > 1 {
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
        variance.sqrt()
    } else {
        0.0
    };
    Summary {
        median,
        min: sorted[0],
        max: sorted[n - 1],
        mean,
        stddev,
    }
}

/// Every float of one column's statistics, as bits. The exhaustive destructuring
/// means a new field fails to compile here until it is hashed.
fn float_bits(stats: &ScalarStats) -> Vec<u64> {
    let ScalarStats {
        count: _,
        mean,
        variance,
        std_dev,
        min,
        max,
        zero_count: _,
        non_zero_count: _,
        non_finite_count: _,
        mean_abs,
        rms,
        skewness,
        excess_kurtosis,
        quantiles,
    } = stats;
    let mut bits = vec![
        mean.to_bits(),
        variance.to_bits(),
        std_dev.to_bits(),
        min.to_bits(),
        max.to_bits(),
        mean_abs.to_bits(),
        rms.to_bits(),
        skewness.to_bits(),
        excess_kurtosis.to_bits(),
    ];
    bits.extend(quantiles.iter().map(|q| q.to_bits()));
    bits
}

/// FNV-1a over the bits of every float of every input and output column.
fn digest(doc: &ObservationsStatistics) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for stats in doc.inputs.iter().chain(doc.outputs.iter()) {
        for bits in float_bits(stats) {
            for byte in bits.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    hash
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let repeats: usize = args
        .first()
        .map(|s| s.parse().expect("REPEATS must be a number"))
        .unwrap_or(5);
    assert!(repeats >= 1, "REPEATS must be at least 1");
    let records_list: Vec<usize> = args
        .get(1)
        .map(|s| {
            s.split(',')
                .map(|r| r.trim().parse().expect("RECORDS_CSV must be numbers"))
                .collect()
        })
        .unwrap_or_else(|| vec![1_000, 5_000, 10_000]);
    let input_counts = [1usize, 100, 1000];
    let build = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };

    println!("# Observations statistics: uncached and warm (Issue #341 enclosing workload)\n");
    println!(
        "repeats={repeats} build={build} records={records_list:?} inputs={input_counts:?} (+1 output per record)\n"
    );
    println!(
        "| inputs | records | arm | median ms | min ms | max ms | mean ms | stddev ms | allocations | bytes allocated | peak live bytes | digest (FNV-1a) |"
    );
    println!("|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|");

    for &inputs in &input_counts {
        for &records in &records_list {
            let dir = tempfile::tempdir().unwrap();
            write_sample(dir.path(), records, inputs);
            let config = TrainingDataConfig::new(inputs, 1);
            let cache = statistics_path(dir.path(), StatsMode::Full);

            let mut uncached_ms = Vec::with_capacity(repeats);
            let mut warm_ms = Vec::with_capacity(repeats);
            let mut uncached_cost = None;
            let mut warm_cost = None;
            let mut uncached_digest = 0u64;
            for _ in 0..repeats {
                if cache.is_file() {
                    std::fs::remove_file(&cache).unwrap();
                }
                let (ms, cost, doc) = measure(|| {
                    generate_statistics(dir.path(), &config, StatsMode::Full, None, false)
                        .expect("uncached statistics")
                });
                uncached_ms.push(ms);
                uncached_cost.get_or_insert(cost);
                uncached_digest = digest(&doc);

                assert!(
                    cache.is_file(),
                    "the uncached call must leave a cache behind"
                );
                let (ms, cost, warm) = measure(|| {
                    ensure_statistics(dir.path(), &config, StatsMode::Full, None, false)
                        .expect("warm statistics")
                });
                warm_ms.push(ms);
                warm_cost.get_or_insert(cost);
                assert!(
                    warm == doc,
                    "warm reuse must return the uncached document (inputs {inputs}, records {records})"
                );
            }

            let uncached_cost = uncached_cost.expect("at least one repeat");
            let warm_cost = warm_cost.expect("at least one repeat");
            let digest_text = format!("{uncached_digest:016x}");
            for (arm, times, cost) in [
                ("uncached generate", &uncached_ms, uncached_cost),
                ("warm ensure", &warm_ms, warm_cost),
            ] {
                let s = summarise(times);
                println!(
                    "| {inputs} | {records} | {arm} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {} | {} | {} | {digest_text} |",
                    s.median,
                    s.min,
                    s.max,
                    s.mean,
                    s.stddev,
                    cost.allocations,
                    cost.bytes,
                    cost.peak_live,
                );
            }
        }
    }
}
