//! Quantile benchmark for the Issue #341 partial selection.
//!
//! Compares the pre-#341 full sort (`legacy_observations.rs`) with
//! `neat_ai_lamarck::observations::sample_quantiles` on deterministic columns
//! of uniform values in `[-1, 1)` with about 10% exact zeros of mixed sign. Each
//! column count × sample size pair is one pass over all of its columns. Before
//! timing, every column is checked for bit-identical output, and the run panics
//! on any mismatch.
//!
//! Legacy and new passes are interleaved within each repeat, after one untimed
//! warm-up of each arm. Allocation counts and byte totals are deterministic, so
//! they are taken from the first timed repeat. Peak live bytes are the high-water
//! mark above the live bytes at the start of the pass. The counting allocator
//! is always active, so its bookkeeping cost falls on both arms equally.
//!
//! Wall-clock numbers are printed only; nothing asserts on time.
//!
//! Usage (release build; debug timings are meaningless):
//!
//! ```text
//! cargo run --release --example observation_quantiles_bench -- [REPEATS]
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use neat_ai_lamarck::observations::sample_quantiles;

#[path = "support/legacy_observations.rs"]
mod legacy_observations;

use legacy_observations::legacy_sample_quantiles;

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

/// Sets the peak to the current live bytes, so a pass measures its own high-water mark.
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

/// Allocation cost of one pass.
#[derive(Clone, Copy)]
struct PassCost {
    allocations: u64,
    bytes: u64,
    peak_live: usize,
}

/// Runs `pass` once, returning its wall-clock milliseconds and allocation cost.
fn measure<T>(pass: impl FnOnce() -> T) -> (f64, PassCost, T) {
    ALLOCATIONS.store(0, Relaxed);
    BYTES_ALLOCATED.store(0, Relaxed);
    reset_peak();
    let baseline = LIVE_BYTES.load(Relaxed);
    let start = Instant::now();
    let out = pass();
    let elapsed_ms = start.elapsed().as_secs_f64() * 1e3;
    let cost = PassCost {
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

/// Xorshift64 step; the state must never be zero.
fn next_u64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// One deterministic column: uniform in `[-1, 1)`, with about 10% exact zeros of mixed sign.
fn column(index: usize, len: usize) -> Vec<f32> {
    let mut state = (0x9E37_79B9_7F4A_7C15u64
        ^ (index as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
        ^ (len as u64))
        | 1;
    (0..len)
        .map(|_| {
            let r = next_u64(&mut state);
            if r.is_multiple_of(10) {
                if (r >> 8) & 1 == 0 { 0.0 } else { -0.0 }
            } else {
                ((r >> 40) as f32) / 16_777_216.0 * 2.0 - 1.0
            }
        })
        .collect()
}

fn legacy_pass(columns: &[Vec<f32>]) {
    for samples in columns {
        black_box(legacy_sample_quantiles(black_box(samples.as_slice())));
    }
}

fn new_pass(columns: &[Vec<f32>]) {
    for samples in columns {
        black_box(sample_quantiles(black_box(samples.as_slice())));
    }
}

fn main() {
    let repeats: usize = std::env::args()
        .nth(1)
        .map(|s| s.parse().expect("REPEATS must be a number"))
        .unwrap_or(15);
    assert!(repeats >= 1, "REPEATS must be at least 1");

    let column_counts = [1usize, 100, 1000];
    let sample_sizes = [100usize, 1_000, 5_000, 10_000];
    let build = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };

    println!("# Observation quantiles: legacy full sort vs partial selection (Issue #341)\n");
    println!(
        "repeats={repeats} build={build} (legacy and new interleaved, one warm-up pass each)\n"
    );
    println!(
        "| columns | sample size | arm | median ms | min ms | max ms | mean ms | stddev ms | allocations per pass | bytes allocated per pass | peak live bytes per pass | speed-up |"
    );
    println!("|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

    for &columns in &column_counts {
        for &size in &sample_sizes {
            let cols: Vec<Vec<f32>> = (0..columns).map(|index| column(index, size)).collect();

            for (index, samples) in cols.iter().enumerate() {
                let new = sample_quantiles(samples);
                let old = legacy_sample_quantiles(samples);
                for (q, (a, b)) in new.iter().zip(old.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "columns {columns} size {size} column {index} quantile {q}: new {a:?} legacy {b:?}"
                    );
                }
            }

            legacy_pass(&cols);
            new_pass(&cols);

            let mut legacy_ms = Vec::with_capacity(repeats);
            let mut new_ms = Vec::with_capacity(repeats);
            let mut legacy_cost = None;
            let mut new_cost = None;
            for _ in 0..repeats {
                let (ms, cost, ()) = measure(|| legacy_pass(&cols));
                legacy_ms.push(ms);
                legacy_cost.get_or_insert(cost);
                let (ms, cost, ()) = measure(|| new_pass(&cols));
                new_ms.push(ms);
                new_cost.get_or_insert(cost);
            }
            let legacy_cost = legacy_cost.expect("at least one repeat");
            let new_cost = new_cost.expect("at least one repeat");
            let legacy = summarise(&legacy_ms);
            let new = summarise(&new_ms);
            let speed_up = legacy.median / new.median;

            for (arm, s, cost, ratio) in [
                (
                    "legacy full sort",
                    &legacy,
                    legacy_cost,
                    "1.00x".to_string(),
                ),
                (
                    "partial selection",
                    &new,
                    new_cost,
                    format!("{speed_up:.2}x"),
                ),
            ] {
                println!(
                    "| {columns} | {size} | {arm} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {} | {} | {} | {ratio} |",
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
