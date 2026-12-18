//! Issue #341 differential suite: the partial-selection quantiles and the cached
//! observations statistics must match the pre-#341 full-sort implementation
//! bit for bit (`lamarck/examples/support/legacy_observations.rs`).
//!
//! Every float comparison is on `f64::to_bits`, so the sign of a zero quantile
//! counts as a difference, as does any single ulp. Each failure message names
//! the fixture, the size and the index so a mismatch can be located directly.

use neat_ai_lamarck::observations::{
    ObservationsError, ObservationsStatistics, ScalarStats, StatsMode, ensure_statistics,
    generate_statistics, load_statistics, sample_quantiles, statistics_path,
};
use neat_core::TrainingDataConfig;
use std::fs;
use std::path::Path;
use tempfile::tempdir;

#[path = "../examples/support/legacy_observations.rs"]
mod legacy_observations;

use legacy_observations::{LegacyOnlineMoment, legacy_sample_quantiles};

/// Deterministic xorshift64 step; the state must never be zero.
fn next_u64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Turns a fixed seed into a non-zero xorshift state.
fn seeded(seed: u64) -> u64 {
    seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1
}

/// Uniform in `[-1, 1)`, exact in `f32` (24 random bits, no rounding up to 1).
fn uniform(state: &mut u64) -> f32 {
    ((next_u64(state) >> 40) as f32) / 16_777_216.0 * 2.0 - 1.0
}

/// `+0.0` or `-0.0` with equal probability.
fn signed_zero(state: &mut u64) -> f32 {
    if next_u64(state) & 1 == 0 { 0.0 } else { -0.0 }
}

/// A finite value that is zero 40% of the time, else strictly negative or strictly positive.
fn mixed_sign(state: &mut u64) -> f32 {
    match next_u64(state) % 10 {
        0..=3 => signed_zero(state),
        4..=6 => -0.25 - uniform(state).abs(),
        _ => 0.25 + uniform(state).abs(),
    }
}

/// Mostly small values with a few extreme and boundary magnitudes.
fn outlier(state: &mut u64) -> f32 {
    match next_u64(state) % 100 {
        0 => 1e30,
        1 => -1e30,
        2 => f32::MAX,
        3 => f32::MIN,
        4 => f32::MIN_POSITIVE,
        5 => 1e-45,
        _ => uniform(state) * 1e-3,
    }
}

#[derive(Clone, Copy, Debug)]
enum Shape {
    Uniform,
    Constant,
    AllPositiveZero,
    AllNegativeZero,
    ZeroMixture,
    ZeroMixedSigns,
    HeavyDuplicates,
    Outliers,
    Ascending,
    Descending,
}

const SHAPES: [Shape; 10] = [
    Shape::Uniform,
    Shape::Constant,
    Shape::AllPositiveZero,
    Shape::AllNegativeZero,
    Shape::ZeroMixture,
    Shape::ZeroMixedSigns,
    Shape::HeavyDuplicates,
    Shape::Outliers,
    Shape::Ascending,
    Shape::Descending,
];

const SEEDS: [u64; 3] = [0x51, 0x00C0_FFEE, 7];

const DUPLICATES: [f32; 5] = [-1.0, -0.0, 0.0, 1.0, 2.0];

fn sizes() -> Vec<usize> {
    let mut sizes: Vec<usize> = (0..=32).collect();
    sizes.extend([99, 100, 101, 1_000, 9_999, 10_000, 10_001, 50_000]);
    sizes
}

/// Builds one fixture. The ascending and descending shapes are stable-sorted
/// copies of a signed-zero mixture, so their zero runs are non-trivial.
fn fixture(shape: Shape, n: usize, seed: u64) -> Vec<f32> {
    let mut state = seeded(seed);
    match shape {
        Shape::Uniform => (0..n).map(|_| uniform(&mut state)).collect(),
        Shape::Constant => vec![3.5; n],
        Shape::AllPositiveZero => vec![0.0; n],
        Shape::AllNegativeZero => vec![-0.0; n],
        Shape::ZeroMixture => (0..n).map(|_| signed_zero(&mut state)).collect(),
        Shape::ZeroMixedSigns => (0..n).map(|_| mixed_sign(&mut state)).collect(),
        Shape::HeavyDuplicates => (0..n)
            .map(|_| DUPLICATES[(next_u64(&mut state) % 5) as usize])
            .collect(),
        Shape::Outliers => (0..n).map(|_| outlier(&mut state)).collect(),
        Shape::Ascending => {
            let mut values: Vec<f32> = (0..n).map(|_| mixed_sign(&mut state)).collect();
            values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            values
        }
        Shape::Descending => {
            let mut values: Vec<f32> = (0..n).map(|_| mixed_sign(&mut state)).collect();
            values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            values.reverse();
            values
        }
    }
}

fn assert_quantile_bits(label: &str, got: [f64; 7], want: [f64; 7]) {
    for (index, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{label}: quantile {index} is {g:?}, the stable sort gives {w:?}"
        );
    }
}

#[test]
fn sample_quantiles_match_the_stable_sort_bit_for_bit() {
    for n in sizes() {
        for shape in SHAPES {
            for seed in SEEDS {
                let samples = fixture(shape, n, seed);
                let label = format!("shape {shape:?}, size {n}, seed {seed:#x}");
                assert_quantile_bits(
                    &label,
                    sample_quantiles(&samples),
                    legacy_sample_quantiles(&samples),
                );
            }
        }
    }
}

#[test]
fn zero_quantiles_keep_the_stable_order_sign() {
    // Stable sort of 101 zeros, alternating +0.0 and -0.0: the zero run keeps
    // original order, so rank r is +0.0 only when r is even. Ranks are
    // 1, 5, 25, 50, 75, 95, 99, which gives the signs below.
    let samples: Vec<f32> = (0..101)
        .map(|i| if i % 2 == 0 { 0.0 } else { -0.0 })
        .collect();
    let expected = [
        (-0.0f64).to_bits(),
        (-0.0f64).to_bits(),
        (-0.0f64).to_bits(),
        0.0f64.to_bits(),
        (-0.0f64).to_bits(),
        (-0.0f64).to_bits(),
        (-0.0f64).to_bits(),
    ];
    let got = sample_quantiles(&samples).map(f64::to_bits);
    assert_eq!(got, expected, "alternating zeros: quantile sign bits");
    assert_quantile_bits(
        "alternating zeros (legacy agreement)",
        sample_quantiles(&samples),
        legacy_sample_quantiles(&samples),
    );
}

#[test]
fn coincident_ranks_and_empty_input() {
    let empty = sample_quantiles(&[]);
    assert_eq!(
        empty.map(f64::to_bits),
        [0.0f64.to_bits(); 7],
        "empty input must give seven +0.0"
    );

    // Length 2: ranks round to 0, 0, 0, 1, 1, 1, 1 (0.5 rounds away from zero).
    let pair = [2.0f32, 1.0];
    let expected_pair = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0];
    assert_eq!(
        sample_quantiles(&pair).map(f64::to_bits),
        expected_pair.map(f64::to_bits),
        "[2.0, 1.0] quantiles"
    );

    let single = [-7.25f32];
    assert_eq!(
        sample_quantiles(&single).map(f64::to_bits),
        [(-7.25f64).to_bits(); 7],
        "single sample must repeat across all seven quantiles"
    );

    let first = sample_quantiles(&pair);
    let second = sample_quantiles(&pair);
    assert_eq!(
        first.map(f64::to_bits),
        second.map(f64::to_bits),
        "repeated calls must give identical bits"
    );
}

/// One `ScalarStats` field as `(name, bits)`. The exhaustive destructuring means
/// a new field fails to compile here until it is compared.
fn scalar_fields(stats: &ScalarStats) -> Vec<(String, u64)> {
    let ScalarStats {
        count,
        mean,
        variance,
        std_dev,
        min,
        max,
        zero_count,
        non_zero_count,
        non_finite_count,
        mean_abs,
        rms,
        skewness,
        excess_kurtosis,
        quantiles,
    } = stats;
    let mut fields = vec![
        ("count".to_string(), *count),
        ("mean".to_string(), mean.to_bits()),
        ("variance".to_string(), variance.to_bits()),
        ("std_dev".to_string(), std_dev.to_bits()),
        ("min".to_string(), min.to_bits()),
        ("max".to_string(), max.to_bits()),
        ("zero_count".to_string(), *zero_count),
        ("non_zero_count".to_string(), *non_zero_count),
        ("non_finite_count".to_string(), *non_finite_count),
        ("mean_abs".to_string(), mean_abs.to_bits()),
        ("rms".to_string(), rms.to_bits()),
        ("skewness".to_string(), skewness.to_bits()),
        ("excess_kurtosis".to_string(), excess_kurtosis.to_bits()),
    ];
    for (index, q) in quantiles.iter().enumerate() {
        fields.push((format!("quantiles[{index}]"), q.to_bits()));
    }
    fields
}

fn assert_stats_bits_eq(label: &str, got: &ScalarStats, want: &ScalarStats) {
    let got_fields = scalar_fields(got);
    let want_fields = scalar_fields(want);
    assert_eq!(got_fields.len(), want_fields.len(), "{label}: field count");
    for ((name, g), (_, w)) in got_fields.iter().zip(want_fields.iter()) {
        assert_eq!(
            g, w,
            "{label}: field {name} differs (got bits {g:#x}, want {w:#x})"
        );
    }
}

/// Pre-#341 statistics for one column, built by pushing the values in order.
fn legacy_stats(values: &[f32]) -> ScalarStats {
    let mut moment = LegacyOnlineMoment::new();
    for &v in values {
        moment.push(v);
    }
    moment.finish()
}

/// Six columns for a corpus of `records` records: four inputs then two outputs.
fn corpus_columns(records: usize) -> Vec<Vec<f32>> {
    let uniform_column = |seed: u64| -> Vec<f32> {
        let mut state = seeded(seed);
        (0..records).map(|_| uniform(&mut state)).collect()
    };
    // Input 2: a signed-zero mixture with NaN, +Inf and -Inf every ~97th record.
    let mut state = seeded(13);
    let mixed_with_non_finite: Vec<f32> = (0..records)
        .map(|r| {
            if r % 97 == 0 {
                [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][(r / 97) % 3]
            } else {
                mixed_sign(&mut state)
            }
        })
        .collect();
    let mut outlier_state = seeded(17);
    let outliers: Vec<f32> = (0..records).map(|_| outlier(&mut outlier_state)).collect();
    // Output 1: every value non-finite, so its quantile sample is empty.
    let all_non_finite: Vec<f32> = (0..records)
        .map(|r| {
            if r % 2 == 0 {
                f32::NAN
            } else if (r / 2) % 2 == 0 {
                f32::INFINITY
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect();
    vec![
        uniform_column(11),
        vec![2.5; records],
        mixed_with_non_finite,
        outliers,
        uniform_column(19),
        all_non_finite,
    ]
}

/// Writes records contiguously: each record is its six columns in order.
fn write_corpus(dir: &Path, columns: &[Vec<f32>]) {
    let records = columns[0].len();
    let mut bytes = Vec::with_capacity(records * columns.len() * 4);
    for r in 0..records {
        for column in columns {
            bytes.extend_from_slice(&column[r].to_le_bytes());
        }
    }
    fs::write(dir.join("0.bin"), bytes).unwrap();
}

#[test]
fn cached_statistics_match_the_pre_change_scan_field_for_field() {
    let config = TrainingDataConfig::new(4, 2);
    for records in [9_999usize, 10_000, 10_001, 25_000] {
        let columns = corpus_columns(records);
        let dir = tempdir().unwrap();
        write_corpus(dir.path(), &columns);

        let generated =
            generate_statistics(dir.path(), &config, StatsMode::Full, None, false).unwrap();
        assert_eq!(generated.record_count, records as u64, "records {records}");

        let legacy_inputs: Vec<ScalarStats> =
            columns[..4].iter().map(|c| legacy_stats(c)).collect();
        let legacy_outputs: Vec<ScalarStats> =
            columns[4..].iter().map(|c| legacy_stats(c)).collect();
        for (index, want) in legacy_inputs.iter().enumerate() {
            assert_stats_bits_eq(
                &format!("records {records}, input {index}"),
                &generated.inputs[index],
                want,
            );
        }
        for (index, want) in legacy_outputs.iter().enumerate() {
            assert_stats_bits_eq(
                &format!("records {records}, output {index}"),
                &generated.outputs[index],
                want,
            );
        }

        let mut expected: ObservationsStatistics = generated.clone();
        expected.inputs = legacy_inputs;
        expected.outputs = legacy_outputs;
        let on_disk = fs::read_to_string(statistics_path(dir.path(), StatsMode::Full)).unwrap();
        let expected_text = serde_json::to_string_pretty(&expected).unwrap();
        assert!(
            on_disk == expected_text,
            "records {records}: the cache file differs byte for byte from the legacy-built document"
        );

        if records == 25_000 {
            let quick_limit = 10_001u64;
            let quick = generate_statistics(
                dir.path(),
                &config,
                StatsMode::Quick,
                Some(quick_limit),
                false,
            )
            .unwrap();
            assert_eq!(quick.record_count, quick_limit, "quick record count");
            let prefix: Vec<Vec<f32>> = columns
                .iter()
                .map(|c| c[..quick_limit as usize].to_vec())
                .collect();
            for (index, column) in prefix[..4].iter().enumerate() {
                assert_stats_bits_eq(
                    &format!("quick {quick_limit} records, input {index}"),
                    &quick.inputs[index],
                    &legacy_stats(column),
                );
            }
            for (index, column) in prefix[4..].iter().enumerate() {
                assert_stats_bits_eq(
                    &format!("quick {quick_limit} records, output {index}"),
                    &quick.outputs[index],
                    &legacy_stats(column),
                );
            }
        }
    }
}

#[test]
fn regenerating_gives_identical_statistics() {
    let config = TrainingDataConfig::new(4, 2);
    let columns = corpus_columns(10_001);
    let dir = tempdir().unwrap();
    write_corpus(dir.path(), &columns);

    let first = generate_statistics(dir.path(), &config, StatsMode::Full, None, false).unwrap();
    fs::remove_file(statistics_path(dir.path(), StatsMode::Full)).unwrap();
    let second = generate_statistics(dir.path(), &config, StatsMode::Full, None, false).unwrap();

    assert_eq!(first.corpus_identity, second.corpus_identity);
    assert_eq!(first.record_count, second.record_count);
    for (index, (a, b)) in first.inputs.iter().zip(second.inputs.iter()).enumerate() {
        assert_stats_bits_eq(&format!("regenerated input {index}"), a, b);
    }
    for (index, (a, b)) in first.outputs.iter().zip(second.outputs.iter()).enumerate() {
        assert_stats_bits_eq(&format!("regenerated output {index}"), a, b);
    }

    // The cache written by the second generation is reused, and the reused
    // document equals what the file parses to.
    let reused = ensure_statistics(dir.path(), &config, StatsMode::Full, None, false).unwrap();
    let loaded = load_statistics(&statistics_path(dir.path(), StatsMode::Full)).unwrap();
    assert!(
        reused == loaded,
        "warm reuse must equal the loaded cache file"
    );
    assert_eq!(reused.created_at_unix, second.created_at_unix);
}

/// The error half of the differential (Issue #341). A cache built from
/// non-finite records reloads (#343); a truncated cache gives the JSON error
/// serde gives for the same text and is regenerated; the I/O case compares
/// with the OS's own error for the same call; and the malformed-corpus case is
/// pinned as literal text. `sample_quantiles` and `finish` are
/// infallible, so these pin error behaviour the change must not alter.
#[test]
fn error_results_match_the_pre_change_implementation() {
    let config = TrainingDataConfig::new(4, 2);

    // 1. Reload after non-finite records. Before #343 the cache held NaN
    //    correlations, written as null, and failed to parse back; it now
    //    reloads and is reused rather than regenerated.
    let columns = corpus_columns(10_001);
    let dir = tempdir().unwrap();
    write_corpus(dir.path(), &columns);
    let generated = generate_statistics(dir.path(), &config, StatsMode::Full, None, false).unwrap();
    let loaded = load_statistics(&statistics_path(dir.path(), StatsMode::Full))
        .expect("a cache built from non-finite records reloads (#343)");
    let reused = ensure_statistics(dir.path(), &config, StatsMode::Full, None, false)
        .expect("the cache is reused");
    assert!(
        reused == loaded,
        "warm reuse must equal the loaded cache file"
    );
    assert_eq!(
        reused.created_at_unix, generated.created_at_unix,
        "the cache is reused, not regenerated"
    );
    for (index, column) in columns[..4].iter().enumerate() {
        assert_stats_bits_eq(
            &format!("reused input {index}"),
            &reused.inputs[index],
            &legacy_stats(column),
        );
    }
    for (index, column) in columns[4..].iter().enumerate() {
        assert_stats_bits_eq(
            &format!("reused output {index}"),
            &reused.outputs[index],
            &legacy_stats(column),
        );
    }

    // 1b. A corrupt cache: the file is truncated mid-document. The reload error
    //     matches serde's parse of the same text, and the cache is regenerated.
    let cache = statistics_path(dir.path(), StatsMode::Full);
    let on_disk = fs::read_to_string(&cache).unwrap();
    let corrupt = &on_disk[..on_disk.len() / 2];
    fs::write(&cache, corrupt).unwrap();
    // `legacy_err` is serde's own error for the same text, the reference the
    // reload error must match.
    let legacy_err = serde_json::from_str::<ObservationsStatistics>(corrupt)
        .expect_err("a truncated cache must not parse");
    match load_statistics(&cache) {
        Err(ObservationsError::Json(e)) => {
            assert_eq!(e.line(), legacy_err.line(), "reload error line");
            assert_eq!(e.column(), legacy_err.column(), "reload error column");
            assert_eq!(e.classify(), legacy_err.classify(), "reload error class");
            assert_eq!(e.to_string(), legacy_err.to_string(), "reload error text");
            assert_eq!(
                ObservationsError::Json(e).to_string(),
                format!("observations JSON error: {legacy_err}")
            );
        }
        other => panic!("expected a JSON reload error, got {other:?}"),
    }
    let regenerated = ensure_statistics(dir.path(), &config, StatsMode::Full, None, false)
        .expect("a corrupt cache is regenerated");
    let reparsed = load_statistics(&cache).expect("the regenerated cache parses");
    assert!(
        regenerated == reparsed,
        "the regenerated cache equals the file it wrote"
    );
    for (index, column) in columns[..4].iter().enumerate() {
        assert_stats_bits_eq(
            &format!("regenerated input {index}"),
            &regenerated.inputs[index],
            &legacy_stats(column),
        );
    }
    for (index, column) in columns[4..].iter().enumerate() {
        assert_stats_bits_eq(
            &format!("regenerated output {index}"),
            &regenerated.outputs[index],
            &legacy_stats(column),
        );
    }

    // 2. Write failure after finalisation: a directory sits where the cache goes.
    let dir = tempdir().unwrap();
    write_corpus(dir.path(), &corpus_columns(10_000));
    let blocked = statistics_path(dir.path(), StatsMode::Full);
    fs::create_dir(&blocked).unwrap();
    let reference = fs::File::create(&blocked).expect_err("creating a file over a directory fails");
    let want_text = format!("observations I/O error: {reference}");
    let results = [
        generate_statistics(dir.path(), &config, StatsMode::Full, None, false),
        ensure_statistics(dir.path(), &config, StatsMode::Full, None, false),
    ];
    for (which, result) in results.into_iter().enumerate() {
        match result {
            Err(ObservationsError::Io(e)) => {
                assert_eq!(e.kind(), reference.kind(), "call {which}: error kind");
                assert_eq!(
                    ObservationsError::Io(e).to_string(),
                    want_text,
                    "call {which}: error text"
                );
            }
            other => panic!("call {which}: expected an I/O error, got {other:?}"),
        }
    }

    // 3. Malformed corpus: three whole records plus two trailing bytes.
    let dir = tempdir().unwrap();
    let mut bytes = Vec::new();
    for _ in 0..3 * 6 {
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
    }
    bytes.extend_from_slice(&[0, 0]);
    fs::write(dir.path().join("0.bin"), bytes).unwrap();
    match generate_statistics(dir.path(), &config, StatsMode::Full, None, false) {
        Err(ObservationsError::Training(text)) => {
            assert_eq!(
                text,
                format!(
                    "File {} has size 74 bytes which is not a multiple of record size 24",
                    dir.path().join("0.bin").display()
                )
            );
        }
        other => panic!("expected a training error, got {other:?}"),
    }
    assert!(
        !statistics_path(dir.path(), StatsMode::Full).exists(),
        "no statistics file for a malformed corpus"
    );
}
