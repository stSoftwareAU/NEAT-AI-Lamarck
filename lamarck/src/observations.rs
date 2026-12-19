//! Versioned human-readable observations statistics caches.
//!
//! - Full: `observations.statistics` (complete corpus)
//! - Quick: `observations-quick.statistics` (sampled prefix for tests / smoke runs)

use crate::log::{self, Spinner};
use crate::observation_correlations::CorrelationSums;
use neat_core::{TrainingDataConfig, TrainingDataIterator, find_bin_files};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Current on-disk format semver.
pub const FORMAT_VERSION: &str = "1.0.0";

/// Current statistics algorithm semver.
///
/// `1.1.0` added per-column skewness and excess kurtosis (Issue #73).
pub const ALGORITHM_VERSION: &str = "1.1.0";

/// Filename for a full-corpus statistics cache.
pub const STATISTICS_FILENAME: &str = "observations.statistics";

/// Filename for a quick/sampled statistics cache (tests and smoke runs).
pub const QUICK_STATISTICS_FILENAME: &str = "observations-quick.statistics";

/// Default max records scanned in quick mode (~minutes on GRQ-scale, not hours).
pub const DEFAULT_QUICK_SAMPLE_RECORDS: u64 = 25_000;

/// Which observations cache to build or reuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum StatsMode {
    /// Scan the complete training corpus into `observations.statistics`.
    #[default]
    Full,
    /// Scan only a record prefix into `observations-quick.statistics`.
    Quick,
}

/// Per-observation (or per-target) streaming statistics.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ScalarStats {
    /// Sample count.
    pub count: u64,
    /// Arithmetic mean.
    pub mean: f64,
    /// Population variance.
    pub variance: f64,
    /// Standard deviation.
    pub std_dev: f64,
    /// Minimum observed value.
    pub min: f64,
    /// Maximum observed value.
    pub max: f64,
    /// Count of exact zeros.
    pub zero_count: u64,
    /// Count of non-zero finite values.
    pub non_zero_count: u64,
    /// Count of NaN / Inf values.
    pub non_finite_count: u64,
    /// Mean absolute value.
    pub mean_abs: f64,
    /// Root-mean-square.
    pub rms: f64,
    /// Population skewness `m3 / m2^1.5` (0 when the column is constant).
    ///
    /// Defaulted so a pre-`1.1.0` cache parses and is then rejected by the
    /// algorithm-version gate with a precise reason rather than a parse error.
    #[serde(default)]
    pub skewness: f64,
    /// Population *excess* kurtosis `m4 / m2² − 3` (0 for a Gaussian column).
    #[serde(default)]
    pub excess_kurtosis: f64,
    /// Approximate quantiles: 1%, 5%, 25%, 50%, 75%, 95%, 99%.
    pub quantiles: [f64; 7],
}

/// Full observations statistics document.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ObservationsStatistics {
    /// Format semver.
    pub format_version: String,
    /// Algorithm semver.
    pub algorithm_version: String,
    /// Cache mode (`full` or `quick`).
    #[serde(default)]
    pub mode: StatsMode,
    /// When set, generation stopped after this many records (quick mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_record_limit: Option<u64>,
    /// Input observation count.
    pub input_count: usize,
    /// Output count.
    pub output_count: usize,
    /// Record count actually scanned into this cache.
    pub record_count: u64,
    /// Deterministic corpus identity.
    pub corpus_identity: String,
    /// Unix creation timestamp (seconds).
    pub created_at_unix: u64,
    /// Per-input statistics.
    pub inputs: Vec<ScalarStats>,
    /// Per-output (target) statistics.
    pub outputs: Vec<ScalarStats>,
    /// Flattened upper-triangular input/input Pearson correlations (optional).
    pub input_correlations: Vec<f64>,
    /// Input/target Pearson correlations (inputs × outputs).
    pub input_target_correlations: Vec<f64>,
}

impl ObservationsStatistics {
    /// Covariance between inputs `i` and `j`, derived as `r · σ_i · σ_j`.
    ///
    /// Covariances are deliberately **not** written to disk (Issue #73): a
    /// stored covariance carries no information the Pearson correlation and the
    /// per-column `std_dev` do not already hold, and a duplicated field is one
    /// more thing to keep consistent. Returns `None` when the input×input
    /// matrix was not computed (`--compute-correlations` off) or an index is
    /// out of range. Symmetric in `i` and `j`; the diagonal is the variance.
    /// When a column pair has non-finite records, the correlation counts only
    /// the records where both are finite while each `std_dev` counts that
    /// column's own finite values, so the derived covariance is an
    /// approximation for that pair.
    pub fn input_covariance(&self, i: usize, j: usize) -> Option<f64> {
        let (lo, hi) = if i <= j { (i, j) } else { (j, i) };
        let flat = upper_triangular_index(lo, hi, self.input_count)?;
        let corr = *self.input_correlations.get(flat)?;
        Some(corr * self.inputs.get(lo)?.std_dev * self.inputs.get(hi)?.std_dev)
    }

    /// Covariance between input `i` and target `j`, derived as `r · σ_i · σ_j`.
    ///
    /// See [`Self::input_covariance`] for why this is derived rather than
    /// stored. Returns `None` when either index is out of range.
    pub fn input_target_covariance(&self, i: usize, j: usize) -> Option<f64> {
        if j >= self.output_count {
            return None;
        }
        let corr = *self
            .input_target_correlations
            .get(i * self.output_count + j)?;
        Some(corr * self.inputs.get(i)?.std_dev * self.outputs.get(j)?.std_dev)
    }
}

/// Flat offset of `(i, j)` (with `i <= j`) in a row-major upper triangle of `n`.
fn upper_triangular_index(i: usize, j: usize, n: usize) -> Option<usize> {
    if j >= n {
        return None;
    }
    Some(i * n - i * i.saturating_sub(1) / 2 + (j - i))
}

impl StatsMode {
    /// On-disk filename for this mode.
    pub fn filename(self) -> &'static str {
        match self {
            Self::Full => STATISTICS_FILENAME,
            Self::Quick => QUICK_STATISTICS_FILENAME,
        }
    }

    /// Human label for logs.
    pub fn label(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Quick => "quick",
        }
    }
}

/// Errors while loading or generating statistics.
#[derive(Debug)]
pub enum ObservationsError {
    /// I/O failure.
    Io(std::io::Error),
    /// JSON parse/serialize failure.
    Json(serde_json::Error),
    /// Training-data failure.
    Training(String),
    /// Stale or unsupported cache.
    Stale(String),
}

impl std::fmt::Display for ObservationsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "observations I/O error: {e}"),
            Self::Json(e) => write!(f, "observations JSON error: {e}"),
            Self::Training(e) => write!(f, "observations training error: {e}"),
            Self::Stale(e) => write!(f, "observations stale: {e}"),
        }
    }
}

impl std::error::Error for ObservationsError {}

impl From<std::io::Error> for ObservationsError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<serde_json::Error> for ObservationsError {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}

/// Quantile probabilities recorded in [`ScalarStats::quantiles`], ascending.
const QUANTILE_PROBABILITIES: [f64; 7] = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99];

/// The seven [`ScalarStats::quantiles`] of a column's reservoir sample (Issue #341).
///
/// Each entry is the sample element at rank `round((n - 1) * p)` in ascending
/// order, exactly as the pre-#341 full sort gave it, but found by multi-rank
/// partial selection on a scratch copy, so the cost is linear in the sample
/// rather than `n log n`. `samples` is never reordered, so repeated calls give
/// identical bits.
///
/// `samples` must be finite: `OnlineMoment::push` drops non-finite values
/// before they reach the reservoir. As with the pre-#341 sort, the comparator is
/// only a total order for finite input, so a NaN gives unspecified ranks. The
/// output, including the sign of a zero quantile, equals a stable ascending
/// sort of `samples`. An empty `samples` gives all `0.0`.
pub fn sample_quantiles(samples: &[f32]) -> [f64; 7] {
    if samples.is_empty() {
        return [0.0; 7];
    }
    let len = samples.len();
    let ranks =
        QUANTILE_PROBABILITIES.map(|p| (((len as f64 - 1.0) * p).round() as usize).min(len - 1));
    let mut scratch = samples.to_vec();
    select_ranks(&mut scratch, 0, &ranks);

    // Finite values that compare equal are bit-identical, except +0.0 and -0.0.
    // A stable sort places the zero run after the `L` strictly negative values,
    // in original order, so rank `r` inside that run is the `(r - L)`-th zero
    // of `samples`.
    let mut negatives: Option<usize> = None;
    let mut quantiles = [0.0; 7];
    for (quantile, &rank) in quantiles.iter_mut().zip(ranks.iter()) {
        let value = scratch[rank];
        *quantile = if value == 0.0 {
            let below =
                *negatives.get_or_insert_with(|| samples.iter().filter(|&&v| v < 0.0).count());
            let zero_index = rank - below;
            f64::from(
                *samples
                    .iter()
                    .filter(|&&v| v == 0.0)
                    .nth(zero_index)
                    .expect("the zero run holds every rank that selected a zero"),
            )
        } else {
            f64::from(value)
        };
    }
    quantiles
}

/// Places every rank in `ranks` at its sorted position within `slice`.
///
/// `ranks` are absolute, ascending, and lie in `offset..offset + slice.len()`.
/// The middle rank is selected first, which splits the slice so that each side
/// only needs the ranks on its own side. Duplicate ranks are selected once.
fn select_ranks(slice: &mut [f32], offset: usize, ranks: &[usize]) {
    if ranks.is_empty() || slice.len() <= 1 {
        return;
    }
    let mid = ranks.len() / 2;
    let pivot = ranks[mid];
    let k = pivot - offset;
    slice.select_nth_unstable_by(k, compare_samples);
    let (left, right) = slice.split_at_mut(k);
    let below = ranks.partition_point(|&r| r < pivot);
    let above = ranks.partition_point(|&r| r <= pivot);
    select_ranks(left, offset, &ranks[..below]);
    select_ranks(&mut right[1..], pivot + 1, &ranks[above..]);
}

/// The pre-#341 comparator: `partial_cmp`, with incomparable pairs treated as equal.
fn compare_samples(a: &f32, b: &f32) -> std::cmp::Ordering {
    a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
}

/// Online central-moment accumulator (Welford, extended to third/fourth order).
#[derive(Debug, Clone)]
struct OnlineMoment {
    count: u64,
    mean: f64,
    m2: f64,
    m3: f64,
    m4: f64,
    min: f64,
    max: f64,
    zero_count: u64,
    non_zero_count: u64,
    non_finite_count: u64,
    abs_sum: f64,
    sq_sum: f64,
    samples: Vec<f32>,
}

impl OnlineMoment {
    fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            m3: 0.0,
            m4: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            zero_count: 0,
            non_zero_count: 0,
            non_finite_count: 0,
            abs_sum: 0.0,
            sq_sum: 0.0,
            samples: Vec::new(),
        }
    }

    fn push(&mut self, value: f32) {
        let v = f64::from(value);
        if !v.is_finite() {
            self.non_finite_count += 1;
            return;
        }
        let n1 = self.count as f64;
        self.count += 1;
        let n = self.count as f64;
        // Pébay's online update for the second/third/fourth central moments.
        // `term1` equals Welford's `delta * (v - new_mean)`, so `m2` is
        // unchanged from the previous two-moment form.
        let delta = v - self.mean;
        let delta_n = delta / n;
        let delta_n2 = delta_n * delta_n;
        let term1 = delta * delta_n * n1;
        self.mean += delta_n;
        self.m4 += term1 * delta_n2 * (n * n - 3.0 * n + 3.0) + 6.0 * delta_n2 * self.m2
            - 4.0 * delta_n * self.m3;
        self.m3 += term1 * delta_n * (n - 2.0) - 3.0 * delta_n * self.m2;
        self.m2 += term1;
        self.min = self.min.min(v);
        self.max = self.max.max(v);
        if v == 0.0 {
            self.zero_count += 1;
        } else {
            self.non_zero_count += 1;
        }
        self.abs_sum += v.abs();
        self.sq_sum += v * v;
        // Reservoir-style subsample for quantile approximation (cap memory).
        if self.samples.len() < 10_000 {
            self.samples.push(value);
        } else {
            let idx = (self.count as usize) % self.samples.len();
            self.samples[idx] = value;
        }
    }

    fn finish(&self) -> ScalarStats {
        let variance = if self.count > 0 {
            self.m2 / self.count as f64
        } else {
            0.0
        };
        let std_dev = variance.sqrt();
        // Shape is undefined for a constant (or empty) column — report 0, not NaN.
        let (skewness, excess_kurtosis) = if self.count > 0 && variance > 0.0 {
            let n = self.count as f64;
            let m2 = self.m2 / n;
            let m3 = self.m3 / n;
            let m4 = self.m4 / n;
            (m3 / m2.powf(1.5), m4 / (m2 * m2) - 3.0)
        } else {
            (0.0, 0.0)
        };
        let mean_abs = if self.count > 0 {
            self.abs_sum / self.count as f64
        } else {
            0.0
        };
        let rms = if self.count > 0 {
            (self.sq_sum / self.count as f64).sqrt()
        } else {
            0.0
        };
        ScalarStats {
            count: self.count,
            mean: self.mean,
            variance,
            std_dev,
            min: if self.count > 0 { self.min } else { 0.0 },
            max: if self.count > 0 { self.max } else { 0.0 },
            zero_count: self.zero_count,
            non_zero_count: self.non_zero_count,
            non_finite_count: self.non_finite_count,
            mean_abs,
            rms,
            skewness,
            excess_kurtosis,
            quantiles: sample_quantiles(&self.samples),
        }
    }
}

/// Compute a deterministic corpus identity from `.bin` file metadata + content mix.
pub fn corpus_identity(
    dir: &Path,
    config: &TrainingDataConfig,
) -> Result<String, ObservationsError> {
    let files = find_bin_files(dir).map_err(|e| ObservationsError::Training(e.to_string()))?;
    let mut state: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |state: &mut u64, v: u64| {
        *state ^= v;
        *state = state.wrapping_mul(0x100_0000_01b3);
    };
    mix(&mut state, config.num_inputs as u64);
    mix(&mut state, config.num_outputs as u64);
    for path in &files {
        let meta = fs::metadata(path)?;
        mix(&mut state, meta.len());
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .as_bytes();
        for b in name {
            mix(&mut state, u64::from(*b));
        }
        // Mix a small content sample from head/tail for stronger identity.
        let mut file = fs::File::open(path)?;
        let mut buf = [0u8; 64];
        let n = file.read(&mut buf)?;
        for b in &buf[..n] {
            mix(&mut state, u64::from(*b));
        }
        if meta.len() > 64 {
            use std::io::Seek;
            file.seek(std::io::SeekFrom::End(-64))?;
            let n = file.read(&mut buf)?;
            for b in &buf[..n] {
                mix(&mut state, u64::from(*b));
            }
        }
    }
    Ok(format!("{state:016x}"))
}

/// Path to the statistics file inside a training-data directory for `mode`.
pub fn statistics_path(training_data: &Path, mode: StatsMode) -> PathBuf {
    training_data.join(mode.filename())
}

/// Load statistics JSON from disk.
pub fn load_statistics(path: &Path) -> Result<ObservationsStatistics, ObservationsError> {
    let text = fs::read_to_string(path)?;
    let stats: ObservationsStatistics = serde_json::from_str(&text)?;
    Ok(stats)
}

/// Validate that cached statistics match the current corpus and supported versions.
pub fn validate_statistics(
    stats: &ObservationsStatistics,
    training_data: &Path,
    config: &TrainingDataConfig,
    mode: StatsMode,
    sample_record_limit: Option<u64>,
) -> Result<(), ObservationsError> {
    if stats.format_version != FORMAT_VERSION {
        return Err(ObservationsError::Stale(format!(
            "unsupported format_version {} (want {FORMAT_VERSION})",
            stats.format_version
        )));
    }
    if stats.algorithm_version != ALGORITHM_VERSION {
        return Err(ObservationsError::Stale(format!(
            "unsupported algorithm_version {} (want {ALGORITHM_VERSION})",
            stats.algorithm_version
        )));
    }
    if stats.mode != mode {
        return Err(ObservationsError::Stale(format!(
            "mode mismatch (cache {:?}, want {:?})",
            stats.mode, mode
        )));
    }
    if stats.sample_record_limit != sample_record_limit {
        return Err(ObservationsError::Stale(format!(
            "sample_record_limit mismatch (cache {:?}, want {:?})",
            stats.sample_record_limit, sample_record_limit
        )));
    }
    if stats.input_count != config.num_inputs || stats.output_count != config.num_outputs {
        return Err(ObservationsError::Stale(
            "input/output counts do not match creature/training config".into(),
        ));
    }
    let identity = corpus_identity(training_data, config)?;
    if stats.corpus_identity != identity {
        return Err(ObservationsError::Stale(format!(
            "corpus identity mismatch (cache {}, current {identity})",
            stats.corpus_identity
        )));
    }
    Ok(())
}

fn corpus_byte_total(training_data: &Path) -> Result<(usize, u64), ObservationsError> {
    let files =
        find_bin_files(training_data).map_err(|e| ObservationsError::Training(e.to_string()))?;
    let mut total = 0u64;
    for path in &files {
        total += fs::metadata(path)?.len();
    }
    Ok((files.len(), total))
}

fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn format_duration(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        return "?".into();
    }
    let secs = seconds.round() as u64;
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{h}h{m:02}m{s:02}s")
    } else if m > 0 {
        format!("{m}m{s:02}s")
    } else {
        format!("{s}s")
    }
}

/// Scan the corpus (or a quick sample) and write a fresh statistics file.
///
/// When `compute_correlations` is false, skip the O(inputs²) input×input
/// correlation matrix (still compute cheap input↔target correlations).
pub fn generate_statistics(
    training_data: &Path,
    config: &TrainingDataConfig,
    mode: StatsMode,
    sample_record_limit: Option<u64>,
    compute_correlations: bool,
) -> Result<ObservationsStatistics, ObservationsError> {
    let (file_count, total_bytes) = corpus_byte_total(training_data)?;
    let record_bytes = config.bytes_per_record() as u64;
    let approx_records = total_bytes.checked_div(record_bytes).unwrap_or(0);
    let pair_ops = (config.num_inputs as u64) * (config.num_inputs as u64 + 1) / 2;
    let record_target = match mode {
        StatsMode::Full => approx_records,
        StatsMode::Quick => sample_record_limit
            .unwrap_or(DEFAULT_QUICK_SAMPLE_RECORDS)
            .min(approx_records),
    };
    let bytes_target = record_target.saturating_mul(record_bytes);

    log::info(&format!(
        "observations-{}: generating {}",
        mode.label(),
        mode.filename()
    ));
    log::detail(&format!(
        "corpus: {} files, {}, ~{} records ({} inputs × {} outputs)",
        file_count,
        format_bytes(total_bytes),
        approx_records,
        config.num_inputs,
        config.num_outputs
    ));
    match mode {
        StatsMode::Quick => log::detail(&format!(
            "quick sample: first {record_target} records (~{})",
            format_bytes(bytes_target)
        )),
        StatsMode::Full if compute_correlations => log::detail(&format!(
            "full scan: each record updates ~{pair_ops} correlation cells (heavier than scoring)"
        )),
        StatsMode::Full => log::detail(
            "full scan: lean mode (input×input correlations gated off; use --compute-correlations)",
        ),
    }

    log::detail("computing corpus identity...");
    let identity_started = Instant::now();
    let identity = corpus_identity(training_data, config)?;
    log::ok(&format!(
        "corpus identity {identity} ({:.1}s)",
        identity_started.elapsed().as_secs_f64()
    ));

    let mut input_acc: Vec<OnlineMoment> = (0..config.num_inputs)
        .map(|_| OnlineMoment::new())
        .collect();
    let mut output_acc: Vec<OnlineMoment> = (0..config.num_outputs)
        .map(|_| OnlineMoment::new())
        .collect();

    let n_in = config.num_inputs;
    let n_out = config.num_outputs;
    let mut correlations = CorrelationSums::new(n_in, n_out, compute_correlations);
    let mut record_count = 0u64;
    let mut bytes_seen = 0u64;

    let scan_started = Instant::now();
    let mut spinner = Spinner::new(Duration::from_millis(200));

    log::info("scanning training records...");
    let mut iter = TrainingDataIterator::new(training_data, config.clone())
        .map_err(|e| ObservationsError::Training(e.to_string()))?;
    while let Some(record) = iter
        .next_record()
        .map_err(|e| ObservationsError::Training(e.to_string()))?
    {
        if matches!(mode, StatsMode::Quick)
            && let Some(limit) = sample_record_limit.or(Some(DEFAULT_QUICK_SAMPLE_RECORDS))
            && record_count >= limit
        {
            break;
        }

        record_count += 1;
        bytes_seen += record_bytes;
        for (i, &v) in record.inputs.iter().enumerate() {
            input_acc[i].push(v);
        }
        for (j, &v) in record.outputs.iter().enumerate() {
            output_acc[j].push(v);
        }
        correlations.push(&record.inputs, &record.outputs);

        if let Some(glyph) = spinner.tick() {
            let elapsed = scan_started.elapsed().as_secs_f64().max(1e-6);
            let rec_per_s = record_count as f64 / elapsed;
            let denom = if record_target > 0 {
                record_target
            } else {
                approx_records.max(1)
            };
            let pct = (record_count as f64 / denom as f64 * 100.0).min(100.0);
            let eta = if rec_per_s > 0.0 && denom > record_count {
                (denom - record_count) as f64 / rec_per_s
            } else {
                0.0
            };
            log::progress(
                glyph,
                &format!(
                    "{pct:5.1}%  records={record_count}/{denom} ({rec_per_s:.0}/s)  {}  eta={}",
                    format_bytes(bytes_seen),
                    format_duration(eta)
                ),
            );
        }
    }

    log::progress_done(&format!(
        "scan complete: {record_count} records in {} ({:.1}/s)",
        format_duration(scan_started.elapsed().as_secs_f64()),
        record_count as f64 / scan_started.elapsed().as_secs_f64().max(1e-6)
    ));
    log::detail("finalising statistics and writing JSON...");

    let (input_correlations, input_target_correlations) = correlations.finish();

    let created_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let stored_limit = match mode {
        StatsMode::Quick => Some(sample_record_limit.unwrap_or(DEFAULT_QUICK_SAMPLE_RECORDS)),
        StatsMode::Full => None,
    };

    let stats = ObservationsStatistics {
        format_version: FORMAT_VERSION.into(),
        algorithm_version: ALGORITHM_VERSION.into(),
        mode,
        sample_record_limit: stored_limit,
        input_count: n_in,
        output_count: n_out,
        record_count,
        corpus_identity: identity,
        created_at_unix,
        inputs: input_acc.iter().map(OnlineMoment::finish).collect(),
        outputs: output_acc.iter().map(OnlineMoment::finish).collect(),
        input_correlations,
        input_target_correlations,
    };

    let path = statistics_path(training_data, mode);
    let json = serde_json::to_string_pretty(&stats)?;
    let mut file = fs::File::create(&path)?;
    file.write_all(json.as_bytes())?;
    log::ok(&format!(
        "wrote {} ({})",
        path.display(),
        format_bytes(json.len() as u64)
    ));
    Ok(stats)
}

/// Load cached statistics or regenerate when missing/stale.
pub fn ensure_statistics(
    training_data: &Path,
    config: &TrainingDataConfig,
    mode: StatsMode,
    sample_record_limit: Option<u64>,
    compute_correlations: bool,
) -> Result<ObservationsStatistics, ObservationsError> {
    let limit = match mode {
        StatsMode::Quick => Some(sample_record_limit.unwrap_or(DEFAULT_QUICK_SAMPLE_RECORDS)),
        StatsMode::Full => None,
    };
    let path = statistics_path(training_data, mode);
    if path.is_file() {
        log::info(&format!(
            "found {} cache at {}",
            mode.label(),
            path.display()
        ));
        match load_statistics(&path) {
            Ok(stats) => match validate_statistics(&stats, training_data, config, mode, limit) {
                Ok(()) => {
                    log::ok(&format!(
                        "reusing {} cache ({} records, identity {})",
                        mode.label(),
                        stats.record_count,
                        stats.corpus_identity
                    ));
                    return Ok(stats);
                }
                Err(ObservationsError::Stale(reason)) => {
                    log::warn(&format!("cache stale — {reason}; regenerating"));
                }
                Err(e) => return Err(e),
            },
            Err(ObservationsError::Json(e)) => {
                log::warn(&format!("cache corrupt ({e}); regenerating"));
            }
            Err(e) => return Err(e),
        }
    } else {
        log::info(&format!(
            "no {} cache at {} — generating",
            mode.label(),
            path.display()
        ));
    }
    generate_statistics(training_data, config, mode, limit, compute_correlations)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::tempdir;

    fn write_bin(dir: &Path, name: &str, values: &[f32]) {
        let path = dir.join(name);
        let mut f = fs::File::create(path).unwrap();
        for v in values {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
    }

    #[test]
    fn generate_and_reuse_statistics() {
        let dir = tempdir().unwrap();
        // 2 inputs + 1 output per record, 3 records.
        write_bin(
            dir.path(),
            "0.bin",
            &[
                1.0, 2.0, 0.5, //
                3.0, 4.0, 1.0, //
                5.0, 6.0, 1.5,
            ],
        );
        let config = TrainingDataConfig::new(2, 1);
        let stats = ensure_statistics(dir.path(), &config, StatsMode::Full, None, false).unwrap();
        assert_eq!(stats.record_count, 3);
        assert_eq!(stats.inputs.len(), 2);
        assert!(nearly_mean(&stats.inputs[0], 3.0));
        assert_eq!(stats.mode, StatsMode::Full);
        assert!(stats.input_correlations.is_empty());

        let reused = ensure_statistics(dir.path(), &config, StatsMode::Full, None, false).unwrap();
        assert_eq!(reused.corpus_identity, stats.corpus_identity);
        assert_eq!(reused.created_at_unix, stats.created_at_unix);
    }

    #[test]
    fn quick_mode_respects_sample_limit() {
        let dir = tempdir().unwrap();
        // 5 records, quick limit 2.
        write_bin(
            dir.path(),
            "0.bin",
            &[
                1.0, 0.0, 0.0, //
                2.0, 0.0, 0.0, //
                3.0, 0.0, 0.0, //
                4.0, 0.0, 0.0, //
                5.0, 0.0, 0.0,
            ],
        );
        let config = TrainingDataConfig::new(2, 1);
        let stats =
            ensure_statistics(dir.path(), &config, StatsMode::Quick, Some(2), false).unwrap();
        assert_eq!(stats.mode, StatsMode::Quick);
        assert_eq!(stats.sample_record_limit, Some(2));
        assert_eq!(stats.record_count, 2);
        assert!(dir.path().join(QUICK_STATISTICS_FILENAME).is_file());
    }

    #[test]
    fn stale_identity_regenerates() {
        let dir = tempdir().unwrap();
        write_bin(dir.path(), "0.bin", &[1.0, 0.0, 0.0]);
        let config = TrainingDataConfig::new(2, 1);
        let first = ensure_statistics(dir.path(), &config, StatsMode::Full, None, false).unwrap();
        write_bin(dir.path(), "0.bin", &[9.0, 0.0, 0.0]);
        let second = ensure_statistics(dir.path(), &config, StatsMode::Full, None, false).unwrap();
        assert_ne!(first.corpus_identity, second.corpus_identity);
    }

    #[test]
    fn correlations_computed_when_requested() {
        let dir = tempdir().unwrap();
        write_bin(
            dir.path(),
            "0.bin",
            &[1.0, 2.0, 0.5, 3.0, 4.0, 1.0, 5.0, 6.0, 1.5],
        );
        let config = TrainingDataConfig::new(2, 1);
        let stats = ensure_statistics(dir.path(), &config, StatsMode::Full, None, true).unwrap();
        assert_eq!(stats.input_correlations.len(), 3);
    }

    fn nearly_mean(stats: &ScalarStats, expected: f64) -> bool {
        (stats.mean - expected).abs() < 1e-9
    }

    /// One input and one target per record: input `[0,0,0,4]` (right-skewed),
    /// target `[-1,0,0,1]` (symmetric). Population moments are exact by hand.
    fn write_skewed_corpus(dir: &Path) {
        write_bin(
            dir,
            "0.bin",
            &[
                0.0, -1.0, //
                0.0, 0.0, //
                0.0, 0.0, //
                4.0, 1.0,
            ],
        );
    }

    #[test]
    fn skewness_and_kurtosis_are_collected() {
        let dir = tempdir().unwrap();
        write_skewed_corpus(dir.path());
        let config = TrainingDataConfig::new(1, 1);
        let stats = ensure_statistics(dir.path(), &config, StatsMode::Full, None, false).unwrap();

        // input [0,0,0,4]: m2 = 3, m3 = 6, m4 = 21 ⇒ g1 = 2/√3, g2 = 21/9 − 3.
        let input = &stats.inputs[0];
        assert!(
            (input.skewness - 2.0 / 3.0_f64.sqrt()).abs() < 1e-9,
            "input skewness {} != 2/√3",
            input.skewness
        );
        assert!(
            (input.excess_kurtosis - (21.0 / 9.0 - 3.0)).abs() < 1e-9,
            "input excess kurtosis {} != -2/3",
            input.excess_kurtosis
        );

        // target [-1,0,0,1]: symmetric ⇒ g1 = 0; m2 = 0.5, m4 = 0.5 ⇒ g2 = −1.
        let target = &stats.outputs[0];
        assert!(
            target.skewness.abs() < 1e-9,
            "target skew {}",
            target.skewness
        );
        assert!(
            (target.excess_kurtosis + 1.0).abs() < 1e-9,
            "target excess kurtosis {}",
            target.excess_kurtosis
        );
    }

    #[test]
    fn constant_and_empty_columns_report_zero_moments() {
        let dir = tempdir().unwrap();
        // Two records, input constant at 2.0 — zero variance ⇒ undefined shape.
        write_bin(dir.path(), "0.bin", &[2.0, 1.0, 2.0, 3.0]);
        let config = TrainingDataConfig::new(1, 1);
        let stats = ensure_statistics(dir.path(), &config, StatsMode::Full, None, false).unwrap();
        assert_eq!(stats.inputs[0].skewness, 0.0);
        assert_eq!(stats.inputs[0].excess_kurtosis, 0.0);
    }

    #[test]
    fn input_target_covariance_is_derived_from_correlation_and_spread() {
        let dir = tempdir().unwrap();
        write_skewed_corpus(dir.path());
        let config = TrainingDataConfig::new(1, 1);
        let stats = ensure_statistics(dir.path(), &config, StatsMode::Full, None, false).unwrap();
        // cov([0,0,0,4], [-1,0,0,1]) = ((-1)(-1) + 0 + 0 + (3)(1)) / 4 = 1.
        let cov = stats.input_target_covariance(0, 0).expect("covariance");
        assert!((cov - 1.0).abs() < 1e-9, "covariance {cov} != 1");
        assert!(stats.input_target_covariance(1, 0).is_none());
        assert!(stats.input_target_covariance(0, 1).is_none());
    }

    #[test]
    fn input_covariance_needs_the_input_matrix() {
        let dir = tempdir().unwrap();
        write_bin(
            dir.path(),
            "0.bin",
            &[1.0, 2.0, 0.5, 3.0, 4.0, 1.0, 5.0, 6.0, 1.5],
        );
        let config = TrainingDataConfig::new(2, 1);

        let lean = ensure_statistics(dir.path(), &config, StatsMode::Full, None, false).unwrap();
        assert!(lean.input_covariance(0, 1).is_none());

        fs::remove_file(statistics_path(dir.path(), StatsMode::Full)).unwrap();
        let full = ensure_statistics(dir.path(), &config, StatsMode::Full, None, true).unwrap();
        // inputs [1,3,5] and [2,4,6]: cov = (4 + 0 + 4) / 3 = 8/3; var = 8/3.
        let cov = full.input_covariance(0, 1).expect("covariance");
        assert!((cov - 8.0 / 3.0).abs() < 1e-9, "covariance {cov} != 8/3");
        // Symmetric in its arguments, and the diagonal is the variance.
        assert_eq!(full.input_covariance(1, 0), full.input_covariance(0, 1));
        let diag = full.input_covariance(0, 0).expect("diagonal covariance");
        assert!((diag - full.inputs[0].variance).abs() < 1e-9);
        assert!(full.input_covariance(0, 2).is_none());
    }

    #[test]
    fn a_cache_without_moments_is_stale_rather_than_corrupt() {
        let dir = tempdir().unwrap();
        write_skewed_corpus(dir.path());
        let config = TrainingDataConfig::new(1, 1);
        let stats = ensure_statistics(dir.path(), &config, StatsMode::Full, None, false).unwrap();

        // Emulate a pre-#73 cache: drop the moment fields and the version bump.
        let mut value: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&stats).unwrap()).unwrap();
        value["algorithmVersion"] = serde_json::Value::String("1.0.0".into());
        for column in ["inputs", "outputs"] {
            for entry in value[column].as_array_mut().unwrap() {
                entry.as_object_mut().unwrap().remove("skewness");
                entry.as_object_mut().unwrap().remove("excessKurtosis");
            }
        }
        let path = statistics_path(dir.path(), StatsMode::Full);
        fs::write(&path, serde_json::to_string_pretty(&value).unwrap()).unwrap();

        // Parses (missing moments default) but is rejected loudly by version.
        let old = load_statistics(&path).expect("old cache still parses");
        assert_eq!(old.inputs[0].skewness, 0.0);
        let err = validate_statistics(&old, dir.path(), &config, StatsMode::Full, None)
            .expect_err("pre-#73 cache must be rejected");
        assert!(
            matches!(&err, ObservationsError::Stale(reason) if reason.contains("algorithm_version")),
            "expected a stale algorithm_version error, got {err}"
        );
    }

    /// Records `(a, b, t, t2)` with NaN / ±Inf scattered across columns. Each
    /// correlation uses only the records where both of its columns are finite.
    #[test]
    fn non_finite_records_give_a_reloadable_cache_with_pairwise_correlations() {
        let dir = tempdir().unwrap();
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        write_bin(
            dir.path(),
            "0.bin",
            &[
                1.0, 2.0, 1.0, nan, //
                2.0, 4.0, 2.0, nan, //
                3.0, 6.0, 3.0, inf, //
                nan, 1.0, 5.0, -inf, //
                4.0, inf, 4.0, nan,
            ],
        );
        let config = TrainingDataConfig::new(2, 2);
        let generated =
            generate_statistics(dir.path(), &config, StatsMode::Full, None, true).unwrap();

        let tol = 1e-12;
        // input_target_correlations is row-major: input i, target j at i * n_out + j.
        let targets = &generated.input_target_correlations;
        assert_eq!(targets.len(), 4);
        // r(a,t) over records 0, 1, 2, 4.
        assert!((targets[0] - 1.0).abs() < tol, "r(a,t) {}", targets[0]);
        // t2 is never finite, so r(a,t2) and r(b,t2) are zero.
        assert!(targets[1].abs() < tol, "r(a,t2) {}", targets[1]);
        // r(b,t) over records 0..=3.
        assert!(
            (targets[2] + 0.24206536647461385).abs() < tol,
            "r(b,t) {}",
            targets[2]
        );
        assert!(targets[3].abs() < tol, "r(b,t2) {}", targets[3]);

        // input_correlations is the upper triangle with diagonal: [aa, ab, bb].
        // ab uses records 0, 1, 2 (record 3 has NaN in a, record 4 has Inf in b).
        let inputs = &generated.input_correlations;
        assert_eq!(inputs.len(), 3);
        assert!((inputs[0] - 1.0).abs() < tol, "r(a,a) {}", inputs[0]);
        assert!((inputs[1] - 1.0).abs() < tol, "r(a,b) {}", inputs[1]);
        assert!((inputs[2] - 1.0).abs() < tol, "r(b,b) {}", inputs[2]);

        assert!(
            generated
                .input_correlations
                .iter()
                .chain(&generated.input_target_correlations)
                .all(|r| r.is_finite()),
            "every stored correlation must be finite"
        );

        let path = statistics_path(dir.path(), StatsMode::Full);
        let loaded = load_statistics(&path).expect("non-finite cache must reload");
        assert_eq!(loaded, generated);

        // A reload must reuse the cache, not regenerate it: plant a sentinel
        // creation time and check that it comes back unchanged.
        let mut value: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        value["createdAtUnix"] = serde_json::Value::from(7u64);
        fs::write(&path, serde_json::to_string_pretty(&value).unwrap()).unwrap();
        let reused = ensure_statistics(dir.path(), &config, StatsMode::Full, None, true).unwrap();
        assert_eq!(reused.created_at_unix, 7);
    }

    /// Two-pass Pearson correlation over `(a, b)` pairs, the reference the
    /// streaming sums must agree with.
    fn two_pass_pearson(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len() as f64;
        let mean_a = a.iter().sum::<f64>() / n;
        let mean_b = b.iter().sum::<f64>() / n;
        let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
        for (x, y) in a.iter().zip(b) {
            cov += (x - mean_a) * (y - mean_b);
            va += (x - mean_a) * (x - mean_a);
            vb += (y - mean_b) * (y - mean_b);
        }
        cov / (va * vb).sqrt()
    }

    /// A constant input column whose value has no exact binary form (`0.1`,
    /// `0.3`) beside a varying input and target (Issue #347). Summing such a
    /// column record by record can round its variance below zero, which made
    /// `sqrt` return NaN, wrote `null` and left the cache unreadable; at 0.1
    /// over 1000 records it rounded slightly positive instead and gave a
    /// spurious r(a,t) of about -3e-8. A constant column has zero variance, so
    /// each of its correlations is the flat value 0, and the varying pair still
    /// matches the two-pass value.
    #[test]
    fn constant_non_representable_column_gives_zero_correlations_and_a_reloadable_cache() {
        for (constant, records) in [
            (0.1f32, 100usize),
            (0.1, 1_000),
            (0.1, 10_001),
            (0.3, 1_000),
        ] {
            let dir = tempdir().unwrap();
            let mut values = Vec::with_capacity(records * 3);
            let mut varying = Vec::with_capacity(records);
            let mut target = Vec::with_capacity(records);
            for k in 0..records {
                let b = (k % 7) as f32 * 0.25 - 1.0;
                let t = (k % 13) as f32 * 0.3 + b;
                values.extend_from_slice(&[constant, b, t]);
                varying.push(f64::from(b));
                target.push(f64::from(t));
            }
            write_bin(dir.path(), "0.bin", &values);
            let config = TrainingDataConfig::new(2, 1);
            let generated =
                generate_statistics(dir.path(), &config, StatsMode::Full, None, true).unwrap();
            let case = format!("constant {constant} over {records} records");

            assert!(
                generated
                    .input_correlations
                    .iter()
                    .chain(&generated.input_target_correlations)
                    .all(|r| r.is_finite()),
                "{case}: every stored correlation must be finite, got {:?} and {:?}",
                generated.input_correlations,
                generated.input_target_correlations
            );

            // input_correlations is [aa, ab, bb]; input_target_correlations is [r(a,t), r(b,t)].
            let inputs = &generated.input_correlations;
            let targets = &generated.input_target_correlations;
            assert_eq!(inputs[0], 0.0, "{case}: r(a,a)");
            assert_eq!(inputs[1], 0.0, "{case}: r(a,b)");
            assert_eq!(targets[0], 0.0, "{case}: r(a,t)");
            let tol = 1e-12;
            assert!(
                (inputs[2] - 1.0).abs() < tol,
                "{case}: r(b,b) {}",
                inputs[2]
            );
            let expected = two_pass_pearson(&varying, &target);
            assert!(
                (targets[1] - expected).abs() < tol,
                "{case}: r(b,t) {} want {expected}",
                targets[1]
            );

            let path = statistics_path(dir.path(), StatsMode::Full);
            let loaded =
                load_statistics(&path).unwrap_or_else(|e| panic!("{case}: cache must reload: {e}"));
            assert_eq!(loaded, generated, "{case}");
        }
    }

    /// A record that a pair excludes must not set that pair's shift. An extreme
    /// input in a record whose target is NaN would otherwise round every other
    /// input deviation to the same value and flatten a perfect correlation
    /// (review of #349). The first case excludes the record through the target;
    /// the second through a third column, where the other two columns' pair
    /// still sees the extreme record's neighbours.
    #[test]
    fn an_excluded_extreme_record_does_not_flatten_a_pairwise_correlation() {
        let big = 2f32.powi(100);
        let nan = f32::NAN;
        let dir = tempdir().unwrap();
        write_bin(
            dir.path(),
            "0.bin",
            &[
                big, nan, //
                0.0, 0.0, //
                1.0, 1.0, //
                2.0, 2.0,
            ],
        );
        let config = TrainingDataConfig::new(1, 1);
        let generated =
            generate_statistics(dir.path(), &config, StatsMode::Full, None, true).unwrap();
        assert!(
            (generated.input_target_correlations[0] - 1.0).abs() < 1e-12,
            "r(a,t) {:?}",
            generated.input_target_correlations
        );

        // Inputs a, b and target t; the extreme record has a non-finite b, so
        // the pair (a, t) takes it but the pair (a, b) must not.
        let dir = tempdir().unwrap();
        write_bin(
            dir.path(),
            "0.bin",
            &[
                big, nan, 5.0, //
                0.0, 0.0, 0.0, //
                1.0, 1.0, 1.0, //
                2.0, 2.0, 2.0,
            ],
        );
        let config = TrainingDataConfig::new(2, 1);
        let generated =
            generate_statistics(dir.path(), &config, StatsMode::Full, None, true).unwrap();
        // input_correlations is [aa, ab, bb].
        assert!(
            (generated.input_correlations[1] - 1.0).abs() < 1e-12,
            "r(a,b) {:?}",
            generated.input_correlations
        );
        assert!(
            generated
                .input_correlations
                .iter()
                .chain(&generated.input_target_correlations)
                .all(|r| r.is_finite())
        );
    }

    /// Three fully finite records (0, 1, 2) and two partly non-finite records
    /// (3, 4). The fully finite records are summed in the column sums and then
    /// merged with the per-pair sums from the partly non-finite records. If the
    /// fully finite records were dropped, each pair would see one record and
    /// give 0. Using only complete records would give r(b,t) = 1.0.
    #[test]
    fn pairwise_correlations_merge_finite_and_non_finite_records() {
        let dir = tempdir().unwrap();
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        write_bin(
            dir.path(),
            "0.bin",
            &[
                1.0, 2.0, 1.0, //
                2.0, 4.0, 2.0, //
                3.0, 6.0, 3.0, //
                nan, 1.0, 5.0, //
                4.0, inf, 4.0,
            ],
        );
        let config = TrainingDataConfig::new(2, 1);
        let generated =
            generate_statistics(dir.path(), &config, StatsMode::Full, None, true).unwrap();

        let tol = 1e-12;
        // input_target_correlations is [r(a,t), r(b,t)].
        let targets = &generated.input_target_correlations;
        assert_eq!(targets.len(), 2);
        // r(a,t) over records 0, 1, 2, 4.
        assert!((targets[0] - 1.0).abs() < tol, "r(a,t) {}", targets[0]);
        // r(b,t) over records 0..=3.
        assert!(
            (targets[1] + 0.24206536647461385).abs() < tol,
            "r(b,t) {}",
            targets[1]
        );

        // input_correlations is [aa, ab, bb]. ab uses records 0, 1, 2.
        let inputs = &generated.input_correlations;
        assert_eq!(inputs.len(), 3);
        assert!((inputs[0] - 1.0).abs() < tol, "r(a,a) {}", inputs[0]);
        assert!((inputs[1] - 1.0).abs() < tol, "r(a,b) {}", inputs[1]);
        assert!((inputs[2] - 1.0).abs() < tol, "r(b,b) {}", inputs[2]);
    }
}
