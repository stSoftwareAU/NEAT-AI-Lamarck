//! The pre-#341 observations moment accumulator, kept verbatim.
//!
//! This is the implementation as it stood before Issue #341 replaced the full
//! sort in `OnlineMoment::finish` with partial selection. It is the reference
//! for the differential test (`lamarck/tests/observation_quantiles.rs`) and the
//! baseline for the quantile benchmark (`lamarck/examples/observation_quantiles_bench.rs`).
//! Do not "tidy" it: any change here weakens the comparison it exists to make.
//!
//! Pull it in from a test or example with:
//!
//! ```ignore
//! #[path = "../examples/support/legacy_observations.rs"]
//! mod legacy_observations;
//! ```

// Each includer uses only part of this reference (the differential test uses the
// accumulator, the quantile bench uses the bare quantile function), so the unused
// remainder is expected rather than dead code.
#![allow(dead_code)]

use neat_ai_lamarck::observations::ScalarStats;

/// The pre-#341 quantile body: clone, stable `sort_by`, then the rank lookup.
pub fn legacy_sample_quantiles(samples: &[f32]) -> [f64; 7] {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q = |p: f64| -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
        f64::from(sorted[idx.min(sorted.len() - 1)])
    };
    [
        q(0.01),
        q(0.05),
        q(0.25),
        q(0.50),
        q(0.75),
        q(0.95),
        q(0.99),
    ]
}

/// Verbatim copy of the pre-#341 `OnlineMoment`.
#[derive(Debug, Clone)]
pub struct LegacyOnlineMoment {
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

impl LegacyOnlineMoment {
    pub fn new() -> Self {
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

    pub fn push(&mut self, value: f32) {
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

    pub fn finish(&self) -> ScalarStats {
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
            quantiles: legacy_sample_quantiles(&self.samples),
        }
    }
}
