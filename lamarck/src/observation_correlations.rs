//! Pearson correlation sums for observations statistics.
//!
//! A correlation between two columns uses only records where both values are
//! finite (pairwise deletion), the same values `OnlineMoment` keeps for each
//! column (Issue #343).
//!
//! Every sum is taken over a column's values minus a shift. Pearson
//! correlation does not change when a column is shifted, and the shift keeps
//! the variance `Σd² − (Σd)²/n` from cancelling two large, nearly equal sums:
//! a constant column sums exact zeros, so its variance is exactly zero and each
//! of its correlations is the flat value 0. Unshifted, a constant `0.1f32`
//! column could round to a negative variance, and `sqrt` of the negative
//! product gave NaN, which serde writes as `null` and cannot read back
//! (Issue #347).
//!
//! A shift is always a value of a record the sums include, so a record that a
//! pair excludes never sets that pair's shift: the fully finite records share
//! the first fully finite record's values, and each pair of the partly
//! non-finite records takes its own shift from its first accepted record. The
//! two are translated to one shift when a pair is finished.

/// Sums for one column pair, each value minus its column's shift.
#[derive(Clone, Copy, Default)]
struct PairSums {
    count: u64,
    shift_a: f64,
    shift_b: f64,
    sum_a: f64,
    sum_b: f64,
    sq_a: f64,
    sq_b: f64,
    cross: f64,
}

impl PairSums {
    /// Adds a record where both values are finite; the first one sets the shifts.
    fn add(&mut self, a: f64, b: f64) {
        if self.count == 0 {
            self.shift_a = a;
            self.shift_b = b;
        }
        let (a, b) = (a - self.shift_a, b - self.shift_b);
        self.count += 1;
        self.sum_a += a;
        self.sum_b += b;
        self.sq_a += a * a;
        self.sq_b += b * b;
        self.cross += a * b;
    }

    /// The same records' sums, taken from the shifts `(shift_a, shift_b)` instead.
    fn translated(self, shift_a: f64, shift_b: f64) -> Self {
        let n = self.count as f64;
        let (da, db) = (self.shift_a - shift_a, self.shift_b - shift_b);
        Self {
            count: self.count,
            shift_a,
            shift_b,
            sum_a: self.sum_a + n * da,
            sum_b: self.sum_b + n * db,
            sq_a: self.sq_a + 2.0 * da * self.sum_a + n * da * da,
            sq_b: self.sq_b + 2.0 * db * self.sum_b + n * db * db,
            cross: self.cross + db * self.sum_a + da * self.sum_b + n * da * db,
        }
    }
}

/// Correlation sums accumulated over one scan of the corpus.
pub(crate) struct CorrelationSums {
    n_in: usize,
    n_out: usize,
    compute_correlations: bool,
    /// Records where every input and output is finite.
    finite_records: u64,
    in_sum: Vec<f64>,
    out_sum: Vec<f64>,
    in_sq: Vec<f64>,
    out_sq: Vec<f64>,
    in_cross: Vec<f64>,
    in_out_cross: Vec<f64>,
    // SIMPLE-ON-PURPOSE: dense pair sums (~64 B per pair), allocated only after the first non-finite record — upgrade when a corpus with non-finite records has too many inputs for that memory.
    /// Pair sums over records holding a non-finite value, allocated lazily.
    /// The input×input part is empty unless `compute_correlations`.
    partial: Option<(Vec<PairSums>, Vec<PairSums>)>,
    /// Each column's shift for the fully finite records: its value in the first
    /// of them, set when that record arrives.
    in_shift: Vec<f64>,
    out_shift: Vec<f64>,
    /// Scratch for one fully finite record: each value minus its column's shift.
    in_dev: Vec<f64>,
    out_dev: Vec<f64>,
}

impl CorrelationSums {
    pub(crate) fn new(n_in: usize, n_out: usize, compute_correlations: bool) -> Self {
        Self {
            n_in,
            n_out,
            compute_correlations,
            finite_records: 0,
            in_sum: vec![0.0f64; n_in],
            out_sum: vec![0.0f64; n_out],
            in_sq: vec![0.0f64; n_in],
            out_sq: vec![0.0f64; n_out],
            in_cross: if compute_correlations {
                vec![0.0f64; n_in * n_in]
            } else {
                Vec::new()
            },
            in_out_cross: vec![0.0f64; n_in * n_out],
            partial: None,
            in_shift: vec![0.0f64; n_in],
            out_shift: vec![0.0f64; n_out],
            in_dev: vec![0.0f64; n_in],
            out_dev: vec![0.0f64; n_out],
        }
    }

    pub(crate) fn push(&mut self, inputs: &[f32], outputs: &[f32]) {
        let n_in = self.n_in;
        let n_out = self.n_out;
        if inputs.iter().chain(outputs).all(|v| v.is_finite()) {
            if self.finite_records == 0 {
                for (shift, &v) in self.in_shift.iter_mut().zip(inputs) {
                    *shift = f64::from(v);
                }
                for (shift, &v) in self.out_shift.iter_mut().zip(outputs) {
                    *shift = f64::from(v);
                }
            }
            self.finite_records += 1;
            for ((dev, &shift), &v) in self.in_dev.iter_mut().zip(&self.in_shift).zip(inputs) {
                *dev = f64::from(v) - shift;
            }
            for ((dev, &shift), &v) in self.out_dev.iter_mut().zip(&self.out_shift).zip(outputs) {
                *dev = f64::from(v) - shift;
            }
            let (in_dev, out_dev) = (&self.in_dev, &self.out_dev);
            for (i, &v) in in_dev.iter().enumerate() {
                self.in_sum[i] += v;
                self.in_sq[i] += v * v;
            }
            for (j, &v) in out_dev.iter().enumerate() {
                self.out_sum[j] += v;
                self.out_sq[j] += v * v;
            }
            for (i, &vi) in in_dev.iter().enumerate() {
                if self.compute_correlations {
                    for (j, &vj) in in_dev.iter().enumerate().skip(i) {
                        self.in_cross[i * n_in + j] += vi * vj;
                    }
                }
                for (j, &vj) in out_dev.iter().enumerate() {
                    self.in_out_cross[i * n_out + j] += vi * vj;
                }
            }
            return;
        }

        let compute = self.compute_correlations;
        let (in_pairs, in_out_pairs) = self.partial.get_or_insert_with(|| {
            (
                if compute {
                    vec![PairSums::default(); n_in * n_in]
                } else {
                    Vec::new()
                },
                vec![PairSums::default(); n_in * n_out],
            )
        });
        for (i, &vi) in inputs.iter().enumerate() {
            if !vi.is_finite() {
                continue;
            }
            let vi = f64::from(vi);
            if compute {
                for (j, &vj) in inputs.iter().enumerate().skip(i) {
                    if vj.is_finite() {
                        in_pairs[i * n_in + j].add(vi, f64::from(vj));
                    }
                }
            }
            for (j, &vj) in outputs.iter().enumerate() {
                if vj.is_finite() {
                    in_out_pairs[i * n_out + j].add(vi, f64::from(vj));
                }
            }
        }
    }

    /// Returns `(input_correlations, input_target_correlations)`.
    pub(crate) fn finish(self) -> (Vec<f64>, Vec<f64>) {
        let n_in = self.n_in;
        let n_out = self.n_out;
        let full = self.finite_records;
        let in_partial = |flat: usize| self.partial.as_ref().map(|(pairs, _)| pairs[flat]);
        let in_out_partial = |flat: usize| self.partial.as_ref().map(|(_, pairs)| pairs[flat]);

        let mut input_correlations = Vec::new();
        if self.compute_correlations {
            for i in 0..n_in {
                for j in i..n_in {
                    let flat = i * n_in + j;
                    let columns = PairSums {
                        count: full,
                        shift_a: self.in_shift[i],
                        shift_b: self.in_shift[j],
                        sum_a: self.in_sum[i],
                        sum_b: self.in_sum[j],
                        sq_a: self.in_sq[i],
                        sq_b: self.in_sq[j],
                        cross: self.in_cross[flat],
                    };
                    input_correlations.push(pair_correlation(columns, in_partial(flat)));
                }
            }
        }
        let mut input_target_correlations = Vec::with_capacity(n_in * n_out);
        for i in 0..n_in {
            for j in 0..n_out {
                let flat = i * n_out + j;
                let columns = PairSums {
                    count: full,
                    shift_a: self.in_shift[i],
                    shift_b: self.out_shift[j],
                    sum_a: self.in_sum[i],
                    sum_b: self.out_sum[j],
                    sq_a: self.in_sq[i],
                    sq_b: self.out_sq[j],
                    cross: self.in_out_cross[flat],
                };
                input_target_correlations.push(pair_correlation(columns, in_out_partial(flat)));
            }
        }
        (input_correlations, input_target_correlations)
    }
}

/// Pearson correlation for one pair: fully finite records plus the pair's partial records.
fn pair_correlation(columns: PairSums, partial: Option<PairSums>) -> f64 {
    let total = match partial {
        Some(p) if p.count > 0 && columns.count == 0 => p,
        Some(p) if p.count > 0 => {
            let p = p.translated(columns.shift_a, columns.shift_b);
            PairSums {
                count: columns.count + p.count,
                sum_a: columns.sum_a + p.sum_a,
                sum_b: columns.sum_b + p.sum_b,
                sq_a: columns.sq_a + p.sq_a,
                sq_b: columns.sq_b + p.sq_b,
                cross: columns.cross + p.cross,
                ..columns
            }
        }
        _ => columns,
    };
    pearson(
        total.count as f64,
        total.sum_a,
        total.sum_b,
        total.cross,
        total.sq_a,
        total.sq_b,
    )
}

fn pearson(n: f64, sum_a: f64, sum_b: f64, sum_ab: f64, sq_a: f64, sq_b: f64) -> f64 {
    if n <= 1.0 {
        return 0.0;
    }
    let cov = sum_ab - (sum_a * sum_b) / n;
    let va = sq_a - (sum_a * sum_a) / n;
    let vb = sq_b - (sum_b * sum_b) / n;
    // A non-finite variance or covariance (a sum that overflowed f64) cannot be
    // serialised, so the pair is reported flat like a constant column.
    if !(cov.is_finite() && va.is_finite() && vb.is_finite()) {
        return 0.0;
    }
    // `Σd² ≥ (Σd)²/n` holds exactly, so a variance at or below zero is a flat
    // column: exactly zero for a constant one, or rounding below zero for one
    // whose spread is under f64 resolution. Its correlation is the flat value
    // 0; `sqrt` of a negative product would be NaN (Issue #347).
    if va <= 0.0 || vb <= 0.0 {
        return 0.0;
    }
    let denom = (va * vb).sqrt();
    if denom <= f64::EPSILON {
        0.0
    } else {
        (cov / denom).clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unshifted sums of a constant `0.1f32` column over 100 records round its
    /// variance below zero. Shifted sums avoid that, but any variance at or
    /// below zero is a flat column, so `pearson` must return 0, not NaN.
    #[test]
    fn a_variance_rounded_below_zero_is_flat() {
        let n = 100;
        let a = f64::from(0.1f32);
        let (mut sum_a, mut sq_a, mut sum_b, mut sq_b, mut cross) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for k in 0..n {
            let b = f64::from(k);
            sum_a += a;
            sq_a += a * a;
            sum_b += b;
            sq_b += b * b;
            cross += a * b;
        }
        let n = f64::from(n);
        let va = sq_a - (sum_a * sum_a) / n;
        assert!(
            va < 0.0,
            "precondition: the variance must round below zero, got {va}"
        );

        assert_eq!(pearson(n, sum_a, sum_b, cross, sq_a, sq_b), 0.0);
        assert_eq!(pearson(n, sum_b, sum_a, cross, sq_b, sq_a), 0.0);
    }

    #[test]
    fn a_non_finite_variance_is_flat() {
        assert_eq!(pearson(3.0, 1.0, 1.0, 1.0, f64::INFINITY, 2.0), 0.0);
        assert_eq!(pearson(3.0, 1.0, 1.0, f64::NAN, 2.0, 2.0), 0.0);
        assert_eq!(pearson(3.0, f64::INFINITY, 1.0, 1.0, 2.0, 2.0), 0.0);
    }
}
