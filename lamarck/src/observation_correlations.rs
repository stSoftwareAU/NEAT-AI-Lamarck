//! Pearson correlation sums for observations statistics.
//!
//! A correlation between two columns uses only records where both values are
//! finite (pairwise deletion), the same values `OnlineMoment` keeps for each
//! column (Issue #343).

/// Sums for one column pair over the records where both values are finite.
#[derive(Clone, Copy, Default)]
struct PairSums {
    count: u64,
    sum_a: f64,
    sum_b: f64,
    sq_a: f64,
    sq_b: f64,
    cross: f64,
}

impl PairSums {
    fn add(&mut self, a: f64, b: f64) {
        self.count += 1;
        self.sum_a += a;
        self.sum_b += b;
        self.sq_a += a * a;
        self.sq_b += b * b;
        self.cross += a * b;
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
    // SIMPLE-ON-PURPOSE: dense pair sums (~48 B per pair), allocated only after the first non-finite record — upgrade when a corpus with non-finite records has too many inputs for that memory.
    /// Pair sums over records holding a non-finite value, allocated lazily.
    /// The input×input part is empty unless `compute_correlations`.
    partial: Option<(Vec<PairSums>, Vec<PairSums>)>,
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
        }
    }

    pub(crate) fn push(&mut self, inputs: &[f32], outputs: &[f32]) {
        let n_in = self.n_in;
        let n_out = self.n_out;
        if inputs.iter().chain(outputs).all(|v| v.is_finite()) {
            self.finite_records += 1;
            for (i, &v) in inputs.iter().enumerate() {
                let vf = f64::from(v);
                self.in_sum[i] += vf;
                self.in_sq[i] += vf * vf;
            }
            for (j, &v) in outputs.iter().enumerate() {
                let vf = f64::from(v);
                self.out_sum[j] += vf;
                self.out_sq[j] += vf * vf;
            }
            for (i, &xi) in inputs.iter().enumerate() {
                let vi = f64::from(xi);
                if self.compute_correlations {
                    for (j, &xj) in inputs.iter().enumerate().skip(i) {
                        self.in_cross[i * n_in + j] += vi * f64::from(xj);
                    }
                }
                for (j, &yj) in outputs.iter().enumerate() {
                    self.in_out_cross[i * n_out + j] += vi * f64::from(yj);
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
        for (i, &xi) in inputs.iter().enumerate() {
            if !xi.is_finite() {
                continue;
            }
            let vi = f64::from(xi);
            if compute {
                for (j, &xj) in inputs.iter().enumerate().skip(i) {
                    if xj.is_finite() {
                        in_pairs[i * n_in + j].add(vi, f64::from(xj));
                    }
                }
            }
            for (j, &yj) in outputs.iter().enumerate() {
                if yj.is_finite() {
                    in_out_pairs[i * n_out + j].add(vi, f64::from(yj));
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
        None => columns,
        Some(p) => PairSums {
            count: columns.count + p.count,
            sum_a: columns.sum_a + p.sum_a,
            sum_b: columns.sum_b + p.sum_b,
            sq_a: columns.sq_a + p.sq_a,
            sq_b: columns.sq_b + p.sq_b,
            cross: columns.cross + p.cross,
        },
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
    let denom = (va * vb).sqrt();
    if denom <= f64::EPSILON {
        0.0
    } else {
        (cov / denom).clamp(-1.0, 1.0)
    }
}
