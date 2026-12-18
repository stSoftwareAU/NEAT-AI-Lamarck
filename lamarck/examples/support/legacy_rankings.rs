//! Pre-change ranking code, kept verbatim for issue #342's differential tests
//! and benchmark. The `candidate_*` functions are partial-selection rewrites
//! measured against it; neither is used in production except
//! `pick_influential`, which now lives in `weight_bench::objective`.

#![allow(dead_code)]

/// Verbatim pre-#342 body of `weight_bench::objective::pick_influential`.
pub fn legacy_pick_influential(changes: &[f64], d: usize) -> Vec<usize> {
    let mut scored: Vec<(usize, f64)> = changes.iter().copied().enumerate().collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut picked: Vec<usize> = scored.iter().take(d).map(|s| s.0).collect();
    picked.sort_unstable();
    picked
}

/// Verbatim CMA-ES ranking: a stable sort by loss, so equal losses keep draw
/// order. `mu` is unused; the caller reads `sampled[..mu]`.
pub fn legacy_top_mu(sampled: &mut [(f64, Vec<f64>)], _mu: usize) {
    sampled.sort_by(|a, b| a.0.total_cmp(&b.0));
}

/// Partial selection for CMA-ES: afterwards `sampled[..mu]` is bit-identical to
/// the legacy prefix. The tail order is arbitrary.
pub fn candidate_top_mu(sampled: &mut [(f64, Vec<f64>)], mu: usize) {
    let len = sampled.len();
    let mu = mu.min(len);
    if mu == 0 {
        return;
    }
    // Rank by (loss, original index): the same order as the stable sort.
    let mut order: Vec<usize> = (0..len).collect();
    {
        let losses: &[(f64, Vec<f64>)] = &*sampled;
        let cmp = |a: &usize, b: &usize| losses[*a].0.total_cmp(&losses[*b].0).then(a.cmp(b));
        if mu < len {
            order.select_nth_unstable_by(mu - 1, cmp);
        }
        order[..mu].sort_unstable_by(cmp);
    }
    // Move each chosen element to the front, in rank order, by swapping.
    // `orig[p]` is the original index now at position `p`; `pos[o]` is where
    // original `o` now sits.
    let mut orig: Vec<usize> = (0..len).collect();
    let mut pos: Vec<usize> = (0..len).collect();
    for (i, &target) in order[..mu].iter().enumerate() {
        let p = pos[target];
        if p != i {
            sampled.swap(i, p);
            let displaced = orig[i];
            orig[i] = target;
            orig[p] = displaced;
            pos[target] = i;
            pos[displaced] = p;
        }
    }
}

/// Verbatim pre-#342 body of `strategy_allocation::reserved_slots`.
pub fn legacy_reserved_slots(trials: &[f64], budget: usize, floor: f64) -> Vec<usize> {
    let arms = trials.len();
    if arms == 0 {
        return Vec::new();
    }
    if !floor.is_finite() || floor <= 0.0 {
        return vec![0; arms];
    }
    let total = ((floor.min(1.0) * budget as f64).round() as usize).min(budget);
    let mut reserve = vec![total / arms; arms];
    let mut coldest: Vec<usize> = (0..arms).collect();
    coldest.sort_by(|a, b| trials[*a].total_cmp(&trials[*b]).then_with(|| a.cmp(b)));
    for index in coldest.into_iter().take(total % arms) {
        reserve[index] += 1;
    }
    reserve
}

/// Partial selection for the coldest remainder: only the `k = total % arms`
/// coldest arms are needed, so select rather than sort.
pub fn candidate_reserved_slots(trials: &[f64], budget: usize, floor: f64) -> Vec<usize> {
    let arms = trials.len();
    if arms == 0 {
        return Vec::new();
    }
    if !floor.is_finite() || floor <= 0.0 {
        return vec![0; arms];
    }
    let total = ((floor.min(1.0) * budget as f64).round() as usize).min(budget);
    let mut reserve = vec![total / arms; arms];
    let k = total % arms;
    if k > 0 {
        let mut coldest: Vec<usize> = (0..arms).collect();
        coldest.select_nth_unstable_by(k - 1, |a, b| {
            trials[*a].total_cmp(&trials[*b]).then_with(|| a.cmp(b))
        });
        for &index in &coldest[..k] {
            reserve[index] += 1;
        }
    }
    reserve
}
