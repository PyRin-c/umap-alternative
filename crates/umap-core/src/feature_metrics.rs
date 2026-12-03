//! Configurable real-valued feature metrics and their exhaustive search.

use crate::neighbors::{Neighbor, sort_closest_neighbors};
use crate::transform::QueryTieRanking;

/// A feature distance with its parameter buffers borrowed from the caller.
#[derive(Clone, Copy, Debug)]
pub enum FeatureMetric<'a> {
    /// Lp distance with exponent p.
    Minkowski(f64),
    /// Weighted Lp distance with exponent p and one weight per feature.
    WeightedMinkowski(f64, &'a [f64]),
    /// Euclidean distance scaled by per-feature variances.
    StandardizedEuclidean(&'a [f64]),
    /// Mahalanobis distance with a row-major inverse covariance matrix.
    Mahalanobis(&'a [f64]),
    /// Great-circle angular distance for latitude and longitude in radians.
    Haversine,
    /// Hyperbolic distance in the Poincaré ball.
    Poincare,
    /// Hellinger distance between normalized nonnegative feature rows.
    Hellinger,
    /// Hellinger distance between the softmax distributions of the rows.
    SoftmaxHellinger,
    /// Symmetric KL divergence between smoothed feature distributions.
    SymmetricKl(f64),
}

impl FeatureMetric<'_> {
    /// Check that the metric parameters apply to vectors of the given width.
    pub fn validate(self, width: usize) -> Result<(), &'static str> {
        match self {
            Self::Minkowski(p) | Self::WeightedMinkowski(p, _) if !(p.is_finite() && p > 0.0) => {
                Err("Minkowski p must be finite and positive")
            }
            Self::WeightedMinkowski(_, weights)
                if weights.len() != width || weights.iter().any(|w| !w.is_finite() || *w < 0.0) =>
            {
                Err("w must contain one finite nonnegative weight per feature")
            }
            Self::StandardizedEuclidean(variance)
                if variance.len() != width
                    || variance.iter().any(|v| !v.is_finite() || *v <= 0.0) =>
            {
                Err("sigma must contain one finite positive variance per feature")
            }
            Self::Mahalanobis(vinv)
                if width.checked_mul(width) != Some(vinv.len())
                    || vinv.iter().any(|value| !value.is_finite()) =>
            {
                Err("vinv must be a finite square matrix matching the feature width")
            }
            Self::Haversine if width != 2 => Err("Haversine requires latitude and longitude"),
            Self::SymmetricKl(z) if !(z.is_finite() && z > 0.0) => {
                Err("symmetric KL smoothing z must be finite and positive")
            }
            _ => Ok(()),
        }
    }

    /// Measure the distance between two finite, equally sized feature rows.
    pub fn distance(self, left: &[f64], right: &[f64]) -> Result<f64, &'static str> {
        if left.len() != right.len() || left.is_empty() {
            return Err("distance requires equal positive feature widths");
        }
        self.validate(left.len())?;
        if !left.iter().chain(right).all(|value| value.is_finite()) {
            return Err("metric inputs must be finite");
        }
        let distance = self.distance_unchecked(left, right);
        if distance.is_nan() {
            return Err("distance is undefined for the given features");
        }
        Ok(distance)
    }

    fn distance_unchecked(self, left: &[f64], right: &[f64]) -> f64 {
        let differences = left.iter().zip(right).map(|(a, b)| a - b);
        match self {
            Self::Minkowski(p) => differences
                .map(|d| d.abs().powf(p))
                .sum::<f64>()
                .powf(1.0 / p),
            Self::WeightedMinkowski(p, weights) => differences
                .zip(weights)
                .map(|(d, w)| w * d.abs().powf(p))
                .sum::<f64>()
                .powf(1.0 / p),
            Self::StandardizedEuclidean(variance) => differences
                .zip(variance)
                .map(|(d, v)| d * d / v)
                .sum::<f64>()
                .sqrt(),
            Self::Mahalanobis(vinv) => {
                let diff: Vec<_> = differences.collect();
                vinv.chunks_exact(diff.len())
                    .zip(&diff)
                    .map(|(row, d)| {
                        d * row
                            .iter()
                            .zip(&diff)
                            .map(|(v, other)| v * other)
                            .sum::<f64>()
                    })
                    .sum::<f64>()
                    .sqrt()
            }
            Self::Haversine => {
                let latitude = ((left[0] - right[0]) * 0.5).sin();
                let longitude = ((left[1] - right[1]) * 0.5).sin();
                let chord =
                    latitude * latitude + left[0].cos() * right[0].cos() * longitude * longitude;
                2.0 * chord.clamp(0.0, 1.0).sqrt().asin()
            }
            Self::Poincare => {
                let a = 1.0 - left.iter().map(|value| value * value).sum::<f64>();
                let b = 1.0 - right.iter().map(|value| value * value).sum::<f64>();
                if a <= 0.0 || b <= 0.0 {
                    return f64::NAN;
                }
                let squared = differences.map(|d| d * d).sum::<f64>();
                (1.0 + 2.0 * squared / (a * b)).acosh()
            }
            Self::Hellinger => hellinger(left.iter().copied(), right.iter().copied()),
            Self::SoftmaxHellinger => {
                let left_max = left.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let right_max = right.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                hellinger(
                    left.iter().map(|value| (value - left_max).exp()),
                    right.iter().map(|value| (value - right_max).exp()),
                )
            }
            Self::SymmetricKl(z) => {
                if left.iter().chain(right).any(|value| *value < 0.0) {
                    return f64::NAN;
                }
                let a_total = left.iter().map(|a| a + z).sum::<f64>();
                let b_total = right.iter().map(|b| b + z).sum::<f64>();
                let divergence = left
                    .iter()
                    .zip(right)
                    .map(|(a, b)| {
                        let p = (a + z) / a_total;
                        let q = (b + z) / b_total;
                        (p - q) * (p.ln() - q.ln())
                    })
                    .sum::<f64>();
                0.5 * divergence
            }
        }
    }
}

/// How umap-learn 0.6's Numba metric is called: with `float32` rows, the
/// operations between row elements round to `float32`, and an integer
/// exponent is applied by repeated squaring instead of `pow`.
#[derive(Clone, Copy, Debug, Default)]
pub struct NumbaCall {
    /// Both rows are `float32`.
    pub single: bool,
    /// The Minkowski exponent is a Python integer.
    pub integer_exponent: bool,
    /// The function runs inlined in umap-learn's fastmath wrapper for its
    /// special metrics (`pairwise_special_metric`), which vectorizes the
    /// Hellinger and Poincaré sums of `float64` rows.
    pub wrapped: bool,
}

impl NumbaCall {
    fn round(self, value: f64) -> f64 {
        if self.single {
            value as f32 as f64
        } else {
            value
        }
    }

    /// `base ** exponent` for an integer exponent, by squaring in the row precision.
    fn integer_power(self, base: f64, exponent: i64) -> f64 {
        let mut result = 1.0;
        let mut factor = self.round(base);
        let mut remaining = exponent.unsigned_abs();
        while remaining != 0 {
            if remaining & 1 == 1 {
                result = self.round(result * factor);
            }
            remaining >>= 1;
            factor = self.round(factor * factor);
        }
        if exponent < 0 {
            self.round(1.0 / result)
        } else {
            result
        }
    }

    /// `value ** p` as the metric computes it for a row element.
    fn power(self, value: f64, p: f64) -> f64 {
        if self.integer_exponent {
            self.integer_power(value, p as i64)
        } else {
            value.powf(p)
        }
    }

    fn cos(self, value: f64) -> f64 {
        if self.single {
            f64::from((value as f32).cos())
        } else {
            value.cos()
        }
    }

    fn exp(self, value: f64) -> f64 {
        if self.single {
            f64::from((value as f32).exp())
        } else {
            value.exp()
        }
    }

    fn sqrt(self, value: f64) -> f64 {
        self.round(value.sqrt())
    }
}

impl FeatureMetric<'_> {
    /// [`Self::distance`] with the element types and summation order of
    /// umap-learn 0.6's Numba function for the same metric.
    pub fn distance_numba(
        self,
        left: &[f64],
        right: &[f64],
        call: NumbaCall,
    ) -> Result<f64, &'static str> {
        if left.len() != right.len() || left.is_empty() {
            return Err("distance requires equal positive feature widths");
        }
        self.validate(left.len())?;
        if !left.iter().chain(right).all(|value| value.is_finite()) {
            return Err("metric inputs must be finite");
        }
        let distance = self.distance_numba_unchecked(left, right, call);
        if distance.is_nan() {
            return Err("distance is undefined for the given features");
        }
        Ok(distance)
    }

    fn distance_numba_unchecked(self, left: &[f64], right: &[f64], call: NumbaCall) -> f64 {
        // Differences of two row elements keep the row precision.
        let difference = |i: usize| call.round(left[i] - right[i]);
        let n = left.len();
        match self {
            Self::Minkowski(p) => {
                let mut result = 0.0;
                for i in 0..n {
                    result += call.power(difference(i).abs(), p);
                }
                result.powf(1.0 / p)
            }
            Self::WeightedMinkowski(p, weights) => {
                let mut result = 0.0;
                for (i, weight) in weights.iter().enumerate().take(n) {
                    result += weight * call.power(difference(i).abs(), p);
                }
                result.powf(1.0 / p)
            }
            Self::StandardizedEuclidean(variance) => {
                let mut result = 0.0;
                for (i, sigma) in variance.iter().enumerate().take(n) {
                    result += call.integer_power(difference(i), 2) / sigma;
                }
                result.sqrt()
            }
            Self::Mahalanobis(vinv) => {
                // The reference stores the differences in a float32 buffer.
                let diff: Vec<f64> = (0..n).map(|i| difference(i) as f32 as f64).collect();
                let mut result = 0.0;
                for (i, row) in vinv.chunks_exact(n).enumerate() {
                    let mut tmp = 0.0;
                    for (v, d) in row.iter().zip(&diff) {
                        tmp += v * d;
                    }
                    result += tmp * diff[i];
                }
                result.sqrt()
            }
            Self::Haversine => {
                let sin_lat = (0.5 * difference(0)).sin();
                let sin_long = (0.5 * difference(1)).sin();
                let cosines = call.round(call.cos(left[0]) * call.cos(right[0]));
                let result = (sin_lat * sin_lat + cosines * (sin_long * sin_long)).sqrt();
                2.0 * result.asin()
            }
            Self::Poincare => {
                // NumPy sums inside Numba run in order in the row precision.
                let mut u_norm = 0.0;
                let mut v_norm = 0.0;
                let mut squared = 0.0;
                if call.wrapped {
                    let terms = |f: &dyn Fn(usize) -> f64| (0..n).map(f).collect::<Vec<_>>();
                    u_norm = lane_sum(&terms(&|i| left[i] * left[i]), 4, true);
                    v_norm = lane_sum(&terms(&|i| right[i] * right[i]), 4, true);
                    squared = lane_sum(
                        &terms(&|i| {
                            let d = left[i] - right[i];
                            d * d
                        }),
                        4,
                        true,
                    );
                } else {
                    for i in 0..n {
                        u_norm = call.round(u_norm + call.round(left[i] * left[i]));
                        v_norm = call.round(v_norm + call.round(right[i] * right[i]));
                        let d = difference(i);
                        squared = call.round(squared + call.round(d * d));
                    }
                }
                if 1.0 - u_norm <= 0.0 || 1.0 - v_norm <= 0.0 {
                    // Outside the ball the reference divides by zero or
                    // takes the inverse cosine of a value below one.
                    return f64::NAN;
                }
                c_acosh(1.0 + 2.0 * (squared / ((1.0 - u_norm) * (1.0 - v_norm))))
            }
            Self::Hellinger => numba_hellinger(left, right, call),
            Self::SoftmaxHellinger => {
                let p = numba_softmax(left, call);
                let q = numba_softmax(right, call);
                numba_hellinger(&p, &q, NumbaCall::default())
            }
            Self::SymmetricKl(z) => {
                // The fastmath kernel sums the smoothed rows in AVX2 lanes,
                // multiplies by the totals' reciprocals and fuses each term.
                let x_scale = 1.0 / smoothed_total(left, z);
                let y_scale = 1.0 / smoothed_total(right, z);
                let (mut kl1, mut kl2) = (0.0_f64, 0.0_f64);
                for i in 0..n {
                    let p = (left[i] + z) * x_scale;
                    let q = (right[i] + z) * y_scale;
                    kl1 = p.mul_add((p / q).ln(), kl1);
                    kl2 = q.mul_add((q / p).ln(), kl2);
                }
                (kl2 + kl1) * 0.5
            }
        }
    }
}

/// `sum(values + z)` as umap-learn's fastmath symmetric KL kernel reduces it:
/// each lane adds `z` before the element, in 16-element blocks of four 4-lane
/// accumulators, then a 4-lane remainder seeded with the sum, then one at a time.
fn smoothed_total(values: &[f64], z: f64) -> f64 {
    let n = values.len();
    let step = |sum: f64, i: usize| (sum + z) + values[i];
    let reduce = |lanes: [f64; 4]| (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    let mut i = 0;
    let mut sum = 0.0;
    if n >= 16 {
        let mut blocks = [[0.0_f64; 4]; 4];
        while i + 16 <= n {
            for (j, block) in blocks.iter_mut().enumerate() {
                for (lane, value) in block.iter_mut().enumerate() {
                    *value = step(*value, i + 4 * j + lane);
                }
            }
            i += 16;
        }
        sum = reduce(std::array::from_fn(|lane| {
            (blocks[2][lane] + blocks[3][lane]) + (blocks[0][lane] + blocks[1][lane])
        }));
    }
    if n >= 4 && n - i >= 4 {
        let mut lanes = [sum, 0.0, 0.0, 0.0];
        while i + 4 <= n {
            for (lane, value) in lanes.iter_mut().enumerate() {
                *value = step(*value, i + lane);
            }
            i += 4;
        }
        sum = reduce(lanes);
    }
    while i < n {
        sum = step(sum, i);
        i += 1;
    }
    sum
}

unsafe extern "C" {
    /// The C runtime's inverse hyperbolic cosine, which Numba's `np.arccosh` calls.
    #[link_name = "acosh"]
    fn libm_acosh(value: f64) -> f64;
}

fn c_acosh(value: f64) -> f64 {
    // SAFETY: `acosh` is a pure function of one double in the C runtime.
    unsafe { libm_acosh(value) }
}

/// A sum reduced in AVX2 lanes: blocks of `accumulators` 4-lane vectors,
/// then (when `epilogue`) one 4-lane vector seeded with the sum, then one
/// element at a time.
fn lane_sum(values: &[f64], accumulators: usize, epilogue: bool) -> f64 {
    let n = values.len();
    let block = 4 * accumulators;
    let reduce = |lanes: [f64; 4]| (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    let mut i = 0;
    let mut sum = 0.0;
    if n >= block {
        let mut acc = vec![[0.0_f64; 4]; accumulators];
        while i + block <= n {
            for (j, vector) in acc.iter_mut().enumerate() {
                for (lane, value) in vector.iter_mut().enumerate() {
                    *value += values[i + 4 * j + lane];
                }
            }
            i += block;
        }
        let combined: [f64; 4] = std::array::from_fn(|lane| match accumulators {
            1 => acc[0][lane],
            2 => acc[1][lane] + acc[0][lane],
            _ => (acc[2][lane] + acc[3][lane]) + (acc[0][lane] + acc[1][lane]),
        });
        sum = reduce(combined);
    }
    if epilogue && n - i >= 4 {
        let mut lanes = [sum, 0.0, 0.0, 0.0];
        while i + 4 <= n {
            for (lane, value) in lanes.iter_mut().enumerate() {
                *value += values[i + lane];
            }
            i += 4;
        }
        sum = reduce(lanes);
    }
    for value in &values[i..] {
        sum += value;
    }
    sum
}

fn numba_hellinger(left: &[f64], right: &[f64], call: NumbaCall) -> f64 {
    let (mut result, mut left_total, mut right_total) = (0.0_f64, 0.0_f64, 0.0_f64);
    if left.iter().chain(right).any(|&value| value < 0.0) {
        return f64::NAN;
    }
    if call.wrapped {
        let roots: Vec<f64> = left
            .iter()
            .zip(right)
            .map(|(a, b)| (a * b).sqrt())
            .collect();
        let profile = crate::cpu_profile::cpu_profile();
        if matches!(
            profile,
            crate::cpu_profile::CpuProfile::Generic | crate::cpu_profile::CpuProfile::AvxNoFma
        ) {
            // Baseline x86-64 and AVX without FMA sum in 2-lane pairs (blocks of four).
            let narrow =
                |values: &[f64]| crate::cpu_profile::narrow_f64_sum(values.len(), |i| values[i]);
            result = narrow(&roots);
            left_total = narrow(left);
            right_total = narrow(right);
        } else {
            result = lane_sum(&roots, 2, false);
            left_total = lane_sum(left, 2, false);
            right_total = lane_sum(right, 2, false);
        }
    } else {
        for (&a, &b) in left.iter().zip(right) {
            result += call.sqrt(call.round(a * b));
            left_total += a;
            right_total += b;
        }
    }
    if left_total == 0.0 && right_total == 0.0 {
        0.0
    } else if left_total == 0.0 || right_total == 0.0 {
        1.0
    } else {
        let denominator = (left_total * right_total).sqrt();
        if result > denominator {
            0.0
        } else {
            (1.0 - result / denominator).sqrt()
        }
    }
}

fn numba_softmax(values: &[f64], call: NumbaCall) -> Vec<f64> {
    let maximum = values[1..]
        .iter()
        .fold(values[0], |m, &v| if v > m { v } else { m });
    let mut out: Vec<f64> = values
        .iter()
        .map(|&v| call.exp(call.round(v - maximum)))
        .collect();
    let total: f64 = out.iter().fold(0.0, |sum, &v| sum + v);
    if total == 0.0 {
        out.fill(1.0 / values.len() as f64);
    } else {
        let inverse = 1.0 / total;
        for value in &mut out {
            *value *= inverse;
        }
    }
    out
}

fn hellinger(left: impl Iterator<Item = f64>, right: impl Iterator<Item = f64>) -> f64 {
    let (mut left_total, mut right_total, mut overlap) = (0.0, 0.0, 0.0);
    for (a, b) in left.zip(right) {
        if a < 0.0 || b < 0.0 {
            return f64::NAN;
        }
        left_total += a;
        right_total += b;
        let product = a * b;
        overlap += if product.is_normal() {
            product.sqrt()
        } else {
            a.sqrt() * b.sqrt()
        };
    }
    match (left_total == 0.0, right_total == 0.0) {
        (true, true) => 0.0,
        (true, false) | (false, true) => 1.0,
        (false, false) => {
            let product = left_total * right_total;
            let scale = if product.is_normal() {
                product.sqrt()
            } else {
                left_total.sqrt() * right_total.sqrt()
            };
            (1.0 - overlap / scale).max(0.0).sqrt()
        }
    }
}

/// Compact, row-major neighbor search result.
#[derive(Debug)]
pub struct RankedFeatureRows {
    /// Candidate column indices, with -1 for cut entries.
    pub columns: Vec<i32>,
    /// Candidate distances, with infinity for cut entries.
    pub distances: Vec<f32>,
    /// Count of distances discarded by the cutoff, including unselected distances.
    pub removed: usize,
}

/// Rank features using a reusable candidate buffer and retaining only k entries per row.
///
/// With no query matrix, each row ranks the training set and places itself first
/// before applying the cutoff. Otherwise every query ranks the training set.
pub fn rank_feature_rows(
    metric: FeatureMetric<'_>,
    training: &[f64],
    queries: Option<&[f64]>,
    width: usize,
    k: usize,
    cutoff: f64,
) -> Result<RankedFeatureRows, &'static str> {
    rank_feature_rows_with_tie_ranking(
        metric,
        NumbaCall::default(),
        training,
        queries,
        width,
        k,
        cutoff,
        None::<fn(&[f32], usize) -> Vec<usize>>,
    )
}

/// Rank feature rows, optionally resolving held-out distance ties with a caller's ordering.
///
/// The callback receives distances in training-column order and returns the closest
/// k columns in the desired order. Training ranks retain deterministic index ordering.
#[allow(clippy::too_many_arguments)]
pub fn rank_feature_rows_with_tie_ranking(
    metric: FeatureMetric<'_>,
    call: NumbaCall,
    training: &[f64],
    queries: Option<&[f64]>,
    width: usize,
    k: usize,
    cutoff: f64,
    mut rank_ties: Option<impl FnMut(&[f32], usize) -> Vec<usize>>,
) -> Result<RankedFeatureRows, &'static str> {
    if width == 0 || !training.len().is_multiple_of(width) {
        return Err("invalid training feature shape");
    }
    let n_training = training.len() / width;
    if k == 0 || k > n_training || n_training > i32::MAX as usize {
        return Err("neighbor count or training row count is out of range");
    }
    if cutoff.is_nan() || cutoff < 0.0 {
        return Err("disconnection distance must be nonnegative");
    }
    let training_rows = queries.is_none();
    let queries = queries.unwrap_or(training);
    if !queries.len().is_multiple_of(width) {
        return Err("invalid query feature shape");
    }
    metric.validate(width)?;
    if !training
        .iter()
        .chain(queries)
        .all(|value| value.is_finite())
    {
        return Err("metric inputs must be finite");
    }
    let capacity = (queries.len() / width)
        .checked_mul(k)
        .ok_or("neighbor result is too large")?;
    let mut result = RankedFeatureRows {
        columns: Vec::with_capacity(capacity),
        distances: Vec::with_capacity(capacity),
        removed: 0,
    };
    let mut candidates = Vec::with_capacity(n_training);
    let mut tie_ranking = QueryTieRanking::default();
    for (row, query) in queries.chunks_exact(width).enumerate() {
        candidates.clear();
        for (index, other) in training.chunks_exact(width).enumerate() {
            if training_rows && index == row {
                continue;
            }
            let distance = metric.distance_numba_unchecked(query, other, call);
            if distance.is_nan() {
                return Err("distance is undefined for the given features");
            }
            let cut = distance >= cutoff || (distance as f32).is_infinite();
            result.removed += usize::from(cut);
            candidates.push(Neighbor {
                index,
                distance: if cut { f32::INFINITY } else { distance as f32 },
            });
        }
        let k = if training_rows {
            let cut = 0.0 >= cutoff;
            result.removed += usize::from(cut);
            result.columns.push(if cut { -1 } else { row as i32 });
            result.distances.push(if cut { f32::INFINITY } else { 0.0 });
            k - 1
        } else {
            k
        };
        let neighbors = if !training_rows && let Some(rank_ties) = rank_ties.as_mut() {
            tie_ranking
                .select(row, &mut candidates, k, true, rank_ties)
                .map_err(|_| "invalid configured feature tie ranking")?;
            &candidates[..k]
        } else {
            sort_closest_neighbors(&mut candidates, k)
        };
        for neighbor in neighbors {
            result.columns.push(if neighbor.distance.is_infinite() {
                -1
            } else {
                neighbor.index as i32
            });
            result.distances.push(neighbor.distance);
        }
    }
    Ok(result)
}
