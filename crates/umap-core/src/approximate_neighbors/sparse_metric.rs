//! PyNNDescent 0.7.0's sparse distances (`pynndescent.sparse`) as Numba
//! compiles them with `fastmath=True` on AVX2 and FMA.
//!
//! Rows are sorted CSR slices. The merges over the shared support run in
//! column order; a reduction over one row's remaining entries vectorizes.
//! Baseline x86-64 and AVX without FMA round the products separately and
//! group the sums differently (see [`crate::cpu_profile`]).

use super::ReferenceMulAdd;
use crate::cpu_profile::{CpuProfile, cpu_profile};

/// One CSR row: sorted column indices and their values.
pub(crate) type SparseRow<'a> = (&'a [usize], &'a [f32]);

/// CSR training rows with sorted column indices.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SparseRows<'a> {
    pub(crate) indptr: &'a [usize],
    pub(crate) indices: &'a [usize],
    pub(crate) data: &'a [f32],
    pub(crate) n_rows: usize,
    pub(crate) n_features: usize,
}

impl<'a> SparseRows<'a> {
    #[inline]
    pub(crate) fn row(&self, row: usize) -> SparseRow<'a> {
        let span = self.indptr[row]..self.indptr[row + 1];
        (&self.indices[span.clone()], &self.data[span])
    }
}

/// A metric of PyNNDescent's sparse search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SparseMetric {
    /// Squared Euclidean search distance; the reported distance is its root.
    Euclidean,
    /// `log2(|x| |y| / x.y)`; the reported distance is `1 - 2^-d`.
    Cosine,
    Manhattan,
    Chebyshev,
    Canberra,
    BrayCurtis,
    /// Nonzero entries of `x - y` over the feature count.
    Hamming {
        n_features: usize,
    },
    /// `-log2(shared / union)` of the stored supports; the reported
    /// distance is `1 - 2^-d`.
    Jaccard,
    Dice,
    Matching {
        n_features: usize,
    },
    Kulsinski {
        n_features: usize,
    },
    /// Rogers-Tanimoto, equal to Sokal-Michener.
    RogersTanimoto {
        n_features: usize,
    },
    RussellRao {
        n_features: usize,
    },
    SokalSneath,
}

impl SparseMetric {
    /// Parse a metric name; the support metrics that divide by the feature
    /// count take `n_features`, as PyNNDescent passes it.
    pub fn parse(name: &str, n_features: usize) -> Option<Self> {
        Some(match name {
            "euclidean" | "l2" => Self::Euclidean,
            "cosine" => Self::Cosine,
            "manhattan" | "l1" | "taxicab" | "cityblock" => Self::Manhattan,
            "chebyshev" | "linfinity" | "linfty" | "linf" => Self::Chebyshev,
            "canberra" => Self::Canberra,
            "braycurtis" => Self::BrayCurtis,
            "hamming" => Self::Hamming { n_features },
            "jaccard" => Self::Jaccard,
            "dice" => Self::Dice,
            "matching" => Self::Matching { n_features },
            "kulsinski" => Self::Kulsinski { n_features },
            "rogerstanimoto" | "sokalmichener" => Self::RogersTanimoto { n_features },
            "russellrao" => Self::RussellRao { n_features },
            "sokalsneath" => Self::SokalSneath,
            _ => return None,
        })
    }

    /// PyNNDescent's angular-tree metrics.
    pub fn is_angular(self) -> bool {
        matches!(
            self,
            Self::Cosine | Self::Jaccard | Self::Dice | Self::Hamming { .. }
        )
    }

    /// The distance function's return value (float32 for Euclidean and
    /// cosine, float64 for the others).
    pub(crate) fn raw_distance(self, x: SparseRow<'_>, y: SparseRow<'_>) -> f64 {
        match self {
            Self::Euclidean => f64::from(merge_squared_difference(x, y)),
            Self::Cosine => {
                let dot = merge_dot(x, y);
                let (x_norm, y_norm) = (sparse_norm(x.1), sparse_norm(y.1));
                f64::from(if x_norm == 0.0 && y_norm == 0.0 {
                    0.0
                } else if x_norm == 0.0 || y_norm == 0.0 || dot <= 0.0 {
                    f32::MAX
                } else {
                    ((x_norm * y_norm) / dot).log2()
                })
            }
            Self::Manhattan => merge_absolute_difference(x, y, |sum, value| sum + f64::from(value)),
            Self::Chebyshev => {
                merge_absolute_difference(x, y, |sum, value| sum.max(f64::from(value)))
            }
            Self::Canberra => merge_union(x, y).fold(0.0_f64, |sum, (a, b)| {
                // No fastmath: a float32 quotient through a float64 reciprocal.
                let denominator = a.abs() + b.abs();
                let numerator = (a - b).abs();
                if denominator != 0.0 && numerator != 0.0 {
                    sum + f64::from(numerator * (1.0 / f64::from(denominator)) as f32)
                } else {
                    sum
                }
            }),
            Self::BrayCurtis => {
                let (numerator, denominator) = merge_union(x, y)
                    .fold((0.0_f32, 0.0_f32), |(n, d), (a, b)| {
                        (n + (a - b).abs(), d + (a + b).abs())
                    });
                if denominator == 0.0 {
                    0.0
                } else {
                    f64::from((f64::from(numerator) / f64::from(denominator)) as f32)
                }
            }
            Self::Hamming { n_features } => {
                let unequal = merge_union(x, y).filter(|(a, b)| a + -b != 0.0).count();
                unequal as f64 / n_features as f64
            }
            Self::Jaccard => {
                let shared = intersection_size(x.0, y.0);
                let union = x.0.len() + y.0.len() - shared;
                f64::from(if union == 0 {
                    0.0
                } else if shared == 0 {
                    f32::MAX
                } else {
                    (-(shared as f64 / union as f64).log2()) as f32
                })
            }
            Self::Dice | Self::SokalSneath => {
                let shared = intersection_size(x.0, y.0);
                let unequal = (x.0.len() + y.0.len() - 2 * shared) as f64;
                let weight = if self == Self::Dice { 2.0 } else { 0.5 };
                if unequal == 0.0 {
                    0.0
                } else {
                    unequal / (weight * shared as f64 + unequal)
                }
            }
            Self::Matching { n_features } => {
                let shared = intersection_size(x.0, y.0);
                (x.0.len() + y.0.len() - 2 * shared) as f64 / n_features as f64
            }
            Self::Kulsinski { n_features } => {
                let shared = intersection_size(x.0, y.0);
                let unequal = x.0.len() + y.0.len() - 2 * shared;
                if unequal == 0 {
                    0.0
                } else {
                    (unequal as f64 - shared as f64 + n_features as f64)
                        / (unequal + n_features) as f64
                }
            }
            Self::RogersTanimoto { n_features } => {
                let shared = intersection_size(x.0, y.0);
                let unequal = (x.0.len() + y.0.len() - 2 * shared) as f64;
                (2.0 * unequal) / (n_features as f64 + unequal)
            }
            Self::RussellRao { n_features } => {
                if x.0 == y.0 {
                    return 0.0;
                }
                let shared = intersection_size(x.0, y.0);
                let support = |values: &[f32]| values.iter().filter(|&&v| v != 0.0).count();
                if shared == support(x.1) && shared == support(y.1) {
                    0.0
                } else {
                    (n_features - shared) as f64 / n_features as f64
                }
            }
        }
    }

    /// The search distance as NN-descent stores it.
    pub(crate) fn distance(self, x: SparseRow<'_>, y: SparseRow<'_>) -> f32 {
        self.raw_distance(x, y) as f32
    }

    /// The search distance during a query. Canberra's terms there are a
    /// float32 quotient instead of a product with a float64 reciprocal.
    pub(crate) fn query_distance(self, x: SparseRow<'_>, y: SparseRow<'_>) -> f32 {
        match self {
            Self::Canberra => merge_union(x, y).fold(0.0_f64, |sum, (a, b)| {
                let denominator = a.abs() + b.abs();
                let numerator = (a - b).abs();
                if denominator != 0.0 && numerator != 0.0 {
                    sum + f64::from(numerator / denominator)
                } else {
                    sum
                }
            }) as f32,
            _ => self.distance(x, y),
        }
    }

    /// The reported distance for a stored search distance.
    pub(crate) fn correct(self, distance: f32) -> f32 {
        match self {
            Self::Euclidean => distance.sqrt(),
            Self::Cosine => {
                let distance = f64::from(distance);
                // `sparse_correct_alternative_cosine`; its `isclose` has an
                // rtol of 1e-5 relative to |d|.
                if distance.abs() <= 1e-7 + 1e-5 * distance.abs() || distance < 0.0 {
                    0.0
                } else {
                    (1.0 - 2.0_f64.powf(-distance)) as f32
                }
            }
            Self::Jaccard => (1.0 - 2.0_f64.powf(-f64::from(distance))) as f32,
            _ => distance,
        }
    }
}

/// The union support in column order as `(x_j, y_j)` pairs (zero where absent).
fn merge_union<'a>(
    (xi, xv): SparseRow<'a>,
    (yi, yv): SparseRow<'a>,
) -> impl Iterator<Item = (f32, f32)> + 'a {
    let (mut i, mut j) = (0, 0);
    std::iter::from_fn(move || {
        if i >= xi.len() && j >= yi.len() {
            return None;
        }
        Some(if j >= yi.len() || (i < xi.len() && xi[i] < yi[j]) {
            i += 1;
            (xv[i - 1], 0.0)
        } else if i >= xi.len() || yi[j] < xi[i] {
            j += 1;
            (0.0, yv[j - 1])
        } else {
            i += 1;
            j += 1;
            (xv[i - 1], yv[j - 1])
        })
    })
}

/// `fast_intersection_size`: shared stored columns of two sorted rows.
fn intersection_size(x: &[usize], y: &[usize]) -> usize {
    let (mut i, mut j, mut shared) = (0, 0, 0);
    while i < x.len() && j < y.len() {
        if x[i] == y[j] {
            shared += 1;
            i += 1;
            j += 1;
        } else if x[i] < y[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    shared
}

/// `utils.norm`: float32 squares summed in float64, returned as float32.
fn sparse_norm(values: &[f32]) -> f32 {
    let n = values.len();
    let term = |i: usize| f64::from(values[i] * values[i]);
    let reduce = |lanes: [f64; 4]| (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    match cpu_profile() {
        CpuProfile::Generic => return crate::cpu_profile::narrow_f64_sum(n, term).sqrt() as f32,
        CpuProfile::AvxNoFma => return avx_norm_squared(n, term, reduce).sqrt() as f32,
        _ => {}
    }
    let mut i = 0;
    let mut sum = 0.0_f64;
    if n >= 16 {
        let mut acc = [[0.0_f64; 4]; 4];
        while i + 16 <= n {
            for (j, vector) in acc.iter_mut().enumerate() {
                for (lane, value) in vector.iter_mut().enumerate() {
                    *value += term(i + 4 * j + lane);
                }
            }
            i += 16;
        }
        sum = reduce(std::array::from_fn(|lane| {
            acc[3][lane] + (acc[2][lane] + (acc[1][lane] + acc[0][lane]))
        }));
    }
    if n - i >= 4 {
        let mut lanes = [sum, 0.0, 0.0, 0.0];
        while i + 4 <= n {
            for (lane, value) in lanes.iter_mut().enumerate() {
                *value += term(i + lane);
            }
            i += 4;
        }
        sum = reduce(lanes);
    }
    for index in i..n {
        sum += term(index);
    }
    sum.sqrt() as f32
}

/// The norm inlined into the sparse cosine as AVX without FMA compiles it:
/// four 4-lane accumulators over blocks of 16 (combined as
/// `(a0 + a1) + (a2 + a3)`), 4-lane blocks seeded with that sum, and a last
/// masked block of the remaining one to three terms (also when there are
/// fewer than four in all).
fn avx_norm_squared(
    n: usize,
    term: impl Fn(usize) -> f64,
    reduce: impl Fn([f64; 4]) -> f64,
) -> f64 {
    let mut i = 0;
    let mut sum = 0.0;
    if n >= 16 {
        let mut acc = [[0.0_f64; 4]; 4];
        while i + 16 <= n {
            for (j, vector) in acc.iter_mut().enumerate() {
                for (lane, value) in vector.iter_mut().enumerate() {
                    *value += term(i + 4 * j + lane);
                }
            }
            i += 16;
        }
        sum = reduce(std::array::from_fn(|lane| {
            (acc[0][lane] + acc[1][lane]) + (acc[2][lane] + acc[3][lane])
        }));
    }
    if n - i >= 4 {
        let mut lanes = [sum, 0.0, 0.0, 0.0];
        while i + 4 <= n {
            for (lane, value) in lanes.iter_mut().enumerate() {
                *value += term(i + lane);
            }
            i += 4;
        }
        sum = reduce(lanes);
    }
    if i < n {
        let mut lanes = [sum, 0.0, 0.0, 0.0];
        for (lane, value) in lanes.iter_mut().enumerate().take(n - i) {
            *value += term(i + lane);
        }
        sum = reduce(lanes);
    }
    sum
}

/// Whether the profile leaves the sparse merges' remaining squares
/// unvectorized (baseline x86-64 and AVX without FMA).
fn scalar_square_tails() -> bool {
    matches!(cpu_profile(), CpuProfile::Generic | CpuProfile::AvxNoFma)
}

/// The remaining squares as those profiles unroll them: the first
/// `len % 4` one at a time, then each group of four as
/// `(t3 + (t0 + sum)) + (t1 + t2)`.
#[inline(always)]
fn grouped_square_tail(values: &[f32], start: f32) -> f32 {
    let (head, groups) = values.split_at(values.len() % 4);
    let sum = head.iter().fold(start, |sum, &value| sum + value * value);
    groups.chunks_exact(4).fold(sum, |sum, group| {
        let [t0, t1, t2, t3] = [0, 1, 2, 3].map(|k| group[k] * group[k]);
        (t3 + (t0 + sum)) + (t1 + t2)
    })
}

super::fused_kernel! {
/// `_merge_sq_diff`: fused squares in column order over the merge, then each
/// row's remaining entries vectorized (two 8-lane accumulators over blocks of
/// 16 seeded with the sum, 4-lane blocks, then one at a time). Without FMA,
/// the squares round before each addition and the remaining entries stay
/// scalar.
fn merge_squared_difference(x: SparseRow<'_>, y: SparseRow<'_>) -> f32 {
    let ((xi, xv), (yi, yv)) = (x, y);
    let (mut i, mut j) = (0, 0);
    let mut sum = 0.0_f32;
    while i < xi.len() && j < yi.len() {
        let value = if xi[i] == yi[j] {
            let value = xv[i] - yv[j];
            i += 1;
            j += 1;
            value
        } else if xi[i] < yi[j] {
            i += 1;
            xv[i - 1]
        } else {
            j += 1;
            yv[j - 1]
        };
        sum = value.ref_mul_add(value, sum);
    }
    if scalar_square_tails() {
        sum = grouped_square_tail(&xv[i..], sum);
        return grouped_square_tail(&yv[j..], sum);
    }
    sum = fused_square_tail(&xv[i..], sum);
    fused_square_tail(&yv[j..], sum)
}
}

fn reduce_4_f32(lanes: [f32; 4]) -> f32 {
    (lanes[0] + lanes[2]) + (lanes[1] + lanes[3])
}

#[inline(always)]
fn fused_square_tail(values: &[f32], start: f32) -> f32 {
    let n = values.len();
    let mut i = 0;
    let mut sum = start;
    if n >= 16 {
        let (mut a, mut b) = ([0.0_f32; 8], [0.0_f32; 8]);
        a[0] = sum;
        while i + 16 <= n {
            for lane in 0..8 {
                let (p, q) = (values[i + lane], values[i + 8 + lane]);
                a[lane] = p.mul_add(p, a[lane]);
                b[lane] = q.mul_add(q, b[lane]);
            }
            i += 16;
        }
        let v: [f32; 8] = std::array::from_fn(|lane| b[lane] + a[lane]);
        sum = reduce_4_f32(std::array::from_fn(|lane| v[lane] + v[lane + 4]));
    }
    if n - i >= 4 {
        let mut lanes = [sum, 0.0, 0.0, 0.0];
        while i + 4 <= n {
            for (lane, value) in lanes.iter_mut().enumerate() {
                let p = values[i + lane];
                *value = p.mul_add(p, *value);
            }
            i += 4;
        }
        sum = reduce_4_f32(lanes);
    }
    for &p in &values[i..] {
        sum = p.mul_add(p, sum);
    }
    sum
}

/// `_merge_dot`: fused products over the shared columns in order.
fn merge_dot((xi, xv): SparseRow<'_>, (yi, yv): SparseRow<'_>) -> f32 {
    let (mut i, mut j) = (0, 0);
    let mut sum = 0.0_f32;
    while i < xi.len() && j < yi.len() {
        if xi[i] == yi[j] {
            sum = xv[i].ref_mul_add(yv[j], sum);
            i += 1;
            j += 1;
        } else if xi[i] < yi[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    sum
}

/// `_merge_abs_diff_reduce`: `|x_j - y_j|` over the union support in column
/// order, reduced in float64.
fn merge_absolute_difference(
    (xi, xv): SparseRow<'_>,
    (yi, yv): SparseRow<'_>,
    reduce: impl Fn(f64, f32) -> f64,
) -> f64 {
    let (mut i, mut j) = (0, 0);
    let mut result = 0.0_f64;
    while i < xi.len() || j < yi.len() {
        let value = if j >= yi.len() || (i < xi.len() && xi[i] < yi[j]) {
            i += 1;
            xv[i - 1].abs()
        } else if i >= xi.len() || yi[j] < xi[i] {
            j += 1;
            yv[j - 1].abs()
        } else {
            i += 1;
            j += 1;
            (xv[i - 1] - yv[j - 1]).abs()
        };
        result = reduce(result, value);
    }
    result
}
