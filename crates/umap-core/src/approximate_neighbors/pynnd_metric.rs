//! PyNNDescent 0.7.0's dense distances for the metrics it searches without
//! a batched kernel, as Numba compiles them (`fastmath=True`) on AVX2 and FMA.
//!
//! Each function returns the search distance that NN-descent stores, which
//! for Hellinger and Jaccard is PyNNDescent's "alternative" distance; the
//! reported distance is [`PynndMetric::correct`] of it. Sums of float32 terms
//! accumulate in float64 or float32 lanes in the orders the vectorized loops
//! use. Baseline x86-64 (no AVX) narrows those lanes and leaves Canberra
//! unvectorized; AVX without FMA keeps the AVX2 orders but does not fuse the
//! Canberra quotient. CPUs tuned for slow vector square roots (Sandy Bridge to
//! Broadwell) estimate Hellinger's vectorized roots.

use crate::cpu_profile::{CpuProfile, cpu_profile, narrow_f64_sum, narrow_reduction};

/// A metric searched through PyNNDescent's generic (unbatched) path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PynndMetric {
    Manhattan,
    Chebyshev,
    /// Minkowski with exponent `p`. An integer exponent (a Python `int`)
    /// raises each float32 term by repeated squaring; a float exponent calls
    /// `pow` in float64.
    Minkowski {
        p: f64,
        integer: bool,
    },
    Canberra,
    BrayCurtis,
    Hamming,
    Jaccard,
    Dice,
    RussellRao,
    SokalSneath,
    Hellinger,
    Matching,
    RogersTanimoto,
    Yule,
    Kulsinski,
    /// One minus the Pearson correlation (PyNNDescent has no alternative
    /// distance for it).
    Correlation,
}

impl PynndMetric {
    /// Parse a metric name with its Minkowski exponent.
    pub fn parse(name: &str, p: Option<(f64, bool)>) -> Option<Self> {
        Some(match name {
            "manhattan" | "l1" | "taxicab" => Self::Manhattan,
            "chebyshev" | "linfinity" | "linfty" | "linf" => Self::Chebyshev,
            "minkowski" => {
                let (p, integer) = p.unwrap_or((2.0, true));
                Self::Minkowski { p, integer }
            }
            "canberra" => Self::Canberra,
            "braycurtis" => Self::BrayCurtis,
            "hamming" => Self::Hamming,
            "jaccard" => Self::Jaccard,
            "dice" => Self::Dice,
            "russellrao" => Self::RussellRao,
            "sokalsneath" => Self::SokalSneath,
            "hellinger" => Self::Hellinger,
            "matching" => Self::Matching,
            "rogerstanimoto" | "sokalmichener" => Self::RogersTanimoto,
            "yule" => Self::Yule,
            "kulsinski" => Self::Kulsinski,
            "correlation" => Self::Correlation,
            _ => return None,
        })
    }

    /// PyNNDescent builds angular projection trees for these metrics.
    pub fn is_angular(self) -> bool {
        matches!(
            self,
            Self::Jaccard | Self::Dice | Self::Hellinger | Self::Hamming | Self::Correlation
        )
    }

    /// The search distance, rounded to float32 as NN-descent stores it.
    pub fn distance(self, x: &[f32], y: &[f32]) -> f32 {
        self.raw_distance(x, y) as f32
    }

    /// The distance function's own return value. Most return float64, which
    /// PyNNDescent compares unrounded in some places (`diversify` and the
    /// leaf join's threshold); Hellinger and Jaccard return float32.
    pub fn raw_distance(self, x: &[f32], y: &[f32]) -> f64 {
        let n = x.len();
        match self {
            Self::Manhattan => float64_lanes(n, |i| f64::from((x[i] - y[i]).abs())),
            Self::Chebyshev => x
                .iter()
                .zip(y)
                .map(|(a, b)| f64::from((a - b).abs()))
                .fold(0.0_f64, f64::max),
            Self::Minkowski { p, integer } => {
                let total = if integer {
                    // Unvectorized: each float32 term is raised by squaring.
                    let exponent = p as i64;
                    x.iter().zip(y).fold(0.0_f64, |sum, (a, b)| {
                        sum + f64::from(integer_power((a - b).abs(), exponent))
                    })
                } else {
                    float64_lanes(n, |i| f64::from((x[i] - y[i]).abs()).powf(p))
                };
                total.powf(1.0 / p)
            }
            Self::Canberra => canberra(x, y),
            Self::BrayCurtis => {
                let numerator = float64_lanes(n, |i| f64::from((x[i] - y[i]).abs()));
                let denominator = float64_lanes(n, |i| f64::from((x[i] + y[i]).abs()));
                if denominator > 0.0 {
                    numerator / denominator
                } else {
                    0.0
                }
            }
            Self::Hamming => {
                let unequal = x.iter().zip(y).filter(|(a, b)| a != b).count();
                unequal as f64 / n as f64
            }
            Self::Jaccard => {
                let (union, shared) = supports(x, y);
                if union == 0 {
                    0.0
                } else {
                    f64::from(-(shared as f32 / union as f32).log2())
                }
            }
            Self::Dice => {
                let (union, shared) = supports(x, y);
                let unequal = (union - shared) as f64;
                if unequal == 0.0 {
                    0.0
                } else {
                    unequal / (2.0 * shared as f64 + unequal)
                }
            }
            Self::RussellRao => {
                let (_, shared) = supports(x, y);
                let x_support = x.iter().filter(|&&a| a != 0.0).count();
                let y_support = y.iter().filter(|&&b| b != 0.0).count();
                if shared == x_support && shared == y_support {
                    0.0
                } else {
                    (n - shared) as f64 / n as f64
                }
            }
            Self::SokalSneath => {
                let (union, shared) = supports(x, y);
                let unequal = (union - shared) as f64;
                if unequal == 0.0 {
                    0.0
                } else {
                    unequal / (0.5 * shared as f64 + unequal)
                }
            }
            Self::Matching => {
                let (union, shared) = supports(x, y);
                (union - shared) as f64 / n as f64
            }
            Self::RogersTanimoto => {
                let (union, shared) = supports(x, y);
                let unequal = (union - shared) as f64;
                (2.0 * unequal) / (n as f64 + unequal)
            }
            Self::Yule => {
                let (mut tt, mut tf, mut ft) = (0.0_f64, 0.0_f64, 0.0_f64);
                for (&a, &b) in x.iter().zip(y) {
                    let (a, b) = (a != 0.0, b != 0.0);
                    tt += f64::from(u8::from(a && b));
                    tf += f64::from(u8::from(a && !b));
                    ft += f64::from(u8::from(!a && b));
                }
                let ff = n as f64 - tt - tf - ft;
                if tf == 0.0 || ft == 0.0 {
                    0.0
                } else {
                    (2.0 * tf * ft) / (tt * ff + tf * ft)
                }
            }
            Self::Kulsinski => {
                let (union, shared) = supports(x, y);
                let unequal = (union - shared) as f64;
                if unequal == 0.0 {
                    0.0
                } else {
                    (unequal - shared as f64 + n as f64) / (unequal + n as f64)
                }
            }
            Self::Correlation => correlation(x, y),
            Self::Hellinger => {
                let exact = |i: usize| (x[i] * y[i]).sqrt();
                let result = if crate::cpu_profile::estimated_vector_sqrt() {
                    // Sandy Bridge to Broadwell tunings estimate the vectorized roots.
                    float32_lanes_split(n, |i| estimated_sqrt(x[i] * y[i]), exact)
                } else {
                    float32_lanes(n, exact)
                };
                let x_total = float32_lanes(n, |i| x[i]);
                let y_total = float32_lanes(n, |i| y[i]);
                if x_total == 0.0 && y_total == 0.0 {
                    0.0
                } else if x_total == 0.0 || y_total == 0.0 || result <= 0.0 {
                    f64::from(f32::MAX)
                } else {
                    f64::from(((x_total * y_total).sqrt() / result).log2())
                }
            }
        }
    }

    /// The reported distance for a stored search distance. PyNNDescent's
    /// corrections compute in float64 before umap-learn rounds to float32.
    pub fn correct(self, distance: f32) -> f32 {
        let distance = f64::from(distance);
        match self {
            Self::Jaccard => (1.0 - 2.0_f64.powf(-distance)) as f32,
            Self::Hellinger => (1.0 - 2.0_f64.powf(-distance)).sqrt() as f32,
            _ => distance as f32,
        }
    }
}

/// PyNNDescent's `correlation`: the means are float64 sums of the float32
/// values (vectorized like [`float64_lanes`]) times `1 / n`; the centered
/// squares and products accumulate in float64 in two 4-lane accumulators over
/// blocks of eight (fused when the profile fuses), then one at a time. Baseline
/// x86-64 uses two 2-lane accumulators over blocks of four for both loops.
fn correlation(x: &[f32], y: &[f32]) -> f64 {
    let n = x.len();
    let inverse = 1.0 / n as f64;
    let x_mean = float64_lanes(n, |i| f64::from(x[i])) * inverse;
    let y_mean = float64_lanes(n, |i| f64::from(y[i])) * inverse;
    let dx = |i: usize| f64::from(x[i]) - x_mean;
    let dy = |i: usize| f64::from(y[i]) - y_mean;
    let x_norm = product_lanes(n, &dx, &dx);
    let y_norm = product_lanes(n, &dy, &dy);
    let dot = product_lanes(n, &dx, &dy);
    if x_norm == 0.0 && y_norm == 0.0 {
        0.0
    } else if dot == 0.0 {
        1.0
    } else {
        1.0 - dot / (x_norm * y_norm).sqrt()
    }
}

/// A float64 sum of products in the second loop of [`correlation`].
fn product_lanes(n: usize, a: &impl Fn(usize) -> f64, b: &impl Fn(usize) -> f64) -> f64 {
    if super::narrow_kernels() {
        return narrow_f64_sum(n, |i| a(i) * b(i));
    }
    let fused = cpu_profile().fused();
    let step = |sum: f64, i: usize| {
        if fused {
            a(i).mul_add(b(i), sum)
        } else {
            sum + a(i) * b(i)
        }
    };
    let block_end = n / 8 * 8;
    let mut sum = 0.0;
    if block_end != 0 {
        let mut acc = [[0.0_f64; 4]; 2];
        for start in (0..block_end).step_by(8) {
            for (j, vector) in acc.iter_mut().enumerate() {
                for (lane, value) in vector.iter_mut().enumerate() {
                    *value = step(*value, start + 4 * j + lane);
                }
            }
        }
        sum = reduce_4_f64(std::array::from_fn(|lane| acc[0][lane] + acc[1][lane]));
    }
    (block_end..n).fold(sum, step)
}

/// `x ** n` for a float32 base and an integer exponent, as Numba computes it.
fn integer_power(mut base: f32, mut exponent: i64) -> f32 {
    if exponent < 0 {
        return 1.0 / integer_power(base, -exponent);
    }
    let mut result = 1.0_f32;
    while exponent != 0 {
        if exponent & 1 == 1 {
            result *= base;
        }
        exponent >>= 1;
        base *= base;
    }
    result
}

/// Counts of the union and the intersection of the nonzero supports.
fn supports(x: &[f32], y: &[f32]) -> (usize, usize) {
    x.iter().zip(y).fold((0, 0), |(union, shared), (&a, &b)| {
        let (a, b) = (a != 0.0, b != 0.0);
        (union + usize::from(a || b), shared + usize::from(a && b))
    })
}

fn reduce_4_f64(lanes: [f64; 4]) -> f64 {
    (lanes[0] + lanes[2]) + (lanes[1] + lanes[3])
}

/// A float64 sum vectorized as four 4-lane accumulators over blocks of 16
/// (combined as `a3 + (a2 + (a1 + a0))`), then 4-lane blocks seeded with that
/// sum, then one term at a time.
fn float64_lanes(n: usize, term: impl Fn(usize) -> f64) -> f64 {
    if super::narrow_kernels() {
        return narrow_f64_sum(n, term);
    }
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
        sum = reduce_4_f64(std::array::from_fn(|lane| {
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
        sum = reduce_4_f64(lanes);
    }
    for index in i..n {
        sum += term(index);
    }
    sum
}

fn reduce_4_f32(lanes: [f32; 4]) -> f32 {
    (lanes[0] + lanes[2]) + (lanes[1] + lanes[3])
}

/// A float32 sum vectorized as two 8-lane accumulators over blocks of 16,
/// then 4-lane blocks seeded with that sum, then one term at a time.
fn float32_lanes(n: usize, term: impl Fn(usize) -> f32) -> f32 {
    float32_lanes_split(n, &term, &term)
}

/// [`float32_lanes`] with separate terms for the vectorized blocks and the
/// scalar remainder.
fn float32_lanes_split(
    n: usize,
    vector_term: impl Fn(usize) -> f32,
    term: impl Fn(usize) -> f32,
) -> f32 {
    if super::narrow_kernels() {
        // Baseline x86-64 computes every term as the scalar loop does.
        return narrow_reduction(n, 0.0, |i, sum| sum + term(i));
    }
    let mut i = 0;
    let mut sum = 0.0_f32;
    if n >= 16 {
        let (mut a, mut b) = ([0.0_f32; 8], [0.0_f32; 8]);
        while i + 16 <= n {
            for lane in 0..8 {
                a[lane] += vector_term(i + lane);
                b[lane] += vector_term(i + 8 + lane);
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
                *value += vector_term(i + lane);
            }
            i += 4;
        }
        sum = reduce_4_f32(lanes);
    }
    for index in i..n {
        sum += term(index);
    }
    sum
}

/// Canberra's vectorized loop divides with a reciprocal estimate refined by
/// one Newton step, so its terms depend on the CPU's `rcpps`. Blocks of eight
/// feed two 4-lane float64 accumulators; the tail divides exactly.
fn canberra(x: &[f32], y: &[f32]) -> f64 {
    let n = x.len();
    if super::narrow_kernels() {
        // Baseline x86-64 leaves the loop scalar, with exact division.
        return x.iter().zip(y).fold(0.0, |sum, (&a, &b)| {
            let denominator = a.abs() + b.abs();
            if denominator > 0.0 {
                sum + f64::from((a - b).abs() / denominator)
            } else {
                sum
            }
        });
    }
    let block_end = n / 8 * 8;
    let mut sum = 0.0_f64;
    if block_end != 0 {
        let mut acc = [[0.0_f64; 4]; 2];
        for start in (0..block_end).step_by(4) {
            let mut numerator = [0.0_f32; 4];
            let mut denominator = [0.0_f32; 4];
            for lane in 0..4 {
                let (a, b) = (x[start + lane], y[start + lane]);
                numerator[lane] = (a - b).abs();
                denominator[lane] = a.abs() + b.abs();
            }
            let quotients = estimated_quotients(numerator, denominator);
            let accumulator = &mut acc[(start / 4) % 2];
            for lane in 0..4 {
                if 0.0 < denominator[lane] {
                    accumulator[lane] += f64::from(quotients[lane]);
                } else {
                    accumulator[lane] += 0.0;
                }
            }
        }
        sum = reduce_4_f64(std::array::from_fn(|lane| acc[1][lane] + acc[0][lane]));
    }
    for i in block_end..n {
        let denominator = x[i].abs() + y[i].abs();
        if denominator > 0.0 {
            sum += f64::from((x[i] - y[i]).abs() / denominator);
        }
    }
    sum
}

/// `numerator / denominator` for four lanes as LLVM lowers a fast division:
/// `q0 = n * rcp(d)`, `r = d * q0 - n`, `q = q0 - rcp(d) * r` (both fused).
/// Without FMA, `q = q0 + rcp(d) * (n - d * q0)` rounds every step.
fn estimated_quotients(numerator: [f32; 4], denominator: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if cpu_profile() == CpuProfile::AvxNoFma {
            let estimate = reciprocal_estimates(denominator);
            return std::array::from_fn(|lane| {
                let quotient = numerator[lane] * estimate[lane];
                let residual = numerator[lane] - quotient * denominator[lane];
                quotient + residual * estimate[lane]
            });
        }
        if std::is_x86_feature_detected!("fma") {
            // SAFETY: the runtime check covers the FMA feature the function enables.
            return unsafe { estimated_quotients_fma(numerator, denominator) };
        }
    }
    std::array::from_fn(|lane| numerator[lane] / denominator[lane])
}

/// `rcpps` of four lanes.
#[cfg(target_arch = "x86_64")]
fn reciprocal_estimates(values: [f32; 4]) -> [f32; 4] {
    use std::arch::x86_64::{_mm_loadu_ps, _mm_rcp_ps, _mm_storeu_ps};
    let mut out = [0.0_f32; 4];
    // SAFETY: SSE is part of x86-64, and the arrays hold four floats each.
    unsafe { _mm_storeu_ps(out.as_mut_ptr(), _mm_rcp_ps(_mm_loadu_ps(values.as_ptr()))) };
    out
}

/// A square root as LLVM lowers a vectorized fast one for CPUs whose vector
/// square root is slow ([`crate::cpu_profile::estimated_vector_sqrt`]):
/// `a = x * rsqrt(x)`, refined once as `(a * -0.5) * (a * rsqrt(x) - 3)` (the
/// second factor fused with FMA), and zero below the smallest normal magnitude.
#[cfg(target_arch = "x86_64")]
fn estimated_sqrt(value: f32) -> f32 {
    use std::arch::x86_64::{_mm_cvtss_f32, _mm_rsqrt_ps, _mm_set1_ps};
    // SAFETY: SSE is part of x86-64.
    let estimate = unsafe { _mm_cvtss_f32(_mm_rsqrt_ps(_mm_set1_ps(value))) };
    let scaled = value * estimate;
    let correction = if cpu_profile().fused() {
        scaled.mul_add(estimate, -3.0)
    } else {
        scaled * estimate + -3.0
    };
    let refined = (scaled * -0.5) * correction;
    if f32::MIN_POSITIVE <= value.abs() {
        refined
    } else {
        0.0
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn estimated_sqrt(value: f32) -> f32 {
    value.sqrt()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse,fma")]
fn estimated_quotients_fma(numerator: [f32; 4], denominator: [f32; 4]) -> [f32; 4] {
    use std::arch::x86_64::{
        __m128, _mm_fmsub_ps, _mm_fnmadd_ps, _mm_loadu_ps, _mm_mul_ps, _mm_rcp_ps, _mm_storeu_ps,
    };
    // SAFETY: the arrays hold four floats each for the unaligned loads and store.
    unsafe {
        let n: __m128 = _mm_loadu_ps(numerator.as_ptr());
        let d: __m128 = _mm_loadu_ps(denominator.as_ptr());
        let estimate = _mm_rcp_ps(d);
        let q0 = _mm_mul_ps(n, estimate);
        let residual = _mm_fmsub_ps(d, q0, n);
        let q = _mm_fnmadd_ps(estimate, residual, q0);
        let mut out = [0.0_f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), q);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::integer_power;

    #[test]
    fn integer_power_squares() {
        assert_eq!(integer_power(1.5, 3), 1.5 * (1.5 * 1.5));
        assert_eq!(integer_power(2.0, 0), 1.0);
    }
}
