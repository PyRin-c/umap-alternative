use std::num::NonZeroUsize;

use super::ReferenceMulAdd;
use super::{ApproximateSearchError, DenseRows, reduce_4_lanes, reduce_32_lanes};
use crate::neighbors::DistanceMetric;

/// Replay one dense Euclidean training tree from a caller projection scalar.
///
/// Obtain the scalar with [super::draw_projection_scalar]. Trees use a zero-based
/// ordinal within the forest. The output lists left leaves before right leaves,
/// preserving each leaf's in-place partition order. This stage supplies leaf
/// membership for training candidate offers.
pub fn training_projection_leaves(
    training: &[f32],
    n_rows: usize,
    n_features: usize,
    caller_scalar: u64,
    tree_ordinal: usize,
    leaf_size: NonZeroUsize,
    max_depth: u8,
) -> Result<Vec<Vec<usize>>, ApproximateSearchError> {
    let data = DenseRows::training(training, n_rows, n_features)?;
    Ok(training_leaves(
        data,
        caller_scalar,
        tree_ordinal,
        leaf_size.get(),
        max_depth,
        false,
    ))
}

pub(super) fn training_leaves(
    data: DenseRows<'_>,
    caller_scalar: u64,
    tree_ordinal: usize,
    leaf_size: usize,
    max_depth: u8,
    angular: bool,
) -> Vec<Vec<usize>> {
    let key = tree_key(caller_scalar, tree_ordinal);
    let mut leaves = Vec::new();
    collect_training_leaves(
        data,
        (0..data.n_rows).collect(),
        key,
        leaf_size,
        max_depth,
        angular,
        &mut leaves,
    );
    leaves
}

fn collect_training_leaves(
    data: DenseRows<'_>,
    mut rows: Vec<usize>,
    key: u64,
    leaf_size: usize,
    depth: u8,
    angular: bool,
    leaves: &mut Vec<Vec<usize>>,
) {
    if rows.len() <= leaf_size || depth == 0 {
        leaves.push(rows);
        return;
    }
    let (a, b) = projection_pivots(&rows, pivot_words(key));
    let (left, right) = (data.row(a), data.row(b));
    let (normal, offset) = if angular {
        (angular_normal(left, right).collect(), 0.0)
    } else {
        let normal: Vec<_> = left.iter().zip(right).map(|(a, b)| a - b).collect();
        let offset = accumulate_projection(data.n_features, 0.0, |i, accumulator| {
            normal[i].ref_mul_add(-(left[i] + right[i]) * 0.5, accumulator)
        });
        (normal, offset)
    };
    let boundary = partition_rows(&mut rows, |row| {
        let point = data.row(row);
        let margin = fused_dot(&normal, point, offset);
        if !margin.is_finite() {
            let metric = if angular {
                DistanceMetric::Cosine
            } else {
                DistanceMetric::Euclidean
            };
            metric.distance(point, left) <= metric.distance(point, right)
        } else if margin.abs() <= 1.0e-8 {
            splitmix64(key ^ row as u64) & 1 == 0
        } else {
            margin > 0.0
        }
    });
    if boundary == 0 || boundary == rows.len() {
        leaves.push(rows);
        return;
    }
    let right = rows.split_off(boundary);
    collect_training_leaves(
        data,
        rows,
        child_key(key, 0),
        leaf_size,
        depth - 1,
        angular,
        leaves,
    );
    collect_training_leaves(
        data,
        right,
        child_key(key, 1),
        leaf_size,
        depth - 1,
        angular,
        leaves,
    );
}

fn angular_normal<'a>(left: &'a [f32], right: &'a [f32]) -> impl Iterator<Item = f32> + 'a {
    let left_norm = projection_norm(left);
    let right_norm = projection_norm(right);
    left.iter()
        .zip(right)
        .map(move |(&a, &b)| a / left_norm - b / right_norm)
}

super::fused_kernel! {
    pub(super) fn angular_margin(left: &[f32], right: &[f32], query: &[f32]) -> f32 {
        let norm = |point: &[f32]| {
            let norm = accumulate_projection(point.len(), 0.0, |i, sum| {
                point[i].ref_mul_add(point[i], sum)
            })
            .sqrt();
            if norm == 0.0 { 1.0 } else { norm }
        };
        let (left_norm, right_norm) = (norm(left), norm(right));
        accumulate_projection(query.len(), 0.0, |i, sum| {
            (left[i] / left_norm - right[i] / right_norm).ref_mul_add(query[i], sum)
        })
    }
}

#[inline(always)]
fn projection_norm(point: &[f32]) -> f32 {
    let norm = accumulate_projection(point.len(), 0.0, |i, sum| {
        point[i].ref_mul_add(point[i], sum)
    })
    .sqrt();
    if norm == 0.0 { 1.0 } else { norm }
}

fn tree_key(scalar: u64, ordinal: usize) -> u64 {
    splitmix64(scalar ^ splitmix64((ordinal as u64).wrapping_add(1)))
}

fn child_key(key: u64, side: u64) -> u64 {
    splitmix64((key << 1) | side)
}

fn pivot_words(key: u64) -> [u64; 2] {
    [splitmix64(key), splitmix64(key ^ 0x5851_f42d_4c95_7f2d)]
}

fn splitmix64(key: u64) -> u64 {
    let word = key.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    word ^ (word >> 31)
}

pub(super) fn projection_pivots(rows: &[usize], [first, second]: [u64; 2]) -> (usize, usize) {
    let first = (first % rows.len() as u64) as usize;
    let second = (second % (rows.len() - 1) as u64) as usize;
    (rows[first], rows[second + usize::from(second >= first)])
}

pub(super) fn partition_rows(rows: &mut [usize], goes_left: impl Fn(usize) -> bool) -> usize {
    let mut cursor = 0;
    let mut boundary = rows.len();
    while cursor < boundary {
        if goes_left(rows[cursor]) {
            cursor += 1;
        } else {
            boundary -= 1;
            rows.swap(cursor, boundary);
        }
    }
    boundary
}

pub(super) fn prepared_margin(left: &[f32], right: &[f32], query: &[f32]) -> f32 {
    // Prepared splits round each centered product before summing in f64.
    let offset = left.iter().zip(right).fold(0.0_f64, |offset, (&a, &b)| {
        offset - f64::from((a - b) * ((a + b) * 0.5))
    });
    difference_dot(left, right, query, offset as f32)
}

super::fused_kernel! {
    /// `offset + sum((left[i] - right[i]) * query[i])`, fused, in the 32-lane order.
    fn difference_dot(left: &[f32], right: &[f32], query: &[f32], offset: f32) -> f32 {
        accumulate_projection(query.len(), offset, |i, accumulator| {
            (left[i] - right[i]).ref_mul_add(query[i], accumulator)
        })
    }
}

/// `offset + sum(a[i] * b[i])`, fused, in the 32-lane order of
/// [`accumulate_projection`].
pub(super) fn fused_dot(a: &[f32], b: &[f32], offset: f32) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    if super::narrow_kernels() {
        return super::narrow_reduction(a.len(), offset, |i, sum| a[i] * b[i] + sum);
    }
    #[cfg(target_arch = "x86_64")]
    if super::wide_fused_kernels() {
        // SAFETY: the runtime check covers both enabled target features.
        return unsafe { fused_dot_avx(a, b, offset) };
    }
    let (a_wide, a_rest) = a.as_chunks::<32>();
    let (b_wide, b_rest) = b.as_chunks::<32>();
    let mut sum = offset;
    if !a_wide.is_empty() {
        let mut wide = [0.0_f32; 32];
        wide[0] = sum;
        for (x, y) in a_wide.iter().zip(b_wide) {
            for lane in 0..32 {
                wide[lane] = x[lane].ref_mul_add(y[lane], wide[lane]);
            }
        }
        sum = reduce_32_lanes(&wide);
    }
    fused_dot_tail(a_rest, b_rest, sum)
}

/// [`fused_dot`] with the 32 lanes in four AVX registers (lane 0 starts at
/// `offset`); each lane is the same chain of single-rounding products.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
fn fused_dot_avx(a: &[f32], b: &[f32], offset: f32) -> f32 {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    let (a_wide, a_rest) = a.as_chunks::<32>();
    let (b_wide, b_rest) = b.as_chunks::<32>();
    let mut sum = offset;
    if !a_wide.is_empty() {
        let zero = _mm256_setzero_ps();
        let mut acc = [
            _mm256_set_ps(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, sum),
            zero,
            zero,
            zero,
        ];
        for (x, y) in a_wide.iter().zip(b_wide) {
            for (c, lane) in acc.iter_mut().enumerate() {
                // SAFETY: each 32-float chunk holds the eight floats at 8c..8c+8.
                *lane = unsafe {
                    _mm256_fmadd_ps(
                        _mm256_loadu_ps(x.as_ptr().add(8 * c)),
                        _mm256_loadu_ps(y.as_ptr().add(8 * c)),
                        *lane,
                    )
                };
            }
        }
        let mut wide = [0.0_f32; 32];
        for (c, lane) in acc.iter().enumerate() {
            // SAFETY: `wide` has room for the eight floats at 8c..8c+8.
            unsafe { _mm256_storeu_ps(wide.as_mut_ptr().add(8 * c), *lane) };
        }
        sum = reduce_32_lanes(&wide);
    }
    fused_dot_tail(a_rest, b_rest, sum)
}

/// The 4-lane blocks and scalar remainder of [`accumulate_projection`].
#[inline(always)]
fn fused_dot_tail(a: &[f32], b: &[f32], sum: f32) -> f32 {
    let (a_blocks, a_tail) = a.as_chunks::<4>();
    let (b_blocks, b_tail) = b.as_chunks::<4>();
    let mut lanes = [sum, 0.0, 0.0, 0.0];
    for (x, y) in a_blocks.iter().zip(b_blocks) {
        for lane in 0..4 {
            lanes[lane] = x[lane].ref_mul_add(y[lane], lanes[lane]);
        }
    }
    let mut sum = reduce_4_lanes(&lanes);
    for (x, y) in a_tail.iter().zip(b_tail) {
        sum = x.ref_mul_add(*y, sum);
    }
    sum
}

#[inline(always)]
pub(super) fn accumulate_projection(
    width: usize,
    mut sum: f32,
    add: impl Fn(usize, f32) -> f32,
) -> f32 {
    if super::narrow_kernels() {
        return super::narrow_reduction(width, sum, add);
    }
    let wide_end = width / 32 * 32;
    if wide_end != 0 {
        let mut wide = [0.0; 32];
        wide[0] = sum;
        for start in (0..wide_end).step_by(32) {
            for (lane, accumulator) in wide.iter_mut().enumerate() {
                *accumulator = add(start + lane, *accumulator);
            }
        }
        sum = reduce_32_lanes(&wide);
    }
    let block_end = width / 4 * 4;
    let mut lanes = [sum, 0.0, 0.0, 0.0];
    for start in (wide_end..block_end).step_by(4) {
        for (lane, accumulator) in lanes.iter_mut().enumerate() {
            *accumulator = add(start + lane, *accumulator);
        }
    }
    sum = reduce_4_lanes(&lanes);
    for i in block_end..width {
        sum = add(i, sum);
    }
    sum
}

#[cfg(test)]
#[path = "training_projection_tests.rs"]
mod tests;
