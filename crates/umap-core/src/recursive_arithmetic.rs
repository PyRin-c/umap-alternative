//! Matrix reductions with the rounding order of the recursive layout fixtures.

use std::ops::{AddAssign, Range};

use crate::approximate_neighbors::fused_kernel;

fn reduction_blocks(
    rows: usize,
    block: usize,
    alignment: usize,
) -> impl Iterator<Item = Range<usize>> {
    let mut start = 0;
    std::iter::from_fn(move || {
        let remaining = rows - start;
        if remaining == 0 {
            return None;
        }
        // Divide the last two blocks evenly and keep the first aligned.
        let length = if remaining <= block {
            remaining
        } else if remaining - block >= block {
            block
        } else {
            (remaining / 2).next_multiple_of(alignment)
        };
        let range = start..start + length;
        start = range.end;
        Some(range)
    })
}

// Each tile contains independent outputs. Every accumulator maintains its
// fused multiply-add order within a block before that block's sum is added.
#[inline(always)]
fn multiply_rows<T: Copy + Default + AddAssign, const BLOCK: usize, const COLS: usize>(
    left: &[T],
    right_rows: &[T],
    inner: usize,
    left_transposed: bool,
    output: &mut [T],
    alignment: usize,
    mul_add: impl Fn(T, T, T) -> T,
) {
    const ROWS: usize = 4;
    if output.is_empty() {
        return;
    }
    let height = left.len() / inner;
    let width = right_rows.len() / inner;
    let packed_inner = inner.min(BLOCK);
    let mut coefficients = [[T::default(); ROWS]; BLOCK];
    let mut right_tiles = vec![[T::default(); COLS]; width.div_ceil(COLS) * packed_inner];
    for block in reduction_blocks(inner, BLOCK, alignment) {
        let right_block = &right_rows[block.start * width..block.end * width];
        // Pack one block of the right operand for reuse across output rows.
        for (j, tile) in right_tiles.chunks_exact_mut(packed_inner).enumerate() {
            let start = j * COLS;
            let count = COLS.min(width - start);
            for (packed, row) in tile.iter_mut().zip(right_block.chunks_exact(width)) {
                packed[..count].copy_from_slice(&row[start..start + count]);
            }
        }
        let coefficients = &mut coefficients[..block.len()];
        for (i, output_tile) in output.chunks_mut(ROWS * width).enumerate() {
            let start = i * ROWS;
            let rows = output_tile.len() / width;
            if left_transposed {
                let left_block = &left[block.start * height..block.end * height];
                for (packed, row) in coefficients.iter_mut().zip(left_block.chunks_exact(height)) {
                    packed[..rows].copy_from_slice(&row[start..start + rows]);
                }
            } else {
                for lane in 0..rows {
                    let start = (start + lane) * inner;
                    let column = &left[start + block.start..start + block.end];
                    for (packed, &value) in coefficients.iter_mut().zip(column) {
                        packed[lane] = value;
                    }
                }
            }
            for (j, right_tile) in right_tiles.chunks_exact(packed_inner).enumerate() {
                let mut sums = [[T::default(); COLS]; ROWS];
                for (a, b) in coefficients.iter().zip(right_tile) {
                    for (sums, &a) in sums.iter_mut().zip(a) {
                        for (sum, &b) in sums.iter_mut().zip(b) {
                            *sum = mul_add(a, b, *sum);
                        }
                    }
                }
                for (row, sums) in output_tile.chunks_exact_mut(width).zip(sums) {
                    for (total, sum) in row[j * COLS..].iter_mut().zip(sums) {
                        *total += sum;
                    }
                }
            }
        }
    }
}

fused_kernel! {
    /// Multiply float32 matrices with the reference's 320-term block order.
    pub fn matrix_product_f32(
        left: &[f32],
        right_rows: &[f32],
        inner: usize,
        left_transposed: bool,
        output: &mut [f32],
    ) -> () {
        let width = right_rows.len() / inner;
        let mul_add = |a: f32, b, sum| a.mul_add(b, sum);
        if width <= 2 {
            multiply_rows::<_, 320, 2>(left, right_rows, inner, left_transposed, output, 8, mul_add);
        } else if (width - 1) % 8 < 4 {
            multiply_rows::<_, 320, 4>(left, right_rows, inner, left_transposed, output, 8, mul_add);
        } else {
            multiply_rows::<_, 320, 8>(left, right_rows, inner, left_transposed, output, 8, mul_add);
        }
    }
}

fused_kernel! {
    /// Multiply float64 matrices with the reference's 128-term block order.
    /// For either precision, a transposed left operand can stay column-major.
    pub fn matrix_product_f64(
        left: &[f64],
        right_rows: &[f64],
        inner: usize,
        left_transposed: bool,
        output: &mut [f64],
    ) -> () {
        const BLOCK: usize = 128;
        let height = left.len() / inner;
        let width = right_rows.len() / inner;
        let paired_height = height - height % 2;
        let (paired, output_row) = output.split_at_mut(paired_height * width);
        let mul_add = |a: f64, b, sum| a.mul_add(b, sum);
        if width >= 16 {
            multiply_rows::<_, BLOCK, 8>(left, right_rows, inner, left_transposed, paired, 4, mul_add);
        } else {
            multiply_rows::<_, BLOCK, 4>(left, right_rows, inner, left_transposed, paired, 4, mul_add);
        }
        if paired_height == height {
            return;
        }
        // The final unpaired row on the left uses four accumulators per entry
        // for full groups of four columns on the right.
        let mut partial = vec![0.0f64; width];
        let mut lanes = vec![[0.0f64; 4]; width / 4 * 4];
        let split = lanes.len();
        for block in reduction_blocks(inner, BLOCK, 4) {
            partial.fill(0.0);
            lanes.fill([0.0; 4]);
            let lane_end = block.len() / 8 * 8;
            for (row, right_row) in right_rows[block.start * width..block.end * width]
                .chunks_exact(width).enumerate()
            {
                let k = block.start + row;
                let a = if left_transposed {
                    left[k * height + paired_height]
                } else {
                    left[paired_height * inner + k]
                };
                let lane = if row < lane_end { row % 4 } else { 0 };
                for (sums, &b) in lanes.iter_mut().zip(right_row) {
                    sums[lane] = a.mul_add(b, sums[lane]);
                }
                for (sum, &b) in partial[split..].iter_mut().zip(&right_row[split..]) {
                    *sum = a.mul_add(b, *sum);
                }
            }
            for (sum, &[a, b, c, d]) in partial.iter_mut().zip(&lanes) {
                *sum = (a + b) + (c + d);
            }
            for (total, &sum) in output_row.iter_mut().zip(&partial) {
                *total += sum;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_products_preserve_block_and_tail_rounding() {
        for width in [2, 9, 13, 19] {
            check_product(7, 643, width);
        }
    }

    fn check_product(height: usize, inner: usize, width: usize) {
        let values = |length| {
            (0..length)
                .map(|i| ((i * 103 % 241) as f64 - 120.0) / ((i % 31 + 1) as f64))
                .collect::<Vec<_>>()
        };
        let left = values(height * inner);
        let right = values(inner * width);
        let left32 = left.iter().map(|&v| v as f32).collect::<Vec<_>>();
        let right32 = right.iter().map(|&v| v as f32).collect::<Vec<_>>();
        let mut expected64 = vec![0.0f64; height * width];
        let mut expected32 = vec![0.0f32; height * width];
        for i in 0..height {
            for j in 0..width {
                for block in reduction_blocks(inner, 128, 4) {
                    let vector_end = block.len() / 8 * 8;
                    let mut lanes = [0.0; 4];
                    for (offset, k) in block.enumerate() {
                        let lane = if i == height - 1 && j < width / 4 * 4 && offset < vector_end {
                            offset % 4
                        } else {
                            0
                        };
                        lanes[lane] =
                            left[i * inner + k].mul_add(right[k * width + j], lanes[lane]);
                    }
                    expected64[i * width + j] += (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
                }
                for block in reduction_blocks(inner, 320, 8) {
                    let sum = block.fold(0.0, |sum, k| {
                        left32[i * inner + k].mul_add(right32[k * width + j], sum)
                    });
                    expected32[i * width + j] += sum;
                }
            }
        }
        let transpose = (0..inner)
            .flat_map(|k| left.iter().skip(k).step_by(inner).copied())
            .collect::<Vec<_>>();
        for (storage, transposed) in [(&left, false), (&transpose, true)] {
            let mut actual64 = vec![0.0; height * width];
            matrix_product_f64(storage, &right, inner, transposed, &mut actual64);
            for (actual, expected) in actual64.iter().zip(&expected64) {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
            let storage32 = storage.iter().map(|&v| v as f32).collect::<Vec<_>>();
            let mut actual32 = vec![0.0; height * width];
            matrix_product_f32(&storage32, &right32, inner, transposed, &mut actual32);
            for (actual, expected) in actual32.iter().zip(&expected32) {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
}
