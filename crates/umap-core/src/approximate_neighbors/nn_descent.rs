//! Dense NN-descent with the heap layout and update order of PyNNDescent 0.7.0.
//!
//! PyNNDescent splits its work by Numba's thread count, and the result
//! depends on that count (but not on the thread schedule). Each function
//! takes the count and replays the split serially.
//!
//! The graph is a set of max-heaps, one per row, holding `size` non-self
//! neighbors with an "unexplored" flag. Every step below keeps the reference's
//! heap storage order, because that order decides which candidates a row
//! keeps when it has more than `max_candidates` and which pairs the local join
//! evaluates four at a time.

use super::ReferenceMulAdd;
use super::projection::accumulate_projection;
use super::pynnd_metric::PynndMetric;
use super::sparse_metric::{SparseMetric, SparseRows};
use super::{DenseRows, approximate_squared_euclidean, reduce_4_lanes};
use crate::rng::{next_negative_word, sample_absolute_vertex};

/// Leaves joined between heap updates during initialization, per thread.
const LEAF_BLOCK: usize = 64;
/// Rows whose local joins are generated before their updates are applied.
const ROW_BLOCK: usize = 16_384;

/// The search-time distance. Both are monotone in the reported distance and
/// are corrected only when the neighbors are reported.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SearchDistance {
    /// Squared Euclidean distance; the reported distance is its square root.
    SquaredEuclidean,
    /// `-log2(dot)` of unit-normalized rows, or `f32::MAX` for a non-positive
    /// dot product; the reported cosine distance is `1 - 2^-d`.
    AlternativeDot,
    /// A metric of PyNNDescent's generic path, which joins one pair at a time.
    Pynnd(PynndMetric),
    /// A metric of PyNNDescent's sparse path (`sparse_nndescent`).
    Sparse(SparseMetric),
}

/// A stage of [`nn_descent`] reported to its observer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    /// After the random projection leaves were joined.
    Leaves,
    /// After rows with vacancies were filled with random rows.
    RandomFill,
    /// After this many refinement iterations (starting at 1).
    Iteration(usize),
}

/// One max-heap of `size` neighbors per row, stored row-major.
#[derive(Clone, Debug)]
pub(crate) struct NeighborHeap {
    pub(crate) size: usize,
    pub(crate) indices: Vec<i32>,
    pub(crate) distances: Vec<f32>,
    pub(crate) flags: Vec<u8>,
}

impl NeighborHeap {
    fn new(n_rows: usize, size: usize) -> Self {
        Self {
            size,
            indices: vec![-1; n_rows * size],
            distances: vec![f32::INFINITY; n_rows * size],
            flags: vec![0; n_rows * size],
        }
    }

    #[inline]
    fn root_distance(&self, row: usize) -> f32 {
        self.distances[row * self.size]
    }

    #[inline]
    fn push(&mut self, row: usize, distance: f32, index: i32, flag: u8) -> bool {
        let range = row * self.size..(row + 1) * self.size;
        checked_flagged_heap_push(
            &mut self.distances[range.clone()],
            &mut self.indices[range.clone()],
            &mut self.flags[range],
            distance,
            index,
            flag,
        )
    }

    /// Reorder every row by increasing distance with the second half of a
    /// heap sort, as the reference does before reporting the graph.
    pub(crate) fn deheap_sort(&mut self) {
        for (indices, distances) in self
            .indices
            .chunks_exact_mut(self.size)
            .zip(self.distances.chunks_exact_mut(self.size))
        {
            for end in (1..indices.len()).rev() {
                indices.swap(0, end);
                distances.swap(0, end);
                siftdown(&mut distances[..end], &mut indices[..end], 0);
            }
        }
    }
}

/// Insert `index` unless its distance is not below the root or it is already
/// present, then restore the max-heap order.
fn checked_flagged_heap_push(
    priorities: &mut [f32],
    indices: &mut [i32],
    flags: &mut [u8],
    priority: f32,
    index: i32,
    flag: u8,
) -> bool {
    if priority >= priorities[0] || indices.contains(&index) {
        return false;
    }
    let place = sift_into(priorities, priority, |from, to| {
        indices[to] = indices[from];
        flags[to] = flags[from];
    });
    priorities[place] = priority;
    indices[place] = index;
    flags[place] = flag;
    true
}

/// [`checked_flagged_heap_push`] for a candidate heap without flags.
fn checked_heap_push(
    priorities: &mut [f32],
    indices: &mut [i32],
    priority: f32,
    index: i32,
) -> bool {
    if priority >= priorities[0] || indices.contains(&index) {
        return false;
    }
    let place = sift_into(priorities, priority, |from, to| indices[to] = indices[from]);
    priorities[place] = priority;
    indices[place] = index;
    true
}

/// Move entries up from the root until `priority` fits, returning its slot.
/// `shift(from, to)` moves the companion arrays alongside the priorities.
#[inline(always)]
fn sift_into(priorities: &mut [f32], priority: f32, mut shift: impl FnMut(usize, usize)) -> usize {
    let size = priorities.len();
    let mut place = 0;
    loop {
        let left = 2 * place + 1;
        let right = left + 1;
        // A lone left child, or the larger child with ties going left, moves
        // up while it is strictly larger than the new priority.
        let child = if left >= size {
            break;
        } else if right >= size || priorities[left] >= priorities[right] {
            if priority < priorities[left] {
                left
            } else {
                break;
            }
        } else if priority < priorities[right] {
            right
        } else {
            break;
        };
        priorities[place] = priorities[child];
        shift(child, place);
        place = child;
    }
    place
}

fn siftdown(priorities: &mut [f32], indices: &mut [i32], mut place: usize) {
    while place * 2 + 1 < priorities.len() {
        let left = place * 2 + 1;
        let right = left + 1;
        let mut swap = place;
        if priorities[swap] < priorities[left] {
            swap = left;
        }
        if right < priorities.len() && priorities[swap] < priorities[right] {
            swap = right;
        }
        if swap == place {
            break;
        }
        priorities.swap(place, swap);
        indices.swap(place, swap);
        place = swap;
    }
}

/// A uniform priority in `[0, 1]` from the Tausworthe stream.
#[inline]
fn tau_rand(state: &mut [i64; 3]) -> f32 {
    (f64::from(next_negative_word(state)) / f64::from(i32::MAX)).abs() as f32
}

#[derive(Clone, Copy)]
struct Distances<'a> {
    data: DenseRows<'a>,
    kind: SearchDistance,
    /// The rows of a sparse search; `data` then only carries the row count.
    sparse: Option<SparseRows<'a>>,
}

impl Distances<'_> {
    #[inline]
    fn single(self, left: usize, right: usize) -> f32 {
        if let (SearchDistance::Sparse(metric), Some(rows)) = (self.kind, self.sparse) {
            return metric.distance(rows.row(left), rows.row(right));
        }
        let (left, right) = (self.data.row(left), self.data.row(right));
        match self.kind {
            SearchDistance::SquaredEuclidean => approximate_squared_euclidean(left, right),
            SearchDistance::AlternativeDot => {
                alternative_dot(super::projection::fused_dot(left, right, 0.0))
            }
            SearchDistance::Pynnd(metric) => metric.distance(left, right),
            SearchDistance::Sparse(_) => unreachable!("sparse rows are handled above"),
        }
    }

    /// The stored distance and whether it is below `threshold`. The leaf
    /// join compares a generic metric's unrounded float64 value.
    #[inline]
    fn below(self, left: usize, right: usize, threshold: f32) -> (f32, bool) {
        if let (SearchDistance::Sparse(metric), Some(rows)) = (self.kind, self.sparse) {
            let raw = metric.raw_distance(rows.row(left), rows.row(right));
            return (raw as f32, raw < f64::from(threshold));
        }
        if let SearchDistance::Pynnd(metric) = self.kind {
            let raw = metric.raw_distance(self.data.row(left), self.data.row(right));
            (raw as f32, raw < f64::from(threshold))
        } else {
            let d = self.single(left, right);
            (d, d < threshold)
        }
    }

    /// The generic path has no four-candidate kernel.
    fn batched(self) -> bool {
        !matches!(
            self.kind,
            SearchDistance::Pynnd(_) | SearchDistance::Sparse(_)
        )
    }

    /// The reference's four-candidate kernel. Each candidate accumulates 16
    /// feature lanes per block before the shared 4-lane and scalar remainder.
    #[inline]
    fn four(self, left: usize, right: [usize; 4]) -> [f32; 4] {
        let left = self.data.row(left);
        right.map(|right| {
            let right = self.data.row(right);
            match self.kind {
                SearchDistance::SquaredEuclidean => fused_squared_sixteen(left, right),
                SearchDistance::AlternativeDot => alternative_dot(fused_dot_sixteen(left, right)),
                SearchDistance::Pynnd(metric) => metric.distance(left, right),
                SearchDistance::Sparse(_) => unreachable!("sparse rows join one pair at a time"),
            }
        })
    }
}

/// The four-candidate kernel's fused dot product (16 lanes per block).
pub(super) fn fused_dot_sixteen(left: &[f32], right: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if super::wide_fused_kernels() {
        // SAFETY: the runtime check covers both enabled target features.
        return unsafe { sixteen_lane_avx::<false>(left, right) };
    }
    sixteen_lane_sum(left, right, |left, right, sum| left.ref_mul_add(right, sum))
}

/// The four-candidate kernel's fused squared distance (16 lanes per block).
pub(super) fn fused_squared_sixteen(left: &[f32], right: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if super::wide_fused_kernels() {
        // SAFETY: the runtime check covers both enabled target features.
        return unsafe { sixteen_lane_avx::<true>(left, right) };
    }
    sixteen_lane_sum(left, right, |left, right, sum| {
        let delta = left - right;
        delta.ref_mul_add(delta, sum)
    })
}

/// [`sixteen_lane_sum`] of products (or squared differences) with the 16
/// lanes in two AVX registers; each lane is the same chain of fused steps.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
fn sixteen_lane_avx<const SQUARED: bool>(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps, _mm256_sub_ps,
    };
    let (blocks_left, left_tail) = left.as_chunks::<16>();
    let (blocks_right, right_tail) = right.as_chunks::<16>();
    let mut acc = [_mm256_setzero_ps(); 2];
    for (x, y) in blocks_left.iter().zip(blocks_right) {
        for (c, lane) in acc.iter_mut().enumerate() {
            // SAFETY: each 16-float block holds the eight floats at 8c..8c+8.
            let (x, y) = unsafe {
                (
                    _mm256_loadu_ps(x.as_ptr().add(8 * c)),
                    _mm256_loadu_ps(y.as_ptr().add(8 * c)),
                )
            };
            *lane = if SQUARED {
                let delta = _mm256_sub_ps(x, y);
                _mm256_fmadd_ps(delta, delta, *lane)
            } else {
                _mm256_fmadd_ps(x, y, *lane)
            };
        }
    }
    let mut lanes = [0.0_f32; 16];
    for (c, lane) in acc.iter().enumerate() {
        // SAFETY: `lanes` has room for the eight floats at 8c..8c+8.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr().add(8 * c), *lane) };
    }
    let reduced: [f32; 4] =
        std::array::from_fn(|i| (lanes[i] + lanes[i + 8]) + (lanes[i + 4] + lanes[i + 12]));
    // The remainder is shorter than 32: 4-lane blocks, then one at a time.
    let (left_blocks, left_rest) = left_tail.as_chunks::<4>();
    let (right_blocks, right_rest) = right_tail.as_chunks::<4>();
    let step = |a: f32, b: f32, sum: f32| {
        if SQUARED {
            let delta = a - b;
            delta.ref_mul_add(delta, sum)
        } else {
            a.ref_mul_add(b, sum)
        }
    };
    let mut lanes = [reduce_4_lanes(&reduced), 0.0, 0.0, 0.0];
    for (x, y) in left_blocks.iter().zip(right_blocks) {
        for lane in 0..4 {
            lanes[lane] = step(x[lane], y[lane], lanes[lane]);
        }
    }
    let mut sum = reduce_4_lanes(&lanes);
    for (&a, &b) in left_rest.iter().zip(right_rest) {
        sum = step(a, b, sum);
    }
    sum
}

#[inline]
fn alternative_dot(dot: f32) -> f32 {
    if dot <= 0.0 { f32::MAX } else { -dot.log2() }
}

#[inline(always)]
pub(super) fn sixteen_lane_sum(
    left: &[f32],
    right: &[f32],
    add: impl Fn(f32, f32, f32) -> f32,
) -> f32 {
    if super::narrow_kernels() {
        return super::narrow_reduction(left.len(), 0.0, |i, sum| add(left[i], right[i], sum));
    }
    let (blocks_left, left_tail) = left.as_chunks::<16>();
    let (blocks_right, right_tail) = right.as_chunks::<16>();
    let mut lanes = [0.0_f32; 16];
    for (left, right) in blocks_left.iter().zip(blocks_right) {
        for i in 0..16 {
            lanes[i] = add(left[i], right[i], lanes[i]);
        }
    }
    let reduced: [f32; 4] =
        std::array::from_fn(|i| (lanes[i] + lanes[i + 8]) + (lanes[i + 4] + lanes[i + 12]));
    accumulate_projection(left_tail.len(), reduce_4_lanes(&reduced), |i, sum| {
        add(left_tail[i], right_tail[i], sum)
    })
}

/// Candidate heaps for one refinement iteration, reused across iterations.
struct Candidates {
    size: usize,
    new_indices: Vec<i32>,
    new_priorities: Vec<f32>,
    old_indices: Vec<i32>,
    old_priorities: Vec<f32>,
    active: Vec<bool>,
}

impl Candidates {
    fn new(n_rows: usize, size: usize) -> Self {
        Self {
            size,
            new_indices: vec![-1; n_rows * size],
            new_priorities: vec![f32::INFINITY; n_rows * size],
            old_indices: vec![-1; n_rows * size],
            old_priorities: vec![f32::INFINITY; n_rows * size],
            active: vec![true; n_rows],
        }
    }

    /// Sample at most `size` unexplored ("new") and explored ("old")
    /// neighbors per row, in both edge directions, by random priority.
    ///
    /// Each of the `n_threads` threads owns a block of `n_rows / n_threads + 1`
    /// rows. It scans its rows with its own copy of `rng_state`, offset by
    /// `phase * n_threads + thread`, pushing each forward edge and each
    /// reverse edge into a row of its block. The other reverse edges wait for
    /// their row's owner, which pushes them afterwards in producer order with
    /// a copy offset by `(2 + phase) * n_threads + owner`. Every iteration
    /// restarts from the same `rng_state`. Old candidates are only gathered
    /// for rows that received a new candidate. A neighbor stops being
    /// unexplored only if it is among its row's new candidates.
    fn build(&mut self, graph: &mut NeighborHeap, rng_state: &[i64; 3], n_threads: usize) {
        let n_neighbors = graph.size;
        let size = self.size;
        let n_rows = self.active.len();
        let block = n_rows / n_threads + 1;
        let offset = |lanes: &[i64; 3], step: usize| lanes.map(|lane| lane + step as i64);
        for row in 0..n_rows {
            if self.active[row] {
                let range = row * size..(row + 1) * size;
                self.new_indices[range.clone()].fill(-1);
                self.new_priorities[range.clone()].fill(f32::INFINITY);
                self.old_indices[range.clone()].fill(-1);
                self.old_priorities[range].fill(f32::INFINITY);
            }
        }
        let mut buckets = vec![Vec::<(usize, i32)>::new(); n_threads * n_threads];
        for phase in 0..2_u8 {
            let want_flag = 1 - phase;
            let (indices, priorities) = if phase == 0 {
                (&mut self.new_indices, &mut self.new_priorities)
            } else {
                (&mut self.old_indices, &mut self.old_priorities)
            };
            let active = &self.active;
            let mut push = |row: usize, stream: &mut [i64; 3], index: i32| {
                let range = row * size..(row + 1) * size;
                checked_heap_push(
                    &mut priorities[range.clone()],
                    &mut indices[range],
                    tau_rand(stream),
                    index,
                );
            };
            for bucket in &mut buckets {
                bucket.clear();
            }
            for thread in 0..n_threads {
                let mut stream = offset(rng_state, usize::from(phase) * n_threads + thread);
                for row in (thread * block).min(n_rows)..((thread + 1) * block).min(n_rows) {
                    for slot in row * n_neighbors..(row + 1) * n_neighbors {
                        let other = graph.indices[slot];
                        if other < 0 || graph.flags[slot] != want_flag {
                            continue;
                        }
                        if phase == 0 || active[row] {
                            push(row, &mut stream, other);
                        }
                        if phase == 0 || active[other as usize] {
                            let owner = other as usize / block;
                            if owner == thread {
                                push(other as usize, &mut stream, row as i32);
                            } else {
                                buckets[thread * n_threads + owner]
                                    .push((other as usize, row as i32));
                            }
                        }
                    }
                }
            }
            for owner in 0..n_threads {
                let mut stream = offset(rng_state, (2 + usize::from(phase)) * n_threads + owner);
                for producer in 0..n_threads {
                    for &(row, other) in &buckets[producer * n_threads + owner] {
                        push(row, &mut stream, other);
                    }
                }
            }
            if phase == 0 {
                for (row, active) in self.active.iter_mut().enumerate() {
                    *active = self.new_indices[row * size..(row + 1) * size]
                        .iter()
                        .any(|&index| index >= 0);
                }
            }
        }
        for row in 0..n_rows {
            if !self.active[row] {
                continue;
            }
            let new = &self.new_indices[row * size..(row + 1) * size];
            for slot in row * n_neighbors..(row + 1) * n_neighbors {
                if new.contains(&graph.indices[slot]) {
                    graph.flags[slot] = 0;
                }
            }
        }
    }
}

impl Candidates {
    /// `new_build_candidates`, which the sparse search uses: each thread
    /// (a block of `n_rows / n_threads + 1` rows, its own copy of `rng_state`
    /// offset by the thread) scans every edge and draws a priority for each
    /// edge touching its block, gathering new and old candidates together.
    fn build_all(&mut self, graph: &mut NeighborHeap, rng_state: &[i64; 3], n_threads: usize) {
        let n_neighbors = graph.size;
        let size = self.size;
        let n_rows = self.active.len();
        self.new_indices.fill(-1);
        self.new_priorities.fill(f32::INFINITY);
        self.old_indices.fill(-1);
        self.old_priorities.fill(f32::INFINITY);
        let block = n_rows / n_threads + 1;
        for thread in 0..n_threads {
            let mut stream = rng_state.map(|lane| lane + thread as i64);
            let (start, end) = (thread * block, ((thread + 1) * block).min(n_rows));
            let owned = |row: usize| row >= start && row < end;
            for row in 0..n_rows {
                for slot in row * n_neighbors..(row + 1) * n_neighbors {
                    let other = graph.indices[slot];
                    if other < 0 || !(owned(row) || owned(other as usize)) {
                        continue;
                    }
                    let priority = tau_rand(&mut stream);
                    let (indices, priorities) = if graph.flags[slot] != 0 {
                        (&mut self.new_indices, &mut self.new_priorities)
                    } else {
                        (&mut self.old_indices, &mut self.old_priorities)
                    };
                    for (target, value) in [(row, other), (other as usize, row as i32)] {
                        if owned(target) {
                            let range = target * size..(target + 1) * size;
                            checked_heap_push(
                                &mut priorities[range.clone()],
                                &mut indices[range],
                                priority,
                                value,
                            );
                        }
                    }
                }
            }
        }
        for row in 0..n_rows {
            let new = &self.new_indices[row * size..(row + 1) * size];
            for slot in row * n_neighbors..(row + 1) * n_neighbors {
                if new.contains(&graph.indices[slot]) {
                    graph.flags[slot] = 0;
                }
            }
        }
    }
}

/// Join the leaves of the random projection forest into an empty graph.
///
/// The leaves are joined in blocks of `64 * n_threads`. Within a block, a
/// pair becomes an update when its distance is below the larger heap root of
/// its endpoints as of the start of the block. Each thread takes
/// `block / n_threads + 1` consecutive leaves and keeps at most
/// `32 * L * (L - 1) + 1` updates, where `L` is the largest leaf, so with
/// more than one thread the first threads can drop updates. The updates are
/// then applied in generation order.
fn join_leaves(
    graph: &mut NeighborHeap,
    distances: Distances<'_>,
    leaves: &[Vec<usize>],
    n_threads: usize,
    ceiling_share: bool,
) {
    let largest = leaves.iter().map(Vec::len).max().unwrap_or(0);
    let capacity = 32 * largest * largest.saturating_sub(1) + 1;
    let mut updates = Vec::new();
    for block in leaves.chunks(LEAF_BLOCK * n_threads) {
        updates.clear();
        // The sparse search gives each thread ceil(block / n_threads) leaves.
        let per_thread = if ceiling_share {
            block.len().div_ceil(n_threads).max(1)
        } else {
            block.len() / n_threads + 1
        };
        for thread_leaves in block.chunks(per_thread) {
            let mut kept = 0;
            for leaf in thread_leaves {
                for (position, &p) in leaf.iter().enumerate() {
                    for &q in &leaf[position + 1..] {
                        let threshold = graph.root_distance(p).max(graph.root_distance(q));
                        let (d, below) = distances.below(p, q, threshold);
                        if below && kept < capacity {
                            updates.push((p as i32, q as i32, d));
                            kept += 1;
                        }
                    }
                }
            }
        }
        apply_updates(graph, &updates);
    }
}

fn apply_updates(graph: &mut NeighborHeap, updates: &[(i32, i32, f32)]) -> usize {
    let mut changes = 0;
    for &(p, q, d) in updates {
        changes += usize::from(graph.push(p as usize, d, q, 1));
        changes += usize::from(graph.push(q as usize, d, p, 1));
    }
    changes
}

/// Fill rows that still have vacancies with random other rows.
fn fill_random(graph: &mut NeighborHeap, distances: Distances<'_>, rng_state: &mut [i64; 3]) {
    let n_rows = distances.data.n_rows;
    let size = graph.size;
    for row in 0..n_rows {
        if graph.indices[row * size] >= 0 {
            continue;
        }
        let present = graph.indices[row * size..(row + 1) * size]
            .iter()
            .filter(|&&index| index >= 0)
            .count();
        for _ in 0..size - present {
            let mut other = sample_absolute_vertex(rng_state, n_rows);
            if n_rows > 1 {
                while other == row {
                    other = sample_absolute_vertex(rng_state, n_rows);
                }
            }
            let d = distances.single(other, row);
            graph.push(row, d, other as i32, 1);
        }
    }
}

/// Generate and apply one iteration's local joins, returning the number of
/// heap changes.
///
/// Each thread generates the joins of `block / n_threads + 1` consecutive rows
/// of a block and stops once it holds its update capacity.
fn join_candidates(
    graph: &mut NeighborHeap,
    distances: Distances<'_>,
    candidates: &Candidates,
    n_threads: usize,
) -> usize {
    let n_rows = candidates.active.len();
    let size = candidates.size;
    let joins = (size * size) as f64 + (size * size.saturating_sub(1)) as f64 / 2.0;
    let capacity = (joins * ROW_BLOCK as f64 / n_threads as f64) as usize + 1024;
    let mut changes = 0;
    let mut updates = Vec::new();
    for block_start in (0..=n_rows / ROW_BLOCK).map(|block| block * ROW_BLOCK) {
        let block_end = n_rows.min(block_start + ROW_BLOCK);
        let per_thread = (block_end - block_start) / n_threads + 1;
        updates.clear();
        for thread_start in (block_start..block_end).step_by(per_thread) {
            let limit = updates.len() + capacity;
            for row in thread_start..block_end.min(thread_start + per_thread) {
                if updates.len() >= limit {
                    break;
                }
                let new = &candidates.new_indices[row * size..(row + 1) * size];
                let old = &candidates.old_indices[row * size..(row + 1) * size];
                for (position, &p) in new.iter().enumerate() {
                    if updates.len() >= limit {
                        break;
                    }
                    if p < 0 {
                        continue;
                    }
                    let threshold = graph.root_distance(p as usize);
                    let mut join = |candidates: &[i32]| {
                        join_row(
                            &mut updates,
                            limit,
                            graph,
                            distances,
                            p,
                            threshold,
                            candidates,
                        );
                    };
                    join(&new[position + 1..]);
                    join(old);
                }
            }
        }
        changes += apply_updates(graph, &updates);
    }
    changes
}

/// Compare `p` with `candidates`, four at a time while four consecutive slots
/// hold rows other than `p` and four more updates fit below `limit`.
fn join_row(
    updates: &mut Vec<(i32, i32, f32)>,
    limit: usize,
    graph: &NeighborHeap,
    distances: Distances<'_>,
    p: i32,
    threshold: f32,
    candidates: &[i32],
) {
    let emit = |updates: &mut Vec<(i32, i32, f32)>, q: i32, d: f32| {
        if d <= threshold.max(graph.root_distance(q as usize)) {
            updates.push((p, q, d));
        }
    };
    let mut position = 0;
    while position < candidates.len() {
        if updates.len() >= limit {
            break;
        }
        if let Some(&[q0, q1, q2, q3]) = candidates.get(position..position + 4)
            && distances.batched()
            && updates.len() + 4 <= limit
            && [q0, q1, q2, q3].iter().all(|&q| q >= 0 && q != p)
        {
            let group = [q0, q1, q2, q3];
            let d = distances.four(p as usize, group.map(|q| q as usize));
            for (q, d) in group.into_iter().zip(d) {
                emit(updates, q, d);
            }
            position += 4;
        } else {
            let q = candidates[position];
            if q >= 0 && q != p {
                emit(updates, q, distances.single(p as usize, q as usize));
            }
            position += 1;
        }
    }
}

/// Build the approximate `size`-neighbor graph (self excluded) of `data`.
///
/// `leaves` are the random projection forest's leaves in tree order. The
/// returned heaps are sorted by increasing search distance. `observe` sees the
/// unsorted heaps after each stage. `n_threads` is Numba's thread count.
#[allow(clippy::too_many_arguments)]
pub(crate) fn nn_descent(
    data: DenseRows<'_>,
    kind: SearchDistance,
    leaves: &[Vec<usize>],
    size: usize,
    rng_state: &mut [i64; 3],
    max_candidates: usize,
    n_iters: usize,
    delta: f64,
    n_threads: usize,
    mut observe: impl FnMut(Stage, &NeighborHeap),
) -> NeighborHeap {
    let distances = Distances {
        data,
        kind,
        sparse: None,
    };
    descend(
        distances,
        leaves,
        size,
        rng_state,
        (max_candidates, n_iters, delta),
        n_threads,
        false,
        &mut observe,
    )
}

/// [`nn_descent`] for sparse rows, as `sparse_nndescent.nn_descent` runs it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn nn_descent_sparse(
    rows: SparseRows<'_>,
    metric: SparseMetric,
    leaves: &[Vec<usize>],
    size: usize,
    rng_state: &mut [i64; 3],
    max_candidates: usize,
    n_iters: usize,
    delta: f64,
    n_threads: usize,
) -> NeighborHeap {
    let distances = Distances {
        data: DenseRows {
            data: &[],
            n_rows: rows.n_rows,
            n_features: rows.n_features,
            normalized_cosine: false,
        },
        kind: SearchDistance::Sparse(metric),
        sparse: Some(rows),
    };
    descend(
        distances,
        leaves,
        size,
        rng_state,
        (max_candidates, n_iters, delta),
        n_threads,
        true,
        &mut |_, _| {},
    )
}

#[allow(clippy::too_many_arguments)]
fn descend(
    distances: Distances<'_>,
    leaves: &[Vec<usize>],
    size: usize,
    rng_state: &mut [i64; 3],
    (max_candidates, n_iters, delta): (usize, usize, f64),
    n_threads: usize,
    sparse: bool,
    observe: &mut dyn FnMut(Stage, &NeighborHeap),
) -> NeighborHeap {
    let n_threads = n_threads.max(1);
    let n_rows = distances.data.n_rows;
    let mut graph = NeighborHeap::new(n_rows, size);
    join_leaves(&mut graph, distances, leaves, n_threads, sparse);
    observe(Stage::Leaves, &graph);
    fill_random(&mut graph, distances, rng_state);
    observe(Stage::RandomFill, &graph);

    let mut candidates = Candidates::new(n_rows, max_candidates);
    let stop = delta * size as f64 * n_rows as f64;
    for iteration in 1..=n_iters {
        if sparse {
            candidates.build_all(&mut graph, rng_state, n_threads);
        } else {
            candidates.build(&mut graph, rng_state, n_threads);
        }
        let changes = join_candidates(&mut graph, distances, &candidates, n_threads);
        observe(Stage::Iteration(iteration), &graph);
        if changes as f64 <= stop {
            break;
        }
    }
    graph.deheap_sort();
    graph
}

#[cfg(test)]
mod tests {
    #[test]
    fn avx_kernels_match_the_portable_order() {
        use super::{fused_dot_sixteen, fused_squared_sixteen, sixteen_lane_sum};
        use crate::approximate_neighbors::{
            approximate_squared_euclidean, approximate_squared_euclidean_portable,
        };
        let values: Vec<f32> = (0..400)
            .map(|i| ((i * 7919 % 997) as f32 - 498.0) / 37.0)
            .collect();
        for width in 0..=133 {
            let (a, b) = (&values[..width], &values[200..200 + width]);
            let dot = sixteen_lane_sum(a, b, |x, y, sum| x.mul_add(y, sum));
            let squared = sixteen_lane_sum(a, b, |x, y, sum| (x - y).mul_add(x - y, sum));
            assert_eq!(
                fused_dot_sixteen(a, b).to_bits(),
                dot.to_bits(),
                "dot {width}"
            );
            assert_eq!(
                fused_squared_sixteen(a, b).to_bits(),
                squared.to_bits(),
                "squared {width}"
            );
            assert_eq!(
                approximate_squared_euclidean(a, b).to_bits(),
                approximate_squared_euclidean_portable(a, b).to_bits(),
                "euclidean {width}"
            );
        }
    }

    use super::{checked_flagged_heap_push, siftdown};

    #[test]
    fn push_rejects_ties_with_the_root_and_duplicates() {
        let mut priorities = [f32::INFINITY; 3];
        let mut indices = [-1; 3];
        let mut flags = [0; 3];
        for (priority, index) in [(3.0, 7), (1.0, 8), (2.0, 9)] {
            assert!(checked_flagged_heap_push(
                &mut priorities,
                &mut indices,
                &mut flags,
                priority,
                index,
                1
            ));
        }
        // Expected values were checked against the reference's push.
        assert_eq!(priorities, [3.0, 2.0, 1.0]);
        assert_eq!(indices, [7, 9, 8]);
        // Equal to the root, and an existing index, are both rejected.
        assert!(!checked_flagged_heap_push(
            &mut priorities,
            &mut indices,
            &mut flags,
            3.0,
            10,
            1
        ));
        assert!(!checked_flagged_heap_push(
            &mut priorities,
            &mut indices,
            &mut flags,
            0.5,
            8,
            1
        ));
        // A smaller entry replaces the root and moves below the larger child.
        assert!(checked_flagged_heap_push(
            &mut priorities,
            &mut indices,
            &mut flags,
            0.5,
            11,
            0
        ));
        assert_eq!(priorities, [2.0, 0.5, 1.0]);
        assert_eq!(indices, [9, 11, 8]);
        assert_eq!(flags, [1, 0, 1]);
    }

    #[test]
    fn siftdown_prefers_the_left_child_on_ties() {
        let mut priorities = [1.0, 4.0, 4.0];
        let mut indices = [0, 1, 2];
        siftdown(&mut priorities, &mut indices, 0);
        assert_eq!(indices, [1, 0, 2]);
    }
}
