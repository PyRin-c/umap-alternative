//! Leaves of the NN-descent initialization forest as built by PyNNDescent
//! 0.7.0's hybrid forest for dense rows.
//!
//! Nodes too large for the local budget are split level by level across all
//! trees; a point's margins against up to four trees are computed together,
//! which changes their summation order. Smaller nodes are finished depth
//! first. Every split partitions the node's rows in place, so the leaves keep
//! the reference's row order.

use super::DenseRows;
use super::ReferenceMulAdd;
use super::projection::accumulate_projection;
use super::sparse_metric::SparseRows;

/// Margins and norms below this are treated as zero.
const EPS: f32 = 1.0e-8;
/// Nodes whose rows fit in this many bytes are finished depth first.
const LOCAL_SUBTREE_BYTES: usize = 1 << 20;
/// A depth-first node becomes a leaf once its work stack holds this many nodes.
const STACK_LIMIT: usize = 254;

#[derive(Clone, Copy)]
struct Node {
    tree: usize,
    start: usize,
    end: usize,
    seed: u64,
    depth: usize,
}

impl Node {
    fn size(self) -> usize {
        self.end - self.start
    }

    fn children(self, left: usize) -> (Self, Self) {
        let child = |start, end, seed| Self {
            tree: self.tree,
            start,
            end,
            seed,
            depth: self.depth + 1,
        };
        let mid = self.start + left;
        (
            child(self.start, mid, mix64(self.seed.wrapping_mul(2))),
            child(
                mid,
                self.end,
                mix64(self.seed.wrapping_mul(2).wrapping_add(1)),
            ),
        )
    }
}

fn mix64(x: u64) -> u64 {
    let x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Two distinct positions in `0..size` chosen by `seed`.
fn two_points(seed: u64, size: usize) -> (usize, usize) {
    let a = (mix64(seed) % size as u64) as usize;
    let mut b = (mix64(seed ^ 0x5851_f42d_4c95_7f2d) % (size as u64 - 1)) as usize;
    if b >= a {
        b += 1;
    }
    (a, b)
}

/// Whether `point` goes right. Near-zero margins are decided by the seed.
fn goes_right(margin: f32, seed: u64, point: usize) -> bool {
    if margin.abs() < EPS {
        mix64(seed ^ point as u64) & 1 == 1
    } else {
        // Only a positive margin goes left; a NaN margin goes right.
        margin.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
    }
}

/// The splitting hyperplane through two rows and its offset.
fn plane(data: DenseRows<'_>, p: usize, q: usize, angular: bool) -> (Vec<f32>, f32) {
    let (left, right) = (data.row(p), data.row(q));
    let width = left.len();
    if angular {
        let norm = |row: &[f32]| {
            let norm =
                accumulate_projection(width, 0.0, |i, sum| row[i].ref_mul_add(row[i], sum)).sqrt();
            if norm.abs() < EPS { 1.0 } else { norm }
        };
        let (left_scale, right_scale) = (1.0 / norm(left), 1.0 / norm(right));
        let mut normal: Vec<f32> = left
            .iter()
            .zip(right)
            .map(|(&a, &b)| a.ref_mul_add(left_scale, -(b * right_scale)))
            .collect();
        let normal_norm = norm(&normal);
        let scale = 1.0 / normal_norm;
        for value in &mut normal {
            *value *= scale;
        }
        (normal, 0.0)
    } else {
        let normal: Vec<f32> = left.iter().zip(right).map(|(a, b)| a - b).collect();
        let offset = accumulate_projection(width, 0.0, |i, sum| {
            normal[i].ref_mul_add(-(left[i] + right[i]) * 0.5, sum)
        });
        (normal, offset)
    }
}

/// Leaves of `n_trees` trees, tree by tree, each in its row order.
pub(super) fn reference_forest_leaves(
    data: DenseRows<'_>,
    scalar: u64,
    n_trees: usize,
    leaf_size: usize,
    max_depth: usize,
    angular: bool,
) -> Vec<Vec<usize>> {
    let n = data.n_rows;
    let width = data.n_features;
    let local_points = leaf_size.max(LOCAL_SUBTREE_BYTES / (4 * width).max(1));
    let mut perm: Vec<usize> = (0..n_trees).flat_map(|_| 0..n).collect();
    let mut leaf_mark = vec![false; n_trees * n];
    let mut assign = vec![usize::MAX; n_trees * n];
    let mut frontier: Vec<Node> = (0..n_trees)
        .map(|tree| Node {
            tree,
            start: 0,
            end: n,
            seed: mix64(scalar ^ mix64(tree as u64 + 1)),
            depth: 0,
        })
        .collect();
    let mut deferred = Vec::new();
    let mut sides = vec![false; n * n_trees];

    loop {
        let mut split = Vec::new();
        for node in frontier.drain(..) {
            let base = node.tree * n;
            let is_leaf = node.size() <= leaf_size || node.depth >= max_depth;
            if is_leaf {
                leaf_mark[base + node.start] = true;
            }
            if is_leaf || node.size() <= local_points {
                for &point in &perm[base + node.start..base + node.end] {
                    assign[base + point] = usize::MAX;
                }
                if !is_leaf {
                    deferred.push(node);
                }
            } else {
                split.push(node);
            }
        }
        if split.is_empty() {
            break;
        }
        for (s, node) in split.iter().enumerate() {
            let base = node.tree * n;
            for &point in &perm[base + node.start..base + node.end] {
                assign[base + point] = s;
            }
        }
        let planes: Vec<(Vec<f32>, f32)> = split
            .iter()
            .map(|node| {
                let base = node.tree * n + node.start;
                let (a, b) = two_points(node.seed, node.size());
                plane(data, perm[base + a], perm[base + b], angular)
            })
            .collect();

        for point in 0..n {
            let row = data.row(point);
            let mut tree = 0;
            while tree < n_trees {
                let mut group = [(0, 0); 4];
                let mut n_active = 0;
                while tree < n_trees && n_active < 4 {
                    let s = assign[tree * n + point];
                    if s != usize::MAX {
                        group[n_active] = (tree, s);
                        n_active += 1;
                    }
                    tree += 1;
                }
                for &(active, s) in &group[..n_active] {
                    let (normal, offset) = &planes[s];
                    debug_assert_eq!(row.len(), width);
                    let margin = if n_active == 4 {
                        super::nn_descent::fused_dot_sixteen(row, normal)
                    } else {
                        super::projection::fused_dot(row, normal, 0.0)
                    };
                    sides[point * n_trees + active] =
                        goes_right(margin + offset, split[s].seed, point);
                }
            }
        }

        let mut lefts = Vec::with_capacity(split.len());
        let mut rights = Vec::with_capacity(split.len());
        for node in split {
            let base = node.tree * n;
            let (mut lo, mut hi) = (base + node.start, base + node.end);
            while lo < hi {
                if sides[perm[lo] * n_trees + node.tree] {
                    hi -= 1;
                    perm.swap(lo, hi);
                } else {
                    lo += 1;
                }
            }
            let (left, right) = node.children(balanced_left(lo - base - node.start, node.size()));
            lefts.push(left);
            rights.push(right);
        }
        frontier = lefts;
        frontier.extend(rights);
    }

    for node in deferred {
        let range = node.tree * n..(node.tree + 1) * n;
        local_subtree(
            data,
            &mut perm[range.clone()],
            &mut leaf_mark[range],
            node,
            leaf_size,
            max_depth,
            angular,
        );
    }

    let mut leaves: Vec<Vec<usize>> = Vec::new();
    for (perm, marks) in perm.chunks_exact(n).zip(leaf_mark.chunks_exact(n)) {
        for (&point, &mark) in perm.iter().zip(marks) {
            if mark || leaves.is_empty() {
                leaves.push(Vec::new());
            }
            leaves.last_mut().expect("a leaf was started").push(point);
        }
    }
    leaves
}

/// A split that left every row on one side is cut in the middle instead.
fn balanced_left(left: usize, size: usize) -> usize {
    if left == 0 || left == size {
        size / 2
    } else {
        left
    }
}

/// Finish one node depth first, left subtrees before right ones.
fn local_subtree(
    data: DenseRows<'_>,
    perm: &mut [usize],
    leaf_mark: &mut [bool],
    root: Node,
    leaf_size: usize,
    max_depth: usize,
    angular: bool,
) {
    let width = data.n_features;
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        if node.size() <= leaf_size || node.depth >= max_depth || stack.len() >= STACK_LIMIT {
            leaf_mark[node.start] = true;
            continue;
        }
        let (a, b) = two_points(node.seed, node.size());
        let (normal, offset) = plane(data, perm[node.start + a], perm[node.start + b], angular);
        let (mut lo, mut hi) = (node.start, node.end);
        while lo < hi {
            let point = perm[lo];
            let row = data.row(point);
            debug_assert_eq!(row.len(), width);
            let margin = super::projection::fused_dot(&normal, row, offset);
            if goes_right(margin, node.seed, point) {
                hi -= 1;
                perm.swap(lo, hi);
            } else {
                lo += 1;
            }
        }
        let (left, right) = node.children(balanced_left(lo - node.start, node.size()));
        stack.push(right);
        stack.push(left);
    }
}

/// A sparse split's hyperplane (sorted columns and values) and offset.
struct SparsePlane {
    columns: Vec<usize>,
    values: Vec<f32>,
    offset: f32,
}

/// `_sparse_plane_fill` (no fastmath): the plane through two rows over their
/// union support, in float64 before each value is stored as float32. The
/// offset uses the unrounded differences.
fn sparse_plane(rows: SparseRows<'_>, p: usize, q: usize, angular: bool) -> SparsePlane {
    let ((pi, pv), (qi, qv)) = (rows.row(p), rows.row(q));
    let row_norm = |values: &[f32]| {
        let norm = values
            .iter()
            .fold(0.0_f64, |sum, &value| sum + f64::from(value * value))
            .sqrt();
        if norm.abs() < f64::from(EPS) {
            1.0
        } else {
            norm
        }
    };
    let (scale_p, scale_q) = if angular {
        (1.0 / row_norm(pv), 1.0 / row_norm(qv))
    } else {
        (1.0, 1.0)
    };
    let (mut i, mut j) = (0, 0);
    let mut columns = Vec::with_capacity(pi.len() + qi.len());
    let mut values = Vec::with_capacity(pi.len() + qi.len());
    let mut offset = 0.0_f64;
    let mut plane_norm = 0.0_f64;
    while i < pi.len() || j < qi.len() {
        let (column, a, b) = if j >= qi.len() || (i < pi.len() && pi[i] < qi[j]) {
            i += 1;
            (pi[i - 1], f64::from(pv[i - 1]) * scale_p, 0.0)
        } else if i >= pi.len() || qi[j] < pi[i] {
            j += 1;
            (qi[j - 1], 0.0, f64::from(qv[j - 1]) * scale_q)
        } else {
            i += 1;
            j += 1;
            (
                pi[i - 1],
                f64::from(pv[i - 1]) * scale_p,
                f64::from(qv[j - 1]) * scale_q,
            )
        };
        let h = a - b;
        columns.push(column);
        values.push(h as f32);
        offset -= h * (a + b) * 0.5;
        plane_norm += h * h;
    }
    if angular {
        let norm = plane_norm.sqrt();
        let norm = if norm.abs() < f64::from(EPS) {
            1.0
        } else {
            norm
        };
        for value in &mut values {
            *value = (f64::from(*value) / norm) as f32;
        }
        SparsePlane {
            columns,
            values,
            offset: 0.0,
        }
    } else {
        SparsePlane {
            columns,
            values,
            offset: offset as f32,
        }
    }
}

/// `_sparse_margin` plus the offset: float32 products over the shared
/// columns, in order, without fusing.
fn sparse_margin(rows: SparseRows<'_>, point: usize, plane: &SparsePlane) -> f32 {
    let (indices, values) = rows.row(point);
    let (mut i, mut a) = (0, 0);
    let mut margin = 0.0_f32;
    while i < indices.len() && a < plane.columns.len() {
        if indices[i] == plane.columns[a] {
            margin += values[i] * plane.values[a];
            i += 1;
            a += 1;
        } else if indices[i] < plane.columns[a] {
            i += 1;
        } else {
            a += 1;
        }
    }
    margin + plane.offset
}

/// Partition `perm[start..end]` in place by the plane through two of its rows.
fn sparse_partition(
    rows: SparseRows<'_>,
    perm: &mut [usize],
    start: usize,
    end: usize,
    node: Node,
    angular: bool,
) -> usize {
    let (a, b) = two_points(node.seed, node.size());
    let plane = sparse_plane(rows, perm[start + a], perm[start + b], angular);
    let (mut lo, mut hi) = (start, end);
    while lo < hi {
        let point = perm[lo];
        if goes_right(sparse_margin(rows, point, &plane), node.seed, point) {
            hi -= 1;
            perm.swap(lo, hi);
        } else {
            lo += 1;
        }
    }
    balanced_left(lo - start, node.size())
}

/// Leaves of the hybrid forest for sparse rows (PyNNDescent's CSR path).
/// Nodes too large for the local budget split level by level, the rest
/// depth first, with the same seeds and partitions as the dense forest.
pub(super) fn sparse_forest_leaves(
    rows: SparseRows<'_>,
    scalar: u64,
    n_trees: usize,
    leaf_size: usize,
    max_depth: usize,
    angular: bool,
) -> Vec<Vec<usize>> {
    let n = rows.n_rows;
    let nnz = rows.indptr[n];
    let row_bytes = ((8.0 * nnz as f64 / n.max(1) as f64) as usize).max(1);
    let local_points = leaf_size.max(LOCAL_SUBTREE_BYTES / row_bytes);
    let mut perm: Vec<usize> = (0..n_trees).flat_map(|_| 0..n).collect();
    let mut leaf_mark = vec![false; n_trees * n];
    let mut frontier: Vec<Node> = (0..n_trees)
        .map(|tree| Node {
            tree,
            start: 0,
            end: n,
            seed: mix64(scalar ^ mix64(tree as u64 + 1)),
            depth: 0,
        })
        .collect();
    let mut deferred = Vec::new();
    loop {
        let mut split = Vec::new();
        for node in frontier.drain(..) {
            let base = node.tree * n;
            let is_leaf = node.size() <= leaf_size || node.depth >= max_depth;
            if is_leaf {
                leaf_mark[base + node.start] = true;
            } else if node.size() <= local_points {
                deferred.push(node);
            } else {
                split.push(node);
            }
        }
        if split.is_empty() {
            break;
        }
        let mut lefts = Vec::with_capacity(split.len());
        let mut rights = Vec::with_capacity(split.len());
        for node in split {
            let base = node.tree * n;
            let left = sparse_partition(
                rows,
                &mut perm,
                base + node.start,
                base + node.end,
                node,
                angular,
            );
            let (left, right) = node.children(left);
            lefts.push(left);
            rights.push(right);
        }
        frontier = lefts;
        frontier.extend(rights);
    }
    for root in deferred {
        let range = root.tree * n..(root.tree + 1) * n;
        let (perm, marks) = (&mut perm[range.clone()], &mut leaf_mark[range]);
        let mut stack = vec![root];
        while let Some(node) = stack.pop() {
            if node.size() <= leaf_size || node.depth >= max_depth || stack.len() >= STACK_LIMIT {
                marks[node.start] = true;
                continue;
            }
            let left = sparse_partition(rows, perm, node.start, node.end, node, angular);
            let (left, right) = node.children(left);
            stack.push(right);
            stack.push(left);
        }
    }
    let mut leaves: Vec<Vec<usize>> = Vec::new();
    for (perm, marks) in perm.chunks_exact(n).zip(leaf_mark.chunks_exact(n)) {
        for (&point, &mark) in perm.iter().zip(marks) {
            if mark || leaves.is_empty() {
                leaves.push(Vec::new());
            }
            leaves.last_mut().expect("a leaf was started").push(point);
        }
    }
    leaves
}
