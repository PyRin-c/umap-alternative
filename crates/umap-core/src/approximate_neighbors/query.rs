use super::ReferenceMulAdd;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::num::NonZeroUsize;

use super::nn_descent::NeighborHeap;
use super::projection::{angular_margin, partition_rows, prepared_margin, projection_pivots};
use super::pynnd_metric::PynndMetric;
use super::sparse_metric::{SparseMetric, SparseRow, SparseRows};
use super::{
    ApproximateSearchError, DenseRows, RankedNeighbors, TrainingNeighbor, Tree,
    approximate_squared_euclidean, cosine,
};
use crate::neighbors::{DistanceMetric, Neighbor};
use crate::rng::{Mt19937, draw_negative_seed, sample_absolute_vertex};

/// Approximate Euclidean queries over a supplied training graph.
///
/// The index uses an unpruned symmetric union of the supplied directed links.
/// Entry points are random by default. A caller may also prepare one native
/// projection tree to seed the same walk. The output fits the ranked query
/// handoff.
pub struct DenseApproximateQueryIndex<'a> {
    data: DenseRows<'a>,
    search: PreparedQuery,
}

/// The distance a prepared search walks with: a named metric or one of
/// PyNNDescent's generic-path metrics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum SearchMetric {
    Named(DistanceMetric),
    Pynnd(PynndMetric),
    /// A sparse search, which walks with [`PreparedQuery::query_sparse`].
    Sparse(SparseMetric),
}

impl SearchMetric {
    fn distance(self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Self::Named(metric) => query_distance(metric, a, b),
            Self::Pynnd(metric) => metric.distance(a, b),
            Self::Sparse(_) => unreachable!("sparse rows have their own walk"),
        }
    }

    fn is_angular(self) -> bool {
        match self {
            Self::Named(metric) => metric.is_angular(),
            Self::Pynnd(metric) => metric.is_angular(),
            Self::Sparse(metric) => metric.is_angular(),
        }
    }

    /// `dist(a, b) < edge` as `diversify` compares: PyNNDescent's generic
    /// distances return float64 and are not rounded first.
    fn closer_than(self, a: &[f32], b: &[f32], edge: f32) -> bool {
        match self {
            Self::Named(metric) => query_distance(metric, a, b) < edge,
            Self::Pynnd(metric) => metric.raw_distance(a, b) < f64::from(edge),
            Self::Sparse(_) => unreachable!("sparse rows have their own diversify"),
        }
    }
}

pub(super) struct PreparedQuery {
    edges: Vec<Vec<usize>>,
    metric: SearchMetric,
    training_width: usize,
    edge_floor: f64,
    rng: [i64; 3],
    tree: Option<Tree>,
    prepared_positions: Option<Vec<usize>>,
    /// The row at each prepared position (the inverse of `prepared_positions`).
    prepared_rows: Option<Vec<usize>>,
}

impl<'a> DenseApproximateQueryIndex<'a> {
    /// Build a query index from a flat, row-major training neighbor graph.
    ///
    /// `-1` denotes a missing neighbor. Self links are omitted and repeated
    /// edges coalesce. The training width also caps the number of draws used
    /// to seed each held-out query. If supplied, `squared_distances` must align
    /// with the indices and uses the same units as the search priority. With
    /// `None`, the index computes its minimum edge distance from the features.
    pub fn from_training_graph(
        training: &'a [f32],
        n_rows: usize,
        n_features: usize,
        indices: &[i32],
        training_width: usize,
        seed: u32,
        squared_distances: Option<&[f32]>,
    ) -> Result<Self, ApproximateSearchError> {
        let data = DenseRows::training(training, n_rows, n_features)?;
        let (edges, edge_floor) = build_edges(data, indices, training_width, squared_distances)?;

        let mut search = PreparedQuery {
            edges,
            metric: SearchMetric::Named(DistanceMetric::Euclidean),
            training_width,
            edge_floor,
            rng: query_stream(seed, n_rows),
            tree: None,
            prepared_positions: None,
            prepared_rows: None,
        };
        search.order_edges();
        Ok(Self { data, search })
    }

    /// Replace the walk's links with live training offers.
    ///
    /// The live offer width controls the layout of these rows. It leaves the
    /// entry draw limit from the exported training graph in place. Self links,
    /// vacancies and optional squared distances follow [Self::from_training_graph].
    pub fn with_live_training_offers(
        mut self,
        indices: &[i32],
        offer_width: usize,
        squared_distances: Option<&[f32]>,
    ) -> Result<Self, ApproximateSearchError> {
        (self.search.edges, self.search.edge_floor) =
            build_edges(self.data, indices, offer_width, squared_distances)?;
        self.search.order_edges();
        Ok(self)
    }

    /// Prepare one Euclidean projection tree with a caller-selected seed.
    ///
    /// The native tree is built independently of the supplied training links.
    /// Its pivots use the Rust projection builder's random stream. Queries
    /// offer the selected leaf's rows to the result heap and frontier.
    pub fn with_projection_tree(mut self, seed: u32, leaf_size: NonZeroUsize) -> Self {
        let mut rng = Mt19937::new(seed);
        self.search.tree = Some(Tree::build(
            self.data,
            DistanceMetric::Euclidean,
            (0..self.data.n_rows).collect(),
            leaf_size.get(),
            &mut rng,
        ));
        self.search.prepared_rows = None;
        if self.search.prepared_positions.take().is_some() {
            self.search.order_edges();
        }
        self
    }

    /// Prepare one Euclidean tree from pairs of unsigned projection words.
    ///
    /// The root uses slot zero. The children of slot `i` use slots
    /// `2 * i + 1` and `2 * i + 2`. A leaf at capacity or the depth limit
    /// leaves its slot unused and preserves the sibling's position.
    ///
    /// A degenerate split becomes a leaf. Supply the words for the desired
    /// tree, since training and prepared-query pivots can differ. The split
    /// direction sets the prepared graph order: visit left leaves first,
    /// with original row order within each leaf.
    ///
    /// Each query batch restarts its tie stream. When it reaches a split
    /// with a float32 projection margin of magnitude at most 1e-8, it
    /// uses the low bit of the next draw to choose the branch.
    pub fn with_projection_words(
        mut self,
        words: &[[u64; 2]],
        leaf_size: NonZeroUsize,
        max_depth: u8,
    ) -> Result<Self, ApproximateSearchError> {
        let tree = build_word_tree(
            self.data,
            (0..self.data.n_rows).collect(),
            leaf_size.get(),
            max_depth,
            words,
            0,
        )?;
        self.search.set_prepared_tree(tree, self.data.n_rows);
        Ok(self)
    }

    /// Search the supplied graph using a squared-distance priority queue.
    ///
    /// The entry stream restarts at the beginning of each call and advances
    /// across its rows. Repeated entry points consume attempts. Missing ranks
    /// are returned as `(-1, +inf)` so the result can feed
    /// `transform_ranked_neighbors_graph`.
    ///
    /// A frontier point must beat the current cutoff strictly. Epsilon
    /// expands the worst retained squared distance by a fraction of its gap
    /// from the smallest squared non-self training edge. The cutoff rounds
    /// to the same precision as the squared priorities.
    pub fn query(
        &self,
        queries: &[f32],
        n_query_rows: usize,
        width: usize,
        epsilon: f64,
    ) -> Result<RankedNeighbors, ApproximateSearchError> {
        let queries = DenseRows::new(queries, n_query_rows, self.data.n_features)?;
        self.search.query(self.data, queries, width, epsilon)
    }
}

impl PreparedQuery {
    /// Prepare the search from refined ranks (the metrics without a
    /// PyNNDescent search distance). The degree limit and distances are this
    /// crate's own.
    pub(super) fn from_ranks(
        data: DenseRows<'_>,
        ranks: &[Vec<TrainingNeighbor>],
        training_width: usize,
        rng: [i64; 3],
        metric: DistanceMetric,
    ) -> Self {
        let distance = |left, right| query_distance(metric, data.row(left), data.row(right));
        let mut in_degree = vec![0_usize; data.n_rows];
        let mut edges = vec![Vec::new(); data.n_rows];
        let mut edge_floor = f32::INFINITY;
        let mut retained = Vec::with_capacity(training_width);
        for (row, candidates) in ranks.iter().enumerate() {
            retained.clear();
            for candidate in candidates {
                let other = candidate.index();
                if other == row {
                    continue;
                }
                in_degree[other] += 1;
                let edge = distance(row, other);
                if retained.iter().any(|&prior| distance(prior, other) < edge) {
                    continue;
                }
                edge_floor = edge_floor.min(edge);
                retained.push(other);
                edges[row].push(other);
                edges[other].push(row);
            }
        }
        let degree_limit = training_width
            .saturating_add(1)
            .saturating_mul(3)
            .div_ceil(2);
        for (row, neighbors) in edges.iter_mut().enumerate() {
            neighbors.sort_unstable();
            neighbors.dedup();
            if neighbors.len() > degree_limit {
                neighbors.select_nth_unstable_by_key(degree_limit, |&other| {
                    (distance(row, other).to_bits(), other)
                });
                neighbors.truncate(degree_limit);
            }
        }
        Self::with_edges(
            data,
            edges,
            in_degree,
            edge_floor,
            training_width,
            rng,
            SearchMetric::Named(metric),
        )
    }

    fn with_edges(
        data: DenseRows<'_>,
        edges: Vec<Vec<usize>>,
        in_degree: Vec<usize>,
        edge_floor: f32,
        training_width: usize,
        rng: [i64; 3],
        metric: SearchMetric,
    ) -> Self {
        let mut search = Self {
            edges,
            metric,
            training_width,
            edge_floor: if edge_floor.is_finite() {
                f64::from(edge_floor)
            } else {
                0.0
            },
            rng: warm_query_stream(rng, data.n_rows),
            tree: None,
            prepared_positions: None,
            prepared_rows: None,
        };
        let tree = build_search_tree(
            data,
            &in_degree,
            (0..data.n_rows).collect(),
            metric.is_angular(),
        );
        search.set_prepared_tree(tree, data.n_rows);
        search
    }

    /// Prepare the search as PyNNDescent 0.7 does from its sorted NN-descent
    /// heaps (`graph`), whose distances are search distances.
    pub(super) fn from_refinement(
        data: DenseRows<'_>,
        graph: &NeighborHeap,
        training_width: usize,
        rng: [i64; 3],
        metric: SearchMetric,
    ) -> Self {
        let (edges, in_degree, edge_floor) = search_edges(
            data.n_rows,
            graph,
            training_width,
            |other, retained, edge| metric.closer_than(data.row(other), data.row(retained), edge),
        );
        Self::with_edges(
            data,
            edges,
            in_degree,
            edge_floor,
            training_width,
            rng,
            metric,
        )
    }

    /// Prepare the search over sparse rows as PyNNDescent 0.7 does.
    pub(super) fn from_sparse_refinement(
        rows: SparseRows<'_>,
        graph: &NeighborHeap,
        training_width: usize,
        rng: [i64; 3],
        metric: SparseMetric,
    ) -> Self {
        let n_rows = rows.n_rows;
        let (edges, in_degree, edge_floor) =
            search_edges(n_rows, graph, training_width, |other, retained, edge| {
                metric.raw_distance(rows.row(other), rows.row(retained)) < f64::from(edge)
            });
        let mut search = Self {
            edges,
            metric: SearchMetric::Sparse(metric),
            training_width,
            edge_floor: if edge_floor.is_finite() {
                f64::from(edge_floor)
            } else {
                0.0
            },
            rng: warm_query_stream(rng, n_rows),
            tree: None,
            prepared_positions: None,
            prepared_rows: None,
        };
        let tree = hub_split(
            &SparseHub(rows),
            &in_degree,
            (0..n_rows).collect(),
            metric.is_angular(),
            0,
        );
        search.set_prepared_tree(tree, n_rows);
        search
    }

    /// The sparse index's `search_closure`. The leaf rows all seed the walk,
    /// random rows top it up to `min(k, n_neighbors)`, distances take the
    /// candidate row first, and the bound is `(1 + epsilon)` times the worst
    /// retained distance.
    pub(super) fn query_sparse(
        &self,
        data: SparseRows<'_>,
        queries: SparseRows<'_>,
        width: usize,
        epsilon: f64,
    ) -> Result<RankedNeighbors, ApproximateSearchError> {
        let SearchMetric::Sparse(metric) = self.metric else {
            unreachable!("a sparse walk needs a sparse metric");
        };
        if width == 0 {
            return Err(ApproximateSearchError::RankShape);
        }
        let (Some(tree), Some(positions), Some(rows_at)) = (
            &self.tree,
            self.prepared_positions.as_deref(),
            self.prepared_rows.as_deref(),
        ) else {
            unreachable!("a sparse search is always prepared");
        };
        let mut ranks = RankedNeighbors::with_capacity(queries.n_rows, width)?;
        let mut rng = self.rng;
        let mut seen = vec![usize::MAX; data.n_rows];
        let missing = Neighbor {
            index: usize::MAX,
            distance: f32::INFINITY,
        };
        let mut heap = vec![missing; width];
        let mut seeds = BinaryHeap::new();
        let scale = (1.0 + epsilon) as f32;
        for row in 0..queries.n_rows {
            let query = queries.row(row);
            heap.fill(missing);
            seeds.clear();
            let distance = |index: usize| metric.query_distance(data.row(index), query);
            let leaf = sparse_leaf(tree, query, &mut rng);
            let offer = |index: usize, heap: &mut Vec<Neighbor>, seeds: &mut BinaryHeap<_>| {
                let d = distance(index);
                if d < heap[0].distance {
                    sift_down(heap, Neighbor { index, distance: d });
                }
                seeds.push(Reverse((order_key(d), positions[index], index)));
            };
            for &index in leaf {
                seen[index] = row;
                offer(index, &mut heap, &mut seeds);
            }
            for _ in leaf.len()..width.min(self.training_width) {
                let index = rows_at[sample_absolute_vertex(&mut rng, data.n_rows)];
                if seen[index] != row {
                    seen[index] = row;
                    offer(index, &mut heap, &mut seeds);
                }
            }
            let mut bound = scale * heap[0].distance;
            let mut next = seeds.pop();
            while let Some(Reverse((key, _, vertex))) = next {
                if from_order_key(key) >= bound {
                    break;
                }
                for &candidate in &self.edges[vertex] {
                    if seen[candidate] == row {
                        continue;
                    }
                    seen[candidate] = row;
                    let d = distance(candidate);
                    if d < bound {
                        if d < heap[0].distance {
                            sift_down(
                                &mut heap,
                                Neighbor {
                                    index: candidate,
                                    distance: d,
                                },
                            );
                        }
                        seeds.push(Reverse((order_key(d), positions[candidate], candidate)));
                        bound = scale * heap[0].distance;
                    }
                }
                next = seeds.pop();
            }
            finish_query_row(&mut ranks, &mut heap, self.metric);
        }
        Ok(ranks)
    }

    pub(super) fn debug_graph(&self) -> (&[Vec<usize>], Option<&[usize]>) {
        (&self.edges, self.prepared_positions.as_deref())
    }

    fn order_edges(&mut self) {
        let positions = self.prepared_positions.as_deref();
        for row in &mut self.edges {
            row.sort_unstable_by_key(|&index| positions.map_or(index, |map| map[index]));
            row.dedup();
        }
    }

    fn set_prepared_tree(&mut self, mut tree: Tree, n_rows: usize) {
        let mut positions = vec![0; n_rows];
        let mut next = 0;
        pack_leaves(&mut tree, &mut positions, &mut next);
        let mut rows = vec![0; n_rows];
        for (row, &position) in positions.iter().enumerate() {
            rows[position] = row;
        }
        self.tree = Some(tree);
        self.prepared_positions = Some(positions);
        self.prepared_rows = Some(rows);
        self.order_edges();
    }

    pub(super) fn query(
        &self,
        data: DenseRows<'_>,
        queries: DenseRows<'_>,
        width: usize,
        epsilon: f64,
    ) -> Result<RankedNeighbors, ApproximateSearchError> {
        if !epsilon.is_finite() || epsilon < 0.0 {
            return Err(ApproximateSearchError::InvalidEpsilon);
        }
        if width == 0 {
            return Err(ApproximateSearchError::RankShape);
        }
        // A prepared search treats epsilon values that round to zero at
        // priority precision as zero, including in the underfilled walk.
        let epsilon = if self.tree.is_some() && epsilon as f32 == 0.0 {
            0.0
        } else {
            epsilon
        };

        let mut ranks = RankedNeighbors::with_capacity(queries.n_rows, width)?;
        if queries.n_rows == 0 {
            return Ok(ranks);
        }
        let mut rng = self.rng;
        let mut seen = vec![usize::MAX; data.n_rows];
        let missing = Neighbor {
            index: usize::MAX,
            distance: f32::INFINITY,
        };
        let mut result_heap = vec![missing; width];
        let mut frontier = BinaryHeap::new();
        let mut vacant_candidates = Vec::new();
        let mut unseen_edges = Vec::new();
        // PyNNDescent computes groups of four unseen links with its batched
        // squared-Euclidean or dot kernel; from 16 features their sums differ.
        let batched_euclidean =
            self.metric == SearchMetric::Named(DistanceMetric::Euclidean) && data.n_features >= 16;
        let groups_of_four = data.batches_cosine() || batched_euclidean;
        let positions = self.prepared_positions.as_deref();
        let priority = |point: Neighbor| {
            let position = positions.map_or(point.index, |map| map[point.index]);
            Reverse((order_key(point.distance), position, point.index))
        };
        let search_bound = |distance: f32| {
            if distance.is_infinite() {
                distance
            } else {
                let distance = f64::from(distance);
                (distance + epsilon * (distance - self.edge_floor)) as f32
            }
        };
        let margin = margin_for(self.metric.is_angular());
        let normalized;
        let cosine = self.metric == SearchMetric::Named(DistanceMetric::Cosine);
        let query_data = if cosine {
            normalized = cosine::normalized_queries(queries.data, queries.n_features);
            normalized.as_slice()
        } else {
            queries.data
        };
        let mut last_packed_row = None;
        for (row, query) in query_data.chunks_exact(queries.n_features).enumerate() {
            if cosine
                && query.iter().all(|&value| value == 0.0)
                && cosine::squared_query_norm(queries.row(row)) == 0.0
            {
                // The empty heap's -1 index addresses the final packed training row.
                let last = *last_packed_row.get_or_insert_with(|| {
                    positions
                        .and_then(|map| map.iter().position(|&p| p == data.n_rows - 1))
                        .unwrap_or(data.n_rows - 1) as i32
                });
                ranks.indices.extend(std::iter::repeat_n(last, width));
                ranks.distances.extend(std::iter::repeat_n(1.0, width));
                continue;
            }
            result_heap.fill(missing);
            frontier.clear();
            let visit = |seen: &mut [usize], index: usize, batched: bool| {
                if seen[index] == row {
                    return Ok(None);
                }
                seen[index] = row;
                let distance = if batched {
                    if batched_euclidean {
                        super::nn_descent::fused_squared_sixteen(query, data.row(index))
                    } else {
                        cosine::batched_priority(query, data.row(index))
                    }
                } else {
                    self.metric.distance(query, data.row(index))
                };
                // PyNNDescent's generic metrics can be infinite (Jaccard
                // without shared support); the walk then ranks them last.
                if !distance.is_finite() && !matches!(self.metric, SearchMetric::Pynnd(_)) {
                    return Err(ApproximateSearchError::NonFiniteDistance {
                        row,
                        candidate: index,
                    });
                }
                Ok(Some(Neighbor { index, distance }))
            };
            if let Some(tree) = &self.tree {
                let leaf = if positions.is_some() {
                    prepared_leaf(tree, data, query, &mut rng, margin)
                } else {
                    tree.leaf(data, DistanceMetric::Euclidean, query)
                };
                let mut initial = 0;
                for &index in leaf {
                    if let Some(point) = visit(&mut seen, index, false)? {
                        initial += 1;
                        if point.distance < result_heap[0].distance {
                            sift_down(&mut result_heap, point);
                        }
                        if leaf.len() != data.n_rows {
                            frontier.push(priority(point));
                        }
                    }
                }
                // pynndescent tops up a leaf smaller than min(k, n_neighbors)
                // with random rows of its prepared order, from the stream
                // the batch shares. A repeated row still uses up a draw.
                for _ in initial..width.min(self.training_width) {
                    let position = sample_absolute_vertex(&mut rng, data.n_rows);
                    let index = self
                        .prepared_rows
                        .as_ref()
                        .map_or(position, |rows| rows[position]);
                    if let Some(point) = visit(&mut seen, index, false)? {
                        if point.distance < result_heap[0].distance {
                            sift_down(&mut result_heap, point);
                        }
                        frontier.push(priority(point));
                    }
                }
            } else {
                for _ in 0..width.min(self.training_width) {
                    let index = sample_absolute_vertex(&mut rng, data.n_rows);
                    if let Some(point) = visit(&mut seen, index, false)? {
                        sift_down(&mut result_heap, point);
                        frontier.push(priority(point));
                    }
                }
            }
            let mut bound = search_bound(result_heap[0].distance);
            while let Some(Reverse((distance, _, index))) = frontier.pop() {
                if from_order_key(distance) >= bound {
                    break;
                }
                let edges = &self.edges[index];
                let (candidates, batched_len) = if groups_of_four {
                    unseen_edges.clear();
                    unseen_edges.extend(
                        edges
                            .iter()
                            .copied()
                            .filter(|&candidate| seen[candidate] != row),
                    );
                    (unseen_edges.as_slice(), unseen_edges.len() / 4 * 4)
                } else {
                    (edges.as_slice(), 0)
                };
                if epsilon == 0.0 && bound.is_infinite() {
                    vacant_candidates.clear();
                    for (i, &candidate) in candidates.iter().enumerate() {
                        if let Some(point) = visit(&mut seen, candidate, i < batched_len)? {
                            vacant_candidates.push(point);
                        }
                    }
                    // The zero-epsilon, underfilled walk offers the first two
                    // candidates of each complete group of four, and every
                    // tail candidate. Once full, normal offers resume.
                    let grouped = vacant_candidates.len() / 4 * 4;
                    for (position, &point) in vacant_candidates.iter().enumerate() {
                        if bound.is_infinite() && position < grouped && position % 4 >= 2 {
                            continue;
                        }
                        if point.distance < bound {
                            sift_down(&mut result_heap, point);
                            bound = result_heap[0].distance;
                            frontier.push(priority(point));
                        }
                    }
                    // Prepared entry ends this pass even if its nearest row
                    // had no unseen links. Random entry can try another row.
                    if bound.is_infinite() && (positions.is_some() || !vacant_candidates.is_empty())
                    {
                        break;
                    }
                    continue;
                }
                for (i, &candidate) in candidates.iter().enumerate() {
                    if let Some(point) = visit(&mut seen, candidate, i < batched_len)?
                        && point.distance < bound
                    {
                        if point.distance < result_heap[0].distance {
                            sift_down(&mut result_heap, point);
                            bound = search_bound(result_heap[0].distance);
                        }
                        frontier.push(priority(point));
                    }
                }
            }
            finish_query_row(&mut ranks, &mut result_heap, self.metric);
        }
        Ok(ranks)
    }
}

fn query_stream(seed: u32, n_rows: usize) -> [i64; 3] {
    let mut caller = Mt19937::new(seed);
    draw_negative_seed(|| caller.next_u32());
    warm_query_stream(draw_negative_seed(|| caller.next_u32()), n_rows)
}

fn warm_query_stream(mut rng: [i64; 3], n_rows: usize) -> [i64; 3] {
    for _ in 0..10 {
        sample_absolute_vertex(&mut rng, n_rows);
    }
    rng
}

fn query_distance(metric: DistanceMetric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        DistanceMetric::Euclidean => approximate_squared_euclidean(a, b),
        DistanceMetric::Cosine => cosine::priority(a, b),
        _ => metric.distance(a, b),
    }
}

fn finish_query_row(ranks: &mut RankedNeighbors, heap: &mut [Neighbor], metric: SearchMetric) {
    for end in (1..heap.len()).rev() {
        let replacement = heap[end];
        heap[end] = heap[0];
        sift_down(&mut heap[..end], replacement);
    }
    for neighbor in heap {
        ranks.indices.push(if neighbor.index == usize::MAX {
            -1
        } else {
            neighbor.index as i32
        });
        ranks.distances.push(match metric {
            SearchMetric::Named(DistanceMetric::Euclidean) => neighbor.distance.sqrt(),
            SearchMetric::Named(DistanceMetric::Cosine) => cosine::distance(neighbor.distance),
            SearchMetric::Pynnd(metric) if neighbor.index != usize::MAX => {
                metric.correct(neighbor.distance)
            }
            SearchMetric::Sparse(metric) if neighbor.index != usize::MAX => {
                metric.correct(neighbor.distance)
            }
            _ => neighbor.distance,
        });
    }
}

fn build_edges(
    data: DenseRows<'_>,
    indices: &[i32],
    width: usize,
    squared_distances: Option<&[f32]>,
) -> Result<(Vec<Vec<usize>>, f64), ApproximateSearchError> {
    let n_rows = data.n_rows;
    if width == 0
        || n_rows.checked_mul(width) != Some(indices.len())
        || squared_distances.is_some_and(|distances| distances.len() != indices.len())
    {
        return Err(ApproximateSearchError::RankShape);
    }
    let mut edges = vec![Vec::new(); n_rows];
    let mut edge_floor = f32::INFINITY;
    for (row, neighbors) in indices.chunks_exact(width).enumerate() {
        for (offset, &index) in neighbors.iter().enumerate() {
            if index == -1 || index == row as i32 {
                continue;
            }
            let position = row * width + offset;
            if index < 0 || index as usize >= n_rows {
                return Err(ApproximateSearchError::InvalidSeed { position, index });
            }
            let column = index as usize;
            let distance = squared_distances.map_or_else(
                || approximate_squared_euclidean(data.row(row), data.row(column)),
                |distances| distances[position],
            );
            if !distance.is_finite() || distance < 0.0 {
                return Err(ApproximateSearchError::InvalidEdgeDistance { position });
            }
            edge_floor = edge_floor.min(distance);
            edges[row].push(column);
            edges[column].push(row);
        }
    }
    Ok((
        edges,
        if edge_floor.is_finite() {
            f64::from(edge_floor)
        } else {
            0.0
        },
    ))
}

fn pack_leaves(tree: &mut Tree, positions: &mut [usize], next: &mut usize) {
    match tree {
        Tree::Leaf(rows) => {
            rows.sort_unstable();
            for &row in rows.iter() {
                positions[row] = *next;
                *next += 1;
            }
        }
        Tree::Split { left, right, .. }
        | Tree::Balanced { left, right }
        | Tree::Planar { left, right, .. }
        | Tree::SparsePlanar { left, right, .. } => {
            pack_leaves(left, positions, next);
            pack_leaves(right, positions, next);
        }
    }
}

/// PyNNDescent 0.7's search graph from its sorted NN-descent heaps, whose
/// distances are search distances: `diversify` with probability one, then
/// `build_search_graph`. `closer(other, retained, edge)` is `diversify`'s
/// `dist(other, retained) < edge`. Returns the links of each row in column
/// order, the in-degrees of the heaps and the smallest forward distance.
pub(super) fn search_edges(
    n_rows: usize,
    graph: &NeighborHeap,
    training_width: usize,
    closer: impl Fn(usize, usize, f32) -> bool,
) -> (Vec<Vec<usize>>, Vec<usize>, f32) {
    let size = graph.size;
    let mut in_degree = vec![0_usize; n_rows];
    // `diversify` with probability one. Scanning a row by increasing
    // stored distance, a neighbor is dropped when a retained one (other
    // than a duplicate of the row's point) is closer to it than the row's
    // point is. Zero distances then become float32 epsilon.
    let mut forward: Vec<Vec<(usize, f32)>> = Vec::with_capacity(n_rows);
    for row in 0..n_rows {
        let indices = &graph.indices[row * size..(row + 1) * size];
        let distances = &graph.distances[row * size..(row + 1) * size];
        for &other in indices.iter().filter(|&&other| other >= 0) {
            in_degree[other as usize] += 1;
        }
        let mut kept: Vec<(usize, f32)> = Vec::new();
        for (position, (&other, &edge)) in indices.iter().zip(distances).enumerate() {
            if other < 0 {
                break;
            }
            let other = other as usize;
            let pruned = position > 0
                && kept.iter().any(|&(retained, retained_edge)| {
                    retained_edge > f32::EPSILON && closer(other, retained, edge)
                });
            if !pruned {
                kept.push((other, edge));
            }
        }
        for (_, edge) in &mut kept {
            if *edge == 0.0 {
                *edge = f32::EPSILON;
            }
        }
        kept.sort_by_key(|&(other, _)| other);
        forward.push(kept);
    }
    // `build_search_graph`: the union of the forward and reverse links
    // with the larger stored distance, without self links or zero
    // distances. A row of more than `round(1.5 * n_neighbors)` links keeps
    // those within the next link's distance.
    let edge_floor = forward
        .iter()
        .flatten()
        .map(|&(_, edge)| edge)
        .fold(f32::INFINITY, f32::min);
    let mut reverse: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_rows];
    for (row, links) in forward.iter().enumerate() {
        for &(other, edge) in links {
            reverse[other].push((row, edge));
        }
    }
    let max_degree = (1.5 * training_width as f64).round_ties_even() as usize;
    let mut edges = vec![Vec::new(); n_rows];
    let mut merged: Vec<(usize, f32)> = Vec::new();
    for (row, (links, back)) in forward.iter().zip(&reverse).enumerate() {
        merged.clear();
        let (mut a, mut b) = (0, 0);
        while a < links.len() || b < back.len() {
            let (column, value) = if b >= back.len() || (a < links.len() && links[a].0 < back[b].0)
            {
                a += 1;
                (links[a - 1].0, links[a - 1].1.max(0.0))
            } else if a >= links.len() || back[b].0 < links[a].0 {
                b += 1;
                (back[b - 1].0, back[b - 1].1.max(0.0))
            } else {
                a += 1;
                b += 1;
                (links[a - 1].0, links[a - 1].1.max(back[b - 1].1))
            };
            if column != row && value != 0.0 {
                merged.push((column, value));
            }
        }
        let cut = if merged.len() > max_degree {
            let mut values: Vec<f32> = merged.iter().map(|&(_, value)| value).collect();
            values.sort_by(f32::total_cmp);
            values[max_degree]
        } else {
            f32::INFINITY
        };
        edges[row].extend(
            merged
                .iter()
                .filter(|&&(_, value)| value <= cut)
                .map(|&(column, _)| column),
        );
    }
    (edges, in_degree, edge_floor)
}

type ProjectionMargin = fn(&[f32], &[f32], &[f32]) -> f32;

/// An integer key in the order of the float, negative values included.
fn order_key(distance: f32) -> u32 {
    let bits = distance.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

fn from_order_key(key: u32) -> f32 {
    f32::from_bits(if key & 0x8000_0000 != 0 {
        key & 0x7fff_ffff
    } else {
        !key
    })
}

fn margin_for(angular: bool) -> ProjectionMargin {
    if angular {
        angular_margin
    } else {
        prepared_margin
    }
}

/// PyNNDescent 0.7's dense hub search tree (`make_hub_search_tree` with its
/// default balance criterion and median fallback).
fn build_search_tree(
    data: DenseRows<'_>,
    in_degree: &[usize],
    rows: Vec<usize>,
    angular: bool,
) -> Tree {
    hub_split(&DenseHub(data), in_degree, rows, angular, 0)
}

/// The rows a hub search tree splits: their planes and building margins.
trait HubRows {
    type Plane;
    /// A hub pair's plane and float64 offset.
    fn plane(&self, left: usize, right: usize, angular: bool) -> (Self::Plane, f64);
    /// A row's float64 margin while building.
    fn margin(&self, plane: &Self::Plane, offset: f64, row: usize, angular: bool) -> f64;
    /// The materialized split with its float32 offset.
    fn split(plane: Self::Plane, offset: f32, left: Tree, right: Tree) -> Tree;
}

struct DenseHub<'a>(DenseRows<'a>);

impl HubRows for DenseHub<'_> {
    type Plane = Vec<f32>;

    fn plane(&self, left: usize, right: usize, angular: bool) -> (Vec<f32>, f64) {
        hub_plane(self.0.row(left), self.0.row(right), angular)
    }

    fn margin(&self, plane: &Vec<f32>, offset: f64, row: usize, angular: bool) -> f64 {
        hub_margin(plane, offset, self.0.row(row), angular)
    }

    fn split(normal: Vec<f32>, offset: f32, left: Tree, right: Tree) -> Tree {
        Tree::Planar {
            normal,
            offset,
            left: Box::new(left),
            right: Box::new(right),
        }
    }
}

struct SparseHub<'a>(SparseRows<'a>);

impl HubRows for SparseHub<'_> {
    type Plane = (Vec<usize>, Vec<f32>);

    fn plane(&self, left: usize, right: usize, angular: bool) -> (Self::Plane, f64) {
        sparse_hub_plane(self.0.row(left), self.0.row(right), angular)
    }

    fn margin(
        &self,
        (columns, values): &Self::Plane,
        offset: f64,
        row: usize,
        _angular: bool,
    ) -> f64 {
        // `sparse_dot_accumulate`: float32 products added to the offset in
        // float64, in column order.
        let (indices, data) = self.0.row(row);
        let (mut i, mut a) = (0, 0);
        let mut margin = offset;
        while i < indices.len() && a < columns.len() {
            if indices[i] == columns[a] {
                margin += f64::from(data[i] * values[a]);
                i += 1;
                a += 1;
            } else if indices[i] < columns[a] {
                i += 1;
            } else {
                a += 1;
            }
        }
        margin
    }

    fn split((columns, values): Self::Plane, offset: f32, left: Tree, right: Tree) -> Tree {
        Tree::SparsePlanar {
            columns,
            values,
            offset,
            left: Box::new(left),
            right: Box::new(right),
        }
    }
}

/// `sparse_sum` (or `sparse_diff`): the merged rows with zero sums dropped.
fn sparse_merge(
    (xi, xv): SparseRow<'_>,
    (yi, yv): SparseRow<'_>,
    combine: impl Fn(f32, f32) -> f32,
) -> (Vec<usize>, Vec<f32>) {
    let (mut i, mut j) = (0, 0);
    let (mut columns, mut values) = (Vec::new(), Vec::new());
    while i < xi.len() || j < yi.len() {
        let (column, value) = if j >= yi.len() || (i < xi.len() && xi[i] < yi[j]) {
            i += 1;
            (xi[i - 1], combine(xv[i - 1], 0.0))
        } else if i >= xi.len() || yi[j] < xi[i] {
            j += 1;
            (yi[j - 1], combine(0.0, yv[j - 1]))
        } else {
            i += 1;
            j += 1;
            (xi[i - 1], combine(xv[i - 1], yv[j - 1]))
        };
        if value != 0.0 {
            columns.push(column);
            values.push(value);
        }
    }
    (columns, values)
}

/// The sparse hub planes (`_sparse_euclidean_plane`, `_sparse_angular_plane`).
fn sparse_hub_plane(
    left: SparseRow<'_>,
    right: SparseRow<'_>,
    angular: bool,
) -> ((Vec<usize>, Vec<f32>), f64) {
    if angular {
        let unit = |norm: f32| {
            if f64::from(norm).abs() < SPLIT_EPS {
                1.0
            } else {
                norm
            }
        };
        let (left_norm, right_norm) = (unit(hub_norm_lanes(left.1)), unit(hub_norm_lanes(right.1)));
        let normalized_left: Vec<f32> = left.1.iter().map(|&value| value / left_norm).collect();
        let normalized_right: Vec<f32> = right.1.iter().map(|&value| value / right_norm).collect();
        let (columns, mut values) = sparse_merge(
            (left.0, &normalized_left),
            (right.0, &normalized_right),
            |a, b| a + -b,
        );
        let norm = unit(hub_norm_lanes(&values));
        for value in &mut values {
            *value /= norm;
        }
        ((columns, values), 0.0)
    } else {
        let (columns, values) = sparse_merge(left, right, |a, b| a + -b);
        let (sum_columns, sums) = sparse_merge(left, right, |a, b| a + b);
        let halves: Vec<f32> = sums
            .iter()
            .map(|&sum| (f64::from(sum) / 2.0) as f32)
            .collect();
        // `sparse_mul` of the plane and the half sums, nonzero products only.
        let (mut i, mut j) = (0, 0);
        let mut offset = 0.0_f64;
        while i < columns.len() && j < sum_columns.len() {
            if columns[i] == sum_columns[j] {
                let product = values[i] * halves[j];
                if product != 0.0 {
                    offset -= f64::from(product);
                }
                i += 1;
                j += 1;
            } else if columns[i] < sum_columns[j] {
                i += 1;
            } else {
                j += 1;
            }
        }
        ((columns, values), offset)
    }
}

/// `utils.norm` with its vectorized float64 sum, returned as float32.
fn hub_norm_lanes(values: &[f32]) -> f32 {
    let n = values.len();
    let term = |i: usize| f64::from(values[i] * values[i]);
    let reduce = |lanes: [f64; 4]| (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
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

const SEARCH_LEAF_SIZE: usize = 30;
const SEARCH_MAX_DEPTH: usize = 200;
const MIN_SPLIT_BALANCE: f64 = 0.1;
const SPLIT_EPS: f64 = 1e-8;

/// Split a node whose rows are in tree order. The candidate planes join the
/// three highest-degree rows (earlier rows first on ties). A margin within
/// 1e-8 of the plane sends the point to the side of its rank's parity. The
/// most balanced plane splits if its smaller side holds a tenth of the rows;
/// otherwise its plane shifted to the median margin, else the node is a leaf.
fn hub_split<R: HubRows>(
    data: &R,
    in_degree: &[usize],
    rows: Vec<usize>,
    angular: bool,
    depth: usize,
) -> Tree {
    let n = rows.len();
    if n <= SEARCH_LEAF_SIZE || depth >= SEARCH_MAX_DEPTH {
        return Tree::Leaf(rows);
    }
    let mut hubs: Vec<usize> = Vec::with_capacity(4);
    for &row in &rows {
        let degree = in_degree[row];
        let slot = hubs
            .iter()
            .position(|&hub| degree > in_degree[hub])
            .unwrap_or(hubs.len());
        if slot < 3 {
            hubs.insert(slot, row);
            hubs.truncate(3);
        }
    }
    let n_candidates = hubs.len() * (hubs.len() - 1) / 2;
    let planes: Vec<(R::Plane, f64)> = [(0, 1), (0, 2), (1, 2)][..n_candidates]
        .iter()
        .map(|&(i, j)| data.plane(hubs[i], hubs[j], angular))
        .collect();
    let margins: Vec<Vec<f64>> = planes
        .iter()
        .map(|(plane, offset)| {
            rows.iter()
                .map(|&row| data.margin(plane, *offset, row, angular))
                .collect()
        })
        .collect();
    let side = |margin: f64, rank: usize, shift: f64| {
        let margin = margin - shift;
        if margin > SPLIT_EPS {
            0
        } else if margin < -SPLIT_EPS {
            1
        } else {
            rank % 2
        }
    };
    let left_count = |margins: &[f64], shift: f64| -> usize {
        margins
            .iter()
            .enumerate()
            .map(|(rank, &margin)| 1 - side(margin, rank, shift))
            .sum()
    };
    let balance = |left: usize| (left.min(n - left) as f32) / n as f32;
    let n_left: Vec<usize> = margins.iter().map(|m| left_count(m, 0.0)).collect();
    let mut best = None;
    let mut best_balance = 0.0_f32;
    for (candidate, &left) in n_left.iter().enumerate() {
        if left == 0 || left == n {
            continue;
        }
        if balance(left) > best_balance {
            best = Some(candidate);
            best_balance = balance(left);
        }
    }
    let decision = match best {
        Some(candidate) if f64::from(best_balance) >= MIN_SPLIT_BALANCE => Some((candidate, 0.0)),
        _ if n_candidates > 0 => {
            let mut direction = 0;
            let mut top = None;
            for (candidate, &left) in n_left.iter().enumerate() {
                let smaller = left.min(n - left);
                if top.is_none_or(|top| smaller > top) {
                    top = Some(smaller);
                    direction = candidate;
                }
            }
            let shift = median(&margins[direction]);
            let left = left_count(&margins[direction], shift);
            (left > 0 && left < n && f64::from(balance(left)) >= MIN_SPLIT_BALANCE)
                .then_some((direction, shift))
        }
        _ => None,
    };
    let Some((candidate, shift)) = decision else {
        return Tree::Leaf(rows);
    };
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for (rank, &row) in rows.iter().enumerate() {
        if side(margins[candidate][rank], rank, shift) == 0 {
            left.push(row);
        } else {
            right.push(row);
        }
    }
    let (plane, offset) = planes
        .into_iter()
        .nth(candidate)
        .expect("a candidate plane");
    R::split(
        plane,
        (offset - shift) as f32,
        hub_split(data, in_degree, left, angular, depth + 1),
        hub_split(data, in_degree, right, angular, depth + 1),
    )
}

/// NumPy's median: the middle value, or the mean of the two middle values.
fn median(values: &[f64]) -> f64 {
    if values.iter().any(|value| value.is_nan()) {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    }
}

/// PyNNDescent's float32 norm: float32 squares summed in float64.
fn hub_norm(values: &[f32]) -> f32 {
    values
        .iter()
        .map(|&value| f64::from(value * value))
        .sum::<f64>()
        .sqrt() as f32
}

/// A hub pair's hyperplane and float64 offset. The angular plane is the
/// difference of the unit rows, normalized; its divisions are reciprocal
/// products in float64, the first one fused with the subtraction.
fn hub_plane(left: &[f32], right: &[f32], angular: bool) -> (Vec<f32>, f64) {
    if angular {
        let unit = |norm: f32| {
            if f64::from(norm).abs() < SPLIT_EPS {
                1.0
            } else {
                f64::from(norm)
            }
        };
        let (left_scale, right_scale) = (1.0 / unit(hub_norm(left)), 1.0 / unit(hub_norm(right)));
        let normal: Vec<f32> = left
            .iter()
            .zip(right)
            .map(|(&a, &b)| {
                f64::from(a).ref_mul_add(left_scale, -(f64::from(b) * right_scale)) as f32
            })
            .collect();
        let scale = 1.0 / unit(hub_norm(&normal));
        (
            normal
                .iter()
                .map(|&value| (f64::from(value) * scale) as f32)
                .collect(),
            0.0,
        )
    } else {
        let normal: Vec<f32> = left.iter().zip(right).map(|(&a, &b)| a - b).collect();
        let offset = left
            .iter()
            .zip(right)
            .zip(&normal)
            .fold(0.0_f64, |sum, ((&a, &b), &axis)| {
                sum - f64::from(axis * ((a + b) * 0.5))
            });
        (normal, offset)
    }
}

/// A row's float64 margin while building: the angular plane's float32 dot
/// product, or the Euclidean offset plus the float32 products in float64.
fn hub_margin(normal: &[f32], offset: f64, point: &[f32], angular: bool) -> f64 {
    if angular {
        f64::from(super::projection::fused_dot(normal, point, 0.0))
    } else {
        normal
            .iter()
            .zip(point)
            .fold(offset, |sum, (&axis, &value)| sum + f64::from(axis * value))
    }
}

/// `sparse_select_side_ragged` down the tree: the float32 offset plus the
/// plane's fused dot product with the query, a draw within 1e-8.
fn sparse_leaf<'a>(tree: &'a Tree, query: SparseRow<'_>, rng: &mut [i64; 3]) -> &'a [usize] {
    match tree {
        Tree::SparsePlanar {
            columns,
            values,
            offset,
            left,
            right,
        } => {
            let (qi, qv) = query;
            let (mut a, mut i) = (0, 0);
            let mut dot = 0.0_f32;
            while a < columns.len() && i < qi.len() {
                if columns[a] == qi[i] {
                    dot = values[a].ref_mul_add(qv[i], dot);
                    a += 1;
                    i += 1;
                } else if columns[a] < qi[i] {
                    a += 1;
                } else {
                    i += 1;
                }
            }
            let margin = *offset + dot;
            let go_left = if f64::from(margin.abs()) < SPLIT_EPS {
                sample_absolute_vertex(rng, 2) == 0
            } else {
                margin > 0.0
            };
            sparse_leaf(if go_left { left } else { right }, query, rng)
        }
        Tree::Leaf(rows) => rows,
        _ => unreachable!("a sparse search tree has sparse splits"),
    }
}

fn prepared_leaf<'a>(
    tree: &'a Tree,
    data: DenseRows<'_>,
    query: &[f32],
    rng: &mut [i64; 3],
    projection: ProjectionMargin,
) -> &'a [usize] {
    if let Tree::Planar {
        normal,
        offset,
        left,
        right,
    } = tree
    {
        // `select_side`: the float32 margin from the offset, a draw within 1e-8.
        let margin = super::projection::fused_dot(normal, query, *offset);
        let go_left = if f64::from(margin.abs()) < SPLIT_EPS {
            sample_absolute_vertex(rng, 2) == 0
        } else {
            margin > 0.0
        };
        return prepared_leaf(
            if go_left { left } else { right },
            data,
            query,
            rng,
            projection,
        );
    }
    let Tree::Split {
        a,
        b,
        threshold,
        left,
        right,
    } = tree
    else {
        return tree.leaf(data, DistanceMetric::Euclidean, query);
    };
    let margin = projection(data.row(*a), data.row(*b), query) - threshold;
    let go_left = if !margin.is_finite() {
        return tree.leaf(data, DistanceMetric::Euclidean, query);
    } else if margin.abs() <= 1.0e-8 {
        sample_absolute_vertex(rng, 2) == 0
    } else {
        margin > 0.0
    };
    prepared_leaf(
        if go_left { left } else { right },
        data,
        query,
        rng,
        projection,
    )
}

fn build_word_tree(
    data: DenseRows<'_>,
    mut rows: Vec<usize>,
    leaf_size: usize,
    depth: u8,
    words: &[[u64; 2]],
    slot: usize,
) -> Result<Tree, ApproximateSearchError> {
    if rows.len() <= leaf_size || depth == 0 {
        return Ok(Tree::Leaf(rows));
    }
    let &pair = words
        .get(slot)
        .ok_or(ApproximateSearchError::ProjectionWordsExhausted)?;
    let (a, b) = projection_pivots(&rows, pair);

    let metric = DistanceMetric::Euclidean;
    let boundary = partition_rows(&mut rows, |row| {
        let point = data.row(row);
        metric.distance(point, data.row(a)) <= metric.distance(point, data.row(b))
    });
    if boundary == 0 || boundary == rows.len() {
        return Ok(Tree::Leaf(rows));
    }
    let right = rows.split_off(boundary);
    Ok(Tree::Split {
        a,
        b,
        threshold: 0.0,
        left: Box::new(build_word_tree(
            data,
            rows,
            leaf_size,
            depth - 1,
            words,
            2 * slot + 1,
        )?),
        right: Box::new(build_word_tree(
            data,
            right,
            leaf_size,
            depth - 1,
            words,
            2 * slot + 2,
        )?),
    })
}

// The farthest retained candidate is at the root. On equal child keys the
// left child is selected, and a replacement stops above an equal key.
fn sift_down(heap: &mut [Neighbor], replacement: Neighbor) {
    let mut parent = 0;
    while parent < heap.len() / 2 {
        let left = 2 * parent + 1;
        let right = left + 1;
        let child = if right < heap.len() && heap[left].distance < heap[right].distance {
            right
        } else {
            left
        };
        if replacement.distance >= heap[child].distance {
            break;
        }
        heap[parent] = heap[child];
        parent = child;
    }
    heap[parent] = replacement;
}

#[cfg(test)]
#[path = "projection_words_tests.rs"]
mod projection_words_tests;

#[cfg(test)]
#[path = "projection_ties_tests.rs"]
mod projection_ties_tests;
