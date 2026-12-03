//! Seeded serial graph sampling for the modern Euclidean layout.

use std::fmt;

use crate::fuzzy_graph::CsrGraph;
use crate::layout::{LayoutError, validate_csr_inputs, validate_csr_shape, validate_parameters};
use crate::modern_layout::{ModernLayout, ModernLayoutConfig, ModernLayoutError, ModernOptimizer};
use crate::rng::{Mt19937, draw_negative_seed};

use super::{EdgeSamplingCursor, SamplingError, seeded_train_positive_interval};

/// Layouts with more rows use umap-learn 0.6's regular (not small) epochs.
const REGULAR_LAYOUT_ROWS: usize = 1024;

/// Graph sampling parameters for the seeded serial modern layout.
#[derive(Clone, Copy, Debug)]
pub struct ModernSamplingConfig {
    /// Requested negative sample rate. Zero disables repulsive samples.
    pub negative_sample_rate: f64,
    /// Exclude the source vertex and its retained graph neighbors from sampling.
    pub exclude_graph_neighbors: bool,
    /// Use a projected vertex order when the vertex count exceeds this value.
    pub negative_selection_range: usize,
}

impl Default for ModernSamplingConfig {
    fn default() -> Self {
        Self {
            negative_sample_rate: 5.0,
            exclude_graph_neighbors: false,
            negative_selection_range: 200_000,
        }
    }
}

/// Samples consumed by an epoch and its resulting coordinates.
#[derive(Debug)]
pub struct ModernEpoch<'a> {
    /// Directed attractions in retained CSR order.
    pub positive: &'a [(usize, usize)],
    /// Directed repulsions in dispatch order, including repeated targets.
    pub negative: &'a [(usize, usize)],
    /// Row-major coordinates after the epoch.
    pub coordinates: &'a [f32],
}

/// A rejected graph, initialization, or epoch.
#[derive(Clone, Debug, PartialEq)]
pub enum ModernSamplingError {
    InvalidVertexCount(usize),
    Graph(LayoutError),
    Layout(ModernLayoutError),
    Schedule(SamplingError),
    SampleCapacity,
    InvalidCandidateOrder,
    /// The projection is degenerate or two keys are within rounding error of
    /// one another. The wheel's order for this case is unresolved.
    AmbiguousProjection {
        epoch: usize,
    },
}

impl fmt::Display for ModernSamplingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidVertexCount(count) => write!(formatter, "invalid vertex count: {count}"),
            Self::Graph(error) => error.fmt(formatter),
            Self::Layout(error) => error.fmt(formatter),
            Self::Schedule(error) => error.fmt(formatter),
            Self::SampleCapacity => write!(formatter, "cannot store the epoch's negative samples"),
            Self::InvalidCandidateOrder => write!(
                formatter,
                "negative candidates must be a vertex permutation"
            ),
            Self::AmbiguousProjection { epoch } => {
                write!(formatter, "ambiguous negative projection at epoch {epoch}")
            }
        }
    }
}

impl std::error::Error for ModernSamplingError {}

/// Modern Euclidean layout with native seeded sample dispatch.
///
/// Pass the initialized coordinates and a caller RNG positioned after any
/// initialization draws. The input CSR stays intact. Its weak memberships are
/// omitted from the schedule and the graph-neighbor exclusion lists.
pub struct ModernSampledLayout {
    layout: ModernLayout,
    n_epochs: usize,
    n_components: usize,
    sampling: ModernSamplingConfig,
    indptr: Vec<usize>,
    indices: Vec<usize>,
    coarse_ordinals: Option<Vec<usize>>,
    cursors: Vec<EdgeSamplingCursor>,
    pending_cursors: Vec<EdgeSamplingCursor>,
    shuffled: Vec<usize>,
    adam_shuffle: Option<Vec<usize>>,
    projection: Vec<ProjectionKey>,
    direction: Vec<f64>,
    ambiguous_projection: bool,
    positive: Vec<(usize, usize)>,
    negative: Vec<(usize, usize)>,
    negative_starts: Vec<usize>,
    /// Candidate count: the rows of the layout, or of a transform's reference.
    n_targets: usize,
    /// A draw of the source's own index contributes no force (fits only).
    skip_self: bool,
    /// Graph-neighbor exclusion also rejects the source's own index.
    exclude_self: bool,
}

impl ModernSampledLayout {
    /// Select the refinement schedule before running the first epoch of a
    /// recursively initialized layout.
    pub fn with_refinement_schedule(mut self) -> Self {
        self.layout.use_refinement_schedule();
        self
    }

    /// Seed the dispatch from the caller RNG even when the epoch count is zero.
    /// Validation completes before the caller RNG advances.
    pub fn new(
        graph: &CsrGraph,
        coordinates: Vec<f32>,
        layout: ModernLayoutConfig,
        sampling: ModernSamplingConfig,
        caller_rng: &mut Mt19937,
    ) -> Result<Self, ModernSamplingError> {
        let sampler = Self::with_supplied_candidates(graph, coordinates, layout, sampling)?;
        // The public caller's RNG consumes the seed triplet before any shuffle.
        draw_negative_seed(|| caller_rng.next_u32());
        Ok(sampler)
    }

    /// Start with an external candidate stream. The caller owns the RNG
    /// handoff and supplies a permutation for every epoch.
    pub fn with_supplied_candidates(
        graph: &CsrGraph,
        coordinates: Vec<f32>,
        layout: ModernLayoutConfig,
        sampling: ModernSamplingConfig,
    ) -> Result<Self, ModernSamplingError> {
        Self::with_candidates(graph, coordinates, layout, sampling, false)
    }

    /// Supply candidate orders for a recursive coarse layout. Inactive edges
    /// still occupy positions in the original CSR used for negative dispatch.
    pub fn with_coarse_candidates(
        graph: &CsrGraph,
        coordinates: Vec<f32>,
        layout: ModernLayoutConfig,
        sampling: ModernSamplingConfig,
    ) -> Result<Self, ModernSamplingError> {
        Self::with_candidates(graph, coordinates, layout, sampling, true)
    }

    fn with_candidates(
        graph: &CsrGraph,
        coordinates: Vec<f32>,
        layout: ModernLayoutConfig,
        sampling: ModernSamplingConfig,
        coarse: bool,
    ) -> Result<Self, ModernSamplingError> {
        let n_rows = graph.n_rows;
        if n_rows == 0 || n_rows > i32::MAX as usize {
            return Err(ModernSamplingError::InvalidVertexCount(n_rows));
        }
        if graph.indptr.last().copied() != Some(graph.indices.len()) {
            return Err(ModernSamplingError::Graph(LayoutError::InvalidGraphShape {
                n_rows,
                n_cols: graph.n_cols,
                indptr: graph.indptr.len(),
                indices: graph.indices.len(),
                data: graph.data.len(),
            }));
        }
        let rate = sampling.negative_sample_rate;
        if !rate.is_finite() || rate < 0.0 {
            return Err(ModernSamplingError::Schedule(
                SamplingError::InvalidNegativeSampleRate { rate },
            ));
        }
        let n_components = layout.n_components;
        let n_epochs = layout.n_epochs;
        let adam_shuffle = (layout.optimizer == ModernOptimizer::Adam
            && n_rows <= sampling.negative_selection_range)
            .then(|| (0..n_rows).collect());
        let mut layout_state =
            ModernLayout::new(coordinates, layout).map_err(ModernSamplingError::Layout)?;
        if n_rows > REGULAR_LAYOUT_ROWS {
            layout_state.use_regular_epochs();
        }
        validate_csr_inputs(
            layout_state.coordinates(),
            n_components,
            graph,
            layout.a,
            layout.b,
            layout.learning_rate,
        )
        .map_err(ModernSamplingError::Graph)?;

        let max_weight = graph.data.iter().copied().fold(0.0_f32, f32::max);
        let cutoff_epochs = if n_epochs > 10 {
            n_epochs
        } else if n_rows <= 10_000 {
            500
        } else {
            200
        };
        let schedule = Schedule::build(
            graph,
            n_epochs,
            rate,
            max_weight / cutoff_epochs as f32,
            coarse,
        )?;
        Ok(Self::assemble(
            layout_state,
            n_epochs,
            sampling,
            schedule,
            n_rows,
            true,
            true,
            adam_shuffle,
        ))
    }

    /// Place new rows against a fixed fitted layout, as umap-learn 0.6's
    /// transform does. `graph` has a row per new point and a column per
    /// fitted point, with sorted rows that already omit the weak
    /// memberships. The caller supplies every epoch's candidate order,
    /// visiting order and source ranks ([`Self::step_transform`]).
    ///
    /// umap-learn tells a transform apart by its row count: with as many new
    /// rows as fitted ones (`transform_mode` false), its graph-neighbor
    /// exclusion also rejects a candidate whose index equals the source's.
    pub fn for_transform(
        graph: &CsrGraph,
        coordinates: Vec<f32>,
        reference: Vec<f32>,
        layout: ModernLayoutConfig,
        sampling: ModernSamplingConfig,
        transform_mode: bool,
    ) -> Result<Self, ModernSamplingError> {
        let (n_rows, n_cols) = (graph.n_rows, graph.n_cols);
        for count in [n_rows, n_cols] {
            if count == 0 || count > i32::MAX as usize {
                return Err(ModernSamplingError::InvalidVertexCount(count));
            }
        }
        let rate = sampling.negative_sample_rate;
        if !rate.is_finite() || rate < 0.0 {
            return Err(ModernSamplingError::Schedule(
                SamplingError::InvalidNegativeSampleRate { rate },
            ));
        }
        let components = layout.n_components;
        let shape_error = || {
            ModernSamplingError::Graph(LayoutError::InvalidGraphShape {
                n_rows,
                n_cols,
                indptr: graph.indptr.len(),
                indices: graph.indices.len(),
                data: graph.data.len(),
            })
        };
        if components == 0
            || n_rows.checked_mul(components) != Some(coordinates.len())
            || n_cols.checked_mul(components) != Some(reference.len())
            || graph.indptr.last().copied() != Some(graph.indices.len())
        {
            return Err(shape_error());
        }
        validate_csr_shape(graph).map_err(ModernSamplingError::Graph)?;
        validate_parameters(layout.a, layout.b, layout.learning_rate)
            .map_err(ModernSamplingError::Graph)?;
        for row in 0..n_rows {
            let (start, end) = (graph.indptr[row], graph.indptr[row + 1]);
            if start > end || end > graph.indices.len() {
                return Err(shape_error());
            }
            let columns = &graph.indices[start..end];
            if columns.iter().any(|&column| column >= n_cols)
                || columns.windows(2).any(|pair| pair[0] >= pair[1])
                || graph.data[start..end]
                    .iter()
                    .any(|weight| !weight.is_finite() || !(0.0..=1.0).contains(weight))
            {
                return Err(shape_error());
            }
        }
        let mut layout_state = ModernLayout::with_reference(coordinates, reference, layout)
            .map_err(ModernSamplingError::Layout)?;
        if n_rows > REGULAR_LAYOUT_ROWS {
            layout_state.use_regular_epochs();
        }
        let schedule = Schedule::build(graph, layout.n_epochs, rate, 0.0, false)?;
        Ok(Self::assemble(
            layout_state,
            layout.n_epochs,
            sampling,
            schedule,
            n_cols,
            false,
            !transform_mode,
            None,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        layout: ModernLayout,
        n_epochs: usize,
        sampling: ModernSamplingConfig,
        schedule: Schedule,
        n_targets: usize,
        skip_self: bool,
        exclude_self: bool,
        adam_shuffle: Option<Vec<usize>>,
    ) -> Self {
        let n_rows = schedule.indptr.len() - 1;
        let n_components = layout.config().n_components;
        Self {
            layout,
            n_epochs,
            n_components,
            sampling,
            indptr: schedule.indptr,
            indices: schedule.indices,
            coarse_ordinals: schedule.coarse_ordinals,
            pending_cursors: schedule.cursors.clone(),
            cursors: schedule.cursors,
            shuffled: (0..n_rows).collect(),
            adam_shuffle,
            projection: Vec::new(),
            direction: Vec::new(),
            ambiguous_projection: false,
            positive: Vec::new(),
            negative: Vec::new(),
            negative_starts: Vec::new(),
            n_targets,
            skip_self,
            exclude_self,
        }
    }

    pub fn coordinates(&self) -> &[f32] {
        self.layout.coordinates()
    }

    pub fn into_coordinates(self) -> Vec<f32> {
        self.layout.into_coordinates()
    }

    pub fn next_epoch(&self) -> usize {
        self.layout.next_epoch()
    }

    /// Dispatch and apply one epoch, then prepare the next candidate order.
    ///
    /// Keep the same RNG and its Gaussian cache from initialization to the
    /// final epoch. A rejected epoch preserves the layout, schedules, RNG and
    /// Gaussian cache. Self draws consume a slot and contribute no force.
    pub fn step(
        &mut self,
        caller_rng: &mut Mt19937,
        gaussian_cache: &mut Option<f64>,
    ) -> Result<ModernEpoch<'_>, ModernSamplingError> {
        self.apply_epoch(None, None)?;
        let n_rows = self.shuffled.len();
        // Full-range Adam shuffles two independent orders each epoch. The
        // second order supplies the next epoch's negative candidates.
        if let Some(order) = &mut self.adam_shuffle {
            shuffle(order, caller_rng);
        }
        shuffle(&mut self.shuffled, caller_rng);
        if n_rows > self.sampling.negative_selection_range {
            self.ambiguous_projection = project_vertices(
                self.layout.coordinates(),
                self.n_components,
                caller_rng,
                gaussian_cache,
                &mut self.direction,
                &mut self.projection,
            );
        }
        Ok(self.epoch_result())
    }

    /// Dispatch an epoch using a vertex permutation supplied by the caller.
    /// This supports NumPy's projection sort, including ties.
    pub fn step_with_candidate_order(
        &mut self,
        order: &[usize],
    ) -> Result<ModernEpoch<'_>, ModernSamplingError> {
        let n_rows = self.shuffled.len();
        if order.len() != n_rows {
            return Err(ModernSamplingError::InvalidCandidateOrder);
        }
        let mut seen = vec![false; n_rows];
        for &vertex in order {
            if vertex >= n_rows || std::mem::replace(&mut seen[vertex], true) {
                return Err(ModernSamplingError::InvalidCandidateOrder);
            }
        }
        self.apply_epoch(Some(order), None)?;
        Ok(self.epoch_result())
    }

    /// Dispatch a regular epoch that draws each source's negatives from a
    /// window of `range` vertices of `order` centered on the source's rank,
    /// as umap-learn 0.6 does when its vertex count exceeds
    /// `negative_selection_range`. `vertex_order` is the epoch's visiting
    /// order and `negative_scale` multiplies the repulsive coefficient.
    pub fn step_with_candidate_window(
        &mut self,
        order: &[usize],
        vertex_order: &[usize],
        range: usize,
        negative_scale: f64,
    ) -> Result<ModernEpoch<'_>, ModernSamplingError> {
        let n_rows = self.shuffled.len();
        let ranks = rank_permutation(order, n_rows)?;
        rank_permutation(vertex_order, n_rows)?;
        if range == 0 || range > n_rows || !negative_scale.is_finite() || negative_scale < 0.0 {
            return Err(ModernSamplingError::InvalidCandidateOrder);
        }
        self.layout.set_negative_scale(negative_scale);
        self.apply_epoch(
            Some(order),
            Some(CandidateWindow {
                range,
                ranks: &ranks,
                vertex_order,
            }),
        )?;
        Ok(self.epoch_result())
    }

    /// Dispatch a transform epoch. `order` is umap-learn's candidate order
    /// over the reference rows, `vertex_order` the visiting order of the new
    /// rows and `ranks` each new row's rank in `order`. A layout of more than
    /// 1,024 rows draws from windows of `range` candidates around the ranks;
    /// a smaller one draws from the whole order and ignores the ranks.
    pub fn step_transform(
        &mut self,
        order: &[usize],
        vertex_order: &[usize],
        ranks: &[usize],
        range: usize,
        negative_scale: f64,
    ) -> Result<ModernEpoch<'_>, ModernSamplingError> {
        let n_rows = self.shuffled.len();
        let n_targets = self.n_targets;
        rank_permutation(order, n_targets)?;
        rank_permutation(vertex_order, n_rows)?;
        // Without a projection umap-learn keeps the ranks 0..n_rows, which can
        // pass the reference size; the window then starts at zero.
        if ranks.len() != n_rows
            || range == 0
            || range > n_targets
            || !negative_scale.is_finite()
            || negative_scale < 0.0
        {
            return Err(ModernSamplingError::InvalidCandidateOrder);
        }
        if n_rows > REGULAR_LAYOUT_ROWS {
            self.layout.set_negative_scale(negative_scale);
            self.apply_epoch(
                Some(order),
                Some(CandidateWindow {
                    range,
                    ranks,
                    vertex_order,
                }),
            )?;
        } else {
            self.apply_epoch(Some(order), None)?;
        }
        Ok(self.epoch_result())
    }

    fn apply_epoch(
        &mut self,
        supplied_order: Option<&[usize]>,
        window: Option<CandidateWindow<'_>>,
    ) -> Result<(), ModernSamplingError> {
        let epoch = self.next_epoch();
        if epoch == self.n_epochs {
            return Err(ModernSamplingError::Layout(ModernLayoutError::EpochLimit));
        }
        self.positive.clear();
        self.negative.clear();
        self.negative_starts.clear();
        self.pending_cursors.clone_from(&self.cursors);
        let n_rows = self.shuffled.len();
        let n_targets = self.n_targets;
        let exclude = self.sampling.exclude_graph_neighbors;
        let exclude_self = self.exclude_self;
        for (head, span) in self.indptr.windows(2).enumerate() {
            let neighbors = &self.indices[span[0]..span[1]];
            let all_excluded = exclude
                && neighbors.len()
                    - usize::from(exclude_self && neighbors.binary_search(&head).is_ok())
                    + usize::from(exclude_self)
                    == n_targets;
            for (offset, &tail) in neighbors.iter().enumerate() {
                let edge = span[0] + offset;
                let cursor = &mut self.pending_cursors[edge];
                if !cursor
                    .positive_due(epoch as f64)
                    .map_err(ModernSamplingError::Schedule)?
                {
                    continue;
                }
                self.positive.push((head, tail));
                self.negative_starts.push(self.negative.len());
                if self.sampling.negative_sample_rate == 0.0 || all_excluded {
                    continue;
                }
                let count = cursor
                    .take_negative_samples_fused(epoch as f64)
                    .map_err(ModernSamplingError::Schedule)?;
                if count == 0 {
                    continue;
                }

                if supplied_order.is_none() && self.ambiguous_projection {
                    return Err(ModernSamplingError::AmbiguousProjection { epoch });
                }
                self.negative
                    .try_reserve(count)
                    .map_err(|_| ModernSamplingError::SampleCapacity)?;
                let ordinal = self
                    .coarse_ordinals
                    .as_ref()
                    .map_or(edge, |ordinals| ordinals[edge]);
                let excluded = |target: usize| {
                    exclude
                        && ((exclude_self && head == target)
                            || neighbors.binary_search(&target).is_ok())
                };
                let skip_self = self.skip_self;
                if let (Some(window), Some(order)) = (&window, supplied_order) {
                    let range_start = window.ranks[head]
                        .saturating_sub(window.range / 2)
                        .min(n_targets - window.range);
                    for draw in 0..count {
                        let offset = (ordinal as u128 * (epoch + 1 + draw) as u128
                            % window.range as u128) as usize;
                        let target = order[range_start + offset];
                        if excluded(target) {
                            continue;
                        }
                        if !skip_self || head != target {
                            self.negative.push((head, target));
                        }
                    }
                    continue;
                }
                let start = (ordinal as u128 * (epoch as u128 + 1) % n_targets as u128) as usize;
                // The small layout retries an excluded candidate at the next
                // rank; the regular one gives up that sample.
                let regular = n_rows > REGULAR_LAYOUT_ROWS;
                let stride = if exclude && !regular {
                    1
                } else {
                    ordinal % n_targets
                };
                let mut position = start;
                let mut remaining = count;
                while remaining != 0 {
                    let target = if let Some(order) = supplied_order {
                        order[position]
                    } else if self.projection.is_empty() {
                        self.shuffled[position]
                    } else {
                        self.projection[position].vertex
                    };
                    position = (position + stride) % n_targets;
                    if excluded(target) {
                        if regular {
                            remaining -= 1;
                        }
                        continue;
                    }
                    remaining -= 1;
                    if !skip_self || head != target {
                        self.negative.push((head, target));
                    }
                }
            }
        }
        self.negative_starts.push(self.negative.len());
        let vertex_order = window
            .as_ref()
            .map_or(&self.shuffled[..], |w| w.vertex_order);
        self.layout
            .step_scheduled(
                &self.positive,
                &self.negative,
                &self.negative_starts,
                vertex_order,
            )
            .map_err(ModernSamplingError::Layout)?;
        std::mem::swap(&mut self.cursors, &mut self.pending_cursors);
        Ok(())
    }

    fn epoch_result(&self) -> ModernEpoch<'_> {
        ModernEpoch {
            positive: &self.positive,
            negative: &self.negative,
            coordinates: self.layout.coordinates(),
        }
    }
}

fn shuffle(vertices: &mut [usize], rng: &mut Mt19937) {
    for i in (1..vertices.len()).rev() {
        let mask = (i + 1).next_power_of_two() - 1;
        let j = loop {
            let candidate = rng.next_u32() as usize & mask;
            if candidate <= i {
                break candidate;
            }
        };
        vertices.swap(i, j);
    }
}

/// Retained edges with their sampling cursors, in CSR order.
struct Schedule {
    indptr: Vec<usize>,
    indices: Vec<usize>,
    coarse_ordinals: Option<Vec<usize>>,
    cursors: Vec<EdgeSamplingCursor>,
}

impl Schedule {
    /// Keep each edge of at least `cutoff` (and above zero) membership.
    fn build(
        graph: &CsrGraph,
        n_epochs: usize,
        rate: f64,
        cutoff: f32,
        coarse: bool,
    ) -> Result<Self, ModernSamplingError> {
        let n_rows = graph.n_rows;
        let max_weight = graph.data.iter().copied().fold(0.0_f32, f32::max);
        let mut indptr = Vec::with_capacity(n_rows + 1);
        let mut indices = Vec::new();
        let mut coarse_ordinals = coarse.then(Vec::new);
        let mut cursors = Vec::new();
        indptr.push(0);
        for head in 0..n_rows {
            for edge in graph.indptr[head]..graph.indptr[head + 1] {
                let weight = graph.data[edge];
                if weight < cutoff || weight == 0.0 {
                    continue;
                }
                if let Some(interval) = seeded_train_positive_interval(n_epochs, max_weight, weight)
                {
                    let mut cursor = EdgeSamplingCursor::from_positive_interval(
                        interval,
                        if rate == 0.0 { 1.0 } else { rate },
                    )
                    .map_err(ModernSamplingError::Schedule)?;
                    // The multiplication follows the division. Rewriting it
                    // as a scaled rate changes when some backlogs truncate.
                    cursor.negative_interval *= 1.5;
                    if !cursor.negative_interval.is_finite() {
                        return Err(ModernSamplingError::Schedule(
                            SamplingError::InvalidNegativeInterval {
                                interval: cursor.negative_interval,
                            },
                        ));
                    }
                    cursor.next_negative = cursor.negative_interval;
                    cursors.push(cursor);
                    indices.push(graph.indices[edge]);
                    if let Some(ordinals) = &mut coarse_ordinals {
                        ordinals.push(edge);
                    }
                }
            }
            indptr.push(indices.len());
        }
        Ok(Self {
            indptr,
            indices,
            coarse_ordinals,
            cursors,
        })
    }
}

/// A regular epoch's projection window over the candidate order.
struct CandidateWindow<'a> {
    range: usize,
    ranks: &'a [usize],
    vertex_order: &'a [usize],
}

/// The rank of every vertex in `order`, which must be a vertex permutation.
fn rank_permutation(order: &[usize], n_rows: usize) -> Result<Vec<usize>, ModernSamplingError> {
    if order.len() != n_rows {
        return Err(ModernSamplingError::InvalidCandidateOrder);
    }
    let mut ranks = vec![usize::MAX; n_rows];
    for (rank, &vertex) in order.iter().enumerate() {
        if vertex >= n_rows || ranks[vertex] != usize::MAX {
            return Err(ModernSamplingError::InvalidCandidateOrder);
        }
        ranks[vertex] = rank;
    }
    Ok(ranks)
}

struct ProjectionKey {
    vertex: usize,
    key: f64,
    error: f64,
}

fn project_vertices(
    coordinates: &[f32],
    n_components: usize,
    rng: &mut Mt19937,
    gaussian_cache: &mut Option<f64>,
    direction: &mut Vec<f64>,
    projection: &mut Vec<ProjectionKey>,
) -> bool {
    direction.clear();
    direction.extend((0..n_components).map(|_| rng.next_standard_normal(gaussian_cache)));
    let norm = direction
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return true;
    }
    for value in direction.iter_mut() {
        *value /= norm;
    }
    let roundoff = 4.0 * n_components as f64 * f64::EPSILON;
    projection.clear();
    for (vertex, row) in coordinates.chunks_exact(n_components).enumerate() {
        let mut key = 0.0;
        let mut magnitude = 0.0;
        for (&coordinate, &coefficient) in row.iter().zip(direction.iter()) {
            let product = f64::from(coordinate) * coefficient;
            key += product;
            magnitude += product.abs();
        }
        projection.push(ProjectionKey {
            vertex,
            key,
            // Includes the roundoff of both the direction normalization and
            // the dot product. BLAS can use a different accumulation order.
            error: magnitude * roundoff,
        });
    }
    projection.sort_unstable_by(|a, b| a.key.total_cmp(&b.key));
    projection
        .windows(2)
        .any(|pair| pair[1].key - pair[0].key <= pair[0].error + pair[1].error)
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::{Mt19937, draw_negative_seed, shuffle};

    #[derive(Deserialize)]
    struct Fixture {
        cases: Vec<Case>,
    }

    #[derive(Deserialize)]
    struct Case {
        name: String,
        seed: u32,
        n_rows: usize,
        n_components: usize,
        negative_selection_range: usize,
        seed_draw: [i64; 4],
        random_epochs: Vec<RandomEvent>,
        adam_random_epochs: Option<Vec<RandomEvent>>,
    }

    #[derive(Deserialize)]
    struct RandomEvent {
        permutation: Vec<usize>,
        shuffle_cursor: usize,
        normal_bits: Option<Vec<u64>>,
        normal_cursor: Option<usize>,
    }

    #[test]
    fn modern_rng_matches_public_seed_shuffle_and_normal_draws() {
        let fixture: Fixture = serde_json::from_str(include_str!(
            "../../../../reference/fixtures/umap-learn-0.6.0-modern-sampling-ubuntu-x86_64.json"
        ))
        .unwrap();
        for case in fixture.cases {
            for (adam, events) in [
                (false, Some(case.random_epochs)),
                (true, case.adam_random_epochs),
            ] {
                let Some(events) = events else {
                    continue;
                };
                let mut rng = Mt19937::new(case.seed);
                let mut cache = None;
                let lanes = draw_negative_seed(|| rng.next_u32());
                assert_eq!(lanes, case.seed_draw[..3], "{}", case.name);
                assert_eq!(rng.state().1, case.seed_draw[3] as usize);
                let mut first: Vec<_> = (0..case.n_rows).collect();
                let mut second = first.clone();
                let two_shuffles = adam && case.n_rows <= case.negative_selection_range;
                for (index, event) in events.into_iter().enumerate() {
                    let actual = if two_shuffles && index % 2 == 0 {
                        &mut second
                    } else {
                        &mut first
                    };
                    shuffle(actual, &mut rng);
                    assert_eq!(*actual, event.permutation, "{} event {index}", case.name);
                    assert_eq!(rng.state().1, event.shuffle_cursor, "{}", case.name);
                    if let Some(normals) = event.normal_bits {
                        assert_eq!(normals.len(), case.n_components);
                        for expected in normals {
                            let actual = rng.next_standard_normal(&mut cache).to_bits();
                            assert!(
                                actual.abs_diff(expected) <= 2,
                                "{} event {index}",
                                case.name
                            );
                        }
                        assert_eq!(rng.state().1, event.normal_cursor.unwrap());
                    }
                }
            }
        }
    }
}
