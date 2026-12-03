//! Dense Euclidean Adam and momentum epoch updates from supplied samples.
//!
//! This stage takes already initialized coordinates and the accepted samples
//! for each epoch. Graph construction, sample timing and selection, and
//! initialization rescaling are the caller's responsibility.

use std::fmt;

use crate::layout::DistanceReduction;

/// Update rule for a modern dense Euclidean layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModernOptimizer {
    /// Adaptive first and second moments.
    Adam,
    /// Learning-rate decay with a carried update.
    Momentum,
}

/// Settings for a modern layout starting from initialized coordinates.
#[derive(Clone, Copy, Debug)]
pub struct ModernLayoutConfig {
    /// Per-coordinate optimizer and learning-rate schedule.
    pub optimizer: ModernOptimizer,
    /// Number of coordinates in each row.
    pub n_components: usize,
    /// Total number of epochs used to determine the schedule.
    pub n_epochs: usize,
    /// Initial learning rate. Adam's late phase has a fixed schedule.
    pub learning_rate: f64,
    /// Scale of the low-dimensional membership curve.
    pub a: f64,
    /// Exponent of the low-dimensional membership curve.
    pub b: f64,
    /// Multiplier applied after limiting each negative sample's force.
    pub repulsion_strength: f64,
}

/// A rejected initialization or epoch. A rejected epoch leaves the layout
/// and its running state at the preceding epoch.
#[derive(Clone, Debug, PartialEq)]
pub enum ModernLayoutError {
    InvalidShape { values: usize, n_components: usize },
    InvalidParameter { name: &'static str, value: f64 },
    InvalidCoordinate { index: usize, value: f32 },
    InvalidRow { row: usize, n_rows: usize },
    NonFiniteArithmetic,
    EpochLimit,
}

impl fmt::Display for ModernLayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape {
                values,
                n_components,
            } => write!(
                f,
                "cannot arrange {values} coordinates into rows of {n_components}"
            ),
            Self::InvalidParameter { name, value } => write!(f, "invalid {name}: {value}"),
            Self::InvalidCoordinate { index, value } => {
                write!(f, "coordinate {index} is not finite: {value}")
            }
            Self::InvalidRow { row, n_rows } => write!(f, "row {row} is outside 0..{n_rows}"),
            Self::NonFiniteArithmetic => write!(f, "non-finite modern layout update"),
            Self::EpochLimit => write!(f, "the configured number of epochs has already run"),
        }
    }
}

impl std::error::Error for ModernLayoutError {}

/// An in-progress modern layout with zero-initialized running state.
pub struct ModernLayout {
    config: ModernLayoutConfig,
    refinement_schedule: bool,
    regular_epochs: bool,
    negative_scale: f64,
    epoch: usize,
    coordinates: Vec<f32>,
    moments: Vec<[f32; 2]>,
    forces: Vec<f32>,
    pending: Vec<(f32, [f32; 2])>,
    /// Fixed target coordinates for a transform. Sources index the layout's
    /// own rows and targets index these rows.
    reference: Option<Vec<f32>>,
}

impl ModernLayout {
    /// Start at the supplied row-major coordinates. Ownership of the buffer
    /// transfers to the layout without a copy.
    pub fn new(
        coordinates: Vec<f32>,
        config: ModernLayoutConfig,
    ) -> Result<Self, ModernLayoutError> {
        Self::build(coordinates, None, config)
    }

    /// Start a transform: the rows move toward and away from the fixed
    /// `reference` rows, as umap-learn 0.6 places new points against the
    /// fitted embedding. Rows without neighbors may hold NaN; like the
    /// reference, they then receive no force.
    pub(crate) fn with_reference(
        coordinates: Vec<f32>,
        reference: Vec<f32>,
        config: ModernLayoutConfig,
    ) -> Result<Self, ModernLayoutError> {
        if config.n_components == 0 || !reference.len().is_multiple_of(config.n_components) {
            return Err(ModernLayoutError::InvalidShape {
                values: reference.len(),
                n_components: config.n_components,
            });
        }
        Self::build(coordinates, Some(reference), config)
    }

    fn build(
        coordinates: Vec<f32>,
        reference: Option<Vec<f32>>,
        config: ModernLayoutConfig,
    ) -> Result<Self, ModernLayoutError> {
        let len = coordinates.len();
        if config.n_components == 0 || !len.is_multiple_of(config.n_components) {
            return Err(ModernLayoutError::InvalidShape {
                values: len,
                n_components: config.n_components,
            });
        }
        for (name, value, positive) in [
            ("learning_rate", config.learning_rate, false),
            ("a", config.a, true),
            ("b", config.b, true),
            ("repulsion_strength", config.repulsion_strength, false),
        ] {
            if !value.is_finite() || value < 0.0 || (positive && value == 0.0) {
                return Err(ModernLayoutError::InvalidParameter { name, value });
            }
        }
        if reference.is_none() {
            for (index, &value) in coordinates.iter().enumerate() {
                if !value.is_finite() {
                    return Err(ModernLayoutError::InvalidCoordinate { index, value });
                }
            }
        }
        Ok(Self {
            config,
            refinement_schedule: false,
            regular_epochs: false,
            negative_scale: 1.0,
            epoch: 0,
            coordinates,
            moments: vec![[0.0; 2]; len],
            forces: vec![0.0; len],
            pending: vec![(0.0, [0.0; 2]); len],
            reference,
        })
    }

    fn n_targets(&self) -> usize {
        let components = self.config.n_components;
        self.reference
            .as_ref()
            .map_or(self.coordinates.len(), Vec::len)
            / components
    }

    pub(crate) fn use_refinement_schedule(&mut self) {
        self.refinement_schedule = true;
    }

    /// Use umap-learn 0.6's epochs for layouts of more than 1,024 rows.
    ///
    /// They attract without the small-layout factor of one half, scaling each
    /// attraction component by the learning rate after it is formed, and
    /// momentum commits its updates in blocks of half the rows, in the
    /// epoch's vertex order, before the next block reads the coordinates.
    pub(crate) fn use_regular_epochs(&mut self) {
        self.regular_epochs = true;
    }

    /// Scale the regular epochs' repulsive coefficient, as umap-learn 0.6
    /// does when it draws negatives from a projection window.
    pub(crate) fn set_negative_scale(&mut self, scale: f64) {
        self.negative_scale = scale;
    }

    pub(crate) fn config(&self) -> &ModernLayoutConfig {
        &self.config
    }

    /// The current row-major coordinates.
    pub fn coordinates(&self) -> &[f32] {
        &self.coordinates
    }

    /// Return the row-major coordinates and consume the running state.
    pub fn into_coordinates(self) -> Vec<f32> {
        self.coordinates
    }

    /// The index of the next epoch to run, starting at zero.
    pub fn next_epoch(&self) -> usize {
        self.epoch
    }

    /// Accumulate the directed positive and negative samples and commit one
    /// epoch. Each `(source, target)` contributes only to its source. To
    /// attract both endpoints, supply both directions. Repeated samples
    /// contribute once per occurrence. Self samples and coincident endpoints
    /// contribute zero.
    ///
    /// All forces read the coordinates from the start of the epoch. The
    /// return value is the post-update snapshot for the epoch just run. To
    /// replay the observed unit-weight schedule, supply an empty epoch 0.
    pub fn step(
        &mut self,
        positive: &[(usize, usize)],
        negative: &[(usize, usize)],
    ) -> Result<&[f32], ModernLayoutError> {
        let samples = positive
            .iter()
            .map(|&edge| (edge, false))
            .chain(negative.iter().map(|&edge| (edge, true)));
        self.step_samples(samples, false)
    }

    /// Apply each scheduled attraction immediately followed by its
    /// repulsions. The starts include the final end of the negative array.
    pub(crate) fn step_scheduled(
        &mut self,
        positive: &[(usize, usize)],
        negative: &[(usize, usize)],
        negative_starts: &[usize],
        vertex_order: &[usize],
    ) -> Result<&[f32], ModernLayoutError> {
        debug_assert_eq!(negative_starts.len(), positive.len() + 1);
        let samples =
            positive
                .iter()
                .zip(negative_starts.windows(2))
                .flat_map(|(&edge, bounds)| {
                    std::iter::once((edge, false)).chain(
                        negative[bounds[0]..bounds[1]]
                            .iter()
                            .map(|&edge| (edge, true)),
                    )
                });
        if self.regular_epochs {
            return self.step_regular(samples, vertex_order);
        }
        self.step_samples(samples, true)
    }

    fn step_samples(
        &mut self,
        samples: impl Iterator<Item = ((usize, usize), bool)>,
        scheduled: bool,
    ) -> Result<&[f32], ModernLayoutError> {
        if self.epoch == self.config.n_epochs {
            return Err(ModernLayoutError::EpochLimit);
        }

        let components = self.config.n_components;
        let n_rows = self.coordinates.len() / components;
        let n_targets = self.n_targets();
        let transform = self.reference.is_some();
        let update = EpochUpdate::new(self.config, self.epoch, scheduled, self.refinement_schedule);
        let (distance, repulsion_strength) = if scheduled {
            // The seeded layouts share a blocked squared-distance reduction.
            (
                DistanceReduction::SeededCompatibility,
                f64::from(self.config.repulsion_strength as f32),
            )
        } else {
            (
                DistanceReduction::Sequential,
                self.config.repulsion_strength,
            )
        };
        let sample_scale = if let EpochUpdate::ScheduledMomentum { alpha, carry } = update {
            for (total, &[velocity, _]) in self.forces.iter_mut().zip(&self.moments) {
                *total = (carry * f64::from(velocity)) as f32;
            }
            alpha
        } else {
            self.forces.fill(0.0);
            1.0
        };

        for ((source, target), repulsive) in samples {
            for (row, n_rows) in [(source, n_rows), (target, n_targets)] {
                if row >= n_rows {
                    return Err(ModernLayoutError::InvalidRow { row, n_rows });
                }
            }
            if (!transform && source == target) || (repulsive && repulsion_strength == 0.0) {
                continue;
            }
            let source = source * components..(source + 1) * components;
            let target = target * components..(target + 1) * components;
            let head = &self.coordinates[source.clone()];
            let tail = match &self.reference {
                Some(reference) => &reference[target],
                None => &self.coordinates[target],
            };
            let q = f64::from(distance.squared(head, tail));
            if transform {
                // umap-learn skips a pair unless its distance is positive,
                // which also skips the NaN rows.
                if q.is_nan() || q <= 0.0 {
                    continue;
                }
            } else if !q.is_finite() {
                return Err(ModernLayoutError::NonFiniteArithmetic);
            }
            if q == 0.0 {
                continue;
            }

            let curve = 1.0 + self.config.a * q.powf(self.config.b);
            if !transform && !curve.is_finite() {
                return Err(ModernLayoutError::NonFiniteArithmetic);
            }
            let scale = if repulsive {
                let norm = q.sqrt();
                let magnitude = (2.0 * self.config.b / ((0.001 + q) * curve)) * norm;
                repulsion_strength * (2.0 * magnitude.tanh() / norm)
            } else {
                -2.0 * self.config.a * self.config.b * q.powf(self.config.b - 1.0) / curve
            } * sample_scale;
            for ((total, &head), &tail) in self.forces[source].iter_mut().zip(head).zip(tail) {
                *total = (f64::from(*total) + scale * f64::from(head - tail)) as f32;
            }
        }

        for i in 0..self.coordinates.len() {
            let force = self.forces[i];
            let (coordinate, moments) = update.apply(self.coordinates[i], self.moments[i], force);
            if !transform
                && (!force.is_finite()
                    || !coordinate.is_finite()
                    || !moments.iter().all(|v| v.is_finite()))
            {
                return Err(ModernLayoutError::NonFiniteArithmetic);
            }
            self.pending[i] = (coordinate, moments);
        }

        for (i, &(coordinate, moments)) in self.pending.iter().enumerate() {
            self.coordinates[i] = coordinate;
            self.moments[i] = moments;
        }
        self.epoch += 1;
        Ok(&self.coordinates)
    }
}

impl ModernLayout {
    /// One scheduled epoch with the regular (more than 1,024 rows) updates.
    fn step_regular(
        &mut self,
        samples: impl Iterator<Item = ((usize, usize), bool)>,
        vertex_order: &[usize],
    ) -> Result<&[f32], ModernLayoutError> {
        if self.epoch == self.config.n_epochs {
            return Err(ModernLayoutError::EpochLimit);
        }
        let components = self.config.n_components;
        let n_rows = self.coordinates.len() / components;
        let n_targets = self.n_targets();
        let transform = self.reference.is_some();
        let update = EpochUpdate::new(self.config, self.epoch, true, self.refinement_schedule);
        let repulsion_strength = f64::from(self.config.repulsion_strength as f32);
        // Forces are kept at twice the reference's scale, as in the small
        // layout: its attraction is halved, so this one is doubled.
        let (attraction_scale, repulsion_scale) =
            if let EpochUpdate::ScheduledMomentum { alpha, carry } = update {
                for (total, &[velocity, _]) in self.forces.iter_mut().zip(&self.moments) {
                    *total = (carry * f64::from(velocity)) as f32;
                }
                (2.0 * alpha, alpha)
            } else {
                self.forces.fill(0.0);
                (2.0, 1.0)
            };
        let samples: Vec<_> = samples.collect();
        let block_size = match update {
            EpochUpdate::ScheduledMomentum { .. } => (n_rows / 2).max(1),
            _ => n_rows,
        };
        let mut block_of = vec![0; n_rows];
        if block_size < n_rows {
            if vertex_order.len() != n_rows {
                return Err(ModernLayoutError::InvalidShape {
                    values: vertex_order.len(),
                    n_components: n_rows,
                });
            }
            for (position, &vertex) in vertex_order.iter().enumerate() {
                if vertex >= n_rows {
                    return Err(ModernLayoutError::InvalidRow {
                        row: vertex,
                        n_rows,
                    });
                }
                block_of[vertex] = position / block_size;
            }
        }
        let n_blocks = n_rows.div_ceil(block_size);
        for block in 0..n_blocks {
            for &((source, target), repulsive) in &samples {
                for (row, n_rows) in [(source, n_rows), (target, n_targets)] {
                    if row >= n_rows {
                        return Err(ModernLayoutError::InvalidRow { row, n_rows });
                    }
                }
                if block_of[source] != block
                    || (!transform && source == target)
                    || (repulsive && repulsion_strength == 0.0)
                {
                    continue;
                }
                let source = source * components..(source + 1) * components;
                let target = target * components..(target + 1) * components;
                let head = &self.coordinates[source.clone()];
                let tail = match &self.reference {
                    Some(reference) => &reference[target],
                    None => &self.coordinates[target],
                };
                let q = f64::from(DistanceReduction::SeededCompatibility.squared(head, tail));
                if transform {
                    if q.is_nan() || q <= 0.0 {
                        continue;
                    }
                } else if !q.is_finite() {
                    return Err(ModernLayoutError::NonFiniteArithmetic);
                }
                if q == 0.0 {
                    continue;
                }
                let curve = 1.0 + self.config.a * q.powf(self.config.b);
                if !transform && !curve.is_finite() {
                    return Err(ModernLayoutError::NonFiniteArithmetic);
                }
                let forces = self.forces[source].iter_mut().zip(head).zip(tail);
                if repulsive {
                    let norm = q.sqrt();
                    let magnitude =
                        (self.negative_scale * 2.0 * self.config.b / ((0.001 + q) * curve)) * norm;
                    let scale =
                        repulsion_strength * (2.0 * magnitude.tanh() / norm) * repulsion_scale;
                    for ((total, &head), &tail) in forces {
                        *total = (f64::from(*total) + scale * f64::from(head - tail)) as f32;
                    }
                } else {
                    let coefficient =
                        -2.0 * self.config.a * self.config.b * q.powf(self.config.b - 1.0) / curve;
                    for ((total, &head), &tail) in forces {
                        // The component stays in f64 until it is accumulated.
                        let component = coefficient * f64::from(head - tail);
                        *total = (f64::from(*total) + component * attraction_scale) as f32;
                    }
                }
            }
            for (vertex, _) in block_of.iter().enumerate().filter(|&(_, &b)| b == block) {
                for i in vertex * components..(vertex + 1) * components {
                    let force = self.forces[i];
                    let (coordinate, moments) =
                        update.apply(self.coordinates[i], self.moments[i], force);
                    if !transform
                        && (!force.is_finite()
                            || !coordinate.is_finite()
                            || !moments.iter().all(|v| v.is_finite()))
                    {
                        return Err(ModernLayoutError::NonFiniteArithmetic);
                    }
                    self.coordinates[i] = coordinate;
                    self.moments[i] = moments;
                }
            }
        }
        self.epoch += 1;
        Ok(&self.coordinates)
    }
}

const BETA1: f64 = 0.9_f32 as f64;
const BETA2: f64 = 0.99_f32 as f64;

enum EpochUpdate {
    Momentum { alpha: f64, carry: f64 },
    ScheduledMomentum { alpha: f64, carry: f64 },
    Adam { alpha: f64, bias1: f64, bias2: f64 },
}

impl EpochUpdate {
    fn new(config: ModernLayoutConfig, epoch: usize, scheduled: bool, refinement: bool) -> Self {
        let epochs = config.n_epochs;
        match config.optimizer {
            ModernOptimizer::Momentum => {
                // A refinement decays over min(n_epochs, max(200, n_epochs / 8))
                // warm-up epochs and then holds; otherwise over all epochs.
                let decay_epochs = if refinement {
                    epochs.min((epochs / 8).max(200))
                } else {
                    epochs
                };
                let fraction_left = |epoch: usize| {
                    if epoch < decay_epochs {
                        1.0 - epoch as f64 / decay_epochs as f64
                    } else {
                        0.0
                    }
                };
                let remaining = fraction_left(epoch);
                let previous = fraction_left(epoch.saturating_sub(1));
                let mut alpha = 0.125 * config.learning_rate * remaining * remaining;
                let carry = if refinement {
                    alpha += 0.0025;
                    0.5 - 0.5 * previous * previous
                } else {
                    0.5 - 0.125 * previous * previous
                };
                if scheduled {
                    Self::ScheduledMomentum { alpha, carry }
                } else {
                    Self::Momentum { alpha, carry }
                }
            }
            ModernOptimizer::Adam => {
                let (early_epochs, initial_rate) = if refinement {
                    ((epochs / 8).min(100), 0.5 * config.learning_rate)
                } else {
                    ((epochs / 2).min(100), 2.0 * config.learning_rate)
                };
                let alpha = if epoch < early_epochs {
                    let remaining = 1.0 - epoch as f64 / early_epochs as f64;
                    0.1 + (initial_rate - 0.1) * remaining * remaining
                } else {
                    0.2 - 0.15 * (epoch - early_epochs) as f64 / (epochs - early_epochs) as f64
                };
                let time = (epoch + 1) as f64;
                Self::Adam {
                    alpha,
                    bias1: 1.0 - BETA1.powf(time),
                    bias2: 1.0 - BETA2.powf(time),
                }
            }
        }
    }

    fn apply(&self, coordinate: f32, [first, second]: [f32; 2], force: f32) -> (f32, [f32; 2]) {
        match *self {
            Self::Momentum { alpha, carry } => {
                let update = (carry * f64::from(first) + alpha * f64::from(force)) as f32;
                (coordinate + update, [update, 0.0])
            }
            Self::ScheduledMomentum { .. } => (coordinate + force, [force, 0.0]),
            Self::Adam {
                alpha,
                bias1,
                bias2,
            } => {
                // A coordinate with no force leaves both of its moments intact.
                if force == 0.0 {
                    return (coordinate, [first, second]);
                }
                let first = (BETA1 * f64::from(first) + (1.0 - BETA1) * f64::from(force)) as f32;
                let second =
                    (BETA2 * f64::from(second) + (1.0 - BETA2) * f64::from(force * force)) as f32;
                let update = alpha * (f64::from(first) / bias1)
                    / ((f64::from(second) / bias2).sqrt() + 0.0002);
                ((f64::from(coordinate) + update) as f32, [first, second])
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn momentum(n_epochs: usize, epoch: usize, refinement: bool) -> (f64, f64) {
        let config = ModernLayoutConfig {
            optimizer: ModernOptimizer::Momentum,
            n_components: 2,
            n_epochs,
            learning_rate: 1.0,
            a: 1.0,
            b: 1.0,
            repulsion_strength: 1.0,
        };
        match EpochUpdate::new(config, epoch, true, refinement) {
            EpochUpdate::ScheduledMomentum { alpha, carry } => (alpha, carry),
            _ => unreachable!(),
        }
    }

    #[test]
    fn momentum_refinement_decays_over_its_warm_up_and_then_holds() {
        // The warm-up is min(n_epochs, max(200, n_epochs / 8)) epochs.
        for (n_epochs, warm_up) in [(150, 150), (300, 200), (1600, 200), (2000, 250)] {
            let (alpha, carry) = momentum(n_epochs, warm_up - 1, true);
            assert!(alpha > 0.0025 && carry < 0.5, "{n_epochs}");
            for epoch in warm_up + 1..n_epochs {
                assert_eq!(momentum(n_epochs, epoch, true), (0.0025, 0.5), "{n_epochs}");
            }
        }
    }

    #[test]
    fn momentum_without_refinement_decays_over_all_epochs() {
        let (alpha, _) = momentum(2000, 1999, false);
        assert!(alpha > 0.0);
    }
}
