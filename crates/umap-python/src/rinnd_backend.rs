//! umap-learn 0.6's RINND backend (`nearest_neighbor_backend="rinnd"`) on
//! the vendored rinnd 0.4.4 core, built as rinnd's Python class builds it.

use std::sync::Mutex;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::{ThreadPool, ThreadPoolBuilder};
use rinnd_core::distance::*;
use rinnd_core::index::{NNDescentBuilder, NNDescentIndex};

use crate::metric_row_words;

/// rinnd's `n_jobs`: none keeps the global pool, -1 every available core.
fn thread_pool(n_jobs: Option<isize>) -> PyResult<Option<ThreadPool>> {
    let Some(n_jobs) = n_jobs else {
        return Ok(None);
    };
    let threads = match n_jobs {
        -1 => std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1),
        1.. => n_jobs as usize,
        _ => {
            return Err(PyValueError::new_err(
                "n_jobs must be -1 or a positive integer",
            ));
        }
    };
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map(Some)
        .map_err(|error| PyRuntimeError::new_err(format!("failed to create thread pool: {error}")))
}

fn install<R: Send>(pool: Option<&ThreadPool>, operation: impl FnOnce() -> R + Send) -> R {
    match pool {
        Some(pool) => pool.install(operation),
        None => operation(),
    }
}

/// rinnd's `normalize_rows_inplace`.
fn normalize_rows(data: &mut [f32], dim: usize) {
    if dim == 0 {
        return;
    }
    for row in data.chunks_mut(dim) {
        let norm_sq = row.iter().map(|&x| x * x).sum::<f32>();
        if norm_sq <= 1e-12 {
            continue;
        }
        let inv_norm = norm_sq.sqrt().recip();
        for x in row {
            *x *= inv_norm;
        }
    }
}

trait AnyIndex: Send + Sync {
    fn neighbor_graph(&self) -> (Vec<i32>, Vec<f32>);
    fn query(
        &mut self,
        queries: &[f32],
        n_queries: usize,
        k: usize,
        epsilon: f32,
    ) -> (Vec<i32>, Vec<f32>);
}

impl<D: Distance<f32> + Send + Sync> AnyIndex for NNDescentIndex<D> {
    fn neighbor_graph(&self) -> (Vec<i32>, Vec<f32>) {
        (
            self.neighbor_indices.clone(),
            self.neighbor_distances.clone(),
        )
    }

    fn query(
        &mut self,
        queries: &[f32],
        n_queries: usize,
        k: usize,
        epsilon: f32,
    ) -> (Vec<i32>, Vec<f32>) {
        self.prepare();
        NNDescentIndex::query(self, queries, n_queries, k, epsilon)
    }
}

/// A graph-only build (`graph_only=True`), which cannot be queried.
struct GraphOnly(Vec<i32>, Vec<f32>);

impl AnyIndex for GraphOnly {
    fn neighbor_graph(&self) -> (Vec<i32>, Vec<f32>) {
        (self.0.clone(), self.1.clone())
    }

    fn query(&mut self, _: &[f32], _: usize, _: usize, _: f32) -> (Vec<i32>, Vec<f32>) {
        unreachable!("graph-only indexes are not queried")
    }
}

#[pyclass(module = "umap_alternative._native")]
pub(crate) struct NativeRinndIndex {
    index: Mutex<Box<dyn AnyIndex>>,
    pool: Option<ThreadPool>,
    normalize: bool,
    graph_only: bool,
    n_points: usize,
    dim: usize,
}

#[pymethods]
impl NativeRinndIndex {
    /// `RINND(data, metric, n_neighbors, n_trees, max_candidates, n_iters,
    /// random_state, normalize, input_normalized, graph_only, n_jobs)` with
    /// rinnd's defaults for everything else.
    #[new]
    #[pyo3(signature = (
        data, n_points, dim, metric, n_neighbors, *, n_trees=None, max_candidates=None,
        n_iters=None, random_state=None, normalize=false, input_normalized=false,
        graph_only=false, n_jobs=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        data: &Bound<'_, PyBytes>,
        n_points: usize,
        dim: usize,
        metric: &str,
        n_neighbors: usize,
        n_trees: Option<usize>,
        max_candidates: Option<usize>,
        n_iters: Option<usize>,
        random_state: Option<u64>,
        normalize: bool,
        input_normalized: bool,
        graph_only: bool,
        n_jobs: Option<isize>,
    ) -> PyResult<Self> {
        let data = data.as_bytes();
        if n_points
            .checked_mul(dim)
            .and_then(|count| count.checked_mul(size_of::<f32>()))
            != Some(data.len())
        {
            return Err(PyValueError::new_err("data does not match its shape"));
        }
        let pool = thread_pool(n_jobs)?;
        let parsed = Metric::from_str(metric)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown metric: {metric}")))?;
        let normalize = normalize && matches!(parsed, Metric::Cosine);
        if input_normalized && !normalize {
            return Err(PyValueError::new_err(
                "input_normalized=True requires metric='cosine' and normalize=True",
            ));
        }
        let seed = random_state.unwrap_or(42);
        let n_trees = n_trees
            .unwrap_or_else(|| ((2.0 * (n_points as f64).log10()).round() as usize).clamp(3, 12));
        let build = move || -> PyResult<Box<dyn AnyIndex>> {
            let mut data = metric_row_words(data, f32::from_ne_bytes)?;
            if normalize && !input_normalized {
                normalize_rows(&mut data, dim);
            }
            let mut builder = NNDescentBuilder::from_vec(data, n_points, dim)
                .metric(parsed)
                .n_neighbors(n_neighbors)
                .n_trees(n_trees)
                .delta(0.001)
                .random_seed(seed);
            if !graph_only {
                builder = builder
                    .n_search_trees(1)
                    .search_tree_leaf_budget(1)
                    .diversify_prob(1.0)
                    .pruning_degree_multiplier(1.5);
            }
            if let Some(max_candidates) = max_candidates {
                builder = builder.max_candidates(max_candidates);
            }
            if let Some(n_iters) = n_iters {
                builder = builder.n_iters(n_iters);
            }
            builder = builder.breadth_first_tree_batch_width(6);
            macro_rules! build {
                ($distance:expr, $correction:expr) => {
                    if graph_only {
                        let result = builder.build_graph_with_distance($distance, $correction);
                        Box::new(GraphOnly(result.graph.indices, result.graph.distances))
                            as Box<dyn AnyIndex>
                    } else {
                        Box::new(builder.build_unprepared_with_distance($distance, $correction))
                            as Box<dyn AnyIndex>
                    }
                };
            }
            Ok(match parsed {
                Metric::Euclidean | Metric::L2 => build!(SquaredEuclidean, Some(|d: f32| d.sqrt())),
                Metric::SquaredEuclidean => build!(SquaredEuclidean, None),
                Metric::Manhattan => build!(Manhattan, None),
                Metric::Chebyshev => build!(Chebyshev, None),
                Metric::Canberra => build!(Canberra, None),
                Metric::BrayCurtis => build!(BrayCurtis, None),
                Metric::Cosine if normalize => {
                    build!(AlternativeDot, Some(correct_alternative_cosine))
                }
                Metric::Cosine => build!(AlternativeCosine, Some(correct_alternative_cosine)),
                Metric::Correlation => build!(Correlation, None),
                Metric::Hamming => build!(Hamming, None),
                Metric::Jaccard => build!(Jaccard, None),
                Metric::Dice => build!(Dice, None),
                Metric::Matching => build!(Matching, None),
                Metric::Kulsinski => build!(Kulsinski, None),
                Metric::RogersTanimoto => build!(RogersTanimoto, None),
                Metric::RussellRao => build!(RussellRao, None),
                Metric::SokalMichener => build!(SokalMichener, None),
                Metric::SokalSneath => build!(SokalSneath, None),
                Metric::Yule => build!(Yule, None),
                Metric::Hellinger => build!(Hellinger, None),
                Metric::JensenShannon => build!(JensenShannon, None),
                Metric::SymmetricKL => build!(SymmetricKL, None),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "metric {metric:?} is not enabled for the RINND backend"
                    )));
                }
            })
        };
        let index = py.detach(|| install(pool.as_ref(), build))?;
        Ok(Self {
            index: Mutex::new(index),
            pool,
            normalize,
            graph_only,
            n_points,
            dim,
        })
    }

    /// The stored neighbor graph (without each point itself), row-major.
    fn neighbor_graph(&self) -> (Vec<i32>, Vec<f32>) {
        self.index.lock().expect("index lock").neighbor_graph()
    }

    fn n_points(&self) -> usize {
        self.n_points
    }

    /// Query row-major float32 rows; cosine queries are normalized first.
    fn query(
        &self,
        py: Python<'_>,
        queries: &Bound<'_, PyBytes>,
        n_queries: usize,
        k: usize,
        epsilon: f32,
    ) -> PyResult<(Vec<i32>, Vec<f32>)> {
        if self.graph_only {
            return Err(PyValueError::new_err(
                "a graph-only RINND index cannot be queried",
            ));
        }
        let queries = queries.as_bytes();
        if n_queries
            .checked_mul(self.dim)
            .and_then(|count| count.checked_mul(size_of::<f32>()))
            != Some(queries.len())
        {
            return Err(PyValueError::new_err(
                "query rows do not match the data dimension",
            ));
        }
        let index = &self.index;
        let pool = self.pool.as_ref();
        py.detach(|| {
            let mut queries = metric_row_words(queries, f32::from_ne_bytes)?;
            if self.normalize {
                normalize_rows(&mut queries, self.dim);
            }
            Ok(install(pool, || {
                index
                    .lock()
                    .expect("index lock")
                    .query(&queries, n_queries, k, epsilon)
            }))
        })
    }
}
