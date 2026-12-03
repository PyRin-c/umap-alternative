"""Spectral initialization for fuzzy graphs."""

import warnings
from functools import partial
from math import isqrt

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, diags, eye, issparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.manifold import SpectralEmbedding
from sklearn.metrics import pairwise_distances



def _spectral_initialization(
    graph: csr_matrix, n_components: int, rng: np.random.RandomState
) -> np.ndarray:
    """Return float32 coordinates before layout normalization and advance ``rng``.

    The graph must be a symmetric CSR fuzzy graph with positive stored weights
    and one connected component. Requesting all nontrivial eigenvectors uses a
    dense solve. Solver errors propagate and leave the supplied RNG untouched.
    """
    n_rows, n_columns = graph.shape
    if n_rows != n_columns:
        raise ValueError("spectral initialization requires a square graph")
    if not 1 <= n_components < n_rows:
        raise ValueError("spectral initialization requires 1 <= n_components < n_rows")
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise NotImplementedError("spectral initialization requires a connected graph")

    selected = _spectral_eigenvectors(graph, n_components, rng)
    return _scale_and_perturb(selected, rng)


def _normalized_adjacency(graph):
    graph = graph.astype(np.float32, copy=False)
    degrees = np.asarray(graph.sum(axis=0)).ravel()
    inverse_sqrt_degrees = diags(1.0 / np.sqrt(degrees))
    return inverse_sqrt_degrees @ graph @ inverse_sqrt_degrees


def _spectral_eigenvectors(graph, n_components, rng):
    n_rows = graph.shape[0]
    # Keep the weighted adjacency product in float32 and promote at subtraction.
    laplacian = eye(n_rows, dtype=np.float64, format="csr") - _normalized_adjacency(graph)

    n_eigenpairs = n_components + 1
    if n_eigenpairs == n_rows:
        eigenvalues, eigenvectors = eigh(laplacian.toarray())
    else:
        eigenvalues, eigenvectors = eigsh(
            laplacian,
            k=n_eigenpairs,
            which="SM",
            v0=np.ones(n_rows, dtype=np.float64),
            ncv=max(2 * n_eigenpairs + 1, isqrt(n_rows)),
            tol=1e-4,
        )

    # Account for the normal starting block before drawing the coordinate noise.
    rng.standard_normal((n_rows, n_eigenpairs))
    return eigenvectors[:, np.argsort(eigenvalues)[1:n_eigenpairs]]


def _modern_spectral_eigenvectors(graph, n_components):
    n_rows = graph.shape[0]
    adjacency = _normalized_adjacency(graph)
    count = n_components + 1
    if count == n_rows:
        laplacian = eye(n_rows, dtype=np.float64, format="csr") - adjacency
        eigenvalues, vectors = eigh(laplacian.toarray())
        order = np.argsort(eigenvalues)
    else:
        eigenvalues, vectors = eigsh(
            adjacency, k=count, which="LA", v0=np.ones(n_rows, dtype=np.float32),
            ncv=max(2 * count + 1, isqrt(n_rows)), tol=1e-4,
        )
        order = np.argsort(eigenvalues)[::-1]
    return vectors[:, order[1:count]]


def _modern_spectral_initialization(graph, features, metric, n_components, rng):
    """Lay out the sampled graph before centering and rescaling."""
    n_rows = graph.shape[0]
    count, labels = connected_components(graph, directed=False)
    if count > 1:
        component_distances = (
            _mean_precomputed_distances if metric == "precomputed" else _centroid_distances
        )
        coordinates = _disconnected_spectral_coordinates(
            graph, features, metric, n_components, rng, labels,
            eigenvectors=_modern_spectral_eigenvectors, component_distances=component_distances,
        )
    elif n_components >= n_rows:
        warnings.warn(
            "Spectral initialisation needs more samples than n_components.\n"
            "Falling back to random initialisation!",
            UserWarning,
            stacklevel=4,
        )
        coordinates = rng.uniform(low=-10.0, high=10.0, size=(n_rows, n_components))
    else:
        coordinates = _modern_spectral_eigenvectors(graph, n_components)
    scale = 40.0 / np.max(np.abs(coordinates))
    coordinates = np.ascontiguousarray(scale * coordinates, dtype=np.float32)
    coordinates += rng.normal(scale=0.01, size=coordinates.shape).astype(np.float32)
    return coordinates


def _scale_and_perturb(coordinates, rng):
    scale = 10.0 / np.max(np.abs(coordinates))
    coordinates = np.ascontiguousarray(scale * coordinates, dtype=np.float32)
    coordinates += (1e-4 * rng.standard_normal(coordinates.shape)).astype(np.float32)
    return coordinates


def _disconnected_spectral_initialization(graph, features, metric, n_components, rng, labels):
    """Place the components and perturb the assembled float32 layout once."""
    coordinates = _disconnected_spectral_coordinates(graph, features, metric, n_components, rng, labels)
    return _scale_and_perturb(coordinates, rng)


# umap-learn calls these through a fastmath wrapper (pairwise_special_metric).
_SPECIAL_CENTROID_METRICS = ("hellinger", "poincare", "symmetric_kl")


def _centroid_distance_function(metric):
    # umap-learn measures centroids with its own distance functions, one pair
    # at a time, so the distances keep their summation order.
    from . import distances
    from ._feature_search import FeatureSearch

    if isinstance(metric, FeatureSearch) and metric.name in _SPECIAL_CENTROID_METRICS:
        return partial(_wrapped_distance, name=metric.name, kwargs=dict(metric.kwds))

    return {
        "euclidean": distances.euclidean,
        "manhattan": distances.manhattan,
        "chebyshev": distances.chebyshev,
        "cosine": distances.cosine,
        "correlation": distances.correlation,
        "canberra": distances.canberra,
        "braycurtis": distances.bray_curtis,
    }.get(metric, metric)


def _wrapped_distance(x, y, *, name, kwargs):
    from . import distances

    return distances._configured_distance(x, y, name, kwargs, wrapped=True)


# For sparse features umap-learn passes scikit-learn the metric's name (the
# names umap-learn's sparse distances share with scikit-learn), so these use
# scikit-learn's own implementations; any other sparse metric is an error.
_SPARSE_CENTROID_METRICS = (
    "braycurtis", "canberra", "chebyshev", "correlation", "cosine", "dice", "euclidean", "hamming",
    "jaccard", "manhattan", "matching", "minkowski", "rogerstanimoto", "russellrao", "sokalsneath",
)


def _centroid_distances(features, metric, groups):
    centroids = np.array(
        [np.asarray(features[rows].mean(axis=0)).ravel() for rows in groups], dtype=np.float64,
    )
    if issparse(features):
        from ._feature_search import FeatureSearch

        name, kwargs = (metric.name, dict(metric.kwds)) if isinstance(metric, FeatureSearch) else (metric, {})
        if name not in _SPARSE_CENTROID_METRICS:
            raise NotImplementedError(
                "Multicomponent layout for custom sparse metrics is not implemented at this time."
            )
        return pairwise_distances(centroids, metric=name, **kwargs)
    return pairwise_distances(centroids, metric=_centroid_distance_function(metric))


def _mean_precomputed_distances(features, _metric, groups):
    distances = np.zeros((len(groups), len(groups)), dtype=np.float64)
    # Average ordered blocks before building the affinity, including any
    # infinite distances introduced by the connectivity cutoff.
    for source, rows in enumerate(groups):
        for target, columns in enumerate(groups):
            if source != target:
                distances[source, target] = features[np.ix_(rows, columns)].mean(dtype=np.float64)
    return distances


def _disconnected_spectral_coordinates(
    graph, features, metric, n_components, rng, labels, *,
    eigenvectors=None, component_distances=_centroid_distances,
):
    if eigenvectors is None:
        eigenvectors = partial(_spectral_eigenvectors, rng=rng)
    order = np.argsort(labels, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(labels))[:-1])
    count = len(groups)
    if count <= 2 * n_components:
        axes = np.eye((count + 1) // 2, n_components)
        centers = np.concatenate((axes, -axes))[:count]
    else:
        distances = component_distances(features, metric, groups)
        centers = SpectralEmbedding(
            n_components=n_components, affinity="precomputed", random_state=rng
        ).fit_transform(np.exp(-(distances**2)))
        centers /= centers.max()

    coordinates = np.empty((graph.shape[0], n_components), dtype=np.float32)
    min_spectral_size = max(2 * n_components, n_components + 2)
    for rows, center in zip(groups, centers):
        # A separate distance query for each center preserves the observed
        # rounding at the zero-distance cutoff.
        distances = pairwise_distances(center.reshape(1, -1), centers)
        radius = distances[distances > 0].min() / 2
        if len(rows) < min_spectral_size:
            local = rng.uniform(-radius, radius, (len(rows), n_components))
        else:
            local = eigenvectors(graph[rows][:, rows], n_components)
            local *= radius / np.max(np.abs(local))
        coordinates[rows] = center + local
    return coordinates
