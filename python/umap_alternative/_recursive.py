"""Dense PCA anchors and verified graph coarsening for modern layouts."""

import numbers
from math import sqrt

import numpy as np
from scipy.linalg import qr, svd
from scipy.sparse import csr_matrix, issparse
from sklearn.utils.extmath import svd_flip
from sklearn.utils.validation import check_array

from . import _native
from ._curve import _finite_float


_BASE_INIT_THRESHOLD = 1024
_ANCHOR_SAMPLE_SIZE = 16384
_COARSE_EPOCHS = 50


def _robust_spans(coordinates):
    ranks = (len(coordinates) - 1) * np.array([0.05, 0.95], dtype=np.float64)
    floor = np.floor(ranks).astype(np.intp)
    ceiling = np.ceil(ranks).astype(np.intp)
    partitioned = np.partition(coordinates, np.r_[floor, ceiling], axis=0)
    left, right = partitioned[floor], partitioned[ceiling]
    gap = right - left
    offset = (ranks - floor)[:, None]
    # Interpolate from the nearer endpoint in float32. Compute the distance
    # from either endpoint before rounding it to float32.
    lower, upper = np.where(
        offset < 0.5, left + gap * offset.astype(np.float32), right - gap * (1.0 - offset).astype(np.float32),
    )
    spans = upper - lower
    spans[spans == 0] = 1.0
    return spans


def _recursive_base(coordinates, depth):
    coordinates = np.array(coordinates, dtype=np.float32, copy=True, order="C")
    coordinates -= coordinates.mean(axis=0)
    spans = _robust_spans(coordinates)
    target = 3.0 * np.log10(len(coordinates)) * np.log2(depth + 1.0)
    return (coordinates * (target / spans.astype(np.float64))).astype(np.float32)


def _anchor_sample(n_rows, n_components, rng, sample_size=None):
    """Rows that carry PCA anchors, in training order, or None for every row."""
    sample_size = max(_ANCHOR_SAMPLE_SIZE if sample_size is None else sample_size, n_components)
    if n_rows <= sample_size:
        return None
    return np.sort(rng.choice(n_rows, size=sample_size, replace=False))


def _matrix_product(left, right):
    """Multiply matrices with fixed blocks and fused accumulation."""
    result = _native._recursive_matrix_product(left, right, left.dtype == np.float32)
    return np.frombuffer(result, dtype=left.dtype).reshape(left.shape[0], right.shape[1])


def _randomized_pca_scores(centered, n_components, rng):
    # One power iteration, with eight extra sketch columns. Preserve the
    # transpose convention and sign choice used by the reference.
    centered = check_array(centered)
    transposed = centered.shape[0] < centered.shape[1]
    matrix = centered.T if transposed else centered
    sketch = rng.normal(size=(matrix.shape[1], n_components + 8)).astype(matrix.dtype, copy=False)
    operand = _native._RecursivePcaMatrix(matrix, matrix.dtype == np.float32)
    sample = np.frombuffer(operand.sample_range(sketch), dtype=matrix.dtype).reshape(matrix.shape[0], -1)
    basis, _ = qr(sample, mode="economic", check_finite=False)
    reduced = np.frombuffer(operand.project(basis.T), dtype=matrix.dtype).reshape(basis.shape[1], matrix.shape[1])
    left, values, right = svd(reduced, full_matrices=False, lapack_driver="gesdd")
    left, right = svd_flip(_matrix_product(basis, left).copy(), right, u_based_decision=not transposed)
    vectors = right.T if transposed else left
    return vectors[:, :n_components] * values[:n_components]


def _sampled_pca_anchor(features, n_components, rng, *, sample_size=None):
    """PCA scores of the anchor rows, scaled to [0, 10] by axis.

    With `sample_size`, larger inputs first draw that many anchor rows.
    """
    if sample_size is not None:
        rows = _anchor_sample(features.shape[0], n_components, rng, sample_size)
        if rows is not None:
            features = features[rows]
    if issparse(features):
        # Sparse rows are centered on SciPy's column means in their own
        # precision after densifying.
        center = np.asarray(features.mean(axis=0)).ravel()
        centered = features.toarray() - center
    else:
        # Accumulate column sums in float32, then divide and center in float64.
        sample = np.ascontiguousarray(features, dtype=np.float32)
        center = sample.sum(axis=0, dtype=np.float32).astype(np.float64) / len(sample)
        centered = sample.astype(np.float64)
        centered -= center
    scores = np.ascontiguousarray(_randomized_pca_scores(centered, n_components, rng), dtype=np.float32)
    spans = np.ptp(scores, axis=0)
    spans[spans == 0] = 1.0
    scores -= scores.min(axis=0)
    scores /= spans
    scores *= 10.0
    return scores


def _validate_recursive_initialization(ratio, weights, kwds):
    if not isinstance(ratio, numbers.Integral) or ratio not in (2, 3, 4):
        raise ValueError("recursive_coarsening_ratio must be one of 2, 3, or 4")
    if weights not in ("transition", "fuzzy_union"):
        raise ValueError("coarse_layout_weights must be 'transition' or 'fuzzy_union'")
    if kwds is None:
        kwds = {}
    if not isinstance(kwds, dict):
        raise ValueError("recursive_init_kwds must be a dictionary or None")
    supported = {
        "base_init_threshold", "n_embedding_epochs", "anchor_method", "remove_coarse_diagonal",
        "recursive_negative_sample_rate", "recursive_repulsion_strength", "good_initialization_policy",
        "curve_schedule", "recursive_negative_selection_range_mode", "recursive_negative_selection_range_scale",
        "anchor_sample_size",
    }
    unknown = kwds.keys() - supported
    if unknown:
        raise NotImplementedError(f"unsupported recursive_init_kwds {sorted(unknown)!r}")
    if kwds.get("anchor_method", "sampled_pca") != "sampled_pca":
        raise NotImplementedError("recursive initialization supports the sampled_pca anchor")
    threshold = kwds.get("base_init_threshold", _BASE_INIT_THRESHOLD)
    if not isinstance(threshold, numbers.Integral) or threshold < 2:
        raise ValueError("base_init_threshold must be an integer of at least two")
    sample_size = kwds.get("anchor_sample_size", _ANCHOR_SAMPLE_SIZE)
    if not isinstance(sample_size, numbers.Integral) or sample_size <= 0:
        raise ValueError("anchor_sample_size must be a positive integer")
    validated = kwds.copy()
    budget = kwds.get("n_embedding_epochs")
    if budget is not None and (not isinstance(budget, numbers.Integral) or budget < 0):
        raise ValueError("n_embedding_epochs must be a nonnegative integer or None")
    validated["n_embedding_epochs"] = _COARSE_EPOCHS if budget is None else int(budget)
    for name in (
        "recursive_negative_sample_rate", "recursive_repulsion_strength", "recursive_negative_selection_range_scale",
    ):
        if name in kwds:
            value = _finite_float(kwds[name], name)
            if value < 0:
                raise ValueError(f"{name} must be nonnegative")
            validated[name] = value
    if kwds.get("good_initialization_policy", "heuristic") not in ("heuristic", "never", "available", "always"):
        raise ValueError("invalid recursive good_initialization_policy")
    if kwds.get("curve_schedule", "strong_to_one") not in ("strong_to_one", "original"):
        raise NotImplementedError("recursive curve_schedule supports 'strong_to_one' and 'original'")
    if kwds.get("recursive_negative_selection_range_mode", "scaled_coarse") not in (
        "scaled_coarse", "coarse_n", "fixed_200k",
    ):
        raise ValueError("invalid recursive_negative_selection_range_mode")
    return validated


def _recursive_partition(graph, n_parts, seed, *, layout_graph=None):
    degree_graph = graph if layout_graph is None else layout_graph
    degrees = np.asarray(degree_graph.sum(axis=1)).ravel()
    hubs = np.asarray(_native._recursive_hub_order(degrees.tolist())[-n_parts:], dtype=np.intp)
    labels = np.full(len(degrees), -1, dtype=np.intp)
    labels[hubs] = np.arange(n_parts)
    while True:
        known = np.flatnonzero(labels >= 0)
        pending = np.flatnonzero(labels < 0)
        if not len(pending):
            break
        indicator = csr_matrix(
            (np.ones(len(known), dtype=np.float32), (known, labels[known])),
            shape=(len(labels), n_parts),
        )
        # Score the whole frontier before assigning any of its rows. Sparse
        # product order supplies the tie order when two parts have equal support.
        support = graph[pending] @ indicator
        for local, row in enumerate(pending):
            start, stop = support.indptr[local:local + 2]
            if start != stop:
                best = start + np.argmax(support.data[start:stop])
                if support.data[best] >= 1.0:
                    labels[row] = support.indices[best]
        if np.all(labels[pending] < 0):
            break

    # umap-learn's label_outliers: in row order, the first labeled vertex a
    # last-in, first-out search of the neighborhood reaches, else a seeded draw.
    if np.any(labels < 0):
        labels = np.asarray(
            _native._label_outliers(
                graph.indptr.tolist(), graph.indices.tolist(), labels.tolist(), seed.tolist(),
            ),
            dtype=np.intp,
        )
    return labels


def _coarse_graphs(graph, labels, n_parts, weights, remove_diagonal):
    edges = graph.tocoo()
    source, target = labels[edges.row], labels[edges.col]
    keep = source != target if weights == "transition" or remove_diagonal else slice(None)
    source, target, values = source[keep], target[keep], edges.data[keep]
    shape = (n_parts, n_parts)
    if weights == "transition":
        # The next contraction uses raw support and ranks hubs by the
        # normalized layout degrees. Expansion also uses the layout weights.
        # Accumulate duplicate cross-part weights before rounding the layout.
        coarse = csr_matrix((values.astype(np.float64), (source, target)), shape=shape)
        totals = np.asarray(coarse.sum(axis=1)).ravel()
        inverse = np.divide(1.0, totals, out=np.zeros_like(totals), where=totals > 0)
        transition = coarse.multiply(inverse[:, None]).tocsr()
        layout = (transition + transition.T - transition.multiply(transition.T)).astype(np.float32)
        layout.eliminate_zeros()
        return coarse, layout
    elif len(values):
        order = np.lexsort((target, source))
        source, target, values = source[order], target[order], values[order]
        starts = np.r_[0, np.flatnonzero((source[1:] != source[:-1]) | (target[1:] != target[:-1])) + 1]
        complements = np.multiply.reduceat(1.0 - values.astype(np.float64), starts)
        coarse = csr_matrix((1.0 - complements, (source[starts], target[starts])), shape=shape)
    else:
        coarse = csr_matrix(shape, dtype=np.float32)
    coarse.eliminate_zeros()
    coarse.sort_indices()
    coarse = coarse.astype(np.float32)
    return coarse, coarse


def _aggregate_anchors(anchors, labels):
    counts = np.bincount(labels)
    means = np.zeros((len(counts), anchors.shape[1]), dtype=np.float64)
    # Each member contributes its share of the part's mean before summing.
    inverse_counts = 1.0 / counts
    np.add.at(means, labels, anchors * inverse_counts[labels, None])
    return means.astype(np.float32)


def _aggregate_sampled_anchors(anchors, labels, mask):
    """Mean anchor of each part's sampled members, and the parts that have one.

    `anchors` holds the rows of `mask` only. Parts without a sampled member
    are dropped; the returned mask marks the kept parts, or is None once
    every part has one.
    """
    if mask is None:
        return _aggregate_anchors(anchors, labels), None
    members = labels[mask]
    counts = np.bincount(members, minlength=labels.max() + 1)
    means = np.zeros((len(counts), anchors.shape[1]), dtype=np.float64)
    inverse_counts = np.divide(1.0, counts, out=np.zeros(len(counts)), where=counts > 0)
    np.add.at(means, members, anchors * inverse_counts[members, None])
    kept = counts > 0
    return means.astype(np.float32)[kept], (None if kept.all() else kept)


def _fill_unsampled(graph, anchors, mask):
    """Base-case anchors for every row: sampled rows keep theirs, the rest take
    the weighted mean of their sampled neighbors, or else the sampled mean."""
    filled = np.empty((graph.shape[0], anchors.shape[1]), dtype=np.float32)
    filled[mask] = anchors
    fallback = anchors.mean(axis=0)
    for row in np.flatnonzero(~mask):
        span = slice(graph.indptr[row], graph.indptr[row + 1])
        neighbors, weights = graph.indices[span], graph.data[span]
        keep = mask[neighbors]
        total = weights[keep].sum()
        filled[row] = (weights[keep] @ filled[neighbors[keep]]) / total if total > 0.0 else fallback
    return filled


def _share_partition(graph, n_parts, seed, share):
    """Coarse-level parts: label propagation on the layout weights with the share rule."""
    graph = graph.tocsr().sorted_indices()
    degrees = np.asarray(graph.sum(axis=1)).ravel()
    hubs = np.asarray(_native._recursive_hub_order(degrees.tolist())[-n_parts:], dtype=np.intp)
    labels = np.full(graph.shape[0], -1, dtype=np.int64)
    labels[hubs] = np.arange(n_parts)
    labels = np.asarray(
        _native._share_label_propagation(
            graph.indptr.tolist(), graph.indices.tolist(), graph.data.astype(np.float32).tolist(),
            labels.tolist(), float(share), 100, seed.tolist(),
        ),
        dtype=np.intp,
    )
    return np.searchsorted(np.unique(labels), labels)


def _procrustes_unit_rms(coordinates):
    mean = coordinates.sum(axis=0, dtype=np.float32).astype(np.float64) / len(coordinates)
    centered = (coordinates - mean).astype(np.float32)
    squares = np.square(centered).ravel()
    # The reference sums the squared entries in row order in float32.
    np.add.accumulate(squares, out=squares)
    rms = np.sqrt(squares[-1] / np.float32(squares.size))
    return centered / rms if rms != 0 else np.zeros_like(centered)


def _expand_layout(graph, labels, child, anchor, mask=None):
    rows = graph.tocoo().row
    n_rows = len(labels)
    degrees = np.bincount(rows, graph.data, minlength=n_rows)
    expanded = child[labels]
    # Each edge product rounds in float32 before it contributes to a
    # float64 row sum. Keep that precision through centering.
    averages = np.empty_like(expanded, dtype=np.float64)
    for axis, values in enumerate(expanded.T):
        products = graph.data * values[graph.indices]
        averages[:, axis] = np.bincount(rows, products, minlength=n_rows)
    np.divide(averages, degrees[:, None], out=averages, where=degrees[:, None] > 0)
    expanded = 0.5 * (expanded + averages)
    expanded -= expanded.mean(axis=0)
    expanded = expanded.astype(np.float32)
    sampled = expanded if mask is None else expanded[mask]
    left, _, right = svd(
        _matrix_product(_procrustes_unit_rms(sampled).T, _procrustes_unit_rms(anchor)), lapack_driver="gesdd",
    )
    rotation = _matrix_product(left, right)
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = _matrix_product(left, right)
    return _matrix_product(expanded, rotation).copy()


def _modern_recursive_initialization(graph, features, n_components, rng, options, ratio, weights, refine):
    """Return prepared coordinates for the base case or a contracted hierarchy."""
    threshold = options.get("base_init_threshold", _BASE_INIT_THRESHOLD)
    if n_components > min(features.shape):
        raise NotImplementedError("recursive initialization requires enough rows and features for n_components")
    if not np.isfinite(features.data if issparse(features) else features).all():
        raise ValueError("recursive PCA requires finite distances")
    coarse_epochs = options["n_embedding_epochs"]
    levels = []
    contraction_graph = graph
    sample_size = options.get("anchor_sample_size", _ANCHOR_SAMPLE_SIZE)
    # Above the sample size only the sampled rows carry anchors; the mask
    # follows them down the levels.
    rows = _anchor_sample(features.shape[0], n_components, rng, sample_size)
    if rows is None:
        mask = None
        anchor = _sampled_pca_anchor(features, n_components, rng)
    else:
        mask = np.zeros(features.shape[0], dtype=np.bool_)
        mask[rows] = True
        anchor = _sampled_pca_anchor(features[rows], n_components, rng)
    anchors, masks = [anchor], [mask]
    share = options.get("label_propagation_share", 0.1)
    while graph.shape[0] > threshold:
        size = graph.shape[0]
        target = min(threshold, size // 2) if not levels else 2
        n_parts = max(2, size // ratio, target)
        seed = rng.randint(-2**31 + 1, 2**31 - 2, 3)
        if levels and weights != "fuzzy_union":
            labels = _share_partition(graph, n_parts, seed, share)
        else:
            labels = _recursive_partition(contraction_graph, n_parts, seed, layout_graph=graph)
        anchor, mask = _aggregate_sampled_anchors(anchors[-1], labels, masks[-1])
        anchors.append(anchor)
        masks.append(mask)
        child = None
        if n_parts > threshold or coarse_epochs:
            contraction_graph, child = _coarse_graphs(
                contraction_graph, labels, n_parts, weights, options.get("remove_coarse_diagonal", False),
            )
        levels.append((graph, labels, child, coarse_epochs))
        if n_parts <= threshold:
            break
        graph = child
        coarse_epochs = int(coarse_epochs * sqrt(2))
    base = anchors[-1]
    if masks[-1] is not None:
        # Without a coarse level, the sampled rows fill the input graph.
        base_graph = levels[-1][2] if levels else graph
        if base_graph is None:
            _, base_graph = _coarse_graphs(
                contraction_graph, levels[-1][1], n_parts, weights, options.get("remove_coarse_diagonal", False),
            )
        base = _fill_unsampled(base_graph.tocsr().sorted_indices(), base, masks[-1])
    layout = _recursive_base(base, depth=len(anchors))
    policy = options.get("good_initialization_policy", "heuristic")
    for level in range(len(levels) - 1, -1, -1):
        parent, labels, child, budget = levels[level]
        if budget:
            descendants = len(levels) - level - 1
            use_refinement = policy in ("always", "available") or (policy == "heuristic" and descendants >= 2)
            layout = refine(child, layout, budget, rng, depth=level + 1, use_refinement=use_refinement)
        layout = _expand_layout(parent, labels, layout, anchors[level], masks[level])
    return layout
