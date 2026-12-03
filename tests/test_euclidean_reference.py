"""Public float64 Euclidean distances keep umap-learn 0.6's Numba summation order.

The expected bits were recorded from ``umap.distances.euclidean`` on an AVX2
and FMA CPU. Contiguous rows sum in vector lanes; a strided row is summed one
fused element at a time, which changes the last bit for some widths.
"""

import numpy as np
import pytest

from umap_alternative import distances

CASES = [
    (3, "contiguous", 4624499596944366588),
    (3, "strided", 4624499596944366588),
    (16, "contiguous", 4625265743657931537),
    (16, "strided", 4625265743657931537),
    (17, "contiguous", 4630946264522644344),
    (17, "strided", 4630946264522644344),
    (37, "contiguous", 4631398709689124759),
    (37, "strided", 4631398709689124758),
    (64, "contiguous", 4633845391023335701),
    (64, "strided", 4633845391023335701),
    (192, "contiguous", 4636626636145221541),
    (192, "strided", 4636626636145221538),
]


def rows():
    rng = np.random.default_rng(2026)
    out = {}
    for width in sorted({width for width, _, _ in CASES}):
        out[width] = (rng.standard_normal(width) * 7.0, rng.standard_normal(width))
    return out


ROWS = rows()


@pytest.mark.parametrize(("width", "layout", "bits"), CASES)
def test_float64_euclidean_matches_reference_bits(width, layout, bits):
    x, y = ROWS[width]
    if layout == "strided":
        spaced = np.zeros(2 * width)
        spaced[::2] = x
        x = spaced[::2]
        assert not x.flags.c_contiguous
    assert np.float64(distances.euclidean(x, y)).view(np.uint64) == bits
