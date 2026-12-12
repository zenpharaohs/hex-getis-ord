"""Synthetic datasets and the PySAL analytic reference used by the scale sweep.

Copied verbatim from the 8 Dec 2026 benchmark (hexcore_gistar/benchmark_pysal.py)
so regenerated datasets are identical: seed 1701 + n, unit square, rates k/30.
"""
from time import perf_counter

import numpy as np


def dataset(layout, n):
    rng = np.random.default_rng(1701 + n)
    xy = rng.random((n, 2))
    if layout == 'clustered':
        centers = rng.random((12, 2))
        xy = centers[rng.integers(len(centers), size=n)] + rng.normal(0, .04, (n, 2))
    p = .12 + .45 * np.exp(-((xy - [.5, .5])**2).sum(axis=1) / .025)
    return xy, rng.binomial(30, p) / 30


def run_pysal(xy, values, radius):
    from esda import G_Local
    from libpysal.graph import Graph
    start = perf_counter()
    weights = Graph.build_distance_band(xy, radius, binary=True)
    weights = weights.assign_self_weight(1.).transform('B')
    matrix = weights.sparse  # materialize once, charge this to graph setup
    built = perf_counter()
    result = G_Local(values, weights, transform='B', star=True, permutations=0, n_jobs=1)
    end = perf_counter()
    np.testing.assert_array_equal(result.w.unique_ids, np.arange(len(xy)))
    matrix = result.w.sparse
    assert (matrix.diagonal() == 1).all() and (matrix.data == 1).all()
    counts = np.asarray(matrix.sum(axis=1)).ravel()
    return (built-start, end-built, end-start), counts, result.Zs
