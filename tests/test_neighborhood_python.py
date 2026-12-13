"""Python neighborhood binding and local statistics, checked by brute force.

Run with GISTAR_LIBRARY pointing at a built libgistar:
    GISTAR_LIBRARY=/path/libgistar.dylib python -m pytest tests/test_neighborhood_python.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
pytestmark = pytest.mark.skipif(not os.environ.get("GISTAR_LIBRARY"), reason="Set GISTAR_LIBRARY")


def brute(xy, radius):
    d2 = ((xy[:, None, :] - xy[None, :, :])**2).sum(-1)
    return d2 <= radius*radius


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1213)
    n = 1500
    centers = rng.random((6, 2))
    xy = centers[rng.integers(6, size=n)] + rng.normal(0, .05, (n, 2))
    tested = rng.integers(1, 40, n)
    resistant = rng.binomial(tested, .1 + .5*np.exp(-((xy - .5)**2).sum(1)/.02))
    return xy, resistant/tested, resistant.astype(float), tested.astype(float)


@pytest.mark.parametrize("kind", ["host", "auto"])
def test_statistics_match_brute_force(data, kind):
    import gistar
    xy, x, resistant, tested = data
    ctx = gistar.Context(kind, mode=1, threads=0 if kind == "host" else None)
    r = .06
    W = brute(xy, r)
    k = W.sum(1)
    n = len(x)
    z = x - x.mean()
    m2 = np.mean(z*z)
    # Gi*
    zz = (W @ x - k*x.mean())/(x.std()*np.sqrt(k*(n - k)/(n - 1)))
    assert np.allclose(gistar.gi_star(ctx, xy, x, r), zz, rtol=0, atol=1e-9)
    # local Moran (self excluded), local Geary
    moran = z*((W @ z) - z)/m2
    assert np.allclose(gistar.local_moran(ctx, xy, x, r), moran, rtol=0, atol=1e-9)
    geary = ((z[:, None] - z[None, :])**2*W).sum(1)/m2
    assert np.allclose(gistar.local_geary(ctx, xy, x, r), geary, rtol=1e-9, atol=1e-8)
    ctx.close()


def test_integer_rates_are_exact(data):
    import gistar
    xy, _, resistant, tested = data
    ctx = gistar.Context("host", mode=2)
    r = .06
    W = brute(xy, r)
    rate, k, s = gistar.neighborhood_rate(ctx, xy, resistant, tested, r)
    assert np.array_equal(k, W.sum(1))
    assert np.array_equal(s[0], W @ resistant) and np.array_equal(s[1], W @ tested)
    assert np.array_equal(rate, (W @ resistant)/(W @ tested))
    ctx.close()


@pytest.mark.parametrize("kind", ["host", "auto"])
def test_point_queries(data, kind):
    import gistar
    xy, _, resistant, tested = data
    ctx = gistar.Context(kind, mode=2)
    h = gistar.Neighborhood(ctx, xy, np.vstack([resistant, tested]))
    r = .06
    rng = np.random.default_rng(7)
    q = rng.random((800, 2))*1.4 - .2
    W = ((q[:, None, :] - xy[None, :, :])**2).sum(-1) <= r*r
    k, s = h.query_points(q, r)
    assert np.array_equal(k, W.sum(1))
    assert np.array_equal(s[0], W @ resistant) and np.array_equal(s[1], W @ tested)
    k0, s0 = h.query(r)
    k1, s1 = h.query_points(xy, r)
    assert np.array_equal(k0, k1) and np.array_equal(s0, s1)
    k2, s2 = h.query_points(np.empty((0, 2)), r)
    assert k2.shape == (0,) and s2.shape == (2, 0)
    h.close()
    ctx.close()
