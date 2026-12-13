"""ctypes binding to libgistar's neighborhood-sum ABI, and local statistics built on it.

The native layer returns, for every site i and radius r, the closed-ball neighbor
count k_i (site i and coincident observations included) and the neighborhood sum
of each payload channel. Everything else here is a few lines of NumPy on top, so
variants of the statistic need no new traversal code.

    import numpy as np, gistar
    ctx = gistar.Context("auto")                      # or "host", "gpu", "stream"
    nb = gistar.Neighborhood(ctx, xy, np.vstack([x, x**2]))
    counts, sums = nb.query(0.05)                      # sums has shape (2, n)

Set GISTAR_LIBRARY or pass `library=` to load a specific build of libgistar.
"""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path

import numpy as np

_BACKENDS = {-1: None, 0: "one thread", 1: "all threads", 2: "GPU"}
_lib = None


class ScoreStats(ct.Structure):
    _fields_ = [("pair_checks", ct.c_uint64), ("resumed_rows", ct.c_uint64), ("passes", ct.c_uint64),
                ("traversal_seconds", ct.c_double), ("correction_seconds", ct.c_double)]


def load(library: str | os.PathLike | None = None) -> ct.CDLL:
    """Load libgistar once; later calls return the same library."""
    global _lib
    if _lib is not None:
        return _lib
    path = library or os.environ.get("GISTAR_LIBRARY")
    if not path:
        raise RuntimeError("Set GISTAR_LIBRARY to a built libgistar (.dylib/.so/.dll) or pass library=")
    lib = ct.CDLL(str(Path(path)))
    f64 = np.ctypeslib.ndpointer(np.float64, flags="C")
    i32 = np.ctypeslib.ndpointer(np.int32, flags="C")
    vp, c_int, c_i64, c_dbl = ct.c_void_p, ct.c_int, ct.c_int64, ct.c_double
    sig = {
        "gi_error": ([], ct.c_char_p),
        "gi_context": ([c_int], vp),
        "gi_context_auto_mode": ([c_int], vp),
        "gi_context_stream_mode": ([c_int, c_i64], vp),
        "gi_close_context": ([vp], None),
        "gi_set_threads": ([vp, c_int], c_int),
        "gi_neighborhood_build": ([vp, f64, f64, c_int, c_int, c_dbl, c_int, c_int, vp], vp),
        "gi_neighborhood_query": ([vp, c_dbl, i32, f64, ct.POINTER(ScoreStats)], c_int),
        "gi_neighborhood_query_points": ([vp, c_dbl, f64, c_int, i32, f64, ct.POINTER(ScoreStats)], c_int),
        "gi_neighborhood_channels": ([vp], c_int),
        "gi_neighborhood_moments": ([vp, c_int, ct.POINTER(c_dbl), ct.POINTER(c_dbl)], c_int),
        "gi_neighborhood_set_expected_queries": ([vp, c_i64], c_int),
        "gi_neighborhood_last_backend": ([vp], c_int),
        "gi_neighborhood_free": ([vp], None),
    }
    for name, (args, res) in sig.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, res
    _lib = lib
    return lib


def _check(ok):
    if not ok:
        raise RuntimeError(_lib.gi_error().decode())
    return ok


class Context:
    """kind: 'host' (CPU; threads=1 serial, 0 all cores), 'gpu' (Metal or CUDA),
    'auto' (calibrated selection) or 'stream' (selection learned from the work).
    mode: 0 FP32, 1 compensated FP32, 2 exact nonnegative integers."""

    def __init__(self, kind="auto", mode=1, threads=None, expected_queries=0, library=None):
        lib = load(library)
        self.mode = mode
        self.handle = None
        if kind == "host":
            self.handle = lib.gi_context(1)
        elif kind == "gpu":
            self.handle = lib.gi_context(0)
        elif kind == "auto":
            self.handle = lib.gi_context_auto_mode(mode)
        elif kind == "stream":
            self.handle = lib.gi_context_stream_mode(mode, expected_queries)
        else:
            raise ValueError(f"Unknown context kind {kind!r}")
        _check(self.handle)
        if threads is not None:
            _check(lib.gi_set_threads(self.handle, threads))

    def close(self):
        if getattr(self, "handle", None):
            _lib.gi_close_context(self.handle)
            self.handle = None

    __del__ = close


class Neighborhood:
    """Index sites `xy` (n, 2) carrying `payload` (channels, n) or (n,)."""

    def __init__(self, ctx: Context, xy, payload, cell_spacing=None, workers=8):
        self.handle = None
        self.xy = np.ascontiguousarray(xy, dtype=np.float64)
        p = np.atleast_2d(np.asarray(payload, dtype=np.float64))
        self.payload = np.ascontiguousarray(p)
        self.channels, self.n = self.payload.shape
        if self.xy.shape != (self.n, 2):
            raise ValueError("xy must have shape (n, 2) matching the payload")
        if cell_spacing is None:  # about eight sites per cell over the bounding box
            extent = np.ptp(self.xy, axis=0)
            area = max(float(extent[0]*extent[1]), 1e-300)
            cell_spacing = float(np.sqrt(8*area/self.n)) or 1.0
        self.ctx = ctx  # keep the context (and library) alive while the index exists
        self.handle = _check(_lib.gi_neighborhood_build(ctx.handle, self.xy.ravel(), self.payload.ravel(),
                                                        self.n, self.channels, cell_spacing, workers,
                                                        ctx.mode, None))

    def query(self, radius, stats=False):
        counts = np.empty(self.n, np.int32)
        sums = np.empty((self.channels, self.n), np.float64)
        st = ScoreStats()
        _check(_lib.gi_neighborhood_query(self.handle, float(radius), counts, sums.ravel(), ct.byref(st)))
        return (counts, sums, st) if stats else (counts, sums)

    def query_points(self, points, radius, stats=False):
        """Counts and raw channel sums of the sites within `radius` of each point.

        points: (m, 2) array of locations in the sites' units; they need not be
        sites. Returns counts (m,) int32 and sums (channels, m).
        """
        q = np.ascontiguousarray(points, np.float64).reshape(-1, 2)
        m = q.shape[0]
        counts = np.empty(m, np.int32)
        sums = np.empty((self.channels, m), np.float64)
        st = ScoreStats()
        if m == 0:
            return (counts, sums, st) if stats else (counts, sums)
        _check(_lib.gi_neighborhood_query_points(self.handle, float(radius), q.ravel(), m,
                                                 counts, sums.ravel(), ct.byref(st)))
        return (counts, sums, st) if stats else (counts, sums)

    def moments(self, channel=0):
        mean, sd = ct.c_double(), ct.c_double()
        _check(_lib.gi_neighborhood_moments(self.handle, channel, ct.byref(mean), ct.byref(sd)))
        return mean.value, sd.value

    def expect_queries(self, count):
        _check(_lib.gi_neighborhood_set_expected_queries(self.handle, int(count)))

    @property
    def last_backend(self):
        return _BACKENDS[_lib.gi_neighborhood_last_backend(self.handle)]

    def close(self):
        if getattr(self, "handle", None):
            _lib.gi_neighborhood_free(self.handle)
            self.handle = None

    __del__ = close


# --- Local statistics from neighborhood sums (binary weights) -------------------
# N_i is the closed ball of radius r around site i, k_i = |N_i| including i.

def gi_star(ctx, xy, x, radius):
    """Getis-Ord Gi*: (S_i - k_i xbar) / (s sqrt(k_i (n - k_i) / (n - 1))), s with divisor n."""
    nb = Neighborhood(ctx, xy, x)
    k, s = nb.query(radius)
    mean, sd = nb.moments(0)
    n = nb.n
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (s[0] - k*mean) / (sd*np.sqrt(k*(n - k)/(n - 1)))
    z[(k == n) | (sd == 0)] = np.nan
    return z


def local_moran(ctx, xy, x, radius):
    """Local Moran I_i = z_i sum_{j in N_i, j != i} z_j / m2, z = x - xbar, m2 = mean(z^2)."""
    x = np.asarray(x, np.float64)
    z = x - x.mean()
    nb = Neighborhood(ctx, xy, z)
    _, s = nb.query(radius)
    return z*(s[0] - z)/np.mean(z*z)


def local_geary(ctx, xy, x, radius):
    """Local Geary c_i = sum_{j in N_i} (z_i - z_j)^2 / m2 = (k z_i^2 - 2 z_i S1 + S2) / m2.
    Uses centered values to limit cancellation; the self term contributes zero."""
    x = np.asarray(x, np.float64)
    z = x - x.mean()
    nb = Neighborhood(ctx, xy, np.vstack([z, z*z]))
    k, s = nb.query(radius)
    c = k*z*z - 2*z*s[0] + s[1]
    return np.maximum(c, 0)/np.mean(z*z)


def neighborhood_rate(ctx, xy, numerator, denominator, radius):
    """Pooled rate sum_{N_i} numerator / sum_{N_i} denominator, e.g. resistant/tested.
    Integer counts in an integer-mode context give exact sums."""
    nb = Neighborhood(ctx, xy, np.vstack([numerator, denominator]))
    k, s = nb.query(radius)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s[0]/s[1], k, s
