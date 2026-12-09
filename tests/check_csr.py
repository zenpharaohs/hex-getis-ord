"""Synthetic fixed-neighborhood oracle, usable with either host or CUDA library."""
import ctypes as ct
import sys
import numpy as np

lib = ct.CDLL(sys.argv[1])
lib.gi_csr_abi.restype = ct.c_int
lib.gi_csr_error.restype = ct.c_char_p
lib.gi_csr_backend.restype = ct.c_char_p
assert lib.gi_csr_abi() == 1
ip = np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags='C_CONTIGUOUS')
fp = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS')
lib.gi_csr_create.argtypes = [ct.c_int64, ct.c_int64, ip, ip]
lib.gi_csr_create.restype = ct.c_void_p
lib.gi_csr_free.argtypes = [ct.c_void_p]
lib.gi_csr_accumulate.argtypes = [ct.c_void_p, ct.c_int64, fp, fp, ip, ip, fp, fp, ct.c_int]
lib.gi_csr_accumulate.restype = ct.c_int
lib.gi_csr_set_profiling.argtypes = [ct.c_void_p, ct.c_int]
lib.gi_csr_last_profile.argtypes = [ct.c_void_p, fp]
rng = np.random.default_rng(20261208)
for k in (3, 83, 257):
    neighborhoods = [np.arange(k), np.array([0]), np.arange(0, k, 2), np.arange(k//2)]
    ptr = np.r_[0, np.cumsum([len(a) for a in neighborhoods])].astype(np.int64)
    ix = np.concatenate(neighborhoods).astype(np.int64)
    m = len(neighborhoods)
    ctx = lib.gi_csr_create(k, m, ptr, ix)
    assert ctx, lib.gi_csr_error()
    try:
        timing = np.zeros(6)
        assert not lib.gi_csr_last_profile(ctx, timing)
        assert lib.gi_csr_set_profiling(ctx, 1)
        fields = rng.random((131, k))
        fields[:3] = np.array([0., .1, 1.])[:, None]
        fields[3] = 0; fields[3, 0] = 1
        observed = np.array([0., -1., .5, 1.])
        expected = np.zeros((len(fields), m))
        for s, x in enumerate(fields):
            mean = x[0]+sum(float(v)-float(x[0]) for v in x)/k
            sd = np.sqrt(sum((float(v)-mean)**2 for v in x)/k)
            for i, neighbors in enumerate(neighborhoods):
                degree = len(neighbors)
                denominator = np.sqrt((k*degree-degree**2)/(k-1))*sd
                if denominator > 1e-14:
                    expected[s, i] = (sum(float(x[j]) for j in neighbors)-degree*mean)/denominator
        for moments in (0, 1):
            ge = np.full(m, 2**32, dtype=np.int64); le = ge.copy()
            total = np.zeros(m); sq = np.zeros(m)
            for batch in (fields[:17], fields[17:]):
                ok = lib.gi_csr_accumulate(ctx, len(batch), batch.ravel(), observed,
                    ge, le, total, sq, moments)
                assert ok, lib.gi_csr_error()
                assert lib.gi_csr_last_profile(ctx, timing)
                assert np.isfinite(timing).all() and (timing >= 0).all() and timing[5] > 0
            np.testing.assert_array_equal(ge-2**32, (expected >= observed-1e-12).sum(axis=0))
            np.testing.assert_array_equal(le-2**32, (expected <= observed+1e-12).sum(axis=0))
            np.testing.assert_allclose(total, expected.sum(axis=0) if moments else 0, atol=2e-11)
            np.testing.assert_allclose(sq, (expected**2).sum(axis=0) if moments else 0, atol=2e-10)
        invalid = fields[:1].copy(); invalid[0, 0] = np.nan
        before = [a.copy() for a in (ge, le, total, sq)]
        assert not lib.gi_csr_accumulate(ctx, 1, invalid.ravel(), observed, ge, le, total, sq, 1)
        for old, actual in zip(before, (ge, le, total, sq)):
            np.testing.assert_array_equal(old, actual)
        assert not lib.gi_csr_last_profile(ctx, timing)
    finally:
        lib.gi_csr_free(ctx)
assert not lib.gi_csr_create(3, 1, np.array([0, 2], dtype=np.int64), np.array([0, 0], dtype=np.int64))
print('CSR oracle, constants, full coverage, batch boundaries, int64 counters and invalid inputs passed:',
      lib.gi_csr_backend().decode())
