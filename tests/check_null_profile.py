"""Per-null timer lifecycle and profile-on/off bitwise output parity."""
import ctypes as ct
import sys
import numpy as np

lib=ct.CDLL(sys.argv[1])
fp=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
ip=np.ctypeslib.ndpointer(dtype=np.int64,ndim=1,flags='C_CONTIGUOUS')
lib.gi_csr_backend.restype=ct.c_char_p
lib.gi_csr_null_rng_version.restype=ct.c_char_p
lib.gi_csr_create.argtypes=[ct.c_int64,ct.c_int64,ip,ip]; lib.gi_csr_create.restype=ct.c_void_p
lib.gi_csr_free.argtypes=[ct.c_void_p]
lib.gi_csr_null_model.argtypes=[ct.c_void_p,ct.c_int64,ip,ip,fp]
lib.gi_csr_null_threads.argtypes=[ct.c_void_p,ct.c_int]
lib.gi_csr_null_scratch_slots.argtypes=[ct.c_void_p]
lib.gi_csr_null_scratch_slots.restype=ct.c_int64
lib.gi_csr_null_last_profile.argtypes=[ct.c_void_p,fp]
lib.gi_csr_null_simulate.argtypes=[ct.c_void_p,ct.c_uint64,ct.c_uint64,ct.c_int64,ct.c_int64,
                                  fp,ip,ip,fp,fp,ct.POINTER(ct.c_double)]
ptr=np.array([0,2,4,6,8],dtype=np.int64)
ix=np.array([0,1,1,2,2,3,0,3],dtype=np.int64)
ctx=lib.gi_csr_create(4,4,ptr,ix)
assert ctx
try:
    split=np.zeros(4)
    assert not lib.gi_csr_null_last_profile(ctx,split)
    if lib.gi_csr_backend()!=b'cuda-fp64':
        print('Split-profile API present; GPU checks skipped on host-only build.')
    else:
        assert lib.gi_csr_null_model(ctx,2,np.array([5,4,7,6,8,3,4,7],dtype=np.int64),
            np.array([6,12],dtype=np.int64),np.array([.1,.4,.7,.2]))
        def run(profile):
            ge,le=np.zeros(8,dtype=np.int64),np.zeros(8,dtype=np.int64)
            sm,sq=np.zeros(4),np.zeros(4)
            times=np.zeros(5)
            p=times.ctypes.data_as(ct.POINTER(ct.c_double)) if profile else None
            assert lib.gi_csr_null_simulate(ctx,923,17,1025,257,np.zeros(4),ge,le,sm,sq,p)
            return (ge,le,sm,sq),times
        plain,_=run(False)
        assert not lib.gi_csr_null_last_profile(ctx,split)
        measured,times=run(True)
        for a,b in zip(plain,measured): np.testing.assert_array_equal(a,b)
        assert lib.gi_csr_null_last_profile(ctx,split)
        assert np.all(np.isfinite(split)) and np.all(split>=0)
        np.testing.assert_allclose(split[:2].sum(),times[1],rtol=1e-6,atol=1e-8)
        np.testing.assert_allclose(split[2:].sum(),times[2],rtol=1e-6,atol=1e-8)
        assert lib.gi_csr_null_threads(ctx,64)
        assert not lib.gi_csr_null_last_profile(ctx,split)
        # A huge population with one draw needs just two hash slots, not a
        # 400-million-element population pool on host or device.
        big=np.full(4,100000000,dtype=np.int64)
        assert lib.gi_csr_null_model(ctx,1,big,np.array([1],dtype=np.int64),np.array([.1,.4,.7,.2]))
        expected_slots=4 if lib.gi_csr_null_rng_version()==b'philox4x32-10-stale-alias-v1' else 2
        assert lib.gi_csr_null_scratch_slots(ctx)==expected_slots
        plain,_=run(False)
        measured,_=run(True)
        for a,b in zip(plain,measured): np.testing.assert_array_equal(a,b)
        for total in (0,400000000):
            assert lib.gi_csr_null_model(ctx,1,big,np.array([total],dtype=np.int64),np.array([.1,.4,.7,.2]))
            assert lib.gi_csr_null_scratch_slots(ctx)==0
            run(False)
        print('Per-null CUDA timers, sums, invalidation and bitwise profile parity passed.')
finally:
    lib.gi_csr_free(ctx)
