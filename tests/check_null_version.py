"""Cross-version check: classic unchanged, count stream changed and replayable."""
import ctypes as ct
import sys
import numpy as np


def fields(path):
    lib=ct.CDLL(path)
    fp=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
    ip=np.ctypeslib.ndpointer(dtype=np.int64,ndim=1,flags='C_CONTIGUOUS')
    lib.gi_csr_null_rng_version.restype=ct.c_char_p
    lib.gi_csr_create.argtypes=[ct.c_int64,ct.c_int64,ip,ip]; lib.gi_csr_create.restype=ct.c_void_p
    lib.gi_csr_free.argtypes=[ct.c_void_p]
    lib.gi_csr_null_model.argtypes=[ct.c_void_p,ct.c_int64,ip,ip,fp]
    lib.gi_csr_null_fields.argtypes=[ct.c_void_p,ct.c_uint64,ct.c_uint64,ct.c_int64,ct.c_int,fp,ct.POINTER(ct.c_int64)]
    ctx=lib.gi_csr_create(4,4,np.array([0,2,4,6,8],dtype=np.int64),np.array([0,1,1,2,2,3,0,3],dtype=np.int64))
    assert ctx
    try:
        assert lib.gi_csr_null_model(ctx,2,np.array([5,4,7,6,8,3,4,7],dtype=np.int64),
                                   np.array([6,12],dtype=np.int64),np.array([.1,.4,.7,.2]))
        result=[]
        for method in (0,1):
            whole=np.empty((513,4))
            assert lib.gi_csr_null_fields(ctx,73,19,513,method,whole.ravel(),None)
            pieces=[]
            for first,n in ((19,257),(276,256)):
                part=np.empty((n,4))
                assert lib.gi_csr_null_fields(ctx,73,first,n,method,part.ravel(),None)
                pieces.append(part)
            np.testing.assert_array_equal(whole,np.concatenate(pieces))
            result.append(whole)
        return lib.gi_csr_null_rng_version().decode(),result
    finally:
        lib.gi_csr_free(ctx)


old,old_fields=fields(sys.argv[1])
new,new_fields=fields(sys.argv[2])
assert old=='philox4x32-10-partial-fisher-yates-v1'
assert new=='philox4x32-10-floyd-slots-v2'
np.testing.assert_array_equal(old_fields[0],new_fields[0])
assert not np.array_equal(old_fields[1],new_fields[1])
print('v1/v2 versions differ; classic fields unchanged; count fields differ; both replay absolute ranges.')
