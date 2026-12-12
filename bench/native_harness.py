"""Benchmark-only ctypes adapter. NumPy owns inputs and receives native outputs."""
import ctypes as ct
from time import perf_counter

import numpy as np


class ScoreStats(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in ('pair_checks','resumed_rows','passes')] + [
        ('traversal_seconds',ct.c_double),('correction_seconds',ct.c_double)]


class NativeBackend:
    def __init__(self, library, host):
        self.lib = ct.CDLL(str(library))
        array = np.ctypeslib.ndpointer
        f64 = array(np.float64, 1, flags='C')
        self.lib.gi_context.argtypes = [ct.c_int]
        self.lib.gi_context.restype = ct.c_void_p
        self.lib.gi_close_context.argtypes = [ct.c_void_p]
        self.lib.gi_close_context.restype = None
        self.lib.gi_set_threads.argtypes = [ct.c_void_p, ct.c_int]
        self.lib.gi_set_threads.restype = ct.c_int
        self.lib.gi_build.argtypes = [ct.c_void_p,array(np.float64,2,flags='C'),f64,
                                      ct.c_int,ct.c_double,ct.c_int,f64]
        self.lib.gi_build.restype = ct.c_void_p
        self.lib.gi_build_sum.argtypes = [*self.lib.gi_build.argtypes[:-1],ct.c_int,f64]
        self.lib.gi_build_sum.restype = ct.c_void_p
        self.lib.gi_score.argtypes = [ct.c_void_p,ct.c_double,array(np.int32,1,flags='C'),f64]
        self.lib.gi_score.restype = ct.c_int
        self.lib.gi_score_profile.argtypes = [*self.lib.gi_score.argtypes,ct.POINTER(ScoreStats)]
        self.lib.gi_score_profile.restype = ct.c_int
        self.lib.gi_free.argtypes = [ct.c_void_p]
        self.lib.gi_free.restype = None
        self.lib.gi_error.argtypes = []
        self.lib.gi_error.restype = ct.c_char_p
        self.context = self.lib.gi_context(host)
        if not self.context:
            raise RuntimeError(self.lib.gi_error().decode())

    def set_threads(self, threads):
        if not self.lib.gi_set_threads(self.context, threads):
            raise RuntimeError(self.lib.gi_error().decode())

    def close(self):
        self.lib.gi_close_context(self.context)
        self.context = None

    def trial(self, xy, values, radii, workers):
        n = len(values)
        spacing = (8/n)**.5
        phases = np.empty(4)
        start = perf_counter()
        index = self.lib.gi_build(self.context,xy,values,n,spacing,workers,phases)
        if not index:
            raise RuntimeError(self.lib.gi_error().decode())
        try:
            built = perf_counter()
            results, times = [], []
            for r in radii:
                begin = perf_counter()
                counts,z = np.empty(n,np.int32),np.empty(n)
                if not self.lib.gi_score(index,r,counts,z):
                    raise RuntimeError(self.lib.gi_error().decode())
                end = perf_counter()
                times.append((built-start,end-begin,end-start))
                results.append((counts,z))
            return times,phases,results
        finally:
            self.lib.gi_free(index)
