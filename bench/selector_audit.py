"""Portable, synthetic selector audit: forced backends versus cold/reusable auto.

Run from any platform with the native radius library. Does not use clinical data,
ArcGIS, or PySAL; the independent sampled oracle is direct FP64.
"""
import argparse
import ctypes as ct
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
from time import perf_counter

import numpy as np
from datasets import dataset
from native_harness import NativeBackend
from sampled_fp64 import direct_rows, sample_ids


NAMES = ('serial', 'parallel', 'gpu', 'auto_once', 'auto_reuse')


def configuration(path):
    lib = ct.CDLL(str(Path(path).resolve()))
    lib.gi_error.restype=ct.c_char_p
    lib.gi_context_auto_mode.argtypes = [ct.c_int]
    lib.gi_context_auto_mode.restype = ct.c_void_p
    lib.gi_selector_version.restype = ct.c_char_p
    lib.gi_last_backend.argtypes = [ct.c_void_p]
    lib.gi_last_backend.restype = ct.c_int
    lib.gi_set_expected_queries.argtypes = [ct.c_void_p, ct.c_int64]
    lib.gi_set_expected_queries.restype = ct.c_int
    fp = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C')
    for name in ('gi_selector_probe', 'gi_build_probe', 'gi_host_build_probe'):
        getattr(lib, name).argtypes = [ct.c_void_p, fp]
        getattr(lib, name).restype = ct.c_int
    return lib


def inspect(path):
    report = json.loads(Path(path).read_text())
    print('Status:', report['status'], '; selector:', report['selector_version'])
    print('Hardware:', json.dumps(report['hardware']))
    print('Context setup seconds (lazy calibration is charged to the triggering query):', report['context_seconds'])
    print('layout n radius fastest_warm auto_once_backend auto_once_penalty auto_reuse_backend auto_reuse_penalty')
    for case in report['cases']:
        rows = case['backends']
        fastest = min(NAMES[:3], key=lambda k: rows[k]['median_query_seconds'])
        # Per-index once cost includes build + the first query. Reuse cost is
        # build + first + timed subsequent queries; all candidates do equal work.
        best_once = min(rows[k]['build_seconds']+rows[k]['first_query_seconds'] for k in NAMES[:3])
        best_reuse = min(rows[k]['sequence_seconds'] for k in NAMES[:3])
        one, reuse = rows['auto_once'], rows['auto_reuse']
        print(case['layout'], case['n'], case['radius'], fastest, one['first_backend'],
              f"{(one['build_seconds']+one['first_query_seconds'])/best_once:.3f}",
              reuse['last_backend'], f"{reuse['sequence_seconds']/best_reuse:.3f}")


def run(args):
    if min(args.sizes) < 3 or min(args.radii) <= 0 or min(args.trials,args.sample) < 1:
        raise ValueError('Positive sizes/radii/trials/sample required')
    folder = Path(args.out).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    library = str(Path(args.library).resolve())
    api = configuration(library)
    from calibration_audit import bind, snapshot
    bind(api)
    api.gi_clear_calibration_cache()
    hardware = dict(system=platform.platform(), cpu=platform.processor(), logical_cpus=os.cpu_count(),
                    affinity_cpus=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
                    slurm_cpus_per_task=os.environ.get('SLURM_CPUS_PER_TASK'),
                    host_thread_limit=os.environ.get('HX_RADIUS_MAX_THREADS'))
    try:
        hardware['nvidia'] = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total',
             '--format=csv,noheader'],text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        hardware['nvidia'] = None
    report = dict(status='running', synthetic_only=True, settings=vars(args), hardware=hardware,
        selector_version=api.gi_selector_version().decode(), library_sha256=hashlib.sha256(Path(library).read_bytes()).hexdigest(),
        started_utc=datetime.now(timezone.utc).isoformat(), context_seconds={}, cases=[],
        notes=['Per-index cold timings use already-created contexts; first auto query may include lazy calibration.',
               'Context creation/calibration is separate and must be added for fresh-process one-shot costs.',
               'Each sequence contains one first query and trials subsequent queries of the SAME radius.',
               'auto_once has no workload hint; auto_reuse is told the sequence length. The auto context is shared across cases.',
               'Radius queries, not permutation generation. Held-out Gaussian clusters and corridors differ from compact calibration clusters.'])
    sources = ['metal/adapter.cpp','metal/gistar.h','bench/selector_audit.py','bench/datasets.py',
               'third_party/hexcore/native/radius/thread_budget.h']
    root = Path(__file__).resolve().parents[1]
    report['source_sha256'] = {p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in sources}
    report['git_commit'] = subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    report['git_status'] = subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True)
    contexts = {}
    warm_index=None
    def save():
        temp=folder/'audit.tmp'; temp.write_text(json.dumps(report,indent=2)+'\n'); temp.replace(folder/'audit.json')
    save()
    try:
        for name in ('serial','parallel','gpu','auto'):
            begin=perf_counter()
            backend=NativeBackend(library,name!='gpu')
            if name=='auto':
                backend.close()
                backend.context=api.gi_context_auto_mode(args.mode)
                if not backend.context:
                    raise RuntimeError(backend.lib.gi_error().decode())
            elif name=='parallel':
                backend.set_threads(0)
            contexts[name]=backend
            report['context_seconds'][name]=perf_counter()-begin
        report['calibration_initial']=snapshot(api,contexts['auto'].context)
        times=np.zeros(48); builds=np.zeros(4)
        assert api.gi_selector_probe(contexts['auto'].context,times)
        assert api.gi_build_probe(contexts['auto'].context,builds)
        report['probe_seconds']=times.tolist()
        # Missing CPU 200k probe entries are expected: JSON uses null, not NaN.
        report['probe_seconds']=[float(v) if np.isfinite(v) else None for v in times]
        report['gpu_build_probe_seconds']=builds.tolist()
        assert api.gi_host_build_probe(contexts['auto'].context,builds)
        report['host_build_probe_seconds']=builds.tolist()
        # Equalize GPU clock/power state before each backend, without warming
        # the measured index or changing the selector's remaining-query hint.
        warm_xy,warm_values=dataset('uniform',20000)
        if args.mode==2: warm_values=np.rint(warm_values*30)
        warm_b=contexts['gpu']; phases=np.zeros(4)
        warm_index=warm_b.lib.gi_build_sum(warm_b.context,warm_xy,warm_values,20000,(8/20000)**.5,
                                          args.workers,args.mode,phases)
        if not warm_index: raise RuntimeError(warm_b.lib.gi_error().decode())
        warm_counts=np.empty(20000,np.int32); warm_z=np.empty(20000)
        report['gpu_preconditioning_seconds_per_backend']=.25
        for n in args.sizes:
            for layout in args.layouts:
                xy,values=dataset('clustered' if layout=='clustered' else 'uniform',n)
                if layout=='corridor':
                    xy[:,1]*=.01
                if args.mode==2:
                    values=np.rint(values*30)
                for radius in args.radii:
                    case=dict(layout=layout,n=n,radius=radius,backends={})
                    reference=None
                    for name in NAMES:
                        b=contexts['auto' if name.startswith('auto') else name]
                        until=perf_counter()+.25
                        while perf_counter()<until:
                            if not warm_b.lib.gi_score(warm_index,.12,warm_counts,warm_z):
                                raise RuntimeError(warm_b.lib.gi_error().decode())
                        phases=np.zeros(4)
                        begin=perf_counter()
                        index=b.lib.gi_build_sum(b.context,xy,values,n,(8/n)**.5,args.workers,args.mode,phases)
                        built=perf_counter()-begin
                        if not index:
                            raise RuntimeError(b.lib.gi_error().decode())
                        try:
                            if name=='auto_reuse':
                                assert api.gi_set_expected_queries(index,args.trials+1)
                            counts=np.empty(n,np.int32); z=np.empty(n)
                            durations=[]; chosen=[]
                            for repeat in range(args.trials+1):
                                begin=perf_counter()
                                if not b.lib.gi_score(index,radius,counts,z):
                                    raise RuntimeError(b.lib.gi_error().decode())
                                durations.append(perf_counter()-begin)
                                chosen.append(api.gi_last_backend(index))
                                if reference is None:
                                    reference=(counts.copy(),z.copy())
                                np.testing.assert_array_equal(counts,reference[0])
                                np.testing.assert_allclose(z,reference[1],atol=1e-8,rtol=1e-8,equal_nan=True)
                            case['backends'][name]=dict(build_seconds=built,first_query_seconds=durations[0],
                                median_query_seconds=statistics.median(durations[1:]),query_seconds=durations,
                                first_backend=chosen[0],last_backend=chosen[-1],chosen_backends=chosen,
                                sequence_seconds=built+sum(durations), counts_identical=True,
                                calibration_after=snapshot(api,b.context) if name.startswith('auto') else None)
                        finally:
                            b.lib.gi_free(index)
                    errors=[]
                    for _,i,count,z in direct_rows(xy,values,[radius],sample_ids(n,layout,args.sample,1701)):
                        assert count==reference[0][i]
                        errors.append(abs(z-reference[1][i]) if np.isfinite(z) and np.isfinite(reference[1][i]) else
                                      0. if np.isnan(z) and np.isnan(reference[1][i]) else float('inf'))
                    case['fp64_sample_max_abs_error']=float(max(errors))
                    case['fp64_sites_checked']=min(n,args.sample)
                    if max(errors)>1e-4:
                        raise AssertionError('Sampled FP64 check failed')
                    report['cases'].append(case); save()
                    print(json.dumps({k:v for k,v in case.items() if k!='backends'}),flush=True)
        if report['source_sha256']!={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in sources}:
            raise RuntimeError('Sources changed during benchmark')
        warm_b.lib.gi_free(warm_index); warm_index=None
        report['calibration_final']=snapshot(api,contexts['auto'].context)
        assert api.gi_selector_probe(contexts['auto'].context,times)
        report['probe_seconds']=[float(v) if np.isfinite(v) else None for v in times]
        assert api.gi_build_probe(contexts['auto'].context,builds)
        report['gpu_build_probe_seconds']=builds.tolist()
        assert api.gi_host_build_probe(contexts['auto'].context,builds)
        report['host_build_probe_seconds']=builds.tolist()
        report['status']='passed'
    except Exception as exc:
        report.update(status='failed',error=str(exc)); raise
    finally:
        if warm_index: contexts['gpu'].lib.gi_free(warm_index)
        for b in contexts.values(): b.close()
        report['finished_utc']=datetime.now(timezone.utc).isoformat(); save()
    inspect(folder/'audit.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inspect')
    p.add_argument('--library')
    p.add_argument('--out')
    p.add_argument('--sizes',type=int,nargs='+',default=[49,200,2000,20000,100000])
    p.add_argument('--radii',type=float,nargs='+',default=[.025,.12])
    p.add_argument('--layouts',nargs='+',choices=('uniform','clustered','corridor'),default=['uniform','clustered','corridor'])
    p.add_argument('--mode',type=int,choices=(0,1,2),default=1)
    p.add_argument('--trials',type=int,default=3)
    p.add_argument('--sample',type=int,default=32)
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    if args.inspect: inspect(args.inspect)
    elif not args.library or not args.out: p.error('--library and --out required')
    else: run(args)
