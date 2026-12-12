"""Synthetic calibration phase/caching audit; no clinical inputs."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter

from selector_audit import configuration


class Stats(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in
                ('total_seconds','data_seconds','host_build_seconds','gpu_build_seconds')]+[
        ('query_seconds',ct.c_double*3),('query_calls',ct.c_uint64*3),
        ('host_indexes',ct.c_uint64),('gpu_indexes',ct.c_uint64),
        ('skipped_density_cells',ct.c_uint64),('stage',ct.c_int),('cache_hit',ct.c_int)]


def bind(api):
    api.gi_calibrate.argtypes=[ct.c_void_p,ct.c_int]
    api.gi_calibrate.restype=ct.c_int
    api.gi_calibration_stats.argtypes=[ct.c_void_p,ct.POINTER(Stats)]
    api.gi_calibration_stats.restype=ct.c_int
    api.gi_clear_calibration_cache.argtypes=[]
    api.gi_close_context.argtypes=[ct.c_void_p]


def snapshot(api,ctx):
    stats=Stats()
    assert api.gi_calibration_stats(ctx,ct.byref(stats))
    return {name:list(getattr(stats,name)) if name in ('query_seconds','query_calls') else getattr(stats,name)
            for name,_ in Stats._fields_}


def timed(call):
    start=perf_counter()
    value=call()
    return value,perf_counter()-start


def run(args):
    library=Path(args.library).resolve()
    root=Path(__file__).resolve().parents[1]
    sources=['metal/adapter.cpp','metal/gistar.h','bench/calibration_audit.py',
             'third_party/hexcore/native/radius/thread_budget.h',
             'third_party/hexcore/native/radius/radius_cuda.cu','third_party/hexcore/native/radius/radius.mm']
    hashes={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in sources}
    report=dict(status='running',synthetic_only=True,system=platform.platform(),
                library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),source_sha256=hashes,
                git_commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
                git_status=subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True),
                cpu_limit=os.environ.get('HX_RADIUS_MAX_THREADS'),runs=[])
    api=configuration(library); bind(api)
    report['selector_version']=api.gi_selector_version().decode()
    api.gi_clear_calibration_cache()
    for label,stage in [('fresh_bootstrap',1),('cached_bootstrap',1),('refinement',2),('cached_full',2)]:
        ctx,setup=timed(lambda:api.gi_context_auto_mode(args.mode))
        if not ctx: raise RuntimeError(api.gi_error().decode())
        try:
            before=snapshot(api,ctx)
            ok,duration=timed(lambda:api.gi_calibrate(ctx,stage)); assert ok
            after=snapshot(api,ctx)
            report['runs'].append(dict(label=label,context_seconds=setup,calibrate_seconds=duration,
                                       before=before,after=after))
            print(label,json.dumps(report['runs'][-1]),flush=True)
        finally: api.gi_close_context(ctx)
    runs=report['runs']
    assert runs[0]['before']['stage']==0 and runs[0]['after']['stage']==1
    for i in (1,3):
        assert runs[i]['after']['cache_hit']==1 and runs[i]['after']['total_seconds']==0
    assert runs[2]['after']['stage']==2
    # Explicit cold full-grid control, in the SAME loaded binary/device.
    api.gi_clear_calibration_cache()
    ctx,setup=timed(lambda:api.gi_context_auto_mode(args.mode)); assert ctx
    try:
        ok,duration=timed(lambda:api.gi_calibrate(ctx,2)); assert ok
        report['cold_full']=dict(context_seconds=setup,calibrate_seconds=duration,stats=snapshot(api,ctx))
    finally: api.gi_close_context(ctx)
    if args.reference_library:
        old=configuration(args.reference_library)
        old.gi_close_context.argtypes=[ct.c_void_p]
        ctx,duration=timed(lambda:old.gi_context_auto_mode(args.mode)); assert ctx
        old.gi_close_context(ctx)
        report['reference_eager']=dict(context_seconds=duration,selector_version=old.gi_selector_version().decode(),
            library_sha256=hashlib.sha256(Path(args.reference_library).read_bytes()).hexdigest())
    assert hashes=={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in sources}
    report['status']='passed'
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    (out/'calibration.json').write_text(json.dumps(report,indent=2)+'\n')
    print('CALIBRATION SUMMARY — seconds')
    for row in runs:
        print(row['label'],f"context={row['context_seconds']:.6f}",f"calibration={row['calibrate_seconds']:.6f}",
              'calls='+str(sum(row['after']['query_calls'])))
    print('cold_full',json.dumps(report['cold_full']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--reference-library')
    parser.add_argument('--mode',type=int,choices=(0,1,2),default=1)
    run(parser.parse_args())
