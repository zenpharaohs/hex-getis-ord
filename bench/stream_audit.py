"""Synthetic stream audit: finite index lifetimes, context reuse and invalidation.

Every timed stream runs in a fresh subprocess. Session wall time includes context
creation, explicit/lazy calibration, builds, scores and teardown. Input creation,
library loading, output allocation, oracle checks and file I/O are separate.
No clinical inputs, inference RNG or production selector changes.
"""
import argparse
from collections import Counter
import ctypes as ct
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
from time import perf_counter

import numpy as np
from calibration_audit import bind, snapshot
from sampled_fp64 import direct_rows, sample_ids
from selector_audit import configuration

POLICIES = ('serial', 'parallel', 'gpu', 'auto_default', 'auto_hint', 'auto_warm', 'stream_unknown', 'stream_unhinted', 'stream_known')
SCENARIOS = ('fixed', 'changing', 'invalidating', 'profile-reset')


def schedule(scenario, queries, invalidate_every, radii):
    if scenario not in SCENARIOS or queries < 1 or invalidate_every < 1:
        raise ValueError('Invalid stream schedule')
    if not radii or any(not math.isfinite(r) or r < 0 for r in radii):
        raise ValueError('Finite nonnegative radii required')
    epochs = [q if scenario == 'changing' else q // invalidate_every
              if scenario == 'invalidating' else 0 for q in range(queries)]
    resets = [scenario == 'profile-reset' and q > 0 and q % invalidate_every == 0
              for q in range(queries)]
    events = [None]*queries
    end = queries
    for q in range(queries-1,-1,-1):
        if q == queries-1 or epochs[q+1] != epochs[q] or resets[q+1]:
            end = q+1
        events[q] = dict(query=q, epoch=epochs[q], radius=radii[q % len(radii)],
                         reset_profile=resets[q], remaining_index_queries=end-q)

    return events


def geometry(n, layout, epoch, seed, mode):
    rng = np.random.default_rng(np.random.SeedSequence([seed, n, epoch]))
    xy = rng.random((n, 2))
    if layout == 'clustered':
        centers = rng.random((12, 2))
        xy = centers[rng.integers(12, size=n)] + rng.normal(0, .04, (n, 2))
    elif layout == 'corridor':
        xy[:, 1] *= .01
    elif layout != 'uniform':
        raise ValueError('Unknown layout')
    p = .12 + .45*np.exp(-((xy-[.5, .5])**2).sum(axis=1)/.025)
    values = rng.binomial(30, p).astype(np.float64)
    if mode != 2:
        values /= 30
    return np.ascontiguousarray(xy), values


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native_api(library):
    api = configuration(library)
    bind(api)
    api.gi_context.argtypes = [ct.c_int]
    api.gi_context.restype = ct.c_void_p
    api.gi_set_threads.argtypes = [ct.c_void_p, ct.c_int]
    api.gi_set_threads.restype = ct.c_int
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C')
    xy = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags='C')
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C')
    api.gi_build_sum.argtypes = [ct.c_void_p, xy, f64, ct.c_int, ct.c_double,
                                ct.c_int, ct.c_int, f64]
    api.gi_build_sum.restype = ct.c_void_p
    api.gi_score.argtypes = [ct.c_void_p, ct.c_double, i32, f64]
    api.gi_score.restype = ct.c_int
    api.gi_free.argtypes = [ct.c_void_p]
    api.gi_free.restype = None
    api.gi_close_context.restype = None
    api.gi_context_stream_mode.argtypes=[ct.c_int,ct.c_int64]
    api.gi_context_stream_mode.restype=ct.c_void_p
    api.gi_set_stream_startup_estimate.argtypes=[ct.c_void_p,ct.c_double]
    api.gi_set_stream_startup_estimate.restype=ct.c_int
    api.gi_stream_stats.argtypes=[ct.c_void_p,ct.POINTER(StreamStats)]
    api.gi_stream_stats.restype=ct.c_int
    return api


class StreamStats(ct.Structure):
    _fields_=[(name,ct.c_uint64) for name in ('queries','serial_queries','parallel_queries',
              'gpu_queries','exploration_queries','indexes_created','gpu_initializations','allocation_resets')]+[
              ('remaining_queries',ct.c_int64)]+[(name,ct.c_double) for name in
              ('baseline_work_seconds','exploration_seconds','gpu_initialization_seconds','startup_estimate_seconds')]+[
              ('timing_cells',ct.c_uint64),('gpu_available',ct.c_int)]


def stream_snapshot(api,ctx):
    value=StreamStats()
    if not api.gi_stream_stats(ctx,ct.byref(value)):
        raise RuntimeError('Cannot read stream diagnostics')
    return {name:getattr(value,name) for name,_ in StreamStats._fields_}


def worker(config, policy, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(Path(config).read_text())
    start = perf_counter()
    # All policies receive byte-identical, already available synthetic inputs.
    with np.load(cfg['inputs'], allow_pickle=False) as data:
        versions = {int(k[2:]): (data[k].copy(), data['v_'+k[2:]].copy())
                    for k in data.files if k.startswith('x_')}
    load_seconds = perf_counter()-start
    n, events = cfg['n'], cfg['events']
    begin = perf_counter()
    counts = np.empty((len(events), n), np.int32)
    scores = np.empty((len(events), n), np.float64)
    allocation_seconds = perf_counter()-begin
    begin = perf_counter()
    api = native_api(cfg['library'])
    library_seconds = perf_counter()-begin
    streaming = policy.startswith('stream_')
    automatic = policy.startswith('auto_') or streaming
    ctx = index = None
    epoch = None
    rows, contexts, streams = [], [], []
    phases = Counter()
    totals = dict(contexts=0, index_builds=0, index_invalidations=0, profile_resets=0)

    def close_index():
        nonlocal index, epoch
        if index is not None:
            t = perf_counter(); api.gi_free(index)
            phases['index_free_seconds'] += perf_counter()-t
            index = epoch = None

    def close_context():
        nonlocal ctx
        if ctx is not None:
            if automatic:
                contexts.append(snapshot(api, ctx))
                if streaming: streams.append(stream_snapshot(api,ctx))
            t = perf_counter(); api.gi_close_context(ctx)
            phases['context_close_seconds'] += perf_counter()-t
            ctx = None

    def open_context(query):
        nonlocal ctx
        t = perf_counter()
        if streaming:
            end=next((e['query'] for e in events[query+1:] if e['reset_profile']),len(events))
            lifetime=end-query if policy=='stream_known' else 0
            ctx=api.gi_context_stream_mode(cfg['mode'],lifetime)
            if ctx and cfg.get('stream_startup_estimate') is not None:
                if not api.gi_set_stream_startup_estimate(ctx,cfg['stream_startup_estimate']):
                    raise RuntimeError('Invalid stream startup estimate')
        else:
            ctx = api.gi_context_auto_mode(cfg['mode']) if automatic else api.gi_context(policy != 'gpu')
        if not ctx:
            raise RuntimeError(api.gi_error().decode())
        if policy == 'parallel' and not api.gi_set_threads(ctx, 0):
            raise RuntimeError(api.gi_error().decode())
        phases['context_setup_seconds'] += perf_counter()-t
        totals['contexts'] += 1
        if policy == 'auto_warm':
            t = perf_counter()
            if not api.gi_calibrate(ctx, 1):
                raise RuntimeError(api.gi_error().decode())
            phases['explicit_calibration_seconds'] += perf_counter()-t

    try:
        start = perf_counter()
        api.gi_clear_calibration_cache()
        open_context(0)
        for event in events:
            if event['reset_profile']:
                close_index(); close_context()
                api.gi_clear_calibration_cache()
                totals['profile_resets'] += 1
                totals['index_invalidations'] += 1
                open_context(event['query'])
            if epoch != event['epoch']:
                if index is not None:
                    totals['index_invalidations'] += 1
                    close_index()
                xy, values = versions[event['epoch']]
                t = perf_counter()
                index = api.gi_build_sum(ctx, xy, values, n, (8/n)**.5,
                                         cfg['workers'], cfg['mode'], np.zeros(4))
                phases['index_prepare_seconds'] += perf_counter()-t
                if not index:
                    raise RuntimeError(api.gi_error().decode())
                epoch = event['epoch']
                totals['index_builds'] += 1
                if policy in ('auto_hint', 'auto_warm') or (streaming and policy!='stream_unhinted'):
                    if not api.gi_set_expected_queries(index, event['remaining_index_queries']):
                        raise RuntimeError('Invalid expected-query hint')
            t = perf_counter()
            q = event['query']
            if not api.gi_score(index, event['radius'], counts[q], scores[q]):
                raise RuntimeError(api.gi_error().decode())
            duration = perf_counter()-t
            phases['score_seconds'] += duration
            rows.append(dict(query=q, epoch=epoch, radius=event['radius'],
                             backend=api.gi_last_backend(index), score_seconds=duration,
                             elapsed_seconds=perf_counter()-start))
        close_index(); close_context()
        session_seconds = perf_counter()-start
    finally:
        close_index(); close_context()

    # Validation/output serialization is deliberately after the timed session.
    ids = cfg['sample_ids']
    selected_counts = np.ascontiguousarray(counts[:, ids])
    selected_scores = np.ascontiguousarray(scores[:, ids])
    count_hashes = [hashlib.sha256(row.tobytes()).hexdigest() for row in counts]
    np.savez(destination/'observations.npz', counts=selected_counts, scores=selected_scores)
    result = dict(status='completed_unvalidated', policy=policy, session_seconds=session_seconds,
                  library_load_seconds=library_seconds, output_allocation_seconds=allocation_seconds,
                  input_load_seconds=load_seconds, phases=dict(phases), totals=totals,
                  queries=rows, calibration_contexts=contexts, stream_contexts=streams, count_sha256=count_hashes,
                  selector_version=api.gi_selector_version().decode())
    atomic_json(destination/'result.json', result)


def validate_observations(row, counts, scores, oracle_counts, oracle_scores, reference_hashes, mode):
    if row['count_sha256'] != reference_hashes:
        raise AssertionError('Complete count vectors disagree with forced serial')
    np.testing.assert_array_equal(counts, oracle_counts)
    np.testing.assert_allclose(scores, oracle_scores, atol=1e-4 if mode == 0 else 1e-8,
                               rtol=1e-5 if mode == 0 else 1e-8, equal_nan=True)
    finite = np.isfinite(scores) & np.isfinite(oracle_scores)
    row['sample_max_abs_fp64_error'] = float(np.max(np.abs(scores[finite]-oracle_scores[finite]))) if finite.any() else 0.
    row['all_count_vectors_verified'] = True
    row['status'] = 'passed'


def sustained_break_even(candidate, baseline):
    if len(candidate) != len(baseline) or not candidate:
        raise ValueError('Equal nonempty prefix sequences required')
    last_bad = -1
    for i,(a,b) in enumerate(zip(candidate,baseline)):
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError('Finite prefix timings required')
        if a>b:
            last_bad=i
    return None if last_bad==len(candidate)-1 else last_bad+2


def analyze_prefixes(case):
    prefixes={}
    for policy in {row['policy'] for row in case['runs']}:
        rows=[row for row in case['runs'] if row['policy']==policy and row['status']=='passed']
        prefixes[policy]=[statistics.median(row['queries'][q]['elapsed_seconds'] for row in rows)
                          for q in range(len(case['events']))]
    cpu=[min(prefixes[p][q] for p in ('serial','parallel') if p in prefixes)
         for q in range(len(case['events']))]
    case['median_prefix_seconds']=prefixes
    case['sustained_cpu_break_even_query']={p:sustained_break_even(v,cpu) for p,v in prefixes.items()}


def summary(report):
    print('Status:', report['status'])
    print('Session wall includes context, calibration, all builds/scores and teardown; validation is excluded.')
    print('scenario layout n policy runs median_ms min_ms max_ms builds contexts probes stream_explorations stream_initializations first_gpu_query sustained_cpu_break_even_query')
    for case in report['cases']:
        for policy in report['settings']['policies']:
            rows = [r for r in case['runs'] if r['policy'] == policy and r['status'] == 'passed']
            if not rows:
                continue
            times = [r['session_seconds']*1000 for r in rows]
            probes = [sum(sum(c['query_calls']) for c in r['calibration_contexts']) for r in rows]
            print(case['scenario'], case['layout'], case['n'], policy, len(rows),
                  *(f'{x:.3f}' for x in (statistics.median(times), min(times), max(times))),
                  rows[0]['totals']['index_builds'], rows[0]['totals']['contexts'], probes,
                  [sum(s['exploration_queries'] for s in row.get('stream_contexts',[])) for row in rows],
                  [sum(s['gpu_initializations'] for s in row['stream_contexts']) if row.get('stream_contexts') else '-' for row in rows],
                  [next((q['query']+1 for q in row['queries'] if q['backend']==2),None) for row in rows],
                  case.get('sustained_cpu_break_even_query',{}).get(policy))


def run(args):
    if args.stream_startup_estimate is not None and (not math.isfinite(args.stream_startup_estimate) or args.stream_startup_estimate<0):
        raise ValueError('Finite nonnegative stream startup estimate required')
    if min(args.sizes) < 3 or min(args.queries, args.repetitions, args.sample, args.invalidate_every, args.workers) < 1:
        raise ValueError('Positive sizes, queries, repetitions, sample, interval and workers required')
    if len(set(args.policies)) != len(args.policies) or 'serial' not in args.policies:
        raise ValueError('Unique policies including serial are required for full-vector count validation')
    if max(args.sizes)*args.queries*36 > 1024**3:
        raise ValueError('Reduce sizes/queries: benchmark inputs plus output history exceed 1 GiB budget')
    for scenario in args.scenarios:
        schedule(scenario,args.queries,args.invalidate_every,args.radii)
    folder = Path(args.out).resolve(); folder.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    sources = ['bench/stream_audit.py','bench/calibration_audit.py','bench/selector_audit.py',
               'bench/sampled_fp64.py','metal/adapter.cpp','metal/gistar.h','metal/stream_policy.hpp',
               'third_party/hexcore/native/radius/thread_budget.h',
               'third_party/hexcore/native/radius/radius_cuda.cu','third_party/hexcore/native/radius/radius.mm']
    hashes = {p:digest(root/p) for p in sources}
    hardware = dict(system=platform.platform(),cpu=platform.processor(),logical_cpus=os.cpu_count(),
                    affinity_cpus=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
                    slurm_cpus_per_task=os.getenv('SLURM_CPUS_PER_TASK'),host_thread_limit=os.getenv('HX_RADIUS_MAX_THREADS'))
    try:
        hardware['nvidia'] = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total',
                                                     '--format=csv,noheader'],text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        hardware['nvidia'] = None
    report = dict(status='running',synthetic_only=True,started_utc=datetime.now(timezone.utc).isoformat(),
                  settings=vars(args),hardware=hardware,source_sha256=hashes,
                  library_sha256=digest(args.library),git_commit=subprocess.check_output(
                  ['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
                  git_status=subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True),cases=[])
    save = lambda: atomic_json(folder/'stream.json',report)
    save()
    try:
        for case_id,(n,layout,scenario) in enumerate(itertools.product(args.sizes,args.layouts,args.scenarios)):
            case_folder = folder/f'case-{case_id:03d}'; case_folder.mkdir()
            events = schedule(scenario,args.queries,args.invalidate_every,args.radii)
            ids = sample_ids(n,layout,args.sample,args.seed).tolist()
            begin = perf_counter()
            versions = {epoch:geometry(n,layout,epoch,args.seed,args.mode) for epoch in sorted({e['epoch'] for e in events})}
            inputs = {}
            for epoch,(xy,values) in versions.items():
                inputs['x_'+str(epoch)],inputs['v_'+str(epoch)] = xy,values
            np.savez(case_folder/'inputs.npz',**inputs)
            preparation_seconds = perf_counter()-begin
            oracle_counts = np.empty((len(events),len(ids)),np.int32)
            oracle_scores = np.empty((len(events),len(ids)),np.float64)
            oracle = {}
            begin = perf_counter()
            for event in events:
                key = (event['epoch'],event['radius'])
                if key not in oracle:
                    xy,values = versions[event['epoch']]
                    oracle[key] = list(direct_rows(xy,values,[event['radius']],ids))
                for j,(_,site,count,z) in enumerate(oracle[key]):
                    oracle_counts[event['query'],j] = count
                    oracle_scores[event['query'],j] = z
            oracle_seconds = perf_counter()-begin
            cfg = dict(library=str(Path(args.library).resolve()),n=n,events=events,inputs=str(case_folder/'inputs.npz'),
                       sample_ids=ids,mode=args.mode,workers=args.workers,stream_startup_estimate=args.stream_startup_estimate)
            atomic_json(case_folder/'config.json',cfg)
            case = dict(n=n,layout=layout,scenario=scenario,events=events,sample_ids=ids,
                        input_sha256=digest(case_folder/'inputs.npz'),input_preparation_seconds=preparation_seconds,
                        oracle_seconds=oracle_seconds,runs=[])
            report['cases'].append(case); save()
            for repetition in range(args.repetitions):
                order = list(args.policies); random.Random(args.seed+case_id*997+repetition).shuffle(order)
                pending = []
                for policy in order:
                    output = case_folder/f'{policy}-{repetition}'
                    command = [sys.executable,str(Path(__file__).resolve()),'--worker',str(case_folder/'config.json'),
                               '--policy',policy,'--destination',str(output)]
                    start = perf_counter()
                    completed = subprocess.run(command,capture_output=True,text=True)
                    elapsed = perf_counter()-start
                    if completed.returncode:
                        (case_folder/f'failure-{policy}-{repetition}.log').write_text(completed.stdout+completed.stderr)
                        raise RuntimeError(f'{policy} worker failed: {completed.stderr[-3000:]}')
                    row = json.loads((output/'result.json').read_text())
                    row.update(repetition=repetition,execution_order=order.index(policy),process_wall_seconds=elapsed)
                    case['runs'].append(row); pending.append((row,output)); save()
                reference = next(row['count_sha256'] for row,_ in pending if row['policy']=='serial')
                for row,output in pending:
                    with np.load(output/'observations.npz',allow_pickle=False) as observations:
                        validate_observations(row,observations['counts'],observations['scores'],
                                              oracle_counts,oracle_scores,reference,args.mode)
                    expected_builds = len({e['epoch'] for e in events}) + sum(e['reset_profile'] for e in events)
                    if row['totals']['index_builds'] != expected_builds:
                        raise AssertionError('Incorrect index invalidation/reuse accounting')
                    if row['totals']['contexts'] != 1+sum(e['reset_profile'] for e in events):
                        raise AssertionError('Incorrect context reset accounting')
                for row,_ in pending:
                    if row['policy'].startswith('stream_'):
                        diagnostics=row['stream_contexts']
                        if sum(s['queries'] for s in diagnostics)!=len(events):
                            raise AssertionError('Stream query accounting mismatch')
                        if sum(s['indexes_created'] for s in diagnostics)!=row['totals']['index_builds']:
                            raise AssertionError('Stream index accounting mismatch')
                        if any(sum(c['query_calls']) for c in row['calibration_contexts']):
                            raise AssertionError('Unexpected synthetic calibration in stream selector')
                for row,_ in pending:
                    if row['policy']=='stream_unhinted':
                        starts=[0]+[e['query'] for e in events if e['reset_profile']]
                        ends=starts[1:]+[len(events)]
                        for start,end,diagnostics in zip(starts,ends,row['stream_contexts']):
                            if end-start<=128 and diagnostics['gpu_initializations']:
                                raise AssertionError('Cold GPU startup in a short unhinted context')
                            first=next((q['query']-start for q in row['queries'][start:end] if q['backend']==2),None)
                            if first is not None and not diagnostics['allocation_resets']:
                                if first<128 or first & (first-1):
                                    raise AssertionError('Unhinted cold startup outside a continuation checkpoint')
                analyze_prefixes(case)
                save()
                print(json.dumps(dict(scenario=scenario,layout=layout,n=n,repetition=repetition,status='passed',
                                      session_ms={r['policy']:round(r['session_seconds']*1000,3) for r,_ in pending})),flush=True)
        if hashes != {p:digest(root/p) for p in sources}:
            raise RuntimeError('Sources changed during benchmark')
        if report['library_sha256'] != digest(args.library):
            raise RuntimeError('Native library changed during benchmark')
        report['status'] = 'passed'
    except Exception as exc:
        report.update(status='failed',error=str(exc)); raise
    finally:
        report['finished_utc'] = datetime.now(timezone.utc).isoformat(); save()
    summary(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inspect')
    parser.add_argument('--library')
    parser.add_argument('--out')
    parser.add_argument('--sizes',type=int,nargs='+',default=[2000,20000])
    parser.add_argument('--layouts',choices=('uniform','clustered','corridor'),nargs='+',default=['uniform','corridor'])
    parser.add_argument('--scenarios',choices=SCENARIOS,nargs='+',default=list(SCENARIOS))
    parser.add_argument('--policies',choices=POLICIES,nargs='+',default=list(POLICIES))
    parser.add_argument('--queries',type=int,default=32)
    parser.add_argument('--invalidate-every',type=int,default=8)
    parser.add_argument('--radii',type=float,nargs='+',default=[.025,.12])
    parser.add_argument('--repetitions',type=int,default=2)
    parser.add_argument('--sample',type=int,default=32)
    parser.add_argument('--seed',type=int,default=20261212)
    parser.add_argument('--mode',type=int,choices=(0,1,2),default=1)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--stream-startup-estimate',type=float,default=None)
    parser.add_argument('--worker',help=argparse.SUPPRESS)
    parser.add_argument('--policy',choices=POLICIES,help=argparse.SUPPRESS)
    parser.add_argument('--destination',help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if not args.policy or not args.destination: parser.error('Worker needs policy and destination')
        worker(args.worker,args.policy,args.destination)
    elif args.inspect:
        summary(json.loads(Path(args.inspect).read_text()))
    elif not args.library or not args.out:
        parser.error('--library and --out are required')
    else:
        run(args)
