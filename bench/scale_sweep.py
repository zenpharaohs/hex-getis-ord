"""Native build-once scaling benchmark, with memory-budgeted full PySAL checks."""
import argparse
import csv
import json
import math
import re
import resource
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from native_harness import NativeBackend, ScoreStats
from datasets import dataset, run_pysal

GIB = 1024**3
RADII = [.025,.04,.055,.07,.085,.10,.12]
# Budget the graph, pandas indexes, SciPy matrices and transient copies used
# by Graph.build_distance_band and G_Local. This is a planning estimate.
BYTES_PER_EDGE = 384


def available_bytes():
    report = subprocess.check_output(['/usr/bin/vm_stat'],text=True)
    page = int(re.search(r'page size of (\d+) bytes',report)[1])
    pages = [int(re.search(r'^Pages '+kind+r':\s+(\d+)',report,re.M)[1])
             for kind in ('free','inactive')]
    return page*sum(pages)


def budget(args):
    # Keep room for macOS, other applications and the parent process.
    available = available_bytes()
    automatic = int(.55*available)
    return automatic if args.pysal_gib is None else min(int(args.pysal_gib*GIB),int(.85*available))


def estimated_peak(n,edges):
    return 512*1024**2 + 512*n + BYTES_PER_EDGE*int(edges)


def score_trial(backend,xy,v,radii,workers,rep,sum_mode=0):
    n = len(v)
    phases = np.empty(4)
    start = perf_counter()
    index = backend.lib.gi_build_sum(backend.context,xy,v,n,(8/n)**.5,workers,sum_mode,phases)
    if not index:
        raise RuntimeError(backend.lib.gi_error().decode())
    built = perf_counter()-start
    elapsed = built
    results,times = [],[]
    try:
        for radius in radii:
            start = perf_counter()
            counts,z = np.empty(n,np.int32),np.empty(n)
            stats=ScoreStats()
            if not backend.lib.gi_score_profile(index,radius,counts,z,stats):
                raise RuntimeError(backend.lib.gi_error().decode())
            score = perf_counter()-start
            elapsed += score
            results.append((counts,z))
            times.append([built,score,elapsed,*phases,stats.pair_checks,stats.resumed_rows,stats.passes,stats.traversal_seconds,stats.correction_seconds])
            print(f'  trial {rep} r={radius:g}: build {built:.3f}s, score {score:.3f}s, {stats.pair_checks} FP64 pairs, {stats.passes} passes',flush=True)
    finally:
        backend.lib.gi_free(index)
    return times,results


def check_worker(case_dir, radius, output, limit):
    # A new process for each reference graph releases its entire working set.
    xy = np.load(case_dir/'xy.npy',mmap_mode='r')
    v = np.load(case_dir/'v.npy',mmap_mode='r')
    counts = np.load(case_dir/'counts.npy',mmap_mode='r')
    scores = np.load(case_dir/'z.npy',mmap_mode='r')
    tree = cKDTree(xy)
    edges = int(tree.count_neighbors(tree,radius))  # directed, self inclusive
    del tree
    meta = dict(independent_edges=edges,estimated_peak_gib=estimated_peak(len(v),edges)/GIB)
    if estimated_peak(len(v),edges)>limit:
        return dict(meta,status='over_budget_independent_count')
    _,pc,pz = run_pysal(xy,v,radius)
    np.testing.assert_equal(int(pc.sum()),edges)
    bad_counts = int(np.count_nonzero(counts!=pc))
    with np.errstate(invalid='ignore'):
        err = np.abs(scores-pz)
    err = np.where(np.isnan(scores)&np.isnan(pz),0,np.where(np.isfinite(err),err,np.inf))
    np.savez_compressed(output,site_id=np.arange(len(v),dtype='i4'),native_count=counts,
                        pysal_count=pc.astype('i4'),native_z=scores,pysal_z=pz)
    bad_z = int(np.count_nonzero(err>1e-4))
    return dict(meta,status='mismatch' if bad_counts or bad_z else 'passed',
                sites_checked=len(v),count_errors=bad_counts,z_errors=bad_z,
                max_abs_dz=float(err.max()),worker_peak_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/GIB)


def validate(args,data,layout,n,r,kind,counts,z,folder,case_dir):
    limit=budget(args)
    edges=int(counts.sum(dtype=np.int64))
    plan=estimated_peak(n,edges)
    info=dict(layout=layout,n=n,radius=r,kind=kind,native_edges=edges,budget_gib=limit/GIB,
              estimated_peak_gib=plan/GIB,sites_checked=0)
    if plan>limit:
        return dict(info,status='over_budget')
    if not (case_dir/'xy.npy').exists():
        np.save(case_dir/'xy.npy',data[0])
        np.save(case_dir/'v.npy',data[1])
    np.save(case_dir/'counts.npy',counts)
    np.save(case_dir/'z.npy',z)
    name=f'{layout}_{n}_{kind}_{r!r}.npz'
    cmd=[sys.executable,__file__,'worker',str(case_dir),repr(r),str(folder/name),str(limit)]
    proc=subprocess.run(cmd,text=True,stdout=subprocess.PIPE)
    if proc.returncode:
        return dict(info,status=f'reference_failed_exit_{proc.returncode}')
    result=json.loads(proc.stdout)
    if result.get('sites_checked'):
        result['site_file']=name
    return dict(info,**result)


def open_csv(f,fields):
    w=csv.DictWriter(f,fields.split())
    w.writeheader()
    return w


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--library',required=True,type=Path,help='libgistar.dylib (or .so) built from this repository')
    p.add_argument('--output',type=Path,default=Path('.'))
    p.add_argument('--sizes',nargs='+',type=int,default=[100_000,1_000_000])
    p.add_argument('--layouts',nargs='+',choices=['uniform','clustered'],default=['uniform','clustered'])
    p.add_argument('--radii',nargs='+',type=float,default=RADII)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--trials',type=int,default=3)
    p.add_argument('--pysal-gib',type=float)
    p.add_argument('--sample-fp64',type=int,metavar='SITES',help='Use a direct FP64 sample per dataset instead of building PySAL graphs')
    p.add_argument('--sample-seed',type=int,default=1701)
    p.add_argument('--host-check',action='store_true')
    p.add_argument('--threads',type=int,default=1,
                   help='CPU threads for --host-check traversal (0 = all cores); results are bitwise identical')
    p.add_argument('--sum-mode',type=int,choices=[0,1,2],default=1,
                   help='gi_build_sum mode: 0 plain FP32, 1 compensated FP32 (default, as used by werneburg-research), 2 exact integer')
    args=p.parse_args()
    if (min(args.sizes)<2 or min(args.workers,args.trials)<1 or
        any(not math.isfinite(r) or r<=0 for r in args.radii) or
        (args.pysal_gib is not None and (not math.isfinite(args.pysal_gib) or args.pysal_gib<=0))):
        p.error('Sizes must be at least two; workers, trials, radii and memory budget must be positive.')
    if args.sample_seed<0 or (args.sample_fp64 is not None and args.sample_fp64<1):
        p.error('Sample size must be positive and seed nonnegative.')
    if any(len(xs)!=len(set(xs)) for xs in (args.radii,args.layouts,args.sizes)):
        p.error('Supply unique radii, layouts and sizes.')
    if args.threads<0 or (args.threads!=1 and not args.host_check):
        p.error('--threads applies to --host-check and must be nonnegative.')
    mode=f'host_t{args.threads}' if args.host_check else 'metal'
    prefix=args.output/f'{mode}_scale_sum{args.sum_mode}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    prefix.mkdir(parents=True)
    print(f'Results: {prefix.resolve()}',flush=True)
    failed=False
    backend=NativeBackend(args.library,args.host_check)
    backend.set_threads(args.threads)
    try:
        backend.trial(*dataset('uniform',64),[.025],args.workers)
        with (prefix/'timings.csv').open('w') as tf,(prefix/'validation.csv').open('w') as vf, (prefix/'trials.csv').open('w') as raw:
            time_fields='build_s score_s cumulative_s insert_s hierarchy_s export_s upload_s fp64_pair_checks resumed_rows passes traversal_s correction_s'
            times=open_csv(tf,'layout n radius workers trials '+time_fields+' sites_per_s native_edges mean_neighbors')
            trials=open_csv(raw,'layout n radius trial '+time_fields)
            checks=open_csv(vf,'layout n radius kind status native_edges independent_edges budget_gib estimated_peak_gib sites_checked count_errors z_errors max_abs_dz worker_peak_gib site_file sample_seed median_abs_dz')
            # Complete and persist all native timing cases before creating any reference graph.
            with tempfile.TemporaryDirectory(prefix='gistar-scale-') as tmp:
                scratch=Path(tmp)
                for n in args.sizes:
                    for layout in args.layouts:
                        print(f'{layout} {n:,} sites',flush=True)
                        xy,v=dataset(layout,n)
                        case=scratch/f'{layout}_{n}'
                        case.mkdir()
                        all_times=[]
                        for rep in range(1,args.trials+1):
                            t,results=score_trial(backend,xy,v,args.radii,args.workers,rep,args.sum_mode)
                            all_times.append(t)
                            for j,(r,row,(counts,z)) in enumerate(zip(args.radii,t,results)):
                                record=dict(zip(time_fields.split(),row))
                                trials.writerow(dict(layout=layout,n=n,radius=r,trial=rep,**record))
                                if rep==1:
                                    np.save(case/f'c{j}.npy',counts)
                                    np.save(case/f'z{j}.npy',z)
                                else:
                                    np.testing.assert_array_equal(counts,np.load(case/f'c{j}.npy',mmap_mode='r'))
                                    np.testing.assert_array_equal(z,np.load(case/f'z{j}.npy',mmap_mode='r'))
                            raw.flush()
                        for r,row,(counts,z) in zip(args.radii,np.median(all_times,axis=0),results):
                            record=dict(zip(time_fields.split(),row))
                            edges=int(counts.sum(dtype=np.int64))
                            times.writerow(dict(layout=layout,n=n,radius=r,workers=args.workers,trials=args.trials,
                                **record,sites_per_s=n/row[1],native_edges=edges,mean_neighbors=edges/n))
                        tf.flush()
                        del results,xy,v
                # Derive scaling factors from the same run and identical radii.
                with (prefix/'timings.csv').open() as inp, (prefix/'scaling.csv').open('w') as out:
                    observed={(row['layout'],int(row['n']),float(row['radius'])):row for row in csv.DictReader(inp)}
                    ratios=open_csv(out,'layout radius from_n to_n site_ratio build_ratio score_ratio cumulative_ratio')
                    sizes=sorted(args.sizes)
                    for small,large in zip(sizes,sizes[1:]):
                        for layout in args.layouts:
                            for r in args.radii:
                                a,b=observed[layout,small,r],observed[layout,large,r]
                                ratios.writerow(dict(layout=layout,radius=r,from_n=small,to_n=large,
                                    site_ratio=large/small,build_ratio=float(b['build_s'])/float(a['build_s']),
                                    score_ratio=float(b['score_s'])/float(a['score_s']),
                                    cumulative_ratio=float(b['cumulative_s'])/float(a['cumulative_s'])))
                for n in args.sizes:
                    for layout in args.layouts:
                        data=dataset(layout,n)
                        case=scratch/f'{layout}_{n}'
                        if args.sample_fp64 is not None:
                            from sampled_fp64 import sample_ids,compare
                            ids=sample_ids(n,layout,args.sample_fp64,args.sample_seed)
                            for result in compare(*data,args.radii,ids,case,prefix,layout,args.sample_seed):
                                checks.writerow(result); vf.flush()
                                failed |= result['status']=='mismatch'
                                print(f'{layout} {n:,} r={result["radius"]:g}: direct FP64, '
                                      f'{len(ids)} sites, count errors {result["count_errors"]}, '
                                      f'z errors {result["z_errors"]}, max |dz| {result["max_abs_dz"]:.3g}',flush=True)
                            continue
                        def check(r,kind,c,z):
                            result=validate(args,data,layout,n,r,kind,c,z,prefix,case)
                            checks.writerow(result); vf.flush()
                            print(f'{layout} {n:,} r={r:g} {kind}: {result["status"]}; '
                                  f'{result["estimated_peak_gib"]:.2f} GiB planned, {result["budget_gib"]:.2f} GiB budget',flush=True)
                            return result['status']
                        statuses=[]
                        for j,r in enumerate(args.radii):
                            statuses.append(check(r,'sweep',np.load(case/f'c{j}.npy',mmap_mode='r'),
                                                  np.load(case/f'z{j}.npy',mmap_mode='r')))
                        if all(s.startswith('over_budget') for s in statuses):
                            # Extra sparse full-dataset check, excluded from the seven timing rows.
                            r=math.sqrt(4/(math.pi*n))
                            _,_,[(c,z)]=backend.trial(*data,[r],args.workers)
                            statuses.append(check(r,'sparse_control',c,z))
                        failed |= any(s=='mismatch' or s.startswith('reference_failed') for s in statuses)
    finally:
        backend.close()
    if failed:
        raise SystemExit('Reports saved; see validation.csv for failed checks.')


if __name__=='__main__':
    if sys.argv[1:2]==['worker']:
        print(json.dumps(check_worker(Path(sys.argv[2]),float(sys.argv[3]),Path(sys.argv[4]),int(sys.argv[5]))))
    else:
        main()
