"""Direct FP64 reference for sampled query sites, using the full observation set."""
import csv

import numpy as np


def direct_rows(xy, values, radii, ids):
    n = len(values)
    centered = values.astype(np.float64) - np.mean(values, dtype=np.float64)
    sd = np.sqrt(np.dot(centered, centered) / n)
    x, y = xy.astype(np.float64, copy=False).T
    for site in ids:
        # Keep only one distance vector, reused across all radii for this site.
        distance2 = (x - x[site])**2 + (y - y[site])**2
        for j, radius in enumerate(radii):
            mask = distance2 <= radius*radius
            m = int(np.count_nonzero(mask))
            local = np.sum(centered, where=mask, dtype=np.float64)
            se = sd*np.sqrt(m*(n-m)/(n-1))
            yield j, int(site), m, local/se if se else np.nan


def sample_ids(n, layout, size, seed):
    sequence = np.random.SeedSequence([seed,n,int(layout=='clustered')])
    return np.sort(np.random.default_rng(sequence).choice(n,min(size,n),replace=False))


def compare(xy, values, radii, ids, case, folder, layout, seed):
    n = len(values)
    counts = [np.load(case/f'c{j}.npy',mmap_mode='r') for j in range(len(radii))]
    scores = [np.load(case/f'z{j}.npy',mmap_mode='r') for j in range(len(radii))]
    count_err = np.zeros(len(radii),dtype=int)
    errors = [[] for _ in radii]
    name = f'{layout}_{n}_sampled_fp64.csv'
    with (folder/name).open('w') as f:
        writer = csv.writer(f)
        writer.writerow('radius site_id native_count fp64_count native_z fp64_z abs_dz'.split())
        for j,site,m,ref in direct_rows(xy,values,radii,ids):
            z = scores[j][site]
            if np.isfinite(z) and np.isfinite(ref):
                err = abs(z-ref)
            else:
                err = 0. if np.isnan(z) and np.isnan(ref) else np.inf
            writer.writerow([radii[j],site,counts[j][site],m,z,ref,err])
            count_err[j] += counts[j][site]!=m
            errors[j].append(err)
    for j,r in enumerate(radii):
        e = np.asarray(errors[j])
        bad = np.count_nonzero(e>1e-4)
        yield dict(layout=layout,n=n,radius=r,kind='direct_fp64_sample',
                   status='mismatch' if count_err[j] or bad else 'passed',
                   sample_seed=seed,sites_checked=len(ids),count_errors=count_err[j],
                   z_errors=bad,max_abs_dz=e.max(),median_abs_dz=np.median(e),site_file=name)
