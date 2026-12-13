"""Getis-Ord analysis of the Great Britain roads example (run prepare.py first).

    python analyze.py [--questions 1,2,3] [--context auto|host|gpu] [--gistar PATH] [--ingest PATH]

Question 1 (survival). Each Roman site gets v = 1 when modern classified-road
samples lie within `near` metres and their mean axial alignment with the Roman
road, mean cos 2(theta_modern - theta_roman), is at least cos(2 * max_angle).
The null shifts the whole Roman network rigidly by `shifts` (several distances
and directions): this keeps the network's shape and the modern road density it
passes through but breaks any alignment, so v_shift estimates, site by site,
how often a modern road would line up by chance: c = (sum v_shift + 1/2)/(K + 1),
half a pseudo-count keeping c positive where no shift aligned.

The local statistic is Gi*'s numerator centred on that chance expectation
instead of the global mean, scaled by its binomial standard deviation:
    z_i = (sum_{j in N(i)} v_j - sum c_j) / sqrt(sum c_j (1 - c_j)).
Gi*'s own standardization would centre each map on its own mean, which makes
observed and null maps incomparable. Gi*'s usual p-values also assume values
exchangeable among sites, which a line sampled every 200 m never is. So hot
sites are chosen by an empirical FDR: each shifted network gives a null map
(its own v, the other shifts' chance rate) that keeps the runs chance alignment
produces; for a threshold t the estimated FDR is the mean number of null sites
with z >= t divided by the observed number, and the threshold is the smallest
t with estimated FDR <= alpha. A Roman site with no aligned modern road outside
the hot regions is a road with no evident successor (descriptive).

Question 2 (urban gravity). Gi* of node degree over every modern node, then the
same statistic evaluated at the Roman junctions by point queries against the
modern index (a junction is not itself a site).

Question 3 (map criticism). Gi* of the ruler indicator (chord departure below
`ruler_m` over a 2 km window) over the Roman sites, as a descriptive smoother
only: being ruler-straight has no chance mechanism to test against. Sites that
are ruler-straight, carry no aligned modern road and lie outside every
question-1 hot region are flagged as the least supported stretches of the
reconstruction (descriptive).

Question 2 also asks the density version: the number of modern nodes within r
of each Roman junction, against Roman road sites more than `control_gap` from
any junction (junctions lie on roads, and roads attract settlement, so the
fair comparison is with ordinary stretches of Roman road). The statistic is
the mean of log(1 + count) over the junctions; its null distribution comes
from `draws` random sets of control sites of the same size.

Question 2's modern map is tested with Benjamini-Hochberg and
Benjamini-Yekutieli on normal-approximation p-values; with 3.3 million
autocorrelated sites these counts are descriptive. Its inference is the
comparison of Gi* at Roman junctions with the distribution over all nodes.
Results are added to out/gb_roads.gpkg and summarised in out/analysis.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HEXCORE = Path(os.environ.get("HEXCORE_ROOT", REPO/"third_party"/"hexcore"))
sys.path.insert(0, str(REPO/"python"))
sys.path.insert(0, str(HEXCORE/"native"/"ingest"/"python"))
import gistar  # noqa: E402
import hx_ingest as hx  # noqa: E402

P = dict(
    alpha=0.05,
    near=200.0, max_angle=20.0,                                   # question 1 value (see README: positional offsets)
    shifts=[(d*math.cos(a + (i % 2)*math.pi/10), d*math.sin(a + (i % 2)*math.pi/10))
            for i, d in enumerate(range(3000, 8000, 500))
            for a in np.arange(10)*math.pi/5],                    # question 1 null: 100 rigid shifts
    roman_radii=[1000, 2000, 5000, 10000],
    modern_radii=[500, 1000, 2000, 5000],
    ruler_m=1.0,                                                   # question 3 value
    control_gap=2000.0, draws=10000,                               # question 2 density test
)


# ------------------------------------------------------------------ testing
def two_sided_p(z):
    z = np.asarray(z, np.float64)
    p = np.array([math.erfc(abs(v)/math.sqrt(2)) if np.isfinite(v) else np.nan for v in z])
    return p


def step_up(p, alpha, dependence=False):
    """Benjamini-Hochberg (or Benjamini-Yekutieli with dependence=True) rejections."""
    ok = np.isfinite(p)
    m = int(ok.sum())
    out = np.zeros(len(p), bool)
    if m == 0:
        return out
    c = np.sum(1.0/np.arange(1, m + 1)) if dependence else 1.0
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[idx], kind="stable")]
    below = p[order] <= alpha*np.arange(1, m + 1)/(m*c)
    if below.any():
        out[order[:np.flatnonzero(below).max() + 1]] = True
    return out


def empirical_threshold(z, null, alpha):
    """Smallest t > 0 with mean_j #{null_j >= t} / #{z >= t} <= alpha (upper tail).
    null: (K, n) array of null maps. Returns (t, discoveries, estimated FDR)."""
    obs = np.sort(z[np.isfinite(z)])
    pool = np.sort(null[np.isfinite(null)])
    ts = obs[obs > 0]
    if len(ts) == 0:
        return np.inf, 0, 0.0
    count = len(obs) - np.searchsorted(obs, ts, side="left")
    false = (len(pool) - np.searchsorted(pool, ts, side="left"))/null.shape[0]
    fdr = false/count
    ok = np.flatnonzero(fdr <= alpha)
    if len(ok) == 0:
        return np.inf, 0, 0.0
    k = ok[0]                      # ts ascending: the first passing value is the smallest threshold
    return float(ts[k]), int(count[k]), float(fdr[k])


def gi_from_sums(k, s, mean, sd, n):
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (s - k*mean)/(sd*np.sqrt(k*(n - k)/(n - 1)))
    z[(k == 0) | (k >= n)] = np.nan
    return z


def classify(z, alpha):
    p = two_sided_p(z)
    bh, by = step_up(p, alpha), step_up(p, alpha, True)
    sign = np.sign(np.nan_to_num(z))
    return p, (bh*sign).astype(np.int64), (by*sign).astype(np.int64)   # +1 hot, -1 cold, 0 neither


def ladder(ctx, xy, value, radii, alpha, tag, cols, summary):
    nb = gistar.Neighborhood(ctx, xy, value)
    mean, sd = nb.moments(0)
    for r in radii:
        t = time.perf_counter()
        k, s = nb.query(r)
        z = gi_from_sums(k, s[0], mean, sd, len(xy))
        p, bh, by = classify(z, alpha)
        km = int(r//1000) if r >= 1000 else None
        key = f"{km}km" if km else f"{int(r)}m"
        cols[f"z_{key}"], cols[f"bh_{key}"], cols[f"by_{key}"] = z, bh, by
        summary[f"{tag}_{key}"] = dict(hot_bh=int((bh > 0).sum()), cold_bh=int((bh < 0).sum()),
                                       hot_by=int((by > 0).sum()), cold_by=int((by < 0).sum()),
                                       median_neighbours=float(np.median(k)), seconds=round(time.perf_counter() - t, 2))
        print(f"  {tag} r={key:>5s}: BH hot {summary[f'{tag}_{key}']['hot_bh']:7d} cold {summary[f'{tag}_{key}']['cold_bh']:7d}"
              f"   BY hot {summary[f'{tag}_{key}']['hot_by']:7d} cold {summary[f'{tag}_{key}']['cold_by']:7d}"
              f"   median k {np.median(k):9.0f}   {time.perf_counter() - t:6.2f} s", flush=True)
    return nb


# ---------------------------------------------------------------- questions
def survival(ctx, S, summary):
    xy, axis = S["roman_xy"], S["roman_axis"]
    modern = gistar.Neighborhood(ctx, S["modern_major_xy"], S["modern_major_axis"].T)
    threshold = math.cos(2*math.radians(P["max_angle"]))

    def aligned(points):
        k, s = modern.query_points(points, P["near"])
        with np.errstate(invalid="ignore", divide="ignore"):
            a = (s[0]*axis[:, 0] + s[1]*axis[:, 1])/k
        return ((k > 0) & (a >= threshold)).astype(np.float64)

    t = time.perf_counter()
    v = aligned(xy)
    shifted = np.array([aligned(xy + np.array(d)) for d in P["shifts"]])
    K = len(shifted)
    total = shifted.sum(0)
    # Chance rates with half a pseudo-count, so that a site no shift ever
    # aligned has a small positive rate rather than zero variance.
    chance = (total + 0.5)/(K + 1)
    loo = (total - shifted + 0.5)/K                 # each shift against the others' chance rate
    summary["q1_observed_rate"] = float(v.mean())
    summary["q1_chance_rate"] = float(chance.mean())
    summary["q1_chance_rate_range"] = [float(shifted.mean(1).min()), float(shifted.mean(1).max())]
    print(f"  survival: {v.mean():.3f} of Roman sites carry an aligned modern road; by chance "
          f"{chance.mean():.3f} (shifts {shifted.mean(1).min():.3f}-{shifted.mean(1).max():.3f}); "
          f"{time.perf_counter() - t:.1f} s for {K} shifts", flush=True)
    cols = dict(aligned=v.astype(np.int64), chance=chance)
    n = len(xy)
    # Channels per map: v, c, c(1-c). Observed map first, then the K null maps.
    maps = [(v, chance)] + [(shifted[j], loo[j]) for j in range(K)]
    per = 3
    group = 60//per
    blocks = []
    for a in range(0, len(maps), group):
        payload = np.vstack([np.vstack([m[0], m[1], m[1]*(1 - m[1])]) for m in maps[a:a + group]])
        blocks.append((a, gistar.Neighborhood(ctx, xy, payload)))
    hot_any = np.zeros(n, bool)
    for r in P["roman_radii"]:
        t = time.perf_counter()
        z = np.empty((len(maps), n))
        for a, nb in blocks:
            k, sums = nb.query(r)
            for c in range(sums.shape[0]//per):
                sv, sc, var = sums[per*c], sums[per*c + 1], sums[per*c + 2]
                with np.errstate(invalid="ignore", divide="ignore"):
                    z[a + c] = (sv - sc)/np.sqrt(var)
        obs, null = z[0], z[1:]
        th, hot, fdr = empirical_threshold(obs, null, P["alpha"])
        key = f"{r//1000}km"
        flag = obs >= th
        hot_any |= flag
        cols[f"z_{key}"] = obs
        cols[f"hot_{key}"] = flag.astype(np.int64)
        cols[f"local_share_{key}"] = None
        summary[f"q1_{key}"] = dict(hot=hot, threshold=th, estimated_fdr=fdr,
                                    null_z_quantiles=[float(q) for q in np.nanquantile(null, [.5, .99, .999])],
                                    null_max_z=float(np.nanmax(null)), median_neighbours=float(np.median(k)),
                                    seconds=round(time.perf_counter() - t, 2))
        del cols[f"local_share_{key}"]
        print(f"  q1 r={key:>5s}: hot {hot:6d} of {n} (z >= {th:6.2f}, est. FDR {fdr:.3f});  null z median "
              f"{np.nanmedian(null):5.2f}, 99.9% {np.nanquantile(null, .999):6.2f}, max {np.nanmax(null):6.2f};"
              f"  {time.perf_counter() - t:5.2f} s", flush=True)
    cols["hot_any"] = hot_any.astype(np.int64)
    cols["no_successor"] = ((v == 0) & ~hot_any).astype(np.int64)
    summary["q1_hot_any_radius"] = int(hot_any.sum())
    summary["q1_no_successor"] = int(cols["no_successor"].sum())
    print(f"  hot at some radius: {int(hot_any.sum())} sites; no aligned road and never hot: "
          f"{int(cols['no_successor'].sum())} sites", flush=True)
    return cols


def straightness(ctx, S, survival_cols, summary):
    xy = S["roman_xy"]
    ruler = (S["roman_departure"] < P["ruler_m"]).astype(np.float64)
    summary["q3_ruler_fraction"] = float(ruler.mean())
    print(f"  ruler-straight (departure < {P['ruler_m']} m over 2 km): {ruler.mean():.3f} of sites", flush=True)
    cols = dict(ruler=ruler.astype(np.int64), departure_m=S["roman_departure"])
    nb = gistar.Neighborhood(ctx, xy, ruler)
    mean, sd = nb.moments(0)
    for r in P["roman_radii"]:
        key = f"{r//1000}km"
        k, s = nb.query(r)
        cols[f"z_{key}"] = gi_from_sums(k, s[0], mean, sd, len(xy))    # descriptive smoother, no tests
    if survival_cols is not None:
        weak = (ruler > 0) & (survival_cols["no_successor"] > 0)
        cols["unsupported"] = weak.astype(np.int64)
        summary["q3_unsupported"] = int(weak.sum())
        summary["q3_unsupported_share_of_ruler"] = float(weak.sum()/max(1, ruler.sum()))
        print(f"  ruler-straight with no evident successor: {int(weak.sum())} sites "
              f"({weak.sum()/max(1, ruler.sum()):.2f} of ruler-straight sites)", flush=True)
    return cols


def density(ctx, S, summary):
    J, R = S["roman_junction_xy"], S["roman_xy"]
    near = gistar.Neighborhood(ctx, J, np.ones(len(J)))
    k_near, _ = near.query_points(R, P["control_gap"])
    control = R[k_near == 0]
    modern = gistar.Neighborhood(ctx, S["modern_node_xy"], np.ones(len(S["modern_node_xy"])))
    rng = np.random.default_rng(20261213)
    cols = {}
    print(f"  {len(J)} junctions against {len(control)} Roman road sites more than "
          f"{P['control_gap']/1000:.0f} km from any junction", flush=True)
    for r in P["modern_radii"]:
        key = f"{r//1000}km" if r >= 1000 else f"{r}m"
        kj, _ = modern.query_points(J, r)
        kc, _ = modern.query_points(control, r)
        lj, lc = np.log1p(kj), np.log1p(kc)
        draws = np.array([lc[rng.integers(0, len(lc), len(lj))].mean() for _ in range(P["draws"])])
        p = (1 + np.sum(draws >= lj.mean()))/(1 + P["draws"])
        ratio = float(np.exp(lj.mean() - lc.mean()))
        cols[f"modern_nodes_{key}"] = kj.astype(np.int64)
        summary[f"q2_density_{key}"] = dict(median_junction=float(np.median(kj)), median_control=float(np.median(kc)),
                                            geometric_ratio=ratio, p_upper=float(p))
        print(f"  density r={key:>5s}: median modern nodes at junctions {np.median(kj):8.0f}, on other Roman road "
              f"{np.median(kc):8.0f}; geometric ratio {ratio:5.2f}; p = {p:.4f}", flush=True)
    return cols


def gravity(ctx, S, summary):
    xy, deg = S["modern_node_xy"], S["modern_node_degree"].astype(np.float64)
    node_cols = {}
    nb = ladder(ctx, xy, deg, P["modern_radii"], P["alpha"], "q2", node_cols, summary)
    mean, sd = nb.moments(0)
    J = S["roman_junction_xy"]
    jcols = {}
    for r in P["modern_radii"]:
        key = f"{r//1000}km" if r >= 1000 else f"{r}m"
        k, s = nb.query_points(J, r)
        z = gi_from_sums(k, s[0], mean, sd, len(xy))
        p, bh, by = classify(z, P["alpha"])
        jcols[f"z_{key}"], jcols[f"bh_{key}"], jcols[f"by_{key}"] = z, bh, by
        zn = node_cols[f"z_{key}"]
        summary[f"q2_junctions_{key}"] = dict(median_z=float(np.nanmedian(z)), median_z_all_nodes=float(np.nanmedian(zn)),
                                              hot_bh=int((bh > 0).sum()), cold_bh=int((bh < 0).sum()),
                                              share_above_node_p90=float(np.mean(z > np.nanquantile(zn, .9))))
        print(f"  Roman junctions r={key:>5s}: median z {np.nanmedian(z):6.2f} (all nodes {np.nanmedian(zn):5.2f});"
              f" BH hot {int((bh > 0).sum())}, cold {int((bh < 0).sum())} of {len(J)}", flush=True)
    return node_cols, jcols


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE/"out")
    ap.add_argument("--questions", default="1,2,3", help="1, 2 (degree and density), 2d (density only), 3")
    ap.add_argument("--context", default="auto", choices=["auto", "host", "gpu"])
    ap.add_argument("--gistar", default=None, help="libgistar (default: $GISTAR_LIBRARY)")
    ap.add_argument("--ingest", default=None, help="libhexcore_ingest (default: $HX_INGEST_LIBRARY)")
    args = ap.parse_args()
    questions = set(args.questions.split(","))
    gistar.load(args.gistar)
    hx.load(args.ingest)
    S = dict(np.load(args.out/"sites.npz"))
    ctx = gistar.Context(args.context, mode=1, threads=0 if args.context == "host" else None)
    gpkg = str(args.out/"gb_roads.gpkg")
    summary = dict(parameters={k: v for k, v in P.items() if k != "shifts"},
                   shifts_m=[[round(a, 1), round(b, 1)] for a, b in P["shifts"]])
    q1 = None
    if "1" in questions:
        print("Question 1: survival of Roman roads")
        q1 = survival(ctx, S, summary)
        hx.write_points(gpkg, "q1_survival", 27700, S["roman_xy"], road=S["roman_road"], **q1)
    if "3" in questions:
        print("Question 3: ruler-straight stretches")
        q3 = straightness(ctx, S, q1, summary)
        hx.write_points(gpkg, "q3_straightness", 27700, S["roman_xy"], road=S["roman_road"], **q3)
    if "2" in questions or "2d" in questions:
        print("Question 2: modern density at Roman junctions")
        dens = density(ctx, S, summary)
        junctions = dict(branches=S["roman_junction_branches"].astype(np.int64), **dens)
        if "2" in questions:
            print("Question 2: modern connectivity (degree) and Roman junctions")
            nodes, gi = gravity(ctx, S, summary)
            junctions.update(gi)
            hx.write_points(gpkg, "q2_modern_degree_gi", 27700, S["modern_node_xy"],
                            degree=S["modern_node_degree"].astype(np.int64), **nodes)
        layer = "q2_roman_junctions" if "2" in questions else "q2_junction_density"
        hx.write_points(gpkg, layer, 27700, S["roman_junction_xy"], **junctions)
    old = json.loads((args.out/"analysis.json").read_text()) if (args.out/"analysis.json").exists() else {}
    old.update(summary)
    (args.out/"analysis.json").write_text(json.dumps(old, indent=2) + "\n")


if __name__ == "__main__":
    main()
