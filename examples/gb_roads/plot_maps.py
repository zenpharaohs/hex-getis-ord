"""Draft maps for the Great Britain roads example (run prepare.py and analyze.py first).

    python plot_maps.py [--out DIR]

Writes out/figures/gb_roads_survival_straightness.png and
out/figures/gb_roads_junction_density.png, 7.2 in wide.
"""
import argparse
import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE/"out")
    args = ap.parse_args()
    S = np.load(args.out/"sites.npz")
    A = json.loads((args.out/"analysis.json").read_text())
    db = sqlite3.connect(f"file:{args.out/'gb_roads.gpkg'}?mode=ro", uri=True)
    q1 = np.array(db.execute("select aligned, hot_2km from q1_survival order by fid").fetchall(), float)
    q3 = np.array(db.execute("select ruler, unsupported from q3_straightness order by fid").fetchall(), float)
    layer = "q2_junction_density" if db.execute(
        "select count(*) from gpkg_contents where table_name='q2_junction_density'").fetchone()[0] else "q2_roman_junctions"
    jd = np.array(db.execute(f"select modern_nodes_1km from {layer} order by fid").fetchall(), float)[:, 0]
    figs = args.out/"figures"
    figs.mkdir(exist_ok=True)

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "pdf.fonttype": 42})
    R, M, J = S["roman_xy"], S["modern_major_xy"], S["roman_junction_xy"]
    aligned, hot = q1[:, 0] > 0, q1[:, 1] > 0
    ruler, unsupported = q3[:, 0] > 0, q3[:, 1] > 0
    ext = (R[:, 0].min() - 15e3, R[:, 0].max() + 15e3, R[:, 1].min() - 15e3, R[:, 1].max() + 15e3)
    bg = M[(M[:, 0] > ext[0]) & (M[:, 0] < ext[1]) & (M[:, 1] > ext[2]) & (M[:, 1] < ext[3])]

    def base(ax):
        ax.scatter(bg[:, 0], bg[:, 1], s=0.02, c="#D9D9D9", lw=0, rasterized=True, zorder=0)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xticks([]); ax.set_yticks([])
        x1, y1 = ext[1] - 20e3, ext[3] - 60e3
        ax.plot([x1 - 100e3, x1], [y1, y1], color="black", lw=1.2)
        ax.text(x1 - 50e3, y1 + 7e3, "100 km", ha="center", va="bottom", fontsize=7)

    def letter(ax, s, dx):
        ax.text(dx, 1.0, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")

    # Survival corridors and unsupported straight stretches.
    cat = [(~aligned & ~hot, "#A6A6A6", "no aligned modern road"), (aligned & ~hot, "#5B9BD5", "aligned, not a corridor"),
           (hot, "#08306B", "survival corridor (FDR 0.05)")]
    cat3 = [(~ruler, "#BDBDBD", "not ruler-straight"), (ruler & ~unsupported, "#7F7F7F", "ruler-straight, with successor"),
            (unsupported, "#D95F02", "ruler-straight, no successor")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 6.0))
    fig.subplots_adjust(wspace=0.08, bottom=0.14)
    for ax, cats, title, s in [(a, cat, "Roman roads that still carry a modern road", "a"),
                               (b, cat3, "Straight stretches with no modern successor", "b")]:
        base(ax)
        for m, col, _ in cats:
            focal = col in ("#08306B", "#D95F02")
            ax.scatter(R[m, 0], R[m, 1], s=0.9 if col == "#D95F02" else 0.35, c=col, lw=0, rasterized=True,
                       zorder=3 if focal else 2)
        ax.set_title(title, loc="left")
        ax.legend(handles=[Line2D([], [], color=c, lw=2, label=l) for _, c, l in cats[::-1]], loc="upper left",
                  bbox_to_anchor=(0.0, 0.0), handlelength=1.4)
        letter(ax, s, -0.07)
    fig.savefig(figs/"gb_roads_survival_straightness.png")
    plt.close(fig)

    # Modern density at Roman junctions.
    ctrl = A["q2_density_1km"]["median_control"]
    ratio = (jd + 1)/(ctrl + 1)
    keys, radii = ["500m", "1km", "2km", "5km"], [0.5, 1, 2, 5]
    gr = [A[f"q2_density_{k}"]["geometric_ratio"] for k in keys]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 4.8), gridspec_kw=dict(width_ratios=[1.3, 1]))
    fig.subplots_adjust(wspace=0.75)
    base(a)
    sc = a.scatter(J[:, 0], J[:, 1], c=np.log2(ratio), cmap="RdBu_r", vmin=-4, vmax=4, s=14, edgecolor="black",
                   lw=0.3, zorder=3)
    cb = fig.colorbar(sc, ax=a, shrink=0.6, pad=0.02, ticks=[-4, -2, 0, 2, 4])
    cb.ax.set_yticklabels(["1/16", "1/4", "1", "4", "16"])
    cb.set_label("modern nodes within 1 km,\nrelative to other Roman road", fontsize=8)
    a.set_title("Modern density at Roman junctions", loc="left"); letter(a, "a", -0.07)
    b.axhline(1, color="#6B6B6B", lw=0.8, ls="--")
    b.plot(radii, gr, "o-", color="#08306B", lw=1.5, ms=5)
    for x, y in zip(radii, gr):
        b.text(x*1.1, y + 0.03, f"{y:.2f}", fontsize=7, va="bottom")
    b.set_xscale("log"); b.set_xticks(radii); b.set_xticklabels(["0.5", "1", "2", "5"])
    b.xaxis.set_minor_formatter(NullFormatter())
    b.set_ylim(0.8, 2.3); b.set_xlim(0.4, 7)
    b.set_xlabel("radius (km)"); b.set_ylabel("junctions / other Roman road\n(geometric mean of modern nodes)")
    b.set_title("Concentration is local", loc="left"); letter(b, "b", -0.3)
    floor = 1/(1 + A["parameters"].get("draws", 10000))
    b.text(0.97, 0.97, f"{len(J)} junctions\np < {2*floor:.4f} at each radius", transform=b.transAxes,
           fontsize=7, color="#6B6B6B", va="top", ha="right")
    fig.savefig(figs/"gb_roads_junction_density.png")
    plt.close(fig)
    print("wrote", *sorted(p.name for p in figs.glob("*.png")))


if __name__ == "__main__":
    main()
