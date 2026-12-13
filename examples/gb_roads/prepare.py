"""Build the site sets for the Great Britain roads example.

Inputs (downloaded by fetch_data.sh, checked against data/SHA256SUMS):
  OS Open Roads (Ordnance Survey, Open Government Licence v3.0)
  Itiner-e roads of the Roman Empire (CC BY 4.0), full-resolution shapefile
  OS Open Rivers (Ordnance Survey, Open Government Licence v3.0)

Outputs in out/:
  gb_roads.gpkg   layers for viewing in a GIS (British National Grid, EPSG:27700)
    modern_nodes        OS road nodes, roundabouts contracted; degree
    roman_roads         Itiner-e roads in Britain; certainty, type, duplicate flag
    roman_samples       sites every 200 m along Roman roads; local straightness
    roman_junctions     junctions of the Roman network, defined by branching
  sites.npz       the same sites plus modern major-road samples, for the analysis

Every geometric step runs in hexcore's native ingestion layer; this script only
orders the steps and records their timings.

    python prepare.py [--data DIR] [--out DIR] [--library PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HEXCORE = Path(os.environ.get("HEXCORE_ROOT", HERE.parents[1]/"third_party"/"hexcore"))
sys.path.insert(0, str(HEXCORE/"native"/"ingest"/"python"))
import hx_ingest as hx  # noqa: E402

# Parameters (metres, degrees). Recorded in the output for reproducibility.
P = dict(
    gb_box=[-100000, 0, 700000, 1250000],   # National Grid box holding Great Britain
    coverage_cell=2000.0, coverage_share=0.9,  # Roman roads kept only where OS Open Roads has data
    duplicate_tol=25.0,                      # whole-path duplicates in Itiner-e
    roman_spacing=200.0,                     # analysis sites along Roman roads
    fine_spacing=25.0,                       # linework samples for junction detection
    touch=20.0, r_inner=200.0, r_outer=400.0, min_gap=30.0,   # branching junctions
    straight_window=2000.0,                  # window for local straightness
    modern_spacing=50.0,                     # samples along modern classified roads
    modern_classes=["Motorway", "A Road", "B Road"],
)


class Timer:
    def __init__(self):
        self.log, self.t = {}, time.perf_counter()

    def __call__(self, name):
        now = time.perf_counter()
        self.log[name] = round(now - self.t, 3)
        print(f"  {name:38s} {now - self.t:7.2f} s", flush=True)
        self.t = now


def modern(data: Path, tick: Timer):
    g = data/"Data"/"oproad_gb.gpkg"
    nodes = hx.read_gpkg(g, "road_node")
    ids = hx.read_gpkg_codes(g, "road_node", "id", rows=len(nodes))
    links = hx.read_gpkg_codes(g, "road_link", "start_node")
    ends = hx.read_gpkg_codes(g, "road_link", "end_node", rows=len(links.codes))
    way = hx.read_gpkg_codes(g, "road_link", "form_of_way", rows=len(links.codes))
    tick("read OS nodes and link topology")
    start = hx.remap(links, ids)[links.codes].astype(np.int64)
    end = hx.remap(ends, ids)[ends.codes].astype(np.int64)
    if (start < 0).any() or (end < 0).any():
        raise RuntimeError("OS Open Roads links refer to missing nodes")
    net = hx.network_from_ids(start, end, nodes.xy)
    group = hx.components(net, way.mask("Roundabout"))
    contracted, node_map = hx.contract(net, group)
    members = np.bincount(node_map, minlength=len(contracted.degree))
    tick("network, roundabouts contracted")
    major = hx.read_gpkg(g, "road_link", "road_classification in (%s)" %
                         ", ".join(f"'{c}'" for c in P["modern_classes"]))
    cls = hx.read_gpkg_codes(g, "road_link", "road_classification",
                             "road_classification in (%s)" % ", ".join(f"'{c}'" for c in P["modern_classes"]),
                             rows=len(major))
    s = hx.sample(major, P["modern_spacing"])
    tick("modern classified roads sampled")
    return dict(node_xy=contracted.xy, node_degree=contracted.degree, node_members=members,
                major_xy=s.xy, major_axis=s.axis, major_class=cls.codes[s.path],
                major_class_names=np.array(cls.names))


def coverage(node_xy):
    """Cells of size coverage_cell holding OS road nodes, dilated by one cell.
    The box around Britain also contains northern France and the sea; this
    keeps only Roman roads where the modern dataset exists."""
    c = P["coverage_cell"]
    cells = np.unique(np.floor(node_xy/c).astype(np.int64), axis=0)
    covered = set()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            covered.update(map(tuple, (cells + [dx, dy]).tolist()))
    return covered


def roman(data: Path, covered, tick: Timer):
    shp = hx.read_shp(data/"itinere_roads.shp")
    if shp.srid != 3395:
        raise RuntimeError(f"Expected Itiner-e in EPSG:3395, found {shp.srid}")
    rows = int(shp.feature.max()) + 1
    certainty = hx.read_dbf_codes(data/"itinere_roads.dbf", "Segment_s", rows)
    kind = hx.read_dbf_codes(data/"itinere_roads.dbf", "Type", rows)
    name = hx.read_dbf_codes(data/"itinere_roads.dbf", "Name", rows)
    tick("read Itiner-e (full resolution)")
    shp.xy = hx.transform(shp.xy, 3395, 27700)
    shp.srid = 27700
    x0, y0, x1, y1 = P["gb_box"]
    inside = [bool(((q[:, 0] >= x0) & (q[:, 0] <= x1) & (q[:, 1] >= y0) & (q[:, 1] <= y1)).all())
              for q in (shp.path(p) for p in range(len(shp)))]
    boxed = shp.subset(np.array(inside))
    c = P["coverage_cell"]
    share = np.array([np.mean([cell in covered for cell in map(tuple, np.floor(boxed.path(p)/c).astype(np.int64).tolist())])
                      for p in range(len(boxed))])
    roads = boxed.subset(share >= P["coverage_share"])
    dropped = boxed.subset(share < P["coverage_share"])
    names = sorted({name[int(f)] for f in dropped.feature})
    print(f"    outside OS coverage: {len(dropped)} roads ({', '.join(str(n) for n in names[:6])}"
          f"{', ...' if len(names) > 6 else ''})")
    tick("projected to National Grid, clipped to OS coverage")
    dup = hx.dedupe(roads, P["duplicate_tol"])
    unique = roads.subset(dup == np.arange(len(roads)))
    tick("whole-path duplicates removed")
    fine = hx.sample(unique, P["fine_spacing"])
    junctions = hx.branch_points(fine, P["touch"], P["r_inner"], P["r_outer"], P["min_gap"])
    tick("branching junctions")
    sites = hx.sample(unique, P["roman_spacing"])
    departure, sinuosity = hx.departure(unique, sites, P["straight_window"])
    shape = hx.path_shape(roads)
    tick("analysis sites and local straightness")
    feature_cert = certainty.codes[unique.feature[sites.path]]
    return dict(dropped=len(dropped), roads=roads, dup=dup, unique=unique, certainty=certainty, kind=kind, name=name,
                shape=shape, sites=sites, departure=departure, sinuosity=sinuosity,
                site_certainty=feature_cert, junctions=junctions)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE/"data")
    ap.add_argument("--out", type=Path, default=HERE/"out")
    ap.add_argument("--library", default=None, help="libhexcore_ingest (default: $HX_INGEST_LIBRARY)")
    args = ap.parse_args()
    hx.load(args.library)
    args.out.mkdir(parents=True, exist_ok=True)
    gpkg = str(args.out/"gb_roads.gpkg")
    tick = Timer()

    print("Modern network (OS Open Roads)")
    m = modern(args.data, tick)
    print("Roman network (Itiner-e)")
    r = roman(args.data, coverage(m["node_xy"]), tick)

    print("Writing")
    hx.write_points(gpkg, "modern_nodes", 27700, m["node_xy"], degree=m["node_degree"],
                    merged_nodes=m["node_members"])
    roads, unique = r["roads"], r["unique"]
    hx.write_paths(gpkg, "roman_roads", 27700, roads,
                   certainty=hx.Codes(r["certainty"].codes[roads.feature], r["certainty"].names, r["certainty"]._raw),
                   type=hx.Codes(r["kind"].codes[roads.feature], r["kind"].names, r["kind"]._raw),
                   name=hx.Codes(r["name"].codes[roads.feature], r["name"].names, r["name"]._raw),
                   duplicate=(r["dup"] != np.arange(len(roads))).astype(np.int64),
                   length_m=r["shape"]["arc"], itinere_row=roads.feature)
    s = r["sites"]
    hx.write_points(gpkg, "roman_samples", 27700, s.xy, road=unique.feature[s.path], arc_m=s.arc,
                    departure_m=r["departure"], sinuosity=r["sinuosity"],
                    certainty=hx.Codes(r["site_certainty"], r["certainty"].names, r["certainty"]._raw))
    j = r["junctions"]
    hx.write_points(gpkg, "roman_junctions", 27700, j["xy"], branches=j["branches"], support=j["support"])
    tick("GeoPackage layers")
    np.savez_compressed(args.out/"sites.npz",
                        modern_node_xy=m["node_xy"], modern_node_degree=m["node_degree"],
                        modern_major_xy=m["major_xy"], modern_major_axis=m["major_axis"],
                        modern_major_class=m["major_class"], modern_major_class_names=m["major_class_names"],
                        roman_xy=s.xy, roman_axis=s.axis, roman_road=unique.feature[s.path], roman_arc=s.arc,
                        roman_departure=r["departure"], roman_sinuosity=r["sinuosity"],
                        roman_junction_xy=j["xy"], roman_junction_branches=j["branches"])
    tick("sites.npz")
    summary = dict(parameters=P, seconds=tick.log,
                   counts=dict(modern_nodes=int(len(m["node_degree"])), modern_major_samples=int(len(m["major_xy"])),
                               roman_roads=int(len(roads)), roman_roads_outside_coverage=int(r["dropped"]), roman_duplicates=int((r["dup"] != np.arange(len(roads))).sum()),
                               roman_km=round(float(r["shape"]["arc"].sum())/1e3, 1),
                               roman_samples=int(len(s)), roman_junctions=int(len(j["xy"]))))
    (args.out/"prepare.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["counts"], indent=2))


if __name__ == "__main__":
    main()
