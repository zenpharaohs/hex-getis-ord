# Roads of Great Britain: a public Getis-Ord example

A public example with many sites, real hotspots and a known answer to check
against: the modern road network of Great Britain (3.3 million junction and
road-end nodes) and the reconstructed Roman road network (about 12,000 km).

## Questions

1. **Survival.** Which Roman roads still carry a modern classified road along
   their line? Sites every 200 m along the Roman roads; value: a motorway, A or
   B road within 200 m running within 20 degrees of the same direction. The
   null shifts the whole Roman network rigidly (100 shifts of 3 to 7.5 km),
   which keeps its shape and the modern density it crosses but breaks
   alignment. The local statistic is Gi*'s numerator centred on each site's
   chance rate; hot corridors are chosen by an empirical FDR of 0.05 against
   the shifted networks, because Gi*'s normal p-values assume exchangeable
   values, which sites 200 m apart along one road never are.
2. **Urban gravity.** Do modern places concentrate at Roman junctions? Modern
   node density within r of each junction against Roman road sites more than
   2 km from any junction, with a resampling null; and Gi* of modern node
   degree over all 3.3 million nodes, read at the junctions by point queries.
3. **Map criticism.** Where is the Roman map drawn with a ruler? Ruler-straight
   stretches (under 1 m from the chord over 2 km) with no aligned modern road
   and in no survival corridor are the least supported part of the
   reconstruction. Gi* is a descriptive smoother here: straightness has no
   chance mechanism to test against.

## Results

- **Survival:** 29.9 % of Roman sites carry an aligned modern road, against
  3.7 % by chance. Corridors at FDR 0.05: 16,927 of 58,081 sites at a 1 km
  radius, 23,313 at 2 km. Watling Street leads (High Cross to Towcester,
  Rochester to Canterbury, Wall to Wroxeter). Among the roads with no
  successor: Silchester to Old Sarum, and Brougham to Ambleside along the
  summit ridge of High Street.
- **Urban gravity:** modern node density at Roman junctions is 2.05 times that
  on other Roman road within 500 m, 1.95 within 1 km, 1.64 within 2 km and
  1.33 within 5 km (p at the floor of 10,000 draws each). Modern connectivity
  (node degree) at junctions is no different from the national background:
  degree measures street pattern, grids against cul-de-sacs, not
  concentration.
- **Map criticism:** a third of the reconstruction is ruler-straight over
  2 km; 3,310 sites (17 % of those) have no evident successor. Leicester to
  Godmanchester and Cambridge to Denver across the Fens stand out.

## Findings about the data, before any statistics

- No Itiner-e segment in Britain is classed "Certain": 11,782 km are
  "Conjectured" and 141 km "Hypothetical".
- The full-resolution Itiner-e geometry has nearly uniform vertex density
  (median 16.5 per km), so vertex counts say nothing about digitizing effort;
  question 3 uses shape instead.
- Roads are digitized twice, broken at arbitrary points, overlap partially and
  carry short stubs, so endpoint topology gives false junctions. Junctions are
  defined by branching instead (`hx_branch_points`): 195 in Britain, robust to
  removing duplicates and moderately sensitive to the annulus (167 to 213).
- Itiner-e's lines sit up to 150 to 200 m from the modern roads that follow
  them: the excess of parallel modern roads over the shifted null is
  concentrated within 150 m and vanishes beyond 200 m, so 200 m is the
  alignment distance. Ermine Street out of London, under the A10, runs 110 to
  150 m from Itiner-e's line and up to 1.2 km away around Enfield; it is
  aligned at 23 % of its sites but not a corridor, because London's dense
  network makes chance alignment high there.
- Northern France lies inside any rectangle around Britain; Roman roads are
  kept only where at least 90 % of their vertices fall in 2 km cells holding
  OS road nodes, which drops 17 Continental roads.
- In OS Open Roads every "road end" node has degree 1 and every "pseudo node"
  degree 2; 12,666 roundabouts (56,912 ring nodes) are contracted to single
  nodes before degrees are used.

## Running

```sh
./fetch_data.sh                                   # about 1.2 GB, checked against data/SHA256SUMS
bash ../../third_party/hexcore/native/ingest/build_ingest.sh /tmp/libhexcore_ingest.dylib
python prepare.py --library /tmp/libhexcore_ingest.dylib
bash ../../metal/build_native.sh /tmp/libgistar.dylib
python analyze.py --gistar /tmp/libgistar.dylib --ingest /tmp/libhexcore_ingest.dylib
python plot_maps.py                               # draft maps in out/figures/
```

`out/gb_roads.gpkg` (British National Grid) opens in QGIS or ArcGIS:
`modern_nodes`, `roman_roads`, `roman_samples`, `roman_junctions`.
`out/sites.npz` feeds the analysis; `out/prepare.json` and `out/analysis.json`
record parameters, counts and timings. `analyze.py` adds `q1_survival`,
`q3_straightness`, `q2_modern_degree_gi` and `q2_roman_junctions` to the
GeoPackage.

## Sources and attribution

- OS Open Roads and OS Open Rivers. Contains OS data © Crown copyright and
  database right. Open Government Licence v3.0.
- Itiner-e: A high-resolution dataset of roads of the Roman Empire. Scientific
  Data 12, 1731 (2025), doi:10.1038/s41597-025-06140-z; data
  doi:10.5281/zenodo.17122148, static version 2024. CC BY 4.0.
