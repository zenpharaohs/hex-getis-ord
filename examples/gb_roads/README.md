# Roads of Great Britain: a public Getis-Ord example

A public example with many sites, real hotspots and a known answer to check
against: the modern road network of Great Britain (3.3 million junction and
road-end nodes) and the reconstructed Roman road network (about 12,000 km).

## Questions

1. **Survival.** Which Roman roads still carry a modern classified road along
   their line? Sites every 200 m along the Roman roads; value: a motorway, A or
   B road within 100 m running in the same direction. Hot runs are surviving
   corridors, cold runs are roads with no successor. Null: the same Roman lines
   shifted by a few kilometres, which keeps their shape and breaks alignment.
2. **Urban gravity.** Do hotspots of modern road connectivity sit on Roman
   junctions? Gi* of node degree over all 3.3 million modern nodes, read at the
   Roman junctions with the neighbourhood point queries. Known checks: London,
   York, Chester (Roman and modern centres) against Silchester and Wroxeter
   (major Roman towns, villages today).
3. **Map criticism.** Where is the Roman map drawn with a ruler? Local
   straightness (chord departure and sinuosity over 2 km) along the Roman
   roads; ruler-straight stretches without a modern successor are the least
   supported part of the reconstruction.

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
- In OS Open Roads every "road end" node has degree 1 and every "pseudo node"
  degree 2; 12,666 roundabouts (56,912 ring nodes) are contracted to single
  nodes before degrees are used.

## Running

```sh
./fetch_data.sh                                   # about 1.2 GB, checked against data/SHA256SUMS
bash ../../third_party/hexcore/native/ingest/build_ingest.sh /tmp/libhexcore_ingest.dylib
python prepare.py --library /tmp/libhexcore_ingest.dylib
```

`out/gb_roads.gpkg` (British National Grid) opens in QGIS or ArcGIS:
`modern_nodes`, `roman_roads`, `roman_samples`, `roman_junctions`.
`out/sites.npz` feeds the analysis; `out/prepare.json` records parameters,
counts and timings.

## Sources and attribution

- OS Open Roads and OS Open Rivers. Contains OS data © Crown copyright and
  database right. Open Government Licence v3.0.
- Itiner-e: A high-resolution dataset of roads of the Roman Empire. Scientific
  Data 12, 1731 (2025), doi:10.1038/s41597-025-06140-z; data
  doi:10.5281/zenodo.17122148, static version 2024. CC BY 4.0.
