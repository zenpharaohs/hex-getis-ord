# Public Columbus hotspot example

The [technical note](../../TECHNICAL_NOTE.md) explains the statistic and separates
the analytic, shared-field scoring and resident simulation benchmarks.

Data: [libpysal's bundled Columbus example](https://github.com/pysal/libpysal/tree/main/libpysal/examples/columbus),
49 neighborhoods, 1980. `CRIME` is residential burglaries and vehicle thefts per
1,000 households. Source: Luc Anselin (1988), *Spatial Econometrics*, Table 12.1,
p. 189; see the bundled `columbus.html` metadata. These are public historical
data, not clinical observations. The example reads the installed dataset without
fetching external maps. No data files from Clinwulf are used.

## Included results

* `hotspot_maps.png`: observed values, BH-corrected and BY-corrected maps under
  binary queen adjacency plus self. Seed 20261210, 9,999 whole-field permutations,
  batch 1024, three timed repetitions after one warmup. There are 48 distinct
  neighborhood hypotheses among the 49 areas. BH: 9 hot, 2 cold; BY: none.
* `queen_report.json`: area scores/p-values, data/source/binary hashes, package
  versions, machine metadata, raw repetitions and agreement checks.
* `radius_report.json`: separate fixed radius 0.75 example, 999 permutations;
  validates the Hexcore-dependent CUDA radius API's counts and observed scores.
  The geometry has no declared CRS; 0.75 is in polygon-coordinate units, not
  meters. Polygon centroids are used, not the dataset's differently scaled X/Y
  attributes. This graph was not selected to optimize significance.

The local reports use a development CUDA library identified by source/binary
hashes; its recorded build metadata is preserved, including the development flag.
They are public-example validation/timing artifacts, not production-clinical
acceptance or A100 measurements. The graph choices define separate examples;
BH/BY correction is within each graph, not across a search over both examples.

![Columbus hotspot maps](hotspot_maps.png)

## Reproduce from werneburg-research

Use Python 3.11+ and a C99 compiler (MSVC Build Tools on Windows). From a clean
development checkout of `werneburg-research` containing `tools/public_getis_ord.py`:

```bash
python -m venv .venv-public
# Windows: .venv-public/Scripts/Activate.ps1
source .venv-public/bin/activate
python -m pip install '.[public-hotspots]'
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out="$(mktemp -d "${TMPDIR:-/tmp}/getis-public-XXXXXX")"
python tools/public_getis_ord.py --out "$out/queen"
```

The runner refuses an existing output directory. It builds the C scorer, checks
PySAL/C score agreement and identical same-field tails, renders the figure and
writes `report.json`. Optional `--csr-library /absolute/libgistar_csr.so` adds
CUDA scoring and requires its adjacent `.build.json` provenance. Windows uses
`.dll`. This benchmarks PySAL's analytic API on shared whole-field permutations,
not PySAL's own conditional-randomization engine.

For a CUDA radius check, use a CMake-built `libgistar` and the same command below
with that library instead of the Metal library; CSR and radius APIs are separate.

## MacBook Metal check (to be run)

From the same research checkout, with the environment above active and Xcode
command-line tools installed:

```bash
git submodule update --init --recursive
getis="$PWD/third_party/hex-getis-ord"
metal_out="$(mktemp -d "${TMPDIR:-/tmp}/getis-metal-public-XXXXXX")"
bash "$getis/metal/build_native.sh" "$metal_out/libgistar.dylib"
python tools/public_getis_ord.py \
  --out "$metal_out/radius" \
  --graph radius --radius 0.75 --permutations 999 --repeats 3 \
  --radius-library "$metal_out/libgistar.dylib"
```

Review `radius_backend` in `report.json`: identical neighbor counts, maximum
absolute score error, compensated FP32 mode, index build time and repeated query
times. Queries reuse one observed-value index. Add `--radius-host` for the CPU
verification backend in a **new** output directory. Neither mode runs resident
Metal permutations; the full Metal permutation-throughput table is still pending.
The public 49-area workload is a correctness/map example, not a large-scale
spatial-index performance test.
