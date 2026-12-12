> Current implementation: selector v3 now uses staged, lazy calibration and a
> process-local validated profile cache. See [calibration design and results](CALIBRATION.md).
> The v2 measurements below are retained as the historical baseline.

# Selector v2 audit and cross-machine experiment

The selector changes execution backend, not the statistic, neighborhoods or
aggregation scale. It governs analytic radius queries, not the independent
fixed-CSR Monte Carlo pipeline. ArcGIS comparisons are a separate experiment.

## Changes from the Mac-only selector

* Calibrate the actual arithmetic mode: plain FP32 (0), compensated FP32 (1),
  or exact integer (2). `gi_context_auto()` is mode 1; mode-specific contexts
  reject mismatched `gi_build_sum` calls. `gi_build` follows an automatic
  context's mode; explicit contexts retain their original FP32 default.
* Probe uniform and compact eight-cluster layouts at four target neighborhood
  densities, 4/64/1024/16384, capped at 0.75*n. Store a conservative per-cell
  timing envelope. CPU sizes are 200/2000/20000, GPU through 200000; extrapolation
  remains a model, not a guarantee. The independent audit uses Gaussian clusters
  and thin corridors, rather than repeating calibration geometry.
* Estimate density from deterministic sampled distinct-index pairs, with a
  bounding-box fallback when no sampled pair is within the radius. Skip this
  preparation and redundant parallel-CPU choice for a single 256-row CPU chunk.
  Approximation affects execution choice only; exact traversal/cutoff checks
  still determine the statistic.
* Create CPU and GPU indexes lazily. Add the appropriate measured build cost to
  a candidate until it exists. Default to one remaining query; an explicit
  `gi_set_expected_queries` hint amortizes setup over expected reusable queries.
  The hint assumes queries reasonably resemble the current workload.
* Respect hardware concurrency, Linux affinity, `SLURM_CPUS_PER_TASK`, and the
  optional reducing cap `HX_RADIUS_MAX_THREADS`, including explicit requests.
* Register `automatic_selector` with CTest and keep assertions active in Release.
  Tests exercise wrong modes, cached probes, deterministic cold/reuse choices,
  disabled backends, count/score agreement and retained context lifetime.

V2 caches have 48 timing values plus four CPU and four GPU build costs. Cache
identity must include `gi_selector_version()`, precision, device/toolchain and
effective CPU allocation. The legacy 24-value read API is preserved; the legacy
setter fails explicitly instead of interpreting an old cache as a new profile.
No profile is silently reused across devices or precision modes.
Configure a context before use and do not mutate its profiles concurrently with
scores. Use separate automatic indexes for concurrent callers; profile/query-hint
configuration is not a synchronization API.

## Portable benchmark

`selector_audit.py` requires NumPy and a compiled `libgistar` radius adapter
(`gistar.dll` on Windows). It works on CUDA and Metal without macOS memory tools,
PySAL, proprietary software or clinical inputs. Use a fresh output directory:

```bash
python bench/selector_audit.py --library /absolute/path/libgistar.so \
  --out /fresh/output/audit --sizes 49 200 2000 20000 100000 \
  --layouts uniform clustered corridor --radii .025 .12 \
  --mode 1 --trials 5 --sample 64 --workers 8
python bench/selector_audit.py --inspect /fresh/output/audit/audit.json
```

For each case it measures serial CPU, budget-limited parallel CPU, forced GPU,
automatic with the default one-query hint, and automatic with a reuse hint.
Each measured sequence is the first query plus five subsequent identical-radius
queries. It checks every count/score against serial and checks up to 64 sites
against direct FP64 calculations using all observations. GPU clock preconditioning
uses a separate index for 0.25 seconds before each backend and is excluded from
the recorded sequence. This is per-index cold cost, not cold-process GPU startup.
Raw build/first/query times, choices, profiles, source/binary hashes, CPU budget,
device information and failures are retained in `audit.json`.

For small-case absolute costs, use the standard-library-only inspector; no
simulation or CUDA allocation is performed:

```bash
python bench/inspect_selector_costs.py /existing/audit/audit.json --max-n 200 --switches-only
```

It prints context/calibration costs in milliseconds and per-index costs in
microseconds, including complete-sequence excess over the fastest forced
sequence. Remove `--switches-only` to display all small cases. First-query and
sequence winners are determined separately. Observed warm-query ranges are not
confidence intervals and need not imply persistent hardware differences.

Inspect two penalties against the best measured forced backend:

* Per-index one query: `(index preparation/build + first query) / best forced`.
* Reuse: `(index preparation/build + first query + subsequent queries) / best forced`.

Context creation/calibration is reported separately and must be added for a
fresh-process total. Thus the query selector can choose well while total auto
startup remains expensive for a tiny one-shot job. Reusing contexts or supplying
an explicitly chosen backend remains appropriate. Sub-millisecond ratios and
single cold-query measurements are noisy; no universal optimum or confidence
interval for timing is claimed. Probe calibration and data-dependent memory
access can differ from audit workloads; assess penalties, not just correct output.

### Laptop result, 12 December 2026

Recorded in [selector_cuda_laptop.json](results/2026-12-12/selector_cuda_laptop.json):
RTX 500 Ada laptop GPU, 4 GiB, Windows, CUDA 13.2 build, 22 logical CPU threads.
All 30 cases passed full backend count/score agreement and sampled FP64 checks;
the largest sampled absolute z error was 8.553e-10. All 11 integrated CTests passed.
Hexcore's Linux CI also passed CPU-affinity and allocation-limit tests and CUDA
12.8 compilation. This is not a Metal rerun or an A100 measurement.

Automatic mode chose serial CPU at 49/200 sites and GPU at 2000/20000/100000 for
both hints in this run. For 20000 and 100000 sites, measured reusable-sequence
cost was within about 7% above the fastest forced sequence; some ratios below
one reflect separate timing runs and GPU/OS variability, not an ability to beat
the same forced kernel algorithmically. At 2000 sites, preparation overhead
increased reusable cost by up to about 70%. Tiny-case timings are noisy; there is
no claim that automatic selection always minimizes complete end-to-end time.

Context calibration took about 5.0 seconds here. It is a cost to amortize across
indexes/queries, not free work. For one-shot tiny analyses, selecting the serial
backend explicitly avoids it. The recorded binary/source hashes identify this
development build; the report retains the pre-commit Git state honestly.

The Slurm launcher `run_selector.sbatch` runs the same 30 cases, five subsequent
queries and 64-site reference checks, after a fresh build and CTest. It requests
one A100, 16 CPUs and 16 GiB, creates a unique synthetic output directory and
leaves existing runs untouched. Source, submodule and exit-status records are
saved. Optional CLI overrides permit a separately labelled million-site sweep.

## A100 findings and next calibration target

Clinwulf job 86238 completed 12 December 2026 (exit 0, 2m28s including build,
tests and audit). All 11 native tests and 30 audit cases passed. Maximum sampled
FP64 z error was 9.371e-10. Hardware: A100-SXM4-80GB; the 256-logical-CPU node
was correctly restricted to 16 affinity CPUs and a 16-CPU Slurm allocation.
The operator supplied these synthetic summaries; the original full report remains
on Clinwulf at
`/vast/projects/gwerneburg-irb2026-00388/analysis/gi-selector-audit-20261212-081222-Q40kpK/audit/audit.json`.
The benchmark checkout was `029237a`; absolute costs were extracted using the
read-only inspector at `e61c111` without rerunning or changing that checkout.

### Absolute small-case costs

Context creation was 0.190 ms serial CPU, 0.066 ms parallel CPU, 354.730 ms GPU,
and 6812.468 ms automatic (including calibration). Per-index setup was roughly
0.85-1.33 ms in the three cases below. Do not confuse these with warmed query
latency or with the much larger calibration/context cost.

| Corridor case | Best CPU warmed median, us | GPU warmed median, us | Auto reuse excess over best forced six-query sequence, ms |
| --- | ---: | ---: | ---: |
| n=49, r=0.12 | 35.90 | 86.01 | 0.36611 |
| n=200, r=0.025 | 89.52 | 107.23 | 0.40739 |
| n=200, r=0.12 | 115.33 | 114.15 | 0.07507 |

These include five warmed queries after the first query. The first two GPU
choices are slower even after setup; repeating the unchanged query path cannot
amortize a negative per-query saving. The third is close to crossover and has
overlapping observed timing ranges. A batch interface could change launch costs
for many small examples, but that requires its own measurement. The percentages
alone overstated the practical importance of these sub-millisecond penalties.

For larger cases, the selector chose GPU throughout n >= 2000. Reusable-sequence
penalty reached about 20-21% at n=2000/100000 and about 6% at n=20000. These are
measured sequence costs excluding context calibration; they are not a promise
that the automatic API minimizes complete application runtime.

### Conservative policy to evaluate next (not yet implemented)

Prefer CPU for tiny workloads unless measured batching/reuse shows a material
GPU benefit. Evaluate lifetime costs rather than site count alone. Let q_C/q_G
be predicted complete per-query CPU/GPU costs (including dispatch/transfers),
S_C/S_G their still-unpaid setup costs, and M the expected remaining queries.
The ordinary comparison is S_G + M*q_G < S_C + M*q_C. A conservative threefold
setup margin can instead require

`q_C > q_G` and `M*(q_C-q_G) >= 3*max(0, S_G-S_C)`,

with predicted savings also larger than timing/model uncertainty. This is a
policy heuristic, not a statistical safety guarantee. It avoids sending work to
GPU merely because its total runtime exceeds some setup multiple, even when CPU
is faster. Already-paid GPU context/index costs must not be charged again.
Calibration cost is a separate investment whose expected savings must justify it.
Jobs sharing resident contexts/indexes and independently rebuilt small examples
have different setup amortization and must be accounted for separately.

The current v2 calibration, with GPU present, performs 480 query calls including
warmups: 144 serial, 144 parallel, 192 GPU. It also builds six CPU and eight GPU
indexes and generates/sorts eight 262144-pair distance samples. These are static
operation counts from the implementation, not a measured time breakdown.
CPU-only contexts perform fewer operations. Calibration includes capped-density
probe cells that coincide at small n, so some query work is redundant.

Next priorities are to profile sampling/sorting, CPU/GPU builds, and each backend's
query probes separately; reuse validated per-machine/mode/CPU-budget profiles;
and evaluate a cheap bootstrap followed by refinement only where expected work
can repay the extra calibration. A budgeted calibration should account for query
reuse and uncertainty near crossovers, and should skip duplicate capped probes.
It should not spend 5-7 seconds proving that a tiny job belongs on CPU. No changes
to the deployed v2 decision rule or calibration schedule are made by this report.

## Aggregation, radii and metric extensions

Hexcore already aggregates sufficient payloads over tree nodes wholly inside a
query and refines boundary cases. That is computational aggregation preserving
the observation universe. Spatially binning the input data is a separate model
choice: a hotspot of incident counts in cells and a hotspot of individual or
area-level rates answer different questions. It should be an explicit optional
preprocessing step with stable cell IDs, support/denominator rules and provenance,
not an automatic speed heuristic.

For resistance data, retain tested/resistant counts by year in any declared bins;
pooling rates alone discards denominators. Rebuilding bins also changes the
hypothesis family. For exact compression of coincident observations, retain
multiplicity, sum(x) and sum(x^2), so population moments and neighborhood counts
continue to represent all original observations. Arbitrary cell aggregation is
not an exact shortcut for queries that cut cell boundaries unless finer data are
retained and boundary contributions are refined.

A declared radius sweep reuses the index and fits the existing design. Choosing
the most significant radius requires selection-aware inference, an independent
selection dataset or an appropriate correction over searched radii. It must not
be confused with choosing the fastest backend for an already-declared radius.

An invertible affine coordinate transform gives elliptical Euclidean balls
without changing the radius machinery. L1 and L-infinity balls are plausible
extensions because cheap conservative bounds and exact membership tests exist;
their traversal cost and boundary correction need separate validation. A general
metric needs exploitable bounds to retain pruning efficiency. Sewer/pipe graph
distance should use explicit network neighborhoods, potentially the existing CSR
scorer; Euclidean proximity is not a substitute for hydraulic connectivity.
