> The ordinary automatic API retains staged calibration. The new explicit
> [stream selector](STREAM_SELECTOR.md) learns from actual work and does not run
> synthetic probes. V3 measurements below are historical; the current version is v4.

# Staged radius-selector calibration

Selector `radius-selector-v3-staged-process-cache` changes the analytic radius
backend selector only. It does not change Gi* formulas, neighborhoods, scores,
Monte Carlo streams, clinical cohorts, or correction families.

## Policy and phase accounting

Automatic contexts initially create only the host context. Device initialization,
shader/runtime setup, and synthetic probes are deferred. Tiny inputs (<=256)
use serial CPU without probes. Initially, inputs <=2,000 with fewer than 64
expected remaining queries also skip probes. These conservative policy thresholds
are not claims about a hardware crossover. Once a larger job has initialized the
profile, subsequent non-tiny jobs can use it without another calibration.

Bootstrap (`gi_calibrate(context,1)`) measures 200 and 2,000 sites, target neighbor
counts 4 and 64, uniform and compact-cluster layouts, in the requested arithmetic
mode. Each cell has one warmup and the median of three timed queries. With GPU
present: 96 query calls, four CPU and four GPU index builds, and four 8,192-pair
samples. Density prediction on application indexes remains unchanged.

Full refinement (`gi_calibrate(context,2)`) fills dense cells and extends CPU
probes to 20,000 and GPU probes to 200,000 sites, using five timed repetitions.
Existing measured cells are retained; capped densities that coincide are copied,
not retimed. Direct full calibration from an empty profile uses 444 query calls
instead of v2's 480, with six CPU/eight GPU builds and eight 262,144-pair samples.
Bootstrap followed by full refinement uses 396 query calls and additional small
index rebuilds; it is not intrinsically faster if every job needs a full profile.

Automatic refinement requires >=20,000 input sites and predicted remaining
savings over serial CPU of at least three times an estimated refinement cost.
That estimate sums extrapolated remaining probe queries/builds, doubles it for
preparation/model error, and has a 0.25-second floor. It is a heuristic investment
gate, not a hard time budget or statistical guarantee. Applications can request
full calibration explicitly, and should do so for comparative audits of dense
or substantially out-of-range workloads.

Backend choice compares lifetime query+unpaid index-build costs. GPU selection
adds a further two times any positive GPU-minus-CPU unpaid setup difference,
giving a threefold margin on incremental setup. Already resident index costs
are zero. This does not represent an uncertainty interval on the timing model.
The caller's remaining-query hint is decremented as queries are served.

`gi_calibration_stats` reports total measured calibration time, data/sample
preparation, CPU/GPU index builds, query time/calls by backend, skipped duplicate
cells, stage and cache-hit status. Residual overhead includes destruction and loop
bookkeeping. First device initialization is outside calibration totals; measure
context creation AND first calibration/query for a fresh-process total. Small
jobs avoid this device initialization entirely. The query audit includes any
lazy calibration in the first affected query and records cumulative diagnostics.

## Profile reuse and limitations

A bounded process-local cache retains up to 24 profiles. Cache identity includes
arithmetic mode, effective host thread budget, Linux affinity mask, and CUDA
device UUID/index/driver/runtime or Metal device registry ID. Source version is
implicit in the loaded library: profiles are never automatically loaded from
disk or another process. Switching arithmetic mode or CPU/GPU allocation cannot
silently select another profile. `gi_clear_calibration_cache()` clears future
lookups; existing contexts retain their profiles. Caller-injected tables are
never published to the shared cache. Configure allocations before context use;
changing an existing context's allocation/concurrent scoring is not supported.

Cache reuse avoids calibration calls, not runtime/device setup required to
validate the current device. Thermal/load changes can age timing measurements;
clear the cache and rerun probes when appropriate. Runtime selection is a
performance heuristic and leaves exact neighborhood membership unchanged.

## Reproduction

`bench/run_selector.sbatch` runs all native checks, the existing 30-case selector
and FP64-oracle audit, and then `bench/calibration_audit.py`. All outputs go to a
new unique analysis directory. It uses synthetic data only. Calibration audit
records bootstrap, same-process cached bootstrap, refinement, cached full, and a
cold-profile full-grid control, with library/source hashes. Cache is cleared
between the query audit and explicit calibration audit. An optional
`--reference-library` records the preserved v2 eager context cost on the same
machine; its device runtime may already be warm, so that is not an independently
cold-process comparison.

On the Mac, build the Metal radius library using the existing build workflow,
then run both Python scripts with `--library <path-to-libgistar.dylib>` and unique
`--out` directories. Metal and A100 measurements remain separate hardware results.

## Laptop CUDA measurements, 12 December 2026

Native and benchmark sources used for these reports are recoverable in
implementation commit `571783d271fe571f3475a7338d266edca06b0937`.
The reports record the pre-commit working tree plus source/binary SHA-256 hashes;
the query inspector's legacy setup-label wording was subsequently clarified.
Hardware: RTX 500 Ada laptop, 4 GiB, driver 597.13, CUDA 13.2 build, 22 logical
CPUs. Reports:
[query/oracle audit](results/2026-12-12/selector_calibration_v3_cuda_laptop.json)
and [calibration phases/cache/control](results/2026-12-12/calibration_v3_cuda_laptop.json).

All 11 native/CUDA tests and both inspector unit tests passed. All 30 query cases
passed: forced and automatic counts agreed, scores agreed within the audit's
stated tolerance, maximum sampled FP64 score error 8.553e-10. The allocation/mode
cache checks and lazy CPU-only query tests also passed. The query audit stayed
at bootstrap stage; full-profile refinement was tested separately.

| Measurement | Observed cost |
|---|---:|
| Automatic context, query audit (host-only initialization) | 0.626 ms |
| Bootstrap probes, query audit | 180.848 ms |
| Bootstrap probes, isolated phase audit | 205.780 ms |
| First explicit bootstrap including initially cold GPU runtime | 1.083 s |
| Same-process cached bootstrap, context + lookup | 0.140 ms |
| Refinement of cached bootstrap to full | 15.763 s |
| Same-process cached full, context + lookup | 2.241 ms |
| Cold-profile full calibration, GPU runtime already warm | 16.451 s |
| Preserved v2 eager context control, GPU runtime already warm | 16.073 s |

These are observed runs, not confidence intervals or stable latency guarantees.
The old approximately five-second laptop measurement is historical; the v2
control above is the comparison taken in this session. Full calibration is
still expensive. The principal benefit is avoiding unnecessary calibration and
reusing profiles, not accelerating all full-grid cells. In the full-profile
control, serial query probes consumed 11.679 s, parallel queries 2.073 s, GPU
queries 1.842 s, preparation/sorting 0.467 s, CPU builds 0.030 s and GPU builds
0.332 s. Query probes dominate; sorting is not the main remaining target.

Skipping bootstrap on short 2,000-site sequences added approximately 22–60 ms
versus the fastest forced sequence, while avoiding about 181 ms of probes and
potential device startup. That is useful for isolated short jobs, but applications
running many such examples should explicitly warm a reusable context/profile or
supply their actual expected-query hint. This threshold is intentionally
conservative and needs A100/Metal audit results before any hardware-wide claim.
The first 20,000-site automatic query paid its lazy bootstrap inside the measured
query (about 199 ms); subsequent large cases reused it. Moving work out of context
creation does not make it disappear from complete application cost.

The query and calibration reports share the same native library SHA-256. No new
A100 or Metal timing is claimed by these laptop results.
