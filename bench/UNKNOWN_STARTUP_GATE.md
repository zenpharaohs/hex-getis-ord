# Unknown-stream GPU startup gate v5

`radius-selector-v5-forward-startup` refines **first GPU initialization** on
unknown-lifetime stream contexts. Known context hints, parallel CPU fallback,
normal GPU selection, score kernels and the public C ABI are unchanged.

## Why the v4 gate needed refinement

The v4 unknown gate accumulated CPU work as exploration credit. That bounds an
investment against historical CPU cost, but does not establish that work remains
to recover a cold device's startup. In the operator's A100 v4 run, seven of eight
20,000-site, 64-query unknown-context cases lost to parallel CPU; across the short
matrix it initialized 12 times and served only 105 queries on GPU. Those synthetic
summaries motivate the change; full cluster results remain on Clinwulf.

## Forward evidence and continuation checkpoints

The gate now distinguishes two sources of evidence:

1. A caller's current-index hint, `gi_set_expected_queries(index, count)`, supplies
   declared forward work on its owning context when the estimate is accurate.
   If overall context lifetime is unknown but the current index has hundreds of queries remaining,
   the planner can consider startup early. It forecasts this declared work using
   the observed CPU query-time EWMA and requires threefold coverage of the trial
   estimate. Accumulated past work alone cannot satisfy this forward test.
2. With no sufficient declared future work, first initialization can be considered
   only after **128, 256, 512, ... successful unknown-lifetime queries**. At each
   doubling checkpoint it provisionally forecasts another equally long interval
   at the observed CPU rate. Both this prospective forecast and the existing
   exploration ledger must cover the estimated trial costs. If a checkpoint fails,
   it is skipped; a later increase in past credit cannot slide that decision to
   query 190, for example. The next unhinted opportunity is after query 256.

Thus a fully unhinted context ending at 64 or 128 queries cannot initialize the
GPU. Hints remain advisory; overstating them can still waste startup costs.
A declared index horizon can support earlier startup; the library does not
ignore useful forward information merely because the context horizon is unknown.
First startup at 128 completed observations means it serves query **129**.

The minimum of 128 is an explicit conservative policy choice in response to the
64-query failure regime, not a statistically estimated universal crossover.
Doubling checkpoints are a persistence heuristic, not knowledge of future work.
An unknown stream can still stop immediately after query 129 or another startup
checkpoint. No policy can infer an arbitrary stopping time from an identical
observed prefix. Prefer accurate context/index hints when available. The gate
trades delayed GPU benefit on unhinted long streams for avoiding speculative
startup on the short streams studied here.

Unknown-query age resets when CPU allocation invalidates the timing model and
when switching between declared and unknown context horizons. Query counters
remain cumulative. Paid device startup is not charged again. The checkpoint restriction applies
only to first initialization. Completion of a promising GPU sample pair and normal
index-cost decisions retain their v4 behavior. Subsequent exploration can also use
declared index work, subject to the existing ledger rules. Context-local learned
cells, CPU/GPU EWMAs, startup prior, budget ledger and reproducibility scope
otherwise remain as specified in [the stream API](STREAM_SELECTOR.md).

## Benchmarks and acceptance

The benchmark now reports three distinct stream policies:

* `stream_known`: declared context horizon and exact current-index hints.
* `stream_unknown`: unknown context horizon, but exact current-index hints.
* `stream_unhinted`: unknown context horizon, no index hints (the default one
  pending query). This is the strict test of unhinted continuation inference.

The previous `stream_unknown` policy always received index hints too; v4 ignored
these hints for initial startup and used them only for index-cost amortization.
Keeping the name preserves that benchmark contract while making its information
explicit. Do not interpret its fixed-index result as having no lifetime metadata.

Timing output adds per-run stream device-initialization counts and first GPU query
(1-based). The benchmark asserts zero initialization attempts for every fully
unhinted context of at most 128 queries, and verifies that its first GPU query in
longer contexts follows a doubling checkpoint (unless CPU allocation changed).
All query/count and independent sampled FP64 checks remain active.

The deterministic planner test covers expensive historical work failing the
short-stream gate, explicit index metadata permitting an early trial, a skipped
checkpoint not drifting as CPU credit grows, continuation at 128/256, ledger
limits and allocation/horizon resets. Native tests verify 64 actual unhinted CPU
queries make no initialization attempt even with a zero startup prior. CUDA
acceptance exercises known context, unknown context with declared index lifetime,
and fully unhinted startup precisely on query 129, checking numerical agreement
with serial scores throughout. The public `GiStreamStats` layout is unchanged.

The A100 launcher uses the existing `.venv311` and writes two independent reports:
a 64-query, nine-policy matrix and a 512-query fixed/changing comparison with
forced serial/parallel/GPU and all three stream policies. No installations occur.
Previous binaries, checkouts and analysis directories remain available for
comparison. The code does not fetch clinical inputs or change the count-null RNG.

## Laptop acceptance, 12 December 2026

All 14 native/CUDA tests, five Python stream tests and two inspector tests passed.
The deterministic tests use deliberately expensive historical query times to
reproduce the old credit-only trigger; it no longer starts a cold GPU before a
checkpoint without a forward index hint. The native CUDA test checks first use
on query 129 and early use with a sufficient index hint, including score agreement.

Raw synthetic reports, with source/native/input hashes and per-query diagnostics:

* [64-query report](results/2026-12-12/stream_selector_v5_cuda_laptop_64.json):
  16 workloads x nine policies x two repetitions = 288 streams / 18,432 queries.
  All 32 fully unhinted streams had **zero GPU initialization attempts**. All
  complete count-vector checks passed; maximum sampled FP64 score error 3.059e-11.
* [512-query report](results/2026-12-12/stream_selector_v5_cuda_laptop_512.json):
  two workloads x six policies x two repetitions = 24 streams / 12,288 queries.
  All fully unhinted streams first used GPU at query **129** and initialized the
  device exactly once. Complete counts passed; maximum sampled score error
  3.543e-11. No synthetic calibration queries were made by any stream policy.

Hardware/environment: RTX 500 Ada laptop, 4 GiB, driver 597.13; existing CUDA 13.2
build toolchain; 22 logical CPUs, Python 3.14.3, NumPy 2.5.5. Median complete
512-query session time in seconds (two runs, observed ranges in the raw report):

| Geometry | Parallel CPU | Forced GPU | Unknown context, index hints | Fully unhinted | Known context |
|---|---:|---:|---:|---:|---:|
| Fixed | 3.904 | 0.651 | 0.746 | 1.623 | 0.695 |
| Changing | 7.147 | 3.209 | 4.475 | 4.622 | 3.389 |

For fixed geometry, the unknown context with index hints started GPU at query 5;
the fully unhinted stream waited until 129. With changing geometry each index
had only one query, so both unknown-context variants waited until 129. The
known-context policy could use its declared overall horizon and started at 5.
Prefix crossover points and first GPU use are separate diagnostics; for example
the fixed unhinted stream crossed the CPU prefix envelope at query 145.

The short matrix incurred no device startups for any of the three stream policies
on this laptop. The regression guarantee for short *unhinted* contexts does not
depend on these measured CPU speeds; an unknown context with a sufficiently large
forward index hint can still start early. The planner is not universally fastest:
forced GPU remains faster on some tested streams, and the conservative gate can
leave short jobs on CPU even when an informed GPU choice would win. The unknown
512-query policy still beat parallel CPU for both geometries, despite delaying
uninformed startup. These are finite-run observations, not timing confidence
intervals or A100/Metal performance claims.
