> Current version: [v5 forward-looking unknown startup gate](UNKNOWN_STARTUP_GATE.md).
> It supersedes the v4 rule that could initialize a cold device based on past
> CPU work alone. The API and historical v4 measurements below remain applicable
> except for that initial-startup decision.

# Stream-aware selector v4

`gi_context_stream_mode(mode, expected_queries)` creates an explicit stream
context. Use zero for an unknown lifetime, or the expected number of remaining
queries across **all indexes in that context**, including the next query.
The context retains measured query/build timings across geometry replacements.
`gi_set_expected_queries(index, count)` independently describes the remaining
queries on that particular index. A large context hint cannot amortize the
construction of an index that will serve just one query.

```c
GiContext *ctx = gi_context_stream_mode(1, total_queries); // 0 means unknown
// Repeat for each geometry/payload version:
GiIndex *index = gi_build(ctx, xy, rates, n, spacing, workers, NULL);
gi_set_expected_queries(index, queries_before_index_replacement);
// gi_score(index, radius, counts, z) for each query on this index
gi_free(index);
// ... more indexes on the same ctx ...
GiStreamStats stats;
gi_stream_stats(ctx, &stats);
gi_close_context(ctx);
```

The new policy operates entirely on qualified existing CPU/GPU score kernels.
There is no automatic synthetic calibration, new sampler, metric, aggregation,
or inference change. Ordinary `gi_context_auto()` retains the staged-grid policy,
but its uncalibrated CPU fallback now uses the available parallel budget above
256 sites. The stream API also starts there. A single 256-row chunk, or a CPU
allocation of one, uses serial traversal. A small index's density sample shrinks
from 8,192 to 256 pairs for <=2,000 sites; density estimates affect selection only,
not neighborhood membership or scores.

## Learning and cost decisions

* Query timing cells are keyed by log2 site-count and estimated-neighbor-count
  bins. Up to 64 cells retain CPU/GPU EWMAs (gain 1/4). Build timings use separate
  size bins, bounded at 32 entries. The index's deterministic geometry sample
  supplies the neighbor estimate. The counters and models are context-local;
  data/index replacement preserves them and explicit context reset drops them.
* At least two CPU observations in a timing cell precede any GPU experiment.
  Initial trial planning uses a 0.25-second device-startup prior, measured build
  costs (a 1.5x CPU-build proxy until GPU builds have been observed), and two query
  costs. A caller with measured device-startup information can set the prior via
  `gi_set_stream_startup_estimate(ctx, seconds)`.
* Known horizons use remaining queries times the observed CPU query-time EWMA;
  unknown horizons earn exploration credit from observed baseline work. The
  ledger requires estimated baseline work to cover three times prior exploration
  expenditure plus proposed trial costs. Known horizons also require future work
  to cover the trial estimate threefold. This is an investment heuristic, not a
  latency bound, guaranteed speedup, or prediction interval. Device initialization
  cannot be interrupted if its first observed cost exceeds the prior.
* A clearly promising first GPU sample can be completed with a second sample
  based on incremental costs even after unexpectedly expensive initialization.
  Paid startup is not charged again. Successful query results serve the caller;
  exploration does not produce or discard extra spatial query results.
* Normal GPU choice requires two observations, 10% query-time headroom, and
  expected **index-lifetime** savings covering three times additional unpaid
  GPU-versus-CPU index construction. Resident index costs are zero. GPU transfers
  and dispatch inside a native query are included in its measured query time.
  Shared final score normalization is outside this timing model but remains in
  complete benchmark session costs.
* A previously losing GPU can be reconsidered after 32 further CPU observations
  in its cell or substantial CPU-time drift (1.5x), subject to the same exploration
  credit. Ordinary good GPU choices do not re-spend startup. The estimate is not
  a claim that a stream belongs on GPU simply because it is long-lived.

Closing an index preserves context timings; future geometries still pay their own
build costs. CPU allocation identity (budget/Linux affinity) is checked on every
stream query. A changed identity discards timing models and exploration credit
while keeping cumulative diagnostics and the already initialized device. Configure
GPU allocation before context use; a context remains attached to its device.
Contexts/indexes require external serialization, as in the ordinary automatic
API. Model sharing is not a concurrent query API.

## Contracts, diagnostics and limitations

Positive context hints decrement across successful queries. They are advisory;
zero after exhaustion does not reject further queries, but does not justify new
exploration. Explicitly setting the context hint to zero switches to unknown
lifetime. Reset/update it when a known horizon changes. Reusing an index does not
silently reset its own independent hint.

`gi_stream_stats` exposes query/backend counts, exploratory queries, indexes,
initialization attempts/time, allocation resets, remaining context hint, timing
cell count, startup prior and exploration ledger. Baseline work includes measured
CPU query time and estimated CPU counterfactuals for GPU-served queries; it is
not full application CPU time. Exploration expenditure includes device startup,
GPU index builds made for trials, and positive query-time regret versus the CPU
estimate. Actual measured initialization replaces a guessed cost in accounting.
Synthetic grid calibration/injected grid tables are rejected on stream contexts;
`gi_calibration_stats` remains readable and reports zero synthetic query calls.

A conservative default startup prior may keep a 64-query stream on CPU even when
an externally informed forced GPU would win. Test longer horizons and/or supply
a measured prior; do not treat the default as a universal crossover. Small
streams generally need parallel CPU, and rebuilding geometries can change a GPU
win into a CPU win. Timing-based choices need not repeat across runs or devices.
Counts remain exact; packed-score numerical agreement is checked independently.
No inference RNG or checkpoint mapping changes in this implementation.

## Tests and reproduction

`stream_policy_model` tests deterministic planning: small/long/unknown horizons,
resident versus new-index setup, a slow GPU, late exploration, drift, ledger
limits, allocation invalidation and bounded storage. `stream_selector_host`
checks actual score agreement, CPU-budget fallback, index/context lifetimes,
diagnostics and allocation reset. `stream_selector_cuda` forces a qualified
exploration path with a deliberately large advisory horizon and zero planning
prior, verifying actual GPU scores, counters and absence of synthetic probes.
Assertions remain active in Release; the pure model test also runs in portable CI
when the radius adapter is disabled.

The [stream benchmark](STREAM_AUDIT.md) adds `stream_unknown` and `stream_known`
to the six existing baselines. It records stream diagnostics and verifies their
query/index counts and lack of synthetic calibration. Known context hints stop
at the next explicit profile reset, not the end of the entire benchmark. All
policies still receive byte-identical inputs and sampled direct FP64 checks.

`bench/run_stream.sbatch` reuses `.venv311`, builds/tests the pinned source and
runs the existing 64-query matrix plus a focused 512-query fixed/changing uniform
comparison. Set `STREAM_LONG_QUERIES=0` to skip the latter or another positive
integer to vary it. Both reports use distinct fresh output directories and the
same native binary. No package installations occur. Metal uses the same public
C ABI, but requires its own build and performance audit.

## Laptop CUDA acceptance, 12 December 2026

Fourteen native/CUDA CTests passed, including pure deterministic planning,
CPU allocation/lifetime checks and actual GPU exploration. Five Python stream
unit tests and both existing inspector tests also passed. The native build is
CUDA 13.2, RTX 500 Ada laptop (4 GiB), driver 597.13, 22 logical CPUs. Python
3.14.3 and NumPy 2.5.5 supply the synthetic benchmark and independent oracle.

Reports retain source/library/input hashes and all per-query timings/diagnostics:

* [64-query matrix](results/2026-12-12/stream_selector_v4_cuda_laptop_64.json):
  16 workloads, eight policies, two repetitions = 256 streams / 16,384 queries.
  All complete count-vector checks passed. Maximum sampled FP64 score error
  3.059e-11 at 32 sampled sites per query.
* [512-query retained/changing comparison](results/2026-12-12/stream_selector_v4_cuda_laptop_512.json):
  two workloads, five policies, two repetitions = 20 streams / 10,240 queries.
  All complete count-vector checks passed. Maximum sampled FP64 score error
  3.543e-11 at 16 sampled sites per query.

Median complete session times in milliseconds (two observed repetitions, not CIs):

| 64 queries, 2,000 uniform sites | Parallel | Ordinary auto default | Stream unknown | Stream known |
|---|---:|---:|---:|---:|
| Fixed index | 53.3 | 54.3 | 56.5 | 54.7 |
| Changing geometry | 88.2 | 86.5 | 88.1 | 88.1 |

The new ordinary fallback and stream policies remove the serial-CPU bottleneck
without spending on device startup for these small jobs. The smaller density
sample also avoids excessive preparation for short, changing geometries.

| 512 queries, 20,000 uniform sites | Parallel | Forced GPU | Stream unknown | Stream known |
|---|---:|---:|---:|---:|
| Fixed index | 3,668.8 | 582.8 | 1,406.7 | 675.9 |
| Changing geometry | 5,824.3 | 2,666.4 | 3,589.8 | 2,939.7 |

For retained geometry, the known-horizon stream was about 5.4x faster than
parallel CPU, and the unknown-horizon stream about 2.6x faster. For changing
geometry the corresponding factors were about 2.0x and 1.6x. Known-horizon
sessions crossed the CPU prefix envelope at query 12 (fixed) and 16 (changing);
unknown-horizon sessions at query 130 in both cases. These are observations of
finite prefix medians, not universal crossover guarantees.

Both new policies made zero synthetic probe calls. Each long context initialized
the device once. Fixed streams used four exploratory queries; changing streams
used six. Every exploratory result was served as a normal query output. Geometry
replacement reused learned timing cells but charged each new index construction.
Known-horizon policies served 2,020 of their 2,048 long-run queries on GPU;
unknown-horizon policies served 1,606. The remainder supplied actual CPU evidence.

The conservative 0.25-second startup prior matters: most 64-query, 20,000-site
streams stayed on parallel CPU, although a forced GPU was faster in that matrix.
Unknown-horizon policies made no GPU initialization attempts in the short matrix;
known-horizon policies initialized in only one run. The new policy is deliberately
opt-in and is not a replacement for an externally informed forced backend.
Explicit profile-reset streams avoided repeated synthetic calibration entirely.
CPU baselines update when CPU queries are served; a stable GPU-winning cell does
not currently force periodic CPU remeasurement. This is a bounded timing planner,
not the full contextual Thompson tuner from the categorical package.

The source/binary guard passed for both audits. The new reports use the same
native binary. A100/Metal performance conclusions require the matching fresh
runs; the historical v3 A100 stream observations motivated this implementation
but are not v4 timing evidence.
