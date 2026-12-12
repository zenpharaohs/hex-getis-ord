> V5 adds a truly unhinted stream policy, first-GPU-query diagnostics, and
> [forward-looking startup checks](UNKNOWN_STARTUP_GATE.md). The A100 launcher
> now measures nine policies in the short matrix and six in the long comparison.

> Current policy update: [stream-aware selector v4](STREAM_SELECTOR.md) adds
> `stream_unknown` and `stream_known`, plus parallel CPU fallback for small work.
> The original six-policy laptop results below are retained as the v3 baseline.

# Stream lifetime benchmark

This is a synthetic audit of the existing radius selector and forced backends.
It does not introduce an adaptive stream selector, queue GPU batches, change the
Gi* statistic, or touch clinical inputs, Monte Carlo nulls or correction families.

## Workloads and comparisons

The same declared radius sequence and byte-identical inputs go to six policies:
serial CPU, budget-limited parallel CPU, forced GPU, ordinary automatic selection
(`auto_default`), automatic with an accurate remaining **index** lifetime hint
(`auto_hint`), and explicit bootstrap calibration once per context plus the same
hint (`auto_warm`). A context can outlive many indexes. The index hint deliberately
does not pretend that later unrelated geometries can amortize this index's build.

Four scenarios distinguish different kinds of reuse/invalidation:

* `fixed`: retain one geometry, values and index for the full stream.
* `changing`: each query has a new deterministic geometry/payload and index;
  context and calibration remain valid across queries.
* `invalidating`: retain an index for eight queries, then replace the geometry
  and values. Only the index is invalidated; the calibration remains valid.
* `profile-reset`: fixed geometry, but every eight queries explicitly close the
  index/context, clear the process profile cache and create a new context/index.
  This is a controlled reset experiment, not a claim that geometry changes require
  recalibration. Forced policies undergo the same context/index reset schedule.

Default CLI length is 32 queries. The laptop and matching A100 launcher use 64,
which also exercises the current 64-query bootstrap threshold for 2,000-site
retained indexes. Radii alternate between 0.025 and 0.12. Test both short and long
streams when interpreting amortization; a winning throughput kernel can lose a
short stream after initial setup. The current hint is only a count, not a detailed
forecast of the alternating radii. No policy knows a future timing measurement.

Each policy/repetition/workload runs in a fresh subprocess. This isolates loaded
calibration caches and native context state. Policy order is deterministically
shuffled each repetition; GPU clocks, driver caches, system load and thermals are
not reset. This is not a controlled power-state experiment. Use observed ranges
rather than treating two repetitions as statistical confidence intervals.

## Costs and validation

`session_seconds` starts before context creation/cache initialization and ends
after final index/context destruction. It includes explicit and lazy calibration,
all index preparation/rebuilds, queries, invalidations and normal Python loop
bookkeeping. A score call can include lazy native index construction and lazy
calibration; `index_prepare_seconds` times the public build API, not the sum of
all native construction. Calibration diagnostics separately report probe costs.
There is no subtraction of calibration or startup from session results.

Synthetic input generation/loading, shared-library loading and output-history
allocation are separately recorded or outside the session. Complete subprocess
wall time is also retained; it includes Python startup, input/output I/O and
benchmark result serialization. Those two timing definitions answer different
questions. Input arrival/wait times are not simulated. The benchmark keeps a
bounded output history so verification happens after the measured session.

Every complete count vector is hashed and checked against the forced serial
stream for the same repetition. Scores and counts at deterministic sampled sites
are checked against direct FP64 computations using the complete observation set
for each geometry/radius. This is sampled score validation, not an exhaustive
score oracle. NaN/finite mismatches fail validation. Each row also verifies the
expected number of index builds and context resets. Source/library changes during
an audit fail the run. Source, input and library hashes, hardware and query order
are recorded. The CLI rejects jobs whose estimated input/output-history storage
would exceed 1 GiB. No patient data are needed or accepted by this driver.

The report includes every query's backend, elapsed prefix cost, and calibration
calls per context. Prefix medians are calculated across repetitions. A reported
`sustained_cpu_break_even_query` is the first prefix after which the candidate's
median cost stays no greater than the smaller of the forced serial/parallel
median prefix costs for the rest of this finite stream. `null` means no such
prefix was observed. This is descriptive timing evidence, not a guarantee about
future queries. Prefix timing excludes final teardown; session totals include it.

## Reproduce

Using an already built CUDA or Metal radius library and a reusable environment
with NumPy:

```bash
python bench/stream_audit.py --library /path/to/libgistar.so \
  --out /new/output/streams --sizes 2000 20000 --layouts uniform corridor \
  --queries 64 --invalidate-every 8 --repetitions 2 --sample 32
python bench/stream_audit.py --inspect /new/output/streams/stream.json
```

`bench/run_stream.sbatch` builds/tests the pinned sources on an A100 and executes
that benchmark in a new unique analysis directory. It reuses
`$HOME/werneburg-research/.venv311` (or explicit `PYTHON`), including its installed
CMake, and performs no package installations. Existing runs remain untouched.
Use a fresh output directory for every CLI run; failures are recorded in the
partial `stream.json` and failing worker log.

The five unit tests exercise lifetime hints and reset boundaries, replayable
changing inputs, rejection of incorrect numerical observations, and sustained
break-even semantics. They also run in portable CI without a GPU. A small native
smoke run covers all four scenarios and six policies with multiple invalidations.

## Laptop CUDA results, 12 December 2026

[Raw stream report](results/2026-12-12/stream_cuda_laptop.json): RTX 500 Ada laptop,
4 GiB, driver 597.13, existing CUDA 13.2 radius build; Python 3.14.3, NumPy 2.5.5,
22 logical CPUs. No production/native source changed for this benchmark. Five
stream unit tests and the existing two inspector tests pass. A 24-stream native
smoke test exercised all policies and invalidations, followed by the full run:
16 workloads x six policies x two repetitions = 192 streams, 64 queries each.
All 12,288 complete count-vector checks passed; 32 sampled sites per query were
checked against direct FP64. Maximum observed sampled score error: 3.049e-11.

The table below uses uniform layouts and median complete session time across two
runs, in milliseconds. Both timings and their observed ranges are retained in
the raw report. Corridor results are also in that report; these are not CIs.

| n | Scenario | Serial | Parallel | GPU | Auto default | Auto hint | Auto warm |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2000 | fixed | 144.0 | 57.6 | 84.1 | 139.4 | 164.1 | 147.3 |
| 2000 | changing | 170.8 | 81.9 | 155.0 | 200.2 | 198.7 | 234.0 |
| 2000 | invalidating | 141.5 | 52.0 | 94.1 | 145.9 | 144.6 | 159.9 |
| 2000 | profile-reset | 141.7 | 53.2 | 96.1 | 146.3 | 143.7 | 519.6 |
| 20000 | fixed | 3986.7 | 555.1 | 150.4 | 695.0 | 235.5 | 205.2 |
| 20000 | changing | 4240.4 | 852.1 | 493.9 | 865.7 | 823.2 | 636.2 |
| 20000 | invalidating | 4045.4 | 526.0 | 198.6 | 462.1 | 241.9 | 267.1 |
| 20000 | profile-reset | 3943.0 | 559.0 | 185.4 | 959.7 | 650.2 | 652.4 |

Parallel CPU won every tested 2,000-site stream, including changing geometry.
Forced GPU won every 20,000-site stream. For the fixed uniform 20,000-site case,
GPU crossed the CPU prefix envelope at query 10; auto with a lifetime hint at
22, and explicit-bootstrap auto at 18. These crossings describe median measured
prefixes of this finite stream, not a universal minimum stream length.

Periodic geometry replacement retained one context and one bootstrap (96 probe
calls where calibration occurred). Explicit profile reset used eight contexts
and, for calibrated streams, 768 probe calls. For 20,000 uniform sites, the hinted
automatic median rose from 241.9 ms under periodic index invalidation to 650.2 ms
with context/profile reset. The control demonstrates the cost of discarding
valid calibration; it does not justify invalidating profiles on geometry changes.

Automatic default choices showed material run-to-run variability in some cases;
for example fixed uniform 20,000-site sessions took 662.9–727.1 ms, while fixed
corridor sessions ranged 234.8–790.6 ms. Hints/explicit calibration improved many
large streams but did not beat the forced GPU total here, and calibration did
not pay off for the small streams. This is evidence for a stream-aware planner
and against choosing GPU simply because an object is long-lived. The benchmark
intentionally exposes the current policy; it does not fix it or qualify a new
adaptive selector. A100/Metal stream results require separate runs.
