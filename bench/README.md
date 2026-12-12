# Large-n radius benchmark (Metal vs packed host)

For the portable v2 selector, laptop CUDA audit, CPU-budget rules and A100
launcher, see [Selector audit](SELECTOR_AUDIT.md). The Mac crossover measurements
below describe the original implementation, not a universal backend rule.

`run_scale.sh` builds `libgistar` from this checkout with `metal/build_native.sh`
and runs `scale_sweep.py`: for each size (default 100,000 and 1,000,000 sites) and
layout (uniform, clustered in the unit square), it builds the index once and scores
seven radii 0.025-0.12, three trials, eight insertion chunks. Timing excludes
validation and disk writes. Reference checks follow the timings: full PySAL
`G_Local` (binary, star, no permutations) where a memory budget allows, or
`--sample-fp64 256` for a direct FP64 check of sampled sites against every
observation. `--host-check` runs the same packed traversal on one CPU thread.
`--sum-mode` selects the accumulation: 1 compensated FP32 (default), 0 plain
FP32, 2 exact integer. Plain FP32 fails the 1e-4 z check at large neighborhoods
(max |dz| 3.7e-3 at clustered 1M); see `results/2026-12-08/metal_sum_modes_summary.csv`.

```bash
python -m pip install numpy scipy esda libpysal   # esda/libpysal only for full PySAL checks
bash bench/run_scale.sh --sample-fp64 256          # Metal
bash bench/run_scale.sh --sample-fp64 256 --host-check
```

Outputs go to `bench/results/<mode>_scale_<timestamp>/`: `timings.csv` (medians,
build phases, FP64 pair checks, passes, traversal and correction seconds),
`trials.csv`, `scaling.csv` and `validation.csv`.

## Baseline, 11 December 2026 (compensated sums, current pinned Hexcore)

`results/2026-12-11/`: hex-getis-ord `11feace`, Hexcore `0bd8b65`, MacBook Pro
M5 Max (18 CPU / 40 GPU cores, 128 GB), macOS 27.2.1, Apple clang 21.0.0.
`--sum-mode 1`, three trials each, eight insertion chunks, 256-site direct FP64
check. Both backends pass at every case: exact counts, max |dz| 5.1e-8, and
identical error summaries site for site (same packed arithmetic).

Median scoring seconds, all sites, one radius:

| Case | Mean neighbors | Metal | Host, 1 thread | Ratio |
| --- | ---: | ---: | ---: | ---: |
| uniform 100k, r 0.025 | 193 | 0.00226 | 0.116 | 51x |
| uniform 100k, r 0.12 | 4,072 | 0.00458 | 0.470 | 103x |
| clustered 100k, r 0.12 | 13,129 | 0.00908 | 0.426 | 47x |
| uniform 1M, r 0.025 | 1,923 | 0.0379 | 3.59 | 95x |
| uniform 1M, r 0.12 | 40,736 | 0.0999 | 16.1 | 161x |
| clustered 1M, r 0.025 | 10,024 | 0.0843 | 8.55 | 101x |
| clustered 1M, r 0.12 | 124,230 | 0.166 | 15.7 | 95x |

Build plus all seven radii: uniform 1M, Metal 0.55 s vs host 68.0 s (124x);
clustered 1M, 1.06 s vs 102.8 s (97x). Index build is the same CPU code for both
(0.098 s uniform 1M, 0.051 s clustered 1M).

Compensated summation costs Metal about 15% over plain FP32 but costs the
single-thread host about 70% (uniform 1M, r 0.12: 16.1 s vs 9.34 s on 8 Dec),
so the gap widens. This host column is the fair baseline for a parallel CPU
backend: same packed geometry, same compensated sums, one thread.

### Parallel host traversal (Hexcore `0d50af6`)

`host_t0_*.csv`: the same sweep with `--host-check --threads 0` (all 18 cores,
Grand Central Dispatch), Hexcore branch `radius-host-parallel`. Output is bitwise
identical to one thread; the FP64 check passes everywhere. Median scoring seconds:

| Case | Host, 1 thread | Host, 18 threads | Metal | 18 threads / 1 | Metal vs 18 threads |
| --- | ---: | ---: | ---: | ---: | ---: |
| uniform 100k, r 0.025 | 0.116 | 0.00819 | 0.00226 | 14.2x | 3.6x |
| uniform 100k, r 0.12 | 0.470 | 0.0323 | 0.00458 | 14.5x | 7.1x |
| clustered 100k, r 0.12 | 0.426 | 0.0311 | 0.00908 | 13.7x | 3.4x |
| uniform 1M, r 0.025 | 3.59 | 0.243 | 0.0379 | 14.8x | 6.4x |
| uniform 1M, r 0.12 | 16.1 | 1.09 | 0.0999 | 14.8x | 10.9x |
| clustered 1M, r 0.025 | 8.55 | 0.609 | 0.0843 | 14.0x | 7.2x |
| clustered 1M, r 0.12 | 15.7 | 1.16 | 0.166 | 13.5x | 7.0x |

Build plus seven radii: uniform 1M 68.0 s (1 thread), 4.74 s (18), 0.55 s
(Metal); clustered 1M 102.8 s, 7.52 s, 1.06 s. Eighteen threads reach about 14x
(78-82% efficiency). Metal remains 3-11x ahead at 1e5-1e6 sites; the margin is
smallest at small neighborhoods and 100k sites, where per-pass dispatch cost is a
larger share. The parallel host is the fast path wherever no GPU is available.

### Small sizes and backend crossovers

`smalln_*.csv`: 1,000-100,000 sites, five trials, same three backends; all pass
the FP64 check. Fastest backend by median scoring time:

| Sites | Uniform | Clustered |
| --- | --- | --- |
| 1,000 | 18 threads (0.08-0.16 ms vs Metal 0.37-0.79) | 18 threads |
| 3,000 | 18 threads | 18 threads |
| 10,000 | 18 threads, Metal within 10% at large radii | split: Metal at r 0.04-0.055, else 18 threads |
| 30,000 | Metal (1.2-3.6x) | Metal (1.4-2.9x) |
| 100,000 | Metal (3.7-7.3x) | Metal (3.4-5.7x) |

One thread never wins at 1,000 sites or more; it wins only tiny problems such
as the 49-area Columbus example. Metal has a floor of about 0.33-0.45 ms per
query, plus about 0.4-0.6 ms on the first query after a build.

A per-backend model T = L + n(a + b sqrt(k)), with n sites and k mean neighbors,
fits all cases with median relative error 15-20%. Work grows with the query
circle's boundary, sqrt(k), because interior nodes are accepted whole:

| Backend | L | a (per site) | b (per site per sqrt neighbor) |
| --- | ---: | ---: | ---: |
| Metal | 0.44 ms | 11.5 ns | 0.51 ns |
| Host, 18 threads | 0.08 ms | 26.6 ns | 3.83 ns |
| Host, 1 thread | ~0 | 204 ns | 51.0 ns |

Predicted 18-thread/Metal crossover: n of about 14,000 at k = 10, 7,500 at
k = 100, 3,000 at k = 1,000. Predicted 1-thread/18-thread crossover: n of a few
hundred. These are M5 Max values; a selector should measure L, a and b per
backend on each machine with a short startup probe and cache them by device.

## Recorded results, 8 December 2026

`results/2026-12-08/` holds the original run on the MacBook Pro M5 Max (40-core GPU,
128 GB): Metal `metal_scale_20261208_185936_733615` (3 trials) and host
`host_scale_20261208_185753_466791` (1 trial), both plain FP32 sums, the
summation-mode comparison `metal_sum_modes_summary.csv` (compensated max |dz|
5.1e-8, integer 2.5e-9, for 10-18% more scoring time), plus `serial_vs_pysal_timings.csv`
(serial FP64 Python prototype vs PySAL, up to 12,000 sites). That run used the
pre-split Codex kernel copy, before this repository consumed the Hexcore radius
API (`617732e`); the C ABI (`metal/gistar.h`) is unchanged. Rerun with
`run_scale.sh` to measure the current pinned Hexcore.

Median scoring seconds, all sites, one radius (plain FP32 sums):

| Case | Mean neighbors | Metal | Host, 1 thread | Ratio |
| --- | ---: | ---: | ---: | ---: |
| uniform 100k, r 0.025 | 193 | 0.00180 | 0.0697 | 39x |
| uniform 100k, r 0.12 | 4,072 | 0.00372 | 0.271 | 73x |
| uniform 1M, r 0.025 | 1,923 | 0.0246 | 2.12 | 86x |
| uniform 1M, r 0.12 | 40,736 | 0.0869 | 9.34 | 108x |
| clustered 1M, r 0.025 | 10,024 | 0.0671 | 3.97 | 59x |
| clustered 1M, r 0.12 | 124,230 | 0.141 | 7.94 | 56x |

Index build (native CPU, same code for both): 0.115 s uniform 1M, 0.057 s
clustered 1M. Build plus all seven radii, uniform 1M: Metal 0.50 s, host 39.6 s.

The host column is the packed FP32 traversal on one thread, not a parallel CPU
or FP64 baseline. Small problems behave the other way: on the 49-area Columbus
example (11 Dec 2026) the host query takes 4.6 us and Metal 0.22 ms, almost all
command-buffer submission latency.
