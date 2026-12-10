# A100 count-null sampler benchmarks and deployment guidance

## Backend choice

Use **pooled partial Fisher–Yates with large batches on Clinwulf's A100s**.
Retain **stale-alias as an exact, lower-scratch option for smaller GPUs**, when
pool storage would prevent a useful batch size or exceed available memory.
Measure that tradeoff on the target device; these results do not establish a
speed advantage for stale-alias on smaller GPUs.

This is deployment guidance, not a change to build defaults. The current native
default is Floyd; `GI_COUNT_STALE_ALIAS=OFF` selects Floyd, not pooled.
The reviewed pooled implementation is pinned at hex-getis-ord
`ae4a2b8aa5681db74b9e5407fddd8bba8269a253`, used by werneburg-research
`086a064aae41592b5f2ae2149585e36a9dc408d9` (checkpoint sampler
`gpu-fisher-yates`). Use that separate pinned checkout/binary for pooled runs.
Stale-alias is available at hex-getis-ord
`7d26dda2ff9eb8b986285eb5261ec3ac3876f29e`, integrated by werneburg-research
`e1ce36e358ba4a7f5854b16563e3df45fcb43b33`. It requires the build option
`GI_COUNT_STALE_ALIAS=ON` and research sampler `gpu-stale-alias`.
Keep existing checkpoints with their original source, binary and RNG version.

## Measurement and validation

These are **synthetic** measurements from Clinwulf job **85458**, run on
2026-12-09 using one NVIDIA A100-SXM4-80GB, CUDA 12.8 and FP64 CSR scoring.
Both samplers ran sequentially in the same allocation; the comparison verified
GPU UUID `42e023a8aca2c7ef86573a658f78b618` and matching runtime metadata.
No clinical input or patient-derived output is included here.

Each scenario uses six synthetic years and 32,768 permutations **per null**,
128 generator threads per block, and five repetitions. Population scales
multiply tested and resistant counts together, preserving observed rates.
Wall times below are medians of warmed, uninstrumented generation plus scoring
of **both** the classic and count/year nulls. They exclude build, model setup,
warmup and acceptance checks. Count-generation times come from separate,
instrumented CUDA-event probes; they are diagnostic and are not additive
components of the uninstrumented wall time.

Both synthetic acceptance suites passed: exact-PMF/invariant checks,
independent years/nulls, batch/thread/range replay, same-field C scoring tails,
and checkpoint/resume. Each profiler also checked bitwise profile-on/off output
parity. Pooled and stale-alias implement the same null laws but consume random
words differently, so identical count fields across samplers are not expected.
Their RNG versions are `philox4x32-10-partial-fisher-yates-v1` and
`philox4x32-10-stale-alias-v1`, respectively.

The outer Slurm job returned exit code 1 **after both benchmarks completed**:
the pooled profiler defaulted to batches 1024/8192, while stale-alias also ran
32768. The original strict comparator rejected those different scenario sets.
The read-only recovery inspector in research commit
`ddc44b41f4b7c05373499ee7eb92aaffe6a2c1e4` verified both successful child reports
and compared their 18 common scenarios. It explicitly excluded nine stale-alias
rows at batch 32768. The corrected launcher now passes shared defaults to both
profilers. The reporting failure did not invalidate the completed measurements.

## Matched results

Times are seconds; memory is scratch MiB, not total device memory. Speedup is
pooled wall time / stale-alias wall time: values greater than 1 favor stale-alias.

| Areas | Scale | Batch | Pooled wall | Alias wall | Speedup | Pooled count | Alias count | Pooled scratch | Alias scratch |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 83 | 1 | 1024 | 0.033456 | 0.051256 | 0.653 | 0.017159 | 0.035793 | 1.04 | 0.32 |
| 83 | 1 | 8192 | 0.015094 | 0.017577 | 0.859 | 0.002320 | 0.004790 | 8.34 | 2.59 |
| 83 | 4 | 1024 | 0.068566 | 0.145425 | 0.471 | 0.053156 | 0.129980 | 4.17 | 0.32 |
| 83 | 4 | 8192 | 0.025071 | 0.030074 | 0.834 | 0.012179 | 0.017294 | 33.38 | 2.59 |
| 83 | 16 | 1024 | 0.217957 | 0.522496 | 0.417 | 0.202511 | 0.507054 | 16.69 | 0.32 |
| 83 | 16 | 8192 | 0.066586 | 0.080050 | 0.832 | 0.053622 | 0.067252 | 133.50 | 2.59 |
| 300 | 1 | 1024 | 0.085624 | 0.168892 | 0.507 | 0.061605 | 0.144674 | 3.69 | 1.17 |
| 300 | 1 | 8192 | 0.029254 | 0.035022 | 0.835 | 0.014139 | 0.019925 | 29.50 | 9.38 |
| 300 | 4 | 1024 | 0.218061 | 0.543364 | 0.401 | 0.193859 | 0.519155 | 14.75 | 1.17 |
| 300 | 4 | 8192 | 0.069540 | 0.085297 | 0.815 | 0.054423 | 0.070178 | 118.00 | 9.38 |
| 300 | 16 | 1024 | 1.234399 | 2.045590 | 0.603 | 1.210193 | 2.021305 | 59.00 | 1.17 |
| 300 | 16 | 8192 | 0.236470 | 0.286626 | 0.825 | 0.221198 | 0.271480 | 472.00 | 9.38 |
| 900 | 1 | 1024 | 0.232440 | 0.511804 | 0.454 | 0.187097 | 0.466280 | 10.72 | 3.52 |
| 900 | 1 | 8192 | 0.086391 | 0.121700 | 0.710 | 0.052970 | 0.088245 | 85.78 | 28.12 |
| 900 | 4 | 1024 | 1.034632 | 1.728988 | 0.598 | 0.989200 | 1.683567 | 42.89 | 3.52 |
| 900 | 4 | 8192 | 0.232498 | 0.351643 | 0.661 | 0.198845 | 0.318155 | 343.12 | 28.12 |
| 900 | 16 | 1024 | 4.128297 | 6.608147 | 0.625 | 4.080630 | 6.562469 | 171.56 | 3.52 |
| 900 | 16 | 8192 | 0.830648 | 1.272353 | 0.653 | 0.797081 | 1.238638 | 1372.50 | 28.12 |

Pooled was faster in **all 18 matched scenarios**. Stale-alias took about
**1.16–2.49 times as long**. At 900 areas, scale 16 and batch 8192, it used
about **49 times less scratch**, but took **53% longer**. Batch 8192 was faster
than 1024 for both samplers in all nine matched area/scale combinations.
This supports large batches within the available memory, without identifying
a universal optimum. There is no matched pooled measurement at batch 32768 in
this job and no smaller-GPU performance comparison here.

Pooled scratch scales as `4 * batch * max_year_population`; stale-alias uses
`4 * batch * areas`, reused across years, plus shared alias tables. Fields,
scores and other allocations still consume memory. The smaller footprint is
the reason to retain stale-alias for constrained devices; on Clinwulf's A100,
the tested pooled allocations fit and its lower runtime is preferable.
