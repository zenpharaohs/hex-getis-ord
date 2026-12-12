# Getis–Ord Gi*: method, implementation and verification

Technical note, updated 12 December 2026. Implementations: `hex-getis-ord`, `hexcore`
and `werneburg-research`. Metal radius scaling results are recorded in
[the benchmark report](bench/README.md); resident Metal permutation timings remain pending.

## Statistic and inference

Getis–Ord Gi* measures whether a specified neighborhood contains unusually high
or low values relative to the observation universe. For values x_j, population
mean x-bar, population standard deviation S, and self-inclusive weights w_ij,

$$
Z_i = \frac{\sum_j w_{ij}x_j-\bar{x}\sum_j w_{ij}}
{S\sqrt{\{n\sum_j w_{ij}^2-(\sum_j w_{ij})^2\}/(n-1)}},
\qquad S^2=n^{-1}\sum_j(x_j-\bar{x})^2.
$$

Positive and negative scores indicate locally high and low values. Significance
requires a specified null, not simply a large score. We use binary weights with
the focal area included once. Neighborhoods can be fixed-radius, polygon adjacency
or shared wastewater geography; these are different hypotheses, not interchangeable
implementations of the same geometry. See [Getis and Ord (1992)](https://doi.org/10.1111/j.1538-4632.1992.tb00261.x).

The research workflow supports (1) whole-field shuffling of area rates, and
(2) within-year multivariate hypergeometric allocation of resistant counts,
conditional on tested counts and the year's resistant total. The latter preserves
unequal denominators and year composition under its exchangeability assumptions.
It does not adjust for patient or facility differences. For B simulations we use
inclusive upper/lower counts, add one to numerator and denominator, and double
the smaller tail, capped at one. BH and BY adjustments use the complete declared
family, counting identical neighborhoods once. BY accommodates arbitrary test
dependence; BH needs its usual independence/positive-dependence conditions.

[PySAL G_Local](https://pysal.org/esda/stable/generated/esda.G_Local.html) supplies
the analytic oracle with `transform='B', star=True, permutations=0`. Its built-in
conditional permutations hold the focal observation fixed; those p-values are
not asserted equal to our whole-field or count/year p-values. Our C code is an
independent accelerated implementation, not a patched PySAL package.

## Implementation and agreement

The portable C99 scorer and FP64 CUDA CSR scorer consume the same fixed binary
graph. CUDA batches fields and retains scores/counters on device; resident Philox
generation removes repeated host field generation and transfer. Separate Hexcore
radius backends use a packed spatial index, compensated FP32 sums and near-cutoff
checks on CUDA or Metal. The CSR speedup does not depend on the Hexcore radius
tree. The analytic radius API returns NaN for zero variance/full coverage; the
permutation scorer's documented degenerate extension is zero.

Verification covers cutoff ties, duplicate coordinates, full coverage, constants,
integer counters and invalid inputs. The five-site fixture gives 15 site/radius
comparisons against PySAL. GPU generators also pass finite-support distribution,
constraint, independent-stream and batch/thread/range/checkpoint replay checks.
Different PRNG algorithms are checked for the same law, not identical draws.

The public Columbus example adds checks on real polygons:

| Comparison | Result |
| --- | --- |
| C versus PySAL observed Gi*, 49 queen neighborhoods | Maximum absolute error 1.11e-15 |
| PySAL/C/CUDA, same 9,999 whole-field permutations | Inclusive tail counts identical; hence identical p-values, BH/BY and maps |
| Hexcore CUDA radius versus PySAL, radius 0.75 geometry units | Counts identical; maximum absolute score error 1.95e-14 |

## Timings: distinguish the measured workloads

Public example: 49 Columbus areas, 9,999 pre-generated whole-field permutations,
binary queen+self weights, batch 1024; median of three warmed repetitions on a
Windows x86-64 laptop with an NVIDIA RTX 500 Ada GPU. These are **scoring-only**
times, including each API's overhead, excluding random generation/build/setup.
The PySAL row repeatedly evaluates its analytic API on the shared fields; it is
not a benchmark of PySAL's conditional-permutation engine.

| Shared-field scorer | Seconds | Relative to PySAL analytic loop |
| --- | ---: | ---: |
| PySAL analytic API per field | 2.520431 | 1x |
| Independent C99 scorer | 0.002001 | ~1,260x faster |
| FP64 CUDA CSR scorer | 0.003733 | ~675x faster |

C wins on this tiny graph. Separately, Hexcore CUDA's observed radius query on
the same 49 polygons takes a median 0.084 ms after a 1.134 ms index build; this
is one fixed-field analytic query, not a permutation throughput measurement.
See the [public example and machine-readable reports](examples/columbus/README.md).

Existing A100 synthetic benchmark (job 85338, 900 areas, six years, one million
**pairs** of classic/count-year simulations) measures generation plus scoring:

| Pipeline | Seconds |
| --- | ---: |
| NumPy exact generation + C99 scoring | 89.144835 |
| NumPy exact generation + CUDA scoring | 83.455356 |
| Resident pooled CUDA generation + scoring | 2.625101 |
| Metal, same workload | Not yet measured |

Resident CUDA is ~34x faster than NumPy/C here. These are operator-reported
synthetic benchmark results already reviewed in the project, not public-example
reruns. The earlier >3-hour interrupted PySAL run is an incomplete observation,
not a matched finished benchmark, so it supplies no defensible exact speedup.
Five-minute full Slurm job times also include setup, validation and output work.
Do not combine those timings with the scorer-only table.

[A100 sampler benchmarks](CUDA_SAMPLER_BENCHMARKS.md) additionally compare 18
matched pooled/stale-alias scenarios: pooled wins all 18. Pooled with large
batches is the Clinwulf choice; exact stale-alias is retained for smaller GPUs
where scratch capacity constrains execution. Build defaults remain as documented.

## Public hotspot maps and Metal follow-up

The [Columbus example](examples/columbus/README.md) uses publicly distributed
1980 neighborhood crime rates, with the source, file hashes, package versions,
seed and settings recorded. It illustrates neighborhood inference, not current
crime or antimicrobial resistance. Queen adjacency is specified before testing.
Its 49 areas give 48 distinct neighborhood hypotheses: at q <= .05, BH labels
9 areas hot and 2 cold; BY labels none. Lack of significance does not establish
equal rates. No basemap, private geometry or patient records are needed.

![Public Columbus observed rates and corrected hotspot maps](examples/columbus/hotspot_maps.png)

Reproduction and MacBook commands are in the example README. Those commands
check the same analytic radius graph/counts/scores and report build/query times.
Large-n Metal and parallel-host measurements are now in `bench/results/2026-12-11`;
the historical selector v2 laptop audit is in [the selector report](bench/SELECTOR_AUDIT.md).
Selector v3 adds [lazy, staged calibration and validated process-local profile reuse](bench/CALIBRATION.md); query and calibration costs are measured separately.
The current Metal adapter has no resident CSR permutation-generator API, so a
Metal million-permutation result remains a separate future benchmark, not an
assumed extension of the CUDA measurements.


The radius selector now uses [lazy, staged calibration and a process-local
profile cache](bench/CALIBRATION.md). The report separates device startup,
probe phases, cache reuse and query costs, and includes the laptop CUDA results.
The full probe grid remains expensive; small jobs avoid it, and large/repeated
workloads can explicitly calibrate or trigger refinement. This selection policy
does not alter Gi* scores, null generation or the clinical correction families.


The [stream benchmark](bench/STREAM_AUDIT.md) distinguishes reuse of one index,
repeated geometries sharing a context, index invalidation, and deliberate profile
reset. It compares complete finite-stream costs for forced backends and three
automatic policies, with sampled independent FP64 score checks and complete count
vector comparisons. This is a benchmark of the current policy, not a new adaptive
selector or a batched GPU submission API. The [hypergeometric extraction proposal](bench/HYPERGEOMETRIC_EXTRACTION.md)
separates reusable count sampling from the spatial/clinical null wrapper.


[Stream selector v4](bench/STREAM_SELECTOR.md) now implements that explicit
lifetime distinction: context-local online timings, parallel CPU fallback,
actual-work GPU trials, and separate index rebuild amortization. The ordinary
automatic API remains available; neither path alters scores or null inference.


[V5](bench/UNKNOWN_STARTUP_GATE.md) refines the unknown-context startup decision:
use declared current-index lifetime as forward evidence, or assess inferred
continuation only at doubling checkpoints starting after 128 completed queries.
The benchmark separates unknown context with index hints from a fully unhinted
stream and reports cold-start attempts and the first GPU query explicitly.
