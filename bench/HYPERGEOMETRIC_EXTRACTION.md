# Hypergeometric extraction boundary

The categorical sampler family is the natural reusable home for the count-null's
exact multivariate hypergeometric primitive. Given integer capacities `n_i` and
a fixed total selection count `R`, it returns bounded category counts `r_i` with
`sum(r_i)=R`, under uniform selection without replacement. This is a distinct law
from multinomial sampling with replacement; it should have its own API and tests.

The future shared categorical core should own:

* exact integer sampling and complement handling;
* reusable capacity/prefix/alias preparation;
* CPU/CUDA/Metal implementations where qualified, including explicit pooled or
  memory-saving variants and scratch/batch limits;
* seed, absolute sample index and explicit stream/substream namespace contracts;
* algorithm/RNG versioning, scheduling/batch/resume determinism within a version;
* exhaustive small-support and moment/covariance qualification, zero capacities,
  zero/full selection, large integer limits, and cross-backend validation.

Getis–Ord should retain year stratification, epidemiological cohort/support
construction, conversion of integer samples to rate fields, neighborhood scoring,
tail accumulation, multiple-testing families and clinical provenance. Its classic
permutation null remains a separate operation. No clinical data belong in the
sampler package or its tests.

Extraction should follow qualification, not merely wrap the spatial library.
Keep a pinned adapter and compatibility tests so existing checkpoint plans cannot
silently resume with a changed RNG mapping. Equal laws need not imply bitwise
agreement between different algorithms or CPU/GPU implementations; promise the
precise reproducibility scope, and bump versions when draw consumption changes.
Preserve the measured deployment distinction: pooled sampling for the A100
workload, memory-saving alternatives as explicit options where memory constrains
batch size. Hardware-specific performance is not a universal default policy.

This note defines the proposed package boundary only. The stream benchmark does
not migrate code, add a package dependency, or change the production null sampler.
