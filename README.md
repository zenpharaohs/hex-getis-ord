# hex-getis-ord

See the [technical note](TECHNICAL_NOTE.md) for the method, implementation
agreement, measured timings and [public hotspot maps](examples/columbus/README.md).
The example includes commands for the pending MacBook Metal comparison.

To build variants of the statistic (local Moran, local Geary, pooled
neighborhood rates, ...), use the [neighborhood-sum ABI](NEIGHBORHOOD.md): exact
fixed-radius counts and per-channel neighborhood sums on every backend, with a
Python binding in `python/gistar.py`.

The optional CUDA null profiler exposes `gi_csr_null_last_profile(ctx, seconds4)`:
classic generation, count generation, classic scoring, and count scoring, in
CUDA-event seconds. Call after a successful `gi_csr_null_simulate` with non-null
timings. Unprofiled simulations invalidate the profile. The existing timings[5]
ABI remains unchanged. Instrumentation does not change random streams or outputs;
tests/check_null_profile.py checks bitwise profile-on/off equality and timer sums.
Run an uninstrumented throughput measurement separately because profiling
synchronizes each method. Count-generation time includes scratch initialization,
slot sampling and area mapping; splitting those internals needs
a kernel profiler, not a timing inference from this combined span.

The v2 count generator replaces the population pool with a Floyd selected-slot
hash set. For j=N-d,...,N-1, draw t uniformly from [0,j]; insert t if new, or j
otherwise. Inductively this yields a uniform d-subset. Mapping the slots through
cumulative area capacities therefore has the exact multivariate hypergeometric
law. Use d=min(R,N-R) and complement when R>N/2. Hash capacity is a power of two
at least 2d, reused across years, and can exceed N for dense draws. The source
needs O(years*sites) cumulative capacities, not a population-length label vector.
`gi_csr_null_scratch_slots` reports the actual peak capacity per permutation.

RNG version `philox4x32-10-floyd-slots-v2` distinguishes the changed count-field
stream from v1; batch/launch/absolute-index replay remains deterministic. The
classic generator is unchanged. Never resume v1 simulation state with v2 code.

A C++17 implementation of the analytic Getis–Ord Gi* z-score for binary, fixed-radius spatial weights. The scoring layer is header-only and has no runtime dependencies.

Compute the population moments once with `hex_getis_ord::population`. For each site, a spatial backend supplies the number of observations within the closed planar radius and the sum of their centered values (subtract the returned global mean from each observation). Include the focal site once and count distinct observations at coincident coordinates. Pass the count and centered sum to `hex_getis_ord::z_score`. Constant observations and neighborhoods covering every site produce NaN because the variance is zero.

The macOS backend uses Hexcore's packed radius index for bulk construction, Metal or CPU traversal, near-cutoff checks and scalar aggregation. Gi* owns global moments, centering and z-score normalization. Integer mode passes the original counts to Hexcore and centers the exact local sum afterward. The index is reusable across radii. Python is used only for verification.

## Build and check the Metal backend

On a Mac with the Xcode command-line tools, run these commands from the repository root. The fixture uses compensated summation and the default device. Pass `--host` after the fixture path on the last line to exercise the native CPU verification backend.

```sh
git submodule update --init
mkdir -p build
bash metal/build_native.sh "$PWD/build/libgistar.dylib"
c++ -std=c++17 -Imetal tests/native_fixture.cpp -Lbuild -lgistar -Wl,-rpath,@loader_path -o build/native-fixture
python tests/check_pysal.py build/native-fixture
```

## Verify against PySAL

From the repository root, compile the direct-distance test fixture and run the Python oracle in an environment with NumPy, esda and libpysal installed.

```sh
c++ -std=c++17 -O2 -Iinclude tests/reference.cpp -o /tmp/hex-getis-ord-reference
python tests/check_pysal.py /tmp/hex-getis-ord-reference
```

The test compares counts and analytic z-scores for every site at three radii, including exact distance ties, duplicate coordinates and full coverage. It uses binary weights, self-inclusion and zero permutations.

[Getis and Ord (1992)](https://doi.org/10.1111/j.1538-4632.1992.tb00261.x) · [MIT license](LICENSE)

## Automatic backend selection

[V5 startup gating](bench/UNKNOWN_STARTUP_GATE.md) requires forward lifetime
information or explicit continuation checkpoints before an unknown stream starts
a cold GPU. Short unhinted streams stay on CPU.

Use [`gi_context_stream_mode(mode, expected_queries)`](bench/STREAM_SELECTOR.md)
for a context serving a stream of indexes/queries. It learns from actual work,
uses parallel CPU for small jobs, and separately accounts for context and index
lifetimes. Zero means an unknown context horizon. The ordinary automatic API
below retains its explicit staged-calibration behavior.


`gi_context_auto()` selects compensated FP32. `gi_context_auto_mode(mode)`
calibrates the requested FP32, compensated or integer mode; automatic
`gi_build_sum` rejects a mismatched mode. Full profiles probe uniform and compact-cluster
layouts at four target densities and estimates a new index's density from a
small deterministic sample of distinct observation pairs. Both CPU and GPU
indexes are lazy; selection includes their measured build cost, amortized only
when the caller supplies `gi_set_expected_queries(index, count)` (default one).
Tiny CPU queries with only one row chunk bypass redundant parallel selection.

`gi_last_backend` records the chosen backend. The 48-value profile APIs are
`gi_selector_probe`/`gi_set_selector_probe` (48 values), plus CPU/GPU build-time
profiles. Cache keys must include selector version, arithmetic mode, hardware,
toolchain and CPU allocation. The legacy 24-value getter remains memory-safe;
its setter rejects old caches. Startup calibration has measurable cost, not a
fixed sub-second guarantee. Reuse contexts; use an explicit backend when a
one-shot workload cannot amortize calibration.

The current selector initializes the GPU and probes lazily, reuses process-local
profiles, and gates dense refinement by predicted workload savings. See
[calibration policy, phase audit and reproduction](bench/CALIBRATION.md).

See [selector audit and experiment protocol](bench/SELECTOR_AUDIT.md) for laptop
results and the matching A100 Slurm launcher. `automatic_selector` is registered
with CTest with assertions enabled in Release; it runs in builds that include the
radius adapter. Portable CI configurations that disable that adapter do not run
this integration test. The A100 launcher runs the complete native suite first.

A separate [stream lifetime benchmark](bench/STREAM_AUDIT.md) measures fixed and
changing geometries, index replacement and explicit profile resets. It includes
startup/calibration in complete stream costs and provides a matching A100
launcher using the existing Python/CMake environment. The proposed reusable
sampler boundary is in [hypergeometric extraction notes](bench/HYPERGEOMETRIC_EXTRACTION.md).

## CUDA on Linux or Windows

The CUDA radius backend shares Hexcore's packed traversal and cutoff logic with
Metal. It supports FP32, compensated FP32 and exact integer sums. Construction
and near-cutoff correction remain on the CPU. `gi_context(0)` selects CUDA in a
CMake build; the existing macOS build script continues to select Metal.

```sh
git submodule update --init --recursive
cmake -S . -B build -DHEXCORE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
python tests/check_analytic.py build/native-fixture
python tests/check_csr.py "$PWD/build/libgistar_csr.so"
```

Use `80` for NVIDIA A100. A semicolon list such as `80;89` includes multiple
native targets. Windows requires an MSVC developer shell; shared libraries use
`.dll`. A host-only CMake build uses `-DHEXCORE_CUDA=OFF` and needs no CUDA toolkit.
`-DGI_BUILD_RADIUS=OFF` builds only the independent CSR library and header-only
reference, without fetching Hexcore. CI tests each repository's own code this
way because GitHub's default repository token cannot read a private submodule
in another repository. Integrated CPU/GPU checks use a recursive authenticated
clone, as in the Clinwulf acceptance script.

### Fixed arbitrary neighborhoods

`include/gi_csr.h` and `libgistar_csr` supply a separate batched FP64 API for
binary CSR neighborhoods. This covers rook adjacency, shared sewersheds and
other non-Euclidean graphs without substituting a radius graph. The caller
generates random fields; the GPU computes global moments, neighborhood scores,
inclusive int64 tail counts and optional FP64 moments. Each reduction follows
the scalar reference order; there are no atomic floating-point reductions or
approximate random samplers. FMA contraction is disabled, with no fast math.
The context caches the graph and resizes batch buffers as needed. It belongs to
one host thread and the CUDA device current at creation.

The CSR permutation convention extends near-zero denominators to zero, matching
the research reference. The analytic radius API instead returns NaN for a
constant population or full coverage. These intentionally distinct contracts
are tested separately. CUDA work can be slower for small graphs/batches; measure
end-to-end performance including field generation and transfers.

Optional `gi_csr_set_profiling`/`gi_csr_last_profile` instrumentation reports
validation, input upload/allocation, CUDA-event elapsed device span, launch/sync
wall time, output download and total native wall time for the last successful
call. It is disabled by default. Device elapsed overlaps launch/sync wall; these
are alternative views, not additive stages. Use uninstrumented warmed calls for
primary throughput and separate profiled probes to diagnose bottlenecks.

### Resident null generation

For the measured A100 memory/runtime tradeoff and deployment guidance, see
[CUDA sampler benchmarks](CUDA_SAMPLER_BENCHMARKS.md): pooled with large batches
for Clinwulf, stale-alias as the lower-scratch option for smaller GPUs. The
report identifies the required pinned pooled version; the current build default
remains Floyd.

The optional `gi_csr_null_*` API configures year-major tested counts, resistant
totals per year and the observed rate vector. It generates and scores both
nulls entirely on the GPU, downloading only compact counters and moments:

* Classic: unbiased integer Fisher–Yates shuffles of the whole rate vector.
* Count/year: uniform sampling without replacement from each year's population
  of area labels. This induces exactly the multivariate hypergeometric law for
  fixed tested denominators and resistant totals. When resistance exceeds half
  the population, it samples the susceptible complement instead.

The integer range sampler uses multiply-high rejection, not biased modulo or
floating-point uniforms. There is no Gaussian/binomial approximation to the
hypergeometric. Floyd's algorithm selects a uniform subset of distinct population
slots, which are mapped to area labels through cumulative capacities.

Streams use cuRAND Philox4x32-10 with the master seed and subsequence
`2*absolute_permutation + null_id`. Absolute indices must be below `2^63`.
This separates the two null streams and makes replay independent of batching
and generator block size (64/128/256 threads). The RNG version, compiled cuRAND
header version/build and CUDA runtime are exposed for provenance. See
[NVIDIA's cuRAND device API](https://docs.nvidia.com/cuda/archive/12.8.2/curand/group__DEVICE.html).

The population of one year must fit int32, the complete population must not
exceed `2^53`, and each site needs a positive total denominator. Scratch is
`4 * batch * max_year_hash_capacity` bytes, in addition to fields and score arrays.
The capacity is the next power of two >=2*min(R,N-R), or zero for zero draws.
It is reused across years and batches. Allocation failure is an error, with no
approximate fallback. Hash overhead means scratch need not be smaller for dense
draws; reduced memory is not a claim of faster execution for every workload.

`gi_csr_null_fields` is a diagnostic export, optionally including raw integer
counts for every year. `gi_csr_null_simulate` keeps fields and accumulators
resident. Optional timing synchronizes diagnostic probes; leave it disabled for
primary throughput. The host-only build exposes error-returning stubs and does
not silently substitute a CPU RNG. GPU streams intentionally differ from NumPy.

### Experimental stale-alias count sampler

Configure with `-DGI_COUNT_STALE_ALIAS=ON` to replace only the count/year
generator. The default remains Floyd. A shared exact integer Walker/Vose table
proposes area i with probability c_i/N; accept with probability current_i/c_i,
then decrement current_i. Conditional on acceptance the probability is
current_i/(N-j), exactly the without-replacement law. Sampling min(R,N-R) and
complementing bounds the expected proposals per accepted draw by two.

Scratch is `4 * k * batch` bytes, reused across years, or zero when every year
needs zero draws. Read-only tables occupy another `8 * years * k` bytes. The
signed-int32 year-population limit is unchanged; table construction checks before
adding counts. Empty and full years bypass table construction and scratch access.
The kernel still assigns one thread to each permutation, with sequential draws;
it does not parallelize draws within a permutation. Reduced scratch is not a
speed guarantee. Benchmark on the intended GPU and population sizes.

RNG version is `philox4x32-10-stale-alias-v1`. Philox stream addresses and the
classic generator are unchanged, but count fields differ because RNG consumption
changes. Use new checkpoints with this version; do not mix old replay fields.
`count_alias_host` checks exact integer table weights on 2,000 randomized vectors,
invalid/range inputs, and seven enumerated hypergeometric laws. CUDA execution
also requires distribution, replay and same-field scoring acceptance checks.

Adapted from the supplied `stale-alias-null.patch` (SHA256
`39d283d61358a5146b1d24820c795e0f87504554a6ba007eebc02e79b864cb15`),
with build/model integration, signed-range checks, empty/full-year handling,
versioning and expanded tests.
