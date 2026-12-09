#pragma once
#include <stdint.h>
#ifdef _WIN32
#define GI_CSR_API __declspec(dllexport)
#else
#define GI_CSR_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef struct GiCsr GiCsr;
GI_CSR_API int gi_csr_abi(void);
GI_CSR_API const char *gi_csr_error(void);
GI_CSR_API const char *gi_csr_backend(void);
// JSON describing the current CUDA device, compiler, driver and runtime.
// Returns NULL on runtime failure; host-only builds return a host descriptor.
GI_CSR_API const char *gi_csr_runtime_info(void);
// Binary CSR rows, strictly increasing indices, including any desired self
// weight. Geometry is supplied by the caller: no distance graph is substituted.
// The context owns its arrays. Use one context per host thread/process.
GI_CSR_API GiCsr *gi_csr_create(int64_t sites, int64_t rows,
    const int64_t *indptr, const int64_t *indices);
GI_CSR_API void gi_csr_free(GiCsr *);
// Optional benchmark instrumentation; disabled by default. Last successful
// accumulation: validation, input upload/allocation, GPU elapsed (CUDA events),
// launch/sync wall, output download, total native wall seconds. Host-only builds
// report zero GPU elapsed and put host scoring in launch/sync wall.
GI_CSR_API int gi_csr_set_profiling(GiCsr *, int enabled);
GI_CSR_API int gi_csr_last_profile(GiCsr *, double *seconds6);
// Row-major FP64 fields [samples,sites]. Add inclusive tail counts to int64
// arrays and, if moments != 0, add sum(z),sum(z*z) to FP64 arrays, all [rows].
// Undefined/near-zero denominators produce zero (permutation scoring contract).
// Tails use observed +/- 1e-12; this is distinct from analytic radius NaNs.
GI_CSR_API int gi_csr_accumulate(GiCsr *, int64_t samples, const double *fields,
    const double *observed, int64_t *ge, int64_t *le,
    double *sum, double *sq, int moments);
// GPU null generator v2 (Floyd count slots). Counts are year-major [years,sites]. Each year has
// population <= INT32_MAX; total population <= 2^53; each site's denominator
// must be positive. rates[sites] is the observed classic-null rate vector.
GI_CSR_API const char *gi_csr_null_rng_version(void);
GI_CSR_API int gi_csr_null_model(GiCsr *, int64_t years, const int64_t *counts,
    const int64_t *year_resistant, const double *rates);
GI_CSR_API int gi_csr_null_threads(GiCsr *, int threads); // 64,128,256
// Peak selected-slot hash capacity per permutation, reused across years.
// Zero for all-zero/full draws; -1 when no null model is configured.
GI_CSR_API int64_t gi_csr_null_scratch_slots(GiCsr *);
// Debug/validation export. method 0=classic, 1=count/year. The optional raw
// year_counts[samples,years,sites] is permitted only for method 1.
// Streams use Philox(seed,subsequence=2*absolute_permutation+method,offset=0).
// first+samples <= 2^63. Changing batch size/launch geometry preserves fields.
GI_CSR_API int gi_csr_null_fields(GiCsr *, uint64_t seed, uint64_t first,
    int64_t samples, int method, double *fields, int64_t *year_counts);
// Resident generate+score path. ge/le[2,rows] and sum/sq[rows] are updated.
// No generated fields leave the GPU. Batch size bounds scratch storage only.
// Optional timings[5]: input/setup wall, generation device span, scoring device
// span, output wall, total wall. Instrumentation synchronizes each method;
// leave NULL for normal throughput and run a separate diagnostic probe.
GI_CSR_API int gi_csr_null_simulate(GiCsr *, uint64_t seed, uint64_t first,
    int64_t samples, int64_t batch, const double *observed, int64_t *ge,
    int64_t *le, double *sum, double *sq, double *timings);
// Last successful instrumented null simulation, CUDA-event seconds:
// classic generation, count generation, classic scoring, count scoring.
// Returns 0 when unavailable; existing timings[5] ABI is unchanged.
GI_CSR_API int gi_csr_null_last_profile(GiCsr *, double *seconds4);
#ifdef __cplusplus
}
#endif
