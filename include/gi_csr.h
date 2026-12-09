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
#ifdef __cplusplus
}
#endif
