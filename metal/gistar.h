#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct GiContext GiContext;
typedef struct GiIndex GiIndex;
// host_check=0 selects the GPU backend compiled into the library (Metal/CUDA);
// 1 selects the native CPU verification backend.
GiContext *gi_context(int host_check);
void gi_close_context(GiContext *);
// CPU threads for host-backend indexes built after this call: 1 (default) is
// the serial verification path, 0 uses every hardware thread. Results are
// bitwise identical for every count; GPU backends ignore it. Returns 0 on error.
int gi_set_threads(GiContext *, int threads);
// Automatic backend selection. gi_context_auto times synthetic queries (about
// half a second) on the GPU, when present, and on the CPU at one thread and at
// every thread, over sizes 200, 2,000, 20,000 and (GPU only) 200,000 sites at
// about 16 and 256 mean neighbors. Each score then uses the backend with the
// least predicted time, interpolated from that grid; the mean neighbor count is
// estimated from bounding-box density, corrected by neighbors observed on
// earlier queries of the same index. A GPU index is built on first use.
// Indexes keep what they need after gi_close_context.
enum { GI_BACKEND_ONE = 0, GI_BACKEND_ALL = 1, GI_BACKEND_GPU = 2, GI_PROBE_VALUES = 24 };
GiContext *gi_context_auto(void);
// times[(backend*4 + size)*2 + k] in seconds; NaN where not measured.
// gi_set_backend_probe replaces the probe for later scores, e.g. with times
// cached per device, or NaN entries to exclude a backend. Automatic contexts
// only; at least one host backend must keep usable times.
int gi_backend_probe(GiContext *, double times[GI_PROBE_VALUES]);
int gi_set_backend_probe(GiContext *, const double times[GI_PROBE_VALUES]);
// Backend that served the last successful score on this index, or -1.
int gi_last_backend(GiIndex *);
const char *gi_error(void); // latest error on this thread
// xy is interleaved x,y in planar distance units. The index owns its input copy.
// Optional phases[4] receives insert, hierarchy, export, and upload seconds.
GiIndex *gi_build(GiContext *,const double *xy,const double *values,int n,
                  double cell_spacing,int workers,double *phases);
// Mode 1 takes real-valued rates; mode 2 takes exact, nonnegative integer
// observations as doubles with a common scale. Their total must fit int32.
GiIndex *gi_build_sum(GiContext *,const double *xy,const double *values,int n,
                      double cell_spacing,int workers,int mode,double *phases);
typedef struct GiScoreStats {
    uint64_t pair_checks, resumed_rows, passes;
    double traversal_seconds, correction_seconds;
} GiScoreStats;
int gi_score_profile(GiIndex *,double radius,int *counts,double *z,GiScoreStats *);
int gi_score(GiIndex *,double radius,int *counts,double *z);
void gi_free(GiIndex *);
#ifdef __cplusplus
}
#endif
