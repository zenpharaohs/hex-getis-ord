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
