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
// the serial verification path, 0 uses the available CPU budget (affinity/Slurm/environment limits). Results are
// bitwise identical for every count; GPU backends ignore it. Returns 0 on error.
int gi_set_threads(GiContext *, int threads);
// The ordinary automatic selector calibrates one arithmetic mode on uniform and compact clusters,
// at 200/2k/20k sites (CPU) and through 200k (GPU), and four target densities
// 4/64/1024/16384 (capped at 0.75*n). Calibration cost is hardware-dependent.
// The default automatic context uses compensated FP32 (mode 1). gi_build uses
// the context mode; gi_build_sum must match it. Explicit contexts are unchanged.
// Indices retain context state after gi_close_context.
enum { GI_BACKEND_ONE=0, GI_BACKEND_ALL=1, GI_BACKEND_GPU=2, GI_PROBE_VALUES=24, GI_SELECTOR_PROBE_VALUES=48 };
// Device initialization and calibration are lazy. <=256 sites always use CPU;
// initially <=2k sites with fewer than 64 expected queries also skip probes.
// Without probes, >256 sites use the available parallel CPU budget.
// These are conservative bootstrap policy thresholds, not measured crossovers.
// Stage 1 measures
// 200/2k at k=4/64; stage 2 fills the denser cells and extends through 200k.
// Profiles are reused only in this loaded
// library/process, keyed by mode, GPU identity/runtime and CPU budget/affinity.
// No disk profiles are loaded automatically. Cache holds at most 24 profiles.
typedef struct GiCalibrationStats {
    double total_seconds, data_seconds, host_build_seconds, gpu_build_seconds;
    double query_seconds[3];
    uint64_t query_calls[3], host_indexes, gpu_indexes, skipped_density_cells;
    int stage, cache_hit;
} GiCalibrationStats;
int gi_calibrate(GiContext *, int stage); // explicit bootstrap (1) or full (2)
int gi_calibration_stats(GiContext *, GiCalibrationStats *);
void gi_clear_calibration_cache(void); // does not invalidate existing contexts
GiContext *gi_context_auto(void);
GiContext *gi_context_auto_mode(int mode); // 0 FP32, 1 compensated, 2 integer
// Explicit stream policy: no automatic synthetic calibration. Context lifetime
// covers all indexes; index hints separately describe each index's remaining use.
// Zero context hint means unknown lifetime; positive hints include the next query.
GiContext *gi_context_stream(int64_t expected_queries);
GiContext *gi_context_stream_mode(int mode, int64_t expected_queries);
int gi_set_stream_expected_queries(GiContext *, int64_t remaining_queries);
// Planning prior only, NOT a timeout. Default 0.25 s. Actual device startup is
// measured and charged to the exploration ledger; a first probe may exceed prior.
int gi_set_stream_startup_estimate(GiContext *, double seconds);
typedef struct GiStreamStats {
    uint64_t queries, serial_queries, parallel_queries, gpu_queries, exploration_queries;
    uint64_t indexes_created, gpu_initializations, allocation_resets;
    int64_t remaining_queries; // -1 unknown, 0 exhausted advisory hint
    double baseline_work_seconds, exploration_seconds, gpu_initialization_seconds, startup_estimate_seconds;
    uint64_t timing_cells;
    int gpu_available; // -1 uninitialized, 0 unavailable, 1 available
} GiStreamStats;
int gi_stream_stats(GiContext *, GiStreamStats *);
const char *gi_selector_version(void);
// times[(backend*4 + size)*4 + density], NaN when not measured. Automatic only.
// Cache BOTH tables, precision mode, selector version, device/toolkit and CPU
// allocation identity. V1 24-value caches are incompatible; never pass them here.
int gi_selector_probe(GiContext *, double times[GI_SELECTOR_PROBE_VALUES]);
int gi_set_selector_probe(GiContext *, const double times[GI_SELECTOR_PROBE_VALUES]);
// Legacy 24-value getter is safe for old binaries; legacy cache setter fails.
int gi_backend_probe(GiContext *, double times[GI_PROBE_VALUES]);
int gi_set_backend_probe(GiContext *, const double times[GI_PROBE_VALUES]);
int gi_build_probe(GiContext *, double times[4]); // conservative GPU build times
int gi_set_build_probe(GiContext *, const double times[4]);
int gi_host_build_probe(GiContext *, double times[4]);
int gi_set_host_build_probe(GiContext *, const double times[4]);
// Default is one remaining query: first-use CPU/GPU index cost counts in full.
// A caller expecting reusable queries may supply their count to amortize setup.
// Both indexes are lazy. Calibration and index preparation/copies are reported
// separately; fresh-process comparisons must include calibration costs.
int gi_set_expected_queries(GiIndex *, int64_t queries);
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

// Neighborhood sums: the layer beneath Gi*, for building variants of local
// statistics (Gi*, local Moran, local Geary, neighborhood rates, ...).
// For every site i and radius r, a query returns
//   counts[i]          = #{ j : |x_j - x_i| <= r }      (closed ball; i itself and
//                        coincident observations included, as for Gi*)
//   sums[c*n + i]      = sum over those j of payload[c*n + j]
// for each payload channel c (channel-major layout). Neighborhood membership is
// exact (FP64 cutoff checks) and identical across channels and backends.
// Precision follows `mode` as for gi_build_sum: 0 FP32, 1 compensated FP32,
// 2 exact nonnegative integers (each channel's total must fit int32). FP32
// modes sum centered values internally and return raw sums; centre large
// common offsets yourself before forming differences such as local Geary.
// Contexts of every kind work: explicit, automatic (mode must match) and
// stream. Each channel is currently a separate index and traversal, so a
// query costs about `channels` Gi* queries; the ABI does not depend on that.
enum { GI_MAX_CHANNELS = 64 };
typedef struct GiNeighborhood GiNeighborhood;
GiNeighborhood *gi_neighborhood_build(GiContext *, const double *xy, const double *payload,
                                      int n, int channels, double cell_spacing,
                                      int workers, int mode, double *phases);
int gi_neighborhood_query(GiNeighborhood *, double radius, int *counts, double *sums,
                          GiScoreStats *);
// The same counts and raw channel sums at m arbitrary points qxy (interleaved,
// same units as the sites) instead of at the sites: sums[c*m + i] for query i.
// Nothing is excluded; a point on a site counts that site. Points need not lie
// among the sites but must lie within the index extent (1e8 cells of the sites'
// centroid). Each channel's index is queried with hx_radius_query_points.
int gi_neighborhood_query_points(GiNeighborhood *, double radius, const double *qxy,
                                 int m, int *counts, double *sums, GiScoreStats *);
int gi_neighborhood_channels(GiNeighborhood *);
// Population mean and standard deviation (divisor n) of one channel.
int gi_neighborhood_moments(GiNeighborhood *, int channel, double *mean, double *sd);
int gi_neighborhood_set_expected_queries(GiNeighborhood *, int64_t queries);
int gi_neighborhood_last_backend(GiNeighborhood *);
void gi_neighborhood_free(GiNeighborhood *);
#ifdef __cplusplus
}
#endif
