// Stale-alias variant of generate_count (include after nulls.inc's helpers).
// Same Philox stream address (subsequence 2*absolute_permutation+1), same output layout and
// complement rule; only the without-replacement mechanism differs, so the RNG
// version string must change ("philox4x32-10-stale-alias-v1").
//
// Device inputs, built once in gi_csr_null_model:
//   thr[years*k], alias[years*k]  count_alias_build() on each year's counts
//   counts[years*k] (int64), populations[years], resistant[years]
// Scratch: cur[k*samples] int32, slot-major (column s owned by thread s),
// i.e. 4*k*batch bytes instead of the pool's 4*max_population*batch.
#include "count_alias.h"

struct PhiloxBelow {
    curandStatePhilox4_32_10_t *rng;
    __device__ uint32_t operator()(uint32_t bound) { return uniform_below(*rng, bound); }
};

__global__ void generate_count_alias(double *out, int32_t *cur, const int64_t *counts,
    const int32_t *populations, const int32_t *resistant, const uint32_t *thr,
    const int32_t *alias, const double *denominators, int64_t years, int64_t k,
    int64_t samples, uint64_t seed, uint64_t first, int64_t *raw) {
    int64_t s = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if(s >= samples) return;
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, 2 * (first + uint64_t(s)) + 1, 0, &rng);
    PhiloxBelow below{&rng};
    double *v = out + s * k;
    int32_t *mine = cur;                           // stride = samples
    for(int64_t i = 0; i < k; ++i) v[i] = 0;
    for(int64_t y = 0; y < years; ++y) {
        int32_t n = populations[y], r = resistant[y];
        bool complement = r > n / 2;
        int32_t draws = complement ? n - r : r;
        const int64_t *c = counts + y * k;
        for(int64_t i = 0; i < k; ++i) {
            int64_t base = complement ? c[i] : 0;
            v[i] += double(base);
            if(raw) raw[(s * years + y) * k + i] = base;
            if(draws) cur[i * samples + s] = int32_t(c[i]); // O(k), not O(n)
        }
        int delta = complement ? -1 : 1;
        if(draws) mine = cur + s;
        for(int32_t j = 0; j < draws; ++j) {
            int32_t area = count_alias_draw(below, thr + y * k, alias + y * k, int32_t(k),
                uint32_t(n), c, mine, samples, (uint64_t *)nullptr);
            v[area] += delta;
            if(raw) raw[(s * years + y) * k + area] += delta;
        }
    }
    for(int64_t i = 0; i < k; ++i) v[i] /= denominators[i];
}
