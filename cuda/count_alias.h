// Exact count/year null by stale-alias rejection.
//
// One year has k areas with tested counts c[i] (population n = sum c) and
// draws = min(r, n-r) slots to remove without replacement. The pooled sampler
// keeps n labels per permutation. Here every permutation shares one read-only
// alias table built from the INITIAL counts, and keeps only its current counts
// cur[i] <= c[i] (k integers).
//
//   propose area i with probability c[i]/n      (exact integer alias table)
//   draw a uniform slot a in [0, c[i])          (slot within area i)
//   accept iff a < cur[i]                       (slot not yet removed)
//
// This is a uniform proposal over the original n slots, rejected when the slot
// was already drawn (slots within an area are exchangeable, so the first cur[i]
// stand for the remaining ones). An accepted draw is uniform over the remaining
// slots, so the composite law is exactly the multivariate hypergeometric.
// Since draws <= n/2, acceptance is >= 1/2 at every step and the expected
// number of proposals per draw is <= 2.
#pragma once
#include <stdint.h>
#ifndef GI_HD
#if defined(__CUDACC__)
#define GI_HD __host__ __device__
#else
#define GI_HD
#endif
#endif

// Exact integer Walker/Vose table: weight of area i is k*c[i], every column
// has capacity n. Column u keeps area u for v < thr[u] (v uniform in [0,n)),
// otherwise yields alias[u]. Requires 1 <= n <= INT32_MAX and k >= 1.
// Returns 0 on success, -1 on invalid input. Host only.
int count_alias_build(const int64_t *c, int32_t k, uint32_t *thr, int32_t *alias);

// Generic over the bounded-integer generator: below(bound) returns a uniform
// integer in [0, bound) for bound >= 1 (Lemire rejection on device).
// cur is the permutation's current-count array with element stride `stride`
// (slot-major layout on device for coalescing). Returns the area drawn and
// decrements its current count. *proposals is incremented per proposal.
template<class Below>
GI_HD inline int32_t count_alias_draw(Below &below, const uint32_t *thr,
    const int32_t *alias, int32_t k, uint32_t n, const int64_t *c,
    int32_t *cur, int64_t stride, uint64_t *proposals) {
    for(;;) {
        uint32_t u = below(uint32_t(k));
        uint32_t v = below(n);
        int32_t i = v < thr[u] ? int32_t(u) : alias[u];
        if(proposals) ++*proposals;
        uint32_t a = below(uint32_t(c[i]));
        int32_t &left = cur[int64_t(i) * stride];
        if(int64_t(a) < int64_t(left)) { --left; return i; }
    }
}
