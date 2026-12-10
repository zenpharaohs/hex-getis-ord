#include "count_alias.h"
#include <vector>

int count_alias_build(const int64_t *c, int32_t k, uint32_t *thr, int32_t *alias) {
    if(k < 1 || !c || !thr || !alias) return -1;
    int64_t n = 0;
    for(int32_t i = 0; i < k; ++i) {
        if(c[i] < 0) return -1;
        if(c[i] > int64_t(INT32_MAX) - n) return -1;
        n += c[i];
    }
    if(n < 1) return -1;
    // Both k and total population fit int32; scaled weights fit int64.
    std::vector<int64_t> w(k);
    std::vector<int32_t> small, large;
    for(int32_t i = 0; i < k; ++i) {
        w[i] = int64_t(k) * c[i];
        (w[i] < n ? small : large).push_back(i);
    }
    while(!small.empty() && !large.empty()) {
        int32_t s = small.back(); small.pop_back();
        int32_t l = large.back();
        thr[s] = uint32_t(w[s]); alias[s] = l;
        w[l] -= n - w[s];
        if(w[l] < n) { large.pop_back(); small.push_back(l); }
    }
    // Integer weights: every leftover column is exactly full.
    for(int32_t i : large) { if(w[i] != n) return -1; thr[i] = uint32_t(n); alias[i] = i; }
    for(int32_t i : small) { if(w[i] != n) return -1; thr[i] = uint32_t(n); alias[i] = i; }
    return 0;
}
