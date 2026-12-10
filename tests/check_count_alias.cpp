// Exactness checks for the stale-alias count sampler (host).
// 1. Alias table reproduces c[i]/n exactly (integer bookkeeping).
// 2. Joint law of the removed counts equals the multivariate hypergeometric
//    pmf (chi-square on full enumeration of small cases, incl. zero-count areas).
// 3. Mean proposals per draw stays <= 2 when draws <= n/2.
#include "../cuda/count_alias.h"
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <vector>

struct Below {
    std::mt19937_64 g;
    uint32_t operator()(uint32_t b) { return uint32_t(std::uniform_int_distribution<uint64_t>(0, b - 1)(g)); }
};

static double lchoose(int64_t n, int64_t r) { return std::lgamma(n + 1.) - std::lgamma(r + 1.) - std::lgamma(n - r + 1.); }

static bool table_exact(const std::vector<int64_t> &c) {
    int32_t k = int32_t(c.size()); int64_t n = 0; for(auto x : c) n += x;
    std::vector<uint32_t> thr(k); std::vector<int32_t> al(k);
    if(count_alias_build(c.data(), k, thr.data(), al.data())) return false;
    std::vector<int64_t> mass(k, 0);
    for(int32_t u = 0; u < k; ++u) { mass[u] += thr[u]; mass[al[u]] += n - thr[u]; }
    for(int32_t i = 0; i < k; ++i) if(mass[i] != int64_t(k) * c[i]) return false;
    return true;
}

static void enumerate(const std::vector<int64_t> &c, size_t i, int64_t left, std::vector<int64_t> &x,
                      std::vector<std::vector<int64_t>> &out) {
    if(i + 1 == c.size()) { if(left <= c[i]) { x[i] = left; out.push_back(x); } return; }
    for(int64_t v = 0; v <= std::min(left, c[i]); ++v) { x[i] = v; enumerate(c, i + 1, left - v, x, out); }
}

static bool law_exact(const std::vector<int64_t> &c, int64_t draws, int64_t reps, uint64_t seed) {
    int32_t k = int32_t(c.size()); int64_t n = 0; for(auto x : c) n += x;
    std::vector<uint32_t> thr(k); std::vector<int32_t> al(k);
    count_alias_build(c.data(), k, thr.data(), al.data());
    Below rng{std::mt19937_64(seed)};
    std::map<std::vector<int64_t>, int64_t> hist;
    uint64_t proposals = 0;
    std::vector<int32_t> cur(k);
    for(int64_t s = 0; s < reps; ++s) {
        for(int32_t i = 0; i < k; ++i) cur[i] = int32_t(c[i]);
        std::vector<int64_t> x(k, 0);
        for(int64_t j = 0; j < draws; ++j)
            ++x[count_alias_draw(rng, thr.data(), al.data(), k, uint32_t(n), c.data(), cur.data(), 1, &proposals)];
        ++hist[x];
    }
    std::vector<std::vector<int64_t>> support; std::vector<int64_t> x(k);
    enumerate(c, 0, draws, x, support);
    double chi2 = 0, lt = lchoose(n, draws); int64_t seen = 0;
    std::vector<std::pair<double,double>> bins;
    double rare_e=0,rare_o=0;
    for(auto &v : support) {
        double lp = -lt; for(int32_t i = 0; i < k; ++i) lp += lchoose(c[i], v[i]);
        double e = reps * std::exp(lp); int64_t o = hist.count(v) ? hist[v] : 0; seen += o;
        if(e>=5) bins.emplace_back(double(o),e);
        else { rare_e+=e; rare_o+=double(o);
            if(rare_e>=5) { bins.emplace_back(rare_o,rare_e); rare_o=rare_e=0; } }
    }
    if(rare_e>0) { if(bins.empty()) return false; bins.back().first+=rare_o; bins.back().second+=rare_e; }
    for(auto bin:bins) chi2+=(bin.first-bin.second)*(bin.first-bin.second)/bin.second;
    bool off_support = seen != reps;
    double dof = double(bins.size() - 1);
    if(dof < 1) dof = 1; // one-cell support: chi2 is 0 by construction
    // Wilson-Hilferty upper 1e-4 quantile of chi-square(dof).
    double z = 3.719, q = dof * std::pow(1 - 2 / (9 * dof) + z * std::sqrt(2 / (9 * dof)), 3);
    double ppd = double(proposals) / double(reps * draws);
    std::printf("c=[");
    for(int32_t i = 0; i < k; ++i) std::printf("%s%lld", i ? "," : "", (long long)c[i]);
    std::printf("] n=%lld draws=%lld cells=%zu chi2=%.1f crit=%.1f proposals/draw=%.3f%s\n",
        (long long)n, (long long)draws, support.size(), chi2, q, ppd, off_support ? " OFF-SUPPORT" : "");
    // Expected proposals per draw: (1/d) sum_{j<d} n/(n-j) (geometric trials).
    double want = 0; for(int64_t j = 0; j < draws; ++j) want += double(n) / double(n - j); want /= double(draws);
    std::printf("    expected proposals/draw=%.3f\n", want);
    return !off_support && chi2 < q && std::fabs(ppd - want) < 0.01 && want <= 2.0;
}

int main() {
    int fail = 0;
    // Explicit range/overflow boundaries. Current counts use signed int32.
    uint32_t threshold[2]; int32_t alias[2];
    for(auto c:std::vector<std::vector<int64_t>>{{INT64_MAX,1},{INT32_MAX,1},{-1,2},{0,0}})
        if(count_alias_build(c.data(),2,threshold,alias)!=-1) ++fail;
    int64_t largest=INT32_MAX;
    if(count_alias_build(&largest,1,threshold,alias)!=0 || threshold[0]!=uint32_t(largest)) ++fail;
    std::mt19937_64 g(7);
    for(int t = 0; t < 2000; ++t) {
        int32_t k = 1 + int32_t(g() % 40); std::vector<int64_t> c(k);
        int64_t n = 0;
        for(auto &x : c) { x = int64_t(g() % 6 == 0 ? 0 : g() % 1000); n += x; }
        if(!n) c[0] = n = 1;
        if(!table_exact(c)) { std::printf("alias table inexact (trial %d)\n", t); ++fail; }
    }
    std::printf("alias tables exact on 2000 random count vectors: %s\n", fail ? "NO" : "yes");
    struct Case { std::vector<int64_t> c; int64_t draws; };
    std::vector<Case> cases = {
        {{2, 3, 1}, 3}, {{5, 0, 4, 1}, 5}, {{1, 1, 1, 1, 1, 1, 1, 1}, 4},
        {{12, 1, 7, 0, 3}, 11}, {{30, 2, 2}, 17}, {{6, 6, 6, 6}, 12}, {{40}, 20},
    };
    uint64_t seed = 11;
    for(auto &cs : cases) if(!law_exact(cs.c, cs.draws, 400000, seed++)) ++fail;
    std::printf(fail ? "FAILED: %d\n" : "all checks passed\n", fail);
    return fail != 0;
}
