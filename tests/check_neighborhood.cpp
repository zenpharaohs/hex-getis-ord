// Neighborhood-sum ABI: brute-force agreement of counts and channel sums in all
// three precision modes, Gi* reproduced from the sums, a rate channel pair,
// point queries (sites as points, random points) and argument errors. Runs on explicit host, explicit GPU (--gpu) and automatic
// contexts.
#include "gistar.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string_view>
#include <vector>

static void check(GiContext* ctx, int mode, bool clustered, std::mt19937_64& rng,
                  bool explicit_context) {
    const int n = 4000, channels = 3;
    std::uniform_real_distribution<double> u(0, 1);
    std::normal_distribution<double> g(0, .03);
    std::vector<double> xy(2*n), payload(channels*static_cast<size_t>(n));
    for (int i=0; i<n; ++i) {
        const int c = int(rng() % 9);
        xy[2*i]   = clustered ? .15 + .1*(c%3) + g(rng) : u(rng);
        xy[2*i+1] = clustered ? .15 + .1*(c/3) + g(rng) : u(rng);
        const double tested = double(1 + rng() % 40), resistant = double(rng() % (int(tested) + 1));
        // Channel 0: a rate-like real value (or resistant count in integer mode),
        // channel 1: its square (or tested count), channel 2: a large-offset value.
        if (mode == 2) {
            payload[i] = resistant; payload[n+i] = tested; payload[2*n+i] = double(rng() % 1000);
        } else {
            const double x = resistant/tested;
            payload[i] = x; payload[n+i] = x*x; payload[2*n+i] = 1e4 + 3*x;
        }
    }
    GiNeighborhood* h = gi_neighborhood_build(ctx, xy.data(), payload.data(), n, channels,
                                              std::sqrt(8./n), 4, mode, nullptr);
    if (!h) { std::fprintf(stderr, "%s\n", gi_error()); std::exit(1); }
    assert(gi_neighborhood_channels(h) == channels);
    double mean, sd;
    assert(gi_neighborhood_moments(h, 0, &mean, &sd) && !gi_neighborhood_moments(h, channels, &mean, &sd));
    std::vector<int> counts(n);
    std::vector<double> sums(channels*static_cast<size_t>(n));
    double worst = 0;
    for (double radius : {0., .02, .07}) {
        assert(gi_neighborhood_query(h, radius, counts.data(), sums.data(), nullptr));
        for (int i=0; i<n; i += 7) {
            int k = 0; double s[channels] = {0, 0, 0};
            for (int j=0; j<n; ++j) {
                const double dx = xy[2*i]-xy[2*j], dy = xy[2*i+1]-xy[2*j+1];
                if (dx*dx + dy*dy <= radius*radius) {
                    ++k;
                    for (int c=0; c<channels; ++c) s[c] += payload[c*n+j];
                }
            }
            assert(counts[i] == k);
            for (int c=0; c<channels; ++c) {
                const double err = std::fabs(sums[c*n+i] - s[c]), scale = std::fmax(1., std::fabs(s[c]));
                if (mode == 2) assert(err == 0);
                else worst = std::fmax(worst, err/scale);
            }
        }
    }
    // Point queries: sites as points reproduce the site query; random points
    // (inside and around the sites) match brute force.
    {
        const double radius = .04;
        std::vector<int> c0(n), cp(n);
        std::vector<double> s0(channels*static_cast<size_t>(n)), sp(s0.size());
        assert(gi_neighborhood_query(h, radius, c0.data(), s0.data(), nullptr));
        GiScoreStats st{};
        assert(gi_neighborhood_query_points(h, radius, xy.data(), n, cp.data(), sp.data(), &st));
        assert(c0 == cp && st.passes >= 1);
        for (size_t k=0; k<s0.size(); ++k) {
            const double err = std::fabs(s0[k]-sp[k])/std::fmax(1., std::fabs(s0[k]));
            if (mode == 2 || explicit_context) assert(err == 0);
            else assert(err < (mode == 1 ? 1e-10 : 1e-4));
        }
        const int m = 1500;
        std::vector<double> q(2*m);
        for (double& v : q) v = 1.4*u(rng) - .2;
        std::vector<int> cq(m);
        std::vector<double> sq(channels*static_cast<size_t>(m));
        assert(gi_neighborhood_query_points(h, radius, q.data(), m, cq.data(), sq.data(), nullptr));
        for (int i=0; i<m; ++i) {
            int k = 0; double s[channels] = {0, 0, 0};
            for (int j=0; j<n; ++j) {
                const double dx = q[2*i]-xy[2*j], dy = q[2*i+1]-xy[2*j+1];
                if (dx*dx + dy*dy <= radius*radius) {
                    ++k;
                    for (int c=0; c<channels; ++c) s[c] += payload[c*n+j];
                }
            }
            assert(cq[i] == k);
            for (int c=0; c<channels; ++c) {
                const double err = std::fabs(sq[c*m+i] - s[c]), scale = std::fmax(1., std::fabs(s[c]));
                if (mode == 2) assert(err == 0);
                else worst = std::fmax(worst, err/scale);
            }
        }
        assert(gi_neighborhood_query_points(h, radius, nullptr, 0, nullptr, nullptr, nullptr));
        double far[2] = {1e12, 0};
        assert(!gi_neighborhood_query_points(h, radius, far, 1, cq.data(), sq.data(), nullptr));
        assert(!gi_neighborhood_query_points(h, -1., q.data(), 1, cq.data(), sq.data(), nullptr));
    }
    // Plain FP32 loses low-order bits; compensated must be near double precision.
    assert(mode != 1 || worst < 1e-10);
    assert(mode != 0 || worst < 1e-4);
    // Gi* from the sums equals gi_score on an index of channel 0.
    GiIndex* gi = gi_build_sum(ctx, xy.data(), payload.data(), n, std::sqrt(8./n), 4, mode, nullptr);
    assert(gi);
    std::vector<int> c2(n); std::vector<double> z(n);
    const double r = .05;
    assert(gi_neighborhood_query(h, r, counts.data(), sums.data(), nullptr) && gi_score(gi, r, c2.data(), z.data()));
    assert(counts == c2 && gi_neighborhood_moments(h, 0, &mean, &sd));
    for (int i=0; i<n; ++i) {
        const double k = counts[i], zz = (sums[i] - k*mean)/(sd*std::sqrt(k*(n-k)/(n-1)));
        assert(std::isnan(z[i]) ? std::isnan(zz) : std::fabs(zz - z[i]) < 1e-8);
    }
    gi_free(gi);
    std::printf("  mode %d %s: counts exact, worst relative sum error %.2e, backend %d\n",
                mode, clustered ? "clustered" : "uniform", worst, gi_neighborhood_last_backend(h));
    gi_neighborhood_free(h);
}

int main(int argc, char** argv) {
    const bool gpu = argc == 2 && std::string_view(argv[1]) == "--gpu";
    std::mt19937_64 rng(20261213);
    double xy[] = {0,0, 1,0}, v[] = {1,2};
    GiContext* host = gi_context(1);
    assert(host && !gi_neighborhood_build(host, xy, v, 2, 0, 1., 1, 1, nullptr)
           && !gi_neighborhood_build(host, xy, v, 1, 1, 1., 1, 1, nullptr)
           && !gi_neighborhood_build(nullptr, xy, v, 2, 1, 1., 1, 1, nullptr)
           && !gi_neighborhood_query(nullptr, 1., nullptr, nullptr, nullptr)
           && gi_neighborhood_last_backend(nullptr) == -1);
    GiContext* contexts[] = {host, gpu ? gi_context(0) : nullptr};
    for (GiContext* ctx : contexts) {
        if (!ctx) continue;
        std::printf("%s context\n", ctx == host ? "host" : "GPU");
        for (int mode : {0, 1, 2}) for (bool clustered : {false, true}) check(ctx, mode, clustered, rng, true);
    }
    for (int mode : {1, 2}) {
        GiContext* aut = gi_context_auto_mode(mode);
        assert(aut);
        std::printf("automatic context\n");
        for (bool clustered : {false, true}) check(aut, mode, clustered, rng, false);
        gi_close_context(aut);
    }
    for (GiContext* ctx : contexts) if (ctx) gi_close_context(ctx);
    std::printf("Neighborhood ABI checks passed.\n");
}
