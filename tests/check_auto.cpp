// Automatic backend selection: probe sanity, choices across sizes, and agreement
// with an explicit serial host context. Build against libgistar (Metal or CUDA
// build, or a host-only build where the GPU row is NaN).
#include "gistar.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static const char* name(int b) {
    return b == GI_BACKEND_ONE ? "one thread" : b == GI_BACKEND_ALL ? "all threads" : b == GI_BACKEND_GPU ? "GPU" : "none";
}

int main() {
    GiContext* aut = gi_context_auto();
    if (!aut) { std::fprintf(stderr, "%s\n", gi_error()); return 1; }
    GiContext* ref = gi_context(1);
    assert(ref);
    double probe[GI_PROBE_VALUES];
    assert(gi_backend_probe(aut, probe));
    const char* rows[] = {"one thread ", "all threads", "GPU        "};
    const int sizes[] = {200, 2000, 20000, 200000};
    for (int b=0; b<3; ++b) {
        std::printf("%s ms at k=16/256:", rows[b]);
        for (int i=0; i<4; ++i) std::printf("  %d: %.3g/%.3g", sizes[i], probe[(b*4+i)*2]*1e3, probe[(b*4+i)*2+1]*1e3);
        std::printf("\n");
    }
    for (int b=0; b<2; ++b) for (int i=0; i<3; ++i) assert(probe[(b*4+i)*2] > 0 && probe[(b*4+i)*2+1] > 0);
    assert(!gi_set_threads(aut, 0));
    assert(!gi_backend_probe(nullptr, probe) && !gi_set_backend_probe(ref, probe));
    assert(gi_set_backend_probe(aut, probe));

    std::mt19937_64 rng(1701);
    std::uniform_real_distribution<double> u(0, 1);
    std::normal_distribution<double> g(0, .04);
    for (bool clustered : {false, true}) for (int n : {200, 3000, 30000, 300000}) {
        std::vector<double> xy(2*n), v(n), z1(n), z2(n), centers(24);
        std::vector<int> c1(n), c2(n);
        for (double& c : centers) c = u(rng);
        for (int i=0; i<n; ++i) {
            int k = int(rng() % 12);
            xy[2*i] = clustered ? centers[2*k] + g(rng) : u(rng);
            xy[2*i+1] = clustered ? centers[2*k+1] + g(rng) : u(rng);
            v[i] = double(rng() % 31)/30;
        }
        const double spacing = std::sqrt(8./n);
        GiIndex* a = gi_build_sum(aut, xy.data(), v.data(), n, spacing, 8, 1, nullptr);
        GiIndex* r = gi_build_sum(ref, xy.data(), v.data(), n, spacing, 8, 1, nullptr);
        assert(a && r && gi_last_backend(a) == -1);
        std::printf("%s n=%d:", clustered ? "clustered" : "uniform", n);
        for (double radius : {.025, .05, .12}) {
            assert(gi_score(a, radius, c1.data(), z1.data()));
            assert(gi_score(r, radius, c2.data(), z2.data()));
            assert(c1 == c2);
            double worst = 0;
            for (int i=0; i<n; ++i) worst = std::fmax(worst, std::fabs(z1[i] - z2[i]));
            assert(worst <= 1e-9);
            std::printf("  r=%g %s", radius, name(gi_last_backend(a)));
        }
        std::printf("\n");
        gi_free(a); gi_free(r);
    }
    // Excluding backends through the probe: keep only the serial host.
    double serial[GI_PROBE_VALUES], none[GI_PROBE_VALUES], bad[GI_PROBE_VALUES];
    for (int i=0; i<GI_PROBE_VALUES; ++i) {
        serial[i] = i < 8 ? probe[i] : NAN;
        none[i] = NAN;
        bad[i] = probe[i];
    }
    bad[0] = -1;
    assert(gi_set_backend_probe(aut, serial) && !gi_set_backend_probe(aut, none) && !gi_set_backend_probe(aut, bad));
    {
        int n = 50000;
        std::vector<double> xy(2*n), v(n), z(n);
        std::vector<int> c(n);
        for (double& x : xy) x = u(rng);
        for (double& x : v) x = u(rng);
        GiIndex* a = gi_build_sum(aut, xy.data(), v.data(), n, std::sqrt(8./n), 8, 1, nullptr);
        gi_close_context(aut);   // the index keeps its shared state
        assert(a && gi_score(a, .05, c.data(), z.data()) && gi_last_backend(a) == GI_BACKEND_ONE);
        gi_free(a);
    }
    gi_close_context(ref);
    std::printf("Automatic backend selection checks passed.\n");
}
