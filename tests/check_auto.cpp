// Automatic backend selection: probe sanity, choices across sizes, and agreement
// with an explicit serial host context. Build against libgistar (Metal or CUDA
// build, or a host-only build where the GPU row is NaN).
#include "gistar.h"
#include "thread_budget.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <random>
#include <vector>

static const char* name(int b) {
    return b == GI_BACKEND_ONE ? "one thread" : b == GI_BACKEND_ALL ? "all threads" : b == GI_BACKEND_GPU ? "GPU" : "none";
}

int main() {
    gi_clear_calibration_cache();
    GiContext* aut = gi_context_auto();
    if (!aut) { std::fprintf(stderr, "%s\n", gi_error()); return 1; }
    GiCalibrationStats fresh{};
    assert(gi_calibration_stats(aut,&fresh) && fresh.stage==0 && fresh.total_seconds==0);
    { // Tiny workloads pay no synthetic calibration, even with a reuse hint.
        double xy[]={0,0,1,0,0,1,1,1},v[]={1,2,4,8},z[4]; int counts[4];
        auto *a=gi_build(aut,xy,v,4,1,1,nullptr); assert(a);
        assert(gi_set_expected_queries(a,1000000));
        assert(gi_score(a,.1,counts,z) && gi_last_backend(a)==GI_BACKEND_ONE);
        assert(gi_calibration_stats(aut,&fresh) && fresh.stage==0 && fresh.query_calls[0]==0);
        gi_free(a);
    }
    { // A few 2k queries also avoid paying for device initialization/probes.
        std::vector<double> xy(4000),v(2000,1),z(2000); std::vector<int> c(2000);
        for(int i=0;i<2000;++i) { xy[2*i]=i%50; xy[2*i+1]=i/50; v[i]=i%31; }
        auto *a=gi_build(aut,xy.data(),v.data(),2000,1,1,nullptr); assert(a);
        assert(gi_set_expected_queries(a,6) && gi_score(a,.1,c.data(),z.data()));
        assert(gi_last_backend(a)==(hx_host_threads(0)>1 ? GI_BACKEND_ALL : GI_BACKEND_ONE));
        assert(gi_calibration_stats(aut,&fresh) && fresh.stage==0 && fresh.query_calls[0]==0);
        gi_free(a);
    }
    assert(!gi_calibrate(aut,0) && !gi_calibrate(aut,3));
    assert(gi_calibrate(aut,1));
    assert(gi_calibration_stats(aut,&fresh) && fresh.stage==1);
    assert(fresh.host_indexes==4 && fresh.skipped_density_cells==0);
    assert(fresh.query_calls[0]==32 && fresh.query_calls[1]==32);
    auto *cached=gi_context_auto(); assert(cached);
    GiCalibrationStats hit{};
    assert(gi_calibration_stats(cached,&hit) && hit.stage==0 && !hit.cache_hit);
    assert(gi_calibrate(cached,1));
    assert(gi_calibration_stats(cached,&hit) && hit.stage==1 && hit.cache_hit && hit.total_seconds==0);
    double before[48],after[48];
    assert(gi_selector_probe(aut,before) && gi_selector_probe(cached,after));
    for(int i=0;i<48;++i) assert(before[i]==after[i] || (std::isnan(before[i]) && std::isnan(after[i])));
    gi_close_context(cached);
    { // CPU allocation changes must not reuse timings from the original budget.
        const char *old=std::getenv("HX_RADIUS_MAX_THREADS");
        std::string saved=old ? old : "";
#ifdef _WIN32
        _putenv_s("HX_RADIUS_MAX_THREADS","1");
#else
        setenv("HX_RADIUS_MAX_THREADS","1",1);
#endif
        auto *limited=gi_context_auto(); assert(limited);
        assert(gi_calibrate(limited,1) && gi_calibration_stats(limited,&hit));
        // A pre-existing single-thread allocation has the same effective key.
        if(fresh.query_calls[1] && !saved.empty() && saved!="1") assert(!hit.cache_hit);
        gi_close_context(limited);
#ifdef _WIN32
        _putenv_s("HX_RADIUS_MAX_THREADS",saved.c_str());
#else
        if(old) setenv("HX_RADIUS_MAX_THREADS",saved.c_str(),1); else unsetenv("HX_RADIUS_MAX_THREADS");
#endif
    }

    auto *other_mode=gi_context_auto_mode(2); assert(other_mode);
    assert(gi_calibration_stats(other_mode,&hit) && hit.stage==0 && !hit.cache_hit);
    gi_close_context(other_mode);
    assert(gi_calibrate(aut,2));
    assert(gi_calibration_stats(aut,&fresh) && fresh.stage==2 && fresh.host_indexes==10);
    GiContext* ref = gi_context(1);
    assert(ref);
    double probe[GI_SELECTOR_PROBE_VALUES];
    assert(gi_selector_probe(aut, probe));
    const char* rows[] = {"one thread ", "all threads", "GPU        "};
    const int sizes[] = {200, 2000, 20000, 200000};
    for (int b=0; b<3; ++b) {
        std::printf("%s ms at four target densities:", rows[b]);
        for (int i=0; i<4; ++i) for(int k=0;k<4;++k) std::printf("  %d/k%d: %.3g", sizes[i],k,probe[(b*4+i)*4+k]*1e3);
        std::printf("\n");
    }
    for (int b=0; b<2; ++b) for (int i=0; i<3; ++i) assert(probe[(b*4+i)*4] > 0 && probe[(b*4+i)*4+1] > 0);
    assert(!gi_set_threads(aut, 0));
    assert(!gi_selector_probe(nullptr, probe) && !gi_set_selector_probe(ref, probe));
    assert(gi_set_selector_probe(aut, probe));
    double legacy[25]; legacy[24]=12345;
    assert(gi_backend_probe(aut,legacy) && legacy[24]==12345);
    assert(!gi_set_backend_probe(aut,legacy));
    double build[4]; assert(gi_build_probe(aut,build));
    assert(gi_set_build_probe(aut,build));
    assert(!gi_context_auto_mode(-1));
    { // Deterministic injected probe exercises cold build cost, not noisy timings.
        double t[GI_SELECTOR_PROBE_VALUES];
        for(int i=0;i<GI_SELECTOR_PROBE_VALUES;++i) t[i]=i<32 ? 1. : .1;
        double expensive[4]={100,100,100,100};
        if(std::isfinite(probe[32])) {
            assert(gi_set_selector_probe(aut,t) && gi_set_build_probe(aut,expensive));
            double xy[]={0,0,1,0,0,1,1,1},v[]={1,2,4,8},z[4]; int c[4];
            auto *a=gi_build_sum(aut,xy,v,4,1,1,1,nullptr); assert(a);
            assert(!gi_set_expected_queries(a,0));
            assert(gi_score(a,.1,c,z) && gi_last_backend(a)!=GI_BACKEND_GPU);
            assert(gi_set_expected_queries(a,10000));
            assert(gi_score(a,.1,c,z) && gi_last_backend(a)==GI_BACKEND_GPU);
            gi_free(a);
        }
        assert(gi_set_selector_probe(aut,probe) && gi_set_build_probe(aut,build));
    }


    std::mt19937_64 rng(1701);
    std::uniform_real_distribution<double> u(0, 1);
    std::normal_distribution<double> g(0, .04);
    for (bool clustered : {false, true}) for (int n : {200, 3000, 30000}) {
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
    double serial[GI_SELECTOR_PROBE_VALUES], none[GI_SELECTOR_PROBE_VALUES], bad[GI_SELECTOR_PROBE_VALUES];
    for (int i=0; i<GI_SELECTOR_PROBE_VALUES; ++i) {
        serial[i] = i < 16 ? probe[i] : NAN;
        none[i] = NAN;
        bad[i] = probe[i];
    }
    bad[0] = -1;
    assert(gi_set_selector_probe(aut, serial) && !gi_set_selector_probe(aut, none) && !gi_set_selector_probe(aut, bad));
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
    for(int mode:{0,2}) {
        auto *ctx=gi_context_auto_mode(mode); assert(ctx);
        double xy[]={0,0,1,0,0,1,1,1},v[]={1,2,4,8},z[4]; int c[4];
        assert(!gi_build_sum(ctx,xy,v,4,1,1,1,nullptr));
        auto *idx=gi_build(ctx,xy,v,4,1,1,nullptr); assert(idx);
        assert(gi_score(idx,.1,c,z)); gi_free(idx); gi_close_context(ctx);
    }
    gi_close_context(ref);
    std::printf("Automatic backend selection checks passed.\n");
}
