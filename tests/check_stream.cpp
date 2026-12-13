#include "gistar.h"
#include "thread_budget.h"
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc,char**) {
    assert(!gi_context_stream_mode(-1,1) && !gi_context_stream(-1));
    auto *ctx=gi_context_stream(64), *ref=gi_context(1); assert(ctx && ref);
    assert(!gi_set_stream_expected_queries(ref,1));
    assert(!gi_set_stream_startup_estimate(ctx,-1) && !gi_set_stream_startup_estimate(ctx,NAN));
    // Avoid GPU startup in this host/allocation diagnostic test.
    assert(gi_set_stream_startup_estimate(ctx,1000));
    assert(!gi_calibrate(ctx,1));
    GiStreamStats stats{};
    for(int epoch=0;epoch<3;++epoch) {
        int n=2000; std::vector<double> xy(2*n),v(n),z(n),expected(n);
        std::vector<int> counts(n),expected_counts(n);
        for(int i=0;i<n;++i) { xy[2*i]=(i%50)+.01*epoch; xy[2*i+1]=i/50; v[i]=(i+epoch)%31; }
        auto *a=gi_build(ctx,xy.data(),v.data(),n,1,4,nullptr);
        auto *b=gi_build_sum(ref,xy.data(),v.data(),n,1,4,1,nullptr); assert(a && b);
        for(double radius:{.1,1.1}) {
            assert(gi_score(a,radius,counts.data(),z.data()) && gi_score(b,radius,expected_counts.data(),expected.data()));
            assert(counts==expected_counts);
            assert(gi_last_backend(a)==(hx_host_threads(0)>1 ? GI_BACKEND_ALL : GI_BACKEND_ONE));
            for(int i=0;i<n;++i) assert(std::abs(z[i]-expected[i])<1e-9);
        }
        gi_free(a); gi_free(b);
    }
    assert(gi_stream_stats(ctx,&stats) && stats.queries==6 && stats.indexes_created==3);
    assert(stats.remaining_queries==58 && stats.gpu_initializations==0 && stats.exploration_queries==0);
    {
        auto *short_stream=gi_context_stream(0); assert(short_stream);
        assert(gi_set_stream_startup_estimate(short_stream,0));
        int n=2000; std::vector<double> xy(2*n),v(n),z(n),expected(n);
        std::vector<int> counts(n),expected_counts(n);
        for(int i=0;i<n;++i) { xy[2*i]=i%50; xy[2*i+1]=i/50; v[i]=i%31; }
        auto *a=gi_build(short_stream,xy.data(),v.data(),n,1,4,nullptr);
        auto *b=gi_build_sum(ref,xy.data(),v.data(),n,1,4,1,nullptr); assert(a && b);
        assert(gi_score(b,1.1,expected_counts.data(),expected.data()));
        for(int q=0;q<64;++q) {
            assert(gi_score(a,1.1,counts.data(),z.data()) && counts==expected_counts);
            for(int i=0;i<n;++i) assert(std::abs(z[i]-expected[i])<1e-9);
        }
        GiStreamStats short_stats{}; assert(gi_stream_stats(short_stream,&short_stats));
        assert(short_stats.queries==64 && short_stats.gpu_initializations==0 && short_stats.gpu_queries==0);
        gi_free(a); gi_free(b); gi_close_context(short_stream);
    }
    // A changed CPU allocation invalidates timings, retaining context diagnostics.
    const char *old=std::getenv("HX_RADIUS_MAX_THREADS"); std::string saved=old ? old : "";
    int original=hx_host_threads(0);
#ifdef _WIN32
    _putenv_s("HX_RADIUS_MAX_THREADS","1");
#else
    setenv("HX_RADIUS_MAX_THREADS","1",1);
#endif
    double xy[]={0,0,1,0,0,1,1,1},v[]={1,2,3,4},z[4]; int counts[4];
    auto *a=gi_build(ctx,xy,v,4,1,1,nullptr); assert(a && gi_score(a,.1,counts,z));
    assert(gi_last_backend(a)==GI_BACKEND_ONE && gi_stream_stats(ctx,&stats));
    if(original>1) assert(stats.allocation_resets==1);
    assert(gi_set_stream_expected_queries(ctx,0) && gi_stream_stats(ctx,&stats) && stats.remaining_queries==-1);
    gi_close_context(ctx); // index owns the stream state
    assert(gi_score(a,.1,counts,z)); gi_free(a); gi_close_context(ref);
#ifdef _WIN32
    _putenv_s("HX_RADIUS_MAX_THREADS",saved.c_str());
#else
    if(old) setenv("HX_RADIUS_MAX_THREADS",saved.c_str(),1); else unsetenv("HX_RADIUS_MAX_THREADS");
#endif
    if(argc>1) {
        // Exercise real GPU exploration regardless of how short the benchmark
        // streams are: a deliberately large advisory lifetime pays for trials.
        auto *gpu=gi_context(0); assert(gpu); gi_close_context(gpu);
        for(int scenario=0;scenario<3;++scenario) {
        auto *stream=gi_context_stream(scenario==0 ? 1000000 : 0), *serial=gi_context(1); assert(stream && serial);
        assert(gi_set_stream_startup_estimate(stream,0));
        int n=2000; std::vector<double> xy(2*n),v(n),z(n),expected(n);
        std::vector<int> counts(n),expected_counts(n);
        for(int i=0;i<n;++i) { xy[2*i]=i%50; xy[2*i+1]=i/50; v[i]=i%31; }
        auto *a=gi_build(stream,xy.data(),v.data(),n,1,4,nullptr);
        auto *b=gi_build_sum(serial,xy.data(),v.data(),n,1,4,1,nullptr); assert(a && b);
        assert(gi_score(b,1.1,expected_counts.data(),expected.data()));
        if(scenario==1) assert(gi_set_expected_queries(a,1000000));
        int queries=scenario==2 ? 136 : 8;
        for(int q=0;q<queries;++q) {
            assert(gi_score(a,1.1,counts.data(),z.data())); assert(counts==expected_counts);
            if(scenario==2 && q<128) assert(gi_last_backend(a)!=GI_BACKEND_GPU);
            if(scenario==2 && q==128) assert(gi_last_backend(a)==GI_BACKEND_GPU);
            for(int i=0;i<n;++i) assert(std::abs(z[i]-expected[i])<1e-9);
        }
        // Declared lifetimes (0, 1) can always afford a second trial. With an
        // unknown lifetime (2), the second trial is hardware-dependent: after an
        // expensive first trial on a slower device the policy correctly stops.
        const uint64_t trials=scenario==2 ? 1 : 2;
        assert(gi_stream_stats(stream,&stats) && stats.gpu_queries>=trials && stats.exploration_queries>=trials);
        assert(stats.gpu_initializations==1 && stats.queries==uint64_t(queries));
        GiCalibrationStats calibration{}; assert(gi_calibration_stats(stream,&calibration));
        assert(calibration.query_calls[0]==0 && calibration.query_calls[2]==0);
        gi_free(a); gi_free(b); gi_close_context(stream); gi_close_context(serial);
        }
    }

}
