#include "gistar.h"
#include "gistar.hpp"
#include "hexcore_radius.h"
#include "thread_budget.h"
#include "stream_policy.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>
#include <map>
#include <mutex>
#include <string>

#ifndef GI_RADIUS_BACKEND
#define GI_RADIUS_BACKEND HX_RADIUS_METAL
#endif

namespace {
thread_local char error_message[512];
void record(const char* message) {
    std::snprintf(error_message, sizeof(error_message), "%s", message);
}
using Clock = std::chrono::steady_clock;
constexpr double kPi = 3.14159265358979323846;

// Probe grid. Backend crossovers lie inside it, so choices interpolate measured
// times; a fitted global model cannot identify a GPU's slope below saturation.
constexpr int kSizes = 4, kKs = 4;
constexpr double kProbeN[kSizes] = {200, 2000, 20000, 200000};
constexpr double kProbeK[kKs] = {4, 64, 1024, 16384};
double probe_k(int size,int density) { return std::min(kProbeK[density], .75*kProbeN[size]); }
constexpr int kHostSizes = 3;   // host backends skip 200,000 sites; extrapolated linearly

struct Probe {
    double t[3][kSizes][kKs];
    Probe() { for (auto& b : t) for (auto& s : b) for (double& x : s) x = NAN; }
    bool usable(int b) const {
        for (int i=0; i<kSizes; ++i) if (t[b][i][0] > 0 && t[b][i][1] > 0) return true;
        return false;
    }
    // Predicted seconds: log-linear in k per size (slope clamped to [0, 1]),
    // log-log in n between measured sizes, constant below the smallest and
    // proportional to n above the largest.
    double predict(int b, double n, double k) const {
        double ln[kSizes], lt[kSizes];
        int m = 0;
        for (int i=0; i<kSizes; ++i) {
            double ks[kKs], ts[kKs]; int count=0;
            for(int j=0;j<kKs;++j) if(t[b][i][j]>0 &&
                (!count || probe_k(i,j)>ks[count-1])) {
                ks[count]=probe_k(i,j); ts[count++]=t[b][i][j];
            }
            if(!count) continue;
            double estimate=ts[0];
            if(count>1) {
            int right=1;
                while(right<count-1 && k>ks[right]) ++right;
                double slope=std::clamp(std::log(ts[right]/ts[right-1])/
                                       std::log(ks[right]/ks[right-1]),0.,1.);
                estimate=ts[right-1]*std::pow(std::max(k,1.)/ks[right-1],slope);
            }
            ln[m]=std::log(kProbeN[i]); lt[m++]=std::log(estimate);
        }
        if (!m) return INFINITY;
        const double x = std::log(std::max(n, 1.));
        if (x <= ln[0]) return std::exp(lt[0]);
        if (x >= ln[m-1]) return std::exp(lt[m-1] + x - ln[m-1]);
        int j = 1;
        while (ln[j] < x) ++j;
        const double w = (x - ln[j-1])/(ln[j] - ln[j-1]);
        return std::exp(lt[j-1] + w*(lt[j] - lt[j-1]));
    }
};

struct Shared {
    HxRadiusContext* host = nullptr;   // host traversal (explicit host or automatic)
    HxRadiusContext* gpu = nullptr;    // GPU traversal (explicit GPU or automatic, if present)
    bool automatic = false;
    bool initialized=false;
    int threads = 1;                   // explicit host contexts
    Probe probe;
    int mode=1;
    int stage=0;
    bool injected=false;
    std::string cache_key;
    GiCalibrationStats calibration{};
    hex_getis_ord::StreamPolicy stream;
    std::string allocation_key;
    double gpu_build[kSizes]{};
    double host_build[kSizes]{};
    ~Shared() { hx_radius_close_context(host); hx_radius_close_context(gpu); }
};

struct CachedProfile {
    Probe probe;
    double gpu_build[kSizes], host_build[kSizes];
    int stage;
};
std::mutex cache_mutex;
std::map<std::string,CachedProfile> profile_cache;
void publish(const Shared& s) {
    if(s.cache_key.empty() || s.injected) return;
    CachedProfile p{s.probe,{}, {},s.stage};
    std::copy(s.gpu_build,s.gpu_build+kSizes,p.gpu_build);
    std::copy(s.host_build,s.host_build+kSizes,p.host_build);
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it=profile_cache.find(s.cache_key);
    if(it!=profile_cache.end() && it->second.stage>s.stage) return;
    if(profile_cache.size()>=24 && it==profile_cache.end()) profile_cache.erase(profile_cache.begin());
    profile_cache[s.cache_key]=p;
}
double elapsed(Clock::time_point start) { return std::chrono::duration<double>(Clock::now()-start).count(); }

void initialize(Shared& s) {
    if(s.initialized) return;
    auto device_start=Clock::now();
        s.gpu = hx_radius_context(GI_RADIUS_BACKEND);  // absent GPU: host backends only
        char host_key[256],gpu_key[256];
        if(hx_radius_runtime_key(s.host,host_key,sizeof(host_key)) &&
           (!s.gpu || hx_radius_runtime_key(s.gpu,gpu_key,sizeof(gpu_key)))) {
            s.cache_key=std::string(host_key)+":"+(s.gpu ? gpu_key : "no-gpu")+":"+std::to_string(s.mode);
            std::lock_guard<std::mutex> lock(cache_mutex);
            auto found=profile_cache.find(s.cache_key);
            if(found!=profile_cache.end()) {
                s.probe=found->second.probe; s.stage=found->second.stage;
                std::copy(found->second.gpu_build,found->second.gpu_build+kSizes,s.gpu_build);
                std::copy(found->second.host_build,found->second.host_build+kSizes,s.host_build);
                s.calibration.cache_hit=1; s.calibration.stage=s.stage;
            }
        }
    s.initialized=true;
    if(s.stream.enabled) {
        double t=elapsed(device_start);
        s.stream.initialization_seconds+=t; s.stream.exploration_spent+=t;
        ++s.stream.initializations;
    }
}

uint64_t splitmix(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
double unit(uint64_t& s) { return double(splitmix(s) >> 11) * 0x1.0p-53; }

// Median of three bootstrap or five full-profile queries after a warmup.
double time_query(HxRadiusIndex* index, double radius, std::vector<int>& counts, std::vector<double>& sums, int repeats) {
    if (!hx_radius_query(index, radius, counts.data(), sums.data(), nullptr))
        throw std::runtime_error(hx_radius_error());
    double t[5];
    for (int i=0;i<repeats;++i) {
        double& s=t[i];
        auto start = Clock::now();
        if (!hx_radius_query(index, radius, counts.data(), sums.data(), nullptr))
            throw std::runtime_error(hx_radius_error());
        s = std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::sort(t, t + repeats);
    return t[repeats/2];
}

using IndexPtr = std::unique_ptr<HxRadiusIndex, void(*)(HxRadiusIndex*)>;

// A deterministic sample of distinct-index pairs. It estimates geometric
// density without constructing an O(n^2) graph; no inferential PRNG stream used.
std::vector<double> pair_distances(const double *xy,int n,int anchors,int refs) {
    uint64_t seed=20261212;
    std::vector<double> d; d.reserve(anchors*refs);
    for(int a=0;a<anchors;++a) {
        int i=int(splitmix(seed)%uint64_t(n));
        for(int r=0;r<refs;++r) {
            int j=int(splitmix(seed)%uint64_t(n-1)); if(j>=i) ++j;
            double x=xy[2*i]-xy[2*j],y=xy[2*i+1]-xy[2*j+1];
            d.push_back(x*x+y*y);
        }
    }
    std::sort(d.begin(),d.end()); return d;
}

// Calibrate the requested arithmetic on uniform and compact-cluster layouts.
// Store the slower time per cell: a conservative envelope, not a fitted optimum.
void calibrate(Shared& s,int target) {
    if(s.stage>=target || s.injected) return;
    auto total_start=Clock::now();
    int first=0, last=target==1 ? 2 : kSizes;
    int repeats=target==1 ? 3 : 5;
    uint64_t seed=20261211;
    for(int i=first;i<last;++i) {
        int n=int(kProbeN[i]); bool host=i<kHostSizes;
        if(!host && !s.gpu) break;
        for(int layout=0;layout<2;++layout) {
            auto data_start=Clock::now();
            std::vector<double> xy(2*n),v(n),sums(n),centers(16);
            std::vector<int> counts(n);
            for(double &c:centers) c=.1+.8*unit(seed);
            for(int j=0;j<n;++j) {
                int cluster=int(splitmix(seed)%8);
                for(int axis=0;axis<2;++axis)
                    xy[2*j+axis]=layout ? centers[2*cluster+axis]+.1*(unit(seed)-.5) : unit(seed);
                v[j]=s.mode==2 ? double(splitmix(seed)%31) : unit(seed)-.5;
            }
            double spacing=std::sqrt(8./n);
            auto distances=pair_distances(xy.data(),n,target==1 ? 32 : 256,target==1 ? 256 : 1024);
            s.calibration.data_seconds+=elapsed(data_start);
            auto host_start=Clock::now();
            IndexPtr h(host ? hx_radius_build(s.host,xy.data(),v.data(),n,spacing,8,
                         static_cast<HxRadiusPrecision>(s.mode),nullptr) : nullptr,hx_radius_free);
            if(h) { double t=elapsed(host_start); s.host_build[i]=std::max(s.host_build[i],t);
                s.calibration.host_build_seconds+=t; ++s.calibration.host_indexes; }
            auto start=Clock::now();
            IndexPtr g(s.gpu ? hx_radius_build(s.gpu,xy.data(),v.data(),n,spacing,8,
                         static_cast<HxRadiusPrecision>(s.mode),nullptr) : nullptr,hx_radius_free);
            if(g) { double t=elapsed(start); s.gpu_build[i]=std::max(s.gpu_build[i],t);
                s.calibration.gpu_build_seconds+=t; ++s.calibration.gpu_indexes; }
            if((host && !h) || (s.gpu && !g)) throw std::runtime_error(hx_radius_error());
            for(int j=0;j<(target==1 ? 2 : kKs);++j) {
                if(s.stage==1 && i<2 && j<2) continue;
                if(j && probe_k(i,j)==probe_k(i,j-1)) {
                    for(int b=0;b<3;++b) s.probe.t[b][i][j]=s.probe.t[b][i][j-1];
                    ++s.calibration.skipped_density_cells; continue;
                }
                size_t q=size_t((probe_k(i,j)-1)/(n-1)*distances.size());
                double radius=std::sqrt(distances[std::min(q,distances.size()-1)]);
                auto record_time=[&](int backend,HxRadiusIndex *index) {
                    auto begin=Clock::now();
                    double elapsed=time_query(index,radius,counts,sums,repeats);
                    s.calibration.query_seconds[backend]+=::elapsed(begin);
                    s.calibration.query_calls[backend]+=repeats+1;
                    double &slot=s.probe.t[backend][i][j];
                    slot=std::isnan(slot) ? elapsed : std::max(slot,elapsed);
                };
                if(h) {
                    hx_radius_set_index_threads(h.get(),1); record_time(GI_BACKEND_ONE,h.get());
                    hx_radius_set_index_threads(h.get(),0); record_time(GI_BACKEND_ALL,h.get());
                }
                if(g) record_time(GI_BACKEND_GPU,g.get());
            }
        }
    }
    // Extrapolate only the unmeasured build rows; query interpolation already
    // extrapolates from the largest measured size.
    for(int i=last;i<kSizes;++i) {
        s.host_build[i]=s.host_build[i-1]*10;
        s.gpu_build[i]=s.gpu_build[i-1]*10;
    }
    s.host_build[3]=s.host_build[2]*10;
    s.stage=target; s.calibration.stage=target;
    s.calibration.total_seconds+=elapsed(total_start);
    publish(s);
}

}

struct GiContext {
    std::shared_ptr<Shared> shared;
};

struct GiIndex {
    std::shared_ptr<Shared> shared;   // keeps automatic contexts alive after gi_close_context
    HxRadiusIndex* host = nullptr;    // explicit index, or the automatic host index
    HxRadiusIndex* gpu = nullptr;     // automatic GPU index, built on first use
    hex_getis_ord::Population population;
    bool integer = false;
    int last = -1;
    // Automatic mode only: inputs for the lazy GPU build and the density model.
    std::vector<double> xy, payload;
    double spacing = 0, area = 0;
    std::vector<double> density_distances;
    int64_t expected_queries=1;
    int workers = 1, mode = 0;
    ~GiIndex() { hx_radius_free(host); hx_radius_free(gpu); }
};

const char* gi_error() { return error_message; }

GiContext* gi_context(int host) {
    try {
        auto ctx = std::make_unique<GiContext>();
        ctx->shared = std::make_shared<Shared>();
        HxRadiusContext* h = hx_radius_context(host ? HX_RADIUS_HOST : GI_RADIUS_BACKEND);
        if (!h) {
            record(hx_radius_error());
            return nullptr;
        }
        (host ? ctx->shared->host : ctx->shared->gpu) = h;
        return ctx.release();
    } catch (const std::exception& e) {
        record(e.what());
        return nullptr;
    }
}

GiContext* gi_context_auto_mode(int mode) {
    try {
        auto ctx = std::make_unique<GiContext>();
        ctx->shared = std::make_shared<Shared>();
        Shared& s = *ctx->shared;
        if(mode<0 || mode>2) throw std::invalid_argument("Invalid automatic precision mode");
        s.automatic = true; s.mode=mode;
        s.host = hx_radius_context(HX_RADIUS_HOST);
        if (!s.host) {
            record(hx_radius_error());
            return nullptr;
        }
        // Device initialization and synthetic calibration are both deferred.
        return ctx.release();
    } catch (const std::exception& e) {
        record(e.what());
        return nullptr;
    }
}

GiContext* gi_context_auto() { return gi_context_auto_mode(1); }
const char* gi_selector_version() { return "radius-selector-v5-forward-startup"; }
GiContext* gi_context_stream_mode(int mode,int64_t expected_queries) {
    if(expected_queries<0) { record("Negative stream query hint"); return nullptr; }
    auto* ctx=gi_context_auto_mode(mode);
    if(ctx) { ctx->shared->stream.enabled=true; ctx->shared->stream.set_remaining(expected_queries); }
    return ctx;
}
GiContext* gi_context_stream(int64_t expected_queries) { return gi_context_stream_mode(1,expected_queries); }
int gi_set_stream_expected_queries(GiContext* ctx,int64_t queries) {
    if(!ctx || !ctx->shared->stream.enabled || queries<0) return 0;
    ctx->shared->stream.set_remaining(queries); return 1;
}
int gi_set_stream_startup_estimate(GiContext* ctx,double seconds) {
    if(!ctx || !ctx->shared->stream.enabled || !std::isfinite(seconds) || seconds<0) return 0;
    ctx->shared->stream.startup_estimate=seconds; return 1;
}
int gi_stream_stats(GiContext* ctx,GiStreamStats* out) {
    if(!ctx || !out || !ctx->shared->stream.enabled) return 0;
    const auto& s=*ctx->shared; const auto& p=s.stream;
    *out={p.queries,p.serial_queries,p.parallel_queries,p.gpu_queries,p.exploration_queries,
          p.indexes,p.initializations,p.allocation_resets,p.known ? p.remaining : -1,
          p.baseline_work,p.exploration_spent,p.initialization_seconds,p.startup_estimate,
          uint64_t(p.cells.size()),s.initialized ? int(s.gpu!=nullptr) : -1};
    return 1;
}

int gi_calibrate(GiContext* ctx,int stage) {
    if(!ctx || !ctx->shared->automatic || ctx->shared->stream.enabled || stage<1 || stage>2) return 0;
    try { initialize(*ctx->shared); calibrate(*ctx->shared,stage); return 1; }
    catch(const std::exception& e) { record(e.what()); return 0; }
}
int gi_calibration_stats(GiContext* ctx,GiCalibrationStats* stats) {
    if(!ctx || !ctx->shared->automatic || !stats) return 0;
    *stats=ctx->shared->calibration; return 1;
}
void gi_clear_calibration_cache() {
    std::lock_guard<std::mutex> lock(cache_mutex); profile_cache.clear();
}

int gi_build_probe(GiContext* ctx,double *times) {
    if(!ctx || !ctx->shared->automatic || !times) return 0;
    std::copy(ctx->shared->gpu_build,ctx->shared->gpu_build+kSizes,times); return 1;
}
int gi_set_build_probe(GiContext* ctx,const double *times) {
    if(!ctx || !ctx->shared->automatic || ctx->shared->stream.enabled || !times) return 0;
    for(int i=0;i<kSizes;++i) if(!std::isfinite(times[i]) || times[i]<0) return 0;
    std::copy(times,times+kSizes,ctx->shared->gpu_build); return 1;
}
int gi_host_build_probe(GiContext* ctx,double *times) {
    if(!ctx || !ctx->shared->automatic || !times) return 0;
    std::copy(ctx->shared->host_build,ctx->shared->host_build+kSizes,times); return 1;
}
int gi_set_host_build_probe(GiContext* ctx,const double *times) {
    if(!ctx || !ctx->shared->automatic || ctx->shared->stream.enabled || !times) return 0;
    for(int i=0;i<kSizes;++i) if(!std::isfinite(times[i]) || times[i]<0) return 0;
    std::copy(times,times+kSizes,ctx->shared->host_build); return 1;
}
int gi_set_expected_queries(GiIndex* index,int64_t queries) {
    if(!index || queries<1) return 0;
    index->expected_queries=queries; return 1;
}
void gi_close_context(GiContext* ctx) { delete ctx; }

int gi_set_threads(GiContext* ctx, int threads) {
    if (!ctx) {
        record("Missing Gi* context");
        return 0;
    }
    Shared& s = *ctx->shared;
    if (s.automatic) {
        record("An automatic context chooses its own thread count");
        return 0;
    }
    if (s.host && !hx_radius_set_threads(s.host, threads)) {
        record(hx_radius_error());
        return 0;
    }
    if (!s.host && threads < 0) {
        record("Invalid radius thread count");
        return 0;
    }
    s.threads = threads;
    return 1;
}

int gi_selector_probe(GiContext* ctx, double* times) {
    if (!ctx || !times) {
        record("Missing Gi* context or probe array");
        return 0;
    }
    const Probe& p = ctx->shared->probe;
    for (int b=0; b<3; ++b) for (int i=0; i<kSizes; ++i) for (int j=0; j<kKs; ++j)
        times[(b*kSizes + i)*kKs + j] = p.t[b][i][j];
    return 1;
}

int gi_set_selector_probe(GiContext* ctx, const double* times) {
    if (!ctx || !times) {
        record("Missing Gi* context or probe array");
        return 0;
    }
    Shared& s = *ctx->shared;
    if (!s.automatic) {
        record("Backend probes apply to automatic contexts");
        return 0;
    }
    if(s.stream.enabled) { record("Stream contexts learn from real queries; injected grid profiles are unsupported"); return 0; }
    initialize(s);
    Probe p;
    for (int b=0; b<3; ++b) for (int i=0; i<kSizes; ++i) for (int j=0; j<kKs; ++j) {
        const double t = times[(b*kSizes + i)*kKs + j];
        if (!std::isnan(t) && !(t > 0 && std::isfinite(t))) {
            record("Probe times must be positive or NaN");
            return 0;
        }
        p.t[b][i][j] = t;
    }
    if (p.usable(GI_BACKEND_GPU) && !s.gpu) {
        record("No GPU backend is available for GPU probe times");
        return 0;
    }
    if (!p.usable(GI_BACKEND_ONE) && !p.usable(GI_BACKEND_ALL)) {
        record("At least one host backend needs probe times");
        return 0;
    }
    s.probe = p; s.injected=true;
    return 1;
}

// Preserve the old 24-value read ABI. Old cached tables must not silently
// become v2 profiles, and no old caller may receive a 48-value buffer write.
int gi_backend_probe(GiContext* ctx,double *times) {
    if(!ctx || !times) return 0;
    const Probe& p=ctx->shared->probe;
    for(int b=0;b<3;++b) for(int i=0;i<kSizes;++i) for(int k=0;k<2;++k)
        times[(b*4+i)*2+k]=std::isfinite(p.t[b][i][0]) ?
            p.predict(b,kProbeN[i],k ? 256 : 16) : NAN;
    return 1;
}
int gi_set_backend_probe(GiContext*,const double*) {
    record("V1 probe cache rejected: use versioned gi_set_selector_probe and gi_set_build_probe");
    return 0;
}

void gi_free(GiIndex* index) { delete index; }

int gi_last_backend(GiIndex* index) { return index ? index->last : -1; }

GiIndex* gi_build_sum(GiContext* ctx, const double* xy, const double* values,
                      int n, double spacing, int workers, int mode, double* phases) {
    try {
        if (!ctx || !xy || !values || n < 2 || n > INT_MAX/32 || mode < 0 || mode > 2)
            throw std::invalid_argument("Invalid Gi* build arguments");
        auto start = Clock::now();
        auto index = std::make_unique<GiIndex>();
        index->shared = ctx->shared;
        Shared& s = *ctx->shared;
        if(s.automatic && mode!=s.mode) throw std::invalid_argument("Automatic precision mismatch: use gi_context_auto_mode");
        index->population = hex_getis_ord::population(values, n);
        index->integer = mode == HX_RADIUS_INTEGER;
        std::vector<double> centered;
        if (!index->integer) {
            centered.resize(n);
            for (int i=0; i<n; ++i) centered[i] = values[i] - index->population.mean;
        }
        const double* payload = index->integer ? values : centered.data();
        auto preparation = Clock::now() - start;
        HxRadiusContext* target = s.host ? s.host : s.gpu;
        if(!s.automatic) {
            index->host=hx_radius_build(target,xy,payload,n,spacing,workers,
                                       static_cast<HxRadiusPrecision>(mode),phases);
            if(!index->host) { record(hx_radius_error()); return nullptr; }
        } else if(phases) std::fill(phases,phases+4,0.);
        if (s.automatic) {
            index->xy.assign(xy, xy + 2*static_cast<size_t>(n));
            index->payload.assign(payload, payload + n);
            index->spacing = spacing; index->workers = workers; index->mode = mode;
            double x0 = xy[0], x1 = xy[0], y0 = xy[1], y1 = xy[1];
            for (int i=1; i<n; ++i) {
                x0 = std::min(x0, xy[2*i]); x1 = std::max(x1, xy[2*i]);
                y0 = std::min(y0, xy[2*i+1]); y1 = std::max(y1, xy[2*i+1]);
            }
            index->area = (x1 - x0)*(y1 - y0);
            if(n>256) index->density_distances=pair_distances(xy,n,n<=2000 ? 8 : 32,n<=2000 ? 32 : 256);
        }
        if (phases) phases[0] += std::chrono::duration<double>(preparation).count();
        if(ctx->shared->stream.enabled) ++ctx->shared->stream.indexes;
        return index.release();
    } catch (const std::exception& e) {
        record(e.what());
        return nullptr;
    }
}

GiIndex* gi_build(GiContext* ctx, const double* xy, const double* values, int n,
                  double spacing, int workers, double* phases) {
    return gi_build_sum(ctx, xy, values, n, spacing, workers,
        ctx && ctx->shared->automatic ? ctx->shared->mode : HX_RADIUS_FP32, phases);
}

namespace {
// Uniform-density neighbor estimate over the bounding box, corrected by the
// ratio observed on this index's previous queries (clustering, edges).
double expected_neighbors(const GiIndex& g, double radius) {
    const double n = double(g.population.size);
    if (!(g.area > 0)) return n;
    auto &d=g.density_distances;
    size_t hits=size_t(std::upper_bound(d.begin(),d.end(),radius*radius)-d.begin());
    if(hits) return std::min(n,1+(n-1)*double(hits)/d.size());
    return std::min(n,1+(n-1)*std::min(1.,kPi*radius*radius/g.area));
}

double build_cost(const double* builds,double n) {
    int right=1; while(right<kSizes-1 && n>kProbeN[right]) ++right;
    if(n<=kProbeN[0]) return builds[0];
    if(n>=kProbeN[kSizes-1]) return builds[kSizes-1]*n/kProbeN[kSizes-1];
    double mix=(std::log(n)-std::log(kProbeN[right-1]))/
               (std::log(kProbeN[right])-std::log(kProbeN[right-1]));
    return std::exp((1-mix)*std::log(std::max(builds[right-1],1e-12))+
                         mix*std::log(std::max(builds[right],1e-12)));
}

int choose(const GiIndex& g, double radius) {
    const Shared& s=*g.shared;
    const double n=double(g.population.size), k=expected_neighbors(g,radius);
    if(!s.initialized && !s.injected) return n>256 && hx_host_threads(0)>1 ? GI_BACKEND_ALL : GI_BACKEND_ONE;
    if(n<=256 && !s.injected) return GI_BACKEND_ONE;
    const double host_setup=g.host ? 0 : build_cost(s.host_build,n);
    const double gpu_setup=g.gpu ? 0 : build_cost(s.gpu_build,n);
    const double remaining=double(std::max<int64_t>(1,g.expected_queries));
    int best=-1; double cost=INFINITY;
    for(int b=0;b<3;++b) {
        if(b==GI_BACKEND_GPU && !s.gpu) continue;
        if(b==GI_BACKEND_ALL && n<=256) continue;
        double t=s.probe.predict(b,n,k);
        if(b==GI_BACKEND_GPU) {
            // Ordinary lifetime comparison plus 2x the incremental unpaid
            // GPU setup: a total 3x margin. Resident setup is already paid.
            t+=(gpu_setup+2*std::max(0.,gpu_setup-host_setup))/remaining;
        } else t+=host_setup/remaining;
        if(t<cost) { cost=t; best=b; }
    }
    return best<0 ? (n>256 && hx_host_threads(0)>1 ? GI_BACKEND_ALL : GI_BACKEND_ONE) : best;
}

double refinement_cost(const Shared& s) {
    // Extrapolate the unmeasured probe work from the bootstrap envelope. Include
    // all warmups/repeats/layouts and a margin for data/index preparation. This
    // is an investment estimate, not a hard wall-clock bound.
    double cost=0;
    for(int i=0;i<kSizes;++i) {
        cost+=2*(s.host_build[i]+s.gpu_build[i]);
        for(int j=(i<2 ? 2 : 0);j<kKs;++j) for(int b=0;b<3;++b)
            if((b!=GI_BACKEND_GPU ? i<kHostSizes : s.gpu!=nullptr))
                cost+=12*s.probe.predict(b,kProbeN[i],probe_k(i,j));
    }
    return std::max(.25,2*cost);
}
}

namespace {
// Backend selection plus one radius query. Returns per-site counts and the sums
// of the index payload: centered values (value - population mean) in FP32 and
// compensated modes, original integers in integer mode. Throws on failure.
void query_sums(GiIndex* index, double radius, int* counts, double* z, GiScoreStats* stats) {
    {
        Shared& s = *index->shared;
        HxRadiusIndex* use = index->host;
        int backend;
        bool exploring=false;
        double stream_k=0;
        if (s.automatic) {
            if (!(radius >= 0) || !std::isfinite(radius)) throw std::invalid_argument("Invalid radius");
            if(s.stream.enabled) {
                char key[256];
                if(!hx_radius_runtime_key(s.host,key,sizeof(key))) throw std::runtime_error("Cannot identify CPU allocation");
                if(!s.allocation_key.empty() && s.allocation_key!=key) s.stream.reset_allocation();
                s.allocation_key=key;
                const double n=double(index->population.size);
                stream_k=expected_neighbors(*index,radius);
                backend=n>256 && hx_host_threads(0)>1 ? GI_BACKEND_ALL : GI_BACKEND_ONE;
                if(n>256) {
                    bool ready=s.initialized;
                    if(s.gpu && s.stream.prefer_gpu(n,stream_k,index->expected_queries,index->host,index->gpu))
                        backend=GI_BACKEND_GPU;
                    else if((!s.initialized || s.gpu) &&
                            s.stream.explore(n,stream_k,ready,index->host,index->gpu,index->expected_queries)) {
                        initialize(s);
                        if(s.gpu) { backend=GI_BACKEND_GPU; exploring=true; }
                    }
                }
            } else {
            if(!s.injected && index->population.size>256 &&
               (s.initialized || index->population.size>2000 || index->expected_queries>=64)) {
                initialize(s);
                calibrate(s,1);
                // Refinement is an optional investment, not a prerequisite for
                // scoring. This conservative gate budgets it against estimated
                // savings over serial CPU work; it is a heuristic, not a guaranteed speedup.
                double n=double(index->population.size), k=expected_neighbors(*index,radius);
                double serial=s.probe.predict(GI_BACKEND_ONE,n,k);
                double best=std::min(s.probe.predict(GI_BACKEND_ALL,n,k),s.gpu ? s.probe.predict(GI_BACKEND_GPU,n,k) : INFINITY);
                double saving=std::max(0.,serial-best);
                if(s.stage<2 && index->population.size>=20000 &&
                   saving*index->expected_queries>=3*refinement_cost(s)) calibrate(s,2);
            }
            backend = choose(*index, radius);
            }
            if (backend == GI_BACKEND_GPU) {
                if (!index->gpu) {
                    auto build_start=Clock::now();
                    index->gpu = hx_radius_build(s.gpu, index->xy.data(), index->payload.data(),
                        int(index->population.size), index->spacing, index->workers,
                        static_cast<HxRadiusPrecision>(index->mode), nullptr);
                    if (!index->gpu) throw std::runtime_error(hx_radius_error());
                    if(s.stream.enabled) {
                        double t=elapsed(build_start); s.stream.build(double(index->population.size)).gpu.add(t);
                        if(exploring) s.stream.exploration_spent+=t;
                    }
                }
                use = index->gpu;
            } else {
                if(!index->host) {
                    auto build_start=Clock::now();
                    index->host=hx_radius_build(s.host,index->xy.data(),index->payload.data(),
                        int(index->population.size),index->spacing,index->workers,
                        static_cast<HxRadiusPrecision>(index->mode),nullptr);
                    if(!index->host) throw std::runtime_error(hx_radius_error());
                    if(s.stream.enabled) s.stream.build(double(index->population.size)).cpu.add(elapsed(build_start));
                }
                if(!hx_radius_set_index_threads(index->host,backend==GI_BACKEND_ONE ? 1 : 0))
                    throw std::runtime_error(hx_radius_error());
                use=index->host;
            }
        } else {
            backend = s.host ? (s.threads == 1 ? GI_BACKEND_ONE : GI_BACKEND_ALL) : GI_BACKEND_GPU;
        }
        HxRadiusStats profile{};
        auto query_start=Clock::now();
        if (!hx_radius_query(use, radius, counts, z, stats ? &profile : nullptr))
            throw std::runtime_error(hx_radius_error());
        if(s.stream.enabled) s.stream.observe(double(index->population.size),stream_k,backend,elapsed(query_start),exploring);
        index->last = backend;
        if (stats) *stats = {profile.pair_checks, profile.resumed_rows, profile.passes,
                             profile.traversal_seconds, profile.correction_seconds};
        if(s.automatic && index->expected_queries>1) --index->expected_queries;
    }
}
}

int gi_score_profile(GiIndex* index, double radius, int* counts, double* z, GiScoreStats* stats) {
    if (!index) {
        record("Missing Gi* index");
        return 0;
    }
    try {
        query_sums(index, radius, counts, z, stats);
        const auto& p = index->population;
        for (std::size_t i=0; i<p.size; ++i) {
            const double sum = index->integer ? z[i] - counts[i]*p.mean : z[i];
            z[i] = hex_getis_ord::z_score(p, counts[i], sum);
        }
    } catch (const std::exception& e) {
        record(e.what());
        return 0;
    }
    return 1;
}

int gi_score(GiIndex* index, double radius, int* counts, double* z) {
    return gi_score_profile(index, radius, counts, z, nullptr);
}

// ---------------------------------------------------------------------------
// Neighborhood sums: the layer beneath Gi*, for variants of local statistics.
// Each payload channel is served by its own index through the same selection,
// build and query path as Gi*; one call returns counts and every channel's sums.
struct GiNeighborhood {
    std::vector<std::unique_ptr<GiIndex>> channel;
    std::vector<int> scratch;
    int n = 0;
};

GiNeighborhood* gi_neighborhood_build(GiContext* ctx, const double* xy, const double* payload,
                                      int n, int channels, double spacing, int workers,
                                      int mode, double* phases) {
    try {
        if (!ctx || !xy || !payload || n < 2 || channels < 1 || channels > GI_MAX_CHANNELS)
            throw std::invalid_argument("Invalid neighborhood build arguments");
        auto h = std::make_unique<GiNeighborhood>();
        h->n = n;
        double total[4] = {0, 0, 0, 0}, part[4];
        for (int c=0; c<channels; ++c) {
            GiIndex* g = gi_build_sum(ctx, xy, payload + static_cast<size_t>(c)*n, n, spacing,
                                      workers, mode, phases ? part : nullptr);
            if (!g) return nullptr;  // gi_build_sum recorded the error
            h->channel.emplace_back(g);
            if (phases) for (int i=0; i<4; ++i) total[i] += part[i];
        }
        if (phases) std::copy(total, total + 4, phases);
        if (channels > 1) h->scratch.resize(n);
        return h.release();
    } catch (const std::exception& e) {
        record(e.what());
        return nullptr;
    }
}

int gi_neighborhood_query(GiNeighborhood* h, double radius, int* counts, double* sums,
                          GiScoreStats* stats) {
    try {
        if (!h || !counts || !sums) throw std::invalid_argument("Missing neighborhood query arguments");
        const int n = h->n;
        GiScoreStats total{}, one{};
        for (size_t c=0; c<h->channel.size(); ++c) {
            GiIndex* g = h->channel[c].get();
            int* cc = c == 0 ? counts : h->scratch.data();
            double* sc = sums + c*static_cast<size_t>(n);
            query_sums(g, radius, cc, sc, stats ? &one : nullptr);
            if (c > 0 && !std::equal(cc, cc + n, counts))
                throw std::runtime_error("Neighborhood channels returned different counts");
            if (!g->integer) {
                const double mean = g->population.mean;
                for (int i=0; i<n; ++i) sc[i] += counts[i]*mean;  // centered -> raw sums
            }
            if (stats) {
                total.pair_checks += one.pair_checks; total.resumed_rows += one.resumed_rows;
                total.passes += one.passes; total.traversal_seconds += one.traversal_seconds;
                total.correction_seconds += one.correction_seconds;
            }
        }
        if (stats) *stats = total;
        return 1;
    } catch (const std::exception& e) {
        record(e.what());
        return 0;
    }
}

namespace {
// Point queries go to an index the Gi* selector already owns. Automatic
// contexts reuse a resident GPU index for large batches and otherwise build
// (once) and use the host index. This is a deliberately simple provisional rule:
// point queries are not yet fed to the stream timing model.
constexpr int kPointGpuMin = 20000;
HxRadiusIndex* point_index(GiIndex* index, int m, int* backend) {
    Shared& s = *index->shared;
    if (!s.automatic) {
        *backend = s.host ? (s.threads == 1 ? GI_BACKEND_ONE : GI_BACKEND_ALL) : GI_BACKEND_GPU;
        return index->host;
    }
    if (index->gpu && m >= kPointGpuMin) { *backend = GI_BACKEND_GPU; return index->gpu; }
    if (!index->host) {
        index->host = hx_radius_build(s.host, index->xy.data(), index->payload.data(),
            int(index->population.size), index->spacing, index->workers,
            static_cast<HxRadiusPrecision>(index->mode), nullptr);
        if (!index->host) throw std::runtime_error(hx_radius_error());
    }
    *backend = m > 256 && hx_host_threads(0) > 1 ? GI_BACKEND_ALL : GI_BACKEND_ONE;
    if (!hx_radius_set_index_threads(index->host, *backend == GI_BACKEND_ONE ? 1 : 0))
        throw std::runtime_error(hx_radius_error());
    return index->host;
}
}

int gi_neighborhood_query_points(GiNeighborhood* h, double radius, const double* qxy, int m,
                                 int* counts, double* sums, GiScoreStats* stats) {
    try {
        if (!h || m < 0 || (m > 0 && (!qxy || !counts || !sums)))
            throw std::invalid_argument("Missing neighborhood point-query arguments");
        if (!(radius >= 0) || !std::isfinite(radius)) throw std::invalid_argument("Invalid radius");
        GiScoreStats total{};
        if (m == 0) { if (stats) *stats = total; return 1; }
        std::vector<int> scratch(h->channel.size() > 1 ? m : 0);
        for (size_t c=0; c<h->channel.size(); ++c) {
            GiIndex* g = h->channel[c].get();
            int* cc = c == 0 ? counts : scratch.data();
            double* sc = sums + c*static_cast<size_t>(m);
            int backend = -1;
            HxRadiusIndex* use = point_index(g, m, &backend);
            HxRadiusStats profile{};
            if (!hx_radius_query_points(use, radius, qxy, m, cc, sc, stats ? &profile : nullptr))
                throw std::runtime_error(hx_radius_error());
            g->last = backend;
            if (c > 0 && !std::equal(cc, cc + m, counts))
                throw std::runtime_error("Neighborhood channels returned different counts");
            if (!g->integer) {
                const double mean = g->population.mean;
                for (int i=0; i<m; ++i) sc[i] += counts[i]*mean;  // centered -> raw sums
            }
            total.pair_checks += profile.pair_checks; total.resumed_rows += profile.resumed_rows;
            total.passes += profile.passes; total.traversal_seconds += profile.traversal_seconds;
            total.correction_seconds += profile.correction_seconds;
        }
        if (stats) *stats = total;
        return 1;
    } catch (const std::exception& e) {
        record(e.what());
        return 0;
    }
}

int gi_neighborhood_channels(GiNeighborhood* h) { return h ? int(h->channel.size()) : 0; }

int gi_neighborhood_moments(GiNeighborhood* h, int channel, double* mean, double* sd) {
    if (!h || channel < 0 || channel >= int(h->channel.size()) || !mean || !sd) {
        record("Invalid neighborhood moment arguments");
        return 0;
    }
    const auto& p = h->channel[channel]->population;
    *mean = p.mean; *sd = p.sd;
    return 1;
}

int gi_neighborhood_set_expected_queries(GiNeighborhood* h, int64_t queries) {
    if (!h) { record("Missing neighborhood"); return 0; }
    for (auto& g : h->channel) if (!gi_set_expected_queries(g.get(), queries)) return 0;
    return 1;
}

int gi_neighborhood_last_backend(GiNeighborhood* h) {
    return h && !h->channel.empty() ? h->channel[0]->last : -1;
}

void gi_neighborhood_free(GiNeighborhood* h) { delete h; }
