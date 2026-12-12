#include "gistar.h"
#include "gistar.hpp"
#include "hexcore_radius.h"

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
constexpr int kSizes = 4, kKs = 2;
constexpr double kProbeN[kSizes] = {200, 2000, 20000, 200000};
constexpr double kProbeK[kKs] = {16, 256};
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
            const double t0 = t[b][i][0], t1 = t[b][i][1];
            if (!(t0 > 0 && t1 > 0)) continue;
            const double slope = std::clamp(std::log(t1/t0)/std::log(kProbeK[1]/kProbeK[0]), 0., 1.);
            ln[m] = std::log(kProbeN[i]);
            lt[m++] = std::log(t0) + slope*std::log(std::max(k, 1.)/kProbeK[0]);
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
    int threads = 1;                   // explicit host contexts
    Probe probe;
    ~Shared() { hx_radius_close_context(host); hx_radius_close_context(gpu); }
};

uint64_t splitmix(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
double unit(uint64_t& s) { return double(splitmix(s) >> 11) * 0x1.0p-53; }

// Median of five timed queries after one warm-up query.
double time_query(HxRadiusIndex* index, double radius, std::vector<int>& counts, std::vector<double>& sums) {
    if (!hx_radius_query(index, radius, counts.data(), sums.data(), nullptr))
        throw std::runtime_error(hx_radius_error());
    double t[5];
    for (double& s : t) {
        auto start = Clock::now();
        if (!hx_radius_query(index, radius, counts.data(), sums.data(), nullptr))
            throw std::runtime_error(hx_radius_error());
        s = std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::sort(t, t + 5);
    return t[2];
}

using IndexPtr = std::unique_ptr<HxRadiusIndex, void(*)(HxRadiusIndex*)>;

// Uniform synthetic sites in the unit square, compensated sums, radius chosen
// for the target mean neighbors. About half a second on an M5 Max.
void calibrate(Shared& s) {
    uint64_t seed = 20261211;
    for (int i=0; i<kSizes; ++i) {
        const int n = int(kProbeN[i]);
        const bool host = i < kHostSizes;
        if (!host && !s.gpu) break;
        std::vector<double> xy(2*n), v(n), sums(n);
        std::vector<int> counts(n);
        for (double& x : xy) x = unit(seed);
        for (double& x : v) x = unit(seed) - .5;
        const double spacing = std::sqrt(8./n);
        IndexPtr h(host ? hx_radius_build(s.host, xy.data(), v.data(), n, spacing, 8, HX_RADIUS_COMPENSATED, nullptr)
                        : nullptr, hx_radius_free);
        IndexPtr g(s.gpu ? hx_radius_build(s.gpu, xy.data(), v.data(), n, spacing, 8, HX_RADIUS_COMPENSATED, nullptr)
                         : nullptr, hx_radius_free);
        if ((host && !h) || (s.gpu && !g)) throw std::runtime_error(hx_radius_error());
        for (int j=0; j<kKs; ++j) {
            const double r = std::sqrt(kProbeK[j]/(kPi*n));
            if (h) {
                hx_radius_set_index_threads(h.get(), 1);
                s.probe.t[GI_BACKEND_ONE][i][j] = time_query(h.get(), r, counts, sums);
                hx_radius_set_index_threads(h.get(), 0);
                s.probe.t[GI_BACKEND_ALL][i][j] = time_query(h.get(), r, counts, sums);
            }
            if (g) s.probe.t[GI_BACKEND_GPU][i][j] = time_query(g.get(), r, counts, sums);
        }
    }
    if (std::getenv("GI_AUTO_DEBUG")) {
        const char* names[] = {"one", "all", "gpu"};
        for (int b=0; b<3; ++b) for (int i=0; i<kSizes; ++i)
            std::fprintf(stderr, "probe %s n=%g: k=16 %.3g ms, k=256 %.3g ms\n", names[b], kProbeN[i],
                         s.probe.t[b][i][0]*1e3, s.probe.t[b][i][1]*1e3);
    }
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
    double spacing = 0, area = 0, density_ratio = 1;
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

GiContext* gi_context_auto() {
    try {
        auto ctx = std::make_unique<GiContext>();
        ctx->shared = std::make_shared<Shared>();
        Shared& s = *ctx->shared;
        s.automatic = true;
        s.host = hx_radius_context(HX_RADIUS_HOST);
        if (!s.host) {
            record(hx_radius_error());
            return nullptr;
        }
        s.gpu = hx_radius_context(GI_RADIUS_BACKEND);  // absent GPU: host backends only
        calibrate(s);
        return ctx.release();
    } catch (const std::exception& e) {
        record(e.what());
        return nullptr;
    }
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

int gi_backend_probe(GiContext* ctx, double* times) {
    if (!ctx || !times) {
        record("Missing Gi* context or probe array");
        return 0;
    }
    const Probe& p = ctx->shared->probe;
    for (int b=0; b<3; ++b) for (int i=0; i<kSizes; ++i) for (int j=0; j<kKs; ++j)
        times[(b*kSizes + i)*kKs + j] = p.t[b][i][j];
    return 1;
}

int gi_set_backend_probe(GiContext* ctx, const double* times) {
    if (!ctx || !times) {
        record("Missing Gi* context or probe array");
        return 0;
    }
    Shared& s = *ctx->shared;
    if (!s.automatic) {
        record("Backend probes apply to automatic contexts");
        return 0;
    }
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
    s.probe = p;
    return 1;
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
        index->host = hx_radius_build(target, xy, payload, n, spacing, workers,
                                      static_cast<HxRadiusPrecision>(mode), phases);
        if (!index->host) {
            record(hx_radius_error());
            return nullptr;
        }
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
        }
        if (phases) phases[0] += std::chrono::duration<double>(preparation).count();
        return index.release();
    } catch (const std::exception& e) {
        record(e.what());
        return nullptr;
    }
}

GiIndex* gi_build(GiContext* ctx, const double* xy, const double* values, int n,
                  double spacing, int workers, double* phases) {
    return gi_build_sum(ctx, xy, values, n, spacing, workers, HX_RADIUS_FP32, phases);
}

namespace {
// Uniform-density neighbor estimate over the bounding box, corrected by the
// ratio observed on this index's previous queries (clustering, edges).
double expected_neighbors(const GiIndex& g, double radius) {
    const double n = double(g.population.size);
    if (!(g.area > 0)) return n;
    const double share = std::min(1., kPi*radius*radius/g.area);
    return std::min(n, 1 + (n - 1)*share*g.density_ratio);
}

int choose(const GiIndex& g, double radius) {
    const Shared& s = *g.shared;
    const double n = double(g.population.size), k = expected_neighbors(g, radius);
    int best = -1;
    double cost = INFINITY;
    for (int b=0; b<3; ++b) {
        if (b == GI_BACKEND_GPU && !s.gpu) continue;
        const double t = s.probe.predict(b, n, k);
        if (t < cost) { cost = t; best = b; }
    }
    return best < 0 ? GI_BACKEND_ALL : best;
}
}

int gi_score_profile(GiIndex* index, double radius, int* counts, double* z, GiScoreStats* stats) {
    if (!index) {
        record("Missing Gi* index");
        return 0;
    }
    try {
        const Shared& s = *index->shared;
        HxRadiusIndex* use = index->host;
        int backend;
        if (s.automatic) {
            if (!(radius >= 0) || !std::isfinite(radius)) throw std::invalid_argument("Invalid radius");
            backend = choose(*index, radius);
            if (backend == GI_BACKEND_GPU) {
                if (!index->gpu) {
                    index->gpu = hx_radius_build(s.gpu, index->xy.data(), index->payload.data(),
                        int(index->population.size), index->spacing, index->workers,
                        static_cast<HxRadiusPrecision>(index->mode), nullptr);
                    if (!index->gpu) throw std::runtime_error(hx_radius_error());
                }
                use = index->gpu;
            } else if (!hx_radius_set_index_threads(index->host, backend == GI_BACKEND_ONE ? 1 : 0)) {
                throw std::runtime_error(hx_radius_error());
            }
        } else {
            backend = s.host ? (s.threads == 1 ? GI_BACKEND_ONE : GI_BACKEND_ALL) : GI_BACKEND_GPU;
        }
        HxRadiusStats profile{};
        if (!hx_radius_query(use, radius, counts, z, stats ? &profile : nullptr))
            throw std::runtime_error(hx_radius_error());
        index->last = backend;
        if (stats) *stats = {profile.pair_checks, profile.resumed_rows, profile.passes,
                             profile.traversal_seconds, profile.correction_seconds};
        const auto& p = index->population;
        if (s.automatic) {
            const double n = double(p.size);
            const double share = index->area > 0 ? std::min(1., kPi*radius*radius/index->area) : 0;
            if ((n - 1)*share > .5) {
                double total = 0;
                for (std::size_t i=0; i<p.size; ++i) total += counts[i];
                index->density_ratio = std::clamp((total/n - 1)/((n - 1)*share), .02, 1e4);
            }
        }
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
