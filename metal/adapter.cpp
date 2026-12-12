#include "gistar.h"
#include "gistar.hpp"
#include "hexcore_radius.h"

#include <chrono>
#include <climits>
#include <cstdio>
#include <memory>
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
}

struct GiContext {
    HxRadiusContext* handle = nullptr;
    ~GiContext() { hx_radius_close_context(handle); }
};

struct GiIndex {
    HxRadiusIndex* handle = nullptr;
    hex_getis_ord::Population population;
    bool integer = false;
    ~GiIndex() { hx_radius_free(handle); }
};

const char* gi_error() { return error_message; }

GiContext* gi_context(int host) {
    try {
        auto ctx = std::make_unique<GiContext>();
        ctx->handle = hx_radius_context(host ? HX_RADIUS_HOST : GI_RADIUS_BACKEND);
        if (!ctx->handle) {
            record(hx_radius_error());
            return nullptr;
        }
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
    if (!hx_radius_set_threads(ctx->handle, threads)) {
        record(hx_radius_error());
        return 0;
    }
    return 1;
}
void gi_free(GiIndex* index) { delete index; }

GiIndex* gi_build_sum(GiContext* ctx, const double* xy, const double* values,
                      int n, double spacing, int workers, int mode, double* phases) {
    try {
        if (!ctx || !xy || !values || n < 2 || n > INT_MAX/32 || mode < 0 || mode > 2)
            throw std::invalid_argument("Invalid Gi* build arguments");
        auto start = Clock::now();
        auto index = std::make_unique<GiIndex>();
        index->population = hex_getis_ord::population(values, n);
        index->integer = mode == HX_RADIUS_INTEGER;
        std::vector<double> centered;
        if (!index->integer) {
            centered.resize(n);
            for (int i=0; i<n; ++i) centered[i] = values[i] - index->population.mean;
        }
        auto preparation = Clock::now() - start;
        index->handle = hx_radius_build(ctx->handle, xy, index->integer ? values : centered.data(),
                                        n, spacing, workers, static_cast<HxRadiusPrecision>(mode), phases);
        if (!index->handle) {
            record(hx_radius_error());
            return nullptr;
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

int gi_score_profile(GiIndex* index, double radius, int* counts, double* z, GiScoreStats* stats) {
    if (!index) {
        record("Missing Gi* index");
        return 0;
    }
    HxRadiusStats profile{};
    if (!hx_radius_query(index->handle, radius, counts, z, stats ? &profile : nullptr)) {
        record(hx_radius_error());
        return 0;
    }
    if (stats) *stats = {profile.pair_checks, profile.resumed_rows, profile.passes,
                         profile.traversal_seconds, profile.correction_seconds};
    const auto& p = index->population;
    try {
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
