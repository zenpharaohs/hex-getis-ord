#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace hex_getis_ord {

// Compute once per dataset. The backend sums (value - mean) inside each
// closed radius, including the focal site exactly once.
struct Population {
    std::size_t size;
    double mean;
    double sd;
};

inline Population population(const double* values, std::size_t size) {
    if (!values || size < 2)
        throw std::invalid_argument("Gi* requires at least two sites");
    // Sum offsets from the first observation to retain small fluctuations
    // around a large common baseline.
    long double offsets = 0;
    for (std::size_t i = 0; i < size; ++i) {
        if (!std::isfinite(values[i]))
            throw std::invalid_argument("Gi* requires finite observations");
        offsets += (static_cast<long double>(values[i]) - values[0]) / size;
    }
    const double mean = static_cast<double>(values[0] + offsets);
    long double squared = 0;
    for (std::size_t i = 0; i < size; ++i) {
        const long double delta = static_cast<long double>(values[i]) - mean;
        squared += delta * delta;
    }
    return {size, mean, static_cast<double>(std::sqrt(squared / size))};
}

inline double z_score(const Population& p, std::size_t count, double centered_sum) {
    if (count == 0 || count > p.size)
        throw std::invalid_argument("Invalid self-inclusive neighbor count");
    if (count == p.size || p.sd == 0)
        return std::numeric_limits<double>::quiet_NaN();
    const double variance_factor = static_cast<double>(count) * (p.size - count)
                                 / (p.size - 1);
    return centered_sum / (p.sd * std::sqrt(variance_factor));
}

} // namespace hex_getis_ord
