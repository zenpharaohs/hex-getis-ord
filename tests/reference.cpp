#include "gistar.hpp"
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
    // Collinear planar sites, including a duplicate and exact cutoff ties.
    const std::array<double, 5> x = {0, 1, 1, 2, 5};
    const std::array<double, 5> values = {2, 3, 7, 4, 9};
    const auto p = hex_getis_ord::population(values.data(), values.size());
    for (double radius : {0., 1., 5.}) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            std::size_t count = 0;
            double sum = 0;
            for (std::size_t j = 0; j < x.size(); ++j) {
                if (std::abs(x[i] - x[j]) <= radius) {
                    ++count;
                    sum += values[j] - p.mean;
                }
            }
            std::cout << std::setprecision(17) << radius << ' ' << i << ' '
                      << count << ' ' << hex_getis_ord::z_score(p, count, sum) << '\n';
        }
    }
}
