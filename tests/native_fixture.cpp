#include "gistar.h"
#include <array>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string_view>

int main(int argc, char** argv) {
    const bool host = argc == 2 && std::string_view(argv[1]) == "--host";
    if (argc != 1 && !host) return 2;
    const double xy[] = {0,0, 1,0, 1,0, 2,0, 5,0};
    const double values[] = {2,3,7,4,9};
    std::unique_ptr<GiContext, decltype(&gi_close_context)> ctx(gi_context(host), gi_close_context);
    if (!ctx) {
        std::cerr << gi_error() << '\n';
        return 1;
    }
    std::unique_ptr<GiIndex, decltype(&gi_free)> index(
        gi_build_sum(ctx.get(), xy, values, 5, 1., 2, 1, nullptr), gi_free);
    if (!index) {
        std::cerr << gi_error() << '\n';
        return 1;
    }
    for (double radius : {0., 1., 5.}) {
        std::array<int, 5> counts;
        std::array<double, 5> scores;
        if (!gi_score(index.get(), radius, counts.data(), scores.data())) {
            std::cerr << gi_error() << '\n';
            return 1;
        }
        for (std::size_t i = 0; i < counts.size(); ++i)
            std::cout << std::setprecision(17) << radius << ' ' << i << ' '
                      << counts[i] << ' ' << scores[i] << '\n';
    }
}
