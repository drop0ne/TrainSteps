// TrainSteps 0.1.0, C++17 header only.
#ifndef TRAINSTEPS_010_HPP
#define TRAINSTEPS_010_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace trainsteps {

inline constexpr std::uint64_t max_count = 9007199254740991ULL;
inline constexpr std::size_t max_size = 1048576;
enum class Mode { linear, cosine };

inline double learning_rate(std::uint64_t step, double peak, std::uint64_t warmup = 0,
                            std::uint64_t decay = 0, double floor = 0,
                            Mode mode = Mode::linear) {
    const auto top = warmup ? warmup : 1;
    if (!std::isfinite(peak) || peak <= 0 || !std::isfinite(floor) ||
        floor < 0 || floor > peak || (mode != Mode::linear && mode != Mode::cosine))
        throw std::invalid_argument("invalid rate or mode");
    if (step >= max_count || top > max_count || decay > max_count - top)
        throw std::out_of_range("schedule limit");
    const auto update = step + 1;
    double result = peak;
    if (update < top) {
        result = peak * (static_cast<double>(update) / static_cast<double>(top));
    } else if (decay && update >= top + decay) {
        return floor;
    } else if (decay && update > top) {
        double frac = static_cast<double>(top + decay - update) / static_cast<double>(decay);
        if (mode == Mode::cosine) {
            const double s = std::sin(1.57079632679489661923 * frac);
            frac = s * s;
        }
        result = floor + (peak - floor) * frac;
    }
    if (!std::isfinite(result) || result == 0) throw std::range_error("rate range");
    return std::min(peak, result);
}

using Vector = std::vector<double>;
struct State {
    std::uint64_t weight = 0;
    Vector total, correction;
};

class Accumulator {
    State s_;

    static std::size_t size(std::size_t n) {
        if (n == 0 || n > max_size) throw std::length_error("invalid gradient length");
        return n;
    }

    static State checked(const State& saved) {
        const auto n = size(saved.total.size());
        if (saved.correction.size() != n) throw std::length_error("snapshot length mismatch");
        if (saved.weight > max_count) throw std::out_of_range("snapshot weight");
        for (std::size_t i = 0; i < n; ++i) {
            const double x = saved.total[i], e = saved.correction[i];
            if (!std::isfinite(x + e) || (!saved.weight && (x != 0 || e != 0)))
                throw std::invalid_argument("invalid snapshot sum");
        }
        return saved;
    }

public:
    explicit Accumulator(std::size_t n) : s_{0, Vector(size(n)), Vector(n)} {}
    explicit Accumulator(const State& saved) : s_(checked(saved)) {}
    Accumulator(const Accumulator&) = default;
    Accumulator(Accumulator&&) noexcept = default;
    Accumulator& operator=(Accumulator other) noexcept {
        std::swap(s_, other.s_);
        return *this;
    }

    State state() const { return s_; }
    std::uint64_t weight() const noexcept { return s_.weight; }

    void clear() noexcept {
        s_.weight = 0;
        std::fill(s_.total.begin(), s_.total.end(), 0);
        std::fill(s_.correction.begin(), s_.correction.end(), 0);
    }

    void add(const Vector& gradient, std::uint64_t weight = 1) {
        const auto n = size(s_.total.size());
        if (gradient.size() != n || s_.correction.size() != n)
            throw std::length_error("wrong vector length");
        if (!weight) throw std::invalid_argument("zero weight");
        if (weight > max_count - s_.weight) throw std::out_of_range("sample limit");
        State next = s_;
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(gradient[i])) throw std::invalid_argument("nonfinite gradient");
            const double x = s_.total[i], y = gradient[i] * static_cast<double>(weight);
            const double z = x + y;
            next.correction[i] += std::abs(x) >= std::abs(y) ? (x - z) + y : (y - z) + x;
            if (!std::isfinite(z + next.correction[i]))
                throw std::overflow_error("gradient sum overflow");
            next.total[i] = z;
        }
        next.weight += weight;
        s_ = std::move(next);
    }

    Vector mean() const {
        const auto n = size(s_.total.size());
        if (!s_.weight || s_.correction.size() != n)
            throw std::invalid_argument("empty window");
        Vector result(n);
        for (std::size_t i = 0; i < n; ++i)
            result[i] = (s_.total[i] + s_.correction[i]) / static_cast<double>(s_.weight);
        return result;
    }
};

} // namespace trainsteps
#endif
