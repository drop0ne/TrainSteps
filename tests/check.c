/* Shared test-only fixture protocol. Compile as C11 and C++17. */
#include <assert.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define WIDTH 256
#define ROUNDS 4096

#ifdef __cplusplus
#include "trainsteps.hpp"
using namespace trainsteps;

template<class E, class F> static void rejects(F fn) {
    try {
        fn();
    } catch (const E&) {
        return;
    }
    assert(false);
}

static void failures(void) {
    using Bad = std::invalid_argument;
    using Limit = std::out_of_range;
    using Length = std::length_error;
    rejects<Length>([] { Accumulator a(0); });
    rejects<Length>([] { Accumulator a(max_size + 1); });
    rejects<Length>([] { Accumulator a(State{1, {1, 0}, {0}}); });
    rejects<Limit>([] { Accumulator a(State{max_count + 1, {1}, {0}}); });
    rejects<Bad>([] { Accumulator a(State{0, {1}, {0}}); });
    rejects<Bad>([] { Accumulator a(State{1, {DBL_MAX}, {DBL_MAX}}); });
    rejects<Bad>([] { Accumulator a(State{1, {0}, {NAN}}); });
    rejects<Bad>([] { learning_rate(0, NAN); });
    rejects<Bad>([] { learning_rate(0, 1, 0, 0, 2); });
    rejects<Bad>([] { learning_rate(0, 1, 0, 0, 0, static_cast<Mode>(5)); });
    rejects<Limit>([] { learning_rate(max_count, 1); });
    rejects<Limit>([] { learning_rate(1, 1, max_count, 1); });
    rejects<std::range_error>([] { learning_rate(0, DBL_TRUE_MIN, 3); });
    Accumulator a(2);
    rejects<Bad>([&] { a.mean(); });
    a.add({3, 4}, 2);
    rejects<Length>([&] { a.add({1}); });
    rejects<Bad>([&] { a.add({1, 2}, 0); });
    rejects<Bad>([&] { a.add({4, INFINITY}); });
    rejects<Limit>([&] { a.add({1, 2}, max_count); });
    rejects<std::overflow_error>([&] { a.add({1, DBL_MAX}, 2); });
    assert(a.weight() == 2 && a.mean() == Vector({3, 4}));
    a.clear();
    assert(!a.weight());
    a.add({1, -1}, max_count);
    assert(a.mean() == Vector({1, -1}));
    rejects<Limit>([&] { a.add({1, 2}); });
}

static void bench(void) {
    Accumulator a(WIDTH);
    Vector g(WIDTH);
    double checksum = 0;
    for (uint64_t k = 0; k < ROUNDS; ++k) {
        g[0] = static_cast<double>(k % 13);
        a.add(g, k % 7 + 1);
        if (k % 8 == 7) {
            const double rate = learning_rate(k / 8, 1, 32, 480, 0.1, Mode::cosine);
            checksum += rate * a.mean()[0];
            a.clear();
        }
    }
    printf("%.17g\n", checksum);
}
#else
#include "trainsteps.h"

static void failures(void) {
    ts_acc *a = NULL;
    double out[] = {42, 9}, g[] = {3, 4}, zeros[] = {0, 0};
    uint64_t weight = 0;
    assert(ts_create(NULL, 1) == TS_INVALID);
    assert(ts_create(&a, 0) == TS_INVALID);
    assert(ts_create(&a, SIZE_MAX) == TS_LIMIT);
    assert(ts_clear(NULL) == TS_INVALID);
    assert(ts_restore(&a, 2, 0, g, zeros) == TS_INVALID);
    assert(ts_restore(&a, 2, TS_MAX_COUNT + 1, g, zeros) == TS_LIMIT);
    assert(ts_restore(&a, 2, 1, NULL, zeros) == TS_INVALID);
    assert(ts_rate(0, 1, 0, 0, 0, TS_LINEAR, NULL) == TS_INVALID);
    assert(ts_rate(0, NAN, 0, 0, 0, TS_LINEAR, out) == TS_INVALID);
    assert(ts_rate(0, 1, 0, 0, 2, TS_LINEAR, out) == TS_INVALID);
    assert(ts_rate(0, 1, 0, 0, 0, (ts_mode)7, out) == TS_INVALID);
    assert(ts_rate(0, DBL_TRUE_MIN, 3, 0, 0, TS_LINEAR, out) == TS_RANGE);
    assert(ts_rate(TS_MAX_COUNT, 1, 0, 0, 0, TS_LINEAR, out) == TS_LIMIT);
    assert(ts_rate(0, 1, TS_MAX_COUNT, 1, 0, TS_LINEAR, out) == TS_LIMIT);
    assert(out[0] == 42);
    assert(ts_create(&a, 2) == TS_OK);
    assert(ts_create(&a, 2) == TS_INVALID);
    assert(ts_mean(a, 2, out) == TS_INVALID && out[0] == 42 && out[1] == 9);
    assert(ts_add(a, 2, g, 2) == TS_OK);
    assert(ts_add(a, 1, g, 3) == TS_INVALID);
    assert(ts_add(a, 2, NULL, 1) == TS_INVALID);
    assert(ts_add(a, 2, g, 0) == TS_INVALID);
    assert(ts_add(a, 2, g, TS_MAX_COUNT) == TS_LIMIT);
    g[1] = NAN;
    assert(ts_add(a, 2, g, 1) == TS_INVALID);
    g[1] = DBL_MAX;
    assert(ts_add(a, 2, g, 2) == TS_RANGE);
    assert(ts_mean(a, 2, out) == TS_OK && out[0] == 3 && out[1] == 4);
    assert(ts_export(a, 2, &weight, out, out) == TS_INVALID);
    assert(ts_export(a, 2, &weight, out, zeros) == TS_OK && weight == 2);
    assert(ts_clear(a) == TS_OK);
    assert(ts_mean(a, 2, out) == TS_INVALID);
    g[0] = 1;
    g[1] = -1;
    assert(ts_add(a, 2, g, TS_MAX_COUNT) == TS_OK);
    assert(ts_mean(a, 2, out) == TS_OK && out[0] == 1 && out[1] == -1);
    assert(ts_add(a, 2, g, 1) == TS_LIMIT);
    ts_destroy(a);
    a = NULL;
    g[1] = DBL_MAX;
    assert(ts_restore(&a, 2, 1, g, g) == TS_INVALID && !a);
    g[1] = INFINITY;
    assert(ts_restore(&a, 2, 1, g, zeros) == TS_INVALID && !a);
    ts_destroy(NULL);
}

static void bench(void) {
    ts_acc *a = NULL;
    assert(ts_create(&a, WIDTH) == TS_OK);
    double g[WIDTH] = {0}, mean[WIDTH], checksum = 0;
    for (uint64_t k = 0; k < ROUNDS; ++k) {
        g[0] = (double)(k % 13);
        assert(ts_add(a, WIDTH, g, k % 7 + 1) == TS_OK);
        if (k % 8 == 7) {
            double rate;
            assert(ts_rate(k / 8, 1, 32, 480, 0.1, TS_COSINE, &rate) == TS_OK);
            assert(ts_mean(a, WIDTH, mean) == TS_OK);
            checksum += rate * mean[0];
            assert(ts_clear(a) == TS_OK);
        }
    }
    printf("%.17g\n", checksum);
    ts_destroy(a);
}
#endif

static void schedule(void) {
    uint64_t step, warmup, decay;
    double peak, floor_rate;
    int mode;
    assert(scanf("%" SCNu64 " %lf %" SCNu64 " %" SCNu64 " %lf %d",
                 &step, &peak, &warmup, &decay, &floor_rate, &mode) == 6);
#ifdef __cplusplus
    const double rate = learning_rate(step, peak, warmup, decay, floor_rate,
                                      mode ? Mode::cosine : Mode::linear);
#else
    double rate;
    assert(ts_rate(step, peak, warmup, decay, floor_rate,
                   mode ? TS_COSINE : TS_LINEAR, &rate) == TS_OK);
#endif
    printf("%.17g\n", rate);
}

static void update(void) {
    size_t n;
    uint64_t old, weight;
    double sum[64], errors[64], gradient[64];
    assert(scanf("%zu %" SCNu64 " %" SCNu64, &n, &old, &weight) == 3 && n && n <= 64);
    for (size_t i = 0; i < n; ++i) assert(scanf("%lf", &sum[i]) == 1);
    for (size_t i = 0; i < n; ++i) assert(scanf("%lf", &errors[i]) == 1);
    for (size_t i = 0; i < n; ++i) assert(scanf("%lf", &gradient[i]) == 1);
#ifdef __cplusplus
    Accumulator a(State{old, Vector(sum, sum + n), Vector(errors, errors + n)});
    a.add(Vector(gradient, gradient + n), weight);
    const State result = a.state();
    const auto mean = a.mean();
    std::copy(result.total.begin(), result.total.end(), sum);
    std::copy(result.correction.begin(), result.correction.end(), errors);
    old = result.weight;
#else
    ts_acc *a = NULL;
    double mean[64];
    assert(ts_restore(&a, n, old, sum, errors) == TS_OK);
    assert(ts_add(a, n, gradient, weight) == TS_OK);
    assert(ts_export(a, n, &old, sum, errors) == TS_OK);
    assert(ts_mean(a, n, mean) == TS_OK);
    ts_destroy(a);
#endif
    printf("%" PRIu64, old);
    for (size_t i = 0; i < n; ++i) printf(" %.17g", sum[i]);
    for (size_t i = 0; i < n; ++i) printf(" %.17g", errors[i]);
    for (size_t i = 0; i < n; ++i) printf(" %.17g", mean[i]);
    putchar('\n');
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--bench")) {
        bench();
        return 0;
    }
    failures();
    char op;
    while (scanf(" %c", &op) == 1) {
        if (op == 'R') schedule();
        else {
            assert(op == 'A');
            update();
        }
    }
    return 0;
}
