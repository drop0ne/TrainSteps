/* TrainSteps 0.1.0, C11 header only. */
#ifndef TRAINSTEPS_010_H
#define TRAINSTEPS_010_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define TS_MAX_COUNT UINT64_C(9007199254740991)
#define TS_MAX_SIZE UINT32_C(1048576)

typedef enum { TS_LINEAR, TS_COSINE } ts_mode;
typedef enum { TS_OK, TS_INVALID, TS_LIMIT, TS_RANGE, TS_NOMEM } ts_status;

/* step counts completed optimizer updates, starting at zero. */
static inline ts_status ts_rate(uint64_t step, double peak, uint64_t warmup,
                                uint64_t decay, double floor_rate, ts_mode mode,
                                double *out) {
    const uint64_t top = warmup ? warmup : 1;
    if (!out || !isfinite(peak) || peak <= 0 || !isfinite(floor_rate) ||
        floor_rate < 0 || floor_rate > peak || (mode != TS_LINEAR && mode != TS_COSINE))
        return TS_INVALID;
    if (step >= TS_MAX_COUNT || top > TS_MAX_COUNT || decay > TS_MAX_COUNT - top)
        return TS_LIMIT;
    const uint64_t update = step + 1;
    double result = peak;
    if (update < top) {
        result = peak * ((double)update / (double)top);
    } else if (decay && update >= top + decay) {
        *out = floor_rate;
        return TS_OK;
    } else if (decay && update > top) {
        double frac = (double)(top + decay - update) / (double)decay;
        if (mode == TS_COSINE) {
            const double s = sin(1.57079632679489661923 * frac);
            frac = s * s;
        }
        result = floor_rate + (peak - floor_rate) * frac;
    }
    if (!isfinite(result) || result == 0) return TS_RANGE;
    *out = result < peak ? result : peak;
    return TS_OK;
}

/* Private layout. total, correction, staged total, staged correction. */
typedef struct {
    size_t n;
    uint64_t weight;
    double data[];
} ts_acc;

static inline ts_status ts_clear(ts_acc *a) {
    if (!a) return TS_INVALID;
    a->weight = 0;
    for (size_t i = 0; i < 2 * a->n; ++i) a->data[i] = 0;
    return TS_OK;
}

static inline ts_status ts_create(ts_acc **out, size_t n) {
    if (!out || *out || !n) return TS_INVALID;
    if (n > TS_MAX_SIZE || n > (SIZE_MAX - sizeof(ts_acc)) / sizeof(double) / 4)
        return TS_LIMIT;
    ts_acc *a = malloc(sizeof(*a) + n * 4 * sizeof(double));
    if (!a) return TS_NOMEM;
    a->n = n;
    (void)ts_clear(a);
    *out = a;
    return TS_OK;
}

static inline void ts_destroy(ts_acc *a) {
    free(a);
}

static inline ts_status ts_add(ts_acc *a, size_t n, const double *g, uint64_t weight) {
    if (!a || n != a->n || !g || !weight) return TS_INVALID;
    if (weight > TS_MAX_COUNT - a->weight) return TS_LIMIT;
    double *stage = a->data + 2 * n;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(g[i])) return TS_INVALID;
        const double x = a->data[i], y = g[i] * (double)weight, z = x + y;
        const double error = fabs(x) >= fabs(y) ? (x - z) + y : (y - z) + x;
        const double corr = a->data[n + i] + error;
        if (!isfinite(z + corr)) return TS_RANGE;
        stage[i] = z;
        stage[n + i] = corr;
    }
    memcpy(a->data, stage, 2 * n * sizeof(double));
    a->weight += weight;
    return TS_OK;
}

static inline ts_status ts_mean(const ts_acc *a, size_t n, double *out) {
    if (!a || a->n != n || !out || !a->weight) return TS_INVALID;
    for (size_t i = 0; i < n; ++i)
        out[i] = (a->data[i] + a->data[n + i]) / (double)a->weight;
    return TS_OK;
}

static inline ts_status ts_export(const ts_acc *a, size_t n, uint64_t *weight,
                                  double *total, double *correction) {
    if (!a || n != a->n || !weight || !total || !correction || total == correction)
        return TS_INVALID;
    *weight = a->weight;
    memcpy(total, a->data, n * sizeof(double));
    memcpy(correction, a->data + n, n * sizeof(double));
    return TS_OK;
}

static inline ts_status ts_restore(ts_acc **out, size_t n, uint64_t weight,
                                   const double *total, const double *correction) {
    if (!out || *out || !total || !correction) return TS_INVALID;
    if (weight > TS_MAX_COUNT) return TS_LIMIT;
    ts_acc *a = NULL;
    const ts_status rc = ts_create(&a, n);
    if (rc != TS_OK) return rc;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(total[i] + correction[i]) ||
            (!weight && (total[i] != 0 || correction[i] != 0))) {
            ts_destroy(a);
            return TS_INVALID;
        }
    }
    a->weight = weight;
    memcpy(a->data, total, n * sizeof(double));
    memcpy(a->data + n, correction, n * sizeof(double));
    *out = a;
    return TS_OK;
}

#endif
