#include "trainsteps.h"
#include <stdio.h>

int main(void) {
    const double first[] = {1, 4}, last[] = {5, -4};
    double mean[2], rate;
    ts_acc *a = NULL;
    if (ts_create(&a, 2) || ts_add(a, 2, first, 3) || ts_add(a, 2, last, 1) ||
        ts_mean(a, 2, mean) || ts_rate(0, 0.1, 2, 4, 0.01, TS_LINEAR, &rate)) {
        ts_destroy(a);
        return 1;
    }
    ts_destroy(a);
    printf("C %g %g %g\n", mean[0], mean[1], rate);
    return mean[0] != 2 || mean[1] != 2 || rate != 0.05;
}
