#include "plugin.h"
#include <cstddef>

static int linear(const float *x, const float *w, float *y,
                  uint32_t b, uint32_t m, uint32_t k) {
    if (!x || !w || !y || !b || !m || !k) return 1;
    for (size_t i=0; i<b; ++i)
        for (size_t j=0; j<m; ++j) {
            float sum = 0;
            for (size_t t=0; t<k; ++t) {
#ifdef ALTERNATE
                size_t p = k-1-t;
#else
                size_t p = t;
#endif
                sum += x[i*k+p]*w[j*k+p];
            }
            y[i*m+j] = sum;
        }
    return 0;
}

extern "C" const KernelV1 *kernel_v1() {
    static const KernelV1 api = {
#ifdef BAD_VERSION
        2,
#else
        1,
#endif
#ifdef ALTERNATE
        "alternate",
#else
        "cpu_ref",
#endif
        "cpu", "dense", linear
    };
    return &api;
}
