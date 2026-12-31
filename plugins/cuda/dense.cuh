#pragma once
#include <cstdint>
#include <cstddef>

namespace apcuda {
#ifdef __CUDACC__
#define AP_DENSE_FN __host__ __device__ inline
#else
#define AP_DENSE_FN inline
#endif
// Caller checks nonzero dimensions and byte products before launch.
AP_DENSE_FN float dot(const float* x, const float* w, size_t i, size_t n, size_t k) {
    x += (i / n) * k;
    w += (i % n) * k;
    float sum = 0;
    for (size_t j = 0; j < k; ++j) sum += x[j] * w[j];
    return sum;
}
AP_DENSE_FN float relu(float x) { return x < 0 ? 0.f : x; }
#undef AP_DENSE_FN

#ifdef __CUDACC__
template<bool Linear>
__global__ void dense(const float* x, const float* w, float* y,
                      size_t count, size_t n, size_t k) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += size_t(gridDim.x) * blockDim.x) {
        if constexpr (Linear) y[i] = dot(x, w, i, n, k);
        else y[i] = relu(x[i]);
    }
}
#endif
}
