#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
/* Dense FP32 row-major X[B,K], W[M,K], Y[B,M]. Return zero on success.
   No exceptions or ownership transfer across the boundary. */
typedef struct {
    uint32_t abi;
    const char *id, *device, *layout;
    int (*linear)(const float *, const float *, float *, uint32_t, uint32_t, uint32_t);
} KernelV1;
const KernelV1 *kernel_v1(void);
#ifdef __cplusplus
}
#endif
