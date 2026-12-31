#pragma once
/* apinfer plugin ABI, version 1. C only: no C++ types, exceptions or ownership cross it.
 *
 * A package is a directory holding plugin.manifest and one shared library, which exports
 *     const ApInferBackendV1 *apinfer_backend_v1(void);
 * The host reads only the manifest to discover a package. It opens the library after the
 * package has been selected, so static constructors must not be relied on for discovery.
 *
 * Functions returning int return 0 on success. After a failure, error(ctx) describes it
 * until the next call on ctx. A context is used by one thread at a time.
 *
 * Operators, all row-major. K is the last axis of x:
 *     linear  (x[...,K], W[N,K]) -> [...,N]     no bias; W may use a non-dense layout
 *     relu    (x) -> same shape
 *     softmax (x) -> same shape, over the last axis (optional)
 * A plugin may declare other operators; the host then trusts the shape it returns. */
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define APINFER_ABI 1u
#define APINFER_MAX_RANK 8
enum { APINFER_F32 = 1, APINFER_I32 = 2 };

typedef struct {
    uint32_t dtype, rank;
    uint64_t shape[APINFER_MAX_RANK];          /* logical shape, also for packed layouts */
} ApInferDesc;

typedef struct {
    uint32_t abi, struct_size;                 /* APINFER_ABI, sizeof(ApInferBackendV1) */
    const char *id, *version, *device;         /* equal to the manifest */
    /* Probe the device and create a context. On failure write the reason to err. */
    int (*open)(void **ctx, char *err, size_t cap);
    void (*close)(void *ctx);
    const char *(*error)(void *ctx);
    /* Copy host data in. The host may free data and meta on return. layout is "dense" or a
     * name from the manifest; attrs is "k=v;k=v" or ""; meta is an opaque side table. */
    int (*load)(void *ctx, const void *data, size_t nbytes, const ApInferDesc *desc,
                const char *layout, const char *attrs, const void *meta, size_t meta_bytes,
                void **handle);
    /* Wait for the value, then copy it out as dense. nbytes must be its exact size. */
    int (*read)(void *ctx, void *handle, void *out, size_t nbytes);
    void (*release)(void *ctx, void *handle);
    /* May return before the work finishes. Never modifies its inputs. */
    int (*call)(void *ctx, const char *op, void *const *inputs, uint32_t count,
                const char *attrs, void **out, ApInferDesc *out_desc);
    int (*sync)(void *ctx);
    int (*memory)(void *ctx, uint64_t *current, uint64_t *peak);   /* device bytes held */
} ApInferBackendV1;

const ApInferBackendV1 *apinfer_backend_v1(void);

#ifdef __cplusplus
}
#endif
