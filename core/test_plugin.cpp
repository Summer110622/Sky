// Test fixture, not a product: scalar kernels, a load log, and faults chosen by MODE_<id>.
#include "sdk/apinfer_plugin.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifndef ID
#define ID "alpha"
#endif
namespace {
struct Value { ApInferDesc desc; std::vector<float> data; };
std::string message;
long live = 0;
void log(const char *what) {
    if (auto path = std::getenv("APINFER_TEST_LOG"))
        if (auto f = std::fopen(path, "a")) { std::fprintf(f, "%s %s\n", what, ID); std::fclose(f); }
}
bool mode(const char *m) { auto v = std::getenv("MODE_" ID); return v && !std::strcmp(v, m); }
struct OnLoad { OnLoad() { log("loaded"); } } on_load;

int open(void **ctx, char *err, size_t cap) {
    if (mode("open")) { std::snprintf(err, cap, "no device"); return 1; }
    *ctx = &live;
    return 0;
}
void close(void *) { log(live ? "leaked" : "closed"); }
const char *error(void *) { return message.c_str(); }
int load(void *, const void *data, size_t n, const ApInferDesc *d, const char *layout, const char *,
         const void *, size_t, void **out) {
    if (std::strcmp(layout, "dense")) { message = "layout"; return 1; }
    auto v = new Value{*d, std::vector<float>(n/4)};
    std::memcpy(v->data.data(), data, n);
    *out = v; ++live;
    return 0;
}
int read(void *, void *h, void *out, size_t n) {
    auto &v = *static_cast<Value *>(h);
    if (n!=v.data.size()*4) { message = "size"; return 1; }
    std::memcpy(out, v.data.data(), n);
    return 0;
}
void release(void *, void *h) { delete static_cast<Value *>(h); --live; }
int call(void *, const char *op, void *const *in, uint32_t, const char *, void **out, ApInferDesc *od) {
    if (mode("call")) { message = "injected failure"; return 1; }
    auto &x = *static_cast<Value *>(in[0]);
    auto y = new Value(x);
    if (!std::strcmp(op, "relu")) { for (auto &v : y->data) v = v>0 ? v : 0; }
    else {
        auto &w = *static_cast<Value *>(in[1]);
        const size_t k = w.desc.shape[1], n = w.desc.shape[0], b = x.data.size()/k;
        y->desc.shape[x.desc.rank-1] = n;
        y->data.assign(b*n, 0);
        for (size_t i=0; i<b; ++i) for (size_t j=0; j<n; ++j) for (size_t t=0; t<k; ++t)
            y->data[i*n+j] += x.data[i*k+t]*w.data[j*k+t];
    }
    if (mode("shape")) y->desc.shape[0] += 1;
    *od = y->desc; *out = y; ++live;
    return 0;
}
int sync(void *) { return 0; }
int memory(void *, uint64_t *c, uint64_t *p) { *c = *p = 0; return 0; }
}
extern "C" const ApInferBackendV1 *apinfer_backend_v1() {
    static ApInferBackendV1 api;
    api = {mode("abi") ? 2u : APINFER_ABI, sizeof api, mode("id") ? "other" : ID, "1.0.0", "cpu",
           open, close, error, load, read, release, call, sync, memory};
    return &api;
}
