#include "sdk/apinfer_plugin.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <list>
#include <new>
#include <vector>

namespace {
using Desc = ApInferDesc;
struct Tensor {
    Desc d;
    std::vector<float> data;
    Tensor(const Desc& desc, size_t count) : d(desc), data(count) {}
    size_t bytes() const { return data.size() * sizeof(float); }
};

// The adapter and the direct benchmark use these exact two local functions.
// Prevent cloning/specializing their loops for the small benchmark shape.
[[gnu::noinline]] void linear(const float* x, const float* w, float* y,
                              size_t rows, size_t n, size_t k) {
    for (size_t r = 0; r < rows; ++r)
        for (size_t j = 0; j < n; ++j) {
            float sum = 0;
            for (size_t i = 0; i < k; ++i) sum += x[r*k+i] * w[j*k+i];
            y[r*n+j] = sum;
        }
}
[[gnu::noinline]] void relu(const float* x, float* y, size_t count) {
    for (size_t i = 0; i < count; ++i) y[i] = std::max(x[i], 0.f);
}

size_t elements(const Desc& d) {
    if (!d.rank || d.rank > APINFER_MAX_RANK) return 0;
    size_t count = 1;
    for (uint32_t i = 0; i < d.rank; ++i) {
        if (!d.shape[i] || d.shape[i] > PTRDIFF_MAX / sizeof(float) / count) return 0;
        count *= d.shape[i];
    }
    return count;
}

struct Context {
    std::list<Tensor> live;
    uint64_t current = 0, peak = 0;
    const char* error = "";
    int fail(const char* why) { error = why; return 1; }
    Tensor* get(void* h) {
        for (auto& t : live) if (&t == h) return &t;
        return nullptr;
    }
    Tensor* create(const Desc& desc, size_t count) noexcept {
        try {
            auto& t = live.emplace_back(desc, count);
            current += t.bytes();
            peak = std::max(peak, current);
            return &t;
        } catch (...) {
            fail("cpu-ref: tensor allocation failed");
            return nullptr;
        }
    }
};
int open(void** out, char* err, size_t cap) noexcept {
    if (out && (*out = new(std::nothrow) Context)) return 0;
    if (err && cap) std::snprintf(err, cap, "cpu-ref: cannot create context");
    return 1;
}
void close(void* ctx) { delete static_cast<Context*>(ctx); }
const char* error(void* ctx) {
    return ctx ? static_cast<Context*>(ctx)->error : "cpu-ref: null context";
}
int load(void* ctx, const void* src, size_t bytes, const Desc* d, const char* layout,
         const char* attrs, const void* meta, size_t meta_bytes, void** out) {
    if (!ctx) return 1;
    auto& c = *static_cast<Context*>(ctx);
    if (!src || !out || !d) return c.fail("load: null argument");
    if (!layout || std::strcmp(layout, "dense")) return c.fail("layout: expected dense");
    if (!attrs || *attrs || meta || meta_bytes) return c.fail("load: unsupported attrs or metadata");
    if (d->dtype != APINFER_F32) return c.fail("dtype: expected f32");
    const size_t count = elements(*d);
    if (!count) return c.fail("shape: invalid rank, zero extent or overflow");
    if (bytes != count * sizeof(float)) return c.fail("load: incorrect byte count");
    auto* t = c.create(*d, count);
    if (!t) return 1;
    std::memcpy(t->data.data(), src, bytes);
    *out = t;
    return 0;
}
int read(void* ctx, void* handle, void* dst, size_t bytes) {
    if (!ctx) return 1;
    auto& c = *static_cast<Context*>(ctx);
    auto* t = c.get(handle);
    if (!t || !dst) return c.fail("read: invalid handle or destination");
    if (bytes != t->bytes()) return c.fail("read: incorrect byte count");
    std::memcpy(dst, t->data.data(), bytes);
    return 0;
}
void release(void* ctx, void* handle) {
    if (!ctx) return;
    auto& c = *static_cast<Context*>(ctx);
    for (auto i = c.live.begin(); i != c.live.end(); ++i)
        if (&*i == handle) {
            c.current -= i->bytes();
            c.live.erase(i);
            return;
        }
}
int call(void* ctx, const char* op, void* const* args, uint32_t n, const char* attrs,
         void** out, Desc* desc) {
    if (!ctx) return 1;
    auto& c = *static_cast<Context*>(ctx);
    if (!op || !args || !desc || !out) return c.fail("call: null argument");
    if (!attrs || *attrs) return c.fail("call: unsupported attrs");
    const bool mat = !std::strcmp(op, "linear");
    if (!mat && std::strcmp(op, "relu")) return c.fail("op: expected linear or relu");
    if (n != (mat ? 2u : 1u)) return c.fail("op: wrong input count");
    auto* x = c.get(args[0]);
    auto* w = mat ? c.get(args[1]) : nullptr;
    if (!x || (mat && !w)) return c.fail("call: invalid input handle");
    auto d = x->d;
    const auto k = d.shape[d.rank-1];
    if (mat) {
        if (w->d.rank != 2 || w->d.shape[1] != k) return c.fail("shape: linear needs W[N,K]");
        d.shape[d.rank-1] = w->d.shape[0];
    }
    const size_t count = elements(d);
    if (!count) return c.fail("shape: output overflow");
    auto* y = c.create(d, count);
    if (!y) return 1;
    if (mat) linear(x->data.data(), w->data.data(), y->data.data(),
                    x->data.size()/k, w->d.shape[0], k);
    else relu(x->data.data(), y->data.data(), count);
    *out = y;
    *desc = d;
    return 0;
}
int sync(void* ctx) { return ctx ? 0 : 1; } // host functions return synchronously
int memory(void* ctx, uint64_t* current, uint64_t* peak) {
    if (!ctx) return 1;
    auto& c = *static_cast<Context*>(ctx);
    if (!current || !peak) return c.fail("memory: null output");
    *current = c.current;
    *peak = c.peak;
    return 0;
}
} // namespace

extern "C" const ApInferBackendV1* apinfer_backend_v1() {
    static const ApInferBackendV1 api = {
        APINFER_ABI, sizeof(ApInferBackendV1), "cpu-ref", "1.0.0", "cpu",
        open, close, error, load, read, release, call, sync, memory
    };
    return &api;
}

// C: benchmark-only entry, linked by cpu-check. Fixed source-mlp tensors.
// W1/W2 resident, copy X in and Y out each invocation; no dispatch table.
extern "C" int apinfer_source_mlp_direct(void* ctx, void* first, void* second,
                                         const float* src, float* dst) noexcept {
    if (!ctx) return 1;
    auto& c = *static_cast<Context*>(ctx);
    const auto* w1 = c.get(first);
    const auto* w2 = c.get(second);
    if (!src || !dst || !w1 || !w2 || w1->d.rank != 2 || w2->d.rank != 2 ||
        w1->d.shape[0] != 12 || w1->d.shape[1] != 32 ||
        w2->d.shape[0] != 2 || w2->d.shape[1] != 12)
        return c.fail("direct: expected source-mlp weights [12,32], [2,12]");
    try {
        std::vector<float> x(8*32), h(8*12), r(8*12), y(8*2);
        std::memcpy(x.data(), src, x.size()*sizeof(float));
        linear(x.data(), w1->data.data(), h.data(), 8, 12, 32);
        relu(h.data(), r.data(), r.size());
        linear(r.data(), w2->data.data(), y.data(), 8, 2, 12);
        std::memcpy(dst, y.data(), y.size()*sizeof(float));
        return 0;
    } catch (...) {
        return c.fail("direct: allocation failed");
    }
}
