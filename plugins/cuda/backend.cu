#include <cuda_runtime.h>
#include "sdk/apinfer_plugin.h"
#include "dense.cuh"
#include <cstdio>
#include <cstring>
#include <new>

namespace {
struct Tensor {
    Tensor* next;
    ApInferDesc desc;
    size_t bytes;
    float* ptr;
};
struct Context {
    Tensor* head{};
    uint64_t current{}, peak{};
    char message[256]{};
    int fail(const char* msg) {
        std::snprintf(message,sizeof message,"%s",msg);
        return 1;
    }
    int check(cudaError_t rc) {
        return rc == cudaSuccess ? 0 : fail(cudaGetErrorString(rc));
    }
    Tensor* find(void* h) {
        for (auto t=head; t; t=t->next) if (t==h) return t;
        return nullptr;
    }
    Tensor* allocate(const ApInferDesc& d,size_t expected=0) {
        if (d.dtype!=APINFER_F32 || !d.rank || d.rank>APINFER_MAX_RANK) {
            fail("expected f32 rank 1..8"); return nullptr;
        }
        size_t bytes=sizeof(float);
        for (unsigned i=0;i<d.rank;i++) {
            if (!d.shape[i] || d.shape[i]>SIZE_MAX/bytes) {
                fail("zero or overflowing dimension"); return nullptr;
            }
            bytes*=d.shape[i];
        }
        if (expected && expected!=bytes) {
            fail("wrong dense byte count"); return nullptr;
        }
        auto t=new(std::nothrow) Tensor{head,d,bytes,nullptr};
        if (!t) { fail("host allocation failed"); return nullptr; }
        if (check(cudaMalloc(&t->ptr,bytes))) { delete t; return nullptr; }
        head=t;
        current+=bytes;
        if (peak<current) peak=current;
        return t;
    }
    void drop(void* h) {
        auto link=&head;
        while (*link && *link!=h) link=&(*link)->next;
        if (!*link) return;
        auto t=*link;
        *link=t->next;
        current-=t->bytes;
        check(cudaFree(t->ptr));
        delete t;
    }
};
int start(void** out,char* err,size_t cap) {
    if (!out) return 1;
    *out=nullptr;
    int count=0;
    auto rc=cudaGetDeviceCount(&count);
    if (rc==cudaSuccess && count) rc=cudaFree(nullptr);
    if (rc==cudaSuccess && count) *out=new(std::nothrow) Context;
    if (*out) return 0;
    if (err && cap) std::snprintf(err,cap,"%s",rc!=cudaSuccess ? cudaGetErrorString(rc)
                                        : count ? "host allocation failed" : "no CUDA device");
    return 1;
}
void stop(void* p) {
    auto c=static_cast<Context*>(p);
    if (!c) return;
    while(c->head) c->drop(c->head);
    delete c;
}
int load(void* p,const void* data,size_t bytes,const ApInferDesc* d,const char* layout,
         const char* attrs,const void*,size_t meta_bytes,void** out) {
    auto& c=*static_cast<Context*>(p);
    if (!out) return c.fail("missing output");
    *out=nullptr;
    if (!data || !bytes || !d || !layout || std::strcmp(layout,"dense") ||
        (attrs && *attrs) || meta_bytes) return c.fail("expected dense data without metadata");
    auto t=c.allocate(*d,bytes);
    if (!t) return 1;
    if (c.check(cudaMemcpy(t->ptr,data,bytes,cudaMemcpyHostToDevice))) {
        c.drop(t); return 1;
    }
    *out=t; return 0;
}
int readback(void* p,void* h,void* out,size_t bytes) {
    auto& c=*static_cast<Context*>(p);
    auto t=c.find(h);
    if (!t || !out || t->bytes!=bytes) return c.fail("bad read handle or size");
    return c.check(cudaMemcpy(out,t->ptr,bytes,cudaMemcpyDeviceToHost));
}
int call(void* p,const char* op,void* const* args,uint32_t argc,const char* attrs,
         void** out,ApInferDesc* desc) {
    auto& c=*static_cast<Context*>(p);
    if (!out) return c.fail("missing output");
    *out=nullptr;
    if (!op || !desc || !args || (attrs && *attrs)) return c.fail("invalid call or attributes");
    bool linear=!std::strcmp(op,"linear");
    if (!linear && std::strcmp(op,"relu")) return c.fail("unsupported operation");
    if (argc!=(linear?2u:1u)) return c.fail("wrong input count");
    auto x=c.find(args[0]);
    auto w=linear?c.find(args[1]):nullptr;
    if (!x || (linear && !w)) return c.fail("unknown tensor handle");
    auto d=x->desc;
    size_t k=d.shape[d.rank-1];
    if (linear) {
        if (w->desc.rank!=2 || w->desc.shape[1]!=k) return c.fail("linear requires W[N,K]");
        d.shape[d.rank-1]=w->desc.shape[0];
    }
    auto y=c.allocate(d);
    if (!y) return 1;
    size_t count=y->bytes/sizeof(float);
    unsigned blocks=count>65535*256 ? 65535 : unsigned((count+255)/256);
    if (linear)
        apcuda::dense<true><<<blocks,256>>>(x->ptr,w->ptr,y->ptr,count,d.shape[d.rank-1],k);
    else
        apcuda::dense<false><<<blocks,256>>>(x->ptr,nullptr,y->ptr,count,0,0);
    if (c.check(cudaGetLastError())) { c.drop(y); return 1; }
    *out=y; *desc=d; return 0;
}
const ApInferBackendV1 api{
    APINFER_ABI,sizeof(ApInferBackendV1),"cuda","1.0.0","cuda",start,stop,
    [](void* p)->const char* { return static_cast<Context*>(p)->message; },
    load,readback,[](void* p,void* h){ static_cast<Context*>(p)->drop(h); },call,
    [](void* p){ return static_cast<Context*>(p)->check(cudaDeviceSynchronize()); },
    [](void* p,uint64_t* cur,uint64_t* peak){
        auto& c=*static_cast<Context*>(p);
        if (!cur || !peak) return c.fail("missing memory outputs");
        *cur=c.current; *peak=c.peak; return 0;
    }
};
}
extern "C" const ApInferBackendV1* apinfer_backend_v1() { return &api; }
