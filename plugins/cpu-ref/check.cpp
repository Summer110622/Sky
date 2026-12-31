// Independent SDK check and C benchmark. No core/ or GPU dependencies.
#include "sdk/apinfer_plugin.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

extern "C" int apinfer_source_mlp_direct(void*, void*, void*, const float*, float*) noexcept;

namespace {
using Scores = std::array<float, 16>;
void require(bool ok, const char* detail) {
    if (!ok) throw std::runtime_error(detail);
}
template<size_t N> void read_values(std::istream& in, std::array<float, N>& values) {
    for (auto& v : values) require((in >> v) && std::isfinite(v), "invalid/missing float");
}
void end(std::istream& in) {
    in >> std::ws;
    require(in.eof() && !in.bad(), "trailing data");
}
using Clock = std::chrono::steady_clock;
using Times = std::array<double, 100>;
void report(const char* name, Times t) {
    std::sort(t.begin(), t.end());
    std::cout << name << " warmup=10 repeats=100 p50_ns=" << (t[49]+t[50])/2
              << " p95_ns=" << t[94] << " max_ns=" << t.back() << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    require(argc == 2, "usage: cpu-check examples/source-mlp");
    const std::filesystem::path dir(argv[1]);
    std::ifstream model(dir/"model.txt"), expected(dir/"expected.txt");
    unsigned b,k,h,n;
    require((model >> b >> k >> h >> n) && b==8 && k==32 && h==12 && n==2,
            "expected source-mlp B=8 K=32 H=12 N=2");
    std::array<float, 256> x;
    std::array<float, 384> w1;
    std::array<float, 24> w2;
    Scores ref;
    read_values(model, x);
    read_values(model, w1);
    read_values(model, w2);
    read_values(expected, ref);
    end(model);
    end(expected);

    const auto* api = apinfer_backend_v1();
    require(api && api->abi == APINFER_ABI && api->struct_size >= sizeof(*api) &&
            !std::strcmp(api->id,"cpu-ref") && !std::strcmp(api->device,"cpu") &&
            !std::strcmp(api->version,"1.0.0"), "bad CPU API");
    void* ctx = nullptr;
    char err[200]{};
    require(api->open(&ctx,err,sizeof(err))==0, err);
    std::unique_ptr<void, decltype(api->close)> owner(ctx, api->close);
    auto check = [&](int rc) { if (rc) throw std::runtime_error(api->error(ctx)); };
    auto load = [&](const auto& values, unsigned rows, unsigned cols) {
        ApInferDesc d{APINFER_F32,2,{rows,cols}};
        void* t = nullptr;
        check(api->load(ctx,values.data(),values.size()*sizeof(float),&d,"dense","",nullptr,0,&t));
        return t;
    };
    auto* a = load(w1,h,k);
    auto* z = load(w2,n,h);
    int rejected = 0;
    auto reject = [&](int rc, const char* why) {
        require(rc && std::strstr(api->error(ctx),why), "expected rejection with reason");
        ++rejected;
    };
    void* out = nullptr;
    ApInferDesc desc{APINFER_F32,2,{8,32}};
    auto bad_load = [&](ApInferDesc d, const char* layout, size_t bytes, const char* why) {
        reject(api->load(ctx,x.data(),bytes,&d,layout,"",nullptr,0,&out),why);
    };
    bad_load({APINFER_I32,2,{8,32}},"dense",sizeof(x),"dtype");
    bad_load({APINFER_F32,9,{8,32}},"dense",sizeof(x),"shape");
    bad_load({APINFER_F32,2,{UINT64_MAX,2}},"dense",sizeof(x),"shape");
    bad_load({APINFER_F32,2,{0,32}},"dense",sizeof(x),"shape");
    bad_load(desc,"polar",sizeof(x),"layout");
    bad_load(desc,"dense",sizeof(x)-1,"byte");
    reject(api->load(ctx,x.data(),sizeof(x),&desc,"dense","",x.data(),1,&out),"metadata");
    void* args[] = {a,z};
    reject(api->call(ctx,"linear",args,2,"",&out,&desc),"shape");
    reject(api->call(ctx,"relu",args,2,"",&out,&desc),"count");
    reject(api->call(ctx,"relu",args,1,"a=1",&out,&desc),"attrs");
    reject(api->call(ctx,"unknown",args,1,"",&out,&desc),"op");
    reject(api->read(ctx,a,x.data(),sizeof(x)),"byte");
    args[0] = nullptr;
    reject(api->call(ctx,"relu",args,1,"",&out,&desc),"handle");
    Scores scratch{};
    reject(apinfer_source_mlp_direct(ctx,z,a,x.data(),scratch.data()),"weights");

    // This is a standalone function-table check, not a Session::run_direct measurement.
    auto table = [&](Scores& scores) {
        auto run = [&](const char* op, void* input, void* weight, unsigned cols) {
            void* inputs[] = {input,weight};
            void* t = nullptr;
            ApInferDesc d{};
            check(api->call(ctx,op,inputs,weight?2:1,"",&t,&d));
            require(d.dtype==APINFER_F32 && d.rank==2 && d.shape[0]==b &&
                    d.shape[1]==cols, "wrong shape/dtype");
            return t;
        };
        auto* in = load(x,b,k);
        auto* hidden = run("linear",in,a,h);
        auto* activation = run("relu",hidden,nullptr,h);
        auto* y = run("linear",activation,z,n);
        check(api->sync(ctx));
        check(api->read(ctx,y,scores.data(),sizeof(scores)));
        for (auto* t : {in,hidden,activation,y}) api->release(ctx,t);
    };
    auto direct = [&](Scores& scores) {
        check(apinfer_source_mlp_direct(ctx,a,z,x.data(),scores.data()));
    };
    double max_abs = 0;
    auto verify = [&](const Scores& scores) {
        for (size_t i = 0; i < scores.size(); ++i) {
            double diff = std::abs(double(scores[i]) - ref[i]);
            require(diff <= 1e-5+1e-4*std::abs(ref[i]), "logit mismatch/nonfinite");
            max_abs = std::max(max_abs,diff);
        }
    };
    Scores t{}, d{};
    Times table_ns{}, direct_ns{};
    for (int i = -10; i < 100; ++i) {
        auto measure = [&](auto& fn, Scores& scores, Times& times) {
            const auto start = Clock::now();
            fn(scores);
            const auto stop = Clock::now();
            if (i >= 0) times[i] = std::chrono::duration<double,std::nano>(stop-start).count();
        };
        if (i%2) {
            measure(table,t,table_ns);
            measure(direct,d,direct_ns);
        } else {
            measure(direct,d,direct_ns);
            measure(table,t,table_ns);
        }
        verify(t);
        verify(d);
        require(t==d, "table/direct disagreement");
    }
    api->release(ctx,a);
    api->release(ctx,z);
    uint64_t current, peak;
    check(api->memory(ctx,&current,&peak));
    require(!current && peak==3488, "tensor leak or wrong peak tensor bytes");
    std::cout << "cpu-ref logits=16 max_abs_error=" << max_abs
              << " rejection_cases=" << rejected << " host_peak_tensor_bytes=" << peak
              << " vram_bytes=0\n";
    report("cpu_standalone_table",table_ns);
    report("cpu_C",direct_ns);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "cpu-check: " << e.what() << '\n';
    return 1;
}
