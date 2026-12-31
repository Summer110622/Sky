#include "sdk/apinfer_plugin.h"
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <sstream>

int main(int argc,char** argv) try {
    if(argc!=4 && argc!=2) throw std::runtime_error("expected .so [model.txt expected.txt]");
    std::stringstream model,expected;
    if(argc==4) {
        model<<std::ifstream(argv[2]).rdbuf();
        expected<<std::ifstream(argv[3]).rdbuf();
    } else {
        std::cout<<"SYNTHETIC kernel test only\n";
        model<<"8 32 12 2 ";
        for(int i=0;i<256;i++) model<<i%9-4<<' ';
        for(int i=0;i<384;i++) model<<(i%33==0)<<' ';
        for(int i=0;i<24;i++) model<<(i<12?1:-1)<<' ';
        for(int r=0;r<8;r++) {
            int sum=0;
            for(int j=0;j<12;j++) sum+=std::max(0,(32*r+j)%9-4);
            expected<<sum<<' '<<-sum<<' ';
        }
    }
    unsigned b,k,h,n;
    if(!(model>>b>>k>>h>>n) || b!=8 || k!=32 || h!=12 || n!=2)
        throw std::runtime_error("expected source-mlp 8 32 12 2");
    void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if(!lib) throw std::runtime_error(dlerror());
    auto entry=reinterpret_cast<decltype(&apinfer_backend_v1)>(dlsym(lib,"apinfer_backend_v1"));
    auto a=entry ? entry() : nullptr;
    if(!a || a->abi!=1 || a->struct_size<sizeof(*a) || std::strcmp(a->id,"cuda"))
        throw std::runtime_error("wrong CUDA ABI");
    void* c=nullptr;
    char msg[256]{};
    if(a->open(&c,msg,sizeof msg)) throw std::runtime_error(msg);
    auto check=[&](int rc){ if(rc) throw std::runtime_error(a->error(c)); };
    auto load=[&](unsigned r,unsigned cols){
        std::vector<float> v(r*cols);
        for(float& x:v) if(!(model>>x)) throw std::runtime_error("short model");
        ApInferDesc d{APINFER_F32,2,{r,cols}};
        void* t=nullptr;
        check(a->load(c,v.data(),v.size()*sizeof(float),&d,"dense","",nullptr,0,&t));
        return t;
    };
    auto x=load(b,k);
    auto w1=load(h,k);
    auto w2=load(n,h);
    auto run=[&](void* in,void* w,unsigned width){
        void* args[]={in,w};
        void* out=nullptr;
        ApInferDesc d{};
        const char* op=w?"linear":"relu";
        check(a->call(c,op,args,w?2:1,"",&out,&d));
        if(d.dtype!=APINFER_F32 || d.rank!=2 || d.shape[0]!=b || d.shape[1]!=width)
            throw std::runtime_error("wrong CUDA output shape");
        std::cout<<op<<" provider="<<a->id<<'\n';
        return out;
    };
    auto hidden=run(x,w1,h);
    auto act=run(hidden,nullptr,h);
    auto y=run(act,w2,n);
    check(a->sync(c));
    std::vector<float> result(b*n);
    check(a->read(c,y,result.data(),result.size()*sizeof(float)));
    for(float got:result) {
        double ref;
        if(!(expected>>ref) || !std::isfinite(ref) ||
           !(std::abs(got-ref)<=1e-5+1e-4*std::abs(ref)))
            throw std::runtime_error("CUDA logit mismatch or missing expected value");
    }
    for(auto t:{x,w1,w2,hidden,act,y}) a->release(c,t);
    uint64_t cur,peak;
    check(a->memory(c,&cur,&peak));
    if(cur || peak!=3488) throw std::runtime_error("unexpected device tensor bytes");
    a->close(c);
    dlclose(lib);
    std::cout<<"CUDA logits passed=16 peak_tensor_bytes="<<peak<<'\n';
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
