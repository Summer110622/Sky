#include "dense.cuh"
#include <vector>
#include <cstdio>
#include <cmath>

int main() {
    for (size_t batch : {1, 8}) {
        std::vector<float> x(batch*32), a(12*32), b(2*12), h(batch*12);
        for (auto* v : {&x,&a,&b})
            for (size_t i=0; i<v->size(); ++i)
                (*v)[i] = (int((i*13+3)%31)-15)/17.f;
        for (size_t i=0; i<h.size(); ++i)
            h[i] = apcuda::relu(apcuda::dot(x.data(),a.data(),i,12,32));
        for (size_t r=0; r<batch; ++r) for (size_t c=0; c<2; ++c) {
            double expected=0;
            for (size_t j=0; j<12; ++j) {
                double z=0;
                for (size_t k=0; k<32; ++k)
                    z += double(x[32*r+k])*a[32*j+k];
                if (z>0) expected += z*b[12*c+j];
            }
            float y=apcuda::dot(h.data(),b.data(),r*2+c,2,12);
            if (!(std::abs(y-expected)<=1e-5+1e-4*std::abs(expected))) return 1;
        }
        std::printf("host arithmetic only: B=%zu, %zu logits passed\n", batch, batch*2);
    }
}
