#include "kernel_host.hpp"
#include <algorithm>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    std::filesystem::path dir = argv[1];
    auto reject = [&](auto name, auto device, auto layout, std::string why) {
        try { Kernel k(dir, name, device, layout); }
        catch (const std::invalid_argument &e) { if (why==e.what()) return; throw; }
        throw std::runtime_error("unexpected plugin acceptance");
    };
    reject("absent","cpu","dense","missing");
    reject("../cpu_ref","cpu","dense","name");
    reject("bad","cpu","dense","abi");
    reject("cpu_ref","cuda","dense","device");
    reject("cpu_ref","cpu","polar","layout");
    const float x[]={1,-2,3, 0,4,-1}, w[]={2,1,0, 0,-1,2, -1,0,1, 1,1,1};
    const float expected[]={0,8,2,2, 4,-6,-1,3};
    for (auto name : {"cpu_ref","alternate"}) {
        Kernel k(dir,name,"cpu","dense");
        for (unsigned b : {1,2}) {
            float y[8];
            std::fill_n(y,8,99.f);
            if (k->linear(x,w,y,b,4,3) || !std::equal(y,y+b*4,expected)) return 1;
        }
    }
    // Simulate uninstall by selecting an empty install directory.
    dir /= "empty";
    reject("cpu_ref","cpu","dense","missing");
    std::cout << "plugin_smoke dense_cases=4 rejection_cases=6 passed=10\n";
}
