#pragma once
#include "plugin.h"
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

// Only load explicitly selected libraries from a trusted install directory.
class Kernel {
    struct Close { void operator()(void *h) const { dlclose(h); } };
    std::unique_ptr<void, Close> library;
    const KernelV1 *api;
public:
    Kernel(const std::filesystem::path &dir, const std::string &name,
           const std::string &device, const std::string &layout) {
        namespace fs = std::filesystem;
        if (name.empty() || name.find_first_not_of(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos)
            throw std::invalid_argument("name");
        auto path = fs::absolute(dir)/(name+".so");
        if (fs::is_symlink(path) || !fs::is_regular_file(path))
            throw std::invalid_argument("missing");
        library.reset(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL));
        if (!library) throw std::runtime_error(dlerror());
        auto get = reinterpret_cast<decltype(&kernel_v1)>(dlsym(library.get(),"kernel_v1"));
        if (!get || !(api=get()) || api->abi!=1 || !api->linear)
            throw std::invalid_argument("abi");
        if (!api->id || name!=api->id) throw std::invalid_argument("id");
        if (!api->device || device!=api->device) throw std::invalid_argument("device");
        if (!api->layout || layout!=api->layout) throw std::invalid_argument("layout");
    }
    const KernelV1 *operator->() const { return api; }
};
