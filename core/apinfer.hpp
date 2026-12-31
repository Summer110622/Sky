#pragma once
// Model execution and plugin management. No operator is implemented here.
#include "sdk/apinfer_plugin.h"
#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace apinfer {
namespace fs = std::filesystem;

// code is stable for programs; what() is "code: detail" for people.
struct Error : std::runtime_error {
    std::string code;
    Error(std::string c, const std::string &detail) : std::runtime_error(c+": "+detail), code(std::move(c)) {}
};

struct KernelDecl { std::string op, layout, dtype; };
struct Manifest {
    fs::path dir;
    std::string id, version, device, library;
    int priority = 0;
    std::vector<std::string> platforms, any_path, conflicts;
    std::vector<KernelDecl> kernels;
    bool has(const std::string &op, const std::string &layout, const std::string &dtype) const;
};
struct Rejected { std::string id, reason; };
struct Installed { std::vector<Manifest> usable; std::vector<Rejected> rejected; };

// These read manifests only; no plugin code runs.
Manifest read_manifest(const fs::path &dir);
Installed discover(const fs::path &root);
std::string unavailable(const Manifest &);              // empty when this machine qualifies
Manifest install(const fs::path &root, const fs::path &package);
void remove(const fs::path &root, const std::string &id);

struct Tensor { ApInferDesc desc{}; std::vector<unsigned char> bytes; };
size_t byte_size(const ApInferDesc &);                  // throws on overflow and empty axes

// Operator name -> plugin id. "*" covers the rest; an absent entry selects automatically.
using Selection = std::map<std::string, std::string>;

struct Provider {
    std::string node, op, layout, dtype, plugin, version, device;
    unsigned copies = 0;                                 // inputs moved from another plugin
};
struct Memory { std::string plugin; uint64_t current, peak; };

// model is a directory holding model.txt in either form:
//   B K H N, then X[B,K] W1[H,K] W2[N,H] as text (linear -> relu -> linear), or
//   "apinfer-model 1" and lines describing a graph (see core/README.md).
class Session {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    Session(const fs::path &root, const fs::path &model, const Selection & = {});
    ~Session();
    using Tensors = std::map<std::string, Tensor>;
    Tensors run(const Tensors &inputs);
    const Tensors &bundled_inputs() const;               // inputs stored in the model file, if any
    // The same plugin calls through the raw function table, without checks: the baseline
    // for the host's overhead. Needs a single plugin.
    Tensors run_direct(const Tensors &inputs);
    const std::vector<Provider> &providers() const;      // one per node
    const std::vector<Rejected> &skipped() const;        // why automatic selection passed over some
    std::vector<Memory> memory() const;
};
}
