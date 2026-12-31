#include "core/apinfer.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

using namespace apinfer;
namespace {
const char *usage =
    "apinfer install DIR | remove ID | list | doctor\n"
    "apinfer run MODEL [--plugin ID | --plugin OP=ID]... [--input NAME=SHAPE@FILE]...\n"
    "            [--expect FILE] [--bench]\n"
    "Every command takes --root DIR (default $APINFER_PLUGINS or ~/.local/share/apinfer/plugins).\n"
    "--input reads raw little-endian values; --expect reads text and allows 1e-5 + 1e-4*|value|.\n"
    "Installing a plugin lets its code run in this process when it is selected: install only\n"
    "packages you trust.\n";

fs::path default_root() {
    if (auto p = std::getenv("APINFER_PLUGINS"); p && *p) return p;
    if (auto h = std::getenv("HOME"); h && *h) return fs::path(h)/".local/share/apinfer/plugins";
    throw Error("usage", "give --root");
}
std::string kernels(const Manifest &m) {
    std::string s;
    for (auto &k : m.kernels) s += (s.empty() ? "" : ",")+k.op+"/"+k.layout+"/"+k.dtype;
    return s;
}
int list(const fs::path &root, bool doctor) {
    const auto have = discover(root);
    bool bad = false;
    for (auto &m : have.usable) {
        std::cout << m.id << " version=" << m.version << " device=" << m.device
                  << " priority=" << m.priority << " kernels=" << kernels(m);
        if (doctor) {
            const auto why = unavailable(m);
            bad |= !why.empty();
            std::cout << " status=" << (why.empty() ? "ok (manifest only; library not opened)" : "unavailable: "+why);
        }
        std::cout << "\n";
    }
    for (auto &r : have.rejected) { bad = true; std::cout << r.id << " status=rejected: " << r.reason << "\n"; }
    if (have.usable.empty() && have.rejected.empty()) std::cout << "no plugins in " << root.string() << "\n";
    return doctor && bad;
}
Tensor read_input(const std::string &spec) {
    const auto at = spec.find('@');
    if (at==std::string::npos) throw Error("usage", "--input NAME=SHAPE@FILE");
    Tensor t;
    t.desc.dtype = APINFER_F32;
    std::istringstream in(spec.substr(0, at));
    for (std::string p; std::getline(in, p, ',');) {
        if (t.desc.rank==APINFER_MAX_RANK || p.empty() || p.find_first_not_of("0123456789")!=std::string::npos)
            throw Error("usage", "bad shape in --input");
        t.desc.shape[t.desc.rank++] = std::strtoull(p.c_str(), nullptr, 10);
    }
    const auto want = byte_size(t.desc);
    const fs::path file = spec.substr(at+1);
    std::error_code e;
    if (fs::file_size(file, e)!=want || e) throw Error("input", file.string()+" must hold "+std::to_string(want)+" bytes");
    t.bytes.resize(want);
    std::ifstream f(file, std::ios::binary);
    if (!f.read(reinterpret_cast<char *>(t.bytes.data()), static_cast<std::streamsize>(want))) throw Error("input", "cannot read "+file.string());
    return t;
}
std::vector<float> floats(const Tensor &t) {
    if (t.desc.dtype!=APINFER_F32) throw Error("dtype", "output is not f32");
    std::vector<float> v(t.bytes.size()/4);
    std::memcpy(v.data(), t.bytes.data(), t.bytes.size());
    return v;
}
// Largest |got-want| / (1e-5 + 1e-4 |want|); at most 1 passes.
double worst(const std::vector<float> &got, const std::string &file) {
    std::ifstream in(file);
    std::vector<double> want;
    for (double v; in>>v;) want.push_back(v);
    if (!in.eof() || want.size()!=got.size())
        throw Error("expect", file+" has "+std::to_string(want.size())+" values, the output "+std::to_string(got.size()));
    double w = 0;
    for (size_t i=0; i<got.size(); ++i) {
        const double r = std::fabs(got[i]-want[i])/(1e-5+1e-4*std::fabs(want[i]));
        w = std::isfinite(r) ? std::max(w, r) : HUGE_VAL;
    }
    return w;
}
// A = Session::run, B = the same calls through the plugin's function table. Both load the
// inputs, call every operator and read the outputs, so both end synchronised; weights stay
// loaded. A-B is the host's control cost. It does not include the cost of the table itself.
void bench(Session &s, const Session::Tensors &in) {
    using clock = std::chrono::steady_clock;
    const auto a = s.run(in), b = s.run_direct(in);
    for (auto &[name, t] : a) if (t.bytes!=b.at(name).bytes) throw Error("bench", "A and B outputs differ");
    std::vector<double> us[2];
    for (int i=0; i<110; ++i)
        for (int j=0; j<2; ++j) {
            const int side = (i+j)%2;                    // alternate which side goes first
            const auto t = clock::now();
            side ? s.run_direct(in) : s.run(in);
            const double d = std::chrono::duration<double, std::micro>(clock::now()-t).count();
            if (i>=10) us[side].push_back(d);
        }
    for (auto &v : us) std::sort(v.begin(), v.end());
    std::cout << "bench warmup=10 runs=100 outputs_equal=1 A_session_p50_us=" << us[0][49] << " A_p95_us=" << us[0][94]
              << " B_table_p50_us=" << us[1][49] << " B_p95_us=" << us[1][94]
              << " host_control_A_minus_B_p50_us=" << us[0][49]-us[1][49] << "\n";
}
int run(const fs::path &root, const fs::path &model, const Selection &pick, Session::Tensors in,
        const std::string &expect, bool timing) {
    Session s(root, model, pick);
    for (auto &b : s.bundled_inputs()) in.insert(b);
    const auto out = s.run(in);
    for (auto &r : s.skipped()) std::cout << "skipped " << r.id << ": " << r.reason << "\n";
    for (auto &p : s.providers())
        std::cout << "node=" << p.node << " op=" << p.op << " plugin=" << p.plugin << " version=" << p.version
                  << " device=" << p.device << " layout=" << p.layout << " dtype=" << p.dtype
                  << " copies=" << p.copies << "\n";
    std::cout << std::setprecision(9);
    for (auto &[name, t] : out) {
        std::cout << "output " << name << " shape=";
        for (uint32_t i=0; i<t.desc.rank; ++i) std::cout << (i ? "," : "") << t.desc.shape[i];
        for (float v : floats(t)) std::cout << ' ' << v;
        std::cout << "\n";
    }
    int rc = 0;
    if (!expect.empty()) {
        if (out.size()!=1) throw Error("expect", "the model has several outputs");
        const double w = worst(floats(out.begin()->second), expect);
        rc = !(w<=1);
        std::cout << "expect " << (rc ? "FAIL" : "ok") << " worst_error_over_tolerance=" << w << "\n";
    }
    if (timing) bench(s, in);
    for (auto &m : s.memory())
        std::cout << "memory plugin=" << m.plugin << " current_bytes=" << m.current << " peak_bytes=" << m.peak << "\n";
    return rc;
}
}

int main(int argc, char **argv) try {
    std::vector<std::string> pos;
    std::string root, expect;
    Selection pick;
    Session::Tensors in;
    bool timing = false;
    for (int i=1; i<argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (++i==argc) throw Error("usage", a+" needs a value");
            return argv[i];
        };
        if (a=="--root") root = next();
        else if (a=="--expect") expect = next();
        else if (a=="--bench") timing = true;
        else if (a=="--plugin" || a=="--input") {
            const auto v = next();
            const auto eq = v.find('=');
            const bool plugin = a=="--plugin";
            if (!plugin && eq==std::string::npos) throw Error("usage", "--input NAME=SHAPE@FILE");
            const auto key = eq==std::string::npos ? "*" : v.substr(0, eq), value = eq==std::string::npos ? v : v.substr(eq+1);
            if (!(plugin ? pick.emplace(key, value).second : in.emplace(key, read_input(value)).second))
                throw Error("usage", a+" "+key+" is given twice");
        } else if (a.rfind("--",0)==0) throw Error("usage", "unknown option "+a);
        else pos.push_back(a);
    }
    const std::string cmd = pos.empty() ? "" : pos[0];
    const bool one = cmd=="install" || cmd=="remove" || cmd=="run";
    if ((!one && cmd!="list" && cmd!="doctor") || pos.size()!=(one ? 2u : 1u)) { std::cerr << usage; return 2; }
    const fs::path dir = root.empty() ? default_root() : fs::path(root);
    if (cmd=="install") {
        const auto m = install(dir, pos[1]);
        std::cout << "installed " << m.id << " " << m.version << " in " << m.dir.string() << "\n";
    } else if (cmd=="remove") {
        apinfer::remove(dir, pos[1]);
        std::cout << "removed " << pos[1] << "\n";
    } else if (cmd=="run") return run(dir, pos[1], pick, in, expect, timing);
    else return list(dir, cmd=="doctor");
    return 0;
} catch (const std::exception &e) {
    std::cerr << "error " << e.what() << "\n";
    return 1;
}
