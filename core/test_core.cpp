// Host checks against the fixture plugins alpha (linear, relu) and beta (linear).
#include "core/apinfer.hpp"
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
using namespace apinfer;

int main(int argc, char **argv) {
    if (argc!=2) return 2;
    const fs::path out = fs::absolute(argv[1]), work = out/"core-test", root = work/"plugins", pk = work/"packages";
    fs::remove_all(work);
    fs::create_directories(pk);
    const auto log = work/"load.log";
    setenv("APINFER_TEST_LOG", log.c_str(), 1);
    unsetenv("MODE_alpha"); unsetenv("MODE_beta");
    int passed = 0, failed = 0;
    auto check = [&](const std::string &name, const std::function<bool()> &f) {
        bool ok = false; std::string why = "false";
        try { ok = f(); } catch (const std::exception &e) { why = e.what(); }
        ok ? ++passed : ++failed;
        if (!ok) std::cout << "FAIL " << name << ": " << why << "\n";
    };
    auto rejects = [&](const std::string &name, const std::string &code, const std::string &text, const std::function<void()> &f) {
        check(name, [&] {
            try { f(); } catch (const Error &e) {
                if (e.code==code && std::string(e.what()).find(text)!=std::string::npos) return true;
                throw;
            }
            return false;
        });
    };
    auto write = [](const fs::path &p, const std::string &s) { fs::create_directories(p.parent_path()); std::ofstream(p, std::ios::binary) << s; };
    auto text = [](const fs::path &p) { std::ifstream in(p); std::stringstream s; s << in.rdbuf(); return s.str(); };
    auto package = [&](const std::string &id, const std::string &more, const std::string &api = "1") {
        write(pk/id/"plugin.manifest", "schema 1\nid "+id+"\napi "+api+"\nversion 1.0.0\ndevice cpu\nplatform linux-x86_64 linux-aarch64\nlibrary p.so\n"+more);
        fs::copy_file(out/("test-"+std::string(id=="beta" ? "beta" : "alpha")+".so"), pk/id/"p.so", fs::copy_options::overwrite_existing);
        return pk/id;
    };
    const std::string both = "kernel linear dense f32\nkernel relu dense f32\n";
    package("alpha", "priority 5\n"+both);
    package("beta", "priority 20\nkernel linear dense f32\n");

    // B=2 K=3 H=2 N=1: hidden [0,8] [4,-6], active [0,8] [4,0], logits -8 and 8.
    const auto mlp = work/"mlp";
    write(mlp/"model.txt", "2 3 2 1\n1 -2 3  0 4 -1\n2 1 0  0 -1 2\n2 -1\n");
    auto values = [](const Tensor &t) { std::vector<float> v(t.bytes.size()/4); std::memcpy(v.data(), t.bytes.data(), t.bytes.size()); return v; };
    const std::vector<float> want{-8, 8};
    auto good = [&](Session &s) { return values(s.run(s.bundled_inputs()).at("logits"))==want; };
    auto by = [](Session &s) { std::string r; for (auto &p : s.providers()) r += p.op+":"+p.plugin+":"+std::to_string(p.copies)+" "; return r; };
    const std::string alone = "linear:alpha:0 relu:alpha:0 linear:alpha:0 ";
    auto fresh = [&] { fs::remove(log); };

    rejects("nothing installed", "missing", "none is installed", [&] { Session(root, mlp); });
    rejects("named but not installed", "missing", "alpha is not installed", [&] { Session(root, mlp, {{"*","alpha"}}); });
    check("install and list run no plugin code", [&] {
        install(root, pk/"alpha"); install(root, pk/"beta");
        return discover(root).usable.size()==2 && !fs::exists(log); });
    rejects("install twice", "installed", "alpha", [&] { install(root, pk/"alpha"); });
    check("named plugin runs alone", [&] {
        { Session s(root, mlp, {{"*","alpha"}}); if (!good(s) || by(s)!=alone) return false; }
        return text(log)=="loaded alpha\nclosed alpha\n"; });
    check("automatic choice follows priority per operator", [&] {
        fresh();
        { Session s(root, mlp); if (!good(s) || by(s)!="linear:beta:0 relu:alpha:1 linear:beta:1 ") return false; }
        return text(log).find("leaked")==std::string::npos; });
    check("one operator can be named", [&] { Session s(root, mlp, {{"linear","alpha"}}); return good(s) && by(s)==alone; });
    rejects("named plugin lacks an operator", "unsupported", "relu/dense/f32", [&] { Session(root, mlp, {{"*","beta"}}); });
    rejects("selection for an absent operator", "selection", "conv", [&] { Session(root, mlp, {{"conv","alpha"}}); });
    setenv("MODE_beta", "open", 1);
    check("automatic choice skips a plugin that cannot open", [&] {
        Session s(root, mlp);
        for (auto &r : s.skipped()) if (r.id=="beta" && r.reason.find("no device")!=std::string::npos) return good(s) && by(s)==alone;
        return false; });
    rejects("named plugin that cannot open is not replaced", "open", "no device", [&] { Session(root, mlp, {{"linear","beta"},{"relu","alpha"}}); });
    unsetenv("MODE_beta");
    check("remove", [&] { apinfer::remove(root, "beta"); Session s(root, mlp); return good(s) && by(s)==alone && !fs::exists(root/"beta"); });
    check("runs repeat and match the raw table", [&] {
        Session s(root, mlp);
        auto in = s.bundled_inputs();
        const auto direct = s.run_direct(in).at("logits").bytes;
        for (int i=0; i<3; ++i) if (s.run(in).at("logits").bytes!=direct) return false;
        in["x"].desc.shape[0] = 1; in["x"].bytes.resize(12);
        return values(s.run(in).at("logits"))==std::vector<float>{-8}; });
    for (auto [m, code, why] : {std::tuple{"abi","abi","abi 2"}, {"id","identity","disagrees"}}) {
        setenv("MODE_alpha", m, 1);
        rejects(std::string("library with wrong ")+m, code, why, [&] { Session(root, mlp, {{"*","alpha"}}); });
    }
    for (auto [m, why] : {std::pair{"call","injected failure"}, {"shape","expected [2,2]"}}) {
        setenv("MODE_alpha", m, 1);
        fresh();
        rejects(std::string("kernel fault ")+m, "kernel", why, [&] { Session s(root, mlp); s.run(s.bundled_inputs()); });
        check(std::string("no leak after ")+m, [&] { return text(log)=="loaded alpha\nclosed alpha\n"; });
    }
    unsetenv("MODE_alpha");
    {
        Session s(root, mlp);
        auto with = [&](const std::function<void(Session::Tensors &)> &edit) { auto in = s.bundled_inputs(); edit(in); s.run(in); };
        rejects("input shape", "shape", "[3,2]", [&] { with([](auto &i) { i["x"].desc.shape[0]=3; i["x"].desc.shape[1]=2; }); });
        rejects("input rank", "shape", "[6]", [&] { with([](auto &i) { i["x"].desc.rank=1; i["x"].desc.shape[0]=6; }); });
        rejects("input dtype", "dtype", "i32", [&] { with([](auto &i) { i["x"].desc.dtype=APINFER_I32; }); });
        rejects("input byte count", "shape", "byte count", [&] { with([](auto &i) { i["x"].bytes.pop_back(); }); });
        rejects("input missing", "input", "x", [&] { with([](auto &i) { i.clear(); }); });
        rejects("input unknown", "input", "no such", [&] { with([](auto &i) { i["z"]=i["x"]; }); });
        rejects("size overflow", "shape", "too large", [&] { with([](auto &i) { i["x"].desc.shape[0]=~0ull; }); });
        check("session still works after refusals", [&] { return good(s); });
    }
    for (auto [name, model, code, why] : {
            std::tuple{"short model", "2 3 2 1\n1 2 3", "model", "fewer"},
            {"long model", "1 1 1 1\n1 1 1 1", "model", "more"},
            {"zero size", "2 0 2 1\n", "model", "B K H N"},
            {"not finite", "1 1 1 1\nnan 1 1", "model", "finite"},
            {"huge sizes", "4294967296 4294967296 1 1\n", "shape", "too large"},
            {"unknown graph line", "apinfer-model 1\nlayer x\n", "model", "bad line"},
            {"use before definition", "apinfer-model 1\ninput x f32 -1,3\nnode relu y z\noutput y\n", "model", "before"},
            {"weight outside the model", "apinfer-model 1\nweight w f32 dense 1,1 ../w.bin 0 4\n", "model", "file name"},
            {"weight byte count", "apinfer-model 1\nweight w f32 dense 2,3 w.bin 0 20\n", "shape", "20 bytes"}}) {
        write(work/"bad"/"model.txt", model);
        rejects(name, code, why, [&] { Session(root, work/"bad"); });
    }
    const float w[] = {2,1,0, 0,-1,2};
    write(work/"graph"/"w.bin", std::string(reinterpret_cast<const char *>(w), sizeof w));
    const std::string graph = "apinfer-model 1\ninput x f32 -1,3\nweight w f32 LAYOUT 2,3 w.bin 0 24\nnode linear h x,w\nnode relu y h\noutput y\n";
    auto layout = [&](const std::string &l) { auto g = graph; write(work/"graph"/"model.txt", g.replace(g.find("LAYOUT"), 6, l)); };
    layout("dense");
    check("graph model", [&] {
        Session s(root, work/"graph"), m(root, mlp);
        return values(s.run(m.bundled_inputs()).at("y"))==std::vector<float>{0,8,4,0}; });
    layout("polar");
    rejects("layout nobody provides", "missing", "linear/polar/f32", [&] { Session(root, work/"graph"); });
    rejects("layout the named plugin lacks", "unsupported", "linear/polar/f32", [&] { Session(root, work/"graph", {{"*","alpha"}}); });

    package("gamma", "conflicts alpha\n"+both);
    rejects("conflicting install", "conflict", "alpha", [&] { install(root, pk/"gamma"); });
    check("conflict made by hand disables both", [&] {
        fs::copy(pk/"gamma", root/"gamma");
        const auto have = discover(root);
        fs::remove_all(root/"gamma");
        return have.usable.empty() && have.rejected.size()==2; });
    rejects("package for another api", "abi", "api 2", [&] { install(root, package("newer", both, "2")); });
    rejects("manifest without kernels", "manifest", "kernel", [&] { install(root, package("empty", "")); });
    rejects("manifest with an unknown key", "manifest", "bad line", [&] { install(root, package("odd", both+"run rm\n")); });
    rejects("library is a link", "manifest", "regular", [&] {
        const auto d = package("link", both);
        fs::remove(d/"p.so"); fs::create_symlink(out/"test-alpha.so", d/"p.so");
        install(root, d); });
    rejects("library outside the package", "manifest", "regular", [&] {
        const auto d = package("outside", both);
        auto m = text(d/"plugin.manifest"); m.replace(m.find("p.so"), 4, "../alpha/p.so");
        write(d/"plugin.manifest", m); install(root, d); });
    rejects("id with a path", "name", "../alpha", [&] { apinfer::remove(root, "../alpha"); });
    check("refused installs leave nothing", [&] {
        int n = 0; for (auto &d : fs::directory_iterator(root)) n += d.path().filename()!="alpha";
        return n==0; });
    package("absent", "requires_any_path /nonexistent/device\npriority 99\n"+both);
    install(root, pk/"absent");
    fresh();
    check("missing device is found without loading", [&] {
        { Session s(root, mlp); if (!good(s) || by(s)!=alone) return false; }
        return text(log)=="loaded alpha\nclosed alpha\n"; });
    rejects("missing device named", "unavailable", "/nonexistent/device", [&] { Session(root, mlp, {{"*","absent"}}); });
    apinfer::remove(root, "absent");
    apinfer::remove(root, "alpha");
    rejects("everything removed", "missing", "none is installed", [&] { Session(root, mlp); });
    rejects("remove twice", "missing", "alpha", [&] { apinfer::remove(root, "alpha"); });
    std::cout << "core_test passed=" << passed << " failed=" << failed << "\n";
    return failed!=0;
}
