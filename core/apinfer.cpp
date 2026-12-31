#include "core/apinfer.hpp"
#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <unistd.h>

namespace apinfer {
namespace {
using Strings = std::vector<std::string>;

Strings words(const std::string &line) {
    std::istringstream in(line);
    Strings out;
    for (std::string w; in >> w;) out.push_back(w);
    return out;
}
Strings split(const std::string &s, char by) {
    Strings out{""};
    for (char c : s) if (c==by) out.emplace_back(); else out.back() += c;
    return out;
}
template <class T> T number(const std::string &s, const char *code) {
    T v{};
    auto [end, err] = std::from_chars(s.data(), s.data()+s.size(), v);
    if (err!=std::errc() || end!=s.data()+s.size()) throw Error(code, "bad number '"+s+"'");
    return v;
}
bool plain_name(const std::string &s) {
    return !s.empty() && s.size()<=64 && s.find_first_not_of(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")==std::string::npos;
}
bool plain_file(const std::string &s) {
    return !s.empty() && s[0]!='.' && s.find('/')==std::string::npos;
}
bool regular(const fs::path &p) {
    std::error_code e;
    return fs::symlink_status(p, e).type()==fs::file_type::regular;
}
bool real_dir(const fs::path &p) {
    std::error_code e;
    return fs::symlink_status(p, e).type()==fs::file_type::directory;
}
void check_id(const std::string &id) {
    if (!plain_name(id)) throw Error("name", "bad plugin id '"+id+"'");
}
bool contains(const Strings &v, const std::string &s) { return std::find(v.begin(), v.end(), s)!=v.end(); }
std::string shape_text(const ApInferDesc &d) {
    std::string s = "[";
    for (uint32_t i=0; i<d.rank; ++i) s += (i ? "," : "")+std::to_string(d.shape[i]);
    return s+"]";
}
bool same(const ApInferDesc &a, const ApInferDesc &b) {
    return a.dtype==b.dtype && a.rank==b.rank && std::equal(a.shape, a.shape+a.rank, b.shape);
}
uint32_t dtype_of(const std::string &s) {
    if (s=="f32") return APINFER_F32;
    if (s=="i32") return APINFER_I32;
    throw Error("dtype", "unknown dtype '"+s+"'");
}
std::string dtype_name(uint32_t d) { return d==APINFER_F32 ? "f32" : d==APINFER_I32 ? "i32" : "?"; }
}

bool Manifest::has(const std::string &op, const std::string &layout, const std::string &dtype) const {
    return std::any_of(kernels.begin(), kernels.end(), [&](const KernelDecl &k) {
        return k.op==op && k.layout==layout && k.dtype==dtype; });
}

size_t byte_size(const ApInferDesc &d) {
    if (d.dtype!=APINFER_F32 && d.dtype!=APINFER_I32) throw Error("dtype", "unknown dtype");
    if (!d.rank || d.rank>APINFER_MAX_RANK) throw Error("shape", "rank must be 1 to 8");
    size_t n = 4;
    for (uint32_t i=0; i<d.rank; ++i) {
        if (!d.shape[i] || d.shape[i]>std::numeric_limits<size_t>::max()/n)
            throw Error("shape", "empty or too large: "+shape_text(d));
        n *= d.shape[i];
    }
    return n;
}

Manifest read_manifest(const fs::path &dir) {
    const auto path = dir/"plugin.manifest";
    if (!real_dir(dir) || !regular(path)) throw Error("manifest", "no regular plugin.manifest in "+dir.string());
    std::ifstream in(path);
    Manifest m;
    m.dir = dir;
    std::map<std::string, std::string> once;
    for (std::string line; std::getline(in, line);) {
        auto w = words(line);
        if (w.empty() || w[0][0]=='#') continue;
        const auto key = w[0];
        w.erase(w.begin());
        if (key=="platform") m.platforms.insert(m.platforms.end(), w.begin(), w.end());
        else if (key=="requires_any_path") m.any_path.insert(m.any_path.end(), w.begin(), w.end());
        else if (key=="conflicts") m.conflicts.insert(m.conflicts.end(), w.begin(), w.end());
        else if (key=="kernel" && w.size()==3) { dtype_of(w[2]); m.kernels.push_back({w[0],w[1],w[2]}); }
        else if ((key=="schema" || key=="id" || key=="api" || key=="version" || key=="device" ||
                  key=="priority" || key=="library") && w.size()==1) {
            if (!once.emplace(key, w[0]).second) throw Error("manifest", "repeated "+key);
        } else throw Error("manifest", "bad line '"+line+"'");
    }
    for (auto key : {"schema","id","api","version","device","library"})
        if (!once.count(key)) throw Error("manifest", std::string("missing ")+key);
    if (once["schema"]!="1") throw Error("manifest", "schema "+once["schema"]+", this host reads 1");
    if (once["api"]!=std::to_string(APINFER_ABI))
        throw Error("abi", "package needs api "+once["api"]+", this host has "+std::to_string(APINFER_ABI));
    check_id(m.id = once["id"]);
    m.version = once["version"]; m.device = once["device"]; m.library = once["library"];
    if (once.count("priority")) m.priority = number<int>(once["priority"], "manifest");
    if (!plain_file(m.library) || !regular(dir/m.library))
        throw Error("manifest", "library '"+m.library+"' is not a regular file in the package");
    if (m.kernels.empty()) throw Error("manifest", "no kernel line");
    return m;
}

std::string unavailable(const Manifest &m) {
#if defined(__linux__) && defined(__x86_64__)
    const std::string here = "linux-x86_64";
#elif defined(__linux__) && defined(__aarch64__)
    const std::string here = "linux-aarch64";
#else
    const std::string here = "unknown";
#endif
    if (!contains(m.platforms, here)) return "not built for "+here;
    std::error_code e;
    if (!m.any_path.empty() && std::none_of(m.any_path.begin(), m.any_path.end(),
            [&](const std::string &p) { return fs::exists(p, e); })) {
        std::string s = "none of these exist:";
        for (auto &p : m.any_path) s += " "+p;
        return s;
    }
    return "";
}

Installed discover(const fs::path &root) {
    Installed out;
    std::error_code e;
    if (!fs::exists(root, e)) return out;
    std::vector<fs::path> dirs;
    for (auto &d : fs::directory_iterator(root))
        if (d.path().filename().string()[0]!='.') dirs.push_back(d.path());
    std::sort(dirs.begin(), dirs.end());
    std::vector<Manifest> found;
    for (auto &d : dirs) {
        const auto name = d.filename().string();
        try {
            auto m = read_manifest(d);
            if (m.id!=name) throw Error("manifest", "id "+m.id+" is in directory "+name);
            found.push_back(std::move(m));
        } catch (const Error &err) { out.rejected.push_back({name, err.what()}); }
    }
    for (auto &m : found) {
        std::string with;
        for (auto &o : found) if (contains(m.conflicts, o.id) || contains(o.conflicts, m.id)) with = o.id;
        if (with.empty()) out.usable.push_back(m);
        else out.rejected.push_back({m.id, "conflict: installed together with "+with});
    }
    return out;
}

Manifest install(const fs::path &root, const fs::path &package) {
    const auto m = read_manifest(package);
    if (fs::symlink_status(root/m.id).type()!=fs::file_type::not_found)
        throw Error("installed", m.id+" is already installed; remove it first");
    for (auto &o : discover(root).usable)
        if (contains(m.conflicts, o.id) || contains(o.conflicts, m.id))
            throw Error("conflict", m.id+" cannot be installed with "+o.id);
    for (auto &f : fs::directory_iterator(package))
        if (!regular(f.path())) throw Error("manifest", "only regular files may be packaged: "+f.path().string());
    fs::create_directories(root);
    // Discovery skips dot names, so a partial copy is never seen as installed.
    const auto part = root/("."+m.id+".part"+std::to_string(getpid()));
    try {
        fs::create_directory(part);
        for (auto &f : fs::directory_iterator(package)) fs::copy_file(f.path(), part/f.path().filename());
        read_manifest(part);
        fs::rename(part, root/m.id);
    } catch (...) { std::error_code e; fs::remove_all(part, e); throw; }
    return read_manifest(root/m.id);
}

void remove(const fs::path &root, const std::string &id) {
    check_id(id);
    if (!real_dir(root/id)) throw Error("missing", id+" is not installed");
    const auto gone = root/("."+id+".gone"+std::to_string(getpid()));
    fs::rename(root/id, gone);
    fs::remove_all(gone);
}

namespace {
struct Backend {
    struct Close { void operator()(void *h) const { dlclose(h); } };
    Manifest m;
    std::unique_ptr<void, Close> library;
    const ApInferBackendV1 *api = nullptr;
    void *ctx = nullptr;

    explicit Backend(const Manifest &manifest) : m(manifest) {
        const auto path = fs::absolute(m.dir/m.library);
        if (!regular(path)) throw Error("missing", path.string());
        library.reset(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL));
        if (!library) throw Error("load", dlerror());
        auto get = reinterpret_cast<decltype(&apinfer_backend_v1)>(dlsym(library.get(), "apinfer_backend_v1"));
        if (!get || !(api = get())) throw Error("abi", m.id+" exports no apinfer_backend_v1");
        if (api->abi!=APINFER_ABI)
            throw Error("abi", m.id+" has abi "+std::to_string(api->abi)+", this host has "+std::to_string(APINFER_ABI));
        if (api->struct_size<sizeof(ApInferBackendV1))
            throw Error("abi", m.id+" struct_size "+std::to_string(api->struct_size)+
                        " is smaller than required "+std::to_string(sizeof(ApInferBackendV1)));
        if (!api->open || !api->close || !api->error || !api->load || !api->read || !api->release ||
            !api->call || !api->sync || !api->memory) throw Error("abi", m.id+" leaves functions unset");
        auto is = [](const char *a, const std::string &b) { return a && b==a; };
        if (!is(api->id, m.id) || !is(api->version, m.version) || !is(api->device, m.device))
            throw Error("identity", m.id+": the library disagrees with its manifest");
        char why[512] = "";
        if (api->open(&ctx, why, sizeof why)) {
            why[sizeof why-1] = 0;
            throw Error("open", m.id+": "+(*why ? why : "no reason given"));
        }
    }
    ~Backend() { if (ctx) api->close(ctx); }
    Backend(const Backend &) = delete;
    void ok(int rc, const std::string &what) const {
        if (!rc) return;
        const char *e = api->error(ctx);
        throw Error("kernel", m.id+" "+what+": "+(e && *e ? e : "no reason given"));
    }
};
struct Value {
    std::shared_ptr<Backend> on;
    void *handle = nullptr;
    ApInferDesc desc{};
    Value(std::shared_ptr<Backend> b) : on(std::move(b)) {}
    ~Value() { if (handle) on->api->release(on->ctx, handle); }
    Value(const Value &) = delete;
};
using ValueP = std::shared_ptr<Value>;

struct Slot {                                            // model input, weight or node output
    std::string name, layout = "dense", attrs;
    ApInferDesc desc{};                                  // axis 0 means "any" for model inputs
    std::vector<unsigned char> data, meta;               // weights only
    enum { input, weight, result } kind = input;
    std::map<std::string, ValueP> at;                    // copies by plugin id
};
struct Node { std::string op, attrs; std::vector<size_t> in; size_t out; std::shared_ptr<Backend> on; };

std::vector<unsigned char> read_part(const fs::path &dir, const std::string &file, uint64_t at, uint64_t n) {
    if (!plain_file(file)) throw Error("model", "bad file name '"+file+"'");
    std::error_code e;
    const auto size = fs::file_size(dir/file, e);
    if (e || at>size || n>size-at) throw Error("model", file+" is missing or shorter than the model says");
    std::ifstream in(dir/file, std::ios::binary);
    in.seekg(static_cast<std::streamoff>(at));
    std::vector<unsigned char> out(n);
    if (!in.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(n)))
        throw Error("model", "cannot read "+file);
    return out;
}

// Shapes of the operators defined in the SDK header. False: the plugin decides.
bool infer(const std::string &op, const std::vector<ApInferDesc> &in, ApInferDesc &out) {
    const size_t need = op=="linear" ? 2 : op=="relu" || op=="softmax" ? 1 : 0;
    if (!need) return false;
    if (in.size()!=need) throw Error("shape", op+" takes "+std::to_string(need)+" inputs");
    for (auto &d : in) if (d.dtype!=APINFER_F32) throw Error("dtype", op+" takes f32");
    out = in[0];
    if (op=="linear") {
        if (in[1].rank!=2 || in[0].shape[in[0].rank-1]!=in[1].shape[1])
            throw Error("shape", "linear x"+shape_text(in[0])+" W"+shape_text(in[1]));
        out.shape[out.rank-1] = in[1].shape[0];
    }
    return true;
}
}

struct Session::Impl {
    fs::path model;
    std::vector<Slot> slots;
    std::vector<Node> nodes;
    std::vector<size_t> outputs;
    std::vector<Provider> providers;
    std::vector<Rejected> skipped;
    Tensors bundled;
    std::map<std::string, std::shared_ptr<Backend>> open;
    std::map<std::string, Error> failed;

    size_t find(const std::string &name) const {
        for (size_t i=0; i<slots.size(); ++i) if (slots[i].name==name) return i;
        throw Error("model", "'"+name+"' is used before it is defined");
    }
    size_t add(Slot s) {
        for (auto &o : slots) if (o.name==s.name) throw Error("model", "'"+s.name+"' is defined twice");
        slots.push_back(std::move(s));
        return slots.size()-1;
    }
    // "B K H N", then X[B,K] W1[H,K] W2[N,H] as text: linear -> relu -> linear.
    void parse_mlp(std::ifstream &in) {
        uint64_t size[4];
        for (auto &n : size) {
            std::string w;
            if (!(in>>w) || !(n = number<uint64_t>(w, "model"))) throw Error("model", "first line must be 'B K H N'");
        }
        const auto [b, k, h, n] = size;
        auto tensor = [&](uint64_t rows, uint64_t cols) {
            Tensor t;
            t.desc.dtype = APINFER_F32; t.desc.rank = 2; t.desc.shape[0] = rows; t.desc.shape[1] = cols;
            const size_t bytes = byte_size(t.desc);
            std::string w;
            for (size_t i=0; i<bytes; i+=4) {
                if (!(in>>w)) throw Error("model", "fewer values than B K H N says");
                const float v = number<float>(w, "model");
                if (!std::isfinite(v)) throw Error("model", "value is not finite");
                const auto *p = reinterpret_cast<const unsigned char *>(&v);
                t.bytes.insert(t.bytes.end(), p, p+4);
            }
            return t;
        };
        bundled["x"] = tensor(b, k);
        auto weight = [&](const char *name, uint64_t rows, uint64_t cols) {
            auto t = tensor(rows, cols);
            Slot s; s.kind = Slot::weight; s.name = name; s.desc = t.desc; s.data = std::move(t.bytes);
            return add(std::move(s));
        };
        Slot x; x.name = "x"; x.desc = bundled["x"].desc; x.desc.shape[0] = 0;
        auto last = add(std::move(x));
        const auto w1 = weight("w1", h, k), w2 = weight("w2", n, h);
        if (std::string more; in>>more) throw Error("model", "more values than B K H N says");
        auto node = [&](const char *op, const char *name, std::vector<size_t> from) {
            Slot s; s.name = name; s.kind = Slot::result; s.desc.dtype = APINFER_F32;
            last = add(std::move(s));
            nodes.push_back({op, "", std::move(from), last, nullptr});
        };
        node("linear", "hidden", {last, w1});
        node("relu", "active", {last});
        node("linear", "logits", {last, w2});
        outputs.push_back(last);
    }
    void parse() {
        if (!regular(model/"model.txt")) throw Error("model", "no model.txt in "+model.string());
        std::ifstream in(model/"model.txt");
        if (std::isdigit(in.peek())) return parse_mlp(in);
        bool head = false;
        for (std::string line; std::getline(in, line);) {
            const auto w = words(line);
            if (w.empty() || w[0][0]=='#') continue;
            if (!head) {
                if (w!=Strings{"apinfer-model","1"}) throw Error("model", "first line must be 'apinfer-model 1'");
                head = true;
                continue;
            }
            auto shape = [&](const std::string &s, bool any) {
                ApInferDesc d{};
                for (auto &p : split(s, ',')) {
                    if (d.rank==APINFER_MAX_RANK) throw Error("shape", "rank must be 1 to 8");
                    const bool open_axis = any && p=="-1";
                    d.shape[d.rank] = open_axis ? 0 : number<uint64_t>(p, "model");
                    if (!open_axis && !d.shape[d.rank]) throw Error("shape", "empty axis in "+s);
                    ++d.rank;
                }
                return d;
            };
            if (w[0]=="input" && w.size()==4) {
                Slot s; s.name = w[1]; s.desc = shape(w[3], true); s.desc.dtype = dtype_of(w[2]);
                add(std::move(s));
            } else if (w[0]=="weight" && w.size()>=8) {
                Slot s; s.kind = Slot::weight; s.name = w[1]; s.layout = w[3];
                s.desc = shape(w[4], false); s.desc.dtype = dtype_of(w[2]);
                const auto n = number<uint64_t>(w[7], "model");
                if (s.layout=="dense" ? n!=byte_size(s.desc) : !n)
                    throw Error("shape", "weight "+s.name+" has "+w[7]+" bytes for "+shape_text(s.desc));
                s.data = read_part(model, w[5], number<uint64_t>(w[6], "model"), n);
                for (size_t i=8; i<w.size(); ++i) {
                    if (w[i].rfind("attrs=",0)==0) s.attrs = w[i].substr(6);
                    else if (w[i].rfind("meta=",0)==0) {
                        const auto p = split(w[i].substr(5), ',');
                        if (p.size()!=3) throw Error("model", "meta takes file,offset,nbytes");
                        s.meta = read_part(model, p[0], number<uint64_t>(p[1],"model"), number<uint64_t>(p[2],"model"));
                    } else throw Error("model", "bad line '"+line+"'");
                }
                add(std::move(s));
            } else if (w[0]=="node" && (w.size()==4 || (w.size()==5 && w[4].rfind("attrs=",0)==0))) {
                Node n; n.op = w[1];
                if (w.size()==5) n.attrs = w[4].substr(6);
                for (auto &name : split(w[3], ',')) n.in.push_back(find(name));
                Slot s; s.name = w[2]; s.kind = Slot::result; s.desc.dtype = APINFER_F32;
                n.out = add(std::move(s));
                nodes.push_back(std::move(n));
            } else if (w[0]=="output" && w.size()==2) outputs.push_back(find(w[1]));
            else throw Error("model", "bad line '"+line+"'");
        }
        if (nodes.empty() || outputs.empty()) throw Error("model", "needs a node and an output");
        for (auto o : outputs) if (slots[o].kind!=Slot::result) throw Error("model", "an output must come from a node");
    }

    std::shared_ptr<Backend> start(const Manifest &m) {
        if (auto it = open.find(m.id); it!=open.end()) return it->second;
        if (auto it = failed.find(m.id); it!=failed.end()) throw it->second;
        try { return open[m.id] = std::make_shared<Backend>(m); }
        catch (const Error &e) { open.erase(m.id); failed.emplace(m.id, e); throw; }
    }
    void skip(const std::string &id, const std::string &why) {
        for (auto &s : skipped) if (s.id==id && s.reason==why) return;
        skipped.push_back({id, why});
    }
    std::shared_ptr<Backend> choose(const Installed &have, const Selection &pick, const std::string &op,
                                    const std::string &layout, const std::string &dtype) {
        const auto kernel = op+"/"+layout+"/"+dtype;
        auto it = pick.find(op);
        if (it==pick.end()) it = pick.find("*");
        if (it!=pick.end()) {                            // named: never replaced by another plugin
            const auto &id = it->second;
            check_id(id);
            for (auto &r : have.rejected) if (r.id==id) throw Error("rejected", id+": "+r.reason);
            for (auto &m : have.usable) if (m.id==id) {
                if (!m.has(op,layout,dtype)) throw Error("unsupported", id+" does not provide "+kernel);
                if (auto why = unavailable(m); !why.empty()) throw Error("unavailable", id+": "+why);
                return start(m);
            }
            throw Error("missing", id+" is not installed");
        }
        auto order = have.usable;
        std::stable_sort(order.begin(), order.end(), [](const Manifest &a, const Manifest &b) {
            return a.priority!=b.priority ? a.priority>b.priority : a.id<b.id; });
        std::string tried;
        auto pass = [&](const std::string &id, const std::string &why) { skip(id, why); tried += "; "+id+": "+why; };
        for (auto &r : have.rejected) pass(r.id, r.reason);
        for (auto &m : order) {
            if (!m.has(op,layout,dtype)) { pass(m.id, "does not provide "+kernel); continue; }
            if (auto why = unavailable(m); !why.empty()) { pass(m.id, why); continue; }
            try { return start(m); } catch (const Error &e) { pass(m.id, e.what()); }
        }
        throw Error("missing", "no usable plugin provides "+kernel+(tried.empty() ? "; none is installed" : tried));
    }
    void plan(const Installed &have, const Selection &pick) {
        std::set<std::string> ops{"*"};
        for (auto &n : nodes) ops.insert(n.op);
        for (auto &p : pick) if (!ops.count(p.first)) throw Error("selection", "the model has no operator "+p.first);
        for (auto &n : nodes) {
            std::string layout = "dense", dtype = dtype_name(slots[n.in[0]].desc.dtype);
            for (auto i : n.in) if (slots[i].kind==Slot::weight) {
                dtype = dtype_name(slots[i].desc.dtype);
                if (slots[i].layout=="dense") continue;
                if (layout!="dense" && layout!=slots[i].layout) throw Error("unsupported", "two packed layouts in one node");
                layout = slots[i].layout;
            }
            n.on = choose(have, pick, n.op, layout, dtype);
            providers.push_back({slots[n.out].name, n.op, layout, dtype, n.on->m.id, n.on->m.version, n.on->m.device});
            for (auto i : n.in) if (slots[i].kind==Slot::weight) place(slots[i], n.on, slots[i].data);
        }
        for (auto &s : slots) { s.data.clear(); s.data.shrink_to_fit(); s.meta.clear(); s.meta.shrink_to_fit(); }
    }

    static ValueP place(Slot &s, const std::shared_ptr<Backend> &on, const std::vector<unsigned char> &data) {
        auto &v = s.at[on->m.id];
        if (v) return v;
        auto next = std::make_shared<Value>(on);
        next->desc = s.desc;
        on->ok(on->api->load(on->ctx, data.data(), data.size(), &s.desc, s.layout.c_str(), s.attrs.c_str(),
                             s.meta.empty() ? nullptr : s.meta.data(), s.meta.size(), &next->handle), "load "+s.name);
        if (!next->handle) throw Error("kernel", on->m.id+" load "+s.name+": no handle");
        return v = next;
    }
    static Tensor fetch(const Value &v) {
        Tensor t; t.desc = v.desc; t.bytes.resize(byte_size(v.desc));
        v.on->ok(v.on->api->read(v.on->ctx, v.handle, t.bytes.data(), t.bytes.size()), "read");
        return t;
    }
    void clear() { for (auto &s : slots) if (s.kind!=Slot::weight) s.at.clear(); }
    void check(const Tensors &in) {
        size_t used = 0;
        for (auto &s : slots) if (s.kind==Slot::input) {
            auto it = in.find(s.name);
            if (it==in.end()) throw Error("input", s.name+" was not given");
            const auto &d = it->second.desc;
            if (d.dtype!=s.desc.dtype) throw Error("dtype", "input "+s.name+" is "+dtype_name(d.dtype));
            bool fits = d.rank==s.desc.rank;
            for (uint32_t i=0; fits && i<d.rank; ++i) fits = !s.desc.shape[i] || s.desc.shape[i]==d.shape[i];
            if (!fits) throw Error("shape", "input "+s.name+" is "+shape_text(d)+", the model takes "+shape_text(s.desc)+" (0 = any)");
            if (byte_size(d)!=it->second.bytes.size()) throw Error("shape", "input "+s.name+" has the wrong byte count");
            ++used;
        }
        if (used!=in.size()) throw Error("input", "the model has no such input");
    }
};

Session::Session(const fs::path &root, const fs::path &model, const Selection &pick) : impl(new Impl) {
    impl->model = model;
    impl->parse();
    impl->plan(discover(root), pick);
}
Session::~Session() = default;

Session::Tensors Session::run(const Tensors &inputs) {
    auto &s = *impl;
    s.check(inputs);
    struct Clean { Impl &i; ~Clean() { i.clear(); } } clean{s};
    std::vector<void *> handles;
    std::vector<ApInferDesc> descs;
    for (size_t k=0; k<s.nodes.size(); ++k) {
        auto &n = s.nodes[k];
        handles.clear(); descs.clear();
        s.providers[k].copies = 0;
        for (auto i : n.in) {
            auto &slot = s.slots[i];
            auto it = slot.at.find(n.on->m.id);
            ValueP v;
            if (it!=slot.at.end()) v = it->second;
            else if (slot.kind==Slot::input) {
                const auto &t = inputs.at(slot.name);
                const auto declared = slot.desc;
                slot.desc = t.desc;
                try { v = s.place(slot, n.on, t.bytes); } catch (...) { slot.desc = declared; throw; }
                slot.desc = declared;
            } else {                                     // result held by another plugin
                const auto t = s.fetch(*slot.at.begin()->second);
                slot.desc = t.desc;
                v = s.place(slot, n.on, t.bytes);
                ++s.providers[k].copies;
            }
            handles.push_back(v->handle); descs.push_back(v->desc);
        }
        ApInferDesc want{};
        const bool known = infer(n.op, descs, want);
        auto out = std::make_shared<Value>(n.on);
        n.on->ok(n.on->api->call(n.on->ctx, n.op.c_str(), handles.data(), static_cast<uint32_t>(handles.size()),
                                 n.attrs.c_str(), &out->handle, &out->desc), n.op);
        if (!out->handle) throw Error("kernel", n.on->m.id+" "+n.op+": no result");
        byte_size(out->desc);
        if (known && !same(want, out->desc))
            throw Error("kernel", n.on->m.id+" "+n.op+" returned "+shape_text(out->desc)+", expected "+shape_text(want));
        s.slots[n.out].at[n.on->m.id] = std::move(out);
    }
    Tensors result;
    for (auto o : s.outputs) result[s.slots[o].name] = s.fetch(*s.slots[o].at.begin()->second);
    return result;
}

Session::Tensors Session::run_direct(const Tensors &inputs) {
    auto &s = *impl;
    s.check(inputs);
    if (s.open.size()!=1) throw Error("selection", "run_direct needs a single plugin");
    auto &b = *s.open.begin()->second;
    const auto &api = *b.api;
    std::vector<void *> h(s.slots.size()), args;
    std::vector<ApInferDesc> d(s.slots.size());
    struct Clean { Impl &s; Backend &b; std::vector<void *> &h; ~Clean() {
        for (size_t i=0; i<h.size(); ++i) if (h[i] && s.slots[i].kind!=Slot::weight) b.api->release(b.ctx, h[i]);
    } } clean{s, b, h};
    for (size_t i=0; i<s.slots.size(); ++i) {
        if (s.slots[i].kind==Slot::weight && !s.slots[i].at.empty()) h[i] = s.slots[i].at.begin()->second->handle;
        if (s.slots[i].kind==Slot::input) {
            const auto &t = inputs.at(s.slots[i].name);
            b.ok(api.load(b.ctx, t.bytes.data(), t.bytes.size(), &t.desc, "dense", "", nullptr, 0, &h[i]), "load");
        }
    }
    for (auto &n : s.nodes) {
        args.clear();
        for (auto i : n.in) args.push_back(h[i]);
        b.ok(api.call(b.ctx, n.op.c_str(), args.data(), static_cast<uint32_t>(args.size()), n.attrs.c_str(),
                      &h[n.out], &d[n.out]), n.op);
    }
    Tensors result;
    for (auto o : s.outputs) {
        auto &t = result[s.slots[o].name];
        t.desc = d[o]; t.bytes.resize(byte_size(d[o]));
        b.ok(api.read(b.ctx, h[o], t.bytes.data(), t.bytes.size()), "read");
    }
    return result;
}

const Session::Tensors &Session::bundled_inputs() const { return impl->bundled; }
const std::vector<Provider> &Session::providers() const { return impl->providers; }
const std::vector<Rejected> &Session::skipped() const { return impl->skipped; }
std::vector<Memory> Session::memory() const {
    std::vector<Memory> out;
    for (auto &[id, b] : impl->open) {
        Memory m{id, 0, 0};
        b->ok(b->api->memory(b->ctx, &m.current, &m.peak), "memory");
        out.push_back(m);
    }
    return out;
}
}
