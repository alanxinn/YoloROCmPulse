#pragma once
#include "optim.hpp"
namespace checkpoint {
struct State {
    int epoch = 0, steps = 0, stale = 0;
    float best = 1e30f, lossScale = 1;
    Str model, optimizer, data;
    Str rng;
};
struct Slot {
    Str name;
    float *ptr;
    int size;
    vector<int> shape;
};
vector<Slot> slots(Graph &g, bool full) {
    vector<Slot> a;
    for (auto &[k, p] : g.params) {
        auto add = [&](Str name, float *v) {
            if (v)
                a.push_back({name, v, p.t.size(), p.dims});
        };
        add(k, full || !p.ema ? p.t.x : p.ema);
        if (full) {
            add("ema." + k, p.ema);
            add("m." + k, p.m);
            add("v." + k, p.v);
        }
    }
    return a;
}
Str quote(const Str &s) {
    ostringstream out;
    for (char c : s)
        require((unsigned char)c >= 32, "bad control char");
    out << quoted(s);
    return out.str();
}
void save(fs::path path, Graph &g, State state, bool full) {
    auto items = slots(g, full);
    ostringstream h;
    h << setprecision(10);
    h << "{\"__metadata__\": {\"model\": " << quote(state.model) << ", \"data\": " << quote(state.data)
      << ", \"epoch\": \"" << state.epoch << "\", \"steps\": \"" << state.steps << "\", \"stale\": \""
      << state.stale << "\", \"best\": \"" << state.best << "\", \"scale\": \"" << state.lossScale
      << "\", \"optimizer\": " << quote(state.optimizer) << ", \"rng\": " << quote(full ? state.rng : "")
      << "}";
    size_t off = 0;
    for (auto &a : items) {
        h << ", " << quote(a.name) << ": {\"dtype\": \"F32\", \"shape\": [";
        int i = 0;
        for (int d : a.shape)
            h << (i++ ? ", " : "") << d;
        h << "], \"data_offsets\": [" << off << ", " << off + 4ull * a.size << "]}";
        off += 4ull * a.size;
    }
    h << "}";
    Str header = h.str();
    while (header.size() % 8)
        header += ' ';
    uint64_t len = header.size();
    auto tmp = path.string() + ".partial";
    ofstream out(tmp, ios::binary);
    out.exceptions(ios::failbit | ios::badbit);
    out.write((char *)&len, 8);
    out.write(header.data(), len);
    for (auto &a : items) {
        auto v = readgpu(a.ptr, a.size);
        out.write((char *)v.data(), a.size * 4ull);
    }
    out.close();
    fs::rename(tmp, path);
}
State load(fs::path file, Graph *g = nullptr, bool full = true) {
    ifstream f(file, ios::binary);
    f.exceptions(ios::badbit | ios::failbit);
    uint64_t n;
    f.read((char *)&n, 8);
    require(n < 64 * 1024 * 1024, "bad checkpoint");
    Str h(n, 0);
    f.read(h.data(), n);
    auto cfg = YAML::Load(h), m = cfg["__metadata__"];
    State s{m["epoch"].as<int>(),     m["steps"].as<int>(),   m["stale"].as<int>(),
            m["best"].as<float>(),    m["scale"].as<float>(), m["model"].as<Str>(),
            m["optimizer"].as<Str>(), m["data"].as<Str>(),    m["rng"].as<Str>()};
    if (g)
        for (auto &a : slots(*g, full)) {
            auto d = cfg[a.name];
            require(d && d["shape"].as<vector<int>>() == a.shape && d["dtype"].as<Str>() == "F32",
                    "missing or mismatched " + a.name);
            auto offs = d["data_offsets"].as<vector<size_t>>();
            require(offs.size() == 2 && offs[1] == offs[0] + 4ull * a.size, "bad offsets");
            f.seekg(8 + n + offs[0]);
            V v(a.size);
            f.read((char *)v.data(), 4ull * a.size);
            writegpu(a.ptr, v);
        }
    return s;
}
} // namespace checkpoint
