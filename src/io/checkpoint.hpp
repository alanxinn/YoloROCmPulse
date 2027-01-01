#pragma once
#include "core/graph.hpp"
#include "io/yaml.hpp"

#include <fstream>
#include <iomanip>
#include <sstream>

namespace checkpoint {
struct State {
    int epoch = 0, steps = 0, stale = 0;
    float best = 1e30f, lossScale = 1;
    Str model, optimizer, data;
    Str rng;
    int scaleGrowth = 0;
};
struct Slot {
    Str name;
    float *ptr;
    int size;
    vector<int> shape;
};
inline vector<Slot> slots(Graph &g, bool full) {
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
inline Str quote(const Str &s) {
    std::ostringstream out;
    for (char c : s)
        require((unsigned char)c >= 32, "bad control char");
    out << std::quoted(s);
    return out.str();
}
inline void save(fs::path path, Graph &g, State state, bool full) {
    auto items = slots(g, full);
    std::ostringstream h;
    h << std::setprecision(10);
    h << "{\"__metadata__\": {\"model\": " << quote(state.model) << ", \"data\": " << quote(state.data)
      << ", \"epoch\": \"" << state.epoch << "\", \"steps\": \"" << state.steps << "\", \"stale\": \""
      << state.stale << "\", \"best\": \"" << state.best << "\", \"scale\": \"" << state.lossScale
      << "\", \"scale_growth\": \"" << state.scaleGrowth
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
    auto tmp = path;
    tmp += ".partial";
    std::ofstream out(tmp, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write((char *)&len, 8);
    out.write(header.data(), len);
    for (auto &a : items) {
        auto v = readgpu(a.ptr, a.size);
        out.write((char *)v.data(), a.size * 4ull);
    }
    out.close();
    fs::rename(tmp, path);
}
inline State load(fs::path file, Graph *g = nullptr, bool full = true) {
    std::ifstream f(file, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    uint64_t n;
    f.read((char *)&n, 8);
    require(n < 64 * 1024 * 1024, "bad checkpoint");
    Str h(n, 0);
    f.read(h.data(), n);
    auto cfg = YAML::Load(h), m = cfg["__metadata__"];
    State s{m["epoch"].as<int>(),     m["steps"].as<int>(),   m["stale"].as<int>(),
            m["best"].as<float>(),    m["scale"].as<float>(), m["model"].as<Str>(),
            m["optimizer"].as<Str>(), m["data"].as<Str>(),    m["rng"].as<Str>()};
    if (m["scale_growth"]) s.scaleGrowth = m["scale_growth"].as<int>();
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
    if (g)
        g->invalidateWeights();
    return s;
}
} // namespace checkpoint
