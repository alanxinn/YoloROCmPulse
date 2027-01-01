#pragma once
#include "registry.hpp"
#include "core/graph.hpp"

struct Predictions {
    vector<T> many, one;
    T proto, dense, aux;
};

struct Network {
    Graph &g;
    Architecture &arch;
    int nc, nk, dim;
    Str task;
    bool e2e, legacy;
    float width, depth;
    int limit;
    int headIndex = -1; // layer index of the head, for MuSGD head lr boost
    Network(Graph &g, Architecture &a, int classes, int points = 17, int dims = 3)
        : g(g), arch(a), nc(classes), nk(points), dim(dims), task(a.task), e2e(a.info.end2end),
          legacy(a.info.legacy) {
        auto v = a.cfg["scales"][a.scale];
        depth = v[0].as<float>();
        width = v[1].as<float>();
        limit = v[2].as<int>();
    }
    int scale(int c) { return 8 * int(ceilf(min(c, limit) * width / 8)); }
    T cv(T x, Str p, int c, int k = 1, int s = 1, bool act = true, bool dw = false);
    T attention(T x, Str p);
    T psa(T x, Str p);
    T bottle(T x, Str p, bool skip, int hidden);
    T c3(T x, Str p);
    T block(T x, Str p, Str type, int c, int n, YAML::Node args);
    T towerTail(T x, const Str &p, int h, int out, float init);
    T tower(T x, Str p, int h, int out, float init = 0);
    vector<T> detect(vector<T> xs, Str p, bool one);
    Predictions head(vector<T> xs, Str p, YAML::Node a);
    Predictions forward(T input) {
        vector<T> layers;
        for (Str group : {"backbone", "head"})
            for (auto row : arch.cfg[group]) {
                Str p = "model." + to_string(layers.size()), type = row[2].as<Str>();
                auto args = row[3];
                vector<T> xs;
                auto from = [&](int i) {
                    xs.push_back(i == -1 ? (layers.empty() ? input : layers.back()) : layers.at(i));
                };
                if (row[0].IsSequence())
                    for (auto f : row[0])
                        from(f.as<int>());
                else
                    from(row[0].as<int>());
                int n = max(1, int(nearbyintf(row[1].as<int>() * depth)));
                if (type == "nn.Upsample")
                    layers.push_back(g.up(xs[0]));
                else if (type == "Concat")
                    layers.push_back(g.cat(xs));
                else if (set<Str>{"Classify", "Detect", "Pose", "Pose26", "Segment", "Segment26", "OBB",
                                  "OBB26", "SemanticSegment", "Depth"}
                             .contains(type))
                    {
                        headIndex = int(layers.size());
                        return head(xs, p, args);
                    }
                else
                    layers.push_back(block(xs[0], p, type, scale(args[0].as<int>()), n, args));
            }
        throw runtime_error("missing head");
    }
};

#include "modules.hpp"
#include "heads.hpp"
