#pragma once
#include "attention.hpp"

inline T Network::cv(T x, Str p, int c, int k, int s, bool act, bool dw) {
    return g.conv(x, p, c, k, s, act, dw);
}
inline T Network::attention(T x, Str p) {
    int heads = max(1, x.c / 64), d = x.c / heads, k = d / 2, N = x.hw(), B = x.n * heads;
    T t = cv(x, p + ".qkv", 2 * x.c, 1, 1, false);
    auto *timer = g.startLayer(p, "attention", x, x.c, 1, 1);
    if (g.batchAttention && g.train && k > 0 && (2 * k + d) * heads == t.c) {
        if (timer) timer->path = g.attentionTile && g.attentionTile < N ? "tiled" : "batched";
        T v = g.slice(t, 2 * k, d, heads);
        T y = batchAttention(g, t, v, heads);
        g.endLayer(timer);
        return cv(g.add(y, cv(v, p + ".pe", x.c, 3, 1, false, true)), p + ".proj", x.c, 1, 1, false);
    }
    T q = g.slice(t, 0, k, heads), key = g.slice(t, k, k, heads), v = g.slice(t, 2 * k, d, heads);
    T a = g.tensor(B, 1, N, N), y = g.tensor(x.n, x.c, x.h, x.w);
    float scale = 1 / sqrtf(k);
    for (int i = 0; i < B; i++)
        g.gemm(q.x + i * k * N, key.x + i * k * N, a.x + i * N * N, N, N, k, true, false, 0, scale);
    run(
        B * N, GPU_LAMBDA(int i) {
            float *l = a.x + i * N, m = -INFINITY, s = 0;
            for (int j = 0; j < N; j++)
                m = fmaxf(m, l[j]);
            for (int j = 0; j < N; j++) {
                l[j] = expf(l[j] - m);
                s += l[j];
            }
            for (int j = 0; j < N; j++)
                l[j] /= s;
        });
    for (int i = 0; i < B; i++)
        g.gemm(v.x + i * d * N, a.x + i * N * N, y.x + i * d * N, d, N, N, false, true);
    g.record([=, this] {
        for (int i = 0; i < B; i++) {
            g.gemm(y.g + i * d * N, a.x + i * N * N, v.g + i * d * N, d, N, N, false, false, 1);
            g.gemm(y.g + i * d * N, v.x + i * d * N, a.g + i * N * N, N, N, d, true);
        }
        run(
            B * N, GPU_LAMBDA(int i) {
                float *l = a.x + i * N, *u = a.g + i * N, s = 0;
                for (int j = 0; j < N; j++)
                    s += l[j] * u[j];
                for (int j = 0; j < N; j++)
                    u[j] = (u[j] - s) * l[j] * scale;
            });
        for (int i = 0; i < B; i++) {
            g.gemm(key.x + i * k * N, a.g + i * N * N, q.g + i * k * N, k, N, N, false, true, 1);
            g.gemm(q.x + i * k * N, a.g + i * N * N, key.g + i * k * N, k, N, N, false, false, 1);
        }
    });
    g.endLayer(timer);
    return cv(g.add(y, cv(v, p + ".pe", x.c, 3, 1, false, true)), p + ".proj", x.c, 1, 1, false);
}
inline T Network::psa(T x, Str p) {
    x = g.add(x, attention(x, p + ".attn"));
    return g.add(x, cv(cv(x, p + ".ffn.0", 2 * x.c), p + ".ffn.1", x.c, 1, 1, false));
}
inline T Network::bottle(T x, Str p, bool skip, int hidden) {
    T y = cv(cv(x, p + ".cv1", hidden, 3), p + ".cv2", x.c, 3);
    return skip ? g.add(x, y) : y;
}
inline T Network::c3(T x, Str p) {
    int h = x.c / 2;
    T y = cv(x, p + ".cv1", h);
    for (int i = 0; i < 2; i++)
        y = bottle(y, p + ".m." + to_string(i), true, h);
    return cv(g.cat({y, cv(x, p + ".cv2", h)}), p + ".cv3", x.c);
}
inline T Network::block(T x, Str p, Str type, int c, int n, YAML::Node args) {
    if (type == "Conv")
        return cv(x, p, c, args[1].as<int>(), args[2].as<int>());
    if (type == "SPPF") {
        vector<T> a = {cv(x, p + ".cv1", x.c / 2, 1, 1, !e2e)};
        for (int i = 0; i < 3; i++)
            a.push_back(g.pool(a.back()));
        auto y = cv(g.cat(a), p + ".cv2", c);
        return args.size() > 3 && args[3].as<bool>() ? g.add(x, y) : y;
    }
    require(type == "C2f" || type == "C3k2" || type == "C2PSA", "unknown module " + type);
    int h = c * (args.size() > 2 ? args[2].as<float>() : .5f);
    auto t = cv(x, p + ".cv1", 2 * h);
    // C2f and C3k2 concatenate both halves in their original order. Only the first
    // bottleneck needs the second half as a separate contiguous tensor.
    bool compact = (g.compactC2f && type == "C2f") || (g.compactC3k2 && type == "C3k2");
    vector<T> a = compact ? vector<T>{t} : vector<T>{g.slice(t, 0, h), g.slice(t, h, h)};
    bool flag = args.size() > 1 && args[1].as<bool>();
    for (int i = 0; i < n; i++) {
        T y = compact && i == 0 ? g.slice(t, h, h) : a.back();
        Str m = p + ".m." + to_string(i);
        if (type == "C2PSA") {
            a.back() = psa(y, m);
            continue;
        }
        if (type == "C2f")
            y = bottle(y, m, flag, h);
        else if (args.size() > 3 && args[3].as<bool>())
            y = psa(bottle(y, m + ".0", true, h / 2), m + ".1");
        else if (flag || Str("mlx").find(arch.scale) != Str::npos)
            y = c3(y, m);
        else
            y = bottle(y, m, true, h / 2);
        a.push_back(y);
    }
    return cv(g.cat(a), p + ".cv2", c);
}
