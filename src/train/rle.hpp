#pragma once

inline T Loss::flowLayer(T x, Str name, int out, int activation) {
    int n = x.n, c = x.c;
    T y = g.tensor(n, out, 1, 1), w = g.param(name + ".weight", {out, c}), b = g.param(name + ".bias", {out});
    float *pre = g.tmp.alloc(y.size());
    g.gemm(x.x, w.x, pre, n, out, c, false, true);
    run(
        y.size(), GPU_LAMBDA(int i) {
            float u = pre[i] + b.x[i % out];
            pre[i] = u;
            y.x[i] = activation == 1 ? u * sig(u) : activation == 2 ? tanhf(u) : u;
        });
    g.record([=, this] {
        run(
            y.size(), GPU_LAMBDA(int i) {
                float u = pre[i], r = sig(u);
                y.g[i] *= activation == 1 ? r * (1 + u * (1 - r)) : activation == 2 ? 1 - sq(y.x[i]) : 1;
                gpu::addAtomic(b.g + i % out, y.g[i]);
            });
        g.gemm(y.g, w.x, x.g, n, c, out, false, false, 1);
        g.gemm(y.g, x.x, w.g, out, c, n, true, false, 1);
    });
    return y;
}
inline void Loss::rle(Grid grid, Object *gt, float *match, float *ids, float *scores, int M, int K, int nk,
                      int dim, float *loss, float factor) {
    int N = M * K * nk;
    T error = g.tensor(N, 2, 1, 1);
    float *valid = g.tmp.alloc(N, true), *count = g.tmp.alloc(1, true), *sigma = g.tmp.alloc(2 * N),
          *ld = g.tmp.alloc(N, true);
    float mul = scale;
    run(
        N, GPU_LAMBDA(int i) {
            int l = i / nk, m = l / K, j = ids[l], b = gt[m].b, k = i % nk;
            auto &o = gt[m];
            error.x[2 * i] = error.x[2 * i + 1] = 0;
            if (scores[l] <= 0 || match[b * grid.A + j] != m || o.pts[k * 3 + 2] <= 0)
                return;
            auto t = grid.loc(j);
            float s = grid.S / t.w;
            valid[i] = nk == 17 ? ((k == 9 || k == 10 || k >= 15)             ? 1.5f
                                   : (k == 7 || k == 8 || k == 13 || k == 14) ? 1.2f
                                                                              : 1.f)
                                : 1.f;
            gpu::addAtomic(count, 1.f);
            for (int r = 0; r < 2; r++) {
                int ch = 4 + grid.C;
                float u = t.x[t.at(b, ch + k * dim + r, j)],
                      v = sig(t.x[t.at(b, ch + nk * dim + k * 2 + r, j)]) + 1e-6f;
                sigma[2 * i + r] = v;
                error.x[2 * i + r] =
                    fmaxf(-100, fminf(100, (u + (r ? j / t.w : j % t.w) + .5f - o.pts[k * 3 + r] / s) / v));
            }
        });
    g.record([=] {
        run(
            N, GPU_LAMBDA(int i) {
                if (!valid[i])
                    return;
                int l = i / nk, m = l / K, j = ids[l], b = gt[m].b, k = i % nk;
                auto t = grid.loc(j);
                for (int r = 0; r < 2; r++) {
                    int f = 2 * i + r, ch = 4 + grid.C;
                    float u = error.x[f], v = sigma[f], gain = valid[i] * factor * mul / fmaxf(*count, 1),
                          d = error.g[f] + gain * ((u > 0) - (u < 0));
                    t.g[t.at(b, ch + k * dim + r, j)] += d / v;
                    t.g[t.at(b, ch + nk * dim + k * 2 + r, j)] += (2 * gain - d * u) * (1 - v);
                }
            });
    });
    T z = error;
    for (int i = 5; i >= 0; i--) {
        int active = i % 2;
        T a = g.tensor(N, 2, 1, 1), prev = z;
        run(2 * N, GPU_LAMBDA(int j) { a.x[j] = (j % 2 == active) ? 0 : prev.x[j]; });
        g.record([=] {
            run(
                2 * N, GPU_LAMBDA(int j) {
                    if (j % 2 != active)
                        prev.g[j] += a.g[j];
                });
        });
        auto net = [&](Str k) {
            Str p = "model.23.flow_model." + k + "." + to_string(i);
            return flowLayer(flowLayer(flowLayer(a, p + ".0", 64, 1), p + ".2", 64, 1), p + ".4", 2,
                             k == "s" ? 2 : 0);
        };
        T s = net("s"), t = net("t");
        z = g.tensor(N, 2, 1, 1);
        run(
            N, GPU_LAMBDA(int j) {
                int u = 2 * j + active;
                z.x[u] = (prev.x[u] - t.x[u]) * expf(-s.x[u]);
                z.x[u ^ 1] = prev.x[u ^ 1];
                ld[j] += s.x[u];
            });
        g.record([=] {
            run(
                N, GPU_LAMBDA(int j) {
                    if (!valid[j])
                        return;
                    int u = 2 * j + active;
                    float d = z.g[u] * expf(-s.x[u]);
                    prev.g[u] += d;
                    prev.g[u ^ 1] += z.g[u ^ 1];
                    t.g[u] -= d;
                    s.g[u] += 2 * valid[j] * factor * mul / fmaxf(*count, 1) - z.g[u] * z.x[u];
                });
        });
    }
    run(
        N, GPU_LAMBDA(int j) {
            if (!valid[j])
                return;
            float gain = valid[j] * factor / fmaxf(*count, 1), v = 2 * (ld[j] + 1.837877f);
            for (int u = 2 * j; u < 2 * j + 2; u++) {
                v += sq(z.x[u]) + logf(2 * sq(sigma[u])) + fabsf(error.x[u]);
                if (z.g)
                    z.g[u] = 2 * gain * mul * z.x[u];
            }
            gpu::addAtomic(loss, gain * v);
        });
}
