#pragma once

inline T Loss::flowLayer(T x, Str name, int out, int activation) {
    int n = x.n, c = x.c;
    auto *timer = g.startLayer(name, "rle", x, out, 1, 1);
    T y = g.tensor(n, out, 1, 1), w = g.param(name + ".weight", {out, c}), b = g.param(name + ".bias", {out});
    float *pre = activation == 1 && y.g ? g.tmp.alloc(y.size()) : y.x;
    g.gemm(x.x, w.x, pre, n, out, c, false, true);
    run(
        y.size(), GPU_LAMBDA(int i) {
            float u = pre[i] + b.x[i % out];
            if (pre != y.x) pre[i] = u;
            y.x[i] = activation == 1 ? u * sig(u) : activation == 2 ? tanhf(u) : u;
        });
    g.record([=, this] {
        if (out == 64 && activation == 1) {
            // Keep adjacent lanes on adjacent hidden channels. Reduce 32 rows
            // per block before writing the bias gradient.
            gpu::runBlocks((n + 31) / 32, GPU_LAMBDA(int idx) {
                int lane = gpu::lane(), first = (idx / 256) * 32;
                float sum = 0;
                for (int row = first + lane / 64; row < first + 32 && row < n; row += 4) {
                    int i = row * 64 + lane % 64;
                    float u = pre[i], r = sig(u);
                    y.g[i] *= r * (1 + u * (1 - r));
                    sum += y.g[i];
                }
                GPU_SHARED float part[256];
                part[lane] = sum;
                gpu::barrier();
                if (lane < 64)
                    gpu::addAtomic(b.g + lane, part[lane] + part[lane + 64] + part[lane + 128] + part[lane + 192]);
            });
        } else {
            reduceRows(out, n, b.g, GPU_LAMBDA(int channel, int row) {
                int i = row * out + channel;
                if (activation == 2) y.g[i] *= 1 - sq(y.x[i]);
                else if (activation == 1) {
                    float u = pre[i], r = sig(u);
                    y.g[i] *= r * (1 + u * (1 - r));
                }
                return y.g[i];
            });
        }
        g.gemm(y.g, w.x, x.g, n, c, out, false, false, 1);
        g.gemm(y.g, x.x, w.g, out, c, n, true, false, 1);
    });
    g.endLayer(timer);
    return y;
}
inline void Loss::rle(RleHead many, RleHead one, Object *gt, const int *points, int pointCount,
                      int nk, int dim, float *loss) {
    // RealNVP operates independently on each row. Concatenating the two
    // batches shares all 36 linear layers, but never their loss denominators.
    int split = pointCount * many.K, N = split + pointCount * one.K;
    struct Row { int l, k; };
    auto locate = GPU_LAMBDA(int i) {
        if (!points) return Row{i / nk, i % nk};
        int index = i < split ? i : i - split;
        int K = i < split ? many.K : one.K;
        int point = points[index / K];
        return Row{point / nk * K + index % K, point % nk};
    };
    T error = g.tensor(N, 2, 1, 1);
    float *valid = g.tmp.alloc(N, true), *count = g.tmp.alloc(2, true), *sigma = g.tmp.alloc(2 * N),
          *ld = g.tmp.alloc(N, true);
    float mul = scale;
    run(
        N, GPU_LAMBDA(int i) {
            const auto &head = i < split ? many : one;
            auto [l, k] = locate(i);
            int m = l / head.K, j = head.ids[l], b = gt[m].b;
            auto &o = gt[m];
            error.x[2 * i] = error.x[2 * i + 1] = 0;
            if (head.scores[l] <= 0 || gpu::rankedIndex(head.winners[b * head.grid.A + j]) != l || o.pts[k * 3 + 2] <= 0)
                return;
            auto t = head.grid.loc(j);
            float s = head.grid.S / t.w;
            valid[i] = nk == 17 ? ((k == 9 || k == 10 || k >= 15)             ? 1.5f
                                   : (k == 7 || k == 8 || k == 13 || k == 14) ? 1.2f
                                                                              : 1.f)
                                : 1.f;
            gpu::addAtomic(count + (i >= split), 1.f);
            for (int r = 0; r < 2; r++) {
                int ch = 4 + head.grid.C;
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
                const auto &head = i < split ? many : one;
                auto [l, k] = locate(i);
                int j = head.ids[l], b = gt[l / head.K].b;
                auto t = head.grid.loc(j);
                for (int r = 0; r < 2; r++) {
                    int f = 2 * i + r, ch = 4 + head.grid.C;
                    float u = error.x[f], v = sigma[f], gain = valid[i] * head.gain * mul / fmaxf(count[i >= split], 1),
                          d = error.g[f] + gain * ((u > 0) - (u < 0));
                    t.g[t.at(b, ch + k * dim + r, j)] += d / v;
                    t.g[t.at(b, ch + nk * dim + k * 2 + r, j)] += (2 * gain - d * u) * (1 - v);
                }
            });
    });
    auto rowGain = GPU_LAMBDA(int j) {
        return valid[j] * (j < split ? many.gain : one.gain) / fmaxf(count[j >= split], 1);
    };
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
                    s.g[u] += 2 * rowGain(j) * mul - z.g[u] * z.x[u];
                });
        });
    }
    reduceRows(1, N, loss, GPU_LAMBDA(int, int j) {
            if (!valid[j])
                return 0.f;
            float gain = rowGain(j), v = 2 * (ld[j] + 1.837877f);
            for (int u = 2 * j; u < 2 * j + 2; u++) {
                v += sq(z.x[u]) + logf(2 * sq(sigma[u])) + fabsf(error.x[u]);
                if (z.g)
                    z.g[u] = 2 * gain * mul * z.x[u];
            }
            return gain * v;
        });
}
