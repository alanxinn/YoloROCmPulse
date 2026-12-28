#pragma once

inline void Loss::dense(T x, float *labels, int S, float *loss, float factor) {
    int n = x.n * x.hw(), C = x.c;
    float gain = factor / n, grad = scale * gain;
    run(
        n, GPU_LAMBDA(int i) {
            int b = i / x.hw(), p = i % x.hw(),
                j = C == x.c && x.hw() == 1
                        ? b
                        : (b * S + (p / x.w * S + S / 2) / x.h) * S + (p % x.w * S + S / 2) / x.w;
            int truth = labels[j];
            if (truth < 0 || truth >= C)
                return;
            float mx = -INFINITY, sum = 0;
            for (int c = 0; c < C; c++)
                mx = fmaxf(mx, x.x[x.at(b, c, p)]);
            for (int c = 0; c < C; c++)
                sum += expf(x.x[x.at(b, c, p)] - mx);
            gpu::addAtomic(loss, gain * (logf(sum) + mx - x.x[x.at(b, truth, p)]));
            if (x.g)
                for (int c = 0; c < C; c++) {
                    int k = x.at(b, c, p);
                    x.g[k] += grad * (expf(x.x[k] - mx) / sum - (c == truth));
                }
        });
}
inline void Loss::semantic(T t, float *target, int S, float *loss, float factor, bool dice) {
    int C = t.c;
    T x = g.up(t, S / t.w, true, false);
    int N = x.n * x.hw();
    float *stats = g.tmp.alloc(C * 2 + 1, true), *probs = g.tmp.alloc(x.size(), true),
          *cost = g.tmp.alloc(N, true);
    bool city = C == 19 && paths::utf8(data.root.filename()).starts_with("cityscapes");
    float mul = scale;
    auto clsWeight = GPU_LAMBDA(int c) {
        float weights[19] = {.8373f,  .918f,   .866f,   1.0345f, 1.0166f, .9969f,  .9754f,
                             1.0489f, .8786f,  1.0023f, .9539f,  .9843f,  1.1116f, .9037f,
                             1.0865f, 1.0955f, 1.0865f, 1.1529f, 1.0507f};
        return city ? weights[c] : 1.f;
    };
    run(
        N, GPU_LAMBDA(int i) {
            int c = target[i], b = i / x.hw(), p = i % x.hw();
            if (c < 0 || c >= max(C, 2))
                return;
            float mx = -INFINITY, sum = 0;
            if (C > 1) {
                for (int k = 0; k < C; k++)
                    mx = fmaxf(mx, x.x[x.at(b, k, p)]);
                for (int k = 0; k < C; k++)
                    sum += expf(x.x[x.at(b, k, p)] - mx);
            }
            float wt = clsWeight(c);
            gpu::addAtomic(stats + 2 * C, wt);
            cost[i] = C == 1 ? bce(x.x[i], c) : wt * (logf(sum) + mx - x.x[x.at(b, c, p)]);
            for (int k = 0; k < C; k++) {
                int j = x.at(b, k, p);
                float v = C == 1 ? sig(x.x[i]) : expf(x.x[j] - mx) / sum, truth = C == 1 ? c : k == c;
                probs[j] = v;
                if (dice) {
                    if (truth)
                        gpu::addAtomic(stats + k, v);
                    gpu::addAtomic(stats + C + k, v + truth);
                }
            }
        });
    if (dice)
        run(C, GPU_LAMBDA(int c) { gpu::addAtomic(loss, factor * (1 - (2 * stats[c] + 1) / (stats[C + c] + 1)) / C); });
    run(
        N, GPU_LAMBDA(int i) {
            int c = target[i], b = i / x.hw(), p = i % x.hw();
            if (c < 0 || c >= max(C, 2))
                return;
            float norm = fmaxf(1, stats[2 * C]);
            gpu::addAtomic(loss, factor * cost[i] / norm);
            if (!x.g)
                return;
            float dot = 0;
            for (int k = 0; k < C; k++) {
                int j = x.at(b, k, p);
                float den = stats[C + k] + 1, truth = C == 1 ? c : k == c;
                float d = dice ? ((2 * stats[k] + 1) / den - 2 * truth) / (C * den) : 0;
                x.g[j] = d;
                dot += d * probs[j];
            }
            for (int k = 0; k < C; k++) {
                int j = x.at(b, k, p);
                float v = probs[j], truth = C == 1 ? c : k == c;
                x.g[j] = factor * mul * ((v - truth) * clsWeight(c) / norm + v * (x.g[j] - dot));
            }
        });
}
inline void Loss::depthLoss(T x, float *labels, int S, float *loss) {
    float mul = scale, logWeight = dlog, gradWeight = dgrad, lambda = dlam;
    T metres = g.tensor(x.n, 1, x.h, x.w);
    run(x.size(), GPU_LAMBDA(int i) { metres.x[i] = expf(fminf(5, fmaxf(-4, x.x[i]))); });
    g.record([=] {
        run(
            x.size(), GPU_LAMBDA(int i) {
                if (x.x[i] >= -4 && x.x[i] <= 5)
                    x.g[i] += metres.g[i] * metres.x[i];
            });
    });
    T full = g.up(metres, S / x.w, true);
    int n = full.size();
    float *stats = g.tmp.alloc(3, true), *err = g.tmp.alloc(n, true), *der = g.tmp.alloc(n, true);
    reduceRows(2, n, stats, GPU_LAMBDA(int row, int i) {
        if (labels[i] <= .001f) return 0.f;
        if (row == 1) return 1.f;
        err[i] = logf(full.x[i]) - logf(labels[i]);
        return err[i];
    });
    reduceRows(1, n, stats + 2, GPU_LAMBDA(int, int i) {
        return labels[i] > .001f && stats[1] >= 10 ? sq(err[i] - stats[0] / stats[1]) : 0.f;
    });
    run(
        n, GPU_LAMBDA(int i) {
            if (stats[1] < 10)
                return;
            float mean = stats[0] / stats[1],
                  L = sqrtf(stats[2] / stats[1] + (1 - lambda) * mean * mean + 1e-6f);
            if (i == 0)
                gpu::addAtomic(loss, logWeight * L);
            if (labels[i] > .001f)
                der[i] = logWeight * (err[i] - lambda * mean) / (stats[1] * L);
        });
    for (int step = 1; step <= 8; step *= 2) {
        int h = S / step, N = x.n * h * h;
        float *val = g.tmp.alloc(N), *cnt = g.tmp.alloc(N), *dv = g.tmp.alloc(N, true);
        auto index = GPU_LAMBDA(int i, int k) { return (i / h * step + k / step) * S + (i % h) * step + k % step; };
        run(
            N, GPU_LAMBDA(int i) {
                float v = 0, c = 0;
                for (int k = 0; k < step * step; k++) {
                    int j = index(i, k);
                    if (labels[j] > .001f) {
                        v += err[j];
                        c++;
                    }
                }
                val[i] = v / fmaxf(1, c);
                cnt[i] = c;
            });
        reduceRows(1, N, loss, GPU_LAMBDA(int, int i) {
                if (cnt[i] == 0 || stats[1] < 10) return 0.f;
                float total = 0;
                float f = gradWeight / (x.n * h * (h - 1));
                for (int k = 0; k < 2; k++) {
                    if ((k == 0 ? i % h : i / h % h) == h - 1)
                        continue;
                    int j = i + (k == 0 ? 1 : h);
                    if (cnt[j] == 0)
                        continue;
                    float d = val[i] - val[j], v = f * ((d > 0) - (d < 0));
                    total += f * fabsf(d);
                    gpu::addAtomic(dv + i, v);
                    gpu::addAtomic(dv + j, -v);
                }
                return total;
            });
        if (full.g)
            run(
                N, GPU_LAMBDA(int i) {
                    if (cnt[i] > 0)
                        for (int k = 0; k < step * step; k++) {
                            int j = index(i, k);
                            if (labels[j] > .001f)
                                der[j] += dv[i] / cnt[i];
                        }
                });
    }
    if (full.g)
        run(n, GPU_LAMBDA(int i) { full.g[i] += mul * der[i] / full.x[i]; });
}
