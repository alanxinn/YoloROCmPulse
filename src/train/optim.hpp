#pragma once
#include "core/graph.hpp"
struct Optimizer {
    Graph &g;
    Str kind;
    int steps = 0;
    float lr = .001f, momentum = .937f, decay = .0005f, clip = 10, scale = 1, emaDecay = .9999f;
    bool ema = true;
    bool graphNorm = false;
    unique_ptr<gpu::LaunchGraph> normGraph;
    float *normOutput = nullptr, capturedInv = 0;
    Optimizer(Graph &g, Str name, bool ema) : g(g), kind(name), ema(ema) {
        if (kind == "auto")
            kind = "AdamW";
        require(set<Str>{"AdamW", "Adam", "SGD", "MuSGD"}.contains(kind), "unknown optimizer " + kind);
        for (auto &[name, p] : g.params) {
            int z = p.t.size();
            if (p.t.g) {
                p.m = g.persistent.alloc(z, true);
                p.v = g.persistent.alloc(z, true);
            }
            if (ema) {
                p.ema = g.persistent.alloc(z);
                copygpu(p.ema, p.t.x, z);
            }
        }
    }
    void swapEMA() {
        if (ema)
            for (auto &[k, p] : g.params) {
                swap(p.t.x, p.ema);
                p.packedMode = 0;
            }
    }
    void emitNorm(float *stats, float inv, gpu::Stream stream) {
        for (auto &[k, p] : g.params)
            if (p.t.g && !p.frozen) {
                auto t = p.t;
                int groups = (t.size() + 255) / 256;
                auto reduce = GPU_LAMBDA(int i) {
                    GPU_SHARED float a[256];
                    int j = gpu::lane();
                    float v = i < t.size() ? t.g[i] * inv : 0;
                    a[j] = v * v;
                    gpu::barrier();
                    for (int l = 128; l; l >>= 1) {
                        if (j < l)
                            a[j] += a[j + l];
                        gpu::barrier();
                    }
                    if (j == 0)
                        gpu::addAtomic(stats, a[0]);
                };
                gpu::runBlocks(groups, reduce, stream);
            }
    }
    float step(int accum) {
        float inv = 1 / (scale * accum);
        float *stats;
        if (graphNorm) {
            if (!normOutput)
                normOutput = g.persistent.alloc(1);
            stats = normOutput;
            gpu::zeroAsync(stats, 1);
            // Parameter gradients and the freeze set are fixed after optimizer
            // construction. Loss scaling and warmup can change the multiplier.
            if (!normGraph || capturedInv != inv) {
                normGraph = make_unique<gpu::LaunchGraph>();
                normGraph->capture([&](gpu::Stream stream) { emitNorm(stats, inv, stream); });
                capturedInv = inv;
            }
            normGraph->launch();
        } else {
            stats = g.tmp.alloc(1, true);
            emitNorm(stats, inv, nullptr);
        }
        float norm = sqrtf(readgpu(stats, 1)[0]);
        if (!std::isfinite(norm)) {
            if (scale <= 1)
                throw NonfiniteLoss("nonfinite gradients"); // trainer retries the epoch from last.ckpt
            g.zero();
            return -1;
        }
        steps++;
        float b1 = momentum, b2 = .999f, c1 = 1 - powf(b1, steps), c2 = 1 - powf(b2, steps),
              f = inv * min(1.f, clip / (norm + 1e-8f)), ed = emaDecay * (1 - expf(-steps / 2000.f));
        bool adam = kind == "Adam" || kind == "AdamW", decoupled = kind == "AdamW";
        for (auto &[k, p] : g.params) {
            if (p.frozen)
                continue;
            p.packedMode = 0;
            T t = p.t;
            float wd = p.decay ? decay : 0, *m = p.m, *v = p.v, *e = p.ema, rate = lr * p.lrScale;
            // Upstream MuSGD applies muon to matrices with ndim in {2, 4} (optim/muon.py).
            bool mu = kind == "MuSGD" && (p.dims.size() == 4 || p.dims.size() == 2);
            float *dir = mu ? muon(p, f) : nullptr;
            run(
                t.size(), GPU_LAMBDA(int i) {
                    if (t.g) {
                        float grad = t.g[i] * f + (decoupled ? 0 : wd * t.x[i]);
                        if (adam) {
                            m[i] = b1 * m[i] + (1 - b1) * grad;
                            v[i] = b2 * v[i] + (1 - b2) * grad * grad;
                            t.x[i] -= rate * ((m[i] / c1) / (sqrtf(v[i] / c2) + 1e-8f) +
                                              (decoupled ? wd * t.x[i] : 0));
                        } else {
                            m[i] = b1 * m[i] + grad;
                            float u = grad + b1 * m[i];
                            t.x[i] -= rate * (mu ? .2f * dir[i] + u : u); // upstream muon=0.2, sgd=1.0
                        }
                        t.g[i] = 0;
                    }
                    if (e)
                        e[i] += (1 - ed) * (t.x[i] - e[i]);
                });
        }
        return norm;
    }
    float *muon(Param &p, float f) {
        auto t = p.t;
        int z = t.size(), m = p.dims[0], n = z / m, q = min(m, n);
        auto *v = p.v;
        float mom = momentum;
        auto *x = g.tmp.alloc(z), *sum = g.tmp.alloc(1, true), *a = g.tmp.alloc(q * q),
             *b = g.tmp.alloc(q * q), *y = g.tmp.alloc(z);
        run(
            z, GPU_LAMBDA(int i) {
                v[i] = mom * v[i] + f * t.g[i];
                x[i] = f * t.g[i] + mom * v[i];
                gpu::addAtomic(sum, x[i] * x[i]);
            });
        run(z, GPU_LAMBDA(int i) { x[i] /= sqrtf(*sum) + 1e-7f; });
        for (int i = 0; i < 5; i++) {
            g.gemm(x, x, a, q, q, max(m, n), m > n, m <= n);
            g.gemm(a, a, b, q, q, q);
            run(
                q * q,
                GPU_LAMBDA(int l) { b[l] = 2.0315f * b[l] - 4.775f * a[l] + (l % (q + 1) == 0 ? 3.4445f : 0); });
            if (m > n)
                g.gemm(x, b, y, m, n, n);
            else
                g.gemm(b, x, y, m, n, m);
            swap(x, y);
        }
        return x;
    }
};
