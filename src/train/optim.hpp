#pragma once
#include "core/graph.hpp"

// Keep one scale throughout an accumulation window. Packed convolution dY
// has to fit in FP16 before the optimizer can unscale the FP32 gradients.
struct LossScaler {
    static constexpr int growthInterval = 2000;
    float limit, value;
    int finiteSteps = 0;

    LossScaler(int precision, bool mixedBackward, const Str &task) {
        limit = precision == 16 ? 65536.f : 1.f;
        if (precision == 16 && mixedBackward && (task == "detect" || task == "segment"))
            limit = 16384.f;
        value = precision == 16 && mixedBackward && task == "pose" ? 8192.f : limit;
    }
    void restore(float saved, int growth) {
        require(std::isfinite(saved) && saved >= 1 && growth >= 0 && growth < growthInterval,
                "invalid AMP scaler state");
        value = min(saved, limit);
        finiteSteps = value < limit ? growth : 0;
    }
    void backoff() {
        if (value <= 1) throw NonfiniteLoss("nonfinite gradients at minimum loss scale");
        value = max(1.f, value / 2);
        finiteSteps = 0;
    }
    void success() {
        if (value < limit && ++finiteSteps == growthInterval) {
            value = min(limit, value * 2);
            finiteSteps = 0;
        }
    }
};

// Slot zero is the optimizer's norm. The remaining pairs hold each microbatch's
// loss and positive count in submission order, including a short last batch.
struct StepReports {
    static constexpr int limit = 64;
    float *device;
    double &loss;
    int &positives;
    int count = 0, images[limit]{};

    float *append(int n) {
        if (!device) return nullptr;
        require(count < limit, "loss report queue full");
        if (!count) gpu::zeroAsync(device + 1, 2 * limit);
        int slot = count++;
        images[slot] = n;
        return device + 1 + 2 * slot;
    }
    float collect() {
        auto values = readgpu(device, 1 + 2 * count);
        for (int i = 0; i < count; ++i) {
            float value = values[1 + 2 * i];
            if (!std::isfinite(value)) throw NonfiniteLoss("loss is not finite");
            loss += value * images[i];
            positives += int(values[2 + 2 * i]);
        }
        count = 0;
        return values[0];
    }
};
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
    float step(int accum, StepReports *reports = nullptr) {
        float inv = 1 / (scale * accum);
        // A captured graph must keep the same output address across steps.
        if (reports) require(reports->device != nullptr, "missing loss report buffer");
        if (reports && normOutput != reports->device) {
            normGraph.reset();
            normOutput = reports->device;
        }
        if (graphNorm && !normOutput)
            normOutput = g.persistent.alloc(1);
        float *stats = (graphNorm || reports) ? normOutput : g.tmp.alloc(1);
        gpu::zeroAsync(stats, 1);
        if (graphNorm) {
            // Parameter gradients and the freeze set are fixed after optimizer
            // construction. Loss scaling and warmup can change the multiplier.
            if (!normGraph || capturedInv != inv) {
                normGraph = make_unique<gpu::LaunchGraph>();
                normGraph->capture([&](gpu::Stream stream) { emitNorm(stats, inv, stream); });
                capturedInv = inv;
            }
            normGraph->launch();
        } else {
            emitNorm(stats, inv, nullptr);
        }
        // Validate every loss before the first weight, EMA or step mutation.
        float norm = sqrtf(reports ? reports->collect() : readgpu(stats, 1)[0]);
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
