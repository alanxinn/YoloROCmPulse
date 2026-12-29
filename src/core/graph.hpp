#pragma once
#include "tensor.hpp"

struct Graph {
    Device &dev;
    Pool persistent, tmp;
    map<Str, Param> params;
    vector<function<void()>> tape;
    mt19937 rng;
    bool train = true;
    int precision = 0;
    Graph(Device &d, int seed) : dev(d), rng(seed) {}
    void begin(bool training) {
        tape.clear();
        tmp.reset();
        train = training;
    }
    void back() {
        for (auto it = tape.rbegin(); it != tape.rend(); ++it)
            (*it)();
        tape.clear();
    }
    template <class F> void record(F f) {
        if (train)
            tape.emplace_back(f);
    }
    T tensor(int n, int c, int h, int w, bool grad = true) {
        size_t z = size_t(n) * c * h * w;
        return {tmp.alloc(z), grad && train ? tmp.alloc(z, true) : nullptr, n, c, h, w};
    }
    T param(Str key, vector<int> dims, float init = 0, bool opt = true, bool random = false) {
        auto [it, fresh] = params.try_emplace(key);
        Param &p = it->second;
        if (fresh) {
            p.dims = dims;
            int z = std::accumulate(dims.begin(), dims.end(), 1, multiplies<int>());
            p.t = {persistent.alloc(z), opt ? persistent.alloc(z, true) : nullptr, 1, z, 1, 1};
            p.decay = random;
            if (random) {
                normal_distribution<float> normal(0, init);
                V v(z);
                for (auto &a : v)
                    a = normal(rng);
                writegpu(p.t.x, v);
            } else {
                float *dst = p.t.x;
                run(z, GPU_LAMBDA(int i) { dst[i] = init; });
            }
        }
        require(p.dims == dims, "inconsistent parameter " + key);
        return p.t;
    }
    void zero() {
        for (auto &[k, p] : params)
            if (p.t.g)
                gpu::zeroAsync(p.t.g, p.t.size());
    }
    T add(T a, T b) {
        require(a.shape() == b.shape(), "residual shape mismatch");
        auto y = tensor(a.n, a.c, a.h, a.w);
        run(y.size(), GPU_LAMBDA(int i) { y.x[i] = a.x[i] + b.x[i]; });
        record([=] {
            run(
                y.size(), GPU_LAMBDA(int i) {
                    if (a.g)
                        a.g[i] += y.g[i];
                    if (b.g)
                        b.g[i] += y.g[i];
                });
        });
        return y;
    }
    T cat(vector<T> xs) {
        auto a = xs.at(0);
        int c = 0;
        for (auto x : xs) {
            require(x.n == a.n && x.hw() == a.hw(), "concat mismatch");
            c += x.c;
        }
        T y = tensor(a.n, c, a.h, a.w);
        int off = 0;
        for (auto x : xs) {
            run(
                x.size(), GPU_LAMBDA(int i) {
                    int b = i / (x.c * x.hw());
                    y.x[i + (b * (c - x.c) + off) * x.hw()] = x.x[i];
                });
            record([=] {
                if (x.g)
                    run(
                        x.size(), GPU_LAMBDA(int i) {
                            int b = i / (x.c * x.hw());
                            x.g[i] += y.g[i + (b * (c - x.c) + off) * x.hw()];
                        });
            });
            off += x.c;
        }
        return y;
    }
    T slice(T x, int start, int c, int groups = 1) {
        T y = tensor(x.n, c * groups, x.h, x.w);
        auto index = GPU_LAMBDA(int i) {
            int j = i / x.hw();
            return x.at(j / y.c, (j % y.c) / c * (x.c / groups) + start + j % c, i % x.hw());
        };
        run(y.size(), GPU_LAMBDA(int i) { y.x[i] = x.x[index(i)]; });
        record([=] {
            if (x.g)
                run(y.size(), GPU_LAMBDA(int i) { x.g[index(i)] += y.g[i]; });
        });
        return y;
    }
    T up(T x, int s = 2, bool linear = false, bool corners = true) {
        auto y = tensor(x.n, x.c, x.h * s, x.w * s);
        auto op = GPU_LAMBDA(int i, bool bw) {
            int r = i % y.hw() / y.w, u = i % y.w, base = i / y.hw() * x.hw();
            if (!linear) {
                int j = base + r / s * x.w + u / s;
                if (bw)
                    gpu::addAtomic(x.g + j, y.g[i]);
                else
                    y.x[i] = x.x[j];
                return;
            }
            float a = corners ? float(r) * (x.h - 1) / (y.h - 1) : (r + .5f) / s - .5f,
                  b = corners ? float(u) * (x.w - 1) / (y.w - 1) : (u + .5f) / s - .5f, v = 0;
            int ar = floorf(a), bc = floorf(b);
            for (int l = 0; l < 4; l++) {
                int h = ar + l / 2, w = bc + l % 2,
                    j = base + min(max(h, 0), x.h - 1) * x.w + min(max(w, 0), x.w - 1);
                float f = (1 - fabsf(a - h)) * (1 - fabsf(b - w));
                if (bw)
                    gpu::addAtomic(x.g + j, y.g[i] * f);
                else
                    v += x.x[j] * f;
            }
            if (!bw)
                y.x[i] = v;
        };
        run(y.size(), GPU_LAMBDA(int i) { op(i, false); });
        record([=] { run(y.size(), GPU_LAMBDA(int i) { op(i, true); }); });
        return y;
    }

    T pool(T x, bool avg = false) {
        T y = tensor(x.n, x.c, avg ? 1 : x.h, avg ? 1 : x.w);
        auto op = make_shared<gpu::PoolOp>(x, y, avg);
        size_t bytes = train ? op->workspaceSize() : 0;
        void *workspace = bytes ? tmp.alloc((bytes + 3) / 4) : nullptr;
        op->forward(dev, x.x, y.x, train, workspace, bytes);
        record([=, this] {
            auto dx = tmp.alloc(x.size());
            op->backward(dev, y.x, y.g, x.x, dx, workspace);
            run(x.size(), GPU_LAMBDA(int i) { x.g[i] += dx[i]; });
        });
        return y;
    }
    void gemm(float *a, float *b, float *c, int m, int n, int k, bool ta = false, bool tb = false,
              float beta = 0, float alpha = 1) {
        gpu::gemm(dev, a, b, c, m, n, k, ta, tb, beta, alpha);
    }
    T raw(T x, Str name, int co, int k = 1, int s = 1, bool dw = false, bool bias = true, float bi = 0,
          bool linear = false) {
        int ci = x.c, K = (dw ? 1 : ci) * k * k;
        T y = tensor(x.n, co, (x.h + s - 1) / s, (x.w + s - 1) / s);
        T w = param(name + ".weight", linear ? vector<int>{co, ci} : vector<int>{co, dw ? 1 : ci, k, k},
                    sqrtf(2.f / K), true, true);
        int N = y.hw(), B = x.n;
        auto spatial = GPU_LAMBDA(int j, int l) {
            int r = (j / y.w) * s + l / k - k / 2, c = (j % y.w) * s + l % k - k / 2;
            return r < 0 || c < 0 || r >= x.h || c >= x.w ? -1 : r * x.w + c;
        };
        if (dw) {
            require(co == ci, "bad depthwise convolution");
            require(s == 1 && k % 2 == 1, "depthwise layer requires unit stride and odd kernel");
            auto apply = GPU_LAMBDA(int i, bool rev) {
                int b = i / N, ch = b % ci;
                float a = 0;
                for (int l = 0; l < K; l++) {
                    int p = spatial(i % N, l);
                    if (p < 0) continue;
                    int j = b * N + p;
                    a += (rev ? y.g[j] : x.x[j]) * w.x[ch * K + (rev ? K - 1 - l : l)];
                }
                if (rev) x.g[i] += a;
                else y.x[i] = a;
            };
            run(y.size(), GPU_LAMBDA(int i) { apply(i, false); });
            record([=] {
                if (x.g) run(x.size(), GPU_LAMBDA(int i) { apply(i, true); });
                reduceRows(w.size(), B * N, w.g, GPU_LAMBDA(int row, int i) {
                    const int ch = row / K, b = i / N, p = spatial(i % N, row % K);
                    return p < 0 ? 0.f : y.g[y.at(b, ch, i % N)] * x.x[x.at(b, ch, p)];
                });
            });
        } else {
            bool simple = k == 1 && s == 1;
            int len = K * N;
            auto op = GPU_LAMBDA(int i) {
                int p = spatial(i % N, (i / N) % (k * k));
                return p == -1 ? -1 : ((i / N) / (k * k)) * x.hw() + p;
            };
            float *col = simple ? x.x : tmp.alloc(size_t(B) * len);
            if (!simple)
                run(
                    B * len, GPU_LAMBDA(int i) {
                        int j = op(i);
                        col[i] = j < 0 ? 0 : x.x[j];
                    });

            float *wx = w.x;
            if (precision) {
                auto a = gpu::pack(tmp, wx, w.size(), precision);
                auto b = gpu::pack(tmp, col, B * len, precision);
                for (int i = 0; i < B; i++)
                    gpu::mixedGemm(dev, precision, a, b + i * len, y.x + i * co * N, co, N, K);
            } else
                for (int i = 0; i < B; i++)
                    gemm(wx, col + i * len, y.x + i * co * N, co, N, K);
            record([=, this] {
                float *dc = x.g && !simple ? tmp.alloc(len) : nullptr;
                for (int i = 0; i < B; i++) {
                    auto dy = y.g + i * co * N;
                    gemm(dy, col + i * len, w.g, co, K, N, false, true, 1);
                    if (!x.g)
                        continue;
                    if (simple)
                        gemm(wx, dy, x.g + i * len, K, N, co, true, false, 1);
                    else {
                        gemm(wx, dy, dc, K, N, co, true);
                        run(
                            ci * x.hw(), GPU_LAMBDA(int l) {
                                // Gather all patches covering this input. One writer per pixel.
                                int ch = l / x.hw(), row = l % x.hw() / x.w, col = l % x.w;
                                float sum = 0;
                                for (int u = (row + k / 2) % s; u < k; u += s) {
                                    int a = (row + k / 2 - u) / s;
                                    if (a < 0 || a >= y.h) continue;
                                    for (int v = (col + k / 2) % s; v < k; v += s) {
                                        int b = (col + k / 2 - v) / s;
                                        if (b >= 0 && b < y.w)
                                            sum += dc[((ch * k + u) * k + v) * N + a * y.w + b];
                                    }
                                }
                                x.g[i * ci * x.hw() + l] += sum;
                            });
                    }
                }
            });
        }
        if (bias) {
            T b = param(name + ".bias", {co}, bi);
            run(y.size(), GPU_LAMBDA(int i) { y.x[i] += b.x[i / N % co]; });
            record([=] { biasGrad(y, b); });
        }
        return y;
    }
    T bn(T x, Str name, bool act) {
        int C = x.c, N = x.hw(), M = N * x.n;
        T y = tensor(x.n, C, x.h, x.w);
        auto g = param(name + ".weight", {C}, 1), b = param(name + ".bias", {C}),
             m = param(name + ".running_mean", {C}, 0, false),
             v = param(name + ".running_var", {C}, 1, false);
        float *stats = tmp.alloc(2 * C);
        bool training = train && !params.at(name + ".weight").frozen;
        auto fn = GPU_LAMBDA(int c, bool rev) {
            GPU_SHARED float s[256], ss[256];
            int t = gpu::lane();
            float a = 0, d = 0;
            if (training || rev)
                for (int j = t; j < M; j += 256) {
                    int i = (j / N * C + c) * N + j % N;
                    float f = x.x[i];
                    if (rev) {
                        float z = (f - stats[c]) * stats[C + c], u = z * g.x[c] + b.x[c],
                              r = 1 / (1 + expf(-u)), q = y.g[i] * (act ? r * (1 + u * (1 - r)) : 1);
                        y.g[i] = q;
                        a += q;
                        d += q * z;
                    } else {
                        a += f;
                        d += f * f;
                    }
                }
            s[t] = a;
            ss[t] = d;
            gpu::barrier();
            for (int i = 128; i; i >>= 1) {
                if (t < i) {
                    s[t] += s[t + i];
                    ss[t] += ss[t + i];
                }
                gpu::barrier();
            }
            float mean = rev        ? stats[c]
                         : training ? s[0] / M
                                    : m.x[c],
                  var = training ? fmaxf(0, ss[0] / M - mean * mean) : v.x[c],
                  inv = rev ? stats[C + c] : gpu::reciprocalSqrt(var + .001f);
            if (t == 0) {
                if (rev) {
                    if (training) {
                        b.g[c] += s[0];
                        g.g[c] += ss[0];
                    }
                } else {
                    stats[c] = mean;
                    stats[C + c] = inv;
                    if (training) {
                        m.x[c] = .97f * m.x[c] + .03f * mean;
                        v.x[c] = .97f * v.x[c] + .03f * var * M / max(M - 1, 1);
                    }
                }
            }
            for (int j = t; j < M; j += 256) {
                int i = (j / N * C + c) * N + j % N;
                float z = (x.x[i] - mean) * inv;
                if (rev)
                    x.g[i] += g.x[c] * inv * (training ? y.g[i] - (s[0] + z * ss[0]) / M : y.g[i]);
                else {
                    float u = z * g.x[c] + b.x[c];
                    y.x[i] = act ? u / (1 + expf(-u)) : u;
                }
            }
        };
        auto launch = [=](bool rev) {
            auto f = GPU_LAMBDA(int c) { fn(c / 256, rev); };
            gpu::runBlocks(C, f);
        };
        launch(false);
        record([=] { launch(true); });
        return y;
    }
    T conv(T x, Str p, int c, int k = 1, int s = 1, bool act = true, bool dw = false) {
        return bn(raw(x, p + ".conv", c, k, s, dw, false), p + ".bn", act);
    }
    T transpose(T x, Str p) {
        int C = x.c, N = x.hw(), K = 4 * C;
        auto w = param(p + ".weight", {C, C, 2, 2}, sqrtf(1.f / C), true, true), b = param(p + ".bias", {C});
        T y = tensor(x.n, C, x.h * 2, x.w * 2);
        float *z = tmp.alloc(y.size());
        auto idx = GPU_LAMBDA(int i) {
            int u = i % y.w, r = i % y.hw() / y.w;
            return (i / y.hw() * 4 + 2 * (r % 2) + u % 2) * N + r / 2 * x.w + u / 2;
        };
        for (int i = 0; i < x.n; i++)
            gemm(w.x, x.x + i * C * N, z + i * K * N, K, N, C, true);
        run(y.size(), GPU_LAMBDA(int i) { y.x[i] = z[idx(i)] + b.x[i / y.hw() % C]; });
        record([=, this] {
            run(
                y.size(), GPU_LAMBDA(int i) {
                    z[idx(i)] = y.g[i];
                });
            biasGrad(y, b);
            for (int i = 0; i < x.n; i++) {
                gemm(x.x + i * C * N, z + i * K * N, w.g, C, K, N, false, true, 1);
                gemm(w.x, z + i * K * N, x.g + i * C * N, C, N, K, false, false, 1);
            }
        });
        return y;
    }
};
