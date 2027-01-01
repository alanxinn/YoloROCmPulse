#pragma once
#include "tensor.hpp"

struct Graph {
    Device &dev;
    Pool persistent, tmp;
    float *convScratch = nullptr;
    int scratchCapacity = 0;
    bool reuseWorkspace = false, spatial3x3 = false;
    bool groupedSplitK = false;
    bool gatherUpsample = false, compactC2f = false, shareHeadCols = false;
    int splitKBudget = 0;
    float *convWorkspace(int capacity) {
        if (capacity > scratchCapacity) {
            convScratch = persistent.alloc(capacity);
            scratchCapacity = capacity;
        }
        return convScratch;
    }
    bool batchedGemm = false, batchAttention = false, compactC3k2 = false;
    int attentionTile = 0, waveTile = 0;
    bool parallelBN = false, ampBackward = false, splitK = false;
    bool waveBN = false, fusedBN = false, directDx3x3 = false;
    int dxMaxChannels = 80;
    bool smallDx = false;
    bool waveStride2 = false, transposeDx = false;
    bool waveForward = false, waveDw = false, waveDx = false, padded3x3 = false;
    bool cacheWeights = false, directGrad = false, conv3x3 = false;
    bool miopenConv = false;
    Pool nativeScratch;
    map<vector<int>, unique_ptr<gpu::NativeConv>> plans;
    float *pixelLut = nullptr;
    struct LayerTiming {
        gpu::Event start, end, gradStart, gradEnd;
        Str name, kind, path;
        int weightBatches, waveWeights, inputBatches, waveInputs;
        size_t columnBytes, scratchBytes;
        int n, channels, h, w, out, kernel, stride;
    };
    vector<unique_ptr<LayerTiming>> timings;
    size_t measured = 0;
    bool traceLayers = false;
    map<Str, Param> params;
    vector<function<void()>> tape;
    mt19937 rng;
    bool train = true, replay = false;
    int precision = 0;
    Graph(Device &d, int seed) : dev(d), rng(seed) {}
    void invalidateWeights() {
        for (auto &[name, p] : params)
            p.packedMode = 0;
    }
    const float *normalizationTable() {
        if (!pixelLut) {
            V values(256);
            for (int i = 0; i < 256; ++i)
                values[i] = i / 255.f;
            pixelLut = persistent.alloc(values.size());
            writegpu(pixelLut, values);
        }
        return pixelLut;
    }
    void begin(bool training, bool trace = false, bool retry = false) {
        tape.clear();
        tmp.reset();
        train = training;
        replay = retry;
        traceLayers = training && trace;
        measured = 0;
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
    // The tape runs in reverse: record the backward stop before the layer.
    LayerTiming *startLayer(const Str &name, const char *kind, T x, int out, int k, int s) {
        if (!traceLayers)
            return nullptr;
        if (timings.size() == measured)
            timings.push_back(make_unique<LayerTiming>());
        auto t = timings[measured++].get();
        t->name = name;
        t->kind = kind;
        t->path = kind;
        t->weightBatches = t->waveWeights = t->inputBatches = t->waveInputs = 0;
        t->columnBytes = t->scratchBytes = 0;
        t->n = x.n;
        t->channels = x.c;
        t->h = x.h;
        t->w = x.w;
        t->out = out;
        t->kernel = k;
        t->stride = s;
        record([t] { t->gradEnd.record(); });
        t->start.record();
        return t;
    }
    void endLayer(LayerTiming *t) {
        if (t) {
            t->end.record();
            record([t] { t->gradStart.record(); });
        }
    }
    T tensor(int n, int c, int h, int w, bool grad = true, bool clearGrad = true) {
        size_t z = size_t(n) * c * h * w;
        return {tmp.alloc(z), grad && train ? tmp.alloc(z, clearGrad) : nullptr, n, c, h, w};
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
        if (gatherUpsample && !linear && s == 2) {
            // Each 2x2 output patch has one owner. Preserve gradients already
            // contributed by other branches, without four contending atomics.
            record([=] {
                if (!x.g) return;
                run(x.size(), GPU_LAMBDA(int i) {
                    int j = 2 * (i / x.w) * y.w + 2 * (i % x.w);
                    const float *p = y.g + j;
                    x.g[i] += (p[0] + p[1]) + (p[y.w] + p[y.w + 1]);
                });
            });
        } else if (x.g)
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
    // Local to a consecutive pair of 3x3 stride-one head convolutions. The
    // packed view can alias convScratch, so no intervening convolution is safe.
    struct HeadColumns {
        float *fp32 = nullptr;
        uint16_t *packed = nullptr;
    };
    T raw(T x, Str name, int co, int k = 1, int s = 1, bool dw = false, bool bias = true, float bi = 0,
          bool linear = false, bool exclusiveBN = false, HeadColumns *shared = nullptr) {
        auto timer = startLayer(name, dw ? "depthwise" : "conv", x, co, k, s);
        int ci = x.c, K = (dw ? 1 : ci) * k * k;
        T y = tensor(x.n, co, (x.h + s - 1) / s, (x.w + s - 1) / s, true, !exclusiveBN);
        T w = param(name + ".weight", linear ? vector<int>{co, ci} : vector<int>{co, dw ? 1 : ci, k, k},
                    sqrtf(2.f / K), true, true);
        int N = y.hw(), B = x.n;
        gpu::NativeConv *native = nullptr;
        if (miopenConv && train && !dw && k == 3 && !(ampBackward && precision)) {
            auto [it, fresh] = plans.try_emplace(vector<int>{B, ci, x.h, x.w, co, s, x.g != nullptr, precision});
            if (fresh) {
                try {
                    it->second = make_unique<gpu::NativeConv>(dev, x, y, s, precision == 0);
                } catch (const runtime_error &e) {
                    cerr << "MIOpen fallback " << name << " batch=" << B << " " << e.what() << endl;
                }
            }
            native = it->second.get();
        }
        auto spatial = GPU_LAMBDA(int j, int l) {
            int r = (j / y.w) * s + l / k - k / 2, c = (j % y.w) * s + l % k - k / 2;
            return r < 0 || c < 0 || r >= x.h || c >= x.w ? -1 : r * x.w + c;
        };
        if (timer && !dw) timer->path = native && !precision ? "miopen" : "blas";
        if (native && !precision) {
            native->forward(dev, nativeScratch, x, w, y);
            record([=, this] { native->backward(dev, nativeScratch, x, w, y); });
        } else if (dw) {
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
            int mode = precision;
            bool mixed = train && ampBackward && mode;
            float *col = simple ? x.x : nullptr;
            uint16_t *packedW = nullptr, *packedCol = nullptr;
            // 144 MiB fits all eight 80x80x80 dCol matrices for a 3x3 convolution.
            const int scratchFloats = reuseWorkspace ? (36 << 20) : (1 << 24);
            auto packedInput = [&] {
                size_t size = (size_t(B) * len + 1) / 2;
                // All GEMMs run on the same stream. Only mixed backward reads
                // packed activations again, so it must keep a private copy.
                float *ptr = reuseWorkspace && train && !mixed && size <= size_t(scratchFloats)
                                 ? convWorkspace(scratchFloats) : tmp.alloc(size);
                return reinterpret_cast<uint16_t *>(ptr);
            };
            bool spatialKernel = spatial3x3 && k == 3 && s == 1;
            bool specialized = spatialKernel || (conv3x3 && k == 3 && (s == 1 || s == 2));
            // Keep only a 1-pixel halo instead of nine shifted FP16 planes.
            // The same buffer feeds forward and the split weight gradient.
            bool padded = padded3x3 && mixed && mode == 16 && spatialKernel && !shared &&
                          waveForward && waveDw && ci <= 80 && co <= 80 && N >= 4096 &&
                          gpu::supportsWaveInput3x3(ci, co, x.w, B) && B <= 1023;
            int paddedLen = (x.h + 2) * (x.w + 2) * ci;
            if (padded) {
                packedCol = reinterpret_cast<uint16_t *>(tmp.alloc(size_t(B) * paddedLen / 2));
                run(B * paddedLen, GPU_LAMBDA(int i) {
                    int row = i / (x.w + 2), c = i % (x.w + 2) - 1;
                    int plane = row / (x.h + 2), r = row % (x.h + 2) - 1;
                    packedCol[i] = unsigned(r) < unsigned(x.h) && unsigned(c) < unsigned(x.w)
                                   ? gpu::packValue(x.x[(plane * x.h + r) * x.w + c], 16) : 0;
                });
            } else if (shared && (shared->fp32 || shared->packed)) {
                col = shared->fp32;
                packedCol = shared->packed;
            } else if (specialized) {
                if (!mixed && !native)
                    col = tmp.alloc(size_t(B) * len);
                if (mode)
                    packedCol = packedInput();
                // Expand one source pixel into nine distinct destinations. Each
                // plane is a shifted copy, with zeros at the padded boundary.
                if (spatialKernel) {
                    run(B * ci * N, GPU_LAMBDA(int i) {
                        int plane = i / N, pos = i % N, row = pos / x.w, c = pos % x.w;
                        float f = x.x[i];
                        uint16_t packed = packedCol ? gpu::packValue(f, mode) : 0;
                        #pragma unroll
                        for (int d = 0; d < 9; ++d) {
                            int r = row + 1 - d / 3, z = c + 1 - d % 3;
                            bool valid = unsigned(r) < unsigned(x.h) && unsigned(z) < unsigned(x.w);
                            if (r < 0) r = x.h - 1;
                            if (r == x.h) r = 0;
                            if (z < 0) z = x.w - 1;
                            if (z == x.w) z = 0;
                            int j = (plane * 9 + d) * N + r * x.w + z;
                            if (col) col[j] = valid ? f : 0.f;
                            if (packedCol) packedCol[j] = valid ? packed : 0;
                        }
                    });
                } else run(B * len, GPU_LAMBDA(int i) {
                    int plane = i / N, pos = i % N, d = plane % 9;
                    int row = (pos / y.w) * s + d / 3 - 1, c = (pos % y.w) * s + d % 3 - 1;
                    float f = row < 0 || c < 0 || row >= x.h || c >= x.w
                                  ? 0.f : x.x[(plane / 9 * x.h + row) * x.w + c];
                    if (col)
                        col[i] = f;
                    if (packedCol)
                        packedCol[i] = gpu::packValue(f, mode);
                });
            } else if (!simple && (mixed || native)) {
                // Neither GEMM needs an FP32 im2col matrix in mixed training.
                packedCol = packedInput();
                run(B * len, GPU_LAMBDA(int i) {
                    int j = op(i);
                    packedCol[i] = j < 0 ? 0 : gpu::packValue(x.x[j], mode);
                });
            } else if (!simple) {
                col = tmp.alloc(size_t(B) * len);
                run(
                    B * len, GPU_LAMBDA(int i) {
                        int j = op(i);
                        col[i] = j < 0 ? 0 : x.x[j];
                    });
            }

            float *wx = w.x;
            bool batched = batchedGemm && B > 1;
            if (mode) {
                if (cacheWeights && train) {
                    auto &p = params.at(name + ".weight");
                    if (!p.packed)
                        p.packed = reinterpret_cast<uint16_t *>(persistent.alloc((size_t(w.size()) + 1) / 2));
                    if (p.packedMode != mode) {
                        gpu::packInto(p.packed, wx, w.size(), mode);
                        p.packedMode = mode;
                    }
                    packedW = p.packed;
                } else
                    packedW = gpu::pack(tmp, wx, w.size(), mode);
                if (!packedCol) {
                    packedCol = packedInput();
                    gpu::packInto(packedCol, col, B * len, mode);
                }
                if (padded) {
                    auto wt = reinterpret_cast<uint16_t *>(tmp.alloc(w.size() / 2));
                    run(w.size(), GPU_LAMBDA(int j) {
                        wt[(j / K * 9 + j % 9) * ci + j % K / 9] = packedW[j];
                    });
                    if (timer) timer->path = "wmma_padded";
                    gpu::spatialWave3x3<true>(wt, packedCol, y.x, B, co, ci, x.h, x.w);
                } else if (waveForward && train && batched && mode == 16 &&
                           gpu::tryWaveProduct(packedW, packedCol, y.x, co, N, K, B, 1, false, waveTile)) {
                    if (timer) timer->path = "wmma";
                } else {
                    int step = batched ? B : 1;
                    for (int i = 0; i < B; i += step)
                        gpu::mixedGemm(dev, mode, packedW, packedCol + i * len, y.x + i * co * N, co, N, K, step);
                }
            } else if (batched)
                gpu::batchedGemm(dev, wx, col, y.x, co, N, K, B, true);
            else
                for (int i = 0; i < B; i++)
                    gemm(wx, col + i * len, y.x + i * co * N, co, N, K);
            if (timer) {
                // Logical view sizes, not the allocator's peak usage.
                timer->columnBytes = (col && col != x.x ? size_t(B) * len * sizeof(float) : 0) +
                    (packedCol ? size_t(B) * (padded ? paddedLen : len) * sizeof(uint16_t) : 0);
            }
            if (shared)
                *shared = {col, packedCol};
            record([=, this] {
                if (native) {
                    native->backward(dev, nativeScratch, x, w, y);
                    return;
                }
                // Reuse scratch across layers and tiles on the same stream. dW and
                // dCol never overlap in time.
                int parts = 1;
                if (splitK && N >= 4096 && w.size() <= 65536) {
                    // Few output channels and a long reduction otherwise leave
                    // most CUs idle. Use only aligned, equally sized slices.
                    while (parts < 64 && N / parts >= 768 && N % (parts * 16) == 0)
                        parts *= 2;
                }
                if (padded && N % (parts * 16)) parts /= 2;
                bool small = smallDx && s == 1 && mixed && x.h == 40 && x.w == 40;
                bool direct = directDx3x3 && x.g && k == 3 && (N >= 4096 || small) &&
                              ci <= dxMaxChannels && co <= dxMaxChannels;
                bool directDx = direct && s == 1 && !mixed && ci % 16 == 0 && co % 8 == 0;
                bool stride2 = waveStride2 && s == 2 && x.h == 2 * y.h && x.w == 2 * y.w;
                bool directWave = direct && (s == 1 || stride2) && mixed && waveDx && mode == 16 &&
                                  gpu::supportsWaveInput3x3(ci, co, small ? N : y.w, B);
                int dcWidth = x.g && !simple && !directDx && !directWave ? len : 0;
                if (parts > 1 && splitKBudget > 0) {
                    // Budget partial dW matrices across a full tile. Halving retains
                    // the original alignment and never drops an image.
                    int images = batched ? min(B, scratchFloats / max(w.size(), dcWidth)) : 1;
                    while (parts > 1 && parts > splitKBudget / max(1, images))
                        parts /= 2;
                }
                int width = max(w.size() * parts, dcWidth);
                int tile = batched ? min(B, scratchFloats / width) : 1;
                if (!tile || width > scratchFloats)
                    parts = 1;
                float *scratch = nullptr;
                if (tile > 1 || parts > 1) {
                    scratch = convWorkspace(scratchFloats);
                } else {
                    tile = 1;
                    if (dcWidth)
                        scratch = tmp.alloc(dcWidth);
                }
                if (timer)
                    timer->scratchBytes = sizeof(float) * size_t(tile) *
                        max(dcWidth, tile * parts > 1 ? w.size() * parts : 0);
                gpu::SplitWeightBatch group(tmp, groupedSplitK && tile > 1 && parts > 1 ? tile * parts : 0);
                auto packedDy = mixed ? gpu::pack(tmp, y.g, y.size(), mode) : nullptr;
                uint16_t *transposed = nullptr;
                // A small weight transpose makes each subsequent wave load a
                // contiguous 16-element fragment instead of 16 strided values.
                bool useTranspose = transposeDx && !directWave && waveDx && mixed && mode == 16 && x.g &&
                                    N <= 1600 && (N | co | K) % 16 == 0 && B > 1;
                if (directWave || useTranspose) {
                    transposed = reinterpret_cast<uint16_t *>(tmp.alloc(w.size() / 2));
                    run(w.size(), GPU_LAMBDA(int j) { transposed[(j % K) * co + j / K] = packedW[j]; });
                }
                for (int i = 0; i < B; i += tile) {
                    int count = min(tile, B - i);
                    auto dy = y.g + i * co * N;
                    auto dy16 = mixed ? packedDy + i * co * N : nullptr;
                    bool waveWeight = padded || (waveDw && mixed && mode == 16 &&
                        gpu::tryWaveProduct<gpu::WaveOp::WeightGrad>(
                            dy16, packedCol + i * len, count * parts > 1 ? scratch : w.g,
                            co, K, N, count, parts, count * parts == 1));
                    if (timer) {
                        timer->weightBatches += count;
                        if (waveWeight) timer->waveWeights += count;
                        if (x.g) timer->inputBatches += count;
                    }
                    if (padded) {
                        gpu::paddedWeight3x3(dy16, packedCol + i * paddedLen, count * parts > 1 ? scratch : w.g,
                                             co, ci, x.h, x.w, count, parts);
                    } else if (!waveWeight && parts > 1) {
                        bool grouped = false;
                        if (groupedSplitK && count > 1) {
                            grouped = mixed
                                ? group.launch(dev, mode, dy16, packedCol + i * len, scratch, co, K, N, parts, count)
                                : group.launch(dev, 0, dy, col + i * len, scratch, co, K, N, parts, count);
                            if (!grouped) {
                                cerr << "Grouped Split-K fallback: batched rocBLAS unavailable, using per-image GEMM" << endl;
                                groupedSplitK = false;
                            }
                        }
                        for (int j = 0; !grouped && j < count; ++j) {
                            const void *grad = mixed ? static_cast<const void *>(dy16 + j * co * N) : dy + j * co * N;
                            const void *input = mixed ? static_cast<const void *>(packedCol + (i + j) * len)
                                                      : col + (i + j) * len;
                            gpu::splitWeightGrad(dev, mixed ? mode : 0, grad, input,
                                                 scratch + j * parts * w.size(), co, K, N, parts);
                        }
                    } else if (mixed) {
                        if (!waveWeight)
                            gpu::mixedGemm(dev, mode, dy16, packedCol + i * len, count > 1 ? scratch : w.g,
                                           co, K, N, count, false, false, true, count > 1 ? 0 : 1);
                    } else if (count > 1)
                        gpu::batchedGemm(dev, dy, col + i * len, scratch, co, K, N, count, false, false, true);
                    else
                        gemm(dy, col + i * len, w.g, co, K, N, false, true, 1);
                    if (count * parts > 1) {
                        run(w.size(), GPU_LAMBDA(int j) {
                            float total = w.g[j];
                            for (int b = 0; b < count * parts; ++b)
                                total += scratch[b * w.size() + j];
                            w.g[j] = total;
                        });
                    }
                    if (!x.g)
                        continue;
                    if (directWave) {
                        if (timer) timer->waveInputs += count;
                        if (stride2)
                            gpu::stride2Wave3x3(transposed, dy16, x.g + i * ci * x.hw(), count, ci, co, y.h, y.w);
                        else
                            gpu::spatialWave3x3(transposed, dy16, x.g + i * ci * N, count, ci, co, x.h, x.w);
                        continue;
                    }
                    if (directDx) {
                        gpu::inputGrad3x3(wx, dy, x.g + i * ci * N, count, ci, co, x.h, x.w);
                        continue;
                    }
                    float *dc = simple ? x.g + i * len : scratch;
                    if (mixed) {
                        bool waveInput = waveDx && mode == 16 &&
                            (useTranspose ? gpu::tryWaveProduct(transposed, dy16, dc, K, N, co, count, 1, simple)
                                          : gpu::tryWaveProduct<gpu::WaveOp::InputGrad>(
                                                packedW, dy16, dc, K, N, co, count, 1, simple));
                        if (timer && waveInput) timer->waveInputs += count;
                        if (!waveInput)
                            gpu::mixedGemm(dev, mode, packedW, dy16, dc, K, N, co, count, true, true, false, simple ? 1 : 0);
                    } else if (count > 1)
                        gpu::batchedGemm(dev, wx, dy, dc, K, N, co, count, true, true, false, simple ? 1 : 0);
                    else
                        gemm(wx, dy, dc, K, N, co, true, false, simple ? 1 : 0);
                    if (spatialKernel) {
                        run(count * ci * N, GPU_LAMBDA(int l) {
                            int plane = l / N, pos = l % N, row = pos / x.w, c = pos % x.w;
                            float sum = 0.f;
                            #pragma unroll
                            for (int d = 0; d < 9; ++d) {
                                int r = row + 1 - d / 3, z = c + 1 - d % 3;
                                if (unsigned(r) < unsigned(x.h) && unsigned(z) < unsigned(x.w))
                                    sum += dc[(plane * 9 + d) * N + r * x.w + z];
                            }
                            x.g[i * ci * N + l] += sum;
                        });
                    } else if (specialized) {
                        run(count * ci * x.hw(), GPU_LAMBDA(int l) {
                            int ch = l / x.hw(), row = l % x.hw() / x.w, c = l % x.w;
                            float sum = 0;
                            // For stride two, only offsets of the matching parity contribute.
                            for (int u = 0; u < 3; ++u) {
                                int r = row + 1 - u;
                                if (r < 0 || (s == 2 && (r & 1))) continue;
                                int a = s == 2 ? r / 2 : r;
                                if (a >= y.h) continue;
                                for (int v = 0; v < 3; ++v) {
                                    int z = c + 1 - v;
                                    if (z < 0 || (s == 2 && (z & 1))) continue;
                                    int b = s == 2 ? z / 2 : z;
                                    if (b < y.w)
                                        sum += dc[(ch * 9 + u * 3 + v) * N + a * y.w + b];
                                }
                            }
                            x.g[i * ci * x.hw() + l] += sum;
                        });
                    } else if (!simple) {
                        run(
                            count * ci * x.hw(), GPU_LAMBDA(int l) {
                                // ch includes the tile-local batch offset in dCol.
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
        endLayer(timer);
        return y;
    }
    T bn(T x, Str name, bool act, bool overwrite = false) {
        auto timer = startLayer(name, "bn", x, x.c, 1, 1);
        int C = x.c, N = x.hw(), M = N * x.n;
        T y = tensor(x.n, C, x.h, x.w);
        auto g = param(name + ".weight", {C}, 1), b = param(name + ".bias", {C}),
             m = param(name + ".running_mean", {C}, 0, false),
             v = param(name + ".running_var", {C}, 1, false);
        bool training = train && !params.at(name + ".weight").frozen;
        // A retried backward still needs training-mode BN and parameter
        // gradients. The first pass already updated the running statistics.
        bool updateRunning = training && !replay;
        // Multiple blocks keep high-resolution, low-channel maps parallel. The
        // second pass combines partial sums in fixed order, once per channel.
        int tiles = parallelBN && training && M >= 8192 && C <= 256 ? min(64, (M + 2047) / 2048) : 1;
        bool fused = fusedBN && waveBN && tiles > 1 && N % 4 == 0;
        float *stats = tmp.alloc((tiles > 1 && !fused ? 4 : 2) * C);
        float *partial = tiles > 1 ? tmp.alloc(2 * C * tiles) : nullptr;
        bool wave = waveBN && training;
        auto reduce = GPU_LAMBDA(int c, bool rev, int tile, int tiles, float &sum, float &square) {
            GPU_SHARED float s[256], ss[256];
            int t = gpu::lane();
            float a = 0, d = 0;
            if (training || rev)
                for (int j = tile * 256 + t; j < M; j += tiles * 256) {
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
            if (wave) {
                gpu::sumPair256(a, d);
                sum = a;
                square = d;
                return;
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
            sum = s[0];
            square = ss[0];
        };
        auto finalize = GPU_LAMBDA(int c, bool rev, float sum, float square, bool update,
                                   float &meanOut, float &invOut) {
            float mean = rev        ? stats[c]
                         : training ? sum / M
                                    : m.x[c],
                  var = training ? fmaxf(0, square / M - mean * mean) : v.x[c],
                  inv = rev ? stats[C + c] : gpu::reciprocalSqrt(var + .001f);
            if (update) {
                if (rev) {
                    if (training) {
                        b.g[c] += sum;
                        g.g[c] += square;
                    }
                } else {
                    stats[c] = mean;
                    stats[C + c] = inv;
                    if (updateRunning) {
                        m.x[c] = .97f * m.x[c] + .03f * mean;
                        v.x[c] = .97f * v.x[c] + .03f * var * M / max(M - 1, 1);
                    }
                }
            }
            meanOut = mean;
            invOut = inv;
        };
        auto apply = GPU_LAMBDA(int i, int c, bool rev, float mean, float inv, float sum, float square) {
            float z = (x.x[i] - mean) * inv;
            if (rev) {
                float dx = g.x[c] * inv * (training ? y.g[i] - (sum + z * square) / M : y.g[i]);
                if (overwrite)
                    x.g[i] = dx;
                else
                    x.g[i] += dx;
            } else {
                float u = z * g.x[c] + b.x[c];
                y.x[i] = act ? u / (1 + expf(-u)) : u;
            }
        };
        auto launch = [=](bool rev) {
            if (tiles == 1) {
                gpu::runBlocks(C, GPU_LAMBDA(int idx) {
                    int c = idx / 256, t = gpu::lane();
                    float sum, square, mean, inv;
                    reduce(c, rev, 0, 1, sum, square);
                    finalize(c, rev, sum, square, t == 0, mean, inv);
                    for (int j = t; j < M; j += 256)
                        apply((j / N * C + c) * N + j % N, c, rev, mean, inv, sum, square);
                });
                return;
            }
            gpu::runBlocks(C * tiles, GPU_LAMBDA(int idx) {
                int block = idx / 256;
                float sum, square;
                reduce(block / tiles, rev, block % tiles, tiles, sum, square);
                if (gpu::lane() == 0) {
                    partial[block] = sum;
                    partial[C * tiles + block] = square;
                }
            });
            if (fused) {
                // Every wave combines the same partials in the original order.
                // Only the first thread for each channel updates persistent state.
                int blocks = (M + 1023) / 1024;
                gpu::runBlocks(C * blocks, GPU_LAMBDA(int idx) {
                    int block = idx / 256, c = block / blocks, t = gpu::lane();
                    float sum = 0, square = 0, mean, inv;
                    for (int j = t % 32; j < tiles; j += 32) {
                        sum += partial[c * tiles + j];
                        square += partial[(C + c) * tiles + j];
                    }
                    gpu::sumPair32(sum, square);
                    gpu::broadcastPair32(sum, square);
                    int j = (block % blocks * 256 + t) * 4;
                    finalize(c, rev, sum, square, j == 0, mean, inv);
                    if (j >= M) return;
                    int i = (j / N * C + c) * N + j % N;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                        apply(i + k, c, rev, mean, inv, sum, square);
                });
                return;
            }
            int lanes = wave ? 32 : 1;
            run(C * lanes, GPU_LAMBDA(int i) {
                int c = i / lanes, lane = i % lanes;
                float sum = 0, square = 0, mean, inv;
                for (int t = lane; t < tiles; t += lanes) {
                    sum += partial[c * tiles + t];
                    square += partial[(C + c) * tiles + t];
                }
                if (wave) gpu::sumPair32(sum, square);
                if (lane) return;
                finalize(c, rev, sum, square, true, mean, inv);
                if (rev) {
                    stats[2 * C + c] = sum;
                    stats[3 * C + c] = square;
                }
            });
            run(x.size(), GPU_LAMBDA(int i) {
                int c = i / N % C;
                apply(i, c, rev, stats[c], stats[C + c], rev ? stats[2 * C + c] : 0,
                      rev ? stats[3 * C + c] : 0);
            });
        };
        launch(false);
        record([=] { launch(true); });
        endLayer(timer);
        return y;
    }
    T conv(T x, Str p, int c, int k = 1, int s = 1, bool act = true, bool dw = false,
           HeadColumns *shared = nullptr) {
        // This intermediate is private to BN, so its gradient has exactly one writer.
        T z = raw(x, p + ".conv", c, k, s, dw, false, 0, false, directGrad, shared);
        return bn(z, p + ".bn", act, directGrad);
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
