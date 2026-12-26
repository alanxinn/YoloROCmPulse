#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <miopen/miopen.h>
#include <yaml-cpp/yaml.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <zip.h>
#include <bits/stdc++.h>
using namespace std;
namespace fs = std::filesystem;
using V = vector<float>;
using Str = string;
#define GPU(e)                                                                                               \
    do {                                                                                                     \
        auto status_ = (e);                                                                                  \
        if (status_ != hipSuccess)                                                                           \
            throw runtime_error(string(#e) + ": " + hipGetErrorString(status_));                             \
    } while (0)
#define BLAS(e)                                                                                              \
    do {                                                                                                     \
        auto r_ = (e);                                                                                       \
        if (r_ != rocblas_status_success)                                                                    \
            throw runtime_error(string(#e) + " rocBLAS " + to_string(r_));                                   \
    } while (0)
#define MI(e)                                                                                                \
    do {                                                                                                     \
        auto r_ = (e);                                                                                       \
        if (r_ != miopenStatusSuccess)                                                                       \
            throw runtime_error(string(#e) + " " + miopenGetErrorString(r_));                                \
    } while (0)
#define D [=] __device__
#define HD __host__ __device__
void require(bool ok, Str msg) {
    if (!ok)
        throw runtime_error(msg);
}
template <class F> __global__ void kernel(int n, F f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        f(i);
}
template <class F> void run(int n, F f) {
    if (n > 0) {
        kernel<<<(n + 255) / 256, 256>>>(n, f);
        GPU(hipGetLastError());
    }
}
void syncGPU() { GPU(hipDeviceSynchronize()); }
// Sum a channel or a scalar in registers and shared memory before updating
// global memory. Each tile contributes only one atomic add.
template <class F> __global__ void sumTiles(int width, int tiles, float *dst, F value) {
    const int row = blockIdx.x / tiles, tile = blockIdx.x % tiles, lane = threadIdx.x;
    __shared__ float partial[256];
    float v = 0;
    for (int j = tile * 256 + lane; j < width; j += 256 * tiles)
        v += value(row, j);
    partial[lane] = v;
    __syncthreads();
    for (int shift = 128; shift; shift >>= 1) {
        if (lane < shift) partial[lane] += partial[lane + shift];
        __syncthreads();
    }
    if (lane == 0) atomicAdd(dst + row, partial[0]);
}
template <class F> void reduceRows(int rows, int width, float *dst, F value) {
    int tiles = min(2048, (width + 1023) / 1024);
    if (!tiles) return;
    sumTiles<<<rows * tiles, 256>>>(width, tiles, dst, value);
    GPU(hipGetLastError());
}
struct Device {
    rocblas_handle blas{};
    miopenHandle_t mi{};
    Device(int id) {
        int count = 0;
        GPU(hipGetDeviceCount(&count));
        require(id >= 0 && id < count, "AMD GPU unavailable");
        GPU(hipSetDevice(id));
        hipDeviceProp_t p{};
        GPU(hipGetDeviceProperties(&p, id));
        BLAS(rocblas_create_handle(&blas));
        MI(miopenCreate(&mi));
        cout << "ROCm " << id << " " << p.name << " " << p.gcnArchName << " " << (p.totalGlobalMem >> 20)
             << " MiB" << endl;
    }
    ~Device() {
        rocblas_destroy_handle(blas);
        miopenDestroy(mi);
    }
};
// Temporary tensors live until the reverse pass finishes. Parameters live for the run.
struct Pool {
    // Match requests to unused space by size, not order. Training, short
    // batches and validation all have different allocation sequences.
    struct Block { float *p; size_t capacity, used; };
    vector<Block> blocks;
    multimap<size_t,size_t> available;
    void reset() {
        available.clear();
        for (size_t i = 0; i < blocks.size(); i++) {
            blocks[i].used = 0;
            if (blocks[i].p) available.emplace(blocks[i].capacity, i);
        }
    }
    void releaseIdle() {
        for (auto it = available.begin(); it != available.end();) {
            auto &b = blocks[it->second];
            if (b.used != 0) { ++it; continue; }
            GPU(hipFree(b.p));
            b = {nullptr, 0, 0};
            it = available.erase(it);
        }
    }
    float *alloc(size_t n, bool zero = false) {
        require(n > 0 && n <= INT_MAX, "tensor size overflow");
        size_t size = (n + 63) & ~size_t(63);
        auto it = available.lower_bound(size);
        size_t i;
        if (it == available.end()) {
            auto cap = max(size, size_t(1 << 23));
            float *ptr = nullptr;
            auto rc = hipMalloc(&ptr, cap * sizeof(float));
            if (rc == hipErrorOutOfMemory) {
                (void)hipGetLastError();
                releaseIdle();
                GPU(hipMalloc(&ptr, cap * sizeof(float)));
            } else GPU(rc);
            i = blocks.size();
            blocks.push_back({ptr,cap,0});
        } else {
            i = it->second;
            available.erase(it);
        }
        auto &b = blocks[i];
        float *p = b.p + b.used;
        b.used += size;
        if (b.used < b.capacity) available.emplace(b.capacity - b.used,i);
        if (zero) GPU(hipMemsetAsync(p, 0, n * sizeof(float)));
        return p;
    }
    ~Pool() {
        for (auto b : blocks) if (b.p) (void)hipFree(b.p);
    }
};
struct T {
    float *x = nullptr, *g = nullptr;
    int n = 0, c = 0, h = 0, w = 0;
    HD int hw() const { return h * w; }
    HD int size() const { return n * c * h * w; }
    HD int at(int b, int ch, int p = 0) const { return (b * c + ch) * hw() + p; }
    T detached() const { return {x, nullptr, n, c, h, w}; }
    vector<int> shape() const { return {n, c, h, w}; }
};
V readgpu(const float *p, int n) {
    V v(n);
    GPU(hipMemcpy(v.data(), p, 4ull * n, hipMemcpyDeviceToHost));
    return v;
}
void writegpu(float *p, const V &v) {
    if (!v.empty())
        GPU(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
}
void copygpu(float *dst, float *src, int n) {
    GPU(hipMemcpyAsync(dst, src, 4ull * n, hipMemcpyDeviceToDevice));
}
void biasGrad(T y, T b) {
    reduceRows(y.c, y.n * y.hw(), b.g, D(int c, int i) {
        return y.g[y.at(i / y.hw(), c, i % y.hw())];
    });
}
struct Param {
    T t;
    vector<int> dims;
    float *m = nullptr, *v = nullptr, *ema = nullptr;
    bool decay = false, frozen = false;
};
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
            int z = accumulate(dims.begin(), dims.end(), 1, multiplies<int>());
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
                run(z, D(int i) { dst[i] = init; });
            }
        }
        require(p.dims == dims, "inconsistent parameter " + key);
        return p.t;
    }
    void zero() {
        for (auto &[k, p] : params)
            if (p.t.g)
                GPU(hipMemsetAsync(p.t.g, 0, 4ull * p.t.size()));
    }
    T add(T a, T b) {
        require(a.shape() == b.shape(), "residual shape mismatch");
        auto y = tensor(a.n, a.c, a.h, a.w);
        run(y.size(), D(int i) { y.x[i] = a.x[i] + b.x[i]; });
        record([=] {
            run(
                y.size(), D(int i) {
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
                x.size(), D(int i) {
                    int b = i / (x.c * x.hw());
                    y.x[i + (b * (c - x.c) + off) * x.hw()] = x.x[i];
                });
            record([=] {
                if (x.g)
                    run(
                        x.size(), D(int i) {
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
        auto index = D(int i) {
            int j = i / x.hw();
            return x.at(j / y.c, (j % y.c) / c * (x.c / groups) + start + j % c, i % x.hw());
        };
        run(y.size(), D(int i) { y.x[i] = x.x[index(i)]; });
        record([=] {
            if (x.g)
                run(y.size(), D(int i) { x.g[index(i)] += y.g[i]; });
        });
        return y;
    }
    T up(T x, int s = 2, bool linear = false, bool corners = true) {
        auto y = tensor(x.n, x.c, x.h * s, x.w * s);
        auto op = D(int i, bool bw) {
            int r = i % y.hw() / y.w, u = i % y.w, base = i / y.hw() * x.hw();
            if (!linear) {
                int j = base + r / s * x.w + u / s;
                if (bw)
                    atomicAdd(x.g + j, y.g[i]);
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
                    atomicAdd(x.g + j, y.g[i] * f);
                else
                    v += x.x[j] * f;
            }
            if (!bw)
                y.x[i] = v;
        };
        run(y.size(), D(int i) { op(i, false); });
        record([=] { run(y.size(), D(int i) { op(i, true); }); });
        return y;
    }

    struct PoolOp {
        miopenPoolingDescriptor_t desc{};
        miopenTensorDescriptor_t in{}, out{};
        PoolOp(T x, T y, bool avg) {
            MI(miopenCreatePoolingDescriptor(&desc));
            MI(miopenCreateTensorDescriptor(&in));
            MI(miopenCreateTensorDescriptor(&out));
            MI(miopenSet4dTensorDescriptor(in, miopenFloat, x.n, x.c, x.h, x.w));
            MI(miopenSet4dTensorDescriptor(out, miopenFloat, y.n, y.c, y.h, y.w));
            MI(miopenSet2dPoolingDescriptor(desc, avg ? miopenPoolingAverage : miopenPoolingMax,
                                            avg ? x.h : 5, avg ? x.w : 5, avg ? 0 : 2, avg ? 0 : 2, 1, 1));
        }
        ~PoolOp() {
            miopenDestroyTensorDescriptor(in);
            miopenDestroyTensorDescriptor(out);
            miopenDestroyPoolingDescriptor(desc);
        }
    };
    T pool(T x, bool avg = false) {
        T y = tensor(x.n, x.c, avg ? 1 : x.h, avg ? 1 : x.w);
        auto op = make_shared<PoolOp>(x, y, avg);
        size_t bytes = 0;
        if (train)
            MI(miopenPoolingGetWorkSpaceSizeV2(op->desc, op->out, &bytes));
        void *workspace = bytes ? tmp.alloc((bytes + 3) / 4) : nullptr;
        float one = 1, zero = 0;
        MI(miopenPoolingForward(dev.mi, op->desc, &one, op->in, x.x, &zero, op->out, y.x, train, workspace,
                                bytes));
        record([=, this] {
            auto dx = tmp.alloc(x.size());
            MI(miopenPoolingBackward(dev.mi, op->desc, &one, op->out, y.x, op->out, y.g, op->in, x.x, &zero,
                                     op->in, dx, workspace));
            run(x.size(), D(int i) { x.g[i] += dx[i]; });
        });
        return y;
    }
    // Row-major C = op(A) op(B), rocBLAS uses column-major.
    void gemm(float *a, float *b, float *c, int m, int n, int k, bool ta = false, bool tb = false,
              float beta = 0, float alpha = 1) {
        BLAS(rocblas_sgemm(dev.blas, tb ? rocblas_operation_transpose : rocblas_operation_none,
                           ta ? rocblas_operation_transpose : rocblas_operation_none, n, m, k, &alpha, b,
                           tb ? k : n, a, ta ? m : k, &beta, c, n));
    }
    T raw(T x, Str name, int co, int k = 1, int s = 1, bool dw = false, bool bias = true, float bi = 0,
          bool linear = false) {
        int ci = x.c, K = (dw ? 1 : ci) * k * k;
        T y = tensor(x.n, co, (x.h + s - 1) / s, (x.w + s - 1) / s);
        T w = param(name + ".weight", linear ? vector<int>{co, ci} : vector<int>{co, dw ? 1 : ci, k, k},
                    sqrtf(2.f / K), true, true);
        int N = y.hw(), B = x.n;
        auto spatial = D(int j, int l) {
            int r = (j / y.w) * s + l / k - k / 2, c = (j % y.w) * s + l % k - k / 2;
            return r < 0 || c < 0 || r >= x.h || c >= x.w ? -1 : r * x.w + c;
        };
        if (dw) {
            require(co == ci, "bad depthwise convolution");
            require(s == 1 && k % 2 == 1, "depthwise layer requires unit stride and odd kernel");
            auto apply = D(int i, bool rev) {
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
            run(y.size(), D(int i) { apply(i, false); });
            record([=] {
                if (x.g) run(x.size(), D(int i) { apply(i, true); });
                reduceRows(w.size(), B * N, w.g, D(int row, int i) {
                    const int ch = row / K, b = i / N, p = spatial(i % N, row % K);
                    return p < 0 ? 0.f : y.g[y.at(b, ch, i % N)] * x.x[x.at(b, ch, p)];
                });
            });
        } else {
            bool simple = k == 1 && s == 1;
            int len = K * N;
            auto op = D(int i) {
                int p = spatial(i % N, (i / N) % (k * k));
                return p == -1 ? -1 : ((i / N) / (k * k)) * x.hw() + p;
            };
            float *col = simple ? x.x : tmp.alloc(size_t(B) * len);
            if (!simple)
                run(
                    B * len, D(int i) {
                        int j = op(i);
                        col[i] = j < 0 ? 0 : x.x[j];
                    });

            float *wx = w.x;
            if (precision) {
                int mode = precision;
                auto pack = [&](float *p, int z) {
                    auto q = (uint16_t *)tmp.alloc((z + 1) / 2);
                    run(
                        z, D(int i) {
                            float f = p[i];
                            q[i] = mode == 16 ? __half_as_ushort(__float2half(f))
                                              : uint16_t((__float_as_uint(f) + 0x7fff +
                                                          ((__float_as_uint(f) >> 16) & 1)) >>
                                                         16);
                        });
                    return q;
                };
                auto a = pack(wx, w.size()), b = pack(col, B * len);
                rocblas_datatype dy = mode == 16 ? rocblas_datatype_f16_r : rocblas_datatype_bf16_r;
                float alpha = 1, beta = 0;
                for (int i = 0; i < B; i++) {
                    auto out = y.x + i * co * N;
                    BLAS(rocblas_gemm_ex(dev.blas, rocblas_operation_none, rocblas_operation_none, N, co, K,
                                         &alpha, b + i * len, dy, N, a, dy, K, &beta, out,
                                         rocblas_datatype_f32_r, N, out, rocblas_datatype_f32_r, N,
                                         rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
                }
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
                            ci * x.hw(), D(int l) {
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
            run(y.size(), D(int i) { y.x[i] += b.x[i / N % co]; });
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
        bool training = train;
        auto fn = D(int c, bool rev) {
            __shared__ float s[256], ss[256];
            int t = threadIdx.x;
            float a = 0, d = 0;
            if (training)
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
            __syncthreads();
            for (int i = 128; i; i >>= 1) {
                if (t < i) {
                    s[t] += s[t + i];
                    ss[t] += ss[t + i];
                }
                __syncthreads();
            }
            float mean = rev        ? stats[c]
                         : training ? s[0] / M
                                    : m.x[c],
                  var = training ? fmaxf(0, ss[0] / M - mean * mean) : v.x[c],
                  inv = rev ? stats[C + c] : rsqrtf(var + .001f);
            if (t == 0) {
                if (rev) {
                    b.g[c] += s[0];
                    g.g[c] += ss[0];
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
                    x.g[i] += g.x[c] * inv * (y.g[i] - (s[0] + z * ss[0]) / M);
                else {
                    float u = z * g.x[c] + b.x[c];
                    y.x[i] = act ? u / (1 + expf(-u)) : u;
                }
            }
        };
        auto launch = [=](bool rev) {
            auto f = D(int c) { fn(c / 256, rev); };
            kernel<<<C, 256>>>(C * 256, f);
            GPU(hipGetLastError());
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
        auto idx = D(int i) {
            int u = i % y.w, r = i % y.hw() / y.w;
            return (i / y.hw() * 4 + 2 * (r % 2) + u % 2) * N + r / 2 * x.w + u / 2;
        };
        for (int i = 0; i < x.n; i++)
            gemm(w.x, x.x + i * C * N, z + i * K * N, K, N, C, true);
        run(y.size(), D(int i) { y.x[i] = z[idx(i)] + b.x[i / y.hw() % C]; });
        record([=, this] {
            run(
                y.size(), D(int i) {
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
