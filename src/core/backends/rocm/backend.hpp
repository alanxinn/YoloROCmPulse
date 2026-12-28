#pragma once
#include "common/types.hpp"

#include <climits>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <miopen/miopen.h>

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
#define GPU_LAMBDA [=] __device__
#define GPU_HD __host__ __device__

#define GPU_SHARED __shared__

namespace gpu {
__device__ inline void addAtomic(float *ptr, float value) { atomicAdd(ptr, value); }
__device__ inline int lane() { return threadIdx.x; }
__device__ inline void barrier() { __syncthreads(); }
__device__ inline float reciprocalSqrt(float value) { return rsqrtf(value); }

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
inline void syncGPU() { GPU(hipDeviceSynchronize()); }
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

template <class F> void runBlocks(int blocks, F f) {
    kernel<<<blocks, 256>>>(blocks * 256, f);
    GPU(hipGetLastError());
}

inline void zero(float *ptr, size_t count) {
    GPU(hipMemset(ptr, 0, count * sizeof(float)));
}

inline void zeroAsync(float *ptr, size_t count) {
    GPU(hipMemsetAsync(ptr, 0, count * sizeof(float)));
}

inline void uploadBytes(void *dst, const void *src, size_t bytes) {
    GPU(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));
}

inline size_t usedMiB() {
    size_t available, total;
    GPU(hipMemGetInfo(&available, &total));
    return (total - available) >> 20;
}

inline V readgpu(const float *p, int n) {
    V v(n);
    GPU(hipMemcpy(v.data(), p, 4ull * n, hipMemcpyDeviceToHost));
    return v;
}
inline void writegpu(float *p, const V &v) {
    if (!v.empty())
        GPU(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
}
inline void copygpu(float *dst, float *src, int n) {
    GPU(hipMemcpyAsync(dst, src, 4ull * n, hipMemcpyDeviceToDevice));
}

struct Device {
    rocblas_handle blas{};
    miopenHandle_t mi{};
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    explicit Device(int id) {
        int count = 0;
        GPU(hipGetDeviceCount(&count));
        require(id >= 0 && id < count, "AMD GPU unavailable");
        GPU(hipSetDevice(id));
        hipDeviceProp_t p{};
        GPU(hipGetDeviceProperties(&p, id));
        BLAS(rocblas_create_handle(&blas));
        try {
            MI(miopenCreate(&mi));
        } catch (...) {
            rocblas_destroy_handle(blas);
            throw;
        }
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
    Pool() = default;
    Pool(const Pool &) = delete;
    Pool &operator=(const Pool &) = delete;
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

struct PoolOp {
    miopenPoolingDescriptor_t desc{};
    miopenTensorDescriptor_t in{}, out{};
    PoolOp(const PoolOp &) = delete;
    PoolOp &operator=(const PoolOp &) = delete;
    template <class Tensor> PoolOp(const Tensor &x, const Tensor &y, bool avg) {
        MI(miopenCreatePoolingDescriptor(&desc));
        MI(miopenCreateTensorDescriptor(&in));
        MI(miopenCreateTensorDescriptor(&out));
        MI(miopenSet4dTensorDescriptor(in, miopenFloat, x.n, x.c, x.h, x.w));
        MI(miopenSet4dTensorDescriptor(out, miopenFloat, y.n, y.c, y.h, y.w));
        MI(miopenSet2dPoolingDescriptor(desc, avg ? miopenPoolingAverage : miopenPoolingMax,
                                        avg ? x.h : 5, avg ? x.w : 5, avg ? 0 : 2, avg ? 0 : 2, 1, 1));
    }
    size_t workspaceSize() const {
        size_t bytes = 0;
        MI(miopenPoolingGetWorkSpaceSizeV2(desc, out, &bytes));
        return bytes;
    }
    void forward(Device &dev, const float *x, float *y, bool train, void *workspace, size_t bytes) const {
        const float one = 1, zero = 0;
        MI(miopenPoolingForward(dev.mi, desc, &one, in, x, &zero, out, y, train, workspace, bytes));
    }
    void backward(Device &dev, const float *y, const float *dy, const float *x, float *dx, void *workspace) const {
        const float one = 1, zero = 0;
        MI(miopenPoolingBackward(dev.mi, desc, &one, out, y, out, dy, in, x, &zero, in, dx, workspace));
    }
    ~PoolOp() {
        miopenDestroyTensorDescriptor(in);
        miopenDestroyTensorDescriptor(out);
        miopenDestroyPoolingDescriptor(desc);
    }
};

// Row-major C = op(A) op(B), rocBLAS uses column-major.
inline void gemm(Device &dev, float *a, float *b, float *c, int m, int n, int k, bool ta = false, bool tb = false,
                 float beta = 0, float alpha = 1) {
    BLAS(rocblas_sgemm(dev.blas, tb ? rocblas_operation_transpose : rocblas_operation_none,
                       ta ? rocblas_operation_transpose : rocblas_operation_none, n, m, k, &alpha, b,
                       tb ? k : n, a, ta ? m : k, &beta, c, n));
}

inline uint16_t *pack(Pool &tmp, const float *p, int z, int mode) {
    auto q = reinterpret_cast<uint16_t *>(tmp.alloc((z + 1) / 2));
    run(z, GPU_LAMBDA(int i) {
        float f = p[i];
        q[i] = mode == 16 ? __half_as_ushort(__float2half(f))
                          : uint16_t((__float_as_uint(f) + 0x7fff + ((__float_as_uint(f) >> 16) & 1)) >> 16);
    });
    return q;
}

inline void mixedGemm(Device &dev, int mode, const uint16_t *a, const uint16_t *b, float *out,
                      int rows, int cols, int inner) {
    auto type = mode == 16 ? rocblas_datatype_f16_r : rocblas_datatype_bf16_r;
    float alpha = 1, beta = 0;
    BLAS(rocblas_gemm_ex(dev.blas, rocblas_operation_none, rocblas_operation_none, cols, rows, inner,
                         &alpha, b, type, cols, a, type, inner, &beta, out, rocblas_datatype_f32_r, cols,
                         out, rocblas_datatype_f32_r, cols, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
}
} // namespace gpu

#undef GPU
#undef MI
#undef BLAS
