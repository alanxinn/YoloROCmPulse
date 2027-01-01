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
// Nonnegative floats sort by bit pattern. On ties prefer the earliest index.
using RankedIndex = unsigned long long;
__device__ inline RankedIndex rankKey(float score, unsigned index) {
    return (RankedIndex(__float_as_uint(score)) << 32) | ~index;
}
__device__ inline float rankScore(RankedIndex key) {
    return __uint_as_float(unsigned(key >> 32));
}
__device__ inline void rankAtomic(RankedIndex *dst, float score, unsigned index) {
    atomicMax(dst, rankKey(score, index));
}
// Each call owns eight distinct shared slots. All lanes receive the same
// winner with one block barrier, including the all-empty case.
__device__ inline RankedIndex maxRank256(RankedIndex key, RankedIndex *partial) {
    int lane = threadIdx.x % 32;
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        auto other = __shfl_down(key, d, 32);
        if (other > key) key = other;
    }
    if (!lane) partial[threadIdx.x / 32] = key;
    __syncthreads();
    key = lane < 8 ? partial[lane] : 0;
    #pragma unroll
    for (int d = 4; d; d >>= 1) {
        auto other = __shfl_down(key, d, 32);
        if (other > key) key = other;
    }
    return __shfl(key, 0, 32);
}
__device__ inline int rankedIndex(RankedIndex key) {
    return key ? int(~static_cast<unsigned>(key)) : -1;
}
__device__ inline int lane() { return threadIdx.x; }
__device__ inline void barrier() { __syncthreads(); }
__device__ inline float reciprocalSqrt(float value) { return rsqrtf(value); }

// Fixed 32-lane subgroups work on both wave32 and wave64 targets. All
// lanes must participate, including lanes whose partial sum is zero.
__device__ inline void sumPair32(float &a, float &b) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        a += __shfl_down(a, d, 32);
        b += __shfl_down(b, d, 32);
    }
}
__device__ inline void broadcastPair32(float &a, float &b) {
    a = __shfl(a, 0, 32);
    b = __shfl(b, 0, 32);
}
__device__ inline void sumPair256(float &a, float &b) {
    __shared__ float sums[8], squares[8];
    int t = threadIdx.x, lane = t % 32;
    sumPair32(a, b);
    if (!lane) {
        sums[t / 32] = a;
        squares[t / 32] = b;
    }
    __syncthreads();
    // Repeating the final eight-term reduction in each subgroup avoids a
    // second block barrier when all lanes need the normalization statistics.
    a = lane < 8 ? sums[lane] : 0.f;
    b = lane < 8 ? squares[lane] : 0.f;
    #pragma unroll
    for (int d = 4; d; d >>= 1) {
        a += __shfl_down(a, d, 32);
        b += __shfl_down(b, d, 32);
    }
    a = __shfl(a, 0, 32);
    b = __shfl(b, 0, 32);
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
inline void syncGPU() { GPU(hipDeviceSynchronize()); }

struct Event {
    hipEvent_t handle{};
    Event() { GPU(hipEventCreate(&handle)); }
    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;
    ~Event() { (void)hipEventDestroy(handle); }
    void record() { GPU(hipEventRecord(handle, nullptr)); }
    double elapsedMs(const Event &start) const {
        float ms = 0;
        GPU(hipEventElapsedTime(&ms, start.handle, handle));
        return ms;
    }
};
// Sum a channel or a scalar in registers and shared memory before updating
// global memory. Each tile contributes only one atomic add.
template <class F> __global__ void sumTiles(int width, int tiles, float *dst, F value) {
    const int row = blockIdx.x / tiles, tile = blockIdx.x % tiles, lane = threadIdx.x;
    float v = 0, pad = 0;
    for (int j = tile * 256 + lane; j < width; j += 256 * tiles)
        v += value(row, j);
    sumPair256(v, pad);
    if (lane == 0) atomicAdd(dst + row, v);
}
template <class F> void reduceRows(int rows, int width, float *dst, F value) {
    int tiles = min(2048, (width + 1023) / 1024);
    if (!tiles) return;
    sumTiles<<<rows * tiles, 256>>>(width, tiles, dst, value);
    GPU(hipGetLastError());
}

using Stream = hipStream_t;
template <class F> void runBlocks(int blocks, F f, Stream stream = nullptr) {
    kernel<<<blocks, 256, 0, stream>>>(blocks * 256, f);
    GPU(hipGetLastError());
}

// Capture only kernels whose pointers and arguments are stable across steps.
// Launch on the training stream so no asynchronous work crosses the norm readback.
class LaunchGraph {
    Stream stream{};
    hipGraphExec_t executable{};
  public:
    LaunchGraph() { GPU(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking)); }
    LaunchGraph(const LaunchGraph &) = delete;
    LaunchGraph &operator=(const LaunchGraph &) = delete;
    ~LaunchGraph() {
        if (executable) (void)hipGraphExecDestroy(executable);
        (void)hipStreamDestroy(stream);
    }
    template<class F> void capture(F emit) {
        hipGraph_t graph{};
        GPU(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        try {
            emit(stream);
        } catch (...) {
            (void)hipStreamEndCapture(stream, &graph);
            if (graph) (void)hipGraphDestroy(graph);
            throw;
        }
        GPU(hipStreamEndCapture(stream, &graph));
        auto rc = hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0);
        GPU(hipGraphDestroy(graph));
        GPU(rc);
    }
    void launch() { GPU(hipGraphLaunch(executable, nullptr)); }
};

inline void zero(float *ptr, size_t count) {
    GPU(hipMemset(ptr, 0, count * sizeof(float)));
}

inline void zeroAsync(float *ptr, size_t count) {
    GPU(hipMemsetAsync(ptr, 0, count * sizeof(float)));
}

inline void uploadBytes(void *dst, const void *src, size_t bytes) {
    GPU(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));
}

// Dedicated staging avoids racing the previous backward pass when its
// temporary allocation pool is recycled by the next forward pass.
class UploadStaging {
    hipStream_t stream{};
    hipEvent_t ready{}, consumed{};
    bool submitted = false, inUse = false;
    uint8_t *device = nullptr;
    void release() noexcept {
        if (stream) (void)hipStreamSynchronize(stream);
        if (inUse) (void)hipEventSynchronize(consumed);
        if (consumed) (void)hipEventDestroy(consumed);
        if (device) (void)hipFree(device);
        if (host) (void)hipHostFree(host);
        if (ready) (void)hipEventDestroy(ready);
        if (stream) (void)hipStreamDestroy(stream);
    }
  public:
    uint8_t *host = nullptr;
    const size_t capacity;
    UploadStaging(const UploadStaging &) = delete;
    UploadStaging &operator=(const UploadStaging &) = delete;
    explicit UploadStaging(size_t bytes, bool protectReuse = true) : capacity(bytes) {
        try {
            GPU(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
            GPU(hipEventCreateWithFlags(&ready, hipEventDisableTiming));
            // Synchronous loss already fences image reuse in the original path.
            if (protectReuse) GPU(hipEventCreateWithFlags(&consumed, hipEventDisableTiming));
            GPU(hipHostMalloc(reinterpret_cast<void **>(&host), capacity, hipHostMallocDefault));
            GPU(hipMalloc(reinterpret_cast<void **>(&device), capacity));
        } catch (...) {
            release();
            throw;
        }
    }
    ~UploadStaging() { release(); }
    // The CPU may refill host memory after DMA. The copy stream must also
    // wait for the previous training kernels before overwriting device memory.
    void waitHost() const {
        if (consumed && submitted) GPU(hipEventSynchronize(ready));
    }
    void submit(size_t bytes) {
        require(bytes <= capacity, "upload exceeds staging capacity");
        if (inUse) GPU(hipStreamWaitEvent(stream, consumed, 0));
        GPU(hipMemcpyAsync(device, host, bytes, hipMemcpyHostToDevice, stream));
        GPU(hipEventRecord(ready, stream));
        submitted = true;
    }
    uint8_t *waitDevice() const {
        GPU(hipStreamWaitEvent(nullptr, ready, 0));
        return device;
    }
    void finishUse() {
        if (!consumed) return;
        GPU(hipEventRecord(consumed, nullptr));
        inUse = true;
    }
};

inline size_t usedMiB() {
    size_t available, total;
    GPU(hipMemGetInfo(&available, &total));
    return (total - available) >> 20;
}

inline V readgpu(const float *p, int n) {
    V v(n);
    // On Windows, a blocking pageable D2H copy can overtake kernels queued
    // behind a stream event. Fence only the producer stream at a host read.
    GPU(hipStreamSynchronize(nullptr));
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
    Str name, arch;
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    explicit Device(int id) {
        int count = 0;
        GPU(hipGetDeviceCount(&count));
        require(id >= 0 && id < count, "AMD GPU unavailable");
        GPU(hipSetDevice(id));
        hipDeviceProp_t p{};
        GPU(hipGetDeviceProperties(&p, id));
        name = p.name;
        arch = p.gcnArchName;
        arch = arch.substr(0, arch.find(':')); // Drop optional HIP target features.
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

// Independent row-major views into interleaved heads or query tiles.
struct MatrixBatch {
    float *data;
    int pitch;
    rocblas_stride stride;
};
inline void attentionGemm(Device &dev, MatrixBatch a, MatrixBatch b, MatrixBatch c,
                          int m, int n, int k, int batches, bool ta, bool tb,
                          float beta = 0, float alpha = 1) {
    BLAS(rocblas_sgemm_strided_batched(
        dev.blas, tb ? rocblas_operation_transpose : rocblas_operation_none,
        ta ? rocblas_operation_transpose : rocblas_operation_none, n, m, k, &alpha,
        b.data, b.pitch, b.stride, a.data, a.pitch, a.stride, &beta, c.data, c.pitch, c.stride, batches));
}
__device__ inline float max32(float value) {
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        value = fmaxf(value, __shfl_down(value, d, 32));
    return __shfl(value, 0, 32);
}

// Row-major batches. A zero input stride broadcasts a shared weight matrix.
// Each output matrix is independent, including the partial weight gradients.
inline void batchedGemm(Device &dev, const float *a, const float *b, float *c, int m, int n, int k,
                        int batches, bool sharedA, bool ta = false, bool tb = false, float beta = 0) {
    float alpha = 1;
    BLAS(rocblas_sgemm_strided_batched(
        dev.blas, tb ? rocblas_operation_transpose : rocblas_operation_none,
        ta ? rocblas_operation_transpose : rocblas_operation_none, n, m, k, &alpha,
        b, tb ? k : n, rocblas_stride(k) * n, a, ta ? m : k, sharedA ? 0 : rocblas_stride(m) * k,
        &beta, c, n, rocblas_stride(m) * n, batches));
}

__device__ inline uint16_t packValue(float f, int mode) {
    return mode == 16 ? __half_as_ushort(__float2half(f))
                      : uint16_t((__float_as_uint(f) + 0x7fff + ((__float_as_uint(f) >> 16) & 1)) >> 16);
}
inline void packInto(uint16_t *q, const float *p, int z, int mode) {
    run(z, GPU_LAMBDA(int i) { q[i] = packValue(p[i], mode); });
}
inline uint16_t *pack(Pool &tmp, const float *p, int z, int mode) {
    auto q = reinterpret_cast<uint16_t *>(tmp.alloc((size_t(z) + 1) / 2));
    packInto(q, p, z, mode);
    return q;
}

inline void mixedGemm(Device &dev, int mode, const uint16_t *a, const uint16_t *b, float *out,
                      int rows, int cols, int inner, int batches = 1, bool sharedA = true,
                      bool ta = false, bool tb = false, float beta = 0) {
    auto type = mode == 16 ? rocblas_datatype_f16_r : rocblas_datatype_bf16_r;
    float alpha = 1;
    auto opA = ta ? rocblas_operation_transpose : rocblas_operation_none;
    auto opB = tb ? rocblas_operation_transpose : rocblas_operation_none;
    int lda = ta ? rows : inner, ldb = tb ? inner : cols;
    if (batches > 1) {
        auto stride = rocblas_stride(rows) * cols;
        BLAS(rocblas_gemm_strided_batched_ex(
            dev.blas, opB, opA, cols, rows, inner,
            &alpha, b, type, ldb, rocblas_stride(inner) * cols, a, type, lda,
            sharedA ? 0 : rocblas_stride(rows) * inner,
            &beta, out, rocblas_datatype_f32_r, cols, stride, out, rocblas_datatype_f32_r, cols, stride,
            batches, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        return;
    }
    BLAS(rocblas_gemm_ex(dev.blas, opB, opA, cols, rows, inner,
                         &alpha, b, type, ldb, a, type, lda, &beta, out, rocblas_datatype_f32_r, cols,
                         out, rocblas_datatype_f32_r, cols, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
}
// Each image starts at a different row stride from its spatial slices.
// Use device pointer arrays to batch both dimensions in one rocBLAS call.
struct SplitWeightBatch {
    const void **inputs = nullptr, **grads = nullptr;
    float **outputs = nullptr;

    SplitWeightBatch(Pool &tmp, int capacity) {
        if (!capacity) return;
        size_t bytes = size_t(capacity) * (2 * sizeof(const void *) + sizeof(float *));
        auto storage = tmp.alloc((bytes + sizeof(float) - 1) / sizeof(float));
        inputs = reinterpret_cast<const void **>(storage);
        grads = inputs + capacity;
        outputs = reinterpret_cast<float **>(storage + 2 * size_t(capacity) * sizeof(void *) / sizeof(float));
    }

    template <class T>
    bool launch(Device &dev, int mode, const T *dy, const T *col, float *out,
                int rows, int cols, int spatial, int parts, int count) const {
        const int width = spatial / parts;
        const int batches = count * parts;
        auto a = inputs;
        auto b = grads;
        auto c = outputs;
        run(batches, GPU_LAMBDA(int p) {
            int image = p / parts, offset = (p % parts) * width;
            a[p] = col + (image * cols) * spatial + offset;
            b[p] = dy + (image * rows) * spatial + offset;
            // Match the existing image-major reduction order, including tail tiles.
            c[p] = out + p * rows * cols;
        });
        auto type = mode == 16 ? rocblas_datatype_f16_r :
                    mode == 17 ? rocblas_datatype_bf16_r : rocblas_datatype_f32_r;
        float alpha = 1, beta = 0;
        auto status = rocblas_gemm_batched_ex(
            dev.blas, rocblas_operation_transpose, rocblas_operation_none, cols, rows, width,
            &alpha, a, type, spatial, b, type, spatial,
            &beta, c, rocblas_datatype_f32_r, cols, c, rocblas_datatype_f32_r, cols,
            batches, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        if (status == rocblas_status_not_implemented || status == rocblas_status_arch_mismatch)
            return false;
        if (status != rocblas_status_success)
            throw runtime_error("rocblas_gemm_batched_ex (split weight gradient) rocBLAS " + to_string(status));
        return true;
    }
};

// dW = dY * col^T. Split the spatial reduction, keeping the full row pitch
// and advancing each operand by one spatial slice for every partial result.
inline void splitWeightGrad(Device &dev, int mode, const void *dy, const void *col, float *out,
                            int rows, int cols, int spatial, int parts) {
    auto type = mode == 16 ? rocblas_datatype_f16_r :
                mode == 17 ? rocblas_datatype_bf16_r : rocblas_datatype_f32_r;
    int width = spatial / parts;
    auto stride = rocblas_stride(rows) * cols;
    float alpha = 1, beta = 0;
    BLAS(rocblas_gemm_strided_batched_ex(
        dev.blas, rocblas_operation_transpose, rocblas_operation_none, cols, rows, width,
        &alpha, col, type, spatial, width, dy, type, spatial, width,
        &beta, out, rocblas_datatype_f32_r, cols, stride, out, rocblas_datatype_f32_r, cols, stride,
        parts, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
}
} // namespace gpu

#include "conv.hpp"
#include "wmma.hpp"

#undef GPU
#undef MI
#undef BLAS
