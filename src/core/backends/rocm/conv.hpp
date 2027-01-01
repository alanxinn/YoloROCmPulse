#pragma once
// Included by the ROCm backend with its error checks and memory pool in scope.
namespace gpu {
// Fused stride-one input gradient for dense, padded 3x3 convolutions.
// One block owns 16x8 pixels and IC input channels. Stage eight output
// channels and their one-pixel halo at a time instead of materializing dCol.
template <int IC>
__global__ void directInputGrad3x3(const float *__restrict__ weight, const float *__restrict__ dy,
                                   float *__restrict__ dx, int ci, int co, int h, int w) {
    static_assert(IC == 16 || IC == 32);
    constexpr int OC = 8, channels = IC / 8, pitch = 18, plane = pitch * 10;
    __shared__ float patch[OC][plane];
    __shared__ float filters[OC][9][IC];
    int ib = blockIdx.z / (ci / IC), ic = blockIdx.z % (ci / IC) * IC;
    int left = blockIdx.x * 16, top = blockIdx.y * 8, t = threadIdx.x;
    int px = t % 16, py = (t / 16) % 2, first = (t / 32) * channels;
    int hw = h * w;
    float sums[channels][4] = {};
    for (int oc = 0; oc < co; oc += OC) {
        for (int j = t; j < OC * plane; j += 256) {
            int k = j / plane, pos = j % plane;
            int y = top + pos / pitch - 1, x = left + pos % pitch - 1;
            patch[k][pos] = unsigned(y) < unsigned(h) && unsigned(x) < unsigned(w)
                                ? dy[((ib * co + oc + k) * h + y) * w + x] : 0.f;
        }
        for (int j = t; j < OC * IC * 9; j += 256) {
            int k = j / (IC * 9), c = j / 9 % IC, d = j % 9;
            filters[k][d][c] = weight[((oc + k) * ci + ic + c) * 9 + d];
        }
        __syncthreads();
        // The derivative uses the opposite spatial offset from the forward
        // cross-correlation. Each lane keeps four rows in registers.
        #pragma unroll 1
        for (int k = 0; k < OC; ++k) {
            #pragma unroll
            for (int d = 0; d < 9; ++d) {
                int pos = (py + 2 - d / 3) * pitch + px + 2 - d % 3;
                #pragma unroll
                for (int c = 0; c < channels; ++c) {
                    float f = filters[k][d][first + c];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        sums[c][r] += f * patch[k][pos + r * 2 * pitch];
                }
            }
        }
        __syncthreads();
    }
    if (left + px >= w) return;
    #pragma unroll
    for (int c = 0; c < channels; ++c) {
        int base = (ib * ci + ic + first + c) * hw;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int y = top + py + 2 * r;
            if (y < h) dx[base + y * w + left + px] += sums[c][r];
        }
    }
}

inline void inputGrad3x3(const float *weight, const float *dy, float *dx,
                         int batch, int ci, int co, int h, int w) {
    int ic = ci % 32 ? 16 : 32;
    dim3 grid((w + 15) / 16, (h + 7) / 8, batch * (ci / ic));
    if (ic == 32)
        directInputGrad3x3<32><<<grid, 256>>>(weight, dy, dx, ci, co, h, w);
    else
        directInputGrad3x3<16><<<grid, 256>>>(weight, dy, dx, ci, co, h, w);
    GPU(hipGetLastError());
}

class NativeConv {
    miopenTensorDescriptor_t x{}, w{}, y{};
    miopenConvolutionDescriptor_t conv{};
    miopenConvSolution_t fwd{}, dw{}, dx{};

    static void *workspace(Pool &pool, const miopenConvSolution_t &solution) {
        return solution.workspace_size ? pool.alloc((solution.workspace_size + 3) / 4) : nullptr;
    }
    void release() noexcept {
        if (conv) miopenDestroyConvolutionDescriptor(conv);
        if (x) miopenDestroyTensorDescriptor(x);
        if (w) miopenDestroyTensorDescriptor(w);
        if (y) miopenDestroyTensorDescriptor(y);
    }
  public:
    NativeConv(const NativeConv &) = delete;
    NativeConv &operator=(const NativeConv &) = delete;
    ~NativeConv() { release(); }
    template<class Tensor> NativeConv(Device &dev, Tensor a, Tensor b, int stride, bool forwardFP32) {
        try {
            MI(miopenCreateTensorDescriptor(&x));
            MI(miopenCreateTensorDescriptor(&w));
            MI(miopenCreateTensorDescriptor(&y));
            MI(miopenCreateConvolutionDescriptor(&conv));
            MI(miopenSet4dTensorDescriptor(x, miopenFloat, a.n, a.c, a.h, a.w));
            MI(miopenSet4dTensorDescriptor(w, miopenFloat, b.c, a.c, 3, 3));
            MI(miopenSet4dTensorDescriptor(y, miopenFloat, b.n, b.c, b.h, b.w));
            MI(miopenInitConvolutionDescriptor(conv, miopenConvolution, 1, 1, stride, stride, 1, 1));
            size_t count = 0;
            if (forwardFP32) {
                MI(miopenConvolutionForwardGetSolution(dev.mi, w, x, conv, y, 1, &count, &fwd));
                require(count == 1, "no forward convolution solution");
                MI(miopenConvolutionForwardCompileSolution(dev.mi, w, x, conv, y, fwd.solution_id));
            }
            MI(miopenConvolutionBackwardWeightsGetSolution(dev.mi, y, x, conv, w, 1, &count, &dw));
            require(count == 1, "no convolution weight gradient solution");
            MI(miopenConvolutionBackwardWeightsCompileSolution(dev.mi, y, x, conv, w, dw.solution_id));
            if (a.g) {
                MI(miopenConvolutionBackwardDataGetSolution(dev.mi, y, w, conv, x, 1, &count, &dx));
                require(count == 1, "no convolution input gradient solution");
                MI(miopenConvolutionBackwardDataCompileSolution(dev.mi, y, w, conv, x, dx.solution_id));
            }
        } catch (...) {
            release();
            throw;
        }
    }
    template<class Tensor> void forward(Device &dev, Pool &pool, Tensor a, Tensor weight, Tensor b) {
        pool.reset();
        MI(miopenConvolutionForwardImmediate(dev.mi, w, weight.x, x, a.x, conv, y, b.x,
                                             workspace(pool, fwd), fwd.workspace_size, fwd.solution_id));
    }
    template<class Tensor> void backward(Device &dev, Pool &pool, Tensor a, Tensor weight, Tensor b) {
        // Immediate routines overwrite their outputs. Accumulate separately for
        // residual branches and microbatches, reusing scratch in stream order.
        pool.reset();
        auto grad = pool.alloc(weight.size());
        MI(miopenConvolutionBackwardWeightsImmediate(dev.mi, y, b.g, x, a.x, conv, w, grad,
                                                     workspace(pool, dw), dw.workspace_size, dw.solution_id));
        run(weight.size(), GPU_LAMBDA(int i) { weight.g[i] += grad[i]; });
        if (a.g) {
            pool.reset();
            auto inputGrad = pool.alloc(a.size());
            MI(miopenConvolutionBackwardDataImmediate(dev.mi, y, b.g, w, weight.x, conv, x, inputGrad,
                                                      workspace(pool, dx), dx.workspace_size, dx.solution_id));
            run(a.size(), GPU_LAMBDA(int i) { a.g[i] += inputGrad[i]; });
        }
    }
};
} // namespace gpu
