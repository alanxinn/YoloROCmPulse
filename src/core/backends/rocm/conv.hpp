#pragma once
// Included by the ROCm backend with its error checks and memory pool in scope.
namespace gpu {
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
