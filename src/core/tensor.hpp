#pragma once
#include "core/backend.hpp"

struct T {
    float *x = nullptr, *g = nullptr;
    int n = 0, c = 0, h = 0, w = 0;
    GPU_HD int hw() const { return h * w; }
    GPU_HD int size() const { return n * c * h * w; }
    GPU_HD int at(int b, int ch, int p = 0) const { return (b * c + ch) * hw() + p; }
    T detached() const { return {x, nullptr, n, c, h, w}; }
    vector<int> shape() const { return {n, c, h, w}; }
};

inline void biasGrad(T y, T b) {
    reduceRows(y.c, y.n * y.hw(), b.g, GPU_LAMBDA(int c, int i) {
        return y.g[y.at(i / y.hw(), c, i % y.hw())];
    });
}
struct Param {
    T t;
    vector<int> dims;
    float *m = nullptr, *v = nullptr, *ema = nullptr;
    uint16_t *packed = nullptr;
    int packedMode = 0;
    bool decay = false, frozen = false;
    float lrScale = 1; // upstream MuSGD: lr*3 on head cv3/one2one_cv3 (trainer.py:1293)
};
