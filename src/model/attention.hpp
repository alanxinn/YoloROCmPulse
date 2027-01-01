#pragma once
#include "core/graph.hpp"

// A subgroup owns a whole row. Padded subgroups skip the row together.
inline void attentionSoftmax(float *p, float *grad, int rows, int width, float scale) {
    gpu::runBlocks((rows + 7) / 8, GPU_LAMBDA(int i) {
        int row = i / 32, lane = i % 32;
        if (row >= rows) return;
        float *a = p + row * width;
        float sum = 0, pad = 0;
        if (grad) {
            float *u = grad + row * width;
            for (int j = lane; j < width; j += 32) sum += a[j] * u[j];
            gpu::sumPair32(sum, pad);
            gpu::broadcastPair32(sum, pad);
            for (int j = lane; j < width; j += 32) u[j] = (u[j] - sum) * a[j] * scale;
        } else {
            float peak = -INFINITY;
            for (int j = lane; j < width; j += 32) peak = fmaxf(peak, a[j]);
            peak = gpu::max32(peak);
            for (int j = lane; j < width; j += 32) {
                a[j] = expf(a[j] - peak);
                sum += a[j];
            }
            gpu::sumPair32(sum, pad);
            gpu::broadcastPair32(sum, pad);
            for (int j = lane; j < width; j += 32) a[j] /= sum;
        }
    });
}

// Q and K remain views into the convolution output. V is also needed as a
// contiguous tensor by the positional depthwise convolution. A positive tile
// size bounds each score buffer to B * tile * N, recomputing scores in backward.
inline T batchAttention(Graph &g, T t, T v, int heads) {
    int B = v.n * heads, N = v.hw(), d = v.c / heads, k = d / 2;
    int tile = g.attentionTile ? min(g.attentionTile, N) : N;
    float scale = 1 / sqrtf(k);
    T y = g.tensor(v.n, v.c, v.h, v.w);
    T scores = g.tensor(B, 1, tile, N, true, false);
    auto apply = [=, &g](bool backward) {
        using Mat = gpu::MatrixBatch;
        int stride = (2 * k + d) * N;
        Mat key{t.x + k * N, N, stride}, value{v.x, N, d * N};
        for (int first = 0; first < N; first += tile) {
            int rows = min(tile, N - first);
            Mat q{t.x + first, N, stride};
            // Pack the final short tile tightly too, so all heads share one softmax launch.
            Mat a{scores.x, N, rows * N}, da{scores.g, N, rows * N};
            if (!backward || tile < N) {
                gpu::attentionGemm(g.dev, q, key, a, rows, N, k, B, true, false, 0, scale);
                attentionSoftmax(a.data, nullptr, B * rows, N, scale);
            }
            if (!backward) {
                gpu::attentionGemm(g.dev, value, a, {y.x + first, N, d * N}, d, rows, N, B, false, true);
                continue;
            }
            Mat dy{y.g + first, N, d * N};
            // dV includes the positional branch. dK accumulates across query tiles.
            gpu::attentionGemm(g.dev, dy, a, {v.g, N, d * N}, d, N, rows, B, false, false, 1);
            gpu::attentionGemm(g.dev, dy, value, da, rows, N, d, B, true, false);
            attentionSoftmax(a.data, da.data, B * rows, N, scale);
            gpu::attentionGemm(g.dev, key, da, {t.g + first, N, stride}, k, rows, N, B, false, true, 1);
            gpu::attentionGemm(g.dev, q, da, {t.g + k * N, N, stride}, k, N, rows, B, false, false, 1);
        }
    };
    apply(false);
    g.record([apply] { apply(true); });
    return y;
}
