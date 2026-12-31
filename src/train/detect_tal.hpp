#pragma once
#include "geometry.hpp"

struct TalBounds {
    float w, h;
    int minStride;
};

// Widen thin boxes only for the candidate gate. IoU always uses the original box.
GPU_HD inline TalBounds talBounds(const Object &o, int s0, int s1, int s2, int reach) {
    float shortSide = fminf(o.w, o.h), longSide = fmaxf(o.w, o.h);
    int minStride = s0;
    if (longSide > reach * s0 && shortSide > s1 / 3.f)
        minStride = s1;
    if (longSide > reach * s1 && shortSide > s2 / 3.f)
        minStride = s2;
    float floorSide = fmaxf(minStride * 1.001f, (float)s1);
    return {fmaxf(o.w, floorSide), fmaxf(o.h, floorSide), shortSide >= floorSide ? 0 : minStride};
}

// One block per GT. Each lane visits anchors in ascending grid order and keeps
// its K best. A K-way extraction across lane heads preserves serial tie order.
template <int K>
inline void detectTopK(Grid grid, const Box *boxes, const Object *gt, int M,
                       float *ids, float *scores, float *quality) {
    if (!M)
        return;
    gpu::runBlocks(M, GPU_LAMBDA(int i) {
        int lane = gpu::lane(), m = i / 256;
        const Object &o = gt[m];
        auto gate = talBounds(o, grid.S / grid.levels[0].w, grid.S / grid.levels[1].w,
                              grid.S / grid.levels[2].w, grid.R > 1 ? 2 * (grid.R - 1) : 30);
        float top[K] = {}, overlap[K] = {};
        int index[K] = {};
        int base = 0;
        for (int level = 0; level < 3; ++level) {
            T t = grid.levels[level];
            int offset = base;
            base += t.hw();
            float stride = grid.S / t.w;
            if (stride < gate.minStride)
                continue;
            // Conservative rectangle followed by the original strict center test.
            int left = int(fmaxf(0, floorf((o.x - gate.w * .5f) / stride) - 1));
            int right = int(fminf(t.w, ceilf((o.x + gate.w * .5f) / stride) + 1));
            int up = int(fmaxf(0, floorf((o.y - gate.h * .5f) / stride) - 1));
            int down = int(fminf(t.h, ceilf((o.y + gate.h * .5f) / stride) + 1));
            if (right <= left || down <= up)
                continue;
            int width = right - left;
            for (int l = lane; l < width * (down - up); l += 256) {
                int x = left + l % width, y = up + l / width;
                float dx = (x + .5f) * stride - o.x, dy = (y + .5f) * stride - o.y;
                if (fabsf(dx) >= gate.w * .5f || fabsf(dy) >= gate.h * .5f)
                    continue;
                int p = y * t.w + x, j = offset + p;
                float ov = fmaxf(0, iou(boxes[o.b * grid.A + j], boxOf(o), true));
                float prob = sig(t.x[t.at(o.b, 4 * grid.R + o.cls, p)]);
                float metric = sqrtf(prob) * sq(ov * ov * ov);
                if (metric <= top[K - 1])
                    continue;
                int k = K - 1;
                while (k > 0 && metric > top[k - 1]) {
                    top[k] = top[k - 1];
                    index[k] = index[k - 1];
                    overlap[k] = overlap[k - 1];
                    --k;
                }
                top[k] = metric;
                index[k] = j;
                overlap[k] = ov;
            }
        }

        GPU_SHARED float metric[256], ov[256];
        GPU_SHARED int anchor[256], winner[256];
        int head = 0;
        float highest = 0, first = 0;
        for (int k = 0; k < K; ++k) {
            // Before extraction k no lane can have consumed more than k entries.
            metric[lane] = top[head];
            ov[lane] = overlap[head];
            anchor[lane] = index[head];
            winner[lane] = lane;
            gpu::barrier();
            for (int step = 128; step; step >>= 1) {
                if (lane < step) {
                    int a = winner[lane], b = winner[lane + step];
                    if (metric[b] > metric[a] || (metric[b] == metric[a] && anchor[b] < anchor[a]))
                        winner[lane] = b;
                }
                gpu::barrier();
            }
            int best = winner[0];
            if (lane == 0) {
                int q = m * K + k;
                ids[q] = anchor[best];
                quality[q] = ov[best];
                scores[q] = metric[best];
                highest = fmaxf(highest, ov[best]);
                if (!k)
                    first = metric[best];
            }
            head += lane == best;
            gpu::barrier();
        }
        if (!lane)
            for (int k = 0; k < K; ++k) {
                int q = m * K + k;
                scores[q] = scores[q] * highest / (first + 1e-9f);
            }
    });
}
