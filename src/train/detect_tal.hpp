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

// All four tasks use the same candidate ordering. Only the overlap function,
// boundary convention and eligibility gate depend on the head.
enum class TalMode { Box, Rotated, Pose, Mask };

GPU_HD inline bool poseLevel(float side, float stride, float finest, float coarsest) {
    return (side >= 2 * stride || stride <= finest) && (side <= 12 * stride || stride >= coarsest);
}

// Pose targets are axis-aligned. If the nearest center on an eligible level
// misses the widened rectangle, every other center on that level misses too.
GPU_HD inline bool hasPoseLevel(const Grid &grid, const Object &o, TalBounds gate,
                                float side, float finest, float coarsest) {
    for (int l = 0; l < 3; ++l) {
        auto t = grid.levels[l];
        float stride = grid.S / t.w;
        if (stride < gate.minStride || !poseLevel(side, stride, finest, coarsest)) continue;
        int x = int(fminf(t.w - 1, fmaxf(0, floorf(o.x / stride))));
        int y = int(fminf(t.h - 1, fmaxf(0, floorf(o.y / stride))));
        if (fabsf((x + .5f) * stride - o.x) < gate.w * .5f &&
            fabsf((y + .5f) * stride - o.y) < gate.h * .5f) return true;
    }
    return false;
}

GPU_HD inline float poseSigma(int k, int nk) {
    constexpr float sigmas[] = {.026f, .025f, .025f, .035f, .035f, .079f, .079f, .072f, .072f,
                                .062f, .062f, .107f, .107f, .087f, .087f, .089f, .089f};
    return nk == 17 ? sigmas[k] : 1.f / nk;
}

GPU_HD inline float poseOverlap(const Object &o, T t, int p, int classes, int nk, int dim,
                                float ax, float ay, float stride, float fallback) {
    float oks = 0;
    int visible = 0;
    for (int k = 0; k < nk; ++k) {
        if (o.pts[3 * k + 2] <= 0) continue;
        int off = t.at(o.b, 4 + classes + k * dim, p);
        float dx = ax + stride * t.x[off] - o.pts[k * 3];
        float dy = ay + stride * t.x[off + t.hw()] - o.pts[k * 3 + 1];
        // The assigner uses 0.53 of box area, the keypoint loss uses raw area.
        oks += expf(-(dx * dx + dy * dy) / (8 * sq(poseSigma(k, nk)) * (.53f * o.w * o.h) + 1e-6f));
        ++visible;
    }
    return visible ? oks / visible : fallback;
}

// One block per GT. Each lane keeps a sorted list. A packed key sorts by
// descending metric then ascending global anchor, including cross-level ties.
template <int K, TalMode Mode = TalMode::Box>
inline void detectTopK(Grid grid, const Box *boxes, const Object *gt, int M,
                       float *ids, float *scores, float *quality, int nk = 0, int dim = 0) {
    if (!M) return;
    gpu::runBlocks(M, GPU_LAMBDA(int i) {
        int lane = gpu::lane(), m = i / 256;
        const Object &o = gt[m];
        int s0 = grid.S / grid.levels[0].w, s1 = grid.S / grid.levels[1].w, s2 = grid.S / grid.levels[2].w;
        auto gate = talBounds(o, s0, s1, s2, grid.R > 1 ? 2 * (grid.R - 1) : 30);
        float cosine = 1, sine = 0, side = 0;
        float finest = fminf(s0, fminf(s1, s2)), coarsest = fmaxf(s0, fmaxf(s1, s2));
        bool gated = false;
        if constexpr (Mode == TalMode::Rotated) {
            cosine = cosf(o.angle);
            sine = sinf(o.angle);
        }
        if constexpr (Mode == TalMode::Pose) {
            side = sqrtf(o.w * o.h);
            gated = hasPoseLevel(grid, o, gate, side, finest, coarsest);
        }
        float halfW = (fabsf(cosine) * gate.w + fabsf(sine) * gate.h) * .5f;
        float halfH = (fabsf(sine) * gate.w + fabsf(cosine) * gate.h) * .5f;
        gpu::RankedIndex top[K];
        float overlap[K];
        int base = 0, used = 0;
        for (int level = 0; level < 3; ++level) {
            T t = grid.levels[level];
            int offset = base;
            base += t.hw();
            float stride = grid.S / t.w;
            if (stride < gate.minStride || (gated && !poseLevel(side, stride, finest, coarsest))) continue;
            // Pad the conservative AABB by one cell before the exact in-box test.
            int left = int(fmaxf(0, floorf((o.x - halfW) / stride) - 1));
            int right = int(fminf(t.w, ceilf((o.x + halfW) / stride) + 1));
            int up = int(fmaxf(0, floorf((o.y - halfH) / stride) - 1));
            int down = int(fminf(t.h, ceilf((o.y + halfH) / stride) + 1));
            if (right <= left || down <= up) continue;
            int width = right - left;
            for (int l = lane; l < width * (down - up); l += 256) {
                int x = left + l % width, y = up + l / width;
                float ax = (x + .5f) * stride, ay = (y + .5f) * stride;
                float dx = ax - o.x, dy = ay - o.y;
                if constexpr (Mode == TalMode::Rotated) {
                    if (fabsf(cosine * dx + sine * dy) > gate.w * .5f ||
                        fabsf(cosine * dy - sine * dx) > gate.h * .5f) continue;
                } else if (fabsf(dx) >= gate.w * .5f || fabsf(dy) >= gate.h * .5f) continue;
                int p = y * t.w + x, j = offset + p;
                Box a = boxes[o.b * grid.A + j];
                float ov = Mode == TalMode::Rotated ? probiou(a, boxOf(o)) : fmaxf(0, iou(a, boxOf(o), true));
                if constexpr (Mode == TalMode::Pose)
                    ov = poseOverlap(o, t, p, grid.C, nk, dim, ax, ay, stride, ov);
                float metric = sqrtf(sig(t.x[t.at(o.b, 4 * grid.R + o.cls, p)])) * sq(ov * ov * ov);
                // Mask IoU can promote a candidate with zero box IoU.
                if (!(metric >= 0) || (Mode != TalMode::Mask && metric == 0)) continue;
                auto key = gpu::rankKey(metric, j);
                if (used == K && key <= top[K - 1]) continue;
                int k = used < K ? used++ : K - 1;
                while (k > 0 && key > top[k - 1]) {
                    top[k] = top[k - 1];
                    overlap[k] = overlap[k - 1];
                    --k;
                }
                top[k] = key;
                overlap[k] = ov;
            }
        }

        GPU_SHARED gpu::RankedIndex heads[K][8], chosen[K];
        GPU_SHARED float selected[K];
        int head = 0, count = 0;
        for (; count < K; ++count) {
            auto key = head < used ? top[head] : 0;
            auto best = gpu::maxRank256(key, heads[count]);
            if (!best) break;
            // Each anchor was visited by exactly one lane.
            if (key == best) {
                chosen[count] = key;
                selected[count] = overlap[head++];
            }
        }
        gpu::barrier();
        if (lane) return;
        float highest = 0;
        if constexpr (Mode != TalMode::Mask)
            for (int k = 0; k < count; ++k) highest = fmaxf(highest, selected[k]);
        float first = count ? gpu::rankScore(chosen[0]) : 0;
        for (int k = 0; k < K; ++k) {
            int q = m * K + k;
            ids[q] = k < count ? gpu::rankedIndex(chosen[k]) : (Mode == TalMode::Mask ? -1 : 0);
            quality[q] = k < count ? selected[k] : 0;
            if constexpr (Mode != TalMode::Mask)
                scores[q] = k < count ? gpu::rankScore(chosen[k]) * highest / (first + 1e-9f) : 0;
        }
    });
}
