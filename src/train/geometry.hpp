#pragma once
#include "data/data.hpp"
GPU_HD inline float sig(float x) { return 1.f / (1.f + expf(-x)); }
GPU_HD inline float bce(float x, float t) { return fmaxf(x, 0) - x * t + log1pf(expf(-fabsf(x))); }
GPU_HD inline float sq(float x) { return x * x; }
struct Box {
    float x, y, w, h, a;
};
GPU_HD inline Box boxOf(const Object &o) { return {o.x, o.y, o.w, o.h, o.angle}; }
// crop_mask uses integer grid coordinates and excludes the right and bottom edges.
GPU_HD inline bool inMaskBox(Box box, int p, int w, int h, int size) {
    int col = p % w, row = p / w;
    return col >= (box.x - box.w * .5f) * w / size && col < (box.x + box.w * .5f) * w / size &&
           row >= (box.y - box.h * .5f) * h / size && row < (box.y + box.h * .5f) * h / size;
}
struct MaskCrop {
    int left, top, width, height;
    GPU_HD int area() const { return width * height; }
    GPU_HD int pixel(int offset, int pitch) const {
        return (top + offset / width) * pitch + left + offset % width;
    }
};
// For integer pixels in [lo, hi) both clipped endpoints round up.
GPU_HD inline MaskCrop maskCrop(Box box, int w, int h, int size) {
    float l = (box.x - box.w * .5f) * w / size, r = (box.x + box.w * .5f) * w / size;
    float t = (box.y - box.h * .5f) * h / size, b = (box.y + box.h * .5f) * h / size;
    if (!(l < r && t < b)) return {};
    int x = int(ceilf(fminf(w, fmaxf(0, l)))), y = int(ceilf(fminf(h, fmaxf(0, t))));
    return {x, y, int(ceilf(fminf(w, fmaxf(0, r)))) - x, int(ceilf(fminf(h, fmaxf(0, b)))) - y};
}
GPU_HD inline float iou(Box a, Box b, bool ciou = false) {
    float l = fmaxf(a.x - a.w / 2, b.x - b.w / 2), r = fminf(a.x + a.w / 2, b.x + b.w / 2),
          t = fmaxf(a.y - a.h / 2, b.y - b.h / 2), d = fminf(a.y + a.h / 2, b.y + b.h / 2);
    float inter = fmaxf(0, r - l) * fmaxf(0, d - t), i = inter / (a.w * a.h + b.w * b.h - inter + 1e-7f);
    if (!ciou)
        return i;
    float cw = a.w + b.w - (r - l), ch = a.h + b.h - (d - t),
          v = .40528473f * sq(atan2f(a.w, a.h) - atan2f(b.w, b.h));
    return i - (sq(a.x - b.x) + sq(a.y - b.y)) / (cw * cw + ch * ch + 1e-6f) - v * v / (1 - i + v + 1e-6f);
}
GPU_HD inline void covariance(Box a, float &u, float &v, float &r) {
    float c = cosf(a.a), s = sinf(a.a), w = sq(a.w) / 12, h = sq(a.h) / 12;
    u = w * c * c + h * s * s;
    v = w * s * s + h * c * c;
    r = (w - h) * s * c;
}
GPU_HD inline float probiou(Box a, Box b) {
    float u, v, r, l, m, n;
    covariance(a, u, v, r);
    covariance(b, l, m, n);
    float det = fmaxf(1e-7f, (u + l) * (v + m) - sq(r + n)), dx = a.x - b.x, dy = a.y - b.y;
    float dist = .25f * ((u + l) * dy * dy + (v + m) * dx * dx - 2 * (r + n) * dx * dy) / det +
                 .5f * logf(det / (4 * sqrtf(fmaxf(0, (u * v - r * r) * (l * m - n * n))) + 1e-7f) + 1e-7f);
    return 1 - sqrtf(fmaxf(0, 1 - expf(-fmaxf(1e-7f, dist))));
}
#include "similarity.hpp"
struct Grid {
    T levels[3];
    int A, S, R, C;
    bool rot;
    GPU_HD T loc(int &j) const {
        for (int i = 0; i < 2; i++) {
            if (j < levels[i].hw())
                return levels[i];
            j -= levels[i].hw();
        }
        return levels[2];
    }
    GPU_HD float prob(T t, int b, int p, int side, float *pr = nullptr) const {
        if (R == 1)
            return t.x[t.at(b, side, p)];
        float hi = -INFINITY, s = 0, v = 0;
        if (R == 16 && !pr) {
            // Decode only needs the expectation. Keep the logits across the
            // maximum and softmax passes instead of rereading strided channels.
            float logits[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                logits[k] = t.x[t.at(b, side * 16 + k, p)];
                hi = fmaxf(hi, logits[k]);
            }
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float z = expf(logits[k] - hi);
                s += z;
                v += z * k;
            }
            return v / s;
        }
        for (int k = 0; k < R; k++)
            hi = fmaxf(hi, t.x[t.at(b, side * R + k, p)]);
        for (int k = 0; k < R; k++) {
            float z = expf(t.x[t.at(b, side * R + k, p)] - hi);
            s += z;
            v += z * k;
            if (pr)
                pr[k] = z;
        }
        if (pr)
            for (int k = 0; k < R; k++)
                pr[k] /= s;
        return v / s;
    }
    GPU_HD Box decode(int b, int j) const {
        T t = loc(j);
        float s = S / t.w, x = (j % t.w + .5f) * s, y = (j / t.w + .5f) * s;
        float l = prob(t, b, j, 0), u = prob(t, b, j, 1), r = prob(t, b, j, 2), d = prob(t, b, j, 3), a = 0;
        if (rot) {
            a = t.x[t.at(b, R * 4 + C, j)];
            if (R > 1)
                a = (sig(a) - .25f) * 3.14159265f;
        }
        float dx = (r - l) * s / 2, dy = (d - u) * s / 2;
        float w = fmaxf(.001f, (r + l) * s), h = fmaxf(.001f, (u + d) * s);
        if (!rot) return {x + dx, y + dy, w, h, 0};
        return {x + dx * cosf(a) - dy * sinf(a), y + dy * cosf(a) + dx * sinf(a), w, h, a};
    }
};
