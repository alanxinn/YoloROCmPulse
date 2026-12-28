#pragma once
// Forward-mode derivatives for CIoU and probabilistic IoU. Each positive
// has at most five coordinates, so no device-side tape is necessary.
struct Dual {
    float v, d;
    GPU_HD Dual(float value = 0, float grad = 0) : v(value), d(grad) {}
};
GPU_HD inline Dual operator+(Dual a, Dual b) { return {a.v + b.v, a.d + b.d}; }
GPU_HD inline Dual operator-(Dual a, Dual b) { return {a.v - b.v, a.d - b.d}; }
GPU_HD inline Dual operator*(Dual a, Dual b) { return {a.v * b.v, a.d * b.v + b.d * a.v}; }
GPU_HD inline Dual operator/(Dual a, Dual b) { return {a.v / b.v, (a.d - b.d * (a.v / b.v)) / b.v}; }
GPU_HD inline Dual square(Dual a) { return a * a; }
GPU_HD inline Dual root(Dual a) {
    float v = sqrtf(fmaxf(0, a.v));
    return {v, v > 1e-9f ? .5f * a.d / v : 0};
}
GPU_HD inline Dual dmax(Dual a, Dual b) { return a.v > b.v ? a : b; }
GPU_HD inline Dual dmin(Dual a, Dual b) { return a.v < b.v ? a : b; }
GPU_HD inline float similarityGrad(Box a, Box b, int i, bool rotated) {
    Dual x(a.x, i == 0), y(a.y, i == 1), w(a.w, i == 2), h(a.h, i == 3), theta(a.a, i == 4);
    Dual dx = x - b.x, dy = y - b.y;
    if (!rotated) {
        Dual iw = dmin(x + w * .5f, b.x + b.w * .5f) - dmax(x - w * .5f, b.x - b.w * .5f);
        Dual ih = dmin(y + h * .5f, b.y + b.h * .5f) - dmax(y - h * .5f, b.y - b.h * .5f);
        Dual inter = dmax(0, iw) * dmax(0, ih);
        Dual iou = inter / (w * h + b.w * b.h - inter + 1e-7f);
        Dual r = (square(dx) + square(dy)) / (square(w + b.w - iw) + square(h + b.h - ih) + 1e-6f);
        Dual angle(atan2f(w.v, h.v), (w.d * h.v - h.d * w.v) / (sq(w.v) + sq(h.v) + 1e-9f));
        Dual v = .40528473f * square(angle - atan2f(b.w, b.h));
        float alpha = v.v / (1 - iou.v + v.v + 1e-6f);
        return (iou - r - alpha * v).d;
    }
    float l, m, n;
    covariance(b, l, m, n);
    Dual c(cosf(theta.v), -sinf(theta.v) * theta.d), s(sinf(theta.v), cosf(theta.v) * theta.d);
    Dual u = (square(w * c) + square(h * s)) / 12, v = (square(w * s) + square(h * c)) / 12,
         r = (square(w) - square(h)) * s * c / 12;
    Dual det = dmax(1e-7f, (u + l) * (v + m) - square(r + n));
    Dual t = (.25f * ((u + l) * square(dy) + (v + m) * square(dx) - 2 * (r + n) * dx * dy)) / det;
    Dual ratio = det / (4 * root((u * v - square(r)) * (l * m - n * n)) + 1e-7f) + 1e-7f;
    Dual distance = t + .5f * Dual(logf(ratio.v), ratio.d / ratio.v);
    if (distance.v <= 1e-7f)
        return 0;
    float e = expf(-distance.v);
    return -.5f * e * distance.d / sqrtf(fmaxf(1 - e, 1e-9f));
}
