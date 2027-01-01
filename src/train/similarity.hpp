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

// Reverse the distance once for all five coordinates. Keep the Dual path
// for near-singular covariances where cancellation dominates the determinant.
GPU_HD inline void probIoUGrad(Box a, Box b, float *grad) {
    float l, m, n;
    covariance(b, l, m, n);
    float c = cosf(a.a), s = sinf(a.a);
    float u = (sq(a.w * c) + sq(a.h * s)) / 12, v = (sq(a.w * s) + sq(a.h * c)) / 12;
    float r = (sq(a.w) - sq(a.h)) * s * c / 12;
    float U = u + l, V = v + m, R = r + n, D = U * V - sq(R);
    float detA = u * v - sq(r), detB = l * m - sq(n);
    float rootAB = sqrtf(fmaxf(0, detA * detB));
    if (D <= 1e-7f || detA <= 1e-4f * u * v || detB <= 1e-4f * l * m || rootAB <= 1e-9f) {
        for (int q = 0; q < 5; ++q) grad[q] = similarityGrad(a, b, q, true);
        return;
    }
    float x = a.x - b.x, y = a.y - b.y;
    float t = .25f * (U * sq(y) + V * sq(x) - 2 * R * x * y) / D;
    float denom = 4 * rootAB + 1e-7f, ratio = D / denom + 1e-7f;
    float distance = t + .5f * logf(ratio);
    if (distance <= 1e-7f) {
        for (int q = 0; q < 5; ++q) grad[q] = 0;
        return;
    }
    float e = expf(-distance), scale = -.5f * e / sqrtf(fmaxf(1 - e, 1e-9f));
    float dD = (.5f / ratio) / denom - t / D;
    float dA = -(D / denom) / ratio * (detB / rootAB) / denom;
    float du = .25f * sq(y) / D + dD * V + dA * v;
    float dv = .25f * sq(x) / D + dD * U + dA * u;
    float dr = -.5f * x * y / D - 2 * (dD * R + dA * r);
    grad[0] = scale * .5f * (V * x - R * y) / D;
    grad[1] = scale * .5f * (U * y - R * x) / D;
    grad[2] = scale * a.w / 6 * (du * sq(c) + dv * sq(s) + dr * s * c);
    grad[3] = scale * a.h / 6 * (du * sq(s) + dv * sq(c) - dr * s * c);
    grad[4] = scale * (2 * r * (dv - du) + dr * (u - v));
}
