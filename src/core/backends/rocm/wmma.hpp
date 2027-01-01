#pragma once
// gfx1100 wave32 WMMA. Both half-wavefronts supply the same 16 inputs.
// Each lane owns a column, with even and odd rows split across the halves.
namespace gpu {
enum class WaveOp { Forward, WeightGrad, InputGrad };
#ifdef YOLO_GFX1100_WMMA
// The two passes swap input/output roles. Each lane loads 16 consecutive
// coefficients from [destination channel][tap][source channel]. Forward
// uses a padded input. Backward reverses the offsets and accumulates dX.
template <int R, bool Forward>
__global__ void waveSpatial3x3(const uint16_t *__restrict__ wt, const uint16_t *__restrict__ dy,
                              float *__restrict__ dx, int ci, int co, int h, int w) {
#if defined(__HIP_DEVICE_COMPILE__)
    using H16 = _Float16 __attribute__((ext_vector_type(16)));
    using F8 = float __attribute__((ext_vector_type(8)));
    int n = h * w;
    int pos = (blockIdx.x * 4 + threadIdx.x / 32) * 16;
    if (pos >= n) return;
    int lane = threadIdx.x % 16, parity = (threadIdx.x / 16) % 2;
    // A wave can cross a row boundary on e.g. 40x40 maps.
    int row = (pos + lane) / w, col = (pos + lane) % w;
    int first = blockIdx.y * (16 * R), ib = blockIdx.z;
    int pitch = Forward ? w + 2 : w;
    int plane = Forward ? pitch * (h + 2) : n;
    F8 sums[R] = {};
    for (int tap = 0; tap < 9; ++tap) {
        int y = Forward ? row + tap / 3 : row + 1 - tap / 3;
        int x = Forward ? col + tap % 3 : col + 1 - tap % 3;
        bool valid = Forward || (unsigned(y) < unsigned(h) && unsigned(x) < unsigned(w));
        int p = valid ? y * pitch + x : 0;
        for (int s = 0; s < co; s += 16) {
            H16 grad;
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                auto v = dy[(ib * co + s + t) * plane + p];
                grad[t] = valid ? __builtin_bit_cast(_Float16, v) : (_Float16)0;
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                H16 weight;
                int i = first + r * 16 + lane;
                __builtin_memcpy(&weight, wt + (i * 9 + tap) * co + s, sizeof(H16));
                sums[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(weight, grad, sums[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            int ic = first + r * 16 + 2 * t + parity;
            int dst = (ib * ci + ic) * n + pos + lane;
            if constexpr (Forward) dx[dst] = sums[r][t];
            else dx[dst] += sums[r][t];
        }
#endif
}

template <int R, bool Forward>
inline void launchWaveSpatial3x3(const uint16_t *wt, const uint16_t *dy, float *dx,
                               int batch, int ci, int co, int h, int w) {
    dim3 grid((h * w + 63) / 64, ci / (16 * R), batch);
    waveSpatial3x3<R, Forward><<<grid, 128>>>(wt, dy, dx, ci, co, h, w);
    GPU(hipGetLastError());
}

// Each lane owns four input pixels under one output pixel. For stride two,
// nine taps share just four dY fragments. Only the right/bottom edge is padded.
__global__ void waveStride2Input(const uint16_t *__restrict__ wt, const uint16_t *__restrict__ dy,
                                 float *__restrict__ dx, int ci, int co, int h, int w) {
#if defined(__HIP_DEVICE_COMPILE__)
    using H16 = _Float16 __attribute__((ext_vector_type(16)));
    using F8 = float __attribute__((ext_vector_type(8)));
    int pos = (blockIdx.x * 4 + threadIdx.x / 32) * 16;
    int n = h * w;
    if (pos >= n) return;
    int lane = threadIdx.x % 16, parity = threadIdx.x / 16 % 2;
    int ib = blockIdx.z, first = blockIdx.y * 16;
    int row = pos / w, col = pos % w + lane;
    F8 sums[4] = {};
    for (int s = 0; s < co; s += 16) {
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            int r = row + d / 2, c = col + d % 2;
            bool valid = r < h && c < w;
            int p = valid ? r * w + c : 0;
            H16 grad;
            #pragma unroll
            for (int t = 0; t < 16; ++t)
                grad[t] = valid ? __builtin_bit_cast(_Float16, dy[(ib * co + s + t) * n + p]) : (_Float16)0;
            #pragma unroll
            for (int tap = 0; tap < 9; ++tap) {
                int u = tap / 3, v = tap % 3;
                if (d != 2 * (u == 0) + (v == 0)) continue;
                int phase = 2 * (u != 1) + (v != 1);
                H16 weight;
                __builtin_memcpy(&weight, wt + ((first + lane) * 9 + tap) * co + s, sizeof(H16));
                sums[phase] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(weight, grad, sums[phase]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        int ic = first + 2 * t + parity;
        int dst = (ib * ci + ic) * 4 * n + 4 * row * w + 2 * col;
        #pragma unroll
        for (int phase = 0; phase < 4; ++phase)
            dx[dst + (phase / 2) * 2 * w + phase % 2] += sums[phase][t];
    }
#endif
}

template <int R, int C, WaveOp Op, bool rgb = false, bool padded = false>
__global__ void waveProduct(const uint16_t *__restrict__ a, const uint16_t *__restrict__ b,
                            float *__restrict__ out, int m, int n, int k, int parts, bool add, int h, int w) {
#if defined(__HIP_DEVICE_COMPILE__)
    using H16 = _Float16 __attribute__((ext_vector_type(16)));
    using F8 = float __attribute__((ext_vector_type(8)));
    // RGB 3x3 stem has 27 columns. Mask the incomplete fragment without
    // padding the activation matrix or touching another batch's storage.
    if constexpr (rgb && Op == WaveOp::Forward) k = 27;
    if constexpr (rgb && Op == WaveOp::WeightGrad) n = 27;
    int col = (blockIdx.x * 4 + threadIdx.x / 32) * (16 * C);
    if (col >= n) return;
    int row = blockIdx.y * (16 * R);
    int lane = threadIdx.x % 16;
    int parity = (threadIdx.x / 16) % 2;
    int z = blockIdx.z;
    int ib = Op == WaveOp::WeightGrad ? z / parts : z;
    int width = Op == WaveOp::WeightGrad ? k / parts : k;
    int start = Op == WaveOp::WeightGrad ? (z % parts) * width : 0;
    F8 sums[R][C] = {};
    for (int s = start; s < start + width; s += 16) {
        H16 weights[R];
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            int r = row + i * 16 + lane;
            if constexpr (Op == WaveOp::InputGrad) {
                #pragma unroll
                for (int t = 0; t < 16; ++t)
                    weights[i][t] = __builtin_bit_cast(_Float16, a[(s + t) * m + r]);
            } else if constexpr (rgb && Op == WaveOp::Forward) {
                #pragma unroll
                for (int t = 0; t < 16; ++t)
                    weights[i][t] = s + t < k ? __builtin_bit_cast(_Float16, a[r * k + s + t]) : (_Float16)0;
            } else {
                int batchRow = Op == WaveOp::WeightGrad ? ib * m : 0;
                __builtin_memcpy(&weights[i], a + (batchRow + r) * k + s, sizeof(H16));
            }
        }
        #pragma unroll
        for (int j = 0; j < C; ++j) {
            H16 x;
            int c = col + j * 16 + lane;
            if constexpr (Op == WaveOp::WeightGrad) {
                if constexpr (rgb) c = c < n ? c : 0;
                if constexpr (padded) {
                    // Each 16-pixel reduction fragment stays within one row.
                    int pitch = w + 2;
                    int offset = (ib * (n / 9) + c / 9) * (h + 2) * pitch;
                    offset += (c % 9 / 3) * pitch + c % 3 + s + 2 * (s / w);
                    __builtin_memcpy(&x, b + offset, sizeof(H16));
                } else
                    __builtin_memcpy(&x, b + (ib * n + c) * k + s, sizeof(H16));
            } else {
                #pragma unroll
                for (int t = 0; t < 16; ++t)
                    x[t] = rgb && s + t >= k ? (_Float16)0 : __builtin_bit_cast(_Float16, b[(ib * k + s + t) * n + c]);
            }
            #pragma unroll
            for (int i = 0; i < R; ++i)
                sums[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(weights[i], x, sums[i][j]);
        }
    }
    #pragma unroll
    for (int i = 0; i < R; ++i)
        #pragma unroll
        for (int j = 0; j < C; ++j)
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if constexpr (rgb && Op == WaveOp::WeightGrad)
                    if (col + lane >= n) continue;
                int dst = (z * m + row + i * 16 + t * 2 + parity) * n + col + j * 16 + lane;
                if (add) out[dst] += sums[i][j][t];
                else out[dst] = sums[i][j][t];
            }
#endif
}

template <int R, int C, WaveOp Op = WaveOp::Forward, bool rgb = false, bool padded = false>
inline void launchWaveProduct(const uint16_t *a, const uint16_t *b, float *out, int m, int n, int k,
                              int batches, int parts = 1, bool add = false, int h = 0, int w = 0) {
    dim3 grid((n + 64 * C - 1) / (64 * C), m / (16 * R), batches * parts);
    waveProduct<R, C, Op, rgb, padded><<<grid, 128>>>(a, b, out, m, n, k, parts, add, h, w);
    GPU(hipGetLastError());
}
#endif

template <WaveOp Op = WaveOp::Forward>
inline bool tryWaveProduct(const uint16_t *a, const uint16_t *b, float *out, int m, int n, int k,
                           int batches, int parts = 1, bool add = false, int tile = 0) {
#ifdef YOLO_GFX1100_WMMA
    if (parts < 1 || batches > 65535 / parts || m % 16) return false;
    if constexpr (Op != WaveOp::WeightGrad)
        if (parts != 1) return false;
    if constexpr (Op != WaveOp::InputGrad) {
        bool stem = Op == WaveOp::Forward ? k == 27 && n % 16 == 0 : n == 27 && k % (parts * 16) == 0;
        if (m == 16 && stem) {
            launchWaveProduct<1, 1, Op, true>(a, b, out, m, n, k, batches, parts, add);
            return true;
        }
    }
    if (n % 16 || k % (parts * 16)) return false;
    // For NCHW forward, reuse the same activation fragment across up to
    // 80 output channels. Smaller maps need more waves to cover the GPU.
    if constexpr (Op == WaveOp::Forward) {
        // Tuning may change the output width only for fully aligned tiles.
        // The stem and padded kernels retain their specialized layouts.
        if (tile == 16 && !(m % 64)) {
            launchWaveProduct<4, 1>(a, b, out, m, n, k, batches, parts, add);
            return true;
        }
        if (tile == 32 && !(m % 64) && !(n % 32)) {
            launchWaveProduct<4, 2>(a, b, out, m, n, k, batches, parts, add);
            return true;
        }
        if (m == 80) {
            if (n >= 4096 && n % 32 == 0)
                launchWaveProduct<5, 2>(a, b, out, m, n, k, batches, parts, add);
            else
                launchWaveProduct<5, 1>(a, b, out, m, n, k, batches, parts, add);
            return true;
        }
        if (m % 64 == 0 && (n < 4096 || n % 32 || k <= 64)) {
            launchWaveProduct<4, 1>(a, b, out, m, n, k, batches, parts, add);
            return true;
        }
    }
    if constexpr (Op == WaveOp::WeightGrad) {
        if (m == 80) {
            if (n % 32 == 0) launchWaveProduct<5, 2, Op>(a, b, out, m, n, k, batches, parts, add);
            else launchWaveProduct<5, 1, Op>(a, b, out, m, n, k, batches, parts, add);
            return true;
        }
        if (m % 32 == 0 && (n % 32 || n <= 64 || k == 1600)) {
            launchWaveProduct<2, 1, Op>(a, b, out, m, n, k, batches, parts, add);
            return true;
        }
    }
    if (!(m % 64) && !(n % 32))
        launchWaveProduct<4, 2, Op>(a, b, out, m, n, k, batches, parts, add);
    else if (!(m % 32) && !(n % 32))
        launchWaveProduct<2, 2, Op>(a, b, out, m, n, k, batches, parts, add);
    else
        launchWaveProduct<1, 1, Op>(a, b, out, m, n, k, batches, parts, add);
    return true;
#else
    return false;
#endif
}
inline bool supportsWaveInput3x3(int ci, int co, int w, int batch) {
#ifdef YOLO_GFX1100_WMMA
    return (ci | co | w) % 16 == 0 && batch <= 65535;
#else
    return false;
#endif
}

template <bool Forward = false>
inline void spatialWave3x3(const uint16_t *wt, const uint16_t *dy, float *dx,
                             int batch, int ci, int co, int h, int w) {
#ifdef YOLO_GFX1100_WMMA
    if (ci == 80) launchWaveSpatial3x3<5, Forward>(wt, dy, dx, batch, ci, co, h, w);
    else if (ci % 64 == 0) launchWaveSpatial3x3<4, Forward>(wt, dy, dx, batch, ci, co, h, w);
    else if (ci % 32 == 0) launchWaveSpatial3x3<2, Forward>(wt, dy, dx, batch, ci, co, h, w);
    else launchWaveSpatial3x3<1, Forward>(wt, dy, dx, batch, ci, co, h, w);
#endif
}
inline void stride2Wave3x3(const uint16_t *wt, const uint16_t *dy, float *dx,
                             int batch, int ci, int co, int h, int w) {
#ifdef YOLO_GFX1100_WMMA
    dim3 grid((h * w + 63) / 64, ci / 16, batch);
    waveStride2Input<<<grid, 128>>>(wt, dy, dx, ci, co, h, w);
    GPU(hipGetLastError());
#endif
}

inline void paddedWeight3x3(const uint16_t *dy, const uint16_t *input, float *out,
                            int co, int ci, int h, int w, int batch, int parts) {
#ifdef YOLO_GFX1100_WMMA
    auto launch = [&]<int R, int C>() {
        launchWaveProduct<R, C, WaveOp::WeightGrad, false, true>(
            dy, input, out, co, ci * 9, h * w, batch, parts, batch * parts == 1, h, w);
    };
    if (co == 80 && ci % 32 == 0) launch.operator()<5, 2>();
    else if (co == 80) launch.operator()<5, 1>();
    else if (co % 64 == 0 && ci % 32 == 0) launch.operator()<4, 2>();
    else if (co % 32 == 0 && ci % 32 == 0) launch.operator()<2, 2>();
    else launch.operator()<1, 1>();
#endif
}
} // namespace gpu
