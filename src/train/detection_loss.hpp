#pragma once
#include "detect_tal.hpp"

inline void Loss::branch(const vector<T> &xs, const Predictions &pred, const Batch &batch, Object *gt,
                         MaskTargets targets, float *loss, bool one, float factor, TrainProfile *profile,
                         RleHead *deferredRle) {
    auto *timer = profile ? profile->begin(TrainProfile::Tal) : nullptr;
    int S = batch.S, B = batch.n, M = batch.gt.size(), C = data.nc, R = pred.one.empty() ? 16 : 1;
    bool rot = data.task == "obb", pose = data.task == "pose", seg = data.task == "segment";
    int A = xs[0].hw() + xs[1].hw() + xs[2].hw(), N = B * A, K = one ? 1 : 10, nk = data.nk, dim = data.dim;
    Grid grid{{xs[0], xs[1], xs[2]}, A, S, R, C, rot};
    auto boxes = M ? reinterpret_cast<Box *>(g.tmp.alloc(size_t(N) * 5)) : nullptr;
    if (M) run(N, GPU_LAMBDA(int i) { boxes[i] = grid.decode(i / A, i % A); });
    bool maskRank = seg && R == 1;
    int candidates = maskRank ? (one ? 21 : 30) : K;
    bool fast = parallelTal;
    auto cand = maskRank ? g.tmp.alloc(max(1, M * candidates)) : nullptr;
    auto overlaps = maskRank ? g.tmp.alloc(max(1, M * candidates)) : nullptr;
    float *ids = g.tmp.alloc(max(1, M * K)), *scores = g.tmp.alloc(max(1, M * K));
    float *quality = g.tmp.alloc(max(1, M * K));
    // Pose level_range gate: finest/coarsest pyramid strides taken from the grid (upstream compares the anchor
    // stride to s.min()/s.max() over all levels rather than hardcoding 8/32). Integer division matches the
    // kernel's stride = S / t.w exactly.
    int wMax = max(max(xs[0].w, xs[1].w), xs[2].w), wMin = min(min(xs[0].w, xs[1].w), xs[2].w);
    float sMin = S / wMax, sMax = S / wMin;
    // Upstream TaskAlignedAssigner.widen_thin_boxes inputs: per-level strides derived from the grid (same integer
    // division as the kernel's stride = S / t.w), stride_val = the second level's stride, and reach = the DFL
    // span 2*(reg_max-1) (30 for heads without DFL, which also cut long boxes on fine levels).
    int s0 = S / xs[0].w, s1 = S / xs[1].w, s2 = S / xs[2].w, reach = R > 1 ? 2 * (R - 1) : 30;
    // Task-aligned positive selection. Decode once and rank across all pyramid levels.
    if (fast) {
        if (maskRank) {
            if (one)
                detectTopK<21, TalMode::Mask>(grid, boxes, gt, M, cand, nullptr, overlaps);
            else
                detectTopK<30, TalMode::Mask>(grid, boxes, gt, M, cand, nullptr, overlaps);
        } else {
            auto select = [&]<int Count>() {
                if (rot)
                    detectTopK<Count, TalMode::Rotated>(grid, boxes, gt, M, ids, scores, quality);
                else if (pose && R == 1)
                    detectTopK<Count, TalMode::Pose>(grid, boxes, gt, M, ids, scores, quality, nk, dim);
                else
                    detectTopK<Count>(grid, boxes, gt, M, ids, scores, quality);
            };
            if (one) select.operator()<1>();
            else select.operator()<10>();
        }
    } else {
        run(M, GPU_LAMBDA(int m) {
            const Object &o = gt[m];
            float top[30] = {}, ov[30] = {};
            int ind[30] = {};
            // Keep zero box-IoU candidates for mask reranking. Negative entries are unused slots.
            if (maskRank)
                for (int k = 0; k < candidates; k++)
                    top[k] = -1;
            float side = pose && R == 1 ? sqrtf(o.w * o.h) : 0;
            // Upstream widen_thin_boxes: promote the finest stride to a coarser level when the box is long
            // relative to the DFL reach (a coarse level must not more than double a thin box, else all of its
            // centers miss the box), widen both sides up to floor = max(minStride*1.001, stride_val), and gate
            // candidates to stride >= minStride (0 when the box was not widened). The widened box is used for
            // the in-box test only; IoU/overlap keep the original box (upstream widens a copy).
            auto gate = talBounds(o, s0, s1, s2, reach);
            int minStride = gate.minStride;
            float ww = gate.w, hh = gate.h;
            bool anyGated = false;
            if (pose && R == 1) {
                // Upstream PoseTaskAlignedAssigner.select_candidates_in_gts: an anchor passes the level_range
                // (2, 12) gate when 2*stride <= side <= 12*stride, and the finest/coarsest pyramid levels stay
                // open regardless of side. A gt the gate would leave without candidates keeps its ungated in-box
                // candidates (empty fallback), so first check whether any in-box anchor passes the gate. Upstream
                // runs the base select_candidates_in_gts first, so the in-box test here is the widened one plus
                // the min_stride gate.
                for (int j = 0; j < A && !anyGated; j++) {
                    int p = j;
                    auto t = grid.loc(p);
                    float stride = S / t.w, ax = (p % t.w + .5f) * stride, ay = (p / t.w + .5f) * stride;
                    float dx = ax - o.x, dy = ay - o.y, u = cosf(o.angle) * dx + sinf(o.angle) * dy,
                          v = cosf(o.angle) * dy - sinf(o.angle) * dx;
                    if (fabsf(u) >= .5f * ww || fabsf(v) >= .5f * hh)
                        continue;
                    if (minStride > 0 && stride < minStride)
                        continue;
                    anyGated = (side >= 2 * stride || stride <= sMin) && (side <= 12 * stride || stride >= sMax);
                }
            }
            for (int j = 0; j < A; j++) {
                int p = j;
                auto t = grid.loc(p);
                float stride = S / t.w, ax = (p % t.w + .5f) * stride, ay = (p / t.w + .5f) * stride;
                float dx = ax - o.x, dy = ay - o.y, u = cosf(o.angle) * dx + sinf(o.angle) * dy,
                      v = cosf(o.angle) * dy - sinf(o.angle) * dx;
                if (rot ? (fabsf(u) > .5f * ww || fabsf(v) > .5f * hh)
                        : (fabsf(u) >= .5f * ww || fabsf(v) >= .5f * hh))
                    continue;
                if (minStride > 0 && stride < minStride)
                    continue;
                Box a = boxes[o.b * A + j], b = boxOf(o);
                float overlap = rot ? probiou(a, b) : fmaxf(0, iou(a, b, true));
                if (pose && R == 1) {
                    // level_range (2, 12) gate with finest/coarsest openness; an in-box anchor is skipped only
                    // when the gate is active for this gt (anyGated) and it falls outside the size band.
                    if (anyGated &&
                        !((side >= 2 * stride || stride <= sMin) && (side <= 12 * stride || stride >= sMax)))
                        continue;
                    overlap = poseOverlap(o, t, p, C, nk, dim, ax, ay, stride, overlap);
                }
                float prob = sig(t.x[t.at(o.b, 4 * R + o.cls, p)]),
                      metric = sqrtf(prob) * sq(overlap * overlap * overlap);
                if (metric <= top[candidates - 1])
                    continue;
                int l = candidates - 1;
                while (l > 0 && metric > top[l - 1]) {
                    top[l] = top[l - 1];
                    ind[l] = ind[l - 1];
                    ov[l] = ov[l - 1];
                    l--;
                }
                top[l] = metric;
                ind[l] = j;
                ov[l] = overlap;
            }
            if (maskRank) {
                for (int k = 0; k < candidates; k++) {
                    int idx = m * candidates + k;
                    cand[idx] = top[k] >= 0 ? ind[k] : -1;
                    overlaps[idx] = ov[k];
                }
                return;
            }
            float best = 0;
            for (int k = 0; k < K; k++)
                best = fmaxf(best, ov[k]);
            for (int k = 0; k < K; k++) {
                ids[m * K + k] = ind[k];
                quality[m * K + k] = ov[k];
                scores[m * K + k] = top[k] * best / (top[0] + 1e-9f);
            }
        });
    }
    if (maskRank && M) {
        auto *rankTimer = profile ? profile->begin(TrainProfile::MaskRank) : nullptr;
        T proto = pred.proto;
        int H = proto.hw();
        float *mi = g.tmp.alloc(M * candidates);
        gpu::runBlocks(M * candidates, GPU_LAMBDA(int i) {
            int l = i / 256, m = l / candidates, j = cand[l];
            if (j < 0) return;
            int b = gt[m].b;
            auto crop = maskCrop(boxes[b * A + j], proto.w, proto.h, S);
            auto t = grid.loc(j);
            float intersection = 0, predicted = 0;
            for (int z = gpu::lane(); z < crop.area(); z += 256) {
                int p = crop.pixel(z, proto.w);
                float logit = 0;
                for (int k = 0; k < 32; k++)
                    logit += t.x[t.at(b, 4 * R + C + k, j)] * proto.x[proto.at(b, k, p)];
                if (logit > 0) {
                    ++predicted;
                    intersection += targets.truth(b, m, p, H) > 0;
                }
            }
            gpu::sumPair256(intersection, predicted);
            // Pixels outside the prediction still contribute to the union.
            if (!gpu::lane())
                mi[l] = intersection / fmaxf(1e-6f, targets.areas[m] + predicted - intersection);
        });
        run(
            M, GPU_LAMBDA(int m) {
                float top[10] = {}, ov[10] = {};
                int ind[10] = {};
                for (int k = 0; k < candidates; k++) {
                    int l = m * candidates + k, j = cand[l];
                    if (j < 0)
                        continue;
                    float overlap = .5f * (overlaps[l] + mi[l]);
                    int p = j;
                    auto t = grid.loc(p);
                    float metric = sqrtf(sig(t.x[t.at(gt[m].b, 4 * R + gt[m].cls, p)])) *
                                   sq(overlap * overlap * overlap);
                    if (metric <= top[K - 1])
                        continue;
                    int r = K - 1;
                    while (r > 0 && metric > top[r - 1]) {
                        top[r] = top[r - 1];
                        ind[r] = ind[r - 1];
                        ov[r] = ov[r - 1];
                        r--;
                    }
                    top[r] = metric;
                    ind[r] = j;
                    ov[r] = overlap;
                }
                float highest = 0;
                for (int k = 0; k < K; k++)
                    highest = fmaxf(highest, ov[k]);
                for (int k = 0; k < K; k++) {
                    ids[m * K + k] = ind[k];
                    quality[m * K + k] = ov[k];
                    scores[m * K + k] = top[k] * highest / (top[0] + 1e-9f);
                }
            });
        if (rankTimer) rankTimer->stop.record();
    }
    float *sum = g.tmp.alloc(2, true);
    // Store the selected candidate index once. Its score and GT are shared by
    // classification, regression, mask and keypoint losses.
    auto winners = reinterpret_cast<gpu::RankedIndex *>(g.tmp.alloc(size_t(N) * 2, fast || !M));
    if (fast && M) {
        run(M * K, GPU_LAMBDA(int q) {
            if (scores[q] > 0 && quality[q] > 0)
                gpu::rankAtomic(winners + gt[q / K].b * A + int(ids[q]), quality[q], q);
        });
    } else if (M) {
        run(N, GPU_LAMBDA(int i) {
            int b = i / A, j = i % A, winner = -1;
            float hi = 0;
            for (int m = 0; m < M; ++m) {
                if (gt[m].b != b) continue;
                for (int k = 0; k < K; ++k) {
                    int q = m * K + k;
                    if (int(ids[q]) == j && scores[q] > 0 && quality[q] > hi) {
                        hi = quality[q];
                        winner = q;
                    }
                }
            }
            winners[i] = winner < 0 ? 0 : gpu::rankKey(hi, winner);
        });
    }
    if (M) {
        gpu::runBlocks((M * K + 255) / 256, GPU_LAMBDA(int q) {
            float value = 0, count = 0;
            if (q < M * K && scores[q] > 0 &&
                gpu::rankedIndex(winners[gt[q / K].b * A + int(ids[q])]) == q) {
                value = scores[q];
                count = 1;
            }
            gpu::sumPair256(value, count);
            if (!gpu::lane() && count) {
                gpu::addAtomic(sum, value);
                gpu::addAtomic(sum + 1, count);
                gpu::addAtomic(loss + 1, count);
            }
        });
    }
    if (timer)
        timer->stop.record();
    bool reverseOBB = rot && obbGrad;
    float ag = angleGain;
    float cls = clsGain * factor, bg = boxGain * factor, dfl = dflGain * factor, pg = poseGain * factor,
          kg = kobj * factor, mul = scale;
    reduceRows(1, N * C, loss, GPU_LAMBDA(int, int l) {
            int i = l % N, c = l / N, j = i % A, b = i / A;
            int q = gpu::rankedIndex(winners[i]);
            auto t = grid.loc(j);
            int k = t.at(b, R * 4 + c, j);
            float truth = q >= 0 && c == gt[q / K].cls ? scores[q] : 0;
            float f = cls / fmaxf(sum[0], 1);

            if (t.g)
                t.g[k] += f * mul * (sig(t.x[k]) - truth);
            return f * bce(t.x[k], truth);
        });
    // A positive occurs exactly once in the selected list after conflict resolution.
    // Keep the dense walk for the reference path and unusually crowded batches.
    bool sparse = fast && M * K < N;
    run(
        sparse ? M * K : N, GPU_LAMBDA(int qidx) {
            int i = qidx;
            if (sparse) {
                if (scores[qidx] <= 0) return;
                i = gt[qidx / K].b * A + int(ids[qidx]);
            }
            int winner = gpu::rankedIndex(winners[i]);
            if (winner < 0 || (sparse && winner != qidx)) return;
            int m = winner / K;
            int b = i / A, j = i % A;
            T t = grid.loc(j);
            auto &o = gt[m];
            Box a = boxes[i], z = boxOf(o);
            float stride = S / t.w, ax = (j % t.w + .5f) * stride, ay = (j / t.w + .5f) * stride,
                  dx = ax - o.x, dy = ay - o.y;
            float du = dx * cosf(o.angle) + dy * sinf(o.angle), dv = dy * cosf(o.angle) - dx * sinf(o.angle);
            float target[4] = {(o.w / 2 + du) / stride, (o.h / 2 + dv) / stride, (o.w / 2 - du) / stride,
                               (o.h / 2 - dv) / stride};
            float f = scores[winner] / fmaxf(1, sum[0]);
            float val = bg * (1 - (rot ? probiou(a, z) : iou(a, z, true)));
            float db[5] = {};
            if (t.g && reverseOBB) {
                probIoUGrad(a, z, db);
                for (int q = 0; q < 5; ++q) db[q] *= -bg;
            } else if (t.g) {
                for (int q = 0; q < (rot ? 5 : 4); q++)
                    db[q] = -bg * similarityGrad(a, z, q, rot);
            }
            float gx = (db[0] * cosf(a.a) + db[1] * sinf(a.a)) * .5f,
                  gy = (db[1] * cosf(a.a) - db[0] * sinf(a.a)) * .5f;
            float gr[4] = {db[2] - gx, db[3] - gy, db[2] + gx, db[3] + gy};
            for (int q = 0; q < 4; q++) {
                int off = t.at(b, q * R, j);
                float pr[16], mu = grid.prob(t, b, j, q, pr);
                if (R == 1) {
                    float delta = mu - target[q];
                    val += dfl * .25f * fabsf(delta) * stride / S;
                    if (t.g)
                        t.g[off] += mul * f * stride * (gr[q] + dfl * .25f * ((delta > 0) - (delta < 0)) / S);
                } else {
                    float r = fminf(R - 1.01f, fmaxf(0, target[q]));
                    for (int k = 0; k < R; k++) {
                        float u = fmaxf(0, 1 - fabsf(r - k));
                        val -= .25f * dfl * u * logf(fmaxf(1e-12f, pr[k]));
                        if (t.g)
                            t.g[off + k * t.hw()] +=
                                mul * f * (stride * gr[q] * pr[k] * (k - mu) + .25f * dfl * (pr[k] - u));
                    }
                }
            }
            if (rot) {
                int off = t.at(b, 4 * R + C, j);
                float r = sig(t.x[off]), der = R == 1 ? 1 : 3.14159265f * r * (1 - r);
                float angle = a.a - z.a, da = db[4] - (a.y - ay) * db[0] + (a.x - ax) * db[1];
                float agw = ag * expf(-sq(logf((z.w + 1e-9f) / (z.h + 1e-9f))) / 9);
                val += agw * sq(sinf(2 * angle));
                da += agw * 2 * sinf(4 * angle);
                if (t.g)
                    t.g[off] += mul * f * der * da;
            }
            float contribution = val * f;
            if (pose) {
                int count = 0;
                for (int k = 0; k < nk; k++)
                    count += o.pts[k * 3 + 2] > 0;
                float norm = 1 / fmaxf(1, sum[1]), fac = R == 1 ? 1 : 2;
                for (int k = 0; k < nk; k++) {
                    int off = t.at(b, 4 * R + C + k * dim, j);
                    bool vis = o.pts[k * 3 + 2] > 0;
                    if (dim == 3) {
                        int idx = off + 2 * t.hw();
                        float gain = kg * norm / nk;
                        contribution += gain * bce(t.x[idx], vis);
                        if (t.g)
                            t.g[idx] += gain * mul * (sig(t.x[idx]) - vis);
                    }
                    if (!vis)
                        continue;
                    float sigma = poseSigma(k, nk),
                          inv = 1 / (8 * sq(sigma) * o.w * o.h + 1e-6f);
                    float ex = ax + (t.x[off] * fac - (R == 1 ? 0 : .5f)) * stride - o.pts[k * 3],
                          ey =
                              ay + (t.x[off + t.hw()] * fac - (R == 1 ? 0 : .5f)) * stride - o.pts[k * 3 + 1];
                    float oks = expf(-(ex * ex + ey * ey) * inv), gain = pg * norm / count;
                    contribution += gain * (1 - oks);
                    if (t.g) {
                        t.g[off] += gain * mul * 2 * oks * inv * ex * fac * stride;
                        t.g[off + t.hw()] += gain * mul * 2 * oks * inv * ey * fac * stride;
                    }
                }
            }
            gpu::addAtomic(loss, contribution);
        });
    if (seg && M) {
        auto *maskTimer = profile ? profile->begin(TrainProfile::MaskLoss) : nullptr;
        auto proto = pred.proto;
        int H = proto.hw();
        gpu::runBlocks(M * K, GPU_LAMBDA(int idx) {
            int l = idx / 256, lane = gpu::lane(), m = l / K, j = ids[l], b = gt[m].b;
            const auto &o = gt[m];
            if (scores[l] <= 0 || gpu::rankedIndex(winners[b * A + j]) != l || o.w * o.h <= 0) return;
            auto crop = maskCrop(boxOf(o), proto.w, proto.h, S);
            if (!crop.area()) return;
            auto t = grid.loc(j);
            float f = bg * float(S) * S / H / (o.w * o.h * fmaxf(sum[1], 1));
            float total = 0, coeff[32] = {};
            for (int s = lane; s < crop.area(); s += 256) {
                int p = crop.pixel(s, proto.w);
                float v = 0;
                #pragma unroll
                for (int k = 0; k < 32; ++k)
                    v += t.x[t.at(b, 4 * R + C + k, j)] * proto.x[proto.at(b, k, p)];
                float truth = targets.truth(b, m, p, H);
                total += f * bce(v, truth);
                if (t.g) {
                    float d = f * mul * (sig(v) - truth);
                    #pragma unroll
                    for (int k = 0; k < 32; ++k) {
                        int z = proto.at(b, k, p);
                        coeff[k] += d * proto.x[z];
                        if (!one)
                            gpu::addAtomic(proto.g + z, d * t.x[t.at(b, 4 * R + C + k, j)]);
                    }
                }
            }
            GPU_SHARED float partial[8][33];
            float pad = 0;
            gpu::sumPair32(total, pad);
            if (lane % 32 == 0) partial[lane / 32][32] = total;
            if (t.g) {
                #pragma unroll
                for (int k = 0; k < 32; k += 2) {
                    gpu::sumPair32(coeff[k], coeff[k + 1]);
                    if (lane % 32 == 0) {
                        partial[lane / 32][k] = coeff[k];
                        partial[lane / 32][k + 1] = coeff[k + 1];
                    }
                }
            }
            gpu::barrier();
            // A matched anchor has a single owner. Only the prototypes are shared.
            if ((lane < 32 && t.g) || lane == 32) {
                float value = 0;
                for (int w = 0; w < 8; ++w) value += partial[w][lane];
                if (lane == 32) gpu::addAtomic(loss, value);
                else t.g[t.at(b, 4 * R + C + lane, j)] += value;
            }
        });
        if (maskTimer) maskTimer->stop.record();
    }
    if (pose && R == 1 && M) {
        RleHead head{grid, winners, ids, scores, K, factor * rleGain};
        if (deferredRle) {
            *deferredRle = head;
            return;
        }
        auto *rleTimer = profile ? profile->begin(TrainProfile::RLE) : nullptr;
        rle(head, {}, gt, nullptr, M * nk, nk, dim, loss);
        if (rleTimer) rleTimer->stop.record();
    }
}
