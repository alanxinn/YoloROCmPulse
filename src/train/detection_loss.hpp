#pragma once

inline void Loss::branch(const vector<T> &xs, const Predictions &pred, const Batch &batch, Object *gt,
                         float *masks, float *owner, float *loss, bool one, float factor) {
    int S = batch.S, B = batch.n, M = batch.gt.size(), C = data.nc, R = pred.one.empty() ? 16 : 1;
    bool rot = data.task == "obb", pose = data.task == "pose", seg = data.task == "segment";
    int A = xs[0].hw() + xs[1].hw() + xs[2].hw(), N = B * A, K = one ? 1 : 10, nk = data.nk, dim = data.dim;
    Grid grid{{xs[0], xs[1], xs[2]}, A, S, R, C, rot};
    Box *boxes = (Box *)g.tmp.alloc(size_t(N) * 5);
    run(N, GPU_LAMBDA(int i) { boxes[i] = grid.decode(i / A, i % A); });
    bool maskRank = seg && R == 1;
    int candidates = maskRank ? (one ? 21 : 30) : K;
    auto cand = g.tmp.alloc(max(1, M * candidates), true),
         overlaps = g.tmp.alloc(max(1, M * candidates), true);
    float *ids = g.tmp.alloc(max(1, M * K), true), *scores = g.tmp.alloc(max(1, M * K), true);
    // Pose level_range gate: finest/coarsest pyramid strides taken from the grid (upstream compares the anchor
    // stride to s.min()/s.max() over all levels rather than hardcoding 8/32). Integer division matches the
    // kernel's stride = S / t.w exactly.
    int wMax = max(max(xs[0].w, xs[1].w), xs[2].w), wMin = min(min(xs[0].w, xs[1].w), xs[2].w);
    float sMin = S / wMax, sMax = S / wMin;
    // Upstream TaskAlignedAssigner.widen_thin_boxes inputs: per-level strides derived from the grid (same integer
    // division as the kernel's stride = S / t.w), stride_val = the second level's stride, and reach = the DFL
    // span 2*(reg_max-1) (30 for heads without DFL, which also cut long boxes on fine levels).
    int s0 = S / xs[0].w, s1 = S / xs[1].w, s2 = S / xs[2].w, strideVal = s1, reach = R > 1 ? 2 * (R - 1) : 30;
    // Task-aligned positive selection. Decode once and rank across all pyramid levels.
    run(
        M, GPU_LAMBDA(int m) {
            const Object &o = gt[m];
            float top[30] = {}, ov[30] = {};
            int ind[30] = {};
            float side = pose && R == 1 ? sqrtf(o.w * o.h) : 0;
            // Upstream widen_thin_boxes: promote the finest stride to a coarser level when the box is long
            // relative to the DFL reach (a coarse level must not more than double a thin box, else all of its
            // centers miss the box), widen both sides up to floor = max(minStride*1.001, stride_val), and gate
            // candidates to stride >= minStride (0 when the box was not widened). The widened box is used for
            // the in-box test only; IoU/overlap keep the original box (upstream widens a copy).
            float shortSide = fminf(o.w, o.h), longSide = fmaxf(o.w, o.h);
            int minStride = s0;
            if (longSide > reach * s0 && shortSide > s1 / 3.f)
                minStride = s1;
            if (longSide > reach * s1 && shortSide > s2 / 3.f)
                minStride = s2;
            float floorSide = fmaxf(minStride * 1.001f, (float)strideVal);
            if (shortSide >= floorSide)
                minStride = 0;
            float ww = fmaxf(o.w, floorSide), hh = fmaxf(o.h, floorSide);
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
                if (fabsf(u) >= .5f * ww || fabsf(v) >= .5f * hh)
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
                    float sigmas[] = {.026f, .025f, .025f, .035f, .035f, .079f, .079f, .072f, .072f,
                                      .062f, .062f, .107f, .107f, .087f, .087f, .089f, .089f};
                    float oks = 0;
                    int vis = 0;
                    for (int k = 0; k < nk; k++)
                        if (o.pts[3 * k + 2] > 0) {
                            int off = t.at(o.b, 4 + C + k * dim, p);
                            float sigma = nk == 17 ? sigmas[k] : 1.f / nk;
                            float a = ax + stride * t.x[off] - o.pts[k * 3],
                                  b = ay + stride * t.x[off + t.hw()] - o.pts[k * 3 + 1];
                            // 0.53 area factor as in upstream tal.py PoseTaskAlignedAssigner ("as in PoseValidator",
                            // from xtcocoapi); the loss side below keeps the raw area, matching upstream KeypointLoss.
                            oks += expf(-(a * a + b * b) / (8 * sq(sigma) * (0.53f * o.w * o.h) + 1e-6f));
                            vis++;
                        }
                    if (vis)
                        overlap = oks / vis;
                }
                float prob = sig(t.x[t.at(o.b, 4 * R + o.cls, p)]),
                      metric = sqrtf(prob) * sq(overlap * overlap * overlap);
            // Upstream takes the topk of the full metric row then ANDs with the in-box mask, but out-of-box
            // metrics are 0 and eps keeps zero-metric pairs selectable, so a strict in-box filter can only
            // differ on ties (both are measure-zero in practice).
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
                    cand[idx] = ind[k];
                    overlaps[idx] = ov[k];
                }
                return;
            }
            float best = 0;
            for (int k = 0; k < K; k++)
                best = fmaxf(best, ov[k]);
            for (int k = 0; k < K; k++) {
                ids[m * K + k] = ind[k];
                scores[m * K + k] = top[k] * best / (top[0] + 1e-9f);
            }
        });
    if (maskRank && M) {
        T proto = pred.proto;
        int H = proto.hw();
        float *mi = g.tmp.alloc(2 * M * candidates, true);
        run(
            M * candidates * H, GPU_LAMBDA(int i) {
                int l = i / H, p = i % H, m = l / candidates, j = cand[l];
                if (overlaps[l] <= 0)
                    return;
                auto &o = gt[m];
                int b = o.b;
                // Upstream crop_mask boundary (utils/ops.py): keep mask pixels with col >= x1m && col < x2m
                // (strict far edge), box in mask coords, original (un-widened) GT box.
                int col = p % proto.w, row = p / proto.w;
                float x1m = (o.x - o.w * .5f) * proto.w / S, x2m = (o.x + o.w * .5f) * proto.w / S,
                      y1m = (o.y - o.h * .5f) * proto.h / S, y2m = (o.y + o.h * .5f) * proto.h / S;
                if (col < x1m || col >= x2m || row < y1m || row >= y2m)
                    return;
                auto t = grid.loc(j);
                float logit = 0;
                for (int k = 0; k < 32; k++)
                    logit += t.x[t.at(b, 4 * R + C + k, j)] * proto.x[proto.at(b, k, p)];
                float truth = owner ? float(owner[b * H + p] == m + 1) : masks[m * H + p], v = sig(logit);
                gpu::addAtomic(mi + 2 * l, v * truth);
                gpu::addAtomic(mi + 2 * l + 1, v + truth - v * truth);
            });
        run(
            M, GPU_LAMBDA(int m) {
                float top[10] = {}, ov[10] = {};
                int ind[10] = {};
                for (int k = 0; k < candidates; k++) {
                    int l = m * candidates + k, j = cand[l];
                    if (overlaps[l] <= 0)
                        continue;
                    float overlap = .5f * (overlaps[l] + mi[2 * l] / fmaxf(mi[2 * l + 1], 1e-6f));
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
                    scores[m * K + k] = top[k] * highest / (top[0] + 1e-9f);
                }
            });
    }
    float *match = g.tmp.alloc(N), *weight = g.tmp.alloc(N), *sum = g.tmp.alloc(2, true);
    run(
        N, GPU_LAMBDA(int i) {
            int b = i / A, j = i % A, ix = -1;
            float hi = 0, val = 0;
            for (int m = 0; m < M; m++)
                if (gt[m].b == b)
                    for (int k = 0; k < K; k++) {
                        int q = m * K + k;
                        if (int(ids[q]) == j && scores[q] > 0) {
                            Box a = boxes[i], z = boxOf(gt[m]);
                            float f = rot ? probiou(a, z) : iou(a, z, true);
                            if ((pose && R == 1 ? scores[q] : f) > hi) {
                                hi = pose && R == 1 ? scores[q] : f;
                                ix = m;
                                val = scores[q];
                            }
                        }
                    }
            match[i] = ix;
            weight[i] = val;
            if (ix >= 0) {
                gpu::addAtomic(sum, val);
                gpu::addAtomic(sum + 1, 1.f);
                gpu::addAtomic(loss + 1, 1.f);
            }
        });
    float ag = angleGain;
    float cls = clsGain * factor, bg = boxGain * factor, dfl = dflGain * factor, pg = poseGain * factor,
          kg = kobj * factor, mul = scale;
    reduceRows(1, N * C, loss, GPU_LAMBDA(int, int l) {
            int i = l / C, c = l % C, j = i % A, b = i / A, m = match[i];
            auto t = grid.loc(j);
            int k = t.at(b, R * 4 + c, j);
            float truth = m >= 0 && c == gt[m].cls ? weight[i] : 0;
            float f = cls / fmaxf(sum[0], 1);

            if (t.g)
                t.g[k] += f * mul * (sig(t.x[k]) - truth);
            return f * bce(t.x[k], truth);
        });
    run(
        N, GPU_LAMBDA(int i) {
            int m = match[i];
            if (m < 0)
                return;
            int b = i / A, j = i % A;
            T t = grid.loc(j);
            auto &o = gt[m];
            Box a = boxes[i], z = boxOf(o);
            float stride = S / t.w, ax = (j % t.w + .5f) * stride, ay = (j / t.w + .5f) * stride,
                  dx = ax - o.x, dy = ay - o.y;
            float du = dx * cosf(o.angle) + dy * sinf(o.angle), dv = dy * cosf(o.angle) - dx * sinf(o.angle);
            float target[4] = {(o.w / 2 + du) / stride, (o.h / 2 + dv) / stride, (o.w / 2 - du) / stride,
                               (o.h / 2 - dv) / stride};
            float f = weight[i] / fmaxf(1, sum[0]);
            float val = bg * (1 - (rot ? probiou(a, z) : iou(a, z, true)));
            float db[5] = {};
            for (int q = 0; q < (rot ? 5 : 4); q++)
                db[q] = -bg * similarityGrad(a, z, q, rot);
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
            gpu::addAtomic(loss, val * f);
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
                        gpu::addAtomic(loss, gain * bce(t.x[idx], vis));
                        if (t.g)
                            t.g[idx] += gain * mul * (sig(t.x[idx]) - vis);
                    }
                    if (!vis)
                        continue;
                    float sigmas[] = {.026f, .025f, .025f, .035f, .035f, .079f, .079f, .072f, .072f,
                                      .062f, .062f, .107f, .107f, .087f, .087f, .089f, .089f};
                    float sigma = nk == 17 ? sigmas[k] : 1.f / nk,
                          inv = 1 / (8 * sq(sigma) * o.w * o.h + 1e-6f);
                    float ex = ax + (t.x[off] * fac - (R == 1 ? 0 : .5f)) * stride - o.pts[k * 3],
                          ey =
                              ay + (t.x[off + t.hw()] * fac - (R == 1 ? 0 : .5f)) * stride - o.pts[k * 3 + 1];
                    float oks = expf(-(ex * ex + ey * ey) * inv), gain = pg * norm / count;
                    gpu::addAtomic(loss, gain * (1 - oks));
                    if (t.g) {
                        t.g[off] += gain * mul * 2 * oks * inv * ex * fac * stride;
                        t.g[off + t.hw()] += gain * mul * 2 * oks * inv * ey * fac * stride;
                    }
                }
            }
        });
    if (seg && M) {
        auto proto = pred.proto;
        int H = proto.hw();
        float gain = bg;
        run(
            M * K * H, GPU_LAMBDA(int idx) {
                int l = idx / H, p = idx % H, m = l / K, j = ids[l], b = gt[m].b;
                auto &o = gt[m];
                // o.w*o.h <= 0: numerical guard; upstream divides by marea (no clamp) and would produce inf, but
                // local labels permit zero-area boxes (data.hpp require(o.w >= 0 ...)), so contribute 0 instead.
                if (scores[l] <= 0 || match[b * A + j] != m || o.w * o.h <= 0)
                    return;
                // Upstream crop_mask boundary (utils/ops.py): keep mask pixels with col >= x1m && col < x2m
                // (strict far edge), box in mask coords, original (un-widened) GT box.
                int col = p % proto.w, row = p / proto.w;
                float x1m = (o.x - o.w * .5f) * proto.w / S, x2m = (o.x + o.w * .5f) * proto.w / S,
                      y1m = (o.y - o.h * .5f) * proto.h / S, y2m = (o.y + o.h * .5f) * proto.h / S;
                if (col < x1m || col >= x2m || row < y1m || row >= y2m)
                    return;
                T t = grid.loc(j);
                float v = 0;
                for (int k = 0; k < 32; k++)
                    v += t.x[t.at(b, 4 * R + C + k, j)] * proto.x[proto.at(b, k, p)];
                // Upstream overlap_mask GT (data/utils.py polygons2masks_overlap) when available, else the
                // per-object binary mask (overlap_mask=False semantics).
                float truth = owner ? float(owner[b * H + p] == m + 1) : masks[m * H + p];
                // Upstream: mean(in-box BCE) / marea with marea = normalized box area (no clamp), summed over
                // anchors and divided by npos, gain = hyp.box. S*S/H = S^2/proto.hw() = 16 for stride-4 proto.
                float f = gain * float(S) * S / H / (o.w * o.h * fmaxf(sum[1], 1));
                gpu::addAtomic(loss, f * bce(v, truth));
                if (t.g) {
                    float d = f * mul * (sig(v) - truth);
                    for (int k = 0; k < 32; k++) {
                        int a = t.at(b, 4 * R + C + k, j), z = proto.at(b, k, p);
                        gpu::addAtomic(t.g + a, d * proto.x[z]);
                        if (!one)
                            gpu::addAtomic(proto.g + z, d * t.x[a]);
                    }
                }
            });
    }
    if (pose && R == 1 && M)
        rle(grid, gt, match, ids, scores, M, K, nk, dim, loss, factor * rleGain);
}
