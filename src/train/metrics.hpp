#pragma once
#include "loss.hpp"
// Epoch-level reporting. Predictions are decoded on device, then ranked per class.
struct Metrics {
    Dataset &data;
    double sum = 0, count = 0, sum5 = 0; // sum5: classify top-k hits (upstream ClassifyMetrics.fitness)
    map<int, int> truth;
    map<int, vector<pair<float, int>>> matches;
    vector<double> inter, uni;
    Metrics(Dataset &d) : data(d), inter(d.nc), uni(d.nc) {}
    Str label() const {
        return data.task == "classify"   ? "top1top5avg"
               : data.task == "depth"    ? "RMSE_m"
               : data.task == "semantic" ? "mIoU"
               : data.task == "pose"     ? "OKS_mAP50-95"
               : data.task == "segment"  ? "mask_mAP50-95"
               : data.task == "obb"      ? "probIoU_mAP50-95"
                                         : "box_mAP50-95";
    }
    double score() {
        if (data.task == "depth")
            return sqrt(sum / max(1., count));
        if (data.task == "classify")
            return (sum + sum5) / (2.0 * max(1., count)); // upstream fitness = (top1 + top5) / 2
        if (data.task == "semantic") {
            double acc = 0;
            int n = 0;
            for (int c = 0; c < data.nc; c++)
                if (uni[c]) {
                    acc += inter[c] / uni[c];
                    n++;
                }
            return acc / max(1, n);
        }
        double result = 0;
        for (auto &[cls, ngt] : truth) {
            auto &v = matches[cls];
            std::stable_sort(v.begin(), v.end(), [](auto &a, auto &b) { return a.first > b.first; });
            for (int l = 0; l < 10; l++) {
                int tp = 0, total = 0;
                vector<float> prec(ngt + 1);
                for (auto &[s, mask] : v) {
                    total++;
                    if (mask & (1 << l))
                        tp++;
                    prec[tp] = max(prec[tp], float(tp) / total);
                }
                for (int j = ngt; j > 0; j--)
                    prec[j - 1] = max(prec[j - 1], prec[j]);
                for (int j = 0; j <= 100; j++)
                    result += prec[(j * ngt + 99) / 100] / 1010.;
            }
        }
        return result / max<size_t>(1, truth.size());
    }
    void update(Graph &g, const Batch &b, Predictions &p) {
        int S = b.S, C = data.nc;
        if (p.dense.x) {
            auto x = p.dense;
            if (data.task == "semantic")
                x = g.up(x, S / x.w, true, false);
            if (data.task == "depth") {
                auto calA = g.params.at("model.23.cal_a").t, calB = g.params.at("model.23.cal_b").t;
                T y = g.tensor(x.n, 1, x.h, x.w);
                run(
                    y.size(),
                    GPU_LAMBDA(int i) { y.x[i] = expf(calA.x[0] * fminf(5, fmaxf(-4, x.x[i])) + calB.x[0]); });
                x = g.up(y, S / y.w, true);
            }
            auto a = readgpu(x.x, x.size());
            for (int i = 0; i < x.n * x.hw(); i++) {
                int q = i / x.hw(), r = i % x.hw(),
                    j = x.hw() == 1 ? q
                                    : (q * S + (r / x.w * S + S / 2) / x.h) * S + (r % x.w * S + S / 2) / x.w;
                float target = b.dense[j];
                if (data.task == "depth") {
                    if (target > 0) {
                        float v = a[i];
                        sum += sq(v - target);
                        count++;
                    }
                    continue;
                }
                if (target < 0 || target >= C)
                    continue;
                int pred = 0;
                for (int c = 1; c < C; c++)
                    if (a[x.at(q, c, r)] > a[x.at(q, pred, r)])
                        pred = c;
                if (data.task == "classify") {
                    sum += pred == target;
                    // top-k membership, k = min(5, nc), ties broken by class index (upstream val.py topk order).
                    int k = min(5, C);
                    vector<pair<float, int>> s;
                    s.reserve(C);
                    for (int c = 0; c < C; c++)
                        s.push_back({a[x.at(q, c, r)], c});
                    std::stable_sort(s.begin(), s.end(), [](auto &p, auto &q) { return p.first > q.first; });
                    sum5 += any_of(s.begin(), s.begin() + k, [&](auto &p) { return p.second == int(target); });
                    count++;
                } else {
                    uni[int(target)]++;
                    if (pred == target)
                        inter[pred]++;
                    else
                        uni[pred]++;
                }
            }
            return;
        }
        auto &xs = p.one.empty() ? p.many : p.one;
        bool rot = data.task == "obb", pose = data.task == "pose", seg = data.task == "segment";
        int A = xs[0].hw() + xs[1].hw() + xs[2].hw(), R = p.one.empty() ? 16 : 1;
        Grid grid{{xs[0], xs[1], xs[2]}, A, S, R, C, rot};
        float *res = g.tmp.alloc(b.n * A * 7);
        run(
            b.n * A, GPU_LAMBDA(int i) {
                int q = i / A, j = i % A;
                Box y = grid.decode(q, j);
                T t = grid.loc(j);
                float best = -INFINITY;
                int cls = 0;
                for (int c = 0; c < C; c++) {
                    float u = t.x[t.at(q, 4 * R + c, j)];
                    if (u > best) {
                        best = u;
                        cls = c;
                    }
                }
                float *v = res + i * 7;
                v[0] = y.x;
                v[1] = y.y;
                v[2] = y.w;
                v[3] = y.h;
                v[4] = y.a;
                v[5] = sig(best);
                v[6] = cls;
            });
        V det = readgpu(res, b.n * A * 7), proto;
        vector<V> extras;
        if (seg || pose)
            for (auto t : xs)
                extras.push_back(readgpu(t.x, t.size()));
        if (seg)
            proto = readgpu(p.proto.x, p.proto.size());
        for (auto &o : b.gt)
            truth[o.cls]++;
        vector<int> used(b.gt.size());
        for (int q = 0; q < b.n; q++) {
            struct Pred {
                float conf;
                int cls, j;
                Box box;
            };
            vector<Pred> cand, kept;
            for (int j = 0; j < A; j++) {
                auto *v = det.data() + (q * A + j) * 7;
                if (v[5] >= .001f)
                    cand.push_back({v[5], int(v[6]), j, {v[0], v[1], v[2], v[3], v[4]}});
            }
            std::sort(cand.begin(), cand.end(), [](auto &a, auto &b) { return a.conf > b.conf; });
            for (auto &d : cand) {
                if (kept.size() >= 300)
                    break;
                if (R != 1 && std::any_of(kept.begin(), kept.end(), [&](auto &k) {
                        return k.cls == d.cls && (rot ? probiou(k.box, d.box) : iou(k.box, d.box)) > .7f;
                    }))
                    continue;
                kept.push_back(d);
                int mask = 0;
                vector<float> scores(b.gt.size(), -1);
                int j = d.j, level = 0;
                while (j >= xs[level].hw()) {
                    j -= xs[level].hw();
                    level++;
                }
                T t = xs[level];
                int stride = S / t.w;
                // Full-image pred mask for this candidate: proto row x coefficients, binarized >0 with NO sigmoid,
                // matching upstream process_mask's gt_(0.0) (ops.py). Expanded lazily once per candidate (only when a
                // same-class GT exists) and reused across GTs. Upstream mask_iou compares crop_mask(pred) against the
                // FULL-image GT (ops.py segment/val.py): crop_mask zeros pred pixels outside the predicted box, while
                // GT masks are never cropped. We reproduce that exactly by gating the intersection to in-box pixels
                // but keeping the union over the whole proto grid, so out-of-box GT pixels count as false negatives.
                vector<unsigned char> pm;
                for (int m = 0; m < int(b.gt.size()); m++) {
                    auto &o = b.gt[m];
                    if (o.b != q || o.cls != d.cls)
                        continue;
                    float overlap = rot ? probiou(d.box, boxOf(o)) : iou(d.box, boxOf(o));
                    if (pose) {
                        float v = 0;
                        int n = 0;
                        float sigmas[] = {.026f, .025f, .025f, .035f, .035f, .079f, .079f, .072f, .072f,
                                          .062f, .062f, .107f, .107f, .087f, .087f, .089f, .089f};
                        for (int k = 0; k < data.nk; k++)
                            if (o.pts[3 * k + 2] > 0) {
                                int off = t.at(q, 4 * R + C + k * data.dim, j);
                                float s = data.nk == 17 ? sigmas[k] : 1.f / data.nk;
                                float u = extras[level][off], w = extras[level][off + t.hw()];
                                float ex = (j % t.w + (R == 1 ? u + .5f : 2 * u)) * stride - o.pts[k * 3],
                                      ey = (j / t.w + (R == 1 ? w + .5f : 2 * w)) * stride - o.pts[k * 3 + 1];
                                // 0.53 area factor as in upstream pose val.py (xtcocoapi), so OKS matches PoseValidator.
                                v += expf(-(ex * ex + ey * ey) / (8 * s * s * (0.53f * o.w * o.h) + 1e-8f));
                                n++;
                            }
                        overlap = v / max(n, 1);
                    }
                    if (seg) {
                        T a = p.proto;
                        if (pm.empty()) {
                            pm.resize(a.hw());
                            for (int r = 0; r < a.hw(); r++) {
                                float v = 0;
                                for (int k = 0; k < 32; k++)
                                    v += proto[a.at(q, k, r)] * extras[level][t.at(q, 4 * R + C + k, j)];
                                pm[r] = v > 0;
                            }
                        }
                        int in = 0, un = 0;
                        float xl = d.box.x - d.box.w / 2, xr = d.box.x + d.box.w / 2;
                        float yt = d.box.y - d.box.h / 2, yb = d.box.y + d.box.h / 2;
                        for (int r = 0; r < a.hw(); r++) {
                            bool truth = b.masks[m * a.hw() + r] > 0, pred = pm[r] != 0;
                            // Intersection only where pred is inside the predicted box (crop_mask on pred);
                            // union over the full grid so out-of-box GT counts as FN, matching upstream.
                            float cx = 4 * (r % a.w) + 2, cy = 4 * (r / a.w) + 2;
                            bool inside = cx >= xl && cx <= xr && cy >= yt && cy <= yb;
                            in += truth && pred && inside;
                            un += truth || pred;
                        }
                        overlap = float(in) / max(un, 1);
                    }
                    scores[m] = overlap;
                }
                for (int k = 0; k < 10; k++) {
                    int best = -1;
                    for (int m = 0; m < int(scores.size()); m++)
                        if (!(used[m] & (1 << k)) && scores[m] >= .5f + .05f * k &&
                            (best < 0 || scores[m] > scores[best]))
                            best = m;
                    if (best >= 0) {
                        used[best] |= 1 << k;
                        mask |= 1 << k;
                    }
                }
                matches[d.cls].emplace_back(d.conf, mask);
            }
        }
    }
};
