#pragma once
#include "geometry.hpp"
#include "profile.hpp"
#include "model/model.hpp"
struct Report {
    float value = 0;
    int positives = 0;
};
struct MaskTargets {
    const float *masks, *owner;
    float *areas;
    GPU_HD float truth(int b, int m, int p, int plane) const {
        return owner ? float(owner[b * plane + p] == m + 1) : masks[m * plane + p];
    }
};
struct RleHead {
    Grid grid;
    const gpu::RankedIndex *winners;
    const float *ids, *scores;
    int K;
    float gain;
};
struct Loss {
    Graph &g;
    Dataset &data;
    bool parallelTal = false, obbGrad = false, asyncMasks = false;
    float dlog = 1, dgrad = .5, dlam = 1;
    float angleGain = 1, rleGain = 1;
    float boxGain = 7.5f, clsGain = .5f, dflGain = 1.5f, poseGain = 12, kobj = 1, scale = 1, ratio = .8;
    float *upload(const V &v) {
        if (v.empty())
            return nullptr;
        auto t = g.tmp.alloc(v.size());
        writegpu(t, v);
        return t;
    }
    void dense(T x, float *labels, int S, float *loss, float factor);
    void semantic(T t, float *target, int S, float *loss, float factor, bool dice);
    void depthLoss(T x, float *labels, int S, float *loss);
    void branch(const vector<T> &xs, const Predictions &pred, const Batch &batch, Object *gt,
                MaskTargets targets, float *loss, bool one, float factor, TrainProfile *profile,
                RleHead *deferredRle);
    T flowLayer(T x, Str name, int out, int activation);
    void rle(RleHead many, RleHead one, Object *gt, const int *points, int count,
             int nk, int dim, float *loss);
    Report compute(Predictions &p, const Batch &batch, TrainProfile *profile = nullptr,
                   gpu::UploadStaging *gtSlot = nullptr, float *deferred = nullptr) {
        auto *timer = profile ? profile->begin(TrainProfile::LossTotal) : nullptr;
        float *loss = deferred ? deferred : g.tmp.alloc(2, true), *labels = upload(batch.dense);
        int S = batch.S;
        if (data.task == "depth")
            depthLoss(p.dense, labels, S, loss);
        else if (data.task == "semantic") {
            semantic(p.dense, labels, S, loss, 1, true);
            if (p.aux.x)
                semantic(p.aux, labels, S, loss, .4f, false);
        } else if (p.dense.x)
            dense(p.dense, labels, S, loss, 1);
        else {
            int M = batch.gt.size();
            Object *gt = nullptr;
            if (gtSlot)
                gt = reinterpret_cast<Object *>(gtSlot->waitDevice());
            else if (M) {
                gt = (Object *)g.tmp.alloc(size_t(M) * sizeof(Object) / 4);
                gpu::uploadBytes(gt, batch.gt.data(), M * sizeof(Object));
            }
            float *owner = asyncMasks && gtSlot && !batch.owner.empty()
                               ? reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(gt + M) +
                                                           batch.visiblePoints.size() * sizeof(int))
                               : upload(batch.owner);
            float *masks = owner ? nullptr : upload(batch.masks);
            MaskTargets targets{masks, owner, nullptr};
            if (M && data.task == "segment" && !p.one.empty()) {
                // The two assignment branches share full-resolution GT mask areas.
                int plane = p.proto.hw();
                targets.areas = g.tmp.alloc(M);
                gpu::runBlocks(M, GPU_LAMBDA(int i) {
                    int m = i / 256, b = gt[m].b;
                    float area = 0, pad = 0;
                    for (int p = gpu::lane(); p < plane; p += 256)
                        area += targets.truth(b, m, p, plane) > 0;
                    gpu::sumPair256(area, pad);
                    if (!gpu::lane()) targets.areas[m] = area;
                });
            }
            RleHead heads[2]{};
            bool pack = g.train && data.packPoints && !p.one.empty() && M;
            branch(p.many, p, batch, gt, targets, loss, false, p.one.empty() ? 1 : ratio, profile,
                   pack ? heads : nullptr);
            if (!p.one.empty())
                branch(p.one, p, batch, gt, targets, loss, true, 1 - ratio, profile, pack ? heads + 1 : nullptr);
            if (pack && !batch.visiblePoints.empty()) {
                auto *rleTimer = profile ? profile->begin(TrainProfile::RLE) : nullptr;
                // With async GT the index is appended to the very same staging slot.
                const int *points;
                if (gtSlot)
                    points = reinterpret_cast<const int *>(gt + M);
                else {
                    auto *buf = reinterpret_cast<int *>(g.tmp.alloc(batch.visiblePoints.size()));
                    gpu::uploadBytes(buf, batch.visiblePoints.data(), batch.visiblePoints.size() * sizeof(int));
                    points = buf;
                }
                rle(heads[0], heads[1], gt, points, int(batch.visiblePoints.size()), data.nk, data.dim, loss);
                if (rleTimer) rleTimer->stop.record();
            }
            if (p.aux.x) {
                T x = p.aux;
                float gain = scale;
                reduceRows(1, x.size(), loss, GPU_LAMBDA(int, int i) {
                        int b = i / x.hw() / x.c, c = i / x.hw() % x.c, j = i % x.hw(),
                            pos = (j / x.w * 2) * (S / 4) + j % x.w * 2;
                        float t = 0;
                        int plane = (S / 4) * (S / 4);
                        if (owner) {
                            int m = int(owner[b * plane + pos]) - 1;
                            t = m >= 0 && gt[m].cls == c;
                        } else {
                            for (int k = 0; k < M; k++)
                                if (gt[k].b == b && gt[k].cls == c)
                                    t = fmaxf(t, masks[k * plane + pos]);
                        }

                        if (x.g)
                            x.g[i] = gain * (sig(x.x[i]) - t) / x.size();
                        return bce(x.x[i], t) / x.size();
                    });
            }
        }
        if (timer)
            timer->stop.record();
        if (deferred) return {}; // Checked with the gradient norm before updating parameters.
        auto v = readgpu(loss, 2);
        if (profile)
            profile->collect();
        // Upstream detects non-finite loss via _handle_nan_recovery (trainer.py:1144); signal it
        // recoverably instead of a hard error so the trainer can retry the epoch from last.ckpt.
        if (!std::isfinite(v[0]))
            throw NonfiniteLoss("loss is not finite");
        return {v[0], int(v[1])};
    }
};

#include "dense_losses.hpp"
#include "detection_loss.hpp"
#include "rle.hpp"
