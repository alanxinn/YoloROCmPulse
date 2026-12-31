#include "model/model.hpp"
#include "platform/Platform.hpp"
#include "train/detect_tal.hpp"
#include "train/optim.hpp"

static void checkImageUpload(Device &dev) {
    Graph g(dev, 7);
    Batch b{2, 32};
    constexpr int plane = 32 * 32, bytes = plane * 3 + 1;
    b.pixels8.resize(2 * bytes);
    V expected(2 * plane * 3);
    for (int n = 0; n < 2; ++n) {
        auto src = b.pixels8.data() + n * bytes;
        src[bytes - 1] = n;
        for (int i = 0; i < plane * 3; ++i) {
            src[i] = uint8_t(i);
            int channel = n ? i % 3 : 2 - i % 3;
            expected[(n * 3 + channel) * plane + i / 3] = src[i] / 255.f;
        }
    }
    auto check = [&] {
        g.begin(true);
        T x = b.input(g);
        require(readgpu(x.x, x.size()) == expected, "uint8 normalization or channel order");
    };
    check();
    gpu::ImageStaging slot(b.pixels8.size());
    std::copy(b.pixels8.begin(), b.pixels8.end(), slot.host);
    b.staging = &slot;
    b.pixels8.clear();
    check();
}

static void checkWeightCache(Device &dev) {
    Graph g(dev, 7);
    g.cacheWeights = true;
    g.precision = 16;
    T w = g.param("test.weight", {1, 1, 1, 1}, 1);
    Optimizer opt(g, "SGD", true);
    auto output = [&] {
        g.begin(true);
        T x = g.tensor(1, 1, 4, 4, false);
        writegpu(x.x, V(16, 1));
        T y = g.raw(x, "test", 1, 1, 1, false, false);
        return readgpu(y.x, 1)[0];
    };
    float before = output();
    require(before == 1 && output() == before, "weight cache reuse");
    writegpu(w.g, V{1});
    opt.lr = .1f;
    opt.step(1);
    float after = output();
    require(after < before, "stale weights after optimizer step");
    opt.swapEMA();
    require(!g.params.at("test.weight").packedMode, "stale weights after EMA swap");
    opt.swapEMA();
    require(output() == after, "restoring cached weights");
}

// Compare forward and accumulated dX/dW against the per-image GEMM path.
static void checkBatchedConv(Device &dev, int k, int stride, int precision, bool mixed = false, bool split = false) {
    Graph g(dev, 7);
    g.precision = precision;
    if (mixed) {
        // Exactly representable operands isolate transposes, tile offsets and beta.
        auto w = g.param("conv.weight", {12, 8, k, k}, 0);
        V weights(w.size());
        for (int i = 0; i < w.size(); ++i)
            weights[i] = (i % 13 - 6) / 32.f;
        writegpu(w.x, weights);
    }
    auto evaluate = [&](bool batched, bool ampBackward, bool grouped = false, int budget = 0) {
        g.begin(true);
        g.batchedGemm = batched;
        g.conv3x3 = batched;
        g.spatial3x3 = batched;
        g.reuseWorkspace = batched;
        g.cacheWeights = batched;
        g.ampBackward = ampBackward;
        g.splitK = split && batched;
        g.groupedSplitK = grouped;
        g.splitKBudget = budget;
        T x = g.tensor(3, 8, split ? 128 : 7, split ? 128 : 9);
        V input(x.size());
        for (int i = 0; i < x.size(); ++i)
            input[i] = (i % 23 - 11) / 16.f;
        writegpu(x.x, input);
        T y = g.raw(x, "conv", 12, k, stride, false, false);
        T w = g.params.at("conv.weight").t;
        writegpu(w.g, V(w.size(), .25f));
        writegpu(x.g, V(x.size(), -.5f));
        V dy(y.size());
        for (int i = 0; i < y.size(); ++i)
            dy[i] = (i % 17 - 8) / 16.f;
        writegpu(y.g, dy);
        g.back();
        return vector<V>{readgpu(y.x, y.size()), readgpu(x.g, x.size()), readgpu(w.g, w.size())};
    };
    auto ref = evaluate(false, false);
    auto out = evaluate(true, mixed);
    if (split) {
        // Three images with 4096 spatial positions each. The dyadic inputs
        // keep the partial sums exact for 8, 2 and 1 slices per image.
        require(evaluate(true, mixed, true) == out, "grouped Split-K mismatch");
        require(evaluate(true, mixed, true, 6) == out, "budgeted Split-K mismatch");
        require(evaluate(true, mixed, true, 1) == out, "unsplit batch mismatch");
    }
    if (mixed)
        require(evaluate(false, true) == out, "mixed convolution per-image and batch disagree");
    for (size_t i = 0; i < ref.size(); ++i)
        for (size_t j = 0; j < ref[i].size(); ++j)
            require(std::abs(ref[i][j] - out[i][j]) <= 1e-4f * (1 + std::abs(ref[i][j])),
                    "batched convolution mismatch, tensor " + to_string(i));
}

static void checkParallelBN(Device &dev, bool act) {
    auto evaluate = [&](bool parallel) {
        Graph g(dev, 7);
        g.parallelBN = parallel;
        g.begin(true);
        T x = g.tensor(3, 7, 53, 55);
        V a(x.size()), dy(x.size());
        for (int i = 0; i < x.size(); ++i) {
            a[i] = std::sin(i * .031f);
            dy[i] = std::cos(i * .013f);
        }
        writegpu(x.x, a);
        auto y = g.bn(x, "test", act);
        writegpu(y.g, dy);
        g.back();
        vector<V> out{readgpu(y.x, y.size()), readgpu(x.g, x.size())};
        for (auto &[name, p] : g.params)
            out.push_back(readgpu(p.t.g ? p.t.g : p.t.x, p.t.size()));
        return out;
    };
    auto ref = evaluate(false), out = evaluate(true);
    for (size_t i = 0; i < ref.size(); ++i)
        for (size_t j = 0; j < ref[i].size(); ++j)
            require(std::abs(ref[i][j] - out[i][j]) <= 2e-4f * (1 + std::abs(ref[i][j])),
                    "parallel BN mismatch, tensor " + to_string(i));
}

template <int K> static void checkDetectTopK(Device &dev) {
    Graph g(dev, 7);
    constexpr int A = 32 * 32 + 16 * 16 + 8 * 8;
    Grid grid{{}, A, 256, 1, 1, false};
    for (int l = 0; l < 3; ++l) {
        T t = grid.levels[l] = g.tensor(2, 5, 32 >> l, 32 >> l, false);
        V logits(t.size());
        if (!l)
            logits[t.at(1, 4, 256)] = 2;
        writegpu(t.x, logits);
    }
    Object objects[] = {{1, 0, 128, 128, 256, 256}, {0, 0, 0, 0, 2, 2}};
    auto gt = reinterpret_cast<Object *>(g.tmp.alloc(sizeof(objects) / (sizeof(float))));
    gpu::uploadBytes(gt, objects, sizeof(objects));
    auto boxes = reinterpret_cast<Box *>(g.tmp.alloc(2 * A * 5));
    run(2 * A, GPU_LAMBDA(int i) { boxes[i] = boxOf(gt[i < A ? 1 : 0]); });
    auto ids = g.tmp.alloc(2 * K), scores = g.tmp.alloc(2 * K), quality = g.tmp.alloc(2 * K);
    detectTopK<K>(grid, boxes, gt, 2, ids, scores, quality);
    auto idx = readgpu(ids, 2 * K), values = readgpu(scores, 2 * K);
    for (int k = 0; k < K; ++k) {
        // The best and second-best anchors share a lane. All remaining metrics tie.
        require(idx[k] == (k ? k - 1 : 256) && values[k] > 0, "TAL tie order");
        require(k ? values[K + k] == 0 : (idx[K] == 0 && values[K] > 0), "TAL thin box");
    }
    auto ranks = reinterpret_cast<gpu::RankedIndex *>(g.tmp.alloc(4, true));
    run(512, GPU_LAMBDA(int q) { gpu::rankAtomic(ranks, q % 3 == 2 ? .75f : .25f, q); });
    run(2, GPU_LAMBDA(int i) { ids[i] = gpu::rankedIndex(ranks[i]); });
    require(readgpu(ids, 2) == V{2, -1}, "TAL conflict and empty anchor");
}

// Compare the input directional derivative with a symmetric difference.
int main() {
    try {
        Device dev(0);
        checkImageUpload(dev);
        checkWeightCache(dev);
        for (int precision : {0, 16, 17}) {
            checkBatchedConv(dev, 1, 1, precision);
            checkBatchedConv(dev, 3, 1, precision);
            checkBatchedConv(dev, 3, 2, precision);
            checkBatchedConv(dev, 3, 2, precision, precision != 0, true);
            if (precision) {
                checkBatchedConv(dev, 1, 1, precision, true);
                checkBatchedConv(dev, 3, 1, precision, true);
                checkBatchedConv(dev, 3, 2, precision, true);
            }
        }
        checkParallelBN(dev, true);
        checkParallelBN(dev, false);
        checkDetectTopK<1>(dev);
        checkDetectTopK<10>(dev);
        Architecture arch(platform::projectRoot(), "yolo11n.yaml");
        auto check = [&](Str name, auto op) {
            Graph g(dev, 7);
            Network net(g, arch, 80);
            V x(2 * 8 * 6 * 6), direction(x.size()), up;
            mt19937 rng(1024);
            uniform_real_distribution<float> uniform(-1, 1);
            for (auto &v : x)
                v = uniform(rng);
            for (auto &v : direction)
                v = uniform(rng);
            double analytic = 0;
            auto objective = [&](double delta) {
                g.begin(true);
                T a = g.tensor(2, 8, 6, 6);
                V v = x;
                for (int i = 0; i < int(x.size()); i++)
                    v[i] += delta * direction[i];
                writegpu(a.x, v);
                T y = op(g, net, a);
                if (up.empty()) {
                    up.resize(y.size());
                    for (auto &f : up)
                        f = uniform(rng);
                }
                V out = readgpu(y.x, y.size());
                if (!delta) {
                    writegpu(y.g, up);
                    g.back();
                    auto grad = readgpu(a.g, a.size());
                    analytic = inner_product(grad.begin(), grad.end(), direction.begin(), 0.0);
                }
                return inner_product(out.begin(), out.end(), up.begin(), 0.0);
            };
            objective(0);
            double e = .00025, numeric = (objective(e) - objective(-e)) / (2 * e);
            double rel = std::abs(numeric - analytic) / max({1., std::abs(numeric), std::abs(analytic)});
            cout << name << " analytic=" << analytic << " finite_difference=" << numeric << " error=" << rel
                 << endl;
            require(rel < .015, "failed " + name);
        };
        check("conv_bn_silu", [](Graph &g, Network &, T x) { return g.conv(x, "x", 12, 3, 2); });
        check("direct_conv_bn", [](Graph &g, Network &, T x) {
            g.directGrad = g.conv3x3 = true;
            return g.conv(x, "x", 12, 3, 2);
        });
        check("depthwise", [](Graph &g, Network &, T x) { return g.raw(x, "x", 8, 3, 1, true); });
        check("deconv", [](Graph &g, Network &, T x) { return g.transpose(x, "x"); });
        check("attention", [](Graph &, Network &n, T x) { return n.attention(x, "psa"); });
        check("pool_max", [](Graph &g, Network &, T x) { return g.pool(x); });
        check("pool_avg", [](Graph &g, Network &, T x) { return g.pool(x, true); });
        check("bilinear", [](Graph &g, Network &, T x) { return g.up(x, 2, true); });
        check("residual_concat",
              [](Graph &g, Network &, T x) { return g.add(x, g.cat({g.slice(x, 4, 4), g.slice(x, 0, 4)})); });
    } catch (exception &e) {
        cerr << e.what() << endl;
        return 1;
    }
}
