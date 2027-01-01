#include "model/model.hpp"
#include "common/cli.hpp"
#include "platform/Platform.hpp"
#include "train/detect_tal.hpp"
#include "train/optim.hpp"
#include <limits>

static void checkTrainingDefaults() {
    auto resolve = [](Str id, int side, int precision, vector<Str> extra = {}, int batch = 8,
                      Str gpuName = "AMD Radeon PRO W7900D", Str gpuArch = "gfx1100") {
        Architecture arch(platform::projectRoot(), id + ".yaml");
        vector<Str> argv{"yolo", arch.task, "train"};
        argv.insert(argv.end(), extra.begin(), extra.end());
        Args args(argv);
        args.applyKernelDefaults(arch, side, batch, precision, gpuName, gpuArch);
        return args;
    };
    auto generic = [](const Args &a) {
        return !a.flag("batch_attention") && !a.flag("compact_c3k2") && !a.flag("packed_rle") &&
               a.integer("obb_tiles_mib", 0) == 0 && a.integer("loader_workers", -1) == 8 &&
               a.integer("split_k_budget", -1) == (a.flag("amp_backward") ? 64 : 0);
    };
    for (Str base : {"yolov8n", "yolo11n", "yolo26n"}) {
        for (Str suffix : {"", "-seg", "-pose", "-obb"}) {
            auto id = base + suffix;
            auto standard = resolve(id, 640, 16);
            require(standard.flag("parallel_tal"), id + " missing parallel TAL");
            require(generic(resolve(id, 640, 16, {"nano_defaults=False"})), id + " baseline override");
            require(generic(resolve(id, 640, 16, {}, 16)), id + " untested batch size");
            require(generic(resolve(id, 640, 16, {}, 8, "AMD Radeon PRO W7900")), id + " untested GPU");
            require(generic(resolve(id, 640, 16, {}, 8, "AMD Radeon PRO W7900D", "gfx1101")), id + " untested arch");
#ifdef YOLO_GFX1100_WMMA
            for (auto key : {"wave_forward", "amp_backward", "wave_dw", "wave_dx", "padded3x3",
                             "wave_stride2", "transpose_dx", "small_dx", "direct_dx3x3",
                             "async_gt", "defer_loss", "wave_bn", "fused_bn"})
                require(standard.flag(key), id + " disabled fast default: " + key);
            bool attention = base == "yolo26n" || (base == "yolo11n" && suffix != "-obb");
            require(standard.flag("batch_attention") == attention &&
                    standard.flag("compact_c3k2") == (id == "yolo11n" || id == "yolo11n-seg") &&
                    standard.flag("packed_rle") == (id == "yolo26n-pose") &&
                    standard.integer("loader_workers", -1) == (id == "yolo26n" ? 4 : 8) &&
                    standard.integer("obb_tiles_mib", 0) == (suffix == "-obb" ? 1024 : 0) &&
                    standard.integer("split_k_budget", 0) == (id == "yolo11n-pose" ? 128 : 64),
                    id + " incorrect Nano defaults");
#else
            require(!standard.flag("wave_forward") && !standard.flag("amp_backward") && generic(standard),
                    "non-WMMA defaults");
#endif
        }
    }
    for (auto a : {resolve("yolov8n", 640, 0), resolve("yolov8n", 640, 17), resolve("yolov8n", 512, 16),
                   resolve("yolo11n", 640, 0), resolve("yolo26n", 640, 17), resolve("yolo11n", 512, 16),
                   resolve("yolo26n-pose", 640, 16, {"amp_backward=False"}),
                   resolve("yolo11n-cls", 640, 16), resolve("yolo26n-pose", 640, 16, {"miopen_conv=True"}),
                   resolve("yolo11n-seg", 640, 16, {"wave_dx=False"}), resolve("yolo26n-obb", 640, 17),
                   resolve("yolov8s", 640, 16), resolve("yolov8n", 640, 16, {"amp_backward=False"}),
                   resolve("yolov8n", 640, 16, {"wave_forward=False"}),
                   resolve("yolov8n", 640, 16, {"batched_gemm=False"})})
        require(!a.flag("amp_backward") && !a.flag("padded3x3") && !a.flag("wave_dx") && generic(a),
                "unsafe AMP default");
    auto detector = resolve("yolo26n", 640, 16, {"loader_workers=0", "batch_attention=False"});
    require(detector.integer("loader_workers", -1) == 0 && !detector.flag("batch_attention") &&
            !resolve("yolo11n-seg", 640, 16, {"compact_c3k2=False"}).flag("compact_c3k2") &&
            !resolve("yolo26n-pose", 640, 16, {"packed_rle=False"}).flag("packed_rle") &&
            resolve("yolo11n-pose", 640, 16, {"split_k_budget=0"}).integer("split_k_budget", -1) == 0 &&
            resolve("yolov8n-obb", 640, 16, {"obb_tiles_mib=0"}).integer("obb_tiles_mib", -1) == 0,
            "explicit values must override Nano defaults");
    require(resolve("yolo11n", 640, 16, {"nano_defaults=False", "batch_attention=True"}).flag("batch_attention"),
            "manual options must still work with Nano defaults off");
    auto custom = resolve("yolov8n", 640, 16, {"wave_bn=False", "split_k_budget=17", "direct_dx3x3=False"});
    require(!custom.flag("wave_stride2") && !custom.flag("fused_bn") &&
            custom.integer("split_k_budget", 0) == 17, "ignored explicit options");
    Args val({"yolo", "val"});
    require(!val.flag("wave_forward") && !val.flag("val_prefetch"), "standalone validation defaults");
}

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
    gpu::UploadStaging slot(b.pixels8.size());
    std::copy(b.pixels8.begin(), b.pixels8.end(), slot.host);
    b.staging = &slot;
    b.pixels8.clear();
    for (int pass = 0; pass < 16; ++pass) {
        slot.waitHost();
        slot.host[0] = uint8_t(17 * pass);
        expected[2 * plane] = slot.host[0] / 255.f;
        check();
    }
}

static void checkAnnotationUploads(Device &dev) {
    Graph g(dev, 7);
    AnnotationUploads uploads;
    Batch batch{1, 32};
    require(!uploads.submit(batch, 0), "empty GT upload");
    float *results = g.tmp.alloc(8);
    for (int i = 0; i < 8; ++i) {
        // Reuse both slots, including a capacity increase, without any
        // intermediate device-to-host copy to serialize the two streams.
        batch.gt.resize(i == 4 ? 513 : 3);
        batch.gt.back().x = float(i + 1);
        batch.gt.back().pts[5] = 1;
        batch.indexVisiblePoints(2);
        batch.owner = V(64, float(i));
        auto *slot = uploads.submit(batch, i, true);
        auto *objects = reinterpret_cast<Object *>(slot->waitDevice());
        int last = int(batch.gt.size()) - 1;
        int visible = int(batch.visiblePoints.size());
        run(1, GPU_LAMBDA(int) {
            auto *points = reinterpret_cast<const int *>(objects + last + 1);
            auto *owner = reinterpret_cast<const float *>(points + visible);
            results[i] = points[visible - 1] == 2 * last + 1 && owner[63] == i ? objects[last].x : -1;
        });
        slot->finishUse();
    }
    require(readgpu(results, 8) == V{1, 2, 3, 4, 5, 6, 7, 8}, "stale async GT");
}

static void checkLossScaler() {
    require(LossScaler(16, true, "detect").value == 16384 &&
            LossScaler(16, true, "segment").value == 16384 &&
            LossScaler(16, true, "pose").value == 8192 &&
            LossScaler(16, true, "obb").value == 65536 &&
            LossScaler(16, false, "detect").value == 65536, "FP16 loss scale defaults");
    for (int precision : {0, 17}) {
        LossScaler scaler(precision, true, "detect");
        scaler.restore(65536, 19);
        require(scaler.value == 1 && scaler.finiteSteps == 0, "scale leaked across precision change");
    }
    LossScaler scaler(16, true, "segment");
    scaler.restore(65536, 0);
    require(scaler.value == 16384, "unsafe legacy scale on resume");
    scaler.restore(8192, LossScaler::growthInterval - 1);
    scaler.backoff();
    require(scaler.value == 4096 && !scaler.finiteSteps, "overflow did not reset growth");
    for (int i = 1; i < LossScaler::growthInterval; ++i) scaler.success();
    require(scaler.value == 4096, "premature scale growth after overflow");
    LossScaler resumed(16, true, "segment");
    resumed.restore(scaler.value, scaler.finiteSteps);
    resumed.success();
    require(resumed.value == 8192 && !resumed.finiteSteps, "scale growth lost at resume");
    for (int i = 0; i < 2 * LossScaler::growthInterval; ++i) resumed.success();
    require(resumed.value == 16384, "scale grew past FP16 backward limit");
}

static void checkStepReports(Device &dev) {
    Graph g(dev, 7);
    auto weight = g.param("weight", {1}, 1);
    Optimizer opt(g, "SGD", false);
    double loss = 0;
    int positives = 0;
    StepReports reports{g.persistent.alloc(1 + 2 * StepReports::limit, true), loss, positives};
    writegpu(reports.append(8), V{2, 3});
    g.begin(true);
    writegpu(reports.append(3), V{1, 4});
    writegpu(weight.g, V{2});
    require(opt.step(2, &reports) == 1 && loss == 19 && positives == 7 && reports.count == 0,
            "deferred loss weighting or norm");
    auto before = readgpu(weight.x, 1);
    auto momentum = readgpu(g.params.at("weight").m, 1);
    opt.scale = 16384;
    writegpu(reports.append(8), V{2, 3});
    writegpu(reports.append(3), V{1, 4});
    writegpu(weight.g, V{std::numeric_limits<float>::infinity()});
    require(opt.step(2, &reports) < 0 && reports.count == 0 && opt.steps == 1 &&
            readgpu(weight.g, 1)[0] == 0 && readgpu(weight.x, 1) == before &&
            readgpu(g.params.at("weight").m, 1) == momentum, "overflow mutated optimizer or left stale gradients");
    // Rewind the two microbatches and retry them at half the scale.
    loss = 19;
    positives = 7;
    opt.scale /= 2;
    writegpu(reports.append(8), V{2, 3});
    writegpu(reports.append(3), V{1, 4});
    writegpu(weight.g, V{2 * opt.scale});
    require(opt.step(2, &reports) == 1 && opt.steps == 2 && loss == 38 && positives == 14,
            "invalid optimizer update after gradient overflow");
    before = readgpu(weight.x, 1);
    writegpu(reports.append(2), V{std::numeric_limits<float>::quiet_NaN(), 0});
    writegpu(reports.append(2), V{1, 1});
    writegpu(weight.g, V{4});
    bool rejected = false;
    try {
        opt.step(2, &reports);
    } catch (const NonfiniteLoss &) {
        rejected = true;
    }
    require(rejected && opt.steps == 2 && readgpu(weight.x, 1) == before, "update after invalid loss");
}

static void checkWaveForward(Device &dev) {
#ifdef YOLO_GFX1100_WMMA
    for (auto [m, n] : {pair{16, 112}, {16, 96}, {32, 96}, {64, 400}, {64, 4160}, {80, 96}, {80, 4160}, {128, 96}}) {
        Graph g(dev, 7);
        constexpr int batch = 3;
        int k = n == 112 ? 27 : 144;
        V w(m * k), x(batch * k * n);
        for (int i = 0; i < int(w.size()); ++i) w[i] = (i % 19 - 9) / 16.f;
        for (int i = 0; i < int(x.size()); ++i) x[i] = (i % 23 - 11) / 32.f;
        auto a = g.tmp.alloc(w.size()), b = g.tmp.alloc(x.size()), y = g.tmp.alloc(batch * m * n);
        writegpu(a, w);
        writegpu(b, x);
        auto aw = gpu::pack(g.tmp, a, int(w.size()), 16), bx = gpu::pack(g.tmp, b, int(x.size()), 16);
        gpu::mixedGemm(dev, 16, aw, bx, y, m, n, k, batch);
        auto expected = readgpu(y, batch * m * n);
        gpu::zeroAsync(y, batch * m * n);
        require(gpu::tryWaveProduct(aw, bx, y, m, n, k, batch), "missing WMMA kernel");
        auto actual = readgpu(y, batch * m * n);
        float maxError = 0;
        for (int i = 0; i < batch * m * n; ++i) {
            float err = std::abs(expected[i] - actual[i]);
            require(err <= 2e-6f, "wave forward mismatch at " + to_string(i));
            maxError = max(maxError, err);
        }
        cout << "WMMA m=" << m << " n=" << n << " max_error=" << maxError << endl;
        require(!gpu::tryWaveProduct(aw, bx, y, m, n, k - 1, batch), "unaligned WMMA dispatch");
    }
#endif
}

static void checkWaveBackward(Device &dev) {
#ifdef YOLO_GFX1100_WMMA
    Graph g(dev, 7);
    for (auto [co, k] : {pair{16, 27}, {16, 64}, {32, 64}, {64, 64}, {32, 144}, {80, 128}, {80, 144}}) {
        for (int parts : {1, 4}) {
            int n = 192, batch = parts == 1 ? 1 : 3;
            g.begin(true);
            auto packed = [&](int size, int period) {
                V values(size);
                for (int i = 0; i < size; ++i) values[i] = (i % period - period / 2) / 32.f;
                auto x = g.tmp.alloc(size);
                writegpu(x, values);
                return gpu::pack(g.tmp, x, size, 16);
            };
            auto dy = packed(batch * co * n, 17);
            auto x = packed(batch * k * n, 23);
            auto w = packed(co * k, 19);
            bool add = parts == 1;
            int dwSize = batch * parts * co * k, dxSize = batch * k * n;
            auto compare = [&](int size, auto baseline, auto candidate) {
                auto dst = g.tmp.alloc(size);
                V initial(size, .25f);
                writegpu(dst, initial);
                baseline(dst);
                auto ref = readgpu(dst, size);
                writegpu(dst, initial);
                require(candidate(dst), "WMMA backward fallback");
                auto out = readgpu(dst, size);
                for (int i = 0; i < size; ++i)
                    require(std::abs(out[i] - ref[i]) <= 3e-6f, "WMMA backward mismatch at " + to_string(i));
            };
            compare(dwSize, [&](float *out) {
                if (parts == 1)
                    gpu::mixedGemm(dev, 16, dy, x, out, co, k, n, batch, false, false, true, 1);
                else
                    for (int i = 0; i < batch; ++i)
                        gpu::splitWeightGrad(dev, 16, dy + i * co * n, x + i * k * n,
                                             out + i * parts * co * k, co, k, n, parts);
            }, [&](float *out) {
                return gpu::tryWaveProduct<gpu::WaveOp::WeightGrad>(dy, x, out, co, k, n, batch, parts, add);
            });
            if (k == 27) continue;
            compare(dxSize, [&](float *out) {
                gpu::mixedGemm(dev, 16, w, dy, out, k, n, co, batch, true, true, false, add ? 1 : 0);
            }, [&](float *out) {
                return gpu::tryWaveProduct<gpu::WaveOp::InputGrad>(w, dy, out, k, n, co, batch, 1, add);
            });
        }
    }
#endif
}

static void checkDirectDx(Device &dev, int ci, bool mixed = false, int stride = 1, bool small = false) {
    Graph g(dev, 7);
    g.batchedGemm = g.spatial3x3 = g.splitK = true;
    g.precision = mixed ? 16 : 0;
    g.ampBackward = g.waveDx = g.waveStride2 = mixed;
    g.conv3x3 = true;
    int co = stride == 2 ? 2 * ci : small ? ci : 16;
    g.smallDx = small;
    auto w = g.param("dx.weight", {co, ci, 3, 3}, 0);
    V weights(w.size());
    for (int i = 0; i < w.size(); ++i)
        weights[i] = (i % 23 - 11) / 32.f;
    writegpu(w.x, weights);
    auto evaluate = [&](bool direct) {
        g.begin(true);
        g.zero();
        g.directDx3x3 = direct;
        // Odd edges exercise both halo padding and partial 16x8 output tiles.
        auto x = small ? g.tensor(2, ci, 40, 40) : g.tensor(2, ci, 65 * stride, mixed ? 80 * stride : 67);
        gpu::zeroAsync(x.x, x.size());
        writegpu(x.g, V(x.size(), .25f));
        auto y = g.raw(x, "dx", co, 3, stride, false, false);
        V grad(y.size());
        for (int i = 0; i < y.size(); ++i)
            grad[i] = (i % 13 - 6) / 16.f;
        writegpu(y.g, grad);
        g.back();
        return readgpu(x.g, x.size());
    };
    auto reference = evaluate(false);
    auto candidate = evaluate(true);
    float maxError = 0;
    for (size_t i = 0; i < candidate.size(); ++i) {
        float err = std::abs(candidate[i] - reference[i]);
        require(err <= (mixed ? 3e-6f : 0.f), "direct dx ci=" + to_string(ci) + " at " + to_string(i) +
                " expected=" + to_string(reference[i]) + " actual=" + to_string(candidate[i]));
        maxError = max(maxError, err);
    }
    if (mixed) cout << "WMMA direct dx ci=" << ci << " max_error=" << maxError << endl;
}

#ifdef YOLO_GFX1100_WMMA
static void checkPadded3x3(Device &dev) {
    Graph g(dev, 7);
    g.precision = 16;
    g.waveForward = g.waveDw = g.waveDx = g.ampBackward = true;
    g.batchedGemm = g.splitK = g.spatial3x3 = g.directDx3x3 = true;
    for (auto [ci, co] : {pair{16, 16}, {32, 32}, {64, 64}, {64, 80}, {80, 80}}) {
        int b = ci == 16 ? 1 : 2;
        g.splitK = b > 1;
        Str key = "pad" + to_string(ci) + "_" + to_string(co);
        auto w = g.param(key + ".weight", {co, ci, 3, 3}, 0);
        auto fill = [&](float *dst, int count, int period) {
            V v(count);
            for (int i = 0; i < count; ++i) v[i] = (i % period - period / 2) / 128.f;
            writegpu(dst, v);
        };
        fill(w.x, w.size(), 17);
        auto evaluate = [&](bool padded) {
            g.begin(true);
            g.zero();
            g.padded3x3 = padded;
            auto x = g.tensor(b, ci, 65, 80);
            fill(x.x, x.size(), 31);
            fill(w.g, w.size(), 7);
            auto y = g.raw(x, key, co, 3, 1, false, false);
            fill(y.g, y.size(), 13);
            g.back();
            return vector<V>{readgpu(y.x, y.size()), readgpu(w.g, w.size())};
        };
        auto ref = evaluate(false), result = evaluate(true);
        for (int j = 0; j < 2; ++j)
            for (size_t i = 0; i < ref[j].size(); ++i)
                require(std::abs(ref[j][i] - result[j][i]) < 3e-5f,
                        "padded " + key + " tensor " + to_string(j) + " element " + to_string(i));
    }
}
#endif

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

static void checkParallelBN(Device &dev, bool act, int width = 55) {
    auto evaluate = [&](bool parallel, bool wave, bool fused = false) {
        Graph g(dev, 7);
        g.parallelBN = parallel;
        g.waveBN = wave;
        g.fusedBN = fused;
        g.begin(true);
        T x = g.tensor(3, 7, 53, width);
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
        g.zero();
        g.begin(true, false, true);
        x = g.tensor(3, 7, 53, width);
        writegpu(x.x, a);
        y = g.bn(x, "test", act);
        writegpu(y.g, dy);
        g.back();
        require(readgpu(y.x, y.size()) == out[0] && readgpu(x.g, x.size()) == out[1],
                "BN replay changed activations or gradients");
        size_t j = 2;
        for (auto &[name, p] : g.params)
            require(readgpu(p.t.g ? p.t.g : p.t.x, p.t.size()) == out[j++],
                    "BN replay changed " + name);
        return out;
    };
    require(evaluate(true, true) == evaluate(true, true, true), "fused BN mismatch");
    auto ref = evaluate(false, false);
    for (auto [parallel, wave] : {pair{true, false}, pair{false, true}, pair{true, true}}) {
        auto out = evaluate(parallel, wave);
        for (size_t i = 0; i < ref.size(); ++i)
            for (size_t j = 0; j < ref[i].size(); ++j)
                require(std::abs(ref[i][j] - out[i][j]) <= 2e-4f * (1 + std::abs(ref[i][j])),
                        "parallel BN mismatch, tensor " + to_string(i));
    }
}

static void checkDFLDecode() {
    V logits(64 * 6);
    for (int i = 0; i < int(logits.size()); ++i) logits[i] = (i * 13 % 71) - 23.f;
    T t{logits.data(), nullptr, 1, 64, 2, 3};
    Grid grid{{}, 6, 24, 16, 1, false};
    for (int p = 0; p < t.hw(); ++p)
        for (int side = 0; side < 4; ++side) {
            float pr[16];
            float reference = grid.prob(t, 0, p, side, pr);
            require(std::abs(grid.prob(t, 0, p, side) - reference) < 1e-5f, "DFL expectation mismatch");
        }
}

static void checkObbGrad() {
    Box target{10, 16, 28, 12, .25f};
    for (Box a : {Box{12, 18, 24, 19, -.43f}, Box{8, 15, 13, 13, 1.12f},
                  Box{14, 13, 0, 7, 0}, Box{8, 13, 2, 60, .34f}}) {
        float grad[5];
        probIoUGrad(a, target, grad);
        for (int i = 0; i < 5; ++i) {
            float ref = similarityGrad(a, target, i, true);
            require(std::abs(grad[i] - ref) <= 2e-4f * (1 + std::abs(ref)), "OBB gradient mismatch");
        }
    }
}

static void checkBatchAttention(Device &dev) {
    Graph g(dev, 7);
    Architecture arch(platform::projectRoot(), "yolo11n.yaml");
    Network net(g, arch, 80);
    auto evaluate = [&](bool fast, int tile) {
        g.begin(true);
        g.zero();
        g.batchAttention = fast;
        g.attentionTile = tile;
        // Two heads, two images, a partial subgroup and an uneven final tile.
        T x = g.tensor(2, 128, 5, 7);
        V input(x.size()), upstream(x.size());
        for (int i = 0; i < x.size(); ++i) {
            input[i] = sinf(i * .031f);
            upstream[i] = cosf(i * .077f) / 32;
        }
        writegpu(x.x, input);
        T y = net.attention(x, "attn");
        writegpu(y.g, upstream);
        g.back();
        vector<V> result{readgpu(y.x, y.size()), readgpu(x.g, x.size())};
        for (const auto &[name, p] : g.params)
            if (p.t.g) result.push_back(readgpu(p.t.g, p.t.size()));
        return result;
    };
    auto ref = evaluate(false, 0);
    for (int tile : {0, 16, 64}) {
        auto got = evaluate(true, tile);
        require(got.size() == ref.size(), "attention parameter count");
        for (size_t i = 0; i < got.size(); ++i) {
            require(got[i].size() == ref[i].size(), "attention result shape");
            for (size_t j = 0; j < got[i].size(); ++j)
                require(std::abs(got[i][j] - ref[i][j]) < 1e-3f * (1 + std::abs(ref[i][j])),
                        "batched attention mismatch");
        }
    }
}

static void checkMaskCrop() {
    constexpr int w = 17, h = 11, size = 64;
    for (Box box : {Box{32, 32, 64, 64, 0}, Box{13.5f, 15.25f, 37, 9.5f, 0},
                    Box{60, 67, 40, 17, 0}, Box{-10, 2, 3, 1, 0}, Box{6, 0, 0, 10, 0}}) {
        auto crop = maskCrop(box, w, h, size);
        int seen = 0;
        for (int p = 0; p < w * h; ++p)
            if (inMaskBox(box, p, w, h, size)) {
                require(seen < crop.area() && crop.pixel(seen, w) == p, "mask pixel order");
                ++seen;
            }
        require(seen == crop.area(), "mask area");
    }
}

static void checkTaskTopK(Device &dev) {
    Graph g(dev, 7);
    constexpr int A = 64 + 16 + 4;
    Grid grid{{}, A, 64, 1, 1, false};
    for (int l = 0; l < 3; ++l) {
        T t = grid.levels[l] = g.tensor(1, 8, 8 >> l, 8 >> l, false);
        writegpu(t.x, V(t.size()));
    }
    auto gt = reinterpret_cast<Object *>(g.tmp.alloc(sizeof(Object) / sizeof(float)));
    auto boxes = reinterpret_cast<Box *>(g.tmp.alloc(A * 5));
    auto ids = g.tmp.alloc(30), scores = g.tmp.alloc(30), quality = g.tmp.alloc(30);
    auto upload = [&](Object o, bool disjoint) {
        gpu::uploadBytes(gt, &o, sizeof(o));
        run(A, GPU_LAMBDA(int i) { boxes[i] = disjoint ? Box{200, 200, 1, 1, 0} : boxOf(gt[0]); });
    };
    upload({0, 0, 32, 32, 64, 64}, true);
    detectTopK<30, TalMode::Mask>(grid, boxes, gt, 1, ids, nullptr, quality);
    auto order = readgpu(ids, 30);
    for (int i = 0; i < 30; ++i) require(order[i] == i, "zero-IoU mask tie");
    detectTopK<10>(grid, boxes, gt, 1, ids, scores, quality);
    require(readgpu(scores, 10) == V(10), "no positive box candidates");
    upload({0, 0, 0, 0, 2, 2}, true);
    detectTopK<21, TalMode::Mask>(grid, boxes, gt, 1, ids, nullptr, quality);
    require(readgpu(ids, 3) == V{0, -1, -1}, "unused mask candidates");

    grid.rot = true;
    upload({0, 0, 12, 12, 16, 16}, false);
    detectTopK<1, TalMode::Rotated>(grid, boxes, gt, 1, ids, scores, quality);
    require(readgpu(ids, 1)[0] == 0 && readgpu(scores, 1)[0] > 0, "inclusive OBB boundary");
    upload({0, 0, 20, 20, 48, 16, .78539816f}, false);
    detectTopK<1, TalMode::Rotated>(grid, boxes, gt, 1, ids, scores, quality);
    require(readgpu(ids, 1)[0] == 0 && readgpu(scores, 1)[0] > 0, "rotated candidate bounds");

    grid.rot = false;
    Object pose{0, 0, 12, 12, 16, 16};
    pose.pts[0] = pose.pts[1] = 12;
    pose.pts[2] = 1;
    upload(pose, true);
    detectTopK<10, TalMode::Pose>(grid, boxes, gt, 1, ids, scores, quality, 1, 3);
    require(readgpu(ids, 1)[0] == 9 && readgpu(quality, 2) == V{1, 0}, "pose OKS and level gate");
    pose.pts[2] = 0;
    upload(pose, false);
    detectTopK<1, TalMode::Pose>(grid, boxes, gt, 1, ids, scores, quality, 1, 3);
    require(readgpu(ids, 1)[0] == 9 && readgpu(scores, 1)[0] > 0, "pose box fallback");

    // With no eligible center the pose level gate must not remove candidates.
    // The long side restricts the gate to stride 32, whose centers miss x=32.
    // Widening to 16.016 admits x=24 at stride 16 when the gate falls back.
    Object thin{0, 0, 32, 16, 9, 4608};
    upload(thin, false);
    detectTopK<1, TalMode::Pose>(grid, boxes, gt, 1, ids, scores, quality, 1, 3);
    require(readgpu(ids, 1)[0] == 65 && readgpu(scores, 1)[0] > 0, "empty pose gate fallback");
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

// Compare outputs and accumulated gradients on a rectangular feature map.
// The reference pass also creates parameters in their original order.
static void checkFeatureReuse(Device &dev, int precision, bool mixed, bool c3k2 = false) {
    Graph g(dev, 7);
    Architecture arch(platform::projectRoot(), c3k2 ? "yolo11n.yaml" : "yolov8n.yaml");
    Network net(g, arch, 24);
    g.precision = precision;
    g.ampBackward = mixed;
    g.conv3x3 = g.spatial3x3 = g.directGrad = g.batchedGemm = g.reuseWorkspace = true;
    auto evaluate = [&](bool fast) {
        g.begin(true);
        g.zero();
        g.gatherUpsample = g.compactC2f = g.compactC3k2 = g.shareHeadCols = fast;
        T x = g.tensor(2, 8, 3, 5);
        V input(x.size());
        for (int i = 0; i < x.size(); ++i)
            input[i] = (i % 19 - 9) / 16.f;
        writegpu(x.x, input);
        writegpu(x.g, V(x.size(), .25f));
        T t = net.block(g.up(x), "block", c3k2 ? "C3k2" : "C2f", 16, 2, YAML::Load("[16, true]"));
        T y = net.detect({t}, "head", false).at(0);
        V dy(y.size());
        for (int i = 0; i < y.size(); ++i)
            dy[i] = (i % 17 - 8) / 32.f;
        writegpu(y.g, dy);
        g.back();
        vector<V> result{readgpu(y.x, y.size()), readgpu(t.g, t.size()), readgpu(x.g, x.size())};
        for (const auto &[key, param] : g.params)
            if (param.t.g) result.push_back(readgpu(param.t.g, param.t.size()));
        return result;
    };
    auto ref = evaluate(false);
    auto out = evaluate(true);
    require(ref.size() == out.size(), "feature reuse parameter mismatch");
    for (size_t i = 0; i < ref.size(); ++i) {
        require(ref[i].size() == out[i].size(), "feature reuse tensor size mismatch");
        for (size_t j = 0; j < ref[i].size(); ++j)
            require(std::abs(ref[i][j] - out[i][j]) <= 2e-4f * (1 + std::abs(ref[i][j])),
                    "feature reuse mismatch, tensor " + to_string(i));
    }
}

#ifdef YOLO_GFX1100_WMMA
static void benchWaveBackward(Device &dev) {
    Graph g(dev, 7);
    constexpr int batch = 8;
    cout << "co N K parts  dW: dispatch t11 t12 t21 t22 t24 t41 t42 t51 t52  dX: dispatch pretranspose" << endl;
    for (auto dims : {vector<int>{16,25600,144,8}, {32,25600,144,8}, {32,6400,288,8},
                      {64,6400,576,8}, {80,6400,576,8}, {80,6400,720,8}, {64,1600,576,1},
                      {80,1600,720,1}, {128,400,1152,1}, {256,400,2304,1}, {64,6400,64,8},
                      {64,6400,192,8}, {128,1600,384,1}, {256,400,384,1}}) {
        int co = dims[0], n = dims[1], k = dims[2], parts = dims[3];
        g.begin(false);
        auto w = reinterpret_cast<uint16_t *>(g.tmp.alloc(co*k/2, true));
        auto wt = reinterpret_cast<uint16_t *>(g.tmp.alloc(co*k/2));
        auto x = reinterpret_cast<uint16_t *>(g.tmp.alloc(batch*n*k/2, true));
        auto dy = reinterpret_cast<uint16_t *>(g.tmp.alloc(batch*co*n/2, true));
        auto out = g.tmp.alloc(batch * k * max(co * parts, n));
        auto us = [&](auto op) {
            gpu::Event start, stop;
            op();
            start.record();
            for (int r = 0; r < 20; ++r) op();
            stop.record();
            syncGPU();
            return stop.elapsedMs(start) * 50.;
        };
        constexpr auto dw = gpu::WaveOp::WeightGrad;
        cout << co << " " << n << " " << k << " " << parts << "   " << us([&] {
            gpu::tryWaveProduct<dw>(dy, x, out, co, k, n, batch, parts);
        });
        auto wave = [&]<int R, int C>() {
            if (co % (R * 16) || k % (C * 16)) cout << " -";
            else cout << " " << us([&] { gpu::launchWaveProduct<R,C,dw>(dy,x,out,co,k,n,batch,parts); });
        };
        wave.operator()<1,1>();
        wave.operator()<1,2>();
        wave.operator()<2,1>();
        wave.operator()<2,2>();
        wave.operator()<2,4>();
        wave.operator()<4,1>();
        wave.operator()<4,2>();
        wave.operator()<5,1>();
        wave.operator()<5,2>();
        cout << "   " << us([&] {
            gpu::tryWaveProduct<gpu::WaveOp::InputGrad>(w, dy, out, k, n, co, batch);
        }) << " " << us([&] {
            run(k * co, GPU_LAMBDA(int j) { wt[j % k * co + j / k] = w[j]; });
            gpu::tryWaveProduct(wt, dy, out, k, n, co, batch);
        }) << endl;
    }
}

static void benchWaveForward(Device &dev) {
    Graph g(dev, 7);
    constexpr int batch = 8;
    cout << "m n k blas_us t11 t12 t14 t22 t24 t42 t41 t51 t52" << endl;
    for (auto dims : {vector<int>{16,25600,144}, {32,25600,144}, {32,6400,288},
                      {64,6400,576}, {80,6400,576}, {80,6400,720}, {64,1600,576},
                      {80,1600,720}, {128,400,1152}, {256,400,2304}, {64,6400,64},
                      {64,6400,192}, {128,1600,384}, {256,400,384}}) {
        int m = dims[0], n = dims[1], k = dims[2];
        g.begin(false);
        auto a = reinterpret_cast<uint16_t *>(g.tmp.alloc(m*k/2, true));
        auto b = reinterpret_cast<uint16_t *>(g.tmp.alloc(batch*n*k/2, true));
        auto y = g.tmp.alloc(batch * m * n);
        auto us = [&](auto op) {
            gpu::Event start, stop;
            op();
            start.record();
            for (int r = 0; r < 40; ++r) op();
            stop.record();
            syncGPU();
            return stop.elapsedMs(start) * 25.;
        };
        cout << m << " " << n << " " << k << " " << us([&] {
            gpu::mixedGemm(dev, 16, a, b, y, m, n, k, batch);
        });
        auto wave = [&]<int R, int C>() {
            if (m % (R * 16) || n % (C * 16)) cout << " -";
            else cout << " " << us([&] { gpu::launchWaveProduct<R,C>(a,b,y,m,n,k,batch); });
        };
        wave.operator()<1,1>();
        wave.operator()<1,2>();
        wave.operator()<1,4>();
        wave.operator()<2,2>();
        wave.operator()<2,4>();
        wave.operator()<4,2>();
        wave.operator()<4,1>();
        wave.operator()<5,1>();
        wave.operator()<5,2>();
        cout << endl;
    }
}
#endif


// Compare the input directional derivative with a symmetric difference.
int main(int argc, char **argv) {
    try {
        Device dev(0);
#ifdef YOLO_GFX1100_WMMA
        if (argc == 2 && Str(argv[1]) == "--bench-conv") {
            benchWaveForward(dev);
            benchWaveBackward(dev);
            return 0;
        }
#endif
        checkTrainingDefaults();
        checkLossScaler();
        checkImageUpload(dev);
        checkWaveForward(dev);
        checkWaveBackward(dev);
        checkAnnotationUploads(dev);
        checkObbGrad();
        checkBatchAttention(dev);
        checkFeatureReuse(dev, 0, false, true);
        checkStepReports(dev);
        for (int ci : {16, 32, 80}) checkDirectDx(dev, ci);
#ifdef YOLO_GFX1100_WMMA
        checkPadded3x3(dev);
        for (int ci : {64, 80}) checkDirectDx(dev, ci, true, 1, true);
        for (int ci : {16, 32}) checkDirectDx(dev, ci, true, 2);
        for (int ci : {16, 32, 64, 80}) checkDirectDx(dev, ci, true);
        require(!gpu::supportsWaveInput3x3(16, 16, 67, 2), "unaligned direct WMMA");
#endif
        checkWeightCache(dev);
        for (int precision : {0, 16, 17}) {
            checkFeatureReuse(dev, precision, false);
            if (precision) checkFeatureReuse(dev, precision, true);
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
        checkParallelBN(dev, true, 56);
        checkParallelBN(dev, false, 56);
        checkDetectTopK<1>(dev);
        checkDetectTopK<10>(dev);
        checkTaskTopK(dev);
        checkMaskCrop();
        checkDFLDecode();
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
        check("nearest_gather", [](Graph &g, Network &, T x) {
            g.gatherUpsample = true;
            return g.up(x);
        });
        check("bilinear", [](Graph &g, Network &, T x) { return g.up(x, 2, true); });
        check("residual_concat",
              [](Graph &g, Network &, T x) { return g.add(x, g.cat({g.slice(x, 4, 4), g.slice(x, 0, 4)})); });
    } catch (exception &e) {
        cerr << e.what() << endl;
        return 1;
    }
}
