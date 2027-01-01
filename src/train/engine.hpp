#pragma once
#include "common/cli.hpp"
#include "io/assets.hpp"
#include "io/checkpoint.hpp"
#include "metrics.hpp"
#include "optim.hpp"

#include <chrono>
#include <fstream>
#include <future>
#include <numbers>
#include <sstream>

// Overlaps the CPU-side preparation of the next training batch (image IO, decode, augmentation,
// label parsing) with the GPU forward/backward of the current batch. At most one batch is in
// flight: each batch is prepared by its own std::async task, but the next one launches only while
// the previous batch is being consumed, so the extra host memory stays at one pending Batch.
// The worker gets a private copy of the training RNG and the state is handed back only when that
// batch is actually consumed, so the augmentation draw sequence stays bit-identical to the serial
// loop; discarded prefetches (nothing is launched after the last batch, and a retry or error exit
// leaves the try block, where the pending future is waited on and destroyed before the dataset
// changes) never touch the main RNG. The destructor waits for a running worker, so exceptions
// cannot unwind past a dangling Dataset reference. Disabling prefetch leaves the serial path
// untouched: the launch call site is guarded by enabled, so no thread is ever created.
struct BatchPrefetch {
    Dataset &ds;
    const vector<Item> &items;
    mt19937 &rng; // main training RNG; only the main thread touches it
    mt19937 work; // worker-private copy; snapshotted at launch, handed back at take
    std::future<Batch> pending;
    double workerMs = 0;
    TrainProfile *profile;
    bool enabled;
    BatchPrefetch(Dataset &d, mt19937 &r, bool on, TrainProfile *prof, bool validation = false)
        : ds(d), items(validation ? d.val : d.train), rng(r), work(r), profile(prof), enabled(on) {}
    ~BatchPrefetch() { wait(); }
    void wait() {
        if (pending.valid())
            pending.wait();
    }
    void rewind(const mt19937 &saved) {
        // The worker owns the next batch's staging slot and private RNG.
        // Consume its future before reusing either for the retry.
        if (pending.valid()) pending.get();
        rng = saved;
    }
    void launch(int pos, int count, int S, bool aug) {
        if (&items == &ds.train) ds.waitImageSlot(pos, count);
        work = rng;
        pending = std::async(std::launch::async, [this, pos, count, S, aug] {
            auto start = TrainProfile::Clock::now();
            auto b = ds.batch(items, pos, count, S, aug, work);
            if (profile)
                workerMs = TrainProfile::since(start);
            return b;
        });
    }
    Batch take(int pos, int count, int S, bool aug) {
        auto start = TrainProfile::Clock::now();
        if (!pending.valid()) {
            if (&items == &ds.train) ds.waitImageSlot(pos, count);
            auto b = ds.batch(items, pos, count, S, aug, rng);
            if (profile)
                profile->prepare += TrainProfile::since(start);
            return b;
        }
        Batch b = pending.get(); // worker errors surface where the batch would be consumed
        if (profile) {
            profile->wait += TrainProfile::since(start);
            profile->prepare += workerMs;
        }
        rng = work;              // hand back the RNG state after this batch
        return b;
    }
};

struct Trainer {
    Args &args;
    fs::path base;
    void execute(Device &dev) {
        auto &a = args;
        bool only = a.mode == "val";
        require(only || a.mode == "train", "specify train or val");
        Str model = a.get("model", "yolo26n" + tasks.at(a.task.empty() ? "detect" : a.task).suffix + ".pt");
        fs::path file = paths::fromUtf8(model);
        if (!fs::exists(file) && fs::is_regular_file(base / "weights" / file))
            file = base / "weights" / file;
        bool full = file.extension() == ".ckpt", safe = file.extension() == ".safetensors",
             resume = a.flag("resume");
        require(!resume || full, "resume=True needs model=last.ckpt");
        checkpoint::State state;
        if (full || safe)
            state = checkpoint::load(file);
        Str architecture = full || safe ? state.model + ".yaml" : model;
        unique_ptr<checkpoint::Archive> renamed;
        if (file.extension() == ".pt" && fs::exists(file) && !paths::utf8(file.filename()).starts_with("yolo")) {
            renamed = make_unique<checkpoint::Archive>(file);
            require(
                !renamed->architecture.empty(),
                "missing model YAML in checkpoint, use model=<architecture>.yaml pretrained=<weights>.pt");
            architecture = renamed->architecture + ".yaml";
        }
        Architecture arch(base, architecture);
        require(a.task.empty() || arch.task == a.task, "task/model mismatch");
        auto task = arch.task;
        Str data = a.get("data", full || safe ? state.data : tasks.at(task).data);
        int seed = a.integer("seed", 0), S = a.integer("imgsz", task == "classify" ? 224 : 640),
            epochs = a.integer("epochs", 100), batch = a.integer("batch", 16);
        require(S >= 32 && S <= 4096 && S % 32 == 0 && epochs > 0 && batch > 0 && batch <= 1024,
                "imgsz must be a multiple of 32, batch/epochs positive");
        Str amp = a.get("amp", "True");
        for (char &c : amp)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        require(set<Str>{"true", "false", "fp16", "fp32", "bf16", "1", "0"}.contains(amp), "unsupported amp");
        int precision = amp == "true" || amp == "fp16" || amp == "1" ? 16 : amp == "bf16" ? 17 : 0;
        if (!only) a.applyKernelDefaults(arch, S, batch, precision, dev.name, dev.arch);
        Dataset ds(base, data, task);
        ds.packPoints = !only && task == "pose" && arch.info.end2end && a.flag("packed_rle");
        ds.profileLoader = !only && a.flag("profile");
        ds.hsvLut = a.flag("hsv_lut", false);
        ds.uint8Input = a.flag("uint8_input", false);
        ds.hsv_h = a.real("hsv_h", ds.hsv_h);
        ds.hsv_s = a.real("hsv_s", ds.hsv_s);
        ds.hsv_v = a.real("hsv_v", ds.hsv_v);
        ds.fliplr = a.real("fliplr", ds.fliplr);
        // Upstream cfg/default.yaml geometric/other augmentation defaults (degrees=0, translate=.1, scale=.5,
        // shear=0, perspective=0, flipud=0, bgr=0); scale is float-only here (upstream also allows a tuple).
        ds.degrees = a.real("degrees", ds.degrees);
        ds.translate = a.real("translate", ds.translate);
        ds.scale = a.real("scale", ds.scale);
        ds.shear = a.real("shear", ds.shear);
        ds.perspective = a.real("perspective", ds.perspective);
        ds.flipud = a.real("flipud", ds.flipud);
        ds.bgr = a.real("bgr", ds.bgr);
        require(ds.flipud >= 0 && ds.flipud <= 1 && ds.bgr >= 0 && ds.bgr <= 1, "flipud and bgr must be in [0,1]");
        require(ds.translate >= 0 && ds.translate <= 1 && ds.scale >= 0 && ds.degrees >= 0 &&
                    ds.shear >= 0 && ds.shear < 90 && ds.perspective >= 0,
                "invalid augmentation: check translate, scale, degrees, shear and perspective");
        ds.mixup = a.real("mixup", 0);
        ds.mosaic = a.real("mosaic", 1);
        float frac = a.real("fraction", 1);
        require(frac > 0 && frac <= 1, "fraction must be in (0,1]");
        ds.train.resize(max<size_t>(1, round(ds.train.size() * frac)));
        bool deferLoss = !only && a.flag("defer_loss");
        if (!only && a.flag("async_upload", false))
            ds.enableAsyncUpload(batch, S, deferLoss);
        int workers = a.integer("loader_workers", 0);
        require(workers >= 0, "loader_workers must be nonnegative");
        int imageMiB = a.integer("cache_images_mib", 0);
        require(imageMiB >= 0, "cache_images_mib must be nonnegative");
        int tileMiB = a.integer("obb_tiles_mib", 0);
        require(tileMiB >= 0, "obb_tiles_mib must be nonnegative");
        if (!only && task == "obb" && tileMiB) ds.enableTileCache(size_t(tileMiB) << 20);
        bool valPrefetch = a.flag("val_prefetch");
        ds.parallelVal = valPrefetch;
        if (!only || valPrefetch)
            ds.configureLoader(min({workers, batch, int(only ? ds.val.size() : ds.train.size())}),
                               !only && a.flag("cache_labels"), only ? 0 : size_t(imageMiB) << 20);
        auto sortedTrain = ds.train;
        mt19937 rng(seed);
        Graph g(dev, seed);
        g.groupedSplitK = a.flag("grouped_split_k", false);
        g.batchedGemm = a.flag("batched_gemm", g.groupedSplitK);
        g.batchAttention = a.flag("batch_attention");
        g.compactC3k2 = a.flag("compact_c3k2");
        g.attentionTile = a.integer("attention_tile", 0);
        require(g.attentionTile >= 0 && (!g.attentionTile || g.batchAttention),
                "attention_tile requires batch_attention=True and a nonnegative tile size");
        g.waveTile = a.integer("wave_tile", 0);
        require(g.waveTile == 0 || g.waveTile == 16 || g.waveTile == 32, "wave_tile must be 0, 16 or 32");
        g.parallelBN = a.flag("parallel_bn", false);
        g.waveBN = a.flag("wave_bn");
        g.fusedBN = a.flag("fused_bn");
        g.directDx3x3 = a.flag("direct_dx3x3");
        g.dxMaxChannels = a.integer("dx_max_channels", 80);
        require(g.dxMaxChannels > 0 && g.dxMaxChannels <= 80, "dx_max_channels must be in [1,80]");
        g.waveForward = a.flag("wave_forward");
        g.waveDw = a.flag("wave_dw");
        g.waveDx = a.flag("wave_dx");
        g.waveStride2 = a.flag("wave_stride2");
        g.transposeDx = a.flag("transpose_dx");
        g.smallDx = a.flag("small_dx");
        g.padded3x3 = a.flag("padded3x3");
        g.ampBackward = a.flag("amp_backward", false);
        g.splitKBudget = a.integer("split_k_budget", 0);
        require(g.splitKBudget >= 0, "split_k_budget must be nonnegative");
        g.splitK = a.flag("split_k", g.groupedSplitK || g.splitKBudget > 0);
        g.cacheWeights = a.flag("cache_weights", false);
        g.directGrad = a.flag("direct_grad", false);
        g.conv3x3 = a.flag("conv3x3", false);
        g.reuseWorkspace = a.flag("reuse_workspace", false);
        g.spatial3x3 = a.flag("spatial3x3", false);
        g.miopenConv = a.flag("miopen_conv", false);
        g.gatherUpsample = a.flag("gather_upsample");
        g.compactC2f = a.flag("compact_c2f");
        g.shareHeadCols = a.flag("share_head_cols");
        Network net(g, arch, ds.nc, ds.nk, ds.dim);
        g.begin(false);
        auto init = g.tensor(1, 3, 64, 64, false);
        gpu::zero(init.x, init.size());
        net.forward(init);
        int64_t params = 0;
        for (auto &[name, p] : g.params)
            if (p.t.g)
                params += p.t.size();
        cout << arch.id << " " << task << " trainable=" << params << endl;
        if ((file.extension() == ".pt" && !a.get("pretrained").ends_with(".pt") &&
             a.flag("pretrained", true)) ||
            a.get("pretrained").ends_with(".pt")) {
            auto from = a.get("pretrained").ends_with(".pt") ? paths::fromUtf8(a.get("pretrained")) : file;
            if (!fs::exists(from))
                from = base / "weights" / from;
            if (!fs::exists(from) && from.filename() == arch.id + ".pt" && model == arch.id + ".pt")
                from = checkpoint::official(base, arch);
            require(fs::exists(from), "missing official weight " + paths::utf8(from) +
                                          ". Put the .pt in weights/ or specify a local file.");
            if (!renamed || from != file)
                renamed = make_unique<checkpoint::Archive>(from);
            renamed->load(g, ds.nc != arch.cfg["nc"].as<int>());
            renamed.reset();
        } else if (full || safe)
            checkpoint::load(file, &g, false);
        else
            require(file.extension() == ".yaml" || file.extension() == ".pt",
                    "model must be YAML, .pt, .ckpt or .safetensors");
        Loss loss{g, ds};
        loss.asyncMasks = a.flag("async_masks");
        loss.obbGrad = a.flag("obb_grad");
        loss.parallelTal = a.flag("parallel_tal", false);
        loss.dlog = a.real("dlog", 1);
        loss.dgrad = a.real("dgrad", .5);
        loss.dlam = a.real("dlam", 1);
        loss.angleGain = a.real("angle", 1);
        loss.rleGain = a.real("rle", 1);
        loss.boxGain = a.real("box", 7.5);
        loss.dflGain = a.real("dfl", 1.5);
        loss.clsGain = a.real("cls", .5);
        loss.poseGain = a.real("pose", 12);
        loss.kobj = a.real("kobj", 1);
        auto validate = [&]() {
            Metrics metrics(ds);
            double total = 0;
            g.precision = 0;
            loss.scale = 1;
            BatchPrefetch prefetch(ds, rng, valPrefetch, nullptr, true);
            for (int j = 0; j < int(ds.val.size()); j += batch) {
                auto b = prefetch.take(j, batch, S, false);
                if (valPrefetch && j + batch < int(ds.val.size()))
                    prefetch.launch(j + batch, batch, S, false);
                g.begin(false);
                auto p = net.forward(b.input(g));
                auto report = loss.compute(p, b);
                total += report.value * b.n;
                metrics.update(g, b, p);
                if (j == 0 || (j / batch + 1) % 100 == 0)
                    cout << "val images=" << j + b.n << "/" << ds.val.size() << endl;
            }
            double value = total / ds.val.size(), score = metrics.score();
            if (!std::isfinite(score))
                throw NonfiniteLoss("nonfinite validation metric");
            cout << "val_loss=" << value << " " << metrics.label() << "=" << score << endl;
            return pair{value, score};
        };
        if (only) {
            validate();
            return;
        }
        // An integer freezes the first N layers. Lists name individual layers or branches, e.g. [0, 23.cv2].
        Str freezeArg = a.get("freeze", "0");
        int frozen = 0;
        if (!freezeArg.empty() && freezeArg.find_first_not_of("0123456789") == Str::npos) {
            int freeze = a.integer("freeze", 0);
            for (auto &[k, p] : g.params)
                if (k.starts_with("model.") && stoi(k.substr(6)) < freeze) {
                    p.frozen = true;
                    frozen++;
                }
        } else {
            require(!freezeArg.empty() && freezeArg.front() != '-', "invalid freeze argument");
            auto layers = YAML::Load(freezeArg.starts_with('[') ? freezeArg : "[" + freezeArg + "]");
            require(layers.IsSequence(), "expected a list of layers for freeze");
            for (const auto &layer : layers) {
                Str x = layer.as<Str>(), pat = "model." + x + ".";
                bool found = false;
                for (auto &[k, p] : g.params)
                    if (k.starts_with(pat)) {
                        found = true;
                        frozen += !p.frozen;
                        p.frozen = true;
                    }
                if (!found)
                    cerr << "freeze entry matched no parameters: " << x << endl;
            }
        }
        // Upstream raises if nothing is left trainable (trainer.py:414-418).
        bool trainable = false;
        for (auto &[k, p] : g.params)
            if (p.t.g && !p.frozen)
                trainable = true;
        require(trainable, "freeze froze the entire model with no trainable parameters left. "
                           "Reduce 'freeze' or pass a list of specific layer indices.");
        if (frozen)
            cout << "freeze=" << freezeArg << " froze " << frozen << " params" << endl;
        int nb = (ds.train.size() + batch - 1) / batch,
            nbs = max(1, a.integer("nbs", 64)),
            nominal = a.integer("accumulate", max(1, int(std::nearbyint(double(nbs) / batch)))),
            patience = a.integer("patience", 100), period = a.integer("save_period", -1);
        // Upstream: accumulate capped at len(train_loader)*epochs; user override still allowed.
        int ac = a.v.contains("accumulate") ? nominal : min(nominal, nb * epochs);
        // Upstream build_optimizer auto rule: MuSGD when iterations>10000, else AdamW with lr_fit.
        Str optimizer = a.get("optimizer", resume ? state.optimizer : "auto");
        bool autoOpt = optimizer == "auto";
        auto iterations = (ds.train.size() + max(batch, nbs) - 1) / max(batch, nbs) * epochs;
        if (autoOpt)
            optimizer = iterations > 10000 ? "MuSGD" : "AdamW";
        Optimizer opt(g, optimizer, a.flag("ema", true));
        opt.graphNorm = a.flag("hip_graph", false);
        // Upstream MuSGD: lr*3 on head cv3/one2one_cv3 and segment proto params (trainer.py:1283-1293).
        if (opt.kind == "MuSGD" && net.headIndex >= 0) {
            Str hp = "model." + to_string(net.headIndex) + ".";
            for (auto &[k, p] : g.params)
                if (k.starts_with(hp) &&
                    (k.find(".cv3.") != Str::npos || k.find(".one2one_cv3.") != Str::npos ||
                     k.find(".proto.cv3.") != Str::npos || k.find(".proto.semseg.") != Str::npos))
                    p.lrScale = 3;
        }
        // Upstream auto rule forces momentum=0.9; explicit optimizer keeps args default 0.937.
        float mom = a.v.contains("momentum") ? a.real("momentum", .937)
                                             : autoOpt ? .9f : .937f;
        opt.momentum = mom;
        opt.decay = a.real("weight_decay", .0005) * batch * nominal / nbs; // upstream wd scaling
        opt.clip = a.real("clip", 10);
        require(ac >= 1 && mom >= 0 && mom < 1 && opt.clip > 0, "invalid optimizer options");
        // Upstream: AdamW/Adam get lr_fit=round(0.002*5/(4+nc),6) unless lr0 given; else lr0=.01.
        float lr0 = a.v.contains("lr0") ? a.real("lr0", .01f)
                  : opt.kind == "AdamW" || opt.kind == "Adam"
                      ? roundf(.002f * 5 / (4 + ds.nc) * 1e6f) / 1e6f
                      : .01f,
              lrf = a.real("lrf", .01f),
              // Upstream: warmup capped at min(warmup_epochs, epochs-1) epochs.
              warm = std::nearbyint(std::clamp(a.real("warmup_epochs", 3.f), 0.f, float(epochs - 1)) * nb);
        LossScaler scaler(precision, g.ampBackward, task);
        if (resume) {
            require(state.optimizer == opt.kind, "optimizer mismatch");
            checkpoint::load(file, &g, true);
            opt.steps = state.steps;
            scaler.restore(state.lossScale, state.scaleGrowth);
            std::istringstream stream(state.rng);
            require(bool(stream >> rng), "bad RNG in checkpoint");
        } else {
            state = {};
            state.model = arch.id;
            state.data = data;
            state.optimizer = opt.kind;
        }
        require(epochs > state.epoch, "set epochs greater than saved epoch");
        bool save = a.flag("save", true), val = a.flag("val", true);
        const auto project = a.v.contains("project") ? paths::fromUtf8(a.get("project")) : base / "runs" / task;
        fs::path dir = project / paths::fromUtf8(a.get("name", "train"));
        if (resume && !a.v.contains("project") && !a.v.contains("name"))
            dir = fs::absolute(file).parent_path().parent_path();
        else if (!a.flag("exist_ok")) {
            auto orig = dir;
            for (int i = 2; fs::exists(dir); i++) {
                dir = orig;
                dir += to_string(i);
            }
        }
        fs::create_directories(dir / "weights");
        cout << "run=" << paths::utf8(dir) << " optimizer=" << opt.kind << " precision="
             << (precision == 16 ? "fp16"
                 : precision     ? "bf16"
                                 : "fp32")
             << " loss_scale=" << scaler.value << endl;
        std::ofstream cfg(dir / (resume ? "resume.yaml" : "args.yaml"));
        YAML::Node opts;
        for (auto &[k, v] : a.v)
            opts[k] = v;
        opts["task"] = task;
        opts["model"] = model;
        opts["data"] = data;
        opts["imgsz"] = S;
        opts["epochs"] = epochs;
        opts["batch"] = batch;
        opts["optimizer"] = opt.kind;
        cfg << opts << endl;
        std::ofstream csv(dir / "results.csv", resume ? std::ios::app : std::ios::out);
        if (csv.tellp() == 0)
            csv << "epoch,steps,lr,train_loss,val_loss," << Metrics(ds).label()
                << ",grad_norm,positives,seconds,used_MiB" << endl;
        std::ofstream timings, hashes, layers;
        auto openReport = [&](std::ofstream &out, Str file, Str header) {
            if (resume && fs::exists(dir / file)) {
                std::ifstream old(dir / file);
                Str previous;
                if (std::getline(old, previous) && previous != header)
                    file = "v2-" + file; // Avoid appending new fields to an earlier schema.
            }
            out.open(dir / file, resume ? std::ios::app : std::ios::out);
            require(out.good(), "cannot open " + file);
            if (out.tellp() == 0)
                out << header << endl;
        };
        if (a.flag("profile", false))
            openReport(timings, "profile.csv",
                       "epoch,batches,images,train_ms,images_per_s,data_prepare_ms,prefetch_wait_ms,"
                       "image_h2d_ms,forward_ms,loss_total_ms,tal_ms,backward_ms,optimizer_ema_ms,mask_rank_ms,mask_loss_ms,rle_ms,"
                       "val_ms,save_ms,decode_worker_ms,transform_worker_ms,tiles,tile_hits");
        if (a.flag("check_data", false))
            openReport(hashes, "batches.csv", "epoch,batch,images,objects,pixels,gt,dense,masks,owner");
        int sampleEvery = a.integer("profile_layers", 0);
        require(sampleEvery >= 0, "profile_layers must be nonnegative");
        if (sampleEvery)
            openReport(layers, "layers.csv",
                       "epoch,batch,name,kind,n,channels,height,width,out_channels,kernel,stride,forward_ms,backward_ms,forward_path,"
                       "dw_images,wmma_dw_images,dx_images,wmma_dx_images,column_bytes,scratch_bytes");
        // NaN recovery retry (upstream trainer.py:1144 _handle_nan_recovery): a non-finite
        // loss/gradient throws NonfiniteLoss; reload last.ckpt (weights+EMA+optimizer) and
        // retry the same epoch, max 3 attempts; first epoch / missing ckpt cannot recover.
        int nanAttempts = 0, startEpoch = state.epoch;
        bool aug = a.flag("augment", true);
        bool asyncGT = a.flag("async_gt");
        AnnotationUploads annotations;
        float *reportBuffer = deferLoss ? g.persistent.alloc(1 + 2 * StepReports::limit, true) : nullptr;
        for (int ep = state.epoch; ep < epochs; ep++) {
            bool patienceStop = false;
            for (;;) {
                try {
                    // Declared inside the try: stack unwinding into the catch below first waits for
                    // and destroys the pending future, freeing an unconsumed batch or discarding
                    // its stored exception (only take()'s get() rethrows), before recovery
                    // reshuffles the dataset.
                    TrainProfile statsGPU;
                    auto *prof = timings.is_open() ? &statsGPU : nullptr;
                    BatchPrefetch prefetch(ds, rng, a.flag("prefetch", false), prof);
                    auto started = std::chrono::steady_clock::now();
                    ds.train = sortedTrain;
                    std::shuffle(ds.train.begin(), ds.train.end(), rng);
                    if (epochs - ep <= a.integer("close_mosaic", 10))
                        ds.mosaic = 0;
                    float t = float(ep) / max(1, epochs - 1);
                    loss.ratio = .8f - .7f * t;
                    // Upstream 8.4.264 default is cos_lr=False: linear decay max(1-x/epochs,0)*(1-lrf)+lrf
                    // (trainer.py _setup_scheduler); cos_lr=True switches to one_cycle cosine 1->lrf.
                    float phase = float(ep) / epochs;
                    float decay = a.flag("cos_lr", false) ? .5f * (1 + cosf(phase * std::numbers::pi_v<float>))
                                                          : 1.f - phase;
                    float lr = lr0 * (lrf + (1 - lrf) * decay);
                    int accum = 0;
                    double trainLoss = 0, norm = 0;
                    int positives = 0, updates = 0;
                    StepReports reports{reportBuffer, trainLoss, positives};
                    // Augmentation is deterministic from the pre-take RNG. Keep
                    // just the window boundary, not a second copy of the images.
                    mt19937 windowRng;
                    double windowLoss = 0;
                    int windowPositives = 0;
                    bool replay = false;
                    auto lastPrint = started;
                    g.precision = precision;
                    g.zero();
                    for (int i = 0; i < nb; i++) {
                        int pos = i * batch;
                        if (!accum && precision == 16 && !replay) {
                            windowRng = rng;
                            windowLoss = trainLoss;
                            windowPositives = positives;
                        }
                        // First batch (and any retry) has no pending worker and stays synchronous;
                        // each batch launches the next one only while itself being consumed, so a
                        // single-batch epoch never creates a thread and nothing launches after the
                        // last batch.
                        auto b = prefetch.take(pos, batch, S, aug);
                        if (prefetch.enabled && i + 1 < nb)
                            // Prepare the next batch now so its CPU work overlaps this batch's GPU work.
                            prefetch.launch(pos + batch, batch, S, aug);
                        if (prof) prof->loader += b.stats;
                        g.begin(true, !replay && sampleEvery && i % sampleEvery == 0, replay);
                        loss.scale = opt.scale = scaler.value;
                        auto *span = prof ? prof->begin(TrainProfile::Upload) : nullptr;
                        auto input = b.input(g);
                        auto *gtSlot = asyncGT ? annotations.submit(b, i, loss.asyncMasks) : nullptr;
                        if (prof)
                            span->stop.record();
                        if (hashes.is_open() && !replay) {
                            // Compare actual normalized device inputs for both upload formats.
                            b.pixels = readgpu(input.x, input.size());
                            checkBatch(hashes, ep + 1, i + 1, b);
                        }
                        if (prof)
                            span = prof->begin(TrainProfile::Forward);
                        auto p = net.forward(input);
                        if (prof)
                            span->stop.record();
                        auto report = loss.compute(p, b, prof, gtSlot, reports.append(b.n));
                        trainLoss += report.value * b.n;
                        positives += report.positives;
                        if (prof)
                            span = prof->begin(TrainProfile::Backward);
                        g.back();
                        if (gtSlot) gtSlot->finishUse();
                        if (prof)
                            span->stop.record();
                        if (g.traceLayers)
                            TrainProfile::writeLayers(layers, g, ep + 1, i + 1);
                        auto now = std::chrono::steady_clock::now();
                        bool logBatch = !replay && (!i || now - lastPrint > std::chrono::seconds(45) || i + 1 == nb);
                        if (reports.count && (logBatch || reports.count == StepReports::limit)) {
                            reports.collect();
                            if (prof) prof->collect();
                        }
                        if (logBatch) {
                            syncGPU();
                            now = std::chrono::steady_clock::now();
                            const auto used = gpu::usedMiB();
                            double secs = std::chrono::duration<double>(now - started).count();
                            cout << "train epoch=" << ep + 1 << "/" << epochs << " batch=" << i + 1 << "/" << nb
                                 << " images=" << pos + b.n << "/" << ds.train.size() << " loss=" << trainLoss / (pos + b.n)
                                 << " images/s=" << (pos + b.n) / secs << " used_MiB=" << used << endl;
                            lastPrint = now;
                        }
                        accum++;
                        // Upstream warmup ramps: accumulate 1->ac and momentum warmup_momentum(.8)->mom.
                        float wp = warm > 0 ? min(1.f, float(ep * nb + i) / warm) : 1.f;
                        opt.momentum = .8f + (mom - .8f) * wp;
                        int effAc = int(std::nearbyint(1.f + wp * (ac - 1)));
                        if (accum >= effAc || i + 1 == nb) {
                            // Local simplification: lr ramp instead of upstream per-group bias_lr ramp.
                            opt.lr = lr * min(1.f, float(ep * nb + i + 1) / max(1.f, warm));
                            if (prof)
                                span = prof->begin(TrainProfile::OptimizerEMA);
                            float gn = opt.step(accum, reportBuffer ? &reports : nullptr);
                            if (prof) {
                                span->stop.record();
                                // The norm readback completed earlier spans, but not
                                // the optimizer kernels that were just submitted.
                                if (reportBuffer) prof->collect(true);
                            }
                            if (gn < 0) {
                                // step() drained deferred reports and cleared gradients
                                // without changing parameters, optimizer slots or EMA.
                                scaler.backoff();
                                int first = i + 1 - accum;
                                cerr << "AMP overflow, retrying epoch=" << ep + 1 << " batches=" << first + 1
                                     << "-" << i + 1 << " scale=" << scaler.value << endl;
                                prefetch.rewind(windowRng);
                                trainLoss = windowLoss;
                                positives = windowPositives;
                                replay = true;
                                accum = 0;
                                i = first - 1;
                                continue;
                            }
                            replay = false;
                            accum = 0;
                            norm += gn;
                            updates++;
                            scaler.success();
                        }
                    }
                    syncGPU();
                    double trainMs = TrainProfile::since(started);
                    if (prof)
                        prof->collect();
                    if (hashes.is_open())
                        hashes.flush();
                    require(updates > 0, "no successful update");
                    trainLoss /= ds.train.size();
                    norm /= updates;
                    cout << "epoch " << ep + 1 << "/" << epochs << " train_loss=" << trainLoss
                         << " grad_norm=" << norm << " steps=" << opt.steps << " positives=" << positives << endl;
                    pair<double, double> stats = {trainLoss, 0};
                    if (val) {
                        auto valStart = TrainProfile::Clock::now();
                        opt.swapEMA();
                        try {
                            stats = validate();
                        } catch (...) {
                            opt.swapEMA();
                            throw;
                        }
                        opt.swapEMA();
                        statsGPU.validation = TrainProfile::since(valStart);
                    }
                    float fitness = val ? (task == "depth" ? stats.second : -stats.second) : trainLoss;
                    bool improved = fitness < state.best;
                    if (improved) {
                        state.best = fitness;
                        state.stale = 0;
                    } else
                        state.stale++;
                    state.steps = opt.steps;
                    state.lossScale = scaler.value;
                    state.scaleGrowth = scaler.finiteSteps;
                    state.epoch = ep + 1;
                    std::ostringstream rr;
                    rr << rng;
                    state.rng = rr.str();
                    if (save) {
                        auto saveStart = TrainProfile::Clock::now();
                        auto wd = dir / "weights";
                        checkpoint::save(wd / "last.ckpt", g, state, true);
                        if (improved)
                            checkpoint::save(wd / "best.safetensors", g, state, false);
                        if (period > 0 && state.epoch % period == 0)
                            checkpoint::save(wd / ("epoch" + to_string(state.epoch) + ".ckpt"), g, state, true);
                        statsGPU.checkpoint = TrainProfile::since(saveStart);
                    }
                    const auto used = gpu::usedMiB();
                    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                    if (prof)
                        prof->write(timings, ep + 1, nb, int(ds.train.size()), trainMs);
                    csv << ep + 1 << "," << opt.steps << "," << opt.lr << "," << trainLoss << ",";
                    if (val)
                        csv << stats.first;
                    csv << ",";
                    if (val)
                        csv << stats.second;
                    csv << "," << norm << "," << positives << "," << secs << "," << used << endl;
                    if (patience > 0 && state.stale >= patience)
                        patienceStop = true;
                    nanAttempts = 0;
                    break;
                } catch (const NonfiniteLoss &e) {
                    // Upstream: reload last.ckpt (EMA weights + optimizer state + best_fitness)
                    // and retry the same epoch; stale gradients are cleared by g.zero() at the
                    // top of the retried epoch. First epoch or missing checkpoint: rethrow.
                    fs::path lastPath = dir / "weights" / "last.ckpt";
                    if (ep == startEpoch || !save || !fs::exists(lastPath)) {
                        cerr << e.what() << " detected but cannot recover from last.ckpt"
                             << (ep == startEpoch ? " (first epoch)" : !save ? " (save disabled)" : " (checkpoint missing)")
                             << endl;
                        throw;
                    }
                    if (++nanAttempts > 3)
                        throw runtime_error("training failed: non-finite values after 3 recovery attempts");
                    cerr << e.what() << " detected (attempt " << nanAttempts << "/3), retrying epoch " << ep + 1
                         << " from last.ckpt..." << endl;
                    state = checkpoint::load(lastPath, &g, true);
                    require(state.epoch == ep && state.model == arch.id && state.optimizer == opt.kind && state.data == data,
                            "recovery checkpoint does not match current training run");
                    opt.steps = state.steps;
                    scaler.restore(state.lossScale, state.scaleGrowth);
                    // Start from the smoothed weights. Advance the data RNG naturally to avoid replaying a bad batch.
                    for (auto &[name, p] : g.params)
                        if (p.ema)
                            copygpu(p.t.x, p.ema, p.t.size());
                }
            }
            if (patienceStop)
                break;
        }
    }
};
