#pragma once
#include "model/registry.hpp"
#include <cctype>

struct Args {
    map<Str, Str> v;
    Str task, mode;
    bool help = false;
    explicit Args(const vector<Str> &argv) {
        set<Str> keys = {
            "model",    "data",     "epochs",      "batch",        "imgsz",      "device",        "project",
            "name",     "exist_ok", "resume",      "optimizer",    "lr0",        "lrf",           "cos_lr",
            "amp",      "ema",      "momentum",    "weight_decay", "clip",       "accumulate",    "seed",
            "patience", "save",     "save_period", "val",          "pretrained", "warmup_epochs", "hsv_h",
            "hsv_s",    "hsv_v",    "fliplr",      "mosaic",       "mixup",      "close_mosaic",  "box",
            "cls",      "dfl",      "pose",        "kobj",         "workers",    "augment",       "task",
            "mode",     "fraction", "freeze",      "nbs",          "dgrad",      "dlog",          "dlam",
            "angle",    "rle",      "degrees",     "translate",    "scale",      "shear",         "perspective",
            "flipud",   "bgr",      "prefetch",    "profile",      "check_data", "batched_gemm", "parallel_tal",
            "nano_defaults", "async_masks", "obb_grad", "obb_tiles_mib", "packed_rle", "batch_attention", "attention_tile", "compact_c3k2", "wave_tile",
            "loader_workers", "cache_labels", "cache_images_mib", "val_prefetch", "parallel_bn", "amp_backward", "split_k",
            "grouped_split_k", "split_k_budget", "gather_upsample", "compact_c2f", "share_head_cols",
            "async_gt", "defer_loss", "wave_bn", "direct_dx3x3", "dx_max_channels", "fused_bn",
            "wave_forward", "wave_dw", "wave_dx", "padded3x3", "wave_stride2", "transpose_dx", "small_dx",
            "hsv_lut", "uint8_input", "cache_weights", "profile_layers", "async_upload",
            "direct_grad", "conv3x3", "reuse_workspace", "spatial3x3", "hip_graph", "miopen_conv"};
        for (size_t i = 1; i < argv.size(); i++) {
            Str s = argv[i];
            auto pos = s.find('=');
            if (s == "help" || s == "--help" || s == "-h") {
                help = true;
                return;
            }
            if (s.starts_with("cfg=")) {
                auto cfg = io::loadYaml(paths::fromUtf8(s.substr(4)));
                for (auto kv : cfg) {
                    if (kv.second.IsNull())
                        continue;
                    auto key = kv.first.as<Str>();
                    if (key == "freeze" && kv.second.IsSequence()) {
                        kv.second.SetStyle(YAML::EmitterStyle::Flow);
                        v[key] = YAML::Dump(kv.second);
                    } else
                        v[key] = kv.second.as<Str>();
                }
            } else if (pos != Str::npos)
                v[s.substr(0, pos)] = s.substr(pos + 1);
            else if (tasks.contains(s))
                task = s;
            else if (s == "train" || s == "val" || s == "checks")
                mode = s;
            else
                throw runtime_error("expected yolo [TASK] train|val key=value, unknown: " + s);
        }
        for (auto &[k, x] : v)
            require(keys.contains(k), "unsupported argument " + k);
        task = get("task", task);
        mode = get("mode", mode);
        if (mode == "train")
            applyTrainingDefaults();
        help = argv.size() == 1;
    }
    // Resolve defaults after cfg and command-line overrides, so args.yaml and
    // resume.yaml also capture the performance settings used for this run.
    void applyTrainingDefaults() {
        v.try_emplace("workers", "8");
        v.try_emplace("nano_defaults", "True");
        v.try_emplace("cache_images_mib", "0");
        v.try_emplace("dx_max_channels", "80");
        for (auto key : {"prefetch", "cache_labels", "hsv_lut", "uint8_input", "batched_gemm",
                         "parallel_tal", "parallel_bn", "split_k", "cache_weights", "direct_grad",
                         "conv3x3", "reuse_workspace"})
            v.try_emplace(key, "True");
        for (auto key : {"hip_graph", "miopen_conv"})
            v.try_emplace(key, "False");

        // Disabling a parent must also work when replaying a saved configuration.
        auto dependent = [&](const Str &key, bool available) {
            bool enabled = flag(key, true);
            v[key] = available && enabled ? "True" : "False";
        };
        dependent("async_upload", flag("uint8_input"));
        dependent("spatial3x3", flag("conv3x3"));
        dependent("grouped_split_k", flag("batched_gemm") && flag("split_k"));
        dependent("val_prefetch", flag("prefetch"));
    }
    // Check the actual architecture (including a checkpoint's embedded model)
    // before enabling a change to backward precision.
    void applyKernelDefaults(const Architecture &arch, int side, int batch, int precision,
                             const Str &gpuName, const Str &gpuArch) {
        bool wave = false;
#ifdef YOLO_GFX1100_WMMA
        wave = precision == 16 && batch > 1 && flag("batched_gemm");
#endif
        auto option = [&](const Str &key, bool enabled) {
            v.try_emplace(key, enabled ? "True" : "False");
        };
        option("wave_forward", wave);
        bool nano = arch.scale == "n" &&
                    (arch.family == "yolov8" || arch.family == "yolo11" || arch.family == "yolo26");
        bool supportedTask = arch.task == "detect" || arch.task == "segment" ||
                             arch.task == "pose" || arch.task == "obb";
        bool tuned = wave && nano && supportedTask && side == 640 && flag("wave_forward") && !flag("miopen_conv");
        option("amp_backward", tuned && flag("wave_dx", true) && flag("wave_dw", true));
        bool mixed = wave && flag("amp_backward");
        option("wave_dw", mixed);
        option("wave_dx", mixed);
        bool fast = mixed && flag("wave_dw") && flag("wave_dx") && tuned;
        for (auto key : {"async_gt", "defer_loss", "wave_bn", "direct_dx3x3"})
            option(key, fast);
        option("fused_bn", fast && flag("wave_bn"));
        option("padded3x3", fast && flag("spatial3x3"));
        option("wave_stride2", fast && flag("direct_dx3x3"));
        option("transpose_dx", fast);
        option("small_dx", fast && flag("direct_dx3x3"));

        // Paired runs on COCO/Keypoints (5000) and DOTA (1411). Resolve the
        // canonical model ID before the generic loader and Split-K defaults.
        if (flag("nano_defaults") && fast && batch == 8 && gpuArch == "gfx1100" &&
            gpuName == "AMD Radeon PRO W7900D") {
            static const map<Str, map<Str, Str>> presets = {
                {"yolo11n",      {{"batch_attention", "True"}, {"compact_c3k2", "True"}}},
                {"yolo26n",      {{"batch_attention", "True"}, {"loader_workers", "4"}}},
                {"yolo11n-seg",  {{"batch_attention", "True"}, {"compact_c3k2", "True"}}},
                {"yolo26n-seg",  {{"batch_attention", "True"}}},
                {"yolo11n-pose", {{"batch_attention", "True"}, {"split_k_budget", "128"}}},
                {"yolo26n-pose", {{"batch_attention", "True"}, {"packed_rle", "True"}}},
                {"yolov8n-obb",  {{"obb_tiles_mib", "1024"}}},
                {"yolo11n-obb",  {{"obb_tiles_mib", "1024"}}},
                {"yolo26n-obb",  {{"obb_tiles_mib", "1024"}, {"batch_attention", "True"}}},
            };
            if (auto it = presets.find(arch.id); it != presets.end())
                v.insert(it->second.begin(), it->second.end()); // Preserve explicit CLI/cfg values.
        }
        v.try_emplace("loader_workers", "8");
        v.try_emplace("split_k_budget", fast ? "64" : "0");
    }
    Str get(Str k, Str fallback = "") const {
        auto it = v.find(k);
        return it == v.end() ? fallback : it->second;
    }
    int integer(Str k, int fallback) const {
        if (!v.contains(k))
            return fallback;
        auto x = get(k);
        size_t n;
        int a = stoi(x, &n);
        require(n == x.size(), "expected integer " + k);
        return a;
    }
    float real(Str k, float fallback) const {
        if (!v.contains(k))
            return fallback;
        auto x = get(k);
        size_t n;
        float a = stof(x, &n);
        require(n == x.size() && std::isfinite(a), "invalid " + k);
        return a;
    }
    bool flag(Str k, bool fallback = false) const {
        if (!v.contains(k))
            return fallback;
        auto x = get(k);
        for (auto &c : x)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (x == "true" || x == "1")
            return true;
        if (x == "false" || x == "0")
            return false;
        throw runtime_error(k + " must be True/False");
    }
};
