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
            "loader_workers", "cache_labels", "parallel_bn", "amp_backward", "split_k",
            "grouped_split_k", "split_k_budget",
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
        v.try_emplace("loader_workers", "8");
        v.try_emplace("split_k_budget", "0");
        for (auto key : {"prefetch", "cache_labels", "hsv_lut", "uint8_input", "batched_gemm",
                         "parallel_tal", "parallel_bn", "split_k", "cache_weights", "direct_grad",
                         "conv3x3", "reuse_workspace"})
            v.try_emplace(key, "True");
        for (auto key : {"amp_backward", "hip_graph", "miopen_conv"})
            v.try_emplace(key, "False");

        // Disabling a parent must also work when replaying a saved configuration.
        auto dependent = [&](const Str &key, bool available) {
            bool enabled = flag(key, true);
            v[key] = available && enabled ? "True" : "False";
        };
        dependent("async_upload", flag("uint8_input"));
        dependent("spatial3x3", flag("conv3x3"));
        dependent("grouped_split_k", flag("batched_gemm") && flag("split_k"));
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
