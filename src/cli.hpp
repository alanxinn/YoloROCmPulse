#pragma once
#include "model.hpp"
struct Args {
    map<Str, Str> v;
    Str task, mode;
    bool help = false;
    Args(int argc, char **argv) {
        set<Str> keys = {
            "model",    "data",     "epochs",      "batch",        "imgsz",      "device",        "project",
            "name",     "exist_ok", "resume",      "optimizer",    "lr0",        "lrf",           "cos_lr",
            "amp",      "ema",      "momentum",    "weight_decay", "clip",       "accumulate",    "seed",
            "patience", "save",     "save_period", "val",          "pretrained", "warmup_epochs", "hsv_h",
            "hsv_s",    "hsv_v",    "fliplr",      "mosaic",       "mixup",      "close_mosaic",  "box",
            "cls",      "dfl",      "pose",        "kobj",         "workers",    "augment",       "task",
            "mode",     "fraction", "freeze",      "nbs",          "dgrad",      "dlog",          "dlam",
            "angle",    "rle"};
        for (int i = 1; i < argc; i++) {
            Str s = argv[i];
            auto pos = s.find('=');
            if (s == "help" || s == "--help" || s == "-h") {
                help = true;
                return;
            }
            if (s.starts_with("cfg=")) {
                auto cfg = YAML::LoadFile(s.substr(4));
                for (auto kv : cfg)
                    if (!kv.second.IsNull())
                        v[kv.first.as<Str>()] = kv.second.as<Str>();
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
        help = argc == 1;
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
        require(n == x.size() && isfinite(a), "invalid " + k);
        return a;
    }
    bool flag(Str k, bool fallback = false) const {
        if (!v.contains(k))
            return fallback;
        auto x = get(k);
        for (auto &c : x)
            c = tolower(c);
        if (x == "true" || x == "1")
            return true;
        if (x == "false" || x == "0")
            return false;
        throw runtime_error(k + " must be True/False");
    }
};
