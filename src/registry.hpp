#pragma once
#include "core.hpp"
struct Spec {
    Str suffix, data;
};
const map<Str, Spec> tasks = {
    {"detect", {"", "coco8.yaml"}},          {"pose", {"-pose", "coco8-pose.yaml"}},
    {"segment", {"-seg", "coco8-seg.yaml"}}, {"obb", {"-obb", "dota8.yaml"}},
    {"classify", {"-cls", "imagenet10"}},    {"semantic", {"-sem", "cityscapes8.yaml"}},
    {"depth", {"-depth", "depth8.yaml"}}};
struct Family {
    Str dir;
    bool legacy, end2end, available;
};
const map<Str, Family> families = {{"yolov8", {"v8", true, false, true}},
                                   {"yolo11", {"11", false, false, true}},
                                   {"yolo26", {"26", false, true, true}},
                                   {"yolo27", {"27", false, false, false}}};
struct Architecture {
    Str family, scale, task, id;
    Family info;
    YAML::Node cfg;
    Architecture(fs::path root, Str model) {
        id = fs::path(model).stem().string();
        for (auto &[k, v] : families)
            if (id.starts_with(k)) {
                family = k;
                info = v;
            }
        require(!family.empty(), "use standard YOLO model name");
        require(info.available, "YOLO27 reserved, no implementation");
        scale = id.substr(family.size(), 1);
        require(scale.size() && Str("nsmlx").find(scale) != Str::npos, "bad scale");
        for (auto &[k, v] : tasks)
            if (id == family + scale + v.suffix)
                task = k;
        require(!task.empty(), "unknown task suffix");
        fs::path path = root / "configs/models" / info.dir / (family + tasks.at(task).suffix + ".yaml");
        if (model.ends_with(".yaml") && fs::exists(model))
            path = model;
        require(fs::exists(path), "unsupported model/task " + id);
        cfg = YAML::LoadFile(path.string());
    }
};
struct Predictions {
    vector<T> many, one;
    T proto, dense, aux;
};
