#pragma once
#include "model.hpp"
struct Object {
    int b = 0, cls = 0;
    float x = 0, y = 0, w = 0, h = 0, angle = 0;
    float pts[3 * 64]{};
};
struct Batch {
    int n, S;
    V pixels, dense, masks;
    vector<Object> gt;
    T input(Graph &g) const {
        auto t = g.tensor(n, 3, S, S, false);
        writegpu(t.x, pixels);
        return t;
    }
};
struct Item {
    fs::path file;
    int label = -1;
};
struct Dataset {
    Str task;
    fs::path root;
    int nc = 0, nk = 17, dim = 3;
    YAML::Node cfg;
    vector<Item> train, val;
    vector<int> flip;
    int lut[256];
    float depthScale = 1000;
    float fliplr = .5f, hsv_h = .015f, hsv_s = .7f, hsv_v = .4f, mosaic = 0, mixup = 0;
    Dataset(fs::path base, Str data, Str task) : task(task) {
        fs::path p = data;
        if (task == "classify") {
            root = fs::is_directory(p) ? p : base / "datasets" / p;
            map<Str, int> names;
            for (auto &e : fs::directory_iterator(root / "train"))
                if (e.is_directory())
                    names[e.path().filename().string()] = 0;
            for (auto &[name, i] : names) {
                i = nc++;
                scan(root / "train" / name, train, i);
                auto sub = fs::exists(root / "val") ? "val" : "test";
                scan(root / sub / name, val, i);
            }
        } else {
            if (!fs::exists(p))
                p = base / "configs/datasets" / data;
            cfg = YAML::LoadFile(p.string());
            root = cfg["path"].as<Str>(".");
            if (root.is_relative()) {
                auto local = p.parent_path() / root;
                root = fs::exists(local / "images") ? local : base / "datasets" / root;
            }
            nc = cfg["nc"].as<int>(int(cfg["names"].size()));
            if (cfg["kpt_shape"]) {
                nk = cfg["kpt_shape"][0].as<int>();
                dim = cfg["kpt_shape"][1].as<int>();
            }
            require(nk > 0 && nk <= 64 && (dim == 2 || dim == 3), "invalid keypoint shape");
            if (cfg["flip_idx"])
                flip = cfg["flip_idx"].as<vector<int>>();
            if (!flip.empty()) {
                require(flip.size() == nk, "flip_idx mismatch");
                for (auto f : flip)
                    require(f >= 0 && f < nk, "bad flip index");
            }
            depthScale = cfg["depth_scale"].as<float>(1000);
            for (int i = 0; i < 256; i++)
                lut[i] = cfg["label_mapping"] ? 255 : i;
            if (cfg["label_mapping"])
                for (auto kv : cfg["label_mapping"]) {
                    int i = kv.first.as<int>();
                    if (i >= 0 && i < 256)
                        lut[i] = kv.second.as<int>(255);
                }
            for (auto split : {"train", "val"}) {
                auto v = cfg[split];
                auto &items = Str(split) == "train" ? train : val;
                if (v.IsSequence())
                    for (auto n : v)
                        scan(root / n.as<Str>(), items);
                else
                    scan(root / v.as<Str>(), items);
            }
        }
        require(nc > 0 && !train.empty() && !val.empty(), "empty data or missing classes");
        for (auto list : {&train, &val})
            sort(list->begin(), list->end(), [](auto &a, auto &b) { return a.file < b.file; });
        cout << data << " train=" << train.size() << " val=" << val.size() << " nc=" << nc << endl;
    }
    void scan(fs::path p, vector<Item> &items, int c = -1) {
        if (p.extension() == ".txt") {
            ifstream in(p);
            Str line;
            while (getline(in, line))
                if (!line.empty())
                    items.push_back({p.parent_path() / line, c});
            return;
        }
        for (auto &e : fs::recursive_directory_iterator(p))
            if (e.is_regular_file()) {
                Str ext = e.path().extension();
                for (char &v : ext)
                    v = tolower(v);
                if (set<Str>{".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}.contains(ext))
                    items.push_back({e.path(), c});
            }
    }
    fs::path label(fs::path image, Str dir, Str ext) {
        Str s = fs::absolute(image).string();
        size_t i = s.rfind("/images/");
        if (i != Str::npos)
            s.replace(i, 8, "/" + dir + "/");
        return fs::path(s).replace_extension(ext);
    }
    void sample(Item item, int b, Batch &out, cv::Mat &canvas, int side, int ox, int oy, bool aug,
                mt19937 &rng) {
        int S = out.S;
        auto uniform = [&]() { return generate_canonical<float, 24>(rng); };
        bool mirror = aug && uniform() < fliplr && (task != "pose" || !flip.empty());
        cv::Mat im = cv::imread(item.file);
        require(!im.empty(), "invalid image " + item.file.string());
        if (mirror)
            cv::flip(im, im, 1);
        float sc = side / float(max(im.rows, im.cols));
        int W = max(1, int(round(im.cols * sc))), H = max(1, int(round(im.rows * sc)));
        if (task == "classify")
            W = H = side;
        int L = ox + (side - W) / 2, U = oy + (side - H) / 2;
        cv::Rect roi(L, U, W, H);
        cv::resize(im, canvas(roi), {W, H});
        auto X = [&](float a) { return L + (mirror ? 1 - a : a) * W; };
        auto Y = [&](float a) { return U + a * H; };
        if (item.label >= 0) {
            out.dense[b] = item.label;
            return;
        }
        if (task == "semantic" || task == "depth") {
            bool dep = task == "depth";
            fs::path p = label(item.file, dep ? "depth" : cfg["masks_dir"].as<Str>("masks"), ".png");
            auto mask = cv::imread(p, cv::IMREAD_UNCHANGED);
            require(!mask.empty() && mask.type() == (dep ? CV_16UC1 : CV_8UC1),
                    "invalid target " + p.string());
            if (mirror)
                cv::flip(mask, mask, 1);
            cv::resize(mask, mask, {W, H}, 0, 0, cv::INTER_NEAREST);
            for (int r = 0; r < H; r++)
                for (int c = 0; c < W; c++)
                    out.dense[(b * S + r + U) * S + L + c] =
                        dep ? mask.at<uint16_t>(r, c) / depthScale : lut[mask.at<uchar>(r, c)];
            return;
        }
        auto path = label(item.file, "labels", ".txt");
        ifstream f(path);
        Str line;
        while (getline(f, line)) {
            istringstream is(line);
            Object o;
            o.b = b;
            if (!(is >> o.cls))
                continue;
            require(o.cls >= 0 && o.cls < nc, "invalid class " + path.string());
            V v;
            float u;
            while (is >> u) {
                require(isfinite(u), "nonfinite label");
                v.push_back(u);
            }
            if (task == "segment" || task == "obb" || (task == "detect" && v.size() > 4)) {
                require(v.size() >= 6 && v.size() % 2 == 0, "invalid polygon " + path.string());
                vector<cv::Point2f> pts;
                vector<cv::Point> poly;
                float x0 = S, y0 = S, x1 = 0, y1 = 0;
                for (int i = 0; i < int(v.size()); i += 2) {
                    float x = X(v[i]), y = Y(v[i + 1]);
                    pts.emplace_back(x, y);
                    poly.emplace_back(int(x / 4), int(y / 4));
                    x0 = min(x0, x);
                    y0 = min(y0, y);
                    x1 = max(x1, x);
                    y1 = max(y1, y);
                }
                o.x = (x0 + x1) / 2;
                o.y = (y0 + y1) / 2;
                o.w = x1 - x0;
                o.h = y1 - y0;
                if (task == "obb") {
                    auto r = cv::minAreaRect(pts);
                    o.x = r.center.x;
                    o.y = r.center.y;
                    o.w = r.size.width;
                    o.h = r.size.height;
                    o.angle = r.angle * CV_PI / 180;
                    while (o.angle < 0) {
                        swap(o.w, o.h);
                        o.angle += CV_PI / 2;
                    }
                    while (o.angle >= CV_PI / 2) {
                        swap(o.w, o.h);
                        o.angle -= CV_PI / 2;
                    }
                }
                if (task == "segment") {
                    int m = S / 4, off = out.masks.size();
                    out.masks.resize(off + m * m);
                    cv::Mat mask(m, m, CV_32F, out.masks.data() + off);
                    cv::fillPoly(mask, vector<vector<cv::Point>>{poly}, 1);
                }
            } else {
                require(v.size() == 4 + (task == "pose" ? nk * dim : 0), "label shape " + path.string());
                o.x = X(v[0]);
                o.y = Y(v[1]);
                o.w = W * v[2];
                o.h = H * v[3];
                if (task == "pose")
                    for (int j = 0; j < nk; j++) {
                        int k = 4 + (mirror && !flip.empty() ? flip.at(j) : j) * dim;
                        o.pts[j * 3] = X(v[k]);
                        o.pts[j * 3 + 1] = Y(v[k + 1]);
                        o.pts[j * 3 + 2] = dim == 3 ? v[k + 2] : 1;
                    }
            }
            require(o.w >= 0 && o.h >= 0, "negative box");
            out.gt.push_back(o);
        }
    }
    Batch batch(const vector<Item> &list, int pos, int count, int S, bool aug, mt19937 &rng) {
        int n = min(count, int(list.size()) - pos);
        Batch out{n, S};
        out.pixels.resize(size_t(n) * 3 * S * S);
        out.dense.resize(task == "classify" ? n : (task == "semantic" || task == "depth" ? n * S * S : 0),
                         task == "semantic" ? 255 : 0);
        auto rand01 = [&]() { return generate_canonical<float, 24>(rng); };
        for (int b = 0; b < n; b++) {
            bool multi = task == "detect" || task == "segment" || task == "pose" || task == "obb";
            cv::Mat im(S, S, CV_8UC3, cv::Scalar::all(114));
            if (multi && aug && rand01() < mosaic) {
                for (int z = 0; z < 4; z++)
                    sample(list[z ? rng() % list.size() : pos + b], b, out, im, S / 2, (z % 2) * S / 2,
                           z / 2 * S / 2, aug, rng);
            } else
                sample(list[pos + b], b, out, im, S, 0, 0, aug, rng);
            if (multi && aug && rand01() < mixup) {
                cv::Mat second(S, S, CV_8UC3, cv::Scalar::all(114));
                sample(list[rng() % list.size()], b, out, second, S, 0, 0, aug, rng);
                cv::addWeighted(im, .5, second, .5, 0, im);
            }
            if (aug && (hsv_h || hsv_s || hsv_v)) {
                cv::cvtColor(im, im, cv::COLOR_BGR2HSV);
                int h = (rand01() * 2 - 1) * 180 * hsv_h;
                float s = 1 + (rand01() * 2 - 1) * hsv_s, v = 1 + (rand01() * 2 - 1) * hsv_v;
                for (auto it = im.begin<cv::Vec3b>(); it != im.end<cv::Vec3b>(); it++) {
                    auto &a = *it;
                    a[0] = (a[0] + h + 180) % 180;
                    a[1] = cv::saturate_cast<uchar>(a[1] * s);
                    a[2] = cv::saturate_cast<uchar>(a[2] * v);
                }
                cv::cvtColor(im, im, cv::COLOR_HSV2BGR);
            }
            for (int i = 0; i < S * S; i++)
                for (int j = 0; j < 3; j++)
                    out.pixels[(b * 3 + j) * S * S + i] = im.data[i * 3 + 2 - j] / 255.f;
        }
        return out;
    }
};
