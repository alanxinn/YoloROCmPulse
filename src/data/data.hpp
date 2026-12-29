#pragma once
#include "core/graph.hpp"
#include "data/paths.hpp"
#include "io/image.hpp"
#include "io/yaml.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <opencv2/imgproc.hpp>
#include <opencv2/geometry/2d.hpp>

struct Object {
    int b = 0, cls = 0;
    float x = 0, y = 0, w = 0, h = 0, angle = 0;
    float pts[3 * 64]{};
};
struct Batch {
    int n, S;
    V pixels, dense, masks, owner;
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
    // Upstream cfg/default.yaml: degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0, flipud=0.0,
    // bgr=0.0 (translate/scale are active by default upstream). scale is float-only (no tuple form).
    float degrees = 0, translate = .1f, scale = .5f, shear = 0, perspective = 0, flipud = 0, bgr = 0;
    Dataset(fs::path base, Str data, Str task) : task(task) {
        fs::path p = paths::fromUtf8(data);
        if (task == "classify") {
            root = fs::is_directory(p) ? p : base / "datasets" / p;
            map<Str, int> names;
            for (auto &e : fs::directory_iterator(root / "train"))
                if (e.is_directory())
                    names[paths::utf8(e.path().filename())] = 0;
            for (auto &[name, i] : names) {
                i = nc++;
                scan(root / "train" / paths::fromUtf8(name), train, i);
                auto sub = fs::exists(root / "val") ? "val" : "test";
                scan(root / sub / paths::fromUtf8(name), val, i);
            }
        } else {
            if (!fs::exists(p))
                p = base / "configs/datasets" / p;
            cfg = io::loadYaml(p);
            root = paths::fromUtf8(cfg["path"].as<Str>("."));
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
                        scan(root / paths::fromUtf8(n.as<Str>()), items);
                else
                    scan(root / paths::fromUtf8(v.as<Str>()), items);
            }
        }
        require(nc > 0 && !train.empty() && !val.empty(), "empty data or missing classes");
        for (auto list : {&train, &val})
            std::sort(list->begin(), list->end(), [](auto &a, auto &b) { return a.file < b.file; });
        cout << data << " train=" << train.size() << " val=" << val.size() << " nc=" << nc << endl;
    }
    void scan(fs::path p, vector<Item> &items, int c = -1) {
        if (p.extension() == ".txt") {
            std::ifstream in(p);
            Str line;
            while (getline(in, line)) {
                if (line.ends_with('\r'))
                    line.pop_back();
                if (!line.empty())
                    items.push_back({p.parent_path() / paths::fromUtf8(line), c});
            }
            return;
        }
        for (auto &e : fs::recursive_directory_iterator(p))
            if (e.is_regular_file()) {
                Str ext = paths::utf8(e.path().extension());
                for (char &v : ext)
                    v = static_cast<char>(std::tolower(static_cast<unsigned char>(v)));
                if (set<Str>{".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}.contains(ext))
                    items.push_back({e.path(), c});
            }
    }
    void sample(Item item, int b, Batch &out, cv::Mat &canvas, int side, int ox, int oy, bool aug,
                mt19937 &rng) {
        int S = out.S;
        auto uniform = [&]() { return std::generate_canonical<float, 24>(rng); };
        bool mirror = aug && uniform() < fliplr && (task != "pose" || !flip.empty());
        // Upstream RandomFlip(direction="vertical", p=flipud, flip_idx) (augment.py:1476); pose without flip_idx
        // disables both flips (augment.py:2857-2860). Draw taken only when flipud > 0 so the default RNG stream is
        // unchanged (bit-identical reproduction when the feature is off).
        bool flipv = flipud > 0 && aug && uniform() < flipud && (task != "classify") && (task != "pose" || !flip.empty());
        cv::Mat im = io::readImage(item.file);
        require(!im.empty(), "invalid image " + paths::utf8(item.file));
        if (mirror)
            cv::flip(im, im, 1);
        if (flipv)
            cv::flip(im, im, 0);
        float sc = side / float(max(im.rows, im.cols));
        int W = max(1, int(round(im.cols * sc))), H = max(1, int(round(im.rows * sc)));
        if (task == "classify")
            W = H = side;
        int L = ox + (side - W) / 2, U = oy + (side - H) / 2;
        cv::Rect roi(L, U, W, H);
        cv::resize(im, canvas(roi), {W, H});
        // Mosaic tiles use independent local transforms. Share the matrix and output extent with dense targets.
        bool affine = aug && task != "classify" && (degrees || translate || scale || shear || perspective);
        cv::Matx33f M = cv::Matx33f::eye();
        float zoom = 1;
        auto warp = [&](const cv::Mat &src, int interpolation, cv::Scalar border) {
            cv::Mat dst;
            if (perspective)
                cv::warpPerspective(src, dst, M, {side, side}, interpolation, cv::BORDER_CONSTANT, border);
            else
                cv::warpAffine(src, dst, cv::Mat(M).rowRange(0, 2), {side, side}, interpolation,
                               cv::BORDER_CONSTANT, border);
            return dst;
        };
        if (affine) {
            cv::Matx33f C = cv::Matx33f::eye(), P = cv::Matx33f::eye(), R = cv::Matx33f::eye(),
                       Sh = cv::Matx33f::eye(), T = cv::Matx33f::eye();
            C(0, 2) = -side / 2.f;
            C(1, 2) = -side / 2.f;
            if (perspective) {
                // Reject draws whose projective horizon intersects this tile.
                for (int attempt = 0; ; attempt++) {
                    require(attempt < 64, "perspective too large for image size");
                    P(2, 0) = (uniform() * 2 - 1) * perspective;
                    P(2, 1) = (uniform() * 2 - 1) * perspective;
                    if ((fabsf(P(2, 0)) + fabsf(P(2, 1))) * side * .5f < .999f)
                        break;
                }
            }
            float angle = degrees ? (uniform() * 2 - 1) * degrees * float(CV_PI) / 180 : 0;
            if (scale)
                zoom = 1 + (uniform() * 2 - 1) * scale;
            R(0, 0) = R(1, 1) = zoom * cosf(angle);
            R(0, 1) = zoom * sinf(angle);
            R(1, 0) = -R(0, 1);
            if (shear) {
                Sh(0, 1) = tanf(float((uniform() * 2 - 1) * shear) * float(CV_PI) / 180);
                Sh(1, 0) = tanf(float((uniform() * 2 - 1) * shear) * float(CV_PI) / 180);
            }
            if (translate) {
                T(0, 2) = (0.5f + float((uniform() * 2 - 1) * translate)) * side;
                T(1, 2) = (0.5f + float((uniform() * 2 - 1) * translate)) * side;
            } else {
                T(0, 2) = T(1, 2) = side / 2.f;
            }
            M = T * Sh * R * P * C;
            cv::Mat region = canvas(cv::Rect(ox, oy, side, side));
            warp(region, cv::INTER_LINEAR, cv::Scalar::all(114)).copyTo(region);
        }
        auto X = [&](float a) { return L + (mirror ? 1 - a : a) * W; };
        auto Y = [&](float a) { return U + (flipv ? 1 - a : a) * H; };
        // Homogeneous coordinates are local to the tile.
        auto A = [&](float &x, float &y) {
            if (!affine)
                return;
            float u = x - ox, v = y - oy;
            float w = M(2, 0) * u + M(2, 1) * v + M(2, 2);
            require(w > 1e-6f, "singular perspective transform, reduce perspective or imgsz");
            x = (M(0, 0) * u + M(0, 1) * v + M(0, 2)) / w + ox;
            y = (M(1, 0) * u + M(1, 1) * v + M(1, 2)) / w + oy;
        };
        if (item.label >= 0) {
            out.dense[b] = item.label;
            return;
        }
        if (task == "semantic" || task == "depth") {
            bool dep = task == "depth";
            fs::path p = dataset::labelPath(item.file, dep ? "depth" : cfg["masks_dir"].as<Str>("masks"), ".png");
            auto mask = io::readImage(p, cv::IMREAD_UNCHANGED);
            require(!mask.empty() && mask.type() == (dep ? CV_16UC1 : CV_8UC1),
                    "invalid target " + paths::utf8(p));
            if (mirror || flipv)
                cv::flip(mask, mask, mirror && flipv ? -1 : (flipv ? 0 : 1));
            cv::resize(mask, mask, {W, H}, 0, 0, cv::INTER_NEAREST);
            // Map labels before padding so a semantic ignore pixel stays 255 even with a custom LUT.
            cv::Scalar pad = cv::Scalar::all(dep ? 0 : 255);
            cv::Mat target(side, side, CV_32F, pad);
            for (int r = 0; r < H; r++)
                for (int c = 0; c < W; c++)
                    target.at<float>(r + U - oy, c + L - ox) =
                        dep ? mask.at<uint16_t>(r, c) / depthScale : lut[mask.at<unsigned char>(r, c)];
            if (affine)
                target = warp(target, cv::INTER_NEAREST, pad);
            cv::Mat dense(S, S, CV_32F, out.dense.data() + size_t(b) * S * S);
            target.copyTo(dense(cv::Rect(ox, oy, side, side)));
            return;
        }
        auto path = dataset::labelPath(item.file, "labels", ".txt");
        std::ifstream f(path);
        Str line;
        while (getline(f, line)) {
            std::istringstream is(line);
            Object o;
            o.b = b;
            if (!(is >> o.cls))
                continue;
            require(o.cls >= 0 && o.cls < nc, "invalid class " + paths::utf8(path));
            V v;
            float u;
            while (is >> u) {
                require(std::isfinite(u), "nonfinite label");
                v.push_back(u);
            }
            auto clip = [&](float &x, float &y) {
                x = std::clamp(x, float(ox), float(ox + side));
                y = std::clamp(y, float(oy), float(oy + side));
            };
            auto keep = [&](float w, float h, float area, float threshold) {
                return w > 2 && h > 2 && w * h > threshold * area * zoom * zoom;
            };
            if (task == "segment" || task == "obb" || (task == "detect" && v.size() > 4)) {
                require(v.size() >= 6 && v.size() % 2 == 0, "invalid polygon " + paths::utf8(path));
                vector<cv::Point2f> pts;
                vector<cv::Point> poly;
                float x0 = S, y0 = S, x1 = 0, y1 = 0;
                float left = S, top = S, right = 0, bottom = 0;
                for (int i = 0; i < int(v.size()); i += 2) {
                    float x = X(v[i]), y = Y(v[i + 1]);
                    left = min(left, x);
                    right = max(right, x);
                    top = min(top, y);
                    bottom = max(bottom, y);
                    A(x, y);
                    if (task == "segment")
                        poly.emplace_back(cv::saturate_cast<int>(floor((x - ox) / 4)),
                                          cv::saturate_cast<int>(floor((y - oy) / 4)));
                    if (affine)
                        clip(x, y);
                    pts.emplace_back(x, y);
                    x0 = min(x0, x);
                    y0 = min(y0, y);
                    x1 = max(x1, x);
                    y1 = max(y1, y);
                }
                o.x = (x0 + x1) / 2;
                o.y = (y0 + y1) / 2;
                o.w = x1 - x0;
                o.h = y1 - y0;
                if (affine && !keep(o.w, o.h, (right - left) * (bottom - top), .01f))
                    continue;
                if (task == "obb") {
                    auto r = cv::minAreaRect(pts);
                    o.x = r.center.x;
                    o.y = r.center.y;
                    o.w = r.size.width;
                    o.h = r.size.height;
                    if (affine && (o.w <= 0 || o.h <= 0))
                        continue;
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
                    cv::Mat tile = mask(cv::Rect(ox / 4, oy / 4, side / 4, side / 4));
                    cv::fillPoly(tile, vector<vector<cv::Point>>{poly}, 1);
                    if (affine && !cv::countNonZero(tile)) {
                        out.masks.resize(off);
                        continue;
                    }
                }
            } else {
                require(v.size() == 4 + (task == "pose" ? nk * dim : 0), "label shape " + paths::utf8(path));
                o.x = X(v[0]);
                o.y = Y(v[1]);
                o.w = W * v[2];
                o.h = H * v[3];
                require(o.w >= 0 && o.h >= 0, "negative box");
                if (affine) {
                    // Upstream maps box corners through M; output stays axis-aligned -> AABB of transformed corners
                    float cx[4] = {o.x - o.w / 2, o.x + o.w / 2, o.x - o.w / 2, o.x + o.w / 2};
                    float cy[4] = {o.y - o.h / 2, o.y - o.h / 2, o.y + o.h / 2, o.y + o.h / 2};
                    float nx0 = 1e9f, ny0 = 1e9f, nx1 = -1e9f, ny1 = -1e9f;
                    for (int k = 0; k < 4; k++) {
                        A(cx[k], cy[k]);
                        nx0 = min(nx0, cx[k]);
                        nx1 = max(nx1, cx[k]);
                        ny0 = min(ny0, cy[k]);
                        ny1 = max(ny1, cy[k]);
                    }
                    clip(nx0, ny0);
                    clip(nx1, ny1);
                    if (!keep(nx1 - nx0, ny1 - ny0, o.w * o.h, .1f))
                        continue;
                    o.x = (nx0 + nx1) / 2;
                    o.y = (ny0 + ny1) / 2;
                    o.w = nx1 - nx0;
                    o.h = ny1 - ny0;
                }
                if (task == "pose")
                    for (int j = 0; j < nk; j++) {
                        int index = mirror ? flip.at(j) : j;
                        if (flipv)
                            index = flip.at(index);
                        int k = 4 + index * dim;
                        float x = X(v[k]), y = Y(v[k + 1]);
                        A(x, y);
                        bool visible = x >= ox && x <= ox + side && y >= oy && y <= oy + side;
                        o.pts[j * 3] = x;
                        o.pts[j * 3 + 1] = y;
                        o.pts[j * 3 + 2] = visible ? (dim == 3 ? v[k + 2] : 1) : 0;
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
        if (task == "segment")
            out.owner.resize(size_t(n) * (S / 4) * (S / 4));
        auto rand01 = [&]() { return std::generate_canonical<float, 24>(rng); };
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
            if (task == "segment") {
                // Upstream overlap_mask=True default (cfg/default.yaml): a per-image index mask where the owner of a
                // pixel is the smallest-area instance covering it (data/utils.py polygons2masks_overlap rasterizes
                // in area-descending order so smaller instances overwrite larger ones; area there = rasterized
                // pixel count). Values = global GT index + 1; built after mosaic/mixup so merged objects of this
                // image all compete, mirroring upstream where Format runs on the final merged instances.
                int mh = (S / 4) * (S / 4), off = b * mh;
                vector<pair<int, float>> order;
                for (int k = 0; k < int(out.gt.size()); k++)
                    if (out.gt[k].b == b) {
                        float area = 0;
                        for (int p = 0; p < mh; p++)
                            area += out.masks[k * mh + p] > 0;
                        order.push_back({k, area});
                    }
                std::stable_sort(order.begin(), order.end(), [](auto &u, auto &v) { return u.second > v.second; });
                for (auto &e : order)
                    for (int p = 0; p < mh; p++)
                        if (out.masks[e.first * mh + p] > 0)
                            out.owner[off + p] = e.first + 1;
            }
            if (aug && (hsv_h || hsv_s || hsv_v)) {
                cv::cvtColor(im, im, cv::COLOR_BGR2HSV);
                int h = (rand01() * 2 - 1) * 180 * hsv_h;
                float s = 1 + (rand01() * 2 - 1) * hsv_s, v = 1 + (rand01() * 2 - 1) * hsv_v;
                for (auto it = im.begin<cv::Vec3b>(); it != im.end<cv::Vec3b>(); it++) {
                    auto &a = *it;
                    a[0] = (a[0] + h + 180) % 180;
                    a[1] = cv::saturate_cast<unsigned char>(a[1] * s);
                    a[2] = cv::saturate_cast<unsigned char>(a[2] * v);
                }
                cv::cvtColor(im, im, cv::COLOR_HSV2BGR);
            }
            // Upstream Format._format_img (augment.py:2478): images load BGR and are reversed to RGB unless drawn
            // with probability bgr (train-only: dataset.py bgr=hyp.bgr if augment else 0). Drawn only when bgr > 0.
            bool stayBGR = aug && bgr > 0 && rand01() < bgr;
            for (int i = 0; i < S * S; i++)
                for (int j = 0; j < 3; j++)
                    out.pixels[(b * 3 + j) * S * S + i] = im.data[i * 3 + (stayBGR ? j : 2 - j)] / 255.f;
        }
        return out;
    }
};
