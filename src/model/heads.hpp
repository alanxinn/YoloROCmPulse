#pragma once

inline T Network::towerTail(T x, const Str &p, int h, int out, float init) {
    return g.raw(cv(x, p + ".1", h, 3), p + ".2", out, 1, 1, false, true, init);
}
inline T Network::tower(T x, Str p, int h, int out, float init) {
    return towerTail(cv(x, p + ".0", h, 3), p, h, out, init);
}
inline vector<T> Network::detect(vector<T> xs, Str p, bool one) {
    int ch = xs[0].c, R = e2e ? 1 : 16, c2 = max({16, ch / 4, 4 * R}), c3 = max(ch, min(nc, 100));
    vector<T> out;
    for (int i = 0; i < int(xs.size()); i++) {
        auto x = one ? xs[i].detached() : xs[i];
        Str b = p + (one ? ".one2one_cv" : ".cv"), j = "." + to_string(i);
        Str boxName = b + "2" + j, name = b + "3" + j;
        T box, cls;
        float bias = logf(5.f / nc / powf(640.f / (8 << i), 2));
        // Preserve parameter creation order at initialization. Only legacy
        // heads use the same dense 3x3 input for both branches.
        if (legacy && g.shareHeadCols && g.train && !g.miopenConv &&
            g.params.contains(name + ".0.conv.weight")) {
            Graph::HeadColumns cols;
            T boxFirst = g.conv(x, boxName + ".0", c2, 3, 1, true, false, &cols);
            T clsFirst = g.conv(x, name + ".0", c3, 3, 1, true, false, &cols);
            box = towerTail(boxFirst, boxName, c2, 4 * R, 1);
            cls = towerTail(clsFirst, name, c3, nc, bias);
        } else {
            box = tower(x, boxName, c2, 4 * R, 1);
            if (legacy)
                cls = tower(x, name, c3, nc, bias);
        }
        if (!legacy) {
            T u = x;
            for (int z = 0; z < 2; z++) {
                Str f = name + "." + to_string(z);
                u = cv(cv(u, f + ".0", u.c, 3, 1, true, true), f + ".1", c3);
            }
            cls = g.raw(u, name + ".2", nc, 1, 1, false, true, bias);
        }
        vector<T> parts = {box, cls};
        if (task != "detect") {
            int channels = task == "segment" ? 32 : task == "obb" ? 1 : nk * dim;
            Str f = b + "4" + j;
            if (task == "pose" && e2e) {
                int h = max(ch / 4, nk * (dim + 2));
                T u = cv(cv(x, f + ".0", h, 3), f + ".1", h, 3);
                parts.push_back(g.raw(u, b + "4_kpts" + j, channels));
                parts.push_back(g.raw(u, b + "4_sigma" + j, nk * 2));
            } else
                parts.push_back(tower(x, f, max(ch / 4, channels), channels));
        }
        out.push_back(g.cat(parts));
    }
    return out;
}
inline Predictions Network::head(vector<T> xs, Str p, YAML::Node a) {
    Predictions pred;
    T x = xs[0];
    int c = x.c;
    if (task == "classify") {
        pred.dense =
            g.raw(g.pool(cv(x, p + ".conv", 1280), true), p + ".linear", nc, 1, 1, false, true, 0, true);
        return pred;
    }
    if (task == "semantic") {
        pred.dense = g.raw(cv(x, p + ".classifier.0", c, 3), p + ".classifier.1", nc);
        pred.aux = g.raw(cv(xs[1], p + ".aux_head.0", c, 3), p + ".aux_head.1", nc);
        return pred;
    }
    if (task == "depth") {
        int m = a[0].as<int>();
        T f;
        for (int i = 2; i >= 0; i--) {
            Str j = to_string(i);
            T u = cv(xs[i], p + ".proj." + j, m);
            if (i == 2)
                f = u;
            else {
                f = g.add(u, g.up(f, 2, true));
                f = cv(cv(f, p + ".refine." + j + ".0", m, 3), p + ".refine." + j + ".1", m, 3);
            }
        }
        f = g.transpose(cv(f, p + ".head.0", m / 2, 3), p + ".head.1");
        pred.dense = g.raw(cv(f, p + ".head.2", m / 4, 3), p + ".head.3", 1, 1, 1, false, true, .182f);
        g.param(p + ".cal_a", {1}, 1, false);
        g.param(p + ".cal_b", {1}, 0, false);
        return pred;
    }
    if (task == "pose" && e2e)
        for (Str kind : {"s", "t"})
            for (int i = 0; i < 6; i++)
                for (int l = 0; l < 3; l++) {
                    Str f = p + ".flow_model." + kind + "." + to_string(i) + "." + to_string(l * 2);
                    int out = l == 2 ? 2 : 64;
                    g.param(f + ".weight", {out, l ? 64 : 2}, .002f, true, true);
                    g.param(f + ".bias", {out});
                }
    pred.many = detect(xs, p, false);
    if (e2e)
        pred.one = detect(xs, p, true);
    if (task == "segment") {
        Str f = p + ".proto";
        int h = scale(a[2].as<int>());
        T u = x;
        if (e2e) {
            for (int j = 1; j < 3; j++)
                u = g.add(u, g.up(cv(xs[j], f + ".feat_refine." + to_string(j - 1), c), 1 << j));
            pred.aux = tower(u, f + ".semseg", h, nc);
            u = cv(u, f + ".feat_fuse", h, 3);
        }
        u = g.transpose(cv(u, f + ".cv1", h, 3), f + ".upsample");
        pred.proto = cv(cv(u, f + ".cv2", h, 3), f + ".cv3", 32);
    }
    return pred;
}
