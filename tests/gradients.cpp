#include "model/model.hpp"
#include "platform/Platform.hpp"

// Compare the input directional derivative with a symmetric difference.
int main() {
    try {
        Device dev(0);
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
