#pragma once
#include "data/data.hpp"
#include <chrono>
#include <fstream>
#include <string_view>

// Reuse event pairs on the default stream. Collect only after the existing
// loss/norm readback or epoch fence, never insert a per-stage fence.
struct TrainProfile {
    using Clock = std::chrono::steady_clock;
    enum Stage { Upload, Forward, LossTotal, Tal, Backward, OptimizerEMA, MaskRank, MaskLoss, RLE, Count };
    struct Span {
        gpu::Event start, stop;
        Stage stage;
    };
    vector<unique_ptr<Span>> spans;
    size_t pending = 0;
    double ms[Count]{};
    LoaderStats loader;
    double prepare = 0, wait = 0, validation = 0, checkpoint = 0;
    static double since(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    Span *begin(Stage stage) {
        if (pending == spans.size())
            spans.push_back(make_unique<Span>());
        auto *s = spans[pending++].get();
        s->stage = stage;
        s->start.record();
        return s;
    }
    void collect(bool keepLast = false) {
        if (!pending) return;
        size_t completed = pending - size_t(keepLast);
        for (size_t i = 0; i < completed; ++i) {
            auto &s = *spans[i];
            ms[s.stage] += s.stop.elapsedMs(s.start);
        }
        if (keepLast) swap(spans[0], spans[completed]);
        pending = size_t(keepLast);
    }
    static void writeLayers(std::ofstream &out, const Graph &g, int epoch, int batch) {
        // A single fence per sampled batch, never a fence between layers.
        syncGPU();
        for (size_t i = 0; i < g.measured; ++i) {
            auto &t = *g.timings[i];
            out << epoch << ',' << batch << ',' << t.name << ',' << t.kind << ',' << t.n
                << ',' << t.channels << ',' << t.h << ',' << t.w << ',' << t.out << ',' << t.kernel
                << ',' << t.stride << ',' << t.end.elapsedMs(t.start) << ',' << t.gradEnd.elapsedMs(t.gradStart) << ',' << t.path
                << ',' << t.weightBatches << ',' << t.waveWeights << ',' << t.inputBatches
                << ',' << t.waveInputs << ',' << t.columnBytes << ',' << t.scratchBytes << '\n';
        }
        require(out.good(), "cannot write layers.csv");
    }
    void write(std::ofstream &out, int epoch, int batches, int images, double trainMs) const {
        out << epoch << ',' << batches << ',' << images << ',' << trainMs << ',' << images * 1000. / trainMs
            << ',' << prepare << ',' << wait;
        for (double t : ms)
            out << ',' << t;
        out << ',' << validation << ',' << checkpoint << ',' << loader.decode << ',' << loader.transforms << ','
            << loader.tiles << ',' << loader.hits << endl;
        require(out.good(), "cannot write profile.csv");
    }
};

// Compare augmented input bytes on the same build, independently of GPU reductions.
inline void checkBatch(std::ofstream &out, int epoch, int batch, const Batch &b) {
    auto hash = [](const auto &v) {
        return v.empty() ? size_t(0) : std::hash<std::string_view>{}(
            {reinterpret_cast<const char *>(v.data()), v.size() * sizeof(v[0])});
    };
    out << epoch << ',' << batch << ',' << b.n << ',' << b.gt.size() << ',' << hash(b.pixels) << ','
        << hash(b.gt) << ',' << hash(b.dense) << ',' << hash(b.masks) << ',' << hash(b.owner) << '\n';
    require(out.good(), "cannot write batches.csv");
}
