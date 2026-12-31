#include "data/loader.hpp"
#include <atomic>
#include <latch>

int main() {
    try {
        ImageLoader pool(4);
        std::latch started(4);
        std::atomic<int> finished = 0;
        bool caught = false;
        try {
            pool.run(4, [&](int i) {
                started.arrive_and_wait();
                if (!i)
                    throw runtime_error("bad image");
                ++finished;
            });
        } catch (const runtime_error &e) {
            caught = Str(e.what()) == "bad image";
        }
        require(caught && finished == 3, "loader failed to drain on error");
        for (int round = 0; round < 100; ++round) {
            int n = round % 17;
            vector<std::atomic<int>> seen(n);
            pool.run(n, [&](int i) { ++seen.at(i); });
            for (auto &v : seen)
                require(v == 1, "image processed more or less than once");
        }
    } catch (const exception &e) {
        cerr << e.what() << endl;
        return 1;
    }
}
