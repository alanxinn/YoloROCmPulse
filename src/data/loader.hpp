#pragma once
#include "common/types.hpp"
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

// Single producer (trainer or prefetcher). A batch owns all captured buffers
// until every in-flight image finishes, including on decoding errors.
class ImageLoader {
    std::mutex mutex;
    std::condition_variable ready, done;
    vector<std::thread> threads;
    function<void(int)> prepare;
    int next = 0, count = 0, active = 0;
    bool stopping = false;
    std::exception_ptr failure;

    void worker() {
        std::unique_lock lock(mutex);
        for (;;) {
            ready.wait(lock, [&] { return stopping || next < count; });
            if (stopping)
                return;
            int i = next++;
            ++active;
            lock.unlock();
            std::exception_ptr error;
            try {
                prepare(i);
            } catch (...) {
                error = std::current_exception();
            }
            lock.lock();
            if (error && !failure) {
                failure = error;
                next = count;
            }
            if (--active == 0 && next == count)
                done.notify_one();
        }
    }
    void stop() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto &t : threads)
            t.join();
    }

  public:
    explicit ImageLoader(int workers) {
        require(workers > 0, "loader needs at least one worker");
        threads.reserve(workers);
        try {
            for (int i = 0; i < workers; ++i)
                threads.emplace_back([this] { worker(); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~ImageLoader() { stop(); }
    void run(int n, function<void(int)> fn) {
        std::unique_lock lock(mutex);
        prepare = std::move(fn);
        failure = nullptr;
        next = 0;
        count = n;
        ready.notify_all();
        done.wait(lock, [&] { return next == count && !active; });
        prepare = {};
        if (failure)
            std::rethrow_exception(failure);
    }
};
