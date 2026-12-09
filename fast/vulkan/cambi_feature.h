// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VMAF v1's CAMBI: the spatial pooling the GPU cannot sum exactly, on worker threads (CambiPool).
#pragma once

#include <string.h>

#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "frame_records.h"

namespace vv {

// VMAF v1's CAMBI: spatial pooling of the scales whose top k the GPU cannot
// sum exactly in a double (scale 0 of most 4K frames), on worker threads, a
// frame a job, from a copy of those scales' c-values. It is cambi.c's
// quick-select and serial double sum, about 18 ms a 4K frame, which the
// thread that submits the frames would otherwise spend while the GPU waits.
// The same code on the same values whichever thread runs it, so the scores
// are identical. The threads start with the first job: contexts whose top k
// is always exact (most below 4K) start none.
class CambiPool {
public:
    // Pools a job's scales (bits `scales`; their c-values back to back in
    // `values`, which it reorders) and works out the frame's score; returns
    // vv_context::cambi_score's error code.
    using Scorer = std::function<int(const uint64_t *sums, unsigned scales, float *values, double &out)>;

    ~CambiPool() { stop(); }

    void configure(Scorer scorer, int threadCount)
    {
        score = std::move(scorer);
        workers = threadCount;
    }

    // A buffer for a job's c-values, once fewer than kMaxQueued jobs wait, so
    // that at most kMaxQueued + workers buffers exist (each keeps its size).
    std::vector<float> buffer()
    {
        std::unique_lock<std::mutex> lock(mutex);
        done.wait(lock, [this] { return queue.size() < kMaxQueued; });
        std::vector<float> values;
        if (!spare.empty()) {
            values = std::move(spare.back());
            spare.pop_back();
        }
        values.clear();
        return values;
    }

    // A scored frame's job: its sums (kSlots) and the c-values of `scales`.
    void submit(unsigned index, const uint64_t *sums, unsigned scales, std::vector<float> values)
    {
        Job job{ index, scales, {}, std::move(values) };
        memcpy(job.sums.data(), sums, sizeof job.sums);
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!started)
                start();
            if (!threads.empty()) {
                queue.push_back(std::move(job));
                ++pending;
                work.notify_one();
                return;
            }
        }
        run_job(job);  // no thread could be started: on this one
    }

    void wait()
    {
        std::unique_lock<std::mutex> lock(mutex);
        done.wait(lock, [this] { return pending == 0; });
    }

    // The pooled frames' scores into their records (after wait()).
    void merge(Blocks<FrameRecord> &records)
    {
        std::lock_guard<std::mutex> lock(mutex);
        for (size_t i = 0; i < results.size() && i < records.size(); ++i) {
            if (results[i].done) {
                records[i].cambi = results[i].cambi;
                records[i].cambiError = results[i].error;
            }
        }
    }

    // The workers' time so far, summed, and their jobs (the profile): written by the workers, so read under the lock.
    std::pair<double, uint64_t> busy()
    {
        std::lock_guard<std::mutex> lock(mutex);
        return { busyNs, jobs };
    }

private:
    enum { kMaxQueued = 3 };  // a 4K job holds 33 MB
    struct Job {
        unsigned index, scales;
        std::array<uint64_t, kSlots> sums;
        std::vector<float> values;
    };

    void start()  // (under the mutex)
    {
        started = true;
        try {
            for (int i = 0; i < workers; ++i)
                threads.emplace_back([this] { run(); });
        } catch (...) {  // the threads started so far do the work
        }
    }

    void run()
    {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                work.wait(lock, [this] { return stopping || !queue.empty(); });
                if (queue.empty())
                    return;
                job = std::move(queue.front());
                queue.pop_front();
            }
            done.notify_all();  // room in the queue: a buffer() waiting goes on now, not after this job
            run_job(job);
            std::lock_guard<std::mutex> lock(mutex);
            --pending;
            done.notify_all();
        }
    }

    void run_job(Job &job)
    {
        const auto begin = std::chrono::steady_clock::now();
        double cambi = 0.0;
        const int error = score(job.sums.data(), job.scales, job.values.data(), cambi);
        const double ns = (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - begin).count();
        std::lock_guard<std::mutex> lock(mutex);
        while (results.size() <= job.index)  // frames finish in any order
            results.add();
        Result &result = results[job.index];
        result.cambi = cambi;
        result.error = (int8_t)error;
        result.done = true;
        spare.push_back(std::move(job.values));
        busyNs += ns;
        ++jobs;
    }

    void stop()
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
            queue.clear();
        }
        work.notify_all();
        for (std::thread &thread : threads)
            thread.join();
        threads.clear();
    }

    Scorer score;
    int workers = 1;
    std::mutex mutex;
    std::condition_variable work, done;
    std::deque<Job> queue;
    std::vector<std::vector<float>> spare;
    struct Result {
        double cambi;
        int8_t error;
        bool done;
    };
    Blocks<Result> results;  // by frame
    std::vector<std::thread> threads;
    size_t pending = 0;
    bool started = false, stopping = false;
    double busyNs = 0.0;  // the workers' time, summed (busy())
    uint64_t jobs = 0;
};

} // namespace vv
