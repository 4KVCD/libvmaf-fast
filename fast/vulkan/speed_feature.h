// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VMAF v1's SpEED chroma: the CPU's part, on worker threads (SpeedPool).
#pragma once

#include <string.h>

#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "build_env.h"
#include "ciede_ms_ssim.h"
#include "frame_records.h"
#include "v1_speed.h"

namespace vv {

// SpEED's est_params and get_speed_score (v1_speed.c) on worker threads, a
// frame's four filtered planes a job, each thread with its own libvmaf
// state: the same code on the same values whichever thread takes a frame.
// A few milliseconds a frame at 4K, which the thread that submits the
// frames would otherwise spend.
class SpeedPool {
public:
    ~SpeedPool() { stop(); }

    bool start(const V1SpeedOptions &options, unsigned w, unsigned h, size_t planeFloats, int count)
    {
        floats = planeFloats * 4;
        for (int i = 0; i < count; ++i) {
            V1Speed *state = v1_speed_new(&options, w, h);
            if (!state)
                return false;
            states.push_back(state);
        }
        try {
            for (V1Speed *state : states)
                threads.emplace_back([this, state] { run(state); });
        } catch (...) {
            return false;
        }
        return true;
    }

    // A frame's filtered planes (ref U, ref V, dis U, dis V), copied.
    void submit(unsigned index, const float *planes)
    {
        std::unique_lock<std::mutex> lock(mutex);
        done.wait(lock, [this] { return queue.size() < kMaxQueued; });
        std::vector<float> buffer;
        if (!spare.empty()) {
            buffer = std::move(spare.back());
            spare.pop_back();
        }
        buffer.assign(planes, planes + floats);
        queue.emplace_back(index, std::move(buffer));
        ++pending;
        work.notify_one();
    }

    void wait()
    {
        std::unique_lock<std::mutex> lock(mutex);
        done.wait(lock, [this] { return pending == 0; });
    }

    // A frame's u, v and uv scores; false for a frame that was not scored.
    bool result(unsigned index, double out[3])
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (index >= results.size() || !results[index].done)
            return false;
        memcpy(out, results[index].scores, 3 * sizeof(double));
        return true;
    }

    // The workers' time so far, summed, and their jobs (the profile): written by the workers, so read under the lock.
    std::pair<double, uint64_t> busy()
    {
        std::lock_guard<std::mutex> lock(mutex);
        return { busyNs, jobs };
    }

private:
    enum { kMaxQueued = 64 };

    void run(V1Speed *state)
    {
        for (;;) {
            std::pair<unsigned, std::vector<float>> job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                work.wait(lock, [this] { return stopping || !queue.empty(); });
                if (queue.empty())
                    return;
                job = std::move(queue.front());
                queue.pop_front();
            }
            const auto started = std::chrono::steady_clock::now();
            const size_t n = floats / 4;
            float *data = job.second.data();
            float *planes[4] = { data, data + 2 * n, data + n, data + 3 * n };  // ref U, dis U, ref V, dis V
            std::array<double, 3> scores;
            v1_speed_chroma(state, planes, scores.data());
            const double ns = (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - started).count();
            std::lock_guard<std::mutex> lock(mutex);
            while (results.size() <= job.first)  // frames finish in any order
                results.add();
            memcpy(results[job.first].scores, scores.data(), sizeof results[job.first].scores);
            results[job.first].done = true;
            spare.push_back(std::move(job.second));
            busyNs += ns;
            ++jobs;
            --pending;
            done.notify_all();
        }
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
        for (V1Speed *state : states)
            v1_speed_free(state);
        states.clear();
    }

    std::mutex mutex;
    std::condition_variable work, done;
    std::deque<std::pair<unsigned, std::vector<float>>> queue;
    std::vector<std::vector<float>> spare;
    struct Result {
        double scores[3];
        bool done;
    };
    Blocks<Result> results;  // by frame
    std::vector<std::thread> threads;
    std::vector<V1Speed *> states;
    size_t floats = 0, pending = 0;
    bool stopping = false;
    double busyNs = 0.0;  // the workers' time, summed (busy())
    uint64_t jobs = 0;
};

// VMAF v1's SpEED chroma (vv_v1_speed): the GPU filters the four chroma
// planes (shaders/speed.slang), v1_speed.c scores them when a frame is
// collected (speedPool).
struct SpeedFeature {
    bool on = false;
    V1SpeedOptions speedOptions = {};
    V1SpeedFilters speedFilters = {};
    uint32_t chromaW = 0, chromaH = 0, chromaStrideBytes = 0, chromaPlaneBytes = 0;
    bool usesSharedChroma = false;  // true when host-uploaded chroma shares vv_context::chroma.buffers
    Buffer speedFilterTaps, speedOperating, speedScaling;
    struct SlotPart {
        Buffer speedChroma;  // the pair's chroma planes (host-visible; `convertsShared`: the GPU's own, made for the first slot only)
        Buffer speedKeep;    // and the filtered planes est_params reads (host-visible)
        std::vector<Pass> speedPasses;
        // With frames from a decoder (shared): SpEED reads the chroma planes
        // from the slot's staging (sharedChroma), unless the frame's came
        // through speedChroma (vv_chroma_staging): then speedPassesHost.
        bool chromaFromHost = false;
        std::vector<Pass> speedPassesHost;
    };
    std::vector<SlotPart> slotParts;  // a slot each
    SpeedPool speedPool;

    Buffer &chroma_buffer(size_t slotIndex, ChromaCopies &sharedChroma)
    {
        return usesSharedChroma ? sharedChroma.buffers[slotIndex] : slotParts[slotIndex].speedChroma;
    }

    // Its buffers and each slot's passes; `values` as vv_v1_speed's options;
    // `convertsShared`: the chroma is the conversion's, from a decoder's
    // pictures (vv_context::convertsShared).
    int enable(const BuildEnv &env, const double *values, bool convertsShared, ChromaCopies &sharedChroma);
};

} // namespace vv
