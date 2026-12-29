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

#include "build_env.h"
#include "frame_records.h"
#include "v1_host.h"

namespace vv {

// VMAF v1's CAMBI: spatial pooling of the scales whose top k the GPU cannot
// sum exactly in a double nor add up from its lanes (KEEP: a value not a
// whole number of 2^-24, or more than k nonzero with the top k's sum past
// 2^53 units, or a lane past 2^53; rare since the lanes), on worker threads, a frame a job, from a
// copy of those scales' c-values. It is v1_cambi_pool: cambi.c's
// spatial_pooling_sparse, else its quick-select and serial double sum (about
// 18 ms a 4K scale 0), which the thread that submits the frames would
// otherwise spend while the GPU waits.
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

// VMAF v1's CAMBI on the GPU (vv_v1_cambi): what cambi.c's init works out,
// the buffers its passes use, each slot's kept c-values, and the pool that
// pools the scales the GPU's top k could not sum exactly.
struct CambiFeature {
    bool on = false;
    bool cambiPoolOnCpu = false;  // every scale pooled by v1_host (the tests of that)
    bool cambiBruteForce = false; // the c-values counted pixel by pixel (CVALUES), to test CVALUES_SLIDE and _LANES
    bool bytesAlone = false;      // CVALUES_SLIDE without the counts of eight columns, up to pad 24 (choose_routes)
    Buffer cambiArgs;             // the KEEP passes' dispatch sizes
    VkDeviceSize cambiKeepOffset[V1_CAMBI_SCALES] = {};  // each scale's place in a slot's cambiKeep (words)
    V1CambiOptions cambiOptions = {};
    V1CambiConstants cambiConst = {};
    Buffer cambiReciprocal, cambiHist, cambiState;
    std::vector<Pass> passes;  // a scored frame's (then its slot's keepPasses)
    // A scale's filtered image, 16 bits a pixel with its mask in bit 15 (MASKED in shaders/cambi.slang) and
    // its rows on a multiple of 4 pixels (filtered_stride), and its c-values, whose rows are not padded.
    Buffer cambiFiltered[V1_CAMBI_SCALES], cambiC[V1_CAMBI_SCALES];
    // Each slot's: the c-values of the scales the CPU pools (host-visible),
    // and the passes copying them there.
    struct SlotPart {
        Buffer cambiKeep;
        std::vector<Pass> keepPasses;
    };
    std::vector<SlotPart> slotParts;  // a slot each
    CambiPool cambiPool;  // (after cambiConst, which its scorer reads: destroyed first)

    // Its buffers and passes (and each slot's copies of the kept c-values);
    // `values` as vv_v1_cambi's options.
    int enable(const BuildEnv &env, const double *values);
    void set_encode_depth(int bitDepth);  // cambi.c's enc_bitdepth, after enable (vv_v1_cambi_encode_depth)
    // A scored frame's CAMBI score (cambi.c's, with cambi_max_val) from its
    // sums and the scales pooled on the CPU (`pooled`, bits `pooledScales`):
    // 0, or -5 when it has a sample above its bit depth's largest (as cambi.c
    // fails), -6 when its top k is not exact in a double.
    int score(const uint64_t *sums, const double *pooled, unsigned pooledScales, double &out) const;
    // The scales of a scored frame whose top k the GPU could not sum exactly (bits), from its sums.
    unsigned pooled_scales(const uint64_t *sums) const;
    // Frame `index`'s c-values of `scales`, from its slot's cambiKeep, to the pool, which works out its score.
    void hand_off(size_t slot, unsigned index, const uint64_t *sums, unsigned scales);
};

} // namespace vv
