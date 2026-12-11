// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// Profiling (vv_profile, for the speed work; VV_GPU_TIME): the GPU's time per
// pass, summed by shader, from timestamps around each, and the CPU's per step.
// A pass then waits for the one before it. VV_GPU_TIME_PASSES=0 times only each
// pair as a whole, its passes overlapping as they do untimed.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "device.h"
#include "shaders_enum.h"

namespace vv {

double now_ns();  // the performance counter, in nanoseconds

class Profiler {
public:
    // A slot's timestamps, and what each interval between two was: a shader's
    // pass, or the frames' way in or the sums' way out.
    enum { kQueriesPerSlot = 1024, kUpload = kShaderCount, kCopies, kLabels };
    // The CPU's steps.
    enum { kCpuCopy, kCpuRecord, kCpuWait, kCpuSpeed, kCpuCambiCopy, kCpuCambiPool, kCpuSteps };

    explicit Profiler(VulkanDevice &gpu) : gpu(gpu) {}
    ~Profiler();
    Profiler(const Profiler &) = delete;
    Profiler &operator=(const Profiler &) = delete;

    bool on() const { return enabled; }
    bool one_at_a_time() const { return enabled && passes; }  // each pass timed, so finished before the next
    // Started before the first frame (`frames`: how many were committed), for `slots` frame slots.
    int enable(unsigned frames, size_t slots);

    // A CPU step: its start (0 when off), then its time added.
    double cpu_start() const { return enabled ? now_ns() : 0.0; }
    void cpu_add(int step, double start)
    {
        if (enabled) {
            cpuNs[step] += now_ns() - start;
            ++cpuCount[step];
        }
    }

    // A frame's timestamps in its slot's command buffer: the first (begin),
    // then one after each step (stamp; only the last with `passes` off), each
    // once the GPU is done with everything before it.
    void begin(VkCommandBuffer commands, size_t slot);
    void stamp(VkCommandBuffer commands, size_t slot, int label)
    {
        if (!enabled || (!passes && label != kCopies))  // (kCopies: the pair's end)
            return;
        std::vector<int> &labels = slotLabels[slot];
        if (labels.size() + 1 < kQueriesPerSlot) {
            gpu.vk.vkCmdWriteTimestamp(commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool,
                                       (uint32_t)(slot * kQueriesPerSlot + labels.size() + 1));
            labels.push_back(label);
        }
    }
    // The slot's frame's timestamps, once its fence is signalled.
    void read(size_t slot);
    // VV_GPU_TIME's report, appended to timeFile: each pair's time on the GPU,
    // from its first timestamp to its last, the time from the first pair's
    // start to the last one's end (the difference: the GPU idle between
    // pairs), and each step's (not with `passes` off).
    void write_report(int w, int h) const;

    std::string timeFile;  // VV_GPU_TIME's
    bool passes = true;    // each pass timed (VV_GPU_TIME_PASSES=0: each pair only)
    double gpuNs[kLabels] = {};
    uint64_t gpuCount[kLabels] = {};
    double cpuNs[kCpuSteps] = {};
    uint64_t cpuCount[kCpuSteps] = {};

private:
    VulkanDevice &gpu;
    bool enabled = false;
    VkQueryPool pool = VK_NULL_HANDLE;
    double timestampNs = 1.0;
    // The timer's valid bits: an Intel GPU's 36 start again from 0 about once an hour.
    uint64_t timestampMask = ~0ull;
    double nanoseconds(uint64_t from, uint64_t to) const { return (double)((to - from) & timestampMask) * timestampNs; }
    std::vector<std::vector<int>> slotLabels;  // per slot: what each interval between its timestamps was
    double pairNs = 0;
    unsigned pairs = 0;
    uint64_t first = 0, last = 0;
};

} // namespace vv
