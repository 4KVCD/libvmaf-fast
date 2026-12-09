// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// Profiling (vv_profile, for the speed work; VV_GPU_TIME): the GPU's time per
// pass, summed by shader, from timestamps around each, and the CPU's per step.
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
    // then one after each step (stamp), once the GPU is done with everything
    // before it.
    void begin(VkCommandBuffer commands, size_t slot);
    void stamp(VkCommandBuffer commands, size_t slot, int label)
    {
        if (!enabled)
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
    // pairs), and each step's.
    void write_report(int w, int h) const;

    std::string timeFile;  // VV_GPU_TIME's
    double gpuNs[kLabels] = {};
    uint64_t gpuCount[kLabels] = {};
    double cpuNs[kCpuSteps] = {};
    uint64_t cpuCount[kCpuSteps] = {};

private:
    VulkanDevice &gpu;
    bool enabled = false;
    VkQueryPool pool = VK_NULL_HANDLE;
    double timestampNs = 1.0;
    std::vector<std::vector<int>> slotLabels;  // per slot: what each interval between its timestamps was
    double pairNs = 0;
    unsigned pairs = 0;
    uint64_t first = 0, last = 0;
};

} // namespace vv
