// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// Profiling: the GPU's time per pass, the CPU's per step (vv_profile).
#include "profiler.h"

#include <algorithm>
#include <cstdio>

namespace vv {

double now_ns()
{
#ifndef _WIN32
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#else
    static const double period = [] {
        LARGE_INTEGER frequency;
        QueryPerformanceFrequency(&frequency);
        return 1e9 / (double)frequency.QuadPart;
    }();
    LARGE_INTEGER counter;
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart * period;
#endif
}

Profiler::~Profiler()
{
    if (pool)
        gpu.vk.vkDestroyQueryPool(gpu.device, pool, nullptr);
}

int Profiler::enable(unsigned frames, size_t slots)
{
    if (frames || enabled)
        return fail(-3, "profiling is started before the first frame");
    VkPhysicalDeviceProperties properties;
    gpu.api->vkGetPhysicalDeviceProperties(gpu.physical, &properties);
    uint32_t familyCount = 0;
    gpu.api->vkGetPhysicalDeviceQueueFamilyProperties(gpu.physical, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    gpu.api->vkGetPhysicalDeviceQueueFamilyProperties(gpu.physical, &familyCount, families.data());
    const uint32_t validBits = families[gpu.queueFamily].timestampValidBits;
    if (!validBits || properties.limits.timestampPeriod <= 0.0f)
        return fail(-4, gpu.deviceName + " has no timestamps on its compute queue");
    timestampNs = properties.limits.timestampPeriod;
    timestampMask = validBits >= 64 ? ~0ull : (1ull << validBits) - 1;
    VkQueryPoolCreateInfo info = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = (uint32_t)(kQueriesPerSlot * slots);
    if (gpu.vk.vkCreateQueryPool(gpu.device, &info, nullptr, &pool) != VK_SUCCESS)
        return fail(-1, "vkCreateQueryPool failed");
    slotLabels.assign(slots, {});
    enabled = true;
    return 0;
}

void Profiler::begin(VkCommandBuffer commands, size_t slot)
{
    if (!enabled)
        return;
    const uint32_t base = (uint32_t)(slot * kQueriesPerSlot);
    slotLabels[slot].clear();
    gpu.vk.vkCmdResetQueryPool(commands, pool, base, kQueriesPerSlot);
    // (once the pair before this one is done: waiting for it is no part of this pair's time)
    gpu.vk.vkCmdWriteTimestamp(commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, base);
}

void Profiler::read(size_t slot)
{
    if (!enabled)
        return;
    const std::vector<int> &labels = slotLabels[slot];
    std::vector<uint64_t> stamps(labels.size() + 1);
    if (!labels.empty() &&
        gpu.vk.vkGetQueryPoolResults(gpu.device, pool, (uint32_t)(slot * kQueriesPerSlot), (uint32_t)stamps.size(),
                                     stamps.size() * 8, stamps.data(), 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        pairNs += nanoseconds(stamps[0], stamps[labels.size()]);
        ++pairs;
        first = pairs == 1 ? stamps[0] : std::min(first, stamps[0]);
        last = std::max(last, stamps[labels.size()]);
        for (size_t i = 0; passes && i < labels.size(); ++i) {
            gpuNs[labels[i]] += nanoseconds(stamps[i], stamps[i + 1]);
            ++gpuCount[labels[i]];
        }
    }
}

void Profiler::write_report(int w, int h) const
{
    FILE *file = fopen(timeFile.c_str(), "a");
    if (!file)
        return;
    const double pairMs = pairs ? pairNs / pairs / 1e6 : 0.0;
    const double span = last > first ? (double)(last - first) * timestampNs : 0.0;
    fprintf(file, "%dx%d %u pairs: %.3f ms a pair on the GPU, %.3f ms a pair from first to last, busy %.1f%%\n",
            w, h, pairs, pairMs, pairs ? span / pairs / 1e6 : 0.0, span > 0 ? 100.0 * pairNs / span : 0.0);
    std::vector<int> order;
    for (int i = 0; i < kLabels; ++i)
        if (gpuNs[i] > 0)
            order.push_back(i);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return gpuNs[a] > gpuNs[b]; });
    for (int i : order)
        fprintf(file, "    %8.3f ms  %s\n", pairs ? gpuNs[i] / pairs / 1e6 : 0.0,
                i < kShaderCount ? shader_name(i) : i == kUpload ? "(frames in)" : "(sums out)");
    fclose(file);
}

} // namespace vv
