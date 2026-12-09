// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// Profiling: the GPU's time per pass, the CPU's per step (vv_profile).
#include "context.h"

double vv_context::now_ns() const
{
    static const double period = [] {
        LARGE_INTEGER frequency;
        QueryPerformanceFrequency(&frequency);
        return 1e9 / (double)frequency.QuadPart;
    }();
    LARGE_INTEGER counter;
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart * period;
}

int vv_context::enable_profile()
{
    const DeviceApi &vk = gpu.vk;
    if (frames || profile)
        return fail(-3, "profiling is started before the first frame");
    VkPhysicalDeviceProperties properties;
    gpu.api->vkGetPhysicalDeviceProperties(gpu.physical, &properties);
    uint32_t familyCount = 0;
    gpu.api->vkGetPhysicalDeviceQueueFamilyProperties(gpu.physical, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    gpu.api->vkGetPhysicalDeviceQueueFamilyProperties(gpu.physical, &familyCount, families.data());
    if (!families[gpu.queueFamily].timestampValidBits || properties.limits.timestampPeriod <= 0.0f)
        return fail(-4, gpu.deviceName + " has no timestamps on its compute queue");
    timestampNs = properties.limits.timestampPeriod;
    VkQueryPoolCreateInfo info = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = (uint32_t)(kQueriesPerSlot * slots.size());
    if (vk.vkCreateQueryPool(gpu.device, &info, nullptr, &queryPool) != VK_SUCCESS)
        return fail(-1, "vkCreateQueryPool failed");
    slotLabels.assign(slots.size(), {});
    profile = true;
    return 0;
}
