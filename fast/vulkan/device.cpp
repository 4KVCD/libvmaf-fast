// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// The GPU a context runs on (device.h): the device made, its buffers, its queue.
#include "device.h"

namespace vv {

VulkanDevice::~VulkanDevice()
{
    if (!device)
        return;
    if (pipelineCache)
        vk.vkDestroyPipelineCache(device, pipelineCache, nullptr);
    if (commandPool)
        vk.vkDestroyCommandPool(device, commandPool, nullptr);
    vk.vkDestroyDevice(device, nullptr);
}

int VulkanDevice::select(InstanceApi *instance, int index)
{
    api = instance;
    std::vector<VkPhysicalDevice> devices = physical_devices(api);
    if (index < 0 || index >= (int)devices.size())
        return fail(-3, "no such GPU");
    physical = devices[(size_t)index];
    api->vkGetPhysicalDeviceProperties(physical, &properties);
    deviceName = properties.deviceName;
    integratedGpu = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    api->vkGetPhysicalDeviceFeatures(physical, &features);
    if (!features.shaderInt64)
        return fail(-4, deviceName + " has no 64-bit integers in shaders");
    api->vkGetPhysicalDeviceMemoryProperties(physical, &memoryProperties);
    // vif_fused and motion add up their groups' sums with subgroup arithmetic (Vulkan 1.1's, optional).
    VkPhysicalDeviceSubgroupProperties subgroup = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
    VkPhysicalDeviceProperties2 query = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
    query.pNext = &subgroup;
    if (api->vkGetPhysicalDeviceProperties2)
        api->vkGetPhysicalDeviceProperties2(physical, &query);
    const VkSubgroupFeatureFlags needed = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    subgroupSums = (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) && (subgroup.supportedOperations & needed) == needed;
    const VkSubgroupFeatureFlags shuffleNeeds = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    shuffles8 = (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) && subgroup.subgroupSize >= 8
                && (subgroup.supportedOperations & shuffleNeeds) == shuffleNeeds;
    const VkSubgroupFeatureFlags lanesNeed = VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    appleLanes = subgroupSums && (subgroup.supportedOperations & lanesNeed) == lanesNeed
                 && subgroup.subgroupSize == 32 && properties.vendorID == 0x106B;
    return 0;
}

int VulkanDevice::open(const DeviceRequest &request)
{
    uint32_t listedCount = 0;
    api->vkEnumerateDeviceExtensionProperties(physical, nullptr, &listedCount, nullptr);
    std::vector<VkExtensionProperties> listed(listedCount);
    if (listedCount)
        api->vkEnumerateDeviceExtensionProperties(physical, nullptr, &listedCount, listed.data());
    auto has = [&](const char *name) {
        for (const VkExtensionProperties &extension : listed)
            if (!strcmp(extension.extensionName, name))
                return true;
        return false;
    };
    std::vector<const char *> extensions;
    // A portability driver's (MoltenVK's) subset of Vulkan, enabled where
    // offered, as the specification asks.
    if (has("VK_KHR_portability_subset"))
        extensions.push_back("VK_KHR_portability_subset");
    // Win32 external memory, where the driver has it: for frames from a
    // decoder (shared, or its Direct3D textures: vv_pictures).
    externalMemory = has(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
    if (request.shared && !externalMemory)
        return fail(-4, deviceName + " cannot share its memory with a decoder");
    if (externalMemory)
        extensions.push_back(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
    // The SIMD width per shader, where the GPU lets it be chosen.
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sizeControl = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT };
    if (has(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) && api->vkGetPhysicalDeviceFeatures2) {
        VkPhysicalDeviceFeatures2 query = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        query.pNext = &sizeControl;
        api->vkGetPhysicalDeviceFeatures2(physical, &query);
        subgroupSizeControl = sizeControl.subgroupSizeControl == VK_TRUE;
        if (subgroupSizeControl)
            extensions.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        sizeControl.computeFullSubgroups = VK_FALSE;
        sizeControl.pNext = nullptr;
    }
    // Subgroups of 32 lanes for VMAF v1's shaders faster in them, on a GPU
    // whose compute shaders get more unless asked (an AMD GPU's 64): CAMBI's
    // sliding c-values and the fused ADM (Radeon 780M; the others are as fast
    // or faster in its default 64).
    if (subgroupSizeControl && api->vkGetPhysicalDeviceProperties2) {
        VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sizes = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT };
        VkPhysicalDeviceProperties2 properties2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        properties2.pNext = &sizes;
        api->vkGetPhysicalDeviceProperties2(physical, &properties2);
        if (sizes.minSubgroupSize <= 32 && sizes.maxSubgroupSize > 32
            && (sizes.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT))
            narrowSubgroup = 32;
    }
    // A decoder's copies waited for by the context (vv_import_timeline,
    // vv_commit_after), where the driver has timeline semaphores it can share;
    // else the decoder waits for its copies itself.
    if (request.shared && has(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME)
        && has(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME) && api->vkGetPhysicalDeviceFeatures2) {
        VkPhysicalDeviceTimelineSemaphoreFeatures supported = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES };
        VkPhysicalDeviceFeatures2 query = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        query.pNext = &supported;
        api->vkGetPhysicalDeviceFeatures2(physical, &query);
        timelines = supported.timelineSemaphore == VK_TRUE;
        if (timelines) {
            extensions.push_back(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
            extensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
        }
    }
    if (request.shared) {  // what another Vulkan device must match to import the shared buffers (vv_shared_device)
        VkPhysicalDeviceIDProperties ids = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES };
        VkPhysicalDeviceProperties2 properties2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        properties2.pNext = &ids;
        api->vkGetPhysicalDeviceProperties2(physical, &properties2);
        memcpy(deviceUuid, ids.deviceUUID, VK_UUID_SIZE);
        memcpy(driverUuid, ids.driverUUID, VK_UUID_SIZE);
    }

    uint32_t familyCount = 0;
    api->vkGetPhysicalDeviceQueueFamilyProperties(physical, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    api->vkGetPhysicalDeviceQueueFamilyProperties(physical, &familyCount, families.data());
    // A compute queue without graphics if there is one (an AMD GPU's async
    // compute): the work of others on the GPU's graphics queue (a decoder's
    // copies by Direct3D 11, say) then need not wait behind this one's.
    // VV_COMPUTE_QUEUE=0 for the first queue with compute, to compare.
    const bool computeOnly = request.computeOnlyQueue;
    int family = -1;
    for (uint32_t i = 0; i < familyCount && family < 0 && computeOnly; ++i) {
        if ((families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT))
            family = (int)i;
    }
    for (uint32_t i = 0; i < familyCount && family < 0; ++i) {
        if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
            family = (int)i;
    }
    if (family < 0)
        return fail(-4, deviceName + " has no compute queue");
    queueFamily = (uint32_t)family;

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    queueInfo.queueFamilyIndex = queueFamily;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;
    VkPhysicalDeviceFeatures enabled = {};
    enabled.shaderInt64 = VK_TRUE;
    VkPhysicalDevice16BitStorageFeatures storage16 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES };
    if (api->vkGetPhysicalDeviceFeatures2) {
        VkPhysicalDeviceFeatures2 query = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        query.pNext = &storage16;
        api->vkGetPhysicalDeviceFeatures2(physical, &query);
    }
    // Both storage features, here and for 8 bits: Slang's shaders declare the
    // wider one, uniformAndStorageBuffer*, for their storage buffers.
    samples16 = storage16.storageBuffer16BitAccess && storage16.uniformAndStorageBuffer16BitAccess
                && features.shaderInt16;
    samples16 = samples16 && request.samples16;
    enabled.shaderInt16 = samples16 ? VK_TRUE : VK_FALSE;
    storage16 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES };
    storage16.storageBuffer16BitAccess = samples16 ? VK_TRUE : VK_FALSE;
    storage16.uniformAndStorageBuffer16BitAccess = samples16 ? VK_TRUE : VK_FALSE;
    VkPhysicalDevice8BitStorageFeaturesKHR storage8 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES_KHR };
    VkPhysicalDeviceShaderFloat16Int8FeaturesKHR int8 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR };
    if (has(VK_KHR_8BIT_STORAGE_EXTENSION_NAME) && has(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME)
        && api->vkGetPhysicalDeviceFeatures2) {
        VkPhysicalDeviceFeatures2 query = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        storage8.pNext = &int8;
        query.pNext = &storage8;
        api->vkGetPhysicalDeviceFeatures2(physical, &query);
    }
    samples8 = storage8.storageBuffer8BitAccess && storage8.uniformAndStorageBuffer8BitAccess && int8.shaderInt8;
    samples8 = samples8 && request.samples8;
    storage8 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES_KHR };
    storage8.storageBuffer8BitAccess = VK_TRUE;
    storage8.uniformAndStorageBuffer8BitAccess = VK_TRUE;
    int8 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR };
    int8.shaderInt8 = VK_TRUE;
    if (samples8) {
        extensions.push_back(VK_KHR_8BIT_STORAGE_EXTENSION_NAME);
        extensions.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
    }
    VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures extendedTypes = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES };
#ifndef __APPLE__  // (Metal has no 64-bit subgroup sum, whatever MoltenVK says of the feature)
    if (request.subgroupSum64 && has(VK_KHR_SHADER_SUBGROUP_EXTENDED_TYPES_EXTENSION_NAME)
        && api->vkGetPhysicalDeviceFeatures2) {
        VkPhysicalDeviceFeatures2 query = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        query.pNext = &extendedTypes;
        api->vkGetPhysicalDeviceFeatures2(physical, &query);
    }
#endif
    subgroupSum64 = extendedTypes.shaderSubgroupExtendedTypes == VK_TRUE;
    if (subgroupSum64)
        extensions.push_back(VK_KHR_SHADER_SUBGROUP_EXTENDED_TYPES_EXTENSION_NAME);
    // Experiments (VV_PIPELINE_STATS=<file>): what the driver's compiler made
    // of each shader, appended to the file as its pipeline is made.
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR executables = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR };
    if (!request.pipelineStats.empty() && has(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) {
        extensions.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        executables.pipelineExecutableInfo = VK_TRUE;
        executables.pNext = subgroupSizeControl ? &sizeControl : nullptr;
        statsFile = request.pipelineStats;
    }
    VkDeviceCreateInfo deviceInfo = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    if (!statsFile.empty())
        deviceInfo.pNext = &executables;
    else if (subgroupSizeControl)
        deviceInfo.pNext = &sizeControl;
    if (samples16) {
        storage16.pNext = (void *)deviceInfo.pNext;
        deviceInfo.pNext = &storage16;
    }
    if (samples8) {
        int8.pNext = (void *)deviceInfo.pNext;
        storage8.pNext = &int8;
        deviceInfo.pNext = &storage8;
    }
    if (subgroupSum64) {
        extendedTypes.pNext = (void *)deviceInfo.pNext;
        deviceInfo.pNext = &extendedTypes;
    }
    VkPhysicalDeviceTimelineSemaphoreFeatures timelineFeature = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES };
    timelineFeature.timelineSemaphore = VK_TRUE;
    if (timelines) {
        timelineFeature.pNext = (void *)deviceInfo.pNext;
        deviceInfo.pNext = &timelineFeature;
    }
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    deviceInfo.pEnabledFeatures = &enabled;
    deviceInfo.enabledExtensionCount = (uint32_t)extensions.size();
    deviceInfo.ppEnabledExtensionNames = extensions.empty() ? nullptr : extensions.data();
    VkResult result = api->vkCreateDevice(physical, &deviceInfo, nullptr, &device);
    if (result != VK_SUCCESS) {
        device = VK_NULL_HANDLE;
        return fail(-1, "vkCreateDevice failed (" + std::to_string(result) + ")");
    }
#define X(name) vk.name = (PFN_##name)api->vkGetDeviceProcAddr(device, #name);
    VK_DEVICE_FUNCTIONS(X)
#undef X
    if (timelines) {
        importSemaphore = (PFN_vkImportSemaphoreWin32HandleKHR)api->vkGetDeviceProcAddr(device,
                                                                                        "vkImportSemaphoreWin32HandleKHR");
        createSemaphore = (PFN_vkCreateSemaphore)api->vkGetDeviceProcAddr(device, "vkCreateSemaphore");
        destroySemaphore = (PFN_vkDestroySemaphore)api->vkGetDeviceProcAddr(device, "vkDestroySemaphore");
        // (the extension's name, which it turns on: on a 1.1 instance a driver
        // may answer NULL to the 1.2 core name, as AMD's does)
        waitSemaphores = (PFN_vkWaitSemaphores)api->vkGetDeviceProcAddr(device, "vkWaitSemaphoresKHR");
        timelines = importSemaphore && createSemaphore && destroySemaphore && waitSemaphores;
    }
    vk.vkGetDeviceQueue(device, queueFamily, 0, &queue);
    if (request.shared) {
        getMemoryHandle = (PFN_vkGetMemoryWin32HandleKHR)api->vkGetDeviceProcAddr(device, "vkGetMemoryWin32HandleKHR");
        if (!getMemoryHandle)
            return fail(-4, deviceName + " cannot share its memory with a decoder");
    }
    if (externalMemory)
        memoryHandleProperties = (PFN_vkGetMemoryWin32HandlePropertiesKHR)api->vkGetDeviceProcAddr(
            device, "vkGetMemoryWin32HandlePropertiesKHR");

    VkCommandPoolCreateInfo poolInfo = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = queueFamily;
    if (vk.vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool) != VK_SUCCESS)
        return fail(-1, "vkCreateCommandPool failed");
    VkPipelineCacheCreateInfo cacheInfo = { VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
    if (vk.vkCreatePipelineCache(device, &cacheInfo, nullptr, &pipelineCache) != VK_SUCCESS)
        pipelineCache = VK_NULL_HANDLE;
    return 0;
}

int VulkanDevice::create_buffer(Buffer &buffer, VkDeviceSize size, Memory memory)
{
    ++buffersMade;
    buffers.push_back(&buffer);
    return allocate(buffer, size, memory);
}

int VulkanDevice::remake_buffer(Buffer &buffer, VkDeviceSize size, Memory memory)
{
    free_buffer(buffer);
    buffer = Buffer();
    return allocate(buffer, size, memory);  // (in the registry already, from when it was first made)
}

int VulkanDevice::allocate(Buffer &buffer, VkDeviceSize size, Memory memory)
{
    const bool hostVisible = memory == Memory::readback || memory == Memory::upload;
    const bool exported = memory == Memory::exported;
    buffer.size = std::max<VkDeviceSize>((size + 3) & ~VkDeviceSize(3), 4);  // (Vulkan makes no empty buffer)
    VkBufferCreateInfo info = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    VkExternalMemoryBufferCreateInfo external = { VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO };
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    if (exported)
        info.pNext = &external;
    info.size = buffer.size;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (memory == Memory::device)  // (CAMBI's dispatches read their size from one)
        info.usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vk.vkCreateBuffer(device, &info, nullptr, &buffer.buffer) != VK_SUCCESS)
        return fail(-1, "vkCreateBuffer failed");
    VkMemoryRequirements requirements;
    vk.vkGetBufferMemoryRequirements(device, buffer.buffer, &requirements);
    // Host memory: cached if there is such a type (results are read back).
    // For an upload (the frames' staging, which the CPU only writes) not
    // cached: the GPU reads uncached memory faster (Core Ultra 9 285K's iGPU,
    // reading the frames from it: 4K 15.66 -> 15.56 ms a pair; an APU's GPU
    // reads cached host memory slowly, through the CPU's caches), and the CPU
    // writes it as fast. And the GPU's own if it can be mapped, on an
    // integrated GPU (a Radeon 780M's 256 MB) and with Resizable BAR
    // (uploadsInDeviceMemory), not a discrete GPU's 256 MB window without it.
    // Device memory: the GPU's.
    const VkMemoryPropertyFlags visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    struct Want { VkMemoryPropertyFlags with, without; };
    std::vector<Want> wanted;
    if (memory == Memory::upload) {
        if (uploadsInDeviceMemory)
            wanted.push_back({ visible | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT });
        wanted.push_back({ visible, VK_MEMORY_PROPERTY_HOST_CACHED_BIT });
        wanted.push_back({ visible, 0 });
    } else if (memory == Memory::readback) {
        wanted = { { visible | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0 }, { visible, 0 } };
    } else {
        wanted = { { VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0 }, { 0, 0 } };
    }
    VkMemoryAllocateInfo allocate = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    allocate.allocationSize = requirements.size;
    // Exported: an allocation of this buffer alone, which is what the
    // importing API is told it is.
    VkExportMemoryAllocateInfo exportInfo = { VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO };
    exportInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    VkMemoryDedicatedAllocateInfo dedicated = { VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO };
    dedicated.buffer = buffer.buffer;
    if (exported) {
        exportInfo.pNext = &dedicated;
        allocate.pNext = &exportInfo;
    }
    // The first type of the first wish that has room (a mappable heap of the
    // GPU's own is small: 256 MB on a Radeon 780M).
    int type = -1;
    VkResult allocated = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    for (const Want &want : wanted) {
        for (uint32_t i = 0; i < memoryProperties.memoryTypeCount && allocated != VK_SUCCESS; ++i) {
            const VkMemoryPropertyFlags flags = memoryProperties.memoryTypes[i].propertyFlags;
            if (!(requirements.memoryTypeBits & (1u << i)) || (flags & want.with) != want.with || (flags & want.without))
                continue;
            type = (int)i;
            allocate.memoryTypeIndex = i;
            allocated = vk.vkAllocateMemory(device, &allocate, nullptr, &buffer.memory);
        }
        if (allocated == VK_SUCCESS)
            break;
    }
    if (type < 0)
        return fail(-1, "no suitable GPU memory type");
    if (allocated != VK_SUCCESS) {
        buffer.memory = VK_NULL_HANDLE;
        return fail(-2, "out of GPU memory (" + std::to_string(requirements.size >> 20) + " MB buffer)");
    }
    buffer.allocation = requirements.size;
    buffer.memoryType = (uint32_t)type;
    // A device buffer outside the GPU's own memory: that was full (staging is host memory by design).
    buffer.spilled = !hostVisible
                     && !(memoryProperties.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (buffer.spilled)
        g_spilled += buffer.allocation;
    if (vk.vkBindBufferMemory(device, buffer.buffer, buffer.memory, 0) != VK_SUCCESS)
        return fail(-1, "vkBindBufferMemory failed");
    if (hostVisible && vk.vkMapMemory(device, buffer.memory, 0, VK_WHOLE_SIZE, 0, &buffer.mapped) != VK_SUCCESS)
        return fail(-1, "vkMapMemory failed");
    return 0;
}

void VulkanDevice::free_buffer(Buffer &buffer)
{
    if (buffer.buffer)
        vk.vkDestroyBuffer(device, buffer.buffer, nullptr);
    if (buffer.memory)
        vk.vkFreeMemory(device, buffer.memory, nullptr);
    if (buffer.spilled)
        g_spilled -= buffer.allocation;
    buffer.buffer = VK_NULL_HANDLE;
    buffer.memory = VK_NULL_HANDLE;
    buffer.mapped = nullptr;
    buffer.size = 0;
    buffer.allocation = 0;
    buffer.spilled = false;
}

void VulkanDevice::free_buffers()
{
    for (Buffer *buffer : buffers)
        free_buffer(*buffer);
}

VkResult VulkanDevice::submit(VkCommandBuffer commands, VkFence fence, VkSemaphore wait, uint64_t value)
{
    VkSubmitInfo submitInfo = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commands;
    VkTimelineSemaphoreSubmitInfo timeline = { VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO };
    const VkPipelineStageFlags afterStages = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    if (wait) {
        timeline.waitSemaphoreValueCount = 1;
        timeline.pWaitSemaphoreValues = &value;
        submitInfo.pNext = &timeline;
        submitInfo.waitSemaphoreCount = 1;
        submitInfo.pWaitSemaphores = &wait;
        submitInfo.pWaitDstStageMask = &afterStages;
    }
    std::lock_guard<std::mutex> lock(queueMutex);
    ++submits;
    return vk.vkQueueSubmit(queue, 1, &submitInfo, fence);
}

VkResult VulkanDevice::submit_and_wait(VkCommandBuffer commands)
{
    VkSubmitInfo submit = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &commands;
    std::lock_guard<std::mutex> lock(queueMutex);
    ++submits;
    const VkResult result = vk.vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
    return result == VK_SUCCESS ? vk.vkDeviceWaitIdle(device) : result;
}

void VulkanDevice::wait_idle()
{
    std::lock_guard<std::mutex> lock(queueMutex);
    vk.vkDeviceWaitIdle(device);
}

} // namespace vv
