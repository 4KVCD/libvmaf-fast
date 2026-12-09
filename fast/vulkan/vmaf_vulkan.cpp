// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VMAF's features on any GPU with Vulkan: VIF, ADM and motion, the three
// that VMAF v0.6.1 and VMAF NEG are predicted from.
//
// A port of libvmaf's CUDA feature extractors (libvmaf/src/feature/cuda:
// integer_vif_cuda.c, integer_adm_cuda.c, integer_motion_cuda.c and their
// kernels, at the commit and with the pull requests that
// README.md lists). The compute shaders in shaders/ give
// the integer sums the CUDA kernels give; the functions marked "as libvmaf"
// (vmaf_features.cpp, vmaf_v1_features.cpp) turn them into feature scores
// with libvmaf's own expressions, in the same types and order, so a feature
// is the same double as CUDA's.
//
// What differs from the CUDA code is the structure, not the numbers:
//   - VMAF and VMAF NEG come from one pass over the frames. Their features
//     differ only in the enhancement gain limit (100 and 1): motion, VIF's
//     filters, ADM's wavelet transform and denominator are shared, and only
//     the limited parts are calculated per limit. libvmaf runs VIF and ADM
//     twice.
//   - CUDA's float and double steps are exact integer arithmetic on the GPU
//     (see shaders/common.slang).
//   - Sums are kept as pairs of 32-bit words (64-bit atomics are optional).
//
// The library scores features only. The caller predicts VMAF from them with
// libvmaf (vmaf_import_feature_score), which also keeps the model code one.
//
// Built by fast/scripts/build_vmaf_vulkan.ps1 with MSVC and the static C runtime,
// as the bundled libvmaf is: powf(), pow() and log2() in the score functions
// then are the same functions as in libvmaf's own conversion of the sums.
//
// This file holds the C API (vv_*), the context's set-up (init) and its
// teardown. The rest of the engine, by concern: vk_loader (Vulkan's
// instance and function tables), device.cpp (buffers, one-off submissions),
// passes (pipelines, descriptor sets, passes), frame_slots (the frames in
// flight, their way in, collect), recorder.cpp (a frame's GPU work),
// submitter.cpp, profiler.cpp, and a file per feature: vmaf_features
// (VMAF v0.6.1 and NEG), vmaf_v1_features, cambi_feature, speed_feature,
// ciede_ms_ssim, conversion.cpp (the HDR models' pictures) and pictures.cpp
// (vv_pictures). context.h declares vv_context, which they all implement.
#include "context.h"

#define VV_EXPORT extern "C" __declspec(dllexport)

vv_context::~vv_context()
{
    if (!copiers.empty()) {
        {
            std::lock_guard<std::mutex> lock(copyMutex);
            copyQuit = true;
        }
        copyStart.notify_all();
        for (std::thread &thread : copiers)
            thread.join();
    }
    if (submitter.joinable()) {
        {
            std::lock_guard<std::mutex> lock(submitMutex);
            submitStop = true;
        }
        submitWork.notify_all();
        submitter.join();  // a wait for the decoder ends within its 100 ms
        for (const Submission &dropped : submissions)  // (a run stopped early): never submitted
            slots[dropped.slot].busy = slots[dropped.slot].queued = false;
        submissions.clear();
    }
    if (!device)
        return;
    vk.vkDeviceWaitIdle(device);
    if (profile && !timeFile.empty()) {  // VV_GPU_TIME's report (enable_profile)
        for (Slot &slot : slots)
            collect(slot);
        if (FILE *file = fopen(timeFile.c_str(), "a")) {
            const double gpu = profilePairs ? profilePairNs / profilePairs / 1e6 : 0.0;
            const double span = profileLast > profileFirst ? (double)(profileLast - profileFirst) * timestampNs : 0.0;
            fprintf(file, "%dx%d %u pairs: %.3f ms a pair on the GPU, %.3f ms a pair from first to last, busy %.1f%%\n",
                    w, h, profilePairs, gpu, profilePairs ? span / profilePairs / 1e6 : 0.0,
                    span > 0 ? 100.0 * profilePairNs / span : 0.0);
            std::vector<int> order;
            for (int i = 0; i < kProfileLabels; ++i)
                if (gpuNs[i] > 0)
                    order.push_back(i);
            std::sort(order.begin(), order.end(), [&](int a, int b) { return gpuNs[a] > gpuNs[b]; });
            for (int i : order)
                fprintf(file, "    %8.3f ms  %s\n", profilePairs ? gpuNs[i] / profilePairs / 1e6 : 0.0,
                        i < kShaderCount ? shader_name(i) : i == kProfileUpload ? "(frames in)" : "(sums out)");
            fclose(file);
        }
    }
    if (copied)
        destroySemaphore(device, copied, nullptr);
    if (queryPool)
        vk.vkDestroyQueryPool(device, queryPool, nullptr);
    for (Slot &slot : slots) {
        if (slot.fence)
            vk.vkDestroyFence(device, slot.fence, nullptr);
    }
    for (Picture &picture : pictureCache) {
        for (VkImageView view : picture.views)
            if (view) vk.vkDestroyImageView(device, view, nullptr);
        if (picture.image) vk.vkDestroyImage(device, picture.image, nullptr);
        if (picture.memory) vk.vkFreeMemory(device, picture.memory, nullptr);
    }
    for (Buffer *buffer : buffers)
        free_buffer(*buffer);
    for (Pipeline &pipeline : pipelines) {
        if (pipeline.pipeline) vk.vkDestroyPipeline(device, pipeline.pipeline, nullptr);
        for (const auto &version : pipeline.versions)
            vk.vkDestroyPipeline(device, version.second, nullptr);
        if (pipeline.layout) vk.vkDestroyPipelineLayout(device, pipeline.layout, nullptr);
        if (pipeline.setLayout) vk.vkDestroyDescriptorSetLayout(device, pipeline.setLayout, nullptr);
        if (pipeline.module) vk.vkDestroyShaderModule(device, pipeline.module, nullptr);
    }
    if (descriptorPool) vk.vkDestroyDescriptorPool(device, descriptorPool, nullptr);
    if (commandPool) vk.vkDestroyCommandPool(device, commandPool, nullptr);
    vk.vkDestroyDevice(device, nullptr);
}

int vv_context::init(int deviceIndex, int width, int height, int bitDepth, int flags)
{
    api = instance_api();
    if (!api)
        return -1;
    if (width < 32 || height < 32 || width > 16384 || height > 16384)
        return fail(-3, "unsupported picture size");
    if (bitDepth < 8 || bitDepth > 16)
        return fail(-3, "unsupported bit depth");
    w = width;
    h = height;
    bpc = bitDepth;

    std::vector<VkPhysicalDevice> devices = physical_devices(api);
    if (deviceIndex < 0 || deviceIndex >= (int)devices.size())
        return fail(-3, "no such GPU");
    physical = devices[(size_t)deviceIndex];
    VkPhysicalDeviceProperties properties;
    api->vkGetPhysicalDeviceProperties(physical, &properties);
    deviceName = properties.deviceName;
    integratedGpu = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    VkPhysicalDeviceFeatures features;
    api->vkGetPhysicalDeviceFeatures(physical, &features);
    if (!features.shaderInt64)
        return fail(-4, deviceName + " has no 64-bit integers in shaders");
    nativeDouble = (flags & 1) && features.shaderFloat64;
    skip = (flags >> 16) & 7;
    passLimit = (flags >> 20) & 0xFF;
    shared = (flags >> 19) & 1;
    // A decoder's pictures to be converted (vv_v1_convert): copied out of the
    // slots for the conversion, never read where they are.
    convertsShared = shared && (flags >> 1) & 1;
    pictures = shared && !convertsShared && (flags >> 2) & 1;  // (VMAF v1 only: decided below, once the device is made)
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
    // Win32 external memory, where the driver has it: for frames from a
    // decoder (shared, or its Direct3D textures: vv_pictures).
    const bool externalMemory = has(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
    if (shared && !externalMemory)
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
    if (narrowSubgroup) {
        for (int shader : { kShader_cambi_cvalues_slide_16, kShader_cambi_cvalues_slide_24,
                            kShader_cambi_cvalues_slide, kShader_adm_fused_0_8,
                            kShader_adm_fused_0_16, kShader_adm_fused, kShader_adm_fused_0_8_img,
                            kShader_adm_fused_0_16_img, kShader_adm_fused_0_8_skip, kShader_adm_fused_0_16_skip,
                            kShader_adm_fused_0_8_img_skip, kShader_adm_fused_0_16_img_skip })
            subgroupSizes[shader] = narrowSubgroup;
    }
    // A decoder's copies waited for by the context (vv_import_timeline,
    // vv_commit_after), where the driver has timeline semaphores it can share;
    // else the decoder waits for its copies itself.
    if (shared && has(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME) && has(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME)
        && api->vkGetPhysicalDeviceFeatures2) {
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
    // Intel's GPUs run ADM's shaders fastest at 8 lanes (Core Ultra 9 285K's
    // iGPU: ADM 2.97 -> 2.42 ms a 1080p pair), but the fused decouple and
    // masking (adm_dcm) at 16 (0.64 -> 0.44 ms at scale 0), and so the CSF
    // denominator's passes (4K: scale 0 0.213 -> 0.197 ms, 1-3 0.153 -> 0.140);
    // MS-SSIM's two passes at 16 lanes (the driver chose 32: 4K 10-bit luma
    // 22.3 -> 33.0 pairs a second). The others at the driver's choice. Subgroup
    // operations are only integer sums here (the same in any order): the
    // width changes no sum.
    if (subgroupSizeControl && properties.vendorID == 0x8086) {
        for (int i = 0; i < kShaderCount; ++i) {
            const char *name = shader_name(i);
            if (!strncmp(name, "adm_", 4))
                subgroupSizes[i] = !strncmp(name, "adm_dcm", 7) || !strcmp(name, "adm_csf_den_0")
                                   || !strcmp(name, "adm_csf_den") ? 16 : 8;
            else if (!strncmp(name, "ms_ssim", 7))
                subgroupSizes[i] = 16;
        }
    }
    if (const char *text = getenv("VV_ADM_FUSED"))
        admFused = strcmp(text, "0") != 0;
    if (properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
        copyThreads = std::clamp(std::thread::hardware_concurrency(), 1u, 4u);
    if (const char *text = getenv("VV_COPY_THREADS"))
        copyThreads = (unsigned)std::clamp(atoi(text), 1, 16);
    if (const char *text = getenv("VV_DIRECT_FRAMES"))
        direct = strcmp(text, "0") != 0;
    // Only where the staging memory is the GPU's own (an integrated GPU, or
    // barFrames): a discrete GPU's shaders would read system memory across
    // PCIe -- an RTX 5090's 4K pair took 13.6 ms of GPU time that way against
    // 1.5 with the copy.
    api->vkGetPhysicalDeviceMemoryProperties(physical, &memoryProperties);
    if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && !shared) {
        // The device-local heap's host-visible type (Resizable BAR), on a
        // heap of at least 1 GiB (without it, a 256 MB window) and with room
        // for the slots' frames many times over (VMAF v1's: their chroma
        // planes too, for SpEED).
        const VkMemoryPropertyFlags bar = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                          | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkDeviceSize frameBytes = (v1 ? 3ull : 2ull) * (((uint32_t)w * (bpc > 8 ? 2 : 1) + 3) & ~3u) * (uint32_t)h;
        const VkDeviceSize needed = frameBytes * (VkDeviceSize)(((flags >> 8) & 0xFF) ? std::clamp((flags >> 8) & 0xFF, 1, 16) : 3);
        for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; ++i) {
            const VkMemoryType &type = memoryProperties.memoryTypes[i];
            const VkDeviceSize heap = memoryProperties.memoryHeaps[type.heapIndex].size;
            if ((type.propertyFlags & bar) == bar && heap >= (1ull << 30) && needed * 8 <= heap)
                barFrames = true;
        }
        if (const char *text = getenv("VV_BAR_FRAMES"))
            barFrames = barFrames && strcmp(text, "0") != 0;
    }
    // VMAF v1: read where they are, in the GPU's own memory, when a decoder
    // writes them (shared); host memory, which the GPU reads more slowly than
    // its own (measured on a Radeon 780M: by the passes reading the pictures,
    // more than the copy costs), is copied first -- with barFrames, from the
    // GPU's own memory (an RTX 5090's 4K 10-bit pair: the frames' copy 0.67
    // -> 0.07 ms of GPU time, SpEED's pass reading the chroma 0.24 -> 0.01).
    if (v1) {
        direct = shared && !convertsShared;
    } else {
        direct = direct && (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || barFrames || shared);
        barFrames = barFrames && direct;
    }
    if (const char *text = getenv("VV_VIF_FUSED"))
        vifFused = strcmp(text, "0") != 0;
    // vif_fused adds up its group's sums with subgroup arithmetic (Vulkan
    // 1.1's, optional): without it, VIF's two passes.
    {
        VkPhysicalDeviceSubgroupProperties subgroup = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
        VkPhysicalDeviceProperties2 query = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        query.pNext = &subgroup;
        if (api->vkGetPhysicalDeviceProperties2)
            api->vkGetPhysicalDeviceProperties2(physical, &query);
        const VkSubgroupFeatureFlags needed = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        if (!(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) || (subgroup.supportedOperations & needed) != needed)
            vifFused = subgroupSums = false;
    }
    if (const char *text = getenv("VV_ADM_BOTH"))
        admBoth = strcmp(text, "0") != 0;
    // For experiments: VV_SUBGROUP="shader=16,shader=8" or "*=16".
    if (const char *text = getenv("VV_SUBGROUP")) {
        std::string spec = text;
        size_t at = 0;
        while (at < spec.size()) {
            size_t end = spec.find(',', at);
            std::string item = spec.substr(at, end == std::string::npos ? std::string::npos : end - at);
            size_t equals = item.find('=');
            if (equals != std::string::npos) {
                std::string name = item.substr(0, equals);
                uint32_t size = (uint32_t)atoi(item.c_str() + equals + 1);
                for (int i = 0; i < kShaderCount; ++i)
                    if (name == "*" || name == shader_name(i))
                        subgroupSizes[i] = size;
            }
            if (end == std::string::npos)
                break;
            at = end + 1;
        }
    }
    if (shared) {
        VkPhysicalDeviceIDProperties ids = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES };
        VkPhysicalDeviceProperties2 properties2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        properties2.pNext = &ids;
        api->vkGetPhysicalDeviceProperties2(physical, &properties2);
        memcpy(deviceUuid, ids.deviceUUID, VK_UUID_SIZE);
        memcpy(driverUuid, ids.driverUUID, VK_UUID_SIZE);
    }
    decoupleVariant = (flags >> 28) & 7;
    admFused = admFused && admBoth && !v1 && !decoupleVariant && !passLimit;

    uint32_t familyCount = 0;
    api->vkGetPhysicalDeviceQueueFamilyProperties(physical, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    api->vkGetPhysicalDeviceQueueFamilyProperties(physical, &familyCount, families.data());
    // A compute queue without graphics if there is one (an AMD GPU's async
    // compute): the work of others on the GPU's graphics queue (a decoder's
    // copies by Direct3D 11, say) then need not wait behind this one's.
    // VV_COMPUTE_QUEUE=0 for the first queue with compute, to compare.
    const char *computeQueue = getenv("VV_COMPUTE_QUEUE");
    const bool computeOnly = !computeQueue || strcmp(computeQueue, "0") != 0;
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
    samples16 = storage16.storageBuffer16BitAccess && features.shaderInt16;
    if (const char *text = getenv("VV_SAMPLES16"))
        samples16 = samples16 && strcmp(text, "0") != 0;
    enabled.shaderInt16 = samples16 ? VK_TRUE : VK_FALSE;
    storage16 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES };
    storage16.storageBuffer16BitAccess = samples16 ? VK_TRUE : VK_FALSE;
    enabled.shaderFloat64 = nativeDouble ? VK_TRUE : VK_FALSE;
    VkPhysicalDevice8BitStorageFeaturesKHR storage8 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES_KHR };
    VkPhysicalDeviceShaderFloat16Int8FeaturesKHR int8 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR };
    if (has(VK_KHR_8BIT_STORAGE_EXTENSION_NAME) && has(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME)
        && api->vkGetPhysicalDeviceFeatures2) {
        VkPhysicalDeviceFeatures2 query = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        storage8.pNext = &int8;
        query.pNext = &storage8;
        api->vkGetPhysicalDeviceFeatures2(physical, &query);
    }
    samples8 = storage8.storageBuffer8BitAccess && int8.shaderInt8;
    if (const char *text = getenv("VV_SAMPLES8"))
        samples8 = samples8 && strcmp(text, "0") != 0;
    storage8 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES_KHR };
    storage8.storageBuffer8BitAccess = VK_TRUE;
    int8 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR };
    int8.shaderInt8 = VK_TRUE;
    if (samples8) {
        extensions.push_back(VK_KHR_8BIT_STORAGE_EXTENSION_NAME);
        extensions.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
    }
    // Experiments (VV_PIPELINE_STATS=<file>): what the driver's compiler made
    // of each shader, appended to the file as its pipeline is made.
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR executables = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR };
    if (const char *file = getenv("VV_PIPELINE_STATS"); file && *file
        && has(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) {
        extensions.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        executables.pipelineExecutableInfo = VK_TRUE;
        executables.pNext = subgroupSizeControl ? &sizeControl : nullptr;
        statsFile = file;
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
        waitSemaphores = (PFN_vkWaitSemaphores)api->vkGetDeviceProcAddr(device, "vkWaitSemaphores");
        timelines = importSemaphore && createSemaphore && destroySemaphore && waitSemaphores;
    }
    vk.vkGetDeviceQueue(device, queueFamily, 0, &queue);
    if (shared) {
        getMemoryHandle = (PFN_vkGetMemoryWin32HandleKHR)api->vkGetDeviceProcAddr(device, "vkGetMemoryWin32HandleKHR");
        if (!getMemoryHandle)
            return fail(-4, deviceName + " cannot share its memory with a decoder");
    }
    if (externalMemory)
        memoryHandleProperties = (PFN_vkGetMemoryWin32HandlePropertiesKHR)api->vkGetDeviceProcAddr(
            device, "vkGetMemoryWin32HandlePropertiesKHR");
    // The pictures from a decoder's textures: VMAF v1 at 8 or 10 bits (NV12,
    // P010), motion against the frame before (not the five-frame window).
    pictures = pictures && v1 && (bpc == 8 || bpc == 10) && !options.fiveFrameWindow && memoryHandleProperties;
    split = shared && !pictures && (flags >> 3) & 1;  // the pictures need no planes in the slots

    VkCommandPoolCreateInfo poolInfo = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = queueFamily;
    if (vk.vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool) != VK_SUCCESS)
        return fail(-1, "vkCreateCommandPool failed");
    // A set a pass, and one a frame slot more for each pass that reads the
    // frames: VMAF v1 with CAMBI and SpEED about 150 passes and 7 a slot (up
    // to 16 slots); VMAF v0.6.1 fewer.
    const VkDescriptorPoolSize poolSizes[2] = { { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 512 * kMaxBindings },
                                                { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 256 } };  // (vv_pictures')
    VkDescriptorPoolCreateInfo descriptorInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    descriptorInfo.maxSets = 512;
    descriptorInfo.poolSizeCount = 2;
    descriptorInfo.pPoolSizes = poolSizes;
    if (vk.vkCreateDescriptorPool(device, &descriptorInfo, nullptr, &descriptorPool) != VK_SUCCESS)
        return fail(-1, "vkCreateDescriptorPool failed");

    const uint32_t sampleBytes = bpc > 8 ? 2 : 1;
    strideBytes = ((uint32_t)w * sampleBytes + 3) & ~3u;
    planeBytes = strideBytes * (uint32_t)h;
    // The distorted plane's offset in a slot's staging buffer when it holds
    // both planes: a multiple of 256, which any storage buffer offset
    // alignment divides (the passes bind the plane there when they read it in
    // place).
    // In split mode each of a slot's two buffers holds one video's planes,
    // laid out alike: the luma at 0, then its chroma.
    disOffset = split ? 0 : (planeBytes + 255) & ~255u;
    const bool apart = direct && !shared;  // VMAF v0.6.1's distorted plane in stagingDis
    VkDeviceSize stagingBytes = apart || split ? planeBytes : (VkDeviceSize)disOffset + planeBytes;
    if (v1 && shared) {  // 4:2:0's chroma as libvmaf takes it, w/2 x h/2, its rows a word apart
        const uint32_t chromaStride = ((uint32_t)(w / 2) * (bpc > 8 ? 2 : 1) + 3) & ~3u;
        sharedChroma = (uint32_t)((stagingBytes + 255) & ~VkDeviceSize(255));
        sharedChromaSpacing = (chromaStride * (uint32_t)(h / 2) + 255) & ~255u;
        sharedChromaStride = chromaStride;
        stagingBytes = (VkDeviceSize)sharedChroma + (split ? 2ull : 4ull) * sharedChromaSpacing;
    }
    // The pictures read where a decoder left them (vv_pictures): nothing is
    // written into the slots' shared buffers, which are made only for a
    // decoder to import (at 4K they were 3 x 47 MB).
    if (pictures)
        stagingBytes = 4096;
    const VkDeviceSize pixels = (VkDeviceSize)w * h;
    const int w1 = (w + 1) / 2, h1 = (h + 1) / 2, w2 = (w1 + 1) / 2, h2 = (h1 + 1) / 2;
    const int rw1 = (w / 2 + 1) / 2, rh1 = (h / 2 + 1) / 2;
    const VkDeviceSize v0 = v1 ? 0 : 1, only1 = v1 ? 1 : 0;  // buffers one of the two uses hold 4 bytes in the other
    // VIF's vertical results: only the two-pass VIF writes them (vif_fused
    // keeps them in group memory) -- 166 MB at 4K.
    const VkDeviceSize twoPass = vifFused && !nativeDouble ? 0 : 1;
    // ADM's decoupled images: only the separate decouple and masking passes
    // write them -- adm_dcm keeps them in group memory (190 MB at 4K).
    const VkDeviceSize decoupled = admFused ? 0 : 1;
    // VMAF v1 without motion or ADM (flag bits 16 and 18): the previous
    // reference and ADM's band images are not made (at 4K 16-bit, 33 and
    // about 30 MB).
    const VkDeviceSize prevUsed = v1 && (skip & 1) ? 0 : 1, bandsUsed = v1 && (skip & 4) ? 0 : 1;
    struct { Buffer *buffer; VkDeviceSize bytes; } sized[] = {
        { &picRef, direct ? 4 : planeBytes }, { &picDis, direct ? 4 : planeBytes },
        // Motion's blur, 16-bit: two pixels a word.
        { &blur[0], (VkDeviceSize)(w + 1) / 2 * h * 4 * v0 + 4 }, { &blur[1], (VkDeviceSize)(w + 1) / 2 * h * 4 * v0 + 4 },
        { &vifTmp, pixels * 4 * kVifTmpWords * v0 * twoPass + 4 },
        // vif_fused keeps both pictures' samples in rdRef (a word each position).
        { &rdRef[0], (VkDeviceSize)w1 * h1 * 4 * v0 + 4 }, { &rdDis[0], (VkDeviceSize)w1 * h1 * 4 * v0 * twoPass + 4 },
        { &rdRef[1], (VkDeviceSize)rw1 * rh1 * 4 * v0 + 4 }, { &rdDis[1], (VkDeviceSize)rw1 * rh1 * 4 * v0 * twoPass + 4 },
        // VMAF v1's previous reference, unless read from its slot (direct).
        { &picPrev[0], planeBytes * only1 * (direct ? 0 : 1) * prevUsed + 4 },
        { &picPrev[1], planeBytes * only1 * (direct ? 0 : 1) * prevUsed + 4 },
        { &logTable, 16384 * 4 }, { &divTable, 65536 * 4 },
        // VMAF v0.6.1's: scales 0 and 2 two words a position at scale 0, 1 and 3
        // three. VMAF v1's ADM (adm_fused.slang): scale 2's bands at [0], as
        // wide as they are, and scale 1's or 3's at [1], four words a position.
        { &bandsRef[0], (v1 ? (VkDeviceSize)((w2 + 1) / 2) * ((h2 + 1) / 2) * 16 : (VkDeviceSize)w1 * h1 * 8) * bandsUsed + 4 },
        { &bandsDis[0], (v1 ? (VkDeviceSize)((w2 + 1) / 2) * ((h2 + 1) / 2) * 16 : (VkDeviceSize)w1 * h1 * 8) * bandsUsed + 4 },
        { &bandsRef[1], (VkDeviceSize)w2 * h2 * (v1 ? 16 : 12) * bandsUsed + 4 },
        { &bandsDis[1], (VkDeviceSize)w2 * h2 * (v1 ? 16 : 12) * bandsUsed + 4 },
        { &bandsARef[0], (VkDeviceSize)w1 * h1 * 4 * v0 + 4 }, { &bandsADis[0], (VkDeviceSize)w1 * h1 * 4 * v0 + 4 },
        { &bandsARef[1], (VkDeviceSize)w2 * h2 * 4 * v0 + 4 }, { &bandsADis[1], (VkDeviceSize)w2 * h2 * 4 * v0 + 4 },
        // VMAF v1 passes nothing between ADM's passes (adm_fused.slang).
        { &admR, (VkDeviceSize)w1 * h1 * 16 * v0 * decoupled + 4 },
        { &admA, (VkDeviceSize)w1 * h1 * 16 * v0 * decoupled + 4 },
        { &admF, (VkDeviceSize)w1 * h1 * 16 * v0 * decoupled + 4 }, { &acc, kSlots * 8 },
        { &admRB, (VkDeviceSize)w1 * h1 * 16 * v0 * (admBoth ? 1 : 0) * decoupled + 4 },
        { &admAB, (VkDeviceSize)w1 * h1 * 16 * v0 * (admBoth ? 1 : 0) * decoupled + 4 },
        { &admFB, (VkDeviceSize)w1 * h1 * 16 * v0 * (admBoth ? 1 : 0) * decoupled + 4 },
        // Six 64-bit sums a row of contrast masking at each scale: at most its
        // band images' rows.
        { &admRows[0], (VkDeviceSize)h1 * 6 * 8 * (admFused ? 1 : 0) + 4 },
        { &admRows[1], (VkDeviceSize)h2 * 6 * 8 * (admFused ? 1 : 0) + 4 },
        { &admRows[2], (VkDeviceSize)((h2 + 1) / 2) * 6 * 8 * (admFused ? 1 : 0) + 4 },
        { &admRows[3], (VkDeviceSize)((h2 + 3) / 4) * 6 * 8 * (admFused ? 1 : 0) + 4 },
    };
    for (auto &entry : sized) {
        if (int error = create_buffer(*entry.buffer, entry.bytes, false))
            return error;
    }

    const int depth = std::clamp((flags >> 8) & 0xFF, 1, 16);
    slots.resize((size_t)(((flags >> 8) & 0xFF) ? depth : 3));
    // VMAF v1 read where they are: the slots' pictures stay as long as the
    // frames after read them as their previous (staging()): a slot or two
    // more, for as many frames in flight.
    if (v1 && direct && !pictures)
        slots.resize(std::min<size_t>(16, slots.size() + (options.fiveFrameWindow ? 2 : 1)));
    std::vector<VkCommandBuffer> commands(slots.size());
    VkCommandBufferAllocateInfo allocate = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    allocate.commandPool = commandPool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = (uint32_t)slots.size();
    if (vk.vkAllocateCommandBuffers(device, &allocate, commands.data()) != VK_SUCCESS)
        return fail(-1, "vkAllocateCommandBuffers failed");
    for (size_t i = 0; i < slots.size(); ++i) {
        Slot &slot = slots[i];
        slot.commands = commands[i];
        VkFenceCreateInfo fenceInfo = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        if (vk.vkCreateFence(device, &fenceInfo, nullptr, &slot.fence) != VK_SUCCESS)
            return fail(-1, "vkCreateFence failed");
        if (int error = create_buffer(slot.staging, stagingBytes, !shared, shared, !shared))
            return error;
        if (int error = split ? create_buffer(slot.stagingDis, stagingBytes, false, true, false)
                              : create_buffer(slot.stagingDis, apart ? planeBytes : 4, true, false, true))
            return error;
        if (int error = create_buffer(slot.result, kSlots * 8, true))
            return error;
    }
    // Timing tests (VV_GPU_TIME=<file>): the profiler's timestamps (vv_profile),
    // and its report appended to the file when the context closes (~vv_context).
    if (const char *file = getenv("VV_GPU_TIME"); file && *file) {
        timeFile = file;
        if (int error = enable_profile())
            return error;
    }
    // The tables, and zeros where a first frame reads before anything wrote:
    // the previous blur (as the CUDA code's memset) and the band images.
    std::vector<uint32_t> table(65536);
    for (uint32_t i = 0; i < 32768; ++i)
        table[i] = cuda_log_generate(32768 + i);  // log2(32768..65535) * 2048: values 30720..32768
    // Two entries a word (vif_stats.slang's log_generate).
    for (uint32_t i = 0; i < 16384; ++i)
        table[i] = table[2 * i] | (table[2 * i + 1] << 16);
    if (int error = upload(logTable, table.data(), 16384 * 4))
        return error;
    const float div_Q_factor = 1073741824;  // 2^30
    for (int i = -32768; i < 32768; ++i) {
        // The CUDA kernel divides in float; the CPU code's table (div_lookup
        // of integer_adm.h), which VMAF v1 follows, in integers.
        table[(size_t)(i + 32768)] = i == 0 ? 0 : v1 ? (uint32_t)(1073741824 / i)
                                                    : (uint32_t)(int32_t)(div_Q_factor / float(i));
    }
    if (int error = upload(divTable, table.data(), 65536 * 4))
        return error;
    {
        VkCommandBuffer cb = slots[0].commands;
        VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk.vkBeginCommandBuffer(cb, &begin);
        for (Buffer *buffer : { &blur[0], &blur[1], &vifTmp, &rdRef[0], &rdDis[0], &rdRef[1], &rdDis[1],
                                &bandsRef[0], &bandsDis[0], &bandsRef[1], &bandsDis[1], &bandsARef[0],
                                &bandsADis[0], &bandsARef[1], &bandsADis[1], &admR, &admA, &admF,
                                &admRB, &admAB, &admFB, &picPrev[0], &picPrev[1] })
            vk.vkCmdFillBuffer(cb, buffer->buffer, 0, VK_WHOLE_SIZE, 0);
        vk.vkEndCommandBuffer(cb);
        if (run_now(cb) != VK_SUCCESS)
            return fail(-1, "clearing the GPU buffers failed");
    }
    if (int error = build_passes())
        return error;
    return compile_pipelines();
}

// --------------------------------------------------------------------- API

// The GPUs Vulkan lists; the index is what vv_create takes. Returns how many
// there are, or a negative error. `flags`: 1 = usable (64-bit integers),
// 2 = has double.
VV_EXPORT int vv_device(int index, char *name, int nameBytes, uint32_t *vendor, uint32_t *type, uint32_t *flags)
{
    InstanceApi *api = instance_api();
    if (!api)
        return -1;
    std::vector<VkPhysicalDevice> devices = physical_devices(api);
    if (index >= 0 && index < (int)devices.size()) {
        VkPhysicalDeviceProperties properties;
        api->vkGetPhysicalDeviceProperties(devices[(size_t)index], &properties);
        VkPhysicalDeviceFeatures features;
        api->vkGetPhysicalDeviceFeatures(devices[(size_t)index], &features);
        if (name && nameBytes > 0) {
            strncpy(name, properties.deviceName, (size_t)nameBytes - 1);
            name[nameBytes - 1] = 0;
        }
        if (vendor) *vendor = properties.vendorID;
        if (type) *type = (uint32_t)properties.deviceType;
        if (flags) *flags = (features.shaderInt64 ? 1u : 0u) | (features.shaderFloat64 ? 2u : 0u);
    }
    return (int)devices.size();
}

// `flags`: 1 = use the GPU's double where it has one (the scores are the
// same; see shaders/vif_hori.slang); bits 8-15 = frames in flight (0: 3).
// Bits 16-18 leave out motion, VIF or ADM, and bits 20-27 all but the first
// N passes of VIF and ADM, to time the others. Bit 19: the frames come from
// GPU memory a decoder shares (vv_shared_next, vv_export); with it, bit 2:
// VMAF v1's pictures read where the decoder left them (vv_pictures, where
// the context can: vv_pictures_mode), bit 3: each slot's planes in two
// buffers, one for each decoder (vv_export_part), and bit 1: VMAF v1's
// pictures to be converted (vv_v1_convert, vv_convert_source), copied out
// of the slots rather than read there. Bits 28-30: the scale-0 decouple
// shader's VARIANT, for the diagnosis.
VV_EXPORT int vv_create(vv_context **out, int device, int width, int height, int bitDepth, int flags)
{
    vv_context *context = new vv_context();
    int error = context->init(device, width, height, bitDepth, flags);
    if (error) {
        delete context;
        *out = nullptr;
        return error;
    }
    *out = context;
    return 0;
}

VV_EXPORT void vv_destroy(vv_context *context) { delete context; }

VV_EXPORT const char *vv_error() { return g_error.c_str(); }

// The commit of libvmaf-fast the library was built from (as libvmaf's
// vmaf_version() gives its own), "unknown" when built outside the script.
#ifndef VV_COMMIT
#define VV_COMMIT "unknown"
#endif
VV_EXPORT const char *vv_version() { return VV_COMMIT; }

// GPU `device`'s memory (vv_device's index) that this process uses and may use, summed over its own heaps
// (VK_EXT_memory_budget: the process's use, and the driver's budget, which the OS lowers as other programs need the
// memory), and the bytes of the process's buffers that had to go in other memory, the GPU's being full. Windows
// rarely refuses the GPU's own memory (it pages it out instead), so `used` above `budget` is the usual sign of work
// too big for the GPU. Returns 0, or -1 where the driver reports no budget. Any thread may call it.
VV_EXPORT int vv_memory(int device, uint64_t *used, uint64_t *budget, uint64_t *spilled)
{
    InstanceApi *api = instance_api();
    if (!api || !api->vkGetPhysicalDeviceMemoryProperties2)
        return -1;
    const std::vector<VkPhysicalDevice> devices = physical_devices(api);
    if (device < 0 || device >= (int)devices.size())
        return -1;
    const VkPhysicalDevice physical = devices[(size_t)device];
    uint32_t count = 0;
    api->vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> listed(count);
    api->vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, listed.data());
    const bool reported = std::any_of(listed.begin(), listed.begin() + count, [](const VkExtensionProperties &e) {
        return strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
    });
    if (!reported)
        return -1;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT heaps = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT };
    VkPhysicalDeviceMemoryProperties2 properties = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2 };
    properties.pNext = &heaps;
    api->vkGetPhysicalDeviceMemoryProperties2(physical, &properties);
    *used = *budget = 0;
    for (uint32_t heap = 0; heap < properties.memoryProperties.memoryHeapCount; ++heap) {
        if (properties.memoryProperties.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            *used += heaps.heapUsage[heap];
            *budget += heaps.heapBudget[heap];
        }
    }
    *spilled = g_spilled;
    return 0;
}

// The next frame pair's luma planes (16-bit little-endian samples above 8
// bits). `score` 0: only motion is calculated for the frame (libvmaf's
// n_subsample), and `distorted` may be null.
VV_EXPORT int vv_submit(vv_context *context, const uint8_t *reference, ptrdiff_t referenceStride,
                        const uint8_t *distorted, ptrdiff_t distortedStride, int score)
{
    return context->submit(reference, referenceStride, distorted, distortedStride, score != 0);
}

// The memory to write the next pair's luma planes to (rows *stride bytes
// apart), and vv_commit to score them: vv_submit without its copy. Only to
// write: on a discrete GPU it can be the GPU's own memory, across PCIe,
// which the CPU reads very slowly.
VV_EXPORT int vv_staging(vv_context *context, uint8_t **reference, uint8_t **distorted, uint32_t *stride)
{
    *stride = context->strideBytes;
    if (context->shared)
        return fail(-3, "this context takes its frames from GPU memory");
    if (context->converting)
        return fail(-3, "this context converts its pictures: they go in with vv_submit_v1");
    return context->staging(reference, distorted);
}

VV_EXPORT int vv_commit(vv_context *context, int score) { return context->commit(score != 0); }

// For a context made with flag bit 19: a decoder's timeline semaphore (an
// opaque Win32 handle of a VkSemaphore of the same GPU and driver, exported
// by Vulkan), which its copies into the slots signal. The caller closes the
// handle. 0, or negative (-4: the device takes no timeline semaphores; the
// decoder then waits for its copies before vv_commit, as without).
VV_EXPORT int vv_import_timeline(vv_context *context, void *handle)
{
    if (!context->shared)
        return fail(-3, "this context takes its frames from host memory");
    if (!context->timelines)
        return fail(-4, "this GPU's Vulkan takes no timeline semaphores from other APIs");
    if (context->copied)
        return fail(-3, "a timeline semaphore is already imported");
    VkSemaphoreTypeCreateInfo type = { VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo info = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    info.pNext = &type;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    if (context->createSemaphore(context->device, &info, nullptr, &semaphore) != VK_SUCCESS)
        return fail(-1, "vkCreateSemaphore failed");
    VkImportSemaphoreWin32HandleInfoKHR import = { VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR };
    import.semaphore = semaphore;
    import.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    import.handle = handle;
    if (context->importSemaphore(context->device, &import) != VK_SUCCESS) {
        context->destroySemaphore(context->device, semaphore, nullptr);
        return fail(-4, "Vulkan cannot take the decoder's timeline semaphore");
    }
    context->copied = semaphore;
    try {
        context->submitter = std::thread(&vv_context::submit_thread, context);
    } catch (const std::system_error &) {
        context->copied = VK_NULL_HANDLE;
        context->destroySemaphore(context->device, semaphore, nullptr);
        return fail(-1, "the submit thread could not start");
    }
    return 0;
}

// The next vv_commit's frame is in its slot once the imported timeline
// semaphore reaches `value` (the decoder's last copy of it): the context's
// submit thread submits its work then, and the caller need not wait.
VV_EXPORT int vv_commit_after(vv_context *context, uint64_t value)
{
    if (!context->copied)
        return fail(-3, "no timeline semaphore is imported");
    context->copiedValue = value;
    return 0;
}

// For a context made with flag bit 19 (frames from GPU memory): the staging
// buffer the next pair's luma planes are to be written into by the API that
// imported it -- *slot says which (they take turns), the reference's rows
// start at offset 0 and the distorted's at *disOffset, *stride bytes apart
// (in split mode, flag bit 3: at *disOffset, 0, of its own buffer,
// vv_export_part's part 1). Once they are written (and that API has finished
// writing), vv_commit.
// Returns how many slots there are. A context reading a decoder's pictures
// (vv_pictures) begins each frame here too, but its buffers hold no planes
// (they are 4096 bytes): nothing may be written into them.
VV_EXPORT int vv_shared_next(vv_context *context, int *slot, uint32_t *stride, uint32_t *disOffset)
{
    if (!context->shared)
        return fail(-3, "this context takes its frames from host memory");
    uint8_t *unused[2];
    if (int error = context->staging(&unused[0], &unused[1]))
        return error;
    *slot = (int)context->nextSlot;
    *stride = context->strideBytes;
    *disOffset = context->disOffset;  // where the distorted plane starts
    return (int)context->slots.size();
}

// The frame begun's pictures where a decoder left them (a context made with
// flag bit 2 -- vv_pictures_mode says whether it takes them): each its
// texture's KMT handle (a Direct3D 11 texture shared without a mutex), the
// texture's size and its first sample's place in it, NV12 (8-bit) or P010
// (10-bit, the samples' bits at the top). Instead of the frame's planes in
// the slot's staging buffer: the pictures must stay as they are until the
// frame is done -- and the reference until the next frame is (its motion).
VV_EXPORT int vv_pictures(vv_context *context, void *reference, uint32_t referenceW, uint32_t referenceH,
                          int referenceX, int referenceY, void *distorted, uint32_t distortedW, uint32_t distortedH,
                          int distortedX, int distortedY)
{
    return context->set_pictures(reference, referenceW, referenceH, referenceX, referenceY, distorted, distortedW,
                                 distortedH, distortedX, distortedY);
}

// 1 if the context takes its frames' pictures from a decoder's textures
// (vv_pictures), else 0.
VV_EXPORT int vv_pictures_mode(vv_context *context) { return context->pictures ? 1 : 0; }

// One of a slot's staging buffers as a Win32 handle another API on this GPU
// imports (an opaque Win32 handle of a dedicated allocation of *bytes: CUDA's
// cuImportExternalMemory, or Vulkan's VkImportMemoryWin32HandleInfoKHR with
// what vv_shared_device gives): part 0 the slot's buffer, which holds both
// videos' planes; in split mode (flag bit 3) part 0 the reference's and
// part 1 the distorted's, laid out alike. The caller closes the handle once
// it has imported it; the memory lives as long as the context.
VV_EXPORT int vv_export_part(vv_context *context, int slot, int part, void **handle, uint64_t *bytes)
{
    if (!context->shared || slot < 0 || slot >= (int)context->slots.size() || part < 0
        || part > (context->split ? 1 : 0))
        return fail(-3, "no such shared buffer");
    const Slot &exported = context->slots[(size_t)slot];
    const Buffer &buffer = part ? exported.stagingDis : exported.staging;
    VkMemoryGetWin32HandleInfoKHR info = { VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR };
    info.memory = buffer.memory;
    info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    HANDLE win32 = nullptr;
    VkResult result = context->getMemoryHandle(context->device, &info, &win32);
    if (result != VK_SUCCESS)
        return fail(-1, "vkGetMemoryWin32HandleKHR failed (" + std::to_string(result) + ")");
    *handle = win32;
    *bytes = buffer.allocation;
    return 0;
}

// vv_export_part's part 0.
VV_EXPORT int vv_export(vv_context *context, int slot, void **handle, uint64_t *bytes)
{
    return vv_export_part(context, slot, 0, handle, bytes);
}

// For a context made with flag bit 19: what another Vulkan device must match
// to import the staging buffers vv_export gives -- the GPU and driver
// (VkPhysicalDeviceIDProperties' deviceUUID and driverUUID, 16 bytes each:
// Vulkan imports an opaque handle only where both are the exporter's) -- and
// the memory type they were allocated from, the index the importer allocates
// with (the same GPU and driver list the same types).
VV_EXPORT int vv_shared_device(vv_context *context, uint8_t *deviceUuid, uint8_t *driverUuid, uint32_t *memoryType)
{
    if (!context->shared)
        return fail(-3, "this context takes its frames from host memory");
    memcpy(deviceUuid, context->deviceUuid, VK_UUID_SIZE);
    memcpy(driverUuid, context->driverUuid, VK_UUID_SIZE);
    *memoryType = context->slots[0].staging.memoryType;
    return 0;
}

// Waits for every submitted frame.
VV_EXPORT int vv_flush(vv_context *context) { return context->flush(); }

// VMAF v1's CAMBI of the distorted frames on the GPU, for a context made by
// vv_create_v1, before its first frame. `options`: cambi_high_res_speedup,
// cambi_vis_lum_threshold, cambi_max_val, the topk in effect, window_size,
// tvi_threshold, max_log_contrast, the eotf in effect (0 bt1886, 1 pq), and
// test flags: 1 pools every scale on the CPU (0: only where the GPU's sum is
// not exact in a double), 2 counts the c-values pixel by pixel (CVALUES, not
// CVALUES_SLIDE): nine doubles. -4 for options it does
// not calculate (max_log_contrast other than 2).
VV_EXPORT int vv_v1_cambi(vv_context *context, const double *options)
{
    return context->enable_cambi(options);
}
// Every frame's CAMBI score (cambi.c's, with cambi_max_val), after vv_flush;
// NaN for a frame that was not scored. Returns the number of frames, or -5
// when a frame has a sample above its bit depth's largest (as cambi.c fails).
VV_EXPORT int vv_v1_cambi_scores(vv_context *context, double *out, unsigned frames)
{
    if (!context->cambi)
        return fail(-3, "CAMBI is not calculated in this context");
    const Blocks<FrameRecord> &records = context->records;
    const unsigned n = (unsigned)std::min<size_t>(frames, records.size());
    for (unsigned i = 0; i < n; ++i) {
        out[i] = NAN;
        if (!records[i].scored)
            continue;
        if (records[i].cambiError == -5)
            return fail(-5, "CAMBI: frame " + std::to_string(i) + " has a sample above its bit depth's largest");
        if (records[i].cambiError == -6)
            return fail(-6, "CAMBI: frame " + std::to_string(i) + "'s top k is not exact in a double");
        out[i] = records[i].cambi;
    }
    return (int)records.size();
}

// For tests and benchmarks of a context made with flag bit 19 (frames from
// GPU memory): a slot's staging buffer filled with these two luma planes
// (rows of the context's stride, as vv_shared_next describes them), as a
// decoder would write them.
VV_EXPORT int vv_test_fill_slot(vv_context *context, int slot, const uint8_t *reference, const uint8_t *distorted)
{
    if (!context->shared || slot < 0 || slot >= (int)context->slots.size())
        return fail(-3, "no such shared buffer");
    if (context->pictures)  // (the staging buffers are then a few bytes)
        return fail(-3, "this context reads the pictures where a decoder left them (vv_pictures)");
    std::vector<uint8_t> planes((size_t)context->disOffset + context->planeBytes);
    memcpy(planes.data(), reference, context->planeBytes);
    memcpy(planes.data() + context->disOffset, distorted, context->planeBytes);
    return context->upload(context->slots[(size_t)slot].staging, planes.data(), planes.size());
}

// VMAF v1's SpEED chroma on the GPU (and libvmaf's est_params on the CPU,
// v1_speed.c), for a context made by vv_create_v1, before its first frame;
// its frames then go in with vv_submit_v1 (or, from a decoder, their chroma
// with vv_chroma_staging). `options`: speed_kernelscale, speed_prescale,
// 1 if speed_prescale_method is bilinear (else 0), speed_sigma_nn,
// speed_nn_floor, speed_weight_var_mode, speed_max_val: seven doubles. -4
// for what it does not calculate (a prescale method other than bilinear, a
// bit depth picture_copy reads as 8 bits).
VV_EXPORT int vv_v1_speed(vv_context *context, const double *options)
{
    return context->enable_speed(options);
}

// The next frame pair, with its chroma: `planes` and `strides` of the
// reference's Y, U and V and of the distorted's (4:2:0; samples as
// vv_submit's). `score` as vv_submit's (the distorted's planes may then be null).
VV_EXPORT int vv_submit_v1(vv_context *context, const uint8_t *const *planes, const ptrdiff_t *strides, int score)
{
    return context->submit_v1(planes, strides, score != 0);
}

// The HDR models' picture conversion (libvmaf's vmaf_picture_convert) on the
// GPU, for a context made by vv_create_v1 at the conversion's target size
// and 16 bits, after vv_v1_speed if SpEED is wanted and before the first
// frame: plans[0] the reference's, plans[1] the distorted's, as
// vmaf_picture_convert_gpu_plan gives them (words[i] 32-bit words each).
// Its frames then go in with vv_submit_v1 as the source pictures (4:2:0,
// more than 8 bits), or, in a context made with flag bits 19 and 1, a
// decoder copies them into the shared buffers (vv_convert_source). -4 for a plan it
// does not run (the caller then converts on the CPU).
VV_EXPORT int vv_v1_convert(vv_context *context, const uint32_t *const *plans, const size_t *words)
{
    return context->enable_convert(plans, words);
}

// To check the conversion against libvmaf's (VideoMetricsLab does on a run's
// first frame): a source picture (`side` 0 the reference, 1 the distorted)
// through the context's conversion and read back -- the luma at out[0], the
// chroma at out[1] and out[2], rows outStrides[i] bytes apart. Waits for the
// frames in flight first.
VV_EXPORT int vv_test_convert(vv_context *context, int side, const uint16_t *const *planes, const ptrdiff_t *strides,
                              uint16_t *const *out, const ptrdiff_t *outStrides)
{
    return context->test_convert(side, planes, strides, out, outStrides);
}

// For a context made with flag bit 19 (frames from GPU memory) that converts
// its pictures (vv_v1_convert): where in each slot's shared buffer a decoder
// writes a side's source plane (`side` 0 the reference, 1 the distorted;
// `plane` 0 Y, 1 U, 2 V) -- from *offset, *width x *height 16-bit samples,
// rows packed (*width * 2 bytes apart). In split mode (flag bit 3) in the
// side's own buffer (vv_export_part's part `side`), else in the one. Its
// frames are then begun with vv_shared_next and committed with vv_commit or
// vv_commit_after, as a context that does not convert.
VV_EXPORT int vv_convert_source(vv_context *context, int side, int plane, uint64_t *offset, uint32_t *width,
                                uint32_t *height)
{
    if (!context->shared || !context->converting)
        return fail(-3, "no converted pictures in the shared buffers");
    if (side < 0 || side > 1 || plane < 0 || plane > 2)
        return fail(-3, "no such plane");
    const vv_context::ConvertSide &c = context->convertSides[side];
    *offset = context->shared_source_offset(side) + c.planeOffset[plane] - c.planeOffset[0];
    *width = c.planeW[plane];
    *height = c.planeH[plane];
    return 0;
}

// For a frame begun with vv_staging or vv_shared_next, in a context with
// SpEED: where its four chroma planes go before vv_commit -- the reference's
// U and V, then the distorted's, at planes[0..3], rows *stride bytes apart
// (w/2 x h/2 samples: 4:2:0's chroma as libvmaf takes it).
VV_EXPORT int vv_chroma_staging(vv_context *context, uint8_t **planes, uint32_t *stride)
{
    if (!context->speed)
        return fail(-3, "SpEED is not calculated in this context");
    if (!context->pending)
        return fail(-3, "no frame was started");
    if (context->pictures)
        return fail(-3, "this context reads the pictures where a decoder left them (vv_pictures)");
    if (context->converting || context->convertsShared)
        return fail(-3, "this context converts its pictures: their chroma is the conversion's");
    uint8_t *chroma = (uint8_t *)context->pending->speedChroma.mapped;
    for (int i = 0; i < 4; ++i)
        planes[i] = chroma + (size_t)i * context->chromaPlaneBytes;
    *stride = context->chromaStrideBytes;
    if (context->shared)
        context->pending->chromaFromHost = true;  // SpEED reads this frame's from here
    return 0;
}

// For a frame begun with vv_shared_next (a context made with flag bit 19):
// host memory for one of its luma planes -- `which` 0 the reference's, 1 the
// distorted's -- rows *stride bytes apart, written by the CPU instead of by
// the API that imported the slot (whose copy into the slot then carries only
// the other plane). vv_commit copies it into the slot on the GPU before the
// frame's passes. For a pair of which only one video is decoded on the GPU.
VV_EXPORT int vv_shared_host_plane(vv_context *context, int which, uint8_t **plane, uint32_t *stride)
{
    if (!context->shared)
        return fail(-3, "this context takes its frames from host memory (vv_staging)");
    if (which != 0 && which != 1)
        return fail(-3, "no such plane");
    if (!context->pending)
        return fail(-3, "no frame was started");
    if (context->pictures)
        return fail(-3, "this context reads the pictures where a decoder left them (vv_pictures)");
    if (context->converting)
        return fail(-3, "this context converts its pictures: a decoder writes them (vv_convert_source)");
    Slot &slot = *context->pending;
    if (!slot.hostPlane[which].mapped) {  // made at its first use: most pairs never need it
        if (int error = context->create_buffer(slot.hostPlane[which], context->planeBytes, true, false, true))
            return error;
    }
    slot.planeFromHost[which] = true;
    *plane = (uint8_t *)slot.hostPlane[which].mapped;
    *stride = context->strideBytes;
    return 0;
}

// For a context made with flag bit 19 (frames from GPU memory) with SpEED,
// or with CIEDE2000 or MS-SSIM YUV (vv_v1_ciede, vv_v1_ms_ssim 3; even w and
// h, not split, not converting): where in each slot's staging buffer (the memory vv_export gives) the four
// chroma planes go -- the reference's U and V, then the distorted's, from
// *offset, *spacing bytes apart, rows *stride bytes apart (w/2 x h/2
// samples). In split mode (flag bit 3) each of the slot's two buffers
// (vv_export_part) holds its video's U and V there, from *offset. A decoder
// writes them there on the GPU, as the lumas; or the frame's go through
// vv_chroma_staging instead.
VV_EXPORT int vv_shared_chroma(vv_context *context, uint64_t *offset, uint32_t *spacing, uint32_t *stride)
{
    const bool read = context->speed || (context->chroma_copied() && context->chroma_in_staging());
    if (!context->shared || !read)
        return fail(-3, "no chroma in the shared buffers");
    *offset = context->sharedChroma;
    *spacing = context->sharedChromaSpacing;
    *stride = context->sharedChromaStride;  // SpEED's chromaStrideBytes too (w / 2 samples, rows a word apart)
    return 0;
}

// Every frame's SpEED chroma scores, after vv_flush: three doubles per frame,
// libvmaf's speed_chroma_u_score, _v_score and _uv_score (with
// speed_chroma_max_val); NaN for a frame that was not scored. Returns the
// number of frames.
VV_EXPORT int vv_v1_speed_scores(vv_context *context, double *out, unsigned frames)
{
    if (!context->speed)
        return fail(-3, "SpEED is not calculated in this context");
    context->speedPool.wait();
    const size_t count = context->records.size();
    const unsigned n = (unsigned)std::min<size_t>(frames, count);
    for (unsigned i = 0; i < n; ++i) {
        if (!context->speedPool.result(i, out + 3 * (size_t)i))
            out[3 * (size_t)i] = out[3 * (size_t)i + 1] = out[3 * (size_t)i + 2] = NAN;
    }
    return (int)count;
}

// CIEDE2000 (libvmaf's ciede.c) of the frame pairs on the GPU, for a context
// made by vv_create_v1, before its first frame; its frames then go in with
// vv_submit_v1, 4:2:0 (the chroma (w + 1) / 2 x (h + 1) / 2, as libvmaf's
// pictures). For CIEDE2000 alone, make the context with flag bits 16 and 18
// (no motion, no ADM). The score is ciede.c's within about 1e-5 (float
// arithmetic, shaders/ciede.slang). -4 for a context whose frames come from
// a decoder or are converted (the caller scores those on the CPU).
VV_EXPORT int vv_v1_ciede(vv_context *context) { return context->enable_ciede(); }

// Every frame's CIEDE2000 score, after vv_flush; NaN for a frame that was
// not scored, +inf for identical pictures (as ciede.c). Returns the number
// of frames.
VV_EXPORT int vv_v1_ciede_scores(vv_context *context, double *out, unsigned frames)
{
    if (!context->ciede)
        return fail(-3, "CIEDE2000 is not calculated in this context");
    const Blocks<FrameRecord> &records = context->records;
    const unsigned n = (unsigned)std::min<size_t>(frames, records.size());
    for (unsigned i = 0; i < n; ++i)
        out[i] = records[i].scored ? records[i].ciede : NAN;
    return (int)records.size();
}

// MS-SSIM (libvmaf's float_ms_ssim) of the frame pairs on the GPU: of the
// luma (planes 1), or of Y, Cb and Cr (3: its enable_chroma, the frames 4:2:0,
// the chroma planes (w + 1) / 2 x (h + 1) / 2, of which MS-SSIM takes
// libvmaf's w / 2 x h / 2), for a context made by vv_create_v1,
// before its first frame; its frames then go in with vv_submit_v1 (or, for
// the luma alone, vv_submit). For
// MS-SSIM alone, make the context with flag bits 16 and 18 (no motion, no
// ADM). The scores are float_ms_ssim's within about 1e-7 (float arithmetic,
// shaders/ms_ssim.slang). -4 for a context whose frames come from a decoder
// or are converted (the caller scores those on the CPU); -3 for pictures
// (or, with 3, chroma planes) too small for the five scales.
VV_EXPORT int vv_v1_ms_ssim(vv_context *context, int planes) { return context->enable_ms_ssim(planes); }

// Every frame's MS-SSIM of a plane (0 Y, 1 Cb, 2 Cr), after vv_flush, as
// float_ms_ssim's (not in dB); NaN for a frame that was not scored. Returns
// the number of frames.
VV_EXPORT int vv_v1_ms_ssim_scores(vv_context *context, double *out, unsigned frames, int plane)
{
    if (plane < 0 || plane >= context->msSsimPlanes)
        return fail(-3, "MS-SSIM of this plane is not calculated in this context");
    const Blocks<FrameRecord> &records = context->records;
    const unsigned n = (unsigned)std::min<size_t>(frames, records.size());
    for (unsigned i = 0; i < n; ++i)
        out[i] = records[i].scored ? records[i].msSsim[plane] : NAN;
    return (int)records.size();
}

// Profiling, for the speed work: started before the first frame, it times
// every pass on the GPU (timestamps; the passes run one after the other) and
// the CPU's steps. vv_profile_text writes what was summed so far, a line
// each: the name, the milliseconds in all, how many times.
VV_EXPORT int vv_profile(vv_context *context) { return context->enable_profile(); }

VV_EXPORT int vv_profile_text(vv_context *context, char *out, int bytes)
{
    std::string text;
    char line[160];
    for (int i = 0; i < vv_context::kProfileLabels; ++i) {
        if (!context->gpuCount[i])
            continue;
        const char *name = i == vv_context::kProfileUpload ? "(upload)"
                         : i == vv_context::kProfileCopies ? "(copies)" : shader_name(i);
        snprintf(line, sizeof line, "gpu %s %.3f %llu\n", name, context->gpuNs[i] / 1e6,
                 (unsigned long long)context->gpuCount[i]);
        text += line;
    }
    // (the pools' time on their threads)
    std::tie(context->cpuNs[vv_context::kCpuSpeed], context->cpuCount[vv_context::kCpuSpeed]) = context->speedPool.busy();
    std::tie(context->cpuNs[vv_context::kCpuCambiPool], context->cpuCount[vv_context::kCpuCambiPool]) =
        context->cambiPool.busy();
    static const char *const steps[vv_context::kCpuSteps] = { "copy", "record", "wait", "speed_threads", "cambi_copy",
                                                              "cambi_threads" };
    for (int i = 0; i < vv_context::kCpuSteps; ++i) {
        snprintf(line, sizeof line, "cpu %s %.3f %llu\n", steps[i], context->cpuNs[i] / 1e6,
                 (unsigned long long)context->cpuCount[i]);
        text += line;
    }
    if (out && bytes > 0) {
        strncpy(out, text.c_str(), (size_t)bytes - 1);
        out[bytes - 1] = 0;
    }
    return (int)text.size() + 1;
}

// A frame's features (kFeatures doubles), after vv_flush. Returns 1 when
// the frame was scored, 0 when only its motion was (the others are 0 then).
VV_EXPORT int vv_features(vv_context *context, unsigned index, double *out)
{
    const Blocks<FrameRecord> &records = context->records;
    if (index >= records.size())
        return fail(-3, "no such frame");
    const unsigned w = (unsigned)context->w, h = (unsigned)context->h;
    for (int i = 0; i < kFeatures; ++i)
        out[i] = 0.0;
    // As libvmaf (integer_motion_cuda.c): the first frame's motion is 0, and
    // motion2 is the lesser of a frame's motion and the next frame's.
    auto motion = [&](unsigned frame) {
        return frame == 0 ? 0.0 : normalize_and_scale_sad(records[frame].sad, w, h);
    };
    const double own = motion(index);
    out[kMotion] = own;
    if (index == 0) {
        out[kMotion2] = 0.0;
    } else if (index + 1 < records.size()) {
        const double next = motion(index + 1);
        out[kMotion2] = own < next ? own : next;
    } else {
        out[kMotion2] = own;
    }
    const FrameRecord &frame = records[index];
    if (!frame.scored)
        return 0;
    for (int scale = 0; scale < kScales; ++scale) {
        out[kVifScale0 + scale] = frame.vif[0][scale];
        out[kVifScale0Neg + scale] = frame.vif[1][scale];
    }
    out[kAdm2] = frame.adm[0];
    out[kAdm2Neg] = frame.adm[1];
    return 1;
}

// A frame's raw sums (kSlots 64-bit values), for tests: kept for the first
// kRawFrames (256) frames only, -3 for a later one.
VV_EXPORT int vv_sums(vv_context *context, unsigned index, uint64_t *out, int count)
{
    if (index >= context->records.size())
        return fail(-3, "no such frame");
    if (index >= context->rawSums.size())
        return fail(-3, "a frame's raw sums are kept for the first " + std::to_string((int)kRawFrames) + " frames only");
    memcpy(out, context->rawSums[index].data(), sizeof(uint64_t) * (size_t)std::clamp(count, 0, (int)kSlots));
    return kSlots;
}

VV_EXPORT const char *vv_device_name(vv_context *context) { return context->deviceName.c_str(); }

// A device buffer's first `bytes` bytes, after vv_flush; for tests. `which`:
// 0 admR, 1 admA, 2 admF, 3 bandsRef[0], 4 bandsDis[0], 5 bandsRef[1], 6 bandsDis[1], 7 vifTmp,
// 8 the division table, 9 the logarithm table (two entries a word), 10 admRB, 11 admAB, 12 admFB (VMAF NEG's, BOTH),
// 13 bandsARef[0], 14 bandsADis[0], 15 bandsARef[1], 16 bandsADis[1]. 3-6 hold h, v, d (adm_hvd).
VV_EXPORT int vv_read_buffer(vv_context *context, int which, void *out, uint64_t bytes)
{
    Buffer *all[] = { &context->admR, &context->admA, &context->admF, &context->bandsRef[0], &context->bandsDis[0],
                      &context->bandsRef[1], &context->bandsDis[1], &context->vifTmp, &context->divTable,
                      &context->logTable, &context->admRB, &context->admAB, &context->admFB,
                      &context->bandsARef[0], &context->bandsADis[0], &context->bandsARef[1], &context->bandsADis[1] };
    if (which < 0 || which >= (int)(sizeof all / sizeof all[0]))
        return fail(-3, "no such buffer");
    if (int error = context->collect(context->slots[0]))  // slot 0's command buffer: not while its frame is in flight
        return error;
    Buffer *source = all[which];
    bytes = std::min<uint64_t>(bytes, source->size);
    Buffer staging;
    if (int error = context->create_buffer(staging, bytes, true)) {
        context->destroy_last_buffer(staging);
        return error;
    }
    const DeviceApi &vk = context->vk;
    VkCommandBuffer cb = context->slots[0].commands;
    VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk.vkResetCommandBuffer(cb, 0);
    vk.vkBeginCommandBuffer(cb, &begin);
    barrier(vk, cb, kCompute | kTransfer, kTransfer);
    VkBufferCopy region = { 0, 0, bytes };
    vk.vkCmdCopyBuffer(cb, source->buffer, staging.buffer, 1, &region);
    vk.vkEndCommandBuffer(cb);
    const VkResult result = context->run_now(cb);
    if (result == VK_SUCCESS)
        memcpy(out, staging.mapped, (size_t)bytes);
    context->destroy_last_buffer(staging);
    return result == VK_SUCCESS ? 0 : fail(-1, "reading a GPU buffer failed");
}

// VMAF v1: a context that calculates ADM3 and motion3 as libvmaf's CPU code
// does (integer_adm.c, integer_motion.c). `options`: adm_norm_view_dist,
// adm_ref_display_height, adm_csf_mode, adm_noise_weight, adm_dlm_weight,
// adm_min_val, motion_max_val, motion_five_frame_window,
// motion_moving_average (nine doubles). Frames go in with vv_submit or
// vv_staging / vv_commit as for VMAF v0.6.1.
VV_EXPORT int vv_create_v1_ex(vv_context **out, int device, int width, int height, int bitDepth, int flags,
                              const double *options, int count);

VV_EXPORT int vv_create_v1(vv_context **out, int device, int width, int height, int bitDepth, int flags,
                           const double *options)
{
    return vv_create_v1_ex(out, device, width, height, bitDepth, flags, options, 9);
}

// vv_create_v1 with `count` options: its nine, then adm_skip_scale0 (the
// HDR VMAF models'; 0 where not given).
VV_EXPORT int vv_create_v1_ex(vv_context **out, int device, int width, int height, int bitDepth, int flags,
                              const double *options, int count)
{
    *out = nullptr;
    if (count < 9)
        return fail(-3, "VMAF v1: fewer options than its nine");
    vv_context *context = new vv_context();
    context->v1 = true;
    V1Options &o = context->options;
    o.viewDistance = options[0];
    o.displayHeight = (int)options[1];
    o.csfMode = (int)options[2];
    o.noiseWeight = options[3];
    o.dlmWeight = options[4];
    o.minValue = options[5];
    o.motionMax = options[6];
    o.fiveFrameWindow = options[7] != 0;
    o.movingAverage = options[8] != 0;
    o.skipScale0 = count > 9 && options[9] != 0;
    int error = o.viewDistance * o.displayHeight < kAdmNormViewDist * kAdmRefDisplayHeight
        ? fail(-3, "VMAF v1: the viewing distance is nearer than ADM's 16-bit pipeline takes")
        : context->init(device, width, height, bitDepth, flags);
    if (error) {
        delete context;
        *out = nullptr;
        return error;
    }
    *out = context;
    return 0;
}

// Every frame's VMAF v1 features, after vv_flush: six doubles per frame --
// adm3, aim, adm2 (0 for a frame that was not scored), motion3, motion2 and
// the motion SAD score. Motion as libvmaf's flush() of integer_motion.c
// derives it from all the frames' SAD scores. Returns the number of frames.
VV_EXPORT int vv_features_v1(vv_context *context, double *out, unsigned frames)
{
    const Blocks<FrameRecord> &records = context->records;
    const size_t count = records.size();
    const V1Options &o = context->options;
    const unsigned n = (unsigned)std::min<size_t>(frames, count);
    const unsigned w = (unsigned)context->w, h = (unsigned)context->h;
    const unsigned min_idx = o.fiveFrameWindow ? 2 : 1, stride = o.fiveFrameWindow ? 2 : 1;
    std::vector<double> sad(count);
    for (size_t i = 0; i < count; ++i) {
        double score = 0.;
        if (i >= min_idx) {
            const double scaled = (double)records[i].sad / 256. / (w * h) * 1.0;  // motion_fps_weight
            score = scaled < o.motionMax ? scaled : o.motionMax;
        }
        sad[i] = score;
    }
    // motion_blend() with the default blend factor 1: the score itself.
    double stamp_value = 0.;
    if (count > min_idx)
        stamp_value = sad[min_idx] < o.motionMax ? sad[min_idx] : o.motionMax;
    double prev_processed = 0.;
    for (size_t i = 0; i < count; ++i) {
        double motion2;
        if (i < min_idx) {
            motion2 = 0.;
        } else {
            const int lo_idx = (int)i - (int)(stride - 1);
            const size_t hi_idx = i + 1;
            if (hi_idx >= count) {
                motion2 = sad[i];
            } else if (lo_idx >= (int)min_idx) {
                motion2 = sad[(size_t)lo_idx] < sad[hi_idx] ? sad[(size_t)lo_idx] : sad[hi_idx];
            } else {
                motion2 = sad[hi_idx];
            }
        }
        double motion3;
        if (i < min_idx) {
            motion3 = stamp_value;
            prev_processed = stamp_value;
        } else {
            const double processed = motion2 < o.motionMax ? motion2 : o.motionMax;
            motion3 = o.movingAverage ? (processed + prev_processed) / 2.0 : processed;
            prev_processed = processed;
        }
        if (i < n) {
            double *row = out + i * 6;
            row[0] = row[1] = row[2] = 0.0;
            if (records[i].scored)
                memcpy(row, records[i].v1Adm, sizeof records[i].v1Adm);
            row[3] = motion3;
            row[4] = motion2;
            row[5] = sad[i];
        }
    }
    return (int)count;
}
