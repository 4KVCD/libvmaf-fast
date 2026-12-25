// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// The GPU a context runs on: its Vulkan device, queue and command pool, what the device was made with, and the
// context's buffers.
#pragma once

#include <mutex>
#include <string>
#include <vector>

#include "vk_loader.h"

namespace vv {

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceSize allocation = 0;  // of its memory, which another API imports by that size
    uint32_t memoryType = 0;      // which another API on Vulkan imports it as
    void *mapped = nullptr;
    // A buffer meant for the GPU's own memory that went in other memory, the GPU's being full (vv_memory).
    bool spilled = false;
};

// The memory a buffer is made in (VulkanDevice::create_buffer's wishes for each).
enum class Memory {
    device,    // the GPU's own
    readback,  // host memory the CPU reads (mapped; cached where there is such a type): results, read-backs
    upload,    // memory the CPU only writes and the GPU reads (mapped): the frames' planes
    exported,  // the GPU's own, an allocation of its own that another API imports (vv_export)
};

// What a context asks of the device it makes.
struct DeviceRequest {
    bool shared = false;        // its frames from a decoder on this GPU (vv_create's flag bit 19)
    // The knobs (Tuning) of the device's choices: a compute queue without graphics, 16- and 8-bit samples and
    // 64-bit subgroup sums in the shaders where the GPU has them, and VV_PIPELINE_STATS' file.
    bool computeOnlyQueue = true, samples16 = true, samples8 = true, subgroupSum64 = true;
    std::string pipelineStats;
};

struct VulkanDevice {
    ~VulkanDevice();
    // vv_create's GPU (`index`, as vv_device lists them): its properties, features and memory types; -3 for no
    // such GPU, -4 for one without 64-bit integers in shaders.
    int select(InstanceApi *instance, int index);
    // The device made, with the extensions and features it has of those the engine uses, its compute queue and
    // command pool; -4 for what this GPU cannot do (share memory with a decoder, compute), -1 for a failure.
    int open(const DeviceRequest &request);

    // A buffer the context keeps: in the registry free_buffers() frees (the buffer must not move).
    int create_buffer(Buffer &buffer, VkDeviceSize size, Memory memory);
    // A buffer of the registry made again at another size, before any pass binds it.
    int remake_buffer(Buffer &buffer, VkDeviceSize size, Memory memory);
    // A buffer outside the registry (ScopedBuffer's).
    int allocate(Buffer &buffer, VkDeviceSize size, Memory memory);
    // Destroys a buffer and frees its memory, which it no longer counts as spilled.
    void free_buffer(Buffer &buffer);
    // Every buffer of the registry freed (the context's teardown, once the GPU is idle).
    void free_buffers();

    // A command buffer submitted, signalling `fence` when done, after `wait` reaches `value` when given.
    VkResult submit(VkCommandBuffer commands, VkFence fence, VkSemaphore wait, uint64_t value);
    // Commands run to their end (set-up, tests): what `record` records into `commands`, submitted, then the device
    // waited for.
    template <typename Record> VkResult run_now(VkCommandBuffer commands, Record record)
    {
        VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk.vkBeginCommandBuffer(commands, &begin);
        record();
        vk.vkEndCommandBuffer(commands);
        return submit_and_wait(commands);
    }
    VkResult submit_and_wait(VkCommandBuffer commands);
    // The queue's submissions so far, these two's (vv_counts)
    uint64_t submitted()
    {
        std::lock_guard<std::mutex> lock(queueMutex);
        return submits;
    }
    void wait_idle();

    InstanceApi *api = nullptr;
    DeviceApi vk;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties = {};
    VkPhysicalDeviceFeatures features = {};
    VkPhysicalDeviceMemoryProperties memoryProperties = {};
    std::string deviceName;
    // An integrated GPU (the frames' staging in its own mappable memory).
    bool integratedGpu = false;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;

    // Win32 external memory, where the driver has it: for frames from a decoder (shared, or its Direct3D
    // textures: vv_pictures).
    bool externalMemory = false;
    PFN_vkGetMemoryWin32HandleKHR getMemoryHandle = nullptr;  // (made with request.shared)
    PFN_vkGetMemoryWin32HandlePropertiesKHR memoryHandleProperties = nullptr;
    uint8_t deviceUuid[VK_UUID_SIZE] = {}, driverUuid[VK_UUID_SIZE] = {};  // (made with request.shared)
    // The device takes timeline semaphores from other APIs (made with request.shared; vv_import_timeline).
    bool timelines = false;
    PFN_vkImportSemaphoreWin32HandleKHR importSemaphore = nullptr;
    PFN_vkCreateSemaphore createSemaphore = nullptr;
    PFN_vkDestroySemaphore destroySemaphore = nullptr;
    PFN_vkWaitSemaphores waitSemaphores = nullptr;
    // The SIMD width can be chosen per shader (VK_EXT_subgroup_size_control).
    bool subgroupSizeControl = false;
    // Subgroups of 32 lanes for the shaders that are faster in them (on an AMD GPU, whose driver gives compute
    // shaders 64 lanes unless asked): 32 if the GPU takes a required size, else 0.
    uint32_t narrowSubgroup = 0;
    // The GPU has subgroup arithmetic (Vulkan 1.1's, optional): motion adds up its groups' distances with it
    // (motion_8w, _16w), as vif_fused its sums.
    bool subgroupSums = true;
    // The GPU's compute shaders can read each other's lanes in subgroups of at least 8: PSNR-HVS-M adds up its
    // blocks' 8 columns so (psnr_hvs.slang).
    bool shuffles8 = false;
    // An Apple GPU with its subgroups of 32 lanes: CAMBI's passes made of them
    // (shaders/cambi.slang's FRONT_LANES, CVALUES_LANES), and VIF's with its
    // tile (shaders/vif_fused.slang's WIDE).
    bool appleLanes = false;
    // The GPU reads 16-bit integers from storage buffers (VK_KHR_16bit_storage's two buffer features and
    // shaderInt16, enabled): VIF scale 0 reads 16-bit samples so (vif_fused_0_16s; Core Ultra 9 285K's iGPU,
    // 4K: 7.63 -> 7.46 ms), and ADM scale 0's transform stores a so (adm_dwt_0_8a, _16a). VV_SAMPLES16=0 not to.
    bool samples16 = false;
    // And 8-bit integers (VK_KHR_8bit_storage's two buffer features, VK_KHR_shader_float16_int8's
    // shaderInt8): VIF scale 0 reads 8-bit samples so (vif_fused_0_8s). VV_SAMPLES8=0 not to.
    bool samples8 = false;
    // Its subgroup sums take 64-bit integers (VK_KHR_shader_subgroup_extended_types): ADM's fused passes and
    // CIEDE2000's use them (passes.cpp's with_sum64). VV_SUBGROUP_SUM64=0 not to.
    bool subgroupSum64 = false;
    // Experiments (VV_PIPELINE_STATS=<file>): the device made to report what the driver's compiler made of each
    // shader, which is appended to the file as its pipeline is made.
    std::string statsFile;
    // Memory::upload in the GPU's own memory where the CPU can map it: on an integrated GPU, and on a discrete one
    // with Resizable BAR (vv_context::barFrames). Set by the context before it makes such buffers.
    bool uploadsInDeviceMemory = false;
    // How many buffers create_buffer was asked for (vv_context::made).
    unsigned buffersMade = 0;

private:
    // The queue is used from two threads once a context's submit thread runs: vkQueueSubmit and
    // vkDeviceWaitIdle hold this.
    std::mutex queueMutex;
    uint64_t submits = 0;  // (submitted's, counted under queueMutex)
    // Every buffer create_buffer made, for free_buffers(): they live in the context's parts.
    std::vector<Buffer *> buffers;
};

// A buffer for one call (an upload's staging, a read-back): outside the registry, freed when it goes out of scope.
class ScopedBuffer {
public:
    explicit ScopedBuffer(VulkanDevice &gpu) : gpu(gpu) {}
    ~ScopedBuffer() { gpu.free_buffer(buffer); }
    ScopedBuffer(const ScopedBuffer &) = delete;
    ScopedBuffer &operator=(const ScopedBuffer &) = delete;
    int create(VkDeviceSize size, Memory memory) { return gpu.allocate(buffer, size, memory); }

    Buffer buffer;

private:
    VulkanDevice &gpu;
};

} // namespace vv
