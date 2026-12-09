// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// The context's buffers and its one-off submissions.
#include "context.h"

int vv_context::create_buffer(Buffer &buffer, VkDeviceSize size, bool hostVisible, bool exported, bool upload)
{
    buffers.push_back(&buffer);
    buffer.size = (size + 3) & ~VkDeviceSize(3);
    VkBufferCreateInfo info = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    VkExternalMemoryBufferCreateInfo external = { VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO };
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    if (exported)
        info.pNext = &external;
    info.size = buffer.size;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT;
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
    // (barFrames), not a discrete GPU's 256 MB window without it. Device
    // memory: the GPU's.
    const VkMemoryPropertyFlags visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    struct Want { VkMemoryPropertyFlags with, without; };
    std::vector<Want> wanted;
    if (upload) {
        if (barFrames || integratedGpu)
            wanted.push_back({ visible | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT });
        wanted.push_back({ visible, VK_MEMORY_PROPERTY_HOST_CACHED_BIT });
        wanted.push_back({ visible, 0 });
    } else if (hostVisible) {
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
    buffer.spilled = !upload && !hostVisible
                     && !(memoryProperties.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (buffer.spilled)
        g_spilled += buffer.allocation;
    if (vk.vkBindBufferMemory(device, buffer.buffer, buffer.memory, 0) != VK_SUCCESS)
        return fail(-1, "vkBindBufferMemory failed");
    if (hostVisible && vk.vkMapMemory(device, buffer.memory, 0, VK_WHOLE_SIZE, 0, &buffer.mapped) != VK_SUCCESS)
        return fail(-1, "vkMapMemory failed");
    return 0;
}

// Frees a buffer made for one call, the last create_buffer made (or began to
// make: what it got as far as). The context keeps a pointer to every buffer
// it makes, for its destructor, and such a buffer is the caller's local.
void vv_context::destroy_last_buffer(Buffer &buffer)
{
    free_buffer(buffer);
    buffer = Buffer();
    buffers.pop_back();
}

// Destroys a buffer and frees its memory, which it no longer counts as spilled.
void vv_context::free_buffer(Buffer &buffer)
{
    if (buffer.buffer)
        vk.vkDestroyBuffer(device, buffer.buffer, nullptr);
    if (buffer.memory)
        vk.vkFreeMemory(device, buffer.memory, nullptr);
    if (buffer.spilled)
        g_spilled -= buffer.allocation;
}

int vv_context::remake_buffer(Buffer &buffer, VkDeviceSize size, bool hostVisible, bool upload)
{
    free_buffer(buffer);
    buffer = Buffer();
    const int error = create_buffer(buffer, size, hostVisible, false, upload);
    buffers.pop_back();  // listed once already, from when it was first made
    return error;
}

// Copies `data` into a device buffer through slot 0's command buffer (and
// a staging buffer of its own): slot 0's frame, if one is in flight, first.
int vv_context::upload(Buffer &target, const void *data, size_t bytes)
{
    if (int error = collect(slots[0]))
        return error;
    Buffer staging;
    if (int error = create_buffer(staging, bytes, true)) {
        destroy_last_buffer(staging);
        return error;
    }
    memcpy(staging.mapped, data, bytes);
    VkCommandBuffer commands = slots[0].commands;
    VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk.vkBeginCommandBuffer(commands, &begin);
    VkBufferCopy region = { 0, 0, bytes };
    vk.vkCmdCopyBuffer(commands, staging.buffer, target.buffer, 1, &region);
    vk.vkEndCommandBuffer(commands);
    const VkResult result = run_now(commands);
    destroy_last_buffer(staging);
    return result == VK_SUCCESS ? 0 : fail(-1, "uploading a table to the GPU failed");
}

// One command buffer run to its end (set-up, tests): submitted, then the
// device waited for.
VkResult vv_context::run_now(VkCommandBuffer commands)
{
    VkSubmitInfo submit = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &commands;
    std::lock_guard<std::mutex> lock(queueMutex);
    const VkResult result = vk.vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
    return result == VK_SUCCESS ? vk.vkDeviceWaitIdle(device) : result;
}
