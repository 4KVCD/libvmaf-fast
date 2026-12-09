// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// Buffers, pipelines and passes: what the recorded GPU work is made of.
#pragma once

#include "vk_loader.h"
#include "shaders_enum.h"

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

struct Pipeline {
    VkShaderModule module = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;  // a shader without specialization constants
    uint32_t bindings = 0;
    // A shader with specialization constants (SpecId) is compiled for each
    // set of push constants its passes use (constant k: word k).
    bool specialized = false;
    std::vector<std::pair<std::vector<uint32_t>, VkPipeline>> versions;
    uint32_t readOnly = 0;  // the bindings it only reads (NonWritable), a bit each
};

enum { kMaxSlots = 16 };

struct Pass {
    int shader;
    VkPipeline pipeline;  // the shader's, for this pass's push constants
    VkDescriptorSet set;
    uint32_t constants[32];
    uint32_t constantBytes;
    uint32_t groups[3];
    // Its buffers, and its dependency level in its list: one more than the
    // highest of the earlier passes it shares a buffer with (vv_context::
    // shares). The passes of a level run with no barrier between them.
    const Buffer *bound[9];  // kMaxBindings
    uint32_t boundCount;
    uint32_t level;
    VkBuffer indirect;                // dispatched with the sizes the GPU wrote here, when set
    VkDeviceSize indirectOffset;
    // Per slot, where the pass reads the slot's own staging buffer (VMAF v1's
    // passes that read the pictures): the set for each slot, in place of `set`.
    std::vector<VkDescriptorSet> slotSets;
    // Independent of the pass after it (neither writes what the other reads
    // or writes): no barrier between them, so that the GPU runs them together
    // (but when profiling, which times each).
    bool overlapNext = false;
    // vv_pictures: which of VMAF v1's passes that read the pictures it is,
    // their textures bound and places pushed each frame (PictureRole).
    int pictureRole = 0;
};

// vv_pictures' passes: motion (the reference and the previous one's luma),
// ADM's scale 0 (both pictures' luma), CAMBI's FRONT (the distorted luma) and
// SpEED's DEC (both pictures' chroma).
enum PictureRole { kPictureNone, kPictureMotion, kPictureAdm, kPictureCambi, kPictureSpeed };

// A buffer a pass binds, or part of one (at a multiple of the storage
// buffers' offset alignment).
struct Bound {
    Buffer *buffer;
    VkDeviceSize offset = 0, range = VK_WHOLE_SIZE;
    Bound(Buffer *b) : buffer(b) {}
    Bound(Buffer *b, VkDeviceSize o, VkDeviceSize r) : buffer(b), offset(o), range(r) {}
};
const Bound kPictureBinding(nullptr);  // a picture's texture (vv_pictures), bound each frame

enum { kPushBytes = 128, kMaxBindings = 9 };
static_assert(kMaxBindings <= sizeof(Pass::bound) / sizeof(Pass::bound[0]), "Pass::bound holds a pass's buffers");

inline void barrier(const DeviceApi &vk, VkCommandBuffer commands, VkPipelineStageFlags from, VkPipelineStageFlags to)
{
    VkMemoryBarrier memory = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                           VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    vk.vkCmdPipelineBarrier(commands, from, to, 0, 1, &memory, 0, nullptr, 0, nullptr);
}

const VkPipelineStageFlags kCompute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
const VkPipelineStageFlags kTransfer = VK_PIPELINE_STAGE_TRANSFER_BIT;

inline uint32_t groups(int count, int size) { return (uint32_t)((count + size - 1) / size); }

inline int ceil_log2(int value) { return (int)ceil(log2((double)value)); }

} // namespace vv
