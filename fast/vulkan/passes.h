// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// Pipelines and passes: what the recorded GPU work is made of (with device.h's buffers).
#pragma once

#include <initializer_list>
#include <utility>
#include <vector>

#include "device.h"
#include "shaders_enum.h"
#include "vk_loader.h"

namespace vv {

struct Pipeline {
    VkShaderModule module = VK_NULL_HANDLE;
    int code = 0;  // the shader whose SPIR-V the module holds: this one, or its *_sum64 (passes.cpp's with_sum64)
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;  // a shader without specialization constants
    uint32_t bindings = 0;
    // A shader with specialization constants (SpecId) is compiled for each
    // set of push constants its passes use (constant k: word k), of the
    // words that are its constants (`specIds`, a bit each: the SpecIds it
    // declares): passes that differ only in other words share a pipeline.
    // Or, where it can take them from the push constants too (canPush:
    // params.slang's kPushed, constant 32), once for every pass that asks so
    // (Pass::pushed).
    bool specialized = false, canPush = false;
    uint32_t specIds = 0;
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
    // Its parameters read from the push constants, where its shader can
    // (params.slang): one pipeline for every size, against the faster code of
    // one made for this size.
    bool pushed;
    uint32_t groups[3];
    // Its buffers, and its dependency level in its list: one more than the
    // highest of the earlier passes it shares a buffer with (PassBuilder::
    // shares). VMAF v0.6.1's lists run a level a turn (PassList::turns).
    const Buffer *bound[9];  // kMaxBindings
    uint32_t boundCount;
    uint32_t level;
    VkBuffer indirect;                // dispatched with the sizes the GPU wrote here, when set
    VkDeviceSize indirectOffset;
    // Per slot, where the pass reads the slot's own staging buffer (VMAF v1's
    // passes that read the pictures): the set for each slot, in place of `set`.
    std::vector<VkDescriptorSet> slotSets;
    // VMAF v1's and the other metrics' lists: independent of the pass after
    // it (neither writes what the other reads or writes), so in one turn with
    // it (PassList::turns).
    bool overlapNext = false;
    // vv_pictures: which of VMAF v1's passes that read the pictures it is,
    // their textures bound and places pushed each frame (PictureRole).
    int pictureRole = 0;
};

// vv_pictures' passes: motion (the reference and the previous one's luma),
// ADM's scale 0 (both pictures' luma), CAMBI's FRONT (the distorted luma) and
// SpEED's DEC (both pictures' chroma).
enum PictureRole { kPictureNone, kPictureMotion, kPictureAdm, kPictureCambi, kPictureSpeed };

// One of the context's lists of passes: which frames run it, and where in a
// frame (vv_context::list_passes, the one place that names a feature's lists).
struct PassList {
    // The lists of one chain run one after the other, each pass waiting for
    // the one before it but those of its turn; the chains are independent of
    // each other. kPlanes and on: VMAF on planes', two a plane.
    enum Chain { kMotion, kScored, kCambi, kSpeed, kCiede, kMsSsim, kPsnrLuma, kPsnrChroma, kSsim, kXpsnr, kPsnrHvs,
                 kPlanes };
    std::vector<Pass> *passes;
    int chain;
    size_t firstTurn;  // the turn its chain starts in (vv_context::record_turns)
    bool everyFrame;   // not only the scored frames
    int phase, slot;   // only the frames at this phase (index % period), in this slot (-1: any)
    uint32_t period;   // ring-buffer period for phase: 2 for VMAF motion, 3 for XPSNR from 32 fps on
    // Passes grouped into barrier stages: passes within the same stage run without barriers between them.
    std::vector<std::vector<const Pass *>> turns;
};

// Buffer binding for a pass (whole buffer or aligned sub-range).
struct Bound {
    Buffer *buffer;
    VkDeviceSize offset = 0, range = VK_WHOLE_SIZE;
    Bound(Buffer *b) : buffer(b) {}
    Bound(Buffer *b, VkDeviceSize o, VkDeviceSize r) : buffer(b), offset(o), range(r) {}
};
const Bound kPictureBinding(nullptr);  // Placeholder for per-frame imported picture textures (`vv_pictures`)

enum { kPushBytes = 128, kMaxBindings = 9 };
static_assert(kMaxBindings <= sizeof(Pass::bound) / sizeof(Pass::bound[0]), "Pass::bound holds a pass's buffers");

// The shaders' pipelines, a Pipeline each: its module and layouts made when its first pass is added (make_layouts),
// its pipelines compiled once every pass is in (compile), at the SIMD width chosen for it.
class Pipelines {
public:
    explicit Pipelines(VulkanDevice &gpu) : gpu(gpu) {}
    ~Pipelines();
    Pipelines(const Pipelines &) = delete;
    Pipelines &operator=(const Pipelines &) = delete;

    const Pipeline &operator[](int shader) const { return items[shader]; }
    int make_layouts(int shader, uint32_t bindings);
    // Every pass's pipeline: those not made yet compiled, then given to the passes.
    int compile(const std::vector<Pass *> &passes);

    // The SIMD width each shader is compiled for (VK_EXT_subgroup_size_control:
    // 8, 16 or 32 lanes on Intel's GPUs), 0 for the driver's choice.
    uint32_t subgroupSizes[kShaderCount] = {};

private:
    VkPipeline find(int shader, const std::vector<uint32_t> &words) const;
    VkResult compile_one(int shader, const std::vector<uint32_t> &words, VkPipeline *out) const;
    void write_stats(const char *name, VkPipeline pipeline);

    VulkanDevice &gpu;
    Pipeline items[kShaderCount];
};

// Makes the passes of the lists: each pass's descriptor sets (from the pool), push constants, dispatch size and its
// level in its list (shares).
class PassBuilder {
public:
    PassBuilder(VulkanDevice &gpu, Pipelines &pipelines) : gpu(gpu), pipelines(pipelines) {}
    ~PassBuilder();
    PassBuilder(const PassBuilder &) = delete;
    PassBuilder &operator=(const PassBuilder &) = delete;

    int create_pool();
    // A pass of `shader` added to `list`, bound to `bound` by binding.
    int add(std::vector<Pass> &list, int shader, std::initializer_list<Bound> bound, const void *constants,
            uint32_t constantBytes, uint32_t gx, uint32_t gy);
    // The last pass added, given a set per slot: `bound(slot)` the slot's buffers.
    template <typename Slots, typename F> int per_slot(std::vector<Pass> &list, Slots &slots, F bound);
    VkDescriptorSet descriptor_set(int shader, const std::vector<Bound> &bound);

    // The passes added from now on: Pass::pushed.
    bool pushed = false;
    // How many passes add was asked for (vv_context::made).
    unsigned passesMade = 0;
    // The buffers whose sharing orders no passes (shares): the pictures and
    // the division and logarithm tables, which passes only read, and acc,
    // which they only add to atomically (acc_add64).
    std::vector<const Buffer *> unordered;
    // Passes that read a slot's own planes: a buffer that stands for them
    // (VMAF v0.6.1's picRef and picDis where it reads the frames in the slots'
    // staging, vv_context::direct; a plane's in VMAF on Y, U or V, VmafPlanes)
    // and what each slot's set binds in its place. A pass that binds one gets
    // a set a slot.
    struct Stand {
        const Buffer *buffer;
        std::vector<Bound> slots;
    };
    std::vector<Stand> stands;

private:
    bool shares(const Pass &a, const Pass &b) const;

    VulkanDevice &gpu;
    Pipelines &pipelines;
    std::vector<VkDescriptorPool> pools;
};

template <typename Slots, typename F> int PassBuilder::per_slot(std::vector<Pass> &list, Slots &slots, F bound)
{
    Pass &pass = list.back();
    for (auto &slot : slots) {
        VkDescriptorSet set = descriptor_set(pass.shader, bound(slot));
        if (!set)
            return fail(-1, "vkAllocateDescriptorSets failed");
        pass.slotSets.push_back(set);
    }
    return 0;
}

const VkPipelineStageFlags kCompute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
const VkPipelineStageFlags kTransfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
const VkPipelineStageFlags kIndirect = VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;  // (a dispatch's arguments too)
const VkPipelineStageFlags kHost = VK_PIPELINE_STAGE_HOST_BIT;  // (the CPU reading mapped memory, once the GPU is done)

// What the stages before the barrier wrote, for every access of the stages
// after it: only accesses those stages can make, as Vulkan allows no others.
inline void barrier(const DeviceApi &vk, VkCommandBuffer commands, VkPipelineStageFlags from, VkPipelineStageFlags to)
{
    VkMemoryBarrier memory = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    if (from & kCompute)
        memory.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
    if (from & kTransfer)
        memory.srcAccessMask |= VK_ACCESS_TRANSFER_WRITE_BIT;
    if (to & kCompute)
        memory.dstAccessMask |= VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    if (to & kTransfer)
        memory.dstAccessMask |= VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    if (to & kIndirect)
        memory.dstAccessMask |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    if (to & kHost)
        memory.dstAccessMask |= VK_ACCESS_HOST_READ_BIT;
    vk.vkCmdPipelineBarrier(commands, from, to, 0, 1, &memory, 0, nullptr, 0, nullptr);
}

inline uint32_t groups(int count, int size) { return (uint32_t)((count + size - 1) / size); }

inline int ceil_log2(int value) { return (int)ceil(log2((double)value)); }

} // namespace vv
