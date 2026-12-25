// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// The HDR models' picture conversion on the GPU (conversion.cpp).
#pragma once

#include <string.h>

#include <vector>

#include "build_env.h"
#include "speed_feature.h"

namespace vv {

// The HDR models' picture conversion on the GPU (vv_v1_convert, shaders/
// convert.slang): the source pictures go in, and the context's size at 16
// bits comes out where the features read it -- the luma in picRef and
// picDis, the chroma in SpEED's speedChroma (or convertChroma, which
// nothing reads, without SpEED). Per side (0 the reference, 1 the
// distorted): its plan (libvmaf's vmaf_picture_convert_gpu_plan) followed
// by where each of the plan's buffers is for each slot (convert.slang's
// places), the plan on the GPU, its scratch planes, and a pass per step that
// runs (conversion.cpp's plan_upsample and plan_pairs leave some out).
struct Conversion {
    struct ConvertSide {
        std::vector<uint32_t> words;
        uint32_t planeW[3] = {}, planeH[3] = {};
        uint32_t planeOffset[3] = {};  // the source planes' bytes into convertSource, or into a slot's part of it
        uint32_t placesAt = 0, placesWords = 0;  // slot k's places: words placesAt + k * placesWords on
        Buffer tables, scratch;
        std::vector<Pass> passes;
    };
    ConvertSide convertSides[2];
    bool on = false;
    // The source pictures, both sides' planes: in a shared context once, the
    // GPU's own, copied from the shared buffers; else for each slot at k *
    // convertSourceBytes (host-visible, written by vv_submit_v1). One buffer,
    // not one a slot: a slot is picked by its places, so that a pass needs no
    // descriptor set a slot.
    Buffer convertSource;
    uint32_t convertSourceBytes = 0;
    Buffer convertChroma;

    // A side's planes' bytes in convertSource (they follow
    // one another: the reference's, then the distorted's).
    uint32_t convert_side_bytes(int side) const
    {
        return side ? convertSourceBytes - convertSides[1].planeOffset[0] : convertSides[1].planeOffset[0];
    }
    // In a shared context, where a side's planes start in its shared buffer
    // (dis_buffer's for the distorted), laid out as in convertSource: in
    // split mode each side's own buffer from 0, else both in the one.
    uint32_t shared_source_offset(int side, bool split) const { return split ? 0 : convertSides[side].planeOffset[0]; }
    // The chroma target's row bytes: SpEED's chroma upload buffer's, or
    // convertChroma's in the same layout.
    static uint32_t chroma_stride_bytes(int w) { return ((uint32_t)(w / 2) * 2 + 3) & ~3u; }
    static uint32_t chroma_plane_bytes(int w, int h) { return (chroma_stride_bytes(w) * (uint32_t)(h / 2) + 255) & ~255u; }

    // The plans (`words[i]` words each, as vv_v1_convert's) checked, the
    // buffers made and the passes built and compiled; `speed`: SpEED's chroma,
    // which the conversion writes where SpEED is started.
    int enable(const BuildEnv &env, const uint32_t *const plans[2], const size_t words[2], SpeedFeature &speed,
               ChromaCopies &sharedChroma);
    // The steps of the sides in `sides` (bit 0 the reference, 1 the distorted),
    // a barrier after each step of both; `stamp(shader)` after each.
    template <typename Stamp>
    void record(const DeviceApi &vk, const Pipelines &pipelines, VkCommandBuffer cb, size_t slotIndex, unsigned sides,
                Stamp stamp) const;
    // A side's source picture, rows packed, to `base`: convertSource's first
    // byte, or memory laid out as convertSource.
    void write_source(uint8_t *base, int side, const uint16_t *const planes[3], const ptrdiff_t strides[3]) const;

private:
    int load_plan(int side, const uint32_t *plan, size_t words, int w, int h);
    int add_side(const BuildEnv &env, int side, SpeedFeature &speed, ChromaCopies &sharedChroma);
};

template <typename Stamp>
void Conversion::record(const DeviceApi &vk, const Pipelines &pipelines, VkCommandBuffer cb, size_t slotIndex,
                        unsigned sides, Stamp stamp) const
{
    size_t steps = 0;
    for (int side = 0; side < 2; ++side)
        if ((sides >> side) & 1)
            steps = std::max(steps, convertSides[side].passes.size());
    for (size_t i = 0; i < steps; ++i) {
        int shader = -1;
        for (int side = 0; side < 2; ++side) {
            const std::vector<Pass> &passes = convertSides[side].passes;
            if (!((sides >> side) & 1) || i >= passes.size())
                continue;
            const Pass &pass = passes[i];
            const VkPipelineLayout layout = pipelines[pass.shader].layout;
            const VkDescriptorSet set = pass.slotSets.empty() ? pass.set : pass.slotSets[slotIndex];
            uint32_t constants[4];
            memcpy(constants, pass.constants, sizeof constants);
            constants[1] += (uint32_t)slotIndex * convertSides[side].placesWords;  // the slot's places
            vk.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass.pipeline);
            vk.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
            vk.vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof constants, constants);
            vk.vkCmdDispatch(cb, pass.groups[0], pass.groups[1], 1);
            shader = pass.shader;
        }
        barrier(vk, cb, kCompute, kCompute | kTransfer);
        stamp(shader);
    }
}

} // namespace vv
