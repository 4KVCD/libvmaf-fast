// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// What a feature's pass building reads from the context (BuildEnv).
#pragma once

#include <functional>
#include <vector>

#include "device.h"
#include "frame_slots.h"
#include "passes.h"

namespace vv {

// The context's parts a feature builds its passes with (vv_context::build_env): the GPU, the pass builder and the
// frame slots, the frames' size and routes, the buffers the features share, and the context's pass lists, which each
// feature appends its passes to in the context's order (the order and the lists are the GPU work: see PassBuilder).
// Made at build time only, never on a frame's path.
struct BuildEnv {
    VulkanDevice &gpu;
    PassBuilder &builder;
    std::vector<Slot> &slots;
    int w, h, bpc;
    uint32_t strideBytes;  // a luma plane's rows, bytes apart
    uint32_t planeBytes;   // a luma plane's bytes
    uint32_t disOffset;    // the distorted plane's place in the buffer that holds it (vv_context::dis_buffer)
    int skip;              // vv_create's flag bits 16-18: no motion (1), no VIF (2), no ADM (4)
    bool direct;           // the first passes read the frames in the slots (vv_context::direct)
    bool split;            // each slot's planes in two buffers (flag bit 3)
    bool pictures;         // VMAF v1's pictures read where a decoder left them (vv_pictures)
    bool shared;           // the frames from GPU memory a decoder shares (flag bit 19)
    bool resize2d;         // HDR VMAF's conversion: two resizes as one pass where it can (vv_context::resize2d)
    bool colourAcross;     // ... and the chroma's resize across up in the colour step (vv_context::colourAcross)
    bool narrowScratch;    // ... and its 16-bit scratch two samples a word (vv_context::narrowScratch)
    // VMAF v1 from a decoder: the chroma planes in a slot's staging (vv_context::sharedChroma)
    uint32_t sharedChroma, sharedChromaSpacing, sharedChromaStride;
    // The pictures the features read (unless direct), the sums they add to, the division table, and ADM's band
    // images h, v, d by scale parity (VMAF v0.6.1's and v1's alike)
    Buffer &picRef, &picDis, &acc, &divTable;
    Buffer (&bandsRef)[2];
    Buffer (&bandsDis)[2];
    std::vector<Pass> (&motion)[2];  // by frame parity
    std::vector<Pass> &scored;       // the scored frames' passes
    // A device buffer filled from host memory (vv_context::upload)
    std::function<int(Buffer &target, const void *data, size_t bytes)> upload;
    // Every pass's pipeline compiled, the ones added since too (vv_context::compile_pipelines)
    std::function<int()> compile;
    // VMAF v0.6.1's motion and ADM as libvmaf's CPU code calculates them (vv_context::cpuScores), and then the
    // previous references by frame parity, which that motion reads (VMAF v1's features have their own)
    bool cpuScores = false;
    Buffer *previousRef = nullptr;

    // A slot's reference and distorted luma planes where the slots' staging buffers hold them.
    Bound slot_ref(Slot &slot) const { return Bound(&slot.staging, 0, planeBytes); }
    Bound slot_dis(Slot &slot) const
    {
        return Bound(split ? &slot.stagingDis : &slot.staging, disOffset, planeBytes);
    }
};

} // namespace vv
