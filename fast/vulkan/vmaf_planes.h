// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VMAF v0.6.1's and NEG's features of a picture's Y, Cb and Cr (vmaf_planes.cpp).
#pragma once

#include <utility>
#include <vector>

#include "vmaf_features.h"

namespace vv {

// VMAF v0.6.1's and NEG's features (motion, VIF, ADM at both gain limits) of the frame pairs' Y, Cb or Cr in a
// VMAF v1 context (vv_v1_vmaf), each plane as a VMAF context (vv_create) scores a luma plane of its size -- the
// chroma at libvmaf's 4:2:0 size, w / 2 x h / 2 -- by VmafFeatures' passes: its sums in a block of acc of its own
// (slotBase), its records apart. With the context's other features, one submit a pair.
struct VmafPlanes {
    struct Plane {
        int w = 0, h = 0;
        uint32_t strideBytes = 0, planeBytes = 0;
        uint32_t slotBase = 0;  // its kVmafSlots sums' first in acc
        // Where its passes read the pair's pictures: where each slot holds them (from: memory that is the GPU's own
        // -- an integrated GPU's, with Resizable BAR, a decoder's), copied from there into picRef and picDis first
        // (a discrete GPU reads host memory across PCIe: vv_context::record_inputs), or (Y) the context's picRef
        // and picDis.
        enum Read { kInPlace, kCopied, kContext } read = kInPlace;
        std::vector<std::pair<Bound, Bound>> from;  // a slot each: the reference's plane, the distorted's
        VmafFeatures vmaf;
        Buffer picRef, picDis, bandsRef[2], bandsDis[2];
        // Its passes, a turn a level (overlapNext): motion's (every frame, by its parity), the scored frames'.
        std::vector<Pass> motion[2], scored;
        Blocks<VmafRecord> records;
    };
    unsigned mask = 0;  // the planes on, a bit each: 1 Y, 2 Cb, 4 Cr
    // With the chroma, the planes' passes share their pipelines (Pass::pushed). Made for each plane's size they
    // were 2.2 s of compiling at a size new to an RTX 3070's driver, and no faster there.
    bool pushed = true;
    Plane planes[3];
    Buffer divTable;        // VMAF v0.6.1's (the CUDA code's float division), the planes'
    unsigned sums = kSlots; // a frame's sums in acc, the planes' included

    // The planes in `mask` (their size, read and from set): their buffers and passes, compiled. `logTable`: the
    // context's VIF logarithms.
    int enable(const BuildEnv &env, Buffer &logTable);
    // Whether a plane's passes read this from the pair's chroma, and the reference's every frame (motion).
    bool reads_chroma() const { return (mask & 6) != 0; }
};

} // namespace vv
