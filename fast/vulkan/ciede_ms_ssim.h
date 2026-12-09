// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// CIEDE2000 and MS-SSIM on the GPU (ciede_ms_ssim.cpp).
#pragma once

#include <functional>
#include <vector>

#include "build_env.h"
#include "frame_records.h"

namespace vv {

// A frame's MS-SSIM of a plane from its sums.
double ms_ssim_score(const uint64_t *sums, int plane, const uint32_t size[kMsSsimScales][2]);

// The pair's 4:2:0 chroma planes that CIEDE2000 and MS-SSIM YUV read, whole
// planes ((w + 1) / 2 x (h + 1) / 2, as libvmaf's pictures hold them; SpEED's
// chroma drops an odd last row and column): each slot's copy (ciedeChroma,
// host-visible, which submit_v1 fills), made by the first of the two to need
// it -- or, where the decoders copy the chroma into the slots' staging
// (vv_context::chroma_in_staging), none, and their layout there.
// ciedePlaneBytes: from one plane's start to the next's.
struct ChromaCopies {
    uint32_t ciedeW = 0, ciedeH = 0, ciedeStrideBytes = 0, ciedePlaneBytes = 0;
    std::vector<Buffer> ciedeChroma;  // a slot each

    // Made once (a second call does nothing); `inStaging`: the decoders' copies.
    int make(const BuildEnv &env, bool inStaging);
};

// What CIEDE2000's and MS-SSIM's passes read a slot's chroma planes from (vv_context::chroma_planes).
using ChromaPlanes = std::function<Bound(Slot &slot)>;

// CIEDE2000 (vv_v1_ciede, shaders/ciede.slang): from the luma the features
// read and the chroma planes, a pass a slot.
struct CiedeFeature {
    bool on = false;
    std::vector<std::vector<Pass>> slotPasses;  // a slot each

    // `fromSlot`: the luma read in the slots' staging, not picRef and picDis.
    int enable(const BuildEnv &env, const ChromaCopies &chroma, bool fromSlot, const ChromaPlanes &chromaPlanes);
};

// MS-SSIM (vv_v1_ms_ssim, shaders/ms_ssim.slang) of the luma (planes 1) or of
// Y, Cb and Cr (3: the chroma from the planes CIEDE2000 reads), five scales a
// plane. A slot's msSsimScales holds scales 1 to 4 of each plane's two
// pictures, the reference's at msSsimScaleAt[plane][scale - 1][0] (floats),
// the distorted's at [1].
struct MsSsimFeature {
    int planes = 0;
    uint32_t msSsimScaleAt[3][kMsSsimScales - 1][2] = {};
    uint32_t msSsimSize[3][kMsSsimScales][2] = {};  // each plane's scales' w and h
    struct SlotPart {
        Buffer msSsimScales;
        std::vector<Pass> passes;
    };
    std::vector<SlotPart> slotParts;  // a slot each

    // Whether a w x h picture's planes (1 or 3) take MS-SSIM's five scales.
    static bool fits(int w, int h, int planes);
    // `fromSlot` as CIEDE2000's.
    int enable(const BuildEnv &env, int planes, const ChromaCopies &chroma, bool fromSlot,
               const ChromaPlanes &chromaPlanes);
};

} // namespace vv
