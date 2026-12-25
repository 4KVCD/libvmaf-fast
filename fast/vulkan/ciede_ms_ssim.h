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

// The pair's 4:2:0 chroma planes shared by chroma-reading GPU metrics
// (CIEDE2000, MS-SSIM YUV, VMAF on planes, PSNR YUV, SSIM YUV, PSNR-HVS-M),
// w / 2 x h / 2 as libvmaf's pictures hold them (an odd size's last column and
// row dropped; SpEED's the same): each slot's copy (buffers, host-visible,
// which submit_v1 fills), made by the first metric to need it -- or, where the
// decoders copy the chroma into the slots' staging
// (vv_context::chroma_in_staging), none, and their layout there.
// planeBytes: from one plane's start to the next's.
struct ChromaCopies {
    uint32_t w = 0, h = 0, strideBytes = 0, planeBytes = 0;
    std::vector<Buffer> buffers;  // a slot each

    // Made once (a second call does nothing); `inStaging`: the decoders' copies.
    int make(const BuildEnv &env, bool inStaging);
};

// What chroma-reading passes read a slot's chroma planes from (vv_context::chroma_planes).
using ChromaPlanes = std::function<Bound(Slot &slot)>;

// Shared luma/chroma buffer binding + word offsets for per-plane GPU metrics.
struct PlaneBinding {
    Bound ref, dis;
    uint32_t stride, refFirst, disFirst;
};

inline PlaneBinding plane_binding(const BuildEnv &env, Slot &slot, const ChromaCopies &chroma,
                                  const ChromaPlanes &chromaPlanes, bool fromSlot, int plane)
{
    if (plane == 0)
        return { fromSlot ? env.slot_ref(slot) : Bound(&env.picRef),
                 fromSlot ? env.slot_dis(slot) : Bound(&env.picDis),
                 env.strideBytes / 4, 0, 0 };
    const Bound c = chromaPlanes(slot);
    return { c, c, chroma.strideBytes / 4,
             (uint32_t)(plane - 1) * chroma.planeBytes / 4,
             (uint32_t)(plane + 1) * chroma.planeBytes / 4 };
}

// ssim_tools.c's ssim_default_constants (K1 = 0.01, K2 = 0.03, L = 255) in float.
inline void ssim_default_constants(float constants[3])
{
    const int L = 255;
    const float K1 = 0.01f, K2 = 0.03f;
    constants[0] = (K1 * L) * (K1 * L);
    constants[1] = (K2 * L) * (K2 * L);
    constants[2] = constants[1] / 2.0f;
}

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
// plane. msSsimScales holds scales 1 to 4 of each plane's two pictures, the
// reference's at msSsimScaleAt[plane][scale - 1][0] (floats), the distorted's
// at [1]: the frame's the GPU works on, which waits for the one before (commit).
struct MsSsimFeature {
    int planes = 0;
    uint32_t msSsimScaleAt[3][kMsSsimScales - 1][2] = {};
    uint32_t msSsimSize[3][kMsSsimScales][2] = {};  // each plane's scales' w and h
    Buffer msSsimScales;
    std::vector<std::vector<Pass>> slotPasses;  // a slot each

    // Whether a w x h picture's planes (1 or 3) take MS-SSIM's five scales.
    static bool fits(int w, int h, int planes);
    // `fromSlot` as CIEDE2000's.
    int enable(const BuildEnv &env, int planes, const ChromaCopies &chroma, bool fromSlot,
               const ChromaPlanes &chromaPlanes);
};

} // namespace vv
