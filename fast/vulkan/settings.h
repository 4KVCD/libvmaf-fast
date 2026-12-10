// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// What a context is made with: vv_create's flag bits (CreateFlags) and the VV_* environment knobs (Tuning), each
// read in one place, when the context is made.
#pragma once

#include <stddef.h>

#include <algorithm>
#include <string>

namespace vv {

// vv_create's flags, decoded (vv_create describes them). Only what the bits say: what a context makes of them (its
// routes) depends on the GPU too, and is the context's (vv_context::choose_routes).
struct CreateFlags {
    bool nativeDouble = false;  // bit 0: the GPU's double where it has one
    bool convert = false;       // bit 1: VMAF v1's pictures are to be converted (vv_v1_convert)
    bool pictures = false;      // bit 2, with shared: VMAF v1's pictures read where a decoder left them
    bool split = false;         // bit 3, with shared: each slot's planes in two buffers
    bool chromaOnly = false;    // bit 4: VMAF v1's context for metrics of the chroma alone: no room for the luma
    int slotsWanted = 0;        // bits 8-15: frames in flight (0: the default)
    int skip = 0;               // bits 16-18: no motion (1), no VIF (2), no ADM (4)
    bool shared = false;        // bit 19: the frames from GPU memory a decoder shares
    int passLimit = 0;          // bits 20-27: only the first N scored passes (timing tests)
    int decoupleVariant = 0;    // bits 28-30: adm_decouple_0's VARIANT (diagnosis)

    static CreateFlags decode(int flags)
    {
        CreateFlags f;
        f.nativeDouble = flags & 1;
        f.convert = (flags >> 1) & 1;
        f.pictures = (flags >> 2) & 1;
        f.split = (flags >> 3) & 1;
        f.chromaOnly = (flags >> 4) & 1;
        f.slotsWanted = (flags >> 8) & 0xFF;
        f.skip = (flags >> 16) & 7;
        f.shared = (flags >> 19) & 1;
        f.passLimit = (flags >> 20) & 0xFF;
        f.decoupleVariant = (flags >> 28) & 7;
        return f;
    }
    // The frames in flight: as asked, 1 to 16, else 3 (VMAF v1's motion reading the frames in their slots adds a slot
    // or two: vv_context::make_slots).
    size_t slot_count() const { return (size_t)(slotsWanted ? std::clamp(slotsWanted, 1, 16) : 3); }
};

// The VV_* environment knobs, for experiments and comparisons: most turn a route off ("0") to compare it with the
// other. Read once, when a context is made (Tuning::read); each is applied where its route is chosen.
struct Tuning {
    bool admFused = true;          // VV_ADM_FUSED=0: ADM's decouple and masking as separate passes
    bool directFrames = true;      // VV_DIRECT_FRAMES=0: the frames copied into picRef and picDis
    bool framesInPlace = false;    // VV_FRAMES_IN_PLACE=1: VMAF v1 reads them in the CPU's memory on every integrated GPU
    bool barFrames = true;         // VV_BAR_FRAMES=0: the staging buffers in system memory (no Resizable BAR)
    bool vifFused = true;          // VV_VIF_FUSED=0: VIF's two passes
    bool admBoth = true;           // VV_ADM_BOTH=0: a decouple pass for each gain limit
    bool computeOnlyQueue = true;  // VV_COMPUTE_QUEUE=0: the first queue with compute
    bool samples16 = true;         // VV_SAMPLES16=0: no 16-bit samples in the shaders
    bool samples8 = true;          // VV_SAMPLES8=0: no 8-bit samples in the shaders
    bool subgroupSum64 = true;     // VV_SUBGROUP_SUM64=0: 64-bit subgroup sums made of 32-bit ones
    bool resize2d = true;          // VV_RESIZE_2D=0: HDR VMAF's conversion, a pass for each resize (no STEP 5)
    bool narrowScratch = true;     // VV_NARROW_SCRATCH=0: HDR VMAF's conversion, its 16-bit scratch samples a word each
    bool cambiBytes = false;       // VV_CAMBI_BYTES=1: CAMBI's window counts from the bytes alone on every GPU
    bool colourAcross = true;      // VV_COLOUR_ACROSS=0: HDR VMAF's conversion, the chroma's resize across up in its own pass (a room)
    unsigned copyThreads = 0;      // VV_COPY_THREADS=N (1 to 16): the threads copying frames in (0: the default)
    std::string subgroups;         // VV_SUBGROUP="shader=16,shader=8" or "*=16": shaders' SIMD widths
    std::string pipelineStats;     // VV_PIPELINE_STATS=<file>: the driver's compiler's report of each shader
    std::string gpuTimeFile;       // VV_GPU_TIME=<file>: the GPU's times, appended when the context closes
    bool gpuTimePasses = true;     // VV_GPU_TIME_PASSES=0: each pair's time only, its passes overlapping as untimed

    static Tuning read();
};

} // namespace vv
