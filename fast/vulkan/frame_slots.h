// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// A frame in flight's slot: its buffers, command buffer and fence.
#pragma once

#include "passes.h"

namespace vv {

struct Slot {
    Buffer staging, result;
    Buffer stagingDis;  // vv_context::direct: the distorted's plane (staging: the reference's)
    Buffer cambiKeep;                 // VMAF v1's CAMBI: the c-values of scales the CPU pools (host-visible)
    std::vector<Pass> cambiKeepPasses;
    Buffer speedChroma;               // VMAF v1's SpEED: the pair's chroma planes (host-visible)
    // With frames from a decoder (shared): SpEED reads the chroma planes from
    // `staging` (sharedChroma), unless the frame's came through speedChroma
    // (vv_chroma_staging): then speedPassesHost.
    bool chromaFromHost = false;
    std::vector<Pass> speedPassesHost;
    // With frames from a decoder (shared): a luma plane the CPU wrote instead
    // (vv_shared_host_plane: [0] the reference's, [1] the distorted's), made at
    // its first use, and whether this frame's came that way.
    Buffer hostPlane[2];
    bool planeFromHost[2] = { false, false };
    Buffer speedKeep;                 // and the filtered planes est_params reads (host-visible)
    std::vector<Pass> speedPasses;
    // CIEDE2000 and MS-SSIM YUV: the pair's chroma planes (host-visible; not
    // made where the decoders copy them into `staging`: chroma_planes)
    Buffer ciedeChroma;
    std::vector<Pass> ciedePasses;
    Buffer msSsimScales;              // MS-SSIM: scales 1 to 4 of the pair's planes (msSsimScaleAt)
    std::vector<Pass> msSsimPasses;
    // vv_pictures: the frame's pictures (indices of vv_context::pictureCache:
    // the reference, the distorted one, the reference before it for motion)
    // and their first samples' places (previous x, y, reference x, y,
    // distorted x, y: the push constants' last words, shaders/common.slang).
    int pictureRef = -1, pictureDis = -1, picturePrev = -1;
    uint32_t places[6] = {};
    VkCommandBuffer commands = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool busy = false;
    // Committed, but not yet submitted by the submit thread (vv_context::
    // submitter): its fence cannot signal before. Under submitMutex.
    bool queued = false;
    bool scored = false;
    unsigned index = 0;
};

} // namespace vv
