// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// A frame in flight's slot: its buffers, command buffer and fence; and the
// copy of the frames' planes into it.
#pragma once

#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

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
    bool scored = false;
    unsigned index = 0;
};

// The copy of a frame's planes from the caller's memory into its slot (vv_submit,
// vv_submit_v1), split by rows among `threads` threads: the caller's and
// copiers, started by the first copy. On discrete GPUs, where the copy crosses
// PCIe: one thread's writes do not fill it (an RTX 5090's 4K 10-bit pair, into
// its memory: 1.57 ms with one thread, 1.04 with four). Not on integrated ones,
// whose GPU reads the same memory the threads write (Core Ultra 9 285K's iGPU:
// 4K 13.97 -> 14.25 ms a pair with four). VV_COPY_THREADS=N to compare.
class PlaneCopier {
public:
    PlaneCopier() = default;
    ~PlaneCopier() { stop(); }
    PlaneCopier(const PlaneCopier &) = delete;
    PlaneCopier &operator=(const PlaneCopier &) = delete;

    // A plane to copy: rows of rowBytes from `from` (fromStride apart) to `to`
    // (toStride apart). VMAF v0.6.1's two lumas, or VMAF v1's lumas and the
    // chroma planes SpEED reads.
    struct CopyPlane {
        uint8_t *to;
        size_t toStride;
        const uint8_t *from;
        ptrdiff_t fromStride;
        size_t rowBytes;
        uint32_t rows;
    };
    struct Job {
        CopyPlane planes[10];  // two luma planes, SpEED's four chroma planes and CIEDE2000's
        int count;
    };

    // The job's planes copied (the copiers started the first time).
    void run();
    // The copiers ended (the context's teardown, first).
    void stop();

    unsigned threads = 1;
    Job job = {};

private:
    void copy_part(unsigned part);
    void copier(unsigned part);

    std::vector<std::thread> copiers;
    std::mutex mutex;
    std::condition_variable start, done;
    unsigned generation = 0, pending = 0;
    bool quit = false;
};

} // namespace vv
