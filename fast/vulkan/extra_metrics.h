// GPU PSNR, SSIM, XPSNR, and PSNR-HVS-M features for the Vulkan YUV context.
#pragma once

#include <cstdint>
#include <vector>

#include "ciede_ms_ssim.h"

namespace vv {

// PSNR / PSNR YUV (vv_v1_start "psnr", planes 1 or 7): exact 64-bit integer SSE per plane.
// Beside XPSNR the luma's passes do not run (frame_lists): XPSNR's blocks hold the same squared errors.
struct PsnrFeature {
    unsigned planes = 0;  // 0: off, 1: Y, 7: Y + Cb + Cr
    uint32_t size[3][2] = {};
    std::vector<std::vector<Pass>> slotLuma, slotChroma;  // one list per slot each

    int enable(const BuildEnv &env, unsigned planes, const ChromaCopies &chroma, bool fromSlot,
               const ChromaPlanes &chromaPlanes);
    double score(uint64_t sse, int plane, int bpc) const;
};

// SSIM / SSIM YUV (vv_v1_start "ssim", planes 1 or 7): exact float_ssim with auto-decimation.
struct SsimFeature {
    unsigned planes = 0;  // 0: off, 1: Y, 7: Y + Cb + Cr
    int scale[3] = {};
    uint32_t sw[3] = {}, sh[3] = {};
    Buffer decimated;
    std::vector<std::vector<Pass>> slotPasses;

    int enable(const BuildEnv &env, unsigned planes, const ChromaCopies &chroma, bool fromSlot,
               const ChromaPlanes &chromaPlanes);
    double score(const uint64_t *sums, int plane) const;
};

// XPSNR (vv_v1_start "xpsnr", plane 1, options [frame_rate, weights_from_dist]).
// Its pass runs on every frame (including unscored): it keeps in `kept` what the next frames need of this one,
// the luma, or above 2048x1152 the sums of its 2x2 samples (xpsnr.slang).
struct XpsnrFeature {
    bool on = false;
    bool weightsFromDist = false;
    bool secondOrder = false;
    int w = 0, h = 0, bpc = 8;
    uint32_t b = 0, wBlk = 0, hBlk = 0;
    int bVal = 1;
    double avgAct = 0.0;
    uint64_t num64 = 0;
    uint32_t keptFrames = 3;  // this frame's and those it reads: the two before it, below 32 fps the one
    Buffer kept[3];           // frame n's is kept[n % keptFrames]
    Buffer blocksDev;
    std::vector<Buffer> slotBlocks;  // host-cached readback, one per slot
    std::vector<std::vector<Pass>> slotPasses[3];  // by index % keptFrames, then by slot

    int enable(const BuildEnv &env, int frameRate, bool weightsFromDist, bool fromSlot);
    double score(size_t slotIndex) const;
    uint64_t luma_sse(size_t slotIndex) const;  // the whole picture's squared errors, as PSNR's luma pass sums them

private:
    uint64_t block_sum(size_t slotIndex, uint32_t block, uint32_t field) const;  // xpsnr.slang's sse, sa or ta
    mutable std::vector<double> sseScratch, weightScratch;
};

// PSNR-HVS-M (vv_v1_start "psnr_hvs", planes 7): exact Daala 8x8 DCT + contrast masking on Y, Cb, Cr.
struct PsnrHvsFeature {
    bool on = false;
    uint32_t nbx[3] = {}, nby[3] = {};
    std::vector<std::vector<Pass>> slotPasses;

    int enable(const BuildEnv &env, const ChromaCopies &chroma, bool fromSlot, const ChromaPlanes &chromaPlanes);
    void score(const uint64_t *sums, int bpc, double out[4]) const;
};

} // namespace vv
