// GPU PSNR, SSIM, XPSNR, and PSNR-HVS-M features for the Vulkan YUV context.
#include "extra_metrics.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace vv {

namespace {

int c_round_pos(float v)
{
    return (int)std::floor(v + 0.5f);
}

void ssim_constants(float constants[3])
{
    const float K1 = 0.01f, K2 = 0.03f, L = 255.0f;
    constants[0] = (K1 * L) * (K1 * L);
    constants[1] = (K2 * L) * (K2 * L);
    constants[2] = constants[1] / 2.0f;
}

} // namespace

// ------------------------------------------------------------------ PsnrFeature

int PsnrFeature::enable(const BuildEnv &env, unsigned planeMask, const ChromaCopies &chroma, bool fromSlot,
                        const ChromaPlanes &chromaPlanes)
{
    if (env.bpc > 12)
        return fail(-3, "PSNR on the GPU takes 8 to 12 bit pictures");
    if (!env.gpu.subgroupSums)
        return fail(-4, "PSNR on the GPU needs Vulkan subgroup arithmetic");
    const int count = (planeMask & 6u) ? 3 : 1;
    const bool wide = env.bpc > 8;
    const int shader = wide ? kShader_psnr_16 : kShader_psnr_8;
    const uint32_t cw = (uint32_t)env.w / 2, ch = (uint32_t)env.h / 2;
    for (int p = 0; p < count; ++p) {
        size[p][0] = p ? cw : (uint32_t)env.w;
        size[p][1] = p ? ch : (uint32_t)env.h;
    }
    slotLuma.resize(env.slots.size());
    slotChroma.resize(env.slots.size());
    for (size_t i = 0; i < env.slots.size(); ++i) {
        Slot &slot = env.slots[i];
        for (int p = 0; p < count; ++p) {
            Bound ref = fromSlot ? env.slot_ref(slot) : Bound(&env.picRef);
            Bound dis = fromSlot ? env.slot_dis(slot) : Bound(&env.picDis);
            uint32_t stride = env.strideBytes / 4, refFirst = 0, disFirst = 0;
            if (p) {
                ref = dis = chromaPlanes(slot);
                stride = chroma.strideBytes / 4;
                refFirst = (uint32_t)(p - 1) * chroma.planeBytes / 4;
                disFirst = (uint32_t)(p + 1) * chroma.planeBytes / 4;
            }
            const uint32_t pw = size[p][0], ph = size[p][1];
            const uint32_t wordsPerRow = wide ? (pw + 1u) / 2u : (pw + 3u) / 4u;
            const uint32_t constants[] = { pw, ph, stride, refFirst, disFirst, (uint32_t)(kSlotPsnr + p) };
            std::vector<Pass> &passes = p ? slotChroma[i] : slotLuma[i];
            if (int err = env.builder.add(passes, shader, { ref, dis, &env.acc }, constants, sizeof constants,
                                          groups(wordsPerRow, 16), groups(ph, 16)))
                return err;
            passes.back().overlapNext = p == 1;  // (Cb and Cr in one turn)
        }
    }
    if (int err = env.compile())
        return err;
    planes = planeMask;
    return 0;
}

double PsnrFeature::score(uint64_t sse, int plane, int bpc) const
{
    const double peak = (double)((1u << bpc) - 1u);
    const double psnrMax = (double)(6 * bpc + 12);
    const double n = (double)size[plane][0] * (double)size[plane][1];
    const double mse = (double)sse / n;
    return std::min(10.0 * std::log10(peak * peak / std::max(mse, 1e-16)), psnrMax);
}

// ------------------------------------------------------------------ SsimFeature

int SsimFeature::enable(const BuildEnv &env, unsigned planeMask, const ChromaCopies &chroma, bool fromSlot,
                        const ChromaPlanes &chromaPlanes)
{
    const int count = (planeMask & 6u) ? 3 : 1;
    const uint32_t cw = (uint32_t)env.w / 2, ch = (uint32_t)env.h / 2;
    uint32_t floats = 0;
    uint32_t refOff[3] = {}, disOff[3] = {};
    for (int p = 0; p < count; ++p) {
        const uint32_t pw = p ? cw : (uint32_t)env.w;
        const uint32_t ph = p ? ch : (uint32_t)env.h;
        scale[p] = std::max(1, c_round_pos((float)std::min(pw, ph) / 256.0f));
        sw[p] = scale[p] > 1 ? pw / (uint32_t)scale[p] + (pw & 1u) : pw;
        sh[p] = scale[p] > 1 ? ph / (uint32_t)scale[p] + (ph & 1u) : ph;
        if (sw[p] < 11 || sh[p] < 11)
            return fail(-4, "SSIM: picture too small after decimation");
        if (scale[p] > 1) {
            refOff[p] = floats;
            floats += sw[p] * sh[p];
            disOff[p] = floats;
            floats += sw[p] * sh[p];
        }
    }
    if (int err = env.gpu.create_buffer(decimated, (VkDeviceSize)std::max(1u, floats) * sizeof(float), Memory::device))
        return err;

    float constants[3];
    ssim_constants(constants);
    uint32_t constantBits[3];
    std::memcpy(constantBits, constants, sizeof constantBits);
    const bool wide = env.bpc > 8;
    const int decShader = wide ? kShader_ssim_decimate_16 : kShader_ssim_decimate_8;
    const bool tall = env.gpu.properties.vendorID == 0x10DE
                      && env.gpu.properties.limits.maxComputeSharedMemorySize >= 22200;
    const int ssimShader = tall ? (wide ? kShader_ms_ssim_tall_16 : kShader_ms_ssim_tall_8)
                                : (wide ? kShader_ms_ssim_16 : kShader_ms_ssim_8);
    const uint32_t ssimRows = tall ? 32 : 16;

    slotPasses.resize(env.slots.size());
    for (size_t i = 0; i < env.slots.size(); ++i) {
        Slot &slot = env.slots[i];
        // Turn 0: decimate all planes with scale > 1 in parallel.
        bool anyDec = false;
        for (int p = 0; p < count; ++p) {
            if (scale[p] <= 1)
                continue;
            Bound ref = fromSlot ? env.slot_ref(slot) : Bound(&env.picRef);
            Bound dis = fromSlot ? env.slot_dis(slot) : Bound(&env.picDis);
            uint32_t stride = env.strideBytes / 4, refFirst = 0, disFirst = 0;
            if (p) {
                ref = dis = chromaPlanes(slot);
                stride = chroma.strideBytes / 4;
                refFirst = (uint32_t)(p - 1) * chroma.planeBytes / 4;
                disFirst = (uint32_t)(p + 1) * chroma.planeBytes / 4;
            }
            const uint32_t pw = p ? cw : (uint32_t)env.w;
            const uint32_t ph = p ? ch : (uint32_t)env.h;
            const uint32_t dc[] = { pw, ph, sw[p], sh[p], (uint32_t)scale[p], stride, refFirst, disFirst,
                                    (uint32_t)env.bpc, refOff[p], disOff[p] };
            if (int err = env.builder.add(slotPasses[i], decShader, { ref, dis, &decimated }, dc, sizeof dc,
                                          groups(sw[p], 16), groups(sh[p], 16)))
                return err;
            slotPasses[i].back().overlapNext = true;
            anyDec = true;
        }
        if (anyDec)
            slotPasses[i].back().overlapNext = false;  // barrier between decimation and SSIM

        // Turn 1: SSIM on all planes in parallel (pc[13] = 2 -> single-scale l*c*s).
        for (int p = 0; p < count; ++p) {
            Bound ref = fromSlot ? env.slot_ref(slot) : Bound(&env.picRef);
            Bound dis = fromSlot ? env.slot_dis(slot) : Bound(&env.picDis);
            uint32_t stride = env.strideBytes / 4, refFirst = 0, disFirst = 0;
            if (p) {
                ref = dis = chromaPlanes(slot);
                stride = chroma.strideBytes / 4;
                refFirst = (uint32_t)(p - 1) * chroma.planeBytes / 4;
                disFirst = (uint32_t)(p + 1) * chroma.planeBytes / 4;
            }
            const uint32_t fromDec = scale[p] > 1 ? 1u : 0u;
            const uint32_t sc[] = { sw[p], sh[p], fromDec, stride, refFirst, disFirst, (uint32_t)env.bpc,
                                    refOff[p], disOff[p], (uint32_t)(kSlotSsim + p),
                                    constantBits[0], constantBits[1], constantBits[2], 2u };
            if (int err = env.builder.add(slotPasses[i], ssimShader, { ref, dis, &decimated, &env.acc }, sc, sizeof sc,
                                          groups(sw[p] - 10, 16), groups(sh[p] - 10, ssimRows)))
                return err;
            if (p + 1 < count)
                slotPasses[i].back().overlapNext = true;
        }
    }
    if (int err = env.compile())
        return err;
    planes = planeMask;
    return 0;
}

double SsimFeature::score(const uint64_t *sums, int plane) const
{
    const double total = (double)(int64_t)sums[kSlotSsim + plane] / 4294967296.0;
    const double n = (double)(sw[plane] - 10) * (double)(sh[plane] - 10);
    return (double)(float)(total / n);
}

// ------------------------------------------------------------------ XpsnrFeature

int XpsnrFeature::enable(const BuildEnv &env, int frameRate, bool fromDist, bool fromSlot)
{
    if (env.bpc < 8 || env.bpc > 12)
        return fail(-4, "XPSNR: bit depth must be 8 to 12");
    if (!env.gpu.subgroupSums)
        return fail(-4, "XPSNR on the GPU needs Vulkan subgroup arithmetic");
    bVal = (env.w * env.h > 2048 * 1152) ? 2 : 1;
    if (bVal > 1 && ((env.w & 1) || (env.h & 1)))
        return fail(-4, "XPSNR: odd dimensions above 2048x1152 are unsupported");

    w = env.w;
    h = env.h;
    bpc = env.bpc;
    weightsFromDist = fromDist;
    secondOrder = frameRate >= 32;
    const double r = (double)(w * h) / (3840.0 * 2160.0);
    b = (uint32_t)std::max(1, 4 * (int)(32.0 * std::sqrt(r) + 0.5));
    wBlk = ((uint32_t)w + b - 1u) / b;
    hBlk = ((uint32_t)h + b - 1u) / b;
    avgAct = std::sqrt(16.0 * (double)(1u << (2 * bpc - 9)) / std::sqrt(std::max(0.00001, r)));
    const uint64_t maxErr = (uint64_t)((1u << bpc) - 1u) * (uint64_t)((1u << bpc) - 1u);
    num64 = (uint64_t)w * (uint64_t)h * maxErr;

    const VkDeviceSize blockBytes = (VkDeviceSize)wBlk * hBlk * 6ull * sizeof(uint32_t);
    const uint32_t keptStride = bVal > 1 ? ((uint32_t)w / 2 + 1) / 2 : env.strideBytes / 4;  // words
    const uint32_t keptRows = bVal > 1 ? (uint32_t)h / 2 : (uint32_t)h;
    keptFrames = secondOrder ? 3 : 2;
    for (uint32_t k = 0; k < keptFrames; ++k) {
        if (int err = env.gpu.create_buffer(kept[k], (VkDeviceSize)keptStride * keptRows * 4, Memory::device))
            return err;
    }
    if (int err = env.gpu.create_buffer(blocksDev, blockBytes, Memory::device))
        return err;
    slotBlocks.resize(env.slots.size());
    for (Buffer &buf : slotBlocks) {
        if (int err = env.gpu.create_buffer(buf, blockBytes, Memory::readback))
            return err;
    }

    const int shader = env.bpc > 8 ? kShader_xpsnr_16 : kShader_xpsnr_8;
    for (uint32_t turn = 0; turn < keptFrames; ++turn) {
        slotPasses[turn].resize(env.slots.size());
        for (size_t i = 0; i < env.slots.size(); ++i) {
            Slot &slot = env.slots[i];
            Bound ref = fromSlot ? env.slot_ref(slot) : Bound(&env.picRef);
            Bound dis = fromSlot ? env.slot_dis(slot) : Bound(&env.picDis);
            Bound org = weightsFromDist ? dis : ref;
            Bound rec = weightsFromDist ? ref : dis;
            Buffer *before = &kept[(turn + keptFrames - 1) % keptFrames], *oldest = &kept[(turn + 1) % keptFrames];
            const uint32_t constants[] = { (uint32_t)w, (uint32_t)h, env.strideBytes / 4, b, wBlk, (uint32_t)bVal,
                                           0u /* the frame's flags (record_pass) */, 0u, 0u, keptStride };
            if (int err = env.builder.add(slotPasses[turn][i], shader,
                                          { org, rec, before, oldest, &blocksDev, &kept[turn] },
                                          constants, sizeof constants, wBlk, hBlk))
                return err;
        }
    }
    if (int err = env.compile())
        return err;
    on = true;
    return 0;
}

uint64_t XpsnrFeature::block_sum(size_t slotIndex, uint32_t block, uint32_t field) const
{
    const uint32_t *words = (const uint32_t *)slotBlocks[slotIndex].mapped + block * 6u + field * 2u;
    return (uint64_t)words[0] | ((uint64_t)words[1] << 32);
}

uint64_t XpsnrFeature::luma_sse(size_t slotIndex) const
{
    uint64_t total = 0;
    for (uint32_t block = 0; block < wBlk * hBlk; ++block)
        total += block_sum(slotIndex, block, 0);
    return total;
}

double XpsnrFeature::score(size_t slotIndex) const
{
    const uint32_t nBlk = wBlk * hBlk;
    if (b < 4) {
        const double sqrtWsse = std::sqrt((double)luma_sse(slotIndex));
        return sqrtWsse >= 1.0 ? 10.0 * std::log10((double)num64 / (sqrtWsse * sqrtWsse)) : INFINITY;
    }

    sseScratch.resize(nBlk);
    weightScratch.resize(nBlk);
    std::vector<double> &sseLuma = sseScratch;
    std::vector<double> &weights = weightScratch;
    const double minAct = (double)(1 << (bpc - 6));
    uint32_t idx = 0;
    for (uint32_t y = 0; y < (uint32_t)h; y += b) {
        const uint32_t bh = (y + b > (uint32_t)h) ? ((uint32_t)h - y) : b;
        for (uint32_t x = 0; x < (uint32_t)w; x += b, ++idx) {
            const uint32_t bw = (x + b > (uint32_t)w) ? ((uint32_t)w - x) : b;
            const uint64_t sse = block_sum(slotIndex, idx, 0);
            const uint64_t sa = block_sum(slotIndex, idx, 1);
            const uint64_t ta = block_sum(slotIndex, idx, 2);
            const int xAct = x > 0 ? 0 : bVal;
            const int yAct = y > 0 ? 0 : bVal;
            const int wAct = (x + bw < (uint32_t)w) ? (int)bw : ((int)bw - bVal);
            const int hAct = (y + bh < (uint32_t)h) ? (int)bh : ((int)bh - bVal);
            double msAct = 1.0;
            if (wAct > xAct && hAct > yAct) {
                msAct = (double)sa / ((double)(wAct - xAct) * (double)(hAct - yAct));
                msAct += (double)ta / ((double)bw * (double)bh);
                if (msAct < minAct)
                    msAct = minAct;
                msAct = msAct * msAct;
            }
            sseLuma[idx] = (double)sse;
            weights[idx] = 1.0 / std::sqrt(msAct);
        }
    }

    if (w * h <= 640 * 480) {
        uint32_t idxBlk = 0;
        for (uint32_t y = 0; y < (uint32_t)h; y += b) {
            for (uint32_t x = 0; x < (uint32_t)w; x += b, ++idxBlk) {
                double prevW;
                if (x == 0)
                    prevW = (idxBlk > 1 ? weights[idxBlk - 2] : 0.0);
                else
                    prevW = (x > b ? std::max(weights[idxBlk - 2], weights[idxBlk]) : weights[idxBlk]);
                if (idxBlk > wBlk)
                    prevW = std::max(prevW, weights[idxBlk - 1 - wBlk]);
                if (idxBlk > 0 && weights[idxBlk - 1] > prevW)
                    weights[idxBlk - 1] = prevW;
                if (x + b >= (uint32_t)w && y + b >= (uint32_t)h && idxBlk > wBlk) {
                    prevW = std::max(weights[idxBlk - 1], weights[idxBlk - wBlk]);
                    if (weights[idxBlk] > prevW)
                        weights[idxBlk] = prevW;
                }
            }
        }
    }

    double wsse = 0.0;
    for (uint32_t i = 0; i < nBlk; ++i)
        wsse += sseLuma[i] * weights[i];
    const uint64_t wsse64 = wsse <= 0.0 ? 0ull : (uint64_t)(wsse * avgAct + 0.5);
    const double sqrtWsse = std::sqrt((double)wsse64);
    return sqrtWsse >= 1.0 ? 10.0 * std::log10((double)num64 / (sqrtWsse * sqrtWsse)) : INFINITY;
}

// ------------------------------------------------------------------ PsnrHvsFeature

int PsnrHvsFeature::enable(const BuildEnv &env, const ChromaCopies &chroma, bool fromSlot,
                           const ChromaPlanes &chromaPlanes)
{
    if (env.bpc > 12)
        return fail(-4, "PSNR-HVS-M: bit depth above 12 is unsupported");
    if (!env.gpu.shuffles8)
        return fail(-4, "PSNR-HVS-M: the GPU has no subgroup shuffles over 8 lanes");
    const uint32_t cw = (uint32_t)env.w / 2, ch = (uint32_t)env.h / 2;
    if (cw < 8 || ch < 8)
        return fail(-4, "PSNR-HVS-M: picture too small");
    // Apple and AMD: 32 blocks a workgroup (psnr_hvs.slang's BLOCKS), else 4 (32 took twice as long on Intel's).
    const bool large = env.gpu.appleLanes || env.gpu.properties.vendorID == 0x1002;
    const uint32_t blocks = large ? 32u : 4u;
    const int shader = env.bpc > 8 ? (large ? kShader_psnr_hvs_16a : kShader_psnr_hvs_16)
                                   : (large ? kShader_psnr_hvs_8a : kShader_psnr_hvs_8);
    for (int p = 0; p < 3; ++p) {
        const uint32_t pw = p ? cw : (uint32_t)env.w;
        const uint32_t ph = p ? ch : (uint32_t)env.h;
        nbx[p] = (pw - 8u) / 7u + 1u;
        nby[p] = (ph - 8u) / 7u + 1u;
    }
    slotPasses.resize(env.slots.size());
    for (size_t i = 0; i < env.slots.size(); ++i) {
        Slot &slot = env.slots[i];
        for (int p = 0; p < 3; ++p) {
            Bound ref = fromSlot ? env.slot_ref(slot) : Bound(&env.picRef);
            Bound dis = fromSlot ? env.slot_dis(slot) : Bound(&env.picDis);
            uint32_t stride = env.strideBytes / 4, refFirst = 0, disFirst = 0;
            if (p) {
                ref = dis = chromaPlanes(slot);
                stride = chroma.strideBytes / 4;
                refFirst = (uint32_t)(p - 1) * chroma.planeBytes / 4;
                disFirst = (uint32_t)(p + 1) * chroma.planeBytes / 4;
            }
            const uint32_t pw = p ? cw : (uint32_t)env.w;
            const uint32_t ph = p ? ch : (uint32_t)env.h;
            const uint32_t constants[] = { pw, ph, stride, refFirst, disFirst, (uint32_t)p,
                                           (uint32_t)(kSlotPsnrHvs + p * 2) };
            if (int err = env.builder.add(slotPasses[i], shader, { ref, dis, &env.acc }, constants, sizeof constants,
                                          groups(nbx[p], blocks), nby[p]))
                return err;
            if (p < 2)
                slotPasses[i].back().overlapNext = true;
        }
    }
    if (int err = env.compile())
        return err;
    on = true;
    return 0;
}

void PsnrHvsFeature::score(const uint64_t *sums, int bpc, double out[4]) const
{
    const double peak = (double)((1u << bpc) - 1u);
    const double peakSq = peak * peak;
    double mse[3] = {};
    for (int p = 0; p < 3; ++p) {
        const uint32_t slot = kSlotPsnrHvs + (uint32_t)p * 2u;
        const double total = (double)sums[slot] + (double)sums[slot + 1u] / 16777216.0;
        const double pixels = (double)nbx[p] * (double)nby[p] * 64.0;
        mse[p] = (total / pixels) / peakSq;
        out[p] = mse[p] <= 0.0 ? INFINITY : -10.0 * std::log10(mse[p]);
    }
    const double combined = mse[0] * 0.8 + 0.1 * (mse[1] + mse[2]);
    out[3] = combined <= 0.0 ? INFINITY : -10.0 * std::log10(combined);
}

} // namespace vv
