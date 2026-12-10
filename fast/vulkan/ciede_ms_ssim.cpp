// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// CIEDE2000 and MS-SSIM on the GPU.
#include "ciede_ms_ssim.h"

namespace vv {

// CIEDE2000's pass (shaders/ciede.slang): a thread per 2x2 luma block, the
// pair's chroma copied into the slot's ciedeChroma by submit_v1, or by the
// decoders into the slot's staging (chroma_in_staging).
int CiedeFeature::enable(const BuildEnv &env, const ChromaCopies &chroma, bool fromSlot,
                         const ChromaPlanes &chromaPlanes)
{
    const uint32_t ciedeW = chroma.ciedeW, ciedeH = chroma.ciedeH;
    const uint32_t constants[] = { (uint32_t)env.w, (uint32_t)env.h, env.strideBytes / 4, ciedeW, ciedeH,
                                   chroma.ciedeStrideBytes / 4, (uint32_t)env.bpc, kSlotCiede,
                                   chroma.ciedePlaneBytes / 4 };
    const int shader = env.bpc > 8 ? kShader_ciede_16 : kShader_ciede_8;
    slotPasses.resize(env.slots.size());
    for (size_t i = 0; i < env.slots.size(); ++i) {
        Slot &slot = env.slots[i];
        // The luma where the other features read it: the slot's own (direct)
        // or the copies -- or, read by these passes alone, the slot's staging.
        const Bound ref = fromSlot ? env.slot_ref(slot) : Bound(&env.picRef);
        const Bound dis = fromSlot ? env.slot_dis(slot) : Bound(&env.picDis);
        if (int error = env.builder.add(slotPasses[i], shader, { ref, dis, chromaPlanes(slot), &env.acc }, constants,
                                        sizeof constants, groups(ciedeW, 16), groups(ciedeH, 16)))
            return error;
    }
    if (int compiled = env.compile())  // the passes added here
        return compiled;
    on = true;
    return 0;
}

int ChromaCopies::make(const BuildEnv &env, bool inStaging)
{
    if (ciedeW)  // made already
        return 0;
    const int w = env.w, h = env.h, bpc = env.bpc;
    if (inStaging) {  // the decoders' copies, w / 2 x h / 2 (even w and h)
        ciedeW = (uint32_t)w / 2;
        ciedeH = (uint32_t)h / 2;
        ciedeStrideBytes = env.sharedChromaStride;
        ciedePlaneBytes = env.sharedChromaSpacing;
        return 0;
    }
    const uint32_t chromaWidth = (uint32_t)(w + 1) / 2, chromaHeight = (uint32_t)(h + 1) / 2;
    const uint32_t stride = (chromaWidth * (bpc > 8 ? 2 : 1) + 3) & ~3u;
    // Each plane at a multiple of 256, which any storage buffer offset alignment divides (VMAF on a plane binds
    // its plane there).
    const uint32_t planeBytes = (stride * chromaHeight + 255) & ~255u;
    ciedeChroma.resize(env.slots.size());
    for (Buffer &slotChroma : ciedeChroma) {
        if (int error = env.gpu.create_buffer(slotChroma, (VkDeviceSize)planeBytes * 4, Memory::upload))
            return error;
    }
    ciedeW = chromaWidth;
    ciedeH = chromaHeight;
    ciedeStrideBytes = stride;
    ciedePlaneBytes = planeBytes;
    return 0;
}

namespace {

// ms_ssim.c's ms_ssim_size_fits: the 11-sample window fits in every scale
// (as there, the sides halved rounding down).
bool ms_ssim_size_fits(uint32_t width, uint32_t height)
{
    for (int scale = 0; scale < kMsSsimScales; ++scale, width /= 2, height /= 2) {
        if (width < 11 || height < 11)
            return false;
    }
    return true;
}

// ssim_tools.c's ssim_default_constants (K1 0.01, K2 0.03, L 255), in float
void ms_ssim_constants(float constants[3])
{
    const int L = 255;
    const float K1 = 0.01f, K2 = 0.03f;
    constants[0] = (K1 * L) * (K1 * L);
    constants[1] = (K2 * L) * (K2 * L);
    constants[2] = constants[1] / 2.0f;
}

} // namespace

bool MsSsimFeature::fits(int w, int h, int planes)
{
    // The chroma planes as float_ms_ssim takes them: libvmaf's pictures' w / 2
    // x h / 2 (rounding down: an odd width's last column of ciedeChroma, which
    // holds (w + 1) / 2, is not read).
    const uint32_t chromaWidth = (uint32_t)w / 2, chromaHeight = (uint32_t)h / 2;
    return ms_ssim_size_fits((uint32_t)w, (uint32_t)h) && (planes != 3 || ms_ssim_size_fits(chromaWidth, chromaHeight));
}

// Each plane's five scales: an SSIM pass per scale and a pass making the
// next scale from it, both reading it, so they run side by side (overlapNext),
// as do the planes' passes of the same scale (each plane has its own part of
// msSsimScales): five turns of passes in MS-SSIM's chain.
int MsSsimFeature::enable(const BuildEnv &env, int planes, const ChromaCopies &chroma, bool fromSlot,
                          const ChromaPlanes &chromaPlanes)
{
    const int w = env.w, h = env.h, bpc = env.bpc;
    const uint32_t chromaWidth = (uint32_t)w / 2, chromaHeight = (uint32_t)h / 2;  // (fits)
    // The scales' sizes (ms_ssim.c's next_scale: halved, rounding up) and places.
    uint32_t floats = 0;
    for (int plane = 0; plane < planes; ++plane) {
        msSsimSize[plane][0][0] = plane ? chromaWidth : (uint32_t)w;
        msSsimSize[plane][0][1] = plane ? chromaHeight : (uint32_t)h;
        for (int scale = 1; scale < kMsSsimScales; ++scale) {
            const uint32_t sw = (msSsimSize[plane][scale - 1][0] + 1) / 2, sh = (msSsimSize[plane][scale - 1][1] + 1) / 2;
            msSsimSize[plane][scale][0] = sw;
            msSsimSize[plane][scale][1] = sh;
            for (int side = 0; side < 2; ++side, floats += sw * sh)
                msSsimScaleAt[plane][scale - 1][side] = floats;
        }
    }
    float constants[3];
    ms_ssim_constants(constants);
    uint32_t constantBits[3];
    memcpy(constantBits, constants, sizeof constantBits);
    const bool wide = bpc > 8;
    // NVIDIA's GPUs: the SSIM pass with tiles 16 x 32 (ms_ssim_tall_*: fewer
    // rows filtered across a place). Not on Intel's iGPU (Core Ultra 9 285K:
    // 47.4 against 46.1 pairs a second, not worth its shared memory). It needs
    // 22,200 bytes of shared memory a group, past Vulkan's 16 KB minimum
    // (every NVIDIA GPU has 48 KB).
    const bool tall = env.gpu.properties.vendorID == 0x10DE
                      && env.gpu.properties.limits.maxComputeSharedMemorySize >= 22200;
    const auto ssimShader = tall ? (wide ? kShader_ms_ssim_tall_16 : kShader_ms_ssim_tall_8)
                                : (wide ? kShader_ms_ssim_16 : kShader_ms_ssim_8);
    const uint32_t ssimRows = tall ? 32 : 16;
    slotParts.resize(env.slots.size());
    for (size_t i = 0; i < env.slots.size(); ++i) {
        Slot &slot = env.slots[i];
        SlotPart &part = slotParts[i];
        if (int error = env.gpu.create_buffer(part.msSsimScales, (VkDeviceSize)floats * sizeof(float), Memory::device))
            return error;
        for (int scale = 0; scale < kMsSsimScales; ++scale) {
            for (int plane = 0; plane < planes; ++plane) {
                // Scale 0: the luma where CIEDE2000 reads it, or the chroma
                // plane where CIEDE2000 reads it (chroma_planes: ref U, ref V,
                // dis U, dis V); then msSsimScales.
                Bound ref = fromSlot ? env.slot_ref(slot) : Bound(&env.picRef);
                Bound dis = fromSlot ? env.slot_dis(slot) : Bound(&env.picDis);
                uint32_t stride = env.strideBytes / 4, refFirst = 0, disFirst = 0;
                if (plane) {
                    ref = dis = chromaPlanes(slot);
                    stride = chroma.ciedeStrideBytes / 4;
                    refFirst = (uint32_t)(plane - 1) * chroma.ciedePlaneBytes / 4;
                    disFirst = (uint32_t)(plane + 1) * chroma.ciedePlaneBytes / 4;
                }
                const uint32_t sw = msSsimSize[plane][scale][0], sh = msSsimSize[plane][scale][1];
                const uint32_t refAt = scale ? msSsimScaleAt[plane][scale - 1][0] : 0;
                const uint32_t disAt = scale ? msSsimScaleAt[plane][scale - 1][1] : 0;
                const uint32_t ssim[] = { sw, sh, scale ? 1u : 0u, stride, refFirst, disFirst, (uint32_t)bpc, refAt, disAt,
                                          (uint32_t)(kSlotMsSsim + (plane * kMsSsimScales + scale) * 3),
                                          constantBits[0], constantBits[1], constantBits[2],
                                          scale + 1 == kMsSsimScales ? 1u : 0u };  // (l: the last scale's only)
                if (int error = env.builder.add(part.passes, ssimShader,
                                            { ref, dis, &part.msSsimScales, &env.acc }, ssim, sizeof ssim,
                                            groups(sw - 10, 16), groups(sh - 10, ssimRows)))
                    return error;
                part.passes.back().overlapNext = true;
                if (scale + 1 == kMsSsimScales)
                    continue;
                const uint32_t nw = msSsimSize[plane][scale + 1][0], nh = msSsimSize[plane][scale + 1][1];
                const uint32_t next[] = { sw, sh, scale ? 1u : 0u, stride, refFirst, disFirst, (uint32_t)bpc, refAt, disAt,
                                          msSsimScaleAt[plane][scale][0], msSsimScaleAt[plane][scale][1] };
                if (int error = env.builder.add(part.passes, wide ? kShader_ms_ssim_next_16 : kShader_ms_ssim_next_8,
                                            { ref, dis, &part.msSsimScales, &env.acc }, next, sizeof next,
                                            groups(nw, 16), groups(nh, 16)))
                    return error;
                part.passes.back().overlapNext = true;
            }
            part.passes.back().overlapNext = false;  // the turn's end: the next scale waits for this one
        }
    }
    if (int compiled = env.compile())  // the passes added here
        return compiled;
    this->planes = planes;
    return 0;
}

// A frame's MS-SSIM of a plane from its sums, as ms_ssim.c's ms_ssim_of: each
// scale's l, c and s the float of the mean, the score the product of their
// powers. Scales 0-3's l sums are 0 (the GPU leaves them out: their alpha is
// 0, and pow(x, 0) is 1 for every x, 0 included).
double ms_ssim_score(const uint64_t *sums, int plane, const uint32_t size[kMsSsimScales][2])
{
    static const float alphas[kMsSsimScales] = { 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.1333f };
    static const float betas[kMsSsimScales] = { 0.0448f, 0.2856f, 0.3001f, 0.2363f, 0.1333f };
    static const float gammas[kMsSsimScales] = { 0.0448f, 0.2856f, 0.3001f, 0.2363f, 0.1333f };
    double score = 1.0;
    for (int scale = 0; scale < kMsSsimScales; ++scale) {
        const uint64_t *terms = sums + kSlotMsSsim + (plane * kMsSsimScales + scale) * 3;
        const double places = (double)(size[scale][0] - 10) * (size[scale][1] - 10);
        float mean[3];
        for (int t = 0; t < 3; ++t)  // the sum of units of 2^-32, signed
            mean[t] = (float)((double)(int64_t)terms[t] * (1.0 / 4294967296.0) / places);
        // (in double, as C's pow there: C++'s pow of two floats is float's)
        score *= pow((double)mean[0], (double)alphas[scale]) * pow((double)mean[1], (double)betas[scale])
                 * pow((double)mean[2], (double)gammas[scale]);
    }
    return score;
}

} // namespace vv
