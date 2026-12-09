// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// CIEDE2000 and MS-SSIM on the GPU.
#include "context.h"

// CIEDE2000's pass (shaders/ciede.slang): a thread per 2x2 luma block, the
// pair's chroma copied into the slot's ciedeChroma by submit_v1, or by the
// decoders into the slot's staging (chroma_in_staging).
int vv_context::enable_ciede()
{
    if (!v1)
        return fail(-3, "CIEDE2000 is calculated in a VMAF v1 context only");
    if (frames || ciede)
        return fail(-3, "CIEDE2000 is started before the first frame");
    // Converted frames (the conversion writes SpEED's chroma only) and a
    // decoder's frames whose chroma is not where the pass reads it: the
    // caller scores those on the CPU.
    if (converting || (shared && !chroma_in_staging()))
        return fail(-4, "CIEDE2000 on the GPU takes these frames from host memory (vv_submit_v1)");
    if (int error = make_chroma_copies())
        return error;
    const uint32_t constants[] = { (uint32_t)w, (uint32_t)h, strideBytes / 4, ciedeW, ciedeH, ciedeStrideBytes / 4,
                                   (uint32_t)bpc, kSlotCiede, ciedePlaneBytes / 4 };
    const int shader = bpc > 8 ? kShader_ciede_16 : kShader_ciede_8;
    for (Slot &slot : slots) {
        // The luma where the other features read it: the slot's own (direct)
        // or the copies -- or, read by these passes alone, the slot's staging.
        const bool fromSlot = direct || luma_from_staging();
        const Bound ref = fromSlot ? slot_ref(slot) : Bound(&picRef);
        const Bound dis = fromSlot ? slot_dis(slot) : Bound(&picDis);
        if (int error = builder.add(slot.ciedePasses, shader, { ref, dis, chroma_planes(slot), &acc }, constants,
                                    sizeof constants, groups(ciedeW, 16), groups(ciedeH, 16)))
            return error;
    }
    if (int compiled = compile_pipelines())  // the passes added here
        return compiled;
    ciede = true;
    return 0;
}

int vv_context::make_chroma_copies()
{
    if (ciedeW)  // made already
        return 0;
    if (chroma_in_staging()) {  // the decoders' copies, w / 2 x h / 2 (even w and h)
        ciedeW = (uint32_t)w / 2;
        ciedeH = (uint32_t)h / 2;
        ciedeStrideBytes = sharedChromaStride;
        ciedePlaneBytes = sharedChromaSpacing;
        return 0;
    }
    const uint32_t chromaWidth = (uint32_t)(w + 1) / 2, chromaHeight = (uint32_t)(h + 1) / 2;
    const uint32_t stride = (chromaWidth * (bpc > 8 ? 2 : 1) + 3) & ~3u;
    for (Slot &slot : slots) {
        if (int error = gpu.create_buffer(slot.ciedeChroma, (VkDeviceSize)stride * chromaHeight * 4, Memory::upload))
            return error;
    }
    ciedeW = chromaWidth;
    ciedeH = chromaHeight;
    ciedeStrideBytes = stride;
    ciedePlaneBytes = stride * chromaHeight;
    return 0;
}

// ms_ssim.c's ms_ssim_size_fits: the 11-sample window fits in every scale
// (as there, the sides halved rounding down).
static bool ms_ssim_size_fits(uint32_t width, uint32_t height)
{
    for (int scale = 0; scale < kMsSsimScales; ++scale, width /= 2, height /= 2) {
        if (width < 11 || height < 11)
            return false;
    }
    return true;
}

// ssim_tools.c's ssim_default_constants (K1 0.01, K2 0.03, L 255), in float
static void ms_ssim_constants(float constants[3])
{
    const int L = 255;
    const float K1 = 0.01f, K2 = 0.03f;
    constants[0] = (K1 * L) * (K1 * L);
    constants[1] = (K2 * L) * (K2 * L);
    constants[2] = constants[1] / 2.0f;
}

// Each plane's five scales: an SSIM pass per scale and a pass making the
// next scale from it, both reading it, so they run side by side (overlapNext),
// as do the planes' passes of the same scale (each plane has its own part of
// msSsimScales): five turns of passes in MS-SSIM's chain.
int vv_context::enable_ms_ssim(int planes)
{
    if (!v1)
        return fail(-3, "MS-SSIM is calculated in a VMAF v1 context only");
    if (frames || msSsimPlanes)
        return fail(-3, "MS-SSIM is started once, before the first frame");
    if (planes != 1 && planes != 3)
        return fail(-3, "MS-SSIM takes the luma (1) or Y, Cb and Cr (3)");
    // The chroma as CIEDE2000's: from the planes vv_submit_v1 copies into the
    // slots, or the decoders into their staging. The luma also where a
    // decoder writes it into the shared slots: the passes then read it there
    // (direct, fromSlot below), as VMAF's do.
    if (converting || (shared && planes != 1 && !chroma_in_staging()))
        return fail(-4, "MS-SSIM on the GPU takes converted pictures and Cb and Cr from host memory (vv_submit_v1)");
    // The chroma planes as float_ms_ssim takes them: libvmaf's pictures' w / 2
    // x h / 2 (rounding down: an odd width's last column of ciedeChroma, which
    // holds (w + 1) / 2, is not read).
    const uint32_t chromaWidth = (uint32_t)w / 2, chromaHeight = (uint32_t)h / 2;
    if (!ms_ssim_size_fits((uint32_t)w, (uint32_t)h) || (planes == 3 && !ms_ssim_size_fits(chromaWidth, chromaHeight)))
        return fail(-3, "the pictures are too small for MS-SSIM's five scales");
    if (planes == 3) {
        if (int error = make_chroma_copies())
            return error;
    }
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
    for (Slot &slot : slots) {
        if (int error = gpu.create_buffer(slot.msSsimScales, (VkDeviceSize)floats * sizeof(float), Memory::device))
            return error;
        const bool fromSlot = direct || luma_from_staging();  // as CIEDE2000's
        for (int scale = 0; scale < kMsSsimScales; ++scale) {
            for (int plane = 0; plane < planes; ++plane) {
                // Scale 0: the luma where CIEDE2000 reads it, or the chroma
                // plane where CIEDE2000 reads it (chroma_planes: ref U, ref V,
                // dis U, dis V); then msSsimScales.
                Bound ref = fromSlot ? slot_ref(slot) : Bound(&picRef);
                Bound dis = fromSlot ? slot_dis(slot) : Bound(&picDis);
                uint32_t stride = strideBytes / 4, refFirst = 0, disFirst = 0;
                if (plane) {
                    ref = dis = chroma_planes(slot);
                    stride = ciedeStrideBytes / 4;
                    refFirst = (uint32_t)(plane - 1) * ciedePlaneBytes / 4;
                    disFirst = (uint32_t)(plane + 1) * ciedePlaneBytes / 4;
                }
                const uint32_t sw = msSsimSize[plane][scale][0], sh = msSsimSize[plane][scale][1];
                const uint32_t refAt = scale ? msSsimScaleAt[plane][scale - 1][0] : 0;
                const uint32_t disAt = scale ? msSsimScaleAt[plane][scale - 1][1] : 0;
                const uint32_t ssim[] = { sw, sh, scale ? 1u : 0u, stride, refFirst, disFirst, (uint32_t)bpc, refAt, disAt,
                                          (uint32_t)(kSlotMsSsim + (plane * kMsSsimScales + scale) * 3),
                                          constantBits[0], constantBits[1], constantBits[2] };
                if (int error = builder.add(slot.msSsimPasses, wide ? kShader_ms_ssim_16 : kShader_ms_ssim_8,
                                            { ref, dis, &slot.msSsimScales, &acc }, ssim, sizeof ssim,
                                            groups(sw - 10, 16), groups(sh - 10, 16)))
                    return error;
                slot.msSsimPasses.back().overlapNext = true;
                if (scale + 1 == kMsSsimScales)
                    continue;
                const uint32_t nw = msSsimSize[plane][scale + 1][0], nh = msSsimSize[plane][scale + 1][1];
                const uint32_t next[] = { sw, sh, scale ? 1u : 0u, stride, refFirst, disFirst, (uint32_t)bpc, refAt, disAt,
                                          msSsimScaleAt[plane][scale][0], msSsimScaleAt[plane][scale][1] };
                if (int error = builder.add(slot.msSsimPasses, wide ? kShader_ms_ssim_next_16 : kShader_ms_ssim_next_8,
                                            { ref, dis, &slot.msSsimScales, &acc }, next, sizeof next,
                                            groups(nw, 16), groups(nh, 16)))
                    return error;
                slot.msSsimPasses.back().overlapNext = true;
            }
            slot.msSsimPasses.back().overlapNext = false;  // the turn's end: the next scale waits for this one
        }
    }
    if (int compiled = compile_pipelines())  // the passes added here
        return compiled;
    msSsimPlanes = planes;
    return 0;
}

namespace vv {

// A frame's MS-SSIM of a plane from its sums, as ms_ssim.c's ms_ssim_of: each
// scale's l, c and s the float of the mean, the score the product of their
// powers.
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
