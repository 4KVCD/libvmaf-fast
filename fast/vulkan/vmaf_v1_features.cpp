// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VMAF v1's motion3 and ADM3: their passes and their scores.
#include "vmaf_v1_features.h"

#include <algorithm>
#include <climits>

#include "v1_host.h"
#include "vmaf_features.h"

namespace vv {
namespace {

// The contrast sensitivity factors of a scale ({h, v, d}) as libvmaf's CPU
// code takes them (adm_csf and the others of integer_adm.c): Watson97's
// (mode 0), or the Barten-Watson blends' tables (modes 2 and 3, libvmaf's
// own: v1_host.c). False when the options are ones it has no table for.
bool v1_rfactors(const V1Options &o, int scale, float rfactor[3])
{
    float factor1, factor2;
    if (o.csfMode == 2 || o.csfMode == 3) {
        if (v1_adm_blend_factors(o.csfMode, scale, o.viewDistance, o.displayHeight, &factor1, &factor2))
            return false;
    } else if (o.csfMode == 0) {
        factor1 = 1.0f / dwt_quant_step(&dwt_7_9_YCbCr_threshold[0], scale, 1, o.viewDistance, o.displayHeight);
        factor2 = 1.0f / dwt_quant_step(&dwt_7_9_YCbCr_threshold[0], scale, 2, o.viewDistance, o.displayHeight);
    } else {
        return false;
    }
    rfactor[0] = factor1;
    rfactor[1] = factor1;
    rfactor[2] = factor2;
    return true;
}

// A region of a scale's bands: rows [top, bottom), columns [left, right).
struct AdmBox {
    int top, bottom, left, right;
};

// What a scale's ADM sums, in its bands of bw x bh: adm_cm / i4_adm_cm's
// region (with a border of 0, in small pictures, also the first and last
// rows and columns, which they sum apart) and adm_csf_den's.
void adm_boxes(int bw, int bh, AdmBox &cm, AdmBox &den)
{
    const int left = bw * ADM_BORDER_FACTOR - 0.5;
    const int top = bh * ADM_BORDER_FACTOR - 0.5;
    const int right = bw - left;
    const int bottom = bh - top;
    den = { top, bottom, left, right };
    const int start_col = (left > 1) ? left : 1;
    const int end_col = (right < (bw - 1)) ? right : (bw - 1);
    const int start_row = (top > 1) ? top : 1;
    const int end_row = (bottom < (bh - 1)) ? bottom : (bh - 1);
    cm = { top <= 0 ? 0 : start_row, bottom > bh - 1 ? bh : end_row, left <= 0 ? 0 : start_col,
           right > bw - 1 ? bw : end_col };
}

// The rows and columns of each scale's bands adm_fused's pass goes over: those
// it sums, and those it transforms into the next scale's positions that scale
// reads (the next scale's row I from a's rows 2I - 1 .. 2I + 2, mirrored only
// at the band's edge, and the same across). A scale reads its bands (h, v, d,
// a) where it decouples for the masking (its region and a pixel around it),
// at the denominator's region, and at a's rows and columns for the scale after
// it; only those are kept right, the rest of the bands is never read for a
// value that is summed. From the last scale back, from the picture's size.
// A pass making the next scale starts on an even row and column (each
// workgroup's next rows I from 2I = its first row, its columns J from 2J =
// its first own column), and ends on an even row or the band's last (row I
// is made once row 2I + 2 is: an odd last row would lose one).
void adm_spans(int w, int h, bool skipScale0, AdmBox spans[kScales])
{
    int bw[kScales], bh[kScales];
    for (int s = 0, W = w, H = h; s < kScales; ++s) {
        W = (W + 1) / 2;
        H = (H + 1) / 2;
        bw[s] = W;
        bh[s] = H;
    }
    AdmBox need = {};  // the next scale's positions read, inclusive: rows top..bottom, columns left..right
    for (int s = kScales - 1; s >= 0; --s) {
        const int BW = bw[s], BH = bh[s];
        AdmBox span = { INT_MAX, 0, INT_MAX, 0 }, read = { INT_MAX, -1, INT_MAX, -1 };
        if (!(s == 0 && skipScale0)) {
            AdmBox cm, den;
            adm_boxes(BW, BH, cm, den);
            span = { std::min(cm.top, den.top), std::max(cm.bottom, den.bottom), std::min(cm.left, den.left),
                     std::max(cm.right, den.right) };
            read = { std::min(std::max(0, cm.top - 1), den.top), std::max(std::min(BH - 1, cm.bottom), den.bottom - 1),
                     std::min(std::max(0, cm.left - 1), den.left), std::max(std::min(BW - 1, cm.right), den.right - 1) };
        }
        if (s < kScales - 1) {
            span.top = std::min(span.top, 2 * need.top) & ~1;  // (even already from 32 pixels up, 2 * need the smaller; kept as a guard)
            span.bottom = std::max(span.bottom, std::min(BH, 2 * need.bottom + 2));
            if ((span.bottom & 1) && span.bottom != BH)
                ++span.bottom;
            span.left = std::min(span.left, 2 * need.left) & ~1;
            span.right = std::max(span.right, std::min(BW, 2 * need.right + 2));
            read = { std::min(read.top, std::max(0, 2 * need.top - 1)), std::max(read.bottom, std::min(BH - 1, 2 * need.bottom + 2)),
                     std::min(read.left, std::max(0, 2 * need.left - 1)), std::max(read.right, std::min(BW - 1, 2 * need.right + 2)) };
        }
        spans[s] = span;
        need = read;
    }
}

} // namespace

// VMAF v1's passes: motion and ADM as libvmaf's CPU code calculates them
// (integer_motion.c, integer_adm.c), which is what the shaders' V1 and
// ROWWISE variants follow where the CUDA kernels differ from it.
int VmafV1Features::build(const BuildEnv &env)
{
    // What the passes are built from, by the names it had as the context's.
    VulkanDevice &gpu = env.gpu;
    PassBuilder &builder = env.builder;
    std::vector<Slot> &slots = env.slots;
    const int w = env.w, h = env.h, bpc = env.bpc;
    const bool direct = env.direct, pictures = env.pictures;
    Buffer &picRef = env.picRef, &picDis = env.picDis, &acc = env.acc, &divTable = env.divTable;
    Buffer *bandsRef = env.bandsRef, *bandsDis = env.bandsDis;
    std::vector<Pass> *motion = env.motion;
    std::vector<Pass> &scored = env.scored;
    const bool deep = bpc > 8;
    const int strideWords = (int)(env.strideBytes / 4);
    int error = 0;

    // motion_score_pipeline_8 / _16: against the previous reference frame,
    // or the one before it (the five-frame window). Frame i's reference is
    // kept in picPrev[i % 2] once the frame is done.
    for (int parity = 0; parity < 2 && !error && !(env.skip & 1); ++parity) {
        int32_t constants[kPushBytes / 4] = { w, h, strideWords, bpc, 1 << (bpc - 1), kSlotSad };
        Buffer *previous = &picPrev[options.fiveFrameWindow ? parity : 1 - parity];
        if (pictures) {  // the two pictures' textures, each frame
            error = builder.add(motion[parity], deep ? kShader_motion_v1_16_img : kShader_motion_v1_8_img,
                                { kPictureBinding, kPictureBinding, &acc }, constants, kPushBytes, groups(w, 64),
                                groups(h, 16));
            if (!error)
                error = builder.per_slot(motion[parity], slots, [&](Slot &) {
                    return std::vector<Bound>{ kPictureBinding, kPictureBinding, Bound(&acc) };
                });
            if (!error)
                motion[parity].back().pictureRole = kPictureMotion;
            continue;
        }
        error = builder.add(motion[parity], deep ? kShader_motion_v1_16 : kShader_motion_v1_8,
                            { &picRef, previous, &acc }, constants, 6 * 4, groups(w, 64), groups(h, 16));
        if (!error && direct)  // the frame before's (or the one before it) reference where it is: its slot
            error = builder.per_slot(motion[parity], slots, [&](Slot &slot) {
                const size_t count = slots.size(), lag = motion_lag();
                Slot &before = slots[((size_t)(&slot - slots.data()) + count - lag) % count];
                return std::vector<Bound>{ env.slot_ref(slot), env.slot_ref(before), Bound(&acc) };
            });
    }

    if (env.skip & 4)  // no ADM (vv_create's flag bit 18: a context for CIEDE2000 or CAMBI alone)
        return error;
    const float cos_1deg_sq = cos(1.0 * M_PI / 180.0) * cos(1.0 * M_PI / 180.0);
    uint32_t cosBits;
    memcpy(&cosBits, &cos_1deg_sq, sizeof cosBits);
    const uint32_t cosMantissa = (cosBits & 0x7FFFFFu) | 0x800000u;  // cos_1deg_sq = mantissa * 2^-24

    std::vector<int32_t> admParamValues((size_t)kScales * kAdmParams, 0);
    if (int created = gpu.create_buffer(admParams, admParamValues.size() * sizeof(int32_t), Memory::device))
        return created;
    {   // scale 0's rows and workgroups across, the most of any scale
        const VkDeviceSize rows = (VkDeviceSize)(h + 1) / 2, across = (VkDeviceSize)groups((w + 1) / 2, kAdmOwnColumns);
        if (int created = gpu.create_buffer(admPartial, rows * across * 9 * 8, Memory::device))
            return created;
    }
    AdmBox spans[kScales];
    adm_spans(w, h, options.skipScale0, spans);
    int inW = w, inH = h, inStride = strideWords;
    for (int scale = 0; scale < kScales && !error; ++scale) {
        const int set = scale % 2;
        Buffer *inRef = scale == 0 ? &picRef : &bandsRef[1 - set];
        Buffer *inDis = scale == 0 ? &picDis : &bandsDis[1 - set];
        const int bw = (inW + 1) / 2, bh = (inH + 1) / 2;
        // (set 0 holds scale 2's bands only: rows of its width, not scale 0's)
        const int bandStride = set == 0 ? (((w + 1) / 2 + 1) / 2 + 1) / 2 : ((w + 1) / 2 + 1) / 2;
        const int outStride = (w + 1) / 2;
        if (!v1_rfactors(options, scale, rfactors[scale]))
            return fail(-3, "VMAF v1: no contrast sensitivity table for this viewing distance and display height");
        const float *rfactor = rfactors[scale];
        uint32_t i_rfactor[3];
        if (scale == 0) {
            if (fabs(options.viewDistance * options.displayHeight - kAdmNormViewDist * kAdmRefDisplayHeight) < 1.0e-8 &&
                options.csfMode == 0) {
                i_rfactor[0] = 36453;
                i_rfactor[1] = 36453;
                i_rfactor[2] = 49417;
            } else {
                const double pow2_21 = pow(2, 21);
                const double pow2_23 = pow(2, 23);
                i_rfactor[0] = (uint16_t)(rfactor[0] * pow2_21);
                i_rfactor[1] = (uint16_t)(rfactor[1] * pow2_21);
                i_rfactor[2] = (uint16_t)(rfactor[2] * pow2_23);
            }
        } else {
            const double pow2_32 = pow(2, 32);
            for (int band = 0; band < 3; ++band)
                i_rfactor[band] = (uint32_t)(rfactor[band] * pow2_32);
        }

        static const int kV[4][2] = { { 0, 0 }, { 0, 0 }, { 16, 32768 }, { 16, 32768 } };
        static const int kH[4][2] = { { 16, 32768 }, { 15, 16384 }, { 16, 32768 }, { 15, 16384 } };
        // adm_csf_den, adm_decouple, adm_csf and adm_cm of both images in
        // one pass (shaders/adm_fused.slang), its parameters in admParams.
        int32_t *p = &admParamValues[(size_t)scale * kAdmParams];
        AdmBox cm, den;
        adm_boxes(bw, bh, cm, den);
        {   // adm_csf_den_scale / adm_csf_den_s123
            const int left = den.left, top = den.top, right = den.right, bottom = den.bottom;
            uint32_t shiftSq = 0, addSq = 0, shiftCub = 0, addCub = 0, shiftAccum, addAccum;
            if (scale == 0) {
                int32_t shift_accum = (int32_t)ceil(log2((bottom - top) * (right - left)) - 20);
                shift_accum = shift_accum > 0 ? shift_accum : 0;
                shiftAccum = (uint32_t)shift_accum;
                addAccum = shift_accum > 0 ? (1u << (shift_accum - 1)) : 0;
            } else {
                static const uint32_t shift_sq[3] = { 31, 30, 31 };
                shiftSq = shift_sq[scale - 1];
                addSq = 1u << shiftSq;
                shiftCub = (uint32_t)ceil(log2(right - left));
                addCub = (uint32_t)pow(2, ((double)shiftCub - 1));
                shiftAccum = (uint32_t)ceil(log2(bottom - top));
                addAccum = (uint32_t)pow(2, ((double)shiftAccum - 1));
            }
            p[12] = top;
            p[13] = bottom;
            p[14] = left;
            p[15] = right;
            p[33] = (int32_t)shiftSq;
            p[34] = (int32_t)addSq;
            p[35] = (int32_t)shiftCub;
            p[36] = (int32_t)addCub;
            p[37] = (int32_t)shiftAccum;
            p[38] = (int32_t)addAccum;
            p[41] = kSlotCsfDen + scale * 3;
        }
        {   // adm_cm / i4_adm_cm: the restored image masked by the additive one,
            // then (the additive impairment measure) the additive image masked
            // by the restored one. (adm_decouple's region is this one and a
            // pixel around it.)
            p[0] = bw;
            p[1] = bh;
            p[2] = bandStride;
            p[3] = 1;  // adm_enhn_gain_limit
            for (int band = 0; band < 3; ++band)
                p[4 + band] = (int32_t)i_rfactor[band];
            p[7] = (int32_t)cosMantissa;
            // The region adm_cm / i4_adm_cm sum: with a border of 0 (small
            // pictures), also the first and last rows and columns, which they
            // sum apart (each of the two rows rounded as one).
            p[8] = cm.top;
            p[9] = cm.bottom;
            p[10] = cm.left;
            p[11] = cm.right;
            static const int shift_sub[3] = { 10, 10, 12 }, fixed_shift[3] = { 4, 4, 3 };
            static const int shift_xsq[3] = { 29, 29, 30 };
            for (int band = 0; band < 3; ++band) {
                p[16 + band] = scale == 0 ? shift_sub[band] : 0;
                p[19 + band] = scale == 0 ? shift_xsq[band] : 30;
                p[22 + band] = 1 << (p[19 + band] - 1);
                const uint32_t shift = scale == 0 ? (uint32_t)ceil(log2(bw) - fixed_shift[band])
                                                  : (uint32_t)ceil(log2(bw));
                p[25 + band] = (int32_t)shift;
                p[28 + band] = (int32_t)(uint32_t)pow(2, ((double)shift - 1));
            }
            const uint32_t shift_inner_accum = (uint32_t)ceil(log2(bh));
            p[31] = (int32_t)shift_inner_accum;
            p[32] = (int32_t)(uint32_t)pow(2, ((double)shift_inner_accum - 1));
            p[39] = kSlotCm + scale * 3;
            p[40] = kSlotCm + kScales * 3 + scale * 3;
            p[42] = spans[scale].top;  // the rows and columns the pass goes over (adm_spans)
            p[43] = spans[scale].bottom;
            p[56] = spans[scale].left;
        }
        if (scale < kScales - 1) {  // the next scale's transform of the band image's a
            p[51] = set == 1 ? (((w + 1) / 2 + 1) / 2 + 1) / 2 : ((w + 1) / 2 + 1) / 2;  // the next scale's bands' stride
            p[52] = kV[scale + 1][0];
            p[53] = kV[scale + 1][1];
            p[54] = kH[scale + 1][0];
            p[55] = kH[scale + 1][1];
        }
        if (scale == 0) {  // the transform from the pictures
            p[44] = inW;
            p[45] = inH;
            p[46] = inStride;
            p[47] = bpc;
            p[48] = 1 << (bpc - 1);
            p[49] = kH[0][0];
            p[50] = kH[0][1];

        }
        {   // SLIDE: workgroups of kAdmOwnColumns columns down bands of
            // kAdmBandRows rows, each row's sums per workgroup into admPartial;
            // then ROWSUM adds and rounds each row's.
            const bool next = scale < kScales - 1;
            const int colStart = spans[scale].left, colEnd = spans[scale].right;
            const int rows = std::max(0, p[43] - p[42]);
            const uint32_t chunks = groups(std::max(0, colEnd - colStart), kAdmOwnColumns);
            const uint32_t constants[] = { (uint32_t)(scale * kAdmParams), chunks };
            // adm_skip_scale0: scale 0 only transformed for scale 1, nothing summed (no ROWSUM).
            const bool skip = scale == 0 && options.skipScale0;
            if (scale == 0 && pictures) {
                uint32_t pushed[kPushBytes / 4] = { constants[0], constants[1] };
                const int shader = skip ? (deep ? kShader_adm_fused_0_16_img_skip : kShader_adm_fused_0_8_img_skip)
                                        : (deep ? kShader_adm_fused_0_16_img : kShader_adm_fused_0_8_img);
                error = builder.add(scored, shader,
                                    { kPictureBinding, kPictureBinding, &divTable, &admParams, &acc, &bandsRef[1],
                                      &bandsDis[1], &admPartial },
                                    pushed, kPushBytes, chunks, groups(rows, kAdmBandRows));
                if (!error)
                    error = builder.per_slot(scored, slots, [&](Slot &) {
                        return std::vector<Bound>{ kPictureBinding, kPictureBinding, Bound(&divTable),
                                                   Bound(&admParams), Bound(&acc), Bound(&bandsRef[1]),
                                                   Bound(&bandsDis[1]), Bound(&admPartial) };
                    });
                if (!error)
                    scored.back().pictureRole = kPictureAdm;
            } else if (scale == 0) {
                const int shader = skip ? (deep ? kShader_adm_fused_0_16_skip : kShader_adm_fused_0_8_skip)
                                        : (deep ? kShader_adm_fused_0_16 : kShader_adm_fused_0_8);
                error = builder.add(scored, shader,
                                    { inRef, inDis, &divTable, &admParams, &acc, &bandsRef[1], &bandsDis[1],
                                      &admPartial },
                                    constants, sizeof constants, chunks, groups(rows, kAdmBandRows));
                if (!error && direct)
                    error = builder.per_slot(scored, slots, [&](Slot &slot) {
                        return std::vector<Bound>{ env.slot_ref(slot), env.slot_dis(slot), Bound(&divTable), Bound(&admParams),
                                                   Bound(&acc), Bound(&bandsRef[1]), Bound(&bandsDis[1]),
                                                   Bound(&admPartial) };
                    });
            } else {
                error = next ? builder.add(scored, kShader_adm_fused_next, { &bandsRef[set], &bandsDis[set], &divTable,
                                           &admParams, &acc, &admPartial, &bandsRef[1 - set], &bandsDis[1 - set] },
                                           constants, sizeof constants, chunks, groups(rows, kAdmBandRowsSmall))
                             : builder.add(scored, kShader_adm_fused, { &bandsRef[set], &bandsDis[set], &divTable, &admParams,
                                           &acc, &admPartial }, constants, sizeof constants, chunks,
                                           groups(rows, kAdmBandRowsSmall));
            }
            if (!error && !skip)
                error = builder.add(scored, kShader_adm_rowsum, { &bandsRef[set], &bandsDis[set], &divTable, &admParams, &acc,
                                    &admPartial }, constants, sizeof constants, groups(rows * 9, 256), 1);
        }
        inW = bw;
        inH = bh;
        inStride = bandStride;
    }
    if (!error)
        error = env.upload(admParams, admParamValues.data(), admParamValues.size() * sizeof(int32_t));
    return error;
}

// As libvmaf's CPU code (integer_adm.c): a scale's numerator from adm_cm /
// i4_adm_cm's sums, with the noise weight the caller gives (0 for the
// additive impairment measure).
float v1_cm(const int64_t *accum, int w, int h, int scale, double adm_noise_weight)
{
    const int left = w * ADM_BORDER_FACTOR - 0.5;
    const int top = h * ADM_BORDER_FACTOR - 0.5;
    const int right = w - left;
    const int bottom = h - top;
    const uint32_t shift_inner_accum = (uint32_t)ceil(log2(h));
    float f_accum[3];
    if (scale == 0) {
        const uint32_t shift_xhcub = (uint32_t)ceil(log2(w) - 4);
        const uint32_t shift_xdcub = (uint32_t)ceil(log2(w) - 3);
        f_accum[0] = (float)(accum[0] / pow(2, (52 - shift_xhcub - shift_inner_accum)));
        f_accum[1] = (float)(accum[1] / pow(2, (52 - shift_xhcub - shift_inner_accum)));
        f_accum[2] = (float)(accum[2] / pow(2, (57 - shift_xdcub - shift_inner_accum)));
    } else {
        const uint32_t shift_cub = (uint32_t)ceil(log2(w));
        float final_shift[3] = { (float)pow(2, (45 - shift_cub - shift_inner_accum)),
                                 (float)pow(2, (39 - shift_cub - shift_inner_accum)),
                                 (float)pow(2, (36 - shift_cub - shift_inner_accum)) };
        for (int i = 0; i < 3; ++i)
            f_accum[i] = (float)(accum[i] / final_shift[scale - 1]);
    }
    float num_scale_h = powf(f_accum[0], 1.0f / 3.0f) + powf((bottom - top) * (right - left) * adm_noise_weight, 1.0f / 3.0f);
    float num_scale_v = powf(f_accum[1], 1.0f / 3.0f) + powf((bottom - top) * (right - left) * adm_noise_weight, 1.0f / 3.0f);
    float num_scale_d = powf(f_accum[2], 1.0f / 3.0f) + powf((bottom - top) * (right - left) * adm_noise_weight, 1.0f / 3.0f);
    return (num_scale_h + num_scale_v + num_scale_d);
}

// As libvmaf's CPU code: adm_csf_den_scale / adm_csf_den_s123's conclusion.
float v1_csf_den(const uint64_t *accum, int w, int h, int scale, const float rfactor[3], double adm_noise_weight)
{
    const int left = w * ADM_BORDER_FACTOR - 0.5;
    const int top = h * ADM_BORDER_FACTOR - 0.5;
    const int right = w - left;
    const int bottom = h - top;
    double shift_csf;
    if (scale == 0) {
        int32_t shift_accum = (int32_t)ceil(log2((bottom - top) * (right - left)) - 20);
        shift_accum = shift_accum > 0 ? shift_accum : 0;
        shift_csf = pow(2, (18 - shift_accum));
    } else {
        const uint32_t accum_convert_float[3] = { 32, 27, 23 };
        uint32_t shift_cub = (uint32_t)ceil(log2(right - left));
        uint32_t shift_accum = (uint32_t)ceil(log2(bottom - top));
        shift_csf = pow(2, (accum_convert_float[scale - 1] - shift_accum - shift_cub));
    }
    double csf_h = (double)(accum[0] / shift_csf) * pow(rfactor[0], 3);
    double csf_v = (double)(accum[1] / shift_csf) * pow(rfactor[1], 3);
    double csf_d = (double)(accum[2] / shift_csf) * pow(rfactor[2], 3);
    float powf_add = powf((bottom - top) * (right - left) * adm_noise_weight, 1.0f / 3.0f);
    float den_scale_h = powf(csf_h, 1.0f / 3.0f) + powf_add;
    float den_scale_v = powf(csf_v, 1.0f / 3.0f) + powf_add;
    float den_scale_d = powf(csf_d, 1.0f / 3.0f) + powf_add;
    return (den_scale_h + den_scale_v + den_scale_d);
}

// As libvmaf's CPU code: integer_compute_adm's sums and extract()'s ADM3.
// out: adm3, aim, adm2.
void VmafV1Features::adm(const uint64_t *slots, int w, int h, double out[3]) const
{
    const V1Options &o = options;
    const double numden_limit = 1e-10 * (w * h) / (1920.0 * 1080.0);
    double num = 0, den = 0, aim_num = 0;
    for (int scale = 0; scale < 4; ++scale) {
        w = (w + 1) / 2;
        h = (h + 1) / 2;
        const int64_t *cm = (const int64_t *)&slots[kSlotCm + scale * 3];
        const int64_t *aim = (const int64_t *)&slots[kSlotCm + kScales * 3 + scale * 3];
        float den_scale, num_scale, aim_num_scale;
        if (scale == 0 && o.skipScale0) {  // as libvmaf: no measure at scale 0, a denominator above 0
            den_scale = 1e-10f;
            num_scale = 0.0f;
            aim_num_scale = 0.0f;
        } else {
            den_scale = v1_csf_den(&slots[kSlotCsfDen + scale * 3], w, h, scale, rfactors[scale],
                                   o.noiseWeight);
            num_scale = v1_cm(cm, w, h, scale, o.noiseWeight);
            aim_num_scale = v1_cm(aim, w, h, scale, 0.0);
        }
        num += num_scale;
        den += den_scale;
        aim_num += aim_num_scale;
    }
    num = num < numden_limit ? 0 : num;
    den = den < numden_limit ? 0 : den;
    double score, score_aim = 0;
    if (den == 0.0) {
        score = 1.0f;
    } else {
        score_aim = aim_num / den;
        score = num / den;
    }
    const double adm3 = score * o.dlmWeight + (1 - score_aim) * (1 - o.dlmWeight);
    out[0] = adm3 > o.minValue ? adm3 : o.minValue;
    out[1] = score_aim;
    out[2] = score;
}

// As libvmaf's flush() of integer_motion.c: motion2 and motion3 from all the frames' SAD scores.
int VmafV1Features::features(const Blocks<FrameRecord> &records, unsigned w, unsigned h, double *out,
                             unsigned frames) const
{
    const size_t count = records.size();
    const V1Options &o = options;
    const unsigned n = (unsigned)std::min<size_t>(frames, count);
    const unsigned min_idx = o.fiveFrameWindow ? 2 : 1, stride = o.fiveFrameWindow ? 2 : 1;
    std::vector<double> sad(count);
    for (size_t i = 0; i < count; ++i) {
        double score = 0.;
        if (i >= min_idx) {
            const double scaled = (double)records[i].sad / 256. / (w * h) * 1.0;  // motion_fps_weight
            score = scaled < o.motionMax ? scaled : o.motionMax;
        }
        sad[i] = score;
    }
    // motion_blend() with the default blend factor 1: the score itself.
    double stamp_value = 0.;
    if (count > min_idx)
        stamp_value = sad[min_idx] < o.motionMax ? sad[min_idx] : o.motionMax;
    double prev_processed = 0.;
    for (size_t i = 0; i < count; ++i) {
        double motion2;
        if (i < min_idx) {
            motion2 = 0.;
        } else {
            const int lo_idx = (int)i - (int)(stride - 1);
            const size_t hi_idx = i + 1;
            if (hi_idx >= count) {
                motion2 = sad[i];
            } else if (lo_idx >= (int)min_idx) {
                motion2 = sad[(size_t)lo_idx] < sad[hi_idx] ? sad[(size_t)lo_idx] : sad[hi_idx];
            } else {
                motion2 = sad[hi_idx];
            }
        }
        double motion3;
        if (i < min_idx) {
            motion3 = stamp_value;
            prev_processed = stamp_value;
        } else {
            const double processed = motion2 < o.motionMax ? motion2 : o.motionMax;
            motion3 = o.movingAverage ? (processed + prev_processed) / 2.0 : processed;
            prev_processed = processed;
        }
        if (i < n) {
            double *row = out + i * 6;
            row[0] = row[1] = row[2] = 0.0;
            if (records[i].scored)
                memcpy(row, records[i].v1Adm, sizeof records[i].v1Adm);
            row[3] = motion3;
            row[4] = motion2;
            row[5] = sad[i];
        }
    }
    return (int)count;
}

} // namespace vv
