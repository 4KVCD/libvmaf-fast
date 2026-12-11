// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VMAF v0.6.1's and NEG's features: their passes and their scores.
#include "vmaf_features.h"

#include <algorithm>
#include <climits>

namespace vv {

// As libvmaf: write_scores() of integer_vif_cuda.c.
void vif_scores(const uint64_t *slots, int limit, double out[kScales])
{
    for (int scale = 0; scale < kScales; ++scale) {
        const int64_t *sums = (const int64_t *)&slots[kSlotVif + scale * kVifSums];
        const int64_t x = sums[0], num_x = sums[1], den_log = sums[2], num_non_log = sums[3],
                      den_non_log = sums[4], x2 = sums[5 + 2 * limit], num_log = sums[6 + 2 * limit];
        float num = num_log / 2048.0 + x2 + (den_non_log - ((num_non_log) / 16384.0) / (65025.0));
        float den = den_log / 2048.0 - (x + (num_x * 17)) + den_non_log;
        out[scale] = num / den;
    }
}

const dwt_model_params dwt_7_9_YCbCr_threshold[3] = {
    { 0.495f, 0.466f, 0.401f, { 1.501f, 1.0f, 0.534f, 1.0f } },
    { 1.633f, 0.353f, 0.209f, { 1.520f, 1.0f, 0.502f, 1.0f } },
    { 0.944f, 0.521f, 0.404f, { 1.868f, 1.0f, 0.516f, 1.0f } }
};

const float dwt_7_9_basis_function_amplitudes[6][4] = {
    { 0.62171, 0.67234, 0.72709, 0.67234 },
    { 0.34537, 0.41317, 0.49428, 0.41317 },
    { 0.18004, 0.22727, 0.28688, 0.22727 },
    { 0.091401, 0.11792, 0.15214, 0.11792 },
    { 0.045943, 0.059758, 0.077727, 0.059758 },
    { 0.023013, 0.030018, 0.039156, 0.030018 }
};

// As libvmaf: dwt_quant_step() of integer_adm_cuda.c.
float dwt_quant_step(const dwt_model_params *params, int lambda, int theta,
                     double adm_norm_view_dist, int adm_ref_display_height)
{
    float r = adm_norm_view_dist * adm_ref_display_height * M_PI / 180.0;
    float temp = log10(pow(2.0, lambda + 1) * params->f0 * params->g[theta] / r);
    float Q = 2.0 * params->a * pow(10.0, params->k * temp * temp) /
              dwt_7_9_basis_function_amplitudes[lambda][theta];
    return Q;
}

// As libvmaf: the i_rfactor table of integer_compute_adm_cuda(), for the
// default viewing distance and display height (the only ones VMAF's models
// use).
void adm_rfactors(uint32_t i_rfactor[12])
{
    const double pow2_32 = pow(2, 32);
    for (unsigned scale = 0; scale < 4; ++scale) {
        float factor1 = dwt_quant_step(&dwt_7_9_YCbCr_threshold[0], scale, 1, kAdmNormViewDist, kAdmRefDisplayHeight);
        float factor2 = dwt_quant_step(&dwt_7_9_YCbCr_threshold[0], scale, 2, kAdmNormViewDist, kAdmRefDisplayHeight);
        float rfactor[3] = { 1.0f / factor1, 1.0f / factor1, 1.0f / factor2 };
        if (scale == 0) {
            i_rfactor[0] = 36453;
            i_rfactor[1] = 36453;
            i_rfactor[2] = 49417;
        } else {
            i_rfactor[scale * 3] = (uint32_t)(rfactor[0] * pow2_32);
            i_rfactor[scale * 3 + 1] = (uint32_t)(rfactor[1] * pow2_32);
            i_rfactor[scale * 3 + 2] = (uint32_t)(rfactor[2] * pow2_32);
        }
    }
}

// As libvmaf: conclude_adm_cm() of integer_adm_cuda.c.
void conclude_adm_cm(const int64_t *accum, int h, int w, int scale, float *result)
{
    int left = w * ADM_BORDER_FACTOR - 0.5;
    int top = h * ADM_BORDER_FACTOR - 0.5;
    int right = w - left;
    int bottom = h - top;
    const uint32_t shift_inner_accum = (uint32_t)ceil(log2(h));

    const uint32_t shift_xcub[3] = { (uint32_t)ceil(log2(w) - 4), (uint32_t)ceil(log2(w) - 4),
                                     (uint32_t)ceil(log2(w) - 3) };
    int constant_offset[3] = { 52, 52, 57 };

    uint32_t shift_cub = (uint32_t)ceil(log2(w));
    float final_shift[3] = { powf(2, (45 - shift_cub - shift_inner_accum)),
                             powf(2, (39 - shift_cub - shift_inner_accum)),
                             powf(2, (36 - shift_cub - shift_inner_accum)) };
    float powf_add = powf((bottom - top) * (right - left) / 32.0f, 1.0f / 3.0f);

    float f_accum;
    *result = 0;
    for (int i = 0; i < 3; ++i) {
        if (scale == 0) {
            f_accum = (float)(accum[i] / pow(2, (constant_offset[i] - shift_xcub[i] - shift_inner_accum)));
        } else {
            f_accum = (float)(accum[i] / final_shift[scale - 1]);
        }
        *result += powf(f_accum, 1.0f / 3.0f) + powf_add;
    }
}

// As libvmaf: conclude_adm_csf_den() of integer_adm_cuda.c.
void conclude_adm_csf_den(const uint64_t *accum, int h, int w, int scale, float *result,
                          float adm_norm_view_dist, float adm_ref_display_height)
{
    const int left = w * ADM_BORDER_FACTOR - 0.5;
    const int top = h * ADM_BORDER_FACTOR - 0.5;
    const int right = w - left;
    const int bottom = h - top;
    const float factor1 = dwt_quant_step(&dwt_7_9_YCbCr_threshold[0], scale, 1, adm_norm_view_dist,
                                         adm_ref_display_height);
    const float factor2 = dwt_quant_step(&dwt_7_9_YCbCr_threshold[0], scale, 2, adm_norm_view_dist,
                                         adm_ref_display_height);
    const float rfactor[3] = { 1.0f / factor1, 1.0f / factor1, 1.0f / factor2 };
    const uint32_t accum_convert_float[4] = { 18, 32, 27, 23 };

    int32_t shift_accum;
    double shift_csf;
    if (scale == 0) {
        shift_accum = (int32_t)ceil(log2((bottom - top) * (right - left)) - 20);
        shift_accum = shift_accum > 0 ? shift_accum : 0;
        shift_csf = pow(2, (accum_convert_float[scale] - shift_accum));
    } else {
        shift_accum = (int32_t)ceil(log2(bottom - top));
        const uint32_t shift_cub = (uint32_t)ceil(log2(right - left));
        shift_csf = pow(2, (accum_convert_float[scale] - shift_accum - shift_cub));
    }
    const float powf_add = powf((bottom - top) * (right - left) / 32.0f, 1.0f / 3.0f);

    *result = 0;
    for (int i = 0; i < 3; ++i) {
        const double csf = (double)(accum[i] / shift_csf) * pow(rfactor[i], 3);
        *result += powf(csf, 1.0f / 3.0f) + powf_add;
    }
}

// As libvmaf: write_scores() of integer_adm_cuda.c.
double adm_score(const uint64_t *slots, int limit, unsigned w, unsigned h)
{
    double num = 0;
    double den = 0;
    const int64_t *adm_cm = (const int64_t *)&slots[kSlotCm + limit * kScales * 3];
    const uint64_t *adm_csf = &slots[kSlotCsfDen];
    float num_scale;
    float den_scale;
    for (unsigned scale = 0; scale < 4; ++scale) {
        w = (w + 1) / 2;
        h = (h + 1) / 2;
        conclude_adm_cm(&adm_cm[scale * 3], h, w, scale, &num_scale);
        conclude_adm_csf_den(&adm_csf[scale * 3], h, w, scale, &den_scale, kAdmNormViewDist,
                             kAdmRefDisplayHeight);
        num += num_scale;
        den += den_scale;
    }
    const double numden_limit = 1e-10 * (w * h) / (1920.0 * 1080.0);
    num = num < numden_limit ? 0 : num;
    den = den < numden_limit ? 0 : den;
    if (den == 0.0)
        return 1.0f;
    return num / den;
}

// As libvmaf: normalize_and_scale_sad() of integer_motion_cuda.c.
double normalize_and_scale_sad(uint64_t sad, unsigned w, unsigned h)
{
    return (float)(sad / 256.) / (w * h);
}

float float_from_bits(uint32_t bits)
{
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

// log_generate() of vif_statistics.cuh, (uint16_t)roundf(log2f(i) * 2048),
// as the GPU calculates it: CUDA's log2f() is the polynomial below (read from
// the kernel's PTX), which is not the host's log2f() to the last bit.
uint32_t cuda_log_generate(uint32_t i)
{
    const float value = (float)i;
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    const uint32_t exponent = (bits - 0x3F3504F3u) & 0xFF800000u;
    const float m = float_from_bits(bits - exponent);
    const float e = fmaf((float)(int32_t)exponent, float_from_bits(0x34000000u), 0.0f);
    const float f = m + -1.0f;
    float p = fmaf(f, float_from_bits(0x3DC6B27Fu), float_from_bits(0xBE2C7F30u));
    static const uint32_t coefficients[8] = { 0x3E2FCF2Au, 0xBE374E43u, 0x3E520BF4u, 0xBE763C8Bu,
                                              0x3E93BF99u, 0xBEB8AA49u, 0x3EF6384Au, 0xBF38AA3Bu };
    for (uint32_t coefficient : coefficients)
        p = fmaf(p, f, float_from_bits(coefficient));
    const float square = f * (f * p);
    const float log2 = e + fmaf(f, float_from_bits(0x3FB8AA3Bu), square);
    return (uint32_t)(log2 * 2048.0f + 0.5f) & 0xFFFFu;
}

void division_table(uint32_t *table, bool v1)
{
    const float div_Q_factor = 1073741824;  // 2^30
    for (int i = -32768; i < 32768; ++i)
        table[(size_t)(i + 32768)] = i == 0 ? 0 : v1 ? (uint32_t)(1073741824 / i)
                                                    : (uint32_t)(int32_t)(div_Q_factor / float(i));
}

// vif_fused.slang's tile rows (TH) at each scale: the build script's TH
// defines. Its tiles are 160 pixels wide.
const uint32_t kVifTileRows[4] = { 2, 2, 2, 2 };
// adm_dcm.slang's tile of contrast masking's positions (its TX x TY).
const int kDcmTile[2] = { 16, 8 };

namespace {

// Positions of a scale's bands, inclusive: rows top..bottom, columns left..right.
struct DwtBox {
    int top, bottom, left, right;
    void add(int t, int b, int l, int r)
    {
        top = std::min(top, t);
        bottom = std::max(bottom, b);
        left = std::min(left, l);
        right = std::max(right, r);
    }
};

// The positions of each scale's bands (h, v, d and a) that adm_dwt makes: those
// the scale's passes read (adm_csf_den's region; adm_decouple's, its region
// and two around it, which holds adm_dcm's and its masking's ring of one) and
// those the next scale's transform reads of its a (its row I from rows
// 2I - 1 .. 2I + 2, mirrored only at the band's edge; the same across). The
// rest of the bands is never read, so it is not made. From the last scale
// back, from the picture's size, with the regions as build() takes them.
void adm_dwt_boxes(int w, int h, DwtBox boxes[kScales])
{
    int bw[kScales], bh[kScales];
    for (int s = 0, W = w, H = h; s < kScales; ++s) {
        W = (W + 1) / 2;
        H = (H + 1) / 2;
        bw[s] = W;
        bh[s] = H;
    }
    for (int s = kScales - 1; s >= 0; --s) {
        const int BW = bw[s], BH = bh[s];
        DwtBox box = { INT_MAX, -1, INT_MAX, -1 };
        {   // adm_csf_den
            const int left = BW * (float)(ADM_BORDER_FACTOR) - 0.5f, top = BH * (float)(ADM_BORDER_FACTOR) - 0.5f;
            box.add(top, BH - top - 1, left, BW - left - 1);
        }
        {   // adm_decouple's region (adm_dcm's and its ring inside it)
            int left = BW * (float)(ADM_BORDER_FACTOR) - 0.5f - 1, top = BH * (float)(ADM_BORDER_FACTOR) - 0.5f - 1;
            int right = BW - left + 2, bottom = BH - top + 2;
            left = std::max(left, 0);
            top = std::max(top, 0);
            right = std::min(right, BW);
            bottom = std::min(bottom, BH);
            box.add(top, bottom - 1, left, right - 1);
        }
        if (s < kScales - 1) {  // the next scale's transform
            const DwtBox &next = boxes[s + 1];
            box.add(std::max(0, 2 * next.top - 1), std::min(BH - 1, 2 * next.bottom + 2),
                    std::max(0, 2 * next.left - 1), std::min(BW - 1, 2 * next.right + 2));
        }
        box.top = std::max(box.top, 0);
        box.left = std::max(box.left, 0) & ~1;  // (scale 0's a is paired from even columns)
        box.bottom = std::min(box.bottom, BH - 1);
        box.right = std::min(box.right, BW - 1);
        boxes[s] = box;
    }
}

} // namespace

int VmafFeatures::create_buffers(VulkanDevice &gpu, const Shared &s, int w, int h, uint32_t planeBytes, bool v1,
                                 bool direct, int skip)
{
    const VkDeviceSize pixels = (VkDeviceSize)w * h;
    const int w1 = (w + 1) / 2, h1 = (h + 1) / 2, w2 = (w1 + 1) / 2, h2 = (h1 + 1) / 2;
    const int rw1 = (w / 2 + 1) / 2, rh1 = (h / 2 + 1) / 2;
    const VkDeviceSize v0 = v1 ? 0 : 1, only1 = v1 ? 1 : 0;  // buffers one of the two uses hold 4 bytes in the other
    // VIF's vertical results: only the two-pass VIF writes them (vif_fused
    // keeps them in group memory) -- 166 MB at 4K.
    const VkDeviceSize twoPass = vifFused && !gpu.nativeDouble ? 0 : 1;
    // ADM's decoupled images: only the separate decouple and masking passes
    // write them -- adm_dcm keeps them in group memory (190 MB at 4K).
    const VkDeviceSize decoupled = admFused ? 0 : 1;
    // VMAF v1 without motion or ADM (flag bits 16 and 18): the previous
    // reference and ADM's band images are not made (at 4K 16-bit, 33 and
    // about 30 MB).
    const VkDeviceSize prevUsed = v1 && (skip & 1) ? 0 : 1, bandsUsed = v1 && (skip & 4) ? 0 : 1;
    Buffer *bandsRef = s.bandsRef, *bandsDis = s.bandsDis;
    struct { Buffer *buffer; VkDeviceSize bytes; } sized[] = {
        { s.picRef, direct ? 4 : planeBytes }, { s.picDis, direct ? 4 : planeBytes },
        // Motion's blur, 16-bit: two pixels a word.
        { &blur[0], (VkDeviceSize)(w + 1) / 2 * h * 4 * v0 + 4 }, { &blur[1], (VkDeviceSize)(w + 1) / 2 * h * 4 * v0 + 4 },
        { &vifTmp, pixels * 4 * kVifTmpWords * v0 * twoPass + 4 },
        // vif_fused keeps both pictures' samples in rdRef (a word each position).
        { &rdRef[0], (VkDeviceSize)w1 * h1 * 4 * v0 + 4 }, { &rdDis[0], (VkDeviceSize)w1 * h1 * 4 * v0 * twoPass + 4 },
        { &rdRef[1], (VkDeviceSize)rw1 * rh1 * 4 * v0 + 4 }, { &rdDis[1], (VkDeviceSize)rw1 * rh1 * 4 * v0 * twoPass + 4 },
        // VMAF v1's previous reference, unless read from its slot (direct).
        { s.picPrev, planeBytes * only1 * (direct ? 0 : 1) * prevUsed + 4 },
        { s.picPrev ? s.picPrev + 1 : nullptr, planeBytes * only1 * (direct ? 0 : 1) * prevUsed + 4 },
        { s.logTable, 16384 * 4 }, { s.divTable, 65536 * 4 },
        // VMAF v0.6.1's: scales 0 and 2 two words a position at scale 0, 1 and 3
        // three. VMAF v1's ADM (adm_fused.slang): scale 2's bands at [0], as
        // wide as they are, and scale 1's or 3's at [1], four words a position.
        // Both write only the positions their passes and the next scale read
        // (vmaf_v1_features.cpp's adm_spans, vmaf_features.cpp's
        // adm_dwt_boxes; small pictures: all): the rest holds what an earlier
        // scale or frame left, and nothing may read the bands whole.
        { &bandsRef[0], (v1 ? (VkDeviceSize)((w2 + 1) / 2) * ((h2 + 1) / 2) * 16 : (VkDeviceSize)w1 * h1 * 8) * bandsUsed + 4 },
        { &bandsDis[0], (v1 ? (VkDeviceSize)((w2 + 1) / 2) * ((h2 + 1) / 2) * 16 : (VkDeviceSize)w1 * h1 * 8) * bandsUsed + 4 },
        { &bandsRef[1], (VkDeviceSize)w2 * h2 * (v1 ? 16 : 12) * bandsUsed + 4 },
        { &bandsDis[1], (VkDeviceSize)w2 * h2 * (v1 ? 16 : 12) * bandsUsed + 4 },
        { &bandsARef[0], (VkDeviceSize)w1 * h1 * 4 * v0 + 4 }, { &bandsADis[0], (VkDeviceSize)w1 * h1 * 4 * v0 + 4 },
        { &bandsARef[1], (VkDeviceSize)w2 * h2 * 4 * v0 + 4 }, { &bandsADis[1], (VkDeviceSize)w2 * h2 * 4 * v0 + 4 },
        // VMAF v1 passes nothing between ADM's passes (adm_fused.slang).
        { &admR, (VkDeviceSize)w1 * h1 * 16 * v0 * decoupled + 4 },
        { &admA, (VkDeviceSize)w1 * h1 * 16 * v0 * decoupled + 4 },
        { &admF, (VkDeviceSize)w1 * h1 * 16 * v0 * decoupled + 4 }, { s.acc, s.accBytes },
        { &admRB, (VkDeviceSize)w1 * h1 * 16 * v0 * (admBoth ? 1 : 0) * decoupled + 4 },
        { &admAB, (VkDeviceSize)w1 * h1 * 16 * v0 * (admBoth ? 1 : 0) * decoupled + 4 },
        { &admFB, (VkDeviceSize)w1 * h1 * 16 * v0 * (admBoth ? 1 : 0) * decoupled + 4 },
        // Six 64-bit sums a row of contrast masking at each scale: at most its
        // band images' rows.
        { &admRows[0], (VkDeviceSize)h1 * 6 * 8 * (admFused ? 1 : 0) + 4 },
        { &admRows[1], (VkDeviceSize)h2 * 6 * 8 * (admFused ? 1 : 0) + 4 },
        { &admRows[2], (VkDeviceSize)((h2 + 1) / 2) * 6 * 8 * (admFused ? 1 : 0) + 4 },
        { &admRows[3], (VkDeviceSize)((h2 + 3) / 4) * 6 * 8 * (admFused ? 1 : 0) + 4 },
    };
    for (auto &entry : sized) {
        if (!entry.buffer)
            continue;
        if (int error = gpu.create_buffer(*entry.buffer, entry.bytes, Memory::device))
            return error;
    }
    return 0;
}

int VmafFeatures::clear(VulkanDevice &gpu, VkCommandBuffer cb, const Shared &s) const
{
    const DeviceApi &vk = gpu.vk;
    VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk.vkBeginCommandBuffer(cb, &begin);
    const Buffer *const cleared[] = { &blur[0], &blur[1], &vifTmp, &rdRef[0], &rdDis[0], &rdRef[1], &rdDis[1],
                                      &s.bandsRef[0], &s.bandsDis[0], &s.bandsRef[1], &s.bandsDis[1], &bandsARef[0],
                                      &bandsADis[0], &bandsARef[1], &bandsADis[1], &admR, &admA, &admF, &admRB,
                                      &admAB, &admFB, s.picPrev, s.picPrev ? s.picPrev + 1 : nullptr };
    for (const Buffer *buffer : cleared)
        if (buffer)
            vk.vkCmdFillBuffer(cb, buffer->buffer, 0, VK_WHOLE_SIZE, 0);
    vk.vkEndCommandBuffer(cb);
    return gpu.run_now(cb) == VK_SUCCESS ? 0 : fail(-1, "clearing the GPU buffers failed");
}

int VmafFeatures::build(const BuildEnv &env, Buffer &logTable, uint32_t slotBase)
{
    // What the passes are built from, by the names it had as the context's.
    const VulkanDevice &gpu = env.gpu;
    PassBuilder &builder = env.builder;
    const int w = env.w, h = env.h, bpc = env.bpc, skip = env.skip;
    Buffer &picRef = env.picRef, &picDis = env.picDis, &acc = env.acc, &divTable = env.divTable;
    Buffer *bandsRef = env.bandsRef, *bandsDis = env.bandsDis;
    std::vector<Pass> *motion = env.motion;
    std::vector<Pass> &scored = env.scored;
    const bool deep = bpc > 8;
    const int strideWords = (int)(env.strideBytes / 4);
    int error = 0;

    // Motion (integer_motion_cuda.c: calculate_motion_score).
    for (int parity = 0; parity < 2 && !error && !(skip & 1); ++parity) {
        const int32_t constants[] = { w, h, strideWords, bpc, 1 << (bpc - 1), (int32_t)(slotBase + kSlotSad) };
        const int shader = gpu.subgroupSums ? (deep ? kShader_motion_16w : kShader_motion_8w)
                                        : (deep ? kShader_motion_16 : kShader_motion_8);
        error = builder.add(motion[parity], shader,
                            { &picRef, &blur[parity], &blur[1 - parity], &acc }, constants, sizeof constants,
                            groups(w, 64), groups(h, 8));
    }

    // VIF (integer_vif_cuda.c: filter1d_8, filter1d_16).
    if (!(skip & 2)) {
        const uint64_t epsilon = 0x3EDB7CDFD9D7BDBBull;  // 65536 * 1.0e-10
        int sw = w, sh = h, sourceStride = strideWords;
        for (int scale = 0; scale < kScales && !error; ++scale) {
            if (scale > 0) {
                sw /= 2;
                sh /= 2;
            }
            uint32_t shiftVP = 16, addVP = 32768, shiftSq = 16, addSq = 32768;
            if (scale == 0) {
                shiftVP = (uint32_t)bpc;
                addVP = 1u << (bpc - 1);
                shiftSq = (uint32_t)(bpc - 8) * 2;
                addSq = bpc == 8 ? 0 : 1u << (shiftSq - 1);
            }
            // Scale s writes the next scale's images to pair s % 2.
            Buffer *inRef = scale == 0 ? &picRef : &rdRef[(scale - 1) % 2];
            Buffer *inDis = scale == 0 ? &picDis : &rdDis[(scale - 1) % 2];
            const int nextStride = (sw + 1) / 2;
            if (vifFused && !gpu.nativeDouble) {
                // Both passes in one, the vertical pass's results in group
                // memory (shaders/vif_fused.slang).
                const uint32_t fused[] = { (uint32_t)sw, (uint32_t)sh, (uint32_t)sourceStride,
                                           shiftVP, addVP, shiftSq, addSq, (uint32_t)nextStride,
                                           slotBase + kSlotVif + scale * kVifSums,
                                           (uint32_t)epsilon, (uint32_t)(epsilon >> 32) };
                // 16-bit samples read as such where the GPU can (samples16).
                const int shader = scale == 0 ? (!deep ? (gpu.samples8 ? kShader_vif_fused_0_8s : kShader_vif_fused_0_8)
                                                 : gpu.samples16 ? kShader_vif_fused_0_16s : kShader_vif_fused_0_16)
                                              : kShader_vif_fused_1 + (scale - 1);
                error = builder.add(scored, shader, { inRef, inDis, &rdRef[scale % 2], &rdDis[scale % 2], &acc, &logTable },
                                    fused, sizeof fused, groups(sw, 160), groups(sh, kVifTileRows[scale]));  // its TW x TH tiles
                sourceStride = nextStride;
                continue;
            }
            const uint32_t vertical[] = { (uint32_t)sw, (uint32_t)sh, (uint32_t)sourceStride,
                                          shiftVP, addVP, shiftSq, addSq };
            const int verticalShader = scale == 0 ? (deep ? kShader_vif_vert_0_16 : kShader_vif_vert_0_8)
                                                  : kShader_vif_vert_1 + (scale - 1);
            error = builder.add(scored, verticalShader, { inRef, inDis, &vifTmp }, vertical, sizeof vertical,
                                groups(sw, 16), groups(sh, 8));
            if (error)
                break;
            const uint32_t horizontal[] = { (uint32_t)sw, (uint32_t)sh, (uint32_t)nextStride,
                                            slotBase + kSlotVif + scale * kVifSums,
                                            (uint32_t)epsilon, (uint32_t)(epsilon >> 32) };
            const int horizontalShader = (gpu.nativeDouble ? kShader_vif_hori_native_0 : kShader_vif_hori_0) + scale;
            error = builder.add(scored, horizontalShader,
                                { &vifTmp, &rdRef[scale % 2], &rdDis[scale % 2], &acc, &logTable }, horizontal,
                                sizeof horizontal, groups(sw, 64), (uint32_t)sh);
            sourceStride = nextStride;
        }
    }

    // ADM (integer_adm_cuda.c: integer_compute_adm_cuda).
    uint32_t i_rfactor[12];
    adm_rfactors(i_rfactor);
    DwtBox dwtBoxes[kScales];
    adm_dwt_boxes(w, h, dwtBoxes);
    int inW = w, inH = h, inStride = strideWords;
    for (int scale = 0; scale < kScales && !error && !(skip & 4); ++scale) {
        const int set = scale % 2;
        Buffer *inRef = scale == 0 ? &picRef : &bandsARef[1 - set];
        Buffer *inDis = scale == 0 ? &picDis : &bandsADis[1 - set];
        const int bw = (inW + 1) / 2, bh = (inH + 1) / 2;
        const int bandStride = set == 0 ? (w + 1) / 2 : ((w + 1) / 2 + 1) / 2;
        const int outStride = (w + 1) / 2;  // of admR, admA, admF
        const int aStride0 = ((w + 1) / 2 + 1) & ~1;  // scale 0's a, two a word (adm_dwt)

        {   // dwt2_8_device / adm_dwt2_16_device / adm_dwt2_s123_combined_device
            static const int kV[4][2] = { { 0, 0 }, { 0, 0 }, { 16, 32768 }, { 16, 32768 } };
            static const int kH[4][2] = { { 16, 32768 }, { 15, 16384 }, { 16, 32768 }, { 15, 16384 } };
            const DwtBox &box = dwtBoxes[scale];  // the positions made (adm_dwt_boxes)
            const int32_t constants[] = { inW, inH, inStride, bandStride,
                                          scale == 0 ? bpc : kV[scale][0], scale == 0 ? 1 << (bpc - 1) : kV[scale][1],
                                          kH[scale][0], kH[scale][1], aStride0, box.left, box.top };
            // Scales 1-3: a shader each, with these shifts (kV, kH) built in. Scale 0
            // stores a as 16-bit values where the GPU can (samples16).
            const int shader = scale != 0 ? kShader_adm_dwt_1 + (scale - 1)
                               : gpu.samples16 ? (deep ? kShader_adm_dwt_0_16a : kShader_adm_dwt_0_8a)
                                           : (deep ? kShader_adm_dwt_0_16 : kShader_adm_dwt_0_8);
            error = builder.add(scored, shader, { inRef, inDis, &bandsRef[set], &bandsDis[set], &bandsARef[set],
                                                  &bandsADis[set] }, constants,
                                sizeof constants, groups(box.right - box.left + 1, 16),
                                groups(box.bottom - box.top + 1, 8));
            if (error)
                break;
        }
        {   // adm_csf_den_scale_device / adm_csf_den_s123_device
            int left = bw * (float)(ADM_BORDER_FACTOR) - 0.5f;
            int top = bh * (float)(ADM_BORDER_FACTOR) - 0.5f;
            int right = bw - left;
            int bottom = bh - top;
            uint32_t shiftSq = 0, addSq = 0, shiftCub = 0, addCub = 0, shiftAccum, addAccum;
            if (scale == 0) {
                const int32_t shift_area = (int32_t)ceil(log2((bottom - top) * (right - left)) - 20);
                shiftAccum = shift_area > 0 ? (uint32_t)shift_area : 0;
                addAccum = shiftAccum > 0 ? 1u << (shiftAccum - 1) : 0;
            } else {
                static const uint32_t shift_sq[3] = { 31, 30, 31 };
                shiftSq = shift_sq[scale - 1];
                addSq = 1u << shiftSq;
                shiftCub = (uint32_t)ceil_log2(right - left);
                addCub = shiftCub ? 1u << (shiftCub - 1) : 0;
                shiftAccum = (uint32_t)ceil_log2(bottom - top);
                addAccum = shiftAccum ? 1u << (shiftAccum - 1) : 0;
            }
            const uint32_t constants[] = { (uint32_t)top, (uint32_t)left, (uint32_t)right, (uint32_t)bandStride,
                                           shiftSq, addSq, shiftCub, addCub, shiftAccum, addAccum,
                                           slotBase + kSlotCsfDen + scale * 3 };
            error = builder.add(scored, scale == 0 ? kShader_adm_csf_den_0 : kShader_adm_csf_den,
                                { &bandsRef[set], &acc }, constants, sizeof constants,
                                groups(right - left, 1024), (uint32_t)(bottom - top));
            if (error)
                break;
            scored.back().pushed |= scale != 0;  // scales 1-3 share a pipeline
        }
        if (admFused) {  // adm_decouple and adm_cm below, in one pass, then the rows' rounding
            int left = bw * (float)(ADM_BORDER_FACTOR) - 0.5f;
            int top = bh * (float)(ADM_BORDER_FACTOR) - 0.5f;
            int right = bw - left;
            int bottom = bh - top;
            int start_col, end_col, start_row, end_row;
            if (scale == 0) {
                start_col = std::max(0, left);
                end_col = std::min(right, bw);
                start_row = std::max(0, top);
                end_row = std::min(bottom, bh);
            } else {
                start_col = (left > 1) ? left : ((left <= 0) ? 0 : 1);
                end_col = (right < (bw - 1)) ? right : ((right > (bw - 1)) ? bw : bw - 1);
                start_row = (top > 1) ? top : ((top <= 0) ? 0 : 1);
                end_row = (bottom < (bh - 1)) ? bottom : ((bottom > (bh - 1)) ? bh : bh - 1);
            }
            const int rows = std::max(0, end_row - start_row);
            // The gain limits (100, 1) and the shifts but shiftCub are adm_dcm's own.
            static const int fixed_shift[3] = { 4, 4, 3 };
            struct {
                int32_t w, h, inStride, startRow, endRow, startCol, endCol;
                uint32_t rfactor[3];
                int32_t shiftCub[3];
                uint32_t rowSlot;
            } constants = {};
            constants.w = bw;
            constants.h = bh;
            constants.inStride = bandStride;
            constants.startRow = start_row;
            constants.endRow = start_row + rows;
            constants.startCol = start_col;
            constants.endCol = std::max(start_col, end_col);
            for (int band = 0; band < 3; ++band) {
                constants.rfactor[band] = i_rfactor[scale * 3 + band];
                const double shift = scale == 0 ? ceil(log2((double)bw) - fixed_shift[band]) : ceil(log2((double)bw));
                constants.shiftCub[band] = shift > 0 ? (int32_t)shift : 0;
            }
            constants.rowSlot = 0;  // admRows[scale]'s first
            error = builder.add(scored, scale == 0 ? kShader_adm_dcm_0 : kShader_adm_dcm,
                                { &bandsRef[set], &bandsDis[set], &divTable, &admRows[scale] }, &constants, sizeof constants,
                                groups(constants.endCol - start_col, kDcmTile[0]), groups(rows, kDcmTile[1]));
            if (!error)
                scored.back().pushed |= scale != 0;  // scales 1-3 share a pipeline
            const uint32_t finish[] = { (uint32_t)rows, (uint32_t)ceil_log2(bh), 0,
                                        slotBase + kSlotCm + scale * 3, (uint32_t)(kScales * 3) };
            if (!error)
                error = builder.add(scored, kShader_adm_rows, { &admRows[scale], &acc }, finish, sizeof finish, 6, 1);
        }
        // The enhancement gain limit: 100 (VMAF), then 1 (VMAF NEG).
        for (int limit = 0; limit < 2 && !error && !admFused; ++limit) {
            {   // adm_decouple_device / adm_decouple_s123_device, adm_csf_device / i4_adm_csf_device
                int left = bw * (float)(ADM_BORDER_FACTOR) - 0.5f - 1;
                int top = bh * (float)(ADM_BORDER_FACTOR) - 0.5f - 1;
                int right = bw - left + 2;
                int bottom = bh - top + 2;
                if (left < 0) left = 0;
                if (right > bw) right = bw;
                if (top < 0) top = 0;
                if (bottom > bh) bottom = bh;
                const bool both = admBoth && !decoupleVariant;
                if (both && limit == 0) {
                    const uint32_t constants[] = { (uint32_t)top, (uint32_t)bottom, (uint32_t)left, (uint32_t)right,
                                                   (uint32_t)bandStride, (uint32_t)outStride, 100u, 1u,
                                                   i_rfactor[scale * 3], i_rfactor[scale * 3 + 1],
                                                   i_rfactor[scale * 3 + 2] };
                    error = builder.add(scored, scale == 0 ? kShader_adm_decouple_0_both : kShader_adm_decouple_both,
                                        { &bandsRef[set], &bandsDis[set], &admR, &admA, &admF, &divTable,
                                          &admRB, &admAB, &admFB },
                                        constants, sizeof constants, groups(right - left, 16), groups(bottom - top, 8));
                } else if (!both) {
                    const uint32_t constants[] = { (uint32_t)top, (uint32_t)bottom, (uint32_t)left, (uint32_t)right,
                                                   (uint32_t)bandStride, (uint32_t)outStride,
                                                   limit == 0 ? 100u : 1u,
                                                   i_rfactor[scale * 3], i_rfactor[scale * 3 + 1],
                                                   i_rfactor[scale * 3 + 2] };
                    const int decouple0 = decoupleVariant ? kShader_adm_decouple_0_v1 + decoupleVariant - 1
                                                          : kShader_adm_decouple_0;
                    error = builder.add(scored, scale == 0 ? decouple0 : kShader_adm_decouple,
                                        { &bandsRef[set], &bandsDis[set], &admR, &admA, &admF, &divTable }, constants,
                                        sizeof constants, groups(right - left, 16), groups(bottom - top, 8));
                }
                if (error)
                    break;
            }
            {   // adm_cm_device / i4_adm_cm_device
                int left = bw * (float)(ADM_BORDER_FACTOR) - 0.5f;
                int top = bh * (float)(ADM_BORDER_FACTOR) - 0.5f;
                int right = bw - left;
                int bottom = bh - top;
                int start_col, end_col, start_row, end_row;
                if (scale == 0) {
                    start_col = std::max(0, left);
                    end_col = std::min(right, bw);
                    start_row = std::max(0, top);
                    end_row = std::min(bottom, bh);
                } else {
                    start_col = (left > 1) ? left : ((left <= 0) ? 0 : 1);
                    end_col = (right < (bw - 1)) ? right : ((right > (bw - 1)) ? bw : bw - 1);
                    start_row = (top > 1) ? top : ((top <= 0) ? 0 : 1);
                    end_row = (bottom < (bh - 1)) ? bottom : ((bottom > (bh - 1)) ? bh : bh - 1);
                }
                struct {
                    int32_t w, h, startRow, startCol, endCol, stride;
                    uint32_t rfactor[3];
                    int32_t shiftSub[3], shiftSq[3], addSq[3], shiftCub[3], addCub[3];
                    int32_t shiftInner, addInner;
                    uint32_t slot;
                } constants = {};
                constants.w = bw;
                constants.h = bh;
                constants.startRow = start_row;
                constants.startCol = start_col;
                constants.endCol = end_col;
                constants.stride = outStride;
                static const int shift_sub[3] = { 10, 10, 12 }, fixed_shift[3] = { 4, 4, 3 };
                static const int shift_xsq[3] = { 29, 29, 30 };
                for (int band = 0; band < 3; ++band) {
                    constants.rfactor[band] = i_rfactor[scale * 3 + band];
                    constants.shiftSub[band] = scale == 0 ? shift_sub[band] : 0;
                    constants.shiftSq[band] = scale == 0 ? shift_xsq[band] : 30;
                    constants.addSq[band] = 1 << (constants.shiftSq[band] - 1);
                    const double shift = scale == 0 ? ceil(log2((double)bw) - fixed_shift[band]) : ceil(log2((double)bw));
                    constants.shiftCub[band] = shift > 0 ? (int32_t)shift : 0;
                    constants.addCub[band] = constants.shiftCub[band] ? 1 << (constants.shiftCub[band] - 1) : 0;
                }
                constants.shiftInner = ceil_log2(bh);
                constants.addInner = constants.shiftInner ? 1 << (constants.shiftInner - 1) : 0;
                constants.slot = slotBase + kSlotCm + limit * kScales * 3 + scale * 3;
                const bool fromB = admBoth && !decoupleVariant && limit == 1;
                error = builder.add(scored, scale == 0 ? kShader_adm_cm_0 : kShader_adm_cm,
                                    { fromB ? &admRB : &admR, fromB ? &admAB : &admA, fromB ? &admFB : &admF, &acc },
                                    &constants, sizeof constants, 1,
                                    (uint32_t)std::max(0, end_row - start_row));
            }
        }
        inW = bw;
        inH = bh;
        inStride = scale == 0 ? aStride0 : bandStride;
    }
    return error;
}

void VmafFeatures::score(const uint64_t *sums, unsigned w, unsigned h, VmafRecord &frame)
{
    for (int limit = 0; limit < 2; ++limit) {
        double vif[kScales];
        vif_scores(sums, limit, vif);
        for (int scale = 0; scale < kScales; ++scale)
            frame.vif[limit][scale] = (float)vif[scale];  // exact: each is a float quotient
        frame.adm[limit] = adm_score(sums, limit, w, h);
    }
}

template <typename Record>
int VmafFeatures::features(const Blocks<Record> &records, unsigned index, unsigned w, unsigned h, double *out)
{
    if (index >= records.size())
        return fail(-3, "no such frame");
    for (int i = 0; i < kFeatures; ++i)
        out[i] = 0.0;
    // As libvmaf (integer_motion_cuda.c): the first frame's motion is 0, and
    // motion2 is the lesser of a frame's motion and the next frame's.
    auto motion = [&](unsigned frame) {
        return frame == 0 ? 0.0 : normalize_and_scale_sad(records[frame].sad, w, h);
    };
    const double own = motion(index);
    out[kMotion] = own;
    if (index == 0) {
        out[kMotion2] = 0.0;
    } else if (index + 1 < records.size()) {
        const double next = motion(index + 1);
        out[kMotion2] = own < next ? own : next;
    } else {
        out[kMotion2] = own;
    }
    const VmafRecord &frame = records[index];
    if (!frame.scored)
        return 0;
    for (int scale = 0; scale < kScales; ++scale) {
        out[kVifScale0 + scale] = frame.vif[0][scale];
        out[kVifScale0Neg + scale] = frame.vif[1][scale];
    }
    out[kAdm2] = frame.adm[0];
    out[kAdm2Neg] = frame.adm[1];
    return 1;
}
template int VmafFeatures::features(const Blocks<FrameRecord> &, unsigned, unsigned, unsigned, double *);
template int VmafFeatures::features(const Blocks<VmafRecord> &, unsigned, unsigned, unsigned, double *);

} // namespace vv
