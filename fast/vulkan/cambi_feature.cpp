// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VMAF v1's CAMBI on the GPU.
#include "cambi_feature.h"

#include "cambi_lut.h"

namespace vv {

// FRONT_LANES' and CVALUES_LANES' tiles: a column a lane, and the picture's rows
// a workgroup of FRONT_LANES goes down (a multiple of its STEP).
constexpr int kLanes = 32, kLanesFrontRows = 64;

// CAMBI's passes (scored frames only), from the distorted
// luma (picDis): the steps of cambi_score, one shader stage each
// (shaders/cambi.slang), and spatial_pooling's top k found by a radix
// select over the c-values' bits, three levels of 12, 12 and 8 bits.
int CambiFeature::enable(const BuildEnv &env, const double *values)
{
    // What the passes are built from, by the names it had as the context's.
    VulkanDevice &gpu = env.gpu;
    PassBuilder &builder = env.builder;
    std::vector<Slot> &slots = env.slots;
    const int w = env.w, h = env.h, bpc = env.bpc;
    const uint32_t strideBytes = env.strideBytes;
    const bool direct = env.direct, pictures = env.pictures;
    Buffer &picDis = env.picDis, &acc = env.acc;
    V1CambiOptions &o = cambiOptions;
    o.high_res_speedup = (int)values[0];
    o.vis_lum_threshold = values[1];
    o.max_val = values[2];
    o.topk = values[3];
    o.window_size = (int)values[4];
    o.tvi_threshold = values[5];
    o.max_log_contrast = (int)values[6];
    o.eotf = (int)values[7];
    cambiPoolOnCpu = ((int)values[8] & 1) != 0;
    cambiBruteForce = ((int)values[8] & 2) != 0;
    if (int error = v1_cambi_constants(&o, (unsigned)w, (unsigned)h, &cambiConst))
        return fail(error, "CAMBI: cambi.c's init refuses this picture or these options");
    const V1CambiConstants &c = cambiConst;
    if (c.num_diffs != 4)
        return fail(-4, "CAMBI: only max_log_contrast 2 (4 contrasts) is calculated on the GPU");
    if (c.window_size * c.window_size >= CAMBI_RECIPROCAL_LUT_SIZE)
        return fail(-3, "CAMBI: the window is larger than the reciprocal table");

    const int histWords = V1_CAMBI_SCALES * 3 * 4096;
    struct { Buffer *buffer; VkDeviceSize bytes; } sized[] = {
        { &cambiReciprocal, sizeof kCambiReciprocal }, { &cambiHist, (VkDeviceSize)histWords * 4 },
        { &cambiState, 36 * 4 },  // shaders/cambi.slang's state (STATE_*)
    };
    for (auto &entry : sized) {
        if (int error = gpu.create_buffer(*entry.buffer, entry.bytes, Memory::device))
            return error;
    }
    for (int scale = 0; scale < V1_CAMBI_SCALES; ++scale) {
        const VkDeviceSize n = (VkDeviceSize)c.scale_w[scale] * c.scale_h[scale];
        // (two pixels a word, its rows on a multiple of 4 pixels: shaders/cambi.slang's filtered_stride)
        const VkDeviceSize filtered = (((VkDeviceSize)c.scale_w[scale] + 3) & ~(VkDeviceSize)3) * c.scale_h[scale];
        if (int error = gpu.create_buffer(cambiFiltered[scale], filtered * 2, Memory::device))
            return error;
        if (int error = gpu.create_buffer(cambiC[scale], n * 4, Memory::device))
            return error;
    }
    if (int error = env.upload(cambiReciprocal, kCambiReciprocal, sizeof kCambiReciprocal))
        return error;
    {   // the bins start at 0 (SELECT puts a level's back to 0 for the next frame)
        const std::vector<uint32_t> zeros((size_t)histWords, 0u);
        if (int error = env.upload(cambiHist, zeros.data(), zeros.size() * 4))
            return error;
    }
    {   // the radix select's state starts at 0 (shaders/cambi.slang's: per scale the prefix
        // and k's rest, the zeros, STATE_INEXACT, STATE_DONE; SELECT leaves them ready for the next frame)
        const uint32_t zeros[36] = {};
        if (int error = env.upload(cambiState, zeros, sizeof zeros))
            return error;
    }
    if (int error = gpu.create_buffer(cambiArgs, V1_CAMBI_SCALES * 3 * 4, Memory::device))
        return error;
    VkDeviceSize keepWords = 0;
    for (int scale = 0; scale < V1_CAMBI_SCALES; ++scale) {
        cambiKeepOffset[scale] = keepWords;
        keepWords += (VkDeviceSize)c.scale_w[scale] * c.scale_h[scale];
    }
    slotParts.resize(slots.size());
    for (SlotPart &part : slotParts) {
        if (int error = gpu.create_buffer(part.cambiKeep, keepWords * 4, Memory::readback))
            return error;
    }

    int error = 0;
    {
        // The preprocessing, derivative and mask, and scale 0's decimation with
        // the speedup: FRONT.
        const uint32_t step = c.speedup ? 2 : 1;
        const uint32_t outW = c.speedup ? (uint32_t)c.scale_w[0] : (uint32_t)w;
        const uint32_t outH = c.speedup ? (uint32_t)c.scale_h[0] : (uint32_t)h;
        const uint32_t constants[] = { (uint32_t)w, (uint32_t)h, strideBytes / 4, (uint32_t)bpc,
                                       bpc < 10 ? 1u : 0u, (uint32_t)kSlotCambiInvalid, (uint32_t)c.mask_index,
                                       step, outW, outH, (uint32_t)kLanesFrontRows };
        const bool lanes = gpu.appleLanes && !pictures;
        const int tile = 32 / (int)step;  // FRONT's tile, in outputs
        // [from where][every pixel, or every other with the speedup][8 bits, or more]
        static const int kFront[3][2][2] = {
            { { kShader_cambi_front_8_1, kShader_cambi_front_16_1 }, { kShader_cambi_front_8, kShader_cambi_front_16 } },
            { { kShader_cambi_front_8_1_img, kShader_cambi_front_16_1_img },
              { kShader_cambi_front_8_img, kShader_cambi_front_16_img } },
            { { kShader_cambi_front_lanes_8_1, kShader_cambi_front_lanes_16_1 },
              { kShader_cambi_front_lanes_8, kShader_cambi_front_lanes_16 } },
        };
        const int front = kFront[pictures ? 1 : lanes ? 2 : 0][c.speedup ? 1 : 0][bpc > 8 ? 1 : 0];
        // (scale 0's MODE too: it writes scale 0's filtered image)
        uint32_t pushed[kPushBytes / 4] = {};
        memcpy(pushed, constants, sizeof constants);
        error = builder.add(passes, front,
                            { pictures ? kPictureBinding : Bound(&picDis), &cambiFiltered[0], &acc },
                            pushed, pictures ? kPushBytes : (uint32_t)sizeof constants,
                            lanes ? groups(w, kLanes) : groups((int)outW, tile),
                            lanes ? groups(h, kLanesFrontRows) : groups((int)outH, tile));
        if (!error && direct)
            error = builder.per_slot(passes, slots, [&](Slot &slot) {
                return std::vector<Bound>{ pictures ? kPictureBinding : env.slot_dis(slot), Bound(&cambiFiltered[0]),
                                           Bound(&acc) };
            });
        if (!error && pictures)
            passes.back().pictureRole = kPictureCambi;
    }
    // Each scale's image is the one before's filtered one decimated, with its
    // mask bit (its 16 bits hold both): MODE reads it every other pixel and row.
    Buffer *image = &cambiFiltered[0];  // (FRONT's)
    int inW = c.scale_w[0];
    // The scales' c-values (each from its filtered image and mask) after all
    // of those, together: the small scales' few workgroups, one row after
    // another, took about as long as scale 0's, the GPU mostly idle.
    std::vector<Pass> cvalues;
    for (int scale = 0; scale < V1_CAMBI_SCALES && !error; ++scale) {
        const int sw = c.scale_w[scale], sh = c.scale_h[scale];
        if (scale > 0) {  // (scale 0's: FRONT's)
            const uint32_t constants[] = { (uint32_t)sw, (uint32_t)sh, (uint32_t)inW, 2u };
            error = builder.add(passes, kShader_cambi_mode, { image, &cambiFiltered[scale] },
                                constants, sizeof constants, groups(sw, 32), groups(sh, 16));
        }
        if (!error) {
            // The sliding counts (CVALUES_SLIDE) for windows of at most 65, in
            // bands of these rows a workgroup: fewer for the smaller scales,
            // whose few workgroups (each a band's rows one after another) the
            // GPU otherwise waited on -- on a Radeon 780M, of 16 at every
            // scale, 2.42 -> 2.30 ms a frame at 4K and 1.08 -> 0.89 at 1080p
            // (taller bands, with fewer rows of each band's first window
            // counted, were slower: 32 and 64 rows took 2.85 and 3.54 at 4K).
            // Scale 0 takes 8 too up to pad 16: on an RTX 3070 that is 1 to
            // 11 % less time for the five scales, the most at 1080p.
            // CVALUES_LANES: the fastest at each scale on an M1 Pro.
            static const uint32_t kRows[V1_CAMBI_SCALES] = { 16, 8, 8, 4, 4 };
            static const uint32_t kLanesRows[V1_CAMBI_SCALES] = { 32, 16, 16, 8, 8 };
            const bool lanes = gpu.appleLanes;
            const int pad = c.window_size >> 1;
            const uint32_t rows = lanes ? kLanesRows[scale] : scale == 0 && pad <= 16 ? 8 : kRows[scale];
            uint32_t constants[15] = { (uint32_t)sw, (uint32_t)sh, (uint32_t)pad,
                                       (uint32_t)c.vlt_luma, (uint32_t)c.v_band_base, (uint32_t)c.v_band_size };
            for (int d = 0; d < 4; ++d) {
                constants[6 + d] = (uint32_t)c.tvi_for_diff[d];
                constants[10 + d] = (uint32_t)c.diff_weights[d];
            }
            constants[14] = rows;
            const bool slide = pad <= 32 && c.v_band_size <= 32 * 56 && !cambiBruteForce;
            // The variant of the smallest shared tile that takes the pad: HDR
            // VMAF's 5158x2160 pictures (a letterboxed 4K film scaled to the
            // model's 2160 rows) have pad 20.
            const int slideShader = lanes ? (pad <= 16 ? kShader_cambi_cvalues_lanes_16 : kShader_cambi_cvalues_lanes)
                                    : pad <= 8 ? (bytesAlone ? kShader_cambi_cvalues_bytes_8 : kShader_cambi_cvalues_slide_8)
                                    : pad <= 16 ? (bytesAlone ? kShader_cambi_cvalues_bytes_16 : kShader_cambi_cvalues_slide_16)
                                    : pad <= 24 ? (bytesAlone ? kShader_cambi_cvalues_bytes_24 : kShader_cambi_cvalues_slide_24)
                                                : kShader_cambi_cvalues_slide;
            error = slide ? builder.add(cvalues, slideShader, { &cambiFiltered[scale], &cambiC[scale], &cambiReciprocal },
                                        constants, sizeof constants, groups(sw, lanes ? kLanes : 64), groups(sh, (int)rows))
                          : builder.add(cvalues, kShader_cambi_cvalues,
                                        { &cambiFiltered[scale], &cambiC[scale], &cambiReciprocal }, constants,
                                        sizeof constants, groups(sw, 16), groups(sh, 16));
        }
        image = &cambiFiltered[scale];
        inW = sw;
    }
    for (size_t i = 0; i < cvalues.size(); ++i) {
        cvalues[i].overlapNext = i + 1 < cvalues.size();
        passes.push_back(cvalues[i]);
    }
    // spatial_pooling's top k of the five scales together: the radix select's
    // three levels (HIST, SELECT) and the sum above the k-th largest (SUM).
    uint32_t sizes[12] = {};
    uint32_t mostGroups = 0;
    for (int scale = 0; scale < V1_CAMBI_SCALES; ++scale) {
        sizes[1 + scale] = (uint32_t)(c.scale_w[scale] * c.scale_h[scale]);
        sizes[6 + scale] = std::min<uint32_t>(groups((int)sizes[1 + scale], 256), 128);
        mostGroups = std::max(mostGroups, sizes[6 + scale]);
    }
    for (uint32_t level = 0; level < 3 && !error; ++level) {
        sizes[0] = level;
        sizes[11] = (uint32_t)kSlotCambiLanes;  // (level 0's lanes)
        error = builder.add(passes, kShader_cambi_hist, { &cambiC[0], &cambiC[1], &cambiC[2], &cambiC[3], &cambiC[4],
                            &cambiHist, &cambiState, &acc }, sizes, sizeof sizes, mostGroups, V1_CAMBI_SCALES);
        if (!error) {
            uint32_t select[13] = { level };
            for (int scale = 0; scale < V1_CAMBI_SCALES; ++scale) {
                select[1 + scale] = (uint32_t)c.topk_elements[scale];
                select[7 + scale] = sizes[1 + scale];  // the scale's c-values
            }
            select[6] = (uint32_t)kSlotCambi;
            select[12] = (uint32_t)kSlotCambiLanes;
            error = builder.add(passes, kShader_cambi_select, { &cambiHist, &cambiState, &acc }, select, sizeof select,
                                1, V1_CAMBI_SCALES);
        }
    }
    if (!error) {
        sizes[11] = (uint32_t)kSlotCambi;
        error = builder.add(passes, kShader_cambi_sum, { &cambiC[0], &cambiC[1], &cambiC[2], &cambiC[3], &cambiC[4],
                            &cambiState, &acc }, sizes, sizeof sizes, mostGroups, V1_CAMBI_SCALES);
    }
    if (!error) {
        uint32_t constants[8] = { cambiPoolOnCpu ? 1u : 0u, (uint32_t)kSlotCambi };
        for (int scale = 0; scale < V1_CAMBI_SCALES; ++scale)
            constants[2 + scale] = groups(c.scale_w[scale] * c.scale_h[scale], 256);
        constants[7] = (uint32_t)kSlotCambiLanes;
        error = builder.add(passes, kShader_cambi_args, { &acc, &cambiArgs }, constants, sizeof constants, 1, 1);
    }
    for (SlotPart &part : slotParts) {
        for (int scale = 0; scale < V1_CAMBI_SCALES && !error; ++scale) {
            const uint32_t constants[] = { (uint32_t)(c.scale_w[scale] * c.scale_h[scale]),
                                           (uint32_t)cambiKeepOffset[scale] };
            error = builder.add(part.keepPasses, kShader_cambi_keep, { &cambiC[scale], &part.cambiKeep },
                                constants, sizeof constants, 1, 1);
            if (!error) {
                part.keepPasses.back().indirect = cambiArgs.buffer;
                part.keepPasses.back().indirectOffset = (VkDeviceSize)scale * 3 * 4;
                // (the scales' copies, of their own buffers: side by side)
                part.keepPasses.back().overlapNext = scale + 1 < V1_CAMBI_SCALES;
            }
        }
    }
    if (error)
        return error;
    if (int compiled = env.compile())  // the passes added here
        return compiled;
    // The pool's scorer reads only what is fixed from here on (cambiConst, cambiOptions).
    cambiPool.configure([this](const uint64_t *sums, unsigned scales, float *values, double &out) {
        double pooled[V1_CAMBI_SCALES] = {};
        for (int scale = 0; scale < V1_CAMBI_SCALES; ++scale) {
            if (!(scales & (1u << scale)))
                continue;
            const unsigned sw = (unsigned)cambiConst.scale_w[scale], sh = (unsigned)cambiConst.scale_h[scale];
            pooled[scale] = v1_cambi_pool(values, cambiOptions.topk, sw, sh);
            values += (size_t)sw * sh;
        }
        return score(sums, pooled, scales, out);
    }, (int)std::clamp(std::thread::hardware_concurrency() / 4, 1u, 4u));  // as SpEED's
    on = true;
    return 0;
}

// cambi.c anti-dithers an encode below 10 bits (anti_dithering_filter), at
// whatever depth its frames come: FRONT's antiDither (shaders/cambi.slang),
// which enable set from the frames' depth. FRONT is the first pass; its
// constants are pushed each frame, so no pipeline depends on this one.
void CambiFeature::set_encode_depth(int bitDepth)
{
    passes.front().constants[4] = bitDepth < 10 ? 1u : 0u;
}

namespace {

// A scale's flags, its 4th slot (shaders/cambi.slang's FLAG_*).
constexpr uint64_t kFlagInexact = 1, kFlagKeep = 2, kFlagLanes = 8;

// A c-value's bits as units of 2^-24, false when it is not a whole number of them.
bool cambi_units(uint32_t bits, uint64_t &units)
{
    if (bits == 0) { units = 0; return true; }
    const uint32_t e = bits >> 23;
    const uint64_t mantissa = (bits & 0x7FFFFFu) | 0x800000u;
    if (e < 126 || e >= 142) return false;
    units = mantissa << (e - 126);
    return true;
}

}  // namespace

int CambiFeature::score(const uint64_t *sums, const double *pooled, unsigned pooledScales, double &out) const
{
    const V1CambiConstants &c = cambiConst;
    if (sums[kSlotCambiInvalid] & 1)
        return -5;
    double scores[V1_CAMBI_SCALES];
    for (int scale = 0; scale < V1_CAMBI_SCALES; ++scale) {
        if (pooledScales & (1u << scale)) {
            scores[scale] = pooled[scale];
            continue;
        }
        const uint64_t *s = &sums[kSlotCambi + scale * 4];
        if (s[3] & kFlagLanes) {  // from its lanes: as spatial_pooling_sparse adds them
            const uint64_t *lanes = &sums[kSlotCambiLanes + scale * 8];
            double a[8];
            for (int lane = 0; lane < 8; ++lane) {
                if (lanes[lane] >= (1ull << 53))
                    return -6;
                a[lane] = (double)lanes[lane] * (1.0 / 16777216.0);  // (exact)
            }
            const double sum = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
            scores[scale] = sum / c.topk_elements[scale];
            continue;
        }
        uint64_t threshold;
        const bool exact = (s[3] & kFlagInexact) == 0 && cambi_units((uint32_t)s[1], threshold);
        const uint64_t total = exact ? s[0] + s[2] * threshold : 0;
        if (!exact || total >= (1ull << 53))
            return -6;
        scores[scale] = (double)total * (1.0 / 16777216.0) / c.topk_elements[scale];
    }
    out = v1_cambi_score(scores, c.pixels_in_window, cambiOptions.max_val);
    return 0;
}

// (as collect did it: the scales whose top k the GPU's sums leave inexact)
unsigned CambiFeature::pooled_scales(const uint64_t *sums) const
{
    unsigned scales = 0;
    for (int scale = 0; scale < V1_CAMBI_SCALES; ++scale) {
        if (sums[kSlotCambi + scale * 4 + 3] & kFlagKeep)
            scales |= 1u << scale;
    }
    return scales;
}

void CambiFeature::hand_off(size_t slot, unsigned index, const uint64_t *sums, unsigned scales)
{
    std::vector<float> values = cambiPool.buffer();
    const float *kept = (const float *)slotParts[slot].cambiKeep.mapped;
    for (int scale = 0; scale < V1_CAMBI_SCALES; ++scale) {
        if (scales & (1u << scale)) {
            const float *c = kept + cambiKeepOffset[scale];
            values.insert(values.end(), c, c + (size_t)cambiConst.scale_w[scale] * cambiConst.scale_h[scale]);
        }
    }
    cambiPool.submit(index, sums, scales, std::move(values));
}

} // namespace vv
