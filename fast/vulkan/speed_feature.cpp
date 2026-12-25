// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VMAF v1's SpEED chroma on the GPU.
#include "speed_feature.h"

namespace vv {

// SpEED chroma's passes, per slot (each reads its frame's chroma planes and
// writes its slot's filtered ones): DEC and BLUR of shaders/speed.slang, on
// 4:2:0's chroma, w/2 x h/2 as libvmaf's init_chroma takes it.
int SpeedFeature::enable(const BuildEnv &env, const double *values, bool convertsShared, ChromaCopies &chromaCopies)
{
    // What the passes are built from, by the names it had as the context's.
    VulkanDevice &gpu = env.gpu;
    PassBuilder &builder = env.builder;
    std::vector<Slot> &slots = env.slots;
    const int w = env.w, h = env.h, bpc = env.bpc;
    const bool pictures = env.pictures, shared = env.shared, split = env.split;
    const uint32_t sharedChroma = env.sharedChroma, sharedChromaSpacing = env.sharedChromaSpacing;
    V1SpeedOptions &o = speedOptions;
    o.kernelscale = values[0];
    o.prescale = values[1];
    o.bilinear = values[2] != 0;
    o.sigma_nn = values[3];
    o.nn_floor = values[4];
    o.weight_var_mode = (int)values[5];
    o.max_val = values[6];
    // picture_copy reads 8-bit samples but at 10, 12 and 16 bits.
    if (bpc != 8 && bpc != 10 && bpc != 12 && bpc != 16)
        return fail(-4, "SpEED: only 8, 10, 12 and 16 bits are calculated on the GPU");
    chromaW = (uint32_t)w / 2;
    chromaH = (uint32_t)h / 2;
    if (int error = v1_speed_filters(&o, chromaW, chromaH, &speedFilters))
        return fail(error, error == -4 ? "SpEED: only the bilinear prescale is calculated on the GPU"
                                       : "SpEED: speed.c's init refuses this picture or these options");
    const V1SpeedFilters &f = speedFilters;
    // The bilinear tables (a word of zeros where the plane is not rescaled).
    std::vector<uint32_t> scaling(1, 0);
    if (f.scaled) {
        const size_t sw = (size_t)f.scaled_w, sh = (size_t)f.scaled_h;
        scaling.assign(3 * sw + 3 * sh, 0);
        std::vector<int> x1(sw), x2(sw), y1(sh), y2(sh);
        std::vector<float> dx(sw), dy(sh);
        v1_speed_bilinear_tables(chromaW, chromaH, &f, x1.data(), x2.data(), dx.data(), y1.data(), y2.data(), dy.data());
        for (size_t i = 0; i < sw; ++i) {
            scaling[i] = (uint32_t)x1[i];
            scaling[sw + i] = (uint32_t)x2[i];
            memcpy(&scaling[2 * sw + i], &dx[i], 4);
        }
        for (size_t i = 0; i < sh; ++i) {
            scaling[3 * sw + i] = (uint32_t)y1[i];
            scaling[3 * sw + sh + i] = (uint32_t)y2[i];
            memcpy(&scaling[3 * sw + 2 * sh + i], &dy[i], 4);
        }
    }
    if (int error = gpu.create_buffer(speedScaling, scaling.size() * 4, Memory::device))
        return error;
    if (int error = env.upload(speedScaling, scaling.data(), scaling.size() * 4))
        return error;
    const uint32_t sampleBytes = bpc > 8 ? 2 : 1;
    chromaStrideBytes = (chromaW * sampleBytes + 3) & ~3u;
    chromaPlaneBytes = (chromaStrideBytes * chromaH + 255) & ~255u;
    usesSharedChroma = !convertsShared && !pictures;
    if (usesSharedChroma) {
        if (int error = chromaCopies.make(env, false))
            return error;
    }
    const VkDeviceSize operating = (VkDeviceSize)f.operating_w * f.operating_h;
    std::vector<float> taps(f.antialias, f.antialias + f.antialias_taps);
    taps.insert(taps.end(), f.blur, f.blur + f.blur_taps);
    if (int error = gpu.create_buffer(speedFilterTaps, taps.size() * sizeof(float), Memory::device))
        return error;
    if (int error = env.upload(speedFilterTaps, taps.data(), taps.size() * sizeof(float)))
        return error;
    if (int error = gpu.create_buffer(speedOperating, operating * 4 * sizeof(float), Memory::device))
        return error;
    float inverse = bpc == 8 ? 1.0f : 1.0f / (float)(1u << (bpc == 10 ? 2 : bpc == 12 ? 4 : 8));
    uint32_t inverseBits;
    memcpy(&inverseBits, &inverse, sizeof inverseBits);
    slotParts.resize(slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
        Slot &slot = slots[i];
        SlotPart &part = slotParts[i];
        // (the planes from host memory, vv_chroma_staging: not with the pictures read where they are.
        // Converted ones: the conversion's, written and read on the GPU, so in its own memory. A shared
        // context has no Resizable BAR uploads, and the planes would cross PCIe twice: an RTX 5090's 4K
        // HDR pair, convert_resize_float 0.4 -> 6.7 ms, speed_dec 0.02 -> 0.30.
        // Of those, the first slot's serves them all: a frame's work waits for the one before's (commit).)
        Buffer &planes = usesSharedChroma ? chromaCopies.buffers[i] : slotParts[convertsShared ? 0 : i].speedChroma;
        const VkDeviceSize chromaBytes = pictures ? 4 : (VkDeviceSize)chromaPlaneBytes * 4;
        if (!usesSharedChroma && (!convertsShared || i == 0)) {
            if (int error = gpu.create_buffer(planes, chromaBytes, convertsShared ? Memory::device : Memory::upload))
                return error;
        }
        if (int error = gpu.create_buffer(part.speedKeep, operating * 4 * sizeof(float), Memory::readback))
            return error;
        const uint32_t dec[] = { (uint32_t)f.scaled_w, (uint32_t)f.scaled_h, chromaStrideBytes / 4,
                                 chromaPlaneBytes / 4, (uint32_t)f.operating_w, (uint32_t)f.operating_h,
                                 (uint32_t)f.antialias_taps, (uint32_t)bpc, inverseBits, f.scaled ? 1u : 0u };
        const int perGroup = 64 / f.antialias_taps;  // outputs a workgroup (a thread per column of each)
        const uint32_t blur[] = { (uint32_t)f.operating_w, (uint32_t)f.operating_h, (uint32_t)f.antialias_taps,
                                  (uint32_t)f.blur_taps };
        // From the host buffer; with a decoder's frames, also from the staging buffer (the default then).
        for (int fromStaging = pictures ? 1 : 0; fromStaging < (shared ? 2 : 1); ++fromStaging) {
            std::vector<Pass> &list = shared && !fromStaging ? part.speedPassesHost : part.speedPasses;
            uint32_t constants[kPushBytes / 4] = {};
            memcpy(constants, dec, sizeof dec);
            Bound chroma = Bound(&planes);
            if (fromStaging) {
                chroma = Bound(&slot.staging, sharedChroma, (split ? 2ull : 4ull) * sharedChromaSpacing);
                constants[3] = sharedChromaSpacing / 4;  // planeWords
            }
            if (fromStaging && pictures) {  // from the pictures' textures (vv_pictures)
                if (int error = builder.add(list, kShader_speed_dec_img, { kPictureBinding, &speedFilterTaps,
                                            &speedOperating, &speedScaling, kPictureBinding }, constants, kPushBytes,
                                            groups(f.operating_w * f.operating_h * 4, perGroup), 1))
                    return error;
                list.back().pictureRole = kPictureSpeed;
            } else if (fromStaging && split) {  // the distorted's two planes from its own buffer
                if (int error = builder.add(list, kShader_speed_dec_split, { chroma, &speedFilterTaps, &speedOperating,
                                            &speedScaling, Bound(&slot.stagingDis, sharedChroma,
                                                                 2ull * sharedChromaSpacing) },
                                            constants, sizeof dec,
                                            groups(f.operating_w * f.operating_h * 4, perGroup), 1))
                    return error;
            } else if (int error = builder.add(list, kShader_speed_dec, { chroma, &speedFilterTaps, &speedOperating,
                                               &speedScaling }, constants, sizeof dec,
                                               groups(f.operating_w * f.operating_h * 4, perGroup), 1)) {
                return error;
            }
            if (int error = builder.add(list, kShader_speed_blur,
                                        { &speedOperating, &speedFilterTaps, &part.speedKeep }, blur, sizeof blur,
                                        groups(f.operating_w, 16), groups(f.operating_h, 16)))
                return error;
            list.back().groups[2] = 4;
        }
    }
    if (int compiled = env.compile())  // the passes added here
        return compiled;
    const int workers = (int)std::clamp(std::thread::hardware_concurrency() / 4, 1u, 4u);
    if (!speedPool.start(o, chromaW, chromaH, (size_t)operating, workers))
        return fail(-2, "SpEED: its threads could not be started");
    on = true;
    return 0;
}

} // namespace vv
