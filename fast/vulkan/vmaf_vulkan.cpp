// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VMAF's features on any GPU with Vulkan: VIF, ADM and motion, the three
// that VMAF v0.6.1 and VMAF NEG are predicted from.
//
// A port of libvmaf's CUDA feature extractors (libvmaf/src/feature/cuda:
// integer_vif_cuda.c, integer_adm_cuda.c, integer_motion_cuda.c and their
// kernels, at the commit and with the pull requests that
// README.md lists). The compute shaders in shaders/ give
// the integer sums the CUDA kernels give; the functions marked "as libvmaf"
// (vmaf_features.cpp, vmaf_v1_features.cpp) turn them into feature scores
// with libvmaf's own expressions, in the same types and order, so a feature
// is the same double as CUDA's.
//
// What differs from the CUDA code is the structure, not the numbers:
//   - VMAF and VMAF NEG come from one pass over the frames. Their features
//     differ only in the enhancement gain limit (100 and 1): motion, VIF's
//     filters, ADM's wavelet transform and denominator are shared, and only
//     the limited parts are calculated per limit. libvmaf runs VIF and ADM
//     twice.
//   - CUDA's float and double steps are exact integer arithmetic on the GPU
//     (see shaders/common.slang).
//   - Sums are kept as pairs of 32-bit words (64-bit atomics are optional).
//
// The library scores features only. The caller predicts VMAF from them with
// libvmaf (vmaf_import_feature_score), which also keeps the model code one.
//
// Built by fast/scripts/build_vmaf_vulkan.ps1 with MSVC and the static C runtime,
// as the bundled libvmaf is: powf(), pow() and log2() in the score functions
// then are the same functions as in libvmaf's own conversion of the sums. On
// macOS, by fast/scripts/build_vmaf_vulkan_macos.sh with clang, on MoltenVK
// (Vulkan on Metal), libvmaf's functions those of the system's libm as this one's.
//
// This file holds the C API (vv_*), the context's set-up (init, from
// settings.h's flags and knobs) and its teardown. The rest of the engine, by
// concern: vk_loader (Vulkan's instance and function tables), device
// (VulkanDevice: the GPU's device, its buffers and queue), passes (pipelines,
// descriptor sets, passes), frame_slots (the frames in flight, their way in,
// collect), recorder.cpp (a frame's GPU work), submitter.cpp, profiler.cpp,
// and a file per feature: vmaf_features (VMAF v0.6.1 and NEG: VmafFeatures),
// vmaf_v1_features (VmafV1Features), cambi_feature, speed_feature,
// ciede_ms_ssim, extra_metrics (PSNR, SSIM, XPSNR, PSNR-HVS-M), vmaf_planes,
// yuv_metrics, conversion.cpp (the HDR models' pictures) and pictures.cpp
// (vv_pictures). context.h declares vv_context, which owns them all; the
// feature classes build their passes from what build_env.h's BuildEnv gives.
#include "context.h"

#ifdef _WIN32
#define VV_EXPORT extern "C" __declspec(dllexport)
#else
#define VV_EXPORT extern "C" __attribute__((visibility("default")))
#endif

vv_context::~vv_context()
{
    copier.stop();
    for (size_t dropped : submitter.stop())  // (a run stopped early): never submitted
        slots[dropped].busy = false;
    if (!gpu.device)
        return;  // (no device: nothing was made)
    gpu.wait_idle();
    const DeviceApi &vk = gpu.vk;
    const VkDevice device = gpu.device;
    if (profiler.on() && !profiler.timeFile.empty()) {  // VV_GPU_TIME's report
        for (Slot &slot : slots)
            collect(slot);
        profiler.write_report(w, h);
    }
    for (Slot &slot : slots) {
        if (slot.fence)
            vk.vkDestroyFence(device, slot.fence, nullptr);
    }
    // The buffers live in the context's parts, which are still alive here (the registry holds pointers to them).
    gpu.free_buffers();
    // (then the members' destructors, after this body: the decoder's pictures, the decoder's semaphore, the query
    // pool, the descriptor pool, the pipelines, last the command pool and the device)
}

// The VV_* knobs, as the routes they are applied to read them.
vv::Tuning vv::Tuning::read()
{
    Tuning t;
    auto on = [](const char *name, bool &knob) {
        if (const char *text = getenv(name))
            knob = strcmp(text, "0") != 0;
    };
    on("VV_DIRECT_FRAMES", t.directFrames);
    on("VV_FRAMES_IN_PLACE", t.framesInPlace);
    on("VV_BAR_FRAMES", t.barFrames);
    on("VV_VIF_FUSED", t.vifFused);
    on("VV_COMPUTE_QUEUE", t.computeOnlyQueue);
    on("VV_SAMPLES16", t.samples16);
    on("VV_SAMPLES8", t.samples8);
    on("VV_SUBGROUP_SUM64", t.subgroupSum64);
    on("VV_RESIZE_2D", t.resize2d);
    on("VV_COLOUR_ACROSS", t.colourAcross);
    on("VV_NARROW_SCRATCH", t.narrowScratch);
    on("VV_CAMBI_BYTES", t.cambiBytes);
    if (const char *text = getenv("VV_COPY_THREADS"))
        t.copyThreads = (unsigned)std::clamp(atoi(text), 1, 16);
    if (const char *text = getenv("VV_SUBGROUP"))
        t.subgroups = text;
    if (const char *file = getenv("VV_PIPELINE_STATS"))
        t.pipelineStats = file;
    if (const char *file = getenv("VV_GPU_TIME"))
        t.gpuTimeFile = file;
    on("VV_GPU_TIME_PASSES", t.gpuTimePasses);
    return t;
}

int vv_context::init(int deviceIndex, int width, int height, int bitDepth, int flags)
{
    InstanceApi *api = instance_api();
    if (!api)
        return -1;
    if (width < 32 || height < 32 || width > 16384 || height > 16384)
        return fail(-3, "unsupported picture size");
    if (bitDepth < 8 || bitDepth > 16)
        return fail(-3, "unsupported bit depth");
    w = width;
    h = height;
    bpc = bitDepth;
    const CreateFlags f = CreateFlags::decode(flags);
    const Tuning tuning = Tuning::read();

    if (int error = gpu.select(api, deviceIndex))
        return error;
    skip = f.skip;
    passLimit = f.passLimit;
    shared = f.shared;
    // A decoder's pictures to be converted (vv_v1_convert): copied out of the
    // slots for the conversion, never read where they are.
    convertsShared = shared && f.convert;
    pictures = shared && !convertsShared && f.pictures;  // (VMAF v1 only: decided below, once the device is made)
    chromaOnly = f.chromaOnly;
    if (chromaOnly && (!v1 || (skip & 5) != 5 || convertsShared || pictures))
        return fail(-3, "a context for the chroma alone (flag bit 4) is a VMAF v1 context with flag bits 16 and 18 (no "
                        "motion, no ADM), and neither converts its pictures nor reads a decoder's textures");
    DeviceRequest request;
    request.shared = shared;
    request.computeOnlyQueue = tuning.computeOnlyQueue;
    request.samples16 = tuning.samples16;
    request.samples8 = tuning.samples8;
    request.subgroupSum64 = tuning.subgroupSum64;
    request.pipelineStats = tuning.pipelineStats;
    if (int error = gpu.open(request))
        return error;
    choose_subgroup_sizes(tuning);
    choose_routes(f, tuning);

    if (int error = builder.create_pool())
        return error;
    builder.unordered = { &picRef, &picDis, &divTable, &vmaf.logTable, &acc };
    const VkDeviceSize stagingBytes = lay_out_staging();
    if (int error = create_buffers())
        return error;
    if (int error = make_slots(f, stagingBytes))
        return error;
    // Timing tests (VV_GPU_TIME=<file>): the profiler's timestamps (vv_profile),
    // and its report appended to the file when the context closes (~vv_context).
    if (!tuning.gpuTimeFile.empty()) {
        profiler.timeFile = tuning.gpuTimeFile;
        profiler.passes = tuning.gpuTimePasses;
        if (int error = profiler.enable(frames, slots.size()))
            return error;
    }
    if (int error = upload_tables())
        return error;
    if (int error = clear_buffers())
        return error;
    // VMAF v0.6.1's passes that read the frames where the slots' staging holds them (direct): a set each slot.
    if (direct && !v1) {
        PassBuilder::Stand ref{ &picRef, {} }, dis{ &picDis, {} };
        for (Slot &slot : slots) {
            ref.slots.push_back(Bound(&slot.staging));
            dis.slots.push_back(shared ? Bound(&dis_buffer(slot), disOffset, VK_WHOLE_SIZE) : Bound(&slot.stagingDis));
        }
        builder.stands = { ref, dis };
    }
    if (int error = build_passes())
        return error;
    return compile_pipelines();
}

// A VMAF v1 context (vv_create_v1_ex): its options (`count` of them, at least nine), then init.
int vv_context::init_v1(int deviceIndex, int width, int height, int bitDepth, int flags, const double *options,
                        int count)
{
    v1 = true;
    V1Options &o = vmafV1.options;
    o.viewDistance = options[0];
    o.displayHeight = (int)options[1];
    o.csfMode = (int)options[2];
    o.noiseWeight = options[3];
    o.dlmWeight = options[4];
    o.minValue = options[5];
    o.motionMax = options[6];
    o.fiveFrameWindow = options[7] != 0;
    o.movingAverage = options[8] != 0;
    o.skipScale0 = count > 9 && options[9] != 0;
    if (o.viewDistance * o.displayHeight < kAdmNormViewDist * kAdmRefDisplayHeight)
        return fail(-3, "VMAF v1: the viewing distance is nearer than ADM's 16-bit pipeline takes");
    return init(deviceIndex, width, height, bitDepth, flags);
}

// The shaders' SIMD widths where the driver's choice is not the fastest, and VV_SUBGROUP's.
void vv_context::choose_subgroup_sizes(const Tuning &tuning)
{
    if (gpu.narrowSubgroup) {
        for (int shader : { kShader_cambi_cvalues_slide_8, kShader_cambi_cvalues_slide_16,
                            kShader_cambi_cvalues_slide_24, kShader_cambi_cvalues_bytes_8,
                            kShader_cambi_cvalues_bytes_16, kShader_cambi_cvalues_bytes_24,
                            kShader_cambi_cvalues_slide, kShader_adm_fused_0_8,
                            kShader_adm_fused_0_16, kShader_adm_fused, kShader_adm_fused_0_8_img,
                            kShader_adm_fused_0_16_img, kShader_adm_fused_0_8_skip, kShader_adm_fused_0_16_skip,
                            kShader_adm_fused_0_8_img_skip, kShader_adm_fused_0_16_img_skip })
            pipelines.subgroupSizes[shader] = gpu.narrowSubgroup;
    }
    // Intel's GPUs run ADM's shaders fastest at 8 lanes (Core Ultra 9 285K's
    // iGPU: ADM 2.97 -> 2.42 ms a 1080p pair), but the fused decouple and
    // masking (adm_dcm) at 16 (0.64 -> 0.44 ms at scale 0), and so the CSF
    // denominator's passes (4K: scale 0 0.213 -> 0.197 ms, 1-3 0.153 -> 0.140);
    // MS-SSIM's two passes at 16 lanes (the driver chose 32: 4K 10-bit luma
    // 22.3 -> 33.0 pairs a second); and the HDR models' conversion at 16 (the
    // driver chose 32: HDR VMAF's 4K pair, 3840x1608, 46.3 -> 42.9 ms, the
    // median of 8 rounds on a busy PC 57.8 -> 43.4). XPSNR's at 8 (4K: 8-bit
    // 1.33 -> 1.14 ms, 10-bit 2.26 -> 1.36), and of the 10-bit ones PSNR-HVS-M's
    // (3.23 -> 2.81) and SSIM's decimation (0.77 -> 0.65; their 8-bit ones are
    // slower or the same so). The others at the driver's choice. Subgroup
    // operations are only integer sums here (the same in any order) and
    // PSNR-HVS-M's shuffles within 8 lanes: the width changes no sum, but in
    // CAMBI's lanes shaders (Apple's), made for 32.
    if (gpu.subgroupSizeControl && gpu.properties.vendorID == 0x8086) {
        for (int i = 0; i < kShaderCount; ++i) {
            const char *name = shader_name(i);
            if (!strncmp(name, "adm_", 4))
                pipelines.subgroupSizes[i] = !strncmp(name, "adm_dcm", 7) || !strcmp(name, "adm_csf_den_0")
                                             || !strcmp(name, "adm_csf_den") ? 16 : 8;
            else if (!strncmp(name, "ms_ssim", 7) || !strncmp(name, "convert_", 8))
                pipelines.subgroupSizes[i] = 16;
            else if (!strncmp(name, "xpsnr_", 6) || !strcmp(name, "ssim_decimate_16") || !strcmp(name, "psnr_hvs_16"))
                pipelines.subgroupSizes[i] = 8;
        }
    }
    // For experiments: VV_SUBGROUP="shader=16,shader=8" or "*=16".
    const std::string &spec = tuning.subgroups;
    size_t at = 0;
    while (at < spec.size()) {
        size_t end = spec.find(',', at);
        std::string item = spec.substr(at, end == std::string::npos ? std::string::npos : end - at);
        size_t equals = item.find('=');
        if (equals != std::string::npos) {
            std::string name = item.substr(0, equals);
            uint32_t size = (uint32_t)atoi(item.c_str() + equals + 1);
            for (int i = 0; i < kShaderCount; ++i)
                if (name == "*" || name == shader_name(i))
                    pipelines.subgroupSizes[i] = size;
        }
        if (end == std::string::npos)
            break;
        at = end + 1;
    }
}

// The routes the frames and the passes take on this GPU: from the flags, the
// GPU's kind and capabilities, and the knobs.
void vv_context::choose_routes(const CreateFlags &f, const Tuning &tuning)
{
    const VkPhysicalDeviceProperties &properties = gpu.properties;
    const VkPhysicalDeviceMemoryProperties &memoryProperties = gpu.memoryProperties;
    if (properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
        copier.threads = std::clamp(std::thread::hardware_concurrency(), 1u, 4u);
    if (tuning.copyThreads)
        copier.threads = tuning.copyThreads;
    direct = tuning.directFrames;
    // Only where the staging memory is the GPU's own (an integrated GPU, or
    // barFrames): a discrete GPU's shaders would read system memory across
    // PCIe -- an RTX 5090's 4K pair took 13.6 ms of GPU time that way against
    // 1.5 with the copy.
    if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && !shared) {
        // The device-local heap's host-visible type (Resizable BAR), on a
        // heap of at least 1 GiB (without it, a 256 MB window) and with room
        // for the slots' frames many times over (VMAF v1's: their chroma
        // planes too, for SpEED).
        const VkMemoryPropertyFlags bar = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                          | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkDeviceSize frameBytes = (v1 ? 3ull : 2ull) * (((uint32_t)w * (bpc > 8 ? 2 : 1) + 3) & ~3u) * (uint32_t)h;
        const VkDeviceSize needed = frameBytes * (VkDeviceSize)f.slot_count();
        for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; ++i) {
            const VkMemoryType &type = memoryProperties.memoryTypes[i];
            const VkDeviceSize heap = memoryProperties.memoryHeaps[type.heapIndex].size;
            if ((type.propertyFlags & bar) == bar && heap >= (1ull << 30) && needed * 8 <= heap)
                barFrames = true;
        }
        barFrames = barFrames && tuning.barFrames;
    }
    // VMAF v1: read where they are, in the GPU's own memory, when a decoder
    // writes them (shared), and on an integrated GPU, which shares the CPU's
    // memory: less GPU time a pair on a Radeon 780M (4K 11.99 -> 10.59 ms,
    // 1080p 2.55 -> 2.41), the Core Ultra 9 285K's GPU (4K 15.78 -> 13.74,
    // 1080p 5.23 -> 4.55) and an M1 Pro (3 to 10 %). Not if the pictures are
    // to be converted (vv_v1_convert writes picRef and picDis: flag bit 1).
    // A discrete GPU copies them first -- with barFrames, from its own memory
    // (an RTX 5090's 4K 10-bit pair: the frames' copy 0.67 -> 0.07 ms of GPU
    // time, SpEED's pass reading the chroma 0.24 -> 0.01).
    if (v1) {
        direct = shared ? !convertsShared : direct && gpu.integratedGpu && tuning.framesInPlace && !f.convert;
    } else {
        direct = direct && (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || barFrames || shared);
        barFrames = barFrames && direct;
    }
    gpu.uploadsInDeviceMemory = barFrames || gpu.integratedGpu;
    // HDR VMAF's conversion: two resizes as one pass (convert.slang's STEP 5,
    // 8 KB of shared memory a workgroup) wherever the plan allows: on the RTX
    // 3070 4K's conversion 2.63 -> 2.16 ms a pair. The one place to choose
    // the two passes instead, for a GPU on which it loses.
    resize2d = tuning.resize2d;
    // And the chroma's resize across up made in the colour step from the
    // source (UPSAMPLE's down step's taps; no room, no pass): the one place
    // to keep its pass.
    colourAcross = tuning.colourAcross;
    // And scratch that holds only 16-bit samples kept two a word: the one
    // place to keep a word each.
    narrowScratch = tuning.narrowScratch;
    // CAMBI's window counts from the bytes alone on Intel's GPUs (shaders/cambi.slang's EIGHTS_KEPT): the one
    // place to choose. Not timed on AMD's.
    cambi.bytesAlone = gpu.properties.vendorID == 0x8086 || tuning.cambiBytes;
    // vif_fused adds up its group's sums with subgroup arithmetic (Vulkan
    // 1.1's, optional): without it, VIF's two passes.
    vmaf.choose_routes(tuning, gpu.subgroupSums);
    for (VmafPlanes::Plane &plane : vmafPlanes.planes)  // (VMAF on planes: VMAF v0.6.1's, in a VMAF v1 context)
        plane.vmaf.choose_routes(tuning, gpu.subgroupSums);

    // The pictures from a decoder's textures: VMAF v1 at 8 or 10 bits (NV12,
    // P010), motion against the frame before (not the five-frame window).
    pictures = pictures && v1 && (bpc == 8 || bpc == 10) && !vmafV1.options.fiveFrameWindow
               && gpu.memoryHandleProperties;
    split = shared && !pictures && f.split;  // the pictures need no planes in the slots
}

// The frames' planes in a slot's staging buffer: their rows, the distorted
// plane's place and (VMAF v1 from a decoder) the chroma planes'. Returns the
// staging buffer's bytes.
VkDeviceSize vv_context::lay_out_staging()
{
    const uint32_t sampleBytes = bpc > 8 ? 2 : 1;
    strideBytes = ((uint32_t)w * sampleBytes + 3) & ~3u;
    planeBytes = chromaOnly ? 0 : strideBytes * (uint32_t)h;
    // The distorted plane's offset in a slot's staging buffer when it holds
    // both planes: a multiple of 256, which any storage buffer offset
    // alignment divides (the passes bind the plane there when they read it in
    // place).
    // In split mode each of a slot's two buffers holds one video's planes,
    // laid out alike: the luma at 0, then its chroma.
    disOffset = split ? 0 : (planeBytes + 255) & ~255u;
    VkDeviceSize stagingBytes = distorted_apart() || split ? planeBytes : (VkDeviceSize)disOffset + planeBytes;
    if (v1 && shared) {  // 4:2:0's chroma as libvmaf takes it, w/2 x h/2, its rows a word apart
        const uint32_t chromaStride = ((uint32_t)(w / 2) * (bpc > 8 ? 2 : 1) + 3) & ~3u;
        sharedChroma = (uint32_t)((stagingBytes + 255) & ~VkDeviceSize(255));
        sharedChromaSpacing = (chromaStride * (uint32_t)(h / 2) + 255) & ~255u;
        sharedChromaStride = chromaStride;
        stagingBytes = (VkDeviceSize)sharedChroma + (split ? 2ull : 4ull) * sharedChromaSpacing;
    }
    // The pictures read where a decoder left them (vv_pictures): nothing is
    // written into the slots' shared buffers, which are made only for a
    // decoder to import (at 4K they were 3 x 47 MB).
    if (pictures)
        stagingBytes = 4096;
    return stagingBytes;
}

// The features' buffers, from one table in the order they are made (the
// order is behaviour: a buffer takes the first memory type with room, and a
// GPU's small mappable heap can run out). A buffer a context does not use
// holds 4 bytes.
int vv_context::create_buffers()
{
    return vmaf.create_buffers(gpu, vmaf_shared(), w, h, planeBytes, v1, direct, skip);
}

VmafFeatures::Shared vv_context::vmaf_shared()
{
    // (acc: room for VMAF on planes' sums too, which only a frame's clear and read back of them touch)
    return { &picRef, &picDis, vmafV1.picPrev, &vmaf.logTable, &divTable, bandsRef, bandsDis, &acc, kSlotsMax * 8 };
}

// The frames in flight's slots: their command buffers, fences and buffers.
int vv_context::make_slots(const CreateFlags &f, VkDeviceSize stagingBytes)
{
    const DeviceApi &vk = gpu.vk;
    const VkDevice device = gpu.device;
    slots.resize(f.slot_count());
    // VMAF v1's motion reading the frames in their slots: a slot's stay as
    // long as the frames after read them as their previous (staging()): a slot
    // or two more, for as many frames in flight.
    if (!pictures)
        slots.resize(std::min<size_t>(16, slots.size() + reference_lag()));
    std::vector<VkCommandBuffer> commands(slots.size());
    VkCommandBufferAllocateInfo allocate = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    allocate.commandPool = gpu.commandPool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = (uint32_t)slots.size();
    if (vk.vkAllocateCommandBuffers(device, &allocate, commands.data()) != VK_SUCCESS)
        return fail(-1, "vkAllocateCommandBuffers failed");
    for (size_t i = 0; i < slots.size(); ++i) {
        Slot &slot = slots[i];
        slot.commands = commands[i];
        VkFenceCreateInfo fenceInfo = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        if (vk.vkCreateFence(device, &fenceInfo, nullptr, &slot.fence) != VK_SUCCESS)
            return fail(-1, "vkCreateFence failed");
        if (int error = gpu.create_buffer(slot.staging, stagingBytes, shared ? Memory::exported : Memory::upload))
            return error;
        if (int error = split ? gpu.create_buffer(slot.stagingDis, stagingBytes, Memory::exported)
                              : gpu.create_buffer(slot.stagingDis, distorted_apart() ? planeBytes : 4, Memory::upload))
            return error;
        if (int error = gpu.create_buffer(slot.result, kSlotsMax * 8, Memory::readback))
            return error;
    }
    return 0;
}

// The tables the passes read: VIF's logarithms and ADM's divisions.
int vv_context::upload_tables()
{
    std::vector<uint32_t> table(65536);
    for (uint32_t i = 0; i < 32768; ++i)
        table[i] = cuda_log_generate(32768 + i);  // log2(32768..65535) * 2048: values 30720..32768
    // Two entries a word (vif_stats.slang's log_generate).
    for (uint32_t i = 0; i < 16384; ++i)
        table[i] = table[2 * i] | (table[2 * i + 1] << 16);
    if (int error = upload(vmaf.logTable, table.data(), 16384 * 4))
        return error;
    division_table(table.data(), v1);
    return upload(divTable, table.data(), 65536 * 4);
}

// Zeros where a first frame reads before anything wrote: the previous blur
// (as the CUDA code's memset) and the band images.
int vv_context::clear_buffers() { return vmaf.clear(gpu, slots[0].commands, vmaf_shared()); }

BuildEnv vv_context::build_env()
{
    return BuildEnv{ gpu, builder, slots, w, h, bpc, strideBytes, planeBytes, disOffset, skip, direct, split,
                     pictures, shared, resize2d, colourAcross, narrowScratch, sharedChroma, sharedChromaSpacing, sharedChromaStride,
                     picRef, picDis, acc, divTable, bandsRef, bandsDis, motion, scored,
                     [this](Buffer &target, const void *data, size_t bytes) { return upload(target, data, bytes); },
                     [this] { return compile_pipelines(); } };
}

// VMAF v0.6.1's and NEG's passes, or VMAF v1's.
int vv_context::build_passes()
{
    if (!v1)
        return vmaf.build(build_env(), vmaf.logTable, 0);
    return vmafV1.build(build_env());
}

// The YUV context's metrics' starts (yuv_metrics.cpp's lines, after its checks common to all): each its own checks,
// then its feature's set-up (cambi_feature.cpp, speed_feature.cpp, ciede_ms_ssim.cpp, vmaf_planes.cpp).
int vv_context::enable_cambi(unsigned, const double *values) { return cambi.enable(build_env(), values); }

int vv_context::enable_speed(unsigned, const double *values)
{
    if (conversion.on)  // whose passes write the chroma where SpEED would not read it
        return fail(-3, "SpEED is started before the conversion (vv_v1_convert)");
    return speed.enable(build_env(), values, convertsShared, chroma);
}

int vv_context::enable_ciede(unsigned, const double *)
{
    // Converted frames (the conversion writes SpEED's chroma only) and a
    // decoder's frames whose chroma is not where the pass reads it: the
    // caller scores those on the CPU.
    if (conversion.on || (shared && !chroma_in_staging()))
        return fail(-4, "CIEDE2000 on the GPU takes these frames from host memory (vv_submit_v1)");
    if (int error = make_chroma_copies())
        return error;
    return ciede.enable(build_env(), chroma, direct || luma_from_staging(),
                        [this](Slot &slot) { return chroma_planes(slot); });
}

// The HDR models' picture conversion on the GPU (vv_v1_convert).
int vv_context::enable_convert(const uint32_t *const plans[2], const size_t words[2])
{
    if (!v1 || pictures || direct || chromaOnly || bpc != 16)
        return fail(-3, "the conversion runs in a VMAF v1 context of 16 bits made with flag bit 1, whose frames come "
                        "through vv_submit_v1 or a decoder's copies into its shared buffers, not in one for the "
                        "chroma alone (flag bit 4)");
    if (frames || conversion.on)
        return fail(-3, "the conversion is set once, before the first frame");
    if (ciede.on || msSsim.planes || vmafPlanes.mask)  // whose passes read the slots' planes, which it leaves unused
        return fail(-3, "the conversion is set before CIEDE2000, MS-SSIM and VMAF on planes (which then run on the "
                        "CPU)");
    return conversion.enable(build_env(), plans, words, speed, chroma);
}

// One picture through a side's conversion, read back (vv_test_convert).
int vv_context::test_convert(int side, const uint16_t *const planes[3], const ptrdiff_t strides[3],
                             uint16_t *const out[3], const ptrdiff_t outStrides[3])
{
    if (int error = ended())
        return error;
    const DeviceApi &vk = gpu.vk;
    if (!conversion.on || side < 0 || side > 1)
        return fail(-3, "no conversion on this side (vv_v1_convert)");
    if (pending)
        return fail(-3, "a frame was started and not committed");
    for (Slot &slot : slots) {  // the frames in flight read picRef and picDis, which the conversion writes
        if (int error = collect(slot))
            return error;
    }
    // In a shared context convertSource is the GPU's own: the picture goes
    // through host memory of its own.
    ScopedBuffer upload(gpu);
    if (!conversion.convertSource.mapped) {
        if (int error = upload.create(conversion.convertSourceBytes, Memory::upload))
            return error;
    }
    conversion.write_source(upload.buffer.mapped ? (uint8_t *)upload.buffer.mapped
                                                 : (uint8_t *)conversion.convertSource.mapped,
                            side, planes, strides);
    const uint32_t chromaStride = Conversion::chroma_stride_bytes(w), chromaPlane = Conversion::chroma_plane_bytes(w, h);
    ScopedBuffer back(gpu);
    if (int error = back.create((VkDeviceSize)planeBytes + 2ull * chromaPlane, Memory::readback))
        return error;
    VkCommandBuffer cb = slots[0].commands;
    const VkResult result = gpu.run_now(cb, [&] {
        if (upload.buffer.mapped) {
            const VkBufferCopy whole = { 0, 0, conversion.convertSourceBytes };
            vk.vkCmdCopyBuffer(cb, upload.buffer.buffer, conversion.convertSource.buffer, 1, &whole);
            barrier(vk, cb, kTransfer, kCompute);
        }
        conversion.record(vk, pipelines, cb, 0, 1u << side, [](int) {});
        barrier(vk, cb, kCompute, kTransfer);
        const VkBufferCopy luma = { 0, 0, planeBytes };
        vk.vkCmdCopyBuffer(cb, (side ? picDis : picRef).buffer, back.buffer.buffer, 1, &luma);
        const VkBufferCopy chromaCopy = { (VkDeviceSize)side * 2 * chromaPlane, planeBytes, 2ull * chromaPlane };
        const Buffer &chromaTarget = speed.on ? speed.chroma_buffer(0, chroma) : conversion.convertChroma;
        vk.vkCmdCopyBuffer(cb, chromaTarget.buffer, back.buffer.buffer, 1, &chromaCopy);
        barrier(vk, cb, kTransfer, kHost);
    });
    if (result == VK_SUCCESS) {
        const uint8_t *from = (const uint8_t *)back.buffer.mapped;
        for (int p = 0; p < 3; ++p) {
            const uint32_t rowBytes = (p ? (uint32_t)w / 2 : (uint32_t)w) * 2, rows = p ? (uint32_t)h / 2 : (uint32_t)h;
            const uint8_t *plane = p ? from + planeBytes + (size_t)(p - 1) * chromaPlane : from;
            const uint32_t stride = p ? chromaStride : strideBytes;
            for (uint32_t y = 0; y < rows; ++y)
                memcpy((uint8_t *)out[p] + y * outStrides[p], plane + (size_t)y * stride, rowBytes);
        }
    }
    return result == VK_SUCCESS ? 0 : fail(-5, "the conversion on the GPU failed (" + std::to_string(result) + ")");
}

// The frame begun's pictures (vv_pictures).
int vv_context::set_pictures(HANDLE reference, uint32_t referenceW, uint32_t referenceH, int referenceX, int referenceY,
                             HANDLE distorted, uint32_t distortedW, uint32_t distortedH, int distortedX, int distortedY)
{
    if (int error = ended())
        return error;
    if (!pictures)
        return fail(-3, "this context does not take a decoder's textures");
    if (!pending)
        return fail(-3, "no frame was started");
    return pictureImport.set(*pending, w, h, bpc, reference, referenceW, referenceH, referenceX, referenceY, distorted,
                             distortedW, distortedH, distortedX, distortedY);
}

int vv_context::make_chroma_copies() { return chroma.make(build_env(), chroma_in_staging()); }

int vv_context::enable_ms_ssim(unsigned mask, const double *)
{
    const int planes = mask == 7 ? 3 : 1;  // (the luma, or Y, Cb and Cr: yuv_metrics.cpp's line)
    // The chroma as CIEDE2000's: from the planes vv_submit_v1 copies into the
    // slots, or the decoders into their staging. The luma also where a
    // decoder writes it into the shared slots: the passes then read it there
    // (direct), as VMAF's do.
    if (conversion.on || (shared && planes != 1 && !chroma_in_staging()))
        return fail(-4, "MS-SSIM on the GPU does not accept GPU-converted pictures; pass converted pictures and Cb/Cr from host memory (vv_submit_v1)");
    if (!MsSsimFeature::fits(w, h, planes))
        return fail(-3, "the pictures are too small for MS-SSIM's five scales");
    if (planes == 3) {
        if (int error = make_chroma_copies())
            return error;
    }
    return msSsim.enable(build_env(), planes, chroma, direct || luma_from_staging(),
                         [this](Slot &slot) { return chroma_planes(slot); });
}

int vv_context::enable_psnr(unsigned mask, const double *)
{
    const bool chromaRead = (mask & 6u) != 0;
    if (conversion.on || pictures || (shared && chromaRead && !chroma_in_staging()))
        return fail(-4, "PSNR on the GPU requires non-converted buffer frames");
    if (chromaRead) {
        if (int error = make_chroma_copies())
            return error;
    }
    return psnr.enable(build_env(), mask, chroma, direct || luma_from_staging(),
                       [this](Slot &slot) { return chroma_planes(slot); });
}

int vv_context::enable_ssim(unsigned mask, const double *)
{
    const bool chromaRead = (mask & 6u) != 0;
    if (conversion.on || pictures || (shared && chromaRead && !chroma_in_staging()))
        return fail(-4, "SSIM on the GPU requires non-converted buffer frames");
    if (chromaRead) {
        if (int error = make_chroma_copies())
            return error;
    }
    return ssim.enable(build_env(), mask, chroma, direct || luma_from_staging(),
                       [this](Slot &slot) { return chroma_planes(slot); });
}

int vv_context::enable_xpsnr(unsigned, const double *options)
{
    if (conversion.on || pictures)
        return fail(-4, "XPSNR on the GPU requires non-converted buffer frames");
    const int frameRate = (int)options[0];
    const bool fromDist = options[1] != 0.0;
    return xpsnr.enable(build_env(), frameRate, fromDist, direct || luma_from_staging());
}

int vv_context::enable_psnr_hvs(unsigned, const double *)
{
    if (conversion.on || pictures || (shared && !chroma_in_staging()))
        return fail(-4, "PSNR-HVS-M on the GPU requires non-converted buffer frames");
    if (int error = make_chroma_copies())
        return error;
    return psnrHvs.enable(build_env(), chroma, direct || luma_from_staging(),
                          [this](Slot &slot) { return chroma_planes(slot); });
}

int vv_context::enable_vmaf(unsigned planes, const double *)
{
    const bool chromaRead = (planes & 6) != 0;
    // The chroma as CIEDE2000's (vv_submit_v1's copies, or the decoders' in staging); not converted pictures nor a
    // decoder's textures.
    if (conversion.on || pictures || (shared && chromaRead && !chroma_in_staging()))
        return fail(-4, "VMAF on planes on the GPU takes these frames from host memory (vv_submit_v1)");
    if (chromaRead && (w / 2 < 32 || h / 2 < 32))  // (vv_create's least)
        return fail(-3, "the chroma planes are too small for VMAF");
    if (chromaRead) {
        if (int error = make_chroma_copies())
            return error;
    }
    vmafPlanes.mask = planes;
    for (int p = 0; p < 3; ++p) {
        if (!(planes & (1u << p)))
            continue;
        VmafPlanes::Plane &plane = vmafPlanes.planes[p];  // (its routes: choose_routes')
        if (p == 0) {  // the luma where CIEDE2000's passes read it: in the slots, or the context's copies
            plane.w = w;
            plane.h = h;
            plane.strideBytes = strideBytes;
            plane.planeBytes = planeBytes;
            plane.read = direct || luma_from_staging() ? VmafPlanes::Plane::kInPlace : VmafPlanes::Plane::kContext;
            for (Slot &slot : slots)
                plane.from.emplace_back(slot_ref(slot), slot_dis(slot));
            continue;
        }
        // Cb and Cr at libvmaf's 4:2:0 size (VMAF's own chroma planes in VideoMetricsLab: w / 2 x h / 2), read
        // where they are in the GPU's own memory, else copied into it first.
        plane.w = (int)chroma.w;
        plane.h = (int)chroma.h;
        plane.strideBytes = chroma.strideBytes;
        plane.planeBytes = chroma.strideBytes * chroma.h;
        plane.read = chroma_in_staging() || gpu.uploadsInDeviceMemory ? VmafPlanes::Plane::kInPlace
                                                                      : VmafPlanes::Plane::kCopied;
        for (Slot &slot : slots) {  // ref U, ref V, dis U, dis V, planeBytes apart
            const Bound all = chroma_planes(slot);
            const VkDeviceSize ref = all.offset + (VkDeviceSize)(p - 1) * chroma.planeBytes;
            const VkDeviceSize dis = all.offset + (VkDeviceSize)(p + 1) * chroma.planeBytes;
            plane.from.emplace_back(Bound(all.buffer, ref, plane.planeBytes), Bound(all.buffer, dis, plane.planeBytes));
        }
    }
    if (int error = vmafPlanes.enable(build_env(), vmaf.logTable)) {
        vmafPlanes.mask = 0;
        for (VmafPlanes::Plane &plane : vmafPlanes.planes)
            plane.w = 0;
        return error;
    }
    return 0;
}

// --------------------------------------------------------------------- API

// Windows adapter identity for the same ordinal used by vv_device and vv_create.
// Zero means the loader or driver could not provide a usable adapter LUID.
VV_EXPORT uint64_t vv_device_luid(int index)
{
    InstanceApi *api = instance_api();
    if (!api || !api->vkGetPhysicalDeviceProperties2 || index < 0)
        return 0;
    const auto devices = physical_devices(api);
    if ((size_t)index >= devices.size())
        return 0;
    VkPhysicalDeviceIDProperties ids = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES };
    VkPhysicalDeviceProperties2 properties = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
    properties.pNext = &ids;
    api->vkGetPhysicalDeviceProperties2(devices[(size_t)index], &properties);
    uint64_t luid = 0;
    static_assert(sizeof(luid) == VK_LUID_SIZE, "unexpected adapter ID size");
    if (ids.deviceLUIDValid)
        memcpy(&luid, ids.deviceLUID, sizeof(luid));
    return luid;
}

// The GPUs Vulkan lists; the index is what vv_create takes. Returns how many
// there are, or a negative error. `flags`: 1 = usable (64-bit integers),
// 2 = has double.
VV_EXPORT int vv_device(int index, char *name, int nameBytes, uint32_t *vendor, uint32_t *type, uint32_t *flags)
{
    InstanceApi *api = instance_api();
    if (!api)
        return -1;
    std::vector<VkPhysicalDevice> devices = physical_devices(api);
    if (index >= 0 && index < (int)devices.size()) {
        VkPhysicalDeviceProperties properties;
        api->vkGetPhysicalDeviceProperties(devices[(size_t)index], &properties);
        VkPhysicalDeviceFeatures features;
        api->vkGetPhysicalDeviceFeatures(devices[(size_t)index], &features);
        if (name && nameBytes > 0) {
            strncpy(name, properties.deviceName, (size_t)nameBytes - 1);
            name[nameBytes - 1] = 0;
        }
        if (vendor) *vendor = properties.vendorID;
        if (type) *type = (uint32_t)properties.deviceType;
        if (flags) *flags = (features.shaderInt64 ? 1u : 0u) | (features.shaderFloat64 ? 2u : 0u);
    }
    return (int)devices.size();
}

// `flags`: bits 8-15 = frames in flight (0: 3).
// Bits 16-18 leave out motion, VIF or ADM, and bits 20-27 all but the first
// N passes of VIF and ADM, to time the others. Bit 19: the frames come from
// GPU memory a decoder shares (vv_shared_next, vv_export); with it, bit 2:
// VMAF v1's pictures read where the decoder left them (vv_pictures, where
// the context can: vv_pictures_mode), bit 3: each slot's planes in two
// buffers, one for each decoder (vv_export_part). Bit 1: VMAF v1's pictures
// are to be converted (vv_v1_convert, vv_convert_source), so copied out of
// the slots rather than read there. Bit 4 (vv_create_v1, with bits 16 and
// 18, not with the conversion or a decoder's textures): metrics of the chroma
// alone (VMAF on Cb and Cr, SpEED): the luma has no room on the GPU or in the
// slots, and is not given: vv_submit, vv_staging and vv_shared_host_plane are
// refused, and a decoder writes vv_shared_chroma's planes only.
// A context made by `init`, or nullptr and its error.
template <typename Init> static int make_context(vv_context **out, Init init)
{
    vv_context *context = new vv_context();
    const int error = init(*context);
    if (error)
        delete context;
    *out = error ? nullptr : context;
    return error;
}

VV_EXPORT int vv_create(vv_context **out, int device, int width, int height, int bitDepth, int flags)
{
    return make_context(out, [&](vv_context &c) { return c.init(device, width, height, bitDepth, flags); });
}

VV_EXPORT void vv_destroy(vv_context *context) { delete context; }

VV_EXPORT const char *vv_error() { return g_error.c_str(); }

// The commit of libvmaf-fast the library was built from (as libvmaf's
// vmaf_version() gives its own), "unknown" when built outside the script.
#ifndef VV_COMMIT
#define VV_COMMIT "unknown"
#endif
VV_EXPORT const char *vv_version() { return VV_COMMIT; }

// GPU `device`'s memory (vv_device's index) that this process uses and may use, summed over its own heaps
// (VK_EXT_memory_budget: the process's use, and the driver's budget, which the OS lowers as other programs need the
// memory), and the bytes of the process's buffers that had to go in other memory, the GPU's being full. Windows
// rarely refuses the GPU's own memory (it pages it out instead), so `used` above `budget` is the usual sign of work
// too big for the GPU. Returns 0, or -1 where the driver reports no budget. Any thread may call it.
VV_EXPORT int vv_memory(int device, uint64_t *used, uint64_t *budget, uint64_t *spilled)
{
    InstanceApi *api = instance_api();
    if (!api || !api->vkGetPhysicalDeviceMemoryProperties2)
        return -1;
    const std::vector<VkPhysicalDevice> devices = physical_devices(api);
    if (device < 0 || device >= (int)devices.size())
        return -1;
    const VkPhysicalDevice physical = devices[(size_t)device];
    uint32_t count = 0;
    api->vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> listed(count);
    api->vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, listed.data());
    const bool reported = std::any_of(listed.begin(), listed.begin() + count, [](const VkExtensionProperties &e) {
        return strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
    });
    if (!reported)
        return -1;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT heaps = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT };
    VkPhysicalDeviceMemoryProperties2 properties = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2 };
    properties.pNext = &heaps;
    api->vkGetPhysicalDeviceMemoryProperties2(physical, &properties);
    *used = *budget = 0;
    for (uint32_t heap = 0; heap < properties.memoryProperties.memoryHeapCount; ++heap) {
        if (properties.memoryProperties.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            *used += heaps.heapUsage[heap];
            *budget += heaps.heapBudget[heap];
        }
    }
    *spilled = g_spilled;
    return 0;
}

// The next frame pair's luma planes (16-bit little-endian samples above 8
// bits). `score` 0: only motion is calculated for the frame (libvmaf's
// n_subsample), and `distorted` may be null.
VV_EXPORT int vv_submit(vv_context *context, const uint8_t *reference, ptrdiff_t referenceStride,
                        const uint8_t *distorted, ptrdiff_t distortedStride, int score)
{
    return context->submit(reference, referenceStride, distorted, distortedStride, score != 0);
}

// The memory to write the next pair's luma planes to (rows *stride bytes
// apart), and vv_commit to score them: vv_submit without its copy. Only to
// write: on a discrete GPU it can be the GPU's own memory, across PCIe,
// which the CPU reads very slowly.
VV_EXPORT int vv_staging(vv_context *context, uint8_t **reference, uint8_t **distorted, uint32_t *stride)
{
    return context->next_staging(reference, distorted, stride);
}

VV_EXPORT int vv_commit(vv_context *context, int score) { return context->commit(score != 0); }

// For a context made with flag bit 19: a decoder's timeline semaphore (an
// opaque Win32 handle of a VkSemaphore of the same GPU and driver, exported
// by Vulkan), which its copies into the slots signal. The caller closes the
// handle. 0, or negative (-4: the device takes no timeline semaphores; the
// decoder then waits for its copies before vv_commit, as without).
VV_EXPORT int vv_import_timeline(vv_context *context, void *handle)
{
    return context->import_timeline(handle);
}

// The next vv_commit's frame is in its slot once the imported timeline
// semaphore reaches `value` (the decoder's last copy of it): the context's
// submit thread submits its work then, and the caller need not wait.
VV_EXPORT int vv_commit_after(vv_context *context, uint64_t value)
{
    return context->commit_after(value);
}

// For a context made with flag bit 19 (frames from GPU memory): the staging
// buffer the next pair's luma planes (with flag bit 4 none: its buffers have
// no room for them) are to be written into by the API that
// imported it -- *slot says which (they take turns), the reference's rows
// start at offset 0 and the distorted's at *disOffset, *stride bytes apart
// (in split mode, flag bit 3: at *disOffset, 0, of its own buffer,
// vv_export_part's part 1). Once they are written (and that API has finished
// writing), vv_commit.
// Returns how many slots there are. A context reading a decoder's pictures
// (vv_pictures) begins each frame here too, but its buffers hold no planes
// (they are 4096 bytes): nothing may be written into them.
VV_EXPORT int vv_shared_next(vv_context *context, int *slot, uint32_t *stride, uint32_t *disOffset)
{
    return context->shared_next(slot, stride, disOffset);
}

// The frame begun's pictures where a decoder left them (a context made with
// flag bit 2 -- vv_pictures_mode says whether it takes them): each its
// texture's KMT handle (a Direct3D 11 texture shared without a mutex), the
// texture's size and its first sample's place in it, NV12 (8-bit) or P010
// (10-bit, the samples' bits at the top). Instead of the frame's planes in
// the slot's staging buffer: the pictures must stay as they are until the
// frame is done -- and the reference until the next frame is (its motion).
VV_EXPORT int vv_pictures(vv_context *context, void *reference, uint32_t referenceW, uint32_t referenceH,
                          int referenceX, int referenceY, void *distorted, uint32_t distortedW, uint32_t distortedH,
                          int distortedX, int distortedY)
{
    return context->set_pictures(reference, referenceW, referenceH, referenceX, referenceY, distorted, distortedW,
                                 distortedH, distortedX, distortedY);
}

// 1 if the context takes its frames' pictures from a decoder's textures
// (vv_pictures), else 0.
VV_EXPORT int vv_pictures_mode(vv_context *context) { return context->pictures_mode(); }

// One of a slot's staging buffers as a Win32 handle another API on this GPU
// imports (an opaque Win32 handle of a dedicated allocation of *bytes: CUDA's
// cuImportExternalMemory, or Vulkan's VkImportMemoryWin32HandleInfoKHR with
// what vv_shared_device gives): part 0 the slot's buffer, which holds both
// videos' planes; in split mode (flag bit 3) part 0 the reference's and
// part 1 the distorted's, laid out alike. The caller closes the handle once
// it has imported it; the memory lives as long as the context.
VV_EXPORT int vv_export_part(vv_context *context, int slot, int part, void **handle, uint64_t *bytes)
{
    return context->export_part(slot, part, handle, bytes);
}

// vv_export_part's part 0.
VV_EXPORT int vv_export(vv_context *context, int slot, void **handle, uint64_t *bytes)
{
    return context->export_part(slot, 0, handle, bytes);
}

// For a context made with flag bit 19: what another Vulkan device must match
// to import the staging buffers vv_export gives -- the GPU and driver
// (VkPhysicalDeviceIDProperties' deviceUUID and driverUUID, 16 bytes each:
// Vulkan imports an opaque handle only where both are the exporter's) -- and
// the memory type they were allocated from, the index the importer allocates
// with (the same GPU and driver list the same types).
VV_EXPORT int vv_shared_device(vv_context *context, uint8_t *deviceUuid, uint8_t *driverUuid, uint32_t *memoryType)
{
    return context->shared_device(deviceUuid, driverUuid, memoryType);
}

// Waits for every submitted frame.
VV_EXPORT int vv_flush(vv_context *context) { return context->flush(); }

// VMAF v1's CAMBI of the distorted frames on the GPU, for a context made by
// vv_create_v1, before its first frame. `options`: cambi_high_res_speedup,
// cambi_vis_lum_threshold, cambi_max_val, the topk in effect, window_size,
// tvi_threshold, max_log_contrast, the eotf in effect (0 bt1886, 1 pq), and
// test flags: 1 pools every scale on the CPU (0: only where the GPU's sum is
// not exact in a double), 2 counts the c-values pixel by pixel (CVALUES, not
// CVALUES_SLIDE): nine doubles. -4 for options it does
// not calculate (max_log_contrast other than 2).
// This and the context's other starts (vv_v1_speed, vv_v1_convert,
// vv_v1_ciede, vv_v1_ms_ssim): one that fails while it makes its part (a
// shader the driver does not compile, no memory left) ends the context:
// vv_error says why, every later start and frame is refused (with the same
// error, unless a check of the call's own arguments or order comes first),
// and only vv_destroy is left to call. One refused for its options, the
// pictures' size or the order of the calls leaves the context as it was.
VV_EXPORT int vv_v1_cambi(vv_context *context, const double *options)
{
    return context->start_metric("cambi", 1, options, 9);
}
// Every frame's CAMBI score (cambi.c's, with cambi_max_val), after vv_flush;
// NaN for a frame that was not scored. Returns the number of frames, or -5
// when a frame has a sample above its bit depth's largest (as cambi.c fails).
VV_EXPORT int vv_v1_cambi_scores(vv_context *context, double *out, unsigned frames)
{
    return context->cambi_scores(-1, out, frames);
}

// For tests and benchmarks of a context made with flag bit 19 (frames from
// GPU memory): a slot's staging buffer filled with these two luma planes
// (rows of the context's stride, as vv_shared_next describes them), as a
// decoder would write them. In a context that converts its pictures: with
// these two source pictures, each with its planes as vv_convert_source
// describes them, from its first plane on.
VV_EXPORT int vv_test_fill_slot(vv_context *context, int slot, const uint8_t *reference, const uint8_t *distorted)
{
    return context->test_fill_slot(slot, reference, distorted);
}

// The same for the chroma: a slot's four chroma planes, laid out as
// vv_shared_chroma describes them (4 * *spacing bytes from *offset).
VV_EXPORT int vv_test_fill_chroma(vv_context *context, int slot, const uint8_t *chroma)
{
    return context->test_fill_chroma(slot, chroma);
}

// VMAF v1's SpEED chroma on the GPU (and libvmaf's est_params on the CPU,
// v1_speed.c), for a context made by vv_create_v1, before its first frame;
// its frames then go in with vv_submit_v1 (or, from a decoder, their chroma
// with vv_chroma_staging). `options`: speed_kernelscale, speed_prescale,
// 1 if speed_prescale_method is bilinear (else 0), speed_sigma_nn,
// speed_nn_floor, speed_weight_var_mode, speed_max_val: seven doubles. -4
// for what it does not calculate (a prescale method other than bilinear, a
// bit depth picture_copy reads as 8 bits).
VV_EXPORT int vv_v1_speed(vv_context *context, const double *options)
{
    return context->start_metric("speed_chroma", 6, options, 7);
}

// The next frame pair, with its chroma: `planes` and `strides` of the
// reference's Y, U and V and of the distorted's (4:2:0; samples as
// vv_submit's). `score` as vv_submit's (the distorted's planes may then be null).
// A plane that no metric of the context reads may be null: both lumas where
// only SpEED and VMAF on Cb and Cr are calculated (flag bits 16 and 18 set),
// the reference's beside CAMBI.
VV_EXPORT int vv_submit_v1(vv_context *context, const uint8_t *const *planes, const ptrdiff_t *strides, int score)
{
    return context->submit_v1(planes, strides, score != 0);
}

// The HDR models' picture conversion (libvmaf's vmaf_picture_convert) on the
// GPU, for a context made by vv_create_v1 with flag bit 1 at the conversion's
// target size and 16 bits, after vv_v1_speed if SpEED is wanted and before
// the first frame: plans[0] the reference's, plans[1] the distorted's, as
// vmaf_picture_convert_gpu_plan gives them (words[i] 32-bit words each).
// Its frames then go in with vv_submit_v1 as the source pictures (4:2:0,
// more than 8 bits), or, with flag bit 19 too, a decoder copies them into the
// shared buffers (vv_convert_source). Not after CIEDE2000 or MS-SSIM (-3).
// -4 for a plan it does not run (the caller then converts on the CPU).
VV_EXPORT int vv_v1_convert(vv_context *context, const uint32_t *const *plans, const size_t *words)
{
    return context->start_feature([&] { return context->enable_convert(plans, words); });
}

// To check the conversion against libvmaf's (VideoMetricsLab does on a run's
// first frame): a source picture (`side` 0 the reference, 1 the distorted)
// through the context's conversion and read back -- the luma at out[0], the
// chroma at out[1] and out[2], rows outStrides[i] bytes apart. Waits for the
// frames in flight first.
VV_EXPORT int vv_test_convert(vv_context *context, int side, const uint16_t *const *planes, const ptrdiff_t *strides,
                              uint16_t *const *out, const ptrdiff_t *outStrides)
{
    return context->test_convert(side, planes, strides, out, outStrides);
}

// For a context made with flag bit 19 (frames from GPU memory) that converts
// its pictures (vv_v1_convert): where in each slot's shared buffer a decoder
// writes a side's source plane (`side` 0 the reference, 1 the distorted;
// `plane` 0 Y, 1 U, 2 V) -- from *offset, *width x *height 16-bit samples,
// rows packed (*width * 2 bytes apart). In split mode (flag bit 3) in the
// side's own buffer (vv_export_part's part `side`), else in the one. Its
// frames are then begun with vv_shared_next and committed with vv_commit or
// vv_commit_after, as a context that does not convert.
VV_EXPORT int vv_convert_source(vv_context *context, int side, int plane, uint64_t *offset, uint32_t *width,
                                uint32_t *height)
{
    return context->convert_source(side, plane, offset, width, height);
}

// For a frame begun with vv_staging or vv_shared_next, in a context with
// SpEED: where its four chroma planes go before vv_commit -- the reference's
// U and V, then the distorted's, at planes[0..3], rows *stride bytes apart
// (w/2 x h/2 samples: 4:2:0's chroma as libvmaf takes it).
VV_EXPORT int vv_chroma_staging(vv_context *context, uint8_t **planes, uint32_t *stride)
{
    return context->chroma_staging(planes, stride);
}

// For a frame begun with vv_shared_next (a context made with flag bit 19):
// host memory for one of its luma planes -- `which` 0 the reference's, 1 the
// distorted's -- rows *stride bytes apart, written by the CPU instead of by
// the API that imported the slot (whose copy into the slot then carries only
// the other plane). vv_commit copies it into the slot on the GPU before the
// frame's passes. For a pair of which only one video is decoded on the GPU.
VV_EXPORT int vv_shared_host_plane(vv_context *context, int which, uint8_t **plane, uint32_t *stride)
{
    return context->shared_host_plane(which, plane, stride);
}

// For a context made with flag bit 19 (frames from GPU memory) with SpEED,
// or with CIEDE2000, MS-SSIM YUV or VMAF on Cb or Cr (vv_v1_ciede,
// vv_v1_ms_ssim 3, vv_v1_vmaf; even w and h, not split, not converting):
// where in each slot's staging buffer (the memory vv_export gives) the four
// chroma planes go -- the reference's U and V, then the distorted's, from
// *offset, *spacing bytes apart, rows *stride bytes apart (w/2 x h/2
// samples). In split mode (flag bit 3) each of the slot's two buffers
// (vv_export_part) holds its video's U and V there, from *offset. A decoder
// writes them there on the GPU, as the lumas; or the frame's go through
// vv_chroma_staging instead (not with VMAF on Cb or Cr, vv_v1_vmaf, which
// reads them here: the reference's every frame, scored or not).
VV_EXPORT int vv_shared_chroma(vv_context *context, uint64_t *offset, uint32_t *spacing, uint32_t *stride)
{
    return context->shared_chroma(offset, spacing, stride);
}

// Every frame's SpEED chroma scores, after vv_flush: three doubles per frame,
// libvmaf's speed_chroma_u_score, _v_score and _uv_score (with
// speed_chroma_max_val); NaN for a frame that was not scored. Returns the
// number of frames.
VV_EXPORT int vv_v1_speed_scores(vv_context *context, double *out, unsigned frames)
{
    return context->speed_scores(-1, out, frames);
}

// CIEDE2000 (libvmaf's ciede.c) of the frame pairs on the GPU, for a context
// made by vv_create_v1, before its first frame; its frames then go in with
// vv_submit_v1, 4:2:0 (the chroma w / 2 x h / 2 is read, as libvmaf's
// pictures). For CIEDE2000 alone, make the context with flag bits 16 and 18
// (no motion, no ADM). The score is ciede.c's within about 5e-5 (float
// arithmetic, shaders/ciede.slang). -4 for converted frames, or a decoder's
// whose chroma is not in the shared buffers (the caller scores those on the CPU).
VV_EXPORT int vv_v1_ciede(vv_context *context)
{
    return context->start_metric("ciede2000", 7, nullptr, 0);
}

// Every frame's CIEDE2000 score, after vv_flush; NaN for a frame that was
// not scored, +inf for identical pictures (as ciede.c). Returns the number
// of frames.
VV_EXPORT int vv_v1_ciede_scores(vv_context *context, double *out, unsigned frames)
{
    return context->ciede_scores(-1, out, frames);
}

// MS-SSIM (libvmaf's float_ms_ssim) of the frame pairs on the GPU: of the
// luma (planes 1), or of Y, Cb and Cr (3: its enable_chroma, the frames 4:2:0,
// of whose chroma libvmaf's w / 2 x h / 2 is read), for a context made by
// vv_create_v1, before its first frame; its frames then go in with vv_submit_v1
// (or, for the luma alone, vv_submit). For MS-SSIM alone, make the context with
// flag bits 16 and 18 (no motion, no ADM). The scores are float_ms_ssim's within about 1e-7 (float arithmetic,
// shaders/ms_ssim.slang). -4 for a context whose frames come from a decoder
// or are converted (the caller scores those on the CPU); -3 for pictures
// (or, with 3, chroma planes) too small for the five scales.
VV_EXPORT int vv_v1_ms_ssim(vv_context *context, int planes)
{
    return context->start_metric("ms_ssim", planes == 3 ? 7 : planes == 1 ? 1 : 0, nullptr, 0);
}

// Every frame's MS-SSIM of a plane (0 Y, 1 Cb, 2 Cr), after vv_flush, as
// float_ms_ssim's (not in dB); NaN for a frame that was not scored. Returns
// the number of frames.
VV_EXPORT int vv_v1_ms_ssim_scores(vv_context *context, double *out, unsigned frames, int plane)
{
    return context->ms_ssim_scores(plane, out, frames);
}

// VMAF v0.6.1's and NEG's features (vv_features') of the frame pairs' planes
// on the GPU, for a context made by vv_create_v1, before its first frame:
// `planes` a bit each, 1 Y, 2 Cb, 4 Cr; each plane as a VMAF context
// (vv_create) of its size scores it as its luma -- Cb and Cr at libvmaf's
// 4:2:0 size, w / 2 x h / 2 -- the same doubles. Its frames then go in with
// vv_submit_v1 (the reference's chroma every frame, for motion), or, from a
// decoder, its chroma as CIEDE2000's (vv_shared_chroma). For VMAF on planes
// alone, make the context with flag bits 16 and 18 (no VMAF v1 motion, no
// ADM). -4 for converted frames, a decoder's textures, or a decoder's chroma
// not in the shared buffers (the caller scores those on the CPU); -3 for
// chroma planes smaller than 32 x 32.
VV_EXPORT int vv_v1_vmaf(vv_context *context, unsigned planes)
{
    return context->start_metric("vmaf", planes, nullptr, 0);
}

// A frame's VMAF features of a plane (0 Y, 1 Cb, 2 Cr), as vv_features
// gives them, after vv_flush.
VV_EXPORT int vv_v1_vmaf_features(vv_context *context, int plane, unsigned index, double *out)
{
    return context->vmaf_features(plane, index, out);
}

// The YUV context's metrics by name (yuv_metrics.cpp's table): line `index`'s name, the sets of planes it is
// started on (a bit 1 << p for each set p of planes: 1 Y, 2 Cb, 4 Cr), the doubles its start takes, the doubles a
// frame its scores are, and 1 if it scores each plane apart. Returns the number of metrics (an index out of range
// writes nothing).
VV_EXPORT int vv_metric(int index, const char **name, unsigned *sets, int *options, int *values, int *byPlane)
{
    return metric_line(index, name, sets, options, values, byPlane);
}

// The kind of context a set of metrics (`names`, each on `planes`) takes: 0 a VMAF context (vv_create: VMAF on Y
// alone), 1 the YUV context (vv_create_v1, every other set in one context); -3 for a name not in the table, planes
// it is not started on, or a name given twice.
VV_EXPORT int vv_context_kind(const char *const *names, const unsigned *planes, int count)
{
    return context_kind(names, planes, count);
}

// A metric started by name (vv_metric's) on `planes` (1 Y, 2 Cb, 4 Cr), with its `count` options, in a context made
// by vv_create_v1 before its first frame: as its own export (vv_v1_cambi, vv_v1_speed, vv_v1_ciede, vv_v1_ms_ssim,
// vv_v1_vmaf), whose errors it gives.
VV_EXPORT int vv_v1_start(vv_context *context, const char *name, unsigned planes, const double *options, int count)
{
    return context->start_metric(name, planes, options, count);
}

// A metric's scores by name, after vv_flush: `frames` frames' values (vv_metric's count a frame), of `plane`
// (0 Y, 1 Cb, 2 Cr: one it was started on) for a metric that scores each plane apart, else -1. As its own export
// gives them: NaN for a frame not scored, but VMAF's features as vv_features' (an unscored frame's motion, its
// other features 0). Returns the number of frames.
VV_EXPORT int vv_scores(vv_context *context, const char *name, int plane, double *out, unsigned frames)
{
    return context->metric_scores(name, plane, out, frames);
}

// For tests: the context's GPU queue submissions (set-up's too) and the frames' fences waited for, so far.
VV_EXPORT int vv_counts(vv_context *context, uint64_t *submits, uint64_t *fenceWaits)
{
    *submits = context->gpu.submitted();
    *fenceWaits = context->fenceWaits;
    return 0;
}

// Profiling, for the speed work: started before the first frame, it times
// every pass on the GPU (timestamps; the passes run one after the other) and
// the CPU's steps. vv_profile_text writes what was summed so far, a line
// each: the name, the milliseconds in all, how many times.
VV_EXPORT int vv_profile(vv_context *context)
{
    return context->start_profile();
}

VV_EXPORT int vv_profile_text(vv_context *context, char *out, int bytes)
{
    return context->profile_text(out, bytes);
}

// A frame's features (kFeatures doubles), after vv_flush. Returns 1 when
// the frame was scored, 0 when only its motion was (the others are 0 then).
VV_EXPORT int vv_features(vv_context *context, unsigned index, double *out)
{
    return context->features(index, out);
}

// A frame's raw sums (kSlots 64-bit values), for tests: kept for the first
// kRawFrames (256) frames only, -3 for a later one.
VV_EXPORT int vv_sums(vv_context *context, unsigned index, uint64_t *out, int count)
{
    return context->frame_sums(index, out, count);
}

VV_EXPORT const char *vv_device_name(vv_context *context) { return context->device_name(); }

// A device buffer's first `bytes` bytes, after vv_flush; for tests. `which`:
// 0-2 admRows[0] to [2] and 10 admRows[3] (contrast masking's row sums, adm_dcm.slang's rowSums: cleared as a scored
// frame starts, so undefined before the first one, and always in a VMAF v1 context, which does not use them),
// 3 bandsRef[0], 4 bandsDis[0], 5 bandsRef[1], 6 bandsDis[1], 7 vifTmp, 8 the division table, 9 the logarithm table
// (two entries a word), 11 and 12 none, 13 bandsARef[0], 14 bandsADis[0], 15 bandsARef[1], 16 bandsADis[1]. 3-6 hold
// h, v, d (adm_hvd).
// 17-21: CAMBI's c-values of scale 0-4 (the last frame's, float bits), with vv_v1_cambi.
VV_EXPORT int vv_read_buffer(vv_context *context, int which, void *out, uint64_t bytes)
{
    return context->read_buffer(which, out, bytes);
}

// VMAF v1: a context that calculates ADM3 and motion3 as libvmaf's CPU code
// does (integer_adm.c, integer_motion.c). `options`: adm_norm_view_dist,
// adm_ref_display_height, adm_csf_mode, adm_noise_weight, adm_dlm_weight,
// adm_min_val, motion_max_val, motion_five_frame_window,
// motion_moving_average (nine doubles). Frames go in with vv_submit or
// vv_staging / vv_commit as for VMAF v0.6.1.
VV_EXPORT int vv_create_v1_ex(vv_context **out, int device, int width, int height, int bitDepth, int flags,
                              const double *options, int count);

VV_EXPORT int vv_create_v1(vv_context **out, int device, int width, int height, int bitDepth, int flags,
                           const double *options)
{
    return vv_create_v1_ex(out, device, width, height, bitDepth, flags, options, 9);
}

// vv_create_v1 with `count` options: its nine, then adm_skip_scale0 (the
// HDR VMAF models'; 0 where not given).
VV_EXPORT int vv_create_v1_ex(vv_context **out, int device, int width, int height, int bitDepth, int flags,
                              const double *options, int count)
{
    *out = nullptr;
    if (count < 9)
        return fail(-3, "VMAF v1: fewer options than its nine");
    return make_context(out, [&](vv_context &c) {
        return c.init_v1(device, width, height, bitDepth, flags, options, count);
    });
}

// Every frame's VMAF v1 features, after vv_flush: six doubles per frame --
// adm3, aim, adm2 (0 for a frame that was not scored), motion3, motion2 and
// the motion SAD score. Motion as libvmaf's flush() of integer_motion.c
// derives it from all the frames' SAD scores. Returns the number of frames.
VV_EXPORT int vv_features_v1(vv_context *context, double *out, unsigned frames)
{
    return context->features_v1(out, frames);
}
