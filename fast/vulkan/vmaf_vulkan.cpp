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
// This file holds the context's set-up (init, from settings.h's flags and
// knobs) and its teardown; c_api.cpp holds the exported C API (vv_*). The rest
// of the engine, by concern: vk_loader (Vulkan's instance and function tables), device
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
    cpuMotion = f.cpuMotion;
    if (cpuMotion && (v1 || !gpu.subgroupSums))
        return fail(-3, "motion as libvmaf's CPU code (flag bit 5) is for VMAF v0.6.1, on a GPU with subgroup sums");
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
        if (cpuMotion) {  // each slot's previous reference: the frame before's, in the slot before
            const size_t count = slots.size();
            PassBuilder::Stand previous{ nullptr, {} };
            for (size_t i = 0; i < count; ++i)
                previous.slots.push_back(Bound(&slots[(i + count - 1) % count].staging));
            for (const Buffer &kept : vmafV1.picPrev) {
                previous.buffer = &kept;
                builder.stands.push_back(previous);
            }
        }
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
    return vmaf.create_buffers(gpu, vmaf_shared(), w, h, planeBytes, v1, direct, skip, cpuMotion);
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
    // Motion that reads the previous frames in their slots: a slot's stay as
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
                     [this] { return compile_pipelines(); }, cpuMotion ? vmafV1.picPrev : nullptr };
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
