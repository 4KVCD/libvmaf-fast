// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// The exported C API (vv_*) of vmaf_vulkan.dll / vmaf_vulkan.dylib.
#include "context.h"

#ifdef _WIN32
#define VV_EXPORT extern "C" __declspec(dllexport)
#else
#define VV_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#define REQUIRE_CONTEXT(context) \
    do { \
        if (!(context)) \
            return fail(-3, "null context"); \
    } while (0)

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
// Bit 5 (vv_create alone): VMAF v0.6.1's motion and ADM as libvmaf's CPU code
// calculates them, not as its CUDA code, for scores as libvmaf's CPU ones.
// Motion: the blur of two frames' difference, not the difference of two
// blurred frames, each rounded (they differ most above 10 bits). ADM: the
// denominator's rows each rounded once, not every 32 threads' part of one
// (they differ in a last digit, in nearly flat pictures). Refused (-3) on a
// GPU without subgroup sums.
// A context made by `init`, or nullptr and its error.
template <typename Init> static int make_context(vv_context **out, Init init)
{
    if (!out)
        return fail(-3, "null output pointer");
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
    uint64_t totalUsed = 0, totalBudget = 0;
    for (uint32_t heap = 0; heap < properties.memoryProperties.memoryHeapCount; ++heap) {
        if (properties.memoryProperties.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            totalUsed += heaps.heapUsage[heap];
            totalBudget += heaps.heapBudget[heap];
        }
    }
    if (used) *used = totalUsed;
    if (budget) *budget = totalBudget;
    if (spilled) *spilled = g_spilled;
    return 0;
}

// The next frame pair's luma planes (16-bit little-endian samples above 8
// bits). `score` 0: only motion is calculated for the frame (libvmaf's
// n_subsample), and `distorted` may be null.
VV_EXPORT int vv_submit(vv_context *context, const uint8_t *reference, ptrdiff_t referenceStride,
                        const uint8_t *distorted, ptrdiff_t distortedStride, int score)
{
    REQUIRE_CONTEXT(context);
    return context->submit(reference, referenceStride, distorted, distortedStride, score != 0);
}

// The memory to write the next pair's luma planes to (rows *stride bytes
// apart), and vv_commit to score them: vv_submit without its copy. Only to
// write: on a discrete GPU it can be the GPU's own memory, across PCIe,
// which the CPU reads very slowly.
VV_EXPORT int vv_staging(vv_context *context, uint8_t **reference, uint8_t **distorted, uint32_t *stride)
{
    REQUIRE_CONTEXT(context);
    return context->next_staging(reference, distorted, stride);
}

VV_EXPORT int vv_commit(vv_context *context, int score)
{
    REQUIRE_CONTEXT(context);
    return context->commit(score != 0);
}

// For a context made with flag bit 19: a decoder's timeline semaphore (an
// opaque Win32 handle of a VkSemaphore of the same GPU and driver, exported
// by Vulkan), which its copies into the slots signal. The caller closes the
// handle. 0, or negative (-4: the device takes no timeline semaphores; the
// decoder then waits for its copies before vv_commit, as without).
VV_EXPORT int vv_import_timeline(vv_context *context, void *handle)
{
    REQUIRE_CONTEXT(context);
    return context->import_timeline(handle);
}

// The next vv_commit's frame is in its slot once the imported timeline
// semaphore reaches `value` (the decoder's last copy of it): the context's
// submit thread submits its work then, and the caller need not wait.
VV_EXPORT int vv_commit_after(vv_context *context, uint64_t value)
{
    REQUIRE_CONTEXT(context);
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
    REQUIRE_CONTEXT(context);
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
    REQUIRE_CONTEXT(context);
    return context->set_pictures(reference, referenceW, referenceH, referenceX, referenceY, distorted, distortedW,
                                 distortedH, distortedX, distortedY);
}

// 1 if the context takes its frames' pictures from a decoder's textures
// (vv_pictures), else 0.
VV_EXPORT int vv_pictures_mode(vv_context *context) { return context ? context->pictures_mode() : 0; }

// One of a slot's staging buffers as a Win32 handle another API on this GPU
// imports (an opaque Win32 handle of a dedicated allocation of *bytes: CUDA's
// cuImportExternalMemory, or Vulkan's VkImportMemoryWin32HandleInfoKHR with
// what vv_shared_device gives): part 0 the slot's buffer, which holds both
// videos' planes; in split mode (flag bit 3) part 0 the reference's and
// part 1 the distorted's, laid out alike. The caller closes the handle once
// it has imported it; the memory lives as long as the context.
VV_EXPORT int vv_export_part(vv_context *context, int slot, int part, void **handle, uint64_t *bytes)
{
    REQUIRE_CONTEXT(context);
    return context->export_part(slot, part, handle, bytes);
}

// vv_export_part's part 0.
VV_EXPORT int vv_export(vv_context *context, int slot, void **handle, uint64_t *bytes)
{
    REQUIRE_CONTEXT(context);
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
    REQUIRE_CONTEXT(context);
    return context->shared_device(deviceUuid, driverUuid, memoryType);
}

// Waits for every submitted frame.
VV_EXPORT int vv_flush(vv_context *context)
{
    REQUIRE_CONTEXT(context);
    return context->flush();
}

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
    REQUIRE_CONTEXT(context);
    return context->start_metric("cambi", 1, options, 9);
}

// CAMBI of an encode whose bit depth is not the frames' (cambi.c's
// enc_bitdepth), for a context with CAMBI (vv_v1_cambi), before its first
// frame. 8: an 8-bit encode given at a higher bit depth, which cambi.c
// anti-dithers as it does any encode below 10 bits; the context's own bit
// depth: cambi.c's default (what the context does without this call). -3 when
// CAMBI is not calculated in this context or a frame was submitted, -4 for any
// other bit depth.
VV_EXPORT int vv_v1_cambi_encode_depth(vv_context *context, int bitDepth)
{
    REQUIRE_CONTEXT(context);
    return context->cambi_encode_depth(bitDepth);
}

// Every frame's CAMBI score (cambi.c's, with cambi_max_val), after vv_flush;
// NaN for a frame that was not scored. Returns the number of frames, or -5
// when a frame has a sample above its bit depth's largest (as cambi.c fails).
VV_EXPORT int vv_v1_cambi_scores(vv_context *context, double *out, unsigned frames)
{
    REQUIRE_CONTEXT(context);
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
    REQUIRE_CONTEXT(context);
    return context->test_fill_slot(slot, reference, distorted);
}

// The same for the chroma: a slot's four chroma planes, laid out as
// vv_shared_chroma describes them (4 * *spacing bytes from *offset).
VV_EXPORT int vv_test_fill_chroma(vv_context *context, int slot, const uint8_t *chroma)
{
    REQUIRE_CONTEXT(context);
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
    REQUIRE_CONTEXT(context);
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
    REQUIRE_CONTEXT(context);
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
    REQUIRE_CONTEXT(context);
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
    REQUIRE_CONTEXT(context);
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
    REQUIRE_CONTEXT(context);
    return context->convert_source(side, plane, offset, width, height);
}

// For a frame begun with vv_staging or vv_shared_next, in a context with
// SpEED: where its four chroma planes go before vv_commit -- the reference's
// U and V, then the distorted's, at planes[0..3], rows *stride bytes apart
// (w/2 x h/2 samples: 4:2:0's chroma as libvmaf takes it).
VV_EXPORT int vv_chroma_staging(vv_context *context, uint8_t **planes, uint32_t *stride)
{
    REQUIRE_CONTEXT(context);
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
    REQUIRE_CONTEXT(context);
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
    REQUIRE_CONTEXT(context);
    return context->shared_chroma(offset, spacing, stride);
}

// Every frame's SpEED chroma scores, after vv_flush: three doubles per frame,
// libvmaf's speed_chroma_u_score, _v_score and _uv_score (with
// speed_chroma_max_val); NaN for a frame that was not scored. Returns the
// number of frames.
VV_EXPORT int vv_v1_speed_scores(vv_context *context, double *out, unsigned frames)
{
    REQUIRE_CONTEXT(context);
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
    REQUIRE_CONTEXT(context);
    return context->start_metric("ciede2000", 7, nullptr, 0);
}

// Every frame's CIEDE2000 score, after vv_flush; NaN for a frame that was
// not scored, +inf for identical pictures (as ciede.c). Returns the number
// of frames.
VV_EXPORT int vv_v1_ciede_scores(vv_context *context, double *out, unsigned frames)
{
    REQUIRE_CONTEXT(context);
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
    REQUIRE_CONTEXT(context);
    return context->start_metric("ms_ssim", planes == 3 ? 7 : planes == 1 ? 1 : 0, nullptr, 0);
}

// Every frame's MS-SSIM of a plane (0 Y, 1 Cb, 2 Cr), after vv_flush, as
// float_ms_ssim's (not in dB); NaN for a frame that was not scored. Returns
// the number of frames.
VV_EXPORT int vv_v1_ms_ssim_scores(vv_context *context, double *out, unsigned frames, int plane)
{
    REQUIRE_CONTEXT(context);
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
    REQUIRE_CONTEXT(context);
    return context->start_metric("vmaf", planes, nullptr, 0);
}

// A frame's VMAF features of a plane (0 Y, 1 Cb, 2 Cr), as vv_features
// gives them, after vv_flush.
VV_EXPORT int vv_v1_vmaf_features(vv_context *context, int plane, unsigned index, double *out)
{
    REQUIRE_CONTEXT(context);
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
    REQUIRE_CONTEXT(context);
    return context->start_metric(name, planes, options, count);
}

// A metric's scores by name, after vv_flush: `frames` frames' values (vv_metric's count a frame), of `plane`
// (0 Y, 1 Cb, 2 Cr: one it was started on) for a metric that scores each plane apart, else -1. As its own export
// gives them: NaN for a frame not scored, but VMAF's features as vv_features' (an unscored frame's motion, its
// other features 0). Returns the number of frames.
VV_EXPORT int vv_scores(vv_context *context, const char *name, int plane, double *out, unsigned frames)
{
    REQUIRE_CONTEXT(context);
    return context->metric_scores(name, plane, out, frames);
}

// For tests: the context's GPU queue submissions (set-up's too) and the frames' fences waited for, so far.
VV_EXPORT int vv_counts(vv_context *context, uint64_t *submits, uint64_t *fenceWaits)
{
    REQUIRE_CONTEXT(context);
    if (submits) *submits = context->gpu.submitted();
    if (fenceWaits) *fenceWaits = context->fenceWaits;
    return 0;
}

// Profiling, for the speed work: started before the first frame, it times
// every pass on the GPU (timestamps; the passes run one after the other) and
// the CPU's steps. vv_profile_text writes what was summed so far, a line
// each: the name, the milliseconds in all, how many times.
VV_EXPORT int vv_profile(vv_context *context)
{
    REQUIRE_CONTEXT(context);
    return context->start_profile();
}

VV_EXPORT int vv_profile_text(vv_context *context, char *out, int bytes)
{
    REQUIRE_CONTEXT(context);
    return context->profile_text(out, bytes);
}

// A frame's features (kFeatures doubles), after vv_flush. Returns 1 when
// the frame was scored, 0 when only its motion was (the others are 0 then).
VV_EXPORT int vv_features(vv_context *context, unsigned index, double *out)
{
    REQUIRE_CONTEXT(context);
    return context->features(index, out);
}

// A frame's raw sums (kSlots 64-bit values), for tests: kept for the first
// kRawFrames (256) frames only, -3 for a later one.
VV_EXPORT int vv_sums(vv_context *context, unsigned index, uint64_t *out, int count)
{
    REQUIRE_CONTEXT(context);
    return context->frame_sums(index, out, count);
}

VV_EXPORT const char *vv_device_name(vv_context *context) { return context ? context->device_name() : ""; }

// A device buffer's first `bytes` bytes, after vv_flush; for tests. `which`:
// 0-2 admRows[0] to [2] and 10 admRows[3] (contrast masking's row sums, adm_dcm.slang's rowSums: cleared as a scored
// frame starts, so undefined before the first one, and always in a VMAF v1 context, which does not use them),
// 3 bandsRef[0], 4 bandsDis[0], 5 bandsRef[1], 6 bandsDis[1], 7 vifTmp, 8 the division table, 9 the logarithm table
// (two entries a word), 11 and 12 none, 13 bandsARef[0], 14 bandsADis[0], 15 bandsARef[1], 16 bandsADis[1]. 3-6 hold
// h, v, d (adm_hvd).
// 17-21: CAMBI's c-values of scale 0-4 (the last frame's, float bits), with vv_v1_cambi.
VV_EXPORT int vv_read_buffer(vv_context *context, int which, void *out, uint64_t bytes)
{
    REQUIRE_CONTEXT(context);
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
    if (!out)
        return fail(-3, "null output pointer");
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
    REQUIRE_CONTEXT(context);
    return context->features_v1(out, frames);
}
