// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// The C API's work, as vv_context's methods: each is one export's (vmaf_vulkan.cpp, which describes them), in the
// order the exports are listed there.
#include "context.h"

int vv_context::next_staging(uint8_t **reference, uint8_t **distorted, uint32_t *stride)
{
    *stride = strideBytes;
    if (shared)
        return fail(-3, "this context takes its frames from GPU memory");
    if (conversion.on)
        return fail(-3, "this context converts its pictures: they go in with vv_submit_v1");
    if (chromaOnly)
        return fail(-3, "this context takes no luma (flag bit 4): its frames go in with vv_submit_v1");
    return staging(reference, distorted);
}

int vv_context::import_timeline(void *handle)
{
    if (!shared)
        return fail(-3, "this context takes its frames from host memory");
    if (!gpu.timelines)
        return fail(-4, "this GPU's Vulkan takes no timeline semaphores from other APIs");
    return submitter.import_timeline(handle, slots);
}

int vv_context::commit_after(uint64_t value)
{
    if (!submitter.imported())
        return fail(-3, "no timeline semaphore is imported");
    submitter.commit_after(value);
    return 0;
}

int vv_context::shared_next(int *slot, uint32_t *stride, uint32_t *distortedOffset)
{
    if (!shared)
        return fail(-3, "this context takes its frames from host memory");
    uint8_t *unused[2];
    if (int error = staging(&unused[0], &unused[1]))
        return error;
    *slot = (int)nextSlot;
    *stride = strideBytes;
    *distortedOffset = disOffset;  // where the distorted plane starts
    return (int)slots.size();
}

int vv_context::pictures_mode()
{
    return pictures ? 1 : 0;
}

int vv_context::export_part(int slot, int part, void **handle, uint64_t *bytes)
{
    if (int error = ended())
        return error;
    if (!shared || slot < 0 || slot >= (int)slots.size() || part < 0
        || part > (split ? 1 : 0))
        return fail(-3, "no such shared buffer");
    const Slot &exported = slots[(size_t)slot];
    const Buffer &buffer = part ? exported.stagingDis : exported.staging;
    VkMemoryGetWin32HandleInfoKHR info = { VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR };
    info.memory = buffer.memory;
    info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    HANDLE win32 = nullptr;
    VkResult result = gpu.getMemoryHandle(gpu.device, &info, &win32);
    if (result != VK_SUCCESS)
        return fail(-1, "vkGetMemoryWin32HandleKHR failed (" + std::to_string(result) + ")");
    *handle = win32;
    *bytes = buffer.allocation;
    return 0;
}

int vv_context::shared_device(uint8_t *deviceUuid, uint8_t *driverUuid, uint32_t *memoryType)
{
    if (!shared)
        return fail(-3, "this context takes its frames from host memory");
    memcpy(deviceUuid, gpu.deviceUuid, VK_UUID_SIZE);
    memcpy(driverUuid, gpu.driverUuid, VK_UUID_SIZE);
    *memoryType = slots[0].staging.memoryType;
    return 0;
}

int vv_context::cambi_encode_depth(int bitDepth)
{
    if (int error = ended())
        return error;
    if (!cambi.on)
        return fail(-3, "CAMBI is not calculated in this context");
    if (frames)
        return fail(-3, "CAMBI's encode bit depth is set before the first frame");
    if (bitDepth != 8 && bitDepth != bpc)
        return fail(-4, "CAMBI: the encode bit depth is 8 or the frames' own");
    cambi.set_encode_depth(bitDepth);
    return 0;
}

int vv_context::cambi_scores(int, double *out, unsigned frames)
{
    if (!cambi.on)
        return fail(-3, "CAMBI is not calculated in this context");
    const unsigned n = (unsigned)std::min<size_t>(frames, records.size());
    for (unsigned i = 0; i < n; ++i) {
        out[i] = NAN;
        if (!records[i].scored)
            continue;
        if (records[i].cambiError == -5)
            return fail(-5, "CAMBI: frame " + std::to_string(i) + " has a sample above its bit depth's largest");
        if (records[i].cambiError == -6)
            return fail(-6, "CAMBI: frame " + std::to_string(i) + "'s top k is not exact in a double");
        out[i] = records[i].cambi;
    }
    return (int)records.size();
}

int vv_context::test_fill_slot(int slot, const uint8_t *reference, const uint8_t *distorted)
{
    if (int error = ended())
        return error;
    if (!shared || slot < 0 || slot >= (int)slots.size())
        return fail(-3, "no such shared buffer");
    if (pictures)  // (the staging buffers are then a few bytes)
        return fail(-3, "this context reads the pictures where a decoder left them (vv_pictures)");
    if (chromaOnly)
        return fail(-3, "this context takes no luma (flag bit 4)");
    if (conversion.on) {  // each side's source picture, where convert_source says
        for (int side = 0; side < 2; ++side) {
            Slot &to = slots[(size_t)slot];
            if (int error = upload(side ? dis_buffer(to) : to.staging, side ? distorted : reference,
                                   conversion.convert_side_bytes(side), shared_source_offset(side)))
                return error;
        }
        return 0;
    }
    std::vector<uint8_t> planes((size_t)disOffset + planeBytes);
    memcpy(planes.data(), reference, planeBytes);
    memcpy(planes.data() + disOffset, distorted, planeBytes);
    return upload(slots[(size_t)slot].staging, planes.data(), planes.size());
}

int vv_context::test_fill_chroma(int slot, const uint8_t *chroma)
{
    if (int error = ended())
        return error;
    if (!chroma_in_staging())  // (all four planes in the slot's one staging buffer)
        return fail(-3, "no chroma in the shared buffers");
    uint64_t offset;
    uint32_t spacing, stride;
    if (int error = shared_chroma(&offset, &spacing, &stride))
        return error;
    if (slot < 0 || slot >= (int)slots.size())
        return fail(-3, "no such shared buffer");
    return upload(slots[(size_t)slot].staging, chroma, 4 * (size_t)spacing, offset);
}

int vv_context::convert_source(int side, int plane, uint64_t *offset, uint32_t *width, uint32_t *height)
{
    if (!shared || !conversion.on)
        return fail(-3, "no converted pictures in the shared buffers");
    if (side < 0 || side > 1 || plane < 0 || plane > 2)
        return fail(-3, "no such plane");
    const Conversion::ConvertSide &c = conversion.convertSides[side];
    *offset = shared_source_offset(side) + c.planeOffset[plane] - c.planeOffset[0];
    *width = c.planeW[plane];
    *height = c.planeH[plane];
    return 0;
}

int vv_context::chroma_staging(uint8_t **planes, uint32_t *stride)
{
    if (int error = ended())
        return error;
    if (!speed.on)
        return fail(-3, "SpEED is not calculated in this context");
    if (!pending)
        return fail(-3, "no frame was started");
    if (shared && vmafPlanes.reads_chroma())  // (its passes read the chroma in the shared buffers, every frame)
        return fail(-3, "VMAF on Cb and Cr reads this context's chroma in the shared buffers (vv_shared_chroma)");
    if (pictures)
        return fail(-3, "this context reads the pictures where a decoder left them (vv_pictures)");
    if (conversion.on || convertsShared)
        return fail(-3, "this context converts its pictures: their chroma is the conversion's");
    const size_t slotIndex = (size_t)(pending - slots.data());
    SpeedFeature::SlotPart &part = speed.slotParts[slotIndex];
    uint8_t *chromaBuf = (uint8_t *)speed.chroma_buffer(slotIndex, chroma).mapped;
    for (int i = 0; i < 4; ++i)
        planes[i] = chromaBuf + (size_t)i * speed.chromaPlaneBytes;
    *stride = speed.chromaStrideBytes;
    if (shared)
        part.chromaFromHost = true;  // SpEED reads this frame's from here
    return 0;
}

int vv_context::shared_host_plane(int which, uint8_t **plane, uint32_t *stride)
{
    if (int error = ended())
        return error;
    if (!shared)
        return fail(-3, "this context takes its frames from host memory (vv_staging)");
    if (which != 0 && which != 1)
        return fail(-3, "no such plane");
    if (!pending)
        return fail(-3, "no frame was started");
    if (pictures)
        return fail(-3, "this context reads the pictures where a decoder left them (vv_pictures)");
    if (conversion.on)
        return fail(-3, "this context converts its pictures: a decoder writes them (vv_convert_source)");
    if (chromaOnly)
        return fail(-3, "this context takes no luma (flag bit 4)");
    Slot &slot = *pending;
    if (!slot.hostPlane[which].mapped) {  // made at its first use: most pairs never need it
        if (int error = gpu.create_buffer(slot.hostPlane[which], planeBytes, Memory::upload))
            return error;
    }
    slot.planeFromHost[which] = true;
    *plane = (uint8_t *)slot.hostPlane[which].mapped;
    *stride = strideBytes;
    return 0;
}

int vv_context::shared_chroma(uint64_t *offset, uint32_t *spacing, uint32_t *stride)
{
    const bool read = speed.on || (chroma_copied() && chroma_in_staging());
    if (!shared || !read)
        return fail(-3, "no chroma in the shared buffers");
    *offset = sharedChroma;
    *spacing = sharedChromaSpacing;
    *stride = sharedChromaStride;  // SpEED's chromaStrideBytes too (w / 2 samples, rows a word apart)
    return 0;
}

int vv_context::speed_scores(int, double *out, unsigned frames)
{
    if (!speed.on)
        return fail(-3, "SpEED is not calculated in this context");
    speed.speedPool.wait();
    const size_t count = records.size();
    const unsigned n = (unsigned)std::min<size_t>(frames, count);
    for (unsigned i = 0; i < n; ++i) {
        if (!speed.speedPool.result(i, out + 3 * (size_t)i))
            out[3 * (size_t)i] = out[3 * (size_t)i + 1] = out[3 * (size_t)i + 2] = NAN;
    }
    return (int)count;
}

int vv_context::ciede_scores(int, double *out, unsigned frames)
{
    if (!ciede.on)
        return fail(-3, "CIEDE2000 is not calculated in this context");
    const unsigned n = (unsigned)std::min<size_t>(frames, records.size());
    for (unsigned i = 0; i < n; ++i)
        out[i] = records[i].scored ? records[i].ciede : NAN;
    return (int)records.size();
}

int vv_context::ms_ssim_scores(int plane, double *out, unsigned frames)
{
    if (plane < 0 || plane >= msSsim.planes)
        return fail(-3, "MS-SSIM of this plane is not calculated in this context");
    const unsigned n = (unsigned)std::min<size_t>(frames, records.size());
    for (unsigned i = 0; i < n; ++i)
        out[i] = records[i].scored ? records[i].msSsim[plane] : NAN;
    return (int)records.size();
}

int vv_context::psnr_scores(int plane, double *out, unsigned frames)
{
    const int planes = (psnr.planes & 6u) ? 3 : (psnr.planes ? 1 : 0);
    if (plane < 0 || plane >= planes)
        return fail(-3, "PSNR of this plane is not calculated in this context");
    const unsigned n = (unsigned)std::min<size_t>(frames, records.size());
    for (unsigned i = 0; i < n; ++i)
        out[i] = records[i].scored ? records[i].psnr[plane] : NAN;
    return (int)records.size();
}

int vv_context::ssim_scores(int plane, double *out, unsigned frames)
{
    const int planes = (ssim.planes & 6u) ? 3 : (ssim.planes ? 1 : 0);
    if (plane < 0 || plane >= planes)
        return fail(-3, "SSIM of this plane is not calculated in this context");
    const unsigned n = (unsigned)std::min<size_t>(frames, records.size());
    for (unsigned i = 0; i < n; ++i)
        out[i] = records[i].scored ? records[i].ssim[plane] : NAN;
    return (int)records.size();
}

int vv_context::xpsnr_scores(int, double *out, unsigned frames)
{
    if (!xpsnr.on)
        return fail(-3, "XPSNR is not calculated in this context");
    const unsigned n = (unsigned)std::min<size_t>(frames, records.size());
    for (unsigned i = 0; i < n; ++i)
        out[i] = records[i].scored ? records[i].xpsnr : NAN;
    return (int)records.size();
}

int vv_context::psnr_hvs_scores(int, double *out, unsigned frames)
{
    if (!psnrHvs.on)
        return fail(-3, "PSNR-HVS-M is not calculated in this context");
    const unsigned n = (unsigned)std::min<size_t>(frames, records.size());
    for (unsigned i = 0; i < n; ++i) {
        if (records[i].scored) {
            for (int k = 0; k < 4; ++k)
                out[(size_t)i * 4 + k] = records[i].psnrHvs[k];
        } else {
            for (int k = 0; k < 4; ++k)
                out[(size_t)i * 4 + k] = NAN;
        }
    }
    return (int)records.size();
}

int vv_context::start_profile()
{
    return profiler.enable(frames, slots.size());
}

int vv_context::profile_text(char *out, int bytes)
{
    std::string text;
    char line[160];
    for (int i = 0; i < Profiler::kLabels; ++i) {
        if (!profiler.gpuCount[i])
            continue;
        const char *name = i == Profiler::kUpload ? "(upload)" : i == Profiler::kCopies ? "(copies)" : shader_name(i);
        snprintf(line, sizeof line, "gpu %s %.3f %llu\n", name, profiler.gpuNs[i] / 1e6,
                 (unsigned long long)profiler.gpuCount[i]);
        text += line;
    }
    // (the pools' time on their threads)
    std::tie(profiler.cpuNs[Profiler::kCpuSpeed], profiler.cpuCount[Profiler::kCpuSpeed]) =
        speed.speedPool.busy();
    std::tie(profiler.cpuNs[Profiler::kCpuCambiPool], profiler.cpuCount[Profiler::kCpuCambiPool]) =
        cambi.cambiPool.busy();
    static const char *const steps[Profiler::kCpuSteps] = { "copy", "record", "wait", "speed_threads", "cambi_copy",
                                                            "cambi_threads" };
    for (int i = 0; i < Profiler::kCpuSteps; ++i) {
        snprintf(line, sizeof line, "cpu %s %.3f %llu\n", steps[i], profiler.cpuNs[i] / 1e6,
                 (unsigned long long)profiler.cpuCount[i]);
        text += line;
    }
    if (out && bytes > 0) {
        strncpy(out, text.c_str(), (size_t)bytes - 1);
        out[bytes - 1] = 0;
    }
    return (int)text.size() + 1;
}

int vv_context::features(unsigned index, double *out)
{
    return VmafFeatures::features(records, index, (unsigned)w, (unsigned)h, out, cpuScores);
}

int vv_context::frame_sums(unsigned index, uint64_t *out, int count)
{
    if (index >= records.size())
        return fail(-3, "no such frame");
    if (index >= rawSums.size())
        return fail(-3, "a frame's raw sums are kept for the first " + std::to_string((int)kRawFrames) + " frames only");
    memcpy(out, rawSums[index].data(), sizeof(uint64_t) * (size_t)std::clamp(count, 0, (int)kSlots));
    return kSlots;
}

const char *vv_context::device_name()
{
    return gpu.deviceName.c_str();
}

int vv_context::read_buffer(int which, void *out, uint64_t bytes)
{
    if (int error = ended())
        return error;
    VmafFeatures &m = vmaf;
    Buffer *all[] = { &m.admRows[0], &m.admRows[1], &m.admRows[2], &bandsRef[0], &bandsDis[0],
                      &bandsRef[1], &bandsDis[1], &m.vifTmp, &divTable,
                      &m.logTable, &m.admRows[3], nullptr, nullptr,
                      &m.bandsARef[0], &m.bandsADis[0], &m.bandsARef[1], &m.bandsADis[1],
                      &cambi.cambiC[0], &cambi.cambiC[1], &cambi.cambiC[2], &cambi.cambiC[3], &cambi.cambiC[4] };
    if (which < 0 || which >= (int)(sizeof all / sizeof all[0]) || !all[which] || !all[which]->buffer)
        return fail(-3, "no such buffer");
    if (int error = collect(slots[0]))  // slot 0's command buffer: not while its frame is in flight
        return error;
    Buffer *source = all[which];
    bytes = std::min<uint64_t>(bytes, source->size);
    ScopedBuffer readback(gpu);
    if (int error = readback.create(bytes, Memory::readback))
        return error;
    const DeviceApi &vk = gpu.vk;
    VkCommandBuffer cb = slots[0].commands;
    const VkResult result = gpu.run_now(cb, [&] {
        barrier(vk, cb, kCompute | kTransfer, kTransfer);
        const VkBufferCopy region = { 0, 0, bytes };
        vk.vkCmdCopyBuffer(cb, source->buffer, readback.buffer.buffer, 1, &region);
        barrier(vk, cb, kTransfer, kHost);
    });
    if (result == VK_SUCCESS)
        memcpy(out, readback.buffer.mapped, (size_t)bytes);
    return result == VK_SUCCESS ? 0 : fail(-1, "reading a GPU buffer failed");
}

int vv_context::features_v1(double *out, unsigned frames)
{
    return vmafV1.features(records, (unsigned)w, (unsigned)h, out, frames);
}

int vv_context::vmaf_features(int plane, unsigned index, double *out)
{
    if (plane < 0 || plane > 2 || !(vmafPlanes.mask & (1u << plane)))
        return fail(-3, "VMAF of this plane is not calculated in this context (vv_v1_vmaf)");
    const VmafPlanes::Plane &p = vmafPlanes.planes[plane];
    return VmafFeatures::features(p.records, index, (unsigned)p.w, (unsigned)p.h, out);
}

int vv_context::vmaf_scores(int plane, double *out, unsigned frames)
{
    const VmafPlanes::Plane &p = vmafPlanes.planes[plane];
    const unsigned n = (unsigned)std::min<size_t>(frames, p.records.size());
    for (unsigned i = 0; i < n; ++i)
        VmafFeatures::features(p.records, i, (unsigned)p.w, (unsigned)p.h, out + (size_t)i * kFeatures);
    return (int)p.records.size();
}
