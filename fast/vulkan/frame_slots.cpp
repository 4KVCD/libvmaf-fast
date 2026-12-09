// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// The frames in flight: their way in, and their sums read back.
#include "context.h"

int vv_context::collect(Slot &slot)
{
    const DeviceApi &vk = gpu.vk;
    if (!slot.busy)
        return 0;
    const double waitStart = profile ? now_ns() : 0.0;
    if (submitter.joinable()) {  // its fence signals only once the submit thread has submitted it
        std::unique_lock<std::mutex> lock(submitMutex);
        const bool submitted = submitDone.wait_for(lock, std::chrono::seconds(60), [&] {
            return !slot.queued || !submitError.empty();
        });
        if (!submitError.empty()) {
            failed = true;
            return fail(-5, submitError);
        }
        if (!submitted) {
            failed = true;
            return fail(-5, "the decoder did not copy a frame in 60 seconds");
        }
    }
    VkResult result = vk.vkWaitForFences(gpu.device, 1, &slot.fence, VK_TRUE, 60ull * 1000 * 1000 * 1000);
    if (profile) {
        cpuNs[kCpuWait] += now_ns() - waitStart;
        ++cpuCount[kCpuWait];
    }
    slot.busy = false;
    if (result != VK_SUCCESS) {
        failed = true;
        return fail(-5, result == VK_TIMEOUT ? "the GPU did not finish a frame in 60 seconds"
                                             : "the GPU failed (" + std::to_string(result) + ")");
    }
    vk.vkResetFences(gpu.device, 1, &slot.fence);
    if (profile) {
        const size_t s = (size_t)(&slot - slots.data());
        const std::vector<int> &labels = slotLabels[s];
        std::vector<uint64_t> stamps(labels.size() + 1);
        if (!labels.empty() &&
            vk.vkGetQueryPoolResults(gpu.device, queryPool, (uint32_t)(s * kQueriesPerSlot), (uint32_t)stamps.size(),
                                     stamps.size() * 8, stamps.data(), 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            profilePairNs += (double)(stamps[labels.size()] - stamps[0]) * timestampNs;
            ++profilePairs;
            profileFirst = profilePairs == 1 ? stamps[0] : std::min(profileFirst, stamps[0]);
            profileLast = std::max(profileLast, stamps[labels.size()]);
            for (size_t i = 0; i < labels.size(); ++i) {
                gpuNs[labels[i]] += (double)(stamps[i + 1] - stamps[i]) * timestampNs;
                ++gpuCount[labels[i]];
            }
        }
    }
    uint64_t sums[kSlots];
    const uint32_t *words = (const uint32_t *)slot.result.mapped;
    for (int i = 0; i < kSlots; ++i)
        sums[i] = (uint64_t)words[2 * i] | ((uint64_t)words[2 * i + 1] << 32);
    if (slot.index < rawSums.size())
        memcpy(rawSums[slot.index].data(), sums, sizeof sums);
    // The scales whose top k the GPU could not sum exactly (bits): spatial_pooling
    // on the CPU, on cambiPool's threads, from a copy of their c-values; the pool
    // works out the frame's score, which flush() puts into its record.
    unsigned cambiPooledScales = 0;
    if (cambi && slot.scored) {
        for (int scale = 0; scale < V1_CAMBI_SCALES; ++scale) {
            if (sums[kSlotCambi + scale * 4 + 3] & 2)
                cambiPooledScales |= 1u << scale;
        }
    }
    if (cambiPooledScales) {
        const double copyStart = profile ? now_ns() : 0.0;
        std::vector<float> values = cambiPool.buffer();
        const float *kept = (const float *)slot.cambiKeep.mapped;
        for (int scale = 0; scale < V1_CAMBI_SCALES; ++scale) {
            if (cambiPooledScales & (1u << scale)) {
                const float *c = kept + cambiKeepOffset[scale];
                values.insert(values.end(), c, c + (size_t)cambiConst.scale_w[scale] * cambiConst.scale_h[scale]);
            }
        }
        cambiPool.submit(slot.index, sums, cambiPooledScales, std::move(values));
        if (profile) {
            cpuNs[kCpuCambiCopy] += now_ns() - copyStart;
            ++cpuCount[kCpuCambiCopy];
        }
    }
    FrameRecord &frame = records[slot.index];
    frame.sad = sums[kSlotSad];
    frame.scored = slot.scored ? 1 : 0;
    if (slot.scored) {  // the options all of this reads are fixed before the first frame
        for (int limit = 0; limit < 2; ++limit) {
            double vif[kScales];
            vif_scores(sums, limit, vif);
            for (int scale = 0; scale < kScales; ++scale)
                frame.vif[limit][scale] = (float)vif[scale];  // exact: each is a float quotient
            frame.adm[limit] = adm_score(sums, limit, (unsigned)w, (unsigned)h);
        }
        if (!(v1 && (skip & 4)))  // (VMAF v1 without ADM: no ADM passes, v1AdmEnd 0)
            v1_adm(*this, sums, frame.v1Adm);
        if (cambi && !cambiPooledScales)
            frame.cambiError = (int8_t)cambi_score(sums, nullptr, 0, frame.cambi);
        if (ciede)  // ciede.c's: 45 - 20 log10 of the mean dE00 (+inf for identical pictures, as there)
            frame.ciede = 45.0 - 20.0 * log10((double)sums[kSlotCiede] * (1.0 / 1048576.0) / ((double)w * h));
        for (int plane = 0; plane < msSsimPlanes; ++plane)
            frame.msSsim[plane] = ms_ssim_score(sums, plane, msSsimSize[plane]);
    }
    if (speed && slot.scored)  // est_params on the pool's threads, from a copy of the planes
        speedPool.submit(slot.index, (const float *)slot.speedKeep.mapped);
    return 0;
}

// The next frame pair's two luma planes in the memory the GPU reads them
// from (or copies them from: not direct), for a caller that can write them there itself (a decoder): rows of
// strideBytes, the reference at *ref and the distorted at *dis. commit()
// then scores what was written.
int vv_context::staging(uint8_t **ref, uint8_t **dis)
{
    if (failed)
        return fail(-5, "the GPU failed on an earlier frame");
    Slot &slot = slots[nextSlot];
    if (int error = collect(slot))
        return error;
    if (v1 && direct) {
        // VMAF v1's frames after the slot's last read its reference as their
        // previous one (motion): they are done too before it is written again.
        // (VMAF v0.6.1's motion keeps its own blur.)
        const size_t lag = options.fiveFrameWindow ? 2 : 1;
        for (size_t k = 1; k <= lag; ++k) {
            if (int error = collect(slots[(nextSlot + k) % slots.size()]))
                return error;
        }
    }
    if (pictures)  // given by vv_pictures before the frame's commit (which refuses it without)
        slot.pictureRef = slot.pictureDis = slot.picturePrev = -1;
    pending = &slot;
    *ref = (uint8_t *)slot.staging.mapped;
    *dis = direct && !shared && !v1 ? (uint8_t *)slot.stagingDis.mapped
           : slot.staging.mapped ? (uint8_t *)slot.staging.mapped + disOffset : nullptr;
    return 0;
}

// Rows [rows * part / copyThreads, rows * (part + 1) / copyThreads) of each
// plane of copyJob.
void vv_context::copy_part(unsigned part)
{
    for (int index = 0; index < copyJob.count; ++index) {
        const CopyPlane &plane = copyJob.planes[index];
        const uint32_t y0 = (uint32_t)((uint64_t)plane.rows * part / copyThreads);
        const uint32_t y1 = (uint32_t)((uint64_t)plane.rows * (part + 1) / copyThreads);
        if (y1 <= y0)
            continue;
        uint8_t *to = plane.to + (size_t)y0 * plane.toStride;
        const uint8_t *from = plane.from + (ptrdiff_t)y0 * plane.fromStride;
        if (plane.fromStride == (ptrdiff_t)plane.toStride) {
            // The last row without its padding, which the caller's plane need not have.
            memcpy(to, from, (size_t)(y1 - y0 - 1) * plane.toStride + (y1 == plane.rows ? plane.rowBytes
                                                                                           : plane.toStride));
        } else {
            for (uint32_t y = y0; y < y1; ++y, to += plane.toStride, from += plane.fromStride)
                memcpy(to, from, plane.rowBytes);
        }
    }
}

// copyJob's planes copied: split by rows among copyThreads threads (the
// caller's and the copiers, started the first time).
void vv_context::copy_planes()
{
    if (copiers.empty() && copyThreads > 1) {
        try {
            for (unsigned part = 1; part < copyThreads; ++part)
                copiers.emplace_back(&vv_context::copier, this, part);
        } catch (const std::system_error &) {
            copyThreads = (unsigned)copiers.size() + 1;  // the parts the threads made take
        }
    }
    if (!copiers.empty()) {
        {
            std::lock_guard<std::mutex> lock(copyMutex);
            ++copyGeneration;
            copyPending = (unsigned)copiers.size();
        }
        copyStart.notify_all();
    }
    copy_part(0);
    if (!copiers.empty()) {
        std::unique_lock<std::mutex> lock(copyMutex);
        copyDone.wait(lock, [&] { return copyPending == 0; });
    }
}

void vv_context::copier(unsigned part)
{
    unsigned seen = 0;
    std::unique_lock<std::mutex> lock(copyMutex);
    for (;;) {
        copyStart.wait(lock, [&] { return copyQuit || copyGeneration != seen; });
        if (copyQuit)
            return;
        seen = copyGeneration;
        lock.unlock();
        copy_part(part);
        lock.lock();
        if (--copyPending == 0)
            copyDone.notify_one();
    }
}

int vv_context::submit(const uint8_t *ref, ptrdiff_t refStride, const uint8_t *dis, ptrdiff_t disStride, bool score)
{
    uint8_t *targets[2];
    if (shared)
        return fail(-3, "this context takes its frames from GPU memory");
    if (converting)
        return fail(-3, "this context converts its pictures: they go in with vv_submit_v1");
    if (int error = staging(&targets[0], &targets[1]))
        return error;
    const double copyBegun = profile ? now_ns() : 0.0;
    const size_t rowBytes = (size_t)w * (bpc > 8 ? 2 : 1);
    copyJob.count = 0;
    if (reference_read())
        copyJob.planes[copyJob.count++] = { targets[0], strideBytes, ref, refStride, rowBytes, (uint32_t)h };
    if (score)
        copyJob.planes[copyJob.count++] = { targets[1], strideBytes, dis, disStride, rowBytes, (uint32_t)h };
    copy_planes();
    if (profile) {
        cpuNs[kCpuCopy] += now_ns() - copyBegun;
        ++cpuCount[kCpuCopy];
    }
    return commit(score);
}

// VMAF v1's way in with the chroma planes, which SpEED reads: planes and
// strides of the reference's Y, U and V and the distorted's.
int vv_context::submit_v1(const uint8_t *const planes[6], const ptrdiff_t strides[6], bool score)
{
    if (shared)
        return fail(-3, "this context takes its frames from GPU memory");
    if (!planes[0] || (score && !planes[3]))
        return fail(-3, "a frame needs its reference picture, a scored one its distorted one too");
    if ((speed || chroma_copied()) && score) {
        for (int plane : { 1, 2, 4, 5 }) {
            if (!planes[plane])
                return fail(-3, speed ? "SpEED needs the chroma planes"
                                      : ciede ? "CIEDE2000 needs the chroma planes" : "MS-SSIM YUV needs the chroma planes");
        }
    }
    if (converting) {
        for (int plane : { 1, 2, 4, 5 }) {
            if (!planes[plane] && (plane < 3 || score))
                return fail(-3, "the conversion needs the chroma planes");
        }
    }
    uint8_t *targets[2];
    if (int error = staging(&targets[0], &targets[1]))
        return error;
    const double copyStart = profile ? now_ns() : 0.0;
    // The planes copied as VMAF v0.6.1's are, on copyThreads threads (one
    // thread held VMAF v1 from system memory to its copying speed: RTX 5090,
    // 4K 10-bit, about 420 frame pairs a second).
    const size_t sampleBytes = bpc > 8 ? 2 : 1;
    copyJob.count = 0;
    if (converting) {
        // The source pictures into the slot's part of convertSource, rows
        // packed: commit converts them into picRef, picDis and the chroma.
        const size_t slotIndex = (size_t)(pending - slots.data());
        uint8_t *base = (uint8_t *)convertSource.mapped + slotIndex * convertSourceBytes;
        for (int side = 0; side < (score ? 2 : 1); ++side) {
            const ConvertSide &c = convertSides[side];
            for (int p = 0; p < 3; ++p)
                copyJob.planes[copyJob.count++] = { base + c.planeOffset[p], (uint32_t)c.planeW[p] * 2,
                                                    planes[3 * side + p], strides[3 * side + p],
                                                    (size_t)c.planeW[p] * 2, c.planeH[p] };
        }
    } else {
        copyJob.planes[copyJob.count++] = { targets[0], strideBytes, planes[0], strides[0], (size_t)w * sampleBytes,
                                            (uint32_t)h };
        if (score)
            copyJob.planes[copyJob.count++] = { targets[1], strideBytes, planes[3], strides[3],
                                                (size_t)w * sampleBytes, (uint32_t)h };
    }
    if (speed && score && !converting) {
        uint8_t *chroma = (uint8_t *)pending->speedChroma.mapped;
        const int order[4] = { 1, 2, 4, 5 };  // ref U, ref V, dis U, dis V
        for (int i = 0; i < 4; ++i)
            copyJob.planes[copyJob.count++] = { chroma + (size_t)i * chromaPlaneBytes, chromaStrideBytes,
                                                planes[order[i]], strides[order[i]], chromaW * sampleBytes,
                                                chromaH };
    }
    if (chroma_copied() && score) {
        uint8_t *chroma = (uint8_t *)pending->ciedeChroma.mapped;
        const int order[4] = { 1, 2, 4, 5 };  // ref U, ref V, dis U, dis V
        for (int i = 0; i < 4; ++i)
            copyJob.planes[copyJob.count++] = { chroma + (size_t)i * ciedePlaneBytes, ciedeStrideBytes,
                                                planes[order[i]], strides[order[i]], ciedeW * sampleBytes, ciedeH };
    }
    copy_planes();
    if (profile) {
        cpuNs[kCpuCopy] += now_ns() - copyStart;
        ++cpuCount[kCpuCopy];
    }
    return commit(score);
}

int vv_context::flush()
{
    int error = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
        // In submission order, so the first failure is the one reported.
        Slot &slot = slots[(nextSlot + i) % slots.size()];
        if (int slotError = collect(slot))
            error = error ? error : slotError;
    }
    if (speed)
        speedPool.wait();
    if (cambi) {
        cambiPool.wait();
        cambiPool.merge(records);
    }
    return error;
}

// Copies `data` into a device buffer through slot 0's command buffer (and
// a staging buffer of its own): slot 0's frame, if one is in flight, first.
int vv_context::upload(Buffer &target, const void *data, size_t bytes)
{
    if (int error = collect(slots[0]))
        return error;
    ScopedBuffer staging(gpu);
    if (int error = staging.create(bytes, Memory::readback))
        return error;
    memcpy(staging.buffer.mapped, data, bytes);
    const DeviceApi &vk = gpu.vk;
    VkCommandBuffer commands = slots[0].commands;
    VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk.vkBeginCommandBuffer(commands, &begin);
    VkBufferCopy region = { 0, 0, bytes };
    vk.vkCmdCopyBuffer(commands, staging.buffer.buffer, target.buffer, 1, &region);
    vk.vkEndCommandBuffer(commands);
    const VkResult result = gpu.run_now(commands);
    return result == VK_SUCCESS ? 0 : fail(-1, "uploading a table to the GPU failed");
}
