// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// The frames in flight: their way in, and their sums read back.
#include "context.h"

// A frame's results, once the GPU is done with it: its sums read, its
// scores into its record (the CPU's parts handed to the pools).
int vv_context::collect(Slot &slot)
{
    if (!slot.busy)
        return 0;
    if (int error = wait_frame(slot))
        return error;
    const size_t slotIndex = (size_t)(&slot - slots.data());
    profiler.read(slotIndex);
    uint64_t sums[kSlotsMax];
    read_sums(slot, sums);
    const unsigned cambiPooledScales = hand_off_cambi(slot, sums);
    score_frame(slot, sums, cambiPooledScales);
    if (speed.on && slot.scored)  // est_params on the pool's threads, from a copy of the planes
        speed.speedPool.submit(slot.index, (const float *)speed.slotParts[slotIndex].speedKeep.mapped);
    return 0;
}

// Until the slot's frame is done on the GPU: submitted (by the submit thread,
// when it runs), then its fence signalled, and reset for the next.
int vv_context::wait_frame(Slot &slot)
{
    const DeviceApi &vk = gpu.vk;
    const double waitStart = profiler.cpu_start();
    if (submitter.running()) {  // its fence signals only once the submit thread has submitted it
        if (int error = submitter.wait_submitted((size_t)(&slot - slots.data()))) {
            failed = true;
            return error;
        }
    }
    VkResult result = vk.vkWaitForFences(gpu.device, 1, &slot.fence, VK_TRUE, 60ull * 1000 * 1000 * 1000);
    ++fenceWaits;
    profiler.cpu_add(Profiler::kCpuWait, waitStart);
    slot.busy = false;
    if (result != VK_SUCCESS) {
        failed = true;
        return fail(-5, result == VK_TIMEOUT ? "the GPU did not finish a frame in 60 seconds"
                                             : "the GPU failed (" + std::to_string(result) + ")");
    }
    vk.vkResetFences(gpu.device, 1, &slot.fence);
    return 0;
}

// The frame's sums from its slot's result buffer (and the first frames' kept for vv_sums: kSlots, not VMAF on
// planes').
void vv_context::read_sums(const Slot &slot, uint64_t sums[kSlotsMax])
{
    const uint32_t *words = (const uint32_t *)slot.result.mapped;
    for (unsigned i = 0; i < vmafPlanes.sums; ++i)
        sums[i] = (uint64_t)words[2 * i] | ((uint64_t)words[2 * i + 1] << 32);
    if (slot.index < rawSums.size())
        memcpy(rawSums[slot.index].data(), sums, kSlots * sizeof(uint64_t));
}

// The scales whose top k the GPU could not sum exactly (bits): spatial_pooling
// on the CPU, on cambiPool's threads, from a copy of their c-values; the pool
// works out the frame's score, which flush() puts into its record.
unsigned vv_context::hand_off_cambi(const Slot &slot, const uint64_t sums[kSlotsMax])
{
    const unsigned cambiPooledScales = cambi.on && slot.scored ? cambi.pooled_scales(sums) : 0;
    if (cambiPooledScales) {
        const double copyStart = profiler.cpu_start();
        cambi.hand_off((size_t)(&slot - slots.data()), slot.index, sums, cambiPooledScales);
        profiler.cpu_add(Profiler::kCpuCambiCopy, copyStart);
    }
    return cambiPooledScales;
}

// The frame's record: its motion, and a scored frame's features from the sums.
void vv_context::score_frame(const Slot &slot, const uint64_t sums[kSlotsMax], unsigned cambiPooledScales)
{
    for (VmafPlanes::Plane &plane : vmafPlanes.planes) {  // VMAF on planes: as a VMAF context's frame, from its block
        if (!plane.w)
            continue;
        VmafRecord &record = plane.records[slot.index];
        record.sad = sums[plane.slotBase + kSlotSad];
        record.scored = slot.scored ? 1 : 0;
        if (slot.scored)
            plane.vmaf.score(sums + plane.slotBase, record);
    }
    FrameRecord &frame = records[slot.index];
    frame.sad = sums[kSlotSad];
    frame.scored = slot.scored ? 1 : 0;
    if (!slot.scored)
        return;
    // (the options all of this reads are fixed before the first frame)
    if (!v1 && (skip & 6) != 6)
        vmaf.score(sums, frame);
    if (v1 && !(skip & 4))  // (VMAF v1 without ADM: no ADM passes)
        vmafV1.adm(sums, w, h, frame.v1Adm);
    if (cambi.on && !cambiPooledScales)
        frame.cambiError = (int8_t)cambi.score(sums, nullptr, 0, frame.cambi);
    if (ciede.on)  // ciede.c's: 45 - 20 log10 of the mean dE00 (+inf for identical pictures, as there)
        frame.ciede = 45.0 - 20.0 * log10((double)sums[kSlotCiede] * (1.0 / 1048576.0) / ((double)w * h));
    for (int plane = 0; plane < msSsim.planes; ++plane)
        frame.msSsim[plane] = ms_ssim_score(sums, plane, msSsim.msSsimSize[plane]);
    const size_t slotIndex = (size_t)(&slot - slots.data());
    if (psnr.planes) {
        const int n = (psnr.planes & 6u) ? 3 : 1;
        for (int plane = 0; plane < n; ++plane) {
            const bool fromXpsnr = plane == 0 && xpsnr.on;  // (PSNR's own luma pass did not run: frame_lists)
            frame.psnr[plane] = psnr.score(fromXpsnr ? xpsnr.luma_sse(slotIndex) : sums[kSlotPsnr + plane], plane, bpc);
        }
    }
    if (ssim.planes) {
        const int n = (ssim.planes & 6u) ? 3 : 1;
        for (int plane = 0; plane < n; ++plane)
            frame.ssim[plane] = ssim.score(sums, plane);
    }
    if (xpsnr.on)
        frame.xpsnr = xpsnr.score(slotIndex);
    if (psnrHvs.on)
        psnrHvs.score(sums, bpc, frame.psnrHvs);
}

// The next frame pair's two luma planes in the memory the GPU reads them
// from (or copies them from: not direct), for a caller that can write them there itself (a decoder): rows of
// strideBytes, the reference at *ref and the distorted at *dis. commit()
// then scores what was written.
int vv_context::staging(uint8_t **ref, uint8_t **dis)
{
    if (int error = ended())
        return error;
    if (failed)
        return fail(-5, "the GPU failed on an earlier frame");
    Slot &slot = slots[nextSlot];
    if (int error = collect(slot))
        return error;
    // VMAF v1's frames after the slot's last read its reference as their
    // previous one (motion): they are done too before it is written again.
    // (VMAF v0.6.1's motion keeps its own blur.)
    for (size_t k = 1, lag = reference_lag(); k <= lag; ++k) {
        if (int error = collect(slots[(nextSlot + k) % slots.size()]))
            return error;
    }
    if (pictures)  // given by vv_pictures before the frame's commit (which refuses it without)
        slot.pictureRef = slot.pictureDis = slot.picturePrev = -1;
    pending = &slot;
    *ref = (uint8_t *)slot.staging.mapped;
    *dis = distorted_apart() ? (uint8_t *)slot.stagingDis.mapped
           : slot.staging.mapped ? (uint8_t *)slot.staging.mapped + disOffset : nullptr;
    return 0;
}

// Rows [rows * part / threads, rows * (part + 1) / threads) of each plane of
// the job.
void PlaneCopier::copy_part(unsigned part)
{
    for (int index = 0; index < job.count; ++index) {
        const CopyPlane &plane = job.planes[index];
        const uint32_t y0 = (uint32_t)((uint64_t)plane.rows * part / threads);
        const uint32_t y1 = (uint32_t)((uint64_t)plane.rows * (part + 1) / threads);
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

void PlaneCopier::run()
{
    if (copiers.empty() && threads > 1) {
        try {
            for (unsigned part = 1; part < threads; ++part)
                copiers.emplace_back(&PlaneCopier::copier, this, part);
        } catch (const std::system_error &) {
            threads = (unsigned)copiers.size() + 1;  // the parts the threads made take
        }
    }
    if (!copiers.empty()) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            ++generation;
            pending = (unsigned)copiers.size();
        }
        start.notify_all();
    }
    copy_part(0);
    if (!copiers.empty()) {
        std::unique_lock<std::mutex> lock(mutex);
        done.wait(lock, [&] { return pending == 0; });
    }
}

void PlaneCopier::stop()
{
    if (copiers.empty())
        return;
    {
        std::lock_guard<std::mutex> lock(mutex);
        quit = true;
    }
    start.notify_all();
    for (std::thread &thread : copiers)
        thread.join();
    copiers.clear();
}

void PlaneCopier::copier(unsigned part)
{
    unsigned seen = 0;
    std::unique_lock<std::mutex> lock(mutex);
    for (;;) {
        start.wait(lock, [&] { return quit || generation != seen; });
        if (quit)
            return;
        seen = generation;
        lock.unlock();
        copy_part(part);
        lock.lock();
        if (--pending == 0)
            done.notify_one();
    }
}

int vv_context::submit(const uint8_t *ref, ptrdiff_t refStride, const uint8_t *dis, ptrdiff_t disStride, bool score)
{
    uint8_t *targets[2];
    if (shared)
        return fail(-3, "this context takes its frames from GPU memory");
    if (conversion.on)
        return fail(-3, "this context converts its pictures: they go in with vv_submit_v1");
    if (vmafPlanes.reads_chroma())  // (vv_submit has no chroma to copy)
        return fail(-3, "VMAF on Cb and Cr takes the chroma too: the frames go in with vv_submit_v1");
    if (chromaOnly)
        return fail(-3, "this context takes no luma (flag bit 4): its frames go in with vv_submit_v1");
    if (int error = staging(&targets[0], &targets[1]))
        return error;
    const double copyBegun = profiler.cpu_start();
    const size_t rowBytes = (size_t)w * (bpc > 8 ? 2 : 1);
    PlaneCopier::Job &job = copier.job;
    job.count = 0;
    if (reference_read())
        job.planes[job.count++] = { targets[0], strideBytes, ref, refStride, rowBytes, (uint32_t)h };
    if ((score || (xpsnr.on && xpsnr.weightsFromDist)) && distorted_read())
        job.planes[job.count++] = { targets[1], strideBytes, dis, disStride, rowBytes, (uint32_t)h };
    copier.run();
    profiler.cpu_add(Profiler::kCpuCopy, copyBegun);
    return commit(score);
}

// The chroma among submit_v1's six planes: ref U, ref V, dis U, dis V, the order the passes read them in.
static constexpr int kChromaPlanes[4] = { 1, 2, 4, 5 };

// VMAF v1's way in with the chroma planes: planes and strides of the
// reference's Y, U and V and the distorted's. A plane no metric reads is not
// looked at.
int vv_context::submit_v1(const uint8_t *const planes[6], const ptrdiff_t strides[6], bool score)
{
    if (shared)
        return fail(-3, "this context takes its frames from GPU memory");
    const bool copied[2] = { reference_read(), (score || (xpsnr.on && xpsnr.weightsFromDist)) && distorted_read() };
    if ((copied[0] && !planes[0]) || (copied[1] && !planes[3]))
        return fail(-3, "a frame needs its reference picture, a scored one its distorted one too");
    for (int plane : kChromaPlanes) {
        // (VMAF on Cb or Cr: the reference's every frame, its motion)
        const bool needed = (score && (speed.on || chroma_copied())) || (plane < 3 && vmafPlanes.reads_chroma());
        if (needed && !planes[plane])
            return fail(-3, !score                       ? "VMAF on Cb and Cr needs the reference's chroma every frame"
                            : speed.on                   ? "SpEED needs the chroma planes"
                            : ciede.on                   ? "CIEDE2000 needs the chroma planes"
                            : vmafPlanes.reads_chroma() ? "VMAF on Cb and Cr needs the chroma planes"
                                                         : "MS-SSIM YUV needs the chroma planes");
    }
    if (conversion.on) {
        for (int plane : kChromaPlanes) {
            if (!planes[plane] && (plane < 3 || score))
                return fail(-3, "the conversion needs the chroma planes");
        }
    }
    uint8_t *targets[2];
    if (int error = staging(&targets[0], &targets[1]))
        return error;
    const size_t pendingIndex = (size_t)(pending - slots.data());
    const double copyStart = profiler.cpu_start();
    // The planes copied as VMAF v0.6.1's are, on the copier's threads (one
    // thread held VMAF v1 from system memory to its copying speed: RTX 5090,
    // 4K 10-bit, about 420 frame pairs a second).
    const size_t sampleBytes = bpc > 8 ? 2 : 1;
    PlaneCopier::Job &job = copier.job;
    job.count = 0;
    if (conversion.on) {
        // The source pictures into the slot's part of convertSource, rows
        // packed: commit converts them into picRef, picDis and the chroma.
        uint8_t *base = (uint8_t *)conversion.convertSource.mapped + pendingIndex * conversion.convertSourceBytes;
        for (int side = 0; side < (score ? 2 : 1); ++side) {
            const Conversion::ConvertSide &c = conversion.convertSides[side];
            for (int p = 0; p < 3; ++p)
                job.planes[job.count++] = { base + c.planeOffset[p], (uint32_t)c.planeW[p] * 2,
                                            planes[3 * side + p], strides[3 * side + p], (size_t)c.planeW[p] * 2,
                                            c.planeH[p] };
        }
    } else {
        for (int side = 0; side < 2; ++side) {
            if (copied[side])
                job.planes[job.count++] = { targets[side], strideBytes, planes[3 * side], strides[3 * side],
                                            (size_t)w * sampleBytes, (uint32_t)h };
        }
    }
    // Copy 4:2:0 chroma once per frame into chroma.buffers when either SpEED (shared buffer) or chroma-reading metrics need it.
    const bool copyForSpeed = speed.on && score && !conversion.on;
    const bool copyForChroma = chroma_copied() && (score || vmafPlanes.reads_chroma());
    if (copyForSpeed && !speed.usesSharedChroma) {
        const SpeedFeature &s = speed;
        uint8_t *dst = (uint8_t *)s.slotParts[pendingIndex].speedChroma.mapped;
        for (int i = 0; i < 4; ++i)
            job.planes[job.count++] = { dst + (size_t)i * s.chromaPlaneBytes, s.chromaStrideBytes,
                                        planes[kChromaPlanes[i]], strides[kChromaPlanes[i]], s.chromaW * sampleBytes, s.chromaH };
    }
    if (copyForChroma || (copyForSpeed && speed.usesSharedChroma)) {  // (unscored: the reference's, for VMAF's motion)
        const ChromaCopies &c = this->chroma;
        uint8_t *dst = (uint8_t *)c.buffers[pendingIndex].mapped;
        for (int i = 0; i < (score ? 4 : 2); ++i)
            job.planes[job.count++] = { dst + (size_t)i * c.planeBytes, c.strideBytes,
                                        planes[kChromaPlanes[i]], strides[kChromaPlanes[i]], c.w * sampleBytes, c.h };
    }
    copier.run();
    profiler.cpu_add(Profiler::kCpuCopy, copyStart);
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
    if (speed.on)
        speed.speedPool.wait();
    if (cambi.on) {
        cambi.cambiPool.wait();
        cambi.cambiPool.merge(records);
    }
    return error;
}

// Copies `data` into a device buffer through slot 0's command buffer (and
// a staging buffer of its own): slot 0's frame, if one is in flight, first.
int vv_context::upload(Buffer &target, const void *data, size_t bytes, VkDeviceSize at)
{
    if (int error = collect(slots[0]))
        return error;
    ScopedBuffer staging(gpu);
    if (int error = staging.create(bytes, Memory::readback))
        return error;
    memcpy(staging.buffer.mapped, data, bytes);
    VkCommandBuffer commands = slots[0].commands;
    const VkBufferCopy region = { 0, at, bytes };
    const VkResult result = gpu.run_now(commands, [&] {
        gpu.vk.vkCmdCopyBuffer(commands, staging.buffer.buffer, target.buffer, 1, &region);
    });
    return result == VK_SUCCESS ? 0 : fail(-1, "uploading a table to the GPU failed");
}
