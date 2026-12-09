// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// A frame's GPU work recorded into its slot's command buffer (commit).
#include "context.h"

int vv_context::commit(bool score)
{
    const DeviceApi &vk = gpu.vk;
    if (!pending)
        return fail(-3, "no frame was started");
    if (pictures && pending->pictureRef < 0)  // (its staging buffer has no planes: a few bytes)
        return fail(-3, "vv_pictures: the frame's pictures were not given");
    Slot &slot = *pending;
    pending = nullptr;
    nextSlot = (nextSlot + 1) % (unsigned)slots.size();
    if (pictures) {  // the frame's reference: the next frame's previous one (its motion), now that it is committed
        lastPicture = slot.pictureRef;
        lastPlace[0] = slot.places[2];
        lastPlace[1] = slot.places[3];
    }
    const double recordStart = profile ? now_ns() : 0.0;
    const size_t slotIndex = (size_t)(&slot - slots.data());
    const uint32_t queryBase = (uint32_t)(slotIndex * kQueriesPerSlot);

    const unsigned index = frames++;
    records.add();
    if (index < kRawFrames)
        rawSums.emplace_back();
    slot.index = index;
    slot.scored = score;

    VkCommandBuffer cb = slot.commands;
    vk.vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk.vkBeginCommandBuffer(cb, &begin);
    // Profiling (vv_profile, VV_GPU_TIME): a timestamp at the start, and one
    // after each step, once the GPU is done with everything before it.
    std::vector<int> *labels = profile ? &slotLabels[slotIndex] : nullptr;
    auto stamp = [&](int label) {
        if (labels && labels->size() + 1 < kQueriesPerSlot) {
            vk.vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool,
                                   queryBase + (uint32_t)labels->size() + 1);
            labels->push_back(label);
        }
    };
    if (labels) {
        labels->clear();
        vk.vkCmdResetQueryPool(cb, queryPool, queryBase, kQueriesPerSlot);
        vk.vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, queryBase);
    }
    barrier(vk, cb, kCompute | kTransfer, kTransfer);
    if (!direct && !converting && pictures_copied()) {  // (converting: the conversion writes them, after the barrier below)
        VkBufferCopy copy = { 0, 0, planeBytes };
        if (reference_read())
            vk.vkCmdCopyBuffer(cb, slot.staging.buffer, picRef.buffer, 1, &copy);
        if (score) {
            copy.srcOffset = disOffset;
            vk.vkCmdCopyBuffer(cb, dis_buffer(slot).buffer, picDis.buffer, 1, &copy);
        }
    } else if (shared && converting) {
        // The source pictures the decoder wrote into the shared buffers
        // (vv_convert_source), into the slot's part of convertSource.
        for (int side = 0; side < (score ? 2 : 1); ++side) {
            const VkBufferCopy copy = { shared_source_offset(side),
                                        slotIndex * convertSourceBytes + convertSides[side].planeOffset[0],
                                        convert_side_bytes(side) };
            vk.vkCmdCopyBuffer(cb, (side ? dis_buffer(slot) : slot.staging).buffer, convertSource.buffer, 1, &copy);
        }
    } else if (shared) {
        // A plane the CPU wrote (vv_shared_host_plane) goes where the decoder
        // writes the other: the reference's at 0, the distorted's at disOffset.
        for (int i = 0; i < 2; ++i) {
            if (slot.planeFromHost[i] && (i == 0 || score)) {
                const VkBufferCopy copy = { 0, i ? (VkDeviceSize)disOffset : 0, planeBytes };
                vk.vkCmdCopyBuffer(cb, slot.hostPlane[i].buffer, (i ? dis_buffer(slot) : slot.staging).buffer, 1,
                                   &copy);
            }
        }
    }
    slot.planeFromHost[0] = slot.planeFromHost[1] = false;  // the next frame's: from the decoder unless it says
    vk.vkCmdFillBuffer(cb, acc.buffer, 0, VK_WHOLE_SIZE, 0);
    if (admFused && score) {
        for (const Buffer &rows : admRows)
            vk.vkCmdFillBuffer(cb, rows.buffer, 0, VK_WHOLE_SIZE, 0);
    }
    barrier(vk, cb, kTransfer, kCompute | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
    if (pictures)
        picture_barriers(cb, slot, true);
    stamp(kProfileUpload);
    if (converting)  // the frame's pictures converted on the GPU, ending with a barrier
        record_convert(cb, slotIndex, score ? 3u : 1u, stamp);
    const bool moves = !v1 || index >= (options.fiveFrameWindow ? 2u : 1u);
    const std::vector<Pass> *lists[6] = { moves ? &motion[index % 2] : nullptr, score ? &scored : nullptr,
                                          score && cambi ? &slot.cambiKeepPasses : nullptr,
                                          // (shared and converting: from speedChroma, which the conversion
                                          // writes; without shared, speedPasses read it)
                                          score && speed ? (slot.chromaFromHost || (shared && converting)
                                                                ? &slot.speedPassesHost
                                                                : &slot.speedPasses)
                                                         : nullptr,
                                          score && ciede ? &slot.ciedePasses : nullptr,
                                          score && msSsimPlanes ? &slot.msSsimPasses : nullptr };
    if (shared)
        slot.chromaFromHost = false;  // the next frame's: from staging unless vv_chroma_staging says
    auto record = [&](const Pass &pass) {
        if (!pass.groups[0] || !pass.groups[1])
            return;
        const Pipeline &pipeline = pipelines[pass.shader];
        vk.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass.pipeline);
        const VkDescriptorSet set = pass.slotSets.empty() ? pass.set : pass.slotSets[slotIndex];
        if (pass.pictureRole) {  // the frame's pictures (vv_pictures), and their places
            picture_descriptors(set, pass, slot);
            uint32_t pushed[kPushBytes / 4];
            memcpy(pushed, pass.constants, kPushBytes);
            memcpy(pushed + kPushBytes / 4 - 6, slot.places, sizeof slot.places);
            vk.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, 0, 1, &set, 0, nullptr);
            vk.vkCmdPushConstants(cb, pipeline.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, kPushBytes, pushed);
        } else {
            vk.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, 0, 1, &set, 0, nullptr);
            vk.vkCmdPushConstants(cb, pipeline.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pass.constantBytes,
                                  pass.constants);
        }
        if (pass.indirect)
            vk.vkCmdDispatchIndirect(cb, pass.indirect, pass.indirectOffset);
        else
            vk.vkCmdDispatch(cb, pass.groups[0], pass.groups[1], pass.groups[2]);
    };
    const bool inTurns = !profile && !passLimit;
    if (v1 && inTurns) {
        // VMAF v1's features, independent of each other -- motion, ADM, CAMBI
        // (and its kept c-values), SpEED, CIEDE2000, MS-SSIM -- each a chain of passes that
        // wait for the one before, recorded in turns: a pass (or passes that
        // overlap) of each chain, then one barrier, so that each waits for
        // its own chain's and the others' passes run beside it (the small
        // ones left the GPU idle between barriers, at 1080p most).
        std::vector<std::vector<const Pass *>> chains(6);
        if (moves)
            for (const Pass &pass : motion[index % 2]) chains[0].push_back(&pass);
        if (score) {
            for (size_t i = 0; i < v1AdmEnd && i < scored.size(); ++i) chains[1].push_back(&scored[i]);
            for (size_t i = v1AdmEnd; i < scored.size(); ++i) chains[2].push_back(&scored[i]);
            if (cambi)
                for (const Pass &pass : slot.cambiKeepPasses) chains[2].push_back(&pass);
        }
        for (int c = 3; c < 6; ++c)
            if (lists[c])
                for (const Pass &pass : *lists[c]) chains[(size_t)c].push_back(&pass);
        size_t at[6] = {};
        // The stage each chain starts at: CAMBI's first (CLEAR's), the rest after
        // it (the best of the orders tried on a Radeon 780M, by a few percent);
        // CIEDE2000's single pass and MS-SSIM's first turn with CAMBI's first.
        const int offsets[6] = { 1, 1, 0, 2, 0, 0 };
        int stage = 0;
        for (bool waiting = true; waiting; ++stage) {
            waiting = false;
            bool recorded = false;
            for (size_t c = 0; c < chains.size(); ++c) {
                if (at[c] < chains[c].size()) waiting = true;
                if (stage < offsets[c]) continue;
                while (at[c] < chains[c].size()) {  // the chain's next pass, with those it overlaps
                    const Pass &pass = *chains[c][at[c]++];
                    record(pass);
                    recorded = true;
                    if (!pass.overlapNext)
                        break;
                }
            }
            if (recorded)
                barrier(vk, cb, kCompute, kCompute | kTransfer | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
        }
    } else if (inTurns) {
        // VMAF v0.6.1 and NEG level by level, a barrier after each: the
        // passes that depend on no other of the level (motion, VIF's and
        // ADM's chains) overlap, and the GPU is not drained between every
        // two. The motion and scored lists share no buffer (Pass::level is
        // within a list): their levels run together.
        uint32_t levels = 0;
        for (const std::vector<Pass> *list : lists)
            for (size_t i = 0; list && i < list->size(); ++i)
                levels = std::max(levels, (*list)[i].level + 1);
        for (uint32_t level = 0; level < levels; ++level) {
            for (const std::vector<Pass> *list : lists)
                for (size_t i = 0; list && i < list->size(); ++i)
                    if ((*list)[i].level == level)
                        record((*list)[i]);
            barrier(vk, cb, kCompute, kCompute | kTransfer);
        }
    } else {
        // Profiling and pass limits (the diagnosis): the passes in their
        // order, each finished before the next (its timestamp, its buffers).
        for (const std::vector<Pass> *list : lists) {
            if (!list)
                continue;
            int done = 0;
            for (const Pass &pass : *list) {
                if (list == &scored && passLimit && done++ >= passLimit)
                    break;
                if (!pass.groups[0] || !pass.groups[1])
                    continue;
                record(pass);
                barrier(vk, cb, kCompute, kCompute | kTransfer | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
                stamp(pass.shader);
            }
        }
    }
    if (v1 && !direct && !(skip & 1)) {  // read from its slot otherwise (staging()); only motion reads it
        barrier(vk, cb, kCompute, kTransfer);
        VkBufferCopy keep = { 0, 0, planeBytes };
        vk.vkCmdCopyBuffer(cb, picRef.buffer, picPrev[index % 2].buffer, 1, &keep);
    }
    if (pictures)
        picture_barriers(cb, slot, false);
    VkBufferCopy back = { 0, 0, kSlots * 8 };
    vk.vkCmdCopyBuffer(cb, acc.buffer, slot.result.buffer, 1, &back);
    stamp(kProfileCopies);
    // What the shaders and the copy wrote into host-visible buffers, visible
    // to the host once the fence is signalled.
    VkMemoryBarrier toHost = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    toHost.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    toHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vk.vkCmdPipelineBarrier(cb, kCompute | kTransfer, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &toHost, 0, nullptr, 0,
                            nullptr);
    vk.vkEndCommandBuffer(cb);
    const uint64_t after = copiedValue;  // the decoder's copies of the frame into its slot (vv_commit_after)
    copiedValue = 0;
    if (submitter.joinable()) {  // submitted by the submit thread once they are done, in order
        {
            std::lock_guard<std::mutex> lock(submitMutex);
            if (!submitError.empty()) {
                failed = true;
                return fail(-5, submitError);
            }
            slot.queued = true;
            submissions.push_back({ slotIndex, after });
        }
        submitWork.notify_one();
    } else {
        const VkResult result = submit_frame(slot, after);
        if (result != VK_SUCCESS) {
            failed = true;
            return fail(-5, "vkQueueSubmit failed (" + std::to_string(result) + ")");
        }
    }
    slot.busy = true;
    if (profile) {
        cpuNs[kCpuRecord] += now_ns() - recordStart;
        ++cpuCount[kCpuRecord];
    }
    return 0;
}
