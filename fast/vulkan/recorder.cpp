// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// A frame's GPU work recorded into its slot's command buffer (commit), in
// steps: the frames in, the sums cleared, the passes (in turns, or one after
// the other when each is timed), VMAF v1's reference kept, the sums out.
#include "context.h"

int vv_context::commit(bool score)
{
    if (int error = ended())
        return error;
    if (!pending)
        return fail(-3, "no frame was started");
    if (pictures && pending->pictureRef < 0)  // (its staging buffer has no planes: a few bytes)
        return fail(-3, "vv_pictures: the frame's pictures were not given");
    Slot &slot = *pending;
    pending = nullptr;
    nextSlot = (nextSlot + 1) % (unsigned)slots.size();
    if (pictures) {  // the frame's reference: the next frame's previous one (its motion), now that it is committed
        pictureImport.committed(slot);
    }
    const double recordStart = profiler.cpu_start();
    const size_t slotIndex = (size_t)(&slot - slots.data());

    const unsigned index = frames;
    slot.index = index;
    slot.scored = score;

    const Recording r = { gpu.vk, slot.commands, slot, slotIndex, index, score };
    const DeviceApi &vk = r.vk;
    if (vk.vkResetCommandBuffer(r.cb, 0) != VK_SUCCESS) {
        failed = true;
        return fail(-1, "vkResetCommandBuffer failed");
    }
    VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk.vkBeginCommandBuffer(r.cb, &begin) != VK_SUCCESS) {
        failed = true;
        return fail(-1, "vkBeginCommandBuffer failed");
    }
    // Profiling (vv_profile, VV_GPU_TIME): a timestamp at the start, and one
    // after each step, or after the last alone (VV_GPU_TIME_PASSES=0).
    profiler.begin(r.cb, slotIndex);
    // A frame waits for the one before, on every GPU: both are submitted to the
    // device's one queue, in order, and a barrier also covers the stages it
    // names of what was submitted before. This one lets the copies below wait
    // for the earlier frames' passes and copies, the next one the passes for
    // those copies, and so, through kTransfer in both, for the earlier frames'
    // passes too. So what only the GPU writes and reads within a frame
    // (MS-SSIM's scales, the conversion's buffers) exists once, not once a slot.
    barrier(vk, r.cb, kCompute | kTransfer, kTransfer);
    record_inputs(r);
    clear_sums(r);
    // (kTransfer: a frame without passes -- not scored, no motion -- has only its sums, cleared above, read back)
    barrier(vk, r.cb, kTransfer, kCompute | kTransfer | kIndirect);
    if (pictures)
        pictureImport.barriers(r.cb, slot, true);
    profiler.stamp(r.cb, slotIndex, Profiler::kUpload);
    if (conversion.on)  // the frame's pictures converted on the GPU, ending with a barrier
        conversion.record(vk, pipelines, r.cb, slotIndex, score ? 3u : 1u,
                          [&](int label) { profiler.stamp(r.cb, slotIndex, label); });
    const std::vector<const PassList *> &lists = frame_lists(r);
    if (profiler.one_at_a_time() || passLimit)
        record_serial(r, lists);
    else
        record_turns(r, lists);
    if (motion_reads_previous() && !direct && !(skip & 1))  // read from its slot otherwise (staging()); only motion reads it
        keep_previous_reference(r);
    if (pictures)
        pictureImport.barriers(r.cb, slot, false);
    read_back(r);
    if (vk.vkEndCommandBuffer(r.cb) != VK_SUCCESS) {
        failed = true;
        return fail(-1, "vkEndCommandBuffer failed");
    }
    if (int error = submitter.submit(slots, slotIndex)) {
        failed = true;
        return error;
    }
    ++frames;
    records.add();
    for (VmafPlanes::Plane &plane : vmafPlanes.planes)
        if (plane.w)
            plane.records.add();
    if (index < kRawFrames)
        rawSums.emplace_back();
    slot.busy = true;
    profiler.cpu_add(Profiler::kCpuRecord, recordStart);
    return 0;
}

// The frame's pictures where the passes read them: copied into picRef and
// picDis, or (shared) a converted source's into convertSource, or a plane the
// CPU wrote (vv_shared_host_plane) where the decoder writes the other.
void vv_context::record_inputs(const Recording &r)
{
    const DeviceApi &vk = r.vk;
    Slot &slot = r.slot;
    // (converting: the conversion writes them, after the barrier below)
    if (!direct && !conversion.on) {
        VkBufferCopy copy = { 0, 0, planeBytes };
        const bool both = reference_read() && !luma_from_staging();
        if (both)
            vk.vkCmdCopyBuffer(r.cb, slot.staging.buffer, picRef.buffer, 1, &copy);
        if ((r.score || (xpsnr.on && xpsnr.weightsFromDist)) && (both || cambi.on)) {
            copy.srcOffset = disOffset;
            vk.vkCmdCopyBuffer(r.cb, dis_buffer(slot).buffer, picDis.buffer, 1, &copy);
        }
    } else if (shared && conversion.on) {
        // The source pictures the decoder wrote into the shared buffers
        // (vv_convert_source), into convertSource.
        for (int side = 0; side < (r.score ? 2 : 1); ++side) {
            const VkBufferCopy copy = { shared_source_offset(side),
                                        conversion.convertSides[side].planeOffset[0],
                                        conversion.convert_side_bytes(side) };
            vk.vkCmdCopyBuffer(r.cb, (side ? dis_buffer(slot) : slot.staging).buffer, conversion.convertSource.buffer,
                               1, &copy);
        }
    } else if (shared) {
        // A plane the CPU wrote (vv_shared_host_plane) goes where the decoder
        // writes the other: the reference's at 0, the distorted's at disOffset.
        for (int i = 0; i < 2; ++i) {
            if (slot.planeFromHost[i] && (i == 0 || r.score || (xpsnr.on && xpsnr.weightsFromDist))) {
                const VkBufferCopy copy = { 0, i ? (VkDeviceSize)disOffset : 0, planeBytes };
                vk.vkCmdCopyBuffer(r.cb, slot.hostPlane[i].buffer, (i ? dis_buffer(slot) : slot.staging).buffer, 1,
                                   &copy);
            }
        }
    }
    slot.planeFromHost[0] = slot.planeFromHost[1] = false;  // the next frame's: from the decoder unless it says
    // VMAF on planes that a discrete GPU would read across PCIe: the reference's every frame (motion), the
    // distorted's when scored.
    for (VmafPlanes::Plane &plane : vmafPlanes.planes) {
        if (!plane.w || plane.read != VmafPlanes::Plane::kCopied)
            continue;
        const std::pair<Bound, Bound> &from = plane.from[r.slotIndex];
        VkBufferCopy copy = { from.first.offset, 0, plane.planeBytes };
        vk.vkCmdCopyBuffer(r.cb, from.first.buffer->buffer, plane.picRef.buffer, 1, &copy);
        if (r.score) {
            copy.srcOffset = from.second.offset;
            vk.vkCmdCopyBuffer(r.cb, from.second.buffer->buffer, plane.picDis.buffer, 1, &copy);
        }
    }
}

// The sums the passes add to (acc: those of the features on), and a scored frame's of VMAF's contrast masking by
// rows (admRows), zeroed.
void vv_context::clear_sums(const Recording &r)
{
    r.vk.vkCmdFillBuffer(r.cb, acc.buffer, 0, (VkDeviceSize)vmafPlanes.sums * 8, 0);
    if (!r.score)
        return;
    // (VMAF v1's context has none of its own, only the planes' it calculates VMAF of)
    for (const VmafFeatures *features : { v1 ? nullptr : &vmaf, &vmafPlanes.planes[0].vmaf, &vmafPlanes.planes[1].vmaf,
                                          &vmafPlanes.planes[2].vmaf }) {
        if (features && features->admRows[0].buffer)
            for (const Buffer &rows : features->admRows)
                r.vk.vkCmdFillBuffer(r.cb, rows.buffer, 0, VK_WHOLE_SIZE, 0);
    }
}

// One pass: its pipeline, its set (the slot's, where it has one each), its
// push constants (with the frame's pictures' places, vv_pictures), its dispatch.
inline void vv_context::record_pass(const Recording &r, const Pass &pass)
{
    if (!pass.groups[0] || !pass.groups[1])
        return;
    const DeviceApi &vk = r.vk;
    const Pipeline &pipeline = pipelines[pass.shader];
    vk.vkCmdBindPipeline(r.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass.pipeline);
    const VkDescriptorSet set = pass.slotSets.empty() ? pass.set : pass.slotSets[r.slotIndex];
    if (pass.pictureRole) {  // the frame's pictures (vv_pictures), and their places
        pictureImport.descriptors(set, pass, r.slot);
        uint32_t pushed[kPushBytes / 4];
        memcpy(pushed, pass.constants, kPushBytes);
        memcpy(pushed + kPushBytes / 4 - 6, r.slot.places, sizeof r.slot.places);
        vk.vkCmdBindDescriptorSets(r.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, 0, 1, &set, 0, nullptr);
        vk.vkCmdPushConstants(r.cb, pipeline.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, kPushBytes, pushed);
    } else if (pass.shader == kShader_xpsnr_8 || pass.shader == kShader_xpsnr_16) {
        uint32_t pushed[32];
        memcpy(pushed, pass.constants, pass.constantBytes);
        pushed[6] = (xpsnr.secondOrder ? 1u : 0u) | (r.index >= 1 ? 2u : 0u) | (r.index >= 2 ? 4u : 0u)
                    | (r.score ? 0u : 8u);
        vk.vkCmdBindDescriptorSets(r.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, 0, 1, &set, 0, nullptr);
        vk.vkCmdPushConstants(r.cb, pipeline.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pass.constantBytes, pushed);
    } else {
        vk.vkCmdBindDescriptorSets(r.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, 0, 1, &set, 0, nullptr);
        vk.vkCmdPushConstants(r.cb, pipeline.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pass.constantBytes,
                              pass.constants);
    }
    if (pass.indirect)
        vk.vkCmdDispatchIndirect(r.cb, pass.indirect, pass.indirectOffset);
    else
        vk.vkCmdDispatch(r.cb, pass.groups[0], pass.groups[1], pass.groups[2]);
}

// The context's lists of passes, chain by chain, each with its place in a
// frame: called once a feature's passes are in (compile_pipelines).
//
// The turn a chain of VMAF v1's context starts in: CIEDE2000's single pass
// and MS-SSIM's first turn alone, then motion, ADM and CAMBI's first pass
// (FRONT) together, SpEED with CAMBI's second (the best of the orders tried
// on a Radeon 780M, by a few percent; CAMBI then started with a CLEAR pass at
// turn 0, beside CIEDE2000 and MS-SSIM, since gone: the rest as tuned). VMAF
// on planes' with motion's.
void vv_context::list_passes()
{
    passLists.clear();
    auto add = [&](std::vector<Pass> &passes, int chain, size_t firstTurn, bool everyFrame = false, int phase = -1,
                   int slot = -1, uint32_t period = 2) {
        if (passes.empty())
            return;
        PassList list = { &passes, chain, firstTurn, everyFrame, phase, slot, period, {} };
        const bool byLevel = !v1 || chain >= PassList::kPlanes;  // (VmafFeatures' lists)
        bool overlaps = false;  // the pass before, the one at hand
        for (const Pass &pass : passes) {
            if (byLevel)
                list.turns.resize(std::max<size_t>(list.turns.size(), pass.level + 1));
            else if (!overlaps)
                list.turns.emplace_back();
            (byLevel ? list.turns[pass.level] : list.turns.back()).push_back(&pass);
            overlaps = pass.overlapNext;
        }
        passLists.push_back(std::move(list));
    };
    const size_t first = v1 ? 1 : 0;
    for (int phase = 0; phase < 2; ++phase)
        add(motion[phase], PassList::kMotion, first, true, phase);
    add(scored, PassList::kScored, first);
    add(cambi.passes, PassList::kCambi, 1);
    for (size_t i = 0; i < cambi.slotParts.size(); ++i)
        add(cambi.slotParts[i].keepPasses, PassList::kCambi, 1, false, -1, (int)i);
    for (size_t i = 0; i < speed.slotParts.size(); ++i) {  // (a frame takes one of the two: frame_lists)
        add(speed.slotParts[i].speedPasses, PassList::kSpeed, 2, false, -1, (int)i);
        add(speed.slotParts[i].speedPassesHost, PassList::kSpeed, 2, false, -1, (int)i);
    }
    for (size_t i = 0; i < ciede.slotPasses.size(); ++i)
        add(ciede.slotPasses[i], PassList::kCiede, 0, false, -1, (int)i);
    for (size_t i = 0; i < msSsim.slotPasses.size(); ++i)
        add(msSsim.slotPasses[i], PassList::kMsSsim, 0, false, -1, (int)i);
    for (size_t i = 0; i < psnr.slotLuma.size(); ++i) {
        add(psnr.slotLuma[i], PassList::kPsnrLuma, 0, false, -1, (int)i);
        add(psnr.slotChroma[i], PassList::kPsnrChroma, 0, false, -1, (int)i);
    }
    for (size_t i = 0; i < ssim.slotPasses.size(); ++i)
        add(ssim.slotPasses[i], PassList::kSsim, 0, false, -1, (int)i);
    for (uint32_t turn = 0; turn < xpsnr.keptFrames; ++turn)
        for (size_t i = 0; i < xpsnr.slotPasses[turn].size(); ++i)
            add(xpsnr.slotPasses[turn][i], PassList::kXpsnr, 0, true, (int)turn, (int)i, xpsnr.keptFrames);
    for (size_t i = 0; i < psnrHvs.slotPasses.size(); ++i)
        add(psnrHvs.slotPasses[i], PassList::kPsnrHvs, 0, false, -1, (int)i);
    for (int p = 0; p < 3; ++p) {
        VmafPlanes::Plane &plane = vmafPlanes.planes[p];
        for (int phase = 0; phase < 2; ++phase)
            add(plane.motion[phase], PassList::kPlanes + 2 * p, 1, true, phase);
        add(plane.scored, PassList::kPlanes + 2 * p + 1, 1);
    }
}

// The lists a frame runs, chain by chain.
const std::vector<const PassList *> &vv_context::frame_lists(const Recording &r)
{
    const std::vector<Pass> *notTaken = nullptr;  // of SpEED's two lists
    if (speed.on) {
        SpeedFeature::SlotPart &part = speed.slotParts[r.slotIndex];
        // (shared and converting: from speedChroma, which the conversion writes; without shared, speedPasses read it)
        notTaken = part.chromaFromHost || (shared && conversion.on) ? &part.speedPasses : &part.speedPassesHost;
        part.chromaFromHost = false;  // the next frame's: from staging unless vv_chroma_staging says
    }
    frameListsScratch.clear();
    for (const PassList &list : passLists) {
        if ((r.score || list.everyFrame) && (list.phase < 0 || list.phase == (int)(r.index % list.period))
            && (list.slot < 0 || list.slot == (int)r.slotIndex) && list.passes != notTaken
            && !(motion_reads_previous() && list.chain == PassList::kMotion && r.index < vmafV1.motion_lag())
            && !(xpsnr.on && list.chain == PassList::kPsnrLuma))  // (score_frame adds up XPSNR's blocks instead)
            frameListsScratch.push_back(&list);
    }
    return frameListsScratch;
}

// A frame's passes in turns: a turn of each chain, then one barrier, so that
// each waits for its own chain's and the others' passes run beside it (the
// small ones left the GPU idle between barriers, at 1080p most).
void vv_context::record_turns(const Recording &r, const std::vector<const PassList *> &lists)
{
    turnStartsScratch.clear();  // the turn each list starts in: its chain's first, or after the chain's list before
    size_t turns = 0;
    for (size_t i = 0; i < lists.size(); ++i) {
        const bool follows = i > 0 && lists[i - 1]->chain == lists[i]->chain;
        turnStartsScratch.push_back(follows ? turnStartsScratch[i - 1] + lists[i - 1]->turns.size() : lists[i]->firstTurn);
        turns = std::max(turns, turnStartsScratch[i] + lists[i]->turns.size());
    }
    for (size_t turn = 0; turn < turns; ++turn) {
        bool recorded = false;
        for (size_t i = 0; i < lists.size(); ++i) {
            if (turn < turnStartsScratch[i] || turn - turnStartsScratch[i] >= lists[i]->turns.size())
                continue;
            for (const Pass *pass : lists[i]->turns[turn - turnStartsScratch[i]])
                record_pass(r, *pass);
            recorded = true;
        }
        if (recorded)  // (kIndirect: CAMBI's kept c-values, in a VMAF v1 context)
            barrier(r.vk, r.cb, kCompute, kCompute | kTransfer | (v1 ? kIndirect : 0));
    }
}

// Each pass timed, and pass limits (the diagnosis): the passes in their order, each
// finished before the next (its timestamp, its buffers).
void vv_context::record_serial(const Recording &r, const std::vector<const PassList *> &lists)
{
    for (const PassList *list : lists) {
        int done = 0;
        for (const Pass &pass : *list->passes) {
            if (list->chain == PassList::kScored && passLimit && done++ >= passLimit)
                break;
            if (!pass.groups[0] || !pass.groups[1])
                continue;
            record_pass(r, pass);
            barrier(r.vk, r.cb, kCompute, kCompute | kTransfer | kIndirect);
            profiler.stamp(r.cb, r.slotIndex, pass.shader);
        }
    }
}

// VMAF v1 with the frames copied into picRef: the reference kept as the next
// frames' previous one (motion).
void vv_context::keep_previous_reference(const Recording &r)
{
    // Prior passes (record_turns/record_serial, conversion.record, or record_inputs)
    // already emitted a barrier covering kTransfer reads of picRef.
    VkBufferCopy keep = { 0, 0, planeBytes };
    r.vk.vkCmdCopyBuffer(r.cb, picRef.buffer, vmafV1.picPrev[r.index % 2].buffer, 1, &keep);
}

// The sums copied into the slot's result buffer, and what the shaders and the
// copy wrote into host-visible buffers made visible to the host once the
// fence is signalled.
void vv_context::read_back(const Recording &r)
{
    VkBufferCopy back = { 0, 0, (VkDeviceSize)vmafPlanes.sums * 8 };
    r.vk.vkCmdCopyBuffer(r.cb, acc.buffer, r.slot.result.buffer, 1, &back);
    if (xpsnr.on && r.score) {
        VkBufferCopy blk = { 0, 0, xpsnr.blocksDev.size };
        r.vk.vkCmdCopyBuffer(r.cb, xpsnr.blocksDev.buffer, xpsnr.slotBlocks[r.slotIndex].buffer, 1, &blk);
    }
    profiler.stamp(r.cb, r.slotIndex, Profiler::kCopies);
    barrier(r.vk, r.cb, kCompute | kTransfer, kHost);
}
