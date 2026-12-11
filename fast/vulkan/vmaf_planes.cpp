// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VMAF v0.6.1's and NEG's features of a picture's Y, Cb and Cr in a VMAF v1 context: VmafFeatures' passes, a set
// a plane.
#include "vmaf_planes.h"

#include <algorithm>

namespace vv {

namespace {

// A list's passes level by level, those of a level overlapping (Pass::overlapNext): the turns record_turns records
// them in (its chains are VMAF v1's, whose passes say which overlap; VmafFeatures' say their level).
void turns_by_level(std::vector<Pass> &list)
{
    std::stable_sort(list.begin(), list.end(), [](const Pass &a, const Pass &b) { return a.level < b.level; });
    for (size_t i = 0; i < list.size(); ++i)
        list[i].overlapNext = i + 1 < list.size() && list[i + 1].level == list[i].level;
}

} // namespace

int VmafPlanes::enable(const BuildEnv &env, Buffer &logTable)
{
    VulkanDevice &gpu = env.gpu;
    PassBuilder &builder = env.builder;
    if (int error = gpu.create_buffer(divTable, 65536 * 4, Memory::device))
        return error;
    std::vector<uint32_t> table(65536);
    division_table(table.data(), false);
    if (int error = env.upload(divTable, table.data(), table.size() * 4))
        return error;
    builder.unordered.push_back(&divTable);  // (passes only read it, as the context's tables)
    unsigned blocks = 0;
    for (int p = 0; p < 3; ++p) {
        if (!(mask & (1u << p)))
            continue;
        Plane &plane = planes[p];
        plane.slotBase = kSlots + blocks++ * kVmafSlots;
        const bool own = plane.read != Plane::kContext;  // its picRef and picDis: copies or stand-ins
        const VmafFeatures::Shared shared = { own ? &plane.picRef : nullptr, own ? &plane.picDis : nullptr,
                                              nullptr, nullptr, nullptr, plane.bandsRef, plane.bandsDis, nullptr, 0 };
        if (int error = plane.vmaf.create_buffers(gpu, shared, plane.w, plane.h, plane.planeBytes, false,
                                                  plane.read == Plane::kInPlace, 0))
            return error;
        if (int error = plane.vmaf.clear(gpu, env.slots[0].commands, shared))
            return error;
        if (plane.read == Plane::kInPlace) {  // its passes that read the pictures: a set a slot (PassBuilder::stands)
            PassBuilder::Stand ref{ &plane.picRef, {} }, dis{ &plane.picDis, {} };
            for (const std::pair<Bound, Bound> &slot : plane.from) {
                ref.slots.push_back(slot.first);
                dis.slots.push_back(slot.second);
            }
            builder.stands.push_back(ref);
            builder.stands.push_back(dis);
        }
        Buffer &picRef = own ? plane.picRef : env.picRef, &picDis = own ? plane.picDis : env.picDis;
        builder.unordered.push_back(&picRef);
        builder.unordered.push_back(&picDis);
        // The plane as a VMAF context's luma: its size and rows, all three features, its own lists.
        const BuildEnv planeEnv{ gpu, builder, env.slots, plane.w, plane.h, env.bpc, plane.strideBytes,
                                 plane.planeBytes, 0, 0, plane.read == Plane::kInPlace, env.split, env.pictures,
                                 env.shared, env.resize2d, env.colourAcross, env.narrowScratch, env.sharedChroma,
                                 env.sharedChromaSpacing, env.sharedChromaStride, picRef, picDis, env.acc, divTable,
                                 plane.bandsRef, plane.bandsDis, plane.motion, plane.scored, env.upload, env.compile };
        // With the chroma, the planes' passes share their pipelines (Pass::pushed). Made for each plane's size
        // they were 2.2 s of compiling at a size new to an RTX 3070's driver, and no faster there.
        builder.pushed = reads_chroma();
        const int error = plane.vmaf.build(planeEnv, logTable, plane.slotBase);
        builder.pushed = false;
        if (error)
            return error;
        for (std::vector<Pass> *list : { &plane.motion[0], &plane.motion[1], &plane.scored })
            turns_by_level(*list);
    }
    sums = kSlots + blocks * kVmafSlots;
    return env.compile();
}

} // namespace vv
