// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// ADM, the denominator: adm_csf_den_scale_line_kernel (SCALE0) and
// adm_csf_den_s123_line_kernel of adm_csf_den.cu, the sum of the reference
// bands' cubes.
//
// The CUDA kernels round each warp's partial sum before adding it to the
// total, so the total depends on which columns share a warp. The same
// columns share one here: a block of 128 threads takes 1024 columns of a
// row, thread t the columns t, t + 128, ..., and threads 32k..32k+31 are a
// warp.
//
// WHOLE_ROWS: as libvmaf's CPU code (integer_adm.c), which rounds each row's
// sum once. A group takes a whole row, thread t the columns t, t + 128, ...
// up to its end, and the four warps' sums are added before they are rounded.
#ifndef WHOLE_ROWS
#define WHOLE_ROWS 0
#endif
#include "common.slang"

struct Params {
    int top, left, right;
    int stride;
    uint shiftSq, addSq;
    uint shiftCub, addCub;
    uint shiftAccum, addAccum;  // (addAccum: ADD_ACCUM below; here for the places of the others)
    uint slot;
};
[[vk::push_constant]] Params pc;
#include "params.slang"
[vk::constant_id(0)] const int kSpec_top = 0;
#define P_top PARAM(top)
[vk::constant_id(1)] const int kSpec_left = 0;
#define P_left PARAM(left)
[vk::constant_id(2)] const int kSpec_right = 0;
#define P_right PARAM(right)
[vk::constant_id(3)] const int kSpec_stride = 0;
#define P_stride PARAM(stride)
[vk::constant_id(4)] const uint kSpec_shiftSq = 0;
#define P_shiftSq PARAM(shiftSq)
[vk::constant_id(5)] const uint kSpec_addSq = 0;
#define P_addSq PARAM(addSq)
[vk::constant_id(6)] const uint kSpec_shiftCub = 0;
#define P_shiftCub PARAM(shiftCub)
[vk::constant_id(7)] const uint kSpec_addCub = 0;
#define P_addCub PARAM(addCub)
[vk::constant_id(8)] const uint kSpec_shiftAccum = 0;
#define P_shiftAccum PARAM(shiftAccum)
[vk::constant_id(10)] const uint kSpec_slot = 0;
#define P_slot PARAM(slot)
[[vk::binding(0, 0)]] StructuredBuffer<uint> refBands;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> acc;

// addAccum, half of the last shift's divisor (0 for no shift), in 64 bits. Not
// uint64_t(P_addAccum): widening a specialization constant is an operation
// SPIR-V has for shaders only from version 1.4 on.
#define ADD_ACCUM ((uint64_t(1) << P_shiftAccum) >> 1)

// The columns a thread takes, at most.
#if WHOLE_ROWS
#define COLUMNS ((P_right - P_left + 127) / 128)
#else
#define COLUMNS 8
#endif

groupshared uint64_t gSums[128 * 3];
// Each warp's sums in eight parts a band: [warp][band][part].
groupshared uint64_t gParts[4 * 3 * 8];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint local : SV_GroupIndex)
{
    int row = (P_top + int(group.y)) * P_stride;
    int j = P_left + 1024 * int(group.x) + int(local);
    uint64_t sums[3] = { 0, 0, 0 };
    for (int i = 0; i < COLUMNS; ++i) {
        if (j < P_right) {
            int bands[3];
            adm_hvd(refBands, row + j, SCALE0 != 0, bands);
            for (int b = 0; b < 3; ++b) {
                int value = bands[b];
#if SCALE0
                uint64_t t = uint64_t(uint(abs(value)) & 0xFFFFu);
                sums[b] += t * t * t;
#else
                uint64_t t = uint64_t(uint(abs(value)));
                sums[b] += ((((t * t + P_addSq) >> P_shiftSq) * t) + P_addCub) >> P_shiftCub;
#endif
            }
        }
        j += 128;
    }
    for (int b = 0; b < 3; ++b)
        gSums[local * 3 + b] = sums[b];
    GroupMemoryBarrierWithGroupSync();
    // A warp's 32 threads' sums of a band added up in eight parts of four
    // (24 of its threads, a part each), then the parts (three threads, a
    // band each): the warp's sum, whatever the order, then rounded (with
    // WHOLE_ROWS only after the four warps' are added).
    const uint warp = local / 32, lane = local % 32;
    if (lane < 24) {
        const uint b = lane / 8, part = lane % 8, first = warp * 32 + part * 4;
        uint64_t sum = 0;
        for (uint t = 0; t < 4; ++t)
            sum += gSums[(first + t) * 3 + b];
        gParts[(warp * 3 + b) * 8 + part] = sum;
    }
    GroupMemoryBarrierWithGroupSync();
#if WHOLE_ROWS
    // The row's sum: one thread a band adds up all four warps' parts.
    if (local < 3) {
        uint64_t sum = 0;
        for (uint part = 0; part < 4 * 8; ++part)
            sum += gParts[(part / 8 * 3 + lane) * 8 + part % 8];
#else
    if (lane < 3) {
        uint64_t sum = 0;
        for (uint part = 0; part < 8; ++part)
            sum += gParts[(warp * 3 + lane) * 8 + part];
#endif
        sum = (sum + ADD_ACCUM) >> P_shiftAccum;
        if (sum != 0)
            acc_add64(acc, P_slot + lane, sum);
    }
}
