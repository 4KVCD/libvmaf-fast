// Per-block exact integer (SSE, spatial activity, temporal activity) for XPSNR (vv_v1_xpsnr).
// Matches libvmaf's xpsnr.c / xpsnr_template.c to the last bit.
// One 16x16 workgroup per b x b block; host score_frame() runs XpsnrFeature::score().
//
// The temporal activity needs the one or two frames before. The shader keeps of each frame what the next ones read:
// up to 2048x1152 (b_val 1) its luma, above it (b_val 2) the sums of its 2x2 samples, two to a word. It writes
// them to a buffer it does not read in the same frame: written over the oldest frame's, they took an RTX 5090 five
// times as long.
#include "common.slang"

[[vk::push_constant]] uniform uint pc[32];
// pc: 0 w, 1 h, 2 stride (words), 3 b (block size), 4 w_blk, 5 b_val (1 or 2),
//     6 flags (bit 0: second_order (fps>=32), bit 1: has_m1 (frame>=1), bit 2: has_m2 (frame>=2),
//              bit 3: not scored, only kept for the next frames)
//     7 orgFirst (word), 8 recFirst (word), 9 keptStride (words)
[[vk::binding(0, 0)]] StructuredBuffer<uint> orgPlane;
[[vk::binding(1, 0)]] StructuredBuffer<uint> recPlane;
// What was kept of the frame before (second order only) and of the oldest one read (second order: the frame before
// last; first order: the frame before), and where this frame's goes.
[[vk::binding(2, 0)]] StructuredBuffer<uint> keptBefore;
[[vk::binding(3, 0)]] StructuredBuffer<uint> keptOldest;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> kept;
// Output: 6 uints (3 uint64s: sse, sa, ta) per block.
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> blocksOut;

groupshared uint gLo[3], gHi[3];

void add_shared(uint idx, uint64_t v)
{
    uint lo = uint(v), hi = uint(v >> 32), old;
    InterlockedAdd(gLo[idx], lo, old);
    uint carry = hi + ((old > ~lo) ? 1u : 0u);
    if (carry != 0)
        InterlockedAdd(gHi[idx], carry);
}

// Samples are handled as pairs: two neighbours in a word's 16-bit halves, the left one low. Sums of two rows (and
// of 2x2 samples, 14 bits at most) still fit, so pairs are added as they are.
int left(uint pair) { return int(pair & 0xFFFFu); }
int right(uint pair) { return int(pair >> 16); }
int both(uint pair) { return left(pair) + right(pair); }

#if !BPC16
uint widened(uint twoBytes) { return (twoBytes & 0xFFu) | ((twoBytes & 0xFF00u) << 8); }
#endif

// The samples x .. x+3 of a row; x is a multiple of 4. (16-bit: the second word only if the row has it.)
uint2 four_samples(StructuredBuffer<uint> plane, uint rowStart, uint x, uint stride)
{
#if BPC16
    const uint at = x / 2u;
    return uint2(plane[rowStart + at], plane[rowStart + min(at + 1u, stride - 1u)]);
#else
    const uint word = plane[rowStart + x / 4u];
    return uint2(widened(word & 0xFFFFu), widened(word >> 16));
#endif
}

// The original's samples x-2 .. x+5 of row y; x is a multiple of 4. Outside the picture it reads some sample inside:
// callers do not use those.
uint4 eight_samples(int x, int y, int h, int stride, uint first)
{
    const uint row = first + uint(clamp(y, 0, h - 1) * stride);
    const int last = stride - 1;
#if BPC16
    const int at = x / 2;
    return uint4(orgPlane[row + uint(max(at - 1, 0))], orgPlane[row + uint(at)],
                 orgPlane[row + uint(min(at + 1, last))], orgPlane[row + uint(min(at + 2, last))]);
#else
    const int at = x / 4;
    const uint before = orgPlane[row + uint(max(at - 1, 0))], here = orgPlane[row + uint(at)],
               after = orgPlane[row + uint(min(at + 1, last))];
    return uint4(widened(before >> 16), widened(here & 0xFFFFu), widened(here >> 16), widened(after & 0xFFFFu));
#endif
}

uint squared_differences(uint org, uint rec, bool hasLeft, bool hasRight)
{
    const int l = hasLeft ? left(org) - left(rec) : 0, r = hasRight ? right(org) - right(rec) : 0;
    return uint(l * l) + uint(r * r);
}

// The high-pass around the 2x2 samples in the middle pairs (.y) of rows 0 and 1, of three pairs a row:
// outer: rows -2 and 3 added, near: rows -1 and 2, inner: rows 0 and 1.
uint high_pass_2x2(uint3 outer, uint3 near, uint3 inner)
{
    const int f = 12 * both(inner.y) - 3 * (right(inner.x) + left(inner.z)) - left(inner.x) - right(inner.z)
                - 3 * both(near.y) - 2 * (right(near.x) + left(near.z)) - left(near.x) - right(near.z)
                - right(outer.x) - both(outer.y) - left(outer.z);
    return uint(abs(f));
}

// The high-pass of one sample: of its row the samples before, at and after it, and of the rows above and below added.
uint high_pass(int before, int at, int after, int nearBefore, int nearAt, int nearAfter)
{
    return uint(abs(12 * at - 2 * (before + after + nearAt) - nearBefore - nearAfter));
}

// The change from the frames before, of a sample or a 2x2 sum; `before`: the frame before (second order), `oldest`.
uint change(int now, int before, int oldest, bool secondOrder)
{
    return uint(abs(secondOrder ? now - 2 * before + oldest : now - oldest));
}

uint change_of_pair(uint now, uint before, uint oldest, bool secondOrder, bool hasLeft, bool hasRight)
{
    return (hasLeft ? change(left(now), left(before), left(oldest), secondOrder) : 0u)
         + (hasRight ? change(right(now), right(before), right(oldest), secondOrder) : 0u);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 inGroup : SV_GroupThreadID, uint local : SV_GroupIndex)
{
    if (local < 3) {
        gLo[local] = 0;
        gHi[local] = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    const int w = int(pc[0]), h = int(pc[1]), stride = int(pc[2]);
    const int b = int(pc[3]), w_blk = int(pc[4]), b_val = int(pc[5]);
    const uint flags = pc[6], orgFirst = pc[7], recFirst = pc[8], keptStride = pc[9];
    const bool secondOrder = (flags & 1u) != 0u;
    const bool hasBefore = (flags & 2u) != 0u;
    const bool hasOldest = (flags & (secondOrder ? 4u : 2u)) != 0u;
    const bool scored = (flags & 8u) == 0u;

    const int ox = int(group.x) * b;
    const int oy = int(group.y) * b;
    const int bw = min(b, w - ox);
    const int bh = min(b, h - oy);

    // The part of the block with spatial activity, and whether the block has any activity at all.
    const int x_act = ox > 0 ? 0 : b_val;
    const int y_act = oy > 0 ? 0 : b_val;
    const int w_act = (ox + bw < w) ? bw : (bw - b_val);
    const int h_act = (oy + bh < h) ? bh : (bh - b_val);
    const bool validAct = (b >= 4) && (w_act > x_act) && (h_act > y_act);

    uint64_t sse = 0;
    uint sa = 0, ta = 0;  // (a thread's fit 32 bits: some hundred values below 2^18)
    if (b < 4) {
        // Pictures under 2025 samples: blocks of one, which begin inside a word.
        if (local == 0 && scored) {
#if BPC16
            const uint at = uint(oy * stride + ox / 2), shift = uint(ox & 1) * 16u, mask = 0xFFFFu;
#else
            const uint at = uint(oy * stride + ox / 4), shift = uint(ox & 3) * 8u, mask = 0xFFu;
#endif
            const int d = int((orgPlane[orgFirst + at] >> shift) & mask)
                        - int((recPlane[recFirst + at] >> shift) & mask);
            sse = uint64_t(uint(d * d));
        }
    } else {
        // Else b is a multiple of 4: a thread takes 4 samples of a row (b_val 1), or of two (b_val 2), at a time,
        // and no word is two blocks'.
        for (int y = int(inGroup.y) * b_val; y < bh; y += 16 * b_val) {
            const int py = oy + y;
            const bool rowActive = y >= y_act && y < h_act;
            uint rowSse = 0;  // (a row's fits 32 bits, a whole thread's only up to b = 256 at 12 bits)
            for (int x = int(inGroup.x) * 4; x < bw; x += 64) {
                const int px = ox + x;
                const bool4 inside = int4(x, x + 1, x + 2, x + 3) < bw;
                const uint4 row0 = eight_samples(px, py, h, stride, orgFirst);
                uint4 row1 = 0;
                if (b_val > 1)
                    row1 = eight_samples(px, py + 1, h, stride, orgFirst);

                if (scored) {
                    const uint2 rec0 = four_samples(recPlane, recFirst + uint(py * stride), uint(px), uint(stride));
                    rowSse += squared_differences(row0.y, rec0.x, inside.x, inside.y)
                            + squared_differences(row0.z, rec0.y, inside.z, inside.w);
                    if (b_val > 1) {
                        const uint2 rec1 = four_samples(recPlane, recFirst + uint((py + 1) * stride), uint(px),
                                                        uint(stride));
                        rowSse += squared_differences(row1.y, rec1.x, inside.x, inside.y)
                                + squared_differences(row1.z, rec1.y, inside.z, inside.w);
                    }
                }
                if (!validAct)
                    continue;

                if (b_val > 1) {
                    if (scored && rowActive && w_act > 12) {
                        const uint4 inner = row0 + row1;
                        const uint4 near = eight_samples(px, py - 1, h, stride, orgFirst)
                                         + eight_samples(px, py + 2, h, stride, orgFirst);
                        const uint4 outer = eight_samples(px, py - 2, h, stride, orgFirst)
                                          + eight_samples(px, py + 3, h, stride, orgFirst);
                        if (x >= x_act && x < w_act)
                            sa += high_pass_2x2(outer.xyz, near.xyz, inner.xyz);
                        if (x + 2 < w_act)
                            sa += high_pass_2x2(outer.yzw, near.yzw, inner.yzw);
                    }
                    const uint sums = uint(both(row0.y + row1.y)) | (uint(both(row0.z + row1.z)) << 16);
                    const uint at = uint(py / 2) * keptStride + uint(px / 4);
                    const uint before = secondOrder && hasBefore ? keptBefore[at] : 0u;
                    const uint oldest = hasOldest ? keptOldest[at] : 0u;
                    kept[at] = sums;
                    ta += change_of_pair(sums, before, oldest, secondOrder, inside.x, inside.z);
                } else {
                    if (scored && rowActive) {
                        const uint4 near = eight_samples(px, py - 1, h, stride, orgFirst)
                                         + eight_samples(px, py + 1, h, stride, orgFirst);
                        const int c[6] = { right(row0.x), left(row0.y), right(row0.y), left(row0.z), right(row0.z),
                                           left(row0.w) };
                        const int n[6] = { right(near.x), left(near.y), right(near.y), left(near.z), right(near.z),
                                           left(near.w) };
                        for (int k = 0; k < 4; ++k) {
                            if (x + k >= x_act && x + k < w_act)
                                sa += high_pass(c[k], c[k + 1], c[k + 2], n[k], n[k + 1], n[k + 2]);
                        }
                    }
                    uint2 before = 0, oldest = 0;
#if BPC16
                    const uint at = uint(py) * keptStride + uint(px / 2);
                    const bool second = inside.z;  // (else the word may be the next row's)
                    if (secondOrder && hasBefore)
                        before = uint2(keptBefore[at], second ? keptBefore[at + 1u] : 0u);
                    if (hasOldest)
                        oldest = uint2(keptOldest[at], second ? keptOldest[at + 1u] : 0u);
                    kept[at] = row0.y;
                    if (second)
                        kept[at + 1u] = row0.z;
#else
                    const uint at = uint(py) * keptStride + uint(px / 4);
                    if (secondOrder && hasBefore)
                        before = uint2(widened(keptBefore[at] & 0xFFFFu), widened(keptBefore[at] >> 16));
                    if (hasOldest)
                        oldest = uint2(widened(keptOldest[at] & 0xFFFFu), widened(keptOldest[at] >> 16));
                    kept[at] = (row0.y & 0xFFu) | ((row0.y >> 8) & 0xFF00u) | ((row0.z & 0xFFu) << 16)
                             | ((row0.z << 8) & 0xFF000000u);
#endif
                    ta += change_of_pair(row0.y, before.x, oldest.x, secondOrder, inside.x, inside.y)
                        + change_of_pair(row0.z, before.y, oldest.y, secondOrder, inside.z, inside.w);
                }
            }
            sse += uint64_t(rowSse);
        }
    }
    if (!scored)
        return;

    const uint64_t waveSse = wave_sum_u64(sse);
    const uint64_t waveSa = wave_sum_u64(uint64_t(sa));
    const uint64_t waveTa = wave_sum_u64(uint64_t(ta) * 2u);
    if (WaveIsFirstLane()) {
        if (waveSse != 0) add_shared(0, waveSse);
        if (waveSa != 0)  add_shared(1, waveSa);
        if (waveTa != 0)  add_shared(2, waveTa);
    }
    GroupMemoryBarrierWithGroupSync();

    if (local == 0) {
        const uint blk = group.y * uint(w_blk) + group.x;
        blocksOut[blk * 6u + 0u] = gLo[0];
        blocksOut[blk * 6u + 1u] = gHi[0];
        blocksOut[blk * 6u + 2u] = gLo[1];
        blocksOut[blk * 6u + 3u] = gHi[1];
        blocksOut[blk * 6u + 4u] = gLo[2];
        blocksOut[blk * 6u + 5u] = gHi[2];
    }
}
