// Per-block exact integer (SSE, spatial activity, temporal activity) for XPSNR (vv_v1_xpsnr).
// Matches libvmaf's xpsnr.c / xpsnr_template.c to the last bit.
// One 16x16 workgroup per b x b block; host collect() runs block_ms_act() + smooth_weights().
#include "common.slang"

[[vk::push_constant]] uniform uint pc[32];
// pc: 0 w, 1 h, 2 stride (words), 3 b (block size), 4 w_blk, 5 b_val (1 or 2),
//     6 flags (bit 0: second_order (fps>=32), bit 1: has_m1 (frame>=1), bit 2: has_m2 (frame>=2))
//     7 orgFirst (word), 8 recFirst (word)
[[vk::binding(0, 0)]] StructuredBuffer<uint> orgPlane;
[[vk::binding(1, 0)]] StructuredBuffer<uint> recPlane;
[[vk::binding(2, 0)]] StructuredBuffer<uint> m1Plane;
[[vk::binding(3, 0)]] StructuredBuffer<uint> m2Plane;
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

int sample_at(StructuredBuffer<uint> buf, int x, int y, uint stride, uint first)
{
#if BPC16
    const uint w = buf[first + uint(y) * stride + uint(x >> 1)];
    return int((w >> ((x & 1) * 16)) & 0xFFFFu);
#else
    const uint w = buf[first + uint(y) * stride + uint(x >> 2)];
    return int((w >> ((x & 3) * 8)) & 0xFFu);
#endif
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

    const int w = int(pc[0]), h = int(pc[1]);
    const uint stride = pc[2];
    const int b = int(pc[3]), w_blk = int(pc[4]), b_val = int(pc[5]);
    const uint flags = pc[6], orgFirst = pc[7], recFirst = pc[8];
    const bool secondOrder = (flags & 1u) != 0u;
    const bool hasM1 = (flags & 2u) != 0u;
    const bool hasM2 = (flags & 4u) != 0u;

    const int ox = int(group.x) * b;
    const int oy = int(group.y) * b;
    const int bw = min(b, w - ox);
    const int bh = min(b, h - oy);

    // 1. Block SSE over [0..bw) x [0..bh)
    uint64_t sse = 0;
    for (int y = int(inGroup.y); y < bh; y += 16) {
        for (int x = int(inGroup.x); x < bw; x += 16) {
            const int d = sample_at(orgPlane, ox + x, oy + y, stride, orgFirst)
                        - sample_at(recPlane, ox + x, oy + y, stride, recFirst);
            sse += uint64_t(uint(d * d));
        }
    }

    // 2. Spatial and temporal activity (skipped if block is too small or b < 4)
    const int x_act = ox > 0 ? 0 : b_val;
    const int y_act = oy > 0 ? 0 : b_val;
    const int w_act = (ox + bw < w) ? bw : (bw - b_val);
    const int h_act = (oy + bh < h) ? bh : (bh - b_val);
    const bool validAct = (b >= 4) && (w_act > x_act) && (h_act > y_act);

    uint64_t sa = 0, ta = 0;
    if (validAct) {
        if (b_val > 1) {
            // Highpass with 2x2 downsampling (UHD / > 2048x1152)
            if (w_act > 12) {
                for (int y = y_act + int(inGroup.y) * 2; y < h_act; y += 32) {
                    const int py = oy + y;
                    for (int x = x_act + int(inGroup.x) * 2; x < w_act; x += 32) {
                        const int px = ox + x;
                        const int f =
                            12 * (sample_at(orgPlane, px,     py,     stride, orgFirst) + sample_at(orgPlane, px + 1, py,     stride, orgFirst)
                                + sample_at(orgPlane, px,     py + 1, stride, orgFirst) + sample_at(orgPlane, px + 1, py + 1, stride, orgFirst))
                           - 3 * (sample_at(orgPlane, px,     py - 1, stride, orgFirst) + sample_at(orgPlane, px + 1, py - 1, stride, orgFirst)
                                + sample_at(orgPlane, px,     py + 2, stride, orgFirst) + sample_at(orgPlane, px + 1, py + 2, stride, orgFirst))
                           - 3 * (sample_at(orgPlane, px - 1, py,     stride, orgFirst) + sample_at(orgPlane, px + 2, py,     stride, orgFirst)
                                + sample_at(orgPlane, px - 1, py + 1, stride, orgFirst) + sample_at(orgPlane, px + 2, py + 1, stride, orgFirst))
                           - 2 * (sample_at(orgPlane, px - 1, py - 1, stride, orgFirst) + sample_at(orgPlane, px + 2, py - 1, stride, orgFirst)
                                + sample_at(orgPlane, px - 1, py + 2, stride, orgFirst) + sample_at(orgPlane, px + 2, py + 2, stride, orgFirst))
                               - (sample_at(orgPlane, px - 1, py - 2, stride, orgFirst) + sample_at(orgPlane, px,     py - 2, stride, orgFirst)
                                + sample_at(orgPlane, px + 1, py - 2, stride, orgFirst) + sample_at(orgPlane, px + 2, py - 2, stride, orgFirst)
                                + sample_at(orgPlane, px - 1, py + 3, stride, orgFirst) + sample_at(orgPlane, px,     py + 3, stride, orgFirst)
                                + sample_at(orgPlane, px + 1, py + 3, stride, orgFirst) + sample_at(orgPlane, px + 2, py + 3, stride, orgFirst)
                                + sample_at(orgPlane, px - 2, py - 1, stride, orgFirst) + sample_at(orgPlane, px - 2, py,     stride, orgFirst)
                                + sample_at(orgPlane, px - 2, py + 1, stride, orgFirst) + sample_at(orgPlane, px - 2, py + 2, stride, orgFirst)
                                + sample_at(orgPlane, px + 3, py - 1, stride, orgFirst) + sample_at(orgPlane, px + 3, py,     stride, orgFirst)
                                + sample_at(orgPlane, px + 3, py + 1, stride, orgFirst) + sample_at(orgPlane, px + 3, py + 2, stride, orgFirst));
                        sa += uint64_t(uint(abs(f)));
                    }
                }
            }
            for (int y = int(inGroup.y) * 2; y < bh; y += 32) {
                const int py = oy + y;
                for (int x = int(inGroup.x) * 2; x < bw; x += 32) {
                    const int px = ox + x;
                    const int s0 = sample_at(orgPlane, px, py, stride, orgFirst) + sample_at(orgPlane, px + 1, py, stride, orgFirst)
                                 + sample_at(orgPlane, px, py + 1, stride, orgFirst) + sample_at(orgPlane, px + 1, py + 1, stride, orgFirst);
                    const int s1 = hasM1 ? (sample_at(m1Plane, px, py, stride, 0u) + sample_at(m1Plane, px + 1, py, stride, 0u)
                                          + sample_at(m1Plane, px, py + 1, stride, 0u) + sample_at(m1Plane, px + 1, py + 1, stride, 0u)) : 0;
                    int t;
                    if (!secondOrder) {
                        t = s0 - s1;
                    } else {
                        const int s2 = hasM2 ? (sample_at(m2Plane, px, py, stride, 0u) + sample_at(m2Plane, px + 1, py, stride, 0u)
                                              + sample_at(m2Plane, px, py + 1, stride, 0u) + sample_at(m2Plane, px + 1, py + 1, stride, 0u)) : 0;
                        t = s0 - 2 * s1 + s2;
                    }
                    ta += uint64_t(uint(abs(t))) * 2u;
                }
            }
        } else {
            // <= HD highpass without downsampling
            for (int y = y_act + int(inGroup.y); y < h_act; y += 16) {
                const int py = oy + y;
                for (int x = x_act + int(inGroup.x); x < w_act; x += 16) {
                    const int px = ox + x;
                    const int f = 12 * sample_at(orgPlane, px, py, stride, orgFirst)
                                - 2 * (sample_at(orgPlane, px - 1, py, stride, orgFirst) + sample_at(orgPlane, px + 1, py, stride, orgFirst)
                                     + sample_at(orgPlane, px, py - 1, stride, orgFirst) + sample_at(orgPlane, px, py + 1, stride, orgFirst))
                                - (sample_at(orgPlane, px - 1, py - 1, stride, orgFirst) + sample_at(orgPlane, px + 1, py - 1, stride, orgFirst)
                                 + sample_at(orgPlane, px - 1, py + 1, stride, orgFirst) + sample_at(orgPlane, px + 1, py + 1, stride, orgFirst));
                    sa += uint64_t(uint(abs(f)));
                }
            }
            for (int y = int(inGroup.y); y < bh; y += 16) {
                const int py = oy + y;
                for (int x = int(inGroup.x); x < bw; x += 16) {
                    const int px = ox + x;
                    const int s0 = sample_at(orgPlane, px, py, stride, orgFirst);
                    const int s1 = hasM1 ? sample_at(m1Plane, px, py, stride, 0u) : 0;
                    int t;
                    if (!secondOrder) {
                        t = s0 - s1;
                    } else {
                        const int s2 = hasM2 ? sample_at(m2Plane, px, py, stride, 0u) : 0;
                        t = s0 - 2 * s1 + s2;
                    }
                    ta += uint64_t(uint(abs(t))) * 2u;
                }
            }
        }
    }

    if (sse != 0) add_shared(0, sse);
    if (sa != 0)  add_shared(1, sa);
    if (ta != 0)  add_shared(2, ta);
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
