// Exact integer sum of squared errors for PSNR / PSNR YUV (vv_v1_psnr).
// Matches libvmaf's integer_psnr.c to the last bit for 8-, 10-, and 12-bit planes.
#include "common.slang"

[[vk::push_constant]] uniform uint pc[32];
// pc: 0 w, 1 h, 2 stride (words), 3 refFirst (word), 4 disFirst (word), 5 acc slot
[[vk::binding(0, 0)]] StructuredBuffer<uint> refPlane;
[[vk::binding(1, 0)]] StructuredBuffer<uint> disPlane;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> acc;

groupshared uint gLo, gHi;

void add_u64_shared(uint64_t v)
{
    uint lo = uint(v), hi = uint(v >> 32), old;
    InterlockedAdd(gLo, lo, old);
    uint carry = hi + ((old > ~lo) ? 1u : 0u);
    if (carry != 0)
        InterlockedAdd(gHi, carry);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 inGroup : SV_GroupThreadID, uint local : SV_GroupIndex)
{
    if (local == 0) {
        gLo = 0;
        gHi = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint w = pc[0], h = pc[1], stride = pc[2], refFirst = pc[3], disFirst = pc[4];
    const uint y = group.y * 16u + inGroup.y;
    uint sse = 0;
    if (y < h) {
#if BPC16
        const uint wx = group.x * 16u + inGroup.x;
        const uint x = wx * 2u;
        if (x < w) {
            const uint rw = refPlane[refFirst + y * stride + wx];
            const uint dw = disPlane[disFirst + y * stride + wx];
            const int d0 = int(rw & 0xFFFFu) - int(dw & 0xFFFFu);
            sse += uint(d0 * d0);
            if (x + 1u < w) {
                const int d1 = int(rw >> 16) - int(dw >> 16);
                sse += uint(d1 * d1);
            }
        }
#else
        const uint wx = group.x * 16u + inGroup.x;
        const uint x = wx * 4u;
        if (x < w) {
            const uint rw = refPlane[refFirst + y * stride + wx];
            const uint dw = disPlane[disFirst + y * stride + wx];
            const uint n = min(4u, w - x);
            for (uint k = 0; k < n; ++k) {
                const int d = int((rw >> (k * 8u)) & 0xFFu) - int((dw >> (k * 8u)) & 0xFFu);
                sse += uint(d * d);
            }
        }
#endif
    }

    const uint waveSse = WaveActiveSum(sse);
    if (WaveIsFirstLane() && waveSse != 0)
        add_u64_shared(uint64_t(waveSse));
    GroupMemoryBarrierWithGroupSync();

    if (local == 0 && (gLo != 0 || gHi != 0))
        acc_add64(acc, pc[5], uint2(gLo, gHi));
}
