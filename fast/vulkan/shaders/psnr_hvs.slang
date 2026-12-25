// PSNR-HVS-M (vv_v1_psnr_hvs): exact Daala 8x8 integer DCT + contrast masking + CSF weighting.
// Matches libvmaf's third_party/xiph/psnr_hvs.c for Y, Cb, and Cr (8-, 10-, and 12-bit).
// Built with NO_CONTRACTION=1 (except on MoltenVK: MOLTENVK_CONTRACTED). Eight threads per step-7 overlapping 8x8 block (BLOCKS blocks a
// workgroup): subgroup shuffles handle all 4-lane/8-lane reductions with zero SLM, and Pass-1
// DCT outputs (bounded to ~+/-12000 even at 12-bit) pack ref+dis into one uint16-pair SLM array
// (~1.4 KB in total for 4 blocks, ~9.3 KB for 32; 1 transpose barrier).
#include "common.slang"

[[vk::push_constant]] uniform uint pc[32];
// pc: 0 w, 1 h, 2 stride (words), 3 refFirst (word), 4 disFirst (word),
//     5 plane (0=Y, 1=Cb, 2=Cr), 6 acc slot base (2 uint64 slots: int part, frac*2^24 part)
[[vk::binding(0, 0)]] StructuredBuffer<uint> refPlane;
[[vk::binding(1, 0)]] StructuredBuffer<uint> disPlane;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> acc;

static const float kCsf[3][64] = {
    {
        1.6193873005, 2.2901594831, 2.08509755623, 1.48366094411, 1.00227514334, 0.678296995242, 0.466224900598, 0.3265091542,
        2.2901594831, 1.94321815382, 2.04793073064, 1.68731108984, 1.2305666963, 0.868920337363, 0.61280991668, 0.436405793551,
        2.08509755623, 2.04793073064, 1.34329019223, 1.09205635862, 0.875748795257, 0.670882927016, 0.501731932449, 0.372504254596,
        1.48366094411, 1.68731108984, 1.09205635862, 0.772819797575, 0.605636379554, 0.48309405692, 0.380429446972, 0.295774038565,
        1.00227514334, 1.2305666963, 0.875748795257, 0.605636379554, 0.448996256676, 0.352889268808, 0.283006984131, 0.226951348204,
        0.678296995242, 0.868920337363, 0.670882927016, 0.48309405692, 0.352889268808, 0.27032073436, 0.215017739696, 0.17408067321,
        0.466224900598, 0.61280991668, 0.501731932449, 0.380429446972, 0.283006984131, 0.215017739696, 0.168869545842, 0.136153931001,
        0.3265091542, 0.436405793551, 0.372504254596, 0.295774038565, 0.226951348204, 0.17408067321, 0.136153931001, 0.109083846276
    },
    {
        1.91113096927, 2.46074210438, 1.18284184739, 1.14982565193, 1.05017074788, 0.898018824055, 0.74725392039, 0.615105596242,
        2.46074210438, 1.58529308355, 1.21363250036, 1.38190029285, 1.33100189972, 1.17428548929, 0.996404342439, 0.830890433625,
        1.18284184739, 1.21363250036, 0.978712413627, 1.02624506078, 1.03145147362, 0.960060382087, 0.849823426169, 0.731221236837,
        1.14982565193, 1.38190029285, 1.02624506078, 0.861317501629, 0.801821139099, 0.751437590932, 0.685398513368, 0.608694761374,
        1.05017074788, 1.33100189972, 1.03145147362, 0.801821139099, 0.676555426187, 0.605503172737, 0.55002013668, 0.495804539034,
        0.898018824055, 1.17428548929, 0.960060382087, 0.751437590932, 0.605503172737, 0.514674450957, 0.454353482512, 0.407050308965,
        0.74725392039, 0.996404342439, 0.849823426169, 0.685398513368, 0.55002013668, 0.454353482512, 0.389234902883, 0.342353999733,
        0.615105596242, 0.830890433625, 0.731221236837, 0.608694761374, 0.495804539034, 0.407050308965, 0.342353999733, 0.295530605237
    },
    {
        2.03871978502, 2.62502345193, 1.26180942886, 1.11019789803, 1.01397751469, 0.867069376285, 0.721500455585, 0.593906509971,
        2.62502345193, 1.69112867013, 1.17180569821, 1.3342742857, 1.28513006198, 1.13381474809, 0.962064122248, 0.802254508198,
        1.26180942886, 1.17180569821, 0.944981930573, 0.990876405848, 0.995903384143, 0.926972725286, 0.820534991409, 0.706020324706,
        1.11019789803, 1.3342742857, 0.990876405848, 0.831632933426, 0.77418706195, 0.725539939514, 0.661776842059, 0.587716619023,
        1.01397751469, 1.28513006198, 0.995903384143, 0.77418706195, 0.653238524286, 0.584635025748, 0.531064164893, 0.478717061273,
        0.867069376285, 1.13381474809, 0.926972725286, 0.725539939514, 0.584635025748, 0.496936637883, 0.438694579826, 0.393021669543,
        0.721500455585, 0.962064122248, 0.820534991409, 0.661776842059, 0.531064164893, 0.438694579826, 0.375820256136, 0.330555063063,
        0.593906509971, 0.802254508198, 0.706020324706, 0.587716619023, 0.478717061273, 0.393021669543, 0.330555063063, 0.285345396658
    }
};

int dct_rshift1(int a)
{
    return int((uint(a) >> 31) + uint(a)) >> 1;
}

void fdct8(inout int v0, inout int v1, inout int v2, inout int v3,
           inout int v4, inout int v5, inout int v6, inout int v7)
{
    int t0 = v0, t4 = v1, t2 = v2, t6 = v3, t7 = v4, t3 = v5, t5 = v6, t1 = v7;
    t1 = t0 - t1;
    int t1h = dct_rshift1(t1);
    t0 -= t1h;
    t4 += t5;
    int t4h = dct_rshift1(t4);
    t5 -= t4h;
    t3 = t2 - t3;
    t2 -= dct_rshift1(t3);
    t6 += t7;
    int t6h = dct_rshift1(t6);
    t7 = t6h - t7;
    t0 += t6h;
    t6 = t0 - t6;
    t2 = t4h - t2;
    t4 = t2 - t4;
    t0 -= (t4 * 13573 + 16384) >> 15;
    t4 += (t0 * 11585 + 8192) >> 14;
    t0 -= (t4 * 13573 + 16384) >> 15;
    t6 -= (t2 * 21895 + 16384) >> 15;
    t2 += (t6 * 15137 + 8192) >> 14;
    t6 -= (t2 * 21895 + 16384) >> 15;
    t3 += (t5 * 19195 + 16384) >> 15;
    t5 += (t3 * 11585 + 8192) >> 14;
    t3 -= (t5 * 7489 + 4096) >> 13;
    t7 = dct_rshift1(t5) - t7;
    t5 -= t7;
    t3 = t1h - t3;
    t1 -= t3;
    t7 += (t1 * 3227 + 16384) >> 15;
    t1 -= (t7 * 6393 + 16384) >> 15;
    t7 += (t1 * 3227 + 16384) >> 15;
    t5 += (t3 * 2485 + 4096) >> 13;
    t3 -= (t5 * 18205 + 16384) >> 15;
    t5 += (t3 * 2485 + 4096) >> 13;
    v0 = t0; v1 = t1; v2 = t2; v3 = t3; v4 = t4; v5 = t5; v6 = t6; v7 = t7;
}

int sample_at(StructuredBuffer<uint> buf, uint x, uint y, uint stride, uint first)
{
#if BPC16
    const uint w = buf[first + y * stride + (x >> 1)];
    return int((w >> ((x & 1u) * 16u)) & 0xFFFFu);
#else
    const uint w = buf[first + y * stride + (x >> 2)];
    return int((w >> ((x & 3u) * 8u)) & 0xFFu);
#endif
}

uint pack2x16(int a, int b)
{
    return (uint(a) & 0xFFFFu) | (uint(b) << 16u);
}

int unpackLo16(uint p) { return int(p << 16u) >> 16; }
int unpackHi16(uint p) { return int(p) >> 16; }

float reduce4(float v, uint wl)
{
    v += WaveReadLaneAt(v, wl ^ 1u);
    v += WaveReadLaneAt(v, wl ^ 2u);
    return v;
}

float reduce8(float v, uint wl)
{
    v = reduce4(v, wl);
    v += WaveReadLaneAt(v, wl ^ 4u);
    return v;
}

// BLOCKS blocks a workgroup: 4, or 32 on Apple and AMD (psnr_hvs_8a/16a). Groups of 32 threads leave Apple's GPU
// idle between them and fill half of AMD's 64 lanes. The blocks' sums are added as integers, so the bits are the same.
#ifndef BLOCKS
#define BLOCKS 4
#endif
// BLOCKS x 8x8 packed (ref,dis) int16 pairs with stride-9 padding (~1.4 KB SLM total for 4).
groupshared uint gSD[BLOCKS][8][9];
groupshared float gCsf[64];
groupshared float gCsfM[64];
groupshared uint gIntLo, gIntHi, gFracLo, gFracHi;

void add_shared_pair(uint64_t iv, uint64_t fv)
{
    if (iv != 0) {
        uint lo = uint(iv), hi = uint(iv >> 32), old;
        InterlockedAdd(gIntLo, lo, old);
        uint carry = hi + ((old > ~lo) ? 1u : 0u);
        if (carry != 0) InterlockedAdd(gIntHi, carry);
    }
    if (fv != 0) {
        uint lo = uint(fv), hi = uint(fv >> 32), old;
        InterlockedAdd(gFracLo, lo, old);
        uint carry = hi + ((old > ~lo) ? 1u : 0u);
        if (carry != 0) InterlockedAdd(gFracHi, carry);
    }
}

[shader("compute")]
[numthreads(8, BLOCKS, 1)]
void main(uint3 groupId : SV_GroupID, uint3 gtId : SV_GroupThreadID, uint local : SV_GroupIndex)
{
    const uint w = pc[0], h = pc[1], stride = pc[2], refFirst = pc[3], disFirst = pc[4], plane = pc[5];
    if (local == 0) {
        gIntLo = 0; gIntHi = 0; gFracLo = 0; gFracHi = 0;
    }
#if BLOCKS == 4
    {
        const float c0 = kCsf[plane][local];
        const float cm0 = c0 * 0.3885746225901003;
        gCsf[local] = c0;
        gCsfM[local] = cm0 * cm0;
        const float c1 = kCsf[plane][local + 32u];
        const float cm1 = c1 * 0.3885746225901003;
        gCsf[local + 32u] = c1;
        gCsfM[local + 32u] = cm1 * cm1;
    }
#else
    if (local < 64u) {
        const float c = kCsf[plane][local];
        const float cm = c * 0.3885746225901003;
        gCsf[local] = c;
        gCsfM[local] = cm * cm;
    }
#endif

    const uint lane = gtId.x;  // 0..7: column (Stage 1) then row (Stage 2)
    const uint b = gtId.y;     // 0..BLOCKS-1: block index within this workgroup
    const uint wl = WaveGetLaneIndex();
    const uint bx = (groupId.x * uint(BLOCKS) + b) * 7u;
    const uint by = groupId.y * 7u;
    const bool active = (bx + 7u < w) && (by + 7u < h);

    // Stage 1: coalesced column load -> subgroup mean/variance -> Pass-1 column DCT -> packed SLM write.
    float sGvar = 0.0, dGvar = 0.0;
    if (active) {
        const uint x = bx + lane;
        int s0 = sample_at(refPlane, x, by + 0u, stride, refFirst);
        int s1 = sample_at(refPlane, x, by + 1u, stride, refFirst);
        int s2 = sample_at(refPlane, x, by + 2u, stride, refFirst);
        int s3 = sample_at(refPlane, x, by + 3u, stride, refFirst);
        int s4 = sample_at(refPlane, x, by + 4u, stride, refFirst);
        int s5 = sample_at(refPlane, x, by + 5u, stride, refFirst);
        int s6 = sample_at(refPlane, x, by + 6u, stride, refFirst);
        int s7 = sample_at(refPlane, x, by + 7u, stride, refFirst);

        int d0 = sample_at(disPlane, x, by + 0u, stride, disFirst);
        int d1 = sample_at(disPlane, x, by + 1u, stride, disFirst);
        int d2 = sample_at(disPlane, x, by + 2u, stride, disFirst);
        int d3 = sample_at(disPlane, x, by + 3u, stride, disFirst);
        int d4 = sample_at(disPlane, x, by + 4u, stride, disFirst);
        int d5 = sample_at(disPlane, x, by + 5u, stride, disFirst);
        int d6 = sample_at(disPlane, x, by + 6u, stride, disFirst);
        int d7 = sample_at(disPlane, x, by + 7u, stride, disFirst);

        const float sTopQ = reduce4(float(s0 + s1 + s2 + s3), wl);
        const float sBotQ = reduce4(float(s4 + s5 + s6 + s7), wl);
        const float dTopQ = reduce4(float(d0 + d1 + d2 + d3), wl);
        const float dBotQ = reduce4(float(d4 + d5 + d6 + d7), wl);

        const float sMeanTop = sTopQ * (1.0 / 16.0);
        const float sMeanBot = sBotQ * (1.0 / 16.0);
        const float dMeanTop = dTopQ * (1.0 / 16.0);
        const float dMeanBot = dBotQ * (1.0 / 16.0);

        const float sGmean = ((sTopQ + sBotQ) + WaveReadLaneAt(sTopQ + sBotQ, wl ^ 4u)) * (1.0 / 64.0);
        const float dGmean = ((dTopQ + dBotQ) + WaveReadLaneAt(dTopQ + dBotQ, wl ^ 4u)) * (1.0 / 64.0);

        const int sv[8] = { s0, s1, s2, s3, s4, s5, s6, s7 };
        const int dv[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
        float sSubVar = 0.0, sGvarCol = 0.0, dSubVar = 0.0, dGvarCol = 0.0;
        [unroll]
        for (uint i = 0; i < 8u; ++i) {
            const float sf = float(sv[i]), df = float(dv[i]);
            const float sg = sf - sGmean, dg = df - dGmean;
            const float sq = sf - (i < 4u ? sMeanTop : sMeanBot);
            const float dq = df - (i < 4u ? dMeanTop : dMeanBot);
            sGvarCol += sg * sg;
            dGvarCol += dg * dg;
            sSubVar += sq * sq;
            dSubVar += dq * dq;
        }
        sGvar = reduce8(sGvarCol, wl) * ((1.0 / 63.0) * 64.0);
        dGvar = reduce8(dGvarCol, wl) * ((1.0 / 63.0) * 64.0);
        if (sGvar > 0.0) sGvar = (reduce8(sSubVar, wl) * ((1.0 / 15.0) * 16.0)) / sGvar;
        if (dGvar > 0.0) dGvar = (reduce8(dSubVar, wl) * ((1.0 / 15.0) * 16.0)) / dGvar;

        fdct8(s0, s1, s2, s3, s4, s5, s6, s7);
        fdct8(d0, d1, d2, d3, d4, d5, d6, d7);

        gSD[b][0][lane] = pack2x16(s0, d0);
        gSD[b][1][lane] = pack2x16(s1, d1);
        gSD[b][2][lane] = pack2x16(s2, d2);
        gSD[b][3][lane] = pack2x16(s3, d3);
        gSD[b][4][lane] = pack2x16(s4, d4);
        gSD[b][5][lane] = pack2x16(s5, d5);
        gSD[b][6][lane] = pack2x16(s6, d6);
        gSD[b][7][lane] = pack2x16(s7, d7);
    }
    GroupMemoryBarrierWithGroupSync();

    // Stage 2: Pass-2 row DCT -> subgroup mask & error reductions -> 64-bit split accumulation.
    if (active) {
        const uint p0 = gSD[b][lane][0], p1 = gSD[b][lane][1], p2 = gSD[b][lane][2], p3 = gSD[b][lane][3];
        const uint p4 = gSD[b][lane][4], p5 = gSD[b][lane][5], p6 = gSD[b][lane][6], p7 = gSD[b][lane][7];

        int s0 = unpackLo16(p0), s1 = unpackLo16(p1), s2 = unpackLo16(p2), s3 = unpackLo16(p3);
        int s4 = unpackLo16(p4), s5 = unpackLo16(p5), s6 = unpackLo16(p6), s7 = unpackLo16(p7);
        fdct8(s0, s1, s2, s3, s4, s5, s6, s7);

        int d0 = unpackHi16(p0), d1 = unpackHi16(p1), d2 = unpackHi16(p2), d3 = unpackHi16(p3);
        int d4 = unpackHi16(p4), d5 = unpackHi16(p5), d6 = unpackHi16(p6), d7 = unpackHi16(p7);
        fdct8(d0, d1, d2, d3, d4, d5, d6, d7);

        const int sRow[8] = { s0, s1, s2, s3, s4, s5, s6, s7 };
        const int dRow[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
        float absDiff[8];
        float sMaskRow = 0.0, dMaskRow = 0.0;
        const uint rowBase = lane * 8u;
        [unroll]
        for (uint col = 0; col < 8u; ++col) {
            absDiff[col] = abs(float(sRow[col] - dRow[col]));
            const uint idx = rowBase + col;
            if (idx != 0u) {
                const float m = gCsfM[idx];
                const float sf = float(sRow[col]), df = float(dRow[col]);
                sMaskRow += (sf * sf) * m;
                dMaskRow += (df * df) * m;
            }
        }

        const float sMask = sqrt(reduce8(sMaskRow, wl) * sGvar) / 32.0;
        const float dMask = sqrt(reduce8(dMaskRow, wl) * dGvar) / 32.0;
        const float thresh = max(sMask, dMask);

        float rowSum = 0.0;
        [unroll]
        for (uint col = 0; col < 8u; ++col) {
            const uint idx = rowBase + col;
            const float c = gCsf[idx];
            float err = absDiff[col];
            if (idx != 0u) {
                const float m = gCsfM[idx];
                const float t = thresh / m;
                err = err < t ? 0.0 : (err - t);
            }
            const float ec = err * c;
            rowSum += ec * ec;
        }

        const float blockSum = reduce8(rowSum, wl);
        if (lane == 0u) {
            const float fl = floor(blockSum);
            const uint64_t intPart = uint64_t(fl);
            const uint64_t fracPart = uint64_t(round((blockSum - fl) * 16777216.0));
            add_shared_pair(intPart, fracPart);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (local == 0) {
        if (gIntLo != 0 || gIntHi != 0)
            acc_add64(acc, pc[6] + 0u, uint2(gIntLo, gIntHi));
        if (gFracLo != 0 || gFracHi != 0)
            acc_add64(acc, pc[6] + 1u, uint2(gFracLo, gFracHi));
    }
}
