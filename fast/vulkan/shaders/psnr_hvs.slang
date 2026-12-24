// PSNR-HVS-M (vv_v1_psnr_hvs): exact Daala 8x8 integer DCT + contrast masking + CSF weighting.
// Matches libvmaf's third_party/xiph/psnr_hvs.c for Y, Cb, and Cr (8-, 10-, and 12-bit).
// Built with NO_CONTRACTION=1. One thread per step-7 overlapping 8x8 block; sums split into
// integer (floor) and fractional (round(frac * 2^24)) 64-bit slots to prevent overflow up to 16K 12-bit.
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

void fdct8x8(inout int b[64])
{
    int z[64];
    for (int i = 0; i < 8; ++i) {
        int v0 = b[0*8+i], v1 = b[1*8+i], v2 = b[2*8+i], v3 = b[3*8+i];
        int v4 = b[4*8+i], v5 = b[5*8+i], v6 = b[6*8+i], v7 = b[7*8+i];
        fdct8(v0, v1, v2, v3, v4, v5, v6, v7);
        z[8*i+0] = v0; z[8*i+1] = v1; z[8*i+2] = v2; z[8*i+3] = v3;
        z[8*i+4] = v4; z[8*i+5] = v5; z[8*i+6] = v6; z[8*i+7] = v7;
    }
    for (int i = 0; i < 8; ++i) {
        int v0 = z[0*8+i], v1 = z[1*8+i], v2 = z[2*8+i], v3 = z[3*8+i];
        int v4 = z[4*8+i], v5 = z[5*8+i], v6 = z[6*8+i], v7 = z[7*8+i];
        fdct8(v0, v1, v2, v3, v4, v5, v6, v7);
        b[8*i+0] = v0; b[8*i+1] = v1; b[8*i+2] = v2; b[8*i+3] = v3;
        b[8*i+4] = v4; b[8*i+5] = v5; b[8*i+6] = v6; b[8*i+7] = v7;
    }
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
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint local : SV_GroupIndex)
{
    if (local == 0) {
        gIntLo = 0; gIntHi = 0; gFracLo = 0; gFracHi = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint w = pc[0], h = pc[1], stride = pc[2], refFirst = pc[3], disFirst = pc[4], plane = pc[5];
    const uint bx = id.x * 7u, by = id.y * 7u;
    if (bx + 7u < w && by + 7u < h) {
        int s[64], d[64];
        float sMeans[4] = { 0, 0, 0, 0 }, dMeans[4] = { 0, 0, 0, 0 };
        float sGmean = 0, dGmean = 0;
        for (uint i = 0; i < 8u; ++i) {
            for (uint j = 0; j < 8u; ++j) {
                const uint idx = i * 8u + j;
                const uint sub = ((i & 12u) >> 2) + ((j & 12u) >> 1);
                const int sv = sample_at(refPlane, bx + j, by + i, stride, refFirst);
                const int dv = sample_at(disPlane, bx + j, by + i, stride, disFirst);
                s[idx] = sv;
                d[idx] = dv;
                sGmean += float(sv);
                dGmean += float(dv);
                sMeans[sub] += float(sv);
                dMeans[sub] += float(dv);
            }
        }
        sGmean /= 64.0;
        dGmean /= 64.0;
        for (uint q = 0; q < 4u; ++q) {
            sMeans[q] /= 16.0;
            dMeans[q] /= 16.0;
        }
        float sVars[4] = { 0, 0, 0, 0 }, dVars[4] = { 0, 0, 0, 0 };
        float sGvar = 0, dGvar = 0;
        for (uint i = 0; i < 8u; ++i) {
            for (uint j = 0; j < 8u; ++j) {
                const uint idx = i * 8u + j;
                const uint sub = ((i & 12u) >> 2) + ((j & 12u) >> 1);
                const float sf = float(s[idx]), df = float(d[idx]);
                const float sg = sf - sGmean, dg = df - dGmean;
                const float sq = sf - sMeans[sub], dq = df - dMeans[sub];
                sGvar += sg * sg;
                dGvar += dg * dg;
                sVars[sub] += sq * sq;
                dVars[sub] += dq * dq;
            }
        }
        sGvar *= (1.0 / 63.0) * 64.0;
        dGvar *= (1.0 / 63.0) * 64.0;
        for (uint q = 0; q < 4u; ++q) {
            sVars[q] *= (1.0 / 15.0) * 16.0;
            dVars[q] *= (1.0 / 15.0) * 16.0;
        }
        if (sGvar > 0.0) sGvar = (sVars[0] + sVars[1] + sVars[2] + sVars[3]) / sGvar;
        if (dGvar > 0.0) dGvar = (dVars[0] + dVars[1] + dVars[2] + dVars[3]) / dGvar;

        fdct8x8(s);
        fdct8x8(d);

        float sMask = 0.0, dMask = 0.0;
        for (uint idx = 1u; idx < 64u; ++idx) {
            const float c = kCsf[plane][idx];
            const float m = (c * 0.3885746225901003) * (c * 0.3885746225901003);
            const float sf = float(s[idx]), df = float(d[idx]);
            sMask += (sf * sf) * m;
            dMask += (df * df) * m;
        }
        sMask = sqrt(sMask * sGvar) / 32.0;
        dMask = sqrt(dMask * dGvar) / 32.0;
        const float thresh = max(sMask, dMask);

        float blockSum = 0.0;
        for (uint idx = 0u; idx < 64u; ++idx) {
            const float c = kCsf[plane][idx];
            float err = abs(float(s[idx] - d[idx]));
            if (idx != 0u) {
                const float m = (c * 0.3885746225901003) * (c * 0.3885746225901003);
                const float t = thresh / m;
                err = err < t ? 0.0 : (err - t);
            }
            const float ec = err * c;
            blockSum += ec * ec;
        }

        // Split into integer + 2^-24 fractional part (overflow-free up to 16K 12-bit).
        const float fl = floor(blockSum);
        const uint64_t intPart = uint64_t(fl);
        const uint64_t fracPart = uint64_t(round((blockSum - fl) * 16777216.0));
        add_shared_pair(intPart, fracPart);
    }
    GroupMemoryBarrierWithGroupSync();

    if (local == 0) {
        if (gIntLo != 0 || gIntHi != 0)
            acc_add64(acc, pc[6] + 0u, uint2(gIntLo, gIntHi));
        if (gFracLo != 0 || gFracHi != 0)
            acc_add64(acc, pc[6] + 1u, uint2(gFracLo, gFracHi));
    }
}
