// Box decimation for float_ssim (vv_v1_ssim), matching libvmaf's ssim.c
// (compute_ssim_decimated / _iqa_decimate with KBND_SYMMETRIC mirroring).
// Built with NO_CONTRACTION=1 (except on MoltenVK: MOLTENVK_CONTRACTED) so non-power-of-two scale sums match double/float rounding.
#include "common.slang"

[[vk::push_constant]] uniform uint pc[32];
// pc: 0 w, 1 h, 2 sw, 3 sh, 4 scale, 5 stride (words), 6 refFirst (word),
//     7 disFirst (word), 8 bpc, 9 dstRef (float offset), 10 dstDis (float offset)
[[vk::binding(0, 0)]] StructuredBuffer<uint> refPlane;
[[vk::binding(1, 0)]] StructuredBuffer<uint> disPlane;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> dst;

int mirror(int i, int n)
{
    if (i < 0)
        i = -1 - i;
    else if (i >= n)
        i = 2 * n - 1 - i;
    return clamp(i, 0, n - 1);
}

uint sample_u(bool isRef, int x, int y, uint stride, uint first)
{
#if BPC16
    const uint w = isRef ? refPlane[first + uint(y) * stride + uint(x >> 1)]
                         : disPlane[first + uint(y) * stride + uint(x >> 1)];
    return (w >> ((x & 1) * 16)) & 0xFFFFu;
#else
    const uint w = isRef ? refPlane[first + uint(y) * stride + uint(x >> 2)]
                         : disPlane[first + uint(y) * stride + uint(x >> 2)];
    return (w >> ((x & 3) * 8)) & 0xFFu;
#endif
}

struct Sum {
    float s, e;
    [mutating] void add(float x)
    {
        const float t = s + x;
        const float b = t - s;
        e += (s - (t - b)) + (x - b);
        s = t;
    }
    float value() { return s + e; }
};

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const int sw = int(pc[2]), sh = int(pc[3]);
    const int ox = int(id.x), oy = int(id.y);
    if (ox >= sw || oy >= sh)
        return;

    const int w = int(pc[0]), h = int(pc[1]), scale = int(pc[4]);
    const uint stride = pc[5], refFirst = pc[6], disFirst = pc[7], bpc = pc[8];
    const int uc = scale / 2;
    const float divisor = float(1u << (bpc - 8u));
    const float invArea = 1.0 / float(scale * scale);
    const bool pow2 = (scale & (scale - 1)) == 0;

    if (pow2) {
        // Power-of-two scale (2, 4, 8): exact integer box sum times exact power-of-two scale.
        uint sr = 0, sd = 0;
        for (int v = 0; v < scale; ++v) {
            const int sy = mirror(oy * scale - uc + v, h);
            for (int u = 0; u < scale; ++u) {
                const int sx = mirror(ox * scale - uc + u, w);
                sr += sample_u(true, sx, sy, stride, refFirst);
                sd += sample_u(false, sx, sy, stride, disFirst);
            }
        }
        const float unit = invArea / divisor;
        dst[pc[9] + uint(oy * sw + ox)] = float(sr) * unit;
        dst[pc[10] + uint(oy * sw + ox)] = float(sd) * unit;
    } else {
        // Non-power-of-two scale (3, 5, 6, 7, 9, 10): match ssim.c's per-sample float product + compensated sum.
        const float prod = invArea / divisor;
        Sum sr = { 0.0, 0.0 }, sd = { 0.0, 0.0 };
        for (int v = 0; v < scale; ++v) {
            const int sy = mirror(oy * scale - uc + v, h);
            for (int u = 0; u < scale; ++u) {
                const int sx = mirror(ox * scale - uc + u, w);
                sr.add(float(sample_u(true, sx, sy, stride, refFirst)) * prod);
                sd.add(float(sample_u(false, sx, sy, stride, disFirst)) * prod);
            }
        }
        dst[pc[9] + uint(oy * sw + ox)] = sr.value();
        dst[pc[10] + uint(oy * sw + ox)] = sd.value();
    }
}
