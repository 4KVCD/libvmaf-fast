/*
 * Copyright 2001-2012 Xiph.Org and contributors.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

/*
 * libvmaf-fast: third_party/xiph/psnr_hvs.c's blocks, 8 neighbouring blocks of
 * a block row at a time, one block per lane, with the same scores to the last
 * bit. The scalar code's float sums are in pixel and coefficient order, and so
 * are they here: each lane's are its block's. clang fuses the products in them
 * there, so they are vfmaq here. Three things are calculated a shorter way, with
 * the same results:
 * - Sums of samples are integers: 64 samples of 12 bits have 18 bits, a float 24.
 * - The DCT's values fit 16 bits for samples of up to 12 bits (see fdct8).
 * - The plane's one sum of 64 terms a block is split among the lanes (see
 *   add_terms).
 */

#include <arm_neon.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "psnr_hvs_neon.h"

#define BLOCKS 8

/* A float for each block */
typedef struct {
    float32x4_t v[2];
} Floats;

/* Transposes 8 vectors of 8 values: r[a] lane b becomes r[b] lane a. */
static inline void transpose8(int16x8_t r[8])
{
    for (int pass = 0; pass < 3; ++pass) {
        int16x8_t in[8];
        memcpy(in, r, sizeof in);
        for (int k = 0; k < 4; ++k) {
            r[2 * k] = vzip1q_s16(in[k], in[k + 4]);
            r[2 * k + 1] = vzip2q_s16(in[k], in[k + 4]);
        }
    }
}

/* OD_DCT_RSHIFT(a, 1): a / 2 rounded towards 0 */
static inline int16x8_t half_of(int16x8_t a)
{
    return vhsubq_s16(a, vshrq_n_s16(a, 15));
}

/* (t * c + (1 << (s - 1))) >> s: vqrdmulhq calculates (2 * t * d + 2^15) >> 16,
 * which is the same for d = c << (15 - s), also without saturation, as t * d is
 * never 2^30 */
#define MUL_SHIFT(t, c, s) vqrdmulhq_n_s16((t), (c) << (15 - (s)))

/*
 * od_bin_fdct8 of 8 lanes at once: y[k * step] from the inputs x[k * step].
 *
 * Every step of od_bin_fdct8x8 fits 16 bits for samples from 0 to 4095: the DC
 * coefficient of a white block reaches 32759, as does the step before it; all
 * else stays within +-23200.
 */
static inline void fdct8(int16x8_t *y, const int16x8_t *x, int step)
{
    int16x8_t t0 = x[0], t4 = x[step], t2 = x[2 * step], t6 = x[3 * step];
    int16x8_t t7 = x[4 * step], t3 = x[5 * step], t5 = x[6 * step], t1 = x[7 * step];
    t1 = vsubq_s16(t0, t1);
    const int16x8_t t1h = half_of(t1);
    t0 = vsubq_s16(t0, t1h);
    t4 = vaddq_s16(t4, t5);
    const int16x8_t t4h = half_of(t4);
    t5 = vsubq_s16(t5, t4h);
    t3 = vsubq_s16(t2, t3);
    t2 = vsubq_s16(t2, half_of(t3));
    t6 = vaddq_s16(t6, t7);
    const int16x8_t t6h = half_of(t6);
    t7 = vsubq_s16(t6h, t7);
    t0 = vaddq_s16(t0, t6h);
    t6 = vsubq_s16(t0, t6);
    t2 = vsubq_s16(t4h, t2);
    t4 = vsubq_s16(t2, t4);
    t0 = vsubq_s16(t0, MUL_SHIFT(t4, 13573, 15));
    t4 = vaddq_s16(t4, MUL_SHIFT(t0, 11585, 14));
    t0 = vsubq_s16(t0, MUL_SHIFT(t4, 13573, 15));
    t6 = vsubq_s16(t6, MUL_SHIFT(t2, 21895, 15));
    t2 = vaddq_s16(t2, MUL_SHIFT(t6, 15137, 14));
    t6 = vsubq_s16(t6, MUL_SHIFT(t2, 21895, 15));
    t3 = vaddq_s16(t3, MUL_SHIFT(t5, 19195, 15));
    t5 = vaddq_s16(t5, MUL_SHIFT(t3, 11585, 14));
    t3 = vsubq_s16(t3, MUL_SHIFT(t5, 7489, 13));
    t7 = vsubq_s16(half_of(t5), t7);
    t5 = vsubq_s16(t5, t7);
    t3 = vsubq_s16(t1h, t3);
    t1 = vsubq_s16(t1, t3);
    t7 = vaddq_s16(t7, MUL_SHIFT(t1, 3227, 15));
    t1 = vsubq_s16(t1, MUL_SHIFT(t7, 6393, 15));
    t7 = vaddq_s16(t7, MUL_SHIFT(t1, 3227, 15));
    t5 = vaddq_s16(t5, MUL_SHIFT(t3, 2485, 13));
    t3 = vsubq_s16(t3, MUL_SHIFT(t5, 18205, 15));
    t5 = vaddq_s16(t5, MUL_SHIFT(t3, 2485, 13));
    y[0] = t0;
    y[step] = t1;
    y[2 * step] = t2;
    y[3 * step] = t3;
    y[4 * step] = t4;
    y[5 * step] = t5;
    y[6 * step] = t6;
    y[7 * step] = t7;
}

/* od_bin_fdct8x8: coefficient (i vertical, j horizontal) of every lane's block to
 * dct[i * 8 + j], from sample (i, j) in c[i * 8 + j] */
static void fdct8x8(int16x8_t dct[64], const int16x8_t c[64])
{
    int16x8_t columns[64];
    for (int j = 0; j < 8; ++j)
        fdct8(columns + j, c + j, 8);
    for (int i = 0; i < 8; ++i)
        fdct8(dct + 8 * i, columns + 8 * i, 1);
}

/* Sample (i, j) of the blocks at pic, pic + step samples, ... to c[i * 8 + j], a
 * block in each lane; lanes from `blocks` on are 0. Returns all samples, ored. */
static uint16x8_t load_blocks(int16x8_t c[64], const unsigned char *pic, int stride, int depth, int step,
                              int blocks)
{
    const ptrdiff_t next = (ptrdiff_t)step * (depth > 8 ? 2 : 1);
    uint16x8_t ored = vdupq_n_u16(0);
    for (int i = 0; i < 8; ++i, pic += stride) {
        for (int b = 0; b < BLOCKS; ++b) {
            uint16x8_t row = vdupq_n_u16(0);
            if (b < blocks) /* 16-bit little-endian samples above 8 bits, else bytes */
                row = depth > 8 ? vreinterpretq_u16_u8(vld1q_u8(pic + b * next)) : vmovl_u8(vld1_u8(pic + b * next));
            ored = vorrq_u16(ored, row);
            c[8 * i + b] = vreinterpretq_s16_u16(row);
        }
        transpose8(c + 8 * i);
    }
    return ored;
}

static inline Floats to_floats(int16x8_t x)
{
    return (Floats){ { vcvtq_f32_s32(vmovl_s16(vget_low_s16(x))), vcvtq_f32_s32(vmovl_high_s16(x)) } };
}

/*
 * Each block's masking threshold (the scalar code's s_mask in the end): the larger
 * of both pictures', from their samples c[p] and coefficients dct[p], p = 0 and 1.
 * All its sums, the variances of the block and of its 4 quarters (numbered as
 * there: 0 and 1 are the left ones) and the energy of the coefficients, are long
 * chains, so they are calculated side by side in one loop.
 */
static Floats thresholds(const int16x8_t c[2][64], const int16x8_t dct[2][64], const float *mask)
{
    const Floats zero = { { vdupq_n_f32(0.f), vdupq_n_f32(0.f) } };
    Floats mean[2], quarter_mean[2][4];
    for (int p = 0; p < 2; ++p) {
        uint32x4_t sum[2] = { vdupq_n_u32(0), vdupq_n_u32(0) };
        for (int q = 0; q < 4; ++q) {
            const int16x8_t *first = c[p] + 32 * (q & 1) + 4 * (q >> 1);
            uint16x8_t quarter = vdupq_n_u16(0); /* 16 * 4095 < 2^16 */
            for (int k = 0; k < 16; ++k)
                quarter = vaddq_u16(quarter, vreinterpretq_u16_s16(first[8 * (k / 4) + k % 4]));
            const uint32x4_t wide[2] = { vmovl_u16(vget_low_u16(quarter)), vmovl_high_u16(quarter) };
            for (int h = 0; h < 2; ++h) {
                sum[h] = vaddq_u32(sum[h], wide[h]);
                quarter_mean[p][q].v[h] = vmulq_n_f32(vcvtq_f32_u32(wide[h]), 1 / 16.f);
            }
        }
        for (int h = 0; h < 2; ++h)
            mean[p].v[h] = vmulq_n_f32(vcvtq_f32_u32(sum[h]), 1 / 64.f);
    }

    Floats var[2] = { zero, zero }, energy[2] = { zero, zero };
    Floats quarter_var[2][4];
    for (int below = 0; below < 2; ++below) {
        Floats half_var[2][2] = { { zero, zero }, { zero, zero } }; /* [p][left or right] */
        for (int k = 32 * below; k < 32 * below + 32; ++k) {
            const int right = k >> 2 & 1;
            for (int p = 0; p < 2; ++p) {
                const Floats x = to_floats(c[p][k]);
                const int16x8_t y = dct[p][k];
                const int32x4_t square[2] = { vmull_s16(vget_low_s16(y), vget_low_s16(y)), vmull_high_s16(y, y) };
                for (int h = 0; h < 2; ++h) {
                    const float32x4_t d = vsubq_f32(x.v[h], mean[p].v[h]);
                    const float32x4_t dq = vsubq_f32(x.v[h], quarter_mean[p][below + 2 * right].v[h]);
                    var[p].v[h] = vfmaq_f32(var[p].v[h], d, d);
                    half_var[p][right].v[h] = vfmaq_f32(half_var[p][right].v[h], dq, dq);
                    if (k > 0) /* without the DC */
                        energy[p].v[h] = vfmaq_n_f32(energy[p].v[h], vcvtq_f32_s32(square[h]), mask[k]);
                }
            }
        }
        for (int p = 0; p < 2; ++p) {
            quarter_var[p][below] = half_var[p][0];
            quarter_var[p][below + 2] = half_var[p][1];
        }
    }

    Floats threshold;
    for (int h = 0; h < 2; ++h) {
        float32x4_t square[2];
        for (int p = 0; p < 2; ++p) {
            float32x4_t quarters = vmulq_n_f32(quarter_var[p][0].v[h], 1 / 15.f * 16);
            for (int q = 1; q < 4; ++q)
                quarters = vaddq_f32(quarters, vmulq_n_f32(quarter_var[p][q].v[h], 1 / 15.f * 16));
            const float32x4_t whole = vmulq_n_f32(var[p].v[h], 1 / 63.f * 64);
            const float32x4_t ratio = vbslq_f32(vcgtq_f32(whole, zero.v[h]), vdivq_f32(quarters, whole), whole);
            square[p] = vmulq_f32(energy[p].v[h], ratio);
        }
        /* the root of a float is the same from the scalar code's double sqrt */
        threshold.v[h] = vmulq_n_f32(vsqrtq_f32(vmaxq_f32(square[0], square[1])), 1 / 32.f);
    }
    return threshold;
}

/*
 * `sum` plus the 64 terms a^2 of each block, rounded as in the scalar code, which
 * adds them one by one, block after block. a is the difference of a coefficient
 * less what is masked (not for the DC, k = 0), times csf.
 *
 * As long as the sum stays below the next power of two, every addition rounds
 * its term to the same unit, the sum's last bit. Then it does not matter what it
 * is added to: each lane adds its block's terms to the power of two below the
 * sum, and what the lanes gained is added to the sum, all of it exactly. Only a
 * term half way between two units is rounded by what it is added to, to the even
 * one. So each lane adds its terms to a second sum as well, which starts one unit
 * higher: after such a term the two are no longer one unit apart. Then, and where
 * the sum passes the power of two, the terms are added in the scalar code's order
 * (about 1 group in 1000 of a 4K picture).
 */
static float add_terms(float sum, const int16x8_t dct[2][64], Floats threshold, const float *mask, const float *csf)
{
    uint32_t bits;
    memcpy(&bits, &sum, sizeof bits);
    const uint32x4_t power = vdupq_n_u32(bits & 0x7f800000); /* 0 for a sum of 0 */
    const float32x4_t start = vreinterpretq_f32_u32(power);
    const float32x4_t next = vreinterpretq_f32_u32(vaddq_u32(power, vdupq_n_u32(1)));
    Floats lane = { { start, start } }, second = { { next, next } };
    float terms[64][BLOCKS];
    for (int k = 0; k < 64; ++k) {
        const uint16x8_t err = vreinterpretq_u16_s16(vabdq_s16(dct[0][k], dct[1][k]));
        Floats a = { { vcvtq_f32_u32(vmovl_u16(vget_low_u16(err))), vcvtq_f32_u32(vmovl_high_u16(err)) } };
        for (int h = 0; h < 2; ++h) {
            if (k > 0) {
                const float32x4_t masked = vdivq_f32(threshold.v[h], vdupq_n_f32(mask[k]));
                a.v[h] = vmaxq_f32(vsubq_f32(a.v[h], masked), vdupq_n_f32(0.f));
            }
            a.v[h] = vmulq_n_f32(a.v[h], csf[k]);
            vst1q_f32(terms[k] + 4 * h, a.v[h]);
            lane.v[h] = vfmaq_f32(lane.v[h], a.v[h], a.v[h]);
            second.v[h] = vfmaq_f32(second.v[h], a.v[h], a.v[h]);
        }
    }

    const float32x4_t unit = vsubq_f32(next, start);
    const uint32x4_t apart = vandq_u32(vceqq_f32(vsubq_f32(second.v[0], lane.v[0]), unit),
                                       vceqq_f32(vsubq_f32(second.v[1], lane.v[1]), unit));
    const float gained = vaddvq_f32(vaddq_f32(vsubq_f32(lane.v[0], start), vsubq_f32(lane.v[1], start)));
    if (vminvq_u32(apart) && sum + gained < 2 * vgetq_lane_f32(start, 0))
        return sum + gained;

    float lanes[BLOCKS];
    vst1q_f32(lanes, lane.v[0]);
    vst1q_f32(lanes + 4, lane.v[1]);
    for (int b = 0; b < BLOCKS; ++b) {
        if (sum == 0) { /* the lane started at 0, too (pictures without a difference so far) */
            sum = lanes[b];
            continue;
        }
        for (int k = 0; k < 64; ++k)
            sum = fmaf(terms[k][b], terms[k][b], sum);
    }
    return sum;
}

int psnr_hvs_blocks_neon(const unsigned char *src, int src_stride, const unsigned char *dst,
                         int dst_stride, int depth, int y, int w, int step, const float *mask,
                         const float *csf, float *ret, int *pixels)
{
    const ptrdiff_t bytes = depth > 8 ? 2 : 1;
    src += (ptrdiff_t)y * src_stride;
    dst += (ptrdiff_t)y * dst_stride;
    int x = 0;
    while (x < w - 7) {
        /* Where the row ends within a group, the lanes left over are black in both
         * pictures, which adds 0. */
        const int left = (w - 8 - x) / step + 1;
        const int blocks = left < BLOCKS ? left : BLOCKS;
        int16x8_t c[2][64];
        const uint16x8_t ored = vorrq_u16(load_blocks(c[0], src + x * bytes, src_stride, depth, step, blocks),
                                          load_blocks(c[1], dst + x * bytes, dst_stride, depth, step, blocks));
        if (vmaxvq_u16(ored) > 4095) /* more than 12 bits: too much for fdct8 */
            break;
        int16x8_t dct[2][64];
        fdct8x8(dct[0], c[0]);
        fdct8x8(dct[1], c[1]);
        *ret = add_terms(*ret, dct, thresholds(c, dct, mask), mask, csf);
        *pixels += 64 * blocks;
        x += blocks * step;
    }
    return x;
}
