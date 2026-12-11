/*
 * Copyright 2001-2012 Xiph.Org and contributors.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

/*
 * psnr_hvs_avx2.c with twice the blocks: 16 neighbours of a block row at a time, the same
 * numbers in the same order. Why they are C's, and what limits them, is explained there.
 * Here are only the differences: samples are loaded row by row and not block by block.
 *
 * Whole numbers are calculated in 16 bits: lanes 0 to 15 are the reference's 16 blocks,
 * lanes 16 to 31 the distorted ones.
 */

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#include "psnr_hvs_avx2.h"
#include "psnr_hvs_avx512.h"

#define BLOCKS 16
#define STEP PSNR_HVS_AVX512_STEP

/* Numbers of the reference's 16 blocks and of the distorted ones */
typedef struct {
    __m512 ref, dis;
} Pair;

enum { REF, DIS };

/* One picture's half of x, from memory, as 32 bit numbers */
static inline __m512i load_numbers(const __m512i *x, int picture)
{
    return _mm512_cvtepi16_epi32(_mm256_load_si256((const __m256i *) x + picture));
}

static inline __m512 to_float(const __m512i *x, int picture)
{
    return _mm512_cvtepi32_ps(load_numbers(x, picture));
}

/* ------------------------------- Loading ------------------------------- */

/* 64 samples from p as 16 bit numbers: those of `valid`, the others 0 and not read */
static inline void load_row(__m512i x[2], const unsigned char *p, int bytes, __mmask64 valid)
{
    const __mmask32 lo = (__mmask32) valid, hi = (__mmask32) (valid >> 32);
    if (bytes == 1) {
        x[0] = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(lo, p));
        x[1] = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(hi, p + 32));
    } else {
        x[0] = _mm512_maskz_loadu_epi16(lo, p);
        x[1] = _mm512_maskz_loadu_epi16(hi, p + 64);
    }
}

/* Where 8 neighbouring blocks have their column j */
#define COLUMN(j) \
    (j), (j) + STEP, (j) + 2 * STEP, (j) + 3 * STEP, (j) + 4 * STEP, (j) + 5 * STEP, (j) + 6 * STEP, (j) + 7 * STEP

static const uint16_t columns[2][32] = {
    { COLUMN(0), COLUMN(1), COLUMN(2), COLUMN(3) },
    { COLUMN(4), COLUMN(5), COLUMN(6), COLUMN(7) },
};

/*
 * c[i * 8 + j] = sample (i, j) of every block: the first n blocks (9 to 16). A row is read in
 * two parts of 8 blocks, 8 * STEP samples apart, and nothing after the last block: the other
 * lanes get its last column, which a next block would share, and zeros.
 */
static void load_blocks(__m512i c[64], const unsigned char *ref, int ref_stride, const unsigned char *dis,
                        int dis_stride, int bytes, int n)
{
    const int samples = (n - 1) * STEP + 8, part = 8 * STEP;
    const __mmask64 first = ~0ull, second = (1ull << (samples - part)) - 1;
    for (int i = 0; i < 8; i++) {
        __m512i x[4][2];
        load_row(x[0], ref, bytes, first);
        load_row(x[1], ref + part * bytes, bytes, second);
        load_row(x[2], dis, bytes, first);
        load_row(x[3], dis + part * bytes, bytes, second);
        for (int half = 0; half < 2; half++) {
            const __m512i index = _mm512_loadu_si512(columns[half]);
            const __m512i a = _mm512_permutex2var_epi16(x[0][0], index, x[0][1]);
            const __m512i b = _mm512_permutex2var_epi16(x[1][0], index, x[1][1]);
            const __m512i d = _mm512_permutex2var_epi16(x[2][0], index, x[2][1]);
            const __m512i e = _mm512_permutex2var_epi16(x[3][0], index, x[3][1]);
            /* Each has 8 blocks of 4 columns; now a column's 16 blocks of ref, then those of dis */
            const __m512i ab01 = _mm512_shuffle_i64x2(a, b, 0x44), ab23 = _mm512_shuffle_i64x2(a, b, 0xee);
            const __m512i de01 = _mm512_shuffle_i64x2(d, e, 0x44), de23 = _mm512_shuffle_i64x2(d, e, 0xee);
            __m512i *out = &c[i * 8 + half * 4];
            out[0] = _mm512_shuffle_i64x2(ab01, de01, 0x88);
            out[1] = _mm512_shuffle_i64x2(ab01, de01, 0xdd);
            out[2] = _mm512_shuffle_i64x2(ab23, de23, 0x88);
            out[3] = _mm512_shuffle_i64x2(ab23, de23, 0xdd);
        }
        ref += ref_stride;
        dis += dis_stride;
    }
}

/* ------------------------------ Variances ------------------------------ */

static inline __m512 add_square(__m512 sum, __m512 x, __m512 mean)
{
    const __m512 d = _mm512_fmsub_ps(x, _mm512_set1_ps(1), mean);
    return _mm512_add_ps(sum, _mm512_mul_ps(d, d));
}

static inline Pair scale_pair(Pair x, float f)
{
    return (Pair) { _mm512_mul_ps(x.ref, _mm512_set1_ps(f)), _mm512_mul_ps(x.dis, _mm512_set1_ps(f)) };
}

static inline Pair add_pairs(Pair a, Pair b)
{
    return (Pair) { _mm512_add_ps(a.ref, b.ref), _mm512_add_ps(a.dis, b.dis) };
}

/* quarters / whole where whole > 0, or else whole */
static inline __m512 variance_ratio(__m512 quarters, __m512 whole)
{
    const __mmask16 positive = _mm512_cmp_ps_mask(whole, _mm512_setzero_ps(), _CMP_GT_OQ);
    return _mm512_mask_div_ps(whole, positive, quarters, whole);
}

/* The variances of a block's quarters, added up, divided by that of the whole block: C's gvar */
static Pair variance_ratios(const __m512i c[64])
{
    Pair mean[4], whole_mean = { _mm512_setzero_ps(), _mm512_setzero_ps() };
    for (int q = 0; q < 4; q++) {  /* upper left, lower left, upper right, lower right */
        const __m512i *first = &c[(q & 1) * 32 + (q >> 1) * 4];
        __m512i sum = _mm512_setzero_si512();
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) sum = _mm512_add_epi16(sum, first[i * 8 + j]);
        const Pair total = {
            _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(sum))),
            _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(sum, 1))),
        };
        whole_mean = add_pairs(whole_mean, total);
        mean[q] = scale_pair(total, 1 / 16.f);
    }
    whole_mean = scale_pair(whole_mean, 1 / 64.f);

    __m512 whole_ref = _mm512_setzero_ps(), whole_dis = whole_ref;
    Pair quarter[4];
    for (int q = 0; q < 4; q++) quarter[q].ref = quarter[q].dis = whole_ref;
    for (int k = 0; k < 64; k += 4) {
        const int q = (k >> 5) + ((k >> 1) & 2);
        __m512 quarter_ref = quarter[q].ref, quarter_dis = quarter[q].dis;
        for (int n = k; n < k + 4; n++) {
            const __m512 ref = to_float(&c[n], REF), dis = to_float(&c[n], DIS);
            whole_ref = add_square(whole_ref, ref, whole_mean.ref);
            quarter_ref = add_square(quarter_ref, ref, mean[q].ref);
            whole_dis = add_square(whole_dis, dis, whole_mean.dis);
            quarter_dis = add_square(quarter_dis, dis, mean[q].dis);
        }
        quarter[q].ref = quarter_ref;
        quarter[q].dis = quarter_dis;
    }
    Pair whole = { whole_ref, whole_dis };
    whole = scale_pair(whole, 1 / 63.f * 64);
    for (int q = 0; q < 4; q++) quarter[q] = scale_pair(quarter[q], 1 / 15.f * 16);
    const Pair quarters = add_pairs(add_pairs(add_pairs(quarter[0], quarter[1]), quarter[2]), quarter[3]);
    return (Pair) { variance_ratio(quarters.ref, whole.ref), variance_ratio(quarters.dis, whole.dis) };
}

/* ------------------------------- The DCT ------------------------------- */

/* OD_DCT_RSHIFT(a, 1): a / 2 rounded towards 0 */
static inline __m512i half_of(__m512i a)
{
    return _mm512_srai_epi16(_mm512_add_epi16(_mm512_srli_epi16(a, 15), a), 1);
}

#define ADD(a, b) _mm512_add_epi16(a, b)
#define SUB(a, b) _mm512_sub_epi16(a, b)

#define MUL_15(t, c) _mm512_mulhrs_epi16(t, _mm512_set1_epi16(c))        /* (t * c + 16384) >> 15 */
#define MUL_14(t, c) _mm512_mulhrs_epi16(t, _mm512_set1_epi16(2 * (c)))  /* (t * c + 8192) >> 14 */
#define MUL_13(t, c) _mm512_mulhrs_epi16(t, _mm512_set1_epi16(4 * (c)))  /* (t * c + 4096) >> 13 */

/* od_bin_fdct8 in every lane: y[k] from the inputs x[0], x[stride], ... */
static inline void fdct8(__m512i y[8], const __m512i *x, int stride)
{
    __m512i t0 = x[0], t4 = x[stride], t2 = x[2 * stride], t6 = x[3 * stride];
    __m512i t7 = x[4 * stride], t3 = x[5 * stride], t5 = x[6 * stride], t1 = x[7 * stride];
    t1 = SUB(t0, t1);
    const __m512i t1h = half_of(t1);
    t0 = SUB(t0, t1h);
    t4 = ADD(t4, t5);
    const __m512i t4h = half_of(t4);
    t5 = SUB(t5, t4h);
    t3 = SUB(t2, t3);
    t2 = SUB(t2, half_of(t3));
    t6 = ADD(t6, t7);
    const __m512i t6h = half_of(t6);
    t7 = SUB(t6h, t7);
    t0 = ADD(t0, t6h);
    t6 = SUB(t0, t6);
    t2 = SUB(t4h, t2);
    t4 = SUB(t2, t4);
    t0 = SUB(t0, MUL_15(t4, 13573));
    t4 = ADD(t4, MUL_14(t0, 11585));
    t0 = SUB(t0, MUL_15(t4, 13573));
    t6 = SUB(t6, MUL_15(t2, 21895));
    t2 = ADD(t2, MUL_14(t6, 15137));
    t6 = SUB(t6, MUL_15(t2, 21895));
    t3 = ADD(t3, MUL_15(t5, 19195));
    t5 = ADD(t5, MUL_14(t3, 11585));
    t3 = SUB(t3, MUL_13(t5, 7489));
    t7 = SUB(half_of(t5), t7);
    t5 = SUB(t5, t7);
    t3 = SUB(t1h, t3);
    t1 = SUB(t1, t3);
    t7 = ADD(t7, MUL_15(t1, 3227));
    t1 = SUB(t1, MUL_15(t7, 6393));
    t7 = ADD(t7, MUL_15(t1, 3227));
    t5 = ADD(t5, MUL_13(t3, 2485));
    t3 = SUB(t3, MUL_15(t5, 18205));
    t5 = ADD(t5, MUL_13(t3, 2485));
    y[0] = t0; y[1] = t1; y[2] = t2; y[3] = t3;
    y[4] = t4; y[5] = t5; y[6] = t6; y[7] = t7;
}

/* od_bin_fdct8x8 in place: sample (i, j) is c[i * 8 + j], and so is its coefficient */
static void fdct8x8(__m512i c[64])
{
    __m512i z[64];
    for (int j = 0; j < 8; j++) fdct8(&z[8 * j], &c[j], 8);  /* the columns first */
    for (int i = 0; i < 8; i++) fdct8(&c[8 * i], &z[i], 8);
}

/* ------------------------------- Masking ------------------------------- */

/* sqrt(energy * ratio) / 32 */
static inline __m512 mask_threshold(__m512 energy, __m512 ratio)
{
    return _mm512_mul_ps(_mm512_sqrt_ps(_mm512_mul_ps(energy, ratio)), _mm512_set1_ps(1 / 32.f));
}

/* The larger of the two pictures' masking thresholds */
static __m512 thresholds(const __m512i c[64], Pair ratios, const float *mask)
{
    __m512 ref = _mm512_setzero_ps(), dis = ref;
    for (int k = 1; k < 64; k++) {
        const __m512 weight = _mm512_set1_ps(mask[k]);
        const __m512 x = to_float(&c[k], REF);
        ref = _mm512_add_ps(ref, _mm512_mul_ps(_mm512_mul_ps(x, x), weight));
        const __m512 y = to_float(&c[k], DIS);
        dis = _mm512_add_ps(dis, _mm512_mul_ps(_mm512_mul_ps(y, y), weight));
    }
    return _mm512_max_ps(mask_threshold(dis, ratios.dis), mask_threshold(ref, ratios.ref));
}

/* ------------------------------ The errors ------------------------------ */

/* What the error terms are made of */
typedef struct {
    const __m512i *c;     /* the coefficients */
    __m512 threshold;
    const float *mask, *csf;
    float inverse[64];    /* 1 / mask[k], but 0 for k = 0, which is not masked */
} Errors;

/* x / y, rounded as a division is, from inverse = 1 / y */
static inline __m512 divide(__m512 x, __m512 y, __m512 inverse)
{
    const __m512 guess = _mm512_mul_ps(x, inverse);
    return _mm512_fmadd_ps(_mm512_fnmadd_ps(guess, y, x), inverse, guess);
}

/* Coefficient k's error term in every block */
static inline __m512 error_term(const Errors *e, int k)
{
    const __m512i difference = _mm512_sub_epi32(load_numbers(&e->c[k], REF), load_numbers(&e->c[k], DIS));
    const __m512 error = _mm512_cvtepi32_ps(_mm512_abs_epi32(difference));
    const __m512 below = divide(e->threshold, _mm512_set1_ps(e->mask[k]), _mm512_set1_ps(e->inverse[k]));
    const __m512 seen = _mm512_max_ps(_mm512_sub_ps(error, below), _mm512_setzero_ps());
    const __m512 weighted = _mm512_mul_ps(seen, _mm512_set1_ps(e->csf[k]));
    return _mm512_mul_ps(weighted, weighted);
}

/* sum + every term, one after the other as in C: the first n_blocks blocks' */
static float add_terms(float sum, const Errors *e, int n_blocks)
{
    union { float f; uint32_t bits; } power = { sum };
    power.bits &= 0x7f800000;
    if (sum > 1e-20f) {
        const float unit = power.f / (1 << 23);
        const __m512 start = _mm512_set1_ps(power.f);
        __m512 sums = start, higher = _mm512_set1_ps(power.f + unit);
        for (int k = 0; k < 64; k++) {
            const __m512 term = error_term(e, k);
            sums = _mm512_add_ps(sums, term);
            higher = _mm512_add_ps(higher, term);
        }
        const __mmask16 used = (__mmask16) ((1u << n_blocks) - 1);
        const __m512 apart = _mm512_sub_ps(higher, sums);
        const __mmask16 halves = _mm512_mask_cmp_ps_mask(used, apart, _mm512_set1_ps(unit), _CMP_NEQ_UQ);
        const float gained = _mm512_mask_reduce_add_ps(used, _mm512_sub_ps(sums, start));
        if (!halves && sum + gained < 1.99f * power.f) return sum + gained;
    }

    float terms[64][BLOCKS];
    __m512 largest = _mm512_setzero_ps();
    for (int k = 0; k < 64; k++) {
        const __m512 term = error_term(e, k);
        _mm512_storeu_ps(terms[k], term);
        largest = _mm512_max_ps(largest, term);
    }
    if (!_mm512_cmp_ps_mask(largest, _mm512_setzero_ps(), _CMP_GT_OQ)) return sum;  /* two pictures that are the same */
    for (int b = 0; b < n_blocks; b++)
        for (int k = 0; k < 64; k++) sum += terms[k][b];
    return sum;
}

int psnr_hvs_blocks_avx512(const unsigned char *src, int src_stride, const unsigned char *dst, int dst_stride,
                           int depth, int y, int w, const float *mask, const float *csf, float *ret, int *pixels)
{
    const int bytes = depth > 8 ? 2 : 1;
    const unsigned char *ref = src + (ptrdiff_t) y * src_stride, *dis = dst + (ptrdiff_t) y * dst_stride;
    const int n_blocks = w < 8 ? 0 : (w - 8) / STEP + 1;
    float sum = *ret;
    Errors e = { .mask = mask, .csf = csf };
    for (int k = 1; k < 64; k++) e.inverse[k] = 1 / mask[k];
    int first = 0;
    for (; n_blocks - first > BLOCKS / 2; first += BLOCKS) {
        const int n = n_blocks - first < BLOCKS ? n_blocks - first : BLOCKS;
        const ptrdiff_t x = (ptrdiff_t) first * STEP * bytes;

        __m512i c[64];
        load_blocks(c, ref + x, src_stride, dis + x, dst_stride, bytes, n);
        const Pair ratios = variance_ratios(c);
        fdct8x8(c);
        e.c = c;
        e.threshold = thresholds(c, ratios, mask);
        sum = add_terms(sum, &e, n);
    }
    *ret = sum;
    *pixels += 64 * (first < n_blocks ? first : n_blocks);
    if (first < n_blocks) {  /* 8 or fewer are left */
        const ptrdiff_t x = (ptrdiff_t) first * STEP * bytes;
        psnr_hvs_blocks_avx2(src + x, src_stride, dst + x, dst_stride, depth, y, w - first * STEP, STEP, mask, csf,
                             ret, pixels);
    }
    return n_blocks * STEP;
}
