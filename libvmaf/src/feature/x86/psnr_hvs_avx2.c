/*
 * Copyright 2001-2012 Xiph.Org and contributors.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

/*
 * The blocks of third_party/xiph/psnr_hvs.c, 8 neighbours of a block row at a time,
 * with the same scores to the last bit for samples within the picture's bit depth
 * (up to 12 bits).
 *
 * A block's own float sums add up the same numbers in the same order as in C, each in
 * its lane. The plane's one sum goes through all blocks: see add_terms().
 *
 * Whole numbers are calculated in 16 bits: lanes 0 to 7 are the reference's 8
 * blocks, lanes 8 to 15 the distorted ones. C has 32 bits for them.
 */

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#include "psnr_hvs_avx2.h"

#define BLOCKS 8

/* Numbers of the reference's 8 blocks and of the distorted ones */
typedef struct {
    __m256 ref, dis;
} Pair;

enum { REF, DIS };

/* One picture's half of x, from memory, as 32 bit numbers */
static inline __m256i load_numbers(const __m256i *x, int picture)
{
    return _mm256_cvtepi16_epi32(_mm_load_si128((const __m128i *) x + picture));
}

static inline __m256 to_float(const __m256i *x, int picture)
{
    return _mm256_cvtepi32_ps(load_numbers(x, picture));
}

/* ------------------------------- Loading ------------------------------- */

/* 8 samples of ref, then 8 of dis */
static inline __m256i load_samples(const unsigned char *ref, const unsigned char *dis, int bytes)
{
    if (bytes == 1)
        return _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *) ref),
                                                       _mm_loadl_epi64((const __m128i *) dis)));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) ref)),
                                   _mm_loadu_si128((const __m128i *) dis), 1);
}

/* 8 x 8 numbers in each half: r[a] lane b becomes r[b] lane a */
static inline void transpose8(__m256i r[8])
{
    const __m256i t0 = _mm256_unpacklo_epi16(r[0], r[1]);  /* a0 b0 a1 b1 a2 b2 a3 b3 */
    const __m256i t1 = _mm256_unpackhi_epi16(r[0], r[1]);  /* a4 b4 ... */
    const __m256i t2 = _mm256_unpacklo_epi16(r[2], r[3]);
    const __m256i t3 = _mm256_unpackhi_epi16(r[2], r[3]);
    const __m256i t4 = _mm256_unpacklo_epi16(r[4], r[5]);
    const __m256i t5 = _mm256_unpackhi_epi16(r[4], r[5]);
    const __m256i t6 = _mm256_unpacklo_epi16(r[6], r[7]);
    const __m256i t7 = _mm256_unpackhi_epi16(r[6], r[7]);
    const __m256i u0 = _mm256_unpacklo_epi32(t0, t2);      /* a0 b0 c0 d0 a1 b1 c1 d1 */
    const __m256i u1 = _mm256_unpackhi_epi32(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi32(t1, t3);
    const __m256i u3 = _mm256_unpackhi_epi32(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi32(t4, t6);      /* e0 f0 g0 h0 e1 f1 g1 h1 */
    const __m256i u5 = _mm256_unpackhi_epi32(t4, t6);
    const __m256i u6 = _mm256_unpacklo_epi32(t5, t7);
    const __m256i u7 = _mm256_unpackhi_epi32(t5, t7);
    r[0] = _mm256_unpacklo_epi64(u0, u4);
    r[1] = _mm256_unpackhi_epi64(u0, u4);
    r[2] = _mm256_unpacklo_epi64(u1, u5);
    r[3] = _mm256_unpackhi_epi64(u1, u5);
    r[4] = _mm256_unpacklo_epi64(u2, u6);
    r[5] = _mm256_unpackhi_epi64(u2, u6);
    r[6] = _mm256_unpacklo_epi64(u3, u7);
    r[7] = _mm256_unpackhi_epi64(u3, u7);
}

/* c[i * 8 + j] = sample (i, j) of every block; block b starts at at[b] bytes from ref and dis */
static void load_blocks(__m256i c[64], const unsigned char *ref, int ref_stride, const unsigned char *dis,
                        int dis_stride, int bytes, const ptrdiff_t at[BLOCKS])
{
    for (int i = 0; i < 8; i++) {
        for (int b = 0; b < BLOCKS; b++) c[i * 8 + b] = load_samples(ref + at[b], dis + at[b], bytes);
        transpose8(&c[i * 8]);
        ref += ref_stride;
        dis += dis_stride;
    }
}

/* ------------------------------ Variances ------------------------------ */

/*
 * sum + (x - mean)^2. The subtraction is written as x * 1 - mean, the same number, so
 * that it runs on the units that multiply: those that add are the busy ones here (2 to
 * 4 % less time with MSVC on Zen 4).
 */
static inline __m256 add_square(__m256 sum, __m256 x, __m256 mean)
{
    const __m256 d = _mm256_fmsub_ps(x, _mm256_set1_ps(1), mean);
    return _mm256_add_ps(sum, _mm256_mul_ps(d, d));
}

static inline Pair scale_pair(Pair x, float f)
{
    return (Pair) { _mm256_mul_ps(x.ref, _mm256_set1_ps(f)), _mm256_mul_ps(x.dis, _mm256_set1_ps(f)) };
}

static inline Pair add_pairs(Pair a, Pair b)
{
    return (Pair) { _mm256_add_ps(a.ref, b.ref), _mm256_add_ps(a.dis, b.dis) };
}

/* quarters / whole where whole > 0, or else whole */
static inline __m256 variance_ratio(__m256 quarters, __m256 whole)
{
    const __m256 positive = _mm256_cmp_ps(whole, _mm256_setzero_ps(), _CMP_GT_OQ);
    return _mm256_blendv_ps(whole, _mm256_div_ps(quarters, whole), positive);
}

/* The variances of a block's quarters, added up, divided by that of the whole block: C's gvar */
static Pair variance_ratios(const __m256i c[64])
{
    /* Sums of samples are exact: 16 of 12 bits fit 16 bits without a sign, 64 fit a float's 24 */
    Pair mean[4], whole_mean = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int q = 0; q < 4; q++) {  /* upper left, lower left, upper right, lower right */
        const __m256i *first = &c[(q & 1) * 32 + (q >> 1) * 4];
        __m256i sum = _mm256_setzero_si256();
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) sum = _mm256_add_epi16(sum, first[i * 8 + j]);
        const Pair total = {
            _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(sum))),
            _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(sum, 1))),
        };
        whole_mean = add_pairs(whole_mean, total);
        mean[q] = scale_pair(total, 1 / 16.f);
    }
    whole_mean = scale_pair(whole_mean, 1 / 64.f);

    /* Sums in variables of their own: in memory, each addition would wait for a store and a load */
    __m256 whole_ref = _mm256_setzero_ps(), whole_dis = whole_ref;
    Pair quarter[4];
    for (int q = 0; q < 4; q++) quarter[q].ref = quarter[q].dis = whole_ref;
    for (int k = 0; k < 64; k += 4) {
        const int q = (k >> 5) + ((k >> 1) & 2);
        __m256 quarter_ref = quarter[q].ref, quarter_dis = quarter[q].dis;
        for (int n = k; n < k + 4; n++) {
            const __m256 ref = to_float(&c[n], REF), dis = to_float(&c[n], DIS);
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
static inline __m256i half_of(__m256i a)
{
    return _mm256_srai_epi16(_mm256_add_epi16(_mm256_srli_epi16(a, 15), a), 1);
}

#define ADD(a, b) _mm256_add_epi16(a, b)
#define SUB(a, b) _mm256_sub_epi16(a, b)

/*
 * vpmulhrsw gives (t * c + 16384) >> 15. C has that with 14 and 8192 or 13 and 4096
 * too: the same number with twice or four times the constant, which still fits.
 */
#define MUL_15(t, c) _mm256_mulhrs_epi16(t, _mm256_set1_epi16(c))        /* (t * c + 16384) >> 15 */
#define MUL_14(t, c) _mm256_mulhrs_epi16(t, _mm256_set1_epi16(2 * (c)))  /* (t * c + 8192) >> 14 */
#define MUL_13(t, c) _mm256_mulhrs_epi16(t, _mm256_set1_epi16(4 * (c)))  /* (t * c + 4096) >> 13 */

/*
 * od_bin_fdct8 in every lane: y[k] from the inputs x[0], x[stride], ...
 *
 * 16 bits are enough for samples of up to 12: the largest number of all steps is the
 * first coefficient's in the second pass, at most 32759 (found by trying all inputs
 * that its formula can get). Every other step stays below 23200.
 */
static inline void fdct8(__m256i y[8], const __m256i *x, int stride)
{
    __m256i t0 = x[0], t4 = x[stride], t2 = x[2 * stride], t6 = x[3 * stride];
    __m256i t7 = x[4 * stride], t3 = x[5 * stride], t5 = x[6 * stride], t1 = x[7 * stride];
    t1 = SUB(t0, t1);
    const __m256i t1h = half_of(t1);
    t0 = SUB(t0, t1h);
    t4 = ADD(t4, t5);
    const __m256i t4h = half_of(t4);
    t5 = SUB(t5, t4h);
    t3 = SUB(t2, t3);
    t2 = SUB(t2, half_of(t3));
    t6 = ADD(t6, t7);
    const __m256i t6h = half_of(t6);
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
static void fdct8x8(__m256i c[64])
{
    __m256i z[64];
    for (int j = 0; j < 8; j++) fdct8(&z[8 * j], &c[j], 8);  /* the columns first */
    for (int i = 0; i < 8; i++) fdct8(&c[8 * i], &z[i], 8);
}

/* ------------------------------- Masking ------------------------------- */

/* sqrt(energy * ratio) / 32. C takes the root in double: rounded to float, it is the same */
static inline __m256 mask_threshold(__m256 energy, __m256 ratio)
{
    return _mm256_mul_ps(_mm256_sqrt_ps(_mm256_mul_ps(energy, ratio)), _mm256_set1_ps(1 / 32.f));
}

/* The larger of the two pictures' masking thresholds */
static __m256 thresholds(const __m256i c[64], Pair ratios, const float *mask)
{
    __m256 ref = _mm256_setzero_ps(), dis = ref;
    for (int k = 1; k < 64; k++) {
        const __m256 weight = _mm256_set1_ps(mask[k]);
        const __m256 x = to_float(&c[k], REF);
        ref = _mm256_add_ps(ref, _mm256_mul_ps(_mm256_mul_ps(x, x), weight));
        const __m256 y = to_float(&c[k], DIS);
        dis = _mm256_add_ps(dis, _mm256_mul_ps(_mm256_mul_ps(y, y), weight));
    }
    return _mm256_max_ps(mask_threshold(dis, ratios.dis), mask_threshold(ref, ratios.ref));
}

/* ------------------------------ The errors ------------------------------ */

/* The first n lanes added up */
static inline float sum_lanes(__m256 x, int n)
{
    float lanes[BLOCKS], sum = 0;
    _mm256_storeu_ps(lanes, x);
    for (int b = 0; b < n; b++) sum += lanes[b];
    return sum;
}

/* What the error terms are made of */
typedef struct {
    const __m256i *c;  /* the coefficients */
    __m256 threshold;
    const float *mask, *csf;
    float inverse[64]; /* 1 / mask[k], but 0 for k = 0, which is not masked */
} Errors;

/*
 * x / y, rounded as a division is, from inverse = 1 / y: the first guess is corrected
 * by what it leaves over, which the fused operation gives exactly. For y = every number
 * of psnr_hvs.c's three masking tables this was tried with all 2^23 mantissas of x. (Its
 * exponent makes no difference: nothing here gets near the smallest floats.) With other
 * tables, try it again.
 */
static inline __m256 divide(__m256 x, __m256 y, __m256 inverse)
{
    const __m256 guess = _mm256_mul_ps(x, inverse);
    return _mm256_fmadd_ps(_mm256_fnmadd_ps(guess, y, x), inverse, guess);
}

/* Coefficient k's error term in every block */
static inline __m256 error_term(const Errors *e, int k)
{
    const __m256i difference = _mm256_sub_epi32(load_numbers(&e->c[k], REF), load_numbers(&e->c[k], DIS));
    const __m256 error = _mm256_cvtepi32_ps(_mm256_abs_epi32(difference));
    const __m256 below = divide(e->threshold, _mm256_set1_ps(e->mask[k]), _mm256_set1_ps(e->inverse[k]));
    const __m256 seen = _mm256_max_ps(_mm256_sub_ps(error, below), _mm256_setzero_ps());
    const __m256 weighted = _mm256_mul_ps(seen, _mm256_set1_ps(e->csf[k]));
    return _mm256_mul_ps(weighted, weighted);
}

/*
 * sum + every term, one after the other as in C: block by block, coefficient by
 * coefficient. Each addition is rounded, so the order counts.
 *
 * But as long as the sum stays between `power` and the next power of two, its last bit
 * is worth the same, `unit`, and an addition changes it by the term rounded to a
 * multiple of `unit`, whatever the sum is. So each block's terms are added to a sum of
 * its own that starts at `power`, and what these sums have gained is added up, which is
 * exact.
 *
 * Only a term exactly halfway between two multiples of `unit` is rounded up or down
 * depending on the sum: to the even one of its neighbours. A second sum that starts one
 * `unit` higher shows that: it is odd where the first is even, so from such a term on
 * they are no longer one `unit` apart. Then, and if the sum gets to the next power of
 * two, the terms are added in C's order after all. (The limit is 1.99 and not 2 times
 * `power`: the second sum may be two units above the first, and must not get there
 * either.)
 */
static float add_terms(float sum, const Errors *e, int n_blocks)
{
    union { float f; uint32_t bits; } power = { sum };
    power.bits &= 0x7f800000;
    if (sum > 1e-20f) {  /* far from where `unit` would be too small for a float */
        const float unit = power.f / (1 << 23);
        const __m256 start = _mm256_set1_ps(power.f);
        __m256 sums = start, higher = _mm256_set1_ps(power.f + unit);
        for (int k = 0; k < 64; k++) {
            const __m256 term = error_term(e, k);
            sums = _mm256_add_ps(sums, term);
            higher = _mm256_add_ps(higher, term);
        }
        const __m256 apart = _mm256_sub_ps(higher, sums);
        const int halves = _mm256_movemask_ps(_mm256_cmp_ps(apart, _mm256_set1_ps(unit), _CMP_NEQ_UQ));
        const float gained = sum_lanes(_mm256_sub_ps(sums, start), n_blocks);
        if (!(halves & ((1 << n_blocks) - 1)) && sum + gained < 1.99f * power.f) return sum + gained;
    }

    float terms[64][BLOCKS];
    __m256 largest = _mm256_setzero_ps();
    for (int k = 0; k < 64; k++) {
        const __m256 term = error_term(e, k);
        _mm256_storeu_ps(terms[k], term);
        largest = _mm256_max_ps(largest, term);
    }
    const __m256 any = _mm256_cmp_ps(largest, _mm256_setzero_ps(), _CMP_GT_OQ);
    if (!_mm256_movemask_ps(any)) return sum;  /* as in two pictures that are the same */
    for (int b = 0; b < n_blocks; b++)
        for (int k = 0; k < 64; k++) sum += terms[k][b];
    return sum;
}

int psnr_hvs_blocks_avx2(const unsigned char *src, int src_stride, const unsigned char *dst, int dst_stride,
                         int depth, int y, int w, int step, const float *mask, const float *csf, float *ret,
                         int *pixels)
{
    const int bytes = depth > 8 ? 2 : 1;
    const unsigned char *ref = src + (ptrdiff_t) y * src_stride, *dis = dst + (ptrdiff_t) y * dst_stride;
    const int n_blocks = w < 8 ? 0 : (w - 8) / step + 1;
    float sum = *ret;
    Errors e = { .mask = mask, .csf = csf };
    for (int k = 1; k < 64; k++) e.inverse[k] = 1 / mask[k];
    for (int first = 0; first < n_blocks; first += BLOCKS) {
        /* With fewer than 8 blocks left, the last one fills the other lanes, which are not added up */
        const int n = n_blocks - first < BLOCKS ? n_blocks - first : BLOCKS;
        ptrdiff_t at[BLOCKS];
        for (int b = 0; b < BLOCKS; b++) at[b] = (ptrdiff_t) (first + (b < n ? b : n - 1)) * step * bytes;

        __m256i c[64];
        load_blocks(c, ref, src_stride, dis, dst_stride, bytes, at);
        const Pair ratios = variance_ratios(c);
        fdct8x8(c);
        e.c = c;
        e.threshold = thresholds(c, ratios, mask);
        sum = add_terms(sum, &e, n);
    }
    *ret = sum;
    *pixels += 64 * n_blocks;
    return n_blocks * step;
}
