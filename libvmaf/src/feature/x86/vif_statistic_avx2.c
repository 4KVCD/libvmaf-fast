/**
 *
 *  Copyright 2016-2026 Netflix, Inc.
 *
 *     Licensed under the BSD+Patent License (the "License");
 *     you may not use this file except in compliance with the License.
 *     You may obtain a copy of the License at
 *
 *         https://opensource.org/licenses/BSDplusPatent
 *
 *     Unless required by applicable law or agreed to in writing, software
 *     distributed under the License is distributed on an "AS IS" BASIS,
 *     WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *     See the License for the specific language governing permissions and
 *     limitations under the License.
 *
 */

/*
 * VIF's statistic of one scale, equal to vif_statistic_8 and vif_statistic_16
 * (integer_vif.c) to the last bit, for samples within the picture's bit depth.
 * If some are above it (junk in the high bits of a 10-bit file, say), the means
 * of scale 0 do not fit 16 bits and are cut to those, here as in C. What is made
 * of them can take the logarithm of a number above 2^31, which C holds in 64 bits
 * and this code does not: then the scores differ. Nothing outside the buffers and
 * the table is read even then.
 *
 * Those filter x, y, x*x, y*y and x*y with up to 17 taps, down and then across,
 * in 32 and 64 bits. Here nearly every multiplication is a vpmaddwd: two taps
 * of 16 bits at once, added up in 32. Three things make the numbers fit:
 *
 * - The taps of a filter add up to 65536. So a sum of taps * (x - c) is the sum
 *   of taps * x less 65536 * c, for any c: samples are centred before they are
 *   multiplied, which makes them signed, and put right in the filtered sum.
 * - A number v = high * 65536 + low is filtered as its two halves, each in 32
 *   bits: sum(taps * v) >> 16 = sum(taps * high) + (sum(taps * low) >> 16).
 * - All arithmetic on the sums is modulo 2^32, as only their low 32 bits are
 *   kept (in C: the conversions to uint32_t).
 *
 * The taps t and n - 1 - t are equal, so going down, the two rows' products are
 * added up before they are multiplied with the tap.
 *
 * A row's last columns take the same path as the others. What is read and
 * written past its end stays in the stride of the picture and in the spare
 * numbers after each row of buf.tmp, and the statistic masks it out.
 */

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#include "feature/common/macros.h"
#include "feature/integer_vif.h"
#include "vif_avx2.h"

#define MAX_TAPS 17
#define MAX_PAIRS ((MAX_TAPS + 1) / 2)

/* Columns filtered across at a time: few enough for the L1 cache */
#define TILE 64

static const int16_t SIGN = INT16_MIN;

/* --------------------------- Filtering down --------------------------- */

/* Filtered values of 16 columns, in the order vpunpck{l,h}wd leaves them */
typedef struct {
    __m256i lo, hi;
} Columns;

static FORCE_INLINE void store_columns(uint32_t *dst, __m256i lo, __m256i hi)
{
    _mm256_storeu_si256((__m256i *) dst, _mm256_permute2x128_si256(lo, hi, 0x20));
    _mm256_storeu_si256((__m256i *) (dst + 8), _mm256_permute2x128_si256(lo, hi, 0x31));
}

/* sum += a * f.low + b * f.high, for 16 columns */
static FORCE_INLINE void add_two_taps(Columns *sum, __m256i a, __m256i b, __m256i f)
{
    sum->lo = _mm256_add_epi32(sum->lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), f));
    sum->hi = _mm256_add_epi32(sum->hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), f));
}

/* 16 samples of 8 bits, less 128 */
static FORCE_INLINE __m256i load_centred_8(const uint8_t *src)
{
    const __m128i x = _mm_loadu_si128((const __m128i *) src);
    return _mm256_sub_epi16(_mm256_cvtepu8_epi16(x), _mm256_set1_epi16(128));
}

/*
 * sum(f * x * y) from `negated` = -sum(f * x' * y'), where x' = x - 128 and
 * `x_sum` = sum(f * x'): x * y = x' * y' + 128 * (x' + y') + 128 * 128
 */
static FORCE_INLINE __m256i uncentre_product_8(__m256i negated, __m256i x_sum, __m256i y_sum)
{
    const __m256i means = _mm256_slli_epi32(_mm256_add_epi32(x_sum, y_sum), 7);
    return _mm256_add_epi32(_mm256_sub_epi32(means, negated), _mm256_set1_epi32(1 << 30));
}

/* (sum(f * x) + 128) >> 8 */
static FORCE_INLINE __m256i uncentre_mean_8(__m256i x_sum)
{
    return _mm256_srli_epi32(_mm256_add_epi32(x_sum, _mm256_set1_epi32((128 << 16) + 128)), 8);
}

/* A row of x, y, x*x, y*y and x*y, centred, those of the row with the same tap added */
typedef struct {
    __m256i x, y, xx, yy, xy;
} Rows8;

/*
 * The products are kept negated: two of them add up to at most 2 * 128 * 128 =
 * 32768, which fits 16 bits only as -32768.
 */
static FORCE_INLINE Rows8 load_rows_8(const uint8_t *ref, const uint8_t *dis, ptrdiff_t above, ptrdiff_t below)
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i x0 = load_centred_8(ref + above), y0 = load_centred_8(dis + above);
    Rows8 r = {
        .x = x0, .y = y0,
        .xx = _mm256_sub_epi16(zero, _mm256_mullo_epi16(x0, x0)),
        .yy = _mm256_sub_epi16(zero, _mm256_mullo_epi16(y0, y0)),
        .xy = _mm256_sub_epi16(zero, _mm256_mullo_epi16(x0, y0)),
    };
    if (above == below) return r;  /* the middle row */

    const __m256i x1 = load_centred_8(ref + below), y1 = load_centred_8(dis + below);
    r.x = _mm256_add_epi16(r.x, x1);
    r.y = _mm256_add_epi16(r.y, y1);
    r.xx = _mm256_sub_epi16(r.xx, _mm256_mullo_epi16(x1, x1));
    r.yy = _mm256_sub_epi16(r.yy, _mm256_mullo_epi16(y1, y1));
    r.xy = _mm256_sub_epi16(r.xy, _mm256_mullo_epi16(x1, y1));
    return r;
}

/* Columns j to j + 15 of row i of 8-bit pictures, at scale 0, into buf.tmp */
static FORCE_INLINE void filter_down_8(const VifBuffer *buf, unsigned i, unsigned j)
{
    enum { HALF = 8 };
    const uint16_t *taps = vif_filter1d_table[0];
    const ptrdiff_t stride = buf->stride;
    const uint8_t *ref = (const uint8_t *) buf->ref + i * stride + j;
    const uint8_t *dis = (const uint8_t *) buf->dis + i * stride + j;
    const __m256i zero = _mm256_setzero_si256();

    Columns x = { zero, zero }, y = x, xx = x, yy = x, xy = x;
    for (int t = 0; t <= HALF; t += 2) {
        const int last = t == HALF;
        const __m256i f = _mm256_set1_epi32(taps[t] | (last ? 0 : taps[t + 1] << 16));
        const Rows8 a = load_rows_8(ref, dis, (t - HALF) * stride, (HALF - t) * stride);
        Rows8 b = { zero, zero, zero, zero, zero };
        if (!last) b = load_rows_8(ref, dis, (t + 1 - HALF) * stride, (HALF - t - 1) * stride);
        add_two_taps(&x, a.x, b.x, f);
        add_two_taps(&y, a.y, b.y, f);
        add_two_taps(&xx, a.xx, b.xx, f);
        add_two_taps(&yy, a.yy, b.yy, f);
        add_two_taps(&xy, a.xy, b.xy, f);
    }

    store_columns(buf->tmp.mu1 + j, uncentre_mean_8(x.lo), uncentre_mean_8(x.hi));
    store_columns(buf->tmp.mu2 + j, uncentre_mean_8(y.lo), uncentre_mean_8(y.hi));
    store_columns(buf->tmp.ref + j, uncentre_product_8(xx.lo, x.lo, x.lo), uncentre_product_8(xx.hi, x.hi, x.hi));
    store_columns(buf->tmp.dis + j, uncentre_product_8(yy.lo, y.lo, y.lo), uncentre_product_8(yy.hi, y.hi, y.hi));
    store_columns(buf->tmp.ref_dis + j, uncentre_product_8(xy.lo, x.lo, y.lo), uncentre_product_8(xy.hi, x.hi, y.hi));
}

/* 16 samples of 16 bits, less 32768 */
static FORCE_INLINE __m256i load_centred_16(const uint16_t *src)
{
    return _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) src), _mm256_set1_epi16(SIGN));
}

/* A sum high * 65536 + low, both signed */
typedef struct {
    __m256i high, low;
} Split;

/*
 * sum -= f * p, where p is two products added up: 2^31 at most, which wraps to
 * -2^31, and -(-2^31) wraps to the right number again. f_low and f_high: the tap
 * in the low and in the high half of each 32 bits, the other half 0.
 */
static FORCE_INLINE void subtract_product(Split *sum, __m256i p, __m256i f_low, __m256i f_high)
{
    const __m256i negated = _mm256_sub_epi32(_mm256_setzero_si256(), p);
    /* vpmaddwd takes the low half as signed: what it is too small by goes up */
    const __m256i rounded = _mm256_sub_epi32(_mm256_set1_epi32(0x8000), p);
    sum->low = _mm256_add_epi32(sum->low, _mm256_madd_epi16(negated, f_low));
    sum->high = _mm256_add_epi32(sum->high, _mm256_madd_epi16(rounded, f_high));
}

/*
 * (sum(f * x * y) + round) >> shift, shift 1 to 16, from `negated` =
 * -sum(f * x' * y'), where x' = x - 32768 and `x_sum` = sum(f * x'):
 * x * y = x' * y' + 32768 * (x' + y') + 2^30
 */
static FORCE_INLINE __m256i uncentre_product_16(Split negated, __m256i x_sum, __m256i y_sum, int shift)
{
    const __m256i one = _mm256_set1_epi32(1), low_half = _mm256_set1_epi32(0xffff);
    /* 32768 * (x_sum + y_sum) = 65536 * halves + 32768 * odd */
    const __m256i halves = _mm256_add_epi32(_mm256_srai_epi32(x_sum, 1), _mm256_srai_epi32(y_sum, 1));
    const __m256i odd = _mm256_add_epi32(_mm256_and_si256(x_sum, one), _mm256_and_si256(y_sum, one));
    const __m256i carry = _mm256_srai_epi32(negated.low, 16);

    const __m256i high = _mm256_add_epi32(_mm256_sub_epi32(halves, _mm256_add_epi32(negated.high, carry)),
                                          _mm256_set1_epi32(1 << 30));
    const __m256i low = _mm256_add_epi32(_mm256_sub_epi32(_mm256_slli_epi32(odd, 15), _mm256_and_si256(negated.low, low_half)),
                                         _mm256_set1_epi32(1 << (shift - 1)));
    return _mm256_add_epi32(_mm256_sll_epi32(high, _mm_cvtsi32_si128(16 - shift)),
                            _mm256_sra_epi32(low, _mm_cvtsi32_si128(shift)));
}

/* (sum(f * x) + round) >> shift */
static FORCE_INLINE __m256i uncentre_mean_16(__m256i x_sum, int shift)
{
    const __m256i back = _mm256_set1_epi32((int32_t) ((1u << 31) + (1u << (shift - 1))));
    return _mm256_srl_epi32(_mm256_add_epi32(x_sum, back), _mm_cvtsi32_si128(shift));
}

/* Columns j to j + 15 of row i, samples of 16 bits, into buf.tmp */
static FORCE_INLINE void filter_down_16(const VifBuffer *buf, unsigned i, unsigned j, int scale, int n_taps,
                                        int shift, int shift_sq)
{
    const int half = n_taps / 2;
    const uint16_t *taps = vif_filter1d_table[scale];
    const ptrdiff_t stride = buf->stride / (ptrdiff_t) sizeof(uint16_t);
    const uint16_t *ref = (const uint16_t *) buf->ref + i * stride + j;
    const uint16_t *dis = (const uint16_t *) buf->dis + i * stride + j;
    const __m256i zero = _mm256_setzero_si256();

    __m256i x0[MAX_PAIRS], x1[MAX_PAIRS], y0[MAX_PAIRS], y1[MAX_PAIRS];
    for (int t = 0; t <= half; t++) {
        const ptrdiff_t above = (t - half) * stride, below = (half - t) * stride;
        x0[t] = load_centred_16(ref + above);
        y0[t] = load_centred_16(dis + above);
        x1[t] = t < half ? load_centred_16(ref + below) : zero;
        y1[t] = t < half ? load_centred_16(dis + below) : zero;
    }

    Columns mu1, mu2, xx, yy, xy;
    for (int side = 0; side < 2; side++) {
        __m256i x_sum = zero, y_sum = zero;
        Split xx_sum = { zero, zero }, yy_sum = xx_sum, xy_sum = xx_sum;
        for (int t = 0; t <= half; t++) {
            /* scale 3's middle tap, 43728, is no signed 16-bit number: its half, twice */
            const int in_halves = n_taps == 3 && t == half, tap = in_halves ? taps[t] / 2 : taps[t];
            const __m256i f_low = _mm256_set1_epi32(tap), f_high = _mm256_set1_epi32(tap << 16);
            const __m256i f = _mm256_or_si256(f_low, f_high);
            const __m256i x = side ? _mm256_unpackhi_epi16(x0[t], x1[t]) : _mm256_unpacklo_epi16(x0[t], x1[t]);
            const __m256i y = side ? _mm256_unpackhi_epi16(y0[t], y1[t]) : _mm256_unpacklo_epi16(y0[t], y1[t]);
            const __m256i x_x = _mm256_madd_epi16(x, x), y_y = _mm256_madd_epi16(y, y), x_y = _mm256_madd_epi16(x, y);
            for (int k = 0; k <= in_halves; k++) {
                x_sum = _mm256_add_epi32(x_sum, _mm256_madd_epi16(x, f));
                y_sum = _mm256_add_epi32(y_sum, _mm256_madd_epi16(y, f));
                subtract_product(&xx_sum, x_x, f_low, f_high);
                subtract_product(&yy_sum, y_y, f_low, f_high);
                subtract_product(&xy_sum, x_y, f_low, f_high);
            }
        }
        *(side ? &mu1.hi : &mu1.lo) = uncentre_mean_16(x_sum, shift);
        *(side ? &mu2.hi : &mu2.lo) = uncentre_mean_16(y_sum, shift);
        *(side ? &xx.hi : &xx.lo) = uncentre_product_16(xx_sum, x_sum, x_sum, shift_sq);
        *(side ? &yy.hi : &yy.lo) = uncentre_product_16(yy_sum, y_sum, y_sum, shift_sq);
        *(side ? &xy.hi : &xy.lo) = uncentre_product_16(xy_sum, x_sum, y_sum, shift_sq);
    }
    store_columns(buf->tmp.mu1 + j, mu1.lo, mu1.hi);
    store_columns(buf->tmp.mu2 + j, mu2.lo, mu2.hi);
    store_columns(buf->tmp.ref + j, xx.lo, xx.hi);
    store_columns(buf->tmp.dis + j, yy.lo, yy.hi);
    store_columns(buf->tmp.ref_dis + j, xy.lo, xy.hi);
}

/* -------------------------- Filtering across -------------------------- */

/*
 * Element j holds the halves of elements j and j + 1 of a filtered row, less
 * 32768: what two neighbouring taps are multiplied with, for any j.
 */
typedef struct {
    __m256i v[(TILE + MAX_TAPS + 7) / 8];
} Pairs;

static FORCE_INLINE void pair_up(const uint32_t *src, Pairs *low, Pairs *high, unsigned n)
{
    const __m256i sign = _mm256_set1_epi16(SIGN);
    for (unsigned j = 0; j < n; j += 8) {
        const __m256i a = _mm256_loadu_si256((const __m256i *) (src + j));
        const __m256i b = _mm256_loadu_si256((const __m256i *) (src + j + 1));
        low->v[j / 8] = _mm256_xor_si256(sign, _mm256_blend_epi16(a, _mm256_slli_epi32(b, 16), 0xAA));
        if (high) high->v[j / 8] = _mm256_xor_si256(sign, _mm256_blend_epi16(_mm256_srli_epi32(a, 16), b, 0xAA));
    }
}

/* The taps two by two */
typedef struct {
    __m256i f[MAX_PAIRS];
} TapPairs;

static FORCE_INLINE TapPairs pair_up_taps(const uint16_t *taps, int n_taps)
{
    TapPairs p;
    if (n_taps == 3) {  /* the middle one, 43728, in halves (see filter_down_16) */
        p.f[0] = _mm256_set1_epi32(taps[0] | (taps[1] / 2) << 16);
        p.f[1] = _mm256_set1_epi32((taps[1] / 2) | taps[2] << 16);
        return p;
    }
    for (int k = 0; k < (n_taps + 1) / 2; k++)  /* the table has a 0 after the last tap */
        p.f[k] = _mm256_set1_epi32(taps[2 * k] | taps[2 * k + 1] << 16);
    return p;
}

/* sum(taps * x) for 8 columns */
static FORCE_INLINE __m256i filter_across(const Pairs *pairs, unsigned j, const TapPairs *taps, int n_taps)
{
    const uint32_t *src = (const uint32_t *) pairs->v + j;
    __m256i sum = _mm256_set1_epi32(INT32_MIN);  /* 32768 * 65536: the centring undone */
    for (int k = 0; k < (n_taps + 1) / 2; k++) {
        const int first = n_taps == 3 ? k : 2 * k;  /* 3 taps: their middle one is in both pairs */
        const __m256i x = _mm256_loadu_si256((const __m256i *) (src + first));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(x, taps->f[k]));
    }
    return sum;
}

/* (sum(taps * x) + 32768) >> 16 for 8 columns of x = high * 65536 + low */
static FORCE_INLINE __m256i filter_across_halves(const Pairs *low, const Pairs *high, unsigned j,
                                                 const TapPairs *taps, int n_taps)
{
    const __m256i l = _mm256_add_epi32(filter_across(low, j, taps, n_taps), _mm256_set1_epi32(32768));
    return _mm256_add_epi32(filter_across(high, j, taps, n_taps), _mm256_srli_epi32(l, 16));
}

/* (a * b + 2^31) >> 32 */
static FORCE_INLINE __m256i multiply_high_rounded(__m256i a, __m256i b)
{
    const __m256i half = _mm256_set1_epi64x(0x80000000);
    const __m256i even = _mm256_add_epi64(_mm256_mul_epu32(a, b), half);
    const __m256i odd = _mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(a, 32), _mm256_srli_epi64(b, 32)), half);
    return _mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0xAA);
}

/* ---------------------------- The statistic ---------------------------- */

/* VMAF's gain limit and NEG's: more are calculated in turn */
#define MAX_LIMITS 2

/* A row's sums: 8 x 32 bits, flat_dis 4 x 64 bits */
typedef struct {
    __m256i num_log[MAX_LIMITS], den_log, flat_dis, flat_count;
} RowSums;

typedef struct {
    int64_t num_log[MAX_LIMITS], den_log, flat_dis, flat_count;
} Sums;

/* log2_32() of integer_vif.h, for x from 2^17 to 2^31 - 1 */
static FORCE_INLINE __m256i log2_avx2(const uint16_t *log2_table, __m256i x)
{
    /* The number of bits is a float's exponent. Bits far below the top one are
     * cleared first: they could round x up to the next power of two. */
    const __m256i top = _mm256_andnot_si256(_mm256_srli_epi32(x, 8), x);
    const __m256i exponent = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(top)), 23);
    const __m256i k = _mm256_sub_epi32(exponent, _mm256_set1_epi32(127 + 15));
    const __m256i found = _mm256_i32gather_epi32((const int *) log2_table, _mm256_srlv_epi32(x, k), sizeof(*log2_table));
    return _mm256_add_epi32(_mm256_and_si256(found, _mm256_set1_epi32(0xffff)), _mm256_slli_epi32(k, 11));
}

static FORCE_INLINE __m256i truncate(__m256d lo, __m256d hi)
{
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm256_cvttpd_epi32(lo)), _mm256_cvttpd_epi32(hi), 1);
}

static FORCE_INLINE __m256d low_to_double(__m256i x)
{
    return _mm256_cvtepi32_pd(_mm256_castsi256_si128(x));
}

static FORCE_INLINE __m256d high_to_double(__m256i x)
{
    return _mm256_cvtepi32_pd(_mm256_extracti128_si256(x, 1));
}

/* g * g * sigma1_sq, g limited */
static FORCE_INLINE __m256d gain_term(__m256d g, __m256d sigma1_sq, double gain_limit)
{
    g = _mm256_min_pd(g, _mm256_set1_pd(gain_limit));
    return _mm256_mul_pd(_mm256_mul_pd(g, g), sigma1_sq);
}

/*
 * Adds 8 pixels, those where `inside` is set, to the sums; the comments in
 * vif_statistic_8 explain the formulas. The numerator's logarithm is all that
 * depends on the gain limit. All logarithms are of numbers below 2^31. The
 * variances stay below 2^30. g * g * sigma1_sq is sigma12 * sigma12 /
 * sigma1_sq: at most sigma2_sq with exact numbers, but the mean is rounded, which
 * can take 2^16 from sigma1_sq. That is at least 2^17 here, so at most a third of
 * the true one is gone, and the quotient at most about 1.5 * 2^30 = 1.63e9 with
 * what rounding adds to sigma12. With sigma_nsq it is still below 2^31.
 */
static FORCE_INLINE void add_pixels(RowSums *sums, const uint16_t *log2_table, const double *gain_limits, int n_limits, __m256i inside,
                                    __m256i sigma1_sq, __m256i sigma2_sq, __m256i sigma12)
{
    const __m256i zero = _mm256_setzero_si256(), sigma_nsq = _mm256_set1_epi32(65536 << 1);
    sigma1_sq = _mm256_and_si256(sigma1_sq, inside);
    sigma2_sq = _mm256_and_si256(_mm256_max_epi32(sigma2_sq, zero), inside);
    sigma12 = _mm256_and_si256(sigma12, inside);

    const __m256i flat = _mm256_cmpgt_epi32(sigma_nsq, sigma1_sq);
    const __m256i flat_dis = _mm256_and_si256(flat, sigma2_sq);
    sums->flat_count = _mm256_sub_epi32(sums->flat_count, _mm256_and_si256(flat, inside));
    sums->flat_dis = _mm256_add_epi64(sums->flat_dis, _mm256_and_si256(flat_dis, _mm256_set1_epi64x(0xffffffff)));
    sums->flat_dis = _mm256_add_epi64(sums->flat_dis, _mm256_srli_epi64(flat_dis, 32));
    if (_mm256_movemask_epi8(flat) == -1) return;

    const __m256i den = _mm256_sub_epi32(log2_avx2(log2_table, _mm256_add_epi32(sigma_nsq, _mm256_max_epi32(sigma1_sq, zero))),
                                         _mm256_set1_epi32(2048 * 17));
    sums->den_log = _mm256_add_epi32(sums->den_log, _mm256_andnot_si256(flat, den));

    const __m256i related = _mm256_andnot_si256(flat, _mm256_and_si256(_mm256_cmpgt_epi32(sigma12, zero),
                                                                       _mm256_cmpgt_epi32(sigma2_sq, zero)));
    const __m256d eps = _mm256_set1_pd(65536 * 1.0e-10);
    const __m256d s1_lo = low_to_double(sigma1_sq), s1_hi = high_to_double(sigma1_sq);
    const __m256d s12_lo = low_to_double(sigma12), s12_hi = high_to_double(sigma12);
    const __m256d g_lo = _mm256_div_pd(s12_lo, _mm256_add_pd(s1_lo, eps));
    const __m256d g_hi = _mm256_div_pd(s12_hi, _mm256_add_pd(s1_hi, eps));
    const __m256i sv_sq = truncate(_mm256_sub_pd(low_to_double(sigma2_sq), _mm256_mul_pd(g_lo, s12_lo)),
                                   _mm256_sub_pd(high_to_double(sigma2_sq), _mm256_mul_pd(g_hi, s12_hi)));

    /* Other pixels get the logarithm of sigma_nsq, twice: numbers it can take */
    const __m256i noise = _mm256_add_epi32(sigma_nsq, _mm256_and_si256(related, _mm256_max_epi32(sv_sq, zero)));
    const __m256i log_noise = log2_avx2(log2_table, noise);
    for (int l = 0; l < n_limits; l++) {
        const __m256i gain = truncate(gain_term(g_lo, s1_lo, gain_limits[l]), gain_term(g_hi, s1_hi, gain_limits[l]));
        const __m256i log_total = log2_avx2(log2_table, _mm256_add_epi32(noise, _mm256_and_si256(related, gain)));
        sums->num_log[l] = _mm256_add_epi32(sums->num_log[l], _mm256_sub_epi32(log_total, log_noise));
    }
}

static FORCE_INLINE int64_t sum_epi32(__m256i x)
{
    int32_t v[8];
    _mm256_storeu_si256((__m256i *) v, x);
    int64_t sum = 0;
    for (int i = 0; i < 8; i++) sum += v[i];
    return sum;
}

static FORCE_INLINE int64_t sum_epi64(__m256i x)
{
    int64_t v[4];
    _mm256_storeu_si256((__m256i *) v, x);
    return v[0] + v[1] + v[2] + v[3];
}

/* The row in buf.tmp, filtered down and padded, filtered across and added up */
static FORCE_INLINE void add_row(Sums *sums, const VifPublicState *s, const double *gain_limits, int n_limits, unsigned w,
                                 const TapPairs *taps, int n_taps)
{
    static const int32_t first_lanes[16] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    const VifBuffer *buf = &s->buf;
    const __m256i zero = _mm256_setzero_si256();
    RowSums row = { { zero, zero }, zero, zero, zero };
    Pairs mu1, mu2, ref[2], dis[2], ref_dis[2];  /* [0]: low halves, [1]: high */

    for (unsigned tile = 0; tile < w; tile += TILE) {
        const unsigned n = w - tile < TILE ? w - tile : TILE;
        const ptrdiff_t from = (ptrdiff_t) tile - n_taps / 2;
        const unsigned n_read = n + n_taps - 1;
        pair_up(buf->tmp.mu1 + from, &mu1, NULL, n_read);
        pair_up(buf->tmp.mu2 + from, &mu2, NULL, n_read);
        pair_up(buf->tmp.ref + from, &ref[0], &ref[1], n_read);
        pair_up(buf->tmp.dis + from, &dis[0], &dis[1], n_read);
        pair_up(buf->tmp.ref_dis + from, &ref_dis[0], &ref_dis[1], n_read);

        for (unsigned j = 0; j < n; j += 8) {
            const unsigned lanes = n - j < 8 ? n - j : 8;
            const __m256i inside = _mm256_loadu_si256((const __m256i *) (first_lanes + 8 - lanes));
            const __m256i m1 = filter_across(&mu1, j, taps, n_taps), m2 = filter_across(&mu2, j, taps, n_taps);
            const __m256i xx = filter_across_halves(&ref[0], &ref[1], j, taps, n_taps);
            const __m256i yy = filter_across_halves(&dis[0], &dis[1], j, taps, n_taps);
            const __m256i xy = filter_across_halves(&ref_dis[0], &ref_dis[1], j, taps, n_taps);
            add_pixels(&row, s->log2_table, gain_limits, n_limits, inside,
                       _mm256_sub_epi32(xx, multiply_high_rounded(m1, m1)),
                       _mm256_sub_epi32(yy, multiply_high_rounded(m2, m2)),
                       _mm256_sub_epi32(xy, multiply_high_rounded(m1, m2)));
        }
    }
    for (int l = 0; l < n_limits; l++) sums->num_log[l] += sum_epi32(row.num_log[l]);
    sums->den_log += sum_epi32(row.den_log);
    sums->flat_dis += sum_epi64(row.flat_dis);
    sums->flat_count += sum_epi32(row.flat_count);
}

static void store_scores(const Sums *sums, int n_limits, float *num, float *den)
{
    for (int l = 0; l < n_limits; l++)
        num[l] = (float) (sums->num_log[l] / 2048.0 + (sums->flat_count - ((sums->flat_dis) / 16384.0) / (65025.0)));
    den[0] = (float) (sums->den_log / 2048.0 + sums->flat_count);
}

/* n_limits and n_taps are constants where these are called: the loops over them unroll */
static FORCE_INLINE void statistic_8(struct VifPublicState *s, const double *gain_limits, int n_limits, float *num, float *den,
                                     unsigned w, unsigned h)
{
    enum { N_TAPS = 17 };
    const TapPairs taps = pair_up_taps(vif_filter1d_table[0], N_TAPS);
    Sums sums = { 0 };
    for (unsigned i = 0; i < h; ++i) {
        for (unsigned j = 0; j < w; j += 16) filter_down_8(&s->buf, i, j);
        PADDING_SQ_DATA(s->buf, w, N_TAPS / 2);
        add_row(&sums, s, gain_limits, n_limits, w, &taps, N_TAPS);
    }
    store_scores(&sums, n_limits, num, den);
}

static FORCE_INLINE void statistic_16_taps(struct VifPublicState *s, const double *gain_limits, int n_limits, float *num,
                                           float *den, unsigned w, unsigned h, int bpc, int scale, int n_taps)
{
    const int shift = scale ? 16 : bpc, shift_sq = scale ? 16 : 2 * (bpc - 8);
    const TapPairs taps = pair_up_taps(vif_filter1d_table[scale], n_taps);
    Sums sums = { 0 };
    for (unsigned i = 0; i < h; ++i) {
        for (unsigned j = 0; j < w; j += 16) filter_down_16(&s->buf, i, j, scale, n_taps, shift, shift_sq);
        PADDING_SQ_DATA(s->buf, w, n_taps / 2);
        add_row(&sums, s, gain_limits, n_limits, w, &taps, n_taps);
    }
    store_scores(&sums, n_limits, num, den);
}

static FORCE_INLINE void statistic_16(struct VifPublicState *s, const double *gain_limits, int n_limits, float *num,
                                      float *den, unsigned w, unsigned h, int bpc, int scale)
{
    switch (scale) {
    case 0: statistic_16_taps(s, gain_limits, n_limits, num, den, w, h, bpc, 0, 17); break;
    case 1: statistic_16_taps(s, gain_limits, n_limits, num, den, w, h, bpc, 1, 9); break;
    case 2: statistic_16_taps(s, gain_limits, n_limits, num, den, w, h, bpc, 2, 5); break;
    default: statistic_16_taps(s, gain_limits, n_limits, num, den, w, h, bpc, 3, 3); break;
    }
}

void vif_statistic_8_avx2(struct VifPublicState *s, float *num, float *den, unsigned w, unsigned h)
{
    statistic_8(s, &s->vif_enhn_gain_limit, 1, num, den, w, h);
}

void vif_statistic_16_avx2(struct VifPublicState *s, float *num, float *den, unsigned w, unsigned h, int bpc, int scale)
{
    statistic_16(s, &s->vif_enhn_gain_limit, 1, num, den, w, h, bpc, scale);
}

void vif_statistic_8_two_limits_avx2(struct VifPublicState *s, const double gain_limits[2], float num[2], float *den,
                                     unsigned w, unsigned h)
{
    statistic_8(s, gain_limits, 2, num, den, w, h);
}

void vif_statistic_16_two_limits_avx2(struct VifPublicState *s, const double gain_limits[2], float num[2], float *den,
                                      unsigned w, unsigned h, int bpc, int scale)
{
    statistic_16(s, gain_limits, 2, num, den, w, h, bpc, scale);
}
