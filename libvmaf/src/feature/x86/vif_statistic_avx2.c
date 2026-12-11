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
 * and this code does not: then the scores differ.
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
 * added up before they are multiplied with the tap. The middle row counts as two
 * with half its tap: the whole is too much for 16 signed bits in the filter with 3
 * taps. All middle taps are even.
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
#include "mem.h"
#include "vif_avx2.h"

#define MAX_TAPS 17
#define MAX_PAIRS ((MAX_TAPS + 1) / 2)

/* --------------------------- Filtering down --------------------------- */

/*
 * What one picture row is filtered down to. vpmaddwd takes signed 16 bits, so every
 * number is stored less 32768, and one of 32 bits as its two halves, in two rows.
 */
enum { MU1, MU2, REF_LOW, REF_HIGH, DIS_LOW, DIS_HIGH, REF_DIS_LOW, REF_DIS_HIGH, N_ROWS };

typedef struct {
    int16_t *row[N_ROWS];
} Rows;

/* They take the place of buf.tmp's first 4 rows of 32 bits */
static Rows rows_in(const VifBuffer *buf)
{
    Rows rows;
    const ptrdiff_t stride = buf->stride_tmp / 2;
    for (int k = 0; k < N_ROWS; k++)
        rows.row[k] = (int16_t *) ((char *) buf->tmp.mu1 + k * stride) + MAX_ALIGN;
    return rows;
}

/* Filtered values of 8 columns */
typedef struct {
    __m256i mu1, mu2, ref, dis, ref_dis;
} Filtered;

/* 16 numbers of 16 bits, of columns in the order vpunpck{l,h}wd leaves them */
static FORCE_INLINE void store_halves(int16_t *dst, __m256i lo, __m256i hi)
{
    const __m256i sign = _mm256_set1_epi16(INT16_MIN);
    _mm256_storeu_si256((__m256i *) dst, _mm256_xor_si256(_mm256_packus_epi32(lo, hi), sign));
}

static FORCE_INLINE void store_low(int16_t *dst, __m256i lo, __m256i hi)
{
    const __m256i low_half = _mm256_set1_epi32(0xffff);
    store_halves(dst, _mm256_and_si256(lo, low_half), _mm256_and_si256(hi, low_half));
}

static FORCE_INLINE void store_high(int16_t *dst, __m256i lo, __m256i hi)
{
    store_halves(dst, _mm256_srli_epi32(lo, 16), _mm256_srli_epi32(hi, 16));
}

static FORCE_INLINE void store_columns(const Rows *rows, unsigned j, const Filtered *lo, const Filtered *hi)
{
    store_low(rows->row[MU1] + j, lo->mu1, hi->mu1);
    store_low(rows->row[MU2] + j, lo->mu2, hi->mu2);
    store_low(rows->row[REF_LOW] + j, lo->ref, hi->ref);
    store_high(rows->row[REF_HIGH] + j, lo->ref, hi->ref);
    store_low(rows->row[DIS_LOW] + j, lo->dis, hi->dis);
    store_high(rows->row[DIS_HIGH] + j, lo->dis, hi->dis);
    store_low(rows->row[REF_DIS_LOW] + j, lo->ref_dis, hi->ref_dis);
    store_high(rows->row[REF_DIS_HIGH] + j, lo->ref_dis, hi->ref_dis);
}

/* What the two rows `half` - t rows above and below the middle are multiplied with */
static FORCE_INLINE int down_tap(const uint16_t *taps, int t, int half)
{
    return t < half ? taps[t] : taps[half] / 2;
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

/*
 * What filter_down_8 sums up, the two rows with the same tap together: centred
 * samples (X, Y) and their products, negated (XX, YY, XY)
 */
enum { X, Y, XX, YY, XY, N_SUMS };

/*
 * -(a * b + c * d): the two products add up to at most 2 * 128 * 128 = 32768, which
 * fits 16 bits only as -32768
 */
static FORCE_INLINE __m256i add_products_8(__m256i a, __m256i b, __m256i c, __m256i d)
{
    const __m256i sum = _mm256_add_epi16(_mm256_mullo_epi16(a, b), _mm256_mullo_epi16(c, d));
    return _mm256_sub_epi16(_mm256_setzero_si256(), sum);
}

static FORCE_INLINE void load_rows_8(__m256i v[N_SUMS], const uint8_t *ref, const uint8_t *dis, ptrdiff_t above, ptrdiff_t below)
{
    const __m256i x0 = load_centred_8(ref + above), y0 = load_centred_8(dis + above);
    const __m256i x1 = load_centred_8(ref + below), y1 = load_centred_8(dis + below);
    v[X] = _mm256_add_epi16(x0, x1);
    v[Y] = _mm256_add_epi16(y0, y1);
    v[XX] = add_products_8(x0, x0, x1, x1);
    v[YY] = add_products_8(y0, y0, y1, y1);
    v[XY] = add_products_8(x0, y0, x1, y1);
}

static FORCE_INLINE Filtered uncentre_8(const __m256i sum[N_SUMS])
{
    return (Filtered) {
        .mu1 = uncentre_mean_8(sum[X]),
        .mu2 = uncentre_mean_8(sum[Y]),
        .ref = uncentre_product_8(sum[XX], sum[X], sum[X]),
        .dis = uncentre_product_8(sum[YY], sum[Y], sum[Y]),
        .ref_dis = uncentre_product_8(sum[XY], sum[X], sum[Y]),
    };
}

/* Columns j to j + 15 of row i of 8-bit pictures, at scale 0 */
static FORCE_INLINE void filter_down_8(const VifBuffer *buf, const Rows *out, unsigned i, unsigned j)
{
    enum { HALF = 8 };
    const uint16_t *taps = vif_filter1d_table[0];
    const ptrdiff_t stride = buf->stride;
    const uint8_t *ref = (const uint8_t *) buf->ref + i * stride + j;
    const uint8_t *dis = (const uint8_t *) buf->dis + i * stride + j;
    const __m256i zero = _mm256_setzero_si256();

    __m256i lo[N_SUMS] = { zero, zero, zero, zero, zero }, hi[N_SUMS] = { zero, zero, zero, zero, zero };
    for (int t = 0; t <= HALF; t += 2) {
        const int last = t == HALF;
        const __m256i f = _mm256_set1_epi32(down_tap(taps, t, HALF) | (last ? 0 : down_tap(taps, t + 1, HALF) << 16));
        __m256i a[N_SUMS], b[N_SUMS] = { zero, zero, zero, zero, zero };
        load_rows_8(a, ref, dis, (t - HALF) * stride, (HALF - t) * stride);
        if (!last) load_rows_8(b, ref, dis, (t + 1 - HALF) * stride, (HALF - t - 1) * stride);
        for (int k = 0; k < N_SUMS; k++) {
            lo[k] = _mm256_add_epi32(lo[k], _mm256_madd_epi16(_mm256_unpacklo_epi16(a[k], b[k]), f));
            hi[k] = _mm256_add_epi32(hi[k], _mm256_madd_epi16(_mm256_unpackhi_epi16(a[k], b[k]), f));
        }
    }
    const Filtered left = uncentre_8(lo), right = uncentre_8(hi);
    store_columns(out, j, &left, &right);
}

/* 16 samples of 16 bits, less 32768 */
static FORCE_INLINE __m256i load_centred_16(const uint16_t *src)
{
    return _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) src), _mm256_set1_epi16(INT16_MIN));
}

/* A filter's taps down, from the outermost to the middle one, each as 16-bit halves of 32 bits */
typedef struct {
    __m256i low[MAX_PAIRS], high[MAX_PAIRS], both[MAX_PAIRS];
    int n;
} DownTaps;

static DownTaps prepare_down_taps(const uint16_t *taps, int n_taps)
{
    DownTaps f = { .n = n_taps / 2 + 1 };
    for (int t = 0; t < f.n; t++) {
        const int tap = down_tap(taps, t, n_taps / 2);
        f.low[t] = _mm256_set1_epi32(tap);
        f.high[t] = _mm256_set1_epi32(tap << 16);
        f.both[t] = _mm256_set1_epi32(tap << 16 | tap);
    }
    return f;
}

/*
 * (sum(f * x * y) + round) >> shift, shift 1 to 16, where x' = x - 32768,
 * `x_sum` = sum(f * x') and sum(f * x' * y') = low - 65536 * high:
 * x * y = x' * y' + 32768 * (x' + y') + 2^30
 */
static FORCE_INLINE __m256i uncentre_product_16(__m256i low, __m256i high, __m256i x_sum, __m256i y_sum, int shift)
{
    const __m256i one = _mm256_set1_epi32(1), low_half = _mm256_set1_epi32(0xffff);
    /* 32768 * (x_sum + y_sum) = 65536 * halves + 32768 * odd */
    const __m256i halves = _mm256_add_epi32(_mm256_srai_epi32(x_sum, 1), _mm256_srai_epi32(y_sum, 1));
    const __m256i odd = _mm256_add_epi32(_mm256_and_si256(x_sum, one), _mm256_and_si256(y_sum, one));
    const __m256i carry = _mm256_srai_epi32(low, 16);
    high = _mm256_add_epi32(_mm256_sub_epi32(_mm256_add_epi32(halves, carry), high), _mm256_set1_epi32(1 << 30));
    low = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(odd, 15), _mm256_and_si256(low, low_half)),
                           _mm256_set1_epi32(1 << (shift - 1)));
    return _mm256_add_epi32(_mm256_sll_epi32(high, _mm_cvtsi32_si128(16 - shift)),
                            _mm256_srl_epi32(low, _mm_cvtsi32_si128(shift)));
}

/* (sum(f * x * y) + round) >> shift; x and y as filter_columns_16 gets them */
static FORCE_INLINE __m256i filter_product_16(const __m256i *x, const __m256i *y, __m256i x_sum, __m256i y_sum, const DownTaps *f, int shift)
{
    /*
     * A product p = x' * y' is split into 65536 * h + l, l signed. h is the
     * upper half of p + 32768 and is needed negated, as two products add up to
     * 2^31 at most, which 32 bits hold only as -2^31: -h is the upper half of
     * 32767 - p.
     */
    __m256i low = _mm256_setzero_si256(), high = low;
    for (int t = 0; t < f->n; t++) {
        const __m256i p = _mm256_madd_epi16(x[t], y[t]);
        const __m256i negated = _mm256_sub_epi32(_mm256_set1_epi32(0x7fff), p);
        low = _mm256_add_epi32(low, _mm256_madd_epi16(p, f->low[t]));
        high = _mm256_add_epi32(high, _mm256_madd_epi16(negated, f->high[t]));
    }
    return uncentre_product_16(low, high, x_sum, y_sum, shift);
}

/* (sum(f * x) + round) >> shift */
static FORCE_INLINE __m256i uncentre_mean_16(__m256i x_sum, int shift)
{
    const __m256i back = _mm256_set1_epi32((int32_t) ((1u << 31) + (1u << (shift - 1))));
    return _mm256_srl_epi32(_mm256_add_epi32(x_sum, back), _mm_cvtsi32_si128(shift));
}

static FORCE_INLINE __m256i filter_16(const __m256i *x, const DownTaps *f)
{
    __m256i sum = _mm256_setzero_si256();
    for (int t = 0; t < f->n; t++) sum = _mm256_add_epi32(sum, _mm256_madd_epi16(x[t], f->both[t]));
    return sum;
}

/* 8 columns; x[t] and y[t] are the centred samples of the two rows with tap t, side by side */
static FORCE_INLINE Filtered filter_columns_16(const __m256i *x, const __m256i *y, const DownTaps *f, int shift, int shift_sq)
{
    const __m256i x_sum = filter_16(x, f), y_sum = filter_16(y, f);
    return (Filtered) {
        .mu1 = uncentre_mean_16(x_sum, shift),
        .mu2 = uncentre_mean_16(y_sum, shift),
        .ref = filter_product_16(x, x, x_sum, x_sum, f, shift_sq),
        .dis = filter_product_16(y, y, y_sum, y_sum, f, shift_sq),
        .ref_dis = filter_product_16(x, y, x_sum, y_sum, f, shift_sq),
    };
}

/* The rows around `src`, for filter_columns_16: lo has columns 0 to 3 and 8 to 11, hi the others */
static FORCE_INLINE void load_rows_16(__m256i *lo, __m256i *hi, const uint16_t *src, ptrdiff_t stride, int n_taps)
{
    const int half = n_taps / 2;
    for (int t = 0; t <= half; t++) {
        const __m256i above = load_centred_16(src - (half - t) * stride), below = load_centred_16(src + (half - t) * stride);
        lo[t] = _mm256_unpacklo_epi16(above, below);
        hi[t] = _mm256_unpackhi_epi16(above, below);
    }
}

/* Columns j to j + 15 of row i, samples of 16 bits */
static FORCE_INLINE void filter_down_16(const VifBuffer *buf, const Rows *out, unsigned i, unsigned j, const DownTaps *f, int n_taps,
                                        int shift, int shift_sq)
{
    const ptrdiff_t stride = buf->stride / (ptrdiff_t) sizeof(uint16_t);
    const ptrdiff_t at = i * stride + j;
    __m256i x_lo[MAX_PAIRS], x_hi[MAX_PAIRS], y_lo[MAX_PAIRS], y_hi[MAX_PAIRS];
    load_rows_16(x_lo, x_hi, (const uint16_t *) buf->ref + at, stride, n_taps);
    load_rows_16(y_lo, y_hi, (const uint16_t *) buf->dis + at, stride, n_taps);

    const Filtered lo = filter_columns_16(x_lo, y_lo, f, shift, shift_sq);
    const Filtered hi = filter_columns_16(x_hi, y_hi, f, shift, shift_sq);
    store_columns(out, j, &lo, &hi);
}

/* The n columns before the first and after the last one: mirrored */
static FORCE_INLINE void pad_rows(const Rows *rows, int w, int n)
{
    for (int k = 0; k < N_ROWS; k++) {
        int16_t *row = rows->row[k];
        for (int f = 1; f <= n; f++) {
            row[-f] = row[f];
            row[w - 1 + f] = row[w - 1 - f];
        }
    }
}

/* -------------------------- Filtering across -------------------------- */

/* The taps two by two */
typedef struct {
    __m256i f[MAX_PAIRS];
} TapPairs;

static FORCE_INLINE TapPairs pair_up_taps(const uint16_t *taps, int n_taps)
{
    TapPairs p;
    if (n_taps == 3) {  /* the middle one, 43728, in halves */
        p.f[0] = _mm256_set1_epi32(taps[0] | (taps[1] / 2) << 16);
        p.f[1] = _mm256_set1_epi32((taps[1] / 2) | taps[2] << 16);
        return p;
    }
    for (int k = 0; k < (n_taps + 1) / 2; k++)  /* the table has a 0 after the last tap */
        p.f[k] = _mm256_set1_epi32(taps[2 * k] | taps[2 * k + 1] << 16);
    return p;
}

/* sum + taps * samples, two of each in every element */
static FORCE_INLINE __m256i add_two_taps(__m256i sum, __m256i taps, const int16_t *samples)
{
    return _mm256_add_epi32(sum, _mm256_madd_epi16(taps, _mm256_loadu_si256((const __m256i *) samples)));
}

/* (sum(taps * x) + 32768) >> 16, of the sums for the halves of x = high * 65536 + low */
static FORCE_INLINE __m256i join_halves(__m256i low, __m256i high)
{
    return _mm256_add_epi32(high, _mm256_srli_epi32(_mm256_add_epi32(low, _mm256_set1_epi32(32768)), 16));
}

/*
 * 8 columns, every second one from j on: the two numbers in an element are those of
 * neighbouring taps. All rows take turns at each pair of taps: one row after the
 * other, the taps would not stay in the registers.
 */
static FORCE_INLINE Filtered filter_across(const Rows *rows, unsigned j, const TapPairs *taps, int n_taps)
{
    int16_t *const *row = rows->row;
    __m256i mu1, mu2, ref_low, ref_high, dis_low, dis_high, ref_dis_low, ref_dis_high;
    mu1 = mu2 = ref_low = ref_high = dis_low = dis_high = ref_dis_low = ref_dis_high =
        _mm256_set1_epi32(INT32_MIN);  /* 32768 * 65536: the centring undone */
    for (int k = 0; k < (n_taps + 1) / 2; k++) {
        const int first = n_taps == 3 ? k : 2 * k;  /* 3 taps: their middle one is in both pairs */
        const ptrdiff_t from = (ptrdiff_t) j - n_taps / 2 + first;
        const __m256i f = taps->f[k];
        mu1 = add_two_taps(mu1, f, row[MU1] + from);
        mu2 = add_two_taps(mu2, f, row[MU2] + from);
        ref_low = add_two_taps(ref_low, f, row[REF_LOW] + from);
        ref_high = add_two_taps(ref_high, f, row[REF_HIGH] + from);
        dis_low = add_two_taps(dis_low, f, row[DIS_LOW] + from);
        dis_high = add_two_taps(dis_high, f, row[DIS_HIGH] + from);
        ref_dis_low = add_two_taps(ref_dis_low, f, row[REF_DIS_LOW] + from);
        ref_dis_high = add_two_taps(ref_dis_high, f, row[REF_DIS_HIGH] + from);
    }
    return (Filtered) {
        .mu1 = mu1,
        .mu2 = mu2,
        .ref = join_halves(ref_low, ref_high),
        .dis = join_halves(dis_low, dis_high),
        .ref_dis = join_halves(ref_dis_low, ref_dis_high),
    };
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

/*
 * log2_32() of integer_vif.h, for x from 2^17 to 2^31 - 1, without its table:
 * looking numbers up one by one takes longer than working them out.
 *
 * log2_32 looks at x's first 16 bits. The first is 1; the next 3 choose one of 8
 * polynomials of the last 12, which gives 2048 times the logarithm's fraction. The
 * coefficients are fitted to the table, not to the logarithm: every polynomial
 * stays within 0.5 of the table's numbers, so that rounding gives exactly those.
 * This holds for the operations below in their order, fused ones included. After
 * any change run checkasm's vif_log2, which tries all 32768 numbers.
 */
static FORCE_INLINE __m256i log2_avx2(__m256i x)
{
    static const float c3[8] = {
        2.30197979e-11f, 1.68778359e-11f, 1.24307353e-11f, 9.83143428e-12f,
        7.65216536e-12f, 5.78212044e-12f, 4.68421959e-12f, 3.68546122e-12f,
    };
    static const float c2[8] = {
        -1.36184292e-06f, -1.08057293e-06f, -8.75987382e-07f, -7.25804853e-07f,
        -6.11200107e-07f, -5.1887497e-07f, -4.47714285e-07f, -3.89118441e-07f,
    };
    static const float c1[8] = {
        0.0901535675f, 0.0801443756f, 0.0721317828f, 0.0655744597f,
        0.0601143688f, 0.0554855764f, 0.0515230633f, 0.0480863303f,
    };
    static const float c0[8] = {
        0.00542464154f, 348.008667f, 659.308472f, 940.918579f,
        1198.00244f, 1434.50293f, 1653.46448f, 1857.3147f,
    };

    /* In a float those 16 bits have fixed places: the first one is the exponent, the
     * others come right after it. x may have too many bits for a float: the 17th is
     * cleared, so that rounding cannot change the 16. */
    const __m256i without_17th = _mm256_andnot_si256(_mm256_srli_epi32(x, 16), x);
    const __m256i f = _mm256_castps_si256(_mm256_cvtepi32_ps(without_17th));
    const __m256i exponent = _mm256_sub_epi32(_mm256_srli_epi32(f, 23), _mm256_set1_epi32(127));
    const __m256i segment = _mm256_srli_epi32(f, 20);  /* vpermps takes the lower 3 bits */
    const __m256 t = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(f, 8), _mm256_set1_epi32(0xfff)));

    __m256 fraction = _mm256_permutevar8x32_ps(_mm256_loadu_ps(c3), segment);
    fraction = _mm256_fmadd_ps(fraction, t, _mm256_permutevar8x32_ps(_mm256_loadu_ps(c2), segment));
    fraction = _mm256_fmadd_ps(fraction, t, _mm256_permutevar8x32_ps(_mm256_loadu_ps(c1), segment));
    fraction = _mm256_fmadd_ps(fraction, t, _mm256_permutevar8x32_ps(_mm256_loadu_ps(c0), segment));
    return _mm256_add_epi32(_mm256_slli_epi32(exponent, 11), _mm256_cvtps_epi32(fraction));
}

void vif_log2_avx2(uint32_t *dst, const uint32_t *x, unsigned n)
{
    for (unsigned i = 0; i < n; i += 8)
        _mm256_storeu_si256((__m256i *) (dst + i), log2_avx2(_mm256_loadu_si256((const __m256i *) (x + i))));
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
 * depends on the gain limit.
 *
 * All logarithms are of numbers below 2^31 = 2.15e9. The variances are at most
 * about 2^30. g * g * sigma1_sq = sigma12 * sigma12 / sigma1_sq would be at most
 * sigma2_sq, but the mean's rounding can make sigma1_sq up to 2^16 too small. As
 * sigma1_sq is at least 2^17 here, the quotient grows by half at most, to about
 * 1.63e9.
 */
static FORCE_INLINE void add_pixels(RowSums *sums, const double *gain_limits, int n_limits, __m256i inside,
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

    const __m256i den = _mm256_sub_epi32(log2_avx2(_mm256_add_epi32(sigma_nsq, _mm256_max_epi32(sigma1_sq, zero))),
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
    const __m256i log_noise = log2_avx2(noise);
    for (int l = 0; l < n_limits; l++) {
        const __m256i gain = truncate(gain_term(g_lo, s1_lo, gain_limits[l]), gain_term(g_hi, s1_hi, gain_limits[l]));
        const __m256i log_total = log2_avx2(_mm256_add_epi32(noise, _mm256_and_si256(related, gain)));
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

/* A row, filtered down and padded, is filtered across and added up */
static FORCE_INLINE void add_row(Sums *sums, const Rows *rows, const double *gain_limits, int n_limits, unsigned w,
                                 const TapPairs *taps, int n_taps)
{
    static const int32_t first_lanes[16] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    const __m256i zero = _mm256_setzero_si256();
    RowSums row = { { zero, zero }, zero, zero, zero };

    /* Columns j, j + 2, ... j + 14: from an even j, then from the odd one after it */
    for (unsigned j = 0; j < w; j += j & 1 ? 15 : 1) {
        const unsigned left = (w - j + 1) / 2, lanes = left < 8 ? left : 8;
        const __m256i inside = _mm256_loadu_si256((const __m256i *) (first_lanes + 8 - lanes));
        const Filtered x = filter_across(rows, j, taps, n_taps);
        add_pixels(&row, gain_limits, n_limits, inside,
                   _mm256_sub_epi32(x.ref, multiply_high_rounded(x.mu1, x.mu1)),
                   _mm256_sub_epi32(x.dis, multiply_high_rounded(x.mu2, x.mu2)),
                   _mm256_sub_epi32(x.ref_dis, multiply_high_rounded(x.mu1, x.mu2)));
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
    const Rows rows = rows_in(&s->buf);
    Sums sums = { 0 };
    for (unsigned i = 0; i < h; ++i) {
        for (unsigned j = 0; j < w; j += 16) filter_down_8(&s->buf, &rows, i, j);
        pad_rows(&rows, w, N_TAPS / 2);
        add_row(&sums, &rows, gain_limits, n_limits, w, &taps, N_TAPS);
    }
    store_scores(&sums, n_limits, num, den);
}

static FORCE_INLINE void statistic_16_taps(struct VifPublicState *s, const double *gain_limits, int n_limits, float *num,
                                           float *den, unsigned w, unsigned h, int bpc, int scale, int n_taps)
{
    const int shift = scale ? 16 : bpc, shift_sq = scale ? 16 : 2 * (bpc - 8);
    const TapPairs taps = pair_up_taps(vif_filter1d_table[scale], n_taps);
    const DownTaps down = prepare_down_taps(vif_filter1d_table[scale], n_taps);
    const Rows rows = rows_in(&s->buf);
    Sums sums = { 0 };
    for (unsigned i = 0; i < h; ++i) {
        for (unsigned j = 0; j < w; j += 16) filter_down_16(&s->buf, &rows, i, j, &down, n_taps, shift, shift_sq);
        pad_rows(&rows, w, n_taps / 2);
        add_row(&sums, &rows, gain_limits, n_limits, w, &taps, n_taps);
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
