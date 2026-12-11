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
 * VIF's statistic of one scale: vif_statistic_avx2.c, whose head explains the
 * arithmetic, in vectors of 512 bits. vpdpwssd does vpmaddwd and the addition to a
 * sum at once; masks take the place of vectors of flags.
 *
 * A stride is a multiple of 32 bytes, so a row's last vector can reach 32 bytes into
 * the next row, or past the last one into what follows it in the buffer. The
 * statistic masks those columns out.
 */

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#include "feature/common/macros.h"
#include "feature/integer_vif.h"
#include "vif_avx512icl.h"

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

/*
 * They take the place of the first 4 of buf.tmp's 7 rows of 32 bits and, rounded up,
 * of at most 416 bytes after those. Column 0 is at the start of a cache line: a store
 * across two lines takes twice as long.
 */
static Rows rows_in(const VifBuffer *buf)
{
    enum { LINE = 64, BEFORE = LINE / sizeof(int16_t) };
    Rows rows;
    const ptrdiff_t stride = (buf->stride_tmp / 2 + LINE - 1) / LINE * LINE;
    char *first = (char *) (((uintptr_t) buf->tmp.mu1 + LINE - 1) / LINE * LINE);
    for (int k = 0; k < N_ROWS; k++)
        rows.row[k] = (int16_t *) (first + k * stride) + BEFORE;
    return rows;
}

/* Filtered values of 16 columns */
typedef struct {
    __m512i mu1, mu2, ref, dis, ref_dis;
} Filtered;

/* 32 numbers of 16 bits, of columns in the order vpunpck{l,h}wd leaves them */
static FORCE_INLINE void store_halves(int16_t *dst, __m512i lo, __m512i hi)
{
    const __m512i sign = _mm512_set1_epi16(INT16_MIN);
    _mm512_storeu_si512(dst, _mm512_xor_si512(_mm512_packus_epi32(lo, hi), sign));
}

static FORCE_INLINE void store_low(int16_t *dst, __m512i lo, __m512i hi)
{
    const __m512i low_half = _mm512_set1_epi32(0xffff);
    store_halves(dst, _mm512_and_si512(lo, low_half), _mm512_and_si512(hi, low_half));
}

static FORCE_INLINE void store_high(int16_t *dst, __m512i lo, __m512i hi)
{
    store_halves(dst, _mm512_srli_epi32(lo, 16), _mm512_srli_epi32(hi, 16));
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

/* 32 samples of 8 bits, less 128 */
static FORCE_INLINE __m512i load_centred_8(const uint8_t *src)
{
    const __m256i x = _mm256_loadu_si256((const __m256i *) src);
    return _mm512_sub_epi16(_mm512_cvtepu8_epi16(x), _mm512_set1_epi16(128));
}

/*
 * sum(f * x * y) from `negated` = -sum(f * x' * y'), where x' = x - 128 and
 * `x_sum` = sum(f * x'): x * y = x' * y' + 128 * (x' + y') + 128 * 128
 */
static FORCE_INLINE __m512i uncentre_product_8(__m512i negated, __m512i x_sum, __m512i y_sum)
{
    const __m512i means = _mm512_slli_epi32(_mm512_add_epi32(x_sum, y_sum), 7);
    return _mm512_add_epi32(_mm512_sub_epi32(means, negated), _mm512_set1_epi32(1 << 30));
}

/* (sum(f * x) + 128) >> 8 */
static FORCE_INLINE __m512i uncentre_mean_8(__m512i x_sum)
{
    return _mm512_srli_epi32(_mm512_add_epi32(x_sum, _mm512_set1_epi32((128 << 16) + 128)), 8);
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
static FORCE_INLINE __m512i add_products_8(__m512i a, __m512i b, __m512i c, __m512i d)
{
    const __m512i sum = _mm512_add_epi16(_mm512_mullo_epi16(a, b), _mm512_mullo_epi16(c, d));
    return _mm512_sub_epi16(_mm512_setzero_si512(), sum);
}

static FORCE_INLINE void load_rows_8(__m512i v[N_SUMS], const uint8_t *ref, const uint8_t *dis, ptrdiff_t above, ptrdiff_t below)
{
    const __m512i x0 = load_centred_8(ref + above), y0 = load_centred_8(dis + above);
    const __m512i x1 = load_centred_8(ref + below), y1 = load_centred_8(dis + below);
    v[X] = _mm512_add_epi16(x0, x1);
    v[Y] = _mm512_add_epi16(y0, y1);
    v[XX] = add_products_8(x0, x0, x1, x1);
    v[YY] = add_products_8(y0, y0, y1, y1);
    v[XY] = add_products_8(x0, y0, x1, y1);
}

static FORCE_INLINE Filtered uncentre_8(const __m512i sum[N_SUMS])
{
    return (Filtered) {
        .mu1 = uncentre_mean_8(sum[X]),
        .mu2 = uncentre_mean_8(sum[Y]),
        .ref = uncentre_product_8(sum[XX], sum[X], sum[X]),
        .dis = uncentre_product_8(sum[YY], sum[Y], sum[Y]),
        .ref_dis = uncentre_product_8(sum[XY], sum[X], sum[Y]),
    };
}

/* Columns j to j + 31 of row i of 8-bit pictures, at scale 0 */
static FORCE_INLINE void filter_down_8(const VifBuffer *buf, const Rows *out, unsigned i, unsigned j)
{
    enum { HALF = 8 };
    const uint16_t *taps = vif_filter1d_table[0];
    const ptrdiff_t stride = buf->stride;
    const uint8_t *ref = (const uint8_t *) buf->ref + i * stride + j;
    const uint8_t *dis = (const uint8_t *) buf->dis + i * stride + j;
    const __m512i zero = _mm512_setzero_si512();

    __m512i lo[N_SUMS] = { zero, zero, zero, zero, zero }, hi[N_SUMS] = { zero, zero, zero, zero, zero };
    for (int t = 0; t <= HALF; t += 2) {
        const int last = t == HALF;
        const __m512i f = _mm512_set1_epi32(down_tap(taps, t, HALF) | (last ? 0 : down_tap(taps, t + 1, HALF) << 16));
        __m512i a[N_SUMS], b[N_SUMS] = { zero, zero, zero, zero, zero };
        load_rows_8(a, ref, dis, (t - HALF) * stride, (HALF - t) * stride);
        if (!last) load_rows_8(b, ref, dis, (t + 1 - HALF) * stride, (HALF - t - 1) * stride);
        for (int k = 0; k < N_SUMS; k++) {
            lo[k] = _mm512_dpwssd_epi32(lo[k], _mm512_unpacklo_epi16(a[k], b[k]), f);
            hi[k] = _mm512_dpwssd_epi32(hi[k], _mm512_unpackhi_epi16(a[k], b[k]), f);
        }
    }
    const Filtered left = uncentre_8(lo), right = uncentre_8(hi);
    store_columns(out, j, &left, &right);
}

/* 32 samples of 16 bits, less 32768 */
static FORCE_INLINE __m512i load_centred_16(const uint16_t *src)
{
    return _mm512_xor_si512(_mm512_loadu_si512(src), _mm512_set1_epi16(INT16_MIN));
}

/* A filter's taps down, from the outermost to the middle one, each as 16-bit halves of 32 bits */
typedef struct {
    __m512i low[MAX_PAIRS], high[MAX_PAIRS], both[MAX_PAIRS];
} DownTaps;

static DownTaps prepare_down_taps(const uint16_t *taps, int n_taps)
{
    DownTaps f;
    for (int t = 0; t <= n_taps / 2; t++) {
        const int tap = down_tap(taps, t, n_taps / 2);
        f.low[t] = _mm512_set1_epi32(tap);
        f.high[t] = _mm512_set1_epi32(tap << 16);
        f.both[t] = _mm512_set1_epi32(tap << 16 | tap);
    }
    return f;
}

/*
 * (sum(f * x * y) + round) >> shift, shift 1 to 16, where x' = x - 32768,
 * `x_sum` = sum(f * x') and sum(f * x' * y') = low - 65536 * high:
 * x * y = x' * y' + 32768 * (x' + y') + 2^30
 */
static FORCE_INLINE __m512i uncentre_product_16(__m512i low, __m512i high, __m512i x_sum, __m512i y_sum, int shift)
{
    const __m512i one = _mm512_set1_epi32(1), low_half = _mm512_set1_epi32(0xffff);
    /* 32768 * (x_sum + y_sum) = 65536 * halves + 32768 * odd */
    const __m512i halves = _mm512_add_epi32(_mm512_srai_epi32(x_sum, 1), _mm512_srai_epi32(y_sum, 1));
    const __m512i odd = _mm512_add_epi32(_mm512_and_si512(x_sum, one), _mm512_and_si512(y_sum, one));
    const __m512i carry = _mm512_srai_epi32(low, 16);
    high = _mm512_add_epi32(_mm512_sub_epi32(_mm512_add_epi32(halves, carry), high), _mm512_set1_epi32(1 << 30));
    low = _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(odd, 15), _mm512_and_si512(low, low_half)),
                           _mm512_set1_epi32(1 << (shift - 1)));
    return _mm512_add_epi32(_mm512_sll_epi32(high, _mm_cvtsi32_si128(16 - shift)),
                            _mm512_srl_epi32(low, _mm_cvtsi32_si128(shift)));
}

/*
 * Adds f * p, p = x' * y', to low - 65536 * high. p is split into 65536 * h + l, l
 * signed. h is the upper half of p + 32768 and is needed negated, as two products
 * add up to 2^31 at most, which 32 bits hold only as -2^31: -h is the upper half of
 * 32767 - p.
 */
static FORCE_INLINE void add_product_16(__m512i *low, __m512i *high, __m512i p, __m512i f_low, __m512i f_high)
{
    const __m512i negated = _mm512_sub_epi32(_mm512_set1_epi32(0x7fff), p);
    *low = _mm512_dpwssd_epi32(*low, p, f_low);
    *high = _mm512_dpwssd_epi32(*high, negated, f_high);
}

/* (sum(f * x) + round) >> shift */
static FORCE_INLINE __m512i uncentre_mean_16(__m512i x_sum, int shift)
{
    const __m512i back = _mm512_set1_epi32((int32_t) ((1u << 31) + (1u << (shift - 1))));
    return _mm512_srl_epi32(_mm512_add_epi32(x_sum, back), _mm_cvtsi32_si128(shift));
}

/* Two rows side by side: their columns 0 to 3, 8 to 11, 16 to 19 and 24 to 27, or the others of 32 */
static FORCE_INLINE __m512i load_two_rows_16(const uint16_t *above, const uint16_t *below, int other_columns)
{
    const __m512i a = load_centred_16(above), b = load_centred_16(below);
    return other_columns ? _mm512_unpackhi_epi16(a, b) : _mm512_unpacklo_epi16(a, b);
}

/* 16 of 32 columns. The others load the same rows again: with all 32 at once, the sums do not fit the registers */
static FORCE_INLINE Filtered filter_columns_16(const uint16_t *ref, const uint16_t *dis, ptrdiff_t stride, const DownTaps *f,
                                               int n_taps, int shift, int shift_sq, int other_columns)
{
    const int half = n_taps / 2;
    const __m512i zero = _mm512_setzero_si512();
    __m512i x_sum = zero, y_sum = zero;
    __m512i xx_low = zero, xx_high = zero, yy_low = zero, yy_high = zero, xy_low = zero, xy_high = zero;
    for (int t = 0; t <= half; t++) {
        const ptrdiff_t distance = (half - t) * stride;
        const __m512i x = load_two_rows_16(ref - distance, ref + distance, other_columns);
        const __m512i y = load_two_rows_16(dis - distance, dis + distance, other_columns);
        x_sum = _mm512_dpwssd_epi32(x_sum, x, f->both[t]);
        y_sum = _mm512_dpwssd_epi32(y_sum, y, f->both[t]);
        add_product_16(&xx_low, &xx_high, _mm512_madd_epi16(x, x), f->low[t], f->high[t]);
        add_product_16(&yy_low, &yy_high, _mm512_madd_epi16(y, y), f->low[t], f->high[t]);
        add_product_16(&xy_low, &xy_high, _mm512_madd_epi16(x, y), f->low[t], f->high[t]);
    }
    return (Filtered) {
        .mu1 = uncentre_mean_16(x_sum, shift),
        .mu2 = uncentre_mean_16(y_sum, shift),
        .ref = uncentre_product_16(xx_low, xx_high, x_sum, x_sum, shift_sq),
        .dis = uncentre_product_16(yy_low, yy_high, y_sum, y_sum, shift_sq),
        .ref_dis = uncentre_product_16(xy_low, xy_high, x_sum, y_sum, shift_sq),
    };
}

/* Columns j to j + 31 of row i, samples of 16 bits */
static FORCE_INLINE void filter_down_16(const VifBuffer *buf, const Rows *out, unsigned i, unsigned j, const DownTaps *f, int n_taps,
                                        int shift, int shift_sq)
{
    const ptrdiff_t stride = buf->stride / (ptrdiff_t) sizeof(uint16_t);
    const uint16_t *ref = (const uint16_t *) buf->ref + i * stride + j;
    const uint16_t *dis = (const uint16_t *) buf->dis + i * stride + j;
    const Filtered lo = filter_columns_16(ref, dis, stride, f, n_taps, shift, shift_sq, 0);
    const Filtered hi = filter_columns_16(ref, dis, stride, f, n_taps, shift, shift_sq, 1);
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
    __m512i f[MAX_PAIRS];
} TapPairs;

static FORCE_INLINE TapPairs pair_up_taps(const uint16_t *taps, int n_taps)
{
    TapPairs p;
    if (n_taps == 3) {  /* the middle one, 43728, in halves */
        p.f[0] = _mm512_set1_epi32(taps[0] | (taps[1] / 2) << 16);
        p.f[1] = _mm512_set1_epi32((taps[1] / 2) | taps[2] << 16);
        return p;
    }
    for (int k = 0; k < (n_taps + 1) / 2; k++)  /* the table has a 0 after the last tap */
        p.f[k] = _mm512_set1_epi32(taps[2 * k] | taps[2 * k + 1] << 16);
    return p;
}

/* sum + taps * samples, two of each in every element */
static FORCE_INLINE __m512i add_two_taps(__m512i sum, __m512i taps, const int16_t *samples)
{
    return _mm512_dpwssd_epi32(sum, taps, _mm512_loadu_si512(samples));
}

/* (sum(taps * x) + 32768) >> 16, of the sums for the halves of x = high * 65536 + low */
static FORCE_INLINE __m512i join_halves(__m512i low, __m512i high)
{
    return _mm512_add_epi32(high, _mm512_srli_epi32(_mm512_add_epi32(low, _mm512_set1_epi32(32768)), 16));
}

/*
 * 16 columns, every second one from j on: the two numbers in an element are those of
 * neighbouring taps. All rows take turns at each pair of taps: one row after the
 * other, MSVC loads taps from memory again and again.
 */
static FORCE_INLINE Filtered filter_across(const Rows *rows, unsigned j, const TapPairs *taps, int n_taps)
{
    int16_t *const *row = rows->row;
    __m512i mu1, mu2, ref_low, ref_high, dis_low, dis_high, ref_dis_low, ref_dis_high;
    mu1 = mu2 = ref_low = ref_high = dis_low = dis_high = ref_dis_low = ref_dis_high =
        _mm512_set1_epi32(INT32_MIN);  /* 32768 * 65536: the centring undone */
    for (int k = 0; k < (n_taps + 1) / 2; k++) {
        const int first = n_taps == 3 ? k : 2 * k;  /* 3 taps: their middle one is in both pairs */
        const ptrdiff_t from = (ptrdiff_t) j - n_taps / 2 + first;
        const __m512i f = taps->f[k];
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
static FORCE_INLINE __m512i multiply_high_rounded(__m512i a, __m512i b)
{
    const __m512i half = _mm512_set1_epi64(0x80000000);
    const __m512i even = _mm512_add_epi64(_mm512_mul_epu32(a, b), half);
    const __m512i odd = _mm512_add_epi64(_mm512_mul_epu32(_mm512_srli_epi64(a, 32), _mm512_srli_epi64(b, 32)), half);
    return _mm512_mask_blend_epi32(0xAAAA, _mm512_srli_epi64(even, 32), odd);
}

/* ---------------------------- The statistic ---------------------------- */

/* VMAF's gain limit and NEG's: more are calculated in turn */
#define MAX_LIMITS 2

/* A row's sums: 16 x 32 bits, flat_dis 8 x 64 bits */
typedef struct {
    __m512i num_log[MAX_LIMITS], den_log, flat_dis, flat_count;
} RowSums;

typedef struct {
    int64_t num_log[MAX_LIMITS], den_log, flat_dis, flat_count;
} Sums;

/*
 * log2_32() of integer_vif.h, for x from 2^17 to 2^31 - 1, without its table. The
 * idea is that of vif_statistic_avx2.c, with other polynomials: the 5 bits after x's
 * first choose one of 32, of degree 2 in z, which is x scaled to between 1 and 2.
 * Rounded, it gives exactly the table's numbers. This holds for the operations below
 * in their order, fused ones included. After any change run checkasm's vif_log2,
 * which tries all 32768 numbers.
 */
static FORCE_INLINE __m512i log2_avx512icl(__m512i x)
{
    static const float c2[32] = {
        -1443.19276f, -1352.02675f, -1258.89438f, -1206.61931f, -1185.93808f, -1082.7372f,
        -1005.81797f, -973.7844f, -921.935865f, -826.267233f, -867.947161f, -797.348827f,
        -741.061994f, -720.375194f, -721.218286f, -675.248169f, -643.558319f, -603.680547f,
        -596.911228f, -555.717913f, -549.385399f, -535.7191f, -495.805211f, -489.754167f,
        -456.991235f, -465.88684f, -453.675168f, -400.657409f, -417.48096f, -431.939152f,
        -387.730821f, -376.738811f,
    };
    static const float c1[32] = {
        5840.70451f, 5653.38723f, 5455.26473f, 5340.69091f, 5295.69173f, 5059.13981f,
        4875.76131f, 4797.59304f, 4668.31318f, 4422.03327f, 4530.3596f, 4341.25387f,
        4185.70318f, 4126.4746f, 4129.4504f, 3995.23207f, 3900.30851f, 3777.82892f,
        3756.28905f, 3624.63944f, 3603.59691f, 3558.6896f, 3423.59701f, 3402.25965f,
        3287.16701f, 3318.62385f, 3275.33757f, 3078.84335f, 3141.47797f, 3197.4757f,
        3027.45734f, 2984.06049f,
    };
    static const float c0[32] = {
        -4397.50937f, -4301.28797f, -4195.91858f, -4133.14394f, -4108.70019f, -3973.14376f,
        -3863.83901f, -3816.148f, -3735.55805f, -3577.0602f, -3647.46192f, -3520.82228f,
        -3413.34701f, -3370.96402f, -3373.50409f, -3275.53529f, -3204.45229f, -3110.40546f,
        -3093.28045f, -2988.09313f, -2970.6218f, -2933.73407f, -2819.42189f, -2800.62113f,
        -2699.53798f, -2727.35043f, -2689.01665f, -2506.95479f, -2565.25348f, -2619.46465f,
        -2455.99863f, -2413.16646f,
    };
#define OF_SEGMENT(c) _mm512_permutex2var_ps(_mm512_loadu_ps(c), segment, _mm512_loadu_ps((c) + 16))

    const __m512i zeros = _mm512_lzcnt_epi32(x);
    const __m512i shifted = _mm512_sllv_epi32(x, zeros);       /* the first 1 is bit 31 */
    const __m512i segment = _mm512_srli_epi32(shifted, 26);    /* vpermi2ps takes the lower 5 bits */
    /* z: the 15 bits after the first 1, all that log2_32 looks at, with the exponent of 1.0 */
    const __m512i fifteen_bits = _mm512_and_si512(_mm512_srli_epi32(shifted, 8), _mm512_set1_epi32(0x7fff00));
    const __m512 z = _mm512_castsi512_ps(_mm512_or_si512(fifteen_bits, _mm512_castps_si512(_mm512_set1_ps(1.0f))));

    const __m512 fraction = _mm512_fmadd_ps(_mm512_fmadd_ps(OF_SEGMENT(c2), z, OF_SEGMENT(c1)), z, OF_SEGMENT(c0));
#undef OF_SEGMENT
    const __m512i whole = _mm512_slli_epi32(_mm512_sub_epi32(_mm512_set1_epi32(31), zeros), 11);  /* 2048 * log2 */
    return _mm512_add_epi32(whole, _mm512_cvtps_epi32(fraction));
}

void vif_log2_avx512icl(uint32_t *dst, const uint32_t *x, unsigned n)
{
    for (unsigned i = 0; i < n; i += 16)
        _mm512_storeu_si512(dst + i, log2_avx512icl(_mm512_loadu_si512(x + i)));
}

static FORCE_INLINE __m512i truncate(__m512d lo, __m512d hi)
{
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvttpd_epi32(lo)), _mm512_cvttpd_epi32(hi), 1);
}

static FORCE_INLINE __m512d low_to_double(__m512i x)
{
    return _mm512_cvtepi32_pd(_mm512_castsi512_si256(x));
}

static FORCE_INLINE __m512d high_to_double(__m512i x)
{
    return _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(x, 1));
}

/* g * g * sigma1_sq, g limited */
static FORCE_INLINE __m512d gain_term(__m512d g, __m512d sigma1_sq, double gain_limit)
{
    g = _mm512_min_pd(g, _mm512_set1_pd(gain_limit));
    return _mm512_mul_pd(_mm512_mul_pd(g, g), sigma1_sq);
}

/*
 * Adds 16 pixels, those of `inside`, to the sums; the comments in vif_statistic_8
 * explain the formulas, those in vif_statistic_avx2.c why the logarithms are all of
 * numbers below 2^31
 */
static FORCE_INLINE void add_pixels(RowSums *sums, const double *gain_limits, int n_limits, __mmask16 inside,
                                    __m512i sigma1_sq, __m512i sigma2_sq, __m512i sigma12)
{
    const __m512i zero = _mm512_setzero_si512(), sigma_nsq = _mm512_set1_epi32(65536 << 1);
    sigma2_sq = _mm512_max_epi32(sigma2_sq, zero);

    const __mmask16 flat = _mm512_mask_cmplt_epi32_mask(inside, sigma1_sq, sigma_nsq);
    const __m512i flat_dis = _mm512_maskz_mov_epi32(flat, sigma2_sq);
    sums->flat_count = _mm512_mask_add_epi32(sums->flat_count, flat, sums->flat_count, _mm512_set1_epi32(1));
    sums->flat_dis = _mm512_add_epi64(sums->flat_dis, _mm512_and_si512(flat_dis, _mm512_set1_epi64(0xffffffff)));
    sums->flat_dis = _mm512_add_epi64(sums->flat_dis, _mm512_srli_epi64(flat_dis, 32));
    const __mmask16 textured = inside & ~flat;
    if (!textured) return;

    sigma1_sq = _mm512_maskz_mov_epi32(textured, sigma1_sq);  /* 0 elsewhere: den is 0 there */
    const __m512i den = _mm512_sub_epi32(log2_avx512icl(_mm512_add_epi32(sigma_nsq, sigma1_sq)), _mm512_set1_epi32(2048 * 17));
    sums->den_log = _mm512_add_epi32(sums->den_log, den);

    const __mmask16 related = textured & _mm512_cmpgt_epi32_mask(sigma12, zero) & _mm512_cmpgt_epi32_mask(sigma2_sq, zero);
    const __m512d eps = _mm512_set1_pd(65536 * 1.0e-10);
    const __m512d s1_lo = low_to_double(sigma1_sq), s1_hi = high_to_double(sigma1_sq);
    const __m512d s12_lo = low_to_double(sigma12), s12_hi = high_to_double(sigma12);
    const __m512d g_lo = _mm512_div_pd(s12_lo, _mm512_add_pd(s1_lo, eps));
    const __m512d g_hi = _mm512_div_pd(s12_hi, _mm512_add_pd(s1_hi, eps));
    const __m512i sv_sq = truncate(_mm512_sub_pd(low_to_double(sigma2_sq), _mm512_mul_pd(g_lo, s12_lo)),
                                   _mm512_sub_pd(high_to_double(sigma2_sq), _mm512_mul_pd(g_hi, s12_hi)));

    /* Other pixels get the logarithm of sigma_nsq, twice: numbers it can take */
    const __m512i noise = _mm512_mask_add_epi32(sigma_nsq, related, sigma_nsq, _mm512_max_epi32(sv_sq, zero));
    const __m512i log_noise = log2_avx512icl(noise);
    for (int l = 0; l < n_limits; l++) {
        const __m512i gain = truncate(gain_term(g_lo, s1_lo, gain_limits[l]), gain_term(g_hi, s1_hi, gain_limits[l]));
        const __m512i log_total = log2_avx512icl(_mm512_mask_add_epi32(noise, related, noise, gain));
        sums->num_log[l] = _mm512_add_epi32(sums->num_log[l], _mm512_sub_epi32(log_total, log_noise));
    }
}

static FORCE_INLINE int64_t sum_epi32(__m512i x)
{
    const __m512i lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(x));
    const __m512i hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(x, 1));
    return _mm512_reduce_add_epi64(_mm512_add_epi64(lo, hi));
}

/* A row, filtered down and padded, is filtered across and added up */
static FORCE_INLINE void add_row(Sums *sums, const Rows *rows, const double *gain_limits, int n_limits, unsigned w,
                                 const TapPairs *taps, int n_taps)
{
    const __m512i zero = _mm512_setzero_si512();
    RowSums row = { { zero, zero }, zero, zero, zero };

    /* Columns j, j + 2, ... j + 30: from an even j, then from the odd one after it */
    for (unsigned j = 0; j < w; j += j & 1 ? 31 : 1) {
        const unsigned left = (w - j + 1) / 2;
        const __mmask16 inside = left < 16 ? (1 << left) - 1 : 0xffff;
        const Filtered x = filter_across(rows, j, taps, n_taps);
        add_pixels(&row, gain_limits, n_limits, inside,
                   _mm512_sub_epi32(x.ref, multiply_high_rounded(x.mu1, x.mu1)),
                   _mm512_sub_epi32(x.dis, multiply_high_rounded(x.mu2, x.mu2)),
                   _mm512_sub_epi32(x.ref_dis, multiply_high_rounded(x.mu1, x.mu2)));
    }
    for (int l = 0; l < n_limits; l++) sums->num_log[l] += sum_epi32(row.num_log[l]);
    sums->den_log += sum_epi32(row.den_log);
    sums->flat_dis += _mm512_reduce_add_epi64(row.flat_dis);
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
        for (unsigned j = 0; j < w; j += 32) filter_down_8(&s->buf, &rows, i, j);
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
        for (unsigned j = 0; j < w; j += 32) filter_down_16(&s->buf, &rows, i, j, &down, n_taps, shift, shift_sq);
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

void vif_statistic_8_avx512icl(struct VifPublicState *s, float *num, float *den, unsigned w, unsigned h)
{
    statistic_8(s, &s->vif_enhn_gain_limit, 1, num, den, w, h);
}

void vif_statistic_16_avx512icl(struct VifPublicState *s, float *num, float *den, unsigned w, unsigned h, int bpc, int scale)
{
    statistic_16(s, &s->vif_enhn_gain_limit, 1, num, den, w, h, bpc, scale);
}

void vif_statistic_8_two_limits_avx512icl(struct VifPublicState *s, const double gain_limits[2], float num[2], float *den,
                                          unsigned w, unsigned h)
{
    statistic_8(s, gain_limits, 2, num, den, w, h);
}

void vif_statistic_16_two_limits_avx512icl(struct VifPublicState *s, const double gain_limits[2], float num[2], float *den,
                                           unsigned w, unsigned h, int bpc, int scale)
{
    statistic_16(s, gain_limits, 2, num, den, w, h, bpc, scale);
}
