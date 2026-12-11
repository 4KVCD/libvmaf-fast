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
 * libvmaf-fast: XPSNR's sums over a strip of blocks with AVX-512: squared errors,
 * spatial activity (a highpass filter) and temporal activity (the change since
 * the pictures before). What is won over xpsnr_any_avx2.c, whose head explains
 * why a strip is read row by row:
 * - Loads at a row's ends have a mask of the samples that count, so nothing is
 *   read past a row, and no samples have to be copied there.
 * - vpdpwssd multiplies 16-bit lanes and adds the products to 32-bit sums at once.
 * - A row's sums are made in one loop and added up together.
 *
 * Samples have at most 12 bits. `bytes`, 1 or 2 a sample, is a constant in every
 * call below: all is inlined into one function for each.
 */

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "feature/common/macros.h"
#include "xpsnr_avx512icl.h"

#define MIN(x, y) (((x) < (y)) ? (x) : (y))

/* The mask of a whole vector. Where it is a constant in a call below, load() has
 * no mask: a masked load takes a step more. */
#define ALL_LANES 0xFFFFFFFFu

/* The lanes first .. end - 1 of a vector of 32, of those there are */
static FORCE_INLINE __mmask32 lanes_between(int first, int end)
{
    const uint32_t below_end = end >= 32 ? ALL_LANES : end > 0 ? (1u << end) - 1 : 0;
    const uint32_t below_first = first > 0 ? (1u << first) - 1 : 0;
    return below_end & ~below_first;
}

/* The samples x .. x + 31 of a row in 16-bit lanes; those not in `lanes` are 0
 * and not read */
static FORCE_INLINE __m512i load(const void *row, ptrdiff_t x, __mmask32 lanes, int bytes)
{
    const uint8_t *const at = (const uint8_t *)row + x * bytes;
    if (bytes == 1)
        return _mm512_cvtepu8_epi16(lanes == ALL_LANES ? _mm256_loadu_si256((const __m256i *)at)
                                                       : _mm256_maskz_loadu_epi8(lanes, at));
    return lanes == ALL_LANES ? _mm512_loadu_si512(at) : _mm512_maskz_loadu_epi16(lanes, at);
}

static FORCE_INLINE const void *next_row(const void *row, ptrdiff_t rows_of_stride, int bytes)
{
    return (const uint8_t *)row + rows_of_stride * bytes;
}

/* sum + v * v, pairs of 16-bit lanes in 32-bit ones */
static FORCE_INLINE __m512i add_squares(__m512i sum, __m512i v)
{
    return _mm512_dpwssd_epi32(sum, v, v);
}

/* A block's row or pair of rows in each picture */
typedef struct Rows {
    const void *org, *rec, *m1, *m2;
    ptrdiff_t so, sr, s1, s2;
    int second_order;
} Rows;

/* A block's sums */
typedef struct Sums {
    uint64_t *sse, *sa, *ta;
} Sums;

/* The 32-bit lanes of a, b, c and d, each vector's added up */
static FORCE_INLINE __m128i add_lanes(__m512i a, __m512i b, __m512i c, __m512i d)
{
    const __m512i ab = _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));
    const __m512i cd = _mm512_add_epi32(_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));
    const __m512i abcd = _mm512_add_epi32(_mm512_unpacklo_epi64(ab, cd), _mm512_unpackhi_epi64(ab, cd));
    const __m256i half = _mm256_add_epi32(_mm512_castsi512_si256(abcd), _mm512_extracti64x4_epi64(abcd, 1));
    return _mm_add_epi32(_mm256_castsi256_si128(half), _mm256_extracti128_si256(half, 1));
}

/* Adds a row's sums to its block's, the squared errors as two sums of 32 bits:
 * FFmpeg sums a row's in so many */
static FORCE_INLINE void add_to_block(Sums to, __m512i sse0, __m512i sse1, __m512i sa, __m512i ta)
{
    uint32_t row[4];
    _mm_storeu_si128((__m128i *)row, add_lanes(sse0, sse1, sa, ta));
    *to.sse += (uint64_t)row[0] + row[1];
    *to.sa += row[2];
    *to.ta += row[3];
}

/* The change since the picture before, or the change of that change */
static FORCE_INLINE __m512i change(__m512i m0, __m512i m1, __m512i m2, int second_order)
{
    const __m512i d = _mm512_sub_epi16(m0, m1);
    return second_order ? _mm512_sub_epi16(d, _mm512_sub_epi16(m1, m2)) : d;
}

/* ---- b_val 1: every sample ---- */

/* |12 centre - 2 (its 4 neighbours) - (the 4 diagonal ones)| of the samples
 * x .. x + 31 in `lanes`, the others 0: the difference of two numbers of at most
 * 12 * 4095, which fit 16 bits without a sign, as one of the two saturating
 * differences does (the other one is 0) */
static FORCE_INLINE __m512i highpass(const void *row, ptrdiff_t stride, ptrdiff_t x, __mmask32 lanes, int bytes)
{
#define AT(dx, dy) load(row, x + (dy) * stride + (dx), lanes, bytes)
    const __m512i centre = _mm512_mullo_epi16(AT(0, 0), _mm512_set1_epi16(12));
    const __m512i sides = _mm512_add_epi16(_mm512_add_epi16(AT(-1, 0), AT(1, 0)),
                                           _mm512_add_epi16(AT(0, -1), AT(0, 1)));
    const __m512i corners = _mm512_add_epi16(_mm512_add_epi16(AT(-1, -1), AT(1, -1)),
                                             _mm512_add_epi16(AT(-1, 1), AT(1, 1)));
#undef AT
    const __m512i around = _mm512_add_epi16(_mm512_add_epi16(sides, sides), corners);
    return _mm512_or_si512(_mm512_subs_epu16(centre, around), _mm512_subs_epu16(around, centre));
}

/* sum + v, pairs of 16-bit lanes without a sign in 32-bit ones */
static FORCE_INLINE __m512i add_unsigned(__m512i sum, __m512i v)
{
    const __m512i even = _mm512_and_si512(v, _mm512_set1_epi32(0xFFFF));
    return _mm512_add_epi32(_mm512_add_epi32(sum, even), _mm512_srli_epi32(v, 16));
}

/* Adds the squared errors and changes of the samples from x on */
static FORCE_INLINE void add_errors(__m512i *sse, __m512i *ta, const Rows *r, ptrdiff_t x, __mmask32 lanes, int bytes)
{
    const __m512i org = load(r->org, x, lanes, bytes), m1 = load(r->m1, x, lanes, bytes);
    const __m512i m2 = r->second_order ? load(r->m2, x, lanes, bytes) : m1;
    const __m512i t = _mm512_abs_epi16(change(org, m1, m2, r->second_order));
    *sse = add_squares(*sse, _mm512_sub_epi16(org, load(r->rec, x, lanes, bytes)));
    *ta = _mm512_dpwssd_epi32(*ta, t, _mm512_set1_epi16(1));
}

/* The columns x0 .. x0 + width - 1 of a row; the highpass is taken at first ..
 * end - 1 of them */
static FORCE_INLINE void add_row(Sums to, const Rows *r, ptrdiff_t x0, int width, int first, int end, int bytes)
{
    __m512i sse = _mm512_setzero_si512(), sa = sse, ta = sse;
    int x = 0;
    for (; x + 32 <= width; x += 32)
        add_errors(&sse, &ta, r, x0 + x, ALL_LANES, bytes);
    if (x < width)
        add_errors(&sse, &ta, r, x0 + x, lanes_between(0, width - x), bytes);
    for (x = 0; x < end; x += 32) {
        const __mmask32 lanes = lanes_between(first - x, end - x);
        sa = add_unsigned(sa, lanes == ALL_LANES ? highpass(r->org, r->so, x0 + x, ALL_LANES, bytes)
                                                 : highpass(r->org, r->so, x0 + x, lanes, bytes));
    }
    add_to_block(to, sse, _mm512_setzero_si512(), sa, ta);
}

/* ---- b_val 2: squares of 2x2 samples ---- */

/* The highpass at the square from (x, y) is the sum of 6x6 samples, columns
 * x-2 .. x+3 and rows y-2 .. y+3, with the weights
 *
 *      0 -1 -1 -1 -1  0      c
 *     -1 -2 -3 -3 -2 -1      b
 *     -1 -3 12 12 -3 -1      a
 *     -1 -3 12 12 -3 -1      a
 *     -1 -2 -3 -3 -2 -1      b
 *      0 -1 -1 -1 -1  0      c
 *
 * Rows of the same weights are added first. Their columns come in pairs: each is
 * on the left of one filter, in the middle of the next and on the right of the
 * one after, and has all three weighted sums made of it once. */
typedef struct Parts {
    __m512i left, middle, right;
} Parts;

/* a, b and c's pairs of 16-bit lanes times the two weights after each, added up
 * in 32-bit lanes */
#define PAIR(first, second) _mm512_set1_epi32((int)((uint32_t)(uint16_t)(second) << 16 | (uint16_t)(first)))
#define WEIGH(a, a0, a1, b, b0, b1, c, c0, c1) \
    _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(_mm512_madd_epi16(a, PAIR(a0, a1)), b, PAIR(b0, b1)), c, PAIR(c0, c1))

/* The parts of the 16 pairs of columns from x on of the rows around `row`,
 * reading the columns in `lanes` */
static FORCE_INLINE Parts weigh_lanes(const void *row, ptrdiff_t stride, ptrdiff_t x, __mmask32 lanes, int bytes)
{
#define ROWS(dy0, dy1) _mm512_add_epi16(load(row, x + (dy0) * stride, lanes, bytes), \
                                        load(row, x + (dy1) * stride, lanes, bytes))
    const __m512i a = ROWS(0, 1), b = ROWS(-1, 2), c = ROWS(-2, 3);
#undef ROWS
    Parts p;
    p.left = WEIGH(a, -1, -3, b, -1, -2, c, 0, -1);
    p.middle = WEIGH(a, 12, 12, b, -3, -3, c, -1, -1);
    p.right = WEIGH(a, -3, -1, b, -2, -1, c, -1, 0);
    return p;
}

/* The same for a row that ends before column `readable` */
static FORCE_INLINE Parts weigh_pairs(const void *row, ptrdiff_t stride, int x, int readable, int bytes)
{
    if (x + 32 <= readable)
        return weigh_lanes(row, stride, x, ALL_LANES, bytes);
    return weigh_lanes(row, stride, x, lanes_between(0, readable - x), bytes);
}

/* The sum of |highpass| of the squares at columns first, first + 2 ... below
 * end; readable: the row's length from column 0 on */
static FORCE_INLINE __m512i sum_highpass_2x2(const void *row, ptrdiff_t stride, int first, int end, int readable, int bytes)
{
    __m512i sum = _mm512_setzero_si512();
    Parts p = weigh_pairs(row, stride, first - 2, readable, bytes);
    for (int x = first; x < end; x += 32) {
        const Parts next = weigh_pairs(row, stride, x + 30, readable, bytes);
        /* lane k is column x + 2k's: the pair on its left is lane k of p, as p
         * starts at x - 2, the middle one lane k + 1, the right one k + 2 */
        const __m512i middle = _mm512_alignr_epi32(next.middle, p.middle, 1);
        const __m512i right = _mm512_alignr_epi32(next.right, p.right, 2);
        const __m512i f = _mm512_add_epi32(_mm512_add_epi32(p.left, middle), right);
        const __mmask16 squares = (__mmask16)lanes_between(0, (end - x + 1) / 2);
        sum = _mm512_mask_add_epi32(sum, squares, sum, _mm512_abs_epi32(f));
        p = next;
    }
    return sum;
}

/* Adds the squared errors of each row and the squares' changes of the samples
 * from column x on */
static FORCE_INLINE void add_errors_2x2(__m512i *sse0, __m512i *sse1, __m512i *ta, const Rows *r, ptrdiff_t x,
                                        __mmask32 lanes, int bytes)
{
#define ROW(picture, stride, y) load(r->picture, x + (y) * r->stride, lanes, bytes)
    const __m512i org0 = ROW(org, so, 0), org1 = ROW(org, so, 1);
    *sse0 = add_squares(*sse0, _mm512_sub_epi16(org0, ROW(rec, sr, 0)));
    *sse1 = add_squares(*sse1, _mm512_sub_epi16(org1, ROW(rec, sr, 1)));
    const __m512i m1 = _mm512_add_epi16(ROW(m1, s1, 0), ROW(m1, s1, 1));
    const __m512i m2 = r->second_order ? _mm512_add_epi16(ROW(m2, s2, 0), ROW(m2, s2, 1)) : m1;
#undef ROW
    /* of each column of the squares, at most 4 * 4095 */
    const __m512i t = change(_mm512_add_epi16(org0, org1), m1, m2, r->second_order);
    *ta = _mm512_add_epi32(*ta, _mm512_abs_epi32(_mm512_madd_epi16(t, _mm512_set1_epi16(1))));
}

/* The columns x0 .. x0 + width - 1 of a pair of rows; the highpass is taken from
 * column `first` to end - 1 of them */
static FORCE_INLINE void add_row_pair(Sums to, const Rows *r, ptrdiff_t x0, int width, int first, int end, int readable,
                                      int bytes)
{
    __m512i sse0 = _mm512_setzero_si512(), sse1 = sse0, sa = sse0, ta = sse0;
    int x = 0;
    for (; x + 32 <= width; x += 32)
        add_errors_2x2(&sse0, &sse1, &ta, r, x0 + x, ALL_LANES, bytes);
    if (x < width)
        add_errors_2x2(&sse0, &sse1, &ta, r, x0 + x, lanes_between(0, width - x), bytes);
    if (first < end)
        sa = sum_highpass_2x2((const uint8_t *)r->org + x0 * bytes, r->so, first, end, readable, bytes);
    add_to_block(to, sse0, sse1, sa, ta);
}

/* ---- a strip ---- */

static FORCE_INLINE void sum_strip(const XpsnrStrip *st, uint64_t *sse, uint64_t *sa, uint64_t *ta, int b_val, int bytes)
{
    const int w = st->w, b = st->b, blocks = (w + b - 1) / b;
    memset(sse, 0, sizeof(*sse) * blocks);
    memset(sa, 0, sizeof(*sa) * blocks);
    memset(ta, 0, sizeof(*ta) * blocks);
    Rows r = { st->org, st->rec, st->m1, st->m2, st->so, st->sr, st->s1, st->s2, st->second_order };
    for (int y = 0; y < st->height; y += b_val) {
        for (int i = 0, x0 = 0; i < blocks; i++, x0 += b) {
            const Sums to = { &sse[i], &sa[i], &ta[i] };
            const int width = MIN(b, w - x0);
            /* the highpass stays b_val samples off the picture's edges */
            const int first = x0 > 0 ? 0 : b_val;
            int end = x0 + width < w ? width : width - b_val;
            if (y < st->y_act || y >= st->h_act)
                end = 0;
            if (b_val == 1) {
                add_row(to, &r, x0, width, first, end, bytes);
            } else {
                if (end <= 12)  /* FFmpeg drops a narrower block's sum */
                    end = 0;
                add_row_pair(to, &r, x0, width, first, end, w - x0, bytes);
            }
        }
        r.org = next_row(r.org, b_val * r.so, bytes);
        r.rec = next_row(r.rec, b_val * r.sr, bytes);
        r.m1 = next_row(r.m1, b_val * r.s1, bytes);
        r.m2 = next_row(r.m2, b_val * r.s2, bytes);
    }
}

void xpsnr_strip_avx512icl_8(const XpsnrStrip *st, uint64_t *sse, uint64_t *sa, uint64_t *ta)
{
    if (st->b_val == 1)
        sum_strip(st, sse, sa, ta, 1, 1);
    else
        sum_strip(st, sse, sa, ta, 2, 1);
}

void xpsnr_strip_avx512icl_16(const XpsnrStrip *st, uint64_t *sse, uint64_t *sa, uint64_t *ta)
{
    if (st->b_val == 1)
        sum_strip(st, sse, sa, ta, 1, 2);
    else
        sum_strip(st, sse, sa, ta, 2, 2);
}
