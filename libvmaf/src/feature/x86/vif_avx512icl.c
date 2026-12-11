/**
 *
 *  Copyright 2016-2020 Netflix, Inc.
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
 * VIF's downsampling: vif_avx2.c, whose head explains the arithmetic, in vectors of
 * 512 bits. vpdpwssd does vpmaddwd and the addition to a sum at once.
 */

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "feature/common/macros.h"
#include "feature/integer_vif.h"
#include "vif_avx512icl.h"

#define MAX_TAPS 9
#define MAX_PAIRS ((MAX_TAPS + 1) / 2)

void pad_top_and_bottom(VifBuffer buf, unsigned h, int fwidth);  /* integer_vif.c */

/* 32 samples of 1 or 2 bytes, less 32768 */
static FORCE_INLINE __m512i load_centred(const uint8_t *src, int bytes)
{
    const __m512i x = bytes == 1 ? _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *) src))
                                 : _mm512_loadu_si512(src);
    return _mm512_xor_si512(x, _mm512_set1_epi16(INT16_MIN));
}

/*
 * The row at `src` filtered down: (sum(taps * x) + round) >> shift, less 32768.
 * The rows as far above and below have the same tap. The middle one counts as two
 * rows with half its tap: the whole is too much for 16 signed bits in a filter
 * with 3 taps. All middle taps are even.
 */
static FORCE_INLINE void filter_down(int16_t *dst, const uint8_t *src, ptrdiff_t stride, int bytes, unsigned w,
                                     const uint16_t *taps, int n_taps, int shift)
{
    const int half = n_taps / 2;
    const __m512i sign = _mm512_set1_epi16(INT16_MIN);
    const __m512i undo_and_round = _mm512_set1_epi32(INT32_MIN + (1 << (shift - 1)));
    const __m128i count = _mm_cvtsi32_si128(shift);
    const __m512i low_half = _mm512_set1_epi32(0xffff);
    __m512i f[MAX_PAIRS];
    for (int t = 0; t <= half; t++) f[t] = _mm512_set1_epi16(t < half ? taps[t] : taps[t] / 2);

    for (unsigned j = 0; j < w; j += 32) {
        __m512i lo = undo_and_round, hi = undo_and_round;
        for (int t = 0; t <= half; t++) {
            const uint8_t *at = src + (ptrdiff_t) j * bytes;
            const __m512i above = load_centred(at - (half - t) * stride, bytes);
            const __m512i below = load_centred(at + (half - t) * stride, bytes);
            lo = _mm512_dpwssd_epi32(lo, _mm512_unpacklo_epi16(above, below), f[t]);
            hi = _mm512_dpwssd_epi32(hi, _mm512_unpackhi_epi16(above, below), f[t]);
        }
        /* More than 16 bits come only from samples above the picture's bit depth: cut, as in C */
        lo = _mm512_and_si512(_mm512_srl_epi32(lo, count), low_half);
        hi = _mm512_and_si512(_mm512_srl_epi32(hi, count), low_half);
        const __m512i x = _mm512_packus_epi32(lo, hi);
        _mm512_storeu_si512(dst + j, _mm512_xor_si512(x, sign));
    }
}

/* Two neighbouring taps in each element */
static FORCE_INLINE void pair_up_taps(__m512i f[MAX_PAIRS], const uint16_t *taps, int n_taps)
{
    if (n_taps == 3) {  /* the middle one in halves: in both pairs */
        f[0] = _mm512_set1_epi32(taps[0] | (taps[1] / 2) << 16);
        f[1] = _mm512_set1_epi32((taps[1] / 2) | taps[2] << 16);
        return;
    }
    for (int k = 0; k < (n_taps + 1) / 2; k++)  /* the table has a 0 after the last tap */
        f[k] = _mm512_set1_epi32(taps[2 * k] | taps[2 * k + 1] << 16);
}

/*
 * (sum(taps * x) + 32768) >> 16 of 16 columns, every second one from `row` on. Each
 * element covers two numbers of a row: those of two neighbouring taps.
 */
static FORCE_INLINE __m512i filter_across(const int16_t *row, const __m512i *f, int n_taps)
{
    const int16_t *src = row - n_taps / 2;
    __m512i sum = _mm512_set1_epi32(INT32_MIN + 32768);
    for (int k = 0; k < (n_taps + 1) / 2; k++) {
        const int first = n_taps == 3 ? k : 2 * k;
        const __m512i x = _mm512_loadu_si512(src + first);
        sum = _mm512_dpwssd_epi32(sum, x, f[k]);
    }
    return _mm512_srli_epi32(sum, 16);
}

/* One picture, of `bytes` per sample, into the top left quarter of `out` */
static FORCE_INLINE void subsample_picture(uint16_t *out, ptrdiff_t out_stride, int16_t *row, const uint8_t *src, ptrdiff_t stride,
                                           int bytes, unsigned w, unsigned h, const uint16_t *taps, int n_taps, int shift)
{
    const int half = n_taps / 2;
    const __m512i in_order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);  /* vpackusdw's quarters */
    __m512i f[MAX_PAIRS];
    pair_up_taps(f, taps, n_taps);

    for (unsigned i = 0; i < h / 2; i++) {
        filter_down(row, src + 2 * (ptrdiff_t) i * stride, stride, bytes, w, taps, n_taps, shift);
        for (int k = 1; k <= half; k++) {  /* the columns before the first and after the last one: mirrored */
            row[-k] = row[k];
            row[(int) w - 1 + k] = row[(int) w - 1 - k];
        }
        for (unsigned j = 0; j < w; j += 64) {  /* 16 columns alone: the store reaches into the next row, written later */
            const __m512i x = _mm512_packus_epi32(filter_across(row + j, f, n_taps), filter_across(row + j + 32, f, n_taps));
            _mm512_storeu_si512(out + i * out_stride + j / 2, _mm512_permutexvar_epi64(in_order, x));
        }
    }
}

/* n_taps and bytes are constants where this is called: the loops over the taps unroll */
static FORCE_INLINE void subsample(VifBuffer buf, unsigned w, unsigned h, int scale, int bytes, int n_taps, int shift)
{
    const uint16_t *taps = vif_filter1d_table[scale + 1];
    const ptrdiff_t out_stride = buf.stride_16 / (ptrdiff_t) sizeof(uint16_t);
    subsample_picture(buf.mu1, out_stride, (int16_t *) buf.tmp.ref_convol, buf.ref, buf.stride, bytes, w, h, taps, n_taps, shift);
    subsample_picture(buf.mu2, out_stride, (int16_t *) buf.tmp.ref_convol, buf.dis, buf.stride, bytes, w, h, taps, n_taps, shift);

    for (unsigned i = 0; i < h / 2; i++) {
        memcpy((char *) buf.ref + i * buf.stride, buf.mu1 + i * out_stride, w / 2 * sizeof(uint16_t));
        memcpy((char *) buf.dis + i * buf.stride, buf.mu2 + i * out_stride, w / 2 * sizeof(uint16_t));
    }
    pad_top_and_bottom(buf, h / 2, vif_filter1d_width[scale]);
}

void vif_subsample_rd_8_avx512icl(VifBuffer buf, unsigned w, unsigned h)
{
    subsample(buf, w, h, 0, 1, 9, 8);
}

void vif_subsample_rd_16_avx512icl(VifBuffer buf, unsigned w, unsigned h, int scale, int bpc)
{
    switch (scale) {
    case 0: subsample(buf, w, h, 0, 2, 9, bpc); break;
    case 1: subsample(buf, w, h, 1, 2, 5, 16); break;
    default: subsample(buf, w, h, 2, 2, 3, 16); break;
    }
}
