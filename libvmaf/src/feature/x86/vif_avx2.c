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
 * VIF's downsampling, equal to subsample_rd_8 and subsample_rd_16 (integer_vif.c)
 * to the last bit. Both pictures are filtered with 9, 5 or 3 taps, down and then
 * across, and every second row and column is kept: the others are not worked out.
 *
 * Every multiplication is a vpmaddwd: two taps of 16 bits at once, added up in 32.
 * Samples are made signed for it by taking 32768 off them. The taps add up to
 * 65536, so a sum is then 32768 * 65536 = 2^31 too low, which is put right in it.
 */

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "feature/common/macros.h"
#include "feature/integer_vif.h"
#include "vif_avx2.h"

#define MAX_TAPS 9
#define MAX_PAIRS ((MAX_TAPS + 1) / 2)

void pad_top_and_bottom(VifBuffer buf, unsigned h, int fwidth);  /* integer_vif.c */

/* 16 samples of 1 or 2 bytes, less 32768 */
static FORCE_INLINE __m256i load_centred(const uint8_t *src, int bytes)
{
    const __m256i x = bytes == 1 ? _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) src))
                                 : _mm256_loadu_si256((const __m256i *) src);
    return _mm256_xor_si256(x, _mm256_set1_epi16(INT16_MIN));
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
    const __m256i sign = _mm256_set1_epi16(INT16_MIN);
    const __m256i undo_and_round = _mm256_set1_epi32(INT32_MIN + (1 << (shift - 1)));
    const __m128i count = _mm_cvtsi32_si128(shift);
    const __m256i low_half = _mm256_set1_epi32(0xffff);
    __m256i f[MAX_PAIRS];
    for (int t = 0; t <= half; t++) f[t] = _mm256_set1_epi16(t < half ? taps[t] : taps[t] / 2);

    for (unsigned j = 0; j < w; j += 16) {
        __m256i lo = undo_and_round, hi = undo_and_round;
        for (int t = 0; t <= half; t++) {
            const uint8_t *at = src + (ptrdiff_t) j * bytes;
            const __m256i above = load_centred(at - (half - t) * stride, bytes);
            const __m256i below = load_centred(at + (half - t) * stride, bytes);
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(above, below), f[t]));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(above, below), f[t]));
        }
        /* More than 16 bits come only from samples above the picture's bit depth: cut, as in C */
        lo = _mm256_and_si256(_mm256_srl_epi32(lo, count), low_half);
        hi = _mm256_and_si256(_mm256_srl_epi32(hi, count), low_half);
        const __m256i x = _mm256_packus_epi32(lo, hi);
        _mm256_storeu_si256((__m256i *) (dst + j), _mm256_xor_si256(x, sign));
    }
}

/* Two neighbouring taps in each element */
static FORCE_INLINE void pair_up_taps(__m256i f[MAX_PAIRS], const uint16_t *taps, int n_taps)
{
    if (n_taps == 3) {  /* the middle one in halves: in both pairs */
        f[0] = _mm256_set1_epi32(taps[0] | (taps[1] / 2) << 16);
        f[1] = _mm256_set1_epi32((taps[1] / 2) | taps[2] << 16);
        return;
    }
    for (int k = 0; k < (n_taps + 1) / 2; k++)  /* the table has a 0 after the last tap */
        f[k] = _mm256_set1_epi32(taps[2 * k] | taps[2 * k + 1] << 16);
}

/*
 * (sum(taps * x) + 32768) >> 16 of 8 columns, every second one from `row` on. Each
 * element covers two numbers of a row: those of two neighbouring taps.
 */
static FORCE_INLINE __m256i filter_across(const int16_t *row, const __m256i *f, int n_taps)
{
    const int16_t *src = row - n_taps / 2;
    __m256i sum = _mm256_set1_epi32(INT32_MIN + 32768);
    for (int k = 0; k < (n_taps + 1) / 2; k++) {
        const int first = n_taps == 3 ? k : 2 * k;
        const __m256i x = _mm256_loadu_si256((const __m256i *) (src + first));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(x, f[k]));
    }
    return _mm256_srli_epi32(sum, 16);
}

/* One picture, of `bytes` per sample, into the top left quarter of `out` */
static FORCE_INLINE void subsample_picture(uint16_t *out, ptrdiff_t out_stride, int16_t *row, const uint8_t *src, ptrdiff_t stride,
                                           int bytes, unsigned w, unsigned h, const uint16_t *taps, int n_taps, int shift)
{
    const int half = n_taps / 2;
    __m256i f[MAX_PAIRS];
    pair_up_taps(f, taps, n_taps);

    for (unsigned i = 0; i < h / 2; i++) {
        filter_down(row, src + 2 * (ptrdiff_t) i * stride, stride, bytes, w, taps, n_taps, shift);
        for (int k = 1; k <= half; k++) {  /* the columns before the first and after the last one: mirrored */
            row[-k] = row[k];
            row[(int) w - 1 + k] = row[(int) w - 1 - k];
        }
        for (unsigned j = 0; j < w; j += 32) {
            const __m256i x = _mm256_packus_epi32(filter_across(row + j, f, n_taps), filter_across(row + j + 16, f, n_taps));
            _mm256_storeu_si256((__m256i *) (out + i * out_stride + j / 2), _mm256_permute4x64_epi64(x, _MM_SHUFFLE(3, 1, 2, 0)));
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

void vif_subsample_rd_8_avx2(VifBuffer buf, unsigned w, unsigned h)
{
    subsample(buf, w, h, 0, 1, 9, 8);
}

void vif_subsample_rd_16_avx2(VifBuffer buf, unsigned w, unsigned h, int scale, int bpc)
{
    switch (scale) {
    case 0: subsample(buf, w, h, 0, 2, 9, bpc); break;
    case 1: subsample(buf, w, h, 1, 2, 5, 16); break;
    default: subsample(buf, w, h, 2, 2, 3, 16); break;
    }
}
