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
 * A row of ADM's contrast masking for the scales after the first, 8 columns at
 * a time: what I4_ADM_CM_THRESH_S_I_J and I4_ADM_CM_ACCUM_ROUND of
 * integer_adm.c do for one, to the last bit: if rfactor is below 2^31, as it is
 * taken as signed here.
 *
 * Products of 64 bits are calculated in the even and the odd columns apart, as
 * vpmuldq takes the even ones.
 */

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#include "feature/common/macros.h"
#include "feature/integer_adm.h"
#include "adm_avx2.h"

static FORCE_INLINE __m256i odd_columns(__m256i x)
{
    return _mm256_srli_epi64(x, 32);
}

/* (x * factor + 2^27) >> 28 */
static FORCE_INLINE __m256i weighted(__m256i x, __m256i factor)
{
    const __m256i round = _mm256_set1_epi64x(1 << 27);
    const __m256i even = _mm256_add_epi64(_mm256_mul_epi32(x, factor), round);
    const __m256i odd = _mm256_add_epi64(_mm256_mul_epi32(odd_columns(x), factor), round);
    return _mm256_blend_epi32(_mm256_srli_epi64(even, 28), _mm256_slli_epi64(odd, 4), 0xAA);
}

/*
 * (|x| * 2^32 / 15 - 2^31) >> 32. Minus: the C code has the 2^31 it adds for
 * rounding in an int32_t, add_bef_shift_flt, where it is negative.
 */
static FORCE_INLINE __m256i fifteenth(__m256i x)
{
    const __m256i round = _mm256_set1_epi64x(-(1ll << 31)), factor = _mm256_set1_epi64x(I4_ONE_BY_15);
    x = _mm256_abs_epi32(x);
    const __m256i even = _mm256_add_epi64(_mm256_mul_epi32(x, factor), round);
    const __m256i odd = _mm256_add_epi64(_mm256_mul_epi32(odd_columns(x), factor), round);
    return _mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0xAA);
}

static FORCE_INLINE __m256i load(const int32_t *src)
{
    return _mm256_loadu_si256((const __m256i *) src);
}

/* A band's part of the threshold: the 8 pixels around, and the one itself / 15 */
static FORCE_INLINE __m256i threshold(const int32_t *around, const int32_t *centre, ptrdiff_t stride)
{
    const int32_t *above = around - stride, *below = around + stride;
    const __m256i top = _mm256_add_epi32(_mm256_add_epi32(load(above - 1), load(above)), load(above + 1));
    const __m256i middle = _mm256_add_epi32(_mm256_add_epi32(load(around - 1), fifteenth(load(centre))), load(around + 1));
    const __m256i bottom = _mm256_add_epi32(_mm256_add_epi32(load(below - 1), load(below)), load(below + 1));
    return _mm256_add_epi32(_mm256_add_epi32(top, middle), bottom);
}

/* x cubed in the even columns, with the C code's rounding on the way */
static FORCE_INLINE __m256i cube(__m256i x, __m256i round_cub, __m128i shift_cub)
{
    const __m256i square = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(x, x), _mm256_set1_epi64x(1 << 29)), 30);
    return _mm256_srl_epi64(_mm256_add_epi64(_mm256_mul_epi32(square, x), round_cub), shift_cub);
}

void i4_adm_cm_row_avx2(const int32_t *const src[3], const int32_t *const csf_a[3], const int32_t *const csf_f[3],
                        ptrdiff_t stride, int columns, const uint32_t rfactor[3], int shift_cub, int64_t accum[3])
{
    static const int32_t first_lanes[16] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    const __m256i round_cub = _mm256_set1_epi64x(1ll << (shift_cub - 1));
    const __m128i shift = _mm_cvtsi32_si128(shift_cub);
    __m256i sums[3] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };

    for (int j = 0; j < columns; j += 8) {
        /* columns past the last one count as 0: what is read there is in the stride */
        const int lanes = columns - j < 8 ? columns - j : 8;
        const __m256i inside = load(first_lanes + 8 - lanes);

        __m256i limit = threshold(csf_f[0] + j, csf_a[0] + j, stride);
        limit = _mm256_add_epi32(limit, threshold(csf_f[1] + j, csf_a[1] + j, stride));
        limit = _mm256_add_epi32(limit, threshold(csf_f[2] + j, csf_a[2] + j, stride));

        for (int band = 0; band < 3; band++) {
            __m256i x = weighted(load(src[band] + j), _mm256_set1_epi32((int32_t) rfactor[band]));
            x = _mm256_max_epi32(_mm256_sub_epi32(_mm256_abs_epi32(x), limit), _mm256_setzero_si256());
            x = _mm256_and_si256(x, inside);
            sums[band] = _mm256_add_epi64(sums[band], cube(x, round_cub, shift));
            sums[band] = _mm256_add_epi64(sums[band], cube(odd_columns(x), round_cub, shift));
        }
    }

    for (int band = 0; band < 3; band++) {
        int64_t sum[4];
        _mm256_storeu_si256((__m256i *) sum, sums[band]);
        accum[band] = sum[0] + sum[1] + sum[2] + sum[3];
    }
}
