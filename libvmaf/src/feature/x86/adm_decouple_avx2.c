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
 * ADM's decoupling, equal to adm_decouple and adm_decouple_s123 (integer_adm.c,
 * whose comments explain the formulas) to the last bit, but for two cases at
 * scale 0 that no picture and model make: where the bands h and v of both
 * pictures are all -32768 at once (the sums of squares wrap, differently in C),
 * and gain limits that are no whole number (see enhance()). Both do the same, on
 * coefficients of 16 bits at scale 0 and of 32 bits at the others.
 *
 * Numbers of 64 bits are calculated in the even and the odd columns apart, as
 * vpmuldq takes the even ones. What comes of them fits 32 bits again, and is
 * put back in its place.
 */

#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "feature/common/macros.h"
#include "feature/integer_adm.h"
#include "adm_avx2.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define MIN(x, y) (((x) < (y)) ? (x) : (y))
#define MAX(x, y) (((x) > (y)) ? (x) : (y))

/* Coefficients below this have squares whose sums a double holds exactly */
#define EXACT_LIMIT (1 << 26)

static FORCE_INLINE __m256i odd_columns(__m256i x)
{
    return _mm256_srli_epi64(x, 32);
}

/* 64-bit numbers below 2^32: those of the even columns and of the odd ones */
static FORCE_INLINE __m256i join_columns(__m256i even, __m256i odd)
{
    return _mm256_blend_epi32(even, _mm256_slli_epi64(odd, 32), 0xAA);
}

/* dp >= 0 && dp * dp >= cos(1 degree)^2 * o_mag * t_mag: 0 or -1, 64 bits */
static FORCE_INLINE __m256d angle_test(__m128 dp, __m128 o_mag, __m128 t_mag, float cos_1deg_sq)
{
    const __m256d p = _mm256_cvtps_pd(dp);
    const __m256d limit = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(cos_1deg_sq), _mm256_cvtps_pd(o_mag)), _mm256_cvtps_pd(t_mag));
    return _mm256_and_pd(_mm256_cmp_pd(p, _mm256_setzero_pd(), _CMP_GE_OQ),
                         _mm256_cmp_pd(_mm256_mul_pd(p, p), limit, _CMP_GE_OQ));
}

static FORCE_INLINE __m256i join_halves(__m256d lo, __m256d hi)
{
    const __m256 low_parts = _mm256_shuffle_ps(_mm256_castpd_ps(lo), _mm256_castpd_ps(hi), 0x88);
    return _mm256_permute4x64_epi64(_mm256_castps_si256(low_parts), 0xD8);
}

/* Scale 0: is the angle between (oh, ov) and (th, tv) less than 1 degree? */
static FORCE_INLINE __m256i same_angle_16(__m256i oh, __m256i ov, __m256i th, __m256i tv, float cos_1deg_sq)
{
    const __m256i o = _mm256_blend_epi16(oh, _mm256_slli_epi32(ov, 16), 0xAA);
    const __m256i t = _mm256_blend_epi16(th, _mm256_slli_epi32(tv, 16), 0xAA);
    const __m256 dp = _mm256_cvtepi32_ps(_mm256_madd_epi16(o, t));
    const __m256 o_mag = _mm256_cvtepi32_ps(_mm256_madd_epi16(o, o));
    const __m256 t_mag = _mm256_cvtepi32_ps(_mm256_madd_epi16(t, t));
    return join_halves(angle_test(_mm256_castps256_ps128(dp), _mm256_castps256_ps128(o_mag),
                                  _mm256_castps256_ps128(t_mag), cos_1deg_sq),
                       angle_test(_mm256_extractf128_ps(dp, 1), _mm256_extractf128_ps(o_mag, 1),
                                  _mm256_extractf128_ps(t_mag, 1), cos_1deg_sq));
}

/* a * b + c * d, rounded to float once: the numbers are below EXACT_LIMIT */
static FORCE_INLINE __m128 sum_of_products(__m256d a, __m256d b, __m256d c, __m256d d)
{
    return _mm256_cvtpd_ps(_mm256_add_pd(_mm256_mul_pd(a, b), _mm256_mul_pd(c, d)));
}

static FORCE_INLINE __m256d same_angle_4(__m128i oh, __m128i ov, __m128i th, __m128i tv, float cos_1deg_sq)
{
    const __m256d o_h = _mm256_cvtepi32_pd(oh), o_v = _mm256_cvtepi32_pd(ov);
    const __m256d t_h = _mm256_cvtepi32_pd(th), t_v = _mm256_cvtepi32_pd(tv);
    return angle_test(sum_of_products(o_h, t_h, o_v, t_v), sum_of_products(o_h, o_h, o_v, o_v),
                      sum_of_products(t_h, t_h, t_v, t_v), cos_1deg_sq);
}

/* The same for numbers of any size, one after the other as in the C code */
static __m256i same_angle_large(__m256i oh, __m256i ov, __m256i th, __m256i tv, float cos_1deg_sq)
{
    int32_t o_h[8], o_v[8], t_h[8], t_v[8], same[8];
    _mm256_storeu_si256((__m256i *) o_h, oh);
    _mm256_storeu_si256((__m256i *) o_v, ov);
    _mm256_storeu_si256((__m256i *) t_h, th);
    _mm256_storeu_si256((__m256i *) t_v, tv);
    for (int i = 0; i < 8; i++) {
        const double dp = (float) ((int64_t) o_h[i] * t_h[i] + (int64_t) o_v[i] * t_v[i]);
        const double o_mag = (float) ((int64_t) o_h[i] * o_h[i] + (int64_t) o_v[i] * o_v[i]);
        const double t_mag = (float) ((int64_t) t_h[i] * t_h[i] + (int64_t) t_v[i] * t_v[i]);
        same[i] = -(dp >= 0 && dp * dp >= cos_1deg_sq * o_mag * t_mag);
    }
    return _mm256_loadu_si256((const __m256i *) same);
}

static FORCE_INLINE __m256i same_angle_32(__m256i oh, __m256i ov, __m256i th, __m256i tv, float cos_1deg_sq)
{
    const __m256i magnitudes = _mm256_or_si256(_mm256_or_si256(_mm256_abs_epi32(oh), _mm256_abs_epi32(ov)),
                                               _mm256_or_si256(_mm256_abs_epi32(th), _mm256_abs_epi32(tv)));
    if (!_mm256_testz_si256(magnitudes, _mm256_set1_epi32(-EXACT_LIMIT)))
        return same_angle_large(oh, ov, th, tv, cos_1deg_sq);

    return join_halves(same_angle_4(_mm256_castsi256_si128(oh), _mm256_castsi256_si128(ov),
                                    _mm256_castsi256_si128(th), _mm256_castsi256_si128(tv), cos_1deg_sq),
                       same_angle_4(_mm256_extracti128_si256(oh, 1), _mm256_extracti128_si256(ov, 1),
                                    _mm256_extracti128_si256(th, 1), _mm256_extracti128_si256(tv, 1), cos_1deg_sq));
}

/* (a * b + round) >> shift, limited to 0 .. 32768; a, b, shift: even columns */
static FORCE_INLINE __m256i quotient(__m256i a, __m256i b, __m256i shift)
{
    const __m256i zero = _mm256_setzero_si256(), one = _mm256_set1_epi64x(32768);
    const __m256i round = _mm256_srli_epi64(_mm256_sllv_epi64(_mm256_set1_epi64x(1), shift), 1);
    const __m256i sum = _mm256_add_epi64(_mm256_mul_epi32(a, b), round);
    /* below 0 it would stay below: so it can be shifted as if without a sign */
    const __m256i q = _mm256_srlv_epi64(_mm256_andnot_si256(_mm256_cmpgt_epi64(zero, sum), sum), shift);
    return _mm256_blendv_epi8(q, one, _mm256_cmpgt_epi64(q, one));
}

/* t / o in Q15, limited to 0 .. 1. Wide: |o| may be above 32768 */
static FORCE_INLINE __m256i divide(const int32_t *div_lookup, __m256i o, __m256i t, int wide)
{
    const __m256i one = _mm256_set1_epi32(1), table_size = _mm256_set1_epi32(32768);
    __m256i divisor = _mm256_abs_epi32(o), shift = _mm256_set1_epi32(15);
    if (wide) {
        /*
         * The best 15 bits of o. The number of its bits is a float's exponent;
         * bits far below the top one are cleared first, as they could round it
         * up to the next power of two.
         */
        const __m256i top = _mm256_andnot_si256(_mm256_srli_epi32(divisor, 8), divisor);
        const __m256i exponent = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(top)), 23);
        const __m256i k = _mm256_max_epi32(_mm256_sub_epi32(exponent, _mm256_set1_epi32(127 + 14)), _mm256_setzero_si256());
        const __m256i round = _mm256_srli_epi32(_mm256_sllv_epi32(one, k), 1);
        divisor = _mm256_srlv_epi32(_mm256_add_epi32(divisor, round), k);
        shift = _mm256_add_epi32(shift, k);
    }
    const __m256i inverse = _mm256_i32gather_epi32((const int *) div_lookup, _mm256_add_epi32(divisor, table_size), 4);
    const __m256i signed_t = _mm256_sign_epi32(t, o), low_half = _mm256_set1_epi64x(0xffffffff);
    const __m256i q = join_columns(quotient(inverse, signed_t, _mm256_and_si256(shift, low_half)),
                                   quotient(odd_columns(inverse), odd_columns(signed_t), odd_columns(shift)));
    return _mm256_blendv_epi8(q, table_size, _mm256_cmpeq_epi32(o, _mm256_setzero_si256()));
}

/* (k * o + 16384) >> 15 */
static FORCE_INLINE __m256i scale_by(__m256i k, __m256i o)
{
    const __m256i round = _mm256_set1_epi64x(16384);
    const __m256i even = _mm256_add_epi64(_mm256_mul_epi32(k, o), round);
    const __m256i odd = _mm256_add_epi64(_mm256_mul_epi32(odd_columns(k), odd_columns(o)), round);
    return _mm256_blend_epi32(_mm256_srli_epi64(even, 15), _mm256_slli_epi64(odd, 17), 0xAA);
}

/*
 * r * gain_limit, but not beyond t, for 4 columns; `up` where t is above 0.
 * Cut off, as in the C code, or rounded: the same unless the gain limit is no
 * whole number, and no model has such a limit. See decouple().
 */
static FORCE_INLINE __m128i enhance(__m128i r, __m128i t, __m128i up, double gain_limit, int cut_off)
{
    const __m256d enhanced = _mm256_mul_pd(_mm256_cvtepi32_pd(r), _mm256_set1_pd(gain_limit));
    const __m256d most = _mm256_cvtepi32_pd(t);
    const __m256d limited = _mm256_blendv_pd(_mm256_max_pd(enhanced, most), _mm256_min_pd(enhanced, most),
                                             _mm256_castsi256_pd(_mm256_cvtepi32_epi64(up)));
    return cut_off ? _mm256_cvttpd_epi32(limited) : _mm256_cvtpd_epi32(limited);
}

/* The part of t that is o, only weaker or, within the limit, stronger */
static FORCE_INLINE __m256i restored(const int32_t *div_lookup, __m256i o, __m256i t, __m256i same_angle,
                                     double gain_limit, int wide, int cut_off)
{
    const __m256i k = divide(div_lookup, o, t, wide);
    const __m256i r = scale_by(k, o);

    const __m256i nothing = _mm256_cmpeq_epi32(_mm256_setzero_si256(), _mm256_sign_epi32(k, o));
    const __m256i stronger = _mm256_andnot_si256(nothing, same_angle);
    if (_mm256_testz_si256(stronger, stronger)) return r;

    const __m256i up = _mm256_cmpgt_epi32(o, _mm256_setzero_si256());
    const __m128i lo = enhance(_mm256_castsi256_si128(r), _mm256_castsi256_si128(t), _mm256_castsi256_si128(up), gain_limit, cut_off);
    const __m128i hi = enhance(_mm256_extracti128_si256(r, 1), _mm256_extracti128_si256(t, 1),
                               _mm256_extracti128_si256(up, 1), gain_limit, cut_off);
    return _mm256_blendv_epi8(r, _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1), stronger);
}

/* 8 coefficients of a band, 16 or 32 bits each */
static FORCE_INLINE __m256i load_band(const void *band, ptrdiff_t at, int wide)
{
    if (wide) return _mm256_loadu_si256((const __m256i *) ((const int32_t *) band + at));
    return _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *) ((const int16_t *) band + at)));
}

static FORCE_INLINE void store_band(void *band, ptrdiff_t at, __m256i x, int wide)
{
    if (wide) {
        _mm256_storeu_si256((__m256i *) ((int32_t *) band + at), x);
    } else {
        _mm_storeu_si128((__m128i *) ((int16_t *) band + at),
                         _mm_packs_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)));
    }
}

/* The bands h, v and d of the reference, the distorted picture, and the results */
typedef struct {
    const void *ref[3], *dis[3];
    void *r[3], *a[3];
} Bands;

static FORCE_INLINE void decouple_8(const Bands *bands, ptrdiff_t at, double gain_limit, const int32_t *div_lookup,
                                    float cos_1deg_sq, int wide, int cut_off)
{
    __m256i o[3], t[3];
    for (int b = 0; b < 3; b++) {
        o[b] = load_band(bands->ref[b], at, wide);
        t[b] = load_band(bands->dis[b], at, wide);
    }
    const __m256i same_angle = wide ? same_angle_32(o[0], o[1], t[0], t[1], cos_1deg_sq)
                                    : same_angle_16(o[0], o[1], t[0], t[1], cos_1deg_sq);
    for (int b = 0; b < 3; b++) {
        const __m256i r = restored(div_lookup, o[b], t[b], same_angle, gain_limit, wide, cut_off);
        store_band(bands->r[b], at, r, wide);
        store_band(bands->a[b], at, _mm256_sub_epi32(t[b], r), wide);
    }
}

/* Where the scores need it: see adm_decouple. At least 8 columns */
static FORCE_INLINE void decouple(const Bands *bands, int w, int h, int stride, double gain_limit,
                                  const int32_t *div_lookup, int wide)
{
    const float cos_1deg_sq = (float) (cos(1.0 * M_PI / 180.0) * cos(1.0 * M_PI / 180.0));
    const int from_x = (int) (w * ADM_BORDER_FACTOR - 0.5 - 1), from_y = (int) (h * ADM_BORDER_FACTOR - 0.5 - 1);
    const int left = MAX(from_x, 0), right = MIN(w - from_x + 2, w);
    const int top = MAX(from_y, 0), bottom = MIN(h - from_y + 2, h);

    /*
     * The columns left over by blocks of 8 are done first, in a block that ends
     * with the row. The others in it are then done again: at scale 0 their
     * numbers have always been rounded, only those left over were cut off.
     */
    for (int i = top; i < bottom; i++) {
        const ptrdiff_t row = (ptrdiff_t) i * stride;
        if ((right - left) % 8)
            decouple_8(bands, row + right - 8, gain_limit, div_lookup, cos_1deg_sq, wide, 1);
        for (int j = left; j + 8 <= right; j += 8)
            decouple_8(bands, row + j, gain_limit, div_lookup, cos_1deg_sq, wide, wide);
    }
}

/* Every picture less than this wide is left to the C code */
#define MIN_WIDTH 8

void adm_decouple_avx2(AdmBuffer *buf, int w, int h, int stride, double adm_enhn_gain_limit, int32_t *adm_div_lookup)
{
    if (w < MIN_WIDTH) {
        adm_decouple(buf, w, h, stride, adm_enhn_gain_limit, adm_div_lookup);
        return;
    }
    const Bands bands = {
        { buf->ref_dwt2.band_h, buf->ref_dwt2.band_v, buf->ref_dwt2.band_d },
        { buf->dis_dwt2.band_h, buf->dis_dwt2.band_v, buf->dis_dwt2.band_d },
        { buf->decouple_r.band_h, buf->decouple_r.band_v, buf->decouple_r.band_d },
        { buf->decouple_a.band_h, buf->decouple_a.band_v, buf->decouple_a.band_d },
    };
    decouple(&bands, w, h, stride, adm_enhn_gain_limit, adm_div_lookup, 0);
}

void adm_decouple_s123_avx2(AdmBuffer *buf, int w, int h, int stride, double adm_enhn_gain_limit, int32_t *adm_div_lookup)
{
    if (w < MIN_WIDTH) {
        adm_decouple_s123(buf, w, h, stride, adm_enhn_gain_limit, adm_div_lookup);
        return;
    }
    const Bands bands = {
        { buf->i4_ref_dwt2.band_h, buf->i4_ref_dwt2.band_v, buf->i4_ref_dwt2.band_d },
        { buf->i4_dis_dwt2.band_h, buf->i4_dis_dwt2.band_v, buf->i4_dis_dwt2.band_d },
        { buf->i4_decouple_r.band_h, buf->i4_decouple_r.band_v, buf->i4_decouple_r.band_d },
        { buf->i4_decouple_a.band_h, buf->i4_decouple_a.band_v, buf->i4_decouple_a.band_d },
    };
    decouple(&bands, w, h, stride, adm_enhn_gain_limit, adm_div_lookup, 1);
}
