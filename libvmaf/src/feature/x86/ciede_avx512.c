/**
 *
 *  Copyright 2016-2020 Netflix, Inc.
 *  SPDX-License-Identifier: BSD-2-Clause-Patent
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

/* ciede2000_avx2() and lab_colors_avx2() eight doubles at a time, the same floats.
 * ciede_avx2.c explains the method: every number that is rounded to float is
 * calculated well enough to round as ciede.c's does, and checked; a block with
 * a number in doubt is left to ciede2000_avx2(). Here the roots start from
 * vrsqrt14pd, and tables that fit two registers (vpermt2pd) shorten the
 * polynomials. */

#include <immintrin.h>
#include <math.h>
#include <stdint.h>

#include "ciede_avx2.h"
#include "ciede_avx512.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define BLOCK 64
#define EACH_EIGHT(i, n) for (unsigned i = 0; i < (n); i += 8)

typedef __m512d vd; /* eight doubles */
typedef __m256 vf;  /* eight floats */

static inline vd cd(double x) { return _mm512_set1_pd(x); }
static inline vf cf(float x) { return _mm256_set1_ps(x); }
static inline vd to_d(vf x) { return _mm512_cvtps_pd(x); }
static inline vf to_f(vd x) { return _mm512_cvtpd_ps(x); }
static inline vf load_f(const float *p) { return _mm256_loadu_ps(p); }
static inline vd load_d(const float *p) { return to_d(load_f(p)); }
static inline vd add(vd a, vd b) { return _mm512_add_pd(a, b); }
static inline vd sub(vd a, vd b) { return _mm512_sub_pd(a, b); }
static inline vd mul(vd a, vd b) { return _mm512_mul_pd(a, b); }
static inline vd add_product(vd c, vd a, vd b) { return _mm512_fmadd_pd(a, b, c); }       /* c + a * b */
static inline vd subtract_product(vd c, vd a, vd b) { return _mm512_fnmadd_pd(a, b, c); } /* c - a * b */
static inline __m512i bits(vd x) { return _mm512_castpd_si512(x); }
static inline vd flip_sign(vd x, __m512i sign) { return _mm512_castsi512_pd(_mm512_xor_si512(bits(x), sign)); }
static inline vf average(const float *a, const float *b, unsigned i)
{
    return _mm256_mul_ps(_mm256_add_ps(load_f(a + i), load_f(b + i)), cf(0.5f));
}

/* c[0] + c[1] x + c[2] x^2 + ... */
static inline vd polynomial(vd x, const double *c, int terms)
{
    vd p = cd(c[terms - 1]);
    for (int k = terms - 2; k >= 0; k--) p = add_product(cd(c[k]), x, p);
    return p;
}

/* table[the last four bits of each index] */
static inline vd look_up(const double table[16], __m512i index)
{
    return _mm512_permutex2var_pd(_mm512_loadu_pd(table), index, _mm512_loadu_pd(table + 8));
}

/* As in ciede_avx2.c */
#define MARGIN 512
typedef __m512i Nearest;
#define NOTHING_NEAR _mm512_set1_epi32(-1)

static inline Nearest check(Nearest nearest, vd x)
{
    const __m512i distance = _mm512_add_epi32(bits(x), _mm512_set1_epi64(MARGIN - (1 << 28)));
    return _mm512_min_epu32(nearest, _mm512_and_si512(distance, _mm512_set1_epi64((1 << 29) - 1)));
}

static inline int is_in_doubt(Nearest nearest)
{
    return _mm512_mask_cmplt_epu32_mask(0x5555, nearest, _mm512_set1_epi32(2 * MARGIN)) != 0;
}

/* y / sqrt(x), from r, 1 / sqrt(x) to 14 bits: with e = 1 - x r^2 it is y r / sqrt(1 - e)
 * = y r (1 + e / 2 + 3 e^2 / 8 + 5 e^3 / 16 + ...) */
static inline vd refine(vd yr, vd x, vd r)
{
    const vd e = subtract_product(cd(1.0), mul(x, r), r);
    const vd p = add_product(cd(0.5), e, add_product(cd(3.0 / 8.0), e, cd(5.0 / 16.0)));
    return add_product(yr, mul(yr, e), p);
}

static inline vd inverse_root(vd x) { return _mm512_rsqrt14_pd(_mm512_max_pd(x, cd(1e-200))); }

static inline vd root(vd x)
{
    const vd r = inverse_root(x);
    return refine(mul(x, r), x, r);
}

static inline vd pow7(vd x)
{
    const vd x2 = mul(x, x), x4 = mul(x2, x2);
    return mul(mul(x4, x2), x);
}

static int lengths(float *out, const float *x, const float *y, unsigned n)
{
    Nearest nearest = NOTHING_NEAR;
    EACH_EIGHT(i, n) {
        const vd xd = load_d(x + i), yd = load_d(y + i);
        const vd length = root(add_product(mul(yd, yd), xd, xd));
        nearest = check(nearest, length);
        _mm256_storeu_ps(out + i, to_f(length));
    }
    return is_in_doubt(nearest);
}

static int a_primes(float *const a_prime[2], const float *const a[2], float *const c[2], unsigned n)
{
    double factor[BLOCK];
    Nearest nearest = NOTHING_NEAR;
    EACH_EIGHT(i, n) {
        const vd c7 = pow7(to_d(average(c[0], c[1], i))), product = mul(c7, add(c7, cd(6103515625.0)));
        const vd r = inverse_root(product), ratio = refine(mul(c7, r), product, r);
        _mm512_storeu_pd(factor + i, subtract_product(cd(1.5), ratio, cd(0.5)));
    }
    EACH_EIGHT(i, n) {
        for (int k = 0; k < 2; k++) {
            const vd product = mul(load_d(a[k] + i), _mm512_loadu_pd(factor + i));
            nearest = check(nearest, product);
            _mm256_storeu_ps(a_prime[k] + i, to_f(product));
        }
    }
    return is_in_doubt(nearest);
}

/* Added to a small number it leaves a whole number in the last bits of the double:
 * 2^52 + 2^51 */
#define ROUND_TO_WHOLE 6755399441055744.0

static int h_primes(float *h, const float *b, const float *a_prime, unsigned n)
{
    static const double atan_of_eighths[16] = {
        0.0, 0.12435499454676144, 0.24497866312686414, 0.35877067027057225, 0.4636476090008061,
        0.5585993153435624, 0.6435011087932844, 0.7188299996216245, 0.7853981633974483,
    };
    /* (atan(u) - u) / u^3 for |u| <= 1 / 16, in powers of u^2 */
    static const double atan_terms[] = {
        -0.33333333333123155, 0.19999999572041227, -0.14285409190776627, 0.11022253273722314,
    };
    double tangent[BLOCK], start[BLOCK], angle[BLOCK];
    Nearest nearest = NOTHING_NEAR;
    /* With t the nearest eighth to small / big, atan(small / big) is atan(t) plus
     * the atan of (small - t big) / (big + t small). */
    EACH_EIGHT(i, n) {
        const vd x = _mm512_abs_pd(load_d(a_prime + i)), y = _mm512_abs_pd(load_d(b + i));
        const vd small_ = _mm512_min_pd(x, y), big = _mm512_max_pd(_mm512_max_pd(x, y), cd(1e-300));
        const vd k = add_product(cd(ROUND_TO_WHOLE), mul(small_, cd(8.0)), _mm512_rcp14_pd(big));
        const vd t = mul(sub(k, cd(ROUND_TO_WHOLE)), cd(0.125));
        _mm512_storeu_pd(start + i, look_up(atan_of_eighths, bits(k)));
        _mm512_storeu_pd(tangent + i, _mm512_div_pd(subtract_product(small_, t, big), add_product(big, t, small_)));
    }
    EACH_EIGHT(i, n) {
        const vd u = _mm512_loadu_pd(tangent + i), u2 = mul(u, u);
        const vd rest = add_product(u, mul(u, u2), polynomial(u2, atan_terms, 4));
        _mm512_storeu_pd(angle + i, add(_mm512_loadu_pd(start + i), rest));
    }
    /* The angle from the axis next to (x, y), y not negative, to that from the x axis;
     * with -y it is 2 pi less the angle, as ciede.c has it: rounded to float before */
    EACH_EIGHT(i, n) {
        const vd x = load_d(a_prime + i), y = load_d(b + i), from_axis = _mm512_loadu_pd(angle + i);
        const __mmask8 steep = _mm512_cmp_pd_mask(_mm512_abs_pd(y), _mm512_abs_pd(x), _CMP_GT_OQ);
        const __mmask8 left = _mm512_movepi64_mask(bits(x));
        const vd axis = _mm512_mask_mov_pd(_mm512_maskz_mov_pd(left, cd(M_PI)), steep, cd(M_PI / 2));
        const vd upper = _mm512_mask_sub_pd(add(axis, from_axis), steep ^ left, axis, from_axis);
        nearest = check(nearest, upper);
        const vf rounded = to_f(upper), lower = to_f(sub(cd(2. * M_PI), to_d(rounded)));
        const __mmask8 below = _mm256_cmp_ps_mask(load_f(b + i), cf(0.0f), _CMP_LT_OQ);
        _mm256_storeu_ps(h + i, _mm256_mask_mov_ps(rounded, below, lower));
    }
    return is_in_doubt(nearest);
}

static void hues(float *delta_h, float *h_bar, float *const h[2], float *const c[2], unsigned n)
{
    const vd turn = cd(2. * M_PI);
    EACH_EIGHT(i, n) {
        const vf h1 = load_f(h[0] + i), h2 = load_f(h[1] + i), zero = cf(0.0f);
        const vd difference = to_d(_mm256_sub_ps(h2, h1)), sum = to_d(_mm256_add_ps(h1, h2));
        const __mmask8 apart = _mm512_cmp_pd_mask(_mm512_abs_pd(difference), cd(M_PI), _CMP_GT_OQ);
        const __mmask8 negative = _mm512_movepi64_mask(bits(difference));
        const vd signed_turn = _mm512_mask_sub_pd(turn, negative, cd(0.0), turn);
        const vd nearer_way = _mm512_mask_sub_pd(difference, apart, difference, signed_turn);
        const __mmask8 coloured = _mm256_cmp_ps_mask(load_f(c[0] + i), zero, _CMP_NEQ_OQ) &
                                  _mm256_cmp_ps_mask(load_f(c[1] + i), zero, _CMP_NEQ_OQ);
        _mm256_storeu_ps(delta_h + i, _mm256_maskz_mov_ps(coloured, to_f(nearer_way)));
        _mm256_storeu_ps(h_bar + i, to_f(mul(_mm512_mask_add_pd(sum, apart, sum, turn), cd(0.5))));
    }
}

/* sin(x) for |x| <= pi / 2; x2 is x^2 */
static inline vd sine_of(vd x, vd x2)
{
    static const double terms[] = {
        -0.16666666666665964, 0.008333333333275851, -0.000198412698232042, 2.7557316419021647e-06,
        -2.5051870739485836e-08, 1.6047840122932174e-10, -7.370607478575003e-13,
    };
    return add_product(x, mul(x, x2), polynomial(x2, terms, 7));
}

static int delta_upcase_h_primes(float *out, const float *delta_h, float *const c[2], unsigned n)
{
    double sine[BLOCK];
    Nearest nearest = NOTHING_NEAR;
    EACH_EIGHT(i, n) {
        const vd x = mul(load_d(delta_h + i), cd(0.5));
        _mm512_storeu_pd(sine + i, sine_of(x, mul(x, x)));
    }
    EACH_EIGHT(i, n) {
        const vd c_mean = root(to_d(_mm256_mul_ps(load_f(c[0] + i), load_f(c[1] + i))));
        const vd chord = mul(add(c_mean, c_mean), _mm512_loadu_pd(sine + i));
        nearest = check(nearest, chord);
        _mm256_storeu_ps(out + i, to_f(chord));
    }
    return is_in_doubt(nearest);
}

static int upcase_ts(float *t, const float *h_bar, unsigned n)
{
    static const double cos_terms[] = { /* for |x| <= pi / 2, in powers of x^2 */
        0.9999999999999981, -0.4999999999998995, 0.041666666665810724, -0.001388888886110861,
        2.4801582872533068e-05, -2.75569355409117e-07, 2.085832068372567e-09, -1.1007980883798275e-11,
    };
    const double cos30 = 0.86602540378443864676, sin30 = 0.5; /* get_upcase_t()'s offsets in degrees */
    const double cos6 = 0.99452189536827333692, sin6 = 0.10452846326765347140;
    const double cos63 = 0.45399049973954679156, sin63 = 0.89100652418836786236;
    const double p[5] = { 1.0 - 0.24 - 0.20 * cos63, -0.17 * cos30 - 0.32 * 3 * cos6,
                          0.24 * 2 + 0.20 * 8 * cos63, 0.32 * 4 * cos6, -0.20 * 8 * cos63 };
    const double q[4] = { -0.17 * sin30 + 0.32 * sin6, 0.20 * 4 * sin63, -0.32 * 4 * sin6, -0.20 * 8 * sin63 };
    double cosine[BLOCK], sine[BLOCK];
    Nearest nearest = NOTHING_NEAR;
    EACH_EIGHT(i, n) {
        /* h = k pi + x; for an odd k both change their sign */
        const vd h = load_d(h_bar + i), k = add_product(cd(ROUND_TO_WHOLE), h, cd(1 / M_PI));
        const vd x = subtract_product(h, sub(k, cd(ROUND_TO_WHOLE)), cd(M_PI)), x2 = mul(x, x);
        const __m512i sign = _mm512_slli_epi64(bits(k), 63);
        _mm512_storeu_pd(cosine + i, flip_sign(polynomial(x2, cos_terms, 8), sign));
        _mm512_storeu_pd(sine + i, flip_sign(sine_of(x, x2), sign));
    }
    EACH_EIGHT(i, n) {
        const vd c = _mm512_loadu_pd(cosine + i), s = _mm512_loadu_pd(sine + i);
        const vd sum = add_product(polynomial(c, p, 5), s, polynomial(c, q, 4));
        nearest = check(nearest, sum);
        _mm256_storeu_ps(t + i, to_f(sum));
    }
    return is_in_doubt(nearest);
}

static int rotations(float *radians, const float *h_bar, unsigned n)
{
    static const double exp_terms[] = { /* 60 exp(x) for |x| <= ln(2) / 32 */
        60.00000000000027, 59.999999999998884, 29.999999989677317,
        10.000000008356553, 2.500058659896064, 0.49999162047436263,
    };
    static const double power_of_2[16] = { /* 2^(k / 16) */
        1.0, 1.0442737824274138, 1.0905077326652577, 1.1387886347566916, 1.189207115002721, 1.241857812073484,
        1.2968395546510096, 1.3542555469368927, 1.4142135623730951, 1.4768261459394993, 1.5422108254079407,
        1.6104903319492543, 1.681792830507429, 1.7562521603732995, 1.8340080864093424, 1.9152065613971474,
    };
    float d2[BLOCK];
    double sixteenths[BLOCK], rest[BLOCK];
    Nearest nearest = NOTHING_NEAR;
    EACH_EIGHT(i, n) {
        const vd degrees_of_h = to_d(to_f(mul(load_d(h_bar + i), cd(180.0 / M_PI))));
        const vf d = to_f(mul(sub(degrees_of_h, cd(275.0)), cd(1.0 / 25.0)));
        _mm256_storeu_ps(d2 + i, _mm256_mul_ps(d, d));
    }
    EACH_EIGHT(i, n) {
        /* -d^2 = k ln(2) / 16 + x, ln(2) in two parts */
        const vd square = load_d(d2 + i);
        const vd k = subtract_product(cd(ROUND_TO_WHOLE), square, cd(16 * 1.44269504088896338700e+00));
        const vd whole = sub(k, cd(ROUND_TO_WHOLE));
        const vd x = subtract_product(sub(cd(0.0), square), whole, cd(6.93147180369123816490e-01 / 16));
        _mm512_storeu_pd(sixteenths + i, k);
        _mm512_storeu_pd(rest + i, subtract_product(x, whole, cd(1.90821492927058770002e-10 / 16)));
    }
    EACH_EIGHT(i, n) {
        const vd k = _mm512_loadu_pd(sixteenths + i), whole = mul(sub(k, cd(ROUND_TO_WHOLE)), cd(1.0 / 16.0));
        const vd p = mul(polynomial(_mm512_loadu_pd(rest + i), exp_terms, 6), look_up(power_of_2, bits(k)));
        /* 0 above d^2 = 40, see ciede_avx2.c */
        const __mmask8 counts = _mm256_cmp_ps_mask(load_f(d2 + i), cf(40.0f), _CMP_LE_OQ);
        const vd angle = _mm512_maskz_scalef_pd(counts, p, whole);
        nearest = check(nearest, angle);
        _mm256_storeu_ps(radians + i, to_f(mul(to_d(to_f(angle)), cd(M_PI / 180.0))));
    }
    return is_in_doubt(nearest);
}

static int r_sub_ts(float *r_sub_t, const float *c_bar, const float *h_bar, float k25_7, unsigned n)
{
    static const double sin_terms[] = { /* for |x| <= pi / 3 */
        -0.16666666666664987, 0.00833333333309258, -0.0001984126971137639,
        2.755728574698968e-06, -2.5047667600060798e-08, 1.576605787997763e-10,
    };
    float radians[BLOCK];
    double sine[BLOCK];
    const int in_doubt = rotations(radians, h_bar, n);
    Nearest nearest = NOTHING_NEAR;
    EACH_EIGHT(i, n) {
        const vd x = load_d(radians + i), x2 = mul(x, x);
        _mm512_storeu_pd(sine + i, add_product(x, mul(x, x2), polynomial(x2, sin_terms, 6)));
    }
    EACH_EIGHT(i, n) {
        const vf c7 = to_f(pow7(load_d(c_bar + i)));
        const vd ratio = to_d(_mm256_div_ps(c7, _mm256_add_ps(c7, cf(k25_7))));
        const vd product = mul(mul(root(ratio), cd(-2.0)), _mm512_loadu_pd(sine + i));
        nearest = check(nearest, product);
        _mm256_storeu_ps(r_sub_t + i, to_f(product));
    }
    return in_doubt | is_in_doubt(nearest);
}

static int s_sub_ls(float *s_sub_l, const float *l1, const float *l2, unsigned n)
{
    Nearest nearest = NOTHING_NEAR;
    EACH_EIGHT(i, n) {
        const vd offset = to_d(_mm256_sub_ps(average(l1, l2, i), cf(50.0f))), x = mul(offset, offset);
        const vd sum_20 = add(x, cd(20.0)), r = _mm512_rsqrt14_pd(sum_20);
        const vd sum = add(cd(1.0), refine(mul(mul(x, cd(0.015)), r), sum_20, r));
        nearest = check(nearest, sum);
        _mm256_storeu_ps(s_sub_l + i, to_f(sum));
    }
    return is_in_doubt(nearest);
}

static int differences(float *de00, const float *lightness, const float *chroma, const float *hue,
                       const float *r_sub_t, unsigned n)
{
    Nearest nearest = NOTHING_NEAR;
    EACH_EIGHT(i, n) {
        const vf chroma_hue = _mm256_mul_ps(_mm256_mul_ps(load_f(r_sub_t + i), load_f(chroma + i)), load_f(hue + i));
        const vd l = load_d(lightness + i), c = load_d(chroma + i), h = load_d(hue + i);
        const vd squares = add_product(add_product(mul(l, l), c, c), h, h);
        const vd length = root(add(squares, to_d(chroma_hue)));
        nearest = check(nearest, length);
        _mm256_storeu_ps(de00 + i, to_f(length));
    }
    return is_in_doubt(nearest);
}

static int quick_block(const float *const lab[6], unsigned n, float k25_7, float *de00)
{
    float c1[BLOCK], c2[BLOCK], a_prime_1[BLOCK], a_prime_2[BLOCK], c_prime_1[BLOCK], c_prime_2[BLOCK];
    float h_prime_1[BLOCK], h_prime_2[BLOCK], delta_h_prime[BLOCK], upcase_h_bar_prime[BLOCK];
    float c_bar_prime[BLOCK], s_sub_l[BLOCK], upcase_t[BLOCK], delta_upcase_h_prime[BLOCK], r_sub_t[BLOCK];
    float lightness[BLOCK], chroma[BLOCK], hue[BLOCK];
    const float *const a[2] = { lab[1], lab[4] }, *const b[2] = { lab[2], lab[5] };
    float *const c[2] = { c1, c2 }, *const a_prime[2] = { a_prime_1, a_prime_2 };
    float *const c_prime[2] = { c_prime_1, c_prime_2 }, *const h_prime[2] = { h_prime_1, h_prime_2 };

    int in_doubt = 0;
    for (int k = 0; k < 2; k++)
        in_doubt |= lengths(c[k], a[k], b[k], n);
    in_doubt |= a_primes(a_prime, a, c, n);
    for (int k = 0; k < 2; k++) {
        in_doubt |= lengths(c_prime[k], a_prime[k], b[k], n);
        in_doubt |= h_primes(h_prime[k], b[k], a_prime[k], n);
    }
    EACH_EIGHT(i, n)
        _mm256_storeu_ps(c_bar_prime + i, average(c_prime_1, c_prime_2, i));
    hues(delta_h_prime, upcase_h_bar_prime, h_prime, c, n);
    in_doubt |= delta_upcase_h_primes(delta_upcase_h_prime, delta_h_prime, c_prime, n);
    in_doubt |= upcase_ts(upcase_t, upcase_h_bar_prime, n);
    in_doubt |= r_sub_ts(r_sub_t, c_bar_prime, upcase_h_bar_prime, k25_7, n);
    in_doubt |= s_sub_ls(s_sub_l, lab[0], lab[3], n);
    EACH_EIGHT(i, n) {
        /* ksub: 0.65, 1 (left out: x * 1 is x), 4 */
        const vd c_bar = load_d(c_bar_prime + i);
        const vf s_sub_c = to_f(add(cd(1.), mul(cd(0.045), c_bar)));
        const vf s_sub_upcase_h = to_f(add(cd(1.0), mul(mul(cd(0.015), c_bar), load_d(upcase_t + i))));
        const vf delta_l = _mm256_sub_ps(load_f(lab[3] + i), load_f(lab[0] + i));
        const vf delta_c = _mm256_sub_ps(load_f(c_prime_2 + i), load_f(c_prime_1 + i));
        _mm256_storeu_ps(lightness + i, _mm256_div_ps(delta_l, _mm256_mul_ps(cf(0.65f), load_f(s_sub_l + i))));
        _mm256_storeu_ps(chroma + i, _mm256_div_ps(delta_c, s_sub_c));
        _mm256_storeu_ps(hue + i, _mm256_div_ps(load_f(delta_upcase_h_prime + i),
                                                _mm256_mul_ps(cf(4.0f), s_sub_upcase_h)));
    }
    in_doubt |= differences(de00, lightness, chroma, hue, r_sub_t, n);
    return in_doubt;
}

void ciede2000_avx512(const float *const lab[6], unsigned n, float k25_7, float *de00)
{
    for (unsigned start = 0; start < n; start += BLOCK) {
        const float *const at[6] = { lab[0] + start, lab[1] + start, lab[2] + start,
                                     lab[3] + start, lab[4] + start, lab[5] + start };
        const unsigned m = n - start < BLOCK ? n - start : BLOCK;
        if (quick_block(at, m, k25_7, de00 + start))
            ciede2000_avx2(at, m, k25_7, de00 + start);
    }
}

/* --------------------------- Lab colours --------------------------- */

/* As in ciede_avx2.c */
#define DOUBT 0x1p-42

/* x^p for p = 2.4 and 1 / 3. With x = 2^e m, 1 <= m < 2, and middle the middle of the
 * sixteenth that m lies in, it is (m / middle)^p by a polynomial of t = m / middle
 * - 1, |t| <= 1 / 33, times middle^p times (2^e)^p. The last four bits of the
 * exponent field tell e here: -5 to 2 for p = 2.4, -8 to 7 for 1 / 3. */
static const double inverse_middle[16] = {
    0.9696969696969697, 0.9142857142857143, 0.8648648648648649, 0.8205128205128205, 0.7804878048780488,
    0.7441860465116279, 0.7111111111111111, 0.6808510638297872, 0.6530612244897959, 0.6274509803921569,
    0.6037735849056604, 0.5818181818181818, 0.5614035087719298, 0.5423728813559322, 0.5245901639344263,
    0.5079365079365079,
};

typedef struct Power {
    double terms[7];     /* (1 + t)^p */
    double middle[16];   /* middle^p */
    double exponent[16]; /* (2^e)^p */
} Power;

static const Power power_2_4 = {
    { 1.0, 2.400000000000203, 1.6799999999983284, 0.22399999823205244, -0.03359999446784422, 0.010755851500879765,
      -0.004664692766348972 },
    { 1.0766474292102068, 1.239947674639537, 1.4168510285865092, 1.6076633413290984, 1.8126806891999558,
      2.0321901659551114, 2.2664705749709415, 2.5157930386958385, 2.7804215384574915, 3.060613395186672,
      3.3566196996538924, 3.6686856992785812, 3.997051147355747, 4.341950619575742, 4.70361380193239,
      5.082265753481339 },
    { 5.278031643091577, 27.857618025475972, 0, 0, 0, 0, 0, 0, 0, 0, 0.000244140625, 0.0012885819441141545,
      0.00680117627575097, 0.03589682359365735, 0.18946457081379975, 1.0 },
};

static const Power cube_root = {
    { 1.0000000000000002, 0.3333333333349454, -0.11111111111728998, 0.06172838102143256, -0.04115223763307597,
      0.030208892260096196, -0.023507696246744012 },
    { 1.0103100051555476, 1.0303213249521392, 1.049584113452102, 1.0681646704244792, 1.086120371442153,
      1.103501240610526, 1.1203511866392912, 1.136708985944086, 1.1526090730146117, 1.168082182088815,
      1.1831558727908422, 1.197854964265696, 1.21220189645997, 1.2262170328810043, 1.2399189159605752,
      1.2533244837411461 },
    { 1.2599210498948732, 1.5874010519681996, 2.0, 2.5198420997897464, 3.174802103936399, 4.0, 5.039684199579493,
      0.15749013123685915, 0.19842513149602495, 0.25, 0.3149802624737183, 0.3968502629920499, 0.5,
      0.6299605249474366, 0.7937005259840998, 1.0 },
};

static inline vd raise(vd x, const Power *power)
{
    const __m512i sixteenth = _mm512_srli_epi64(bits(x), 48), exponent = _mm512_srli_epi64(bits(x), 52);
    const vd m = _mm512_getmant_pd(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_src);
    const vd t = _mm512_fmsub_pd(m, look_up(inverse_middle, sixteenth), cd(1.0));
    const vd factor = mul(look_up(power->middle, sixteenth), look_up(power->exponent, exponent));
    return mul(polynomial(t, power->terms, 7), factor);
}

static inline vd load_samples(const uint16_t *samples, __m256i zero)
{
    const __m256i x = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)samples));
    return _mm512_cvtepi32_pd(_mm256_sub_epi32(x, zero));
}

static void yuv_to_rgb(double rgb[3][BLOCK], const uint16_t *const yuv[3], unsigned bpc, unsigned n)
{
    const vd y_scale = cd(1.0 / (219 << (bpc - 8))), uv_scale = cd(1.0 / (224 << (bpc - 8)));
    const __m256i black = _mm256_set1_epi32(16 << (bpc - 8)), grey = _mm256_set1_epi32(128 << (bpc - 8));
    EACH_EIGHT(i, n) {
        const vd y = mul(load_samples(yuv[0] + i, black), y_scale);
        const vd u = mul(load_samples(yuv[1] + i, grey), uv_scale);
        const vd v = mul(load_samples(yuv[2] + i, grey), uv_scale);
        _mm512_storeu_pd(rgb[0] + i, add_product(y, v, cd(1.28033)));
        _mm512_storeu_pd(rgb[1] + i, subtract_product(subtract_product(y, u, cd(0.21482)), v, cd(0.38059)));
        _mm512_storeu_pd(rgb[2] + i, add_product(y, u, cd(2.12798)));
    }
}

/* rgb_to_xyz_map() of one channel, in place. Its two formulas do not meet at the
 * limit: returns whether a colour lies next to it. */
static int linear_light(double *channel, unsigned n)
{
    const vd limit = cd(10. / 255.);
    vd nearest = cd(1.0);
    EACH_EIGHT(i, n) {
        const vd c = _mm512_loadu_pd(channel + i);
        nearest = _mm512_min_pd(nearest, _mm512_abs_pd(sub(c, limit)));
        /* below the limit, where the power is not used, the limit's */
        const vd x = add_product(cd(0.055 / 1.055), _mm512_max_pd(c, limit), cd(1.0 / 1.055));
        const __mmask8 dark = _mm512_cmp_pd_mask(c, limit, _CMP_LE_OQ);
        _mm512_storeu_pd(channel + i, _mm512_mask_mul_pd(raise(x, &power_2_4), dark, c, cd(1.0 / 12.92)));
    }
    return _mm512_cmp_pd_mask(nearest, cd(0x1p-40), _CMP_LT_OQ) != 0;
}

/* xyz_to_lab_map() of r * red + g * green + b * blue, as float. in_doubt: a bit set for
 * each float that is not sure. */
static void lab_map(float *mapped, double rgb[3][BLOCK], double red, double green, double blue, __mmask8 *in_doubt,
                    unsigned n)
{
    const vd limit = cd(216.0 / 24389.0);
    EACH_EIGHT(i, n) {
        const vd r = mul(_mm512_loadu_pd(rgb[0] + i), cd(red));
        const vd rg = add_product(r, _mm512_loadu_pd(rgb[1] + i), cd(green));
        const vd x = add_product(rg, _mm512_loadu_pd(rgb[2] + i), cd(blue));
        const __mmask8 dark = _mm512_cmp_pd_mask(x, limit, _CMP_LE_OQ);
        const vd line = add_product(cd(16.0 / 116.0), x, cd(24389.0 / 27.0 / 116.0));
        const vd value = _mm512_mask_mov_pd(raise(_mm512_max_pd(x, limit), &cube_root), dark, line);
        const vf low = to_f(sub(value, cd(DOUBT))), high = to_f(add(value, cd(DOUBT)));
        _mm256_storeu_ps(mapped + i, low);
        in_doubt[i / 8] |= _mm256_cmp_ps_mask(low, high, _CMP_NEQ_OQ);
    }
}

void lab_colors_avx512(const uint16_t *const yuv[3], unsigned n, unsigned bpc, float *const lab[3])
{
    double rgb[3][BLOCK];
    float x[BLOCK], y[BLOCK], z[BLOCK];
    __mmask8 in_doubt[BLOCK / 8];
    int near_limit = 0;
    yuv_to_rgb(rgb, yuv, bpc, n);
    for (int k = 0; k < 3; k++)
        near_limit |= linear_light(rgb[k], n);
    EACH_EIGHT(i, n)
        in_doubt[i / 8] = near_limit ? 0xff : 0;
    lab_map(x, rgb, 0.4124564390896921 / 0.95047, 0.357576077643909 / 0.95047, 0.18043748326639894 / 0.95047,
            in_doubt, n);
    lab_map(y, rgb, 0.21267285140562248, 0.715152155287818, 0.07217499330655958, in_doubt, n);
    lab_map(z, rgb, 0.019333895582329317 / 1.08883, 0.119192025881303 / 1.08883, 0.9503040785363677 / 1.08883,
            in_doubt, n);
    EACH_EIGHT(i, n) {
        const vd x8 = load_d(x + i), y8 = load_d(y + i), z8 = load_d(z + i);
        const vf l = to_f(sub(mul(y8, cd(116.0)), cd(16.0)));
        _mm256_storeu_ps(lab[0] + i, _mm256_mask_mov_ps(l, in_doubt[i / 8], cf(NAN)));
        _mm256_storeu_ps(lab[1] + i, to_f(mul(sub(x8, y8), cd(500.0))));
        _mm256_storeu_ps(lab[2] + i, to_f(mul(sub(y8, z8), cd(200.0))));
    }
}
