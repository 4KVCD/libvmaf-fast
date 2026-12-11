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

/* ciede.c's ciede2000() and get_lab_color(), and the search for the pixels that
 * differ.
 *
 * There are two ways to a dE00. The reference way, ciede2000_4(), comes first
 * here: every add, multiply, divide and square root in it is ciede2000()'s own,
 * in its types (float or double) and order, so each lane rounds where the scalar
 * code rounds. Only the C library's atan2, sin, cos, exp and pow differ:
 * they are replaced by the double-precision functions below (within about
 * an ulp of a double), and pow(x, 7) by products. Their results are rounded
 * to float right after, as in ciede2000(), which hides the difference in
 * all but rare cases: a pixel's dE00 then differs in the last bit of its
 * float, and a frame's score in about the 12th digit.
 * The quick way, after it, gives the same floats in a third of the time.
 *
 * The reference way's polynomials and argument reductions are fdlibm's
 * (k_sin.c, k_cos.c, e_exp.c, s_atan.c, e_atan2.c: Copyright (C) 1993 by Sun
 * Microsystems, Inc. Developed at SunSoft, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this software is freely
 * granted, provided that this notice is preserved.)
 *
 * Compiled without FMA contraction (meson.build's avx2_cflags; MSVC does not
 * contract): a * b + c rounds twice, as in the scalar code, except where it is
 * written as a multiply-add (add_product). */

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "ciede_avx2.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef __m256d vd; /* four doubles */
typedef __m128 vf;  /* four floats */

static inline vd cd(double x) { return _mm256_set1_pd(x); }
static inline vf cf(float x) { return _mm_set1_ps(x); }
static inline vd to_d(vf x) { return _mm256_cvtps_pd(x); }
static inline vf to_f(vd x) { return _mm256_cvtpd_ps(x); }
static inline vd add(vd a, vd b) { return _mm256_add_pd(a, b); }
static inline vd sub(vd a, vd b) { return _mm256_sub_pd(a, b); }
static inline vd mul(vd a, vd b) { return _mm256_mul_pd(a, b); }
static inline vd dvd(vd a, vd b) { return _mm256_div_pd(a, b); }
/* mask ? b : a */
static inline vd sel(vd a, vd b, vd mask) { return _mm256_blendv_pd(a, b, mask); }
static inline vf self(vf a, vf b, vf mask) { return _mm_blendv_ps(a, b, mask); }
/* A double compare's mask as a float one: blendv reads only the sign bit,
 * which the conversion keeps (all ones is a negative NaN, 0 stays 0). */
static inline vf mask_to_f(vd mask) { return _mm256_cvtpd_ps(mask); }
static inline vd absd(vd x) { return _mm256_andnot_pd(cd(-0.0), x); }
static inline vf absf(vf x) { return _mm_andnot_ps(cf(-0.0f), x); }

/* Doubles that hold whole numbers (|k| < 2^51) as 64-bit integers. */
static inline __m256i whole_to_i64(vd k)
{
    const vd magic = cd(6755399441055744.0); /* 2^52 + 2^51 */
    return _mm256_sub_epi64(_mm256_castpd_si256(add(k, magic)), _mm256_castpd_si256(magic));
}

/* sin(r) and cos(r) for |r| <= pi/4 (fdlibm's __kernel_sin and __kernel_cos,
 * the latter without its correction for |r| > 0.3, which is worth less than
 * the float rounding after it). */
static inline vd kernel_sin(vd r)
{
    const vd z = mul(r, r), v = mul(z, r);
    vd p = add(cd(-2.50507602534068634195e-08), mul(z, cd(1.58969099521155010221e-10)));
    p = add(cd(2.75573137070700676789e-06), mul(z, p));
    p = add(cd(-1.98412698298579493134e-04), mul(z, p));
    p = add(cd(8.33333333332248946124e-03), mul(z, p));
    return add(r, mul(v, add(cd(-1.66666666666666324348e-01), mul(z, p))));
}

static inline vd kernel_cos(vd r)
{
    const vd z = mul(r, r);
    vd p = add(cd(2.08757232129817482790e-09), mul(z, cd(-1.13596475577881948265e-11)));
    p = add(cd(-2.75573143513906633035e-07), mul(z, p));
    p = add(cd(2.48015872894767294178e-05), mul(z, p));
    p = add(cd(-1.38888888888741095749e-03), mul(z, p));
    p = add(cd(4.16666666666666019037e-02), mul(z, p));
    return sub(cd(1.0), sub(mul(cd(0.5), z), mul(z, mul(z, p))));
}

/* x - k pi/2 with k the nearest whole number, and k's last two bits (the
 * quadrant), for |x| < 2^20 (Cody and Waite's reduction with fdlibm's two
 * parts of pi/2: k * pio2_1 is exact). */
static inline vd reduce_pio2(vd x, __m256i *quadrant)
{
    const vd k = _mm256_round_pd(mul(x, cd(6.36619772367581382433e-01)),
                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    *quadrant = whole_to_i64(k);
    return sub(sub(x, mul(k, cd(1.57079632673412561417e+00))), mul(k, cd(6.07710050650619224932e-11)));
}

static inline vd quadrant_is(__m256i quadrant, long long bit)
{
    const __m256i b = _mm256_set1_epi64x(bit);
    return _mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(quadrant, b), b));
}

static inline vd vsin(vd x)
{
    __m256i q;
    const vd r = reduce_pio2(x, &q);
    const vd s = sel(kernel_sin(r), kernel_cos(r), quadrant_is(q, 1));
    return _mm256_xor_pd(s, _mm256_and_pd(quadrant_is(q, 2), cd(-0.0)));
}

static inline vd vcos(vd x)
{
    __m256i q;
    const vd r = reduce_pio2(x, &q);
    const vd c = sel(kernel_cos(r), kernel_sin(r), quadrant_is(q, 1));
    /* quadrants 1 and 2 negative: bit 0 xor bit 1 */
    const vd negative = _mm256_xor_pd(quadrant_is(q, 1), quadrant_is(q, 2));
    return _mm256_xor_pd(c, _mm256_and_pd(negative, cd(-0.0)));
}

/* exp(x) for -700 < x < 700 (fdlibm's __ieee754_exp). */
static inline vd vexp(vd x)
{
    const vd k = _mm256_round_pd(mul(x, cd(1.44269504088896338700e+00)),
                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const vd hi = sub(x, mul(k, cd(6.93147180369123816490e-01)));
    const vd lo = mul(k, cd(1.90821492927058770002e-10));
    const vd r = sub(hi, lo);
    const vd t = mul(r, r);
    vd p = add(cd(-1.65339022054652515390e-06), mul(t, cd(4.13813679705723846039e-08)));
    p = add(cd(6.61375632143793436117e-05), mul(t, p));
    p = add(cd(-2.77777777770155933842e-03), mul(t, p));
    p = add(cd(1.66666666666666019037e-01), mul(t, p));
    const vd c = sub(r, mul(t, p));
    const vd y = sub(cd(1.0), sub(sub(lo, dvd(mul(r, c), sub(cd(2.0), c))), hi));
    /* y * 2^k, by adding k to y's exponent */
    return _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(y), _mm256_slli_epi64(whole_to_i64(k), 52)));
}

/* atan2(y, x), not both 0 (fdlibm's __ieee754_atan2 and atan). */
static inline vd vatan2(vd y, vd x)
{
    const vd t = dvd(absd(y), absd(x)); /* +inf where x is 0 */
    /* fdlibm's intervals: t below 7/16, 11/16, 19/16, 39/16, and above */
    const vd i0 = _mm256_cmp_pd(t, cd(0.4375), _CMP_GE_OQ);
    const vd i1 = _mm256_cmp_pd(t, cd(0.6875), _CMP_GE_OQ);
    const vd i2 = _mm256_cmp_pd(t, cd(1.1875), _CMP_GE_OQ);
    const vd i3 = _mm256_cmp_pd(t, cd(2.4375), _CMP_GE_OQ);
    vd num = t, den = cd(1.0);
    num = sel(num, sub(mul(cd(2.0), t), cd(1.0)), i0);
    den = sel(den, add(cd(2.0), t), i0);
    num = sel(num, sub(t, cd(1.0)), i1);
    den = sel(den, add(t, cd(1.0)), i1);
    num = sel(num, sub(t, cd(1.5)), i2);
    den = sel(den, add(cd(1.0), mul(cd(1.5), t)), i2);
    num = sel(num, cd(-1.0), i3);
    den = sel(den, t, i3);
    const vd u = dvd(num, den);
    const vd z = mul(u, u), w = mul(z, z);
    vd s1 = add(cd(4.97687799461593236017e-02), mul(w, cd(1.62858201153657823623e-02)));
    s1 = add(cd(6.66107313738753120669e-02), mul(w, s1));
    s1 = add(cd(9.09088713343650656196e-02), mul(w, s1));
    s1 = add(cd(1.42857142725034663711e-01), mul(w, s1));
    s1 = mul(z, add(cd(3.33333333333329318027e-01), mul(w, s1)));
    vd s2 = add(cd(-5.83357013379057348645e-02), mul(w, cd(-3.65315727442169155270e-02)));
    s2 = add(cd(-7.69187620504482999495e-02), mul(w, s2));
    s2 = add(cd(-1.11111104054623557880e-01), mul(w, s2));
    s2 = mul(w, add(cd(-1.99999999998764832476e-01), mul(w, s2)));
    const vd us = mul(u, add(s1, s2));
    vd hi = sel(cd(0.0), cd(4.63647609000806093515e-01), i0), lo = sel(cd(0.0), cd(2.26987774529616870924e-17), i0);
    hi = sel(hi, cd(7.85398163397448278999e-01), i1);
    lo = sel(lo, cd(3.06161699786838301793e-17), i1);
    hi = sel(hi, cd(9.82793723247329054082e-01), i2);
    lo = sel(lo, cd(1.39033110312309984516e-17), i2);
    hi = sel(hi, cd(1.57079632679489655800e+00), i3);
    lo = sel(lo, cd(6.12323399573676603587e-17), i3);
    const vd a = sel(sub(u, us), sub(hi, sub(sub(us, lo), u)), i0); /* atan(t) */
    /* the quadrant: x < 0 gives pi - a, y < 0 negates (x = -0 counts as
     * x = 0, pi/2, as in fdlibm) */
    const vd x_negative = _mm256_cmp_pd(x, cd(0.0), _CMP_LT_OQ);
    const vd r = sel(a, sub(cd(3.1415926535897931160E+00), sub(a, cd(1.2246467991473531772E-16))), x_negative);
    return _mm256_or_pd(r, _mm256_and_pd(y, cd(-0.0)));
}

/* get_h_prime(): the hue angle in [0, 2 pi), 0 for a grey. */
static inline vf h_prime(vf x, vf y)
{
    vf hue = to_f(vatan2(to_d(x), to_d(y)));
    hue = self(hue, to_f(add(to_d(hue), cd(2. * M_PI))), _mm_cmplt_ps(hue, cf(0.0f)));
    const vf grey = _mm_and_ps(_mm_cmpeq_ps(x, cf(0.0f)), _mm_cmpeq_ps(y, cf(0.0f)));
    return _mm_andnot_ps(grey, hue);
}

/* x^7 by products: within two ulps of pow(x, 7) */
static inline vd pow7(vd x)
{
    const vd x2 = mul(x, x), x4 = mul(x2, x2);
    return mul(mul(x4, x2), x);
}

static inline vd square_sum_2(vd x, vd y) { return add(mul(x, x), mul(y, y)); }

static inline vf ciede2000_4(vf l1, vf a1, vf b1, vf l2, vf a2, vf b2, vf k25_7)
{
    const vf two = cf(2.0f);
    const vf delta_l_prime = _mm_sub_ps(l2, l1);
    const vf l_bar = _mm_div_ps(_mm_add_ps(l1, l2), two);
    const vf c1 = to_f(_mm256_sqrt_pd(square_sum_2(to_d(a1), to_d(b1))));
    const vf c2 = to_f(_mm256_sqrt_pd(square_sum_2(to_d(a2), to_d(b2))));
    const vf c_bar = _mm_div_ps(_mm_add_ps(c1, c2), two);
    const vd c_bar_7 = pow7(to_d(c_bar));
    const vd g = sub(cd(1.0), _mm256_sqrt_pd(dvd(c_bar_7, add(c_bar_7, cd(6103515625.0)))));
    const vf a_prime_1 = to_f(add(to_d(a1), mul(to_d(_mm_div_ps(a1, two)), g)));
    const vf a_prime_2 = to_f(add(to_d(a2), mul(to_d(_mm_div_ps(a2, two)), g)));
    const vf c_prime_1 = to_f(_mm256_sqrt_pd(square_sum_2(to_d(a_prime_1), to_d(b1))));
    const vf c_prime_2 = to_f(_mm256_sqrt_pd(square_sum_2(to_d(a_prime_2), to_d(b2))));
    const vf c_bar_prime = _mm_div_ps(_mm_add_ps(c_prime_1, c_prime_2), two);
    const vf delta_c_prime = _mm_sub_ps(c_prime_2, c_prime_1);
    const vd l_offset = to_d(_mm_sub_ps(l_bar, cf(50.0f)));
    const vd l_offset_2 = mul(l_offset, l_offset);
    const vf s_sub_l = to_f(add(cd(1.), dvd(mul(cd(0.015), l_offset_2), _mm256_sqrt_pd(add(cd(20.0), l_offset_2)))));
    const vf s_sub_c = to_f(add(cd(1.), mul(cd(0.045), to_d(c_bar_prime))));
    const vf h_prime_1 = h_prime(b1, a_prime_1);
    const vf h_prime_2 = h_prime(b2, a_prime_2);

    /* get_delta_h_prime() */
    const vf h_diff = _mm_sub_ps(h_prime_2, h_prime_1);
    const vd h_diff_d = to_d(h_diff);
    const vd near = _mm256_cmp_pd(to_d(absf(h_diff)), cd(M_PI), _CMP_LE_OQ);
    const vf h2_le_h1 = _mm_cmple_ps(h_prime_2, h_prime_1);
    vf delta_h_prime = self(to_f(sub(h_diff_d, cd(2. * M_PI))), to_f(add(h_diff_d, cd(2. * M_PI))), h2_le_h1);
    delta_h_prime = self(delta_h_prime, h_diff, mask_to_f(near));
    const vf grey = _mm_or_ps(_mm_cmpeq_ps(c1, cf(0.0f)), _mm_cmpeq_ps(c2, cf(0.0f)));
    delta_h_prime = _mm_andnot_ps(grey, delta_h_prime);

    const vf delta_upcase_h_prime =
        to_f(mul(mul(cd(2.0), _mm256_sqrt_pd(to_d(_mm_mul_ps(c_prime_1, c_prime_2)))),
                 vsin(dvd(to_d(delta_h_prime), cd(2.0)))));

    /* get_upcase_h_bar_prime() */
    const vd h_sum = to_d(_mm_add_ps(h_prime_1, h_prime_2));
    const vd far = _mm256_cmp_pd(to_d(absf(_mm_sub_ps(h_prime_1, h_prime_2))), cd(M_PI), _CMP_GT_OQ);
    const vf upcase_h_bar_prime = to_f(sel(dvd(h_sum, cd(2.0)), dvd(add(h_sum, cd(2.0 * M_PI)), cd(2.0)), far));
    const vd h = to_d(upcase_h_bar_prime);

    /* get_upcase_t() */
    vd t = sub(cd(1.0), mul(cd(0.17), vcos(sub(h, cd(M_PI / 6.0)))));
    t = add(t, mul(cd(0.24), vcos(mul(cd(2.0), h))));
    t = add(t, mul(cd(0.32), vcos(add(mul(cd(3.0), h), cd(M_PI / 30.0)))));
    t = sub(t, mul(cd(0.20), vcos(sub(mul(cd(4.0), h), cd(7.0 * M_PI / 20.0)))));
    const vf upcase_t = to_f(t);
    const vf s_sub_upcase_h = to_f(add(cd(1.0), mul(mul(cd(0.015), to_d(c_bar_prime)), to_d(upcase_t))));

    /* get_r_sub_t(): powf(c, 7) as the float of the double product, and
     * powf(d, 2) as the float of the exact double square (both what a
     * correctly rounded powf gives, but for the product's rare ties) */
    const vf degrees_of_h = to_f(mul(h, cd(180.0 / M_PI)));
    const vf degrees = to_f(mul(sub(to_d(degrees_of_h), cd(275.0)), cd(1.0 / 25.0)));
    const vf c7 = to_f(pow7(to_d(c_bar_prime)));
    const vf ratio = _mm_div_ps(c7, _mm_add_ps(c7, k25_7));
    const vd degrees_d = to_d(degrees);
    const vf degrees_2 = to_f(mul(degrees_d, degrees_d));
    const vf angle = to_f(mul(cd(60.0), vexp(to_d(_mm_xor_ps(degrees_2, cf(-0.0f))))));
    const vf radians = to_f(mul(to_d(angle), cd(M_PI / 180.0)));
    const vf r_sub_t = to_f(mul(mul(cd(-2.0), _mm256_sqrt_pd(to_d(ratio))), vsin(to_d(radians))));

    /* ksub: 0.65, 1, 4 */
    const vf lightness = _mm_div_ps(delta_l_prime, _mm_mul_ps(cf(0.65f), s_sub_l));
    const vf chroma = _mm_div_ps(delta_c_prime, _mm_mul_ps(cf(1.0f), s_sub_c));
    const vf hue = _mm_div_ps(delta_upcase_h_prime, _mm_mul_ps(cf(4.0f), s_sub_upcase_h));
    const vd ld = to_d(lightness), cdd = to_d(chroma), hd = to_d(hue);
    const vd squares = add(add(mul(ld, ld), mul(cdd, cdd)), mul(hd, hd));
    return to_f(_mm256_sqrt_pd(add(squares, to_d(_mm_mul_ps(_mm_mul_ps(r_sub_t, chroma), hue)))));
}

/* ----------------------- dE00, the quick way ----------------------- */

/*
 * A number that ciede2000() rounds to float need not be calculated its way, only
 * so well that it rounds to the same float. It does, unless it lies next to the
 * middle between two floats. So every such number here is checked, and a block of
 * pixels with one too near a middle (1 block in 500) is done again the reference
 * way. What ciede2000() calculates from floats with a single rounding, or
 * exactly, is calculated the same way here and needs no check.
 *
 * The steps are short loops over the pixels of a block: the CPU works on many
 * pixels at once instead of waiting for one pixel's long chain of results.
 */
#define BLOCK 64
#define EACH_FOUR(i, n) for (unsigned i = 0; i < (n); i += 4)
#define EACH_EIGHT(i, n) for (unsigned i = 0; i < (n); i += 8)

typedef __m256 vf8; /* eight floats */

static inline vf8 cf8(float x) { return _mm256_set1_ps(x); }
static inline vf8 load_f8(const float *p) { return _mm256_loadu_ps(p); }
static inline vd load_d(const float *p) { return _mm256_cvtps_pd(_mm_loadu_ps(p)); }
/* From the doubles, not from floats just stored four at a time: a load waits for
 * both stores that it spans. */
static inline vf8 to_f8(const double *p)
{
    const vf low = to_f(_mm256_loadu_pd(p)), high = to_f(_mm256_loadu_pd(p + 4));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(low), high, 1);
}
static inline vd add_product(vd c, vd a, vd b) { return _mm256_fmadd_pd(a, b, c); }       /* c + a * b */
static inline vd subtract_product(vd c, vd a, vd b) { return _mm256_fnmadd_pd(a, b, c); } /* c - a * b */
static inline vd where(vd mask, vd x) { return _mm256_and_pd(mask, x); }                  /* else 0 */
static inline vd sign_of(vd x) { return _mm256_and_pd(x, cd(-0.0)); }                     /* its sign bit */
static inline vf8 average(const float *a, const float *b, unsigned i)
{
    return _mm256_mul_ps(_mm256_add_ps(load_f8(a + i), load_f8(b + i)), cf8(0.5f));
}

/* c[0] + c[1] x + c[2] x^2 + ... */
static inline vd polynomial(vd x, const double *c, int terms)
{
    vd p = cd(c[terms - 1]);
    for (int k = terms - 2; k >= 0; k--) p = add_product(cd(c[k]), x, p);
    return p;
}

/* A float lacks the last 29 of a double's bits: they are 2^28 in the middle
 * between two floats. MARGIN, in units of the last bit, is more than a number
 * here differs from the reference way's. */
#define MARGIN 512

/* The least distance of the checked numbers from where the margin below a middle
 * begins: in the low half of each 64 bits, the high half is of no use. Each step
 * has its own, so that no AVX register lives across a call: GCC for Windows with
 * an assembler older than binutils 2.38 (libvmaf/meson.build) would save it on the
 * stack as if that were aligned to 32 bytes, and crash. */
typedef __m256i Nearest;
#define NOTHING_NEAR _mm256_set1_epi32(-1)

static inline Nearest check(Nearest nearest, vd x)
{
    const __m256i distance = _mm256_add_epi32(_mm256_castpd_si256(x), _mm256_set1_epi64x(MARGIN - (1 << 28)));
    return _mm256_min_epu32(nearest, _mm256_and_si256(distance, _mm256_set1_epi64x((1 << 29) - 1)));
}

static inline int is_in_doubt(Nearest nearest)
{
    const __m256i in_margin = _mm256_cmpgt_epi32(_mm256_set1_epi64x(2 * MARGIN), nearest);
    return _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_slli_epi64(in_margin, 32))) != 0;
}

/* 1 / sqrt(x) to 22 bits, for x from 10^-37 on; below (a length or root next to 0,
 * which changes no dE00) that of 10^-37 */
static inline vf8 inverse_root(vf8 x)
{
    x = _mm256_max_ps(x, cf8(1e-37f));
    const vf8 r = _mm256_rsqrt_ps(x); /* 11 bits */
    /* with h = (1 - x r^2) / 2 it is r / sqrt(1 - 2 h) = r (1 + h + 3 h^2 / 2 + ...) */
    const vf8 h = _mm256_fnmadd_ps(_mm256_mul_ps(x, r), _mm256_mul_ps(r, cf8(0.5f)), cf8(0.5f));
    return _mm256_fmadd_ps(_mm256_mul_ps(r, h), _mm256_fmadd_ps(h, cf8(1.5f), cf8(1.0f)), r);
}

/* y / sqrt(x) to 45 bits, from r = inverse_root(x) and y r */
static inline vd refine(vd yr, vd x, vd r)
{
    const vd e = subtract_product(cd(1.0), mul(x, r), r);
    return add_product(yr, mul(yr, cd(0.5)), e);
}

static inline vd root(vd x, vd r) { return refine(mul(x, r), x, r); }

/* out = sqrt(x^2 + y^2) */
static int lengths(float *out, const float *x, const float *y, unsigned n)
{
    float r[BLOCK];
    Nearest nearest = NOTHING_NEAR;
    EACH_EIGHT(i, n) {
        const vf8 y2 = _mm256_mul_ps(load_f8(y + i), load_f8(y + i));
        _mm256_storeu_ps(r + i, inverse_root(_mm256_fmadd_ps(load_f8(x + i), load_f8(x + i), y2)));
    }
    EACH_FOUR(i, n) {
        /* a float's square is exact, so this rounds as square_sum_2() */
        const vd xd = load_d(x + i), yd = load_d(y + i);
        const vd length = root(add_product(mul(yd, yd), xd, xd), load_d(r + i));
        nearest = check(nearest, length);
        _mm_storeu_ps(out + i, to_f(length));
    }
    return is_in_doubt(nearest);
}

/* a_prime = a (1 + g / 2) of both colours, with g = 1 - sqrt(c^7 / (c^7 + 25^7))
 * = 1 - c^7 / sqrt(c^7 (c^7 + 25^7)) */
static int a_primes(float *const a_prime[2], const float *const a[2], float *const c[2], unsigned n)
{
    const double k25_7 = 6103515625.0;
    float r[BLOCK];
    double c_bar_7[BLOCK], product[BLOCK], factor[BLOCK];
    Nearest nearest = NOTHING_NEAR;
    EACH_FOUR(i, n) {
        const vf c_bar = _mm_mul_ps(_mm_add_ps(_mm_loadu_ps(c[0] + i), _mm_loadu_ps(c[1] + i)), cf(0.5f));
        /* at most 10^19 (c_bar 520, which only samples above the bit depth reach): the
         * ratio is 1 from there on, and the product stays within float */
        const vd c7 = _mm256_min_pd(pow7(to_d(c_bar)), cd(1e19));
        _mm256_storeu_pd(c_bar_7 + i, c7);
        _mm256_storeu_pd(product + i, mul(c7, add(c7, cd(k25_7))));
    }
    EACH_EIGHT(i, n)
        _mm256_storeu_ps(r + i, inverse_root(to_f8(product + i)));
    EACH_FOUR(i, n) {
        const vd r4 = load_d(r + i);
        const vd ratio = refine(mul(_mm256_loadu_pd(c_bar_7 + i), r4), _mm256_loadu_pd(product + i), r4);
        _mm256_storeu_pd(factor + i, subtract_product(cd(1.5), ratio, cd(0.5)));
    }
    EACH_FOUR(i, n) {
        for (int k = 0; k < 2; k++) {
            const vd a4 = mul(load_d(a[k] + i), _mm256_loadu_pd(factor + i));
            nearest = check(nearest, a4);
            _mm_storeu_ps(a_prime[k] + i, to_f(a4));
        }
    }
    return is_in_doubt(nearest);
}

/* h = get_h_prime(b, a_prime) */
static int h_primes(float *h, const float *b, const float *a_prime, unsigned n)
{
    /* atan(u) / u for |u| <= tan(pi / 8), in powers of u^2 */
    static const double atan_terms[] = {
        0.9999999999999744, -0.33333333330887344, 0.1999999961507072,
        -0.14285690894931077, 0.1111039576272885, -0.09078524542911086,
        0.07564611139756448, -0.05877744737890311, 0.030709418315967803,
    };
    const vd eighth_turn = cd(M_PI / 4);
    double tangent[BLOCK], start[BLOCK], angle[BLOCK];
    Nearest nearest = NOTHING_NEAR;
    /* The angle of (x, y), x and y not negative, is that of the axis or diagonal
     * next to it (start) and the rest, whose tangent is (y - x) / (y + x) from
     * the diagonal, y / x from the x axis and -x / y from the y axis. */
    EACH_FOUR(i, n) {
        const vd y = absd(load_d(b + i)), signed_x = load_d(a_prime + i), x = absd(signed_x);
        const vd not_x_axis = _mm256_cmp_pd(y, mul(x, cd(0.41421356237309503)), _CMP_GT_OQ); /* tan(pi / 8) */
        const vd not_y_axis = _mm256_cmp_pd(y, mul(x, cd(2.4142135623730951)), _CMP_LE_OQ);  /* tan(3 pi / 8) */
        const vd num = sub(where(not_y_axis, y), where(not_x_axis, x));
        const vd den = add(where(not_y_axis, x), where(not_x_axis, y));
        const vd from = add(where(not_x_axis, eighth_turn), _mm256_andnot_pd(not_y_axis, eighth_turn));
        /* with -x it is pi less the angle */
        _mm256_storeu_pd(start + i, sel(from, sub(cd(M_PI), from), signed_x));
        const vd turned_num = _mm256_xor_pd(num, sign_of(signed_x));
        _mm256_storeu_pd(tangent + i, dvd(turned_num, _mm256_max_pd(den, cd(1e-300)))); /* 0 for (0, 0) */
    }
    EACH_FOUR(i, n) {
        const vd u = _mm256_loadu_pd(tangent + i);
        const vd atan_by_u = polynomial(mul(u, u), atan_terms, 9);
        _mm256_storeu_pd(angle + i, add_product(_mm256_loadu_pd(start + i), u, atan_by_u));
    }
    /* With -y it is 2 pi less the angle, as ciede.c has it: rounded to float before */
    EACH_FOUR(i, n) {
        const vd upper = _mm256_loadu_pd(angle + i);
        nearest = check(nearest, upper);
        const vf rounded = to_f(upper);
        const vf lower = to_f(sub(cd(2. * M_PI), to_d(rounded)));
        _mm_storeu_ps(h + i, self(rounded, lower, _mm_cmplt_ps(_mm_loadu_ps(b + i), cf(0.0f))));
    }
    return is_in_doubt(nearest);
}

/* get_delta_h_prime() of the hue angles h and the chromas c, and
 * get_upcase_h_bar_prime() */
static void hues(float *delta_h, float *h_bar, float *const h[2], float *const c[2], unsigned n)
{
    const vd turn = cd(2. * M_PI);
    EACH_FOUR(i, n) {
        const vf h1 = _mm_loadu_ps(h[0] + i), h2 = _mm_loadu_ps(h[1] + i);
        const vd difference = to_d(_mm_sub_ps(h2, h1)), sum = to_d(_mm_add_ps(h1, h2));
        const vd apart = _mm256_cmp_pd(absd(difference), cd(M_PI), _CMP_GT_OQ);
        const vd other_way = sub(difference, _mm256_or_pd(turn, sign_of(difference)));
        const vf grey = _mm_or_ps(_mm_cmpeq_ps(_mm_loadu_ps(c[0] + i), cf(0.0f)),
                                  _mm_cmpeq_ps(_mm_loadu_ps(c[1] + i), cf(0.0f)));
        _mm_storeu_ps(delta_h + i, _mm_andnot_ps(grey, to_f(sel(difference, other_way, apart))));
        _mm_storeu_ps(h_bar + i, to_f(mul(add(sum, where(apart, turn)), cd(0.5))));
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

/* delta_upcase_h_prime = 2 sqrt(c[0] c[1]) sin(delta_h / 2) */
static int delta_upcase_h_primes(float *out, const float *delta_h, float *const c[2], unsigned n)
{
    float product[BLOCK], r[BLOCK];
    double sine[BLOCK];
    Nearest nearest = NOTHING_NEAR;
    EACH_EIGHT(i, n) {
        const vf8 p = _mm256_mul_ps(load_f8(c[0] + i), load_f8(c[1] + i));
        _mm256_storeu_ps(product + i, p);
        _mm256_storeu_ps(r + i, inverse_root(p));
    }
    EACH_FOUR(i, n) {
        const vd x = mul(load_d(delta_h + i), cd(0.5));
        _mm256_storeu_pd(sine + i, sine_of(x, mul(x, x)));
    }
    EACH_FOUR(i, n) {
        const vd c_mean = root(load_d(product + i), load_d(r + i));
        const vd chord = mul(add(c_mean, c_mean), _mm256_loadu_pd(sine + i));
        nearest = check(nearest, chord);
        _mm_storeu_ps(out + i, to_f(chord));
    }
    return is_in_doubt(nearest);
}

/* Added to a small number it leaves a whole number in the last bits of the double:
 * 2^52 + 2^51 */
#define ROUND_TO_WHOLE 6755399441055744.0

/* get_upcase_t() from h's cosine c and sine s alone: by cos(a + b) = cos a cos b -
 * sin a sin b, cos 2h = 2 c^2 - 1, cos 3h = 4 c^3 - 3 c, sin 3h = s (4 c^2 - 1),
 * cos 4h = 8 c^4 - 8 c^2 + 1 and sin 4h = s (8 c^3 - 4 c) it is p(c) + s q(c). */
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
    EACH_FOUR(i, n) {
        /* h = k pi + x; for an odd k both change their sign */
        const vd h = load_d(h_bar + i);
        const vd k = add_product(cd(ROUND_TO_WHOLE), h, cd(1 / M_PI));
        const vd x = subtract_product(h, sub(k, cd(ROUND_TO_WHOLE)), cd(M_PI)), x2 = mul(x, x);
        const vd sign = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_castpd_si256(k), 63));
        _mm256_storeu_pd(cosine + i, _mm256_xor_pd(polynomial(x2, cos_terms, 8), sign));
        _mm256_storeu_pd(sine + i, _mm256_xor_pd(sine_of(x, x2), sign));
    }
    EACH_FOUR(i, n) {
        const vd c = _mm256_loadu_pd(cosine + i), s = _mm256_loadu_pd(sine + i);
        const vd sum = add_product(polynomial(c, p, 5), s, polynomial(c, q, 4));
        nearest = check(nearest, sum);
        _mm_storeu_ps(t + i, to_f(sum));
    }
    return is_in_doubt(nearest);
}

/* get_r_sub_t()'s angle: 60 exp(-d^2) degrees, in radians. powf(d, 2) is the float
 * product. */
static int rotations(float *radians, const float *h_bar, unsigned n)
{
    static const double exp_terms[] = { /* 60 exp(x) for |x| <= ln(2) / 2 */
        60.00000000000077, 59.99999999999356, 29.99999999967453, 10.000000000696605, 2.500000021960858,
        0.4999999801607251, 0.08333281676683119, 0.011904957883346393, 0.0014930415926095839, 0.000164893147976004,
    };
    float d2[BLOCK];
    Nearest nearest = NOTHING_NEAR;
    EACH_FOUR(i, n) {
        const vd degrees_of_h = to_d(to_f(mul(load_d(h_bar + i), cd(180.0 / M_PI))));
        const vf d = to_f(mul(sub(degrees_of_h, cd(275.0)), cd(1.0 / 25.0)));
        _mm_storeu_ps(d2 + i, _mm_mul_ps(d, d));
    }
    EACH_FOUR(i, n) {
        /* -d^2 = k ln(2) + x, ln(2) in two parts */
        const vd square = load_d(d2 + i);
        const vd k = subtract_product(cd(ROUND_TO_WHOLE), square, cd(1.44269504088896338700e+00));
        const vd whole = sub(k, cd(ROUND_TO_WHOLE));
        const vd rest = subtract_product(sub(cd(0.0), square), whole, cd(6.93147180369123816490e-01));
        const vd x = subtract_product(rest, whole, cd(1.90821492927058770002e-10));
        const __m256i without_k = _mm256_castpd_si256(polynomial(x, exp_terms, 10));
        const __m256i with_k = _mm256_add_epi64(without_k, _mm256_slli_epi64(_mm256_castpd_si256(k), 52));
        /* An angle below 60 exp(-40) is taken as 0: it adds less than a quarter of
         * the last bit to the dE00's sum of squares, which changes nothing. */
        const vd angle = where(_mm256_cmp_pd(square, cd(40.0), _CMP_LE_OQ), _mm256_castsi256_pd(with_k));
        nearest = check(nearest, angle);
        _mm_storeu_ps(radians + i, to_f(mul(to_d(to_f(angle)), cd(M_PI / 180.0))));
    }
    return is_in_doubt(nearest);
}

/* get_r_sub_t(): powf(c, 7) as the float of the double product, as in the reference
 * way */
static int r_sub_ts(float *r_sub_t, const float *c_bar, const float *h_bar, float k25_7, unsigned n)
{
    static const double sin_terms[] = { /* for |x| <= pi / 3 */
        -0.16666666666664987, 0.00833333333309258, -0.0001984126971137639,
        2.755728574698968e-06, -2.5047667600060798e-08, 1.576605787997763e-10,
    };
    float radians[BLOCK], ratio[BLOCK], r[BLOCK];
    double sine[BLOCK], c_bar_7[BLOCK];
    const int in_doubt = rotations(radians, h_bar, n);
    Nearest nearest = NOTHING_NEAR;
    EACH_FOUR(i, n) {
        const vd x = load_d(radians + i), x2 = mul(x, x);
        _mm256_storeu_pd(sine + i, add_product(x, mul(x, x2), polynomial(x2, sin_terms, 6)));
    }
    EACH_FOUR(i, n)
        _mm256_storeu_pd(c_bar_7 + i, pow7(load_d(c_bar + i)));
    EACH_EIGHT(i, n) {
        const vf8 c7 = to_f8(c_bar_7 + i), quotient = _mm256_div_ps(c7, _mm256_add_ps(c7, cf8(k25_7)));
        _mm256_storeu_ps(ratio + i, quotient);
        _mm256_storeu_ps(r + i, inverse_root(quotient));
    }
    EACH_FOUR(i, n) {
        const vd minus_2_roots = mul(root(load_d(ratio + i), load_d(r + i)), cd(-2.0));
        const vd product = mul(minus_2_roots, _mm256_loadu_pd(sine + i));
        nearest = check(nearest, product);
        _mm_storeu_ps(r_sub_t + i, to_f(product));
    }
    return in_doubt | is_in_doubt(nearest);
}

/* s_sub_l = 1 + 0.015 x / sqrt(20 + x), with x = (l_bar - 50)^2 */
static int s_sub_ls(float *s_sub_l, const float *l1, const float *l2, unsigned n)
{
    float offset[BLOCK], r[BLOCK];
    Nearest nearest = NOTHING_NEAR;
    EACH_EIGHT(i, n) {
        const vf8 o = _mm256_sub_ps(average(l1, l2, i), cf8(50.0f));
        _mm256_storeu_ps(offset + i, o);
        _mm256_storeu_ps(r + i, inverse_root(_mm256_fmadd_ps(o, o, cf8(20.0f))));
    }
    EACH_FOUR(i, n) {
        const vd o = load_d(offset + i), x = mul(o, o), r4 = load_d(r + i);
        const vd sum = add(cd(1.0), refine(mul(mul(x, cd(0.015)), r4), add(x, cd(20.0)), r4));
        nearest = check(nearest, sum);
        _mm_storeu_ps(s_sub_l + i, to_f(sum));
    }
    return is_in_doubt(nearest);
}

/* de00 = sqrt(lightness^2 + chroma^2 + hue^2 + r_sub_t chroma hue) */
static int differences(float *de00, const float *lightness, const float *chroma, const float *hue,
                       const float *r_sub_t, unsigned n)
{
    float rotation[BLOCK], r[BLOCK];
    double sum[BLOCK];
    Nearest nearest = NOTHING_NEAR;
    EACH_EIGHT(i, n) {
        const vf8 product = _mm256_mul_ps(load_f8(r_sub_t + i), load_f8(chroma + i));
        _mm256_storeu_ps(rotation + i, _mm256_mul_ps(product, load_f8(hue + i)));
    }
    EACH_FOUR(i, n) {
        /* a float's square is exact, so this rounds as square_sum_3() */
        const vd l = load_d(lightness + i), c = load_d(chroma + i), h = load_d(hue + i);
        const vd squares = add_product(add_product(mul(l, l), c, c), h, h);
        _mm256_storeu_pd(sum + i, add(squares, load_d(rotation + i)));
    }
    EACH_EIGHT(i, n)
        _mm256_storeu_ps(r + i, inverse_root(to_f8(sum + i)));
    EACH_FOUR(i, n) {
        const vd length = root(_mm256_loadu_pd(sum + i), load_d(r + i));
        nearest = check(nearest, length);
        _mm_storeu_ps(de00 + i, to_f(length));
    }
    return is_in_doubt(nearest);
}

/* ciede2000() of a block of up to BLOCK pixels, its results named as there. Returns
 * whether a pixel is in doubt. */
static int quick_block(const float *const lab[6], unsigned n, float k25_7, float *de00)
{
    float c1[BLOCK], c2[BLOCK], a_prime_1[BLOCK], a_prime_2[BLOCK], c_prime_1[BLOCK], c_prime_2[BLOCK];
    float h_prime_1[BLOCK], h_prime_2[BLOCK], delta_h_prime[BLOCK], upcase_h_bar_prime[BLOCK];
    float c_bar_prime[BLOCK], s_sub_l[BLOCK], upcase_t[BLOCK], delta_upcase_h_prime[BLOCK], r_sub_t[BLOCK];
    float s_sub_c[BLOCK], s_sub_upcase_h[BLOCK], lightness[BLOCK], chroma[BLOCK], hue[BLOCK];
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
    EACH_FOUR(i, n) {
        const vd c_bar = load_d(c_bar_prime + i);
        _mm_storeu_ps(s_sub_c + i, to_f(add(cd(1.), mul(cd(0.045), c_bar))));
        _mm_storeu_ps(s_sub_upcase_h + i, to_f(add(cd(1.0), mul(mul(cd(0.015), c_bar), load_d(upcase_t + i)))));
    }
    EACH_EIGHT(i, n) {
        /* ksub: 0.65, 1 (left out: x * 1 is x), 4 */
        const vf8 delta_l = _mm256_sub_ps(load_f8(lab[3] + i), load_f8(lab[0] + i));
        const vf8 delta_c = _mm256_sub_ps(load_f8(c_prime_2 + i), load_f8(c_prime_1 + i));
        _mm256_storeu_ps(lightness + i, _mm256_div_ps(delta_l, _mm256_mul_ps(cf8(0.65f), load_f8(s_sub_l + i))));
        _mm256_storeu_ps(chroma + i, _mm256_div_ps(delta_c, load_f8(s_sub_c + i)));
        _mm256_storeu_ps(hue + i, _mm256_div_ps(load_f8(delta_upcase_h_prime + i),
                                                _mm256_mul_ps(cf8(4.0f), load_f8(s_sub_upcase_h + i))));
    }
    in_doubt |= differences(de00, lightness, chroma, hue, r_sub_t, n);
    return in_doubt;
}

void ciede2000_avx2(const float *const lab[6], unsigned n, float k25_7, float *de00)
{
    for (unsigned start = 0; start < n; start += BLOCK) {
        const float *const at[6] = { lab[0] + start, lab[1] + start, lab[2] + start,
                                     lab[3] + start, lab[4] + start, lab[5] + start };
        const unsigned m = n - start < BLOCK ? n - start : BLOCK;
        if (!quick_block(at, m, k25_7, de00 + start))
            continue;
        EACH_FOUR(i, m) {
            const vf out = ciede2000_4(_mm_loadu_ps(at[0] + i), _mm_loadu_ps(at[1] + i), _mm_loadu_ps(at[2] + i),
                                       _mm_loadu_ps(at[3] + i), _mm_loadu_ps(at[4] + i), _mm_loadu_ps(at[5] + i),
                                       cf(k25_7));
            _mm_storeu_ps(de00 + start + i, out);
        }
    }
}

/* --------------------------- Lab colours --------------------------- */

/*
 * ciede.c's get_lab_color() without pow: x^2.4 and the cube root are calculated
 * from x^(-1/5) and x^(-1/3), which need only multiplications, and start in float,
 * eight at a time.
 *
 * get_lab_color() rounds three numbers to float, the cube roots (xyz_to_lab_map),
 * and what follows is calculated the same way here. So a colour is the same if
 * those three round the same, and they do unless a number lies next to the middle
 * between two floats. Such a colour is left to get_lab_color() ("in doubt", one
 * in 10,000). That holds for every C library whose pow is good to about an ulp.
 * test/check_ciede_colors.c compares all colours of a bit depth.
 */

/* More than a cube root differs from ciede.c's, for samples within the bit depth */
#define DOUBT 0x1p-42

/* About x^(-1/n), from x's bits divided by n */
static inline vf8 root_start(vf8 x, float nth, float one)
{
    const vf8 bits = _mm256_cvtepi32_ps(_mm256_castps_si256(x));
    return _mm256_castsi256_ps(_mm256_cvtps_epi32(_mm256_fnmadd_ps(bits, cf8(nth), cf8(one))));
}

/* y (c0 + c1 e + c2 e^2 + c3 e^3), a polynomial fitted to (1 - e)^(-1/n) for the
 * start's e */
static inline vf8 root_step(vf8 y, vf8 e, float c0, float c1, float c2, float c3)
{
    vf8 p = _mm256_fmadd_ps(e, cf8(c3), cf8(c2));
    p = _mm256_fmadd_ps(e, p, cf8(c1));
    return _mm256_mul_ps(y, _mm256_fmadd_ps(e, p, cf8(c0)));
}

/* x^(-1/3) to 18 bits, with e = 1 - x y^3 */
static inline vf8 inverse_cube_root(vf8 x)
{
    const vf8 y = root_start(x, 1.0f / 3, 1419900954.7f);
    const vf8 e = _mm256_fnmadd_ps(_mm256_mul_ps(x, y), _mm256_mul_ps(y, y), cf8(1.0f));
    return root_step(y, e, 0.99999803f, 0.33332887f, 0.22373393f, 0.17447434f);
}

/* x^(-1/5) to 17 bits, with e = 1 - x y^5 */
static inline vf8 inverse_fifth_root(vf8 x)
{
    const vf8 y = root_start(x, 1.0f / 5, 1277905859.2f), y2 = _mm256_mul_ps(y, y);
    const vf8 e = _mm256_fnmadd_ps(_mm256_mul_ps(x, y), _mm256_mul_ps(y2, y2), cf8(1.0f));
    return root_step(y, e, 0.99999487f, 0.19998646f, 0.12170988f, 0.08993191f);
}

/* x^2.4 = (x x^(-1/5))^3. With y, about x^(-1/5), and e = 1 - x y^5 the exact one is
 * y (1 - e)^(-1/5) = y (1 + e / 5 + 3 e^2 / 25 + ...) */
static inline vd power_2_4(vd x, vd y)
{
    const vd y2 = mul(y, y), xy = mul(x, y);
    const vd e = subtract_product(cd(1.0), xy, mul(y2, y2));
    const vd x_4_5 = add_product(xy, mul(xy, e), add_product(cd(1.0 / 5.0), e, cd(3.0 / 25.0)));
    return mul(mul(x_4_5, x_4_5), x_4_5);
}

/* x^(1/3) = x (x^(-1/3))^2. With y, about x^(-1/3), and e = 1 - x y^3 it is
 * x y^2 (1 - e)^(-2/3) = x y^2 (1 + 2 e / 3 + 5 e^2 / 9 + ...) */
static inline vd cube_root(vd x, vd y)
{
    const vd xy2 = mul(mul(x, y), y);
    const vd e = subtract_product(cd(1.0), xy2, y);
    return add_product(xy2, mul(xy2, e), add_product(cd(2.0 / 3.0), e, cd(5.0 / 9.0)));
}

static inline vd load_samples(const uint16_t *samples, __m128i zero)
{
    const __m128i x = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)samples));
    return _mm256_cvtepi32_pd(_mm_sub_epi32(x, zero));
}

static void yuv_to_rgb(double rgb[3][BLOCK], const uint16_t *const yuv[3], unsigned bpc, unsigned n)
{
    const vd y_scale = cd(1.0 / (219 << (bpc - 8))), uv_scale = cd(1.0 / (224 << (bpc - 8)));
    const __m128i black = _mm_set1_epi32(16 << (bpc - 8)), grey = _mm_set1_epi32(128 << (bpc - 8));
    EACH_FOUR(i, n) {
        const vd y = mul(load_samples(yuv[0] + i, black), y_scale);
        const vd u = mul(load_samples(yuv[1] + i, grey), uv_scale);
        const vd v = mul(load_samples(yuv[2] + i, grey), uv_scale);
        _mm256_storeu_pd(rgb[0] + i, add_product(y, v, cd(1.28033)));
        _mm256_storeu_pd(rgb[1] + i, subtract_product(subtract_product(y, u, cd(0.21482)), v, cd(0.38059)));
        _mm256_storeu_pd(rgb[2] + i, add_product(y, u, cd(2.12798)));
    }
}

/* rgb_to_xyz_map() of one channel, in place. Its two formulas do not meet at the
 * limit: returns whether a colour lies next to it. */
static int linear_light(double *channel, unsigned n)
{
    const vd limit = cd(10. / 255.);
    vd nearest = cd(1.0);
    double x[BLOCK];
    float y[BLOCK];
    EACH_FOUR(i, n) {
        const vd c = _mm256_loadu_pd(channel + i);
        nearest = _mm256_min_pd(nearest, absd(sub(c, limit)));
        /* below the limit, where the power is not used, the limit's */
        _mm256_storeu_pd(x + i, add_product(cd(0.055 / 1.055), _mm256_max_pd(c, limit), cd(1.0 / 1.055)));
    }
    EACH_EIGHT(i, n)
        _mm256_storeu_ps(y + i, inverse_fifth_root(to_f8(x + i)));
    EACH_FOUR(i, n) {
        const vd c = _mm256_loadu_pd(channel + i), power = power_2_4(_mm256_loadu_pd(x + i), load_d(y + i));
        const vd above = _mm256_cmp_pd(c, limit, _CMP_GT_OQ);
        _mm256_storeu_pd(channel + i, sel(mul(c, cd(1.0 / 12.92)), power, above));
    }
    return _mm256_movemask_pd(_mm256_cmp_pd(nearest, cd(0x1p-40), _CMP_LT_OQ)) != 0;
}

/* xyz_to_lab_map() of r * red + g * green + b * blue, as float. in_doubt: all bits
 * set where the float is not sure. */
static void lab_map(float *mapped, double rgb[3][BLOCK], double red, double green, double blue, float *in_doubt,
                    unsigned n)
{
    const vd limit = cd(216.0 / 24389.0);
    double c[BLOCK], x[BLOCK], value[BLOCK];
    float y[BLOCK];
    EACH_FOUR(i, n) {
        const vd r = mul(_mm256_loadu_pd(rgb[0] + i), cd(red));
        const vd rg = add_product(r, _mm256_loadu_pd(rgb[1] + i), cd(green));
        const vd sum = add_product(rg, _mm256_loadu_pd(rgb[2] + i), cd(blue));
        _mm256_storeu_pd(c + i, sum);
        _mm256_storeu_pd(x + i, _mm256_max_pd(sum, limit));
    }
    EACH_EIGHT(i, n)
        _mm256_storeu_ps(y + i, inverse_cube_root(to_f8(x + i)));
    EACH_FOUR(i, n) {
        const vd sum = _mm256_loadu_pd(c + i), above = _mm256_cmp_pd(sum, limit, _CMP_GT_OQ);
        const vd curve = cube_root(_mm256_loadu_pd(x + i), load_d(y + i));
        const vd line = add_product(cd(16.0 / 116.0), sum, cd(24389.0 / 27.0 / 116.0));
        _mm256_storeu_pd(value + i, sel(line, curve, above));
    }
    EACH_FOUR(i, n) {
        const vd v = _mm256_loadu_pd(value + i);
        const vf low = to_f(sub(v, cd(DOUBT))), high = to_f(add(v, cd(DOUBT)));
        _mm_storeu_ps(mapped + i, low);
        _mm_storeu_ps(in_doubt + i, _mm_or_ps(_mm_loadu_ps(in_doubt + i), _mm_cmpneq_ps(low, high)));
    }
}

void lab_colors_avx2(const uint16_t *const yuv[3], unsigned n, unsigned bpc, float *const lab[3])
{
    double rgb[3][BLOCK];
    float x[BLOCK], y[BLOCK], z[BLOCK], in_doubt[BLOCK];
    int near_limit = 0;
    yuv_to_rgb(rgb, yuv, bpc, n);
    for (int k = 0; k < 3; k++)
        near_limit |= linear_light(rgb[k], n);
    EACH_FOUR(i, n)
        _mm_storeu_ps(in_doubt + i, _mm_castsi128_ps(_mm_set1_epi32(-near_limit)));
    lab_map(x, rgb, 0.4124564390896921 / 0.95047, 0.357576077643909 / 0.95047, 0.18043748326639894 / 0.95047,
            in_doubt, n);
    lab_map(y, rgb, 0.21267285140562248, 0.715152155287818, 0.07217499330655958, in_doubt, n);
    lab_map(z, rgb, 0.019333895582329317 / 1.08883, 0.119192025881303 / 1.08883, 0.9503040785363677 / 1.08883,
            in_doubt, n);
    EACH_FOUR(i, n) {
        const vd x4 = load_d(x + i), y4 = load_d(y + i), z4 = load_d(z + i);
        const vf l = to_f(sub(mul(y4, cd(116.0)), cd(16.0)));
        _mm_storeu_ps(lab[0] + i, _mm_or_ps(l, _mm_loadu_ps(in_doubt + i))); /* all bits set is a NaN */
        _mm_storeu_ps(lab[1] + i, to_f(mul(sub(x4, y4), cd(500.0))));
        _mm_storeu_ps(lab[2] + i, to_f(mul(sub(y4, z4), cd(200.0))));
    }
}

/* ---------------------- The pixels that differ --------------------- */

/* A plane's samples of eight pixels, from column j on; where the plane is half as
 * wide as the luma, each of its samples is two pixels'. */
static inline __m128i eight_samples(const uint8_t *row, unsigned j, int bytes, int halved)
{
    if (!halved && bytes == 2)
        return _mm_loadu_si128((const __m128i *)(row + 2 * j));
    if (!halved)
        return _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(row + j)));
    if (bytes == 2) {
        const __m128i four = _mm_loadl_epi64((const __m128i *)(row + j));
        return _mm_unpacklo_epi16(four, four);
    }
    int32_t four_bytes;
    memcpy(&four_bytes, row + j / 2, sizeof(four_bytes));
    const __m128i four = _mm_cvtsi32_si128(four_bytes);
    return _mm_cvtepu8_epi16(_mm_unpacklo_epi8(four, four));
}

/* pshufb's bytes that bring those of four 16-bit lanes whose bit is set in the
 * index to the front */
#define LANE(k) (0x0100ull + 0x0202ull * (k))
#define LANES(a, b, c, d) (LANE(a) | LANE(b) << 16 | LANE(c) << 32 | LANE(d) << 48)
static const uint64_t to_front[16] = {
    LANES(0, 0, 0, 0), LANES(0, 0, 0, 0), LANES(1, 0, 0, 0), LANES(0, 1, 0, 0),
    LANES(2, 0, 0, 0), LANES(0, 2, 0, 0), LANES(1, 2, 0, 0), LANES(0, 1, 2, 0),
    LANES(3, 0, 0, 0), LANES(0, 3, 0, 0), LANES(1, 3, 0, 0), LANES(0, 1, 3, 0),
    LANES(2, 3, 0, 0), LANES(0, 2, 3, 0), LANES(1, 2, 3, 0), LANES(0, 1, 2, 3),
};

static inline unsigned pack_differing(uint16_t *const packed[6], const uint8_t *const row[6], unsigned w, int bytes,
                                      int halved)
{
    unsigned n = 0;
    EACH_EIGHT(j, w) {
        __m128i samples[6], differ = _mm_setzero_si128();
        for (int k = 0; k < 6; k++)
            samples[k] = eight_samples(row[k], j, bytes, halved && k % 3);
        for (int k = 0; k < 3; k++)
            differ = _mm_or_si128(differ, _mm_xor_si128(samples[k], samples[k + 3]));
        const __m128i same = _mm_cmpeq_epi16(differ, _mm_setzero_si128());
        const unsigned mask = ~_mm_movemask_epi8(_mm_packs_epi16(same, same)) & 0xff;
        if (!mask)
            continue;
        /* four pixels and four: the second's lanes are the bytes from 8 on */
        const unsigned first = mask & 15, second = mask >> 4, n_first = (unsigned)_mm_popcnt_u32(first);
        const __m128i order = _mm_set_epi64x((int64_t)(to_front[second] + 0x0808080808080808ull),
                                             (int64_t)to_front[first]);
        for (int k = 0; k < 6; k++) {
            const __m128i front = _mm_shuffle_epi8(samples[k], order);
            _mm_storel_epi64((__m128i *)(packed[k] + n), front);
            _mm_storel_epi64((__m128i *)(packed[k] + n + n_first), _mm_unpackhi_epi64(front, front));
        }
        n += n_first + (unsigned)_mm_popcnt_u32(second);
    }
    return n;
}

unsigned ciede_pack_differing_avx2(uint16_t *const packed[6], const uint8_t *const row[6], unsigned w, unsigned bpc,
                                   int halved)
{
    if (bpc == 8)
        return halved ? pack_differing(packed, row, w, 1, 1) : pack_differing(packed, row, w, 1, 0);
    return halved ? pack_differing(packed, row, w, 2, 1) : pack_differing(packed, row, w, 2, 0);
}
