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

/* ciede.c's ciede2000(), two pixels per vector (float32x2 for its floats,
 * float64x2 for its doubles).
 *
 * Every add, multiply, divide and square root is ciede2000()'s own, in its
 * types (float or double) and order, so each lane rounds where the scalar
 * code rounds. On arm64 the compiler fuses a * b + c within one expression
 * of ciede.c (FP contraction is on): a_prime, s_sub_c, s_sub_upcase_h and
 * get_upcase_t's sum and arguments are fused multiply-adds there, so they
 * are vfmaq here, and every other product and sum stays a separate multiply
 * and add (intrinsics are never contracted). Halving and doubling are
 * written as * 0.5 and x + x: exact, so the same values as / 2 and 2 *.
 *
 * Only the C library's atan2, sin, cos, exp and pow differ: they are replaced
 * by the double-precision functions below (within about an ulp of a double),
 * and pow(x, 7) by products. Their results are rounded to float right after,
 * as in ciede2000(), which hides the difference in all but rare cases: a
 * pixel's dE00 then differs in the last bit of its float, and a frame's score
 * in about the 12th digit.
 *
 * The hue angles and get_upcase_t's cosines are first calculated a shorter way.
 * That differs from the functions here by a few ulps of a double, so it rounds to
 * the same float unless it lies next to the middle between two ("unsure", less
 * than one pixel in a million): that block is then done again with them.
 *
 * The polynomials and argument reductions are fdlibm's (k_sin.c, k_cos.c,
 * e_exp.c, s_atan.c, e_atan2.c: Copyright (C) 1993 by Sun Microsystems,
 * Inc. Developed at SunSoft, a Sun Microsystems, Inc. business. Permission
 * to use, copy, modify, and distribute this software is freely granted,
 * provided that this notice is preserved.), evaluated with fused
 * multiply-adds, which are at least as accurate as fdlibm's separate steps. */

#include <arm_neon.h>
#include <math.h>

#include "ciede_neon.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* sin(r) and cos(r) for |r| <= pi/4 (fdlibm's __kernel_sin and __kernel_cos,
 * the latter without its correction for |r| > 0.3, which is worth less than
 * the float rounding after it). */
static inline float64x2_t kernel_sin(float64x2_t r)
{
    const float64x2_t z = vmulq_f64(r, r);
    const float64x2_t v = vmulq_f64(z, r);
    float64x2_t p = vfmaq_n_f64(vdupq_n_f64(-2.50507602534068634195e-08), z, 1.58969099521155010221e-10);
    p = vfmaq_f64(vdupq_n_f64(2.75573137070700676789e-06), z, p);
    p = vfmaq_f64(vdupq_n_f64(-1.98412698298579493134e-04), z, p);
    p = vfmaq_f64(vdupq_n_f64(8.33333333332248946124e-03), z, p);
    return vfmaq_f64(r, v, vfmaq_f64(vdupq_n_f64(-1.66666666666666324348e-01), z, p));
}

static inline float64x2_t kernel_cos(float64x2_t r)
{
    const float64x2_t z = vmulq_f64(r, r);
    float64x2_t p = vfmaq_n_f64(vdupq_n_f64(2.08757232129817482790e-09), z, -1.13596475577881948265e-11);
    p = vfmaq_f64(vdupq_n_f64(-2.75573143513906633035e-07), z, p);
    p = vfmaq_f64(vdupq_n_f64(2.48015872894767294178e-05), z, p);
    p = vfmaq_f64(vdupq_n_f64(-1.38888888888741095749e-03), z, p);
    p = vfmaq_f64(vdupq_n_f64(4.16666666666666019037e-02), z, p);
    /* 1 - (z / 2 - z^2 p) */
    return vsubq_f64(vdupq_n_f64(1.0), vfmsq_f64(vmulq_n_f64(z, 0.5), z, vmulq_f64(z, p)));
}

/* x - k pi/2 with k the nearest whole number, and k (whose last two bits are
 * the quadrant), for |x| < 2^20 (Cody and Waite's reduction with fdlibm's two
 * parts of pi/2: k * pio2_1 is exact). */
static inline float64x2_t reduce_pio2(float64x2_t x, int64x2_t *k_out)
{
    const float64x2_t k = vrndnq_f64(vmulq_n_f64(x, 6.36619772367581382433e-01));
    *k_out = vcvtq_s64_f64(k);
    const float64x2_t r = vfmsq_n_f64(x, k, 1.57079632673412561417e+00);
    return vfmsq_n_f64(r, k, 6.07710050650619224932e-11);
}

/* x with its sign flipped where the lane's mask is set */
static inline float64x2_t negate_where(float64x2_t x, uint64x2_t mask)
{
    const uint64x2_t sign = vandq_u64(mask, vdupq_n_u64(0x8000000000000000ull));
    return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(x), sign));
}

/* sin(x): in quadrant k the kernel is sin (k even) or cos (k odd) of the
 * remainder, negative for k = 2 and 3 (bit 1 of k). cos(x) = sin(x + pi/2) is
 * the other kernel, negative where bit 1 of k + 1 is set. */
static inline void vsincos(float64x2_t x, float64x2_t *s, float64x2_t *c)
{
    int64x2_t k;
    const float64x2_t r = reduce_pio2(x, &k);
    const float64x2_t sine = kernel_sin(r), cosine = kernel_cos(r);
    const uint64x2_t odd = vtstq_s64(k, vdupq_n_s64(1));
    *s = negate_where(vbslq_f64(odd, cosine, sine), vtstq_s64(k, vdupq_n_s64(2)));
    *c = negate_where(vbslq_f64(odd, sine, cosine), vtstq_s64(vaddq_s64(k, vdupq_n_s64(1)), vdupq_n_s64(2)));
}

/* exp(x) for -700 < x < 700 (fdlibm's __ieee754_exp). */
static inline float64x2_t vexp(float64x2_t x)
{
    const float64x2_t k = vrndnq_f64(vmulq_n_f64(x, 1.44269504088896338700e+00));
    const float64x2_t hi = vfmsq_n_f64(x, k, 6.93147180369123816490e-01);
    const float64x2_t lo = vmulq_n_f64(k, 1.90821492927058770002e-10);
    const float64x2_t r = vsubq_f64(hi, lo);
    const float64x2_t t = vmulq_f64(r, r);
    float64x2_t p = vfmaq_n_f64(vdupq_n_f64(-1.65339022054652515390e-06), t, 4.13813679705723846039e-08);
    p = vfmaq_f64(vdupq_n_f64(6.61375632143793436117e-05), t, p);
    p = vfmaq_f64(vdupq_n_f64(-2.77777777770155933842e-03), t, p);
    p = vfmaq_f64(vdupq_n_f64(1.66666666666666019037e-01), t, p);
    const float64x2_t c = vfmsq_f64(r, t, p);
    /* y = 1 - ((lo - r c / (2 - c)) - hi) */
    const float64x2_t rc = vdivq_f64(vmulq_f64(r, c), vsubq_f64(vdupq_n_f64(2.0), c));
    const float64x2_t y = vsubq_f64(vdupq_n_f64(1.0), vsubq_f64(vsubq_f64(lo, rc), hi));
    /* y * 2^k, by adding k to y's exponent */
    const int64x2_t exponent = vshlq_n_s64(vcvtq_s64_f64(k), 52);
    return vreinterpretq_f64_s64(vaddq_s64(vreinterpretq_s64_f64(y), exponent));
}

/* 1 - atan(u) / u for z = u^2 and |u| <= 7/16 (fdlibm's) */
static inline float64x2_t atan_series(float64x2_t z)
{
    const float64x2_t w = vmulq_f64(z, z);
    float64x2_t s1 = vfmaq_n_f64(vdupq_n_f64(4.97687799461593236017e-02), w, 1.62858201153657823623e-02);
    s1 = vfmaq_f64(vdupq_n_f64(6.66107313738753120669e-02), w, s1);
    s1 = vfmaq_f64(vdupq_n_f64(9.09088713343650656196e-02), w, s1);
    s1 = vfmaq_f64(vdupq_n_f64(1.42857142725034663711e-01), w, s1);
    s1 = vmulq_f64(z, vfmaq_f64(vdupq_n_f64(3.33333333333329318027e-01), w, s1));
    float64x2_t s2 = vfmaq_n_f64(vdupq_n_f64(-5.83357013379057348645e-02), w, -3.65315727442169155270e-02);
    s2 = vfmaq_f64(vdupq_n_f64(-7.69187620504482999495e-02), w, s2);
    s2 = vfmaq_f64(vdupq_n_f64(-1.11111104054623557880e-01), w, s2);
    s2 = vmulq_f64(w, vfmaq_f64(vdupq_n_f64(-1.99999999998764832476e-01), w, s2));
    return vaddq_f64(s1, s2);
}

/* atan2(y, x), not both 0 (fdlibm's __ieee754_atan2 and atan). */
static inline float64x2_t vatan2(float64x2_t y, float64x2_t x)
{
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t t = vdivq_f64(vabsq_f64(y), vabsq_f64(x)); /* +inf where x is 0 */
    /* fdlibm's intervals: t below 7/16, 11/16, 19/16, 39/16, and above */
    const uint64x2_t i0 = vcgeq_f64(t, vdupq_n_f64(0.4375));
    const uint64x2_t i1 = vcgeq_f64(t, vdupq_n_f64(0.6875));
    const uint64x2_t i2 = vcgeq_f64(t, vdupq_n_f64(1.1875));
    const uint64x2_t i3 = vcgeq_f64(t, vdupq_n_f64(2.4375));
    float64x2_t num = t, den = one;
    num = vbslq_f64(i0, vsubq_f64(vaddq_f64(t, t), one), num);
    den = vbslq_f64(i0, vaddq_f64(vdupq_n_f64(2.0), t), den);
    num = vbslq_f64(i1, vsubq_f64(t, one), num);
    den = vbslq_f64(i1, vaddq_f64(t, one), den);
    num = vbslq_f64(i2, vsubq_f64(t, vdupq_n_f64(1.5)), num);
    den = vbslq_f64(i2, vfmaq_n_f64(one, t, 1.5), den);
    num = vbslq_f64(i3, vdupq_n_f64(-1.0), num);
    den = vbslq_f64(i3, t, den);
    const float64x2_t u = vdivq_f64(num, den);
    const float64x2_t z = vmulq_f64(u, u);
    const float64x2_t us = vmulq_f64(u, atan_series(z));
    /* atan of the interval's start, in two parts */
    float64x2_t hi = vbslq_f64(i0, vdupq_n_f64(4.63647609000806093515e-01), vdupq_n_f64(0.0));
    float64x2_t lo = vbslq_f64(i0, vdupq_n_f64(2.26987774529616870924e-17), vdupq_n_f64(0.0));
    hi = vbslq_f64(i1, vdupq_n_f64(7.85398163397448278999e-01), hi);
    lo = vbslq_f64(i1, vdupq_n_f64(3.06161699786838301793e-17), lo);
    hi = vbslq_f64(i2, vdupq_n_f64(9.82793723247329054082e-01), hi);
    lo = vbslq_f64(i2, vdupq_n_f64(1.39033110312309984516e-17), lo);
    hi = vbslq_f64(i3, vdupq_n_f64(1.57079632679489655800e+00), hi);
    lo = vbslq_f64(i3, vdupq_n_f64(6.12323399573676603587e-17), lo);
    /* atan(t) */
    const float64x2_t a = vbslq_f64(i0, vsubq_f64(hi, vsubq_f64(vsubq_f64(us, lo), u)), vsubq_f64(u, us));
    /* the quadrant: x < 0 gives pi - a, y < 0 negates (x = -0 counts as
     * x = 0, pi/2, as in fdlibm) */
    const float64x2_t pi_minus_a =
        vsubq_f64(vdupq_n_f64(3.1415926535897931160E+00), vsubq_f64(a, vdupq_n_f64(1.2246467991473531772E-16)));
    const float64x2_t r = vbslq_f64(vcltzq_f64(x), pi_minus_a, a);
    /* r >= 0: take y's sign bit */
    return vbslq_f64(vdupq_n_u64(0x8000000000000000ull), y, r);
}

/* vatan2() with one division: u is tan(atan(t) - pi / 4) where t = small / big is
 * above tan(pi / 8), else t, and the polynomial is the same. */
static inline float64x2_t quick_atan2(float64x2_t y, float64x2_t x)
{
    const float64x2_t ay = vabsq_f64(y), ax = vabsq_f64(x);
    const float64x2_t small = vminq_f64(ay, ax), big = vmaxq_f64(ay, ax);
    const uint64x2_t wide = vcgtq_f64(small, vmulq_n_f64(big, 0.41421356237309504880));
    const float64x2_t u = vdivq_f64(vbslq_f64(wide, vsubq_f64(small, big), small),
                                    vbslq_f64(wide, vaddq_f64(small, big), big));
    const float64x2_t z = vmulq_f64(u, u);
    const float64x2_t us = vmulq_f64(u, atan_series(z));
    const float64x2_t start = vbslq_f64(wide, vdupq_n_f64(M_PI / 4), vdupq_n_f64(0.0));
    float64x2_t r = vaddq_f64(start, vsubq_f64(u, us));
    r = vbslq_f64(vcgtq_f64(ay, ax), vsubq_f64(vdupq_n_f64(M_PI / 2), r), r);
    r = vbslq_f64(vcltzq_f64(x), vsubq_f64(vdupq_n_f64(M_PI), r), r);
    return vbslq_f64(vdupq_n_u64(0x8000000000000000ull), y, r);
}

/* 16 times what the angle differed at most (relatively 2^-51, in 1.5 billion), 5
 * times what get_upcase_t did (2^-49.4, in all angles) */
#define MARGIN 0x1p-47

/* Where x - margin and x + margin, with the former way's result in between, do not
 * round to the same float */
static inline uint32x2_t unsure(float64x2_t x, float64x2_t margin)
{
    return vmvn_u32(vceq_f32(vcvt_f32_f64(vsubq_f64(x, margin)), vcvt_f32_f64(vaddq_f64(x, margin))));
}

/* get_h_prime(), from the atan2: the hue angle in [0, 2 pi), 0 for a grey. */
static inline float32x2_t h_prime(float32x2_t x, float32x2_t y, float64x2_t atan2_xy)
{
    const float32x2_t hue = vcvt_f32_f64(atan2_xy);
    const float32x2_t wrapped = vcvt_f32_f64(vaddq_f64(vcvt_f64_f32(hue), vdupq_n_f64(2. * M_PI)));
    const float32x2_t angle = vbsl_f32(vcltz_f32(hue), wrapped, hue);
    const uint32x2_t grey = vand_u32(vceqz_f32(x), vceqz_f32(y));
    return vreinterpret_f32_u32(vbic_u32(vreinterpret_u32_f32(angle), grey));
}

/* x^7 by products: within two ulps of pow(x, 7) */
static inline float64x2_t pow7(float64x2_t x)
{
    const float64x2_t x2 = vmulq_f64(x, x);
    const float64x2_t x4 = vmulq_f64(x2, x2);
    return vmulq_f64(vmulq_f64(x4, x2), x);
}

/* ciede.c's square_sum_2(): not fused */
static inline float64x2_t square_sum_2(float32x2_t x, float32x2_t y)
{
    const float64x2_t xd = vcvt_f64_f32(x);
    const float64x2_t yd = vcvt_f64_f32(y);
    return vaddq_f64(vmulq_f64(xd, xd), vmulq_f64(yd, yd));
}

/* get_delta_h_prime() */
static inline float32x2_t delta_h_prime(float32x2_t c1, float32x2_t c2, float32x2_t h_prime_1,
                                        float32x2_t h_prime_2)
{
    const float32x2_t h_diff = vsub_f32(h_prime_2, h_prime_1);
    const float64x2_t h_diff_d = vcvt_f64_f32(h_diff);
    /* fabsf(...) <= M_PI compares in double */
    const uint32x2_t near = vmovn_u64(vcleq_f64(vcvt_f64_f32(vabs_f32(h_diff)), vdupq_n_f64(M_PI)));
    const float32x2_t plus = vcvt_f32_f64(vaddq_f64(h_diff_d, vdupq_n_f64(2. * M_PI)));
    const float32x2_t minus = vcvt_f32_f64(vsubq_f64(h_diff_d, vdupq_n_f64(2. * M_PI)));
    float32x2_t delta = vbsl_f32(vcle_f32(h_prime_2, h_prime_1), plus, minus);
    delta = vbsl_f32(near, h_diff, delta);
    const uint32x2_t grey = vorr_u32(vceqz_f32(c1), vceqz_f32(c2));
    return vreinterpret_f32_u32(vbic_u32(vreinterpret_u32_f32(delta), grey));
}

/* get_upcase_h_bar_prime() */
static inline float32x2_t upcase_h_bar_prime(float32x2_t h_prime_1, float32x2_t h_prime_2)
{
    const float64x2_t h_sum = vcvt_f64_f32(vadd_f32(h_prime_1, h_prime_2));
    const float64x2_t h_gap = vcvt_f64_f32(vabs_f32(vsub_f32(h_prime_1, h_prime_2)));
    const uint64x2_t far = vcgtq_f64(h_gap, vdupq_n_f64(M_PI));
    const float64x2_t sum = vbslq_f64(far, vaddq_f64(h_sum, vdupq_n_f64(2.0 * M_PI)), h_sum);
    return vcvt_f32_f64(vmulq_n_f64(sum, 0.5));
}

/*
 * ciede2000() in steps, each a short loop over the pixels of a block: the CPU
 * works on many pixels at once instead of waiting for one pixel's long chain of
 * results, and nearly all the constants of a loop stay in registers.
 */
#define BLOCK 64
/* A function of its own: inlined into one, the steps' constants no longer fit
 * the registers (7 % slower on an M1) */
#define STEP static __attribute__((noinline))
#define EACH_PAIR(i, n) for (unsigned i = 0; i < (n); i += 2)

/* A block's intermediate results, named as in ciede2000() */
typedef struct {
    float c1[BLOCK], c2[BLOCK], a_prime_1[BLOCK], a_prime_2[BLOCK], c_prime_1[BLOCK], c_prime_2[BLOCK];
    float h_prime_1[BLOCK], h_prime_2[BLOCK], delta_h_prime[BLOCK], upcase_h_bar_prime[BLOCK], radians[BLOCK];
    double half_delta_sine[BLOCK]; /* sin(delta_h_prime / 2) */
    double upcase_t[BLOCK];
    double rotation_sine[BLOCK]; /* get_r_sub_t()'s sine, of `radians` */
} Block;

STEP void chromas(Block *s, const float *const lab[6], unsigned n)
{
    EACH_PAIR(i, n) {
        const float32x2_t a1 = vld1_f32(lab[1] + i);
        const float32x2_t b1 = vld1_f32(lab[2] + i);
        const float32x2_t a2 = vld1_f32(lab[4] + i);
        const float32x2_t b2 = vld1_f32(lab[5] + i);
        const float32x2_t c1 = vcvt_f32_f64(vsqrtq_f64(square_sum_2(a1, b1)));
        const float32x2_t c2 = vcvt_f32_f64(vsqrtq_f64(square_sum_2(a2, b2)));
        const float32x2_t c_bar = vmul_n_f32(vadd_f32(c1, c2), 0.5f);
        const float64x2_t c_bar_7 = pow7(vcvt_f64_f32(c_bar));
        const float64x2_t g = vsubq_f64(vdupq_n_f64(1.0),
                                        vsqrtq_f64(vdivq_f64(c_bar_7, vaddq_f64(c_bar_7, vdupq_n_f64(6103515625.0)))));
        /* a + (a / 2) g, fused; halving g instead of a is as exact */
        const float64x2_t half_g = vmulq_n_f64(g, 0.5);
        const float64x2_t a1_d = vcvt_f64_f32(a1);
        const float64x2_t a2_d = vcvt_f64_f32(a2);
        const float32x2_t a_prime_1 = vcvt_f32_f64(vfmaq_f64(a1_d, a1_d, half_g));
        const float32x2_t a_prime_2 = vcvt_f32_f64(vfmaq_f64(a2_d, a2_d, half_g));
        vst1_f32(s->c1 + i, c1);
        vst1_f32(s->c2 + i, c2);
        vst1_f32(s->a_prime_1 + i, a_prime_1);
        vst1_f32(s->a_prime_2 + i, a_prime_2);
        vst1_f32(s->c_prime_1 + i, vcvt_f32_f64(vsqrtq_f64(square_sum_2(a_prime_1, b1))));
        vst1_f32(s->c_prime_2 + i, vcvt_f32_f64(vsqrtq_f64(square_sum_2(a_prime_2, b2))));
    }
}

STEP void h_primes_again(float *h, const float *b, const float *a_prime, unsigned n)
{
    EACH_PAIR(i, n) {
        const float32x2_t b2 = vld1_f32(b + i);
        const float32x2_t a2 = vld1_f32(a_prime + i);
        vst1_f32(h + i, h_prime(b2, a2, vatan2(vcvt_f64_f32(b2), vcvt_f64_f32(a2))));
    }
}

STEP void h_primes(float *h, const float *b, const float *a_prime, unsigned n)
{
    uint32x2_t again = vdup_n_u32(0);
    EACH_PAIR(i, n) {
        const float32x2_t b2 = vld1_f32(b + i);
        const float32x2_t a2 = vld1_f32(a_prime + i);
        const float64x2_t angle = quick_atan2(vcvt_f64_f32(b2), vcvt_f64_f32(a2));
        const uint32x2_t grey = vand_u32(vceqz_f32(b2), vceqz_f32(a2)); /* its angle is NaN */
        vst1_f32(h + i, h_prime(b2, a2, angle));
        again = vorr_u32(again, vbic_u32(unsure(angle, vmulq_n_f64(angle, MARGIN)), grey));
    }
    if (vmaxv_u32(again))
        h_primes_again(h, b, a_prime, n);
}

STEP void hues(Block *s, unsigned n)
{
    EACH_PAIR(i, n) {
        const float32x2_t h1 = vld1_f32(s->h_prime_1 + i);
        const float32x2_t h2 = vld1_f32(s->h_prime_2 + i);
        vst1_f32(s->delta_h_prime + i, delta_h_prime(vld1_f32(s->c1 + i), vld1_f32(s->c2 + i), h1, h2));
        vst1_f32(s->upcase_h_bar_prime + i, upcase_h_bar_prime(h1, h2));
    }
}

/* out = sin(x * factor) */
STEP void sines(double *out, const float *x, double factor, unsigned n)
{
    EACH_PAIR(i, n) {
        float64x2_t s, c;
        vsincos(vmulq_n_f64(vcvt_f64_f32(vld1_f32(x + i)), factor), &s, &c);
        vst1q_f64(out + i, s);
    }
}

/* t += factor * cos(times * h + offset), both fused as ciede.c is */
static inline void add_cosines(double *t, const float *h, double factor, double times, double offset, unsigned n)
{
    EACH_PAIR(i, n) {
        const float64x2_t angle = vfmaq_n_f64(vdupq_n_f64(offset), vcvt_f64_f32(vld1_f32(h + i)), times);
        float64x2_t s, c;
        vsincos(angle, &s, &c);
        vst1q_f64(t + i, vfmaq_n_f64(vld1q_f64(t + i), c, factor));
    }
}

/* get_upcase_t(), before its rounding to float. The fused angles h - pi / 6 and
 * 2 h + 0 are the plain difference and product. */
STEP void upcase_ts_again(double *t, const float *h, unsigned n)
{
    EACH_PAIR(i, n)
        vst1q_f64(t + i, vdupq_n_f64(1.0));
    add_cosines(t, h, -0.17, 1.0, -(M_PI / 6.0), n);
    add_cosines(t, h, 0.24, 2.0, 0.0, n);
    add_cosines(t, h, 0.32, 3.0, M_PI / 30.0, n);
    add_cosines(t, h, -0.20, 4.0, -(7.0 * M_PI / 20.0), n);
}

/* The same from h's cosine c and sine s alone: by cos(a + b) = cos a cos b -
 * sin a sin b, cos 2h = 2 c^2 - 1, cos 3h = 4 c^3 - 3 c, sin 3h = s (4 c^2 - 1),
 * cos 4h = 8 c^4 - 8 c^2 + 1 and sin 4h = s (8 c^3 - 4 c) the sum is
 * p(c) + s q(c). */
STEP void upcase_ts(double *t, const float *h, unsigned n)
{
    const double cos30 = 0.86602540378443864676, sin30 = 0.5; /* get_upcase_t()'s offsets in degrees */
    const double cos6 = 0.99452189536827333692, sin6 = 0.10452846326765347140;
    const double cos63 = 0.45399049973954679156, sin63 = 0.89100652418836786236;
    const double p[5] = { 1.0 - 0.24 - 0.20 * cos63, -0.17 * cos30 - 0.32 * 3 * cos6,
                          0.24 * 2 + 0.20 * 8 * cos63, 0.32 * 4 * cos6, -0.20 * 8 * cos63 };
    const double q[4] = { -0.17 * sin30 + 0.32 * sin6, 0.20 * 4 * sin63, -0.32 * 4 * sin6, -0.20 * 8 * sin63 };
    uint32x2_t again = vdup_n_u32(0);
    EACH_PAIR(i, n) {
        float64x2_t s, c;
        vsincos(vcvt_f64_f32(vld1_f32(h + i)), &s, &c);
        float64x2_t pc = vfmaq_n_f64(vdupq_n_f64(p[3]), c, p[4]);
        pc = vfmaq_f64(vdupq_n_f64(p[2]), c, pc);
        pc = vfmaq_f64(vdupq_n_f64(p[1]), c, pc);
        pc = vfmaq_f64(vdupq_n_f64(p[0]), c, pc);
        float64x2_t qc = vfmaq_n_f64(vdupq_n_f64(q[2]), c, q[3]);
        qc = vfmaq_f64(vdupq_n_f64(q[1]), c, qc);
        qc = vfmaq_f64(vdupq_n_f64(q[0]), c, qc);
        const float64x2_t sum = vfmaq_f64(pc, s, qc);
        vst1q_f64(t + i, sum);
        again = vorr_u32(again, unsure(sum, vdupq_n_f64(MARGIN)));
    }
    if (vmaxv_u32(again))
        upcase_ts_again(t, h, n);
}

/* get_r_sub_t()'s angle: powf(d, 2) as the float of the exact double square */
STEP void rotations(float *radians, const float *h, unsigned n)
{
    EACH_PAIR(i, n) {
        const float32x2_t degrees_of_h = vcvt_f32_f64(vmulq_n_f64(vcvt_f64_f32(vld1_f32(h + i)), 180.0 / M_PI));
        const float64x2_t offset = vsubq_f64(vcvt_f64_f32(degrees_of_h), vdupq_n_f64(275.0));
        const float64x2_t degrees = vcvt_f64_f32(vcvt_f32_f64(vmulq_n_f64(offset, 1.0 / 25.0)));
        const float32x2_t degrees_2 = vcvt_f32_f64(vmulq_f64(degrees, degrees));
        const float32x2_t angle = vcvt_f32_f64(vmulq_n_f64(vexp(vnegq_f64(vcvt_f64_f32(degrees_2))), 60.0));
        vst1_f32(radians + i, vcvt_f32_f64(vmulq_n_f64(vcvt_f64_f32(angle), M_PI / 180.0)));
    }
}

/* The rest of ciede2000() */
STEP void differences(float *de00, const Block *s, const float *const lab[6], float32x2_t k25_7, unsigned n)
{
    EACH_PAIR(i, n) {
        const float32x2_t l1 = vld1_f32(lab[0] + i);
        const float32x2_t l2 = vld1_f32(lab[3] + i);
        const float32x2_t c_prime_1 = vld1_f32(s->c_prime_1 + i);
        const float32x2_t c_prime_2 = vld1_f32(s->c_prime_2 + i);
        const float32x2_t delta_l_prime = vsub_f32(l2, l1);
        const float32x2_t l_bar = vmul_n_f32(vadd_f32(l1, l2), 0.5f);
        const float32x2_t delta_c_prime = vsub_f32(c_prime_2, c_prime_1);
        const float64x2_t c_bar_prime = vcvt_f64_f32(vmul_n_f32(vadd_f32(c_prime_1, c_prime_2), 0.5f));
        const float64x2_t root = vsqrtq_f64(vcvt_f64_f32(vmul_f32(c_prime_1, c_prime_2)));
        const float32x2_t delta_upcase_h_prime =
            vcvt_f32_f64(vmulq_f64(vaddq_f64(root, root), vld1q_f64(s->half_delta_sine + i)));

        const float64x2_t l_offset = vcvt_f64_f32(vsub_f32(l_bar, vdup_n_f32(50.0f)));
        const float64x2_t l_offset_2 = vmulq_f64(l_offset, l_offset);
        const float64x2_t s_sub_l_term =
            vdivq_f64(vmulq_n_f64(l_offset_2, 0.015), vsqrtq_f64(vaddq_f64(vdupq_n_f64(20.0), l_offset_2)));
        const float32x2_t s_sub_l = vcvt_f32_f64(vaddq_f64(vdupq_n_f64(1.0), s_sub_l_term));
        const float32x2_t s_sub_c = vcvt_f32_f64(vfmaq_n_f64(vdupq_n_f64(1.0), c_bar_prime, 0.045));
        const float32x2_t t = vcvt_f32_f64(vld1q_f64(s->upcase_t + i));
        const float32x2_t s_sub_upcase_h =
            vcvt_f32_f64(vfmaq_f64(vdupq_n_f64(1.0), vmulq_n_f64(c_bar_prime, 0.015), vcvt_f64_f32(t)));

        /* get_r_sub_t(): powf(c, 7) as the float of the double product (what a
         * correctly rounded powf gives, but for the product's rare ties) */
        const float32x2_t c7 = vcvt_f32_f64(pow7(c_bar_prime));
        const float32x2_t ratio = vdiv_f32(c7, vadd_f32(c7, k25_7));
        const float64x2_t minus_2_roots = vmulq_n_f64(vsqrtq_f64(vcvt_f64_f32(ratio)), -2.0);
        const float32x2_t r_sub_t = vcvt_f32_f64(vmulq_f64(minus_2_roots, vld1q_f64(s->rotation_sine + i)));

        /* ksub: 0.65, 1 (left out: x * 1 is x), 4 */
        const float32x2_t lightness = vdiv_f32(delta_l_prime, vmul_n_f32(s_sub_l, 0.65f));
        const float32x2_t chroma = vdiv_f32(delta_c_prime, s_sub_c);
        const float32x2_t hue = vdiv_f32(delta_upcase_h_prime, vmul_n_f32(s_sub_upcase_h, 4.0f));
        const float64x2_t ld = vcvt_f64_f32(lightness);
        const float64x2_t cd = vcvt_f64_f32(chroma);
        const float64x2_t hd = vcvt_f64_f32(hue);
        /* ciede.c's square_sum_3(): not fused */
        const float64x2_t squares = vaddq_f64(vaddq_f64(vmulq_f64(ld, ld), vmulq_f64(cd, cd)), vmulq_f64(hd, hd));
        const float64x2_t rotation = vcvt_f64_f32(vmul_f32(vmul_f32(r_sub_t, chroma), hue));
        vst1_f32(de00 + i, vcvt_f32_f64(vsqrtq_f64(vaddq_f64(squares, rotation))));
    }
}

void ciede2000_neon(const float *const lab[6], unsigned n, float k25_7, float *de00)
{
    const float32x2_t k = vdup_n_f32(k25_7);
    const unsigned whole_fours = n & ~3u;
    for (unsigned i = 0; i < whole_fours; i += BLOCK) {
        const float *const at[6] = { lab[0] + i, lab[1] + i, lab[2] + i, lab[3] + i, lab[4] + i, lab[5] + i };
        const unsigned m = whole_fours - i < BLOCK ? whole_fours - i : BLOCK;
        Block s;
        chromas(&s, at, m);
        h_primes(s.h_prime_1, at[2], s.a_prime_1, m);
        h_primes(s.h_prime_2, at[5], s.a_prime_2, m);
        hues(&s, m);
        sines(s.half_delta_sine, s.delta_h_prime, 0.5, m);
        upcase_ts(s.upcase_t, s.upcase_h_bar_prime, m);
        rotations(s.radians, s.upcase_h_bar_prime, m);
        sines(s.rotation_sine, s.radians, 1.0, m);
        differences(de00 + i, &s, at, k, m);
    }
}

/* --------------------------- Lab colours --------------------------- */

/*
 * ciede.c's get_lab_color() without pow: x^2.4 and the cube root are calculated
 * from x^(-1/5) and x^(-1/3), which need only multiplications.
 *
 * get_lab_color() rounds three numbers to float, the cube roots (xyz_to_lab_map),
 * and what follows is calculated the same way here. So a colour is the same if
 * those three round the same, and they do unless a number lies next to the middle
 * between two floats. Such a colour is left to get_lab_color() ("in doubt", one
 * in 150,000). That holds for every C library whose pow is good to about an
 * ulp, and leaves the order of the operations here free. Checked with
 * test/check_ciede_colors.c and Apple's pow: all colours of 8, 10 and 12 bits,
 * and 277 million of 16 bits.
 */

/* Four times what a cube root differed from ciede.c's at most (2^-48.3), for
 * samples within the bit depth */
#define DOUBT 0x1p-46

/* y * (1 + a e + b e^2 + c e^3) */
static inline float64x2_t root_step(float64x2_t y, float64x2_t e, double a, double b, double c)
{
    const float64x2_t p = vfmaq_f64(vdupq_n_f64(a), e, vfmaq_n_f64(vdupq_n_f64(b), e, c));
    return vfmaq_f64(y, vmulq_f64(y, e), p);
}

/* About x^(-1/n), from the bits of x divided by n: `third_or_fifth` is 2^32 / n */
static inline float64x2_t root_start(float64x2_t x, uint64_t one, uint32_t third_or_fifth)
{
    const uint32x2_t high = vshrn_n_u64(vreinterpretq_u64_f64(x), 32);
    return vreinterpretq_f64_u64(vmlsl_n_u32(vdupq_n_u64(one), high, third_or_fifth));
}

/* x^(-1/3). With e = 1 - x y^3 it is y (1 - e)^(-1/3): first by a polynomial
 * fitted to the start's e (good to 2.7e-5), then by the power series. */
static inline float64x2_t inverse_cube_root(float64x2_t x)
{
    const float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t y = root_start(x, 0x5541C6A7DA4DB22D, 0x55555555);
    float64x2_t e = vfmsq_f64(one, vmulq_f64(x, y), vmulq_f64(y, y));
    const float64x2_t p = vfmaq_n_f64(vdupq_n_f64(0x1.26274cdda9a70p-2), e, 0x1.7c6b0c47012f4p-4);
    y = vmulq_f64(y, vfmaq_f64(vdupq_n_f64(0x1.fce9b0b164ea8p-1), e, p));
    e = vfmsq_f64(one, vmulq_f64(x, y), vmulq_f64(y, y));
    return root_step(y, e, 1.0 / 3.0, 2.0 / 9.0, 14.0 / 81.0);
}

/* x^(-1/5), the same way: e = 1 - x y^5, the first step good to 7.2e-5 */
static inline float64x2_t inverse_fifth_root(float64x2_t x)
{
    const float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t y = root_start(x, 0x4CB7AC08245D4FE0, 0x33333333);
    float64x2_t y2 = vmulq_f64(y, y);
    float64x2_t e = vfmsq_f64(one, vmulq_f64(x, y), vmulq_f64(y2, y2));
    const float64x2_t p = vfmaq_n_f64(vdupq_n_f64(0x1.8045575f637d6p-3), e, 0x1.82b1ab6d4e7dap-3);
    y = vmulq_f64(y, vfmaq_f64(vdupq_n_f64(0x1.002696c849b86p+0), e, p));
    y2 = vmulq_f64(y, y);
    e = vfmsq_f64(one, vmulq_f64(x, y), vmulq_f64(y2, y2));
    return root_step(y, e, 1.0 / 5.0, 3.0 / 25.0, 11.0 / 125.0);
}

/* r, g and b of m colours */
STEP void yuv_to_rgb(double rgb[3][BLOCK], const uint16_t *const yuv[3], unsigned bpc, unsigned m)
{
    const double y_scale = 1.0 / (219 << (bpc - 8));
    const double uv_scale = 1.0 / (224 << (bpc - 8));
    const int32x4_t black = vdupq_n_s32(16 << (bpc - 8));
    const int32x4_t grey = vdupq_n_s32(128 << (bpc - 8));
    for (unsigned i = 0; i < m; i += 4) {
        const int32x4_t y4 = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vld1_u16(yuv[0] + i))), black);
        const int32x4_t u4 = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vld1_u16(yuv[1] + i))), grey);
        const int32x4_t v4 = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vld1_u16(yuv[2] + i))), grey);
        for (int k = 0; k < 2; k++) {
            const int64x2_t y2 = k ? vmovl_high_s32(y4) : vmovl_s32(vget_low_s32(y4));
            const int64x2_t u2 = k ? vmovl_high_s32(u4) : vmovl_s32(vget_low_s32(u4));
            const int64x2_t v2 = k ? vmovl_high_s32(v4) : vmovl_s32(vget_low_s32(v4));
            const float64x2_t y = vmulq_n_f64(vcvtq_f64_s64(y2), y_scale);
            const float64x2_t u = vmulq_n_f64(vcvtq_f64_s64(u2), uv_scale);
            const float64x2_t v = vmulq_n_f64(vcvtq_f64_s64(v2), uv_scale);
            vst1q_f64(rgb[0] + i + 2 * k, vfmaq_n_f64(y, v, 1.28033));
            vst1q_f64(rgb[1] + i + 2 * k, vfmsq_n_f64(vfmsq_n_f64(y, u, 0.21482), v, 0.38059));
            vst1q_f64(rgb[2] + i + 2 * k, vfmaq_n_f64(y, u, 2.12798));
        }
    }
}

/* rgb_to_xyz_map() of one channel, in place. Its two formulas do not meet at the
 * limit: a colour next to it is in doubt. */
STEP void linear_light(double *channel, uint64_t *doubt, unsigned m)
{
    const float64x2_t limit = vdupq_n_f64(10. / 255.);
    EACH_PAIR(i, m) {
        const float64x2_t c = vld1q_f64(channel + i);
        const uint64x2_t at_limit = vcltq_f64(vabdq_f64(c, limit), vdupq_n_f64(0x1p-40));
        /* x^2.4 = (x * x^(-1/5))^3; below the limit, where it is not used, the limit's */
        const float64x2_t x = vmulq_n_f64(vaddq_f64(vmaxq_f64(c, limit), vdupq_n_f64(0.055)), 1.0 / 1.055);
        const float64x2_t r = vmulq_f64(x, inverse_fifth_root(x));
        const float64x2_t power = vmulq_f64(vmulq_f64(r, r), r);
        vst1q_f64(channel + i, vbslq_f64(vcgtq_f64(c, limit), power, vmulq_n_f64(c, 1.0 / 12.92)));
        vst1q_u64(doubt + i, vorrq_u64(vld1q_u64(doubt + i), at_limit));
    }
}

/* xyz_to_lab_map() of r * red + g * green + b * blue */
STEP void lab_map(double *mapped, double rgb[3][BLOCK], double red, double green, double blue, uint64_t *doubt,
                  unsigned m)
{
    const float64x2_t limit = vdupq_n_f64(216.0 / 24389.0);
    EACH_PAIR(i, m) {
        const float64x2_t rg = vfmaq_n_f64(vmulq_n_f64(vld1q_f64(rgb[0] + i), red), vld1q_f64(rgb[1] + i), green);
        const float64x2_t c = vfmaq_n_f64(rg, vld1q_f64(rgb[2] + i), blue);
        const float64x2_t x = vmaxq_f64(c, limit);
        const float64x2_t y = inverse_cube_root(x);
        const float64x2_t root = vmulq_f64(vmulq_f64(x, y), y);
        const float64x2_t line = vfmaq_n_f64(vdupq_n_f64(16.0 / 116.0), c, 24389.0 / 27.0 / 116.0);
        const float64x2_t value = vbslq_f64(vcgtq_f64(c, limit), root, line);
        const float64x2_t low = vcvt_f64_f32(vcvt_f32_f64(vsubq_f64(value, vdupq_n_f64(DOUBT))));
        const float64x2_t high = vcvt_f64_f32(vcvt_f32_f64(vaddq_f64(value, vdupq_n_f64(DOUBT))));
        vst1q_f64(mapped + i, low);
        const uint64x2_t differ = veorq_u64(vreinterpretq_u64_f64(low), vreinterpretq_u64_f64(high));
        vst1q_u64(doubt + i, vorrq_u64(vld1q_u64(doubt + i), differ));
    }
}

void lab_colors_neon(const uint16_t *const yuv[3], unsigned n, unsigned bpc, float *const lab[3])
{
    for (unsigned start = 0; start < n; start += BLOCK) {
        const uint16_t *const at[3] = { yuv[0] + start, yuv[1] + start, yuv[2] + start };
        const unsigned m = n - start < BLOCK ? (n - start + 3) & ~3u : BLOCK;
        double rgb[3][BLOCK], x[BLOCK], y[BLOCK], z[BLOCK];
        uint64_t doubt[BLOCK] = { 0 }; /* not 0: the colour is in doubt */
        yuv_to_rgb(rgb, at, bpc, m);
        for (int k = 0; k < 3; k++)
            linear_light(rgb[k], doubt, m);
        lab_map(x, rgb, 0.4124564390896921 / 0.95047, 0.357576077643909 / 0.95047, 0.18043748326639894 / 0.95047,
                doubt, m);
        lab_map(y, rgb, 0.21267285140562248, 0.715152155287818, 0.07217499330655958, doubt, m);
        lab_map(z, rgb, 0.019333895582329317 / 1.08883, 0.119192025881303 / 1.08883, 0.9503040785363677 / 1.08883,
                doubt, m);
        EACH_PAIR(i, m) {
            const float64x2_t x2 = vld1q_f64(x + i);
            const float64x2_t y2 = vld1q_f64(y + i);
            const float64x2_t z2 = vld1q_f64(z + i);
            const uint64x2_t in_doubt = vld1q_u64(doubt + i);
            const uint32x2_t nan = vmovn_u64(vtstq_u64(in_doubt, in_doubt)); /* all bits set is a NaN */
            const float32x2_t l = vcvt_f32_f64(vfmaq_n_f64(vdupq_n_f64(-16.0), y2, 116.0));
            vst1_f32(lab[0] + start + i, vreinterpret_f32_u32(vorr_u32(vreinterpret_u32_f32(l), nan)));
            vst1_f32(lab[1] + start + i, vcvt_f32_f64(vmulq_n_f64(vsubq_f64(x2, y2), 500.0)));
            vst1_f32(lab[2] + start + i, vcvt_f32_f64(vmulq_n_f64(vsubq_f64(y2, z2), 200.0)));
        }
    }
}
