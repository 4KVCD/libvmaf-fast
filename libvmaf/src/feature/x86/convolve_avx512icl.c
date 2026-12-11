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
 * libvmaf-fast: iqa/convolve.c's 1D separable filter with AVX-512, for the
 * window of SSIM and MS-SSIM: 11 taps, symmetric. An output of a pass is, in
 * plain C,
 *
 *     double sum = 0.0;
 *     for (each tap t) sum += (float)(in[t] * tap[t]);
 *     out = (float)sum;
 *
 * Here the float products are made first, rows of them, and then added in the
 * same order, so every output is the same. What is won over convolve_avx2.c:
 * - Taps with the same value share their products: 11 taps have 6 values.
 * - The products become doubles on their way from memory. That is one step for
 *   the CPU; with the products in a register it is two, a shuffle first.
 *
 * The vectors have 256 bits: Zen 4 makes 8 doubles from 8 floats in memory in
 * 1.9 cycles, but 4 from 4 in 0.55, and works on 512 bits in two halves anyway.
 */

#include <immintrin.h>
#include <stddef.h>

#include "convolve_avx512icl.h"
#include "feature/common/macros.h"

#define MIN(x, y) (((x) < (y)) ? (x) : (y))

enum {
    TAPS = CONVOLVE_AVX512ICL_TAPS,
    VALUES = TAPS / 2 + 1,  /* the window's different ones: those of its first taps */
    OUTPUTS = 32,           /* sums made side by side, as each waits for its last addition */
};

/* The first tap with the same value as tap t */
static int value_of(int t)
{
    return MIN(t, TAPS - 1 - t);
}

/* The lanes of a vector of 8 that the first n of a row fill */
static FORCE_INLINE __mmask8 first_lanes(int n)
{
    return (__mmask8)(n >= 8 ? 0xFF : n > 0 ? (1 << n) - 1 : 0);
}

/* products[v * stride + i] = in[i] * window[v] for 32 inputs. Written out:
 * MSVC does not unroll the loop over them. */
static FORCE_INLINE void multiply_32(float *products, ptrdiff_t stride, const float *in, const float *window)
{
    const __m256 x0 = _mm256_loadu_ps(in), x1 = _mm256_loadu_ps(in + 8);
    const __m256 x2 = _mm256_loadu_ps(in + 16), x3 = _mm256_loadu_ps(in + 24);
    for (int v = 0; v < VALUES; v++, products += stride) {
        const __m256 value = _mm256_broadcast_ss(&window[v]);
        _mm256_storeu_ps(products, _mm256_mul_ps(x0, value));
        _mm256_storeu_ps(products + 8, _mm256_mul_ps(x1, value));
        _mm256_storeu_ps(products + 16, _mm256_mul_ps(x2, value));
        _mm256_storeu_ps(products + 24, _mm256_mul_ps(x3, value));
    }
}

/* The same for n inputs. Products are written up to a multiple of 8, those
 * past the inputs as 0. */
static FORCE_INLINE void multiply_row(float *products, ptrdiff_t stride, const float *in, int n, const float *window)
{
    int i = 0;
    for (; i + 32 <= n; i += 32)
        multiply_32(products + i, stride, in + i, window);
    for (; i < n; i += 8) {
        const __m256 x = _mm256_maskz_loadu_ps(first_lanes(n - i), in + i);
        for (int v = 0; v < VALUES; v++)
            _mm256_storeu_ps(products + v * stride + i, _mm256_mul_ps(x, _mm256_broadcast_ss(&window[v])));
    }
}

/* sum + 4 products. The factor 1 changes nothing, but AMD's CPUs multiply and
 * add on other ports than they add, and the conversions keep those busy. */
static FORCE_INLINE __m256d add_4(__m256d sum, const float *products, __m256d one)
{
    return _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(products)), one, sum);
}

/* Stores the first n of 8 sums as floats */
static FORCE_INLINE void store_sums(float *out, int n, __m256d low, __m256d high)
{
    _mm256_mask_storeu_ps(out, first_lanes(n), _mm256_set_m128(_mm256_cvtpd_ps(high), _mm256_cvtpd_ps(low)));
}

/* out[i] = products[at[0] + i] + ... + products[at[TAPS - 1] + i] for i < n.
 * Makes OUTPUTS sums, whose products must be there, and stores n. */
static FORCE_INLINE void add_products(float *out, int n, const float *products, const ptrdiff_t at[TAPS])
{
    const __m256d one = _mm256_set1_pd(1.0);
    __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
    for (int t = 0; t < TAPS; t++) {
        const float *p = products + at[t];
        s0 = add_4(s0, p, one);
        s1 = add_4(s1, p + 4, one);
        s2 = add_4(s2, p + 8, one);
        s3 = add_4(s3, p + 12, one);
        s4 = add_4(s4, p + 16, one);
        s5 = add_4(s5, p + 20, one);
        s6 = add_4(s6, p + 24, one);
        s7 = add_4(s7, p + 28, one);
    }
    store_sums(out, n, s0, s1);
    store_sums(out + 8, n - 8, s2, s3);
    store_sums(out + 16, n - 16, s4, s5);
    store_sums(out + 24, n - 24, s6, s7);
}

/* The horizontal pass: rows of `width` outputs, output x from the TAPS inputs
 * from in[x] on. A chunk of a row at a time, whose products stay in the L1
 * cache, in a row for each value. */
static void filter_across(float *out, const float *in, ptrdiff_t stride, int width, int rows, const float *window)
{
    enum { CHUNK = 8 * OUTPUTS, ROOM = CHUNK + OUTPUTS };  /* outputs; their products, TAPS - 1 more */
    /* Aligned, as the ring below: loads across two cache lines cost up to 8 % */
    _Alignas(64) float products[VALUES * ROOM] = { 0 };
    ptrdiff_t at[TAPS];
    for (int t = 0; t < TAPS; t++)
        at[t] = value_of(t) * ROOM + t;

    for (int y = 0; y < rows; y++, in += stride, out += stride) {
        for (int x = 0; x < width; x += CHUNK) {
            const int outputs = MIN(width - x, CHUNK);
            multiply_row(products, ROOM, in + x, outputs + TAPS - 1, window);
            for (int i = 0; i < outputs; i += OUTPUTS)
                add_products(out + x + i, outputs - i, products + i, at);
        }
    }
}

/* The vertical pass: each output from the TAPS inputs from its own row down. It
 * goes down OUTPUTS columns at a time, with the products of the last TAPS rows
 * in a ring. */
static void filter_down(float *out, ptrdiff_t out_stride, const float *in, ptrdiff_t stride, int width, int out_rows,
                        const float *window)
{
    enum { ROW = VALUES * OUTPUTS };  /* a row's products */
    _Alignas(64) float ring[TAPS * ROW] = { 0 };
    ptrdiff_t at[TAPS][TAPS];  /* by the ring's oldest row */
    for (int oldest = 0; oldest < TAPS; oldest++)
        for (int t = 0; t < TAPS; t++)
            at[oldest][t] = (oldest + t) % TAPS * ROW + value_of(t) * OUTPUTS;

    for (int x = 0; x < width; x += OUTPUTS) {
        const int columns = MIN(width - x, OUTPUTS);
        for (int y = 0, row = 0; y < out_rows + TAPS - 1; y++) {
            multiply_row(ring + row * ROW, OUTPUTS, in + y * stride + x, columns, window);
            row = row + 1 == TAPS ? 0 : row + 1;  /* the oldest now */
            if (y >= TAPS - 1)
                add_products(out + (y - (TAPS - 1)) * out_stride + x, columns, ring, at[row]);
        }
    }
}

int iqa_window_fits_avx512icl(const float *window, int taps)
{
    if (taps != TAPS)
        return 0;
    for (int t = 0; t < TAPS; t++)
        if (window[t] != window[value_of(t)])
            return 0;
    return 1;
}

void iqa_convolve_avx512icl(const float *img, int w, int h, const float *window_h, const float *window_v,
                            float *cache, float *result)
{
    const int out_w = w - TAPS + 1, out_h = h - TAPS + 1;
    if (out_w < 1 || out_h < 1)
        return;
    filter_across(cache, img, w, out_w, h, window_h);
    filter_down(result, out_w, cache, w, out_w, out_h, window_v);
}
