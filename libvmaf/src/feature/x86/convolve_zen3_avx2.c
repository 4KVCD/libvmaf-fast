/**
 *
 *  Copyright 2026 4KVCD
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
 * libvmaf-fast: iqa/convolve.c's 1D separable filter with AVX2, for AMD's Zen 3
 * and Zen 4 (VMAF_X86_CPU_FLAG_ZEN3). Any AVX2 processor can run it, but on
 * Intel's convolve_avx2.c is faster (by 7 to 11 % on a Core Ultra 9 285K).
 *
 * An output of a pass is, in plain C,
 *
 *     double sum = 0.0;
 *     for (each tap t) sum += (float)(in[t] * tap[t]);
 *     out = (float)sum;
 *
 * Here the float products are made first, rows of them, and then added in the
 * same order, so every output is the same. Two things are won:
 * - Taps with the same value share their products: a symmetric window of 11
 *   taps has 6 values.
 * - The products become doubles on their way from memory. That is one step for
 *   the CPU; with the products in a register it is two, a shuffle first.
 */

#include <assert.h>
#include <immintrin.h>
#include <stddef.h>
#include <string.h>

#include "feature/common/macros.h"
#include "convolve_zen3_avx2.h"

#define MAX_TAPS CONVOLVE_ZEN3_MAX_TAPS
#define MIN(x, y) (((x) < (y)) ? (x) : (y))

/* A window's different values, and which of them each tap has */
typedef struct Window {
    int taps, n_values;
    float value[MAX_TAPS];
    int value_of[MAX_TAPS];
} Window;

static Window find_values(const float *kernel, int taps)
{
    Window window = { .taps = taps };
    for (int t = 0; t < taps; t++) {
        int v = 0;
        while (v < window.n_values && window.value[v] != kernel[t])
            v++;
        if (v == window.n_values)
            window.value[window.n_values++] = kernel[t];
        window.value_of[t] = v;
    }
    return window;
}

/* products[v * stride + i] = in[i] * window->value[v] for 32 inputs. Written
 * out: MSVC does not unroll the loop over them. */
static FORCE_INLINE void multiply_32(float *products, ptrdiff_t stride, const float *in, const Window *window)
{
    const __m256 x0 = _mm256_loadu_ps(in), x1 = _mm256_loadu_ps(in + 8);
    const __m256 x2 = _mm256_loadu_ps(in + 16), x3 = _mm256_loadu_ps(in + 24);
    for (int v = 0; v < window->n_values; v++, products += stride) {
        const __m256 value = _mm256_broadcast_ss(&window->value[v]);
        _mm256_storeu_ps(products, _mm256_mul_ps(x0, value));
        _mm256_storeu_ps(products + 8, _mm256_mul_ps(x1, value));
        _mm256_storeu_ps(products + 16, _mm256_mul_ps(x2, value));
        _mm256_storeu_ps(products + 24, _mm256_mul_ps(x3, value));
    }
}

/* The same for n inputs. Products are written up to a multiple of 8, those
 * past the inputs as 0. */
static FORCE_INLINE void multiply_row(float *products, ptrdiff_t stride, const float *in, int n, const Window *window)
{
    int i = 0;
    for (; i + 32 <= n; i += 32)
        multiply_32(products + i, stride, in + i, window);
    for (; i < n; i += 8) {
        const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i is_input = _mm256_cmpgt_epi32(_mm256_set1_epi32(n - i), lanes);
        const __m256 x = _mm256_maskload_ps(in + i, is_input);
        for (int v = 0; v < window->n_values; v++) {
            const __m256 value = _mm256_broadcast_ss(&window->value[v]);
            _mm256_storeu_ps(products + v * stride + i, _mm256_mul_ps(x, value));
        }
    }
}

/* sum + 4 products. The factor 1 changes nothing, but AMD's CPUs multiply and
 * add on other ports than they add, and the conversions keep those busy. */
static FORCE_INLINE __m256d add_4_products(__m256d sum, const float *products, __m256d one)
{
    return _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(products)), one, sum);
}

/* add_products' outputs: 8 vectors of sums side by side, as each waits for its
 * last addition */
#define OUTPUTS 32

/* out[i] = products[offset[0] + i] + ... + products[offset[taps - 1] + i] for
 * i < n <= OUTPUTS. Reads the products of all OUTPUTS. */
static FORCE_INLINE void add_products(float *out, int n, const float *products, const ptrdiff_t *offset, int taps)
{
    const __m256d one = _mm256_set1_pd(1.0);
    __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
    for (int t = 0; t < taps; t++) {
        const float *p = products + offset[t];
        s0 = add_4_products(s0, p, one);
        s1 = add_4_products(s1, p + 4, one);
        s2 = add_4_products(s2, p + 8, one);
        s3 = add_4_products(s3, p + 12, one);
        s4 = add_4_products(s4, p + 16, one);
        s5 = add_4_products(s5, p + 20, one);
        s6 = add_4_products(s6, p + 24, one);
        s7 = add_4_products(s7, p + 28, one);
    }
    float part[OUTPUTS], *const to = n < OUTPUTS ? part : out;
    _mm256_storeu_ps(to, _mm256_set_m128(_mm256_cvtpd_ps(s1), _mm256_cvtpd_ps(s0)));
    _mm256_storeu_ps(to + 8, _mm256_set_m128(_mm256_cvtpd_ps(s3), _mm256_cvtpd_ps(s2)));
    _mm256_storeu_ps(to + 16, _mm256_set_m128(_mm256_cvtpd_ps(s5), _mm256_cvtpd_ps(s4)));
    _mm256_storeu_ps(to + 24, _mm256_set_m128(_mm256_cvtpd_ps(s7), _mm256_cvtpd_ps(s6)));
    if (n < OUTPUTS)
        memcpy(out, part, n * sizeof(*out));
}

/* The horizontal pass: rows of `width` outputs, output x from the `taps`
 * inputs from in[x] on. */
static void filter_across(float *out, const float *in, ptrdiff_t stride, int width, int rows, const Window *window)
{
    enum {
        CHUNK = 8 * OUTPUTS,  /* outputs at a time: their products stay in the L1 cache */
        ROOM = CHUNK + 32,    /* and the taps - 1 inputs after them */
    };
    /* Aligned, as the ring below: loads across two cache lines cost up to 8 % */
    _Alignas(64) float products[MAX_TAPS][ROOM] = { { 0 } };
    ptrdiff_t offset[MAX_TAPS];
    for (int t = 0; t < window->taps; t++)
        offset[t] = (ptrdiff_t)window->value_of[t] * ROOM + t;

    for (int y = 0; y < rows; y++, in += stride, out += stride) {
        for (int x = 0; x < width; x += CHUNK) {
            const int outputs = MIN(width - x, CHUNK);
            multiply_row(products[0], ROOM, in + x, outputs + window->taps - 1, window);
            for (int i = 0; i < outputs; i += OUTPUTS)
                add_products(out + x + i, MIN(outputs - i, OUTPUTS), products[0] + i, offset, window->taps);
        }
    }
}

/* The vertical pass: each output from the `taps` inputs from its own row down.
 * It goes down OUTPUTS columns at a time, with the products of the last `taps`
 * rows in a ring. */
static void filter_down(float *out, ptrdiff_t out_stride, const float *in, ptrdiff_t stride, int width, int out_rows,
                        const Window *window)
{
    enum { ROW = MAX_TAPS * OUTPUTS };  /* a row's products */
    const int taps = window->taps;
    _Alignas(64) float ring[MAX_TAPS * ROW] = { 0 };
    ptrdiff_t offset[MAX_TAPS][MAX_TAPS];  /* by the ring's oldest row */
    for (int oldest = 0; oldest < taps; oldest++) {
        for (int t = 0; t < taps; t++)
            offset[oldest][t] = (ptrdiff_t)(oldest + t) % taps * ROW + window->value_of[t] * OUTPUTS;
    }

    for (int x = 0; x < width; x += OUTPUTS) {
        const int columns = MIN(width - x, OUTPUTS);
        for (int y = 0, row = 0; y < out_rows + taps - 1; y++) {
            multiply_row(ring + row * ROW, OUTPUTS, in + y * stride + x, columns, window);
            row = row + 1 == taps ? 0 : row + 1;  /* the oldest now */
            if (y >= taps - 1)
                add_products(out + (y - taps + 1) * out_stride + x, columns, ring, offset[row], taps);
        }
    }
}

void iqa_convolve_zen3_avx2(const float *img, int w, int h, const float *window_h, const float *window_v,
                            int taps_h, int taps_v, float *cache, float *result)
{
    assert(taps_h <= MAX_TAPS && taps_v <= MAX_TAPS);
    const int out_w = w - taps_h + 1, out_h = h - taps_v + 1;
    if (out_w < 1 || out_h < 1)
        return;
    const Window across = find_values(window_h, taps_h), down = find_values(window_v, taps_v);
    filter_across(cache, img, w, out_w, h, &across);
    filter_down(result, out_w, cache, w, out_w, out_h, &down);
}
