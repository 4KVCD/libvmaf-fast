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
 * The filter of SSIM and MS-SSIM (iqa/convolve.c) for their window, 11 taps
 * each way, against plain C: outputs of every width from 1 to 130, so that a
 * row ends at every place of a vector, and odd heights too.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <checkasm/checkasm.h>
#include <checkasm/test.h>
#include <checkasm/utils.h>

#include "config.h"
#include "cpu.h"

#if ARCH_X86
#include "feature/x86/convolve_avx2.h"
#include "feature/x86/convolve_zen3_avx2.h"
#if HAVE_AVX512
#include "feature/x86/convolve_avx512icl.h"
#endif
#elif ARCH_AARCH64
#include "feature/arm64/convolve_neon.h"
#endif

enum {
    TAPS = 11,
    MAX_WIDTH = 130,      /* of the outputs */
    MAX_HEIGHT = 13,
    INPUTS = (MAX_WIDTH + TAPS - 1) * (MAX_HEIGHT + TAPS - 1),
};

/* The outputs, (w - TAPS + 1) x (h - TAPS + 1) of them, of a w x h picture;
 * cache has room for w x h floats */
typedef void (*convolve_fn)(const float *img, int w, int h, const float *window_h,
                            const float *window_v, float *cache, float *out);

/* An output from the TAPS inputs from in[0], `step` apart */
static float filter_c(const float *in, ptrdiff_t step, const float *window)
{
    double sum = 0.0;
    for (int t = 0; t < TAPS; t++) {
        const float product = in[t * step] * window[t];
        sum += product;
    }
    return (float)sum;
}

static void convolve_c(const float *img, int w, int h, const float *window_h, const float *window_v,
                       float *cache, float *out)
{
    const int out_w = w - TAPS + 1, out_h = h - TAPS + 1;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < out_w; x++)
            cache[y * w + x] = filter_c(img + y * w + x, 1, window_h);
    for (int y = 0; y < out_h; y++)
        for (int x = 0; x < out_w; x++)
            out[y * out_w + x] = filter_c(cache + y * w + x, w, window_v);
}

#if ARCH_X86
static void convolve_avx2(const float *img, int w, int h, const float *window_h,
                          const float *window_v, float *cache, float *out)
{
    int out_w, out_h;
    iqa_convolve_avx2((float *)img, w, h, window_h, window_v, TAPS, TAPS, 1, cache, out, &out_w, &out_h);
}

static void convolve_zen3_avx2(const float *img, int w, int h, const float *window_h,
                               const float *window_v, float *cache, float *out)
{
    iqa_convolve_zen3_avx2(img, w, h, window_h, window_v, TAPS, TAPS, cache, out);
}
#elif ARCH_AARCH64
static void convolve_neon(const float *img, int w, int h, const float *window_h,
                          const float *window_v, float *cache, float *out)
{
    int out_w, out_h;
    iqa_convolve_neon((float *)img, w, h, window_h, window_v, TAPS, TAPS, cache, out, &out_w, &out_h);
}
#endif

static convolve_fn get_convolve(unsigned cpu_flags)
{
    convolve_fn fn = convolve_c;
#if ARCH_X86
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2)
        fn = convolve_avx2;
#if HAVE_AVX512
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512ICL)
        fn = iqa_convolve_avx512icl;
#endif
#elif ARCH_AARCH64
    if (cpu_flags & VMAF_ARM_CPU_FLAG_NEON)
        fn = convolve_neon;
#endif
    return fn;
}

/* The AVX2 filter for AMD's Zen 3, checked on every processor with AVX2 */
static convolve_fn get_convolve_zen3(unsigned cpu_flags)
{
#if ARCH_X86
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2)
        return convolve_zen3_avx2;
#endif
    return convolve_c;
}

static float random_fraction(void)
{
    return (float)(checkasm_rand() & 0xFFFF) / 65536.0f;
}

static void random_window(float *window)
{
    for (int t = 0; t <= TAPS / 2; t++)
        window[t] = window[TAPS - 1 - t] = random_fraction() - 0.3f;
}

/* Small values, and large ones of both signs: with a symmetric window those
 * often cancel out, and the sum left over shows the order of the additions. */
static void fill(float *img, int with_large)
{
    for (int i = 0; i < INPUTS; i++) {
        img[i] = random_fraction() * 255.0f;
        if (with_large && (checkasm_rand() & 1))
            img[i] = checkasm_rand() & 1 ? 1e16f : -1e16f;
    }
}

static void check_convolve(convolve_fn fn, const char *name)
{
    static CHECKASM_ALIGN(float img[INPUTS]);
    static CHECKASM_ALIGN(float cache[INPUTS]);
    static CHECKASM_ALIGN(float want[MAX_WIDTH * MAX_HEIGHT]);
    static CHECKASM_ALIGN(float got[MAX_WIDTH * MAX_HEIGHT]);
    float window_h[TAPS], window_v[TAPS];

    checkasm_declare(void, const float *, int, int, const float *, const float *, float *, float *);

    if (!checkasm_check_func(fn, "%s", name))
        return;
    for (int width = 1; width <= MAX_WIDTH; width++) {
        const int height = 1 + checkasm_rand() % MAX_HEIGHT;
        const int w = width + TAPS - 1, h = height + TAPS - 1;
        random_window(window_h);
        random_window(window_v);
        fill(img, width & 1);
        /* nothing may be written past the outputs */
        memset(want, 0, sizeof(want));
        memset(got, 0, sizeof(got));
        checkasm_call_ref(img, w, h, window_h, window_v, cache, want);
        checkasm_call_new(img, w, h, window_h, window_v, cache, got);
        if (memcmp(want, got, sizeof(want))) {
            if (checkasm_fail())
                fprintf(stderr, "%dx%d outputs differ\n", width, height);
            break;
        }
    }
    checkasm_bench_new(img, MAX_WIDTH + TAPS - 1, MAX_HEIGHT + TAPS - 1, window_h, window_v, cache, got);
}

void checkasm_check_ssim(void)
{
    check_convolve(get_convolve(checkasm_get_cpu_flags()), "iqa_convolve_11");
    check_convolve(get_convolve_zen3(checkasm_get_cpu_flags()), "iqa_convolve_11_zen3");
    checkasm_report("iqa_convolve");
}
