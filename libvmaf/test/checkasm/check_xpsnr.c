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
 * XPSNR's sums over a strip of blocks (xpsnr_strip_* of x86/xpsnr_any_avx2.h
 * and its siblings) against a plain reading of their definition: squared
 * errors, a highpass filter given by its table of weights, and the change
 * from the pictures before. Pictures of every width from 1 to 130, so that a
 * row ends at every place of a vector, and strips of odd heights.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <checkasm/checkasm.h>
#include <checkasm/test.h>
#include <checkasm/utils.h>

#include "config.h"
#include "cpu.h"
#include "feature/xpsnr_strip.h"

#if ARCH_X86
#include "feature/x86/xpsnr_any_avx2.h"
#if HAVE_AVX512
#include "feature/x86/xpsnr_avx512icl.h"
#endif
#elif ARCH_AARCH64
#include "feature/arm64/xpsnr_any_neon.h"
#endif

typedef void (*xpsnr_strip_fn)(const XpsnrStrip *st, uint64_t *sse, uint64_t *sa, uint64_t *ta);

/* b_val 1: the highpass at (x, y) over columns and rows -1 .. 1 */
static const int HIGHPASS[3][3] = {
    { -1, -2, -1 },
    { -2, 12, -2 },
    { -1, -2, -1 },
};

/* b_val 2: the highpass of the 2x2 samples from (x, y), over columns and
 * rows -2 .. 3 */
static const int HIGHPASS_2X2[6][6] = {
    {  0, -1, -1, -1, -1,  0 },
    { -1, -2, -3, -3, -2, -1 },
    { -1, -3, 12, 12, -3, -1 },
    { -1, -3, 12, 12, -3, -1 },
    { -1, -2, -3, -3, -2, -1 },
    {  0, -1, -1, -1, -1,  0 },
};

/* A strip's pictures, samples of 8 or 16 bits */
typedef struct Reader {
    const XpsnrStrip *st;
    int bytes;
} Reader;

static int sample(const Reader *r, const void *picture, ptrdiff_t stride, int x, int y)
{
    const ptrdiff_t at = y * stride + x;
    return r->bytes == 1 ? ((const uint8_t *)picture)[at] : ((const uint16_t *)picture)[at];
}

static int highpass(const Reader *r, int x, int y)
{
    const XpsnrStrip *st = r->st;
    const int taps = st->b_val == 1 ? 3 : 6, before = st->b_val;
    int f = 0;
    for (int dy = 0; dy < taps; dy++)
        for (int dx = 0; dx < taps; dx++)
            f += (st->b_val == 1 ? HIGHPASS[dy][dx] : HIGHPASS_2X2[dy][dx]) *
                 sample(r, st->org, st->so, x + dx - before, y + dy - before);
    return f;
}

/* The change at (x, y) since the picture before (first order), or the change
 * of that change (second order) */
static int change(const Reader *r, int x, int y)
{
    const XpsnrStrip *st = r->st;
    const int m0 = sample(r, st->org, st->so, x, y), m1 = sample(r, st->m1, st->s1, x, y);
    return st->second_order ? m0 - 2 * m1 + sample(r, st->m2, st->s2, x, y) : m0 - m1;
}

/* The sums of the block of columns x0 .. x1 - 1 */
static void block_sums(const Reader *r, int x0, int x1, uint64_t *sse, uint64_t *sa, uint64_t *ta)
{
    const XpsnrStrip *st = r->st;
    const int step = st->b_val;
    /* the highpass stays b_val samples off the picture's left and right edge */
    const int first = x0 ? x0 : step, end = x1 < st->w ? x1 : x1 - step;
    const int too_narrow = step == 2 && end - x0 <= 12;  /* FFmpeg drops its sum */
    *sse = *sa = *ta = 0;
    for (int y = 0; y < st->height; y++) {
        for (int x = x0; x < x1; x++) {
            const int e = sample(r, st->org, st->so, x, y) - sample(r, st->rec, st->sr, x, y);
            *sse += (uint64_t)(e * e);
        }
    }
    for (int y = st->y_act; y < st->h_act && !too_narrow; y += step)
        for (int x = first; x < end; x += step)
            *sa += (uint64_t)abs(highpass(r, x, y));
    for (int y = 0; y < st->height; y += step) {
        for (int x = x0; x < x1; x += step) {
            int t = 0;
            for (int i = 0; i < step * step; i++)
                t += change(r, x + i % step, y + i / step);
            *ta += (uint64_t)abs(t);
        }
    }
}

static void strip_c(const XpsnrStrip *st, int bytes, uint64_t *sse, uint64_t *sa, uint64_t *ta)
{
    const Reader r = { st, bytes };
    for (int x = 0, block = 0; x < st->w; x += st->b, block++)
        block_sums(&r, x, x + st->b < st->w ? x + st->b : st->w, &sse[block], &sa[block], &ta[block]);
}

static void xpsnr_strip_c_8(const XpsnrStrip *st, uint64_t *sse, uint64_t *sa, uint64_t *ta)
{
    strip_c(st, 1, sse, sa, ta);
}

static void xpsnr_strip_c_16(const XpsnrStrip *st, uint64_t *sse, uint64_t *sa, uint64_t *ta)
{
    strip_c(st, 2, sse, sa, ta);
}

static xpsnr_strip_fn get_xpsnr_strip(unsigned cpu_flags, int bytes)
{
    xpsnr_strip_fn fn = bytes == 1 ? xpsnr_strip_c_8 : xpsnr_strip_c_16;
#if ARCH_X86
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2)
        fn = bytes == 1 ? xpsnr_strip_avx2_8 : xpsnr_strip_avx2_16;
#if HAVE_AVX512
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512ICL)
        fn = bytes == 1 ? xpsnr_strip_avx512icl_8 : xpsnr_strip_avx512icl_16;
#endif
#elif ARCH_AARCH64
    if (cpu_flags & VMAF_ARM_CPU_FLAG_NEON)
        fn = bytes == 1 ? xpsnr_strip_neon_8 : xpsnr_strip_neon_16;
#endif
    return fn;
}

enum {
    MAX_WIDTH = 130,
    MAX_HEIGHT = 33,
    ROWS_AROUND = 3,      /* the highpass reads them above and below a strip */
    STRIDE = 160,
    SAMPLES = STRIDE * (MAX_HEIGHT + 2 * ROWS_AROUND),
    MAX_BLOCKS = MAX_WIDTH / 4 + 1,
    PICTURES = 4,         /* original, reconstruction and the two before */
};

/* What a picture is made of. Sums of a filter's extremes come only from
 * samples at both ends of their range, for the 2x2 filter from squares of them. */
enum { ANY_SAMPLES, EXTREMES, EXTREME_SQUARES, FILLS };

static void fill(uint16_t *samples, int bpc, int kind)
{
    const uint16_t max = (uint16_t)((1 << bpc) - 1);
    for (int i = 0; i < SAMPLES; i++) {
        const int x = i % STRIDE, y = i / STRIDE;
        if (kind == EXTREME_SQUARES && (x & 1))
            samples[i] = samples[i - 1];
        /* a strip's first row is row ROWS_AROUND, an odd one */
        else if (kind == EXTREME_SQUARES && y && !(y & 1))
            samples[i] = samples[i - STRIDE];
        else if (kind == ANY_SAMPLES)
            samples[i] = (uint16_t)checkasm_rand() & max;
        else
            samples[i] = checkasm_rand() & 1 ? max : 0;
    }
}

static void to_bytes(uint8_t *to, const uint16_t *from)
{
    for (int i = 0; i < SAMPLES; i++)
        to[i] = (uint8_t)from[i];
}

static int same_sums(const char *name, const uint64_t *want, const uint64_t *got, int blocks,
                     const XpsnrStrip *st)
{
    for (int i = 0; i < blocks; i++) {
        if (want[i] == got[i])
            continue;
        if (checkasm_fail())
            fprintf(stderr, "%s of block %d, %dx%d, blocks of %d: expected %llu, got %llu\n", name, i,
                    st->w, st->height, st->b, (unsigned long long)want[i], (unsigned long long)got[i]);
        return 0;
    }
    return 1;
}

static void check_strip(int bpc, int b_val, int second_order)
{
    static uint16_t pictures[PICTURES][SAMPLES];
    static uint8_t pictures_8[PICTURES][SAMPLES];
    const int bytes = bpc > 8 ? 2 : 1;
    uint64_t want[3][MAX_BLOCKS], got[3][MAX_BLOCKS];

    checkasm_declare(void, const XpsnrStrip *, uint64_t *, uint64_t *, uint64_t *);

    if (!checkasm_check_func(get_xpsnr_strip(checkasm_get_cpu_flags(), bytes),
                             "xpsnr_strip_%dbpc_%s_order%d", bpc, b_val == 1 ? "1x1" : "2x2",
                             second_order + 1))
        return;

    const void *from[PICTURES];
    XpsnrStrip st = { .b_val = b_val, .second_order = second_order,
                      .so = STRIDE, .sr = STRIDE, .s1 = STRIDE, .s2 = STRIDE };
    /* a picture of b_val 2 has even sides; XPSNR's blocks are multiples of 4 */
    for (int w = b_val; w <= MAX_WIDTH; w += b_val) {
        for (int i = 0; i < PICTURES; i++) {
            fill(pictures[i], bpc, w / b_val % FILLS);
            to_bytes(pictures_8[i], pictures[i]);
            from[i] = bytes == 1 ? (const void *)(pictures_8[i] + ROWS_AROUND * STRIDE)
                                 : (const void *)(pictures[i] + ROWS_AROUND * STRIDE);
        }
        st.org = from[0];
        st.rec = from[1];
        st.m1 = from[2];
        st.m2 = from[3];
        st.w = w;
        st.b = 4 * (1 + checkasm_rand() % 32);
        st.height = b_val * (1 + checkasm_rand() % (MAX_HEIGHT / b_val));
        /* the highpass leaves out the picture's first and last rows */
        st.y_act = checkasm_rand() & 1 ? b_val : 0;
        st.h_act = st.height - (checkasm_rand() & 1 ? b_val : 0);

        const int blocks = (w + st.b - 1) / st.b;
        checkasm_call_ref(&st, want[0], want[1], want[2]);
        checkasm_call_new(&st, got[0], got[1], got[2]);
        if (!same_sums("squared errors", want[0], got[0], blocks, &st) ||
            !same_sums("spatial activity", want[1], got[1], blocks, &st) ||
            !same_sums("temporal activity", want[2], got[2], blocks, &st))
            break;
    }

    st.w = 128;
    st.b = 64 * b_val;
    st.height = 32;
    st.y_act = 0;
    st.h_act = 32;
    checkasm_bench_new(&st, got[0], got[1], got[2]);
}

void checkasm_check_xpsnr(void)
{
    static const int depths[] = { 8, 10, 12 };
    for (int b_val = 1; b_val <= 2; b_val++)
        for (int second_order = 0; second_order < 2; second_order++)
            for (int i = 0; i < 3; i++)
                check_strip(depths[i], b_val, second_order);
    checkasm_report("xpsnr_strip");
}
