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

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <checkasm/checkasm.h>
#include <checkasm/test.h>
#include <checkasm/utils.h>

#include "config.h"
#include "cpu.h"
#include "feature/integer_vif.h"

#if ARCH_X86
#include "feature/x86/vif_avx2.h"
#if HAVE_AVX512
#include "feature/x86/vif_avx512icl.h"
#endif
#elif ARCH_AARCH64
#include "feature/arm64/vif_neon.h"
#endif

void pad_top_and_bottom(VifBuffer buf, unsigned h, int fwidth);

typedef void (*vif_statistic_8_fn)(struct VifPublicState *s, float *num,
                                    float *den, unsigned w, unsigned h);
typedef void (*vif_statistic_16_fn)(struct VifPublicState *s, float *num,
                                     float *den, unsigned w, unsigned h,
                                     int bpc, int scale);
typedef void (*subsample_rd_8_fn)(VifBuffer buf, unsigned w, unsigned h);
typedef void (*subsample_rd_16_fn)(VifBuffer buf, unsigned w, unsigned h,
                                    int scale, int bpc);

static vif_statistic_8_fn get_vif_statistic_8(unsigned cpu_flags)
{
    vif_statistic_8_fn fn = vif_statistic_8;
#if ARCH_X86
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2)
        fn = vif_statistic_8_avx2;
#if HAVE_AVX512
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512ICL)
        fn = vif_statistic_8_avx512icl;
#endif
#elif ARCH_AARCH64
    if (cpu_flags & VMAF_ARM_CPU_FLAG_NEON)
        fn = vif_statistic_8_neon;
#endif
    return fn;
}

static vif_statistic_16_fn get_vif_statistic_16(unsigned cpu_flags)
{
    vif_statistic_16_fn fn = vif_statistic_16;
#if ARCH_X86
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2)
        fn = vif_statistic_16_avx2;
#if HAVE_AVX512
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512ICL)
        fn = vif_statistic_16_avx512icl;
#endif
#elif ARCH_AARCH64
    if (cpu_flags & VMAF_ARM_CPU_FLAG_NEON)
        fn = vif_statistic_16_neon;
#endif
    return fn;
}

typedef void (*vif_two_limits_fn)(struct VifPublicState *s,
                                  const double gain_limits[2], float num[2],
                                  float *den, unsigned w, unsigned h, int bpc,
                                  int scale);

/* Two gain limits at once, against the plain C for one after the other */
static void vif_two_limits(struct VifPublicState *s,
                           const double gain_limits[2], float num[2],
                           float *den, unsigned w, unsigned h, int bpc,
                           int scale)
{
    for (int l = 0; l < 2; l++) {
        s->vif_enhn_gain_limit = gain_limits[l];
        if (bpc == 8 && !scale)
            vif_statistic_8(s, &num[l], den, w, h);
        else
            vif_statistic_16(s, &num[l], den, w, h, bpc, scale);
    }
}

#if ARCH_X86
static void vif_two_limits_avx2(struct VifPublicState *s,
                                const double gain_limits[2], float num[2],
                                float *den, unsigned w, unsigned h, int bpc,
                                int scale)
{
    if (bpc == 8 && !scale)
        vif_statistic_8_two_limits_avx2(s, gain_limits, num, den, w, h);
    else
        vif_statistic_16_two_limits_avx2(s, gain_limits, num, den, w, h, bpc,
                                         scale);
}

#if HAVE_AVX512
static void vif_two_limits_avx512icl(struct VifPublicState *s,
                                     const double gain_limits[2], float num[2],
                                     float *den, unsigned w, unsigned h, int bpc,
                                     int scale)
{
    if (bpc == 8 && !scale)
        vif_statistic_8_two_limits_avx512icl(s, gain_limits, num, den, w, h);
    else
        vif_statistic_16_two_limits_avx512icl(s, gain_limits, num, den, w, h,
                                              bpc, scale);
}
#endif
#elif ARCH_AARCH64
static void vif_two_limits_neon(struct VifPublicState *s,
                                const double gain_limits[2], float num[2],
                                float *den, unsigned w, unsigned h, int bpc,
                                int scale)
{
    if (bpc == 8 && !scale)
        vif_statistic_8_two_limits_neon(s, gain_limits, num, den, w, h);
    else
        vif_statistic_16_two_limits_neon(s, gain_limits, num, den, w, h, bpc,
                                         scale);
}
#endif

static vif_two_limits_fn get_vif_two_limits(unsigned cpu_flags)
{
    (void) cpu_flags;
#if ARCH_X86
#if HAVE_AVX512
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512ICL)
        return vif_two_limits_avx512icl;
#endif
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2) return vif_two_limits_avx2;
#elif ARCH_AARCH64
    if (cpu_flags & VMAF_ARM_CPU_FLAG_NEON) return vif_two_limits_neon;
#endif
    return vif_two_limits;
}

static subsample_rd_8_fn get_subsample_rd_8(unsigned cpu_flags)
{
    subsample_rd_8_fn fn = subsample_rd_8;
#if ARCH_X86
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2)
        fn = vif_subsample_rd_8_avx2;
#if HAVE_AVX512
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512ICL)
        fn = vif_subsample_rd_8_avx512icl;
#endif
#elif ARCH_AARCH64
    if (cpu_flags & VMAF_ARM_CPU_FLAG_NEON)
        fn = vif_subsample_rd_8_neon;
#endif
    return fn;
}

static subsample_rd_16_fn get_subsample_rd_16(unsigned cpu_flags)
{
    subsample_rd_16_fn fn = subsample_rd_16;
#if ARCH_X86
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2)
        fn = vif_subsample_rd_16_avx2;
#if HAVE_AVX512
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512ICL)
        fn = vif_subsample_rd_16_avx512icl;
#endif
#elif ARCH_AARCH64
    if (cpu_flags & VMAF_ARM_CPU_FLAG_NEON)
        fn = vif_subsample_rd_16_neon;
#endif
    return fn;
}

/* The pictures' widths: up to 130 (step 1: every number of columns left over
 * by blocks of up to 64), and one of about 2130 */
static const unsigned picture_h = 17;
static const unsigned last_w = 2150;

static unsigned next_w(unsigned w, unsigned step)
{
    return w + (w < 130 ? step : 2003);
}

/* VMAF's gain limit, NEG's, and one between */
static const double gain_limits[] = { DEFAULT_VIF_ENHN_GAIN_LIMIT, 1.0, 1.2 };

/* What the pictures hold */
enum {
    NOISE,        /* ref and dis unrelated */
    CONTRAST,     /* dis with twice ref's contrast: a gain the limits cut */
    EXTREMES,     /* the lowest and the highest sample, at random */
    WHITE,        /* the highest sample, but for a few */
    BLACK,        /* the lowest one, but for a few */
    NEARLY_FLAT,  /* the rounding of the means makes some variances negative */
    GRAIN,        /* the same dis; ref with variances around the least that
                     counts as texture, 2 in 8 bits */
    ALL_LOWEST,   /* the lowest sample alone */
    ALL_HIGHEST,  /* the highest sample alone: the largest sum of a filter */
    CHECKERBOARD, /* the two in turn, along rows and columns; dis the inverse */
    CONTENTS
};

/*
 * Fills the pictures, with samples past their width too: the code may read those,
 * but must not depend on them.
 */
static void draw_pictures(VifBuffer *buf, int bpc, int scale, int content)
{
    const int bytes = bpc == 8 && !scale ? 1 : 2;
    const unsigned max = scale ? 0xffff : (1u << bpc) - 1;  /* after scale 0: 16 bits */
    const unsigned flat_ref = checkasm_rand_uint32() % (max / 2);
    const unsigned flat_dis = checkasm_rand_uint32() % (max / 2);

    for (ptrdiff_t at = 0; at < picture_h * buf->stride; at += bytes) {
        const unsigned a = checkasm_rand_uint32(), b = checkasm_rand_uint32();
        unsigned ref = a & max, dis = b & max;
        if (content == CONTRAST) {
            ref = (a & max) >> 1;
            dis = 2 * ref + (b & 1);
        } else if (content == EXTREMES) {
            ref = a & 1 ? max : 0;
            dis = b & 1 ? max : 0;
        } else if (content == WHITE || content == BLACK) {
            ref = (content == WHITE) == (a % 16 != 0) ? max : 0;
            dis = (content == WHITE) == (b % 16 != 0) ? max : 0;
        } else if (content == NEARLY_FLAT || content == GRAIN) {
            ref = flat_ref + a % (content == GRAIN ? 5 * (max + 1) / 256 : 2);
            dis = flat_dis + (b % 64 == 0);
        } else if (content == ALL_LOWEST || content == ALL_HIGHEST) {
            ref = dis = content == ALL_HIGHEST ? max : 0;
        } else if (content == CHECKERBOARD) {
            const ptrdiff_t row = at / buf->stride, column = at % buf->stride / bytes;
            ref = (row + column) % 2 ? max : 0;
            dis = max - ref;
        }
        memcpy((char *) buf->ref + at, &ref, bytes);
        memcpy((char *) buf->dis + at, &dis, bytes);
    }
    pad_top_and_bottom(*buf, picture_h, vif_filter1d_width[scale]);
}

static void check_vif_statistic_8(void)
{
    checkasm_declare(void, struct VifPublicState *, float *, float *,
                      unsigned, unsigned);

    if (!checkasm_check_func(get_vif_statistic_8(checkasm_get_cpu_flags()),
                              "vif_statistic_8"))
        return;

    static VifPublicState s;
    log_generate(s.log2_table);
    const unsigned h = picture_h;
    for (unsigned w = 2; w < last_w; w = next_w(w, 1)) {
        if (vif_buffer_alloc(&s.buf, w, h, 8)) continue;

        for (int content = 0; content < CONTENTS; content++) {
            draw_pictures(&s.buf, 8, 0, content);

            for (size_t l = 0; l < sizeof(gain_limits) / sizeof(*gain_limits); l++) {
                s.vif_enhn_gain_limit = gain_limits[l];
                float num_c = 0, den_c = 0, num_a = 0, den_a = 0;
                checkasm_call_ref(&s, &num_c, &den_c, w, h);
                checkasm_call_new(&s, &num_a, &den_a, w, h);

                if (num_c != num_a || den_c != den_a) {
                    if (checkasm_fail())
                        fprintf(stderr,
                                "%ux%u content=%d limit=%g: expected {%f,%f}, "
                                "got {%f,%f}\n",
                                w, h, content, gain_limits[l], num_c, den_c,
                                num_a, den_a);
                }
            }
        }
        vif_buffer_free(&s.buf);
    }
}

static void check_vif_statistic_16(void)
{
    checkasm_declare(void, struct VifPublicState *, float *, float *,
                      unsigned, unsigned, int, int);

    if (!checkasm_check_func(get_vif_statistic_16(checkasm_get_cpu_flags()),
                              "vif_statistic_16"))
        return;

    static const struct { int bpc, scale; } configs[] = {
        { 10, 0 }, { 12, 0 }, { 16, 0 },
        { 10, 1 }, { 10, 2 }, { 10, 3 },
    };

    static VifPublicState s;
    log_generate(s.log2_table);
    const unsigned h = picture_h;
    for (unsigned w = 2; w < last_w; w = next_w(w, 1)) {
        if (vif_buffer_alloc(&s.buf, w, h, 16)) continue;

        for (size_t j = 0; j < CONTENTS * sizeof(configs) / sizeof(*configs); j++) {
            const int content = j % CONTENTS;
            const int bpc = configs[j / CONTENTS].bpc, scale = configs[j / CONTENTS].scale;
            draw_pictures(&s.buf, bpc, scale, content);

            for (size_t l = 0; l < sizeof(gain_limits) / sizeof(*gain_limits); l++) {
                s.vif_enhn_gain_limit = gain_limits[l];
                float num_c = 0, den_c = 0, num_a = 0, den_a = 0;
                checkasm_call_ref(&s, &num_c, &den_c, w, h, bpc, scale);
                checkasm_call_new(&s, &num_a, &den_a, w, h, bpc, scale);

                if (num_c != num_a || den_c != den_a) {
                    if (checkasm_fail())
                        fprintf(stderr,
                                "%ux%u bpc=%d scale=%d content=%d limit=%g: "
                                "expected {%f,%f}, got {%f,%f}\n",
                                w, h, bpc, scale, content, gain_limits[l],
                                num_c, den_c, num_a, den_a);
                }
            }
        }
        vif_buffer_free(&s.buf);
    }
}

static void check_vif_two_limits(void)
{
    checkasm_declare(void, struct VifPublicState *, const double *, float *,
                      float *, unsigned, unsigned, int, int);

    if (!checkasm_check_func(get_vif_two_limits(checkasm_get_cpu_flags()),
                              "vif_two_limits"))
        return;

    static const struct { int bpc, scale; } configs[] = {
        { 8, 0 }, { 10, 0 }, { 8, 1 }, { 8, 2 }, { 8, 3 },
    };

    static VifPublicState s;
    log_generate(s.log2_table);
    const unsigned h = picture_h;
    for (unsigned w = 2; w < last_w; w = next_w(w, 7)) {
        for (size_t j = 0; j < CONTENTS * sizeof(configs) / sizeof(*configs); j++) {
            const int content = j % CONTENTS;
            const int bpc = configs[j / CONTENTS].bpc, scale = configs[j / CONTENTS].scale;
            if (vif_buffer_alloc(&s.buf, w, h, scale ? 16 : bpc)) continue;
            draw_pictures(&s.buf, bpc, scale, content);

            float num_c[2] = { 0 }, num_a[2] = { 0 }, den_c = 0, den_a = 0;
            checkasm_call_ref(&s, gain_limits, num_c, &den_c, w, h, bpc, scale);
            checkasm_call_new(&s, gain_limits, num_a, &den_a, w, h, bpc, scale);

            if (num_c[0] != num_a[0] || num_c[1] != num_a[1] || den_c != den_a) {
                if (checkasm_fail())
                    fprintf(stderr,
                            "%ux%u bpc=%d scale=%d content=%d: expected "
                            "{%f,%f,%f}, got {%f,%f,%f}\n",
                            w, h, bpc, scale, content, num_c[0], num_c[1],
                            den_c, num_a[0], num_a[1], den_a);
            }
            vif_buffer_free(&s.buf);
        }
    }
}

/* The same pictures in two buffers. Returns non-zero without any */
static int draw_two_copies(VifBuffer *a, VifBuffer *b, unsigned w, int bpc,
                           int scale, int content)
{
    if (vif_buffer_alloc(a, w, picture_h, bpc)) return -1;
    if (vif_buffer_alloc(b, w, picture_h, bpc)) {
        vif_buffer_free(a);
        return -1;
    }
    draw_pictures(a, bpc, scale, content);

    enum { PADDING = 8 };  /* rows above and below: vif_buffer_alloc */
    const ptrdiff_t above = PADDING * a->stride;
    const size_t bytes = (picture_h + 2 * PADDING) * a->stride;
    memcpy((char *) b->ref - above, (char *) a->ref - above, bytes);
    memcpy((char *) b->dis - above, (char *) a->dis - above, bytes);
    return 0;
}

/* The smaller pictures, with the rows above and below them that the statistic of `scale` + 1 reads */
static void check_downsampled(const VifBuffer *c, const VifBuffer *a, unsigned w,
                              int scale, const char *name)
{
    const int padding = vif_filter1d_width[scale + 1] / 2;
    const int h = picture_h / 2 + 2 * padding;
    const ptrdiff_t stride = c->stride / (ptrdiff_t) sizeof(uint16_t);
    const ptrdiff_t first = -padding * stride;
    checkasm_check2d(uint16_t, (uint16_t *) c->ref + first, stride,
                      (uint16_t *) a->ref + first, stride, w / 2, h, name);
    checkasm_check2d(uint16_t, (uint16_t *) c->dis + first, stride,
                      (uint16_t *) a->dis + first, stride, w / 2, h, name);
}

static void check_subsample_rd_8(void)
{
    checkasm_declare(void, VifBuffer, unsigned, unsigned);

    if (!checkasm_check_func(get_subsample_rd_8(checkasm_get_cpu_flags()),
                              "subsample_rd_8"))
        return;

    const unsigned h = picture_h;
    for (unsigned w = 2; w < last_w; w = next_w(w, 1)) {
        for (int content = 0; content < CONTENTS; content++) {
            VifBuffer buf_c, buf_a;
            if (draw_two_copies(&buf_c, &buf_a, w, 8, 0, content)) continue;

            checkasm_call_ref(buf_c, w, h);
            checkasm_call(checkasm_func_new, buf_a, w, h);

            check_downsampled(&buf_c, &buf_a, w, 0, "bpc8_scale0");
            vif_buffer_free(&buf_c);
            vif_buffer_free(&buf_a);
        }
    }
}

static void check_subsample_rd_16(void)
{
    checkasm_declare(void, VifBuffer, unsigned, unsigned, int, int);

    if (!checkasm_check_func(get_subsample_rd_16(checkasm_get_cpu_flags()),
                              "subsample_rd_16"))
        return;

    static const struct { int bpc, scale, sample_bits; } configs[] = {
        { 9, 0, 9 }, { 10, 0, 10 }, { 12, 0, 12 }, { 16, 0, 16 },
        { 10, 1, 16 }, { 10, 2, 16 },
#if !ARCH_AARCH64
        /* a file with junk above its 10 bits: the NEON code (arm64/vif_neon.c)
         * is equal to C for samples within the bit depth only */
        { 10, 0, 16 },
#endif
    };

    const unsigned h = picture_h;
    for (unsigned w = 2; w < last_w; w = next_w(w, 1)) {
        for (size_t j = 0; j < CONTENTS * sizeof(configs) / sizeof(*configs); j++) {
            const int content = j % CONTENTS;
            const int bpc = configs[j / CONTENTS].bpc, scale = configs[j / CONTENTS].scale;
            const int sample_bits = configs[j / CONTENTS].sample_bits;

            VifBuffer buf_c, buf_a;
            if (draw_two_copies(&buf_c, &buf_a, w, sample_bits, scale, content)) continue;

            checkasm_call_ref(buf_c, w, h, scale, bpc);
            checkasm_call(checkasm_func_new, buf_a, w, h, scale, bpc);

            char name[64];
            snprintf(name, sizeof(name), "bpc%d_scale%d", bpc, scale);
            check_downsampled(&buf_c, &buf_a, w, scale, name);
            vif_buffer_free(&buf_c);
            vif_buffer_free(&buf_a);
        }
    }
}

typedef void (*vif_log2_fn)(uint32_t *dst, const uint32_t *x, unsigned n);

static uint16_t log2_table[65537];

static void vif_log2(uint32_t *dst, const uint32_t *x, unsigned n)
{
    for (unsigned i = 0; i < n; i++) dst[i] = log2_32(log2_table, x[i]);
}

static vif_log2_fn get_vif_log2(unsigned cpu_flags)
{
    vif_log2_fn fn = vif_log2;
    (void) cpu_flags;
#if ARCH_X86
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2) fn = vif_log2_avx2;
#if HAVE_AVX512
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512ICL) fn = vif_log2_avx512icl;
#endif
#endif
    return fn;
}

/*
 * The logarithm the statistic takes, for numbers from 2^17 to 2^31 - 1: every
 * value of the 16 bits it depends on, at every place they can be at
 */
static void check_vif_log2(void)
{
    checkasm_declare(void, uint32_t *, const uint32_t *, unsigned);

    if (!checkasm_check_func(get_vif_log2(checkasm_get_cpu_flags()), "vif_log2"))
        return;

    enum { N = 1 << 15 };
    static uint32_t x[N], dst_c[N], dst_a[N];
    log_generate(log2_table);
    for (int below = 2; below < 16; below++) {
        const uint32_t lower_bits = (1u << below) - 1;
        for (unsigned i = 0; i < N; i++) {
            const uint32_t noise = i & 1 ? lower_bits : checkasm_rand_uint32() & lower_bits;
            x[i] = (N + i) << below | noise;
        }
        checkasm_call_ref(dst_c, x, N);
        checkasm_call_new(dst_a, x, N);
        for (unsigned i = 0; i < N; i++) {
            if (dst_c[i] == dst_a[i]) continue;
            if (checkasm_fail())
                fprintf(stderr, "log2 of %u: expected %u, got %u\n", x[i], dst_c[i], dst_a[i]);
            break;
        }
    }
}

void checkasm_check_vif(void)
{
    check_vif_log2();
    checkasm_report("vif_log2");

    check_vif_statistic_8();
    checkasm_report("vif_statistic_8");

    check_vif_statistic_16();
    checkasm_report("vif_statistic_16");

    check_vif_two_limits();
    checkasm_report("vif_two_limits");

    check_subsample_rd_8();
    checkasm_report("subsample_rd_8");

    check_subsample_rd_16();
    checkasm_report("subsample_rd_16");
}
