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
#include "feature/x86/vif_avx512.h"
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
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512)
        fn = vif_statistic_8_avx512;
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
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512)
        fn = vif_statistic_16_avx512;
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
        fn = vif_subsample_rd_8_avx2;  /* with AVX-512 too: integer_vif.c, init() */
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
        fn = vif_subsample_rd_16_avx2;  /* with AVX-512 too: integer_vif.c, init() */
#elif ARCH_AARCH64
    if (cpu_flags & VMAF_ARM_CPU_FLAG_NEON)
        fn = vif_subsample_rd_16_neon;
#endif
    return fn;
}

static const struct { unsigned w, h; } sizes[] = {
    { 32,  32 },
    { 64,  36 },
    { 173, 41 },
};

/* The statistic's widths: up to 80 (step 1: every number of columns left over
 * by blocks of 16), and one of about 2080 */
static const unsigned statistic_h = 17;

static unsigned next_statistic_w(unsigned w, unsigned step)
{
    return w + (w < 80 ? step : 2003);
}

/* VMAF's gain limit, NEG's, and one between */
static const double gain_limits[] = { DEFAULT_VIF_ENHN_GAIN_LIMIT, 1.0, 1.2 };

/* Pictures the statistic is taken of */
enum {
    NOISE,        /* ref and dis unrelated */
    CONTRAST,     /* dis with twice ref's contrast: a gain the limits cut */
    EXTREMES,     /* the lowest and the highest sample, at random */
    WHITE,        /* the highest sample, but for a few */
    BLACK,        /* the lowest one, but for a few */
    NEARLY_FLAT,  /* the rounding of the means makes some variances negative */
    GRAIN,        /* the same dis; ref with variances around the least that
                     counts as texture, 2 in 8 bits */
    CONTENTS
};

/*
 * Fills the pictures, with samples past their width too: the statistic may read
 * those, but must not depend on them.
 */
static void draw_pictures(VifBuffer *buf, int bpc, int scale, int content)
{
    const int bytes = bpc == 8 && !scale ? 1 : 2;
    const unsigned max = scale ? 0xffff : (1u << bpc) - 1;  /* after scale 0: 16 bits */
    const unsigned flat_ref = checkasm_rand_uint32() % (max / 2);
    const unsigned flat_dis = checkasm_rand_uint32() % (max / 2);

    for (ptrdiff_t at = 0; at < statistic_h * buf->stride; at += bytes) {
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
        }
        memcpy((char *) buf->ref + at, &ref, bytes);
        memcpy((char *) buf->dis + at, &dis, bytes);
    }
    pad_top_and_bottom(*buf, statistic_h, vif_filter1d_width[scale]);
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
    const unsigned h = statistic_h;
    for (unsigned w = 2; w < 2100; w = next_statistic_w(w, 1)) {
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
    const unsigned h = statistic_h;
    for (unsigned w = 2; w < 2100; w = next_statistic_w(w, 1)) {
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
    const unsigned h = statistic_h;
    for (unsigned w = 2; w < 2100; w = next_statistic_w(w, 7)) {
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

static void check_subsample_rd_8(void)
{
    checkasm_declare(void, VifBuffer, unsigned, unsigned);

    if (!checkasm_check_func(get_subsample_rd_8(checkasm_get_cpu_flags()),
                              "subsample_rd_8"))
        return;

    for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); i++) {
        const unsigned w = sizes[i].w, h = sizes[i].h;

        VifBuffer buf_c, buf_a;
        if (vif_buffer_alloc(&buf_c, w, h, 8)) continue;
        if (vif_buffer_alloc(&buf_a, w, h, 8)) {
            vif_buffer_free(&buf_c);
            continue;
        }

        uint8_t *ref_c = buf_c.ref, *dis_c = buf_c.dis;
        uint8_t *ref_a = buf_a.ref, *dis_a = buf_a.dis;
        for (unsigned r = 0; r < h; r++)
            for (unsigned c = 0; c < w; c++) {
                const uint8_t rv = (uint8_t) checkasm_rand_uint32();
                const uint8_t dv = (uint8_t) checkasm_rand_uint32();
                ref_c[r * buf_c.stride + c] = ref_a[r * buf_a.stride + c] = rv;
                dis_c[r * buf_c.stride + c] = dis_a[r * buf_a.stride + c] = dv;
            }
        pad_top_and_bottom(buf_c, h, vif_filter1d_width[1]);
        pad_top_and_bottom(buf_a, h, vif_filter1d_width[1]);

        checkasm_call_ref(buf_c, w, h);
        checkasm_call(checkasm_func_new, buf_a, w, h);

        const ptrdiff_t dec_stride = buf_c.stride / sizeof(uint16_t);
        checkasm_check2d(uint16_t, (uint16_t *) buf_c.ref, dec_stride,
                          (uint16_t *) buf_a.ref, dec_stride, w / 2, h / 2,
                          "decimated_ref");
        checkasm_check2d(uint16_t, (uint16_t *) buf_c.dis, dec_stride,
                          (uint16_t *) buf_a.dis, dec_stride, w / 2, h / 2,
                          "decimated_dis");

        vif_buffer_free(&buf_c);
        vif_buffer_free(&buf_a);
    }
}

static void check_subsample_rd_16(void)
{
    checkasm_declare(void, VifBuffer, unsigned, unsigned, int, int);

    if (!checkasm_check_func(get_subsample_rd_16(checkasm_get_cpu_flags()),
                              "subsample_rd_16"))
        return;

    static const struct { int bpc, scale; } configs[] = {
        { 10, 0 },
        { 10, 1 },
        { 10, 2 },
    };

    for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); i++) {
        for (size_t j = 0; j < sizeof(configs) / sizeof(*configs); j++) {
            const unsigned w = sizes[i].w, h = sizes[i].h;
            const int bpc = configs[j].bpc, scale = configs[j].scale;
            const uint16_t mask = (uint16_t) ((1 << bpc) - 1);

            VifBuffer buf_c, buf_a;
            if (vif_buffer_alloc(&buf_c, w, h, bpc)) continue;
            if (vif_buffer_alloc(&buf_a, w, h, bpc)) {
                vif_buffer_free(&buf_c);
                continue;
            }

            uint16_t *ref_c = buf_c.ref, *dis_c = buf_c.dis;
            uint16_t *ref_a = buf_a.ref, *dis_a = buf_a.dis;
            const ptrdiff_t stride = buf_c.stride / sizeof(uint16_t);
            for (unsigned r = 0; r < h; r++)
                for (unsigned c = 0; c < w; c++) {
                    const uint16_t rv =
                        (uint16_t) checkasm_rand_uint32() & mask;
                    const uint16_t dv =
                        (uint16_t) checkasm_rand_uint32() & mask;
                    ref_c[r * stride + c] = ref_a[r * stride + c] = rv;
                    dis_c[r * stride + c] = dis_a[r * stride + c] = dv;
                }
            pad_top_and_bottom(buf_c, h, vif_filter1d_width[scale + 1]);
            pad_top_and_bottom(buf_a, h, vif_filter1d_width[scale + 1]);

            checkasm_call_ref(buf_c, w, h, scale, bpc);
            checkasm_call(checkasm_func_new, buf_a, w, h, scale, bpc);

            char name[64];
            const ptrdiff_t dec_stride = buf_c.stride / sizeof(uint16_t);
            snprintf(name, sizeof(name), "decimated_ref_bpc%d_scale%d", bpc,
                      scale);
            checkasm_check2d(uint16_t, (uint16_t *) buf_c.ref, dec_stride,
                              (uint16_t *) buf_a.ref, dec_stride, w / 2,
                              h / 2, name);
            snprintf(name, sizeof(name), "decimated_dis_bpc%d_scale%d", bpc,
                      scale);
            checkasm_check2d(uint16_t, (uint16_t *) buf_c.dis, dec_stride,
                              (uint16_t *) buf_a.dis, dec_stride, w / 2,
                              h / 2, name);

            vif_buffer_free(&buf_c);
            vif_buffer_free(&buf_a);
        }
    }
}

void checkasm_check_vif(void)
{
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
