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
 * libvmaf-fast: psnr_hvs scores 8 blocks at a time with AVX2 and NEON, 16 with AVX-512.
 * Its scores must be the scalar code's to the last bit.
 * Fails on Arm where GCC builds the library: there only the NEON code fuses its
 * products, with clang the scalar code does, too.
 */

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "test.h"
#include "cpu.h"
#include "dict.h"
#include "feature/feature_collector.h"
#include "feature/feature_extractor.h"
#include "libvmaf/picture.h"

/* What the pictures hold */
enum {
    MIXED,    /* gradients, flat squares (blocks without variance) and hard edges */
    LOWEST,   /* the lowest sample alone */
    HIGHEST,  /* the highest one alone: the largest first coefficient */
    EXTREMES, /* the two in an uneven checkerboard: large coefficients in other places */
    RANDOM,   /* any sample */
    CONTENTS
};

/* The distorted picture is the reference with noise below `noise`, none in places. */
static int make_picture(VmafPicture *pic, unsigned bpc, unsigned w, unsigned h, uint32_t seed,
                        int content, int noise)
{
    int err = vmaf_picture_alloc(pic, VMAF_PIX_FMT_YUV420P, bpc, w, h);
    if (err) return err;
    const unsigned peak = (1u << bpc) - 1;
    uint32_t state = seed * 2654435761u + 1;
    for (int p = 0; p < 3; p++) {
        for (unsigned y = 0; y < pic->h[p]; y++) {
            uint8_t *row = (uint8_t *)pic->data[p] + y * pic->stride[p];
            for (unsigned x = 0; x < pic->w[p]; x++) {
                uint32_t value = ((x * 37 + y * 11 + p * 101) % 512) * (peak + 1) / 512;
                if ((x / 24 + y / 24) % 3 == 0)
                    value = peak / 3;                   /* flat */
                else if (((x / 13) + (y / 9)) % 7 == 0)
                    value = (x & 1) ? peak : 0;         /* edges */
                state = state * 1664525u + 1013904223u;
                if (content == LOWEST || content == HIGHEST)
                    value = content == HIGHEST ? peak : 0;
                else if (content == EXTREMES)
                    value = ((x * 2654435761u ^ y * 1013904223u) >> 13) % 2 ? peak : 0;
                else if (content == RANDOM)
                    value = (x * 2654435761u ^ (y * 64 + x) * 1013904223u) >> (32 - bpc);
                if (noise && (x / 40) % 4) {
                    const uint32_t change = (state >> 16) % (unsigned)noise;
                    value = value >= change ? value - change : value + change;
                    if (value > peak)
                        value = peak;
                }
                if (bpc > 8)
                    ((uint16_t *)row)[x] = (uint16_t)value;
                else
                    row[x] = (uint8_t)value;
            }
        }
    }
    return 0;
}

static const char *const names[] = { "psnr_hvs_y", "psnr_hvs_cb", "psnr_hvs_cr", "psnr_hvs" };

/* psnr_hvs's 4 scores of one pair; 0 on success. */
static int run_psnr_hvs(VmafPicture *ref, VmafPicture *dis, double scores[4])
{
    VmafFeatureExtractor *fex = vmaf_get_feature_extractor_by_name("psnr_hvs");
    VmafFeatureExtractorContext *ctx;
    if (!fex || vmaf_feature_extractor_context_create(&ctx, fex, NULL))
        return -1;
    int err = vmaf_feature_extractor_context_init(ctx, ref->pix_fmt, ref->bpc, ref->w[0], ref->h[0]);
    VmafFeatureCollector *fc = NULL;
    if (!err)
        err = vmaf_feature_collector_init(&fc);
    if (!err)
        err = vmaf_feature_extractor_context_extract(ctx, ref, NULL, dis, NULL, 0, fc);
    for (int i = 0; i < 4 && !err; i++)
        err = vmaf_feature_collector_get_score(fc, names[i], &scores[i], 0);
    if (fc)
        vmaf_feature_collector_destroy(fc);
    vmaf_feature_extractor_context_close(ctx);
    vmaf_feature_extractor_context_destroy(ctx);
    return err;
}

/* With the CPU's best SIMD, and on x86 without AVX-512 too */
static const unsigned simd_masks[] = {
    ~0u,
#if ARCH_X86
    ~(VMAF_X86_CPU_FLAG_AVX512 | VMAF_X86_CPU_FLAG_AVX512ICL),
#endif
};
enum { SIMD_MASKS = sizeof simd_masks / sizeof simd_masks[0] };

/* Where the scores of one pair with SIMD differ from the scalar code's: NULL if nowhere */
static char *compare(unsigned bpc, unsigned w, unsigned h, int content, int noise)
{
    VmafPicture ref, dis;
    mu_assert("alloc", !make_picture(&ref, bpc, w, h, 1, content, 0) &&
                       !make_picture(&dis, bpc, w, h, 1, content, noise));
    double want[4], got[SIMD_MASKS][4];
    vmaf_set_cpu_flags_mask(0);
    int err = run_psnr_hvs(&ref, &dis, want);
    for (int i = 0; i < SIMD_MASKS; i++) {
        vmaf_set_cpu_flags_mask(simd_masks[i]);
        err |= run_psnr_hvs(&ref, &dis, got[i]);
    }
    vmaf_set_cpu_flags_mask(~0u);
    vmaf_picture_unref(&ref);
    vmaf_picture_unref(&dis);
    mu_assert("psnr_hvs failed", !err);
    for (int i = 0; i < SIMD_MASKS; i++)
        mu_assert("the SIMD psnr_hvs is not the scalar code's", !memcmp(got[i], want, sizeof want));
    return NULL;
}

static const unsigned depths[] = { 8, 9, 10, 11, 12 };  /* all that psnr_hvs takes */
enum { DEPTHS = sizeof depths / sizeof depths[0] };

static char *test_every_width()
{
    /* 2 to 38 blocks in a row of luma and 1 to 19 in one of chroma: every number left
     * over by groups of 8 (and 16). Mild noise (most terms masked to 0), strong noise and none. */
    static const int noises[] = { 3, 200, 0 };
    vmaf_init_cpu();
    for (unsigned w = 16; w < 270; w += 6) {
        for (size_t d = 0; d < DEPTHS; d++) {
            char *message = compare(depths[d], w, 30, MIXED, noises[(w / 6 + w / 48 + d) % 3] << (depths[d] - 8));
            if (message) return message;
        }
    }
    return NULL;
}

static char *test_contents()
{
    vmaf_init_cpu();
    for (int content = 0; content < CONTENTS; content++) {
        for (size_t d = 0; d < DEPTHS; d++) {
            char *message = compare(depths[d], 203, 117, content, 20 << (depths[d] - 8));
            if (message) return message;
        }
    }
    return NULL;
}

/* So many blocks that their sum is large against a single term, as in a real picture */
static char *test_long_sums()
{
    static const int noises[] = { 2, 12, 90 };
    vmaf_init_cpu();
    for (size_t n = 0; n < sizeof noises / sizeof noises[0]; n++) {
        for (size_t d = 0; d < DEPTHS; d += 2) {
            char *message = compare(depths[d], 640, 480, n == 2 ? RANDOM : MIXED, noises[n] << (depths[d] - 8));
            if (message) return message;
        }
    }
    return NULL;
}

/* A picture that repeats every 7 samples, psnr_hvs's step from one 8x8 block to the
 * next: all blocks of a plane are the same. */
static int make_repeating_picture(VmafPicture *pic, unsigned w, unsigned h, int distorted)
{
    int err = vmaf_picture_alloc(pic, VMAF_PIX_FMT_YUV420P, 8, w, h);
    if (err) return err;
    for (int p = 0; p < 3; p++) {
        for (unsigned y = 0; y < pic->h[p]; y++) {
            uint8_t *row = (uint8_t *)pic->data[p] + y * pic->stride[p];
            for (unsigned x = 0; x < pic->w[p]; x++) {
                const unsigned at = y % 7 * 7 + x % 7;
                row[x] = (uint8_t)(90 + at * (5 + p) % 60 + (distorted ? at * 11 % 17 : 0));
            }
        }
    }
    return 0;
}

static int score_repeating_pictures(unsigned w, unsigned h, double scores[4])
{
    VmafPicture ref, dis;
    int err = make_repeating_picture(&ref, w, h, 0) | make_repeating_picture(&dis, w, h, 1);
    if (err) return err;
    err = run_psnr_hvs(&ref, &dis, scores);
    vmaf_picture_unref(&ref);
    vmaf_picture_unref(&dis);
    return err;
}

/* Where every block has the same error, the score is the same however many there are.
 * With Netflix's sum of a whole plane in single precision it is not. */
static char *test_size_does_not_change_the_score()
{
    double few_blocks[4], many_blocks[4];
    vmaf_init_cpu();
    mu_assert("psnr_hvs failed", !score_repeating_pictures(64, 64, few_blocks) &&
                                 !score_repeating_pictures(640, 480, many_blocks));
    for (int i = 0; i < 4; i++) {
        mu_assert("the pictures differ, so the score has to be finite", isfinite(few_blocks[i]));
        mu_assert("a larger picture of the same blocks has another score", many_blocks[i] == few_blocks[i]);
    }
    return NULL;
}

char *run_tests()
{
    mu_run_test(test_every_width);
    mu_run_test(test_contents);
    mu_run_test(test_long_sums);
    mu_run_test(test_size_does_not_change_the_score);
    return NULL;
}
