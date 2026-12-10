#include <stdint.h>
#include <stdlib.h>

#include "cpu.h"
#include "test.h"
#include "libvmaf/picture.h"
#include "feature/feature_extractor.h"
#include "feature/feature_collector.h"

enum { NOISE, ENDS, FLAT, CONTENTS };

// Noise, only the two ends of the range, or one value everywhere: the largest
// for an odd seed, else 0.
static void fill_luma(VmafPicture *pic, unsigned seed, int content)
{
    const unsigned max = (1u << pic->bpc) - 1;
    srand(seed);
    for (unsigned i = 0; i < pic->h[0]; i++) {
        uint8_t *row = (uint8_t *)pic->data[0] + i * pic->stride[0];
        for (unsigned j = 0; j < pic->w[0]; j++) {
            const unsigned value = content == NOISE ? (unsigned)rand() % (max + 1) :
                (content == ENDS ? (unsigned)rand() : seed) & 1 ? max : 0;
            if (pic->bpc == 8)
                row[j] = (uint8_t)value;
            else
                ((uint16_t *)row)[j] = (uint16_t)value;
        }
    }
}

static int compute_motion_sad(unsigned w, unsigned h, unsigned bpc, int content,
                              unsigned seed_prev, unsigned seed_cur,
                              unsigned cpu_mask, double *score)
{
    int err;
    vmaf_set_cpu_flags_mask(cpu_mask);

    VmafFeatureExtractor *fex = vmaf_get_feature_extractor_by_name("motion");
    if (!fex) return -1;

    VmafFeatureExtractorContext *fex_ctx;
    err = vmaf_feature_extractor_context_create(&fex_ctx, fex, NULL);
    if (err) return err;

    VmafPicture prev_pic, cur_pic;
    err = vmaf_picture_alloc(&prev_pic, VMAF_PIX_FMT_YUV420P, bpc, w, h);
    if (err) return err;
    err = vmaf_picture_alloc(&cur_pic, VMAF_PIX_FMT_YUV420P, bpc, w, h);
    if (err) return err;

    fill_luma(&prev_pic, seed_prev, content);
    fill_luma(&cur_pic, seed_cur, content);

    VmafFeatureCollector *vfc;
    err = vmaf_feature_collector_init(&vfc);
    if (err) return err;

    err = vmaf_feature_extractor_context_extract(fex_ctx, &prev_pic, NULL,
                                                 &prev_pic, NULL, 0, vfc);
    if (err) return err;

    if (fex_ctx->fex->flags & VMAF_FEATURE_EXTRACTOR_PREV_REF)
        fex_ctx->fex->prev_ref = prev_pic;

    err = vmaf_feature_extractor_context_extract(fex_ctx, &cur_pic, NULL,
                                                 &cur_pic, NULL, 1, vfc);
    if (err) return err;

    err = vmaf_feature_collector_get_score(vfc,
            "VMAF_integer_feature_motion_sad_score", score, 1);
    if (err) return err;

    err = vmaf_feature_extractor_context_close(fex_ctx);
    if (err) return err;
    err = vmaf_feature_extractor_context_destroy(fex_ctx);
    if (err) return err;

    vmaf_feature_collector_destroy(vfc);
    vmaf_picture_unref(&prev_pic);
    vmaf_picture_unref(&cur_pic);

    return 0;
}

static char *test_motion_neon_matches_scalar()
{
    // w/h < 3 excluded: mirror()'s radius-2 reflection goes out of bounds there
    // (same bug in scalar/AVX2), so those sizes compare garbage against garbage.
    static const struct { unsigned w, h; } sizes[] = {
        {3, 3}, {4, 4}, {5, 5}, {7, 7}, {9, 9},
        {15, 15}, {16, 16}, {17, 17}, {20, 4}, {33, 9}, {64, 48}, {65, 63},
    };
    const unsigned n_sizes = sizeof(sizes) / sizeof(sizes[0]);

    vmaf_init_cpu();

    static const unsigned depths[] = { 8, 9, 10, 12, 14, 16 };
    for (unsigned s = 0; s < n_sizes; s++)
        for (unsigned d = 0; d < sizeof(depths) / sizeof(depths[0]); d++)
            for (unsigned run = 0; run < 3 * CONTENTS; run++) {
                const int content = (int)(run % CONTENTS);
                const unsigned seed_prev = 100 + run / CONTENTS, seed_cur = seed_prev + 101;
                double scalar_score = -1.0, neon_score = -1.0;
                int err;

                err = compute_motion_sad(sizes[s].w, sizes[s].h, depths[d], content,
                                         seed_prev, seed_cur, 0, &scalar_score);
                mu_assert("scalar motion extraction failed", !err);

                err = compute_motion_sad(sizes[s].w, sizes[s].h, depths[d], content,
                                         seed_prev, seed_cur, ~0u, &neon_score);
                mu_assert("neon motion extraction failed", !err);

                mu_assert("NEON motion SAD score must bit-exactly match scalar",
                          scalar_score == neon_score);
            }

    vmaf_set_cpu_flags_mask(~0u);
    return NULL;
}

char *run_tests()
{
    mu_run_test(test_motion_neon_matches_scalar);
    return NULL;
}
