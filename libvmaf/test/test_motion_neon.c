#include <stdint.h>
#include <stdlib.h>

#include "cpu.h"
#include "test.h"
#include "libvmaf/picture.h"
#include "feature/feature_extractor.h"
#include "feature/feature_collector.h"
#include "feature/arm64/motion_neon.h"
#include "feature/integer_motion.h"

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

    static const unsigned depths[] = { 8, 9, 10, 12, 14, 15, 16 };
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

// What the pipelines' pictures hold: noise, its ends, the ends in turn along a row
// or down a column, a difference in only one column of each eight (in their lower
// or upper half), or the largest difference everywhere, of either sign.
enum { P_NOISE, P_ENDS, P_COLUMNS, P_ROWS, P_LOWER, P_UPPER, P_LARGEST, P_SMALLEST, P_CONTENTS };

static unsigned pipeline_sample(unsigned max, int content, int picture, int x, int y)
{
    switch (content) {
    case P_NOISE: return (unsigned)rand() % (max + 1);
    case P_ENDS: return rand() & 1 ? max : 0;
    case P_COLUMNS: return (x + picture) & 1 ? max : 0;
    case P_ROWS: return (y + picture) & 1 ? max : 0;
    case P_LOWER: return picture && x % 8 == 1 ? max : 0;
    case P_UPPER: return picture && x % 8 == 6 ? max : 0;
    default: return picture == (content == P_SMALLEST) ? max : 0;
    }
}

// The pipelines themselves, with odd strides and starts of the pictures.
static int pipelines_match(int w, int h, unsigned bpc, int content)
{
    // Below 3 rows or columns, the mirrored ones lie up to two outside of what is
    // there, in the C code too: those have to exist to compare the two.
    enum { EDGE = 2 };
    const int rows = h < 3 ? h + 2 * EDGE : h, first = h < 3 ? EDGE : 0;
    const unsigned max = (1u << bpc) - 1;
    uint8_t *data[2];
    const uint8_t *pic[2];
    ptrdiff_t stride[2];
    for (int p = 0; p < 2; p++) {
        const int step = w + 3 + 4 * p, start = 1 + p;
        // As large as the picture exactly, so a sanitizer sees a read past its end.
        const size_t size = (size_t)step * (rows - 1) + start + w, bytes = bpc > 8 ? 2 : 1;
        data[p] = malloc(size * bytes);
        for (size_t k = 0; k < size; k++) {
            const unsigned value = pipeline_sample(max, content, p, (int)(k % step) - start, (int)(k / step));
            if (bpc > 8)
                ((uint16_t *)data[p])[k] = (uint16_t)value;
            else
                data[p][k] = (uint8_t)value;
        }
        stride[p] = step * (ptrdiff_t)bytes;
        pic[p] = data[p] + first * stride[p] + start * (ptrdiff_t)bytes;
    }

    const int edge = w < 3 ? EDGE : 0;
    int32_t *const row = calloc(w + 2 * edge, sizeof *row);
    const uint64_t c = (bpc > 8 ? motion_score_pipeline_16 : motion_score_pipeline_8)
        (pic[0], stride[0], pic[1], stride[1], row + edge, w, h, bpc);
    const uint64_t neon = (bpc > 8 ? motion_score_pipeline_16_neon : motion_score_pipeline_8_neon)
        (pic[0], stride[0], pic[1], stride[1], row + edge, w, h, bpc);
    free(row);
    free(data[0]);
    free(data[1]);
    return c == neon;
}

static char *test_pipelines_match_c()
{
    srand(1);
    for (int w = 1; w <= 70; w++)
        for (int h = 1; h <= 8; h++)
            for (unsigned bpc = 8; bpc <= 16; bpc++)
                for (int content = 0; content < P_CONTENTS; content++)
                    mu_assert("the NEON pipeline differs from the C one",
                              pipelines_match(w, h, bpc, content));
    return NULL;
}

char *run_tests()
{
    mu_run_test(test_motion_neon_matches_scalar);
    mu_run_test(test_pipelines_match_c);
    return NULL;
}
