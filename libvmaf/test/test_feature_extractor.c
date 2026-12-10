/**
 *
 *  Copyright 2016-2020 Netflix, Inc.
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

#include <stdint.h>
#include <string.h>

#include "config.h"
#include "dict.h"
#include "feature/feature_extractor.h"
#include "feature/feature_collector.h"
#include "test.h"
#include "picture.h"
#include "libvmaf/picture.h"

static char *test_get_feature_extractor_by_name_and_feature_name()
{
    VmafFeatureExtractor *fex;
    fex = vmaf_get_feature_extractor_by_name("");
    mu_assert("problem during vmaf_get_feature_extractor_by_name", !fex);
    fex = vmaf_get_feature_extractor_by_name("vif");
    mu_assert("problem vmaf_get_feature_extractor_by_name",
              !strcmp(fex->name, "vif"));

    fex = vmaf_get_feature_extractor_by_feature_name(
            "VMAF_integer_feature_adm2_score", 0);
    mu_assert("problem during vmaf_get_feature_extractor_by_feature_name",
              fex && !strcmp(fex->name, "adm"));

#if HAVE_CUDA
    unsigned flags = VMAF_FEATURE_EXTRACTOR_CUDA;
    fex = vmaf_get_feature_extractor_by_feature_name(
            "VMAF_integer_feature_adm2_score", flags);
    mu_assert("problem during vmaf_get_feature_extractor_by_feature_name",
              fex && !strcmp(fex->name, "adm_cuda"));
#endif

    return NULL;
}

static char *test_feature_extractor_context_pool()
{
    int err = 0;

    enum { n_threads = 8 };
    VmafFeatureExtractorContextPool *pool;
    err = vmaf_fex_ctx_pool_create(&pool, n_threads);
    mu_assert("problem during vmaf_fex_ctx_pool_create", !err);

    VmafFeatureExtractor *fex =
        vmaf_get_feature_extractor_by_name("float_ssim");
    mu_assert("problem during vmaf_get_feature_extractor_by_name", fex);

    VmafFeatureExtractorContext *fex_ctx[n_threads];
    for (unsigned i = 0; i < n_threads; i++) {
        err = vmaf_fex_ctx_pool_aquire(pool, fex, NULL, &fex_ctx[i]);
        mu_assert("problem during vmaf_fex_ctx_pool_aquire", !err);
        mu_assert("fex_ctx[i] should be float_ssim feature extractor",
                  !strcmp(fex_ctx[i]->fex->name, "float_ssim"));
    }

    for (unsigned i = 0; i < n_threads; i++) {
        err = vmaf_fex_ctx_pool_release(pool, fex_ctx[i]);
        mu_assert("problem during vmaf_fex_ctx_pool_release", !err);
    }

    err = vmaf_fex_ctx_pool_destroy(pool);
    mu_assert("problem during vmaf_fex_ctx_pool_destroy", !err);

    return NULL;
}

static char *test_feature_extractor_flush()
{
    int err = 0;

    VmafFeatureExtractor *fex;
    fex = vmaf_get_feature_extractor_by_name("motion");
    mu_assert("problem vmaf_get_feature_extractor_by_name",
              !strcmp(fex->name, "motion"));
    VmafFeatureExtractorContext *fex_ctx;
    err = vmaf_feature_extractor_context_create(&fex_ctx, fex, NULL);
    mu_assert("problem during vmaf_feature_extractor_context_create", !err);

    VmafPicture ref, dist;
    err = vmaf_picture_alloc(&ref, VMAF_PIX_FMT_YUV420P, 8, 1920, 1080);
    mu_assert("problem during vmaf_picture_alloc", !err);
    err = vmaf_picture_alloc(&dist, VMAF_PIX_FMT_YUV420P, 8, 1920, 1080);
    mu_assert("problem during vmaf_picture_alloc", !err);

    VmafFeatureCollector *vfc;
    err = vmaf_feature_collector_init(&vfc);
    mu_assert("vmaf_feature_collector_init", !err);

    double score;
    err = vmaf_feature_extractor_context_extract(fex_ctx, &ref, NULL, &dist,
                                                 NULL, 0, vfc);
    mu_assert("problem during vmaf_feature_extractor_context_extract", !err);
    if (fex_ctx->fex->flags & VMAF_FEATURE_EXTRACTOR_PREV_REF)
        fex_ctx->fex->prev_ref = ref;
    err = vmaf_feature_extractor_context_extract(fex_ctx, &ref, NULL, &dist,
                                                 NULL, 1, vfc);
    mu_assert("problem during vmaf_feature_extractor_context_extract", !err);
    err = vmaf_feature_extractor_context_flush(fex_ctx, vfc);
    mu_assert("problem during vmaf_feature_extractor_context_flush", !err);
    err = vmaf_feature_collector_get_score(vfc, "VMAF_integer_feature_motion2_score",
                                           &score, 0);
    mu_assert("problem during vmaf_feature_collector_get_score", !err);
    err = vmaf_feature_collector_get_score(vfc, "VMAF_integer_feature_motion2_score",
                                           &score, 1);
    mu_assert("problem during vmaf_feature_collector_get_score", !err);

    err = vmaf_feature_extractor_context_close(fex_ctx);
    mu_assert("problem during vmaf_feature_extractor_context_close", !err);
    err = vmaf_feature_extractor_context_destroy(fex_ctx);
    mu_assert("problem during vmaf_feature_extractor_context_destroy", !err);

    vmaf_feature_collector_destroy(vfc);
    vmaf_picture_unref(&ref);
    vmaf_picture_unref(&dist);

    return NULL;
}

static char *test_feature_extractor_initialization_options()
{
    int err = 0;

    VmafFeatureExtractor *fex;
    fex = vmaf_get_feature_extractor_by_name("psnr");
    mu_assert("problem vmaf_get_feature_extractor_by_name",
              !strcmp(fex->name, "psnr"));

    VmafDictionary *opts_dict = NULL;
    err = vmaf_dictionary_set(&opts_dict, "enable_chroma", "false", 0);
    mu_assert("problem during vmaf_dictionary_set", !err);

    VmafFeatureExtractorContext *fex_ctx;
    err = vmaf_feature_extractor_context_create(&fex_ctx, fex, opts_dict);
    mu_assert("problem during vmaf_feature_extractor_context_create", !err);

    VmafPicture ref, dist;
    err = vmaf_picture_alloc(&ref, VMAF_PIX_FMT_YUV420P, 8, 1920, 1080);
    mu_assert("problem during vmaf_picture_alloc", !err);
    err = vmaf_picture_alloc(&dist, VMAF_PIX_FMT_YUV420P, 8, 1920, 1080);
    mu_assert("problem during vmaf_picture_alloc", !err);

    VmafFeatureCollector *vfc;
    err = vmaf_feature_collector_init(&vfc);
    mu_assert("problem during vmaf_feature_collector_init", !err);

    err = vmaf_feature_extractor_context_extract(fex_ctx, &ref, NULL, &dist,
                                                 NULL, 0, vfc);
    mu_assert("problem during vmaf_feature_extractor_context_extract", !err);

    double score;
    err = vmaf_feature_collector_get_score(vfc, "psnr_cb", &score, 0);
    mu_assert("chroma PSNR was not disabled via option", err);

    err = vmaf_feature_extractor_context_close(fex_ctx);
    mu_assert("problem during vmaf_feature_extractor_context_close", !err);
    err = vmaf_feature_extractor_context_destroy(fex_ctx);
    mu_assert("problem during vmaf_feature_extractor_context_destroy", !err);

    vmaf_feature_collector_destroy(vfc);
    vmaf_picture_unref(&ref);
    vmaf_picture_unref(&dist);

    return NULL;
}

/* libvmaf-fast: psnr's frames go to the thread pool unless APSNR, which
 * adds up the whole video's errors in one context, needs them in order. */
static char *test_psnr_is_in_order_for_apsnr_alone()
{
    VmafFeatureExtractor *fex = vmaf_get_feature_extractor_by_name("psnr");
    VmafFeatureExtractorContext *fex_ctx;
    int err = vmaf_feature_extractor_context_create(&fex_ctx, fex, NULL);
    mu_assert("problem during vmaf_feature_extractor_context_create", !err);
    mu_assert("psnr without APSNR is in order",
              !(fex_ctx->fex->flags & VMAF_FEATURE_EXTRACTOR_TEMPORAL));
    mu_assert("the extractor itself was changed", fex->flags & VMAF_FEATURE_EXTRACTOR_TEMPORAL);
    vmaf_feature_extractor_context_destroy(fex_ctx);

    VmafDictionary *opts_dict = NULL;
    err = vmaf_dictionary_set(&opts_dict, "enable_apsnr", "true", 0);
    mu_assert("problem during vmaf_dictionary_set", !err);
    err = vmaf_feature_extractor_context_create(&fex_ctx, fex, opts_dict);
    mu_assert("problem during vmaf_feature_extractor_context_create", !err);
    mu_assert("psnr with APSNR is not in order", fex_ctx->fex->flags & VMAF_FEATURE_EXTRACTOR_TEMPORAL);
    vmaf_feature_extractor_context_destroy(fex_ctx);
    return NULL;
}

/* Whether a context with an option merges into one with another */
static char *merges(const char *name, const char *opt_a, const char *val_a,
                    const char *opt_b, const char *val_b, int *merged)
{
    VmafFeatureExtractor *fex = vmaf_get_feature_extractor_by_name(name);
    mu_assert("could not find feature extractor", fex);
    mu_assert("extractor should expose a merge hook", fex->merge);

    const char *opts[2] = { opt_a, opt_b }, *vals[2] = { val_a, val_b };
    VmafFeatureExtractorContext *ctx[2];
    for (unsigned i = 0; i < 2; i++) {
        VmafDictionary *opts_dict = NULL;
        int err = vmaf_dictionary_set(&opts_dict, opts[i], vals[i], 0);
        mu_assert("problem during vmaf_dictionary_set", !err);
        err = vmaf_feature_extractor_context_create(&ctx[i], fex, opts_dict);
        mu_assert("problem during vmaf_feature_extractor_context_create", !err);
    }
    *merged = fex->merge(ctx[0], ctx[1]);
    vmaf_feature_extractor_context_destroy(ctx[0]);
    vmaf_feature_extractor_context_destroy(ctx[1]);
    return NULL;
}

/* Merged contexts share what does not depend on an option they differ in */
static char *test_what_merges()
{
    static const struct {
        const char *name, *opt_a, *val_a, *opt_b, *val_b;
        int expected;
    } cases[] = {
        { "adm", "adm_norm_view_dist", "3.0", "adm_norm_view_dist", "5.0", 1 },
        { "adm", "adm_norm_view_dist", "5.0", "adm_csf_mode", "1", 1 },
        { "adm", "adm_enhn_gain_limit", "100", "adm_enhn_gain_limit", "1", 1 },
        { "adm", "adm_skip_aim", "true", "adm_min_val", "0.5", 1 },
        { "adm", "adm_skip_scale0", "true", "adm_skip_scale0", "true", 1 },
        { "adm", "adm_skip_scale0", "true", "adm_csf_mode", "1", 0 },
        { "adm", "adm_norm_view_dist_extra", "5.0", "adm_csf_mode", "1", 0 },
        { "adm", "adm_csf_mode", "1", "adm_norm_view_dist_extra", "5.0", 0 },
        { "vif", "vif_enhn_gain_limit", "100", "vif_enhn_gain_limit", "1", 1 },
        { "vif", "vif_skip_scale0", "true", "vif_enhn_gain_limit", "1", 0 },
        { "motion", "motion_max_val", "18", "motion_fps_weight", "2", 1 },
        { "motion", "motion_moving_average", "true", "motion_blend_factor", "0.5", 1 },
        { "motion", "motion_five_frame_window", "true", "motion_max_val", "18", 0 },
        { "motion", "motion_force_zero", "true", "motion_max_val", "18", 0 },
        { "motion", "motion_max_val", "18", "motion_force_zero", "true", 0 },
    };
    for (unsigned i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
        int merged;
        char *msg = merges(cases[i].name, cases[i].opt_a, cases[i].val_a,
                           cases[i].opt_b, cases[i].val_b, &merged);
        if (msg) return msg;
        if (merged != cases[i].expected)
            fprintf(stderr, "%s, %s and %s: ", cases[i].name, cases[i].opt_a,
                    cases[i].opt_b);
        mu_assert("merged what it should not, or the other way round",
                  merged == cases[i].expected);
    }
    return NULL;
}

char *run_tests()
{
    mu_run_test(test_get_feature_extractor_by_name_and_feature_name);
    mu_run_test(test_feature_extractor_context_pool);
    mu_run_test(test_feature_extractor_flush);
    mu_run_test(test_feature_extractor_initialization_options);
    mu_run_test(test_psnr_is_in_order_for_apsnr_alone);
    mu_run_test(test_what_merges);
    return NULL;
}
