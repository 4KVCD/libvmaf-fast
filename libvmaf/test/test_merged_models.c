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

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "test.h"
#include "fex_ctx_vector.h"
#include "libvmaf/libvmaf.h"

#define W 80
#define H 64
#define N_PICTURES 4

/* A feature extractor with an option, and one of the scores it writes */
typedef struct {
    const char *extractor, *option, *value;
    const char *score;
} Request;

/* The first three are VMAF's; the others merge into them */
static const Request requests[] = {
    { "adm", NULL, NULL, "VMAF_integer_feature_adm2_score" },
    { "vif", NULL, NULL, "VMAF_integer_feature_vif_scale0_score" },
    { "motion", NULL, NULL, "VMAF_integer_feature_motion2_score" },
    { "adm", "adm_enhn_gain_limit", "1.0", "integer_adm2_egl_1" },
    { "vif", "vif_enhn_gain_limit", "1.0", "integer_vif_scale0_egl_1" },
    { "adm", "adm_norm_view_dist", "5.0", "integer_adm2_nvd_5" },
    { "vif", "vif_enhn_gain_limit", "1.2", "integer_vif_scale0_egl_1.2" },
    { "motion", "motion_max_val", "1.5", "integer_motion2_mmxv_1.5" },
};
#define N_REQUESTS (sizeof(requests) / sizeof(*requests))

static int use(VmafContext *vmaf, const Request *request)
{
    VmafFeatureDictionary *opts = NULL;
    if (request->option &&
        vmaf_feature_dictionary_set(&opts, request->option, request->value))
        return -1;
    return vmaf_use_feature(vmaf, request->extractor, opts);
}

/* Noise of contrast that rises from ref to dis: NEG's limits cut the gain */
static int read_picture(VmafContext *vmaf, unsigned index)
{
    VmafPicture ref, dis;
    int err = vmaf_picture_alloc(&ref, VMAF_PIX_FMT_YUV400P, 8, W, H);
    err |= vmaf_picture_alloc(&dis, VMAF_PIX_FMT_YUV400P, 8, W, H);
    if (err) return err;

    uint32_t x = 2463534242u + index;
    for (unsigned i = 0; i < H; i++) {
        for (unsigned j = 0; j < W; j++) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            const int noise = (int) (x % 64) - 32, grain = (int) (x >> 29);
            ((uint8_t *) ref.data[0])[i * ref.stride[0] + j] = 128 + noise;
            ((uint8_t *) dis.data[0])[i * dis.stride[0] + j] = 120 + noise * 3 / 2 + grain;
        }
    }
    return vmaf_read_pictures(vmaf, &ref, &dis, index);
}

/*
 * The scores of requests[first .. first + cnt - 1] calculated together. Those
 * from `late` on are asked for when a picture was read already.
 */
static int calculate(unsigned first, unsigned cnt, unsigned late,
                     unsigned n_threads, double scores[][N_PICTURES])
{
    VmafContext *vmaf;
    VmafConfiguration cfg = {
        .log_level = VMAF_LOG_LEVEL_NONE, .n_threads = n_threads
    };
    int err = vmaf_init(&vmaf, cfg);
    if (err) return err;

    for (unsigned i = 0; i < cnt && i < late; i++)
        err |= use(vmaf, &requests[first + i]);
    for (unsigned n = 0; n < N_PICTURES; n++) {
        for (unsigned i = late; i < cnt && n == 1; i++)
            err |= use(vmaf, &requests[first + i]);
        err |= read_picture(vmaf, n);
    }
    err |= vmaf_read_pictures(vmaf, NULL, NULL, 0);

    for (unsigned i = 0; i < cnt; i++) {
        for (unsigned n = i < late ? 0 : 1; n < N_PICTURES; n++)
            err |= vmaf_feature_score_at_index(vmaf, requests[first + i].score,
                                               &scores[first + i][n], n);
    }
    return err | vmaf_close(vmaf);
}

static char *test_together_as_alone(void)
{
    double alone[N_REQUESTS][N_PICTURES] = { 0 };
    for (unsigned i = 0; i < N_REQUESTS; i++)
        mu_assert("a feature alone failed", !calculate(i, 1, 1, 0, alone));

    mu_assert("the options make no difference: the test shows nothing",
              alone[0][1] != alone[3][1] && alone[1][1] != alone[4][1] &&
              alone[0][1] != alone[5][1] && alone[4][1] != alone[6][1] &&
              alone[2][1] != alone[7][1]);

    for (unsigned n_threads = 0; n_threads <= 2; n_threads += 2) {
        double together[N_REQUESTS][N_PICTURES] = { 0 };
        mu_assert("the features together failed",
                  !calculate(0, N_REQUESTS, N_REQUESTS, n_threads, together));
        mu_assert("together, a feature has another score than alone",
                  !memcmp(alone, together, sizeof(alone)));
    }
    return NULL;
}

/* VIF and ADM need no earlier picture: the same scores, but for the first */
static char *test_asked_for_late(void)
{
    const unsigned first = 3, cnt = 4;
    double alone[N_REQUESTS][N_PICTURES] = { 0 };
    double late[N_REQUESTS][N_PICTURES] = { 0 };
    for (unsigned i = first; i < first + cnt; i++)
        mu_assert("a feature alone failed", !calculate(i, 1, 1, 0, alone));

    mu_assert("features asked for late failed", !calculate(first, cnt, 2, 0, late));
    for (unsigned i = first; i < first + cnt; i++)
        mu_assert("asked for late, a feature has another score than alone",
                  !memcmp(&alone[i][1], &late[i][1], sizeof(alone[i]) - sizeof(alone[i][0])));
    return NULL;
}

static int append(RegisteredFeatureExtractors *rfe, const char *gain_limit,
                  uint64_t flags)
{
    VmafDictionary *opts = NULL;
    if (vmaf_dictionary_set(&opts, "vif_enhn_gain_limit", gain_limit, 0)) return -1;
    VmafFeatureExtractorContext *ctx;
    int err = vmaf_feature_extractor_context_create(
            &ctx, vmaf_get_feature_extractor_by_name("vif"), opts);
    return err ? err : feature_extractor_vector_append(rfe, ctx, flags);
}

static unsigned n_merged(const RegisteredFeatureExtractors *rfe, unsigned i)
{
    unsigned cnt = 0;
    const VmafFeatureExtractorContext *ctx = rfe->fex_ctx[i]->fex->merged;
    for (; ctx; ctx = ctx->fex->merged) cnt++;
    return cnt;
}

static char *test_registry(void)
{
    RegisteredFeatureExtractors rfe;
    mu_assert("no registry", !feature_extractor_vector_init(&rfe));

    mu_assert("append failed", !append(&rfe, "100", 0) && !append(&rfe, "1", 0));
    mu_assert("another gain limit should merge",
              rfe.cnt == 1 && n_merged(&rfe, 0) == 1);

    mu_assert("append failed", !append(&rfe, "1", 0));
    mu_assert("a configuration merged already should be dropped",
              rfe.cnt == 1 && n_merged(&rfe, 0) == 1);

    mu_assert("append failed", !append(&rfe, "2", FEX_VECTOR_PICTURES_READ));
    mu_assert("nothing should merge once pictures were read",
              rfe.cnt == 2 && n_merged(&rfe, 0) == 1);

    char limit[16];
    for (unsigned i = 0; i < VMAF_FEATURE_EXTRACTOR_MAX_MERGED; i++) {
        snprintf(limit, sizeof(limit), "%u", 10 + i);
        mu_assert("append failed", !append(&rfe, limit, 0));
    }
    mu_assert("a full context should leave the rest to the next",
              rfe.cnt == 2 && n_merged(&rfe, 1) == 1 &&
              n_merged(&rfe, 0) == VMAF_FEATURE_EXTRACTOR_MAX_MERGED);

    feature_extractor_vector_destroy(&rfe);
    return NULL;
}

char *run_tests(void)
{
    mu_run_test(test_together_as_alone);
    mu_run_test(test_asked_for_late);
    mu_run_test(test_registry);
    return NULL;
}
