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

#include <errno.h>
#include <string.h>

#include "feature/feature_extractor.h"
#include "feature/feature_name.h"
#include "fex_ctx_vector.h"
#include "log.h"

int feature_extractor_vector_init(RegisteredFeatureExtractors *rfe)
{
    rfe->cnt = 0;
    rfe->capacity = 8;
    size_t sz = sizeof(*(rfe->fex_ctx)) * rfe->capacity;
    rfe->fex_ctx = malloc(sz);
    if (!rfe->fex_ctx) return -ENOMEM;
    memset(rfe->fex_ctx, 0, sz);
    return 0;
}

/* libvmaf-fast: out of feature_extractor_vector_append() */
static bool same_configuration(const VmafFeatureExtractorContext *a,
                               const VmafFeatureExtractorContext *b)
{
    char *feature_a = vmaf_feature_name_from_options(a->fex->name,
                                                     a->fex->options,
                                                     a->fex->priv);
    char *feature_b = vmaf_feature_name_from_options(b->fex->name,
                                                     b->fex->options,
                                                     b->fex->priv);
    const bool same = feature_a && feature_b && !strcmp(feature_a, feature_b);
    free(feature_a);
    free(feature_b);
    return same;
}

/*
 * libvmaf-fast: offer the already registered instance a chance to absorb one of the same
 * extractor kind with a different configuration (e.g. ADM at a second viewing
 * distance, which shares the DWT/decouple). An identical merge pointer implies
 * the same extractor template.
 */
static int try_merge(VmafFeatureExtractorContext *existing,
                     VmafFeatureExtractorContext *incoming)
{
    if (!incoming->fex->merge) return 0;
    if (existing->fex->merge != incoming->fex->merge) return 0;

    unsigned cnt = 0;
    VmafFeatureExtractorContext **last = &existing->fex->merged;
    for (; *last; last = &(*last)->fex->merged) cnt++;
    if (cnt >= VMAF_FEATURE_EXTRACTOR_MAX_MERGED) return 0;

    const int merged = incoming->fex->merge(existing, incoming);
    if (merged > 0) *last = incoming;
    return merged;
}

int feature_extractor_vector_append(RegisteredFeatureExtractors *rfe,
                                    VmafFeatureExtractorContext *fex_ctx,
                                    uint64_t flags)
{
    if (!rfe) return -EINVAL;
    if (!fex_ctx) return -EINVAL;

    for (unsigned i = 0; i < rfe->cnt; i++) {
        VmafFeatureExtractorContext *ctx = rfe->fex_ctx[i];
        for (; ctx; ctx = ctx->fex->merged) {
            if (same_configuration(ctx, fex_ctx))  // deduplicate
                return vmaf_feature_extractor_context_destroy(fex_ctx);
        }
    }

    for (unsigned i = 0; i < rfe->cnt; i++) {
        if (flags & FEX_VECTOR_PICTURES_READ) break;
        const int merged = try_merge(rfe->fex_ctx[i], fex_ctx);
        if (merged) return merged < 0 ? merged : 0;
    }

    if (rfe->cnt >= rfe->capacity) {
        size_t capacity = rfe->capacity * 2;
        VmafFeatureExtractorContext **fex_ctx =
            realloc(rfe->fex_ctx, sizeof(*(rfe->fex_ctx)) * capacity);
        if (!fex_ctx) return -ENOMEM;
        rfe->fex_ctx = fex_ctx;
        rfe->capacity = capacity;
        for (unsigned i = rfe->cnt; i < rfe->capacity; i++)
            rfe->fex_ctx[i] = NULL;
    }

    const unsigned cnt = fex_ctx->opts_dict ? fex_ctx->opts_dict->cnt : 0;
    vmaf_log(VMAF_LOG_LEVEL_DEBUG,
             "feature extractor \"%s\" registered "
             "with %d opts\n",
             fex_ctx->fex->name, cnt);

    for (unsigned i = 0; i < cnt; i++) {
        vmaf_log(VMAF_LOG_LEVEL_DEBUG,"%s: %s\n",
                 fex_ctx->opts_dict->entry[i].key,
                 fex_ctx->opts_dict->entry[i].val);
    }

    rfe->fex_ctx[rfe->cnt++] = fex_ctx;
    return 0;
}

void feature_extractor_vector_destroy(RegisteredFeatureExtractors *rfe)
{
    if (!rfe) return;
    for (unsigned i = 0; i < rfe->cnt; i++) {
        VmafFeatureExtractorContext *merged = rfe->fex_ctx[i]->fex->merged;
        vmaf_feature_extractor_context_close(rfe->fex_ctx[i]);
        vmaf_feature_extractor_context_destroy(rfe->fex_ctx[i]);
        while (merged) {  // libvmaf-fast: never run themselves, nothing to close
            VmafFeatureExtractorContext *next = merged->fex->merged;
            vmaf_feature_extractor_context_destroy(merged);
            merged = next;
        }
    }
    free(rfe->fex_ctx);
    return;
}
