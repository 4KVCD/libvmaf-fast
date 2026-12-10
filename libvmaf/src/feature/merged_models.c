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

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#include "dict.h"
#include "feature_name.h"
#include "merged_models.h"

static VmafDictionary **names_of(const VmafMergedModels *models, unsigned i)
{
    return (VmafDictionary **)((char *)models->priv[i] + models->names_offset);
}

static int make_names(VmafMergedModels *models, VmafFeatureExtractor *fex,
                      unsigned i)
{
    VmafDictionary **names = names_of(models, i);
    *names = vmaf_feature_name_dict_from_provided_features(
            fex->provided_features, fex->options, models->priv[i]);
    return *names ? 0 : -ENOMEM;
}

int vmaf_merged_models_add(VmafMergedModels *models, VmafFeatureExtractor *fex,
                           const void *priv)
{
    if (models->cnt > VMAF_FEATURE_EXTRACTOR_MAX_MERGED) return -EINVAL;

    void *copy = malloc(fex->priv_size);
    if (!copy) return -ENOMEM;
    memcpy(copy, priv, fex->priv_size);

    models->priv[models->cnt++] = copy;
    return make_names(models, fex, models->cnt - 1);
}

int vmaf_merged_models_init(VmafMergedModels *models, VmafFeatureExtractor *fex,
                            size_t names_offset)
{
    memset(models, 0, sizeof(*models));
    models->names_offset = names_offset;
    models->priv[models->cnt++] = fex->priv;

    int err = make_names(models, fex, 0);
    const VmafFeatureExtractorContext *ctx = fex->merged;
    for (; ctx && !err; ctx = ctx->fex->merged)
        err = vmaf_merged_models_add(models, fex, ctx->fex->priv);

    if (err) vmaf_merged_models_close(models);
    return err;
}

void vmaf_merged_models_close(VmafMergedModels *models)
{
    for (unsigned i = 0; i < models->cnt; i++) {
        vmaf_dictionary_free(names_of(models, i));
        if (i) free(models->priv[i]);
    }
    models->cnt = 0;
}
