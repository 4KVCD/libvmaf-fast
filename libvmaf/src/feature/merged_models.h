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

#ifndef __VMAF_FEATURE_MERGED_MODELS_H__
#define __VMAF_FEATURE_MERGED_MODELS_H__

#include <stddef.h>

#include "feature_extractor.h"

/*
 * Models calculated together, libvmaf-fast.
 *
 * VMAF and VMAF NEG, or two viewing distances of VMAF v1, ask for the same
 * features with other options. Most of the work does not depend on those. The
 * registry offers such a context to one that is there already (see
 * VmafFeatureExtractor.merge); if it accepts, the new one is linked to it and
 * is not run. The feature extractor that accepted calculates the scores of all,
 * each with its own options and under its own names.
 *
 * It finds them here. `priv[0]` is its own private data; the others are copies
 * of the private data of the contexts merged into it, of which only the options
 * and the dictionary of feature names are set. Every thread has its own copies:
 * the linked contexts are read while they are made, and never again.
 */
typedef struct VmafMergedModels {
    unsigned cnt;
    void *priv[VMAF_FEATURE_EXTRACTOR_MAX_MERGED + 1];
    size_t names_offset;  ///< of the private data's dictionary of feature names
} VmafMergedModels;

/**
 * Fill `models` for `fex`, names included. After an error nothing is left to be
 * freed.
 *
 * @param names_offset Where the private data has its `VmafDictionary *` of
 *                     feature names.
 */
int vmaf_merged_models_init(VmafMergedModels *models, VmafFeatureExtractor *fex,
                            size_t names_offset);

/**
 * Add a model with the options in `priv`, which is copied.
 */
int vmaf_merged_models_add(VmafMergedModels *models, VmafFeatureExtractor *fex,
                           const void *priv);

/**
 * Free what the functions above made. Does nothing the second time.
 */
void vmaf_merged_models_close(VmafMergedModels *models);

#endif /* __VMAF_FEATURE_MERGED_MODELS_H__ */
