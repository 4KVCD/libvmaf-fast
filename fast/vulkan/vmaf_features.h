// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VMAF v0.6.1's and NEG's features from the GPU's sums, as libvmaf (vmaf_features.cpp).
#pragma once

#include "frame_records.h"

namespace vv {

struct dwt_model_params {
    float a;
    float k;
    float f0;
    float g[4];
};

extern const dwt_model_params dwt_7_9_YCbCr_threshold[3];

#define ADM_BORDER_FACTOR (0.1)
const double kAdmNormViewDist = 3.0;    // DEFAULT_ADM_NORM_VIEW_DIST
const int kAdmRefDisplayHeight = 1080;  // DEFAULT_ADM_REF_DISPLAY_HEIGHT

void vif_scores(const uint64_t *slots, int limit, double out[kScales]);
float dwt_quant_step(const dwt_model_params *params, int lambda, int theta,
                     double adm_norm_view_dist, int adm_ref_display_height);
double adm_score(const uint64_t *slots, int limit, unsigned w, unsigned h);
double normalize_and_scale_sad(uint64_t sad, unsigned w, unsigned h);
uint32_t cuda_log_generate(uint32_t i);

} // namespace vv
