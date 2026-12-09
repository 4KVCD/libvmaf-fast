// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VMAF v1's ADM3 and motion3 as libvmaf's CPU code (vmaf_v1_features.cpp).
#pragma once

#include <stdint.h>

struct vv_context;

namespace vv {

// VMAF v1's options for ADM3 and motion3 (the model's feature_opts_dicts).
struct V1Options {
    double viewDistance = 3.0;   // adm_norm_view_dist
    int displayHeight = 1080;    // adm_ref_display_height
    int csfMode = 0;             // adm_csf_mode: 0 Watson97, 2 Barten-Watson blend, 3 its MAE fit
    bool skipScale0 = false;     // adm_skip_scale0: scale 0 only downsamples (HDR VMAF)
    double noiseWeight = 0.03125;
    double dlmWeight = 1.0;
    double minValue = 0.0;       // adm_min_val
    double motionMax = 10000.0;  // motion_max_val
    bool fiveFrameWindow = false;
    bool movingAverage = false;
};

// A scored frame's adm3, aim and adm2 from its sums.
void v1_adm(const vv_context &context, const uint64_t *slots, double out[3]);

} // namespace vv
