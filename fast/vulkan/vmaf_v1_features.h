// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VMAF v1's ADM3 and motion3 as libvmaf's CPU code (vmaf_v1_features.cpp).
#pragma once

#include <stdint.h>

#include "build_env.h"
#include "frame_records.h"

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

// VMAF v1's motion3 and ADM3 as libvmaf's CPU code calculates them
// (integer_motion.c, integer_adm.c): the options, the buffers only their
// passes use, the passes, and the features from the sums.
struct VmafV1Features {
    V1Options options;
    // Frame i's reference, kept in picPrev[i % 2] once the frame is done, as
    // the next frames' previous one (motion); not made where the passes read
    // it in its slot (direct).
    Buffer picPrev[2];
    float rfactors[kScales][3] = {};  // each scale's contrast sensitivity factors (h, v, d)
    // adm_fused.slang's parameters per scale (kAdmParams words each).
    // adm_fused.slang's BAND (scale 0's; 16 at the others, which are small) and OWN.
    enum { kAdmParams = 56, kAdmBandRows = 32, kAdmBandRowsSmall = 8, kAdmOwnColumns = 126 };
    Buffer admParams, admPartial;

    // How many frames before a frame its motion's previous reference is: 2 in the five-frame window, else 1.
    unsigned motion_lag() const { return options.fiveFrameWindow ? 2u : 1u; }
    // Motion's passes (by frame parity) into env.motion, ADM's into env.scored (none with flag bit 18).
    int build(const BuildEnv &env);
    // A scored frame's adm3, aim and adm2 from its sums, for a w x h picture.
    void adm(const uint64_t *slots, int w, int h, double out[3]) const;
    // Every frame's features (vv_features_v1: six doubles each) from their records; the number of frames.
    int features(const Blocks<FrameRecord> &records, unsigned w, unsigned h, double *out, unsigned frames) const;
};

} // namespace vv
