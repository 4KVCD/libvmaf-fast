// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VMAF v0.6.1's and NEG's features: their passes, and their scores from the GPU's sums as libvmaf
// (vmaf_features.cpp).
#pragma once

#include "build_env.h"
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

// VMAF v0.6.1's and NEG's features (motion, VIF, ADM at both enhancement gain
// limits): the buffers only their passes use, the passes, and the features
// from the sums. Its buffers are made in every context, from the context's one
// table (vv_context::create_buffers: VMAF v1's hold 4 bytes), and freed with
// the context's others (VulkanDevice::free_buffers).
struct VmafFeatures {
    // Motion's blur by frame parity (16-bit: two pixels a word); VIF's
    // vertical results (vifTmp: the two-pass VIF's only) and each scale's
    // half-size pictures by scale parity; VIF's logarithm table (two entries
    // a word, vif_stats.slang's log_generate).
    Buffer blur[2], vifTmp, rdRef[2], rdDis[2], logTable;
    // ADM's band images a by scale parity (h, v and d are the context's
    // bandsRef and bandsDis, as common.slang's adm_hvd describes), and the
    // decoupled images of the separate decouple and masking passes.
    Buffer bandsARef[2], bandsADis[2], admR, admA, admF;
    // VMAF NEG's decoupled images, made beside VMAF's by one pass (adm_decouple's
    // BOTH); VV_ADM_BOTH=0 for a pass each, to compare.
    Buffer admRB, admAB, admFB;
    bool admBoth = true;
    // ADM's decouple and both limits' contrast masking as one pass a scale
    // (shaders/adm_dcm.slang), each row's masking sums in admRows until
    // adm_rows.slang rounds them: all but VMAF v1, the decouple variants and
    // pass-limited (diagnosis) runs. VV_ADM_FUSED=0 for the separate passes.
    // A buffer a scale: a scale's masking need not wait for the scale
    // before's rounding.
    Buffer admRows[kScales];
    bool admFused = true;
    // VIF's two passes as one (vif_fused, where the GPU has subgroup arithmetic); VV_VIF_FUSED=0 for the two, to
    // compare.
    bool vifFused = true;
    int decoupleVariant = 0;  // adm_decouple_0's VARIANT (shaders/adm_decouple.slang)

    // Motion's passes (by frame parity) into env.motion, VIF's and ADM's into env.scored.
    int build(const BuildEnv &env);
    // A scored frame's VIF scales and ADM2, at both limits, from its sums (every context: VMAF v1's are unused).
    static void score(const uint64_t *sums, unsigned w, unsigned h, FrameRecord &frame);
    // Frame `index`'s features (vv_features: kFeatures doubles); 1 when it was scored, 0 when only its motion was.
    static int features(const Blocks<FrameRecord> &records, unsigned index, unsigned w, unsigned h, double *out);
};

} // namespace vv
