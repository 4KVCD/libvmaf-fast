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
#include "settings.h"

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
// ADM's division table (65536 words, from -32768): the CUDA kernel's float division (VMAF v0.6.1), or (v1) the CPU
// code's integer one (div_lookup of integer_adm.h).
void division_table(uint32_t *table, bool v1);

// VMAF v0.6.1's and NEG's features (motion, VIF, ADM at both enhancement gain
// limits): the buffers only their passes use, the passes, and the features
// from the sums. Its buffers are made in every context (create_buffers: VMAF
// v1's hold 4 bytes), and for each plane of VMAF on planes (VmafPlanes), and
// freed with the context's others (VulkanDevice::free_buffers).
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
    // The routes above, for VMAF v0.6.1's passes (a VMAF context's, VMAF on planes'): the one place they are chosen.
    // admFused also off for VMAF v1's context (`v1`), whose ADM is VmafV1Features'.
    void choose_routes(const Tuning &tuning, bool subgroupSums, int variant, bool passLimit, bool v1)
    {
        vifFused = tuning.vifFused && subgroupSums;
        admBoth = tuning.admBoth;
        decoupleVariant = variant;
        admFused = tuning.admFused && admBoth && !v1 && !decoupleVariant && !passLimit;
    }

    // The buffers VMAF's features share with others: the context's (vv_context::vmaf_shared), or a plane's
    // (VmafPlanes). Null: made elsewhere (a plane's acc and tables are the context's), or none (picPrev: VMAF v1's
    // previous references, picPrev[0] and [1]).
    struct Shared {
        Buffer *picRef, *picDis, *picPrev, *logTable, *divTable;
        Buffer *bandsRef, *bandsDis;  // [2] each
        Buffer *acc;
        VkDeviceSize accBytes;
    };
    // These and its own made for a w x h picture, from one table in the order they are made (the order is
    // behaviour: a buffer takes the first memory type with room, and a GPU's small mappable heap can run out). A
    // buffer the context does not use holds 4 bytes. `v1`: VMAF v1's context, whose own buffers these are not;
    // `direct`: the pictures read where they are (picRef and picDis then stand-ins).
    int create_buffers(VulkanDevice &gpu, const Shared &s, int w, int h, uint32_t planeBytes, bool v1, bool direct,
                       int skip);
    // Zeros where a first frame reads before anything wrote: the previous blur (as the CUDA code's memset) and the
    // band images; recorded in `cb` and run at once (before the first frame: none in flight).
    int clear(VulkanDevice &gpu, VkCommandBuffer cb, const Shared &s) const;
    // Motion's passes (by frame parity) into env.motion, VIF's and ADM's into env.scored, reading VIF's logarithms
    // from `logTable` and adding to the kVmafSlots sums from `slotBase` on (0: the context's; VmafPlanes').
    int build(const BuildEnv &env, Buffer &logTable, uint32_t slotBase);
    // A scored frame's VIF scales and ADM2, at both limits, from its sums (`sums` at its slotBase; every context's:
    // VMAF v1's are unused).
    static void score(const uint64_t *sums, unsigned w, unsigned h, VmafRecord &frame);
    // Frame `index`'s features (vv_features: kFeatures doubles); 1 when it was scored, 0 when only its motion was.
    // (Record: FrameRecord or VmafRecord.)
    template <typename Record>
    static int features(const Blocks<Record> &records, unsigned index, unsigned w, unsigned h, double *out);
};

} // namespace vv
