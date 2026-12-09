// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// CIEDE2000 and MS-SSIM on the GPU (ciede_ms_ssim.cpp).
#pragma once

#include "frame_records.h"

namespace vv {

// A frame's MS-SSIM of a plane from its sums.
double ms_ssim_score(const uint64_t *sums, int plane, const uint32_t size[kMsSsimScales][2]);

} // namespace vv
