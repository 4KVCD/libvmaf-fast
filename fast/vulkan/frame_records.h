// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// The GPU's sums of a frame (their slots), and what the API reads of each frame (FrameRecord).
#pragma once

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <vector>

#include "v1_host.h"

namespace vv {

enum { kScales = 4, kVifSums = 9 };
enum { kVifTmpWords = 5 };  // VIF_TMP_WORDS of shaders/vif_filter.slang
// The sums' slots (64 bits each) in the accumulator buffer.
enum {
    kSlotSad = 0,
    kSlotVif = 1,                               // [scale][kVifSums]
    kSlotCsfDen = kSlotVif + kScales * kVifSums, // [scale][band]
    kSlotCm = kSlotCsfDen + kScales * 3,         // [limit][scale][band]
    // VMAF v1's CAMBI (vv_v1_cambi), per scale: the top k's sum above its
    // k-th largest value (units of 2^-24), that value's bits, how many of it
    // are in the top k, and the flags of how the scale is pooled
    // (shaders/cambi.slang's FLAG_*: INEXACT, KEEP, SPARSE, LANES).
    kSlotCambi = kSlotCm + 2 * kScales * 3,
    kSlotCambiInvalid = kSlotCambi + V1_CAMBI_SCALES * 4,  // a sample above its bit depth's largest
    kSlotCiede = kSlotCambiInvalid + 1,  // CIEDE2000 (vv_v1_ciede): the pixels' dE00 in units of 2^-20
    // MS-SSIM (vv_v1_ms_ssim), [plane][scale][l, c, s]: the places' terms in
    // units of 2^-32, signed (s may be negative: two's complement); l is the
    // last scale's only, else 0 (its alpha is 0 at scales 0-3)
    kSlotMsSsim = kSlotCiede + 1,
    // CAMBI's, per scale: its c-values in units of 2^-24 added up by position
    // (8 lanes), as cambi.c's spatial_pooling_sparse adds them
    kSlotCambiLanes = kSlotMsSsim + 3 * 5 * 3,
    // PSNR (Y, Cb, Cr) exact integer SSE; SSIM (Y, Cb, Cr) 2^-32 units;
    // PSNR-HVS-M (Y, Cb, Cr) each as (floor, round(frac * 2^24)).
    kSlotPsnr = kSlotCambiLanes + V1_CAMBI_SCALES * 8,
    kSlotSsim = kSlotPsnr + 3,
    kSlotPsnrHvs = kSlotSsim + 3,
    kSlots = kSlotPsnrHvs + 6
};
// VMAF v0.6.1's and NEG's sums (motion's SAD, VIF's, ADM's) are the first kVmafSlots. VMAF on a picture's planes
// (vv_v1_vmaf: VmafPlanes) adds a block of them a plane after kSlots, laid out alike: at most kSlotsMax in all.
enum { kVmafSlots = kSlotCambi, kSlotsMax = kSlots + 3 * kVmafSlots };
enum { kMsSsimScales = 5 };

// What vv_features returns per frame.
enum {
    kVifScale0 = 0,      // 0..3: VIF per scale, gain limit 100 (VMAF)
    kAdm2 = 4,
    kMotion2 = 5,
    kVifScale0Neg = 6,   // 6..9: VIF per scale, gain limit 1 (VMAF NEG)
    kAdm2Neg = 10,
    kMotion = 11,
    kFeatures = 12
};

// What the API reads of a frame (vv_features, vv_features_v1,
// vv_v1_cambi_scores, vv_v1_ciede_scores, vv_v1_ms_ssim_scores), made from its sums when the GPU is
// done with it (collect), by the same functions on the same sums as when they
// were read later, so the sums themselves (kSlots 64-bit values, 180 of them,
// about 1.4 KB) need not be kept: only the first kRawFrames frames' are, for
// vv_sums. Motion stays as its SAD sum: a frame's motion2 needs the next
// frame's.
// VMAF v0.6.1's and NEG's of a frame (VmafFeatures::score), the context's and each plane's (VmafPlanes).
struct VmafRecord {
    uint64_t sad = 0;
    float vif[2][kScales] = {};  // VIF per scale, gain limit 100 and 1: vif_scores' quotients are floats
    double adm[2] = {};          // ADM2, gain limit 100 and 1
    uint8_t scored = 0;
};
struct FrameRecord : VmafRecord {
    double v1Adm[3] = {};        // VMAF v1's adm3, aim and adm2 (v1_adm)
    double cambi = 0.0;          // VMAF v1's CAMBI
    double ciede = 0.0;          // CIEDE2000 (vv_v1_ciede)
    double msSsim[3] = {};       // MS-SSIM of Y, Cb, Cr (vv_v1_ms_ssim)
    double psnr[3] = {};         // PSNR of Y, Cb, Cr ("psnr")
    double ssim[3] = {};         // SSIM of Y, Cb, Cr ("ssim")
    double xpsnr = 0.0;          // XPSNR ("xpsnr")
    double psnrHvs[4] = {};      // PSNR-HVS-M: Y, Cb, Cr, 8:1:1 ("psnr_hvs")
    int8_t cambiError = 0;       // -5 or -6: vv_v1_cambi_scores fails at this frame
};
enum { kRawFrames = 256 };

// Items in blocks of kBlock, so that adding one never moves the others: a
// std::vector's growth copies them all and holds up to twice their size.
template <typename T>
class Blocks {
public:
    size_t size() const { return count; }
    T &operator[](size_t i) { return blocks[i / kBlock][i % kBlock]; }
    const T &operator[](size_t i) const { return blocks[i / kBlock][i % kBlock]; }

    // One more item, value-initialized.
    void add()
    {
        if (count % kBlock == 0)
            blocks.emplace_back(new T[kBlock]());
        ++count;
    }

private:
    enum { kBlock = 1024 };
    std::vector<std::unique_ptr<T[]>> blocks;
    size_t count = 0;
};

} // namespace vv
