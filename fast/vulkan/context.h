// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// vv_context, the C API's context: everything a scorer owns.
#pragma once

#include "vk_loader.h"
#include "device.h"
#include "frame_records.h"
#include "passes.h"
#include "frame_slots.h"
#include "profiler.h"
#include "submitter.h"
#include "vmaf_features.h"
#include "vmaf_v1_features.h"
#include "speed_feature.h"
#include "cambi_feature.h"
#include "ciede_ms_ssim.h"
#include "v1_host.h"
#include "v1_speed.h"

// vv_context is the C API's type, so in the global namespace; the engine's parts are vv's.
using namespace vv;

struct vv_context {
    // The GPU: declared first, so destroyed last (its device and command pool), after everything made from it.
    VulkanDevice gpu;
    // The shaders' pipelines and the passes' descriptor sets: destroyed after every other part, before the device.
    Pipelines pipelines{ gpu };
    PassBuilder builder{ gpu, pipelines };
    // The frames' timing (vv_profile, VV_GPU_TIME), their submission, the copy of their planes in.
    Profiler profiler{ gpu };
    Submitter submitter{ gpu };
    PlaneCopier copier;

    int w = 0, h = 0, bpc = 8;
    // VMAF v1: ADM3 and motion3 as libvmaf's CPU code calculates them.
    bool v1 = false;
    V1Options options;
    Buffer picPrev[2];
    float rfactorV1[kScales][3] = {};
    int build_passes_v1();
    // adm_fused.slang's parameters per scale (kAdmParams words each).
    // adm_fused.slang's BAND (scale 0's; 16 at the others, which are small) and OWN.
    enum { kAdmParams = 56, kAdmBandRows = 32, kAdmBandRowsSmall = 8, kAdmOwnColumns = 126 };
    Buffer admParams, admPartial;
    std::vector<int32_t> admParamValues;
    int skip = 0;  // timing tests: 1 = no motion, 2 = no VIF, 4 = no ADM
    int passLimit = 0;  // timing tests: only the first N scored passes
    int decoupleVariant = 0;  // adm_decouple_0's VARIANT (shaders/adm_decouple.slang)
    // VIF's two passes as one (vif_fused, where the GPU has subgroup arithmetic); VV_VIF_FUSED=0 for the two, to
    // compare.
    bool vifFused = true;
    uint32_t strideBytes = 0, planeBytes = 0;
    // The first passes read each pair's frames where they were written (the
    // frame slot's staging buffers: the reference's in staging, the
    // distorted's in stagingDis, or in staging at disOffset where a decoder
    // writes them), not from picRef and picDis after a copy: on integrated
    // GPUs, discrete ones whose memory the CPU writes (barFrames), and frames
    // a decoder writes on the GPU (shared); but not for VMAF v1.
    // VV_DIRECT_FRAMES=0 for the copy, to compare.
    bool direct = true;
    // A discrete GPU whose memory the CPU can map as a whole (Resizable BAR:
    // a device-local, host-visible type on the device-local heap): the frames'
    // staging buffers there, the CPU writing them across PCIe itself, and
    // VMAF v0.6.1's first passes reading them there, so the GPU has no copy to
    // make (VMAF v1's copy reads them there). An RTX
    // 5090's 4K 10-bit pair: 1.29 -> 0.47 ms of GPU time, and the CPU's copy
    // into staging 1.85 -> 1.57 ms. VV_BAR_FRAMES=0 for staging in system
    // memory, to compare.
    bool barFrames = false;
    // The frames' luma planes come from another API on this GPU (a decoder's
    // CUDA, or its own Vulkan device), which writes them into the slots'
    // staging buffers: GPU memory it imports by the handles vv_export gives,
    // in place of host memory. Vulkan imports them only on the same GPU and
    // driver (vv_shared_device).
    bool shared = false;
    // Flag bit 1, with shared: VMAF v1's pictures to be converted
    // (vv_v1_convert), which a decoder writes for that into the shared
    // buffers (vv_convert_source); see enable_convert.
    bool convertsShared = false;
    // Flag bit 3, with shared: each slot's planes in two such buffers, the
    // reference's (staging) and the distorted's (stagingDis), for two
    // decoders that each import one (vv_export_part). A driver may import an
    // allocation only once a process: NVIDIA's on Windows refused a second
    // import of one, by CUDA or by another Vulkan device alike.
    bool split = false;
    Buffer picRef, picDis, blur[2], vifTmp, rdRef[2], rdDis[2], logTable, divTable;
    // ADM's band images by scale parity: h, v, d (bandsRef, bandsDis) and a
    // (bandsARef, bandsADis), as common.slang's adm_hvd describes.
    Buffer bandsRef[2], bandsDis[2], bandsARef[2], bandsADis[2], admR, admA, admF, acc;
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

    std::vector<Pass> motion[2];  // by frame parity
    std::vector<Pass> scored;     // VIF and ADM (and VMAF v1's CAMBI)
    size_t v1AdmEnd = 0;          // VMAF v1: scored's ADM passes, before CAMBI's

    // VMAF v1's CAMBI on the GPU (vv_v1_cambi): what cambi.c's init works
    // out, and the buffers its passes use.
    bool cambi = false;
    bool cambiPoolOnCpu = false;  // every scale pooled by v1_host (the tests of that)
    bool cambiBruteForce = false; // the c-values counted pixel by pixel (CVALUES), for the tests of CVALUES_SLIDE
    Buffer cambiArgs;             // the KEEP passes' dispatch sizes
    VkDeviceSize cambiKeepOffset[V1_CAMBI_SCALES] = {};  // each scale's place in a slot's cambiKeep (words)
    V1CambiOptions cambiOptions = {};
    V1CambiConstants cambiConst = {};
    Buffer cambiMaskFull, cambiReciprocal, cambiHist, cambiState;
    Buffer cambiFiltered[V1_CAMBI_SCALES], cambiMask[V1_CAMBI_SCALES],
        cambiC[V1_CAMBI_SCALES];
    int enable_cambi(const double *values);
    CambiPool cambiPool;  // the scales the GPU's top k could not sum exactly (after cambiConst: destroyed first)

    // VMAF v1's SpEED chroma (vv_v1_speed): the GPU filters the four chroma
    // planes (shaders/speed.slang), v1_speed.c scores them when a frame is
    // collected.
    bool speed = false;
    V1SpeedOptions speedOptions = {};
    V1SpeedFilters speedFilters = {};
    SpeedPool speedPool;
    uint32_t chromaW = 0, chromaH = 0, chromaStrideBytes = 0, chromaPlaneBytes = 0;
    Buffer speedFilterTaps, speedOperating, speedScaling;
    int enable_speed(const double *values);

    // CIEDE2000 (vv_v1_ciede, shaders/ciede.slang): from the luma the
    // features read and the 4:2:0 chroma in each slot's ciedeChroma, whole
    // planes ((w + 1) / 2 x (h + 1) / 2, as libvmaf's pictures hold them;
    // SpEED's chroma drops an odd last row and column) -- or, where the
    // decoders copy the chroma into the slots' staging (chroma_in_staging),
    // from there. ciedePlaneBytes: from one plane's start to the next's.
    bool ciede = false;
    uint32_t ciedeW = 0, ciedeH = 0, ciedeStrideBytes = 0, ciedePlaneBytes = 0;
    int enable_ciede();
    // The slots' ciedeChroma, made by the first of CIEDE2000 and MS-SSIM YUV
    // to need it; submit_v1 copies the chroma into it while chroma_copied.
    // In a shared context the chroma planes in staging take its place.
    int make_chroma_copies();
    bool chroma_copied() const { return ciede || msSsimPlanes == 3; }
    // A shared context whose staging holds all four chroma planes where
    // CIEDE2000 and MS-SSIM YUV read them (sharedChroma): not split (two
    // buffers), not pictures (no staging), not converting (the conversion
    // reads them), and an even size (w / 2 x h / 2 is then the whole chroma).
    bool chroma_in_staging() const
    {
        return v1 && shared && !split && !pictures && !converting && w % 2 == 0 && h % 2 == 0;
    }
    // The buffer range CIEDE2000 and MS-SSIM YUV read the slot's chroma from
    Bound chroma_planes(Slot &slot)
    {
        return chroma_in_staging() ? Bound(&slot.staging, sharedChroma, 4ull * sharedChromaSpacing)
                                   : Bound(&slot.ciedeChroma);
    }
    // CIEDE2000's and MS-SSIM's passes read the luma from the slots' staging
    // where that is the GPU's own memory (an integrated GPU, barFrames) and
    // nothing else reads the pictures (flag bits 16 and 18): no copy into
    // picRef and picDis for passes that read each sample a few times.
    bool luma_from_staging() const { return !direct && (skip & 5) == 5 && (gpu.integratedGpu || barFrames); }

    // MS-SSIM (vv_v1_ms_ssim, shaders/ms_ssim.slang) of the luma (msSsimPlanes
    // 1) or of Y, Cb and Cr (3: the chroma from ciedeChroma), five scales a
    // plane. A slot's msSsimScales holds scales 1 to 4 of each plane's two
    // pictures, the reference's at msSsimScaleAt[plane][scale - 1][0] (floats),
    // the distorted's at [1].
    int msSsimPlanes = 0;
    uint32_t msSsimScaleAt[3][kMsSsimScales - 1][2] = {};
    uint32_t msSsimSize[3][kMsSsimScales][2] = {};  // each plane's scales' w and h
    int enable_ms_ssim(int planes);
    // VMAF v1's copy of the frames into picRef and picDis: whether a pass reads them
    bool pictures_copied() const
    {
        return !(v1 && (skip & 5) == 5 && !cambi && !speed && (!(ciede || msSsimPlanes) || luma_from_staging()));
    }
    // Whether a pass reads the reference picture. VMAF v1 without motion and
    // ADM (flag bits 16 and 18), SpEED, CIEDE2000 and MS-SSIM -- a context for
    // CAMBI alone -- reads only the distorted one: submit leaves the reference's
    // plane out of the staging buffer and commit out of picRef: half of what
    // the CPU copied for each pair, and one of the GPU's two copies.
    bool reference_read() const
    {
        return !(v1 && !direct && !shared && !converting && (skip & 5) == 5 && !speed && !ciede && !msSsimPlanes);
    }

    // The HDR models' picture conversion on the GPU (vv_v1_convert, shaders/
    // convert.slang): the source pictures go in, and the context's size at 16
    // bits comes out where the features read it -- the luma in picRef and
    // picDis, the chroma in the slot's speedChroma (or convertChroma, which
    // nothing reads, without SpEED). Per side (0 the reference, 1 the
    // distorted): its plan (libvmaf's vmaf_picture_convert_gpu_plan) followed
    // by where each of the plan's buffers is for each slot (convert.slang's
    // places), the plan on the GPU, its scratch planes, and a pass per step.
    struct ConvertSide {
        std::vector<uint32_t> words;
        uint32_t planeW[3] = {}, planeH[3] = {};
        uint32_t planeOffset[3] = {};  // the source planes' bytes into a slot's part of convertSource
        uint32_t placesAt = 0, placesWords = 0;  // slot k's places: words placesAt + k * placesWords on
        Buffer tables, scratch;
        std::vector<Pass> passes;
    };
    ConvertSide convertSides[2];
    bool converting = false;
    // The source pictures, both sides' planes, for each slot at k *
    // convertSourceBytes (host-visible, written by vv_submit_v1; in a shared
    // context the GPU's own, copied from the shared buffers). One buffer,
    // not one a slot: a slot is picked by its places, so that a pass needs no
    // descriptor set a slot.
    Buffer convertSource;
    uint32_t convertSourceBytes = 0;
    // A side's planes' bytes in a slot's part of convertSource (they follow
    // one another: the reference's, then the distorted's).
    uint32_t convert_side_bytes(int side) const
    {
        return side ? convertSourceBytes - convertSides[1].planeOffset[0] : convertSides[1].planeOffset[0];
    }
    // In a shared context, where a side's planes start in its shared buffer
    // (dis_buffer's for the distorted), laid out as in convertSource: in
    // split mode each side's own buffer from 0, else both in the one.
    uint32_t shared_source_offset(int side) const { return split ? 0 : convertSides[side].planeOffset[0]; }
    Buffer convertChroma;
    int enable_convert(const uint32_t *const plans[2], const size_t words[2]);
    int load_convert_plan(int side, const uint32_t *plan, size_t words);
    int add_convert_side(int side);
    // The steps of the sides in `sides` (bit 0 the reference, 1 the distorted),
    // a barrier after each step of both; `stamp(shader)` after each when given.
    void record_convert(VkCommandBuffer cb, size_t slotIndex, unsigned sides, const std::function<void(int)> &stamp);
    void write_convert_source(uint8_t *base, int side, const uint16_t *const planes[3], const ptrdiff_t strides[3]);
    int test_convert(int side, const uint16_t *const planes[3], const ptrdiff_t strides[3], uint16_t *const out[3],
                     const ptrdiff_t outStrides[3]);


    std::vector<Slot> slots;
    unsigned nextSlot = 0;
    unsigned frames = 0;
    Blocks<FrameRecord> records;                        // every frame's, from its commit on
    std::vector<std::array<uint64_t, kSlots>> rawSums;  // the first kRawFrames frames' sums (vv_sums)
    int cambi_score(const uint64_t *sums, const double *pooled, unsigned pooledScales, double &out) const;
    bool failed = false;


    ~vv_context();
    int init(int deviceIndex, int width, int height, int bitDepth, int flags);
    int compile_pipelines();
    // VMAF v1 from a decoder's textures (flag bit 2, vv_pictures): the pictures
    // read where the decoder left them, not copied into the slots. Imported
    // once each (pictureCache); `lastPicture`: the reference before, motion's.
    bool pictures = false;
    struct Picture {
        HANDLE handle = nullptr;
        uint32_t width = 0, height = 0;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView views[2] = {};  // luma, chroma (UINT)
    };
    enum { kPictureCacheSize = 64 };
    std::vector<Picture> pictureCache;
    int lastPicture = -1;
    uint32_t lastPlace[2] = {};
    int import_picture(HANDLE handle, uint32_t width, uint32_t height);
    int set_pictures(HANDLE reference, uint32_t referenceW, uint32_t referenceH, int referenceX, int referenceY,
                     HANDLE distorted, uint32_t distortedW, uint32_t distortedH, int distortedX, int distortedY);
    void picture_descriptors(VkDescriptorSet set, const Pass &pass, const Slot &slot);
    void picture_barriers(VkCommandBuffer cb, const Slot &slot, bool acquire);
    // The distorted plane's place in a slot's staging buffer (in split mode,
    // in stagingDis: 0).
    uint32_t disOffset = 0;
    // VMAF v1 with a decoder's frames: the four chroma planes in a slot's
    // staging buffer too (ref U, ref V, dis U, dis V), from sharedChroma, each
    // sharedChromaSpacing bytes after the one before (vv_shared_chroma). In
    // split mode, the reference's two there and the distorted's two at the
    // same place in stagingDis. Their rows sharedChromaStride bytes apart.
    uint32_t sharedChroma = 0, sharedChromaSpacing = 0, sharedChromaStride = 0;
    // The buffer that holds a slot's distorted plane, at disOffset.
    Buffer &dis_buffer(Slot &slot) { return split ? slot.stagingDis : slot.staging; }
    Bound slot_ref(Slot &slot) { return Bound(&slot.staging, 0, planeBytes); }
    Bound slot_dis(Slot &slot) { return Bound(&dis_buffer(slot), disOffset, planeBytes); }
    int upload(Buffer &target, const void *data, size_t bytes);
    int build_passes();
    int submit(const uint8_t *ref, ptrdiff_t refStride, const uint8_t *dis, ptrdiff_t disStride, bool score);
    int submit_v1(const uint8_t *const planes[6], const ptrdiff_t strides[6], bool score);
    int staging(uint8_t **ref, uint8_t **dis);
    int commit(bool score);
    // What a frame's recording steps share: the device's functions, the
    // command buffer, the frame's slot and its place, the frame's number and
    // whether it is scored.
    struct Recording {
        const DeviceApi &vk;
        VkCommandBuffer cb;
        Slot &slot;
        size_t slotIndex;
        unsigned index;
        bool score;
    };
    void record_inputs(const Recording &r);
    void clear_sums(const Recording &r);
    void record_pass(const Recording &r, const Pass &pass);
    void record_turns(const Recording &r, const std::vector<Pass> *const lists[6], bool moves);
    void record_levels(const Recording &r, const std::vector<Pass> *const lists[6]);
    void record_serial(const Recording &r, const std::vector<Pass> *const lists[6]);
    void keep_previous_reference(const Recording &r);
    void read_back(const Recording &r);
    Slot *pending = nullptr;
    int collect(Slot &slot);
    int wait_frame(Slot &slot);
    void read_sums(const Slot &slot, uint64_t sums[kSlots]);
    unsigned hand_off_cambi(const Slot &slot, const uint64_t sums[kSlots]);
    void score_frame(const Slot &slot, const uint64_t sums[kSlots], unsigned cambiPooledScales);
    int flush();
};
