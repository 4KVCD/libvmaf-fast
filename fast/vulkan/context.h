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
#include "vmaf_planes.h"
#include "vmaf_v1_features.h"
#include "speed_feature.h"
#include "cambi_feature.h"
#include "ciede_ms_ssim.h"
#include "extra_metrics.h"
#include "conversion.h"
#include "pictures.h"
#include "settings.h"
#include "v1_host.h"
#include "v1_speed.h"

namespace vv {
// The metrics' table (yuv_metrics.cpp): line `index` (vv_metric), and the kind of context a set of them takes
// (vv_context_kind).
int metric_line(int index, const char **name, unsigned *sets, int *options, int *values, int *byPlane);
int context_kind(const char *const *names, const unsigned *planes, int count);
} // namespace vv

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
    // VMAF v1 (vv_create_v1): ADM3 and motion3 as libvmaf's CPU code
    // calculates them (vmafV1), else VMAF v0.6.1's and NEG's features (vmaf).
    bool v1 = false;
    VmafFeatures vmaf;
    VmafV1Features vmafV1;
    int skip = 0;  // timing tests: 1 = no motion, 2 = no VIF, 4 = no ADM
    int passLimit = 0;  // timing tests: only the first N of VMAF's own passes (CAMBI's all run)
    uint32_t strideBytes = 0, planeBytes = 0;
    // The first passes read each pair's frames where they were written (the
    // frame slot's staging buffers: the reference's in staging, the
    // distorted's in stagingDis or in staging at disOffset, distorted_apart()),
    // not from picRef and picDis after a copy: on integrated GPUs, discrete
    // ones whose memory the CPU writes (barFrames), and frames a decoder
    // writes on the GPU (shared); VMAF v1's only on integrated GPUs
    // and from a decoder.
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
    // What the features share: the pictures they read (unless direct), the
    // division table, ADM's band images h, v, d by scale parity (as
    // common.slang's adm_hvd describes), and the sums they add to.
    Buffer picRef, picDis, divTable, bandsRef[2], bandsDis[2], acc;

    std::vector<Pass> motion[2];  // by frame parity
    std::vector<Pass> scored;     // VIF and ADM
    std::vector<PassList> passLists;  // these and the features' own, with their places in a frame (list_passes)

    // VMAF v1's CAMBI (vv_v1_cambi), SpEED chroma (vv_v1_speed), CIEDE2000
    // (vv_v1_ciede) and MS-SSIM (vv_v1_ms_ssim) on the GPU, each started
    // before the first frame (start_metric). `chroma`: the pairs' chroma planes CIEDE2000 and
    // MS-SSIM YUV read, made by the first of them to need it
    // (make_chroma_copies); submit_v1 copies the chroma into them while
    // chroma_copied. In a shared context the chroma planes in staging take
    // their place.
    CambiFeature cambi;
    SpeedFeature speed;
    ChromaCopies chroma;
    CiedeFeature ciede;
    MsSsimFeature msSsim;
    PsnrFeature psnr;
    SsimFeature ssim;
    XpsnrFeature xpsnr;
    PsnrHvsFeature psnrHvs;
    VmafPlanes vmafPlanes;  // VMAF v0.6.1's and NEG's features of Y, Cb, Cr (vv_v1_vmaf)
    // The metrics' table (yuv_metrics.cpp): a metric started by name on its planes (vv_v1_start, and the exports
    // above), its starts' common checks there, then its own (enable_*); its scores read by name (vv_scores).
    static constexpr int kMetricsMax = 12;
    unsigned started[kMetricsMax] = {};  // a metric's planes once started (its line's place), else 0
    int start_metric(const char *name, unsigned planes, const double *options, int count);
    int metric_scores(const char *name, int plane, double *out, unsigned frames);  // vv_scores
    int enable_cambi(unsigned planes, const double *options);
    int enable_speed(unsigned planes, const double *options);
    int enable_ciede(unsigned planes, const double *options);
    int enable_ms_ssim(unsigned planes, const double *options);
    int enable_vmaf(unsigned planes, const double *options);
    int enable_psnr(unsigned planes, const double *options);
    int enable_ssim(unsigned planes, const double *options);
    int enable_xpsnr(unsigned planes, const double *options);
    int enable_psnr_hvs(unsigned planes, const double *options);
    int psnr_scores(int plane, double *out, unsigned frames);
    int ssim_scores(int plane, double *out, unsigned frames);
    int xpsnr_scores(int plane, double *out, unsigned frames);
    int psnr_hvs_scores(int plane, double *out, unsigned frames);
    int make_chroma_copies();
    uint64_t fenceWaits = 0;  // the frames' fences waited for (vv_counts)
    // The pair's chroma copied into `chroma` (a scored pair's; VMAF on Cb or Cr: the reference's every frame)
    bool chroma_copied() const
    {
        return ciede.on || msSsim.planes == 3 || psnr.planes == 7 || ssim.planes == 7 || psnrHvs.on
               || vmafPlanes.reads_chroma();
    }
    // A shared context whose staging holds all four chroma planes where
    // CIEDE2000 and MS-SSIM YUV read them (sharedChroma): not split (two
    // buffers), not pictures (no staging), not converting (the conversion
    // reads them), and an even size (the decoders' own chroma is then w / 2 x h / 2).
    bool chroma_in_staging() const
    {
        return v1 && shared && !split && !pictures && !conversion.on && w % 2 == 0 && h % 2 == 0;
    }
    // The buffer range CIEDE2000 and MS-SSIM YUV read the slot's chroma from
    Bound chroma_planes(Slot &slot)
    {
        return chroma_in_staging() ? Bound(&slot.staging, sharedChroma, 4ull * sharedChromaSpacing)
                                   : Bound(&chroma.buffers[(size_t)(&slot - slots.data())]);
    }
    // Whether a slot's distorted plane has a buffer of its own, stagingDis: VMAF v0.6.1's the CPU writes.
    bool distorted_apart() const { return direct && !shared && !v1; }
    // The luma planes a frame's passes read: both, or the distorted one alone (CAMBI), or neither (SpEED and VMAF on
    // Cb and Cr read the chroma): submit leaves a plane nobody reads out of the staging buffer, and commit out of
    // picRef and picDis.
    bool reference_read() const
    {
        return !v1 || (skip & 5) != 5 || conversion.on || ciede.on || msSsim.planes || psnr.planes || ssim.planes
               || xpsnr.on || psnrHvs.on || (vmafPlanes.mask & 1);
    }
    bool distorted_read() const { return reference_read() || cambi.on; }
    // The passes of CIEDE2000, MS-SSIM and VMAF on Y read the luma from the slots' staging where that is the GPU's
    // own memory (an integrated GPU, barFrames) and VMAF v1's motion and ADM are off (flag bits 16 and 18): no copy
    // into picRef and picDis for passes that read each sample a few times. (CAMBI reads picDis.)
    bool luma_from_staging() const
    {
        return v1 && !direct && (skip & 5) == 5 && (gpu.integratedGpu || barFrames);
    }
    // A context for the chroma alone (flag bit 4): no room for the luma in the slots, picRef and picDis (for 4K
    // 10-bit frames from a decoder, 100 MB of GPU memory), and no metric that reads it (start_metric).
    bool chromaOnly = false;
    // VMAF v0.6.1's motion and ADM as libvmaf's CPU code calculates them (flag bit 5).
    bool cpuScores = false;
    // Whether motion reads the previous reference (VMAF v1's, cpuScores), rather than its blur kept from that frame.
    bool motion_reads_previous() const { return v1 || cpuScores; }
    // The frames after a slot's that still read its reference, as their previous one: such a motion, where it reads
    // the frames in their slots (and a decoder's textures, which its barriers name in the frame after).
    size_t reference_lag() const
    {
        return motion_reads_previous() && direct && (pictures || !(skip & 1)) ? vmafV1.motion_lag() : 0;
    }

    // The HDR models' picture conversion on the GPU (vv_v1_convert): the
    // context's checks, then the conversion's set-up; test_convert waits for
    // the frames in flight and uses slot 0's command buffer.
    Conversion conversion;
    int enable_convert(const uint32_t *const plans[2], const size_t words[2]);
    uint32_t shared_source_offset(int side) const { return conversion.shared_source_offset(side, split); }
    int test_convert(int side, const uint16_t *const planes[3], const ptrdiff_t strides[3], uint16_t *const out[3],
                     const ptrdiff_t outStrides[3]);


    std::vector<Slot> slots;
    unsigned nextSlot = 0;
    unsigned frames = 0;
    Blocks<FrameRecord> records;                        // every frame's, from its commit on
    std::vector<std::array<uint64_t, kSlots>> rawSums;  // the first kRawFrames frames' sums (vv_sums)
    bool failed = false;
    // A feature's start (enable_*: vv_v1_cambi and the others'). One that fails once it has begun to make
    // buffers or passes (made) leaves them half made, so it ends the context: every later start, every call
    // that hands out a frame's memory and every one that records GPU work is refused, with the start's error
    // (ended) or, where the call checks its arguments or the order first, with that check's; and the caller
    // makes a new context without the feature. A start's refusal (options, sizes, the order of the calls) comes
    // before anything is made and leaves the context as it was.
    int endedCode = 0;
    std::string endedWhy;
    int ended() const { return endedCode ? fail(endedCode, endedWhy) : 0; }
    unsigned made() const { return gpu.buffersMade + builder.passesMade; }  // the buffers and passes asked for
    template <typename Start> int start_feature(Start start)
    {
        if (int error = ended())
            return error;
        const unsigned before = made();
        const int error = start();
        if (error && made() != before) {
            endedCode = error;
            endedWhy = g_error;
        }
        return error;
    }


    ~vv_context();
    // The C API's work: each the method of the export named (api.cpp).
    int next_staging(uint8_t **reference, uint8_t **distorted, uint32_t *stride);  // vv_staging
    int import_timeline(void *handle);  // vv_import_timeline
    int commit_after(uint64_t value);  // vv_commit_after
    int shared_next(int *slot, uint32_t *stride, uint32_t *distortedOffset);  // vv_shared_next
    int pictures_mode();  // vv_pictures_mode
    int export_part(int slot, int part, void **handle, uint64_t *bytes);  // vv_export_part
    int shared_device(uint8_t *deviceUuid, uint8_t *driverUuid, uint32_t *memoryType);  // vv_shared_device
    // A metric's scores, `frames` frames' (yuv_metrics.cpp's values each) of plane `plane` where it scores planes
    // apart, as vv_scores gives them; returns the number of frames.
    int cambi_scores(int plane, double *out, unsigned frames);  // vv_v1_cambi_scores
    int cambi_encode_depth(int bitDepth);                       // vv_v1_cambi_encode_depth
    int test_fill_slot(int slot, const uint8_t *reference, const uint8_t *distorted);  // vv_test_fill_slot
    int test_fill_chroma(int slot, const uint8_t *chroma);                             // vv_test_fill_chroma
    int convert_source(int side, int plane, uint64_t *offset, uint32_t *width, uint32_t *height);  // vv_convert_source
    int chroma_staging(uint8_t **planes, uint32_t *stride);  // vv_chroma_staging
    int shared_host_plane(int which, uint8_t **plane, uint32_t *stride);  // vv_shared_host_plane
    int shared_chroma(uint64_t *offset, uint32_t *spacing, uint32_t *stride);  // vv_shared_chroma
    int speed_scores(int plane, double *out, unsigned frames);    // vv_v1_speed_scores
    int ciede_scores(int plane, double *out, unsigned frames);    // vv_v1_ciede_scores
    int ms_ssim_scores(int plane, double *out, unsigned frames);  // vv_v1_ms_ssim_scores
    int vmaf_scores(int plane, double *out, unsigned frames);
    int start_profile();  // vv_profile
    int profile_text(char *out, int bytes);  // vv_profile_text
    int features(unsigned index, double *out);  // vv_features
    int frame_sums(unsigned index, uint64_t *out, int count);  // vv_sums
    const char *device_name();  // vv_device_name
    int read_buffer(int which, void *out, uint64_t bytes);  // vv_read_buffer
    int features_v1(double *out, unsigned frames);  // vv_features_v1
    int vmaf_features(int plane, unsigned index, double *out);  // vv_v1_vmaf_features
    // The context made (vv_create), in steps: the GPU chosen and its device
    // made, the routes chosen, the buffers and slots made, the tables, the
    // passes built and compiled.
    int init(int deviceIndex, int width, int height, int bitDepth, int flags);
    int init_v1(int deviceIndex, int width, int height, int bitDepth, int flags, const double *options,
                int count);
    void choose_subgroup_sizes(const Tuning &tuning);
    void choose_routes(const CreateFlags &flags, const Tuning &tuning);
    VkDeviceSize lay_out_staging();
    int create_buffers();
    VmafFeatures::Shared vmaf_shared();  // the context's buffers VMAF's features share
    int make_slots(const CreateFlags &flags, VkDeviceSize stagingBytes);
    int upload_tables();
    int clear_buffers();
    // What the features' pass building reads (BuildEnv)
    BuildEnv build_env();
    int compile_pipelines();
    // VMAF v1 from a decoder's textures (flag bit 2, vv_pictures): the
    // pictures read where the decoder left them (pictureImport), not copied
    // into the slots.
    bool pictures = false;
    // HDR VMAF's conversion: two resizes as one pass where the plan allows
    // (conversion.cpp's plan_pairs; choose_routes).
    bool resize2d = true;
    // ... and the chroma's resize across up made in the colour step from the
    // source (conversion.cpp's add_side; choose_routes).
    bool colourAcross = true;
    // ... and its scratch that holds only 16-bit samples two a word
    // (conversion.cpp's add_side; choose_routes).
    bool narrowScratch = true;
    PictureImport pictureImport{ gpu };
    int set_pictures(HANDLE reference, uint32_t referenceW, uint32_t referenceH, int referenceX, int referenceY,
                     HANDLE distorted, uint32_t distortedW, uint32_t distortedH, int distortedX, int distortedY);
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
    int upload(Buffer &target, const void *data, size_t bytes, VkDeviceSize at = 0);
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
    void list_passes();
    const std::vector<const PassList *> &frame_lists(const Recording &r);
    void record_turns(const Recording &r, const std::vector<const PassList *> &lists);
    void record_serial(const Recording &r, const std::vector<const PassList *> &lists);
    void keep_previous_reference(const Recording &r);
    void read_back(const Recording &r);
    std::vector<const PassList *> frameListsScratch;
    std::vector<size_t> turnStartsScratch;
    Slot *pending = nullptr;
    int collect(Slot &slot);
    int wait_frame(Slot &slot);
    void read_sums(const Slot &slot, uint64_t sums[kSlotsMax]);
    unsigned hand_off_cambi(const Slot &slot, const uint64_t sums[kSlotsMax]);
    void score_frame(const Slot &slot, const uint64_t sums[kSlotsMax], unsigned cambiPooledScales);
    int flush();
};
