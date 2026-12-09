// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// vv_context, the C API's context: everything a scorer owns.
#pragma once

#include "vk_loader.h"
#include "frame_records.h"
#include "passes.h"
#include "frame_slots.h"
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
    InstanceApi *api = nullptr;
    DeviceApi vk;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memoryProperties = {};
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    std::string deviceName;

    int w = 0, h = 0, bpc = 8;
    bool nativeDouble = false;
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
    // VIF's two passes as one (vif_fused); VV_VIF_FUSED=0 for the two, to compare.
    bool vifFused = true;
    // The GPU has subgroup arithmetic (Vulkan 1.1's, optional): motion adds
    // up its groups' distances with it (motion_8w, _16w), as vif_fused its sums.
    bool subgroupSums = true;
    // Subgroups of 32 lanes for the shaders that are faster in them (on an AMD
    // GPU, whose driver gives compute shaders 64 lanes unless asked): 32 if the
    // GPU takes a required size (VK_EXT_subgroup_size_control), else 0.
    uint32_t narrowSubgroup = 0;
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
    PFN_vkGetMemoryWin32HandleKHR getMemoryHandle = nullptr;
    // A decoder's timeline semaphore (vv_import_timeline): its GPU copies into
    // the slots signal it, and a frame is submitted once the value of its own
    // (vv_commit_after) is reached, so that neither the decoder nor the
    // caller waits for the copies.
    bool timelines = false;  // the device takes timeline semaphores from other APIs
    VkSemaphore copied = VK_NULL_HANDLE;
    uint64_t copiedValue = 0;  // the next commit's, 0: none
    PFN_vkImportSemaphoreWin32HandleKHR importSemaphore = nullptr;
    PFN_vkCreateSemaphore createSemaphore = nullptr;
    PFN_vkDestroySemaphore destroySemaphore = nullptr;
    PFN_vkWaitSemaphores waitSemaphores = nullptr;
    // The submit thread, started by vv_import_timeline: it takes every
    // committed frame in order, waits on the CPU (asleep) until the decoder's
    // copies of it are done, then submits it. Not a submission that waits on
    // the GPU: NVIDIA's driver (616.92, RTX 5090) services a GPU wait on a
    // semaphore of another device with a thread of its own that polls the
    // clock, one per waiting device (1080p VMAF, NEG and v1 of a minute: the
    // run's CPU time 18.5 s with the GPU waiting, 13.3 s waited here, same
    // wall time).
    struct Submission {
        size_t slot;
        uint64_t after;  // the timeline value to wait for, 0: none
    };
    std::thread submitter;
    std::mutex submitMutex;  // the members below and the slots' `queued`
    std::condition_variable submitWork, submitDone;
    std::deque<Submission> submissions;
    bool submitStop = false;
    std::string submitError;  // the thread's failure, reported on the caller's thread
    // The queue is used from two threads once the submit thread runs:
    // vkQueueSubmit and vkDeviceWaitIdle hold this.
    std::mutex queueMutex;
    void submit_thread();
    VkResult submit_frame(Slot &slot, uint64_t after);
    VkResult run_now(VkCommandBuffer commands);
    uint8_t deviceUuid[VK_UUID_SIZE] = {}, driverUuid[VK_UUID_SIZE] = {};
    // The SIMD width each shader is compiled for (VK_EXT_subgroup_size_control:
    // 8, 16 or 32 lanes on Intel's GPUs), 0 for the driver's choice.
    uint32_t subgroupSizes[kShaderCount] = {};
    bool subgroupSizeControl = false;

    Pipeline pipelines[kShaderCount];
    std::vector<Buffer *> buffers;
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
    // The GPU reads 16-bit integers from storage buffers (storageBuffer16BitAccess
    // and shaderInt16, both enabled): VIF scale 0 reads 16-bit samples so
    // (vif_fused_0_16s; Core Ultra 9 285K's iGPU, 4K: 7.63 -> 7.46 ms), and
    // ADM scale 0's transform stores a so (adm_dwt_0_8a, _16a).
    bool samples16 = false;
    // And 8-bit integers (VK_KHR_8bit_storage's storageBuffer8BitAccess,
    // VK_KHR_shader_float16_int8's shaderInt8): VIF scale 0 reads 8-bit
    // samples so (vif_fused_0_8s).
    bool samples8 = false;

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
    bool luma_from_staging() const { return !direct && (skip & 5) == 5 && (integratedGpu || barFrames); }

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

    // Profiling (vv_profile, for the speed work): the GPU's time per pass,
    // summed by shader, from timestamps around each, and the CPU's per step.
    bool profile = false;
    VkQueryPool queryPool = VK_NULL_HANDLE;
    double timestampNs = 1.0;
    enum { kQueriesPerSlot = 1024, kProfileUpload = kShaderCount, kProfileCopies, kProfileLabels };
    std::vector<std::vector<int>> slotLabels;  // per slot: what each interval between its timestamps was
    double gpuNs[kProfileLabels] = {};
    uint64_t gpuCount[kProfileLabels] = {};
    enum { kCpuCopy, kCpuRecord, kCpuWait, kCpuSpeed, kCpuCambiCopy, kCpuCambiPool, kCpuSteps };
    double cpuNs[kCpuSteps] = {};
    uint64_t cpuCount[kCpuSteps] = {};
    double now_ns() const;
    int enable_profile();

    std::vector<Slot> slots;
    unsigned nextSlot = 0;
    unsigned frames = 0;
    Blocks<FrameRecord> records;                        // every frame's, from its commit on
    std::vector<std::array<uint64_t, kSlots>> rawSums;  // the first kRawFrames frames' sums (vv_sums)
    int cambi_score(const uint64_t *sums, const double *pooled, unsigned pooledScales, double &out) const;
    bool failed = false;

    // Timing tests (VV_GPU_TIME=<file>): the profiler's (enable_profile), its
    // report appended to the file when the context closes: each pair's time on
    // the GPU, from its first timestamp to its last, and the time from the
    // first pair's start to the last one's end (the difference: the GPU idle
    // between pairs), and each step's.
    std::string timeFile;
    double profilePairNs = 0;
    unsigned profilePairs = 0;
    uint64_t profileFirst = 0, profileLast = 0;
    std::string statsFile;  // VV_PIPELINE_STATS
    // An integrated GPU (create_buffer: frames' staging in its own mappable memory).
    bool integratedGpu = false;

    ~vv_context();
    int init(int deviceIndex, int width, int height, int bitDepth, int flags);
    // `upload`: host memory the CPU only writes and the GPU reads (frames' planes).
    int create_buffer(Buffer &buffer, VkDeviceSize size, bool hostVisible, bool exported = false, bool upload = false);
    void destroy_last_buffer(Buffer &buffer);
    void free_buffer(Buffer &buffer);
    // A buffer made again at another size, before any pass binds it.
    int remake_buffer(Buffer &buffer, VkDeviceSize size, bool hostVisible, bool upload);
    VkPipeline find_pipeline(int shader, const std::vector<uint32_t> &words) const;
    VkResult compile_pipeline(int shader, const std::vector<uint32_t> &words, VkPipeline *out) const;
    int compile_pipelines();
    int make_layouts(int shader, uint32_t bindings);
    void write_pipeline_stats(const char *name, VkPipeline pipeline);
    bool shares(const Pass &a, const Pass &b) const;
    int add_pass(std::vector<Pass> &list, int shader, std::initializer_list<Bound> bound,
                 const void *constants, uint32_t constantBytes, uint32_t gx, uint32_t gy);
    VkDescriptorSet descriptor_set(int shader, const std::vector<Bound> &bound);
    // The last pass added, given a set per slot: `bound(slot)` the slot's buffers.
    template <typename F> int per_slot(std::vector<Pass> &list, F bound);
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
    PFN_vkGetMemoryWin32HandlePropertiesKHR memoryHandleProperties = nullptr;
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
    // submit's copy of the planes into staging, split by rows among
    // copyThreads threads: the caller's and copiers, started by the first
    // submit. On discrete GPUs, where the copy crosses PCIe: one thread's
    // writes do not fill it (an RTX 5090's 4K 10-bit pair, into its memory:
    // 1.57 ms with one thread, 1.04 with four). Not on integrated ones,
    // whose GPU reads the same memory the threads write (Core Ultra 9 285K's
    // iGPU: 4K 13.97 -> 14.25 ms a pair with four). VV_COPY_THREADS=N to
    // compare.
    unsigned copyThreads = 1;
    std::vector<std::thread> copiers;
    std::mutex copyMutex;
    std::condition_variable copyStart, copyDone;
    unsigned copyGeneration = 0, copyPending = 0;
    bool copyQuit = false;
    // A plane to copy: rows of rowBytes from `from` (fromStride apart) to `to`
    // (toStride apart). VMAF v0.6.1's two lumas, or VMAF v1's lumas and the
    // chroma planes SpEED reads.
    struct CopyPlane {
        uint8_t *to;
        size_t toStride;
        const uint8_t *from;
        ptrdiff_t fromStride;
        size_t rowBytes;
        uint32_t rows;
    };
    struct {
        CopyPlane planes[10];  // two luma planes, SpEED's four chroma planes and CIEDE2000's
        int count;
    } copyJob = {};
    void copy_part(unsigned part);
    void copy_planes();
    void copier(unsigned part);
    int submit_v1(const uint8_t *const planes[6], const ptrdiff_t strides[6], bool score);
    int staging(uint8_t **ref, uint8_t **dis);
    int commit(bool score);
    Slot *pending = nullptr;
    int collect(Slot &slot);
    int flush();
};

template <typename F> int vv_context::per_slot(std::vector<Pass> &list, F bound)
{
    Pass &pass = list.back();
    for (Slot &slot : slots) {
        VkDescriptorSet set = descriptor_set(pass.shader, bound(slot));
        if (!set)
            return fail(-1, "vkAllocateDescriptorSets failed");
        pass.slotSets.push_back(set);
    }
    return 0;
}
