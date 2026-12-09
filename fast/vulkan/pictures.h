// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VMAF v1's pictures read where a decoder left them (vv_pictures, pictures.cpp).
#pragma once

#include <vector>

#include "device.h"
#include "frame_slots.h"
#include "passes.h"

namespace vv {

// VMAF v1 from a decoder's textures (flag bit 2, vv_pictures): the pictures
// read where the decoder left them, not copied into the slots. Imported once
// each (the cache, a bound: the decoders reuse their pools); the reference
// committed last is the next frame's previous one (motion's). Its images go
// with it, the device idle (after ~vv_context's wait).
class PictureImport {
public:
    explicit PictureImport(VulkanDevice &gpu) : gpu(gpu) {}
    ~PictureImport();
    PictureImport(const PictureImport &) = delete;
    PictureImport &operator=(const PictureImport &) = delete;

    // The frame begun's pictures (vv_pictures) into its slot, for a w x h
    // context of bpc bits.
    int set(Slot &slot, int w, int h, int bpc, HANDLE reference, uint32_t referenceW, uint32_t referenceH,
            int referenceX, int referenceY, HANDLE distorted, uint32_t distortedW, uint32_t distortedH,
            int distortedX, int distortedY);
    // The slot's frame committed: its reference is the next frame's previous.
    void committed(const Slot &slot)
    {
        lastPicture = slot.pictureRef;
        lastPlace[0] = slot.places[2];
        lastPlace[1] = slot.places[3];
    }
    // A pass's pictures bound in `set` (its slot's, not in use: the slot's
    // frame before is done).
    void descriptors(VkDescriptorSet set, const Pass &pass, const Slot &slot) const;
    // The frame's pictures taken from Direct3D 11 (the external queue
    // family) before its passes, or given back after them.
    void barriers(VkCommandBuffer cb, const Slot &slot, bool acquire) const;

private:
    struct Picture {
        HANDLE handle = nullptr;
        uint32_t width = 0, height = 0;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView views[2] = {};  // luma, chroma (UINT)
    };
    enum { kPictureCacheSize = 64 };
    int import_picture(HANDLE handle, uint32_t width, uint32_t height, int bpc);

    VulkanDevice &gpu;
    std::vector<Picture> pictureCache;
    int lastPicture = -1;
    uint32_t lastPlace[2] = {};
};

} // namespace vv
