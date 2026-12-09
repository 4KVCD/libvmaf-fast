// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VMAF v1 from a decoder's textures (vv_pictures).
#include "pictures.h"

namespace vv {

PictureImport::~PictureImport()
{
    const DeviceApi &vk = gpu.vk;
    for (Picture &picture : pictureCache) {
        for (VkImageView view : picture.views)
            if (view) vk.vkDestroyImageView(gpu.device, view, nullptr);
        if (picture.image) vk.vkDestroyImage(gpu.device, picture.image, nullptr);
        if (picture.memory) vk.vkFreeMemory(gpu.device, picture.memory, nullptr);
    }
}

// A decoder's texture (its KMT handle, `width` x `height`, NV12 or P010 as
// the context's bit depth says), imported the first time it comes: its index
// in pictureCache, or a negative error.
int PictureImport::import_picture(HANDLE handle, uint32_t width, uint32_t height, int bpc)
{
    const DeviceApi &vk = gpu.vk;
    for (size_t i = 0; i < pictureCache.size(); ++i)
        if (pictureCache[i].handle == handle && pictureCache[i].width == width && pictureCache[i].height == height)
            return (int)i;
    // The decoders' pools, which they reuse: a bound, not a cache that
    // evicts (a picture in flight or the next frame's previous must stay).
    if (pictureCache.size() >= kPictureCacheSize)
        return fail(-3, "vv_pictures: more than " + std::to_string(kPictureCacheSize)
                        + " different pictures (larger decoder pools than this context keeps)");
    Picture picture;
    picture.handle = handle;
    picture.width = width;
    picture.height = height;
    const bool wide = bpc > 8;
    VkExternalMemoryImageCreateInfo external = { VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO };
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_KMT_BIT;
    VkImageCreateInfo info = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    info.pNext = &external;
    info.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;  // its planes viewed as UINT
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = wide ? VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 : VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
    info.extent = { width, height, 1 };
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    auto discard = [&](const char *text) {
        for (VkImageView view : picture.views)
            if (view) vk.vkDestroyImageView(gpu.device, view, nullptr);
        if (picture.image) vk.vkDestroyImage(gpu.device, picture.image, nullptr);
        if (picture.memory) vk.vkFreeMemory(gpu.device, picture.memory, nullptr);
        return fail(-1, text);
    };
    if (vk.vkCreateImage(gpu.device, &info, nullptr, &picture.image) != VK_SUCCESS)
        return discard("vv_pictures: Vulkan cannot take the decoder's pictures");
    VkMemoryWin32HandlePropertiesKHR properties = { VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR };
    gpu.memoryHandleProperties(gpu.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_KMT_BIT, handle, &properties);
    VkMemoryRequirements requirements;
    vk.vkGetImageMemoryRequirements(gpu.device, picture.image, &requirements);
    int type = -1;
    for (uint32_t i = 0; i < gpu.memoryProperties.memoryTypeCount && type < 0; ++i)
        if ((requirements.memoryTypeBits & properties.memoryTypeBits) & (1u << i))
            type = (int)i;
    VkMemoryDedicatedAllocateInfo exclusive = { VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO };
    exclusive.image = picture.image;
    VkImportMemoryWin32HandleInfoKHR import = { VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR };
    import.pNext = &exclusive;
    import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_KMT_BIT;
    import.handle = handle;
    VkMemoryAllocateInfo allocate = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    allocate.pNext = &import;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = (uint32_t)type;
    if (type < 0 || vk.vkAllocateMemory(gpu.device, &allocate, nullptr, &picture.memory) != VK_SUCCESS
        || vk.vkBindImageMemory(gpu.device, picture.image, picture.memory, 0) != VK_SUCCESS)
        return discard("vv_pictures: Vulkan cannot take the decoder's pictures");
    for (int plane = 0; plane < 2; ++plane) {
        VkImageViewCreateInfo view = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view.image = picture.image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = plane == 0 ? (wide ? VK_FORMAT_R16_UINT : VK_FORMAT_R8_UINT)
                                 : (wide ? VK_FORMAT_R16G16_UINT : VK_FORMAT_R8G8_UINT);
        view.subresourceRange = { (VkImageAspectFlags)(plane == 0 ? VK_IMAGE_ASPECT_PLANE_0_BIT
                                                                  : VK_IMAGE_ASPECT_PLANE_1_BIT), 0, 1, 0, 1 };
        if (vk.vkCreateImageView(gpu.device, &view, nullptr, &picture.views[plane]) != VK_SUCCESS)
            return discard("vv_pictures: Vulkan cannot view the decoder's pictures' planes");
    }
    pictureCache.push_back(picture);
    return (int)pictureCache.size() - 1;
}

int PictureImport::set(Slot &slot, int w, int h, int bpc, HANDLE reference, uint32_t referenceW, uint32_t referenceH,
                       int referenceX, int referenceY, HANDLE distorted, uint32_t distortedW, uint32_t distortedH,
                       int distortedX, int distortedY)
{
    auto inside = [&](uint32_t textureW, uint32_t textureH, int x, int y) {
        return x >= 0 && y >= 0 && (uint64_t)x + w <= textureW && (uint64_t)y + h <= textureH;
    };
    if (!inside(referenceW, referenceH, referenceX, referenceY) || !inside(distortedW, distortedH, distortedX, distortedY))
        return fail(-3, "vv_pictures: a picture is not inside its texture");
    const int ref = import_picture(reference, referenceW, referenceH, bpc);
    if (ref < 0)
        return ref;
    const int dis = import_picture(distorted, distortedW, distortedH, bpc);
    if (dis < 0)
        return dis;
    // The previous picture is the last committed frame's reference (commit
    // records it): given twice for one frame, or for a frame never
    // committed, this leaves the motion's previous as it was.
    slot.pictureRef = ref;
    slot.pictureDis = dis;
    slot.picturePrev = lastPicture >= 0 ? lastPicture : ref;  // (the first frame's motion is not run)
    const uint32_t places[6] = { lastPicture >= 0 ? lastPlace[0] : (uint32_t)referenceX,
                                 lastPicture >= 0 ? lastPlace[1] : (uint32_t)referenceY,
                                 (uint32_t)referenceX, (uint32_t)referenceY, (uint32_t)distortedX, (uint32_t)distortedY };
    memcpy(slot.places, places, sizeof places);
    return 0;
}

void PictureImport::descriptors(VkDescriptorSet set, const Pass &pass, const Slot &slot) const
{
    const DeviceApi &vk = gpu.vk;
    VkDescriptorImageInfo infos[2];
    VkWriteDescriptorSet writes[2];
    uint32_t count = 0;
    auto add = [&](uint32_t binding, int picture, int plane) {
        infos[count] = { VK_NULL_HANDLE, pictureCache[(size_t)picture].views[plane], VK_IMAGE_LAYOUT_GENERAL };
        writes[count] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        writes[count].dstSet = set;
        writes[count].dstBinding = binding;
        writes[count].descriptorCount = 1;
        writes[count].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        writes[count].pImageInfo = &infos[count];
        ++count;
    };
    switch (pass.pictureRole) {
    case kPictureMotion: add(0, slot.pictureRef, 0); add(1, slot.picturePrev, 0); break;
    case kPictureAdm: add(0, slot.pictureRef, 0); add(1, slot.pictureDis, 0); break;
    case kPictureCambi: add(0, slot.pictureDis, 0); break;
    case kPictureSpeed: add(0, slot.pictureRef, 1); add(4, slot.pictureDis, 1); break;
    default: break;
    }
    vk.vkUpdateDescriptorSets(gpu.device, count, writes, 0, nullptr);
}

void PictureImport::barriers(VkCommandBuffer cb, const Slot &slot, bool acquire) const
{
    const DeviceApi &vk = gpu.vk;
    VkImageMemoryBarrier barriers[3];
    uint32_t count = 0;
    for (int picture : { slot.pictureRef, slot.pictureDis, slot.picturePrev }) {
        bool seen = picture < 0;
        for (uint32_t i = 0; i < count && !seen; ++i)
            seen = barriers[i].image == pictureCache[(size_t)picture].image;
        if (seen)
            continue;
        VkImageMemoryBarrier &b = barriers[count++];
        b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
        b.srcAccessMask = acquire ? 0 : VK_ACCESS_SHADER_READ_BIT;
        b.dstAccessMask = acquire ? VK_ACCESS_SHADER_READ_BIT : 0;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = acquire ? VK_QUEUE_FAMILY_EXTERNAL : gpu.queueFamily;
        b.dstQueueFamilyIndex = acquire ? gpu.queueFamily : VK_QUEUE_FAMILY_EXTERNAL;
        b.image = pictureCache[(size_t)picture].image;
        b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    }
    if (count)
        vk.vkCmdPipelineBarrier(cb, acquire ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : kCompute,
                                acquire ? kCompute : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr,
                                count, barriers);
}

} // namespace vv
