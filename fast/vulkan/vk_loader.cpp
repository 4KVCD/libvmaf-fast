// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// Vulkan's loader (vk_loader.h).
#include "vk_loader.h"

namespace vv {

thread_local std::string g_error;

// The bytes of buffers meant for a GPU's own memory that went in other memory, that being full (create_buffer's last
// choice), in every context of the process (vv_memory).
std::atomic<uint64_t> g_spilled{0};

int fail(int code, const std::string &message)
{
    g_error = message;
    return code;
}

// One instance per process, made on first use and kept: vulkan-1.dll is
// loaded by the first call, never inside DllMain. Made once whichever
// threads ask first; why there is none is told to every caller, on its own
// thread, not only to the first.
InstanceApi *instance_api()
{
    static InstanceApi api;
    static std::string why;
    static std::once_flag once;
    std::call_once(once, [] {
        api.library = LoadLibraryW(L"vulkan-1.dll");
        if (!api.library) {
            why = "vulkan-1.dll was not found (no Vulkan driver)";
            return;
        }
        api.vkGetInstanceProcAddr =
            (PFN_vkGetInstanceProcAddr)GetProcAddress(api.library, "vkGetInstanceProcAddr");
        auto create = api.vkGetInstanceProcAddr
            ? (PFN_vkCreateInstance)api.vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance") : nullptr;
        if (!create) {
            why = "vulkan-1.dll has no vkCreateInstance";
            return;
        }
        VkApplicationInfo application = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
        application.pApplicationName = "libvmaf-fast";
        application.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo info = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
        info.pApplicationInfo = &application;
        VkInstance instance;
        VkResult result = create(&info, nullptr, &instance);
        if (result != VK_SUCCESS) {
            why = "vkCreateInstance failed (" + std::to_string(result) + ")";
            return;
        }
#define X(name) api.name = (PFN_##name)api.vkGetInstanceProcAddr(instance, #name);
        VK_INSTANCE_FUNCTIONS(X)
#undef X
        api.instance = instance;
    });
    if (!api.instance) {
        g_error = why;
        return nullptr;
    }
    return &api;
}

std::vector<VkPhysicalDevice> physical_devices(InstanceApi *api)
{
    uint32_t count = 0;
    api->vkEnumeratePhysicalDevices(api->instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    if (count)
        api->vkEnumeratePhysicalDevices(api->instance, &count, devices.data());
    devices.resize(count);
    return devices;
}

} // namespace vv
