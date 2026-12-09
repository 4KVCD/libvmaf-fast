// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// Submitting the frames: at once, or on the submit thread (vv_import_timeline).
#include "submitter.h"

#include <chrono>

namespace vv {

Submitter::~Submitter()
{
    if (thread.joinable())  // (stop() ends it in ~vv_context's body, while the slots live)
        stop();
    if (copied)
        gpu.destroySemaphore(gpu.device, copied, nullptr);
}

int Submitter::import_timeline(void *handle, std::vector<Slot> &frameSlots)
{
    if (copied)
        return fail(-3, "a timeline semaphore is already imported");
    VkSemaphoreTypeCreateInfo type = { VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo info = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    info.pNext = &type;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    if (gpu.createSemaphore(gpu.device, &info, nullptr, &semaphore) != VK_SUCCESS)
        return fail(-1, "vkCreateSemaphore failed");
    VkImportSemaphoreWin32HandleInfoKHR import = { VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR };
    import.semaphore = semaphore;
    import.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    import.handle = handle;
    if (gpu.importSemaphore(gpu.device, &import) != VK_SUCCESS) {
        gpu.destroySemaphore(gpu.device, semaphore, nullptr);
        return fail(-4, "Vulkan cannot take the decoder's timeline semaphore");
    }
    copied = semaphore;
    slots = &frameSlots;
    queued.assign(frameSlots.size(), 0);
    try {
        thread = std::thread(&Submitter::run, this);
    } catch (const std::system_error &) {
        copied = VK_NULL_HANDLE;
        gpu.destroySemaphore(gpu.device, semaphore, nullptr);
        return fail(-1, "the submit thread could not start");
    }
    return 0;
}

// A committed frame's work, its fence signalled at the end. After the
// decoder's copies of it (`after`, 0: none): on the submit thread the value
// is reached already, but the wait stays in the submission as the copies'
// memory dependency between the two devices. Reached, it costs little:
// NVIDIA's polling thread of the device then ran 0.8-1.2 G cycles a 1080p
// minute, 9-10 G while the value was still to come.
VkResult Submitter::submit_now(Slot &slot, uint64_t after)
{
    return gpu.submit(slot.commands, slot.fence, copied && after ? copied : VK_NULL_HANDLE, after);
}

int Submitter::submit(std::vector<Slot> &frameSlots, size_t index)
{
    const uint64_t after = copiedValue;  // the decoder's copies of the frame into its slot (vv_commit_after)
    copiedValue = 0;
    if (thread.joinable()) {  // submitted by the submit thread once they are done, in order
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!error.empty())
                return fail(-5, error);
            queued[index] = 1;
            submissions.push_back({ index, after });
        }
        work.notify_one();
        return 0;
    }
    const VkResult result = submit_now(frameSlots[index], after);
    return result == VK_SUCCESS ? 0 : fail(-5, "vkQueueSubmit failed (" + std::to_string(result) + ")");
}

int Submitter::wait_submitted(size_t index)
{
    std::unique_lock<std::mutex> lock(mutex);
    const bool submitted = done.wait_for(lock, std::chrono::seconds(60), [&] {
        return !queued[index] || !error.empty();
    });
    if (!error.empty())
        return fail(-5, error);
    if (!submitted)
        return fail(-5, "the decoder did not copy a frame in 60 seconds");
    return 0;
}

std::vector<size_t> Submitter::stop()
{
    std::vector<size_t> dropped;
    if (!thread.joinable())
        return dropped;
    {
        std::lock_guard<std::mutex> lock(mutex);
        stopping = true;
    }
    work.notify_all();
    thread.join();  // a wait for the decoder ends within its 100 ms
    for (const Submission &submission : submissions) {
        dropped.push_back(submission.slot);
        queued[submission.slot] = 0;
    }
    submissions.clear();
    return dropped;
}

// The submit thread (vv_import_timeline): the committed frames in order, each
// once the decoder's copies of it are done. After a failure it submits no
// more; the caller's next call reports it.
void Submitter::run()
{
    std::unique_lock<std::mutex> lock(mutex);
    for (;;) {
        work.wait(lock, [&] { return stopping || (!submissions.empty() && error.empty()); });
        if (stopping)
            return;
        const Submission next = submissions.front();
        lock.unlock();
        std::string failure;
        if (next.after) {
            // Asleep until the decoder's copies are done, waking every 100 ms
            // to see a stop (a run that ends before the decoder copied a frame
            // it was given).
            VkSemaphoreWaitInfo wait = { VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
            wait.semaphoreCount = 1;
            wait.pSemaphores = &copied;
            wait.pValues = &next.after;
            VkResult result;
            while ((result = gpu.waitSemaphores(gpu.device, &wait, 100ull * 1000 * 1000)) == VK_TIMEOUT) {
                lock.lock();
                const bool stop = stopping;
                lock.unlock();
                if (stop)
                    return;
            }
            if (result != VK_SUCCESS)
                failure = "waiting for the decoder's copies failed (" + std::to_string(result) + ")";
        }
        if (failure.empty()) {
            const VkResult result = submit_now((*slots)[next.slot], next.after);
            if (result != VK_SUCCESS)
                failure = "vkQueueSubmit failed (" + std::to_string(result) + ")";
        }
        lock.lock();
        if (failure.empty()) {
            submissions.pop_front();
            queued[next.slot] = 0;
        } else {
            error = failure;  // the frame stays queued: never submitted
        }
        done.notify_all();
    }
}

} // namespace vv
