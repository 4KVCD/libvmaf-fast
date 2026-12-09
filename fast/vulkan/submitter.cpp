// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// Submitting the frames: at once, or on the submit thread (vv_import_timeline).
#include "context.h"

// A committed frame's work, its fence signalled at the end. After the
// decoder's copies of it (`after`, 0: none): on the submit thread the value
// is reached already, but the wait stays in the submission as the copies'
// memory dependency between the two devices. Reached, it costs little:
// NVIDIA's polling thread of the device then ran 0.8-1.2 G cycles a 1080p
// minute, 9-10 G while the value was still to come.
VkResult vv_context::submit_frame(Slot &slot, uint64_t after)
{
    return gpu.submit(slot.commands, slot.fence, copied && after ? copied : VK_NULL_HANDLE, after);
}

// The submit thread (vv_import_timeline): the committed frames in order, each
// once the decoder's copies of it are done. After a failure it submits no
// more; the caller's next call reports it.
void vv_context::submit_thread()
{
    std::unique_lock<std::mutex> lock(submitMutex);
    for (;;) {
        submitWork.wait(lock, [&] { return submitStop || (!submissions.empty() && submitError.empty()); });
        if (submitStop)
            return;
        const Submission next = submissions.front();
        lock.unlock();
        std::string error;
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
                const bool stop = submitStop;
                lock.unlock();
                if (stop)
                    return;
            }
            if (result != VK_SUCCESS)
                error = "waiting for the decoder's copies failed (" + std::to_string(result) + ")";
        }
        if (error.empty()) {
            const VkResult result = submit_frame(slots[next.slot], next.after);
            if (result != VK_SUCCESS)
                error = "vkQueueSubmit failed (" + std::to_string(result) + ")";
        }
        lock.lock();
        if (error.empty()) {
            submissions.pop_front();
            slots[next.slot].queued = false;
        } else {
            submitError = error;  // the frame stays queued: never submitted
        }
        submitDone.notify_all();
    }
}
