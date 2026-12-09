// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// Submitting the committed frames: at once, or on the submit thread after a
// decoder's copies (vv_import_timeline).
#pragma once

#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "frame_slots.h"

namespace vv {

// A decoder's timeline semaphore (vv_import_timeline, where the device takes
// them: VulkanDevice::timelines): its GPU copies into the slots signal it,
// and a frame is submitted once the value of its own (vv_commit_after) is
// reached, so that neither the decoder nor the caller waits for the copies.
//
// The submit thread, started by vv_import_timeline: it takes every committed
// frame in order, waits on the CPU (asleep) until the decoder's copies of it
// are done, then submits it. Not a submission that waits on the GPU: NVIDIA's
// driver (616.92, RTX 5090) services a GPU wait on a semaphore of another
// device with a thread of its own that polls the clock, one per waiting
// device (1080p VMAF, NEG and v1 of a minute: the run's CPU time 18.5 s with
// the GPU waiting, 13.3 s waited here, same wall time).
class Submitter {
public:
    explicit Submitter(VulkanDevice &gpu) : gpu(gpu) {}
    ~Submitter();  // the semaphore destroyed (the thread stopped by then: stop())
    Submitter(const Submitter &) = delete;
    Submitter &operator=(const Submitter &) = delete;

    bool imported() const { return copied != VK_NULL_HANDLE; }
    bool running() const { return thread.joinable(); }
    // The decoder's semaphore imported and the thread started, for `slots`
    // (which neither move nor change in number while it runs).
    int import_timeline(void *handle, std::vector<Slot> &slots);
    void commit_after(uint64_t value) { copiedValue = value; }
    // A committed frame's command buffer (slot `index`): queued for the
    // thread while it runs, else submitted now.
    int submit(std::vector<Slot> &slots, size_t index);
    // Until the thread has submitted slot `index`'s frame (its fence signals
    // only then): at most 60 s.
    int wait_submitted(size_t index);
    // The thread stopped; returns the slots of the frames it never submitted
    // (a run stopped early).
    std::vector<size_t> stop();

private:
    struct Submission {
        size_t slot;
        uint64_t after;  // the timeline value to wait for, 0: none
    };
    void run();
    VkResult submit_now(Slot &slot, uint64_t after);

    VulkanDevice &gpu;
    VkSemaphore copied = VK_NULL_HANDLE;
    uint64_t copiedValue = 0;  // the next commit's, 0: none
    std::vector<Slot> *slots = nullptr;
    std::thread thread;
    std::mutex mutex;  // the members below
    std::condition_variable work, done;
    std::deque<Submission> submissions;
    std::vector<char> queued;  // per slot: committed, not yet submitted (its fence cannot signal before)
    bool stopping = false;
    std::string error;  // the thread's failure, reported on the caller's thread
};

} // namespace vv
