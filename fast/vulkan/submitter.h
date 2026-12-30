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

// Synchronizes frame submission with an imported decoder timeline semaphore (`vv_import_timeline`,
// stored in `VulkanDevice::timelines`). Decoder GPU copies signal the semaphore, and each frame
// submits once its target value (`vv_commit_after`) is reached, avoiding caller-side stalls.
//
// `vv_import_timeline` starts a background submit thread that sleeps on the CPU until each
// committed frame's semaphore value is signaled, then submits it in order. Waiting on the CPU
// instead of a cross-device GPU semaphore wait avoids NVIDIA driver (616.92, RTX 5090) spinning
// a polling thread per waiting device (1080p VMAF+NEG+v1 1 min: 18.5 s CPU with GPU wait vs.
// 13.3 s with CPU wait, identical wall time).
class Submitter {
public:
    explicit Submitter(VulkanDevice &gpu) : gpu(gpu) {}
    ~Submitter();  // Destroys the semaphore after stop() has joined the submit thread.
    Submitter(const Submitter &) = delete;
    Submitter &operator=(const Submitter &) = delete;

    bool imported() const { return copied != VK_NULL_HANDLE; }
    bool running() const { return thread.joinable(); }
    // Imports the decoder's timeline semaphore and starts the submit thread for `slots`
    // (which must remain fixed in address and size while running).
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
