#pragma once
// GITimer: GPU time per Stage of the ssrc_gi pass.
//
// One VK_QUERY_TYPE_TIMESTAMP pool per frame in flight with 2 x (kGIStageCount + 1) queries:
// queries 2k / 2k + 1 bracket segment k, where segment k < kGIStageCount is Stage k and segment
// kTotalSegment is the whole GI frame (first to last GI command, frame-begin barrier to the
// readback copies).
//
//   recordCommand()  recordFrameBegin: vkCmdResetQueryPool of the currentFrame pool, GI begin
//                    recordStageBegin / recordStageEnd around every Stage, also around empty or
//                    switched-off ones, so every query of the pool is written in every GI frame
//                    recordFrameEnd: GI end; the pool is read when currentFrame comes round again
//   update()         readResults(currentFrame), after the fence of currentFrame was waited:
//                    vkGetQueryPoolResults without WAIT, no extra synchronization. Only a pool
//                    whose last use recorded a complete frame is read, so a never-written pool or
//                    the pool of a frame in which the pass was disabled is not.
//
// Begin timestamps use TOP_OF_PIPE (a stage before COMPUTE_SHADER), end timestamps ALL_COMMANDS.
// Only the low timestampValidBits bits of the graphics queue family (the queue GI is recorded
// for) are valid: both ticks are masked, the difference is taken modulo 2^timestampValidBits and
// scaled by VkPhysicalDeviceLimits::timestampPeriod (ns per tick).
//
// timestampValidBits == 0 disables the timer. No pools are created, every record / read
// call is a no-op and the panel shows "not supported"; rendering is unaffected. The constructor
// logs timestampComputeAndGraphics, timestampValidBits and timestampPeriod.
//
// A segment covers what is recorded between its two timestamps: GIHashGridStage's tile clear
// and filter commands, recorded by GIProbeStage inside Stage 3's sequence, count as Stage 3 time
// (SSRCGIPass notes it under the table).
//
// The GPU self-tests submit their own command buffers and do not use the timer.
#include "device.h"
#include "gi_config.h"

#include <array>
#include <cstdint>

class GITimer
{
public:
    // One pool per frame in flight: main.cpp MAX_FRAMES_IN_FLIGHT, which GI requires to be 2.
    static constexpr uint32_t kFramesInFlight = 2;
    // Stage 0..6 plus the whole GI frame.
    static constexpr uint32_t kSegmentCount = kGIStageCount + 1;
    static constexpr uint32_t kTotalSegment = kGIStageCount;
    static constexpr uint32_t kQueryCount = 2 * kSegmentCount;
    // Frames averaged in the panel (the panel reports the mean of several frames).
    static constexpr uint32_t kAverageWindow = 64;

    // Queries the timestamp support of the graphics queue family, logs it and, if supported,
    // creates and resets the pools (one single-time submission).
    explicit GITimer(Device &_device);
    ~GITimer();

    GITimer(const GITimer &) = delete;
    GITimer &operator=(const GITimer &) = delete;

    // timestampValidBits > 0 on the graphics queue family.
    bool isSupported() const { return timestampValidBits > 0; }

    // ---- Recording (SSRCGIPass::recordCommand), in this order once per GI frame ----
    // Resets the pool of currentFrame (outside any render pass) and writes the GI begin timestamp.
    void recordFrameBegin(VkCommandBuffer cmd, uint32_t currentFrame);
    void recordStageBegin(VkCommandBuffer cmd, GIStage stage);
    void recordStageEnd(VkCommandBuffer cmd, GIStage stage);
    // Writes the GI end timestamp. Every query of the pool must have been written since
    // recordFrameBegin; the pool is then read by the next readResults(currentFrame).
    void recordFrameEnd(VkCommandBuffer cmd);

    // ---- Readback (SSRCGIPass::update), after the fence of currentFrame was waited ----
    // Reads the pool of currentFrame if its last use recorded a complete frame. Returns true when
    // a new set of segment times was stored.
    bool readResults(uint32_t currentFrame);

    // ---- Results in milliseconds (valid once hasResults()) ----
    bool hasResults() const { return windowCount > 0; }
    // segment < kSegmentCount: Stage k, or kTotalSegment for the whole GI frame.
    double lastMs(uint32_t segment) const { return last[segment]; }
    double averageMs(uint32_t segment) const;
    // Sum of the Stage 0..6 segments: the GI total GPU time.
    double lastStageSumMs() const;
    double averageStageSumMs() const;
    void resetAverage();

    // Root panel section: per-Stage times, the Stage 0..6 sum and the whole GI frame, last frame
    // and mean of the window; "not supported" when disabled. stageActive marks the Stages
    // that record their kernels (an inactive Stage only measures its empty bracket).
    void drawUI(const std::array<bool, kGIStageCount> &stageActive);
    // One line of the root panel summary: the whole GI frame and the Stage 0..6 sum,
    // last frame and mean of the window, or why there is nothing to show.
    void drawSummaryUI() const;

private:
    static constexpr uint32_t kNotRecording = ~0u;
    static constexpr uint32_t kAllQueriesMask = (1u << kQueryCount) - 1u;
    static_assert(kQueryCount < 32, "query bookkeeping uses a 32-bit mask");

    void writeTimestamp(VkCommandBuffer cmd, VkPipelineStageFlags2 stage, uint32_t query);

    Device &device;

    VkBool32 timestampComputeAndGraphics{VK_FALSE};
    uint32_t queueFamilyIndex{0};
    uint32_t timestampValidBits{0};
    double timestampPeriodNs{0.0};
    uint64_t tickMask{0};

    std::array<VkQueryPool, kFramesInFlight> pools{};
    // pending[f]: the last frame that used pools[f] wrote every query; not read yet.
    std::array<bool, kFramesInFlight> pending{};
    uint32_t recordingFrame{kNotRecording};
    uint32_t writtenQueries{0}; // bit q: query q written since recordFrameBegin

    std::array<double, kSegmentCount> last{};
    std::array<std::array<double, kSegmentCount>, kAverageWindow> window{};
    uint32_t windowNext{0};
    uint32_t windowCount{0};
    uint64_t readbackCount{0};  // complete readbacks since construction
    uint64_t notReadyCount{0};  // pending pools that were not available (should stay 0)
};
