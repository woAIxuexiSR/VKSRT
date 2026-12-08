#pragma once
// GIStabilityMonitor: frame-to-frame stability and convergence of the composed image (flicker
// and denoiser switch checks). Owned by SSRCGIPass; it never writes anything a
// GI kernel or a downstream pass reads, so it does not change the rendered image.
//
// GPU part, recorded by SSRCGIPass at the end of every GI frame:
//   GIMeanLuminance (gi_debug.slang, Flat1D 256 x 1, full subgroups):
//        ceil(W / 16) x ceil(H / 16) groups, one per 16 x 16 tile; each writes the sum of
//        rgbAverage(radiance.rgb) over its on-film pixels to mean_luminance_partial_sums[tile]
//        (one float per tile, no atomics). Recorded after Stage 6 (whose CC follows
//        FinalComposition) and the debug module, outside every Stage's GITimer bracket (only the
//        "Whole GI frame" row covers it). No barrier after it: the readback starts with CT.
//   readback (after the counter copy) vkCmdCopyBuffer mean_luminance_partial_sums ->
//        GIResources::luminanceReadbackBuffer(currentFrame); the readback's hostRead follows.
//
// CPU part. When the readback of a frame is available, its partial sums are added in index order
// in double precision and divided by W x H:
//   L(n)   mean luminance of the whole radiance image of GI frame n, Luminance = equal-weight RGB
//          average of math_utils.slang rgbAverage() (the luminance of every GI kernel).
//   static frame n is recorded with valid history (not a history reset frame), its MainCamera.View and
//          MainCamera.Projection (GIUniformBlock, as uploaded) are bitwise equal to those of GI
//          frame n - 1, frame n - 1 was the previous recorded frame, and no panel change that
//          alters the image (markSceneChanged) happened between the two.
//   S(n)   static frames: the number of consecutive static frames ending at n (0 if n is not
//          static). The scene itself is static in VKSRT, so the camera, the history and the panel
//          switches are what can change the picture.
//   r(n)   relative change |L(n) - L(n - 1)| / max(|L(n)|, |L(n - 1)|) (0 when both are 0, +inf
//          when either is not finite), defined when frame n - 1 was measured too (in particular
//          for every static frame). r <= 1 for non-negative means.
//   W(n)   window: r of the last min(kGIStabilityWindowFrames, S(n)) static frames.
//   converged(n)  S(n) > convergence_frames and max W(n) < convergence_luminance_threshold.
//          Frames with S(n) <= convergence_frames are not judged (convergence is only expected
//          after more than convergence_frames static frames).
//
// Readback timing (as the counters): online the monitor reads frame n's buffer in update()
// of the frame that next uses the same currentFrame (its fence has been waited), so the panel
// lags 2 frames. Offline, Application::drawOffline waits for each frame's fence before calling
// endFrame(), so SSRCGIPass consumes the readback in endFrame() and every frame, the last one
// (the saved image) included, gets its sample right away.
//
// Offline log (for a 1000-frame flicker check or a denoiser on / off comparison): one
// stdout line per GI frame, preceded by a newline so that it never shares a line with
// drawOffline's "\rRendering: ..." progress text, in CSV after a fixed prefix:
//   SSRC_GI: stability: frame,static_frames,mean_luminance,relative_change,window_max_relative_change,converged
//   SSRC_GI: stability: 0,0,0.123456789,nan,nan,0
// (the header row once, before the first frame). "nan": not defined (no previous measurement,
// or an empty window); "inf": a non-finite mean. Extract with
//   Select-String '^SSRC_GI: stability: ' <log> | % { $_.Line.Substring(20) }
// The mean_luminance of the last row is the mean of the saved image (same frame).
// Offline warm-up frames (SSRCGIPass::runOfflineWarmup) come before the offline frames and
// are measured the same way (a static run continues from them into the offline frames), but
// their rows use the prefix "SSRC_GI: stability (warm-up): ", so the extraction above returns
// the header and one row per offline frame (`--offline N`: N rows, the first with frame =
// offline_warmup_frames). Extract the warm-up rows with
//   Select-String '^SSRC_GI: stability \(warm-up\): ' <log> | % { $_.Line.Substring(30) }
#include "gi_stage_base.h"
#include "gi_uniforms.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>

class GIResources;

// Static frames the convergence check looks back over (W(n) above).
inline constexpr uint32_t kGIStabilityWindowFrames = 16;

// convergence_luminance_threshold (JSON validation): finite and in (0, 1). The relative change is
// <= 1, so 1 or more would accept every frame.
inline bool giIsValidConvergenceLuminanceThreshold(float threshold)
{
    return std::isfinite(threshold) && threshold > 0.0f && threshold < 1.0f;
}
// Range of the ImGui slider, a subset of the valid one (the panel cannot produce invalid
// values).
inline constexpr float kGIConvergenceLuminanceThresholdSliderMin = 1e-6f;
inline constexpr float kGIConvergenceLuminanceThresholdSliderMax = 0.999f;

// r(n) above: |current - previous| / max(|current|, |previous|); 0 when both are 0, +inf when
// either is not finite.
inline double giRelativeLuminanceChange(double previous, double current)
{
    if (!std::isfinite(previous) || !std::isfinite(current))
        return std::numeric_limits<double>::infinity();
    const double scale = std::max(std::fabs(previous), std::fabs(current));
    if (scale == 0.0)
        return 0.0;
    return std::fabs(current - previous) / scale;
}

// One measured GI frame.
struct GIStabilitySample
{
    uint32_t frameIndex{0};    // GI frame (UB.FrameIndex)
    double meanLuminance{0.0}; // L(n)
    bool hasRelativeChange{false};
    double relativeChange{0.0}; // r(n), valid if hasRelativeChange
    uint32_t staticFrames{0};   // S(n)
    uint32_t windowFrames{0};   // entries of W(n)
    double windowMaxRelativeChange{0.0}; // max W(n), valid if windowFrames > 0
    bool judged{false};    // S(n) > convergence_frames
    bool converged{false}; // judged and max W(n) < convergence_luminance_threshold
    // First converged frame of the current static run (valid if hasFirstConvergedFrame).
    bool hasFirstConvergedFrame{false};
    uint32_t firstConvergedFrame{0};
};

// CPU state of the definitions above, independent of Vulkan. Samples must be added in GI frame
// order.
class GIStabilityTracker
{
public:
    GIStabilitySample add(uint32_t frameIndex, bool cameraStatic, double meanLuminance, uint32_t convergenceFrames,
                          float threshold);

private:
    bool hasPrevious{false};
    uint32_t previousFrameIndex{0};
    double previousMean{0.0};
    uint32_t staticFrames{0};
    // Ring of the last kGIStabilityWindowFrames r values of the current static run.
    std::array<double, kGIStabilityWindowFrames> window{};
    uint32_t windowCount{0};
    uint32_t windowNext{0};
    bool hasFirstConvergedFrame{false};
    uint32_t firstConvergedFrame{0};
};

class GIStabilityMonitor : public GIStageBase
{
public:
    GIStabilityMonitor(Device &_device, GIResources &_resources, const GIConfig &_config, const GIBarriers &_barriers);
    ~GIStabilityMonitor() override;

    // GIMeanLuminance pipeline.
    void init() override;
    // GIMeanLuminance over radiance -> mean_luminance_partial_sums. Records no barrier.
    void record(VkCommandBuffer cmd, uint32_t currentFrame) override;
    // Readback, between its CT and hostRead: copies mean_luminance_partial_sums into
    // luminanceReadbackBuffer(currentFrame) and remembers the frame (index, static or not) for
    // consumeReadback. camera is the frame's UB.MainCamera, historyValid false for a history
    // reset frame.
    void recordReadback(VkCommandBuffer cmd, uint32_t currentFrame, uint32_t frameIndex,
                        const GICameraDescription &camera, bool historyValid);
    // Something other than the camera changed the image (a panel switch, sky radiance, a hash
    // grid reset): the next recorded frame is not static.
    void markSceneChanged() { sceneChanged = true; }
    // Adds the sample of the frame that last wrote luminanceReadbackBuffer(currentFrame), if
    // it has not been consumed yet. Call only after that frame's fence has been waited (online:
    // update(); offline: endFrame()). Prints the log line while logging is enabled.
    void consumeReadback(uint32_t currentFrame);
    // Per-frame stdout log (offline mode).
    void setLogEnabled(bool e) { logEnabled = e; }
    // Samples consumed while set belong to offline warm-up frames: their log lines use the
    // prefix "SSRC_GI: stability (warm-up): ". They are measured like any other frame.
    void setLogWarmup(bool w) { logWarmup = w; }

    // Root panel lines: latest sample and the convergence verdict.
    void drawSummaryUI() const;
    // "Stability monitor" section: the convergence_luminance_threshold slider (through panel),
    // convergence_frames (read-only), definitions, window and the relative change history plot.
    void drawUI(GIPanelContext &panel) override;

    bool hasSample() const { return sampleCount > 0; }
    const GIStabilitySample &latestSample() const { return latest; }

private:
    struct PendingReadback
    {
        bool pending{false};
        uint32_t frameIndex{0};
        bool cameraStatic{false};
        uint32_t tileCount{0};  // partial sums written
        uint64_t pixelCount{0}; // W x H
    };

    void logSample(const GIStabilitySample &s);

    std::unique_ptr<ComputePipeline> meanLuminancePipeline;

    // Static frame detection at record time.
    bool hasLastRecorded{false};
    uint32_t lastRecordedFrameIndex{0};
    glm::mat4 lastView{1.0f};
    glm::mat4 lastProjection{1.0f};
    bool sceneChanged{false};

    std::array<PendingReadback, 2> pendingReadbacks{};
    GIStabilityTracker tracker;
    GIStabilitySample latest{};
    uint64_t sampleCount{0};

    // r of the last kHistoryLength samples for the panel plot (non-finite and undefined as 1).
    static constexpr uint32_t kHistoryLength = 256;
    std::array<float, kHistoryLength> relativeChangeHistory{};
    uint32_t historyNext{0};
    uint32_t historyCount{0};

    bool logEnabled{false};
    bool logWarmup{false};
    bool logHeaderPrinted{false};
};
