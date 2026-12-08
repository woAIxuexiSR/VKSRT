#include "gi_stability_monitor.h"

#include "gi_cpu_ref.h"
#include "gi_panel.h"
#include "gi_resources.h"
#include "imgui.h"

#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>

// =============================================================================================
// GIStabilityTracker
// =============================================================================================
GIStabilitySample GIStabilityTracker::add(uint32_t frameIndex, bool cameraStatic, double meanLuminance,
                                          uint32_t convergenceFrames, float threshold)
{
    GIStabilitySample s;
    s.frameIndex = frameIndex;
    s.meanLuminance = meanLuminance;

    // r(n) needs the measurement of frame n - 1.
    const bool consecutive = hasPrevious && frameIndex == previousFrameIndex + 1u;
    s.hasRelativeChange = consecutive;
    s.relativeChange = consecutive ? giRelativeLuminanceChange(previousMean, meanLuminance) : 0.0;

    if (cameraStatic && consecutive)
    {
        ++staticFrames;
        window[windowNext] = s.relativeChange;
        windowNext = (windowNext + 1u) % kGIStabilityWindowFrames;
        windowCount = std::min(windowCount + 1u, kGIStabilityWindowFrames);
    }
    else
    {
        // A new static run starts with the next static frame.
        staticFrames = 0;
        windowCount = 0;
        windowNext = 0;
        hasFirstConvergedFrame = false;
    }

    s.staticFrames = staticFrames;
    s.windowFrames = windowCount;
    double windowMax = 0.0;
    for (uint32_t i = 0; i < windowCount; ++i)
        windowMax = std::max(windowMax, window[i]); // +inf for a non-finite mean
    s.windowMaxRelativeChange = windowMax;
    s.judged = staticFrames > convergenceFrames;
    s.converged = s.judged && windowCount > 0 && windowMax < static_cast<double>(threshold);
    if (s.converged && !hasFirstConvergedFrame)
    {
        hasFirstConvergedFrame = true;
        firstConvergedFrame = frameIndex;
    }
    s.hasFirstConvergedFrame = hasFirstConvergedFrame;
    s.firstConvergedFrame = firstConvergedFrame;

    hasPrevious = true;
    previousFrameIndex = frameIndex;
    previousMean = meanLuminance;
    return s;
}

// =============================================================================================
// GIStabilityMonitor
// =============================================================================================
GIStabilityMonitor::GIStabilityMonitor(Device &_device, GIResources &_resources, const GIConfig &_config,
                                       const GIBarriers &_barriers)
    : GIStageBase(_device, _resources, _config, _barriers)
{
}

GIStabilityMonitor::~GIStabilityMonitor() = default;

void GIStabilityMonitor::init()
{
    meanLuminancePipeline = createPipeline(GIKernel::MEAN_LUMINANCE);
}

void GIStabilityMonitor::record(VkCommandBuffer cmd, uint32_t currentFrame)
{
    (void)currentFrame;
    // GIMeanLuminance: one 256-thread group per 16 x 16 tile; arg0 = groups in X, the partial sum
    // row stride. FinalComposition's radiance write is ordered before this read by the CC after
    // it; in a frame without Stage 6, radiance was last written by an earlier frame (frame-begin
    // barrier) or by the history reset clear (its TC).
    const VkExtent2D extent = resources.getExtent();
    GIPushConstants pc{};
    pc.arg0 = giDivRoundUp(extent.width, TILE_SIZE);
    meanLuminancePipeline->bindPipeline(cmd);
    meanLuminancePipeline->pushConstants(cmd, &pc);
    barriers.dispatch(cmd, giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE));
    // No barrier: the readback's CT orders this write before recordReadback's copy.
}

void GIStabilityMonitor::recordReadback(VkCommandBuffer cmd, uint32_t currentFrame, uint32_t frameIndex,
                                        const GICameraDescription &camera, bool historyValid)
{
    StorageBufferResource &partialSums = resources.buffer(GIBuf::MEAN_LUMINANCE_PARTIAL_SUMS);
    GIReadbackBuffer &readback = resources.luminanceReadbackBuffer(currentFrame);
    const VkDeviceSize bytes = std::min(partialSums.getSize(), readback.getSize());
    barriers.copyBuffer(cmd, partialSums.getBuffer(), readback.getBuffer(), bytes);

    // Static frame: valid history, the previous recorded frame is frame n - 1, bitwise equal
    // View and Projection, and no image-changing panel switch in between.
    const bool consecutive = hasLastRecorded && frameIndex == lastRecordedFrameIndex + 1u;
    const bool sameCamera = hasLastRecorded &&
                            std::memcmp(&camera.view, &lastView, sizeof(glm::mat4)) == 0 &&
                            std::memcmp(&camera.projection, &lastProjection, sizeof(glm::mat4)) == 0;
    const bool cameraStatic = historyValid && consecutive && sameCamera && !sceneChanged;
    hasLastRecorded = true;
    lastRecordedFrameIndex = frameIndex;
    lastView = camera.view;
    lastProjection = camera.projection;
    sceneChanged = false;

    const VkExtent2D extent = resources.getExtent();
    PendingReadback &p = pendingReadbacks[currentFrame];
    p.pending = true;
    p.frameIndex = frameIndex;
    p.cameraStatic = cameraStatic;
    p.tileCount = static_cast<uint32_t>(bytes / sizeof(float));
    p.pixelCount = uint64_t(extent.width) * extent.height;
}

void GIStabilityMonitor::consumeReadback(uint32_t currentFrame)
{
    if (currentFrame > 1)
        return;
    PendingReadback &p = pendingReadbacks[currentFrame];
    if (!p.pending)
        return;
    p.pending = false;

    // L(n): partial sums in index order, in double precision, over W x H.
    const GIReadbackBuffer &readback = resources.luminanceReadbackBuffer(currentFrame);
    const uint32_t count =
        std::min(p.tileCount, static_cast<uint32_t>(readback.getSize() / sizeof(float)));
    const float *partialSums = static_cast<const float *>(readback.data());
    double sum = 0.0;
    for (uint32_t i = 0; i < count; ++i)
        sum += static_cast<double>(partialSums[i]);
    const double mean = p.pixelCount > 0 ? sum / static_cast<double>(p.pixelCount) : 0.0;

    latest = tracker.add(p.frameIndex, p.cameraStatic, mean, config.convergenceFrames,
                         config.convergenceLuminanceThreshold);
    ++sampleCount;

    const double plotted = latest.hasRelativeChange && std::isfinite(latest.relativeChange) ? latest.relativeChange : 1.0;
    relativeChangeHistory[historyNext] = static_cast<float>(plotted);
    historyNext = (historyNext + 1u) % kHistoryLength;
    historyCount = std::min(historyCount + 1u, kHistoryLength);

    if (logEnabled)
        logSample(latest);
}

namespace
{
// "nan" (undefined), "inf" (non-finite mean) or the value, independent of the CRT's spelling.
std::string formatRelative(bool defined, double value)
{
    if (!defined)
        return "nan";
    if (!std::isfinite(value))
        return "inf";
    char text[32];
    std::snprintf(text, sizeof(text), "%.6e", value);
    return text;
}

std::string formatMean(double value)
{
    if (std::isnan(value))
        return "nan";
    if (std::isinf(value))
        return value > 0.0 ? "inf" : "-inf";
    char text[32];
    std::snprintf(text, sizeof(text), "%.9g", value);
    return text;
}
} // namespace

void GIStabilityMonitor::logSample(const GIStabilitySample &s)
{
    // Each line starts on a new line: drawOffline's progress text ("\rRendering: ...") ends
    // without one.
    if (!logHeaderPrinted)
    {
        logHeaderPrinted = true;
        std::cout << "\nSSRC_GI: stability: frame,static_frames,mean_luminance,relative_change,"
                     "window_max_relative_change,converged";
    }
    std::cout << (logWarmup ? "\nSSRC_GI: stability (warm-up): " : "\nSSRC_GI: stability: ") << s.frameIndex << ","
              << s.staticFrames << "," << formatMean(s.meanLuminance)
              << "," << formatRelative(s.hasRelativeChange, s.relativeChange) << ","
              << formatRelative(s.windowFrames > 0, s.windowMaxRelativeChange) << "," << (s.converged ? 1 : 0)
              << std::endl;
}

void GIStabilityMonitor::drawSummaryUI() const
{
    if (!hasSample())
    {
        ImGui::TextDisabled("Stability: no luminance readback yet");
        return;
    }
    const GIStabilitySample &s = latest;
    ImGui::Text("Stability (GI frame %u): mean luminance %.6g, relative change %s, camera static for %u frames",
                s.frameIndex, s.meanLuminance, formatRelative(s.hasRelativeChange, s.relativeChange).c_str(),
                s.staticFrames);
    const float threshold = config.convergenceLuminanceThreshold;
    if (!s.judged)
        ImGui::TextDisabled("  Convergence is judged after more than %u static frames (convergence_frames)",
                            config.convergenceFrames);
    else if (s.converged)
        ImGui::TextColored(ImVec4(0.4f, 1.0f, 0.4f, 1.0f),
                           "  Converged: max relative change %s over the last %u frames < %g (since GI frame %u)",
                           formatRelative(true, s.windowMaxRelativeChange).c_str(), s.windowFrames, threshold,
                           s.firstConvergedFrame);
    else
        ImGui::TextColored(ImVec4(1.0f, 0.6f, 0.2f, 1.0f),
                           "  Not converged: max relative change %s over the last %u frames >= %g",
                           formatRelative(true, s.windowMaxRelativeChange).c_str(), s.windowFrames, threshold);
    if (!config.isStageEnabled(GIStage::Denoise))
        ImGui::TextDisabled("  Stage 6 is off: radiance keeps its last composed image");
}

void GIStabilityMonitor::drawUI(GIPanelContext &panel)
{
    // convergence_luminance_threshold, within the JSON validation range (0, 1); applies from the
    // next sample. Not uploaded and no image change. convergence_frames is read-only, like the
    // other JSON-only acceptance values.
    giPanelSliderFloat("convergence_luminance_threshold", panel.config.convergenceLuminanceThreshold,
                       {kGIConvergenceLuminanceThresholdSliderMin, kGIConvergenceLuminanceThresholdSliderMax}, "%.6f",
                       "Converged while the largest relative change of the last static frames is below this. Finite "
                       "and in (0, 1) (JSON validation); panel range [1e-6, 0.999], logarithmic. JSON default 0.005",
                       true);
    ImGui::Text("convergence_frames: %u (read-only)", config.convergenceFrames);
    ImGui::TextWrapped("Mean luminance: equal-weight RGB average of radiance over all W x H pixels (GIMeanLuminance, "
                       "one subgroup-reduced partial sum per 16 x 16 tile, read back %s). A frame is static when it "
                       "has valid history, the same MainCamera view and projection as the previous frame and no "
                       "panel change in between. Relative change: |L1 - L0| / max(L1, L0). Converged: more than "
                       "convergence_frames (%u) static frames and the largest relative change of the last %u static "
                       "frames below the threshold.",
                       logEnabled ? "after each frame's fence (offline)" : "2 frames later", config.convergenceFrames,
                       kGIStabilityWindowFrames);
    if (historyCount > 0)
    {
        // Oldest first: the ring starts at historyNext once it is full.
        const int offset = historyCount == kHistoryLength ? static_cast<int>(historyNext) : 0;
        ImGui::PlotLines("##gi_relative_change", relativeChangeHistory.data(), static_cast<int>(historyCount), offset,
                         "relative change (last 256 frames)", 0.0f,
                         std::max(4.0f * config.convergenceLuminanceThreshold, 1e-6f), ImVec2(0.0f, 80.0f));
        ImGui::TextDisabled("Plot range 0 .. 4 x threshold; undefined or non-finite values are drawn as 1");
    }
}
