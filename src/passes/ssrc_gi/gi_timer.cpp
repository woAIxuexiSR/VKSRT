#include "gi_timer.h"

#include "imgui.h"

#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
constexpr VkPipelineStageFlags2 kBeginStage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
constexpr VkPipelineStageFlags2 kEndStage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

uint32_t beginQuery(uint32_t segment) { return 2 * segment; }
uint32_t endQuery(uint32_t segment) { return 2 * segment + 1; }
} // namespace

GITimer::GITimer(Device &_device) : device(_device)
{
    const VkPhysicalDeviceProperties properties = device.getPhysicalDeviceProperties();
    timestampComputeAndGraphics = properties.limits.timestampComputeAndGraphics;
    timestampPeriodNs = static_cast<double>(properties.limits.timestampPeriod);

    // GI is recorded into command buffers of the graphics queue family (Device::commandPool).
    const QueueFamilyIndices indices = device.getQueueFamilyIndices();
    if (indices.graphicsFamily.has_value())
    {
        queueFamilyIndex = indices.graphicsFamily.value();
        uint32_t familyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(device.getPhysicalDevice(), &familyCount, nullptr);
        std::vector<VkQueueFamilyProperties> families(familyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(device.getPhysicalDevice(), &familyCount, families.data());
        if (queueFamilyIndex < familyCount)
            timestampValidBits = families[queueFamilyIndex].timestampValidBits;
    }
    tickMask = timestampValidBits >= 64 ? ~0ull : ((1ull << timestampValidBits) - 1ull);

    char period[32];
    std::snprintf(period, sizeof(period), "%.4f", timestampPeriodNs);
    std::cout << "SSRC_GI: GPU timer: timestampComputeAndGraphics = "
              << (timestampComputeAndGraphics ? "VK_TRUE" : "VK_FALSE") << ", graphics queue family "
              << queueFamilyIndex << " timestampValidBits = " << timestampValidBits
              << ", timestampPeriod = " << period << " ns" << std::endl;
    if (!isSupported())
    {
        std::cout << "SSRC_GI: GPU timer disabled: the graphics queue family reports timestampValidBits = 0; "
                     "the GPU time panel shows \"not supported\", rendering is unaffected"
                  << std::endl;
        return;
    }

    VkQueryPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    poolInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    poolInfo.queryCount = kQueryCount;
    for (VkQueryPool &pool : pools)
    {
        if (vkCreateQueryPool(device.getDevice(), &poolInfo, nullptr, &pool) != VK_SUCCESS)
        {
            for (VkQueryPool &created : pools)
            {
                if (created != VK_NULL_HANDLE)
                    vkDestroyQueryPool(device.getDevice(), created, nullptr);
                created = VK_NULL_HANDLE;
            }
            throw std::runtime_error("SSRC_GI: failed to create the GPU timer query pools");
        }
    }

    // New queries are uninitialized: reset them once at allocation. Every GI frame resets its
    // pool again before writing (recordFrameBegin).
    VkCommandBuffer cmd = device.beginSingleTimeCommands();
    for (VkQueryPool pool : pools)
        vkCmdResetQueryPool(cmd, pool, 0, kQueryCount);
    device.endSingleTimeCommands(cmd);
}

GITimer::~GITimer()
{
    for (VkQueryPool pool : pools)
        if (pool != VK_NULL_HANDLE)
            vkDestroyQueryPool(device.getDevice(), pool, nullptr);
}

void GITimer::writeTimestamp(VkCommandBuffer cmd, VkPipelineStageFlags2 stage, uint32_t query)
{
    if (recordingFrame == kNotRecording)
        throw std::logic_error("SSRC_GI: GITimer timestamp recorded outside recordFrameBegin / recordFrameEnd");
    const uint32_t bit = 1u << query;
    if ((writtenQueries & bit) != 0)
        throw std::logic_error("SSRC_GI: GITimer query " + std::to_string(query) + " written twice in one frame");
    vkCmdWriteTimestamp2(cmd, stage, pools[recordingFrame], query);
    writtenQueries |= bit;
}

void GITimer::recordFrameBegin(VkCommandBuffer cmd, uint32_t currentFrame)
{
    if (!isSupported())
        return;
    if (currentFrame >= kFramesInFlight)
        throw std::logic_error("SSRC_GI: GITimer has " + std::to_string(kFramesInFlight) +
                               " query pools, currentFrame = " + std::to_string(currentFrame));
    if (recordingFrame != kNotRecording)
        throw std::logic_error("SSRC_GI: GITimer::recordFrameBegin called twice without recordFrameEnd");

    // Recorded into this frame's command buffer, so the previous results of the pool are gone;
    // they were read in update() before (or the pool was not pending).
    pending[currentFrame] = false;
    vkCmdResetQueryPool(cmd, pools[currentFrame], 0, kQueryCount);
    recordingFrame = currentFrame;
    writtenQueries = 0;
    // Query commands on the same queue execute in submission order: no barrier after the reset.
    writeTimestamp(cmd, kBeginStage, beginQuery(kTotalSegment));
}

void GITimer::recordStageBegin(VkCommandBuffer cmd, GIStage stage)
{
    if (!isSupported())
        return;
    writeTimestamp(cmd, kBeginStage, beginQuery(static_cast<uint32_t>(stage)));
}

void GITimer::recordStageEnd(VkCommandBuffer cmd, GIStage stage)
{
    if (!isSupported())
        return;
    writeTimestamp(cmd, kEndStage, endQuery(static_cast<uint32_t>(stage)));
}

void GITimer::recordFrameEnd(VkCommandBuffer cmd)
{
    if (!isSupported())
        return;
    writeTimestamp(cmd, kEndStage, endQuery(kTotalSegment));
    if (writtenQueries != kAllQueriesMask)
    {
        char mask[16];
        std::snprintf(mask, sizeof(mask), "0x%04x", writtenQueries);
        recordingFrame = kNotRecording;
        throw std::logic_error(std::string("SSRC_GI: GITimer frame ended with unwritten queries (written mask ") +
                               mask + "): every Stage needs recordStageBegin / recordStageEnd");
    }
    pending[recordingFrame] = true;
    recordingFrame = kNotRecording;
}

bool GITimer::readResults(uint32_t currentFrame)
{
    if (!isSupported())
        return false;
    if (currentFrame >= kFramesInFlight)
        throw std::logic_error("SSRC_GI: GITimer has " + std::to_string(kFramesInFlight) +
                               " query pools, currentFrame = " + std::to_string(currentFrame));
    if (!pending[currentFrame])
        return false;
    pending[currentFrame] = false;

    // The fence of the submission that wrote the pool has been waited: no WAIT bit.
    std::array<uint64_t, kQueryCount> ticks{};
    const VkResult result = vkGetQueryPoolResults(device.getDevice(), pools[currentFrame], 0, kQueryCount,
                                                  sizeof(ticks), ticks.data(), sizeof(uint64_t),
                                                  VK_QUERY_RESULT_64_BIT);
    if (result == VK_NOT_READY)
    {
        ++notReadyCount;
        return false;
    }
    if (result != VK_SUCCESS)
        throw std::runtime_error("SSRC_GI: vkGetQueryPoolResults failed for the GPU timer (VkResult " +
                                 std::to_string(static_cast<int>(result)) + ")");

    std::array<double, kSegmentCount> ms{};
    for (uint32_t s = 0; s < kSegmentCount; ++s)
    {
        const uint64_t begin = ticks[beginQuery(s)] & tickMask;
        const uint64_t end = ticks[endQuery(s)] & tickMask;
        const uint64_t delta = (end - begin) & tickMask; // modulo 2^timestampValidBits
        ms[s] = static_cast<double>(delta) * timestampPeriodNs * 1.0e-6;
    }
    last = ms;
    window[windowNext] = ms;
    windowNext = (windowNext + 1) % kAverageWindow;
    if (windowCount < kAverageWindow)
        ++windowCount;
    ++readbackCount;
    return true;
}

double GITimer::averageMs(uint32_t segment) const
{
    if (windowCount == 0)
        return 0.0;
    double sum = 0.0;
    for (uint32_t i = 0; i < windowCount; ++i)
        sum += window[i][segment];
    return sum / static_cast<double>(windowCount);
}

double GITimer::lastStageSumMs() const
{
    double sum = 0.0;
    for (uint32_t s = 0; s < kGIStageCount; ++s)
        sum += last[s];
    return sum;
}

double GITimer::averageStageSumMs() const
{
    double sum = 0.0;
    for (uint32_t s = 0; s < kGIStageCount; ++s)
        sum += averageMs(s);
    return sum;
}

void GITimer::resetAverage()
{
    windowNext = 0;
    windowCount = 0;
}

void GITimer::drawSummaryUI() const
{
    if (!isSupported())
    {
        ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.3f, 1.0f), "GPU time: not supported (timestampValidBits = 0)");
        return;
    }
    if (!hasResults())
    {
        ImGui::TextDisabled("GPU time: no timestamps read back yet");
        return;
    }
    ImGui::Text("GPU time: GI frame %.3f ms (mean %.3f), Stages 0-6 %.3f ms (mean %.3f) over %u frames",
                lastMs(kTotalSegment), averageMs(kTotalSegment), lastStageSumMs(), averageStageSumMs(), windowCount);
}

void GITimer::drawUI(const std::array<bool, kGIStageCount> &stageActive)
{
    if (!isSupported())
    {
        ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.3f, 1.0f), "GPU timing: not supported");
        ImGui::TextDisabled("Graphics queue family %u reports timestampValidBits = 0", queueFamilyIndex);
        return;
    }
    if (!hasResults())
    {
        ImGui::TextDisabled("No timestamps read back yet");
        return;
    }

    ImGui::Text("Last frame and mean of the last %u frames (read back 2 frames late)", windowCount);
    const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingFixedFit;
    if (ImGui::BeginTable("##gi_gpu_time", 3, flags))
    {
        ImGui::TableSetupColumn("Segment");
        ImGui::TableSetupColumn("Last (ms)");
        ImGui::TableSetupColumn("Mean (ms)");
        ImGui::TableHeadersRow();
        for (uint32_t s = 0; s < kGIStageCount; ++s)
        {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            if (stageActive[s])
                ImGui::Text("Stage %u: %s", s, kGIStageInfos[s].name);
            else
                ImGui::TextDisabled("Stage %u: %s (off)", s, kGIStageInfos[s].name);
            ImGui::TableNextColumn();
            ImGui::Text("%.3f", lastMs(s));
            ImGui::TableNextColumn();
            ImGui::Text("%.3f", averageMs(s));
        }
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextUnformatted("Sum of Stages 0-6");
        ImGui::TableNextColumn();
        ImGui::Text("%.3f", lastStageSumMs());
        ImGui::TableNextColumn();
        ImGui::Text("%.3f", averageStageSumMs());

        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextUnformatted("Whole GI frame");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("First to last GI command: also covers the frame-begin barriers, the counter clear "
                              "and the counter readback copy");
        ImGui::TableNextColumn();
        ImGui::Text("%.3f", lastMs(kTotalSegment));
        ImGui::TableNextColumn();
        ImGui::Text("%.3f", averageMs(kTotalSegment));
        ImGui::EndTable();
    }
    if (ImGui::Button("Reset mean"))
        resetAverage();
    ImGui::SameLine();
    ImGui::TextDisabled("%llu readbacks, timestampValidBits %u, %.4f ns/tick",
                        static_cast<unsigned long long>(readbackCount), timestampValidBits, timestampPeriodNs);
    if (notReadyCount > 0)
        ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "%llu readbacks were not ready",
                           static_cast<unsigned long long>(notReadyCount));
}
