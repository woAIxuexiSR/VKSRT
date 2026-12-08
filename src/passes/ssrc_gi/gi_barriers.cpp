#include "gi_barriers.h"

namespace
{
constexpr VkPipelineStageFlags2 kFullStage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

// Explicit access bits instead of VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT.
// On the Intel Arc driver (101.8331) a FULL barrier with the generic MEMORY_* bits lost about
// 0.3 - 0.6 % of TraceShadowRays' ray_to_trace_flags writes; the same barrier with
// the explicit bits below lost none. The set covers every device access GI performs: shader
// reads / writes (storage buffers and images, sampled images, the UBO), indirect argument
// reads and transfers. Host accesses are not included (the stability monitor readback records
// its own HOST barrier, hostRead()). Valid with any stage mask that contains ALL_COMMANDS.
constexpr VkAccessFlags2 kFullAccess =
    VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT |
    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
    VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;

// kFullAccess without INDIRECT_COMMAND_READ: the destination of the frame-begin barrier outside
// all_barriers_full, whose stage mask COMPUTE | ALL_TRANSFER does not include DRAW_INDIRECT. No
// indirect argument read of a frame depends on that barrier: every gIndirectArgs slot is
// generated in the same frame and made visible by its CI.
constexpr VkAccessFlags2 kFrameBeginDstAccess = kFullAccess & ~VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
} // namespace

void GIBarriers::barrier(VkCommandBuffer cmd,
                         VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                         VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) const
{
    if (config.allBarriersFull)
    {
        full(cmd);
        return;
    }
    device.memoryBarrier(cmd, srcAccess, dstAccess, srcStage, dstStage);
}

void GIBarriers::cc(VkCommandBuffer cmd) const
{
    barrier(cmd,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}

void GIBarriers::ci(VkCommandBuffer cmd) const
{
    // DRAW_INDIRECT covers the indirect buffer reads of vkCmdDispatchIndirect too. SHADER_WRITE
    // in the destination: GIGenerateDispatchIndirect also clamps, copies and clears counters
    // that the next kernel updates with atomics (write after write needs a memory dependency).
    barrier(cmd,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}

void GIBarriers::tc(VkCommandBuffer cmd) const
{
    barrier(cmd,
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}

void GIBarriers::ct(VkCommandBuffer cmd) const
{
    barrier(cmd,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
}

void GIBarriers::tt(VkCommandBuffer cmd) const
{
    // Write-after-read on the image a copy read needs only the execution dependency;
    // TRANSFER_WRITE on the source side also orders the copy's own writes before the next
    // transfer.
    barrier(cmd,
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
}

void GIBarriers::full(VkCommandBuffer cmd) const
{
    device.memoryBarrier(cmd, kFullAccess, kFullAccess, kFullStage, kFullStage);
}

void GIBarriers::afterCommand(VkCommandBuffer cmd) const
{
    if (config.allBarriersFull)
        full(cmd);
}

void GIBarriers::frameBegin(VkCommandBuffer cmd, VkImage radiance, VkImageLayout oldLayout) const
{
    // Explicit access bits in both modes (see kFullAccess). The source stage is ALL_COMMANDS in
    // both, so the source side takes the whole set.
    const bool fullMode = config.allBarriersFull;
    const VkPipelineStageFlags2 srcStage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    const VkAccessFlags2 srcAccess = kFullAccess;
    const VkPipelineStageFlags2 dstStage =
        fullMode ? kFullStage : (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT);
    const VkAccessFlags2 dstAccess = fullMode ? kFullAccess : kFrameBeginDstAccess;

    VkMemoryBarrier2 memoryBarrier{};
    memoryBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    memoryBarrier.srcStageMask = srcStage;
    memoryBarrier.srcAccessMask = srcAccess;
    memoryBarrier.dstStageMask = dstStage;
    memoryBarrier.dstAccessMask = dstAccess;

    VkImageMemoryBarrier2 imageBarrier{};
    imageBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    imageBarrier.srcStageMask = srcStage;
    imageBarrier.srcAccessMask = srcAccess;
    imageBarrier.dstStageMask = dstStage;
    imageBarrier.dstAccessMask = dstAccess;
    imageBarrier.oldLayout = oldLayout;
    imageBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    imageBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imageBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imageBarrier.image = radiance;
    imageBarrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkDependencyInfo dependencyInfo{};
    dependencyInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependencyInfo.memoryBarrierCount = 1;
    dependencyInfo.pMemoryBarriers = &memoryBarrier;
    dependencyInfo.imageMemoryBarrierCount = 1;
    dependencyInfo.pImageMemoryBarriers = &imageBarrier;
    vkCmdPipelineBarrier2(cmd, &dependencyInfo);
}

void GIBarriers::hostRead(VkCommandBuffer cmd) const
{
    device.memoryBarrier(cmd,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_HOST_READ_BIT,
                         VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_HOST_BIT);
}

namespace
{
// kFullAccess plus the color attachment accesses of the probe update ray draw (all_barriers_full side of
// debugDrawBegin / debugDrawEnd).
constexpr VkAccessFlags2 kFullDrawAccess =
    kFullAccess | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;

VkImageMemoryBarrier2 debugLayoutBarrier(VkImage image, VkImageLayout oldLayout, VkImageLayout newLayout,
                                         VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                                         VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess)
{
    VkImageMemoryBarrier2 b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask = srcStage;
    b.srcAccessMask = srcAccess;
    b.dstStageMask = dstStage;
    b.dstAccessMask = dstAccess;
    b.oldLayout = oldLayout;
    b.newLayout = newLayout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return b;
}
} // namespace

void GIBarriers::debugDrawBegin(VkCommandBuffer cmd, VkImage debugImage) const
{
    const bool fullMode = config.allBarriersFull;

    VkMemoryBarrier2 memoryBarrier{};
    memoryBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    memoryBarrier.srcStageMask = fullMode ? kFullStage : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    memoryBarrier.srcAccessMask = fullMode ? kFullDrawAccess : VK_ACCESS_2_SHADER_WRITE_BIT;
    memoryBarrier.dstStageMask =
        fullMode ? kFullStage
                 : (VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT);
    memoryBarrier.dstAccessMask =
        fullMode ? kFullDrawAccess
                 : (VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

    const VkImageMemoryBarrier2 imageBarrier = debugLayoutBarrier(
        debugImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        fullMode ? kFullStage : (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT),
        fullMode ? kFullDrawAccess : (VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT),
        fullMode ? kFullStage : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        fullMode ? kFullDrawAccess
                 : (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT));

    VkDependencyInfo dependencyInfo{};
    dependencyInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependencyInfo.memoryBarrierCount = 1;
    dependencyInfo.pMemoryBarriers = &memoryBarrier;
    dependencyInfo.imageMemoryBarrierCount = 1;
    dependencyInfo.pImageMemoryBarriers = &imageBarrier;
    vkCmdPipelineBarrier2(cmd, &dependencyInfo);
}

void GIBarriers::debugDrawEnd(VkCommandBuffer cmd, VkImage debugImage) const
{
    const bool fullMode = config.allBarriersFull;
    const VkImageMemoryBarrier2 imageBarrier = debugLayoutBarrier(
        debugImage, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
        fullMode ? kFullStage : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        fullMode ? kFullDrawAccess : VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        kFullStage, fullMode ? kFullDrawAccess : kFullAccess);

    VkDependencyInfo dependencyInfo{};
    dependencyInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependencyInfo.imageMemoryBarrierCount = 1;
    dependencyInfo.pImageMemoryBarriers = &imageBarrier;
    vkCmdPipelineBarrier2(cmd, &dependencyInfo);
}

void GIBarriers::dispatch(VkCommandBuffer cmd, uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) const
{
    vkCmdDispatch(cmd, groupsX, groupsY, groupsZ);
    afterCommand(cmd);
}

void GIBarriers::dispatchIndirect(VkCommandBuffer cmd, VkBuffer argsBuffer, VkDeviceSize offset) const
{
    vkCmdDispatchIndirect(cmd, argsBuffer, offset);
    afterCommand(cmd);
}

void GIBarriers::fillBuffer(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size,
                            uint32_t data) const
{
    vkCmdFillBuffer(cmd, buffer, offset, size, data);
    afterCommand(cmd);
}

void GIBarriers::copyBuffer(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst, VkDeviceSize size,
                            VkDeviceSize srcOffset, VkDeviceSize dstOffset) const
{
    const VkBufferCopy region{srcOffset, dstOffset, size};
    vkCmdCopyBuffer(cmd, src, dst, 1, &region);
    afterCommand(cmd);
}

void GIBarriers::copyImage(VkCommandBuffer cmd, VkImage src, VkImage dst, VkExtent2D extent) const
{
    VkImageCopy region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {extent.width, extent.height, 1};
    vkCmdCopyImage(cmd, src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    afterCommand(cmd);
}

void GIBarriers::clearColorImage(VkCommandBuffer cmd, VkImage image, uint32_t mipLevels) const
{
    const VkClearColorValue zero{}; // all-zero bits: 0.0f / 0u in every GI format
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels, 0, 1};
    vkCmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    afterCommand(cmd);
}
