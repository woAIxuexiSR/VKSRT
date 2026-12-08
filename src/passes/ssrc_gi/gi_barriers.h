#pragma once
// GIBarriers: the barrier tokens used by the GI dispatch sequence, recorded with
// Device::memoryBarrier (sync2). Every GI texture stays in VK_IMAGE_LAYOUT_GENERAL, so in-frame
// synchronization needs global memory barriers only; the one layout transition (`radiance` at
// frame begin) is part of frameBegin().
//
//   token  src stage / access                 dst stage / access
//   CC     COMPUTE / SHADER_WRITE             COMPUTE / SHADER_READ | SHADER_WRITE
//   CI     COMPUTE / SHADER_WRITE             DRAW_INDIRECT | COMPUTE / INDIRECT_COMMAND_READ | SHADER_READ
//                                             | SHADER_WRITE (counters the generator wrote are
//                                             updated with atomics by the next kernel)
//   TC     ALL_TRANSFER / TRANSFER_WRITE      COMPUTE / SHADER_READ | SHADER_WRITE
//   CT     COMPUTE / SHADER_WRITE             ALL_TRANSFER / TRANSFER_READ | TRANSFER_WRITE
//   TT     ALL_TRANSFER / TRANSFER_WRITE      ALL_TRANSFER / TRANSFER_READ | TRANSFER_WRITE
//   FULL   ALL_COMMANDS / A                   ALL_COMMANDS / A
//
//   TT: a clear or copy after a copy that read or wrote the same image, with no kernel in
//   between (the SpatialFilterReflection rounds: round i's clear of filtered_reflection /
//   filtered_reflection_STD_ray_depth after round i - 1 copied them back).
//   TC and CT have no transfer destination / source, so neither orders two transfers.
//
//   A = SHADER_READ | SHADER_WRITE | SHADER_STORAGE_READ | SHADER_STORAGE_WRITE |
//       SHADER_SAMPLED_READ | UNIFORM_READ | INDIRECT_COMMAND_READ | TRANSFER_READ |
//       TRANSFER_WRITE (explicit bits, no host access). FULL and the frame-begin barrier do not
//       use the generic MEMORY_READ / MEMORY_WRITE bits: on the Intel Arc driver (101.8331) a
//       FULL barrier with them lost about 0.3 - 0.6 % of TraceShadowRays' ray_to_trace_flags
//       writes, while the explicit set lost none.
//
// all_barriers_full: every token method checks GIConfig::allBarriersFull first and
// records FULL instead when it is set. In that mode FULL is also recorded after every dispatch,
// copy and clear: Stage modules record those commands through the helpers below (dispatch,
// dispatchIndirect, fillBuffer, copyBuffer, copyImage, clearColorImage), which call
// afterCommand(). The flag is read on every call, so toggling it in ImGui takes effect on the
// next recorded frame.
#include "device.h"
#include "gi_config.h"

#include <cstdint>

class GIBarriers
{
private:
    Device &device;
    const GIConfig &config;

    void barrier(VkCommandBuffer cmd,
                 VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                 VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) const;

public:
    // config must outlive this object (both are owned by SSRCGIPass).
    GIBarriers(Device &_device, const GIConfig &_config) : device(_device), config(_config) {}

    GIBarriers(const GIBarriers &) = delete;
    GIBarriers &operator=(const GIBarriers &) = delete;

    bool allBarriersFull() const { return config.allBarriersFull; }

    // ---- Tokens ----
    void cc(VkCommandBuffer cmd) const;   // kernel write -> kernel read / write
    void ci(VkCommandBuffer cmd) const;   // indirect argument write -> vkCmdDispatchIndirect
    void tc(VkCommandBuffer cmd) const;   // fill / clear / copy -> kernel
    void ct(VkCommandBuffer cmd) const;   // kernel -> copy / clear
    void tt(VkCommandBuffer cmd) const;   // copy -> copy / clear
    // Always FULL. Outside this class only the GPU self-test harness (gi_selftest.cpp) calls it;
    // every barrier of the frame and of the init-time LUT submission is a token above.
    void full(VkCommandBuffer cmd) const;

    // FULL when all_barriers_full is set, nothing otherwise. Call after every dispatch, copy and
    // clear that is not recorded through the helpers below.
    void afterCommand(VkCommandBuffer cmd) const;

    // One vkCmdPipelineBarrier2: `radiance` oldLayout -> GENERAL, plus the global
    // ALL_COMMANDS / A -> COMPUTE | ALL_TRANSFER / A without INDIRECT_COMMAND_READ barrier (A:
    // see the table above; DRAW_INDIRECT is not in the destination stages, and every indirect
    // argument slot is generated in the frame that reads it) that keeps this frame from
    // overlapping the previous frame's GI and downstream passes (GI resources are not
    // duplicated per frame in flight). ALL_COMMANDS / A on both sides in all_barriers_full.
    void frameBegin(VkCommandBuffer cmd, VkImage radiance, VkImageLayout oldLayout) const;

    // ALL_TRANSFER / TRANSFER_WRITE -> HOST / HOST_READ after copying into a host-visible
    // readback buffer (stability monitor). A fence wait alone does not make device writes visible to the host,
    // and ALL_COMMANDS does not include the host stage, so this is recorded in both modes.
    void hostRead(VkCommandBuffer cmd) const;

    // The barriers around the probe update ray draw, the only GI graphics draw (GIDebugModule). Both are one
    // vkCmdPipelineBarrier2 with a layout transition of `debug`, recorded in both modes; in
    // all_barriers_full both sides are ALL_COMMANDS / A | COLOR_ATTACHMENT_READ | _WRITE.
    // debugDrawBegin (after Debug_SSRC_PrepareVisualizeProbeUpdateRays):
    //   memory: COMPUTE / SHADER_WRITE -> VERTEX_SHADER | FRAGMENT_SHADER | DRAW_INDIRECT /
    //           SHADER_STORAGE_READ | SHADER_SAMPLED_READ | INDIRECT_COMMAND_READ
    //           (the prepare kernel's line vertices and colours, read as storage buffers by the vertex shader;
    //           its draw arguments; G_depth, sampled by the fragment shader)
    //   debug:  GENERAL -> COLOR_ATTACHMENT_OPTIMAL, COMPUTE | ALL_TRANSFER / SHADER_WRITE |
    //           TRANSFER_WRITE (GIDebugVisualizeChannel or the radiance copy, Debug_SSRC_VisualizeProbes) -> COLOR_ATTACHMENT_OUTPUT /
    //           COLOR_ATTACHMENT_READ | COLOR_ATTACHMENT_WRITE (load op LOAD)
    void debugDrawBegin(VkCommandBuffer cmd, VkImage debugImage) const;
    // debugDrawEnd (after the draw): debug COLOR_ATTACHMENT_OPTIMAL -> GENERAL,
    //   COLOR_ATTACHMENT_OUTPUT / COLOR_ATTACHMENT_WRITE -> ALL_COMMANDS / A (debug is then the
    //   pass output; the downstream input barrier starts from ALL_COMMANDS, and the next frame's
    //   frame-begin barrier orders every later GI write after it).
    void debugDrawEnd(VkCommandBuffer cmd, VkImage debugImage) const;

    // ---- Recording helpers (command + afterCommand) ----
    void dispatch(VkCommandBuffer cmd, uint32_t groupsX, uint32_t groupsY = 1, uint32_t groupsZ = 1) const;
    void dispatchIndirect(VkCommandBuffer cmd, VkBuffer argsBuffer, VkDeviceSize offset) const;
    void fillBuffer(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size,
                    uint32_t data) const;
    void copyBuffer(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst, VkDeviceSize size,
                    VkDeviceSize srcOffset = 0, VkDeviceSize dstOffset = 0) const;
    // Mip 0 of two color images in GENERAL, both at least `extent` large.
    void copyImage(VkCommandBuffer cmd, VkImage src, VkImage dst, VkExtent2D extent) const;
    // Clears mips [0, mipLevels) of a color image in GENERAL to zero.
    void clearColorImage(VkCommandBuffer cmd, VkImage image, uint32_t mipLevels = 1) const;
};
