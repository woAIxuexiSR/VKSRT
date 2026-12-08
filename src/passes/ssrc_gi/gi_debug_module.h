#pragma once
// GIDebugModule: the GI debug output. Recorded by SSRCGIPass after Stage 6, only while
// GIConfig::isDebugOutputActive(): a debug_channel other than "none", or one of the probe
// overlays debug_visualize_probes / debug_visualize_probe_update_rays. In recording order:
//
//   kernel / operation          type      barrier after
//   GIDebugVisualizeChannel     compute   CC if Debug_SSRC_VisualizeProbes follows, else none
//        (debug_channel != none) TxT, ceil(W / 16) x ceil(H / 16); writes the selected
//        intermediate buffer into `debug` on every on-film pixel, or the hash grid cell radiance
//        at each surface point (hash_grid_cells), or this frame's probe update ray results per
//        probe tile (probe_update_ray_radiance), or the light grid cascade test
//        (light_grid_cascade), or the diffuse surface mask (diffuse_mask); push constants
//        arg0 = channel, arg1 = near HZB mip (debug_hzb_mip, clamped to the mip count), arg2 =
//        light grid cascade (debug_light_grid_cascade, clamped to the cascade count). The two
//        cache channels read the bucket table, cells and probe update ray buffers; their last
//        writers (SSRC_ReInsertHashGridTiles and SSRC_ResolveHitLightingFromScreenHistory ..
//        SSRC_ResolveProbeUpdateRayRadianceFromCells) are each followed by a CC inside their Stage
//   vkCmdCopyImage radiance -> debug, after a CT   transfer   TC if Debug_SSRC_VisualizeProbes
//        follows, else none
//        (debug_channel == none, an overlay on) the base image of the overlays
//   Debug_SSRC_VisualizeProbes  compute   none
//        (debug_visualize_probes) W, ceil(SSRC_NumUniformScreenProbes / 32) groups: one marker
//        pixel per uniform and adaptive probe
//   Debug_SSRC_PrepareVisualizeProbeUpdateRays  compute   GIBarriers::debugDrawBegin
//        (debug_visualize_probe_update_rays) W, 1 group: selects the probe at
//        UB.Debug_CursorPixelCoords and writes its rays as line vertices / colours
//        (Debug_visualize_ray_vertex / _color) and the draw arguments
//        (gIndirectArgs[DEBUG_VISUALIZE_RAYS_DRAW])
//   Debug_SSRC_VisualizeProbeUpdateRays  graphics   GIBarriers::debugDrawEnd
//        GraphicsPipeline (gi_debug_draw.spv, LINE_LIST, no vertex input, no depth attachment):
//        vkCmdBeginRendering with `debug` as the only color attachment
//        (COLOR_ATTACHMENT_OPTIMAL, load op LOAD) and vkCmdDrawIndirect of that slot
//
// Every image the module writes is `debug`; it stays in GENERAL except during the draw (debugDrawBegin
// / debugDrawEnd transition it). The draw has its own descriptor set (drawPipeline's set 0, see
// gi_debug_draw.slang): the GI set layout is COMPUTE-only and too large to extend to the vertex /
// fragment stages for 3 resources. writeDrawDescriptors() fills it at init() and again whenever
// GIResources returns other handles (a recreate()).
//
// Output: while the module is active, `debug` is the pass output (SSRCGIPass::getOutputSlot /
// outputTexture) and `radiance` keeps FinalComposition's image; `debug` is never copied back
// into radiance. debug and radiance are both R16G16B16A16_SFLOAT at the render extent; debug
// also has COLOR_ATTACHMENT usage (giTextureUsage). The downstream pass moves the output to
// SHADER_READ_ONLY_OPTIMAL and SSRCGIPass's frame-begin barrier moves it back to GENERAL. The CC
// that GIDenoiseStage records after FinalComposition orders Stage 6's writes before
// GIDebugVisualizeChannel; the radiance copy's CT orders them before the copy. Downstream,
// tonemap's input barrier (ALL_COMMANDS / MEMORY_WRITE) covers the compute and copy writes and
// chains with debugDrawEnd. All commands go through GIBarriers (all_barriers_full).
#include "gi_stage_base.h"

#include <memory>

class GIDebugModule : public GIStageBase
{
public:
    GIDebugModule(Device &_device, GIResources &_resources, const GIConfig &_config, const GIBarriers &_barriers);
    ~GIDebugModule() override;

    void init() override;
    // The commands of the table above as selected; records nothing while
    // isActive() is false.
    void record(VkCommandBuffer cmd, uint32_t currentFrame) override;
    // The selection (debug_channel, debug_hzb_mip, debug_light_grid_cascade and the two probe
    // overlays, with the JSON validation ranges; only UB / push constant inputs, radiance is not
    // affected), then the details and legend of the selection.
    void drawUI(GIPanelContext &panel) override;

    // True when record() records anything this frame (`debug` is then the pass output).
    bool isActive() const { return config.isDebugOutputActive(); }

    // After GIResources::recreate() (SSRCGIPass::onResize): rewrites the draw descriptor set,
    // whose G_depth view (a screen texture) has been replaced. Not left to the handle comparison
    // in record(): a new object may get the handle value of a destroyed one. The device is idle
    // (recreate() waited), so the set is not in use.
    void onResourcesRecreated() { writeDrawDescriptors(); }

private:
    // Draw descriptor set: points binding 0 / 1 / 2 at the current Debug_visualize_ray_vertex,
    // Debug_visualize_ray_color and G_depth. Called by init(), by onResourcesRecreated() and by
    // record() when one of the handles changed; GIResources::recreate() waits for the device to
    // go idle before it replaces them, so the set is not in use then.
    void writeDrawDescriptors();
    // Debug_SSRC_PrepareVisualizeProbeUpdateRays + debugDrawBegin + draw + debugDrawEnd.
    void recordProbeUpdateRays(VkCommandBuffer cmd);

    std::unique_ptr<ComputePipeline> visualizeChannelPipeline;
    std::unique_ptr<ComputePipeline> visualizeProbesPipeline;
    std::unique_ptr<ComputePipeline> prepareProbeUpdateRaysPipeline;
    std::unique_ptr<GraphicsPipeline> drawPipeline;

    // Handles drawPipeline's set was written with.
    VkBuffer drawVertexBuffer{VK_NULL_HANDLE};
    VkBuffer drawColorBuffer{VK_NULL_HANDLE};
    VkImageView drawDepthView{VK_NULL_HANDLE};
};
