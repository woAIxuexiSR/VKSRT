#include "gi_gbuffer_stage.h"

#include "gbuffer.h"
#include "gi_cpu_ref.h"
#include "gi_panel.h"
#include "gi_resources.h"
#include "imgui.h"

GIGBufferStage::GIGBufferStage(Device &_device, GIResources &_resources, const GIConfig &_config,
                               const GIBarriers &_barriers, ComputePipeline &_clearCounters,
                               const GIUniformBlock &_uniforms, GBuffer &_gbuffer)
    : GIStageBase(_device, _resources, _config, _barriers),
      clearCountersPipeline(_clearCounters), uniforms(_uniforms), gbuffer(_gbuffer)
{
}

GIGBufferStage::~GIGBufferStage() = default;

void GIGBufferStage::init()
{
    gbufferPrimaryRaysPipeline = createPipeline(GIKernel::GBUFFER_PRIMARY_RAYS);
    filterDepthPipeline = createPipeline(GIKernel::FILTER_DEPTH);
    generateNearHZBPipeline = createPipeline(GIKernel::GENERATE_NEAR_HZB);
    reconstructNormalsPipeline = createPipeline(GIKernel::RECONSTRUCT_NORMALS);
}

void GIGBufferStage::record(VkCommandBuffer cmd, uint32_t currentFrame)
{
    // The [cur] / [prev] views of this frame come from the descriptor set SSRCGIPass bound for
    // currentFrame, so no row here selects a copy itself.
    (void)currentFrame;
    recordClearCounters(cmd);
    recordGBufferPrimaryRays(cmd);
    recordFilterDepth(cmd);
    recordGenerateNearHZB(cmd);
    recordReconstructNormals(cmd);
}

void GIGBufferStage::recordClearCounters(VkCommandBuffer cmd) const
{
    // GIClearCounters: W kernel, one lane per counter; uses no push constants.
    clearCountersPipeline.bindPipeline(cmd);
    barriers.dispatch(cmd, giDivRoundUp(GI_COUNTER_COUNT, WAVE_SIZE));
    barriers.cc(cmd); // gCounters
}

void GIGBufferStage::recordGBufferPrimaryRays(VkCommandBuffer cmd)
{
    // Shared GBuffer: the same barriers wavefront_pt records before its compute writes. First
    // write UNDEFINED -> GENERAL (contents discarded, every pixel is rewritten below), then
    // GENERAL -> GENERAL ordering this frame's writes after last frame's reads and writes by
    // the downstream passes (bilateral, taa) and by GI itself.
    const VkImageLayout gbOldLayout = sharedGBufferInitialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
    const VkAccessFlags2 gbSrcAccess = sharedGBufferInitialized
                                           ? (VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)
                                           : VkAccessFlags2(0);
    const VkPipelineStageFlags2 gbSrcStage =
        sharedGBufferInitialized ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    for (VkImage image : {gbuffer.getNormalImage(), gbuffer.getPositionImage(), gbuffer.getAlbedoImage()})
        device.imageBarrier(cmd, image, gbOldLayout, VK_IMAGE_LAYOUT_GENERAL, gbSrcAccess,
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, gbSrcStage, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 1);
    sharedGBufferInitialized = true;

    // GBufferPrimaryRays: one 16 x 16 group per screen tile (80 x 45 at 720p), no push constants.
    const VkExtent2D extent = resources.getExtent();
    gbufferPrimaryRaysPipeline->bindPipeline(cmd);
    barriers.dispatch(cmd, giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE));
    // CC: G_*[cur] for the rest of the GI frame. The global barrier also makes the shared
    // GBuffer writes visible to the compute passes later in the chain (bilateral, taa).
    barriers.cc(cmd);

    gbuffer.markWritten();
}

void GIGBufferStage::recordFilterDepth(VkCommandBuffer cmd) const
{
    // FilterDepth: one 16 x 16 group per screen tile (80 x 45 at 720p), no push constants.
    // Reads G_depth / G_albedo_alpha written by GBufferPrimaryRays (ordered by its CC).
    const VkExtent2D extent = resources.getExtent();
    filterDepthPipeline->bindPipeline(cmd);
    barriers.dispatch(cmd, giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE));
    barriers.cc(cmd); // G_filtered_depth[cur]
}

void GIGBufferStage::recordGenerateNearHZB(VkCommandBuffer cmd) const
{
    // GenerateNearHZB: level k is B / 2^k texels square (B a power of two)
    // and reads level k - 1, mip 0 reads G_zdepth[cur]. The CC after each level orders its
    // writes before the next level's reads; the last one also covers the SSRT readers.
    // mips <= GI_NEAR_HZB_MAX_MIPS is guaranteed by the near HZB init check.
    const uint32_t edge = resources.getNearHZBSize();
    const uint32_t mips = resources.getNearHZBMipLevels();
    generateNearHZBPipeline->bindPipeline(cmd);
    for (uint32_t k = 0; k < mips; ++k)
    {
        GIPushConstants pc{};
        pc.arg0 = k;
        generateNearHZBPipeline->pushConstants(cmd, &pc);
        const uint32_t levelEdge = giDivRoundUp(edge, 1u << k);
        const uint32_t groups = giDivRoundUp(levelEdge, TILE_SIZE);
        barriers.dispatch(cmd, groups, groups);
        barriers.cc(cmd); // near_HZB mip k -> mip k + 1
    }
}

void GIGBufferStage::recordReconstructNormals(VkCommandBuffer cmd) const
{
    // ReconstructNormals: skipped while UB.UseReconstructedNormals == 0 (default).
    // `uniforms` is the block uploaded for this frame (written before the Stages are recorded).
    if (uniforms.useReconstructedNormals == 0)
        return;
    const VkExtent2D extent = resources.getExtent();
    reconstructNormalsPipeline->bindPipeline(cmd);
    barriers.dispatch(cmd, giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE));
    barriers.cc(cmd); // G_normal[cur]
}

void GIGBufferStage::drawUI(GIPanelContext &panel)
{
    GITunables &t = panel.config.tunables;
    if (giPanelSliderInt("DepthFilterRadius", t.depthFilterRadius, kGIDepthFilterRadiusRange,
                         "UB.DepthFilterRadius: FilterDepth averages the hit depths of the (2r + 1)^2 pixels "
                         "around each pixel, weighted by 1 / (1 + |dx| + |dy|); 0 keeps G_depth. Default 1, "
                         "range [0, 3]"))
        panel.imageParamChanged();
    if (giPanelCheckbox("UseReconstructedNormals", t.useReconstructedNormals,
                        "UB.UseReconstructedNormals: record ReconstructNormals, which replaces G_normal with "
                        "normals reconstructed from the filtered depth. Default false "
                        "(ray-traced normals)"))
        panel.imageParamChanged();
    ImGui::TextDisabled("OriginalNormalWeight (%.1f) is not tunable: only the ReconstructNormals branch without "
                        "reconstructed normals reads it, and GI records ReconstructNormals only with them",
                        uniforms.originalNormalWeight);

    if (ImGui::TreeNode("Kernels"))
    {
        const VkExtent2D extent = resources.getExtent();
        const uint32_t mips = resources.getNearHZBMipLevels();
        const uint32_t edge = resources.getNearHZBSize();
        ImGui::Text("GIClearCounters: %u groups of 32 (every GI frame, also while Stage 0 is off)",
                    giDivRoundUp(GI_COUNTER_COUNT, WAVE_SIZE));
        ImGui::Text("GBufferPrimaryRays, FilterDepth: %u x %u groups of 16 x 16",
                    giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE));
        ImGui::Text("GenerateNearHZB: %u x %u, %u levels (one dispatch each)", edge, edge, mips);
        ImGui::Text("ReconstructNormals: %s",
                    uniforms.useReconstructedNormals != 0 ? "recorded" : "not recorded (ray-traced normals)");
        ImGui::TreePop();
    }
    if (!enabled)
        ImGui::TextDisabled("Off: only GIClearCounters is recorded");
}
