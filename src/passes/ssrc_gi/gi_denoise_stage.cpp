#include "gi_denoise_stage.h"

#include "gi_cpu_ref.h"
#include "gi_panel.h"
#include "gi_resources.h"
#include "imgui.h"

GIDenoiseStage::GIDenoiseStage(Device &_device, GIResources &_resources, const GIConfig &_config,
                               const GIBarriers &_barriers, const GIUniformBlock &_uniforms)
    : GIStageBase(_device, _resources, _config, _barriers), uniforms(_uniforms)
{
}

GIDenoiseStage::~GIDenoiseStage() = default;

void GIDenoiseStage::init()
{
    temporalDenoiseLightingPipeline = createPipeline(GIKernel::TEMPORAL_DENOISE_LIGHTING);
    finalCompositionPipeline = createPipeline(GIKernel::FINAL_COMPOSITION);
    generateShadingLUT();
}

void GIDenoiseStage::generateShadingLUT()
{
    // 8 x 8 groups over the 32 x 32 LUT, once, then the pipeline is destroyed.
    std::unique_ptr<ComputePipeline> pipeline = createPipeline(GIKernel::GENERATE_SHADING_LUT);
    const VkExtent2D lutExtent = resources.textureExtent(GITex::SHADING_LUT);

    VkCommandBuffer cmd = device.beginSingleTimeCommands();
    // TC: the initial clear of shading_LUT (GIResources' one-time command, earlier on the same
    // queue) -> this kernel's writes (write after write). FULL only in all_barriers_full.
    barriers.tc(cmd);
    // The pipeline's own layout is identically defined to the GI set layout, so the GI set
    // binds with it. Parity 0: the kernel touches no parity-dependent binding.
    const VkDescriptorSet set = resources.getDescriptorSet(0);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->getPipelineLayout(), 0, 1, &set, 0,
                            nullptr);
    pipeline->bindPipeline(cmd);
    barriers.dispatch(cmd, giDivRoundUp(lutExtent.width, SMALL_TILE_SIZE), giDivRoundUp(lutExtent.height, SMALL_TILE_SIZE));
    // CC: the LUT -> FinalComposition (compute, sampled), which is recorded in later
    // submissions on the same queue (a pipeline barrier covers commands later in submission
    // order; every frame-begin barrier orders it as well). FULL only in all_barriers_full.
    barriers.cc(cmd);
    device.endSingleTimeCommands(cmd); // waits for the queue to go idle
    shadingLUTGenerated = true;
}

void GIDenoiseStage::record(VkCommandBuffer cmd, uint32_t currentFrame)
{
    // [cur] / [prev] in the kernels come from the descriptor set SSRCGIPass bound for
    // currentFrame; the history copies select the same [cur] copies.
    recordTemporalDenoiseLighting(cmd, currentFrame);

    // FinalComposition: one 16 x 16 group per screen tile (80 x 45 at 720p). arg0 turns
    // the STAT_NONFINITE_PIXELS count on (Debug builds). Pushed in every build: the push
    // constant range keeps the values of the last earlier push (e.g. a filter round) otherwise.
    const VkExtent2D extent = resources.getExtent();
    GIPushConstants pc{};
    pc.arg0 = kGICountNonFinitePixels ? 1u : 0u;
    finalCompositionPipeline->bindPipeline(cmd);
    finalCompositionPipeline->pushConstants(cmd, &pc);
    barriers.dispatch(cmd, giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE));

    // radiance, history_diffuse_radiance_without_emission -> the debug module kernels that
    // read Stage 6 outputs. They write `debug`, not radiance, so no CT.
    barriers.cc(cmd);
}

void GIDenoiseStage::recordTemporalDenoiseLighting(VkCommandBuffer cmd, uint32_t currentFrame) const
{
    // TemporalDenoiseLighting: one thread per pixel, no push constants. Inputs: direct[cur]
    // written by Stage 1's last kernel (CC), indirect[cur] by Stage 4's last copy (TC). The kernel
    // overwrites every on-screen pixel of both filtered textures (cleared at the start of Stages
    // 1 and 4; filtered_indirect also
    // served as Stage 4's fix-up scratch).
    const VkExtent2D extent = resources.getExtent();
    temporalDenoiseLightingPipeline->bindPipeline(cmd);
    barriers.dispatch(cmd, giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE));
    // Filtered textures written, [cur] read by the kernel and history_diffuse_radiance_without_emission
    // read by Stages 1 / 3 -> the copies and the clear.
    barriers.ct(cmd);

    // History copies: the denoised values back into [cur], for FinalComposition and as the next
    // frame's [prev]; FinalComposition rewrites the cleared history texture.
    ImageResource &direct = resources.currentImage(GITex::DIRECT_ILLUMINATION, currentFrame);
    ImageResource &indirect = resources.currentImage(GITex::INDIRECT_ILLUMINATION, currentFrame);
    ImageResource &filteredDirect = resources.image(GITex::FILTERED_DIRECT_ILLUMINATION);
    ImageResource &filteredIndirect = resources.image(GITex::FILTERED_INDIRECT_ILLUMINATION);
    ImageResource &historyDiffuse = resources.image(GITex::HISTORY_DIFFUSE_RADIANCE_WITHOUT_EMISSION);
    barriers.copyImage(cmd, filteredDirect.getImage(), direct.getImage(), extent);
    barriers.copyImage(cmd, filteredIndirect.getImage(), indirect.getImage(), extent);
    barriers.clearColorImage(cmd, historyDiffuse.getImage(), historyDiffuse.getMipLevels());
    // Copies and clear -> FinalComposition.
    barriers.tc(cmd);
}

void GIDenoiseStage::drawUI(GIPanelContext &panel)
{
    GITunables &t = panel.config.tunables;
    if (giPanelCheckbox("DI_NoTemporalDenoising", t.diNoTemporalDenoising,
                        "UB.DI_NoTemporalDenoising: TemporalDenoiseLighting uses this frame's direct light "
                        "without history. Default false"))
        panel.imageParamChanged();
    ImGui::BeginDisabled(t.diNoTemporalDenoising);
    if (giPanelSliderFloat("DI_Denoiser_TargetNumSamples", t.diDenoiserTargetNumSamples,
                           kGIDIDenoiserTargetNumSamplesRange, "%.0f",
                           "UB.DI_Denoiser_TargetNumSamples: target sample count of the direct light history "
                           "(TemporalDenoiseLighting). Default 30, range [1, 256]"))
        panel.imageParamChanged();
    ImGui::EndDisabled();
    if (giPanelCheckbox("II_NoTemporalDenoising", t.iiNoTemporalDenoising,
                        "UB.II_NoTemporalDenoising: TemporalDenoiseLighting uses this frame's indirect diffuse light "
                        "without history. Default false"))
        panel.imageParamChanged();
    ImGui::BeginDisabled(t.iiNoTemporalDenoising);
    if (giPanelSliderFloat("II_Denoiser_TargetNumSamples", t.iiDenoiserTargetNumSamples,
                           kGIIIDenoiserTargetNumSamplesRange, "%.0f",
                           "UB.II_Denoiser_TargetNumSamples: target sample count of the indirect diffuse history "
                           "(TemporalDenoiseLighting). Default 16, range [1, 64]"))
        panel.imageParamChanged();
    ImGui::EndDisabled();
    if (giPanelSliderFloat("DI_Denoiser_DepthThreshold", t.diDenoiserDepthThreshold, kGIDIDenoiserDepthThresholdRange,
                           "%.2e",
                           "UB.DI_Denoiser_DepthThreshold: relative depth difference above which a history texel is "
                           "occluded (TemporalDenoiseLighting, and TemporalDenoiseReflection's reflection history). "
                           "Default 1e-3; panel range [1e-5, 1e-1], logarithmic",
                           true))
        panel.imageParamChanged();
    if (giPanelCheckbox("NoDirectDiffuseIllumination", t.noDirectDiffuseIllumination,
                        "UB.NoDirectDiffuseIllumination: FinalComposition leaves the direct diffuse term out of "
                        "radiance (history_diffuse_radiance_without_emission keeps it). Default false"))
        panel.imageParamChanged();
    ImGui::Text("Composed terms: direct %s, indirect diffuse %s, reflection %s, emission on",
                uniforms.noDirectDiffuseIllumination != 0 ? "off" : "on",
                uniforms.noIndirectDiffuseIllumination != 0 ? "off" : "on", uniforms.noReflection != 0 ? "off" : "on");
    ImGui::TextDisabled("Indirect diffuse / reflection are off while Stage 4 / Stage 5 are off; reflection also "
                        "while reflection_enabled is false");

    if (ImGui::TreeNode("Kernels"))
    {
        const VkExtent2D extent = resources.getExtent();
        ImGui::Text("TemporalDenoiseLighting: %u x %u groups of 16 x 16; history from G_zdepth[prev] / "
                    "G_normal[prev]",
                    giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE));
        ImGui::Text("History copies: filtered -> direct / indirect [cur], clear of "
                    "history_diffuse_radiance_without_emission");
        ImGui::Text("FinalComposition: %u x %u groups of 16 x 16; non-finite pixel count %s",
                    giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE),
                    kGICountNonFinitePixels ? "on (Debug build)" : "off (Release build)");
        ImGui::Text("Shading LUT: %s",
                    shadingLUTGenerated ? "generated at init (32 x 32, 4096 samples)" : "not generated");
        ImGui::TreePop();
    }
    if (!enabled)
        ImGui::TextDisabled("Off: radiance keeps its previous contents");
}
