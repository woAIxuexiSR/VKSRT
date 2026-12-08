#include "gi_integrate_stage.h"

#include "gi_cpu_ref.h"
#include "gi_panel.h"
#include "gi_resources.h"
#include "imgui.h"

GIIntegrateStage::GIIntegrateStage(Device &_device, GIResources &_resources, const GIConfig &_config,
                                   const GIBarriers &_barriers, const GIUniformBlock &_uniforms)
    : GIStageBase(_device, _resources, _config, _barriers), uniforms(_uniforms)
{
}

GIIntegrateStage::~GIIntegrateStage() = default;

void GIIntegrateStage::init()
{
    integratePipeline = createPipeline(GIKernel::SSRC_INTEGRATE);
    fixupIndirectRadianceHolesPipeline = createPipeline(GIKernel::FIXUP_INDIRECT_RADIANCE_HOLES);
}

void GIIntegrateStage::record(VkCommandBuffer cmd, uint32_t currentFrame)
{
    // indirect_illumination[cur] and fallback_reflection[cur] in the kernels come from the
    // descriptor set SSRCGIPass bound for currentFrame; the clear and the copies select the same
    // copy.
    recordClearIndirectIllumination(cmd, currentFrame);
    recordIntegrate(cmd);
    recordFixupIndirectRadianceHoles(cmd, currentFrame);
}

void GIIntegrateStage::recordClearIndirectIllumination(VkCommandBuffer cmd, uint32_t currentFrame) const
{
    // Clear indirect_illumination[cur] and filtered_indirect_illumination at the start of every
    // frame. Nothing earlier in this frame touches either image, so the frame-begin barrier
    // already ordered the clears after the previous frames' FinalComposition / debug reads; the
    // TC orders them before SSRC_Integrate.
    ImageResource &indirect = resources.currentImage(GITex::INDIRECT_ILLUMINATION, currentFrame);
    ImageResource &filtered = resources.image(GITex::FILTERED_INDIRECT_ILLUMINATION);
    barriers.clearColorImage(cmd, indirect.getImage(), indirect.getMipLevels());
    barriers.clearColorImage(cmd, filtered.getImage(), filtered.getMipLevels());
    barriers.tc(cmd);
}

void GIIntegrateStage::recordIntegrate(VkCommandBuffer cmd) const
{
    // SSRC_Integrate: one 16 x 16 group per screen tile (80 x 45 at 720p, UB.TileDimensions), no push
    // constants.
    const VkExtent2D extent = resources.getExtent();
    integratePipeline->bindPipeline(cmd);
    barriers.dispatch(cmd, giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE));
    // indirect_illumination[cur] -> the first copy. fallback_reflection[cur] (Stage 5,
    // FinalComposition) is made
    // visible to the later kernels by the TC after that copy.
    barriers.ct(cmd);
}

void GIIntegrateStage::recordFixupIndirectRadianceHoles(VkCommandBuffer cmd, uint32_t currentFrame) const
{
    // filtered_indirect = indirect[cur], then per
    // round the kernel reads indirect[cur] and writes the holes it fills into filtered_indirect,
    // and the copy back brings them into indirect[cur]. Barriers: see the header.
    const VkExtent2D extent = resources.getExtent();
    const uint32_t groupsX = giDivRoundUp(extent.width, SMALL_TILE_SIZE);
    const uint32_t groupsY = giDivRoundUp(extent.height, SMALL_TILE_SIZE);
    ImageResource &indirect = resources.currentImage(GITex::INDIRECT_ILLUMINATION, currentFrame);
    ImageResource &filtered = resources.image(GITex::FILTERED_INDIRECT_ILLUMINATION);

    // First copy.
    barriers.copyImage(cmd, indirect.getImage(), filtered.getImage(), extent);
    barriers.tc(cmd);

    fixupIndirectRadianceHolesPipeline->bindPipeline(cmd);
    for (uint32_t round = 0; round < kFixupIndirectRadianceHolesRounds; ++round)
    {
        // One 8 x 8 group per small tile (160 x 90 at 720p, UB.SmallTileDimensions).
        // arg0 = round; the kernel body is the same for every
        // round (gi_integrate.slang).
        GIPushConstants pc{};
        pc.arg0 = round;
        fixupIndirectRadianceHolesPipeline->pushConstants(cmd, &pc);
        barriers.dispatch(cmd, groupsX, groupsY);
        // filtered_indirect written, indirect[cur] read -> the copy back.
        barriers.ct(cmd);

        // Copy back.
        barriers.copyImage(cmd, filtered.getImage(), indirect.getImage(), extent);
        // indirect[cur] -> the next round; after round 2 -> the Stage 5 / 6 kernels and
        // GIDebugVisualizeChannel.
        barriers.tc(cmd);
    }
}

void GIIntegrateStage::drawUI(GIPanelContext &panel)
{
    GITunables &t = panel.config.tunables;
    if (giPanelSliderFloat("ProbeNormalWeightFactor", t.probeNormalWeightFactor, kGIProbeNormalWeightFactorRange,
                           "%.2f",
                           "UB.ProbeNormalWeightFactor: exponent of the normal term saturate(dot(N, probe normal))^k "
                           "of the probe interpolation weights (SSRC_Integrate; also the adaptive probe placement and "
                           "the probe history reprojection). Default 2, range [1, 10]"))
        panel.imageParamChanged();
    ImGui::Text("Indirect diffuse in radiance: %s", uniforms.noIndirectDiffuseIllumination != 0u ? "off" : "on");

    if (ImGui::TreeNode("Kernels"))
    {
        const VkExtent2D extent = resources.getExtent();
        ImGui::Text("Clear indirect / filtered indirect: every frame");
        ImGui::Text("SSRC_Integrate: %u x %u groups of 16 x 16, from %u uniform probes (2 x 2 per pixel)",
                    giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE),
                    uniforms.ssrcNumUniformScreenProbes);
        ImGui::Text("FixupIndirectRadianceHoles: %u rounds of %u x %u groups of 8 x 8, each followed by "
                    "a copy back; holes (no probe weight) filled from their 4 neighbours",
                    kFixupIndirectRadianceHolesRounds, giDivRoundUp(extent.width, SMALL_TILE_SIZE),
                    giDivRoundUp(extent.height, SMALL_TILE_SIZE));
        ImGui::TreePop();
    }
    if (!enabled)
        ImGui::TextDisabled("Off: no Stage 4 command recorded; indirect_illumination keeps its last contents and "
                            "FinalComposition leaves out the indirect diffuse term");
}
