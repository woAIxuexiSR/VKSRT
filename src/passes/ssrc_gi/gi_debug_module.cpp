#include "gi_debug_module.h"

#include "gi_cpu_ref.h"
#include "gi_panel.h"
#include "gi_resources.h"
#include "imgui.h"
#include "paths.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace
{
// Probe update ray draw: descriptor set bindings (gi_debug_draw.slang).
constexpr uint32_t kDrawBindingVertices = 0;
constexpr uint32_t kDrawBindingColors = 1;
constexpr uint32_t kDrawBindingSceneDepth = 2;
constexpr uint32_t kDrawBindingCount = 3;

constexpr const char *kDrawSpv = "ssrc_gi/gi_debug_draw.spv";
} // namespace

GIDebugModule::GIDebugModule(Device &_device, GIResources &_resources, const GIConfig &_config,
                             const GIBarriers &_barriers)
    : GIStageBase(_device, _resources, _config, _barriers)
{
}

GIDebugModule::~GIDebugModule() = default;

void GIDebugModule::init()
{
    visualizeChannelPipeline = createPipeline(GIKernel::DEBUG_VISUALIZE_CHANNEL);
    visualizeProbesPipeline = createPipeline(GIKernel::DEBUG_VISUALIZE_PROBES);
    prepareProbeUpdateRaysPipeline = createPipeline(GIKernel::DEBUG_PREPARE_VISUALIZE_PROBE_UPDATE_RAYS);

    // Probe update ray draw: line list into `debug` (its format), no vertex input (the vertex shader indexes the
    // line buffers by SV_VertexID), no push constants, no depth attachment (the fragment shader
    // tests against G_depth itself). One descriptor set: every resource it binds has one copy.
    std::vector<DescriptorLayoutBinding> bindings(kDrawBindingCount);
    bindings[kDrawBindingVertices] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT};
    bindings[kDrawBindingColors] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT};
    bindings[kDrawBindingSceneDepth] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT};
    const VkFormat debugFormat = resources.image(GITex::DEBUG_TEXTURE).getFormat();
    try
    {
        drawPipeline = std::make_unique<GraphicsPipeline>(
            device, 1, bindings, std::vector<VkVertexInputBindingDescription>{},
            std::vector<VkVertexInputAttributeDescription>{}, shaderPath(kDrawSpv), std::vector<VkFormat>{debugFormat},
            "vertexMain", "fragmentMain", VK_PRIMITIVE_TOPOLOGY_LINE_LIST, 0, false);
    }
    catch (const std::exception &e)
    {
        throw std::runtime_error(std::string("SSRC_GI: cannot create the probe update ray line pipeline from ") +
                                 shaderPath(kDrawSpv) + ": " + e.what());
    }
    writeDrawDescriptors();
}

void GIDebugModule::writeDrawDescriptors()
{
    StorageBufferResource &vertices = resources.buffer(GIBuf::DEBUG_VISUALIZE_RAY_VERTEX);
    StorageBufferResource &colors = resources.buffer(GIBuf::DEBUG_VISUALIZE_RAY_COLOR);
    ImageResource &sceneDepth = resources.image(GITex::G_DEPTH);

    std::vector<std::vector<DescriptorInfo>> infos(kDrawBindingCount);
    infos[kDrawBindingVertices] = {VkDescriptorBufferInfo{vertices.getBuffer(), 0, VK_WHOLE_SIZE}};
    infos[kDrawBindingColors] = {VkDescriptorBufferInfo{colors.getBuffer(), 0, VK_WHOLE_SIZE}};
    infos[kDrawBindingSceneDepth] = {
        VkDescriptorImageInfo{VK_NULL_HANDLE, sceneDepth.getImageView(), VK_IMAGE_LAYOUT_GENERAL}};
    drawPipeline->updateDescriptorSets(infos);

    drawVertexBuffer = vertices.getBuffer();
    drawColorBuffer = colors.getBuffer();
    drawDepthView = sceneDepth.getImageView();
}

void GIDebugModule::record(VkCommandBuffer cmd, uint32_t currentFrame)
{
    (void)currentFrame;
    if (!isActive())
        return;

    const VkExtent2D extent = resources.getExtent();
    ImageResource &debugImage = resources.image(GITex::DEBUG_TEXTURE);
    const bool visualizeProbes = config.debugVisualizeProbes;

    if (config.debugChannel != GIDebugChannel::NONE)
    {
        // GIDebugVisualizeChannel: one 16 x 16 group per screen tile. The mip is clamped here, so a resize that
        // shrinks the near HZB cannot make the kernel load a missing level; the cascade is
        // clamped like it (loadParams and the ImGui slider already keep it in range).
        const uint32_t mips = resources.getNearHZBMipLevels();
        GIPushConstants pc{};
        pc.arg0 = static_cast<uint32_t>(config.debugChannel);
        pc.arg1 = std::min(config.debugHzbMip, mips - 1u);
        pc.arg2 = std::min(config.debugLightGridCascade, kGILightGridNumCascades - 1u);
        visualizeChannelPipeline->bindPipeline(cmd);
        visualizeChannelPipeline->pushConstants(cmd, &pc);
        barriers.dispatch(cmd, giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE));
        if (visualizeProbes)
            barriers.cc(cmd); // the probe markers are written over the channel image
    }
    else
    {
        // An overlay without a channel draws over a copy of the composed image. The CT orders
        // FinalComposition's radiance write before the copy (Stage 6 ends with a CC, compute only).
        barriers.ct(cmd);
        barriers.copyImage(cmd, resources.image(GITex::RADIANCE).getImage(), debugImage.getImage(), extent);
        if (visualizeProbes)
            barriers.tc(cmd);
    }

    if (visualizeProbes)
    {
        // Debug_SSRC_VisualizeProbes: one thread per uniform probe. No barrier after it: the
        // prepare kernel of the update ray draw does not touch `debug`, and
        // debugDrawBegin (or the downstream input barrier) orders the marker writes.
        visualizeProbesPipeline->bindPipeline(cmd);
        GIPushConstants pc{};
        visualizeProbesPipeline->pushConstants(cmd, &pc);
        const uint32_t probes = giDivRoundUp(extent.width, TILE_SIZE) * giDivRoundUp(extent.height, TILE_SIZE);
        barriers.dispatch(cmd, giDivRoundUp(probes, WAVE_SIZE));
    }

    if (config.debugVisualizeProbeUpdateRays)
        recordProbeUpdateRays(cmd);
    // No barrier at the end: `debug` is the pass output this frame (SSRCGIPass::outputTexture);
    // the downstream input barrier (ALL_COMMANDS / MEMORY_WRITE) covers the compute and transfer
    // writes and chains with debugDrawEnd. radiance is only read (by the copy).
}

void GIDebugModule::recordProbeUpdateRays(VkCommandBuffer cmd)
{
    StorageBufferResource &indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS);
    ImageResource &debugImage = resources.image(GITex::DEBUG_TEXTURE);
    const VkExtent2D extent = resources.getExtent();

    if (resources.buffer(GIBuf::DEBUG_VISUALIZE_RAY_VERTEX).getBuffer() != drawVertexBuffer ||
        resources.buffer(GIBuf::DEBUG_VISUALIZE_RAY_COLOR).getBuffer() != drawColorBuffer ||
        resources.image(GITex::G_DEPTH).getImageView() != drawDepthView)
        writeDrawDescriptors();

    // Debug_SSRC_PrepareVisualizeProbeUpdateRays: one workgroup selects the probe and writes its
    // rays and the draw arguments.
    prepareProbeUpdateRaysPipeline->bindPipeline(cmd);
    GIPushConstants pc{};
    prepareProbeUpdateRaysPipeline->pushConstants(cmd, &pc);
    barriers.dispatch(cmd, 1);
    barriers.debugDrawBegin(cmd, debugImage.getImage());

    // The draw: `debug` as the only color attachment, keeping the base image (load op LOAD).
    VkRenderingAttachmentInfo colorAttachment{};
    colorAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    colorAttachment.imageView = debugImage.getImageView();
    colorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo renderingInfo{};
    renderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    renderingInfo.renderArea = {{0, 0}, extent};
    renderingInfo.layerCount = 1;
    renderingInfo.colorAttachmentCount = 1;
    renderingInfo.pColorAttachments = &colorAttachment;

    vkCmdBeginRendering(cmd, &renderingInfo);
    drawPipeline->bindPipeline(cmd);
    drawPipeline->bindDescriptorSets(cmd, 0);
    device.bindViewport(cmd, extent);
    vkCmdDrawIndirect(cmd, indirectArgs.getBuffer(), giIndirectSlotOffset(GI_INDIRECT_SLOT_DEBUG_VISUALIZE_RAYS_DRAW), 1,
                      sizeof(VkDrawIndirectCommand));
    vkCmdEndRendering(cmd);

    barriers.debugDrawEnd(cmd, debugImage.getImage());
}

void GIDebugModule::drawUI(GIPanelContext &panel)
{
    // The selection. The module is "enabled" exactly
    // while a channel other than "none" or an overlay is selected (isActive()); none of these
    // changes radiance, so the stability monitor is not told (only the UB copy is re-uploaded).
    GIConfig &c = panel.config;
    const uint32_t current = static_cast<uint32_t>(c.debugChannel);
    if (ImGui::BeginCombo("debug_channel", kGIDebugChannelNames[current]))
    {
        // The names loadParams accepts.
        for (uint32_t i = 0; i < kGIDebugChannelCount; ++i)
        {
            const bool selected = i == current;
            if (ImGui::Selectable(kGIDebugChannelNames[i], selected) && !selected)
            {
                c.debugChannel = static_cast<GIDebugChannel>(i);
                panel.uniformsChanged = true; // UB.DebugMode, UB.Debug_VisualizeLightGridCascade
            }
            if (selected)
                ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    giPanelTooltip("Intermediate buffer written into `debug`, which then is the pass output. JSON default "
                   "\"none\"");
    if (c.debugChannel == GIDebugChannel::NEAR_HZB)
    {
        // debug_hzb_mip: [0, mips - 1] at the current extent (JSON validation). A push constant
        // of GIDebugVisualizeChannel, no upload needed.
        const uint32_t mips = resources.getNearHZBMipLevels();
        uint32_t mip = std::min(c.debugHzbMip, mips - 1u);
        if (giPanelSliderUint("debug_hzb_mip", mip, {0u, mips - 1u},
                              "Near HZB level shown by the near_hzb channel; < the mip count at the render extent "
                              "(JSON validation). JSON default 0"))
            c.debugHzbMip = mip;
    }
    else if (c.debugChannel == GIDebugChannel::LIGHT_GRID_CASCADE)
    {
        // debug_light_grid_cascade: [0, kGILightGridNumCascades - 1] (JSON validation), a push
        // constant of GIDebugVisualizeChannel.
        uint32_t cascade = std::min(c.debugLightGridCascade, kGILightGridNumCascades - 1u);
        if (giPanelSliderUint("debug_light_grid_cascade", cascade, {0u, kGILightGridNumCascades - 1u},
                              "Light grid cascade tested by the light_grid_cascade channel, 0 the finest; in [0, 2] "
                              "(JSON validation). JSON default 2"))
            c.debugLightGridCascade = cascade;
    }
    // Probe overlays.
    if (giPanelCheckbox("debug_visualize_probes", c.debugVisualizeProbes,
                        "Mark every valid probe of this frame in `debug`. JSON default false"))
        panel.uniformsChanged = true; // UB.Debug_SSRC_VisualizeProbes
    if (giPanelCheckbox("debug_visualize_probe_update_rays", c.debugVisualizeProbeUpdateRays,
                        "Draw the update rays of the probe under the cursor (screen centre offline) into "
                        "`debug`. JSON default false"))
        panel.uniformsChanged = true; // UB.Debug_SSRC_VisualizeProbeUpdateRays

    if (!isActive())
    {
        ImGui::TextDisabled("Off: nothing is recorded, the output is radiance (the composed image)");
        return;
    }
    const VkExtent2D extent = resources.getExtent();
    if (config.debugChannel != GIDebugChannel::NONE)
        ImGui::Text("GIDebugVisualizeChannel: %u x %u groups of 16 x 16 -> debug, the pass output",
                    giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE));
    else
        ImGui::Text("Copy radiance -> debug (base image of the probe overlays), debug is the pass output");
    if (config.debugVisualizeProbes)
        ImGui::TextWrapped("Probe markers: one white pixel (radiance 10) at each valid uniform probe and each "
                           "adaptive probe of this frame.");
    if (config.debugVisualizeProbeUpdateRays)
        ImGui::TextWrapped("Update rays of the probe with the largest interpolation weight at the cursor "
                           "pixel (screen centre offline): one line per ray with a result this frame, from the probe "
                           "to its hit (or the trace distance), coloured by its radiance; segments behind G_depth "
                           "are hidden. Nothing is drawn without a surface or a probe there.");
    if (config.debugChannel == GIDebugChannel::NEAR_HZB)
    {
        const uint32_t mips = resources.getNearHZBMipLevels();
        const uint32_t mip = std::min(config.debugHzbMip, mips - 1u);
        const uint32_t edge = std::max(1u, resources.getNearHZBSize() >> mip);
        ImGui::Text("Near HZB mip %u of %u: %u x %u texels, %u x %u pixels per texel", mip, mips, edge, edge,
                    2u << mip, 2u << mip);
    }
    else if (config.debugChannel == GIDebugChannel::HASH_GRID_CELLS)
    {
        // Legend of giDebugHashGridCells (gi_debug.slang).
        ImGui::TextWrapped("Filtered cell radiance at each surface point (what the cell lookup returns to a probe update ray "
                           "hitting it), from the view direction bin closest to the normal that has a tile; blocks "
                           "are cells of the mip it selects. Magenta: no tile; black: no surface.");
    }
    else if (config.debugChannel == GIDebugChannel::PROBE_UPDATE_RAY_RADIANCE)
    {
        // Legend of giDebugProbeUpdateRayRadiance (gi_debug.slang).
        ImGui::TextWrapped("Each 16 x 16 tile: its uniform probe's update rays on the 8 x 8 hemi-octahedral texel "
                           "grid (2 x 2 pixels per texel), InvPdf-weighted mean radiance per texel. Dark blue: no "
                           "ray in the texel; black: invalid probe or no update rays this frame (Stage 3 off).");
    }
    else if (config.debugChannel == GIDebugChannel::INDIRECT_ILLUMINATION)
    {
        ImGui::TextWrapped("Diffuse indirect irradiance (no albedo) interpolated from the probes by SSRC_Integrate, "
                           "holes filled from their neighbours by FixupIndirectRadianceHoles, "
                           "temporally denoised by TemporalDenoiseLighting. Black: no surface, or a hole the 3 fix-up rounds did not "
                           "reach and without history.");
    }
    else if (config.debugChannel == GIDebugChannel::REFLECTION)
    {
        // Legend of the "reflection" channel (gi_debug.slang).
        ImGui::TextWrapped("Fine reflection after TemporalDenoiseReflection: incoming radiance along the reflection rays, spatially "
                           "filtered and temporally accumulated, without the specular albedo. Black: no specular "
                           "lobe, rougher than reflection_max_roughness, or no surface. Stale while Stage 5 is off.");
    }
    else if (config.debugChannel == GIDebugChannel::FALLBACK_REFLECTION)
    {
        // Legend of the "fallback_reflection" channel (gi_debug.slang).
        ImGui::TextWrapped("Screen probe fallback reflection (SSRC_Integrate, temporally denoised by "
                           "TemporalDenoiseReflection), without the "
                           "specular albedo and without the direct term FinalComposition adds. SSRC_Integrate's undenoised "
                           "value while Stage 5 is off.");
    }
    else if (config.debugChannel == GIDebugChannel::LIGHT_GRID_CASCADE)
    {
        // Legend of giDebugLightGridCascade (gi_debug.slang).
        const uint32_t cascade = std::min(config.debugLightGridCascade, kGILightGridNumCascades - 1u);
        ImGui::TextWrapped("White: the surface point (from G_filtered_depth, as SampleLightRays reconstructs it) lies "
                           "inside light grid cascade %u of %u (0 is the finest; this frame's jittered bounds). "
                           "Black: outside it, outside every cascade, or no surface.",
                           cascade, kGILightGridNumCascades);
    }
    else if (config.debugChannel == GIDebugChannel::DIFFUSE_MASK)
    {
        // Legend of the "diffuse_mask" channel (gi_debug.slang).
        ImGui::TextWrapped("White (HDR %.0f, 255 after tonemap): visible pixel whose G-buffer material decodes as "
                           "MAT_LAMBERTIAN (not metal, glass or emissive). Black: any other pixel.",
                           GI_DEBUG_DIFFUSE_MASK_VALUE);
    }
}
