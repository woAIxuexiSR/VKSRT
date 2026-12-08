#include "gi_direct_stage.h"

#include "gi_cpu_ref.h"
#include "gi_panel.h"
#include "gi_resources.h"
#include "imgui.h"

#include <algorithm>

GIDirectStage::GIDirectStage(Device &_device, GIResources &_resources, const GIConfig &_config,
                             const GIBarriers &_barriers, const GIUniformBlock &_uniforms,
                             ComputePipeline &_generateDispatchIndirect, ComputePipeline &_compactRayTraces,
                             GIRayListParity &_rayListParity)
    : GIStageBase(_device, _resources, _config, _barriers), uniforms(_uniforms),
      generateDispatchIndirectPipeline(_generateDispatchIndirect), compactRayTracesPipeline(_compactRayTraces),
      rayListParity(_rayListParity)
{
}

GIDirectStage::~GIDirectStage() = default;

void GIDirectStage::init()
{
    updateLightHeadersPipeline = createPipeline(GIKernel::UPDATE_LIGHT_HEADERS);
    injectLightsPipeline = createPipeline(GIKernel::INJECT_LIGHTS);
    sampleLightRaysPipeline = createPipeline(GIKernel::SAMPLE_LIGHT_RAYS);
    traceRaysInScreenSpacePipeline = createPipeline(GIKernel::TRACE_RAYS_IN_SCREEN_SPACE);
    traceShadowRaysPipeline = createPipeline(GIKernel::TRACE_SHADOW_RAYS);
    resolveDirectLightingPipeline = createPipeline(GIKernel::RESOLVE_DIRECT_LIGHTING);
    spatialFilterDirectIlluminationPipeline = createPipeline(GIKernel::SPATIAL_FILTER_DIRECT_ILLUMINATION);
}

void GIDirectStage::record(VkCommandBuffer cmd, uint32_t currentFrame)
{
    // No kernel row selects a [cur] / [prev] copy itself; direct_illumination[cur] and the other
    // ping-pong views come from the descriptor set SSRCGIPass bound for currentFrame.
    recordClearDirectIllumination(cmd, currentFrame);
    recordUpdateLightHeaders(cmd);
    recordInjectLights(cmd);
    recordSampleLightRays(cmd);
    recordShadowRays(cmd);
    recordResolveDirectLighting(cmd);
    recordSpatialFilter(cmd);
}

void GIDirectStage::recordClearDirectIllumination(VkCommandBuffer cmd, uint32_t currentFrame) const
{
    // Clear direct_illumination[cur] and filtered_direct_illumination at the start of every
    // frame. ResolveDirectLighting writes only pixels that got a shadow ray, so a pixel without
    // a valid light sample must read 0 in the spatial filter, not the filtered value that this
    // copy held two frames ago. The frame-begin barrier ordered the clears after the previous
    // frames' accesses; the TC orders them before ResolveDirectLighting /
    // SpatialFilterDirectIllumination.
    ImageResource &direct = resources.currentImage(GITex::DIRECT_ILLUMINATION, currentFrame);
    ImageResource &filtered = resources.image(GITex::FILTERED_DIRECT_ILLUMINATION);
    barriers.clearColorImage(cmd, direct.getImage(), direct.getMipLevels());
    barriers.clearColorImage(cmd, filtered.getImage(), filtered.getMipLevels());
    barriers.tc(cmd);
}

void GIDirectStage::recordUpdateLightHeaders(VkCommandBuffer cmd) const
{
    // UpdateLightHeaders: ceil(NumLights / 32) groups (one lane per light), no push
    // constants. NumLights = 1 + emissive triangles >= 1 (UB.NumLights).
    updateLightHeadersPipeline->bindPipeline(cmd);
    barriers.dispatch(cmd, giDivRoundUp(resources.getLightCapacity(), WAVE_SIZE));
    barriers.cc(cmd); // light headers -> InjectLights, SampleLightRays
}

void GIDirectStage::recordInjectLights(VkCommandBuffer cmd) const
{
    // InjectLights: one lane per light grid cell, 3 cascades x 16^3 = 12288 cells = 384 groups.
    injectLightsPipeline->bindPipeline(cmd);
    barriers.dispatch(cmd, giDivRoundUp(kGILightGridNumCells, WAVE_SIZE));
    barriers.cc(cmd); // grid light count / offset / list, reservoir weight, LIGHT_GRID_LIST_ALLOCATOR
}

void GIDirectStage::recordSampleLightRays(VkCommandBuffer cmd) const
{
    // SampleLightRays: one 16 x 16 group per screen tile (80 x 45 at 720p), no push constants.
    // Appends at most one shadow ray per pixel to ray list 0 (gCounters[RAY_TO_TRACE_COUNT_0],
    // cleared by GIClearCounters) and drops rays past UB.MaxNumRays.
    const VkExtent2D extent = resources.getExtent();
    sampleLightRaysPipeline->bindPipeline(cmd);
    barriers.dispatch(cmd, giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE));
    // Ray queue (direction, flags, UV position, list 0), DI ray threshold / contribution,
    // RAY_TO_TRACE_COUNT_0 and STAT_RAYS_REQUESTED -> the shadow ray commands.
    barriers.cc(cmd);
}

void GIDirectStage::recordShadowRays(VkCommandBuffer cmd)
{
    // Every generate row clamps to the ray queue capacity (UB.MaxNumRays): the lists, the ray
    // queue and the DI ray buffers hold at least that many entries.
    const uint32_t capacity = resources.getRayQueueCapacity();
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();

    // SampleLightRays appended to list 0; Stage 1 is the first ray queue user of the frame.
    const uint32_t p0 = rayListParity.p;

    // Generate DI_SSRT: RAY_TO_TRACE_COUNT_p clamped to the capacity and written back,
    // ceil(count / 32) groups into DI_SSRT, the clamped count copied to RAY_COUNT (all rays
    // before compaction, read by the DI_RESOLVE generate and ResolveDirectLighting) + CI.
    // Recorded with use_ssrt off too, for the clamp and RAY_COUNT.
    {
        GIIndirectArgsRequest request{};
        request.sourceCounter = GI_COUNTER_RAY_TO_TRACE_COUNT_0 + p0;
        request.slot = GI_INDIRECT_SLOT_DI_SSRT;
        request.limit = capacity;
        request.copyTarget = GI_COUNTER_RAY_COUNT;
        giRecordGenerateDispatchIndirect(cmd, generateDispatchIndirectPipeline, barriers, request);
    }

    if (config.useSsrt)
    {
        // TraceRaysInScreenSpace: screen trace of list p, arg1 = 0 (trace). Rewrites ray_to_trace_flags (hit bit +
        // distance) of every ray whose biased origin is on screen.
        GIPushConstants pc{};
        pc.arg0 = p0;
        pc.arg1 = 0u;
        giRecordDispatchIndirect(cmd, *traceRaysInScreenSpacePipeline, barriers, indirectArgs,
                                 GI_INDIRECT_SLOT_DI_SSRT, pc);
        barriers.cc(cmd); // ray_to_trace_flags -> CompactRayTraces, TraceShadowRays, ResolveDirectLighting

        // Generate DI_COMPACT (clears RAY_TO_TRACE_COUNT_{p+1}) + CI, CompactRayTraces:
        // rays without the hit bit -> list p + 1, + CC; p += 1.
        giRecordCompactRayTraces(cmd, compactRayTracesPipeline, generateDispatchIndirectPipeline, barriers,
                                 indirectArgs, GI_INDIRECT_SLOT_DI_COMPACT, capacity, rayListParity);
    }

    // Generate DI_SHADOW: ceil(RAY_TO_TRACE_COUNT_p / 32) groups + CI. p is the compacted list
    // with use_ssrt, the full list 0 without.
    const uint32_t p = rayListParity.p;
    {
        GIIndirectArgsRequest request{};
        request.sourceCounter = GI_COUNTER_RAY_TO_TRACE_COUNT_0 + p;
        request.slot = GI_INDIRECT_SLOT_DI_SHADOW;
        request.limit = capacity;
        giRecordGenerateDispatchIndirect(cmd, generateDispatchIndirectPipeline, barriers, request);
    }

    // TraceShadowRays: ray query visibility of list p -> ray_to_trace_flags + CC.
    {
        GIPushConstants pc{};
        pc.arg0 = p;
        giRecordDispatchIndirect(cmd, *traceShadowRaysPipeline, barriers, indirectArgs, GI_INDIRECT_SLOT_DI_SHADOW,
                                 pc);
        barriers.cc(cmd); // ray_to_trace_flags -> ResolveDirectLighting
    }
}

void GIDirectStage::recordResolveDirectLighting(VkCommandBuffer cmd) const
{
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();

    // Generate DI_RESOLVE: ceil(RAY_COUNT / 32) groups + CI. RAY_COUNT is the list 0 count that
    // the DI_SSRT generate clamped to the ray queue capacity, i.e. every ray before compaction.
    // The limit also covers the DI ray buffers that
    // ResolveDirectLighting reads per ray; SampleLightRays appends at most one ray per pixel, so
    // RAY_COUNT <= W x H stays below both capacities and the clamp never changes it.
    {
        GIIndirectArgsRequest request{};
        request.sourceCounter = GI_COUNTER_RAY_COUNT;
        request.slot = GI_INDIRECT_SLOT_DI_RESOLVE;
        request.limit = std::min(resources.getRayQueueCapacity(), resources.getDIRayCapacity());
        giRecordGenerateDispatchIndirect(cmd, generateDispatchIndirectPipeline, barriers, request);
    }

    // ResolveDirectLighting: one lane per ray (ray index = thread index), no push constants.
    giRecordDispatchIndirect(cmd, *resolveDirectLightingPipeline, barriers, indirectArgs, GI_INDIRECT_SLOT_DI_RESOLVE,
                             GIPushConstants{});
    barriers.cc(cmd); // direct_illumination[cur] -> SpatialFilterDirectIllumination, FinalComposition
}

void GIDirectStage::recordSpatialFilter(VkCommandBuffer cmd) const
{
    // SpatialFilterDirectIllumination: skipped while UB.DI_NoSpatialDenoising; FinalComposition
    // then reads the unfiltered direct_illumination[cur]. Read from the block uploaded for this
    // frame, so the dispatches and the UB agree.
    if (uniforms.diNoSpatialDenoising != 0u)
        return;

    // One 16 x 16 group per screen tile (UB.TileDimensions). Round 0:
    // direct_illumination[cur] -> filtered_direct_illumination; round 1: back into
    // direct_illumination[cur]. A CC after each round: round 1 reads round 0's output, and
    // FinalComposition / the debug channels read round 1's.
    const VkExtent2D extent = resources.getExtent();
    const uint32_t groupsX = giDivRoundUp(extent.width, TILE_SIZE);
    const uint32_t groupsY = giDivRoundUp(extent.height, TILE_SIZE);
    spatialFilterDirectIlluminationPipeline->bindPipeline(cmd);
    for (uint32_t round = 0; round < kDISpatialFilterRounds; ++round)
    {
        GIPushConstants pc{};
        pc.arg0 = round;
        spatialFilterDirectIlluminationPipeline->pushConstants(cmd, &pc);
        barriers.dispatch(cmd, groupsX, groupsY);
        barriers.cc(cmd);
    }
}

void GIDirectStage::drawUI(GIPanelContext &panel)
{
    GITunables &t = panel.config.tunables;
    if (giPanelCheckbox("DI_NoSpatialDenoising", t.diNoSpatialDenoising,
                        "UB.DI_NoSpatialDenoising: skip SpatialFilterDirectIllumination. Default "
                        "false"))
        panel.imageParamChanged();
    ImGui::BeginDisabled(t.diNoSpatialDenoising);
    if (giPanelSliderFloat("DI_FilterGaussianRadius", t.diFilterGaussianRadius, kGIDIFilterGaussianRadiusRange, "%.2f",
                           "UB.DI_FilterGaussianRadius (and its inverses): Gaussian radius in pixels of the DI "
                           "spatial filter (SpatialFilterDirectIllumination). Default 1.7, range [0.5, 4]"))
        panel.imageParamChanged();
    ImGui::EndDisabled();
    // min <= max: each slider's range ends at the other factor.
    if (giPanelSliderFloat("DI_OcclusionThresholdMinFactor", t.diOcclusionThresholdMinFactor,
                           {kGIDIOcclusionThresholdFactorRange.min, t.diOcclusionThresholdMaxFactor}, "%.3f",
                           "UB.DI_OcclusionThresholdMinFactor: shadow rays end at the light distance x lerp(min, "
                           "max, noise) (TraceShadowRays / ResolveDirectLighting, and Stage 3's "
                           "TraceShadowRaysNoIndirection / SSRC_ResolveHitDirectLightingFromTraceResult). Default 0.97; "
                           "panel range [0.5, max factor]"))
        panel.imageParamChanged();
    if (giPanelSliderFloat("DI_OcclusionThresholdMaxFactor", t.diOcclusionThresholdMaxFactor,
                           {t.diOcclusionThresholdMinFactor, kGIDIOcclusionThresholdFactorRange.max}, "%.3f",
                           "UB.DI_OcclusionThresholdMaxFactor: see DI_OcclusionThresholdMinFactor. Default "
                           "0.99; panel range [min factor, 1]"))
        panel.imageParamChanged();
    if (giPanelSliderFloat("LightGrid_MinLightContributionForInjection", t.lightGridMinLightContributionForInjection,
                           kGILightGridMinWeightRange, "%.2e",
                           "UB.LightGrid_MinLightContributionForInjection: InjectLights leaves out a light whose "
                           "estimated contribution to a grid cell is below this. Default 1e-4; "
                           "panel range [1e-6, 1e-1], logarithmic",
                           true))
        panel.imageParamChanged();
    if (giPanelSliderFloat("LightGrid_MinResampleWeightForDirectIllumiation",
                           t.lightGridMinResampleWeightForDirectIllumination, kGILightGridMinWeightRange, "%.2e",
                           "UB.LightGrid_MinResampleWeightForDirectIllumiation (UB field spelling): a light grid entry "
                           "below this resample weight is not sampled (SampleLightRays, and SSRC_SampleLightRays for "
                           "probe update ray hits). Default 1e-4; panel range [1e-6, 1e-1], logarithmic",
                           true))
        panel.imageParamChanged();
    ImGui::TextDisabled("Limit (read-only): ray queue capacity %u = max(max_num_rays %u, W x H)",
                        resources.getRayQueueCapacity(), config.maxNumRays);

    if (ImGui::TreeNode("Kernels"))
    {
        drawKernelRows();
        ImGui::TreePop();
    }
    if (!enabled)
        ImGui::TextDisabled("Off: no Stage 1 kernel recorded; light headers, light grid and direct_illumination keep "
                            "their last contents (0 until Stage 1 first runs)");
}

void GIDirectStage::drawKernelRows() const
{
    const uint32_t numLights = resources.getLightCapacity();
    ImGui::Text("UpdateLightHeaders: %u lights, %u groups of 32", numLights, giDivRoundUp(numLights, WAVE_SIZE));
    ImGui::Text("InjectLights: %u cells (%u cascades x %u^3), %u groups of 32", kGILightGridNumCells,
                kGILightGridNumCascades, kGILightGridSize, giDivRoundUp(kGILightGridNumCells, WAVE_SIZE));
    // Cascades of the frame last written (centred on the camera, jittered per frame).
    for (uint32_t i = 0; i < uniforms.lightGridNumGridCascades && i < LIGHT_GRID_MAX_NUM_CASCADES; ++i)
    {
        const glm::vec4 &mn = uniforms.lightGridGridCascadeMin[i];
        const glm::vec4 &mx = uniforms.lightGridGridCascadeMax[i];
        const float cell = uniforms.lightGridGridSize * float(1u << i);
        ImGui::Text("Cascade %u: (%.3f, %.3f, %.3f) - (%.3f, %.3f, %.3f), cell %.4f", i, mn.x, mn.y, mn.z, mx.x, mx.y,
                    mx.z, cell);
    }
    const VkExtent2D extent = resources.getExtent();
    ImGui::Text("SampleLightRays: %u x %u groups of 16 x 16, ray queue capacity %u",
                giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE),
                resources.getRayQueueCapacity());
    // The shadow ray commands follow the ray count of the frame on the GPU (indirect dispatches).
    if (config.useSsrt)
        ImGui::Text("Shadow rays: SSRT -> CompactRayTraces -> ray query (indirect DI_SSRT / "
                    "DI_COMPACT / DI_SHADOW)");
    else
        ImGui::Text("Shadow rays: use_ssrt off, every ray traced by ray query (indirect DI_SHADOW)");
    ImGui::Text("ResolveDirectLighting: every ray before compaction (indirect DI_RESOLVE)");
    if (uniforms.diNoSpatialDenoising != 0u)
        ImGui::Text("SpatialFilterDirectIllumination: off (DI_NoSpatialDenoising)");
    else
        ImGui::Text("SpatialFilterDirectIllumination: %u rounds, %u x %u groups of 16 x 16, radius %.2f",
                    kDISpatialFilterRounds, giDivRoundUp(extent.width, TILE_SIZE),
                    giDivRoundUp(extent.height, TILE_SIZE), uniforms.diFilterGaussianRadius);
}
