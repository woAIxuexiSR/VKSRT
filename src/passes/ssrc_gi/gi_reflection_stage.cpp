#include "gi_reflection_stage.h"

#include "gi_cpu_ref.h"
#include "gi_panel.h"
#include "gi_resources.h"
#include "imgui.h"

GIReflectionStage::GIReflectionStage(Device &_device, GIResources &_resources, const GIConfig &_config,
                                     const GIBarriers &_barriers, const GIUniformBlock &_uniforms,
                                     ComputePipeline &_generateDispatchIndirect, ComputePipeline &_compactRayTraces,
                                     GIRayListParity &_rayListParity)
    : GIStageBase(_device, _resources, _config, _barriers), uniforms(_uniforms),
      generateDispatchIndirectPipeline(_generateDispatchIndirect), compactRayTracesPipeline(_compactRayTraces),
      rayListParity(_rayListParity)
{
}

GIReflectionStage::~GIReflectionStage() = default;

void GIReflectionStage::init()
{
    spawnReflectionRaysPipeline = createPipeline(GIKernel::SPAWN_REFLECTION_RAYS);
    traceRaysInScreenSpaceForReflectionPipeline = createPipeline(GIKernel::TRACE_RAYS_IN_SCREEN_SPACE_FOR_REFLECTION);
    traceReflectionRaysPipeline = createPipeline(GIKernel::TRACE_REFLECTION_RAYS);
    resolveReflectionTraceResultsPipeline = createPipeline(GIKernel::RESOLVE_REFLECTION_TRACE_RESULTS);
    spatialFilterReflectionPipeline = createPipeline(GIKernel::SPATIAL_FILTER_REFLECTION);
    temporalDenoiseReflectionPipeline = createPipeline(GIKernel::TEMPORAL_DENOISE_REFLECTION);
}

void GIReflectionStage::record(VkCommandBuffer cmd, uint32_t currentFrame)
{
    // reflection[cur] in the kernels comes from the descriptor set SSRCGIPass bound for
    // currentFrame; the clear selects the same copy.
    recordClear(cmd, currentFrame);
    recordSpawnReflectionRays(cmd);
    recordTraceReflectionRays(cmd);
    recordResolveReflectionTraceResults(cmd);
    recordSpatialFilterReflection(cmd, currentFrame);
    recordTemporalDenoiseReflection(cmd);
}

void GIReflectionStage::recordClear(VkCommandBuffer cmd, uint32_t currentFrame) const
{
    // CT: RAY_TO_TRACE_COUNT_p was last written / read by Stage 3's kernels; the transfer fill
    // must come after them (see the header).
    barriers.ct(cmd);

    // RAY_TO_TRACE_COUNT_p = 0, and the two textures that SpawnReflectionRays does not touch but
    // the resolve and the filter read. Their last accesses were in earlier frames (frame-begin
    // barrier).
    const uint32_t p = rayListParity.p & 1u;
    const VkBuffer counters = resources.buffer(GIBuf::COUNTERS).getBuffer();
    barriers.fillBuffer(cmd, counters, VkDeviceSize(GI_COUNTER_RAY_TO_TRACE_COUNT_0 + p) * sizeof(uint32_t),
                        sizeof(uint32_t), 0u);
    ImageResource &reflection = resources.currentImage(GITex::REFLECTION, currentFrame);
    ImageResource &rayDepth = resources.image(GITex::REFLECTION_STD_RAY_DEPTH);
    barriers.clearColorImage(cmd, reflection.getImage(), reflection.getMipLevels());
    barriers.clearColorImage(cmd, rayDepth.getImage(), rayDepth.getMipLevels());
    barriers.tc(cmd);
}

void GIReflectionStage::recordSpawnReflectionRays(VkCommandBuffer cmd) const
{
    // SpawnReflectionRays: one 16 x 16 group per screen tile (80 x 45 at 720p, UB.TileDimensions),
    // arg0 = p: rays are appended to list p (RAY_TO_TRACE_COUNT_p, cleared by the fill).
    const VkExtent2D extent = resources.getExtent();
    GIPushConstants pc{};
    pc.arg0 = rayListParity.p & 1u;
    spawnReflectionRaysPipeline->bindPipeline(cmd);
    spawnReflectionRaysPipeline->pushConstants(cmd, &pc);
    barriers.dispatch(cmd, giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE));
    // Ray queue (direction, flags, UV position, result, list p), reflection_direction and
    // RAY_TO_TRACE_COUNT_p -> the trace commands.
    barriers.cc(cmd);
}

void GIReflectionStage::recordTraceReflectionRays(VkCommandBuffer cmd)
{
    // Every generate row clamps to the ray queue capacity (UB.MaxNumRays).
    const uint32_t capacity = resources.getRayQueueCapacity();
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();
    const uint32_t p0 = rayListParity.p & 1u;

    // Generate RF_SSRT: RAY_TO_TRACE_COUNT_p clamped to the capacity and written back,
    // ceil(count / 32) groups into RF_SSRT, the clamped count copied to RAY_COUNT (every
    // reflection ray before compaction) + CI. Recorded with use_ssrt off too, for the clamp and
    // RAY_COUNT (RF_RESOLVE generate).
    {
        GIIndirectArgsRequest request{};
        request.sourceCounter = GI_COUNTER_RAY_TO_TRACE_COUNT_0 + p0;
        request.slot = GI_INDIRECT_SLOT_RF_SSRT;
        request.limit = capacity;
        request.copyTarget = GI_COUNTER_RAY_COUNT;
        giRecordGenerateDispatchIndirect(cmd, generateDispatchIndirectPipeline, barriers, request);
    }

    if (config.useSsrt)
    {
        // TraceRaysInScreenSpaceForReflection: screen trace of list p, arg1 = 0 (trace). Rewrites ray_to_trace_flags of every
        // ray whose biased origin is on screen; reprojectable hits write their pixel of
        // reflection[cur] / reflection_STD_ray_depth.
        GIPushConstants pc{};
        pc.arg0 = p0;
        pc.arg1 = 0u;
        giRecordDispatchIndirect(cmd, *traceRaysInScreenSpaceForReflectionPipeline, barriers, indirectArgs,
                                 GI_INDIRECT_SLOT_RF_SSRT, pc);
        // ray_to_trace_flags -> CompactRayTraces; reflection textures -> ResolveReflectionTraceResults
        // (other pixels).
        barriers.cc(cmd);

        // Generate RF_COMPACT (clears RAY_TO_TRACE_COUNT_{p+1}) + CI, CompactRayTraces:
        // rays without the hit bit -> list p + 1, + CC; p += 1.
        giRecordCompactRayTraces(cmd, compactRayTracesPipeline, generateDispatchIndirectPipeline, barriers,
                                 indirectArgs, GI_INDIRECT_SLOT_RF_COMPACT, capacity, rayListParity);
    }

    // Generate RF_TRACE: ceil(RAY_TO_TRACE_COUNT_p / 32) groups + CI.
    // p is the compacted list with use_ssrt, the full list of SpawnReflectionRays without.
    const uint32_t p = rayListParity.p & 1u;
    {
        GIIndirectArgsRequest request{};
        request.sourceCounter = GI_COUNTER_RAY_TO_TRACE_COUNT_0 + p;
        request.slot = GI_INDIRECT_SLOT_RF_TRACE;
        request.limit = capacity;
        giRecordGenerateDispatchIndirect(cmd, generateDispatchIndirectPipeline, barriers, request);
    }

    // TraceReflectionRays: ray query closest hit of list p -> ray_to_trace_flags / _result + CC.
    {
        GIPushConstants pc{};
        pc.arg0 = p;
        giRecordDispatchIndirect(cmd, *traceReflectionRaysPipeline, barriers, indirectArgs, GI_INDIRECT_SLOT_RF_TRACE,
                                 pc);
        barriers.cc(cmd); // ray_to_trace_flags / _result -> ResolveReflectionTraceResults
    }
}

void GIReflectionStage::recordResolveReflectionTraceResults(VkCommandBuffer cmd) const
{
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();

    // Generate RF_RESOLVE: ceil(RAY_COUNT / 32) groups + CI. RAY_COUNT is the RF_SSRT generate's
    // clamped count of every reflection ray; the kernel stops at RAY_TO_TRACE_COUNT_p (list p).
    {
        GIIndirectArgsRequest request{};
        request.sourceCounter = GI_COUNTER_RAY_COUNT;
        request.slot = GI_INDIRECT_SLOT_RF_RESOLVE;
        request.limit = resources.getRayQueueCapacity();
        giRecordGenerateDispatchIndirect(cmd, generateDispatchIndirectPipeline, barriers, request);
    }

    // ResolveReflectionTraceResults: one lane per rank of list p (arg0 = p).
    GIPushConstants pc{};
    pc.arg0 = rayListParity.p & 1u;
    giRecordDispatchIndirect(cmd, *resolveReflectionTraceResultsPipeline, barriers, indirectArgs,
                             GI_INDIRECT_SLOT_RF_RESOLVE, pc);
    barriers.cc(cmd); // reflection[cur], reflection_STD_ray_depth -> SpatialFilterReflection
}

void GIReflectionStage::recordSpatialFilterReflection(VkCommandBuffer cmd, uint32_t currentFrame) const
{
    // Per round, clear the filtered pair, filter
    // reflection[cur] / reflection_STD_ray_depth into it (arg0 = round), copy it back. Barriers:
    // see the header.
    const VkExtent2D extent = resources.getExtent();
    const uint32_t groupsX = giDivRoundUp(extent.width, TILE_SIZE);
    const uint32_t groupsY = giDivRoundUp(extent.height, TILE_SIZE);
    ImageResource &reflection = resources.currentImage(GITex::REFLECTION, currentFrame);
    ImageResource &rayDepth = resources.image(GITex::REFLECTION_STD_RAY_DEPTH);
    ImageResource &filtered = resources.image(GITex::FILTERED_REFLECTION);
    ImageResource &filteredRayDepth = resources.image(GITex::FILTERED_REFLECTION_STD_RAY_DEPTH);

    for (uint32_t round = 0; round < kReflectionFilterRounds; ++round)
    {
        // Round i - 1's copies read the filtered pair this clear overwrites.
        if (round > 0)
            barriers.tt(cmd);
        barriers.clearColorImage(cmd, filtered.getImage(), filtered.getMipLevels());
        barriers.clearColorImage(cmd, filteredRayDepth.getImage(), filteredRayDepth.getMipLevels());
        // Clears (and round i - 1's copies into reflection[cur] / reflection_STD_ray_depth) ->
        // the kernel.
        barriers.tc(cmd);

        GIPushConstants pc{};
        pc.arg0 = round;
        spatialFilterReflectionPipeline->bindPipeline(cmd);
        spatialFilterReflectionPipeline->pushConstants(cmd, &pc);
        barriers.dispatch(cmd, groupsX, groupsY);
        // Filtered pair written, reflection[cur] / reflection_STD_ray_depth read -> the copies.
        barriers.ct(cmd);

        barriers.copyImage(cmd, filtered.getImage(), reflection.getImage(), extent);
        barriers.copyImage(cmd, filteredRayDepth.getImage(), rayDepth.getImage(), extent);
    }
    // Last copies -> TemporalDenoiseReflection.
    barriers.tc(cmd);
}

void GIReflectionStage::recordTemporalDenoiseReflection(VkCommandBuffer cmd) const
{
    // TemporalDenoiseReflection: one thread per pixel, no push constants. reflection[prev] / fallback_reflection[prev]
    // come from the descriptor set of this frame's parity.
    const VkExtent2D extent = resources.getExtent();
    temporalDenoiseReflectionPipeline->bindPipeline(cmd);
    barriers.dispatch(cmd, giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE));
    barriers.cc(cmd); // reflection[cur], fallback_reflection[cur] -> FinalComposition / debug
}

void GIReflectionStage::drawUI(GIPanelContext &panel)
{
    GIConfig &c = panel.config;
    GITunables &t = c.tunables;
    // reflection_enabled: a second switch of Stage 5, as in the JSON params.
    // Both gate the recording (SSRCGIPass::isStageActive) and UB.NoReflection.
    if (giPanelCheckbox("reflection_enabled", c.reflectionEnabled,
                        "Record Stage 5 and compose the glossy term (UB.NoReflection = !value); the second switch "
                        "of this Stage besides Enabled. JSON default true"))
        panel.imageParamChanged();
    if (!c.reflectionEnabled)
        ImGui::TextDisabled("Skipped: reflection_enabled is false");
    if (giPanelSliderFloat("reflection_max_roughness", c.reflectionMaxRoughness, kGIReflectionMaxRoughnessRange, "%.3f",
                           "UB.Reflection_MaxRoughness: SpawnReflectionRays traces reflection rays for "
                           "pixels up to this roughness; rougher ones use the screen probe fallback. In [0, 1] (JSON "
                           "validation); JSON default 0.4"))
        panel.imageParamChanged();
    if (giPanelSliderFloat("Reflection_MaxSampleRoughness", t.reflectionMaxSampleRoughness,
                           kGIReflectionMaxSampleRoughnessRange, "%.3f",
                           "UB.Reflection_MaxSampleRoughness: the GGX lobe of a reflection ray is sampled with "
                           "min(roughness, this) to keep ray directions coherent. Default 0.1, range "
                           "[0.001, 1]"))
        panel.imageParamChanged();
    if (giPanelSliderFloat("Reflection_FilterRadius", t.reflectionFilterRadius, kGIReflectionFilterRadiusRange, "%.2f",
                           "UB.Reflection_FilterRadius (and its inverses): Gaussian radius in pixels of "
                           "SpatialFilterReflection. Default 2.8, range [1, 5]"))
        panel.imageParamChanged();
    if (giPanelSliderFloat("Denoiser_Reflection_MaxSampleCount", t.denoiserReflectionMaxSampleCount,
                           kGIDenoiserReflectionMaxSampleCountRange, "%.0f",
                           "UB.Denoiser_Reflection_MaxSampleCount: sample count cap of TemporalDenoiseReflection, "
                           "lowered toward the screen edges. Default 32, range [1, 64]"))
        panel.imageParamChanged();
    if (giPanelCheckbox("FallbackReflection_NoTemporalDenoising", t.fallbackReflectionNoTemporalDenoising,
                        "UB.FallbackReflection_NoTemporalDenoising: TemporalDenoiseReflection uses this frame's "
                        "fallback reflection without history. Default false"))
        panel.imageParamChanged();
    ImGui::BeginDisabled(t.fallbackReflectionNoTemporalDenoising);
    if (giPanelSliderFloat("FallbackReflection_Denoiser_TargetNumSamples",
                           t.fallbackReflectionDenoiserTargetNumSamples, kGIFallbackReflectionTargetNumSamplesRange,
                           "%.0f",
                           "UB.FallbackReflection_Denoiser_TargetNumSamples: target sample count of the fallback "
                           "reflection history in TemporalDenoiseReflection. Default 16, range [1, 64]"))
        panel.imageParamChanged();
    ImGui::EndDisabled();

    if (ImGui::TreeNode("Kernels"))
    {
        drawKernelRows();
        ImGui::TreePop();
    }
    if (!enabled || !config.reflectionEnabled)
        ImGui::TextDisabled("Off: no Stage 5 command recorded, no glossy term in radiance; the reflection textures keep "
                            "their last contents");
}

void GIReflectionStage::drawKernelRows() const
{
    const VkExtent2D extent = resources.getExtent();
    ImGui::Text("SpawnReflectionRays: %u x %u groups of 16 x 16; metal / dielectric pixels with "
                "roughness <= %.3f, every other pixel per frame",
                giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE),
                uniforms.reflectionMaxRoughness);
    if (config.useSsrt)
        ImGui::Text("Reflection rays: SSRT -> CompactRayTraces -> ray query (indirect RF_SSRT / "
                    "RF_COMPACT / RF_TRACE)");
    else
        ImGui::Text("Reflection rays: use_ssrt off, every ray traced by ray query (indirect "
                    "RF_TRACE)");
    ImGui::Text("ResolveReflectionTraceResults: screen history, else emission + hash grid; sky on "
                "a miss (indirect RF_RESOLVE)");
    ImGui::Text("SpatialFilterReflection: %u rounds of clear / filter / copy back, %u x %u groups of 16 x 16, "
                "radius %.2f",
                kReflectionFilterRounds, giDivRoundUp(extent.width, TILE_SIZE), giDivRoundUp(extent.height, TILE_SIZE),
                uniforms.reflectionFilterRadius);
    ImGui::Text("TemporalDenoiseReflection: at most %.0f samples (reflection), target %.0f (fallback%s)",
                uniforms.denoiserReflectionMaxSampleCount, uniforms.fallbackReflectionDenoiserTargetNumSamples,
                uniforms.fallbackReflectionNoTemporalDenoising != 0u ? ", off" : "");
    ImGui::Text("Reflection in radiance (UB.NoReflection = %u): %s", uniforms.noReflection,
                uniforms.noReflection != 0u ? "off" : "on");
    ImGui::TextDisabled("Reflection rays are not counted in STAT_RAYS_REQUESTED (at most one per pixel)");
}
