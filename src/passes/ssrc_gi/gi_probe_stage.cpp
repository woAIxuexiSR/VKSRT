#include "gi_probe_stage.h"

#include "gi_cpu_ref.h"
#include "gi_hashgrid_stage.h"
#include "gi_panel.h"
#include "gi_resources.h"
#include "imgui.h"

#include <algorithm>

GIProbeStage::GIProbeStage(Device &_device, GIResources &_resources, const GIConfig &_config,
                           const GIBarriers &_barriers, const GIUniformBlock &_uniforms, ComputePipeline &_scanSum,
                           ComputePipeline &_generateDispatchIndirect, ComputePipeline &_compactRayTraces,
                           GIRayListParity &_rayListParity, const GIHashGridStage &_hashGridStage)
    : GIStageBase(_device, _resources, _config, _barriers), uniforms(_uniforms), scanSumPipeline(_scanSum),
      generateDispatchIndirectPipeline(_generateDispatchIndirect), compactRayTracesPipeline(_compactRayTraces),
      rayListParity(_rayListParity), hashGridStage(_hashGridStage)
{
}

GIProbeStage::~GIProbeStage() = default;

void GIProbeStage::init()
{
    allocateUniformProbesPipeline = createPipeline(GIKernel::ALLOCATE_UNIFORM_PROBES);
    allocateAdaptiveProbesPipeline = createPipeline(GIKernel::ALLOCATE_ADAPTIVE_PROBES);
    prepareProbeProcessingPipeline = createPipeline(GIKernel::PREPARE_PROBE_PROCESSING);
    reprojectProbeHistoryPipeline = createPipeline(GIKernel::REPROJECT_PROBE_HISTORY);
    allocateProbeUpdateRaysPipeline = createPipeline(GIKernel::ALLOCATE_PROBE_UPDATE_RAYS);
    setRayCountsPipeline = createPipeline(GIKernel::SET_RAY_COUNTS);
    sampleProbeUpdateRaysPipeline = createPipeline(GIKernel::SAMPLE_PROBE_UPDATE_RAYS);
    traceRaysInScreenSpaceForSSRCPipeline = createPipeline(GIKernel::TRACE_RAYS_IN_SCREEN_SPACE_FOR_SSRC);
    traceProbeUpdateRaysPipeline = createPipeline(GIKernel::TRACE_PROBE_UPDATE_RAYS);
    resolveRayDepthsPipeline = createPipeline(GIKernel::RESOLVE_RAY_DEPTHS);
    resolveHitLightingFromScreenHistoryPipeline = createPipeline(GIKernel::RESOLVE_HIT_LIGHTING_FROM_SCREEN_HISTORY);
    ssrcSampleLightRaysPipeline = createPipeline(GIKernel::SSRC_SAMPLE_LIGHT_RAYS);
    traceShadowRaysNoIndirectionPipeline = createPipeline(GIKernel::TRACE_SHADOW_RAYS_NO_INDIRECTION);
    resolveHitDirectLightingPipeline = createPipeline(GIKernel::RESOLVE_HIT_DIRECT_LIGHTING_FROM_TRACE_RESULT);
    resolveRadianceFromCellsPipeline = createPipeline(GIKernel::RESOLVE_PROBE_UPDATE_RAY_RADIANCE_FROM_CELLS);
    updateProbesPipeline = createPipeline(GIKernel::UPDATE_PROBES);
    filterProbesPipeline = createPipeline(GIKernel::FILTER_PROBES);
    padProbeTextureEdgesPipeline = createPipeline(GIKernel::PAD_PROBE_TEXTURE_EDGES);
}

void GIProbeStage::record(VkCommandBuffer cmd, uint32_t currentFrame)
{
    // The [cur] / [prev] probe textures come from the descriptor set SSRCGIPass bound for
    // currentFrame; no row selects a copy itself.
    (void)currentFrame;
    recordAllocateUniformProbes(cmd);
    // SSRC_AllocateAdaptiveProbes only while use_adaptive_probes is on (SSRC_NoAdaptiveProbes = 0).
    if (uniforms.ssrcNoAdaptiveProbes == 0u)
        recordAllocateAdaptiveProbes(cmd);
    recordPrepareProbeProcessing(cmd);
    recordReprojectProbeHistory(cmd);
    recordAllocateProbeUpdateRays(cmd);
    recordSampleProbeUpdateRays(cmd);
    recordTraceProbeUpdateRays(cmd);
    recordResolveRayDepths(cmd);
    recordResolveHitLightingFromScreenHistory(cmd);
    // The hash grid commands need this frame's hash grid tables (Stage 2); see the header.
    if (hashGridActive)
    {
        recordShadeHits(cmd);
        recordResolveFromCells(cmd);
    }
    // The probe update in every Stage 3 frame (also with Stage 2 off; see the header).
    recordUpdateProbes(cmd);
    recordFilterProbes(cmd);
    recordPadProbeTextureEdges(cmd);
}

void GIProbeStage::recordGenerate(VkCommandBuffer cmd, uint32_t counter, uint32_t slot, uint32_t limit) const
{
    GIIndirectArgsRequest request{};
    request.sourceCounter = counter;
    request.slot = slot;
    request.limit = limit;
    giRecordGenerateDispatchIndirect(cmd, generateDispatchIndirectPipeline, barriers, request);
}

uint32_t GIProbeStage::probeUpdateRayCapacity() const
{
    const size_t probeRays = static_cast<size_t>(resources.bufferElementCount(GIBuf::PROBE_UPDATE_RAY_DEPTH));
    return static_cast<uint32_t>(std::min<size_t>(probeRays, resources.getRayQueueCapacity()));
}

void GIProbeStage::recordAllocateUniformProbes(VkCommandBuffer cmd) const
{
    // SSRC_AllocateUniformProbes: one lane per 16x16 tile, no push constants.
    allocateUniformProbesPipeline->bindPipeline(cmd);
    barriers.dispatch(cmd, giDivRoundUp(uniforms.ssrcNumUniformScreenProbes, WAVE_SIZE));
    // Probe headers [cur] and tile_adaptive_probe_count[cur] -> SSRC_PrepareProbeProcessing onwards.
    barriers.cc(cmd);
}

void GIProbeStage::recordAllocateAdaptiveProbes(VkCommandBuffer cmd) const
{
    // SSRC_AllocateAdaptiveProbes: layer L has (4 << 2L) candidates per uniform probe (2 x 2 and
    // 4 x 4 per 16x16 tile), one lane each; arg0 = L. Layer 1's interpolation weights search the
    // adaptive probes of layer 0, so each layer ends with a CC. At most 16 x uniform / 32 =
    // uniform / 2 groups (the workgroup count init check covers the layer-1 count).
    allocateAdaptiveProbesPipeline->bindPipeline(cmd);
    for (uint32_t layer = 0; layer < SSRC_MAX_ADAPTIVE_PROBE_LAYERS; ++layer)
    {
        GIPushConstants pc{};
        pc.arg0 = layer;
        allocateAdaptiveProbesPipeline->pushConstants(cmd, &pc);
        const uint32_t candidates = (4u << (layer * 2u)) * uniforms.ssrcNumUniformScreenProbes;
        barriers.dispatch(cmd, giDivRoundUp(candidates, WAVE_SIZE));
        // tile_adaptive_probe_count / _index [cur], adaptive probe headers [cur] and
        // ADAPTIVE_PROBE_COUNT -> layer 1, SSRC_PrepareProbeProcessing onwards.
        barriers.cc(cmd);
    }
}

void GIProbeStage::recordPrepareProbeProcessing(VkCommandBuffer cmd) const
{
    // SSRC_PrepareProbeProcessing: one thread writes gIndirectArgs[PG] (one group per probe) and
    // [PL] (one lane per probe) and clamps ADAPTIVE_PROBE_COUNT.
    prepareProbeProcessingPipeline->bindPipeline(cmd);
    barriers.dispatch(cmd, 1);
    // PG / PL -> the indirect dispatches of the PG / PL kernels; ADAPTIVE_PROBE_COUNT -> the kernels.
    barriers.ci(cmd);
}

void GIProbeStage::recordReprojectProbeHistory(VkCommandBuffer cmd) const
{
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();

    // SSRC_ReprojectProbeHistory: one 32-lane group per probe (indirect PG, written by
    // SSRC_PrepareProbeProcessing), no push constants. Reads the probe headers [cur] of
    // SSRC_AllocateUniformProbes, the [prev] probe headers,
    // probe_color and adaptive probe tables of the previous GI frame (this frame's descriptor
    // set binds them as the _PREV copies) and UB.PreviousMainCamera / SSRC_PreviousTileJitter-
    // FrameSeed. The frame-begin barrier orders its writes after last frame's reads of probe_history_trust and of
    // this copy of probe_color.
    giRecordDispatchIndirect(cmd, *reprojectProbeHistoryPipeline, barriers, indirectArgs, GI_INDIRECT_SLOT_PG,
                             GIPushConstants{});
    // probe_history_trust -> SSRC_AllocateProbeUpdateRays, SSRC_UpdateProbes, SSRC_FilterProbes;
    // reprojected probe_color[cur] -> SSRC_SampleProbeUpdateRays, SSRC_UpdateProbes.
    barriers.cc(cmd);
}

void GIProbeStage::recordAllocateProbeUpdateRays(VkCommandBuffer cmd) const
{
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();

    // SSRC_AllocateProbeUpdateRays: one lane per probe (indirect PL), no push constants.
    giRecordDispatchIndirect(cmd, *allocateProbeUpdateRaysPipeline, barriers, indirectArgs, GI_INDIRECT_SLOT_PL,
                             GIPushConstants{});
    barriers.cc(cmd); // probe_update_ray_counts -> GIScanSum

    // GIScanSum: exclusive scan of probe_update_ray_counts + CC. The element count is the buffer
    // length (max_num_probes + 2): the
    // probe count is only known on the GPU. SSRC_SetRayCounts reads the offset past the last
    // probe, which entries beyond the probes cannot change.
    const uint32_t scanElements = static_cast<uint32_t>(resources.bufferElementCount(GIBuf::PROBE_UPDATE_RAY_COUNTS));
    giRecordScanSum(cmd, scanSumPipeline, barriers, scanElements);

    // SSRC_SetRayCounts: total update rays clamped to UB.MaxNumProbeUpdateRays -> PROBE_ALL_UPDATE_RAY_COUNT,
    // RAY_TO_TRACE_COUNT_p and RAY_COUNT; unclamped total -> STAT_PROBE_RAYS_REQUESTED.
    GIPushConstants pc{};
    pc.arg0 = rayListParity.p;
    setRayCountsPipeline->bindPipeline(cmd);
    setRayCountsPipeline->pushConstants(cmd, &pc);
    barriers.dispatch(cmd, 1);
    barriers.cc(cmd);
}

void GIProbeStage::recordSampleProbeUpdateRays(VkCommandBuffer cmd) const
{
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();

    // SSRC_SampleProbeUpdateRays: one 32-lane group per probe (indirect PG), arg0 = ray list parity p.
    GIPushConstants pc{};
    pc.arg0 = rayListParity.p;
    giRecordDispatchIndirect(cmd, *sampleProbeUpdateRaysPipeline, barriers, indirectArgs, GI_INDIRECT_SLOT_PG, pc);
    // Ray queue (direction, flags, UV position, result), ray list p, probe_update_ray_probe /
    // _direction / _result -> the trace commands.
    barriers.cc(cmd);
}

void GIProbeStage::recordTraceProbeUpdateRays(VkCommandBuffer cmd)
{
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();
    // List p is the identity list of SSRC_SampleProbeUpdateRays (RAY_TO_TRACE_COUNT_p =
    // PROBE_ALL_UPDATE_RAY_COUNT).
    const uint32_t p0 = rayListParity.p;

    // Generate PR_SSRT: ceil(PROBE_ALL_UPDATE_RAY_COUNT / 32) groups + CI.
    {
        GIIndirectArgsRequest request{};
        request.sourceCounter = GI_COUNTER_PROBE_ALL_UPDATE_RAY_COUNT;
        request.slot = GI_INDIRECT_SLOT_PR_SSRT;
        request.limit = probeUpdateRayCapacity();
        giRecordGenerateDispatchIndirect(cmd, generateDispatchIndirectPipeline, barriers, request);
    }

    // TraceRaysInScreenSpaceForSSRC: screen trace of list p; arg1 = 1 ("do not trace") while
    // use_ssrt is off, so that CompactRayTraces hands every valid ray to ray query.
    {
        GIPushConstants pc{};
        pc.arg0 = p0;
        pc.arg1 = config.useSsrt ? 0u : 1u;
        giRecordDispatchIndirect(cmd, *traceRaysInScreenSpaceForSSRCPipeline, barriers, indirectArgs,
                                 GI_INDIRECT_SLOT_PR_SSRT, pc);
        // ray_to_trace_flags, probe_update_ray_result (bBypass) -> CompactRayTraces,
        // TraceProbeUpdateRays, SSRC_ResolveRayDepths.
        barriers.cc(cmd);
    }

    // Generate PR_COMPACT (clears RAY_TO_TRACE_COUNT_{p+1}) + CI, CompactRayTraces: rays without
    // the hit bit -> list p + 1, + CC; p += 1.
    giRecordCompactRayTraces(cmd, compactRayTracesPipeline, generateDispatchIndirectPipeline, barriers, indirectArgs,
                             GI_INDIRECT_SLOT_PR_COMPACT, resources.getRayQueueCapacity(), rayListParity);

    // Generate PR_TRACE: ceil(RAY_TO_TRACE_COUNT_p / 32) groups of the compacted list + CI.
    const uint32_t p = rayListParity.p;
    {
        GIIndirectArgsRequest request{};
        request.sourceCounter = GI_COUNTER_RAY_TO_TRACE_COUNT_0 + p;
        request.slot = GI_INDIRECT_SLOT_PR_TRACE;
        request.limit = resources.getRayQueueCapacity();
        giRecordGenerateDispatchIndirect(cmd, generateDispatchIndirectPipeline, barriers, request);
    }

    // TraceProbeUpdateRays: ray query closest hit of the compacted list p -> ray_to_trace_flags (hit bit + hit
    // distance) and, for hits, ray_to_trace_result (cached material, hit normal) + CC.
    {
        GIPushConstants pc{};
        pc.arg0 = p;
        giRecordDispatchIndirect(cmd, *traceProbeUpdateRaysPipeline, barriers, indirectArgs, GI_INDIRECT_SLOT_PR_TRACE,
                                 pc);
        barriers.cc(cmd); // ray_to_trace_flags / _result -> SSRC_ResolveRayDepths onwards
    }
}

void GIProbeStage::recordResolveRayDepths(VkCommandBuffer cmd) const
{
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();

    // Generate PR_DEPTH: ceil(PROBE_ALL_UPDATE_RAY_COUNT / 32) groups + CI: every update ray,
    // before compaction.
    {
        GIIndirectArgsRequest request{};
        request.sourceCounter = GI_COUNTER_PROBE_ALL_UPDATE_RAY_COUNT;
        request.slot = GI_INDIRECT_SLOT_PR_DEPTH;
        request.limit = probeUpdateRayCapacity();
        giRecordGenerateDispatchIndirect(cmd, generateDispatchIndirectPipeline, barriers, request);
    }

    // SSRC_ResolveRayDepths: one lane per update ray (ray index = thread index), no push constants.
    giRecordDispatchIndirect(cmd, *resolveRayDepthsPipeline, barriers, indirectArgs, GI_INDIRECT_SLOT_PR_DEPTH,
                             GIPushConstants{});
    barriers.cc(cmd); // probe_update_ray_depth -> the hit resolve commands
}

void GIProbeStage::recordResolveHitLightingFromScreenHistory(VkCommandBuffer cmd) const
{
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();
    // List p: compacted by CompactRayTraces, traced by ray query in TraceProbeUpdateRays.
    const uint32_t p = rayListParity.p;

    // Generate PR_SCREEN_HISTORY: ceil(RAY_TO_TRACE_COUNT_p / 32) groups + CI: only the rays
    // the screen trace did not resolve.
    recordGenerate(cmd, GI_COUNTER_RAY_TO_TRACE_COUNT_0 + p, GI_INDIRECT_SLOT_PR_SCREEN_HISTORY,
                   resources.getRayQueueCapacity());

    // SSRC_ResolveHitLightingFromScreenHistory: one lane per entry of list p, arg0 = p.
    GIPushConstants pc{};
    pc.arg0 = p;
    giRecordDispatchIndirect(cmd, *resolveHitLightingFromScreenHistoryPipeline, barriers, indirectArgs,
                             GI_INDIRECT_SLOT_PR_SCREEN_HISTORY, pc);
    // probe_update_ray_result (history / sky radiance, bBypass), hit_shade_list and
    // PROBE_HIT_SHADE_COUNT -> the hash grid commands.
    barriers.cc(cmd);
}

void GIProbeStage::recordShadeHits(VkCommandBuffer cmd) const
{
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();
    const uint32_t p = rayListParity.p;
    GIPushConstants pc{};
    pc.arg0 = p;

    // Generate PR_SAMPLE_LIGHT: ceil(PROBE_HIT_SHADE_COUNT / 32) groups, the tile count before
    // allocation HASH_ACTIVE_TILE_COUNT_{FrameParity} -> HASH_ACTIVE_TILE_COUNT_BEFORE_ALLOC,
    // RAY_TO_TRACE_COUNT_p -> 0 for the shadow rays of SSRC_SampleLightRays, + CI.
    {
        GIIndirectArgsRequest request{};
        request.sourceCounter = GI_COUNTER_PROBE_HIT_SHADE_COUNT;
        request.slot = GI_INDIRECT_SLOT_PR_SAMPLE_LIGHT;
        request.limit = probeUpdateRayCapacity(); // hit shade list = max_num_probe_update_rays entries
        request.copyTarget = GI_COUNTER_HASH_ACTIVE_TILE_COUNT_BEFORE_ALLOC;
        request.copySource = GI_COUNTER_HASH_ACTIVE_TILE_COUNT_0 + (uniforms.frameParity & 1u);
        request.clearTarget = GI_COUNTER_RAY_TO_TRACE_COUNT_0 + p;
        giRecordGenerateDispatchIndirect(cmd, generateDispatchIndirectPipeline, barriers, request);
    }

    // SSRC_SampleLightRays: one lane per hit shade entry: tile allocation, light sample, one
    // shadow ray each.
    giRecordDispatchIndirect(cmd, *ssrcSampleLightRaysPipeline, barriers, indirectArgs,
                             GI_INDIRECT_SLOT_PR_SAMPLE_LIGHT, pc);
    // Ray queue, DI ray buffers, RAY_TO_TRACE_COUNT_p, resolve_bucket_and_cell_offset, bucket
    // table, tile lists and counters -> the tile clear onwards.
    barriers.cc(cmd);

    // SSRC_PrepareClearNewHashGridTileCells + CI, SSRC_ClearNewHashGridTileCells + CC: clear the
    // cells of the tiles SSRC_SampleLightRays allocated.
    hashGridStage.recordClearNewTiles(cmd);

    // Generate PR_SHADOW: ceil(RAY_TO_TRACE_COUNT_p / 32) groups + CI.
    recordGenerate(cmd, GI_COUNTER_RAY_TO_TRACE_COUNT_0 + p, GI_INDIRECT_SLOT_PR_SHADOW, probeUpdateRayCapacity());

    // TraceShadowRaysNoIndirection: ray query visibility, ray index = thread index.
    giRecordDispatchIndirect(cmd, *traceShadowRaysNoIndirectionPipeline, barriers, indirectArgs,
                             GI_INDIRECT_SLOT_PR_SHADOW, pc);
    barriers.cc(cmd); // ray_to_trace_flags -> SSRC_ResolveHitDirectLightingFromTraceResult

    // Generate PR_RESOLVE_DI: same count + CI.
    recordGenerate(cmd, GI_COUNTER_RAY_TO_TRACE_COUNT_0 + p, GI_INDIRECT_SLOT_PR_RESOLVE_DI,
                   probeUpdateRayCapacity());

    // SSRC_ResolveHitDirectLightingFromTraceResult: direct light of the hits -> update_cell_value_X (atomic fixed point),
    // update_tile_list, bypassed results.
    giRecordDispatchIndirect(cmd, *resolveHitDirectLightingPipeline, barriers, indirectArgs,
                             GI_INDIRECT_SLOT_PR_RESOLVE_DI, pc);
    // Atomic adds -> SSRC_FilterHashGrids; update_tile_list / HASH_UPDATE_TILE_COUNT -> the
    // HG_FILTER generate.
    barriers.cc(cmd);
}

void GIProbeStage::recordResolveFromCells(VkCommandBuffer cmd) const
{
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();

    // HG_FILTER generate + CI, SSRC_FilterHashGrids + CC: temporal blend and mip filter of the
    // touched tiles (filter before the cell queries).
    hashGridStage.recordFilter(cmd);

    // Generate PR_RESOLVE_CELLS: ceil(PROBE_HIT_SHADE_COUNT / 32) groups + CI.
    recordGenerate(cmd, GI_COUNTER_PROBE_HIT_SHADE_COUNT, GI_INDIRECT_SLOT_PR_RESOLVE_CELLS, probeUpdateRayCapacity());

    // SSRC_ResolveProbeUpdateRayRadianceFromCells: filtered cell radiance ->
    // probe_update_ray_result of the rays that use the cache.
    giRecordDispatchIndirect(cmd, *resolveRadianceFromCellsPipeline, barriers, indirectArgs,
                             GI_INDIRECT_SLOT_PR_RESOLVE_CELLS, GIPushConstants{});
    barriers.cc(cmd); // probe_update_ray_result -> SSRC_UpdateProbes
}

void GIProbeStage::recordUpdateProbes(VkCommandBuffer cmd) const
{
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();

    // SSRC_UpdateProbes: one 32-lane group per probe (indirect PG, written by
    // SSRC_PrepareProbeProcessing), no push constants. Reads the update ray results of the
    // resolve kernels (the CC after the cell resolve, or after the screen history resolve while
    // Stage 2 is off), directions and offsets of GIScanSum / SSRC_SampleProbeUpdateRays, depths
    // of SSRC_ResolveRayDepths, PROBE_ALL_UPDATE_RAY_COUNT of SSRC_SetRayCounts and
    // probe_history_trust of SSRC_ReprojectProbeHistory.
    giRecordDispatchIndirect(cmd, *updateProbesPipeline, barriers, indirectArgs, GI_INDIRECT_SLOT_PG,
                             GIPushConstants{});
    barriers.cc(cmd); // probe_color[cur] -> SSRC_FilterProbes
}

void GIProbeStage::recordFilterProbes(VkCommandBuffer cmd) const
{
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();

    // SSRC_FilterProbes: one 32-lane group per probe, uniform and adaptive (indirect PG, written
    // by SSRC_PrepareProbeProcessing), no push constants. Dispatching every probe gives the
    // adaptive probes their SH as well (see SSRC_FilterProbes).
    giRecordDispatchIndirect(cmd, *filterProbesPipeline, barriers, indirectArgs, GI_INDIRECT_SLOT_PG,
                             GIPushConstants{});
    // probe_SH_coefficients_R/G/B, probe_irradiance -> SSRC_Integrate. SSRC_PadProbeTextureEdges
    // and Stage 4's clear (transfer clears of other images) sit in between and do not break this
    // ordering: a CC covers every later compute read. The filtered texels go to
    // probe_color[prev], which is the next frame's [cur]: its SSRC_ReprojectProbeHistory (rewrite
    // for probes with history) and SSRC_SampleProbeUpdateRays (importance sampling of probes
    // without history) are ordered after this write by this CC and the next frame-begin barrier.
    barriers.cc(cmd);
}

void GIProbeStage::recordPadProbeTextureEdges(VkCommandBuffer cmd) const
{
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();

    // SSRC_PadProbeTextureEdges: one 32-lane group per probe, uniform and adaptive (indirect PG,
    // written by SSRC_PrepareProbeProcessing), no push constants. Reads probe_color[cur] of
    // SSRC_UpdateProbes (CCs after SSRC_UpdateProbes and SSRC_FilterProbes) and the probe headers
    // [cur]; writes each valid probe's 10 x 10 probe_sample_color block. Last frame's
    // SSRC_Integrate sampled the block; the frame-begin barrier orders this write after that read.
    giRecordDispatchIndirect(cmd, *padProbeTextureEdgesPipeline, barriers, indirectArgs, GI_INDIRECT_SLOT_PG,
                             GIPushConstants{});
    // probe_sample_color -> SSRC_Integrate (sampled through g_ProbeSampleColorTexture; the
    // CC's SHADER_READ covers sampled reads).
    barriers.cc(cmd);
}

void GIProbeStage::drawUI(GIPanelContext &panel)
{
    GIConfig &c = panel.config;
    GITunables &t = c.tunables;
    // use_adaptive_probes: UB.SSRC_NoAdaptiveProbes gates SSRC_AllocateAdaptiveProbes and selects
    // the trust-based update ray counts of SSRC_AllocateProbeUpdateRays. History stays valid in
    // both directions: SSRC_AllocateUniformProbes clears
    // tile_adaptive_probe_count[cur] in every frame, so the first frame after switching on
    // reprojects from a [prev] table without adaptive probes, and the first frame after
    // switching off still reprojects from the previous frame's adaptive probes, whose headers,
    // texels and tables that frame wrote completely.
    if (giPanelCheckbox("use_adaptive_probes", c.useAdaptiveProbes,
                        "UB.SSRC_NoAdaptiveProbes = !value: record SSRC_AllocateAdaptiveProbes (2 layers) and "
                        "give each probe a trust-based update ray count (SSRC_AllocateProbeUpdateRays). JSON default "
                        "false"))
        panel.imageParamChanged();
    // fixed_rays_per_probe in waves of 32 (UB.SSRC_BaseUpdateRayWaves).
    uint32_t waves = c.fixedRaysPerProbe / WAVE_SIZE;
    if (giPanelSliderUint("fixed_rays_per_probe", waves, kGIFixedRayWavesRange,
                          "UB.SSRC_BaseUpdateRayWaves = value / 32: update rays per valid probe with "
                          "use_adaptive_probes off, the count of a fully trusted probe with it on. A multiple "
                          "of 32 in [32, 128] (JSON validation); JSON default 64",
                          "%u x 32 rays"))
    {
        c.fixedRaysPerProbe = waves * WAVE_SIZE;
        panel.imageParamChanged();
    }
    if (giPanelCheckbox("SSRC_NoImportanceSampling", t.ssrcNoImportanceSampling,
                        "UB.SSRC_NoImportanceSampling: SSRC_SampleProbeUpdateRays samples the hemisphere "
                        "uniformly instead of importance sampling probe_color. Default false"))
        panel.imageParamChanged();
    if (giPanelCheckbox("SSRC_ProbeFiltering", t.ssrcProbeFiltering,
                        "UB.SSRC_ProbeFiltering: spatial filter of the probe texels in SSRC_FilterProbes "
                        "before the SH projection. Default true"))
        panel.imageParamChanged();
    if (giPanelSliderFloat("SSRC_ProbeTemporalBlendFactor", t.ssrcProbeTemporalBlendFactor,
                           kGISSRCProbeTemporalBlendFactorRange, "%.3f",
                           "UB.SSRC_ProbeTemporalBlendFactor: SSRC_UpdateProbes keeps min(trust, this) of the "
                           "reprojected history. Default 0.75, range [0.5, 1]"))
        panel.imageParamChanged();
    if (giPanelSliderFloat("II_SecondaryVertexNormalOffset", t.iiSecondaryVertexNormalOffset,
                           kGIIISecondaryVertexNormalOffsetRange, "%.4f",
                           "UB.II_SecondaryVertexNormalOffset: SSRC_SampleLightRays moves an update ray hit "
                           "this far along its normal before it spawns the shadow ray and looks up the hash grid "
                           "cell (also the hash_grid_cells debug channel). Default 0.01, range [0, 0.5]"))
        panel.imageParamChanged();
    ImGui::TextDisabled("Limits (read-only): max_num_probes %u (%u uniform + at most %u adaptive), "
                        "max_num_probe_update_rays %u",
                        config.maxNumProbes, uniforms.ssrcNumUniformScreenProbes, uniforms.ssrcMaxNumAdaptiveProbes,
                        config.maxNumProbeUpdateRays);

    if (ImGui::TreeNode("Kernels"))
    {
        drawKernelRows();
        ImGui::TreePop();
    }
    if (!enabled)
        ImGui::TextDisabled("Off: no Stage 3 command recorded; probe textures, probe_history_trust and update ray "
                            "buffers keep their last contents");
}

void GIProbeStage::drawKernelRows() const
{
    // One line per row (group) in recording order; indirect rows name their gIndirectArgs slot.
    // Their group counts follow the GPU counts of the frame and are not known on the CPU.
    const VkExtent2D probeMap = resources.getProbeMapExtent();
    ImGui::Text("SSRC_AllocateUniformProbes: %u probes (%d x %d tiles of 16 x 16), %u groups of 32; probe "
                "map %u x %u",
                uniforms.ssrcNumUniformScreenProbes, uniforms.tileDimensions.x, uniforms.tileDimensions.y,
                giDivRoundUp(uniforms.ssrcNumUniformScreenProbes, WAVE_SIZE), probeMap.width, probeMap.height);
    if (uniforms.ssrcNoAdaptiveProbes == 0u)
        ImGui::Text("SSRC_AllocateAdaptiveProbes: layer 0 (8 px) %u groups, layer 1 (4 px) %u groups; at most "
                    "%u adaptive probes (max_num_probes - uniform)",
                    giDivRoundUp(4u * uniforms.ssrcNumUniformScreenProbes, WAVE_SIZE),
                    giDivRoundUp(16u * uniforms.ssrcNumUniformScreenProbes, WAVE_SIZE),
                    uniforms.ssrcMaxNumAdaptiveProbes);
    else
        ImGui::TextDisabled("SSRC_AllocateAdaptiveProbes: off (use_adaptive_probes), uniform probes only");
    ImGui::Text("SSRC_PrepareProbeProcessing: 1 thread -> slots PG (group per probe), PL (lane per probe)");
    ImGui::Text("SSRC_ReprojectProbeHistory (indirect PG): [prev] probes -> probe_history_trust, reprojected "
                "probe_color%s",
                uniforms.ssrcResetCache != 0u ? " (SSRC_ResetCache: every trust 0 this frame)" : "");
    if (uniforms.ssrcNoAdaptiveProbes != 0u)
        ImGui::Text("SSRC_AllocateProbeUpdateRays (indirect PL): fixed %u rays per valid probe "
                    "(fixed_rays_per_probe)",
                    uniforms.ssrcBaseUpdateRayWaves * WAVE_SIZE);
    else if (uniforms.ssrcResetCache != 0u)
        ImGui::Text("SSRC_AllocateProbeUpdateRays (indirect PL): trust-based, SSRC_ResetCache: %u rays per "
                    "valid probe",
                    static_cast<uint32_t>(WAVE_SIZE));
    else
        ImGui::Text("SSRC_AllocateProbeUpdateRays (indirect PL): trust-based, %u (trust 1) - %u (trust 0) rays "
                    "per valid probe",
                    uniforms.ssrcBaseUpdateRayWaves * WAVE_SIZE,
                    static_cast<uint32_t>(SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE));
    ImGui::Text("GIScanSum: 1 group, %u elements",
                static_cast<uint32_t>(resources.bufferElementCount(GIBuf::PROBE_UPDATE_RAY_COUNTS)));
    ImGui::Text("SSRC_SetRayCounts: update ray cap %u (max_num_probe_update_rays)",
                uniforms.maxNumProbeUpdateRays);
    ImGui::Text("SSRC_SampleProbeUpdateRays (indirect PG): %s",
                uniforms.ssrcNoImportanceSampling != 0u
                    ? "uniform hemisphere (SSRC_NoImportanceSampling)"
                    : "importance sampled from probe_color[cur] (reprojected history; trust 0: last frame's "
                      "SSRC_FilterProbes store)");
    if (config.useSsrt)
        ImGui::Text("Update ray trace: SSRT -> CompactRayTraces -> ray query (indirect PR_SSRT, PR_COMPACT, PR_TRACE)");
    else
        ImGui::Text("Update ray trace, use_ssrt off: SSRT in \"do not trace\" mode, CompactRayTraces, every ray traced by "
                    "ray query (indirect PR_SSRT, PR_COMPACT, PR_TRACE)");
    ImGui::Text("SSRC_ResolveRayDepths: every update ray (indirect PR_DEPTH)");
    ImGui::Text("SSRC_ResolveHitLightingFromScreenHistory: screen history / sky, other hits -> hit "
                "shade list (indirect PR_SCREEN_HISTORY)");
    if (hashGridActive)
    {
        ImGui::Text("SSRC_SampleLightRays: tile allocation, light sample, one shadow ray per hit "
                    "(indirect PR_SAMPLE_LIGHT)");
        ImGui::Text("Stage 2 ClearNewHashGridTileCells: new tiles' cells -> 0 (indirect HG_CLEAR_NEW)");
        ImGui::Text("TraceShadowRaysNoIndirection (indirect PR_SHADOW)");
        ImGui::Text("SSRC_ResolveHitDirectLightingFromTraceResult: atomic adds into the cells "
                    "(indirect PR_RESOLVE_DI)");
        ImGui::Text("Stage 2 FilterHashGrids: one 8 x 8 group per touched tile (indirect HG_FILTER)");
        ImGui::Text("SSRC_ResolveProbeUpdateRayRadianceFromCells (indirect PR_RESOLVE_CELLS)");
    }
    else
    {
        ImGui::TextDisabled("Hash grid commands (hit shading, hash grid accumulation, filter, cell resolve): not recorded "
                            "while Stage 2 is off; the hash grid stays untouched, hits off the screen history "
                            "reach the probes with radiance 0");
    }
    ImGui::Text("SSRC_UpdateProbes (indirect PG): mean of the written update rays per 8 x 8 probe texel, "
                "blended with the reprojected history by min(trust, %.2f)",
                uniforms.ssrcProbeTemporalBlendFactor);
    ImGui::Text("SSRC_FilterProbes (indirect PG, uniform and adaptive probes): SH2 projection, spatial "
                "filter %s",
                uniforms.ssrcProbeFiltering != 0u ? "on" : "off");
    ImGui::Text("SSRC_PadProbeTextureEdges (indirect PG): probe_color[cur] -> 10 x 10 probe_sample_color "
                "blocks, border = nearest edge texel");
    ImGui::TextDisabled("Barriers: tile clear -> adds -> filter -> cell queries, one CC each");
    ImGui::TextDisabled("SSRC_ResetCache = 1 in frames without valid history: no probe reuses history");
    ImGui::TextDisabled("GPU time of this Stage includes the Stage 2 tile clear and filter kernels");
    ImGui::TextDisabled("SSRC_SampleLightRays' shadow rays are not counted in STAT_RAYS_REQUESTED (one batch per "
                        "frame)");
}
