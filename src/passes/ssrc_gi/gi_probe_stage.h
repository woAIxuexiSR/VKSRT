#pragma once
// GIProbeStage: Stage 3, the screen-space radiance cache probes: probe placement, history
// reprojection, update ray tracing and shading (screen history, light sampling, hash grid
// cache), probe update, filtering and padding.
//
//   kernel / operation             group  dispatch                               barrier after
//   SSRC_AllocateUniformProbes     W      ceil(SSRC_NumUniformScreenProbes / 32)  CC (probe screen coords /
//                                         (3600 probes, 113 groups at 720p)       depth / position / normal
//                                                                                 [cur], tile adaptive
//                                                                                 probe count [cur])
//   SSRC_AllocateAdaptiveProbes    W      only while use_adaptive_probes          CC after each layer
//                                         (UB.SSRC_NoAdaptiveProbes = 0): direct, (tile_adaptive_probe_count /
//                                         arg0 = 0, ceil(4 x uniform / 32) groups _index [cur], adaptive
//                                         (450 at 720p), then arg0 = 1,           probe headers [cur],
//                                         ceil(16 x uniform / 32) (1800)          ADAPTIVE_PROBE_COUNT)
//                                         Off: not recorded, ADAPTIVE_PROBE_COUNT stays at the 0 of
//                                         GIClearCounters
//   SSRC_PrepareProbeProcessing    1      direct, 1 group                         CI (PG, PL,
//                                                                                 ADAPTIVE_PROBE_COUNT)
//   SSRC_ReprojectProbeHistory     W      indirect PG (one group per probe)       CC (probe_history_trust,
//                                                                                 probe_color[cur])
//   SSRC_AllocateProbeUpdateRays   W      indirect PL (one lane per probe)        CC (probe_update_ray_counts)
//   GIScanSum                      Flat1D direct, 1 group of GI_SCAN_THREADS;     CC (probe_update_ray_offsets,
//                                         element count = buffer length           PROBE_UPDATE_RAY_REDUCE_COUNT)
//                                         (max_num_probes + 2, giRecordScanSum)
//   SSRC_SetRayCounts              1      direct, 1 group, arg0 = p               CC (PROBE_ALL_UPDATE_RAY_COUNT,
//                                                                                 RAY_TO_TRACE_COUNT_p,
//                                                                                 RAY_COUNT,
//                                                                                 STAT_PROBE_RAYS_REQUESTED)
//   SSRC_SampleProbeUpdateRays     W      indirect PG (one group per probe),      CC (ray queue, ray list p,
//                                         arg0 = p                                probe_update_ray_probe /
//                                                                                 _direction / _result)
//   generate PR_SSRT               1      PROBE_ALL_UPDATE_RAY_COUNT -> PR_SSRT   CI
//   TraceRaysInScreenSpaceForSSRC  W      indirect PR_SSRT, arg0 = p, arg1 =      CC (flags, probe update
//                                         !use_ssrt ("do not trace")              ray result bBypass)
//   generate PR_COMPACT            1      RAY_TO_TRACE_COUNT_p -> PR_COMPACT,     CI
//                                         clear RAY_TO_TRACE_COUNT_{p+1}
//   CompactRayTraces               W      indirect PR_COMPACT, arg0 = p; p += 1   CC (list p + 1, count)
//   generate PR_TRACE              1      RAY_TO_TRACE_COUNT_p -> PR_TRACE        CI
//   TraceProbeUpdateRays           W      indirect PR_TRACE, arg0 = p             CC (flags, ray_to_trace_result)
//   generate PR_DEPTH              1      PROBE_ALL_UPDATE_RAY_COUNT -> PR_DEPTH  CI
//   SSRC_ResolveRayDepths          W      indirect PR_DEPTH (every update ray)    CC (probe_update_ray_depth)
//   generate PR_SCREEN_HISTORY     1      RAY_TO_TRACE_COUNT_p ->                 CI
//                                         PR_SCREEN_HISTORY
//   SSRC_ResolveHitLightingFrom-   W      indirect PR_SCREEN_HISTORY, arg0 = p    CC (probe_update_ray_result,
//   ScreenHistory                                                                 hit_shade_list,
//                                                                                 PROBE_HIT_SHADE_COUNT)
//   ---- hash grid commands, only while Stage 2 is active (setHashGridActive) ----
//   generate PR_SAMPLE_LIGHT       1      PROBE_HIT_SHADE_COUNT -> PR_SAMPLE_LIGHT, CI
//                                         copy HASH_ACTIVE_TILE_COUNT_{FrameParity}
//                                         -> HASH_ACTIVE_TILE_COUNT_BEFORE_ALLOC,
//                                         clear RAY_TO_TRACE_COUNT_p
//   SSRC_SampleLightRays           W      indirect PR_SAMPLE_LIGHT, arg0 = p      CC (ray queue, DI ray
//                                                                                 buffers, resolve_bucket_
//                                                                                 and_cell_offset, hash
//                                                                                 grid tables and lists)
//   SSRC_PrepareClearNewHashGridTileCells, SSRC_ClearNewHashGridTileCells:
//        GIHashGridStage::recordClearNewTiles (CI, CC; clear before the adds of
//        SSRC_ResolveHitDirectLightingFromTraceResult)
//   generate PR_SHADOW             1      RAY_TO_TRACE_COUNT_p -> PR_SHADOW       CI
//   TraceShadowRaysNoIndirection   W      indirect PR_SHADOW, arg0 = p            CC (flags)
//   generate PR_RESOLVE_DI         1      RAY_TO_TRACE_COUNT_p -> PR_RESOLVE_DI   CI
//   SSRC_ResolveHitDirectLighting- W      indirect PR_RESOLVE_DI, arg0 = p        CC (update_cell_value_X,
//   FromTraceResult                                                               update_tile_list,
//                                                                                 HASH_UPDATE_TILE_COUNT,
//                                                                                 probe_update_ray_result)
//   generate HG_FILTER, SSRC_FilterHashGrids: GIHashGridStage::recordFilter (CI, CC; adds before
//        the filter, filter before the cell queries)
//   generate PR_RESOLVE_CELLS      1      PROBE_HIT_SHADE_COUNT -> PR_RESOLVE_CELLS CI
//   SSRC_ResolveProbeUpdateRay-    W      indirect PR_RESOLVE_CELLS               CC (probe_update_ray_result)
//   RadianceFromCells
//   ---- probe update, in every Stage 3 frame, also while Stage 2 is off ----
//   SSRC_UpdateProbes              W      indirect PG (one group per probe)       CC (probe_color[cur])
//   SSRC_FilterProbes              W      indirect PG (one group per probe,       CC (SH coefficients,
//                                         adaptive probes included)               probe_irradiance,
//                                                                                 probe_color[prev])
//   SSRC_PadProbeTextureEdges      W      indirect PG (one group per probe)       CC (probe_sample_color)
// The PR_COMPACT generate and CompactRayTraces are one giRecordCompactRayTraces call
// (gi_kernels.h). Every generate row clamps to the capacity of what its counter indexes: the
// update ray count (PR_SSRT, PR_DEPTH) to the probe update ray buffers and the ray queue, the
// list counts (PR_COMPACT, PR_TRACE, PR_SCREEN_HISTORY) to the ray queue, the hit shade count
// (PR_SAMPLE_LIGHT, PR_RESOLVE_CELLS) and the shadow ray count (PR_SHADOW, PR_RESOLVE_DI) to the
// probe update ray buffers and the ray queue (probeUpdateRayCapacity). SSRC_SetRayCounts already
// clamped the update ray count to UB.MaxNumProbeUpdateRays <= all of them, and every later count
// is bounded by it (hit shade entries are a subset of the update rays, SSRC_SampleLightRays
// spawns one shadow ray per entry), so the clamps never act.
//
// Ray list parity after the compaction: SSRC_ResolveHitLightingFromScreenHistory and its
// generate read list p (the compacted list); the PR_SAMPLE_LIGHT generate clears
// RAY_TO_TRACE_COUNT_p, SSRC_SampleLightRays counts its shadow rays there (no list entries: ray
// index = thread index in TraceShadowRaysNoIndirection /
// SSRC_ResolveHitDirectLightingFromTraceResult), and p does not advance again in Stage 3.
//
// Hash grid ordering: SSRC_SampleLightRays allocates tiles and its CC makes the allocation
// visible to SSRC_PrepareClearNewHashGridTileCells; SSRC_ClearNewHashGridTileCells clears the
// new tiles' cells and its CC orders the clear before the atomic adds of
// SSRC_ResolveHitDirectLightingFromTraceResult (the shadow ray commands in between do not touch
// the cells); the CC after the adds orders them and update_tile_list before the filter; the CC
// after SSRC_FilterHashGrids orders the filtered cell_value before the queries of
// SSRC_ResolveProbeUpdateRayRadianceFromCells. Every indirect dispatch follows the CI of its
// generate row. With all_barriers_full every one of these is a FULL barrier, plus one after each
// command.
//
// Stage 2 off: the hash grid commands allocate tiles in and read the bucket table that Stage 2
// rebuilds every frame, and append new tiles to active_tile_list[FrameParity], which Stage 2's
// re-insertion starts. Without Stage 2 the table still holds the slots of the last Stage 2 frame
// (keys found there map to tiles of that frame's list), and the tiles allocated now would go to
// a list whose count GIClearCounters clears again in the next Stage 2 frame (same FrameParity,
// see ssrc_gi_pass.h): on neither tile list, lost until the next reset. So while Stage 2 is
// inactive only the commands up to SSRC_ResolveHitLightingFromScreenHistory are recorded: screen
// history hits and misses are still resolved, the other hits keep the radiance
// SSRC_SampleProbeUpdateRays wrote (0) and the hash grid is untouched. UB.FrameParity does not
// flip in such a frame (SSRCGIPass), so the tile lists survive the switch-off intact.
// SSRC_UpdateProbes / SSRC_FilterProbes are still recorded while Stage 2 is off. The probe
// headers (SSRC_AllocateUniformProbes) move with the tile jitter every frame, so skipping the
// probe update would leave texels, SH and irradiance of last frame's probe positions under this
// frame's headers. Recording it keeps every probe consistent with its header and with this
// frame's ray results: screen history hits and misses carry their radiance, and the other hits
// count with the radiance SSRC_SampleProbeUpdateRays wrote (0), the same treatment as a hit
// whose tile allocation failed, i.e. no cache means no radiance for hits off the screen history.
// The probes are darker than with the cache, never stale.
//
// Probe history: SSRC_ReprojectProbeHistory reprojects every probe into the previous frame's
// probe grid (UB.PreviousMainCamera, previous tile jitter, the [prev] probe headers / adaptive
// tables) and writes its trust to probe_history_trust; for a probe with history it also
// reprojects the [prev] probe_color texels of the 2 x 2 previous probes onto its hemisphere into
// probe_color[cur]. The [prev] copies are what the previous GI frame wrote as [cur] (the
// descriptor set of currentFrame binds copy 1 - currentFrame as [prev]); SSRCGIPass clears them
// in a frame without valid history, whose block carries UB.SSRC_ResetCache = 1, so
// SSRC_ReprojectProbeHistory then writes trust 0 for every probe.
// Probe update: SSRC_UpdateProbes averages the update rays that SSRC_SampleProbeUpdateRays wrote
// (index < PROBE_ALL_UPDATE_RAY_COUNT; rays past the update ray cap do not count) per 8 x 8
// hemi-octahedral texel and blends the result with the reprojected texel by min(trust,
// UB.SSRC_ProbeTemporalBlendFactor) (0.75); texels without rays this frame keep the reprojected
// texel (see SSRC_UpdateProbes); a probe with trust 0 is reset, and a non-finite history texel is
// reset with the current value. SSRC_FilterProbes runs with the default UB.SSRC_ProbeFiltering =
// 1: it filters each texel with the matching texels of the neighbouring uniform probes, stores
// the result in probe_color[prev] (the next frame's importance sampling input of trust-0 probes)
// and projects it onto SH2 (probe_irradiance = band 0, probe_SH_coefficients_R/G/B = bands
// 1 - 2) for every probe. It is dispatched through PG, so adaptive probes get their SH as well
// (see SSRC_FilterProbes). SSRC_PadProbeTextureEdges then copies every valid probe's unfiltered
// probe_color[cur] texels into the interior of its 10 x 10 probe_sample_color block and repeats
// the nearest edge texel into the 1-texel border; SSRC_Integrate's specular fallback samples that
// block bilinearly.
//
// Adaptive probes: while use_adaptive_probes is on, layer 0 and then layer 1 of
// SSRC_AllocateAdaptiveProbes place probes on the 8 px / 4 px sub-grids where no uniform (or
// earlier adaptive) probe interpolates the surface, and append them after the uniform probes
// (atlas linear index SSRC_NumUniformScreenProbes + i, i < SSRC_MaxNumAdaptiveProbes =
// max_num_probes - uniform). SSRC_PrepareProbeProcessing clamps ADAPTIVE_PROBE_COUNT and sizes
// PG / PL for uniform + adaptive probes, so every PG / PL kernel processes both kinds; the update
// ray cap cuts adaptive probes first (they come last in scan order). With the flag off
// SSRC_AllocateAdaptiveProbes is not recorded: tile_adaptive_probe_count[cur] stays at the 0 of
// SSRC_AllocateUniformProbes and every reader sees uniform probes only.
//
// Stage 3 off: SSRCGIPass records none of the commands (the GITimer bracket stays, ~0 ms).
// Stage 2 still re-inserts the tiles (none is touched, so they expire after the tile lifespan);
// the probe textures (probe_color, probe_sample_color, SH, irradiance) and update ray buffers
// keep their last contents. SSRC_Integrate then interpolates from those (gi_integrate_stage.h:
// the probe headers are ping-pong copies two frames old); the probe_update_ray_radiance debug
// channel reads the update ray buffers.
//
// GPU time: GITimer brackets this module's record(), so GIHashGridStage's tile clear and filter
// commands count as Stage 3 time (the GPU time panel and both Stage panels say so); Stage 2's
// own segment covers its record() only.
//
// The shadow rays of SSRC_SampleLightRays are not added to STAT_RAYS_REQUESTED. The CPU compares
// that counter's frame total with the ray queue capacity, which assumes a single batch, while
// Stage 3 reuses the queue from index 0 after Stage 1's rays are resolved; this batch has one ray
// per hit shade entry (<= MaxNumProbeUpdateRays <= the capacity) and can never be clamped. A
// per-batch clamp check would let every batch count its requests.
//
// Stage 1 off: SSRC_SampleLightRays samples the light headers and light grid that Stage 1 last
// built (zero before its first run, i.e. no light).
//
// use_ssrt off: TraceRaysInScreenSpaceForSSRC is still recorded, with arg1 = 1: the kernel
// returns without touching the rays, which SSRC_SampleProbeUpdateRays wrote as not hit with TMin
// 0 (invalid ones as hit with TMin 0). CompactRayTraces therefore copies every valid ray into
// list p + 1 and TraceProbeUpdateRays traces all of them with ray query. Skipping the dispatch
// would give the same result; the push constant keeps the command sequence fixed.
//
// Update rays: SSRC_AllocateProbeUpdateRays gives every valid probe fixed_rays_per_probe rays
// while use_adaptive_probes is false (UB.SSRC_NoAdaptiveProbes = 1, SSRC_BaseUpdateRayWaves =
// fixed_rays_per_probe / 32) and a trust-based count (fixed_rays_per_probe for a fully trusted
// probe up to 128 for a probe without history, 32 in SSRC_ResetCache frames) while it is true.
// GIScanSum scans the counts into offsets, SSRC_SetRayCounts clamps their total to
// UB.MaxNumProbeUpdateRays (max_num_probe_update_rays) and adds the unclamped total to
// STAT_PROBE_RAYS_REQUESTED, and SSRC_SampleProbeUpdateRays writes only rays below the cap, so
// the probes last in scan order lose their rays first; SSRC_UpdateProbes keeps the reprojected
// history of a probe that lost all of its rays.
// SSRC_SampleProbeUpdateRays importance-samples the directions from probe_color[cur]
// (SSRC_NoImportanceSampling = 0, the default).
// The update rays reuse the ray queue from index 0, in the list p that Stage 1 left current.
//
// Ray list parity p: SSRCGIPass's GIRayListParity. Stage 3 starts with the value Stage 1 left
// (1 after Stage 1 with use_ssrt, 0 without or with Stage 1 off). SSRC_SetRayCounts sets
// RAY_TO_TRACE_COUNT_p and SSRC_SampleProbeUpdateRays fills list p with the identity (entry i =
// ray i). TraceRaysInScreenSpaceForSSRC reads list p, CompactRayTraces compacts it into list
// p + 1 (clearing that list's counter first) and advances p, and TraceProbeUpdateRays reads the
// compacted list; the later commands continue from that p. Stage 1's lists are dead by then
// (ResolveDirectLighting resolved its rays from RAY_COUNT before SSRC_SetRayCounts), so reusing
// either list does not collide with Stage 1.
//
// Ordering: Stage 2 (GIHashGridStage::record) runs before this module in SSRCGIPass's Stage
// loop, so the hash grid tables are rebuilt before the probe rays are traced and shaded. Stage 1
// (direct light) has resolved its rays (ResolveDirectLighting) before SSRC_SetRayCounts /
// SSRC_SampleProbeUpdateRays overwrite the ray queue counters and buffers.
//
// Inputs written before Stage 3: G_filtered_depth[cur], G_normal[cur], G_zdepth[cur] and the
// near HZB (Stage 0; the screen trace of TraceRaysInScreenSpaceForSSRC reads the last three and
// G_zdepth[prev]); UB.SSRC_* from SSRCGIPass::writeUniforms; gCounters[ADAPTIVE_PROBE_COUNT],
// [STAT_PROBE_RAYS_REQUESTED], [PROBE_HIT_SHADE_COUNT], [HASH_UPDATE_TILE_COUNT] = 0
// (GIClearCounters); the TLAS and scene buffers (TraceProbeUpdateRays,
// TraceShadowRaysNoIndirection); G_normal[prev], G_zdepth[prev] and
// history_diffuse_radiance_without_emission of the previous frame's FinalComposition
// (SSRC_ResolveHitLightingFromScreenHistory); the light headers and light grid of this frame
// (Stage 1; SSRC_SampleLightRays); the hash grid tables and lists rebuilt by Stage 2 (the hash
// grid commands).
//
// Pipelines: the Stage 3 kernels of the table are created and owned here. GIScanSum (also used
// by the GPU self-test GISelfTestScan), GIGenerateDispatchIndirect (the generate rows) and
// CompactRayTraces (also used by Stage 1) are owned by SSRCGIPass and handed in by reference;
// the tile clear and the filter are GIHashGridStage's (Stage 2 module) helpers.
#include "gi_stage_base.h"
#include "gi_uniforms.h"

#include <memory>

class GIHashGridStage;

class GIProbeStage : public GIStageBase
{
public:
    // uniforms: SSRCGIPass's copy of the block uploaded for the frame being recorded (uniform
    // probe count for SSRC_AllocateUniformProbes, FrameParity for the PR_SAMPLE_LIGHT generate,
    // the panel). scanSum / generateDispatchIndirect /
    // compactRayTraces: SSRCGIPass's shared pipelines. rayListParity: SSRCGIPass's compaction
    // parity of the frame being recorded. hashGridStage: the Stage 2 module, whose
    // recordClearNewTiles() / recordFilter() are recorded inside the hash grid commands. All of
    // them outlive this module.
    GIProbeStage(Device &_device, GIResources &_resources, const GIConfig &_config, const GIBarriers &_barriers,
                 const GIUniformBlock &_uniforms, ComputePipeline &_scanSum,
                 ComputePipeline &_generateDispatchIndirect, ComputePipeline &_compactRayTraces,
                 GIRayListParity &_rayListParity, const GIHashGridStage &_hashGridStage);
    ~GIProbeStage() override;

    void init() override;
    // The commands of the table, the hash grid commands only while the hash grid is active, in
    // table order with their barriers.
    void record(VkCommandBuffer cmd, uint32_t currentFrame) override;
    // use_adaptive_probes and fixed_rays_per_probe (JSON params), SSRC_NoImportanceSampling,
    // SSRC_ProbeFiltering, SSRC_ProbeTemporalBlendFactor and II_SecondaryVertexNormalOffset
    // (GITunables), the probe limits, then the kernel rows.
    void drawUI(GIPanelContext &panel) override;

    // Whether Stage 2 records in this frame (SSRCGIPass sets it before the Stage loop): gates
    // the hash grid commands (see the header).
    void setHashGridActive(bool active) { hashGridActive = active; }

private:
    // The "Kernels" tree of drawUI: one line per row in recording order.
    void drawKernelRows() const;
    // SSRC_AllocateUniformProbes + CC: one lane per uniform probe (16x16 tile).
    void recordAllocateUniformProbes(VkCommandBuffer cmd) const;
    // SSRC_AllocateAdaptiveProbes: layer 0 + CC, layer 1 + CC (arg0 = layer), one lane per
    // adaptive probe candidate. Only while use_adaptive_probes is on (UB.SSRC_NoAdaptiveProbes = 0).
    void recordAllocateAdaptiveProbes(VkCommandBuffer cmd) const;
    // SSRC_PrepareProbeProcessing + CI: PG / PL indirect arguments, adaptive probe count clamp.
    void recordPrepareProbeProcessing(VkCommandBuffer cmd) const;
    // SSRC_ReprojectProbeHistory + CC (indirect PG): probe_history_trust and the reprojected
    // probe_color[cur].
    void recordReprojectProbeHistory(VkCommandBuffer cmd) const;
    // SSRC_AllocateProbeUpdateRays + CC (indirect PL), GIScanSum + CC, SSRC_SetRayCounts + CC.
    void recordAllocateProbeUpdateRays(VkCommandBuffer cmd) const;
    // SSRC_SampleProbeUpdateRays + CC (indirect PG).
    void recordSampleProbeUpdateRays(VkCommandBuffer cmd) const;
    // Screen trace of list p (arg1 = !use_ssrt), compaction into list p + 1 (p advances), ray
    // query trace of the compacted list, each with its generate row and barrier.
    void recordTraceProbeUpdateRays(VkCommandBuffer cmd);
    // PR_DEPTH generate + CI, SSRC_ResolveRayDepths + CC: every update ray's flags ->
    // probe_update_ray_depth.
    void recordResolveRayDepths(VkCommandBuffer cmd) const;
    // PR_SCREEN_HISTORY generate + CI, SSRC_ResolveHitLightingFromScreenHistory + CC: screen
    // history / sky resolve of the compacted list p, hit shade list.
    void recordResolveHitLightingFromScreenHistory(VkCommandBuffer cmd) const;
    // PR_SAMPLE_LIGHT generate + CI, SSRC_SampleLightRays + CC, the tile clear
    // (GIHashGridStage), PR_SHADOW generate + CI, TraceShadowRaysNoIndirection + CC,
    // PR_RESOLVE_DI generate + CI, SSRC_ResolveHitDirectLightingFromTraceResult + CC: tile
    // allocation, light sampling, shadow rays and the cache accumulation.
    void recordShadeHits(VkCommandBuffer cmd) const;
    // The filter (GIHashGridStage), PR_RESOLVE_CELLS generate + CI,
    // SSRC_ResolveProbeUpdateRayRadianceFromCells + CC: cell filter and cache resolve.
    void recordResolveFromCells(VkCommandBuffer cmd) const;
    // SSRC_UpdateProbes + CC (indirect PG): update rays -> probe_color[cur].
    void recordUpdateProbes(VkCommandBuffer cmd) const;
    // SSRC_FilterProbes + CC (indirect PG, one group per probe): SH, probe_irradiance,
    // probe_color[prev].
    void recordFilterProbes(VkCommandBuffer cmd) const;
    // SSRC_PadProbeTextureEdges + CC (indirect PG, one group per probe): padded
    // probe_sample_color blocks.
    void recordPadProbeTextureEdges(VkCommandBuffer cmd) const;
    // Generate row: ceil(min(counter, limit) / 32) groups into slot + CI (no copy, no clear).
    void recordGenerate(VkCommandBuffer cmd, uint32_t counter, uint32_t slot, uint32_t limit) const;
    // Capacity of the buffers indexed by update ray index: the probe update ray buffers and the
    // ray queue (UB.MaxNumProbeUpdateRays <= both).
    uint32_t probeUpdateRayCapacity() const;

    const GIUniformBlock &uniforms;
    ComputePipeline &scanSumPipeline;
    ComputePipeline &generateDispatchIndirectPipeline;
    ComputePipeline &compactRayTracesPipeline;
    GIRayListParity &rayListParity;
    const GIHashGridStage &hashGridStage;
    bool hashGridActive{true};

    std::unique_ptr<ComputePipeline> allocateUniformProbesPipeline;
    std::unique_ptr<ComputePipeline> allocateAdaptiveProbesPipeline;
    std::unique_ptr<ComputePipeline> prepareProbeProcessingPipeline;
    std::unique_ptr<ComputePipeline> reprojectProbeHistoryPipeline;
    std::unique_ptr<ComputePipeline> allocateProbeUpdateRaysPipeline;
    std::unique_ptr<ComputePipeline> setRayCountsPipeline;
    std::unique_ptr<ComputePipeline> sampleProbeUpdateRaysPipeline;
    std::unique_ptr<ComputePipeline> traceRaysInScreenSpaceForSSRCPipeline;
    std::unique_ptr<ComputePipeline> traceProbeUpdateRaysPipeline;
    std::unique_ptr<ComputePipeline> resolveRayDepthsPipeline;
    std::unique_ptr<ComputePipeline> resolveHitLightingFromScreenHistoryPipeline;
    std::unique_ptr<ComputePipeline> ssrcSampleLightRaysPipeline;
    std::unique_ptr<ComputePipeline> traceShadowRaysNoIndirectionPipeline;
    std::unique_ptr<ComputePipeline> resolveHitDirectLightingPipeline;
    std::unique_ptr<ComputePipeline> resolveRadianceFromCellsPipeline;
    std::unique_ptr<ComputePipeline> updateProbesPipeline;
    std::unique_ptr<ComputePipeline> filterProbesPipeline;
    std::unique_ptr<ComputePipeline> padProbeTextureEdgesPipeline;
};
