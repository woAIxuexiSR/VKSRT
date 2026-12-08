#pragma once
// GIReflectionStage: Stage 5, glossy reflections: one reflection ray per pixel on a checkerboard,
// traced in screen space and by ray query, resolved with the screen history and the hash grid
// cache, then spatially filtered and temporally denoised.
//
//   kernel / operation             group  dispatch                           barrier after
//   fill RAY_TO_TRACE_COUNT_p = 0, -      transfer (preceded by a CT, see    TC
//   clear reflection[cur] and             below)
//   reflection_STD_ray_depth
//   SpawnReflectionRays            T x T  ceil(W / 16) x ceil(H / 16),       CC (ray queue,
//                                         arg0 = p                           reflection_direction,
//                                                                            RAY_TO_TRACE_COUNT_p)
//   generate RF_SSRT               1      RAY_TO_TRACE_COUNT_p -> RF_SSRT,   CI
//                                         clamped count copied to RAY_COUNT
//   TraceRaysInScreenSpaceFor-     W      indirect RF_SSRT, arg0 = p         CC
//   Reflection (use_ssrt only)
//   generate + CompactRayTraces    1 + W  RF_COMPACT, arg0 = p; p += 1       CI / CC
//   (use_ssrt only)
//   generate RF_TRACE              1      RAY_TO_TRACE_COUNT_p -> RF_TRACE   CI
//   TraceReflectionRays            W      indirect RF_TRACE, arg0 = p        CC
//   generate RF_RESOLVE            1      RAY_COUNT -> RF_RESOLVE            CI
//   ResolveReflectionTraceResults  W      indirect RF_RESOLVE, arg0 = p      CC (reflection[cur],
//                                                                            reflection_STD_ray_depth)
//   spatial filter, per round i = 0, 1, 2:
//        (TT, rounds 1, 2) clear   -      transfer                           TC
//        filtered_reflection and
//        filtered_reflection_STD_ray_depth
//        SpatialFilterReflection   T x T  ceil(W / 16) x ceil(H / 16),       CT
//                                         arg0 = i
//        copy filtered_reflection ->  -   transfer                           TC (round 2; rounds
//        reflection[cur], filtered_                                          0, 1: TT, then the
//        reflection_STD_ray_depth ->                                         next round's TC)
//        reflection_STD_ray_depth
//   TemporalDenoiseReflection      T x T  ceil(W / 16) x ceil(H / 16)        CC (reflection[cur],
//                                                                            fallback_reflection[cur])
//
// Spatial filter barriers: each round is clear (TC) -> kernel (CT) -> copy. Round i's clear
// writes the two filtered textures that round i - 1's copy read, two transfers with no kernel
// between them, which neither TC nor CT orders; GIBarriers::tt() does. The TT replaces the TC
// after the copies of rounds 0 and 1: the TC after the next round's clear has the copies in its
// first scope too and makes their writes visible to that round's kernel. The CT after each kernel
// orders its reads of reflection[cur] / reflection_STD_ray_depth before the copy that overwrites
// them, and its writes of the filtered textures before the copy and the next clear. Round 0's
// clear needs no barrier before it: the filtered textures were last accessed in an earlier frame
// (frame-begin barrier).
//
// Barrier before the fill: the fill writes gCounters[RAY_TO_TRACE_COUNT_p] with a transfer
// command, and that counter was last written and read by Stage 3's kernels. The CCs / TCs
// recorded since have COMPUTE as their only destination stage, so a CT orders the fill after
// them (while Stage 4 records, the CT after SSRC_Integrate already covers it, but Stage 4 can be
// switched off).
//
// Output up to ResolveReflectionTraceResults: reflection[cur] = (incoming radiance along the
// reflection ray, 1) at the pixels that traced a ray this frame (every other pixel of the
// specular surfaces with roughness <= reflection_max_roughness, checkerboard alternating per
// frame), 0 elsewhere; reflection_STD_ray_depth.w = the ray depth there (hit distance,
// UB.RT_MaxTraceDistance on a miss). The incoming radiance is not weighted by the BSDF:
// FinalComposition applies the split-sum specular albedo. Rougher pixels get no ray; their
// specular term is the screen probe fallback fallback_reflection[cur] written by Stage 4.
//
// Output of the filter and the denoiser (gi_reflection.slang SpatialFilterReflection,
// TemporalDenoiseReflection): reflection[cur] = (filtered and temporally accumulated reflection,
// sample count) on every specular pixel that has a filtered value (the spatial filter fills the
// checkerboard holes), reflection_STD_ray_depth = (standard deviation of the spatial filter,
// mean ray depth), fallback_reflection[cur] = temporally accumulated screen probe fallback (in
// place of SSRC_Integrate's value). reflection[cur] and fallback_reflection[cur] are next frame's
// [prev] histories of TemporalDenoiseReflection.
//
// UB.NoReflection (= !reflection_enabled): SSRCGIPass sets it to 0 while this module exists and
// Stage 5 is active (stage_reflection_enabled and reflection_enabled), 1 otherwise, so
// FinalComposition adds the glossy term (fine reflection blended with the screen probe fallback
// by roughness) exactly in the frames that recorded this Stage.
//
// Ray list parity p: SSRCGIPass's GIRayListParity, as left by Stage 3 (and Stage 1). Stage 5 is
// the last ray queue user of the frame; the compaction advances p.
//
// Inputs written before Stage 5: the G-buffer (G_filtered_depth[cur], G_normal[cur],
// G_albedo_alpha, G_material, G_zdepth[cur], near_HZB; Stage 0), G_normal[prev] /
// G_zdepth[prev] (previous frame; ResolveReflectionTraceResults, TemporalDenoiseReflection),
// radiance (the previous frame's composite, read as g_HistoryRadiance by the screen trace and
// ResolveReflectionTraceResults before FinalComposition overwrites it; a selected debug_channel
// does not replace it: the debug view goes to `debug`, the pass output, so screen-history
// reflection hits always return the composed image), the hash grid bucket table and filtered
// cells of this frame (Stage 2 and the Stage 3 hash grid commands), fallback_reflection[cur]
// (Stage 4, denoised in place by TemporalDenoiseReflection, read by FinalComposition),
// reflection[prev] / fallback_reflection[prev] (the previous frame's TemporalDenoiseReflection
// output; cleared by SSRCGIPass on frames without valid history).
//
// Stage 5 off or reflection_enabled = false: SSRCGIPass records none of the commands (the
// GITimer bracket stays, ~0 ms) and sets UB.NoReflection = 1. The reflection textures keep their
// last contents and fallback_reflection[cur] keeps SSRC_Integrate's undenoised value. The first
// frame that records Stage 5 again clears reflection[prev] and fallback_reflection[prev] before
// Stage 0 (SSRCGIPass::recordCommand), so TemporalDenoiseReflection does not blend the
// reflections of the frame before the switch-off back in; nothing outside Stage 5,
// FinalComposition and the debug channels reads them, and FinalComposition shows no glossy term
// with UB.NoReflection = 1. The diffuse path does not read any Stage 5 output: Stages 1 / 3 read
// the previous frame's diffuse radiance (history_diffuse_radiance_without_emission, written by
// FinalComposition without the glossy term), only the reflection screen trace and
// ResolveReflectionTraceResults read the full composite `radiance`. The one write of Stage 5
// into shared state is the hash grid tile touch of ResolveReflectionTraceResults
// (gi_reflection.slang): it postpones the recycling of tiles that reflection rays hit, so
// switching reflections can change which tiles the re-insertion keeps and, through them, later
// probe update ray results (diffuse indirect).
//
// Pipelines: the Stage 5 kernels are created and owned here. GIGenerateDispatchIndirect (the
// generate rows) and CompactRayTraces are SSRCGIPass's shared pipelines.
#include "gi_stage_base.h"
#include "gi_uniforms.h"

#include <memory>

class GIReflectionStage : public GIStageBase
{
public:
    // uniforms: SSRCGIPass's copy of the block uploaded for the frame being recorded (read for
    // the panel). generateDispatchIndirect / compactRayTraces: SSRCGIPass's shared pipelines.
    // rayListParity: SSRCGIPass's compaction parity of the frame being recorded. All of them
    // outlive this module.
    GIReflectionStage(Device &_device, GIResources &_resources, const GIConfig &_config, const GIBarriers &_barriers,
                      const GIUniformBlock &_uniforms, ComputePipeline &_generateDispatchIndirect,
                      ComputePipeline &_compactRayTraces, GIRayListParity &_rayListParity);
    ~GIReflectionStage() override;

    void init() override;
    // The commands in table order with their barriers.
    void record(VkCommandBuffer cmd, uint32_t currentFrame) override;
    // reflection_enabled and reflection_max_roughness (JSON params), Reflection_MaxSampleRoughness,
    // Reflection_FilterRadius, Denoiser_Reflection_MaxSampleCount and the fallback reflection
    // denoiser switches (GITunables), then the kernel rows.
    void drawUI(GIPanelContext &panel) override;

    // Rounds of SpatialFilterReflection.
    static constexpr uint32_t kReflectionFilterRounds = 3;

private:
    // The "Kernels" tree of drawUI.
    void drawKernelRows() const;
    // CT + fill / clears + TC.
    void recordClear(VkCommandBuffer cmd, uint32_t currentFrame) const;
    // SpawnReflectionRays + CC: one 16 x 16 group per screen tile, at most one reflection ray per pixel.
    void recordSpawnReflectionRays(VkCommandBuffer cmd) const;
    // RF_SSRT generate .. TraceReflectionRays: SSRT (only with use_ssrt), compaction (only with
    // use_ssrt), ray query over list p, each with its generate row and barriers.
    void recordTraceReflectionRays(VkCommandBuffer cmd);
    // RF_RESOLVE generate + CI, ResolveReflectionTraceResults + CC.
    void recordResolveReflectionTraceResults(VkCommandBuffer cmd) const;
    // 3 rounds of clear / SpatialFilterReflection / copy back, with TT / TC / CT; ends
    // with TC.
    void recordSpatialFilterReflection(VkCommandBuffer cmd, uint32_t currentFrame) const;
    // TemporalDenoiseReflection + CC.
    void recordTemporalDenoiseReflection(VkCommandBuffer cmd) const;

    const GIUniformBlock &uniforms;
    ComputePipeline &generateDispatchIndirectPipeline;
    ComputePipeline &compactRayTracesPipeline;
    GIRayListParity &rayListParity;

    std::unique_ptr<ComputePipeline> spawnReflectionRaysPipeline;
    std::unique_ptr<ComputePipeline> traceRaysInScreenSpaceForReflectionPipeline;
    std::unique_ptr<ComputePipeline> traceReflectionRaysPipeline;
    std::unique_ptr<ComputePipeline> resolveReflectionTraceResultsPipeline;
    std::unique_ptr<ComputePipeline> spatialFilterReflectionPipeline;
    std::unique_ptr<ComputePipeline> temporalDenoiseReflectionPipeline;
};
