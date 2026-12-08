#pragma once
// GIDirectStage: Stage 1, direct lighting from the emissive triangles and the sky (light grid,
// one shadow ray per pixel, spatial filter).
//
//   kernel                       group  dispatch                               barrier after
//   clear                        -      vkCmdClearColorImage of                TC
//                                       direct_illumination[cur] and
//                                       filtered_direct_illumination
//   UpdateLightHeaders           W      ceil(NumLights / 32)                   CC (light headers)
//   InjectLights                 W      12288 cells / 32 = 384                 CC (grid lists,
//                                                                              LIGHT_GRID_LIST_ALLOCATOR)
//   SampleLightRays              T x T  ceil(W / 16) x ceil(H / 16) (80 x 45)  CC (ray queue, DI ray
//                                                                              buffers,
//                                                                              RAY_TO_TRACE_COUNT_0)
//   generate DI_SSRT             1      RAY_TO_TRACE_COUNT_p -> DI_SSRT,       CI
//                                       clamped count copied to RAY_COUNT
//   TraceRaysInScreenSpace       W      indirect DI_SSRT, arg0 = p             CC (flags)
//   generate DI_COMPACT          1      RAY_TO_TRACE_COUNT_p -> DI_COMPACT,    CI
//                                       clear RAY_TO_TRACE_COUNT_{p+1}
//   + CompactRayTraces           W      indirect DI_COMPACT, arg0 = p; p += 1  CC (list p + 1, count)
//   generate DI_SHADOW           1      RAY_TO_TRACE_COUNT_p -> DI_SHADOW      CI
//   TraceShadowRays              W      indirect DI_SHADOW, arg0 = p           CC (flags)
//   generate DI_RESOLVE          1      RAY_COUNT -> DI_RESOLVE                CI
//   ResolveDirectLighting        W      indirect DI_RESOLVE (all rays before   CC (direct_illumination
//                                       compaction)                            [cur])
//   SpatialFilterDirect-         T x T  ceil(W / 16) x ceil(H / 16), twice:    CC after each round
//   Illumination                        arg0 = round 0 (direct[cur] ->
//                                       filtered_direct), round 1 (back into
//                                       direct[cur]); skipped while
//                                       UB.DI_NoSpatialDenoising
//
// Output of Stage 1: direct_illumination[cur] (filtered unless DI_NoSpatialDenoising), the
// incident direct irradiance without the BSDF; FinalComposition applies the G-buffer material.
// filtered_direct_illumination holds round 0's output until TemporalDenoiseLighting overwrites
// it.
//
// use_ssrt off: TraceRaysInScreenSpace and the compaction are not recorded, p stays 0 and
// TraceShadowRays traces the full list 0 (list 0 entry i = ray i, flags 0 from SampleLightRays)
// with ray query.
//
// Ray list parity p: SSRCGIPass's GIRayListParity, reset to 0 at the start of every GI frame.
// Stage 1 is the first Stage that uses the ray queue and SampleLightRays appends to list 0, so
// p is 0 at the DI_SSRT generate; the compaction advances it (giRecordCompactRayTraces) and later
// Stages continue from the value Stage 1 leaves (1 with use_ssrt, 0 without).
//
// Pipelines: the Stage 1 kernels are created and owned here. GIGenerateDispatchIndirect (the
// generate rows) and CompactRayTraces (also used by Stages 3 and 5) are owned by SSRCGIPass and
// handed in by reference.
//
// The Stage switch (stage_direct_enabled), the GITimer bracket of Stage 1, the use_ssrt checkbox
// and the ray statistics (rays requested / queued of the latest read-back frame and the
// ray-clamped frame count) live in SSRCGIPass and its root panel.
//
// Inputs written before Stage 1:
//   - UB.LightGrid_GridCascadeMin/Max, UB.LightGrid_GridSize: SSRCGIPass::writeUniforms (in
//     update()) with giComputeLightGridCascades (gi_cpu_ref.h): the cascades follow the camera
//     and are jittered per frame, which is why UpdateLightHeaders rewrites every header each
//     frame.
//   - gCounters[LIGHT_GRID_LIST_ALLOCATOR], [RAY_TO_TRACE_COUNT_0 / _1], [RAY_COUNT] and
//     [STAT_RAYS_REQUESTED] = 0: GIClearCounters (Stage 0), ordered by its CC, so
//     ray_to_trace_count[0] needs no second clear before SampleLightRays.
//   - G_filtered_depth[cur], G_normal[cur], G_zdepth[cur], near_HZB: Stage 0, ordered by its
//     CCs; g_HistoryZDepthTexture (G_zdepth[prev]) for the SSRT hit validation.
//   - GI_Light_Buffer: uploaded once by GIResources; entry 0 (sky) rewritten by SSRCGIPass when
//     sky_radiance changes, ordered by the TC before Stage 0.
//   - G_albedo_alpha (coverage test of ResolveDirectLighting / SpatialFilterDirectIllumination):
//     Stage 0 (GBufferPrimaryRays).
// While Stage 1 is switched off, SSRCGIPass records none of its kernels (the GITimer bracket
// stays and measures ~0 ms). The light headers, the light grid and both direct_illumination
// copies keep their last contents, and FinalComposition keeps composing them: never garbage,
// because GIResources clears every image when it creates it and SSRCGIPass clears the [prev]
// copy without valid history, so a copy that Stage 1 has not written yet reads 0 (black direct
// light). The ray counters stay at the 0 of GIClearCounters (no rays, the parity p stays 0 for
// later Stages).
#include "gi_stage_base.h"
#include "gi_uniforms.h"

#include <memory>

class GIDirectStage : public GIStageBase
{
public:
    // uniforms: SSRCGIPass's copy of the block uploaded for the frame being recorded (read for
    // the panel: light grid cascades; and for the spatial filter: DI_NoSpatialDenoising). generateDispatchIndirect / compactRayTraces: SSRCGIPass's
    // shared pipelines. rayListParity: SSRCGIPass's compaction parity of the frame being
    // recorded. All of them outlive this module.
    GIDirectStage(Device &_device, GIResources &_resources, const GIConfig &_config, const GIBarriers &_barriers,
                  const GIUniformBlock &_uniforms, ComputePipeline &_generateDispatchIndirect,
                  ComputePipeline &_compactRayTraces, GIRayListParity &_rayListParity);
    ~GIDirectStage() override;

    void init() override;
    // The kernels in table order with their barriers.
    void record(VkCommandBuffer cmd, uint32_t currentFrame) override;
    // DI_NoSpatialDenoising, DI_FilterGaussianRadius, the DI occlusion threshold factors and the
    // light grid minimum weights (GITunables), the ray queue capacity, then the kernel rows.
    void drawUI(GIPanelContext &panel) override;

private:
    // The "Kernels" tree of drawUI: dispatch sizes and cascades of the frame last written.
    void drawKernelRows() const;
    // Clear + TC: clears direct_illumination[cur] and filtered_direct_illumination every frame.
    void recordClearDirectIllumination(VkCommandBuffer cmd, uint32_t currentFrame) const;
    // UpdateLightHeaders + CC: one lane per GI_Light_Buffer entry (sky slot included).
    void recordUpdateLightHeaders(VkCommandBuffer cmd) const;
    // InjectLights + CC: one lane per light grid cell.
    void recordInjectLights(VkCommandBuffer cmd) const;
    // SampleLightRays + CC: one 16 x 16 group per screen tile, at most one shadow ray per pixel.
    void recordSampleLightRays(VkCommandBuffer cmd) const;
    // DI_SSRT generate .. TraceShadowRays: SSRT (only with use_ssrt), compaction (only with use_ssrt), ray query shadow
    // rays over list p, each with its generate row and barriers.
    void recordShadowRays(VkCommandBuffer cmd);
    // DI_RESOLVE generate + CI, ResolveDirectLighting + CC: every ray before compaction
    // (RAY_COUNT) -> direct_illumination[cur].
    void recordResolveDirectLighting(VkCommandBuffer cmd) const;
    // SpatialFilterDirectIllumination: kDISpatialFilterRounds rounds, each + CC; nothing while
    // UB.DI_NoSpatialDenoising.
    void recordSpatialFilter(VkCommandBuffer cmd) const;

    // Two rounds of the same kernel, selected by push constant arg0 = 0 / 1.
    static constexpr uint32_t kDISpatialFilterRounds = 2;

    const GIUniformBlock &uniforms;
    ComputePipeline &generateDispatchIndirectPipeline;
    ComputePipeline &compactRayTracesPipeline;
    GIRayListParity &rayListParity;

    std::unique_ptr<ComputePipeline> updateLightHeadersPipeline;
    std::unique_ptr<ComputePipeline> injectLightsPipeline;
    std::unique_ptr<ComputePipeline> sampleLightRaysPipeline;
    std::unique_ptr<ComputePipeline> traceRaysInScreenSpacePipeline;
    std::unique_ptr<ComputePipeline> traceShadowRaysPipeline;
    std::unique_ptr<ComputePipeline> resolveDirectLightingPipeline;
    std::unique_ptr<ComputePipeline> spatialFilterDirectIlluminationPipeline;
};
