#pragma once
// GIDenoiseStage: Stage 6, temporal denoising of the diffuse lighting and the final composition.
//
//   kernel / operation         group  dispatch                      barrier after
//   TemporalDenoiseLighting    TxT    ceil(W / 16) x ceil(H / 16)   CT
//   history copies: vkCmdCopyImage filtered_direct_illumination -> direct_illumination[cur],
//        filtered_indirect_illumination -> indirect_illumination[cur]; vkCmdClearColorImage
//        history_diffuse_radiance_without_emission                      TC
//   FinalComposition           TxT    ceil(W / 16) x ceil(H / 16)   CC
//        (push constant arg0 = kGICountNonFinitePixels: STAT_NONFINITE_PIXELS)
// TemporalDenoiseLighting accumulates direct / indirect illumination [cur] with their [prev]
// histories (history validity from G_zdepth[prev] and G_normal[prev]; UB.DI_NoTemporalDenoising /
// UB.II_NoTemporalDenoising turn the history off) into the filtered textures. The history copies
// write the results back into [cur], so FinalComposition composes the denoised values and the
// next frame reads them as [prev]; they also clear history_diffuse_radiance_without_emission,
// which FinalComposition rewrites on every on-film pixel. FinalComposition composes radiance from
// the [cur] lighting textures, the G-buffer and the reflections. There is no tone mapping here;
// the tonemap pass maps radiance.
//
// Barriers. Before TemporalDenoiseLighting: the CC that ends each earlier Stage (its kernels
// wrote the inputs; the frame-start clears of the filtered textures in Stages 1 and 4 are
// followed by TC). After TemporalDenoiseLighting: CT, the copies read the filtered textures it
// wrote and overwrite [cur], which it read; the clear overwrites a texture the kernels of
// Stages 1 / 3 read. After the copies: TC for FinalComposition. After FinalComposition: CC (for
// the GIDebugModule kernels that read Stage 6 outputs). With a debug channel selected,
// GIDebugVisualizeChannel writes `debug`, which is then the pass output; radiance keeps
// FinalComposition's image, so no CT is needed.
//
// While Stage 1 or Stage 4 is off, its [cur] copy keeps the contents of two frames back (the
// history copy of that frame), and TemporalDenoiseLighting blends it with [prev] as usual.
//
// Shading LUT: init() also fills shading_LUT once with GenerateShadingLUT (gi_brdf_lut.slang).
// FinalComposition is its only reader. shading_LUT is resolution independent, so
// GIResources::recreate keeps it.
//
// Non-finite pixel statistics: in Debug builds FinalComposition counts the
// pixels for which a value it writes (radiance.rgb or history_diffuse_radiance_without_emission)
// has a NaN / Inf component into gCounters[STAT_NONFINITE_PIXELS]; SSRCGIPass reads it back and
// warns in the root panel. The shaders are built once for both configurations, so the switch is
// the push constant arg0, set from NDEBUG here; Release builds push 0 and the counter stays 0.
// The images written are the same either way. While Stage 6 is off nothing is counted.
#include "gi_stage_base.h"
#include "gi_uniforms.h"

#include <memory>

// FinalComposition counts non-finite pixels (Debug builds only).
#ifdef NDEBUG
constexpr bool kGICountNonFinitePixels = false;
#else
constexpr bool kGICountNonFinitePixels = true;
#endif

class GIDenoiseStage : public GIStageBase
{
public:
    // uniforms: SSRCGIPass's copy of the block uploaded for the frame being recorded (read for
    // the panel: UB.No*Illumination / UB.NoReflection and the DI / II temporal denoiser fields).
    // Outlives this module.
    GIDenoiseStage(Device &_device, GIResources &_resources, const GIConfig &_config, const GIBarriers &_barriers,
                   const GIUniformBlock &_uniforms);
    ~GIDenoiseStage() override;

    // Creates the TemporalDenoiseLighting and FinalComposition pipelines and generates
    // shading_LUT (one-time submission that waits for the queue to go idle; call before the first
    // frame is recorded).
    void init() override;
    // The commands of the table above and the barriers after them.
    void record(VkCommandBuffer cmd, uint32_t currentFrame) override;
    // DI_ / II_NoTemporalDenoising, their target sample counts, DI_Denoiser_DepthThreshold and
    // NoDirectDiffuseIllumination (GITunables), the composed terms, then the kernel rows.
    void drawUI(GIPanelContext &panel) override;

private:
    // TemporalDenoiseLighting + CT, history copies + TC.
    void recordTemporalDenoiseLighting(VkCommandBuffer cmd, uint32_t currentFrame) const;

    // GenerateShadingLUT over the 32 x 32 shading_LUT in a one-time command buffer: TC (after
    // GIResources' initial clear), bind the GI descriptor set (parity 0; the kernel only touches
    // g_RWShadingLUTTexture), dispatch, CC (before FinalComposition). FULL instead of both in
    // all_barriers_full. The pipeline is released afterwards.
    void generateShadingLUT();

    const GIUniformBlock &uniforms;

    std::unique_ptr<ComputePipeline> temporalDenoiseLightingPipeline;
    std::unique_ptr<ComputePipeline> finalCompositionPipeline;
    bool shadingLUTGenerated{false};
};
