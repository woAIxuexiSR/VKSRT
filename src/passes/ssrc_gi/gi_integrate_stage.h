#pragma once
// GIIntegrateStage: Stage 4, interpolation of the screen probes into per-pixel indirect diffuse
// irradiance and the fallback reflection, with hole filling.
//
//   kernel / operation          group  dispatch                              barrier after
//   clear                       -      vkCmdClearColorImage of               TC
//                                      indirect_illumination[cur] and
//                                      filtered_indirect_illumination
//   SSRC_Integrate              TxT    ceil(W / 16) x ceil(H / 16) (80 x 45) CT
//   copy indirect[cur] ->       -      transfer                              TC
//   filtered_indirect
//   FixupIndirectRadianceHoles  SxS    ceil(W / 8) x ceil(H / 8) (160 x 90)  CT
//   round 0 (arg0 = 0): reads
//   indirect[cur], writes the
//   filled holes into
//   filtered_indirect
//   copy filtered_indirect ->   -      transfer                              TC
//   indirect[cur]
//   fix-up + copy back again for rounds 1 and 2 (3 rounds)
//
// The clear is recorded every frame. SSRC_Integrate writes every on-screen pixel of
// indirect_illumination[cur] (0 on holes and empty pixels) and the first copy overwrites the
// whole of filtered_indirect_illumination, so with every command recorded the clear changes
// nothing.
//
// The kernel writes only the holes it fills, so filtered_indirect must hold indirect[cur]
// before each round: the first copy before round 0, the copy back after each round (both
// images are equal after it). Ping-ponging the two images instead of copying is a possible
// optimisation. Barriers:
//   - after SSRC_Integrate and after each round: CT (kernel writes -> the copy). The TC after
//     the next copy makes SSRC_Integrate's fallback_reflection[cur] visible to the later kernels
//     as well.
//   - after each copy: TC (copy -> the next round, or after round 2 -> the Stage 5 / 6 kernels
//     and GIDebugVisualizeChannel).
//   Two consecutive copies (and the clear and the first copy) always have a round with TC
//   before and CT after it in between; that chain through the compute stage orders them, so no
//   TT is needed.
//
// Output of Stage 4: indirect_illumination[cur], the diffuse indirect irradiance without the
// BSDF (alpha 1 where the probes covered the pixel; holes filled by FixupIndirectRadianceHoles
// have alpha <= 0.25; alpha 0 on holes more than 3 pixels from a covered pixel or with no
// neighbour of similar depth, and on empty pixels); FinalComposition applies Albedo / PI and the
// diffuse compensation. filtered_indirect_illumination holds the same values afterwards;
// TemporalDenoiseLighting overwrites every on-screen pixel of it. fallback_reflection[cur]: the
// low-frequency specular from the probes, for Stage 5 and FinalComposition.
//
// Inputs written before Stage 4: G_filtered_depth[cur], G_normal[cur] and the G-buffer material
// (Stage 0); the probe headers [cur] (SSRC_AllocateUniformProbes, adaptive probes
// SSRC_AllocateAdaptiveProbes), probe_irradiance, probe_SH_coefficients_R/G/B
// (SSRC_FilterProbes) and probe_sample_color (SSRC_PadProbeTextureEdges) of Stage 3, ordered by
// Stage 3's CCs; tile_adaptive_probe_count / _index [cur] (SSRC_AllocateUniformProbes clears the
// counts, SSRC_AllocateAdaptiveProbes fills the tables while use_adaptive_probes is on).
//
// Stage 4 off: SSRCGIPass records none of the commands (the GITimer bracket stays, ~0 ms). Both
// indirect_illumination copies, filtered_indirect_illumination and fallback_reflection keep their
// last contents, and SSRCGIPass sets UB.NoIndirectDiffuseIllumination = 1, so radiance shows no
// indirect diffuse term (the stale copies are 0 until Stage 4 first runs: GIResources clears
// every image at creation and SSRCGIPass clears the [prev] copies without history).
// FinalComposition still adds the stale indirect copy to history_diffuse_radiance_without_
// emission, as it always adds both diffuse terms there.
//
// Stage 3 off: SSRC_Integrate reads the probe textures Stage 3 last wrote. The SH textures hold
// the latest update, while the probe headers are ping-pong copies two frames old whose tile
// jitter differs from this frame's; the interpolation is then only approximate (debug use).
//
// Pipelines: SSRC_Integrate and FixupIndirectRadianceHoles (one pipeline for the 3 rounds) are
// created and owned here.
#include "gi_stage_base.h"
#include "gi_uniforms.h"

#include <cstdint>
#include <memory>

// Rounds of FixupIndirectRadianceHoles.
inline constexpr uint32_t kFixupIndirectRadianceHolesRounds = 3;

class GIIntegrateStage : public GIStageBase
{
public:
    // uniforms: SSRCGIPass's copy of the block uploaded for the frame being recorded (read for
    // the panel: uniform probe count, UB.NoIndirectDiffuseIllumination). Outlives this module.
    GIIntegrateStage(Device &_device, GIResources &_resources, const GIConfig &_config, const GIBarriers &_barriers,
                     const GIUniformBlock &_uniforms);
    ~GIIntegrateStage() override;

    void init() override;
    // The commands of the table above with their barriers.
    void record(VkCommandBuffer cmd, uint32_t currentFrame) override;
    // ProbeNormalWeightFactor (GITunables), then the kernel rows.
    void drawUI(GIPanelContext &panel) override;

private:
    // Clear + TC: clears indirect_illumination[cur] and filtered_indirect_illumination every frame.
    void recordClearIndirectIllumination(VkCommandBuffer cmd, uint32_t currentFrame) const;
    // SSRC_Integrate + CT: one 16 x 16 group per screen tile.
    void recordIntegrate(VkCommandBuffer cmd) const;
    // Copy + TC, then per round FixupIndirectRadianceHoles (one 8 x 8 group per small
    // tile, arg0 = round) + CT and the copy back + TC.
    void recordFixupIndirectRadianceHoles(VkCommandBuffer cmd, uint32_t currentFrame) const;

    const GIUniformBlock &uniforms;

    std::unique_ptr<ComputePipeline> integratePipeline;
    std::unique_ptr<ComputePipeline> fixupIndirectRadianceHolesPipeline;
};
