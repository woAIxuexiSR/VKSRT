#pragma once
// GIGBufferStage: Stage 0, the GI G-buffer (primary rays), filtered depth and near HZB.
//
//   kernel              group  dispatch                                 barrier after
//   GIClearCounters     W      ceil(GI_COUNTER_COUNT / 32)              CC (gCounters)
//   GBufferPrimaryRays  TxT    ceil(W / 16) x ceil(H / 16)              CC (G_*[cur], shared GBuffer)
//   FilterDepth         TxT    ceil(W / 16) x ceil(H / 16)              CC (G_filtered_depth[cur])
//   GenerateNearHZB     TxT    ceil((B >> k) / 16)^2, k = 0 .. mips-1   CC after every level
//   ReconstructNormals  TxT    ceil(W / 16) x ceil(H / 16), only while  CC (G_normal[cur])
//                              UB.UseReconstructedNormals != 0
//
// Pipelines: GBufferPrimaryRays .. ReconstructNormals are created and owned here.
// GIClearCounters is owned by SSRCGIPass with the other shared kernels
// (GIGenerateDispatchIndirect, GIScanSum) and handed in by reference.
//
// Stage switch: SSRCGIPass calls record() while Stage 0 is active. While it is switched off it
// still calls recordClearCounters() (GIClearCounters only): every Stage counts into gCounters
// and SSRCGIPass reads them back, so the per-frame counters must be cleared in every GI frame.
// The other kernels are skipped then and the G-buffer, filtered depth and near HZB keep their
// old contents.
//
// The shared GBuffer: GBufferPrimaryRays also writes its position / normal / albedo images, with
// the layout barriers and markWritten() of the passes that write it (path_tracing,
// wavefront_pt): UNDEFINED -> GENERAL on the first write, GENERAL -> GENERAL afterwards.
#include "gi_stage_base.h"
#include "gi_uniforms.h"

#include <memory>

class GBuffer;

class GIGBufferStage : public GIStageBase
{
public:
    // clearCounters: SSRCGIPass's GIClearCounters pipeline. uniforms: SSRCGIPass's copy of the
    // block uploaded for the frame being recorded (read for UB.UseReconstructedNormals).
    // gbuffer: the shared GBuffer. All three outlive this module.
    GIGBufferStage(Device &_device, GIResources &_resources, const GIConfig &_config, const GIBarriers &_barriers,
                   ComputePipeline &_clearCounters, const GIUniformBlock &_uniforms, GBuffer &_gbuffer);
    ~GIGBufferStage() override;

    void init() override;
    // The kernels in table order with their barriers.
    void record(VkCommandBuffer cmd, uint32_t currentFrame) override;
    // DepthFilterRadius, UseReconstructedNormals (GITunables), then the kernel rows.
    void drawUI(GIPanelContext &panel) override;

    // GIClearCounters + CC (gCounters): every per-frame counter -> 0, the hash grid state that
    // persists across frames is kept. Part of record(); SSRCGIPass calls it on its own
    // in the frames in which Stage 0 is switched off.
    void recordClearCounters(VkCommandBuffer cmd) const;

private:
    // GBufferPrimaryRays + CC, with the shared GBuffer's layout barriers and markWritten().
    void recordGBufferPrimaryRays(VkCommandBuffer cmd);
    // FilterDepth + CC.
    void recordFilterDepth(VkCommandBuffer cmd) const;
    // GenerateNearHZB: one dispatch per near HZB level (push constant arg0 = k), CC after each level.
    void recordGenerateNearHZB(VkCommandBuffer cmd) const;
    // ReconstructNormals + CC; records nothing while UB.UseReconstructedNormals == 0 (default).
    void recordReconstructNormals(VkCommandBuffer cmd) const;

    ComputePipeline &clearCountersPipeline;
    const GIUniformBlock &uniforms;
    GBuffer &gbuffer;

    std::unique_ptr<ComputePipeline> gbufferPrimaryRaysPipeline;
    std::unique_ptr<ComputePipeline> filterDepthPipeline;
    std::unique_ptr<ComputePipeline> generateNearHZBPipeline;
    std::unique_ptr<ComputePipeline> reconstructNormalsPipeline;

    // The shared GBuffer images have been moved out of UNDEFINED by GBufferPrimaryRays (they stay GENERAL
    // afterwards). A recreated GBuffer needs a new module or a reset of this flag.
    bool sharedGBufferInitialized{false};
};
