#pragma once
// GIStageBase: the common shape of the 7 GI Stage modules and the debug module. Modules are
// owned and orchestrated by SSRCGIPass;
// they are not PassBase passes.
//
//   - Constructed with non-owning references to the device, GIResources, the parsed GIConfig
//     and GIBarriers, all owned by SSRCGIPass and outliving the module.
//   - init() builds the module's ComputePipelines with createPipeline(GIKernel) from the kernel
//     table in gi_kernels.h: resources.getBindings() (one descriptor set),
//     sizeof(GIPushConstants), an entry of a multi-entry .spv, always requiredSubgroupSize = 32
//     and, for W and flattened 1D kernels, full subgroups. Kernels shared by several Stages
//     (GIGenerateDispatchIndirect, CompactRayTraces) and the frame's ray list parity
//     (GIRayListParity) are owned by SSRCGIPass and passed in by reference.
//   - record() only records this Stage's commands into cmd. SSRCGIPass has already bound the
//     GIResources descriptor set for frame parity currentFrame (compatible with every GI pipeline
//     layout), recorded the frame-begin barriers and owns the barriers between modules. Inside a
//     module, use GIBarriers for the barriers between dependent commands and its recording
//     helpers for dispatches, copies and clears (all_barriers_full).
//   - drawUI(panel) draws the module's own ImGui section: its tunable UB
//     fields and JSON params first, then its kernel rows. SSRCGIPass draws the collapsing header
//     and the Stage's enable switch around it. The module edits GIConfig only there, through
//     GIPanelContext::config, and reports the kind of change in the context.
//   - The enabled flag mirrors GIConfig::stageEnabled; SSRCGIPass keeps both in sync and skips
//     record() of a disabled module.
#include "device.h"
#include "gi_barriers.h"
#include "gi_config.h"
#include "gi_kernels.h"

#include <cstdint>
#include <memory>

class GIResources;

// Edits of one root panel draw, handed to every module's drawUI(). The modules read
// GIConfig through their const `config` when they record; config here is the same object (owned
// by SSRCGIPass), writable for the panel. After drawing, SSRCGIPass applies the flags: the block
// is re-uploaded for the frame recorded next (online the panel is drawn between update() and
// recordCommand()), the stability monitor restarts its static frame count, and a requested hash
// grid reset is recorded in the next frame in which Stage 2 runs.
struct GIPanelContext
{
    GIConfig &config;
    // A GIUniformBlock input changed (a GITunables field or a param written into the block).
    bool uniformsChanged{false};
    // The composed image changes: GIStabilityMonitor::markSceneChanged() (every panel change
    // except all_barriers_full and the debug output).
    bool imageChanged{false};
    // The hash grid's persistent state must be reset (SSRC_ResetHashGrids, hashGridResetPending).
    bool hashGridResetRequested{false};

    explicit GIPanelContext(GIConfig &_config) : config(_config) {}

    // A UB input that changes the composed image.
    void imageParamChanged()
    {
        uniformsChanged = true;
        imageChanged = true;
    }
};

class GIStageBase
{
protected:
    Device &device;
    GIResources &resources;
    const GIConfig &config;
    const GIBarriers &barriers;
    bool enabled{true};

    // Pipeline of a GI_KERNEL_TABLE entry (gi_kernels.h): GIResources bindings, one set,
    // sizeof(GIPushConstants), requiredSubgroupSize 32, full subgroups for W / flattened 1D.
    std::unique_ptr<ComputePipeline> createPipeline(GIKernel kernel) const
    {
        return giCreateComputePipeline(device, resources, kernel);
    }

public:
    GIStageBase(Device &_device, GIResources &_resources, const GIConfig &_config, const GIBarriers &_barriers)
        : device(_device), resources(_resources), config(_config), barriers(_barriers) {}
    virtual ~GIStageBase() = default;

    GIStageBase(const GIStageBase &) = delete;
    GIStageBase &operator=(const GIStageBase &) = delete;

    // Builds this module's ComputePipelines.
    virtual void init() = 0;
    // Records this Stage's dispatches for the frame with parity currentFrame.
    virtual void record(VkCommandBuffer cmd, uint32_t currentFrame) = 0;
    // The module's own ImGui panel; edits go through panel (see GIPanelContext).
    virtual void drawUI(GIPanelContext &panel) = 0;

    void setEnabled(bool e) { enabled = e; }
    bool isEnabled() const { return enabled; }
};
