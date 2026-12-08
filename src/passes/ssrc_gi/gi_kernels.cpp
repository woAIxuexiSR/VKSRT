#include "gi_kernels.h"

#include "gi_resources.h"
#include "paths.h"

#include <stdexcept>

std::unique_ptr<ComputePipeline> giCreateComputePipeline(Device &device, const GIResources &resources,
                                                         const std::string &spv, const std::string &entry,
                                                         bool requireFullSubgroups)
{
    try
    {
        return std::make_unique<ComputePipeline>(device, 1, resources.getBindings(), shaderPath(spv),
                                                 sizeof(GIPushConstants), entry, WAVE_SIZE, requireFullSubgroups);
    }
    catch (const std::exception &e)
    {
        throw std::runtime_error("SSRC_GI: cannot create compute pipeline '" + entry + "' from " + shaderPath(spv) +
                                 " (requiredSubgroupSize " + std::to_string(WAVE_SIZE) +
                                 (requireFullSubgroups ? ", full subgroups" : "") + "): " + e.what());
    }
}

std::unique_ptr<ComputePipeline> giCreateComputePipeline(Device &device, const GIResources &resources,
                                                         GIKernel kernel)
{
    const GIKernelInfo &info = giKernelInfo(kernel);
    return giCreateComputePipeline(device, resources, info.spv, info.entry, info.fullSubgroups);
}

namespace
{
void requireCounter(const char *field, uint32_t value, bool allowNone)
{
    if (allowNone && value == GI_GDI_NONE)
        return;
    if (value >= GI_COUNTER_ENUM_COUNT)
        throw std::logic_error(std::string("SSRC_GI: GIIndirectArgsRequest::") + field + " = " +
                               std::to_string(value) + " is not a GICounter (count " +
                               std::to_string(GI_COUNTER_ENUM_COUNT) + ")");
}
} // namespace

GIPushConstants giPackIndirectArgsRequest(const GIIndirectArgsRequest &request)
{
    requireCounter("sourceCounter", request.sourceCounter, false);
    requireCounter("copyTarget", request.copyTarget, true);
    requireCounter("copySource", request.copySource, true);
    requireCounter("clearTarget", request.clearTarget, true);
    if (request.slot >= GI_INDIRECT_SLOT_ENUM_COUNT)
        throw std::logic_error("SSRC_GI: GIIndirectArgsRequest::slot = " + std::to_string(request.slot) +
                               " is not a GIIndirectSlot (count " + std::to_string(GI_INDIRECT_SLOT_ENUM_COUNT) + ")");
    if (request.threadsPerGroup == 0)
        throw std::logic_error("SSRC_GI: GIIndirectArgsRequest::threadsPerGroup must be >= 1");

    GIPushConstants pc{};
    pc.arg0 = (request.sourceCounter << GI_GDI_SOURCE_SHIFT) | (request.slot << GI_GDI_SLOT_SHIFT) |
              (request.copyTarget << GI_GDI_COPY_TARGET_SHIFT) | (request.clearTarget << GI_GDI_CLEAR_TARGET_SHIFT);
    pc.arg1 = request.limit;
    pc.arg2 = request.threadsPerGroup;
    if (request.copyTarget == GI_GDI_NONE)
        pc.arg3 = GI_GDI_NONE;
    else
        pc.arg3 = request.copySource == GI_GDI_NONE ? request.sourceCounter : request.copySource;
    return pc;
}

void giRecordGenerateDispatchIndirect(VkCommandBuffer cmd, ComputePipeline &generateDispatchIndirect,
                                      const GIBarriers &barriers, const GIIndirectArgsRequest &request)
{
    GIPushConstants pc = giPackIndirectArgsRequest(request);
    generateDispatchIndirect.bindPipeline(cmd);
    generateDispatchIndirect.pushConstants(cmd, &pc);
    barriers.dispatch(cmd, 1);
    barriers.ci(cmd);
}

void giRecordDispatchIndirect(VkCommandBuffer cmd, ComputePipeline &pipeline, const GIBarriers &barriers,
                              VkBuffer indirectArgs, uint32_t slot, const GIPushConstants &pc)
{
    if (slot >= GI_INDIRECT_SLOT_ENUM_COUNT)
        throw std::logic_error("SSRC_GI: indirect dispatch slot " + std::to_string(slot) +
                               " is not a GIIndirectSlot (count " + std::to_string(GI_INDIRECT_SLOT_ENUM_COUNT) + ")");
    GIPushConstants constants = pc; // ComputePipeline::pushConstants takes a non-const pointer
    pipeline.bindPipeline(cmd);
    pipeline.pushConstants(cmd, &constants);
    barriers.dispatchIndirect(cmd, indirectArgs, giIndirectSlotOffset(slot));
}

void giRecordCompactRayTraces(VkCommandBuffer cmd, ComputePipeline &compactRayTraces,
                              ComputePipeline &generateDispatchIndirect, const GIBarriers &barriers,
                              VkBuffer indirectArgs, uint32_t slot, uint32_t limit, GIRayListParity &parity)
{
    const uint32_t p = parity.p & 1u;
    const uint32_t next = p ^ 1u;

    GIIndirectArgsRequest request{};
    request.sourceCounter = GI_COUNTER_RAY_TO_TRACE_COUNT_0 + p;
    request.slot = slot;
    request.limit = limit;
    request.clearTarget = GI_COUNTER_RAY_TO_TRACE_COUNT_0 + next;
    giRecordGenerateDispatchIndirect(cmd, generateDispatchIndirect, barriers, request); // + CI

    GIPushConstants pc{};
    pc.arg0 = p;
    giRecordDispatchIndirect(cmd, compactRayTraces, barriers, indirectArgs, slot, pc);
    barriers.cc(cmd); // ray_to_trace_list[p + 1], RAY_TO_TRACE_COUNT_{p+1}

    parity.p = next;
}

void giRecordScanSum(VkCommandBuffer cmd, ComputePipeline &scanSum, const GIBarriers &barriers,
                     uint32_t elementCount)
{
    GIPushConstants pc{};
    pc.arg0 = elementCount;
    scanSum.bindPipeline(cmd);
    scanSum.pushConstants(cmd, &pc);
    barriers.dispatch(cmd, 1); // one workgroup covers any length (block loop with carry)
    barriers.cc(cmd);
}
