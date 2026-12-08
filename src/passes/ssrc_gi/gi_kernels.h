#pragma once
// GI kernel table, GI compute pipeline creation and the shared recording helpers (indirect
// arguments, ray list compaction, scan).
//
// Every GI compute pipeline is created by giCreateComputePipeline():
//   - bindings = GIResources::getBindings(), descriptorSetCount = 1: the pipeline's own set is
//     never bound; its layout is identically defined to GIResources' layout, so the set that
//     SSRCGIPass binds once per frame stays valid for every GI pipeline;
//   - push constants = sizeof(GIPushConstants) (one COMPUTE range at offset 0);
//   - requiredSubgroupSize = WAVE_SIZE (32) for every kernel, the 1-thread and 2D ones included;
//   - VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT for the W and flattened 1D
//     classes only. Vulkan allows the flag only when the workgroup X size is a
//     multiple of the subgroup size, which rules it out for 16 x 16, 8 x 8 and 1 x 1 groups.
//
// GI_KERNEL_TABLE lists every GI compute entry with its .spv and thread group class. New
// kernels add a row here (and their entry to COMPUTE_MULTI_ENTRY_SHADERS in CMakeLists.txt);
// the Stage module that records a kernel creates its pipeline with createPipeline(GIKernel).
// Kernels used by several Stages (GIGenerateDispatchIndirect, CompactRayTraces) get one
// pipeline, owned by SSRCGIPass and handed to the modules by reference.
#include "device.h"
#include "gi_barriers.h"
#include "gi_shared.h"
#include "pipeline.h"

#include <cstdint>
#include <memory>
#include <string>

class GIResources;

// ---------------------------------------------------------------------------------------------
// Thread group classes of the GI kernels (the "group" column of the Stage tables)
// ---------------------------------------------------------------------------------------------
enum class GIThreadGroupClass : uint8_t
{
    W,      // [numthreads(32, 1, 1)]; one workgroup = one full 32-wide subgroup
    TxT,    // [numthreads(16, 16, 1)]; wave use of class (a) only, width 32 but not full
    SxS,    // [numthreads(8, 8, 1)]; no wave use
    Single, // [numthreads(1, 1, 1)]; "1" in the dispatch tables (parameter generation)
    Flat1D, // 1D workgroup of a multiple of 32 threads (256 for a 16x16 tile, 64 for 8x8,
            // GI_SCAN_THREADS for GIScanSum): wave use of class (b), needs full subgroups
};

constexpr bool giRequiresFullSubgroups(GIThreadGroupClass c)
{
    return c == GIThreadGroupClass::W || c == GIThreadGroupClass::Flat1D;
}

constexpr const char *giThreadGroupClassName(GIThreadGroupClass c)
{
    switch (c)
    {
    case GIThreadGroupClass::W:
        return "W (32x1)";
    case GIThreadGroupClass::TxT:
        return "TxT (16x16)";
    case GIThreadGroupClass::SxS:
        return "SxS (8x8)";
    case GIThreadGroupClass::Single:
        return "1 (1x1)";
    case GIThreadGroupClass::Flat1D:
        return "flattened 1D";
    }
    return "?";
}

// ---------------------------------------------------------------------------------------------
// Kernel table: X(ID, .spv path under build/shaders, entry name, GIThreadGroupClass)
// ---------------------------------------------------------------------------------------------
#define GI_KERNEL_TABLE(X)                                                                         \
    /* Stage 0, ssrc_gi/gi_gbuffer.slang */                                                        \
    X(CLEAR_COUNTERS,             "ssrc_gi/gi_gbuffer.spv", "GIClearCounters",            W)       \
    X(GENERATE_DISPATCH_INDIRECT, "ssrc_gi/gi_gbuffer.spv", "GIGenerateDispatchIndirect", Single)  \
    X(GBUFFER_PRIMARY_RAYS,       "ssrc_gi/gi_gbuffer.spv", "GBufferPrimaryRays",         TxT)     \
    X(FILTER_DEPTH,               "ssrc_gi/gi_gbuffer.spv", "FilterDepth",                TxT)     \
    X(GENERATE_NEAR_HZB,          "ssrc_gi/gi_gbuffer.spv", "GenerateNearHZB",            TxT)     \
    X(RECONSTRUCT_NORMALS,        "ssrc_gi/gi_gbuffer.spv", "ReconstructNormals",         TxT)     \
    /* Stage 1, ssrc_gi/gi_direct.slang */                                                         \
    X(UPDATE_LIGHT_HEADERS,       "ssrc_gi/gi_direct.spv",  "UpdateLightHeaders",         W)       \
    X(INJECT_LIGHTS,              "ssrc_gi/gi_direct.spv",  "InjectLights",               W)       \
    X(SAMPLE_LIGHT_RAYS,          "ssrc_gi/gi_direct.spv",  "SampleLightRays",            TxT)     \
    X(TRACE_RAYS_IN_SCREEN_SPACE, "ssrc_gi/gi_direct.spv",  "TraceRaysInScreenSpace",     W)       \
    X(TRACE_SHADOW_RAYS,          "ssrc_gi/gi_direct.spv",  "TraceShadowRays",            W)       \
    X(RESOLVE_DIRECT_LIGHTING,    "ssrc_gi/gi_direct.spv",  "ResolveDirectLighting",      W)       \
    X(SPATIAL_FILTER_DIRECT_ILLUMINATION,                                                          \
                                  "ssrc_gi/gi_direct.spv",  "SpatialFilterDirectIllumination", TxT) \
    /* Shared by Stages 1 / 3 / 5 (one pipeline, SSRCGIPass), */                                  \
    /* ssrc_gi/gi_direct.slang */                                                                  \
    X(COMPACT_RAY_TRACES,         "ssrc_gi/gi_direct.spv",  "CompactRayTraces",           W)       \
    /* Stage 2 (the tile clear and the filter are recorded inside Stage 3), */                     \
    /* ssrc_gi/gi_hashgrid_kernels.slang. FilterHashGrids: 8x8, one group per tile, no wave ops */ \
    X(RESET_HASH_GRIDS,           "ssrc_gi/gi_hashgrid_kernels.spv", "SSRC_ResetHashGrids",        W)      \
    X(REINSERT_HASH_GRID_TILES,   "ssrc_gi/gi_hashgrid_kernels.spv", "SSRC_ReInsertHashGridTiles", W)      \
    X(PREPARE_CLEAR_NEW_HASH_GRID_TILE_CELLS,                                                      \
                                  "ssrc_gi/gi_hashgrid_kernels.spv", "SSRC_PrepareClearNewHashGridTileCells", Single) \
    X(CLEAR_NEW_HASH_GRID_TILE_CELLS,                                                              \
                                  "ssrc_gi/gi_hashgrid_kernels.spv", "SSRC_ClearNewHashGridTileCells", W)  \
    X(FILTER_HASH_GRIDS,          "ssrc_gi/gi_hashgrid_kernels.spv", "SSRC_FilterHashGrids",       SxS)    \
    /* Stage 3: probe allocation, update rays, hit shading, probe update, filtering and */        \
    /* padding, */                                                                                 \
    /* ssrc_gi/gi_probe_kernels.slang. AllocateAdaptiveProbes: WaveIsFirstLane as "first */       \
    /* thread of the workgroup", which needs the full 32-lane subgroup of class W */              \
    X(ALLOCATE_UNIFORM_PROBES,    "ssrc_gi/gi_probe_kernels.spv", "SSRC_AllocateUniformProbes",   W)      \
    X(ALLOCATE_ADAPTIVE_PROBES,   "ssrc_gi/gi_probe_kernels.spv", "SSRC_AllocateAdaptiveProbes",  W)      \
    X(PREPARE_PROBE_PROCESSING,   "ssrc_gi/gi_probe_kernels.spv", "SSRC_PrepareProbeProcessing",  Single) \
    X(REPROJECT_PROBE_HISTORY,    "ssrc_gi/gi_probe_kernels.spv", "SSRC_ReprojectProbeHistory",   W)      \
    X(ALLOCATE_PROBE_UPDATE_RAYS, "ssrc_gi/gi_probe_kernels.spv", "SSRC_AllocateProbeUpdateRays", W)      \
    X(SET_RAY_COUNTS,             "ssrc_gi/gi_probe_kernels.spv", "SSRC_SetRayCounts",            Single) \
    X(SAMPLE_PROBE_UPDATE_RAYS,   "ssrc_gi/gi_probe_kernels.spv", "SSRC_SampleProbeUpdateRays",   W)      \
    X(TRACE_RAYS_IN_SCREEN_SPACE_FOR_SSRC,                                                         \
                                  "ssrc_gi/gi_probe_kernels.spv", "TraceRaysInScreenSpaceForSSRC", W)     \
    X(TRACE_PROBE_UPDATE_RAYS,    "ssrc_gi/gi_probe_kernels.spv", "TraceProbeUpdateRays",         W)      \
    X(RESOLVE_RAY_DEPTHS,         "ssrc_gi/gi_probe_kernels.spv", "SSRC_ResolveRayDepths",        W)      \
    X(RESOLVE_HIT_LIGHTING_FROM_SCREEN_HISTORY,                                                    \
                                  "ssrc_gi/gi_probe_kernels.spv", "SSRC_ResolveHitLightingFromScreenHistory", W) \
    X(SSRC_SAMPLE_LIGHT_RAYS,     "ssrc_gi/gi_probe_kernels.spv", "SSRC_SampleLightRays",         W)      \
    X(TRACE_SHADOW_RAYS_NO_INDIRECTION,                                                            \
                                  "ssrc_gi/gi_probe_kernels.spv", "TraceShadowRaysNoIndirection", W)      \
    X(RESOLVE_HIT_DIRECT_LIGHTING_FROM_TRACE_RESULT,                                               \
                                  "ssrc_gi/gi_probe_kernels.spv", "SSRC_ResolveHitDirectLightingFromTraceResult", W) \
    X(RESOLVE_PROBE_UPDATE_RAY_RADIANCE_FROM_CELLS,                                                \
                                  "ssrc_gi/gi_probe_kernels.spv", "SSRC_ResolveProbeUpdateRayRadianceFromCells", W) \
    X(UPDATE_PROBES,              "ssrc_gi/gi_probe_kernels.spv", "SSRC_UpdateProbes",            W)      \
    X(FILTER_PROBES,              "ssrc_gi/gi_probe_kernels.spv", "SSRC_FilterProbes",            W)      \
    X(PAD_PROBE_TEXTURE_EDGES,    "ssrc_gi/gi_probe_kernels.spv", "SSRC_PadProbeTextureEdges",    W)      \
    /* Stage 3 and GISelfTestScan, ssrc_gi/gi_scan.slang */                                        \
    X(SCAN_SUM,                   "ssrc_gi/gi_scan.spv",    "GIScanSum",                  Flat1D)  \
    /* Stage 4, ssrc_gi/gi_integrate.slang. No wave ops */                                         \
    X(SSRC_INTEGRATE,             "ssrc_gi/gi_integrate.spv", "SSRC_Integrate",           TxT)     \
    X(FIXUP_INDIRECT_RADIANCE_HOLES,                                                               \
                                  "ssrc_gi/gi_integrate.spv", "FixupIndirectRadianceHoles", SxS)   \
    /* Stage 5, ssrc_gi/gi_reflection.slang. */                                                    \
    /* SpawnReflectionRays: wave use of class (a) only (one wave-aggregated atomic), 16x16 */     \
    /* without full subgroups. SpatialFilterReflection, TemporalDenoiseReflection: no wave ops */ \
    X(SPAWN_REFLECTION_RAYS,      "ssrc_gi/gi_reflection.spv", "SpawnReflectionRays",     TxT)     \
    X(TRACE_RAYS_IN_SCREEN_SPACE_FOR_REFLECTION,                                                   \
                                  "ssrc_gi/gi_reflection.spv", "TraceRaysInScreenSpaceForReflection", W) \
    X(TRACE_REFLECTION_RAYS,      "ssrc_gi/gi_reflection.spv", "TraceReflectionRays",     W)       \
    X(RESOLVE_REFLECTION_TRACE_RESULTS,                                                            \
                                  "ssrc_gi/gi_reflection.spv", "ResolveReflectionTraceResults", W) \
    X(SPATIAL_FILTER_REFLECTION,  "ssrc_gi/gi_reflection.spv", "SpatialFilterReflection", TxT)     \
    X(TEMPORAL_DENOISE_REFLECTION,                                                                 \
                                  "ssrc_gi/gi_reflection.spv", "TemporalDenoiseReflection", TxT)   \
    /* Stage 6, ssrc_gi/gi_composite.slang. Only FinalComposition uses wave ops: it adds its */    \
    /* STAT_NONFINITE_PIXELS count with one atomic per wave (class (a)) */                         \
    X(TEMPORAL_DENOISE_LIGHTING,  "ssrc_gi/gi_composite.spv", "TemporalDenoiseLighting",  TxT)     \
    X(FINAL_COMPOSITION,          "ssrc_gi/gi_composite.spv", "FinalComposition",         TxT)     \
    /* Shading LUT, once at init (GIDenoiseStage::init), ssrc_gi/gi_brdf_lut.slang */              \
    X(GENERATE_SHADING_LUT,       "ssrc_gi/gi_brdf_lut.spv", "GenerateShadingLUT",        SxS)     \
    /* GIDebugModule, ssrc_gi/gi_debug.slang. The two probe kernels: no wave ops */                \
    X(DEBUG_VISUALIZE_CHANNEL,    "ssrc_gi/gi_debug.spv",   "GIDebugVisualizeChannel",    TxT)     \
    X(DEBUG_VISUALIZE_PROBES,     "ssrc_gi/gi_debug.spv",   "Debug_SSRC_VisualizeProbes", W)       \
    X(DEBUG_PREPARE_VISUALIZE_PROBE_UPDATE_RAYS,                                                   \
                                  "ssrc_gi/gi_debug.spv",   "Debug_SSRC_PrepareVisualizeProbeUpdateRays", W) \
    /* Stability monitor (GIStabilityMonitor), ssrc_gi/gi_debug.slang. 16x16 tile as a */          \
    /* flattened 256-thread group: groupshared indexed by subgroup (class (b)) */                  \
    X(MEAN_LUMINANCE,             "ssrc_gi/gi_debug.spv",   "GIMeanLuminance",            Flat1D)  \
    /* GPU self-tests (gi_selftest.cpp), ssrc_gi/gi_debug.slang. One kernel per subgroup */        \
    /* configuration GI uses, created with the same class (hence flags) as the real kernels */     \
    X(SELF_TEST_SUBGROUP_1D32,    "ssrc_gi/gi_debug.spv",   "GISelfTestSubgroup1D32",     W)       \
    X(SELF_TEST_SUBGROUP_1D256,   "ssrc_gi/gi_debug.spv",   "GISelfTestSubgroup1D256",    Flat1D)  \
    X(SELF_TEST_SUBGROUP_1D64,    "ssrc_gi/gi_debug.spv",   "GISelfTestSubgroup1D64",     Flat1D)  \
    X(SELF_TEST_SUBGROUP_2D16,    "ssrc_gi/gi_debug.spv",   "GISelfTestSubgroup2D16",     TxT)     \
    X(SELF_TEST_SUBGROUP_2D8,     "ssrc_gi/gi_debug.spv",   "GISelfTestSubgroup2D8",      SxS)     \
    X(UNIFORM_ECHO,               "ssrc_gi/gi_debug.spv",   "GIUniformEcho",              Single)  \
    /* Hash grid keys / packing, fixed-point accumulation and octahedral mappings (no wave ops) */ \
    X(SELF_TEST_HASH_KEY,         "ssrc_gi/gi_debug.spv",   "GISelfTestHashKey",          W)       \
    X(SELF_TEST_QUANT,            "ssrc_gi/gi_debug.spv",   "GISelfTestQuant",            W)       \
    X(SELF_TEST_OCTA,             "ssrc_gi/gi_debug.spv",   "GISelfTestOcta",             W)

enum class GIKernel : uint32_t
{
#define GI_X(id, spv, entry, groupClass) id,
    GI_KERNEL_TABLE(GI_X)
#undef GI_X
    COUNT
};

inline constexpr uint32_t kGIKernelCount = static_cast<uint32_t>(GIKernel::COUNT);

struct GIKernelInfo
{
    const char *spv;   // relative to build/shaders (shaderPath)
    const char *entry; // OpEntryPoint name = VkPipelineShaderStageCreateInfo::pName
    GIThreadGroupClass groupClass;
    bool fullSubgroups; // giRequiresFullSubgroups(groupClass)
};

inline constexpr GIKernelInfo kGIKernelInfos[] = {
#define GI_X(id, spv, entry, groupClass) \
    {spv, entry, GIThreadGroupClass::groupClass, giRequiresFullSubgroups(GIThreadGroupClass::groupClass)},
    GI_KERNEL_TABLE(GI_X)
#undef GI_X
};
static_assert(sizeof(kGIKernelInfos) / sizeof(kGIKernelInfos[0]) == kGIKernelCount, "one GIKernelInfo per GIKernel");

constexpr const GIKernelInfo &giKernelInfo(GIKernel kernel) { return kGIKernelInfos[static_cast<uint32_t>(kernel)]; }

// ---------------------------------------------------------------------------------------------
// Pipeline creation
// ---------------------------------------------------------------------------------------------
// spv is relative to build/shaders. Throws std::runtime_error "SSRC_GI: ..." naming the entry
// and the file when the module cannot be read or the pipeline cannot be created.
std::unique_ptr<ComputePipeline> giCreateComputePipeline(Device &device, const GIResources &resources,
                                                         const std::string &spv, const std::string &entry,
                                                         bool requireFullSubgroups);
// Table-driven: spv, entry and the full-subgroup flag of kGIKernelInfos[kernel].
std::unique_ptr<ComputePipeline> giCreateComputePipeline(Device &device, const GIResources &resources,
                                                         GIKernel kernel);

// ---------------------------------------------------------------------------------------------
// GIGenerateDispatchIndirect ("generate" rows of the Stage tables)
// ---------------------------------------------------------------------------------------------
// One 1-thread dispatch that
//   1. clamps gCounters[sourceCounter] to limit and writes the clamped value back,
//   2. writes {ceil(clamped / threadsPerGroup), 1, 1} into gIndirectArgs[slot],
//   3. optionally copies gCounters[copySource] (default: the clamped source) to copyTarget,
//   4. optionally clears clearTarget (last, so a clear wins over the copy).
// One dispatch and one CI barrier do what would otherwise take a dispatch, a buffer copy and a
// buffer clear. Push constant layout: GI_GDI_* in gi_constants.h.
struct GIIndirectArgsRequest
{
    uint32_t sourceCounter;              // GI_COUNTER_*
    uint32_t slot;                       // GI_INDIRECT_SLOT_*
    uint32_t limit;                      // capacity of what sourceCounter counts
    uint32_t threadsPerGroup{WAVE_SIZE}; // 1: one workgroup per item (HG_FILTER)
    uint32_t copyTarget{GI_GDI_NONE};    // GI_COUNTER_* or GI_GDI_NONE
    uint32_t copySource{GI_GDI_NONE};    // GI_GDI_NONE: the clamped sourceCounter
    uint32_t clearTarget{GI_GDI_NONE};   // GI_COUNTER_* or GI_GDI_NONE
};

// Throws std::logic_error for an index outside GICounter / GIIndirectSlot or threadsPerGroup 0.
GIPushConstants giPackIndirectArgsRequest(const GIIndirectArgsRequest &request);

// Binds the GIGenerateDispatchIndirect pipeline, pushes the packed request, dispatches one
// workgroup and records CI. The caller re-binds its own pipeline afterwards.
void giRecordGenerateDispatchIndirect(VkCommandBuffer cmd, ComputePipeline &generateDispatchIndirect,
                                      const GIBarriers &barriers, const GIIndirectArgsRequest &request);

// ---------------------------------------------------------------------------------------------
// Indirect dispatch of a GI kernel
// ---------------------------------------------------------------------------------------------
// vkCmdDispatchIndirect offset of a gIndirectArgs slot (16 B per slot).
constexpr VkDeviceSize giIndirectSlotOffset(uint32_t slot)
{
    return VkDeviceSize(slot) * sizeof(GIDispatchIndirectCommand);
}

// Binds `pipeline`, pushes pc and records vkCmdDispatchIndirect(indirectArgs, slot) through
// GIBarriers::dispatchIndirect (FULL afterwards in all_barriers_full). indirectArgs is the
// gIndirectArgs buffer; the slot must have been written by a generate row ordered by its CI.
// Records no barrier after the dispatch. Throws std::logic_error for a slot outside
// GIIndirectSlot.
void giRecordDispatchIndirect(VkCommandBuffer cmd, ComputePipeline &pipeline, const GIBarriers &barriers,
                              VkBuffer indirectArgs, uint32_t slot, const GIPushConstants &pc);

// ---------------------------------------------------------------------------------------------
// Ray list compaction (CompactRayTraces, used by Stages 1, 3 and 5)
// ---------------------------------------------------------------------------------------------
// Compaction parity p of the frame being recorded: selects RAY_TO_TRACE_COUNT_p and
// ray_to_trace_list[p] (g_RWRayToTraceListBuffer_p)
// for the ray queue kernels, which receive it as push constant arg0. One instance, owned by
// SSRCGIPass, reset to 0 at the start of every GI frame and handed by reference to the Stage
// modules that use the ray queue; each compaction advances it, and the value carries from
// Stage 1 to Stage 5.
struct GIRayListParity
{
    uint32_t p{0}; // 0 or 1
};

// Records one compaction of ray list p into list p + 1 and advances `parity`:
//   1. generate: {RAY_TO_TRACE_COUNT_p -> slot, limit, clear RAY_TO_TRACE_COUNT_{p+1}} + CI
//      (giRecordGenerateDispatchIndirect: ceil(min(count, limit) / 32) groups),
//   2. CompactRayTraces indirect from slot with arg0 = p + CC (list p + 1, its counter),
//   3. parity.p = p ^ 1.
// limit is the capacity of the ray lists (GIResources::getRayQueueCapacity()). The caller
// re-binds its own pipeline afterwards.
void giRecordCompactRayTraces(VkCommandBuffer cmd, ComputePipeline &compactRayTraces,
                              ComputePipeline &generateDispatchIndirect, const GIBarriers &barriers,
                              VkBuffer indirectArgs, uint32_t slot, uint32_t limit, GIRayListParity &parity);

// ---------------------------------------------------------------------------------------------
// GIScanSum (Stage 3, exclusive scan of the probe update ray counts)
// ---------------------------------------------------------------------------------------------
// Binds the GIScanSum pipeline, pushes arg0 = elementCount, dispatches its single workgroup of
// GI_SCAN_THREADS threads and records CC. The kernel writes the exclusive scan of
// probe_update_ray_counts[0, n) to probe_update_ray_offsets[0, n) and the total to
// gCounters[GI_COUNTER_PROBE_UPDATE_RAY_REDUCE_COUNT], with n = elementCount clamped on the GPU
// to the length of both buffers (GIResources::bufferElementCount(GIBuf::PROBE_UPDATE_RAY_COUNTS)).
// The caller re-binds its own pipeline afterwards.
void giRecordScanSum(VkCommandBuffer cmd, ComputePipeline &scanSum, const GIBarriers &barriers,
                     uint32_t elementCount);
