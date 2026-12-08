#pragma once
// C++ mirror of src/passes/ssrc_gi/modules/gi_shared.slang: GPU structs shared across GI kernels (std430)
// and the gCounters / gIndirectArgs index enums. Constants live in gi_constants.h, which both
// sides include, so they cannot drift apart. Struct layouts are matched by field order and the
// sizeof / offsetof checks below; Slang uses PascalCase field names, C++ uses camelCase.
#include "gi_constants.h"
#include <glm/glm.hpp>
#include <vulkan/vulkan.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>

// ---------------------------------------------------------------------------------------------
// Derived constants: compile-time checks of the gi_constants.h values
// ---------------------------------------------------------------------------------------------
// GI pipelines are created with requiredSubgroupSize = WAVE_SIZE; kernels assume exactly this.
static_assert(WAVE_SIZE == 32, "GI kernels and pipeline creation assume a 32-wide subgroup");

// Light grid: the defaults (3 cascades of 16^3 cells) size the light grid buffers.
static_assert(LIGHT_GRID_MAX_NUM_CASCADES >= 3, "light_grid_num_cascades (3) must fit");
static_assert(LIGHT_GRID_MAX_GRID_SIZE >= 16, "light_grid_size (16) must fit");
// Light header packing (gi_lightgrid.slang): 6+6+6 bit grid index, 2 bit cascade, 2 bit type.
static_assert(LIGHT_GRID_MAX_GRID_SIZE <= 64, "grid index is packed into 6 bits per axis");
static_assert(LIGHT_GRID_MAX_NUM_CASCADES <= 4, "cascade index is packed into 2 bits");
static_assert(LIGHT_TYPE_DIRECTIONAL <= 3 && LIGHT_TYPE_SKY <= 3 && LIGHT_TYPE_AREA <= 3,
              "light type is packed into 2 bits");

// Screen probes.
static_assert(SSRC_PROBE_TEXTURE_TEXEL_COUNT == (1 << SSRC_PROBE_TEXTURE_TEXEL_COUNT_L2),
              "inconsistent SSRC_PROBE_TEXTURE_TEXEL_COUNT and SSRC_PROBE_TEXTURE_TEXEL_COUNT_L2");
static_assert(SSRC_PROBE_TEXTURE_TEXEL_COUNT == 64, "8x8 octahedral probe texels");
static_assert(SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE % WAVE_SIZE == 0,
              "probe update rays are allocated in whole waves");

// Hash grids.
static_assert(HASHGRIDS_TILE_CELL_WIDTH == (1 << HASHGRIDS_TILE_CELL_WIDTH_L2),
              "inconsistent HASHGRIDS_TILE_CELL_WIDTH and HASHGRIDS_TILE_CELL_WIDTH_L2");
static_assert(HASHGRIDS_TILE_CELL_MIP_OFFSET_0 == 0 && HASHGRIDS_TILE_CELL_MIP_OFFSET_1 == 64 &&
                  HASHGRIDS_TILE_CELL_MIP_OFFSET_2 == 80 && HASHGRIDS_TILE_CELL_MIP_OFFSET_3 == 84,
              "cell mip offsets inside a tile are {0, 64, 80, 84}");
static_assert(HASHGRIDS_NUM_CELLS_PER_TILE == 85, "8x8 + 4x4 + 2x2 + 1 cells per tile");
static_assert(HASHGRIDS_TILE_CELL_INDEX_MASK == (1 << (2 * HASHGRIDS_TILE_CELL_WIDTH_L2)) - 1,
              "mip0 cell index mask covers exactly one tile");
static_assert(HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER == 2048.0f,
              "hash grid fixed-point scale is 2048");

// GIScanSum: one 1D workgroup of whole subgroups whose partial sums fit one subgroup.
static_assert(GI_SCAN_THREADS % WAVE_SIZE == 0, "GIScanSum is created with full subgroups");
static_assert(GI_SCAN_THREADS / WAVE_SIZE <= WAVE_SIZE,
              "GIScanSum scans its per-subgroup partial sums with a single subgroup");

// Descriptor set bindings (gi_bindings.h adds the per-binding table checks).
static_assert(GI_NEAR_HZB_MAX_MIPS == 13, "near HZB bindings cover an HZB edge up to 4096");
static_assert(GI_BINDING_NEAR_HZB_MIP_12 == GI_BINDING_NEAR_HZB_MIP_0 + GI_NEAR_HZB_MAX_MIPS - 1,
              "near HZB mip bindings must be contiguous, one per GI_NEAR_HZB_MAX_MIPS");
static_assert(GI_BINDING_GI_COUNT == kGiBindingsSlangCount,
              "update kGiBindingsSlangCount together with the last GI_BINDING_* slot");
static_assert(GI_BINDING_SCENE_BASE == GI_BINDING_GI_COUNT, "scene segment follows the GI segment");
static_assert(GI_BINDING_SCENE_MESH_INFO == GI_BINDING_SCENE_BASE + GI_BINDING_SCENE_COUNT - 1,
              "scene segment has the 9 bindings of getDescriptorBindings(COMPUTE, true)");

// ---------------------------------------------------------------------------------------------
// gCounters indices (uint32 each). The order comes from GI_COUNTER_LIST in gi_constants.h,
// so gi_shared.slang gets identical values.
// ---------------------------------------------------------------------------------------------
enum GICounter : uint32_t
{
#define GI_X(name) GI_COUNTER_##name,
    GI_COUNTER_LIST(GI_X)
#undef GI_X
    GI_COUNTER_ENUM_COUNT
};
static_assert(GI_COUNTER_ENUM_COUNT <= GI_COUNTER_COUNT, "raise GI_COUNTER_COUNT");
static_assert(GI_COUNTER_RAY_TO_TRACE_COUNT_1 == GI_COUNTER_RAY_TO_TRACE_COUNT_0 + 1,
              "kernels select RAY_TO_TRACE_COUNT_0 + compaction parity");
static_assert(GI_COUNTER_HASH_ACTIVE_TILE_COUNT_1 == GI_COUNTER_HASH_ACTIVE_TILE_COUNT_0 + 1,
              "kernels select HASH_ACTIVE_TILE_COUNT_0 + UB.FrameParity");

// ---------------------------------------------------------------------------------------------
// gIndirectArgs slots. The order comes from GI_INDIRECT_SLOT_LIST in gi_constants.h.
// ---------------------------------------------------------------------------------------------
enum GIIndirectSlot : uint32_t
{
#define GI_X(name) GI_INDIRECT_SLOT_##name,
    GI_INDIRECT_SLOT_LIST(GI_X)
#undef GI_X
    GI_INDIRECT_SLOT_ENUM_COUNT
};
static_assert(GI_INDIRECT_SLOT_ENUM_COUNT <= GI_INDIRECT_SLOT_COUNT, "raise GI_INDIRECT_SLOT_COUNT");

// ---------------------------------------------------------------------------------------------
// Push constants shared by every GI pipeline: small per-dispatch arguments (counter index,
// indirect slot, mip level, filter pass, compaction parity, ...).
// ---------------------------------------------------------------------------------------------
struct GIPushConstants
{
    uint32_t arg0;
    uint32_t arg1;
    uint32_t arg2;
    uint32_t arg3;
};
static_assert(sizeof(GIPushConstants) == 16, "GIPushConstants must be 16 bytes");
static_assert(sizeof(GIPushConstants) <= 128, "must fit the guaranteed maxPushConstantsSize");
// GIGenerateDispatchIndirect packs counter and slot indices into the bytes of arg0
// (GI_GDI_* in gi_constants.h); GI_GDI_NONE must not be a valid counter index.
static_assert(GI_COUNTER_COUNT <= GI_GDI_NONE, "counter indices must fit one arg0 byte below GI_GDI_NONE");
static_assert(GI_INDIRECT_SLOT_COUNT <= GI_GDI_FIELD_MASK + 1, "slot indices must fit one arg0 byte");
static_assert(GI_GDI_CLEAR_TARGET_SHIFT + 8 == 32 && GI_GDI_COPY_TARGET_SHIFT + 8 == GI_GDI_CLEAR_TARGET_SHIFT &&
                  GI_GDI_SLOT_SHIFT + 8 == GI_GDI_COPY_TARGET_SHIFT && GI_GDI_SOURCE_SHIFT + 8 == GI_GDI_SLOT_SHIFT,
              "the four GIGenerateDispatchIndirect fields are the four bytes of arg0");

// ---------------------------------------------------------------------------------------------
// One gIndirectArgs slot (VkDispatchIndirectCommand layout). The slot stride
// is 16 bytes, so the vkCmdDispatchIndirect offset is slot * sizeof(GIDispatchIndirectCommand).
// ---------------------------------------------------------------------------------------------
struct GIDispatchIndirectCommand
{
    uint32_t threadGroupCountX;
    uint32_t threadGroupCountY;
    uint32_t threadGroupCountZ;
    uint32_t padding0;
};
static_assert(sizeof(GIDispatchIndirectCommand) == 16, "GIDispatchIndirectCommand must be 16 bytes");
static_assert(offsetof(GIDispatchIndirectCommand, threadGroupCountX) == offsetof(VkDispatchIndirectCommand, x), "");
static_assert(offsetof(GIDispatchIndirectCommand, threadGroupCountY) == offsetof(VkDispatchIndirectCommand, y), "");
static_assert(offsetof(GIDispatchIndirectCommand, threadGroupCountZ) == offsetof(VkDispatchIndirectCommand, z), "");
// GI_INDIRECT_SLOT_DEBUG_VISUALIZE_RAYS_DRAW stores a VkDrawIndirectCommand in the same slot.
static_assert(sizeof(VkDrawIndirectCommand) == sizeof(GIDispatchIndirectCommand),
              "a draw indirect command must fit one gIndirectArgs slot");

// ---------------------------------------------------------------------------------------------
// GI_Light_Buffer entry (std430, 64 B). Index 0 is the constant sky, 1..N are emissive
// triangles.
// ---------------------------------------------------------------------------------------------
struct GILightData
{
    glm::vec3 v0;       uint32_t type;        // world-space vertex 0; LIGHT_TYPE_SKY / LIGHT_TYPE_AREA
    glm::vec3 v1;       float    area;        // world-space vertex 1; world-space area
    glm::vec3 v2;       uint32_t sourceIndex; // world-space vertex 2; LightTriangle index, INVALID_U32 for the sky
    glm::vec3 radiance; float    luminance;   // emission.rgb * emission.a; rgbAverage(radiance)
};
static_assert(sizeof(GILightData) == 64, "GILightData must be 64 bytes (std430)");
static_assert(offsetof(GILightData, type) == 12, "");
static_assert(offsetof(GILightData, v1) == 16, "");
static_assert(offsetof(GILightData, area) == 28, "");
static_assert(offsetof(GILightData, v2) == 32, "");
static_assert(offsetof(GILightData, sourceIndex) == 44, "");
static_assert(offsetof(GILightData, radiance) == 48, "");
static_assert(offsetof(GILightData, luminance) == 60, "");

// ---------------------------------------------------------------------------------------------
// Packed probe update ray result (probe_update_ray_result, gi_probes.slang). Used on the CPU
// only for debug readback.
//   rgBypass: [15:0] f16(R), [30:16] f16(G) without its sign bit, [31] bBypass
//   bInvPdf:  [15:0] f16(B), [31:16] f16(InvPdf)
// ---------------------------------------------------------------------------------------------
struct GIPackedProbeUpdateRayResult
{
    uint32_t rgBypass;
    uint32_t bInvPdf;
};
static_assert(sizeof(GIPackedProbeUpdateRayResult) == 8, "GIPackedProbeUpdateRayResult must be 8 bytes");

// ---------------------------------------------------------------------------------------------
// packRadianceA16 result (ray_to_trace_result, packing.slang). Debug readback only.
//   rg: [15:0] f16(R), [31:16] f16(G)
//   bA: [15:0] f16(B), [31:16] unorm16(A)
// ---------------------------------------------------------------------------------------------
struct GIPackedRadianceA16
{
    uint32_t rg;
    uint32_t bA;
};
static_assert(sizeof(GIPackedRadianceA16) == 8, "GIPackedRadianceA16 must be 8 bytes");

static_assert(std::is_standard_layout<GIDispatchIndirectCommand>::value &&
                  std::is_standard_layout<GILightData>::value &&
                  std::is_standard_layout<GIPushConstants>::value,
              "GPU mirror structs must be standard layout for offsetof");
static_assert(std::is_trivially_copyable<GIDispatchIndirectCommand>::value &&
                  std::is_trivially_copyable<GILightData>::value &&
                  std::is_trivially_copyable<GIPushConstants>::value &&
                  std::is_trivially_copyable<GIPackedProbeUpdateRayResult>::value &&
                  std::is_trivially_copyable<GIPackedRadianceA16>::value,
              "GPU mirror structs are copied with memcpy / vkCmdUpdateBuffer");
