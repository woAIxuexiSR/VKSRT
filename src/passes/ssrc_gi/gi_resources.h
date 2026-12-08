#pragma once
// GIResources: owns every GI buffer and texture, the per-frame UBOs, the counter readback
// buffers, the two GI samplers and the unified GI descriptor set (layout, pool, one set per
// frame parity), and reports their memory use.
//
// Resource tables. GI_TEX_TABLE / GI_BUF_TABLE list every GI resource with
// its format (textures) or element size (buffers) and its number of physical copies. Element
// counts and texture sizes depend on the resolution and on GIConfig; GIResources computes them
// (gi_resources.cpp). The binding -> resource map in gi_resources.cpp is static_asserted to cover
// every GI binding with a resource of matching descriptor type and format.
//
// Ping-pong. A resource with 2 copies is either
//   - a cross-frame history: descriptor set p binds copy p to the [cur] views (no suffix,
//     _SAMPLED) and copy 1 - p to the [prev] views (_PREV, _PREV_SAMPLED); or
//   - bound twice at once (HASH_ACTIVE_TILE_LIST, RAY_TO_TRACE_LIST): binding _0 is always
//     copy 0 and binding _1 is always copy 1, the kernels choose by UB.FrameParity or by the
//     compaction parity in push constants.
// The parity p is currentFrame (MAX_FRAMES_IN_FLIGHT == 2), so set p also binds UBO p.
//
// Every image lives in VK_IMAGE_LAYOUT_GENERAL after creation (cleared to zero), except that
// SSRCGIPass moves `radiance` between GENERAL and the downstream pass's read layout.
#include "gi_bindings.h"
#include "gi_config.h"
#include "gi_shared.h"
#include "gi_uniforms.h"

#include "device.h"
#include "pipeline.h"
#include "resource.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

class GBuffer;
class RayTracingModel;

// ---------------------------------------------------------------------------------------------
// Texture size classes (W x H = render extent; Wp x Hp = probe map).
// ---------------------------------------------------------------------------------------------
enum class GITexSize : uint8_t
{
    Screen,            // W x H
    NearHZB,           // B x B, full mip chain; B = max(ceilPow2(W), ceilPow2(H)) / 2
    Probe,             // Wp x Hp; Wp = ceil(W / 16), Hp = ceil(max_num_probes / Wp)
    ProbeAtlas,        // 8 Wp x 8 Hp (8x8 octahedral texels per probe)
    ProbeAtlasPadded,  // 10 Wp x 10 Hp (8x8 texels plus a 1 texel border)
    ProbeSH,           // 2 Wp x Hp
    TileAdaptiveIndex, // 16 ceil(W/16) x 16 ceil(H/16) (address (rank%16, rank/16) * tiles + tile)
    ShadingLUT,        // 32 x 32, the only resolution-independent texture
};

// X(ID, name, VK_FORMAT_ suffix, GITexSize, copies). Names follow the GI-1.0 texture names.
// Comments inside the list must be /* */ (a // comment would swallow the backslash).
#define GI_TEX_TABLE(X)                                                                                      \
    /* G-buffer and screen-level textures */                                                                 \
    X(G_WORLD_POSITION,                          "G_world_position",                          R32G32B32A32_SFLOAT, Screen,            1) \
    X(G_DEPTH,                                   "G_depth",                                   R16G16_SFLOAT,       Screen,            1) \
    X(G_FILTERED_DEPTH,                          "G_filtered_depth",                          R32_SFLOAT,          Screen,            2) \
    X(G_ZDEPTH,                                  "G_zdepth",                                  R32_SFLOAT,          Screen,            2) \
    X(G_ALBEDO_ALPHA,                            "G_albedo_alpha",                            R8G8B8A8_UNORM,      Screen,            1) \
    X(G_MATERIAL,                                "G_material",                                R8G8_UNORM,          Screen,            1) \
    X(G_NORMAL,                                  "G_normal",                                  R8G8B8A8_UNORM,      Screen,            2) \
    X(G_EMISSION_ALPHA,                          "G_emission_alpha",                          R16G16B16A16_SFLOAT, Screen,            1) \
    X(NEAR_HZB,                                  "near_HZB",                                  R32_SFLOAT,          NearHZB,           1) \
    X(DEBUG_TEXTURE,                             "debug",                                     R16G16B16A16_SFLOAT, Screen,            1) \
    /* Lighting textures */                                                                                  \
    X(DIRECT_ILLUMINATION,                       "direct_illumination",                       R16G16B16A16_SFLOAT, Screen,            2) \
    X(FILTERED_DIRECT_ILLUMINATION,              "filtered_direct_illumination",              R16G16B16A16_SFLOAT, Screen,            1) \
    X(INDIRECT_ILLUMINATION,                     "indirect_illumination",                     R16G16B16A16_SFLOAT, Screen,            2) \
    X(FILTERED_INDIRECT_ILLUMINATION,            "filtered_indirect_illumination",            R16G16B16A16_SFLOAT, Screen,            1) \
    X(RADIANCE,                                  "radiance",                                  R16G16B16A16_SFLOAT, Screen,            1) \
    X(HISTORY_DIFFUSE_RADIANCE_WITHOUT_EMISSION, "history_diffuse_radiance_without_emission", R16G16B16A16_SFLOAT, Screen,            1) \
    X(REFLECTION,                                "reflection",                                R16G16B16A16_SFLOAT, Screen,            2) \
    X(FILTERED_REFLECTION,                       "filtered_reflection",                       R16G16B16A16_SFLOAT, Screen,            1) \
    X(REFLECTION_DIRECTION,                      "reflection_direction",                      R32_UINT,            Screen,            1) \
    X(REFLECTION_STD_RAY_DEPTH,                  "reflection_STD_ray_depth",                  R16G16B16A16_SFLOAT, Screen,            1) \
    X(FILTERED_REFLECTION_STD_RAY_DEPTH,         "filtered_reflection_STD_ray_depth",         R16G16B16A16_SFLOAT, Screen,            1) \
    X(FALLBACK_REFLECTION,                       "fallback_reflection",                       R16G16B16A16_SFLOAT, Screen,            2) \
    X(SHADING_LUT,                               "shading_LUT",                               R16G16_SFLOAT,       ShadingLUT,        1) \
    /* Probe textures */                                                                                     \
    X(PROBE_SCREEN_COORDS,                       "probe_screen_coords",                       R32_UINT,            Probe,             2) \
    X(PROBE_LINEAR_DEPTH,                        "probe_linear_depth",                        R32_SFLOAT,          Probe,             2) \
    X(PROBE_WORLD_POSITION,                      "probe_world_position",                      R32G32B32A32_SFLOAT, Probe,             2) \
    X(PROBE_NORMAL,                              "probe_normal",                              R32_UINT,            Probe,             2) \
    X(PROBE_COLOR,                               "probe_color",                               R16G16B16A16_SFLOAT, ProbeAtlas,        2) \
    X(PROBE_SAMPLE_COLOR,                        "probe_sample_color",                        R16G16B16A16_SFLOAT, ProbeAtlasPadded,  1) \
    X(PROBE_SH_COEFFICIENTS_R,                   "probe_SH_coefficients_R",                   R16G16B16A16_SFLOAT, ProbeSH,           1) \
    X(PROBE_SH_COEFFICIENTS_G,                   "probe_SH_coefficients_G",                   R16G16B16A16_SFLOAT, ProbeSH,           1) \
    X(PROBE_SH_COEFFICIENTS_B,                   "probe_SH_coefficients_B",                   R16G16B16A16_SFLOAT, ProbeSH,           1) \
    X(PROBE_IRRADIANCE,                          "probe_irradiance",                          R16G16B16A16_SFLOAT, Probe,             1) \
    X(PROBE_HISTORY_TRUST,                       "probe_history_trust",                       R32_SFLOAT,          Probe,             1) \
    X(TILE_ADAPTIVE_PROBE_COUNT,                 "tile_adaptive_probe_count",                 R32_UINT,            Probe,             2) \
    X(TILE_ADAPTIVE_PROBE_INDEX,                 "tile_adaptive_probe_index",                 R16_UINT,            TileAdaptiveIndex, 2)

// X(ID, name, element bytes, copies). Element counts: GIResources::bufferElementCount().
#define GI_BUF_TABLE(X)                                                                                \
    /* Core */                                                                                         \
    X(COUNTERS,                                        "gCounters",                                        sizeof(uint32_t),                  1) \
    X(INDIRECT_ARGS,                                   "gIndirectArgs",                                    sizeof(GIDispatchIndirectCommand), 1) \
    /* Light grid and lights */                                                                        \
    X(GRID_LIGHT_COUNT,                                "LightGrid_grid_light_count",                       sizeof(uint32_t),                  1) \
    X(GRID_LIGHT_LIST_OFFSET,                          "LightGrid_grid_light_list_offset",                 sizeof(uint32_t),                  1) \
    X(GRID_LIGHT_LIST,                                 "LightGrid_grid_light_list",                        sizeof(uint32_t),                  1) \
    X(GRID_RESERVOIR_WEIGHT,                           "LightGrid_grid_reservoir_weight",                  sizeof(float),                     1) \
    X(LIGHT_DATA,                                      "GI_Light_Buffer",                                  sizeof(GILightData),               1) \
    X(LIGHT_HEADERS,                                   "light_headers",                                    2 * sizeof(uint32_t),              1) \
    /* Hash grids */                                                                                   \
    X(HASH_FREE_TILE_LIST,                             "HashGrids_free_tile_list",                         sizeof(uint32_t),                  1) \
    X(HASH_TILE_TIMESTAMP,                             "HashGrids_tile_timestamp",                         sizeof(uint32_t),                  1) \
    X(HASH_TILE_BUCKET_HASH,                           "HashGrids_tile_bucket_hash",                       sizeof(uint32_t),                  1) \
    X(HASH_UPDATE_TILE_LIST,                           "HashGrids_update_tile_list",                       sizeof(uint32_t),                  1) \
    X(HASH_BUCKET_HASH,                                "HashGrids_bucket_hash",                            sizeof(uint32_t),                  1) \
    X(HASH_BUCKET_TILE_INDEX,                          "HashGrids_bucket_tile_index",                      sizeof(uint32_t),                  1) \
    X(HASH_CELL_VALUE,                                 "HashGrids_cell_value",                             2 * sizeof(uint32_t),              1) \
    X(HASH_UPDATE_CELL_VALUE_X,                        "HashGrids_update_cell_value_X",                    4 * sizeof(uint32_t),              1) \
    X(HASH_ACTIVE_TILE_LIST,                           "HashGrids_active_tile_list",                       sizeof(uint32_t),                  2) \
    /* Probe update rays */                                                                            \
    X(PROBE_UPDATE_RAY_COUNTS,                         "probe_update_ray_counts",                          sizeof(uint32_t),                  1) \
    X(PROBE_UPDATE_RAY_OFFSETS,                        "probe_update_ray_offsets",                         sizeof(uint32_t),                  1) \
    X(SCAN_PARTIAL_SUMS,                               "scan_partial_sums",                                sizeof(uint32_t),                  1) \
    X(PROBE_UPDATE_RAY_PROBE,                          "probe_update_ray_probe",                           sizeof(uint32_t),                  1) \
    X(PROBE_UPDATE_RAY_DIRECTION,                      "probe_update_ray_direction",                       sizeof(uint32_t),                  1) \
    X(PROBE_UPDATE_RAY_DEPTH,                          "probe_update_ray_depth",                           sizeof(float),                     1) \
    X(PROBE_UPDATE_RAY_HIT_SHADE_LIST,                 "probe_update_ray_hit_shade_list",                  sizeof(uint32_t),                  1) \
    X(PROBE_UPDATE_RAY_RESOLVE_BUCKET_AND_CELL_OFFSET, "probe_update_ray_resolve_bucket_and_cell_offset",  sizeof(uint32_t),                  1) \
    X(PROBE_UPDATE_RAY_RESULT,                         "probe_update_ray_result",                          sizeof(GIPackedProbeUpdateRayResult), 1) \
    /* Generic ray queue */                                                                            \
    X(RAY_TO_TRACE_LIST,                               "ray_to_trace_list",                                sizeof(uint32_t),                  2) \
    X(RAY_TO_TRACE_DIRECTION,                          "ray_to_trace_direction",                           sizeof(uint32_t),                  1) \
    X(RAY_TO_TRACE_ORIGIN,                             "ray_to_trace_origin",                              3 * sizeof(float),                 1) \
    X(RAY_TO_TRACE_UV_POSITION,                        "ray_to_trace_UV_position",                         sizeof(uint32_t),                  1) \
    X(RAY_TO_TRACE_FLAGS,                              "ray_to_trace_flags",                               sizeof(uint32_t),                  1) \
    X(RAY_TO_TRACE_RESULT,                             "ray_to_trace_result",                              sizeof(GIPackedRadianceA16),       1) \
    /* Direct illumination rays */                                                                     \
    X(DI_RAY_OCCLUSION_THRESHOLD,                      "direct_illumination_ray_occlusion_threshold",      sizeof(float),                     1) \
    X(DI_RAY_CONTRIBUTION,                             "direct_illumination_ray_contribution",             2 * sizeof(uint32_t),              1) \
    X(DI_RAY_PROBE_UPDATE_RAY_INDEX,                   "direct_illumination_ray_probe_update_ray_index",   sizeof(uint32_t),                  1) \
    /* Blue noise tables (gi_bluenoise_tables.h) */                                                    \
    X(BLUENOISE_SOBOL,                                 "bluenoise_sobol",                                  sizeof(int32_t),                   1) \
    X(BLUENOISE_RANKING_TILE,                          "bluenoise_ranking_tile",                           sizeof(int32_t),                   1) \
    X(BLUENOISE_SCRAMBLING_TILE,                       "bluenoise_scrambling_tile",                        sizeof(int32_t),                   1) \
    /* Debug buffers (1-element placeholders in Release builds, except ray vertex / color) */         \
    X(DEBUG_DI_PIXEL_RAY_INDEX,                        "Debug_direct_illumination_pixel_ray_index",        sizeof(uint32_t),                  1) \
    X(DEBUG_SSRC_PROBE_INDEX,                          "Debug_SSRC_probe_index",                           2 * sizeof(int32_t),               1) \
    X(DEBUG_VISUALIZE_RAY_VERTEX,                      "Debug_visualize_ray_vertex",                       4 * sizeof(float),                 1) \
    X(DEBUG_VISUALIZE_RAY_COLOR,                       "Debug_visualize_ray_color",                        4 * sizeof(float),                 1) \
    X(DEBUG_VISUALIZE_RAY_RAY_INDEX,                   "Debug_visualize_ray_ray_index",                    sizeof(int32_t),                   1) \
    /* GPU self-test scratch (gi_selftest.cpp), full size in every build */                         \
    X(SELF_TEST,                                       "self_test",                                        sizeof(uint32_t),                  1) \
    /* Stability monitor: GIMeanLuminance partial sums, one float per 16x16 tile */                \
    X(MEAN_LUMINANCE_PARTIAL_SUMS,                     "mean_luminance_partial_sums",                      sizeof(float),                     1)

enum class GITex : uint32_t
{
#define GI_X(id, name, format, size, copies) id,
    GI_TEX_TABLE(GI_X)
#undef GI_X
    COUNT
};

enum class GIBuf : uint32_t
{
#define GI_X(id, name, elementBytes, copies) id,
    GI_BUF_TABLE(GI_X)
#undef GI_X
    COUNT
};

inline constexpr uint32_t kGITexCount = static_cast<uint32_t>(GITex::COUNT);
inline constexpr uint32_t kGIBufCount = static_cast<uint32_t>(GIBuf::COUNT);
// Most physical copies of one resource (ping-pong).
inline constexpr uint32_t kGIMaxCopies = 2;

struct GITexInfo
{
    const char *name;
    VkFormat format;
    GITexSize size;
    uint32_t copies;
};

struct GIBufInfo
{
    const char *name;
    uint32_t elementBytes;
    uint32_t copies;
};

inline constexpr GITexInfo kGITexInfos[] = {
#define GI_X(id, name, format, size, copies) {name, VK_FORMAT_##format, GITexSize::size, copies},
    GI_TEX_TABLE(GI_X)
#undef GI_X
};

inline constexpr GIBufInfo kGIBufInfos[] = {
#define GI_X(id, name, elementBytes, copies) {name, static_cast<uint32_t>(elementBytes), copies},
    GI_BUF_TABLE(GI_X)
#undef GI_X
};

static_assert(sizeof(kGITexInfos) / sizeof(kGITexInfos[0]) == kGITexCount, "one GITexInfo per GITex");
static_assert(sizeof(kGIBufInfos) / sizeof(kGIBufInfos[0]) == kGIBufCount, "one GIBufInfo per GIBuf");

constexpr const GITexInfo &giTexInfo(GITex id) { return kGITexInfos[static_cast<uint32_t>(id)]; }
constexpr const GIBufInfo &giBufInfo(GIBuf id) { return kGIBufInfos[static_cast<uint32_t>(id)]; }

// ---------------------------------------------------------------------------------------------
// Memory accounting groups of the memory report. The texture groups are the three kinds of GI
// textures in GI_TEX_TABLE; the buffer groups sum to the "Buffers (incl. debug)" line of the
// report. The two UBOs and the two counter readback buffers are counted in MiscBuffers (with
// gCounters, gIndirectArgs, the scan partial sums and the blue noise tables); so are the GPU
// self-test scratch buffer and the stability monitor's mean luminance partial sums with their
// two readback buffers.
// ---------------------------------------------------------------------------------------------
enum class GIMemoryGroup : uint32_t
{
    GBufferScreenTextures, // G-buffer and screen-level textures
    LightingTextures,
    ProbeTextures,
    LightGridBuffers,
    LightBuffers,          // GI_Light_Buffer, light headers
    HashGridBuffers,
    ProbeUpdateRayBuffers,
    RayQueueBuffers,       // generic ray queue
    DIRayBuffers,          // direct illumination rays
    MiscBuffers,           // counters, indirect args, scan partial sums, blue noise, self-test, UBOs, readback
    DebugBuffers,          // 1-element placeholders in Release builds
    COUNT
};

inline constexpr uint32_t kGIMemoryGroupCount = static_cast<uint32_t>(GIMemoryGroup::COUNT);
// Groups from this one on are buffers, the ones before it textures.
inline constexpr GIMemoryGroup kGIFirstBufferMemoryGroup = GIMemoryGroup::LightGridBuffers;

constexpr bool giIsBufferMemoryGroup(GIMemoryGroup g)
{
    return static_cast<uint32_t>(g) >= static_cast<uint32_t>(kGIFirstBufferMemoryGroup) && g != GIMemoryGroup::COUNT;
}

constexpr const char *giMemoryGroupName(GIMemoryGroup g)
{
    switch (g)
    {
    case GIMemoryGroup::GBufferScreenTextures:
        return "G-buffer and screen-level textures";
    case GIMemoryGroup::LightingTextures:
        return "Lighting textures";
    case GIMemoryGroup::ProbeTextures:
        return "Probe textures";
    case GIMemoryGroup::LightGridBuffers:
        return "light grid";
    case GIMemoryGroup::LightBuffers:
        return "lights";
    case GIMemoryGroup::HashGridBuffers:
        return "hash grids";
    case GIMemoryGroup::ProbeUpdateRayBuffers:
        return "probe update rays";
    case GIMemoryGroup::RayQueueBuffers:
        return "generic ray queue";
    case GIMemoryGroup::DIRayBuffers:
        return "direct illumination rays";
    case GIMemoryGroup::MiscBuffers:
        return "misc (counters, scan, blue noise, self-test, UBOs, readback)";
    case GIMemoryGroup::DebugBuffers:
        return "debug";
    case GIMemoryGroup::COUNT:
        break;
    }
    return "?";
}

// Group of every table entry. A new GI_TEX_TABLE / GI_BUF_TABLE entry without a case here
// fails the static_asserts below.
constexpr GIMemoryGroup giTexMemoryGroup(GITex id)
{
    switch (id)
    {
    case GITex::G_WORLD_POSITION:
    case GITex::G_DEPTH:
    case GITex::G_FILTERED_DEPTH:
    case GITex::G_ZDEPTH:
    case GITex::G_ALBEDO_ALPHA:
    case GITex::G_MATERIAL:
    case GITex::G_NORMAL:
    case GITex::G_EMISSION_ALPHA:
    case GITex::NEAR_HZB:
    case GITex::DEBUG_TEXTURE:
        return GIMemoryGroup::GBufferScreenTextures;
    case GITex::DIRECT_ILLUMINATION:
    case GITex::FILTERED_DIRECT_ILLUMINATION:
    case GITex::INDIRECT_ILLUMINATION:
    case GITex::FILTERED_INDIRECT_ILLUMINATION:
    case GITex::RADIANCE:
    case GITex::HISTORY_DIFFUSE_RADIANCE_WITHOUT_EMISSION:
    case GITex::REFLECTION:
    case GITex::FILTERED_REFLECTION:
    case GITex::REFLECTION_DIRECTION:
    case GITex::REFLECTION_STD_RAY_DEPTH:
    case GITex::FILTERED_REFLECTION_STD_RAY_DEPTH:
    case GITex::FALLBACK_REFLECTION:
    case GITex::SHADING_LUT:
        return GIMemoryGroup::LightingTextures;
    case GITex::PROBE_SCREEN_COORDS:
    case GITex::PROBE_LINEAR_DEPTH:
    case GITex::PROBE_WORLD_POSITION:
    case GITex::PROBE_NORMAL:
    case GITex::PROBE_COLOR:
    case GITex::PROBE_SAMPLE_COLOR:
    case GITex::PROBE_SH_COEFFICIENTS_R:
    case GITex::PROBE_SH_COEFFICIENTS_G:
    case GITex::PROBE_SH_COEFFICIENTS_B:
    case GITex::PROBE_IRRADIANCE:
    case GITex::PROBE_HISTORY_TRUST:
    case GITex::TILE_ADAPTIVE_PROBE_COUNT:
    case GITex::TILE_ADAPTIVE_PROBE_INDEX:
        return GIMemoryGroup::ProbeTextures;
    case GITex::COUNT:
        break;
    }
    return GIMemoryGroup::COUNT;
}

constexpr GIMemoryGroup giBufMemoryGroup(GIBuf id)
{
    switch (id)
    {
    case GIBuf::GRID_LIGHT_COUNT:
    case GIBuf::GRID_LIGHT_LIST_OFFSET:
    case GIBuf::GRID_LIGHT_LIST:
    case GIBuf::GRID_RESERVOIR_WEIGHT:
        return GIMemoryGroup::LightGridBuffers;
    case GIBuf::LIGHT_DATA:
    case GIBuf::LIGHT_HEADERS:
        return GIMemoryGroup::LightBuffers;
    case GIBuf::HASH_FREE_TILE_LIST:
    case GIBuf::HASH_TILE_TIMESTAMP:
    case GIBuf::HASH_TILE_BUCKET_HASH:
    case GIBuf::HASH_UPDATE_TILE_LIST:
    case GIBuf::HASH_BUCKET_HASH:
    case GIBuf::HASH_BUCKET_TILE_INDEX:
    case GIBuf::HASH_CELL_VALUE:
    case GIBuf::HASH_UPDATE_CELL_VALUE_X:
    case GIBuf::HASH_ACTIVE_TILE_LIST:
        return GIMemoryGroup::HashGridBuffers;
    case GIBuf::PROBE_UPDATE_RAY_COUNTS:
    case GIBuf::PROBE_UPDATE_RAY_OFFSETS:
    case GIBuf::PROBE_UPDATE_RAY_PROBE:
    case GIBuf::PROBE_UPDATE_RAY_DIRECTION:
    case GIBuf::PROBE_UPDATE_RAY_DEPTH:
    case GIBuf::PROBE_UPDATE_RAY_HIT_SHADE_LIST:
    case GIBuf::PROBE_UPDATE_RAY_RESOLVE_BUCKET_AND_CELL_OFFSET:
    case GIBuf::PROBE_UPDATE_RAY_RESULT:
        return GIMemoryGroup::ProbeUpdateRayBuffers;
    case GIBuf::RAY_TO_TRACE_LIST:
    case GIBuf::RAY_TO_TRACE_DIRECTION:
    case GIBuf::RAY_TO_TRACE_ORIGIN:
    case GIBuf::RAY_TO_TRACE_UV_POSITION:
    case GIBuf::RAY_TO_TRACE_FLAGS:
    case GIBuf::RAY_TO_TRACE_RESULT:
        return GIMemoryGroup::RayQueueBuffers;
    case GIBuf::DI_RAY_OCCLUSION_THRESHOLD:
    case GIBuf::DI_RAY_CONTRIBUTION:
    case GIBuf::DI_RAY_PROBE_UPDATE_RAY_INDEX:
        return GIMemoryGroup::DIRayBuffers;
    case GIBuf::COUNTERS:
    case GIBuf::INDIRECT_ARGS:
    case GIBuf::SCAN_PARTIAL_SUMS:
    case GIBuf::BLUENOISE_SOBOL:
    case GIBuf::BLUENOISE_RANKING_TILE:
    case GIBuf::BLUENOISE_SCRAMBLING_TILE:
    case GIBuf::SELF_TEST:
    case GIBuf::MEAN_LUMINANCE_PARTIAL_SUMS:
        return GIMemoryGroup::MiscBuffers;
    case GIBuf::DEBUG_DI_PIXEL_RAY_INDEX:
    case GIBuf::DEBUG_SSRC_PROBE_INDEX:
    case GIBuf::DEBUG_VISUALIZE_RAY_VERTEX:
    case GIBuf::DEBUG_VISUALIZE_RAY_COLOR:
    case GIBuf::DEBUG_VISUALIZE_RAY_RAY_INDEX:
        return GIMemoryGroup::DebugBuffers;
    case GIBuf::COUNT:
        break;
    }
    return GIMemoryGroup::COUNT;
}

constexpr bool giEveryResourceHasMemoryGroup()
{
    for (uint32_t t = 0; t < kGITexCount; ++t)
    {
        const GIMemoryGroup g = giTexMemoryGroup(static_cast<GITex>(t));
        if (g == GIMemoryGroup::COUNT || giIsBufferMemoryGroup(g))
            return false;
    }
    for (uint32_t b = 0; b < kGIBufCount; ++b)
    {
        if (!giIsBufferMemoryGroup(giBufMemoryGroup(static_cast<GIBuf>(b))))
            return false;
    }
    return true;
}

static_assert(giEveryResourceHasMemoryGroup(),
              "every GITex needs a texture memory group and every GIBuf a buffer memory group");

// Memory budget: at 1280x720 with the four resource limits at their defaults, the GI resources take
// at most 420 MB, read as 420 x 10^6 bytes (400.5 MiB). The budget is compared with the sum of
// VkMemoryRequirements::size excluding the DebugBuffers group (GIMemoryReport::budgetedBytes),
// in Debug and Release builds alike; Release allocates those buffers as 1-element placeholders.
inline constexpr VkDeviceSize kGIMemoryBudgetBytes = 420000000ull;
inline constexpr uint32_t kGIMemoryBudgetWidth = 1280;
inline constexpr uint32_t kGIMemoryBudgetHeight = 720;

// Per-group sums over every VkImage / VkBuffer owned by GIResources (one VkDeviceMemory each).
struct GIMemoryReport
{
    VkExtent2D extent{};
    // Sum of VkMemoryRequirements::size, i.e. the allocation sizes (alignment included).
    std::array<VkDeviceSize, kGIMemoryGroupCount> groupBytes{};
    // Element-based sizes (texels x format size over all mips, buffer sizes), no alignment.
    std::array<VkDeviceSize, kGIMemoryGroupCount> groupRequestedBytes{};
    std::array<uint32_t, kGIMemoryGroupCount> groupAllocations{};
    VkDeviceSize totalBytes{0};
    VkDeviceSize totalRequestedBytes{0};
    uint32_t allocationCount{0};
    // The memory budget applies: the extent is 1280x720 and the four limits are at their defaults.
    bool budgetApplies{false};

    VkDeviceSize bytes(GIMemoryGroup g) const { return groupBytes[static_cast<uint32_t>(g)]; }
    // Figure the memory budget is compared with: totalBytes minus the DebugBuffers group.
    VkDeviceSize budgetedBytes() const { return totalBytes - bytes(GIMemoryGroup::DebugBuffers); }
    uint32_t budgetedAllocations() const
    {
        return allocationCount - groupAllocations[static_cast<uint32_t>(GIMemoryGroup::DebugBuffers)];
    }
    bool overBudget() const { return budgetApplies && budgetedBytes() > kGIMemoryBudgetBytes; }
    // "Buffers (incl. debug)" line of the memory report: sum over the buffer groups.
    VkDeviceSize bufferBytes() const
    {
        VkDeviceSize sum = 0;
        for (uint32_t g = static_cast<uint32_t>(kGIFirstBufferMemoryGroup); g < kGIMemoryGroupCount; ++g)
            sum += groupBytes[g];
        return sum;
    }
    uint32_t bufferAllocations() const
    {
        uint32_t sum = 0;
        for (uint32_t g = static_cast<uint32_t>(kGIFirstBufferMemoryGroup); g < kGIMemoryGroupCount; ++g)
            sum += groupAllocations[g];
        return sum;
    }
};

// Usage of every GI image: storage + sampled views, cleared and copied with transfer commands.
// SSRCGIPass::checkDeviceCapabilities (image format check) derives the required format features from
// giTextureUsage().
inline constexpr VkImageUsageFlags kGIImageUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

// Usage a GI texture is created with: kGIImageUsage, plus COLOR_ATTACHMENT for `debug`, the color
// attachment of the probe update ray line draw (GIDebugModule).
constexpr VkImageUsageFlags giTextureUsage(GITex id)
{
    return kGIImageUsage | (id == GITex::DEBUG_TEXTURE ? VkImageUsageFlags(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) : 0u);
}

// ---------------------------------------------------------------------------------------------
// Fixed capacities: GI-1.0 defaults that are not ssrc_gi params. GIResources sizes the
// buffers with them and SSRCGIPass uploads the same values (UB.LightGrid_*, UB.HashGrids_*).
// ---------------------------------------------------------------------------------------------
// Light grid: 16^3 cells per cascade, 3 cascades, max entries = cells x 8 lights.
inline constexpr uint32_t kGILightGridSize = 16;
inline constexpr uint32_t kGILightGridNumCascades = 3;
inline constexpr uint32_t kGILightGridNumCells =
    kGILightGridSize * kGILightGridSize * kGILightGridSize * kGILightGridNumCascades;
inline constexpr uint32_t kGILightGridMaxNumEntries = kGILightGridNumCells * LIGHT_GRID_MAX_NUM_GRID_LIGHTS;
static_assert(kGILightGridNumCells == 12288 && kGILightGridMaxNumEntries == 98304,
              "light grid buffer sizes (12288 cells, 98304 entries)");
static_assert(kGILightGridSize <= LIGHT_GRID_MAX_GRID_SIZE && kGILightGridNumCascades <= LIGHT_GRID_MAX_NUM_CASCADES,
              "light grid defaults must fit the shader limits");

// Hash grid buckets: 65536 buckets with 2 slots per bucket.
inline constexpr uint32_t kGIHashGridNumBuckets = 65536;
inline constexpr uint32_t kGIHashGridSlotsPerBucket = 2;

// ---------------------------------------------------------------------------------------------
// Sizes derived from the render extent, GIConfig and the scene light count. GIResources
// allocates from them; SSRCGIPass::validateResolutionLimits checks the same values against the
// device limits before anything is allocated. compute() never throws for large extents:
// nearHZBMipLevels may exceed GI_NEAR_HZB_MAX_MIPS, which the near HZB check of
// validateResolutionLimits reports and GIResources::computeSizes rejects.
// ---------------------------------------------------------------------------------------------
struct GISizes
{
    VkExtent2D extent{};          // W x H
    VkExtent2D probeMapExtent{};  // Wp x Hp
    uint32_t nearHZBSize{1};      // B = max(ceilPow2(W), ceilPow2(H)) / 2
    uint32_t nearHZBMipLevels{1}; // log2(B) + 1
    uint32_t rayQueueCapacity{1}; // max(max_num_rays, W*H)
    uint32_t diRayCapacity{1};    // max(W*H, max_num_probe_update_rays)
    uint32_t lightCapacity{1};    // 1 (sky) + emissive triangles

    // extent must be non-zero (throws std::invalid_argument otherwise).
    static GISizes compute(VkExtent2D extent, const GIConfig &config, int sceneLightCount);

    VkExtent2D textureExtent(GITex id) const;
    uint32_t textureMipLevels(GITex id) const;
    // config must be the one compute() was called with.
    uint64_t bufferElementCount(GIBuf id, const GIConfig &config) const;
    // elementBytes x bufferElementCount: the VkBuffer size of one copy.
    VkDeviceSize bufferBytes(GIBuf id, const GIConfig &config) const;
};

// ---------------------------------------------------------------------------------------------
// Host-visible, persistently mapped, HOST_COHERENT buffer that is the destination of a
// vkCmdCopyBuffer (GPU counter readback). Prefers a DEVICE_LOCAL | HOST_VISIBLE |
// HOST_CACHED memory type (cached for fast CPU reads) and falls back to plain
// HOST_VISIBLE | HOST_COHERENT. Read data() only after the fence of the frame that wrote it.
// ---------------------------------------------------------------------------------------------
class GIReadbackBuffer
{
private:
    Device &device;
    VkDeviceSize size;
    VkBuffer buffer{VK_NULL_HANDLE};
    VkDeviceMemory memory{VK_NULL_HANDLE};
    void *mapped{nullptr};
    bool deviceLocalHeap{false};

    void destroy();

public:
    GIReadbackBuffer(Device &_d, VkDeviceSize _size);
    ~GIReadbackBuffer();

    GIReadbackBuffer(const GIReadbackBuffer &) = delete;
    GIReadbackBuffer &operator=(const GIReadbackBuffer &) = delete;

    VkBuffer getBuffer() const { return buffer; }
    VkDeviceSize getSize() const { return size; }
    const void *data() const { return mapped; }
    // True if the chosen memory type lives in a VK_MEMORY_HEAP_DEVICE_LOCAL_BIT heap.
    bool isInDeviceLocalHeap() const { return deviceLocalHeap; }
};

// ---------------------------------------------------------------------------------------------
// GIResources
// ---------------------------------------------------------------------------------------------
class GIResources
{
public:
    // scene must outlive this object and already have its acceleration structures built.
    // gbuffer is VKSRT's shared GBuffer: its three images are bound to the
    // SHARED_GBUFFER_* storage image bindings. It must outlive this object; GIResources does not
    // own or transition it (SSRCGIPass does, like every pass that writes it). Its image views are
    // read in writeDescriptors(), so a GBuffer recreated with new views needs writeDescriptors()
    // (or recreate()) before the next frame.
    GIResources(Device &device, RayTracingModel *scene, GBuffer *gbuffer, const GIConfig &config, VkExtent2D extent);
    ~GIResources();

    GIResources(const GIResources &) = delete;
    GIResources &operator=(const GIResources &) = delete;

    // ---- Unified descriptor set ----
    // GI segment (GI resources, then the shared GBuffer images) followed by the 9 scene
    // bindings; pass this to every GI ComputePipeline
    // (descriptorSetCount = 1, its own set stays unused).
    const std::vector<DescriptorLayoutBinding> &getBindings() const { return bindings; }
    VkDescriptorSetLayout getLayout() const { return descriptorSetLayout; }
    // Set for frame parity p (= currentFrame): [cur] views on copy p, [prev] views on copy
    // 1 - p, UBO p. Bind with any GI pipeline's layout (identically defined set layouts).
    VkDescriptorSet getDescriptorSet(uint32_t frameParity) const;
    // Writes both sets in full. Neither set may be in use by the GPU (recreate() waits for idle).
    void writeDescriptors();
    // Flips the parity tracked here (endFrame). Descriptor sets are selected explicitly by
    // getDescriptorSet(parity), so this is bookkeeping only.
    void swapPingPong() { parity ^= 1u; }
    uint32_t getParity() const { return parity; }

    // ---- Resource access (barriers, copies, clears by the Stage modules; ownership stays here) ----
    ImageResource &image(GITex id, uint32_t copy = 0);
    // [cur] / [prev] copy for frame parity p. Single-copy textures return copy 0 for both.
    ImageResource &currentImage(GITex id, uint32_t frameParity);
    ImageResource &previousImage(GITex id, uint32_t frameParity);
    StorageBufferResource &buffer(GIBuf id, uint32_t copy = 0);
    // One UBO per frame in flight; write UBO currentFrame only (currentFrame < 2).
    UniformBufferResource &uniformBuffer(uint32_t currentFrame);
    void uploadUniforms(uint32_t currentFrame, const GIUniformBlock &block);
    // Counter readback destination for currentFrame (GI_COUNTER_COUNT uints).
    GIReadbackBuffer &readbackBuffer(uint32_t currentFrame);
    // Readback destination of mean_luminance_partial_sums for currentFrame (GIStabilityMonitor,
    // end of frame readback), as large as that buffer: one float per 16 x 16 tile of the extent. recreate()
    // replaces both when the tile count changes.
    GIReadbackBuffer &luminanceReadbackBuffer(uint32_t currentFrame);
    VkSampler getLinearClampSampler() const { return linearClampSampler; }
    VkSampler getPointClampSampler() const { return pointClampSampler; }

    // ---- Sizes derived from the extent and GIConfig ----
    const GISizes &getSizes() const { return sizes; }
    VkExtent2D getExtent() const { return sizes.extent; }
    VkExtent2D getProbeMapExtent() const { return sizes.probeMapExtent; }   // Wp x Hp
    uint32_t getNearHZBSize() const { return sizes.nearHZBSize; }           // B
    uint32_t getNearHZBMipLevels() const { return sizes.nearHZBMipLevels; } // log2(B) + 1
    uint32_t getRayQueueCapacity() const { return sizes.rayQueueCapacity; } // max(max_num_rays, W*H)
    uint32_t getDIRayCapacity() const { return sizes.diRayCapacity; }       // max(W*H, max_num_probe_update_rays)
    uint32_t getLightCapacity() const { return sizes.lightCapacity; }       // 1 (sky) + emissive triangles

    // ---- GI light table (GI_Light_Buffer, built from the emissive triangles) ----
    // CPU copy of GI_Light_Buffer, getLightCapacity() entries: [0] the sky, [1..N] the scene's
    // WorldLightTriangles (giBuildLightData). The constructor uploads it once, and g_LightBuffer
    // with one invalid header per light (UpdateLightHeaders rewrites the headers every frame).
    // The scene is static, so the triangle entries never change afterwards.
    const std::vector<GILightData> &getLightData() const { return lightData; }
    // sky_radiance changed: records a vkCmdUpdateBuffer of GI_Light_Buffer entry 0 (64 bytes,
    // giMakeSkyLightData) and updates the CPU copy. Records no barrier: the caller orders the
    // write after earlier reads of the buffer (frame-begin barrier) and before the kernels that read it (TC).
    void recordSkyLightUpdate(VkCommandBuffer cmd, glm::vec3 skyRadiance);

    // Rebuilds every resource whose size depends on the extent (waits for device idle), clears
    // the new images to zero in GENERAL and rewrites both descriptor sets. Resolution-independent
    // resources (hash grid, light grid, blue noise, shading LUT, ...) keep their contents.
    // radiance and debug, the two possible pass outputs, are created while their old images
    // still exist, so their new view / sampler handles differ from the old ones and the
    // downstream pass rebinds (PassBase::inputSlotChanged). Ends with a new memory report
    // and its log print, like the constructor. Called by SSRCGIPass::onResize.
    // Descriptor sets of other objects that point at GI resources (GIDebugModule's draw set) must
    // be rewritten by their owners afterwards.
    void recreate(VkExtent2D newExtent);

    // ---- Memory accounting and the memory budget ----
    // Calls vkGetImageMemoryRequirements / vkGetBufferMemoryRequirements on every image and
    // buffer handle owned here (textures with all ping-pong copies, storage buffers, the 2 UBOs,
    // the 2 counter and the 2 luminance readback buffers) and sums VkMemoryRequirements::size per GIMemoryGroup. Each of
    // these handles has its own VkDeviceMemory of exactly that size (Device::createImage /
    // createBuffer, GIReadbackBuffer). Samplers, image views and the descriptor pool own no
    // VkDeviceMemory and are not counted.
    GIMemoryReport queryMemoryReport() const;
    // Report taken at the end of the constructor / the last recreate().
    const GIMemoryReport &memoryReport() const { return latestMemoryReport; }
    // queryMemoryReport().totalBytes.
    VkDeviceSize totalAllocatedBytes() const;
    // Prints memoryReport() to std::cout: every group and the total in MiB (2^20 bytes) and MB
    // (10^6 bytes), the alignment overhead, the budgeted total (excluding the debug buffers
    // group) and its budget margin; prints a warning when the budget applies and the budgeted
    // total exceeds 420 x 10^6 bytes. The constructor and recreate() call it, so SSRCGIPass
    // does not have to.
    void logMemoryReport() const;
    // ImGui widgets for the ssrc_gi root panel: group table, total, budgeted total and a budget
    // bar over the budgeted total (red and a warning text when over budget). Shows
    // memoryReport(); no Vulkan calls.
    void drawBudgetUI() const;

    // Element-based size estimates (also used in the allocation error messages).
    uint64_t bufferElementCount(GIBuf id) const;
    VkExtent2D textureExtent(GITex id) const;
    uint32_t textureMipLevels(GITex id) const;

private:
    Device &device;
    RayTracingModel *scene;
    GBuffer *gbuffer; // shared, not owned
    GIConfig config;

    GISizes sizes;
    uint32_t parity{0};

    std::array<std::array<std::unique_ptr<ImageResource>, kGIMaxCopies>, kGITexCount> textures;
    std::array<std::array<std::unique_ptr<StorageBufferResource>, kGIMaxCopies>, kGIBufCount> buffers;
    std::array<std::unique_ptr<UniformBufferResource>, 2> uniformBuffers;
    std::array<std::unique_ptr<GIReadbackBuffer>, 2> readbackBuffers;
    std::array<std::unique_ptr<GIReadbackBuffer>, 2> luminanceReadbackBuffers;

    VkSampler linearClampSampler{VK_NULL_HANDLE};
    VkSampler pointClampSampler{VK_NULL_HANDLE};

    std::vector<DescriptorLayoutBinding> bindings;
    VkDescriptorSetLayout descriptorSetLayout{VK_NULL_HANDLE};
    VkDescriptorPool descriptorPool{VK_NULL_HANDLE};
    std::array<VkDescriptorSet, 2> descriptorSets{VK_NULL_HANDLE, VK_NULL_HANDLE};

    GIMemoryReport latestMemoryReport{};

    // GI_Light_Buffer contents, see getLightData().
    std::vector<GILightData> lightData;

    void computeSizes(VkExtent2D newExtent);
    // lightData = giBuildLightData(scene->getWorldLightTriangles(), config.skyRadiance), checked
    // against sizes.lightCapacity (1 + getLightCount()). Needs computeSizes().
    void buildLightData();
    // latestMemoryReport = queryMemoryReport(), then logMemoryReport().
    void updateMemoryReport();
    void createDescriptorObjects();
    void createFrameResources();
    // (Re)creates luminanceReadbackBuffers when their size differs from
    // mean_luminance_partial_sums at the current extent (all of them when none exist yet).
    // Needs computeSizes().
    void createLuminanceReadbackBuffers();
    // (Re)creates textures / buffers whose required size differs from the current allocation
    // (all of them when nothing exists yet) and appends the new ones to the output lists.
    void createTextures(std::vector<ImageResource *> &created);
    void createBuffers(std::vector<StorageBufferResource *> &created);
    // One-time command: new images UNDEFINED -> GENERAL + clear to zero, new buffers filled
    // with zero. Then uploads the blue noise tables and the light tables if their buffers are
    // among the new ones.
    void initializeNewResources(const std::vector<ImageResource *> &images,
                                const std::vector<StorageBufferResource *> &newBuffers);
    void uploadBlueNoiseTables(const std::vector<StorageBufferResource *> &newBuffers);
    // GI_Light_Buffer = lightData, g_LightBuffer = giPackInvalidLightHeader(type) per light.
    void uploadLightTables(const std::vector<StorageBufferResource *> &newBuffers);
    void warnIfHostVisibleOutsideDeviceLocalHeap() const;
    void destroyHandles();
};
