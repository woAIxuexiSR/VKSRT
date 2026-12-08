#pragma once
// C++ side of the unified GI descriptor set (set 0), mirrored by
// src/passes/ssrc_gi/modules/gi_bindings.slang.
//
// Slot numbers come only from the GI_BINDING_* macros in gi_constants.h; gi_bindings.slang
// uses the same macros in its [[vk::binding]] attributes. GI_BINDING_TABLE below adds the
// descriptor type and, for images, the VkFormat each binding expects. The static_asserts make
// sure the table lists every slot exactly once, in slot order, so the vector built from it
// (binding i = element i, as Pipeline and GIResources create the layout) matches the shader.
//
// Adding a binding: GI_BINDING_* macro and kGiBindingsSlangCount in gi_constants.h, a row
// here, a declaration in gi_bindings.slang.
#include "gi_constants.h"
#include "pipeline.h" // DescriptorLayoutBinding

#include <vulkan/vulkan.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------------------------
// X(NAME, TYPE, FORMAT): one row per GI_BINDING_<NAME>, in slot order.
//   TYPE   suffix of VK_DESCRIPTOR_TYPE_*
//   FORMAT suffix of VK_FORMAT_*: for storage images the format declared with
//          [[vk::image_format]] in gi_bindings.slang (the bound image must have it); for
//          sampled images the format of the underlying image; UNDEFINED for everything else.
// Comments inside the list must be /* */ (a // comment would swallow the backslash).
// ---------------------------------------------------------------------------------------------
#define GI_BINDING_TABLE(X)                                                                  \
    /* Core */                                                                               \
    X(UNIFORMS,                                         UNIFORM_BUFFER, UNDEFINED)           \
    X(COUNTERS,                                         STORAGE_BUFFER, UNDEFINED)           \
    X(INDIRECT_ARGS,                                    STORAGE_BUFFER, UNDEFINED)           \
    X(LINEAR_CLAMP_SAMPLER,                             SAMPLER,        UNDEFINED)           \
    X(POINT_CLAMP_SAMPLER,                              SAMPLER,        UNDEFINED)           \
    /* G-buffer and screen-level textures */                                                 \
    X(G_WORLD_POSITION,                                 STORAGE_IMAGE,  R32G32B32A32_SFLOAT) \
    X(G_WORLD_POSITION_SAMPLED,                         SAMPLED_IMAGE,  R32G32B32A32_SFLOAT) \
    X(G_DEPTH,                                          STORAGE_IMAGE,  R16G16_SFLOAT)       \
    X(G_DEPTH_SAMPLED,                                  SAMPLED_IMAGE,  R16G16_SFLOAT)       \
    X(G_FILTERED_DEPTH,                                 STORAGE_IMAGE,  R32_SFLOAT)          \
    X(G_FILTERED_DEPTH_SAMPLED,                         SAMPLED_IMAGE,  R32_SFLOAT)          \
    X(G_FILTERED_DEPTH_PREV_SAMPLED,                    SAMPLED_IMAGE,  R32_SFLOAT)          \
    X(G_ZDEPTH,                                         STORAGE_IMAGE,  R32_SFLOAT)          \
    X(G_ZDEPTH_SAMPLED,                                 SAMPLED_IMAGE,  R32_SFLOAT)          \
    X(G_ZDEPTH_PREV_SAMPLED,                            SAMPLED_IMAGE,  R32_SFLOAT)          \
    X(G_ALBEDO_ALPHA,                                   STORAGE_IMAGE,  R8G8B8A8_UNORM)      \
    X(G_ALBEDO_ALPHA_SAMPLED,                           SAMPLED_IMAGE,  R8G8B8A8_UNORM)      \
    X(G_MATERIAL,                                       STORAGE_IMAGE,  R8G8_UNORM)          \
    X(G_MATERIAL_SAMPLED,                               SAMPLED_IMAGE,  R8G8_UNORM)          \
    X(G_NORMAL,                                         STORAGE_IMAGE,  R8G8B8A8_UNORM)      \
    X(G_NORMAL_SAMPLED,                                 SAMPLED_IMAGE,  R8G8B8A8_UNORM)      \
    X(G_NORMAL_PREV_SAMPLED,                            SAMPLED_IMAGE,  R8G8B8A8_UNORM)      \
    X(G_EMISSION_ALPHA,                                 STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(G_EMISSION_ALPHA_SAMPLED,                         SAMPLED_IMAGE,  R16G16B16A16_SFLOAT) \
    X(NEAR_HZB_SAMPLED,                                 SAMPLED_IMAGE,  R32_SFLOAT)          \
    X(NEAR_HZB_MIP_0,                                   STORAGE_IMAGE,  R32_SFLOAT)          \
    X(NEAR_HZB_MIP_1,                                   STORAGE_IMAGE,  R32_SFLOAT)          \
    X(NEAR_HZB_MIP_2,                                   STORAGE_IMAGE,  R32_SFLOAT)          \
    X(NEAR_HZB_MIP_3,                                   STORAGE_IMAGE,  R32_SFLOAT)          \
    X(NEAR_HZB_MIP_4,                                   STORAGE_IMAGE,  R32_SFLOAT)          \
    X(NEAR_HZB_MIP_5,                                   STORAGE_IMAGE,  R32_SFLOAT)          \
    X(NEAR_HZB_MIP_6,                                   STORAGE_IMAGE,  R32_SFLOAT)          \
    X(NEAR_HZB_MIP_7,                                   STORAGE_IMAGE,  R32_SFLOAT)          \
    X(NEAR_HZB_MIP_8,                                   STORAGE_IMAGE,  R32_SFLOAT)          \
    X(NEAR_HZB_MIP_9,                                   STORAGE_IMAGE,  R32_SFLOAT)          \
    X(NEAR_HZB_MIP_10,                                  STORAGE_IMAGE,  R32_SFLOAT)          \
    X(NEAR_HZB_MIP_11,                                  STORAGE_IMAGE,  R32_SFLOAT)          \
    X(NEAR_HZB_MIP_12,                                  STORAGE_IMAGE,  R32_SFLOAT)          \
    X(DEBUG,                                            STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(DEBUG_SAMPLED,                                    SAMPLED_IMAGE,  R16G16B16A16_SFLOAT) \
    /* Lighting textures */                                                                  \
    X(DIRECT_ILLUMINATION,                              STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(DIRECT_ILLUMINATION_SAMPLED,                      SAMPLED_IMAGE,  R16G16B16A16_SFLOAT) \
    X(DIRECT_ILLUMINATION_PREV_SAMPLED,                 SAMPLED_IMAGE,  R16G16B16A16_SFLOAT) \
    X(FILTERED_DIRECT_ILLUMINATION,                     STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(FILTERED_DIRECT_ILLUMINATION_SAMPLED,             SAMPLED_IMAGE,  R16G16B16A16_SFLOAT) \
    X(INDIRECT_ILLUMINATION,                            STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(INDIRECT_ILLUMINATION_SAMPLED,                    SAMPLED_IMAGE,  R16G16B16A16_SFLOAT) \
    X(INDIRECT_ILLUMINATION_PREV_SAMPLED,               SAMPLED_IMAGE,  R16G16B16A16_SFLOAT) \
    X(FILTERED_INDIRECT_ILLUMINATION,                   STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(FILTERED_INDIRECT_ILLUMINATION_SAMPLED,           SAMPLED_IMAGE,  R16G16B16A16_SFLOAT) \
    X(RADIANCE,                                         STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(RADIANCE_SAMPLED,                                 SAMPLED_IMAGE,  R16G16B16A16_SFLOAT) \
    X(RADIANCE_PREV_SAMPLED,                            SAMPLED_IMAGE,  R16G16B16A16_SFLOAT) \
    X(HISTORY_DIFFUSE_RADIANCE_WITHOUT_EMISSION,        STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(HISTORY_DIFFUSE_RADIANCE_WITHOUT_EMISSION_SAMPLED, SAMPLED_IMAGE, R16G16B16A16_SFLOAT) \
    X(REFLECTION,                                       STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(REFLECTION_PREV_SAMPLED,                          SAMPLED_IMAGE,  R16G16B16A16_SFLOAT) \
    X(FILTERED_REFLECTION,                              STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(REFLECTION_DIRECTION,                             STORAGE_IMAGE,  R32_UINT)            \
    X(REFLECTION_STD_RAY_DEPTH,                         STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(FILTERED_REFLECTION_STD_RAY_DEPTH,                STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(FALLBACK_REFLECTION,                              STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(FALLBACK_REFLECTION_PREV_SAMPLED,                 SAMPLED_IMAGE,  R16G16B16A16_SFLOAT) \
    X(SHADING_LUT_SAMPLED,                              SAMPLED_IMAGE,  R16G16_SFLOAT)       \
    /* Probe textures */                                                                     \
    X(PROBE_SCREEN_COORDS,                              STORAGE_IMAGE,  R32_UINT)            \
    X(PROBE_SCREEN_COORDS_PREV,                         STORAGE_IMAGE,  R32_UINT)            \
    X(PROBE_LINEAR_DEPTH,                               STORAGE_IMAGE,  R32_SFLOAT)          \
    X(PROBE_LINEAR_DEPTH_PREV,                          STORAGE_IMAGE,  R32_SFLOAT)          \
    X(PROBE_WORLD_POSITION,                             STORAGE_IMAGE,  R32G32B32A32_SFLOAT) \
    X(PROBE_WORLD_POSITION_PREV,                        STORAGE_IMAGE,  R32G32B32A32_SFLOAT) \
    X(PROBE_NORMAL,                                     STORAGE_IMAGE,  R32_UINT)            \
    X(PROBE_NORMAL_PREV,                                STORAGE_IMAGE,  R32_UINT)            \
    X(PROBE_COLOR,                                      STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(PROBE_COLOR_PREV,                                 STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(PROBE_SAMPLE_COLOR,                               STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(PROBE_SAMPLE_COLOR_SAMPLED,                       SAMPLED_IMAGE,  R16G16B16A16_SFLOAT) \
    X(PROBE_SH_COEFFICIENTS_R,                          STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(PROBE_SH_COEFFICIENTS_G,                          STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(PROBE_SH_COEFFICIENTS_B,                          STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(PROBE_IRRADIANCE,                                 STORAGE_IMAGE,  R16G16B16A16_SFLOAT) \
    X(PROBE_HISTORY_TRUST,                              STORAGE_IMAGE,  R32_SFLOAT)          \
    X(TILE_ADAPTIVE_PROBE_COUNT,                        STORAGE_IMAGE,  R32_UINT)            \
    X(TILE_ADAPTIVE_PROBE_COUNT_PREV,                   STORAGE_IMAGE,  R32_UINT)            \
    X(TILE_ADAPTIVE_PROBE_INDEX,                        STORAGE_IMAGE,  R16_UINT)            \
    X(TILE_ADAPTIVE_PROBE_INDEX_PREV,                   STORAGE_IMAGE,  R16_UINT)            \
    /* Light grid and lights */                                                              \
    X(GRID_LIGHT_COUNT,                                 STORAGE_BUFFER, UNDEFINED)           \
    X(GRID_LIGHT_LIST_OFFSET,                           STORAGE_BUFFER, UNDEFINED)           \
    X(GRID_LIGHT_LIST,                                  STORAGE_BUFFER, UNDEFINED)           \
    X(GRID_RESERVOIR_WEIGHT,                            STORAGE_BUFFER, UNDEFINED)           \
    X(LIGHT_DATA,                                       STORAGE_BUFFER, UNDEFINED)           \
    X(LIGHT_HEADERS,                                    STORAGE_BUFFER, UNDEFINED)           \
    /* Hash grids */                                                                         \
    X(HASH_FREE_TILE_LIST,                              STORAGE_BUFFER, UNDEFINED)           \
    X(HASH_TILE_TIMESTAMP,                              STORAGE_BUFFER, UNDEFINED)           \
    X(HASH_TILE_BUCKET_HASH,                            STORAGE_BUFFER, UNDEFINED)           \
    X(HASH_UPDATE_TILE_LIST,                            STORAGE_BUFFER, UNDEFINED)           \
    X(HASH_BUCKET_HASH,                                 STORAGE_BUFFER, UNDEFINED)           \
    X(HASH_BUCKET_TILE_INDEX,                           STORAGE_BUFFER, UNDEFINED)           \
    X(HASH_CELL_VALUE,                                  STORAGE_BUFFER, UNDEFINED)           \
    X(HASH_UPDATE_CELL_VALUE_X,                         STORAGE_BUFFER, UNDEFINED)           \
    X(HASH_ACTIVE_TILE_LIST_0,                          STORAGE_BUFFER, UNDEFINED)           \
    X(HASH_ACTIVE_TILE_LIST_1,                          STORAGE_BUFFER, UNDEFINED)           \
    /* Probe update rays */                                                                  \
    X(PROBE_UPDATE_RAY_COUNTS,                          STORAGE_BUFFER, UNDEFINED)           \
    X(PROBE_UPDATE_RAY_OFFSETS,                         STORAGE_BUFFER, UNDEFINED)           \
    X(SCAN_PARTIAL_SUMS,                                STORAGE_BUFFER, UNDEFINED)           \
    X(PROBE_UPDATE_RAY_PROBE,                           STORAGE_BUFFER, UNDEFINED)           \
    X(PROBE_UPDATE_RAY_DIRECTION,                       STORAGE_BUFFER, UNDEFINED)           \
    X(PROBE_UPDATE_RAY_DEPTH,                           STORAGE_BUFFER, UNDEFINED)           \
    X(PROBE_UPDATE_RAY_HIT_SHADE_LIST,                  STORAGE_BUFFER, UNDEFINED)           \
    X(PROBE_UPDATE_RAY_RESOLVE_BUCKET_AND_CELL_OFFSET,  STORAGE_BUFFER, UNDEFINED)           \
    X(PROBE_UPDATE_RAY_RESULT,                          STORAGE_BUFFER, UNDEFINED)           \
    /* Generic ray queue */                                                                  \
    X(RAY_TO_TRACE_LIST_0,                              STORAGE_BUFFER, UNDEFINED)           \
    X(RAY_TO_TRACE_LIST_1,                              STORAGE_BUFFER, UNDEFINED)           \
    X(RAY_TO_TRACE_DIRECTION,                           STORAGE_BUFFER, UNDEFINED)           \
    X(RAY_TO_TRACE_ORIGIN,                              STORAGE_BUFFER, UNDEFINED)           \
    X(RAY_TO_TRACE_UV_POSITION,                         STORAGE_BUFFER, UNDEFINED)           \
    X(RAY_TO_TRACE_FLAGS,                               STORAGE_BUFFER, UNDEFINED)           \
    X(RAY_TO_TRACE_RESULT,                              STORAGE_BUFFER, UNDEFINED)           \
    /* Direct illumination rays */                                                           \
    X(DI_RAY_OCCLUSION_THRESHOLD,                       STORAGE_BUFFER, UNDEFINED)           \
    X(DI_RAY_CONTRIBUTION,                              STORAGE_BUFFER, UNDEFINED)           \
    X(DI_RAY_PROBE_UPDATE_RAY_INDEX,                    STORAGE_BUFFER, UNDEFINED)           \
    /* Blue noise tables */                                                                  \
    X(BLUENOISE_SOBOL,                                  STORAGE_BUFFER, UNDEFINED)           \
    X(BLUENOISE_RANKING_TILE,                           STORAGE_BUFFER, UNDEFINED)           \
    X(BLUENOISE_SCRAMBLING_TILE,                        STORAGE_BUFFER, UNDEFINED)           \
    /* Debug buffers */                                                                      \
    X(DEBUG_DI_PIXEL_RAY_INDEX,                         STORAGE_BUFFER, UNDEFINED)           \
    X(DEBUG_SSRC_PROBE_INDEX,                           STORAGE_BUFFER, UNDEFINED)           \
    X(DEBUG_VISUALIZE_RAY_VERTEX,                       STORAGE_BUFFER, UNDEFINED)           \
    X(DEBUG_VISUALIZE_RAY_COLOR,                        STORAGE_BUFFER, UNDEFINED)           \
    X(DEBUG_VISUALIZE_RAY_RAY_INDEX,                    STORAGE_BUFFER, UNDEFINED)           \
    /* GPU self-tests */                                                                     \
    X(SELF_TEST,                                        STORAGE_BUFFER, UNDEFINED)           \
    /* VKSRT shared GBuffer (images owned by main.cpp, not by GIResources) */                \
    X(SHARED_GBUFFER_POSITION,                          STORAGE_IMAGE,  R32G32B32A32_SFLOAT) \
    X(SHARED_GBUFFER_NORMAL,                            STORAGE_IMAGE,  R32G32B32A32_SFLOAT) \
    X(SHARED_GBUFFER_ALBEDO,                            STORAGE_IMAGE,  R32G32B32A32_SFLOAT) \
    /* Storage view of shading_LUT (GenerateShadingLUT, init only) */                        \
    X(SHADING_LUT,                                      STORAGE_IMAGE,  R16G16_SFLOAT)       \
    /* Stability monitor: GIMeanLuminance partial sums */                                    \
    X(MEAN_LUMINANCE_PARTIAL_SUMS,                      STORAGE_BUFFER, UNDEFINED)

// Scene segment: the 9 bindings of RayTracingModel::getDescriptorBindings(COMPUTE, true), in
// that order. GIResources appends the scene's own list; giMakeDescriptorBindings() checks it
// against this table.
#define GI_SCENE_BINDING_TABLE(X)                                \
    X(SCENE_TLAS,                ACCELERATION_STRUCTURE_KHR, UNDEFINED) \
    X(SCENE_VERTICES,            STORAGE_BUFFER,             UNDEFINED) \
    X(SCENE_INDICES,             STORAGE_BUFFER,             UNDEFINED) \
    X(SCENE_MATERIALS,           STORAGE_BUFFER,             UNDEFINED) \
    X(SCENE_NORMALS,             STORAGE_BUFFER,             UNDEFINED) \
    X(SCENE_TEXCOORDS,           STORAGE_BUFFER,             UNDEFINED) \
    X(SCENE_LIGHTS,              STORAGE_BUFFER,             UNDEFINED) \
    X(SCENE_INSTANCE_TRANSFORMS, STORAGE_BUFFER,             UNDEFINED) \
    X(SCENE_MESH_INFO,           STORAGE_BUFFER,             UNDEFINED)

// ---------------------------------------------------------------------------------------------
// Binding slots. GIB_<NAME> == GI_BINDING_<NAME> (the macro names themselves cannot be reused
// as enumerators).
// ---------------------------------------------------------------------------------------------
enum GIBinding : uint32_t
{
#define GI_X(name, type, format) GIB_##name = GI_BINDING_##name,
    GI_BINDING_TABLE(GI_X)
    GI_SCENE_BINDING_TABLE(GI_X)
#undef GI_X
    GIB_GI_COUNT = GI_BINDING_GI_COUNT,       // GI-owned bindings
    GIB_SCENE_BASE = GI_BINDING_SCENE_BASE,   // first scene binding
    GIB_TOTAL_COUNT = GI_BINDING_TOTAL_COUNT, // GI + scene
};

// Scene segment follows the GI segment.
static constexpr uint32_t SCENE_BINDING_BASE = GI_BINDING_GI_COUNT;

struct GIBindingInfo
{
    uint32_t binding;
    VkDescriptorType type;
    VkFormat format; // see GI_BINDING_TABLE
    const char *name;
};

// Every binding of the set, GI segment then scene segment; element i describes binding i.
inline constexpr GIBindingInfo kGIBindingInfos[] = {
#define GI_X(name, type, format) {GI_BINDING_##name, VK_DESCRIPTOR_TYPE_##type, VK_FORMAT_##format, #name},
    GI_BINDING_TABLE(GI_X)
    GI_SCENE_BINDING_TABLE(GI_X)
#undef GI_X
};

#define GI_X(name, type, format) +1
inline constexpr uint32_t kGIBindingTableGiRows = 0 GI_BINDING_TABLE(GI_X);
inline constexpr uint32_t kGIBindingTableSceneRows = 0 GI_SCENE_BINDING_TABLE(GI_X);
#undef GI_X

namespace gi_bindings_detail
{
// Element i describes binding i, for every element.
constexpr bool isDenseAndOrdered()
{
    for (uint32_t i = 0; i < sizeof(kGIBindingInfos) / sizeof(kGIBindingInfos[0]); ++i)
        if (kGIBindingInfos[i].binding != i)
            return false;
    return true;
}

// Images carry a format, nothing else does.
constexpr bool formatsMatchTypes()
{
    for (const GIBindingInfo &b : kGIBindingInfos)
    {
        bool isImage = b.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || b.type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        if (isImage != (b.format != VK_FORMAT_UNDEFINED))
            return false;
    }
    return true;
}

// Storage images may only use the GI storage image formats (the [[vk::image_format]] values in
// gi_bindings.slang).
constexpr bool isGIStorageImageFormat(VkFormat f)
{
    return f == VK_FORMAT_R32G32B32A32_SFLOAT || f == VK_FORMAT_R16G16B16A16_SFLOAT || f == VK_FORMAT_R32_SFLOAT ||
           f == VK_FORMAT_R8G8B8A8_UNORM || f == VK_FORMAT_R32_UINT || f == VK_FORMAT_R16G16_SFLOAT ||
           f == VK_FORMAT_R8G8_UNORM || f == VK_FORMAT_R16_UINT;
}

constexpr bool storageImageFormatsAllowed()
{
    for (const GIBindingInfo &b : kGIBindingInfos)
        if (b.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && !isGIStorageImageFormat(b.format))
            return false;
    return true;
}
} // namespace gi_bindings_detail

// The C++ table and gi_bindings.slang declare the same number of GI bindings.
static_assert(GI_BINDING_GI_COUNT == kGiBindingsSlangCount,
              "GIBinding table and gi_bindings.slang declaration count differ");
static_assert(kGIBindingTableGiRows == GI_BINDING_GI_COUNT,
              "GI_BINDING_TABLE must have one row per GI_BINDING_* slot");
static_assert(kGIBindingTableSceneRows == GI_BINDING_SCENE_COUNT,
              "GI_SCENE_BINDING_TABLE must have one row per scene binding");
static_assert(sizeof(kGIBindingInfos) / sizeof(kGIBindingInfos[0]) == GI_BINDING_TOTAL_COUNT,
              "binding table must cover GI and scene segments");
static_assert(gi_bindings_detail::isDenseAndOrdered(),
              "binding table rows must be in slot order with no gaps or duplicates");
static_assert(gi_bindings_detail::formatsMatchTypes(),
              "image bindings need a VkFormat, other bindings must use VK_FORMAT_UNDEFINED");
static_assert(gi_bindings_detail::storageImageFormatsAllowed(),
              "storage image format not in the GI format list");
// The scene segment starts right after the GI segment.
static_assert(SCENE_BINDING_BASE == GI_BINDING_SCENE_BASE, "scene segment base mismatch");
static_assert(GIB_SCENE_TLAS == SCENE_BINDING_BASE && GIB_SCENE_MESH_INFO == GIB_TOTAL_COUNT - 1,
              "scene segment must be the last GI_BINDING_SCENE_COUNT bindings");
static_assert(GIB_NEAR_HZB_MIP_12 - GIB_NEAR_HZB_MIP_0 + 1 == GI_NEAR_HZB_MAX_MIPS,
              "one near HZB storage image binding per mip");

inline const char *giBindingName(uint32_t binding)
{
    return binding < GI_BINDING_TOTAL_COUNT ? kGIBindingInfos[binding].name : "?";
}

// GI segment only: GI_BINDING_GI_COUNT entries, all COMPUTE stage.
inline std::vector<DescriptorLayoutBinding> giMakeGIDescriptorBindings()
{
    std::vector<DescriptorLayoutBinding> bindings;
    bindings.reserve(GI_BINDING_TOTAL_COUNT);
    for (uint32_t i = 0; i < GI_BINDING_GI_COUNT; ++i)
        bindings.push_back({kGIBindingInfos[i].type, VK_SHADER_STAGE_COMPUTE_BIT});
    return bindings;
}

// Full set-0 layout shared by every GI pipeline: the GI segment followed by sceneBindings,
// which must be RayTracingModel::getDescriptorBindings(VK_SHADER_STAGE_COMPUTE_BIT, true).
// Throws if the scene list no longer matches GI_SCENE_BINDING_TABLE (and so the scene
// declarations in gi_bindings.slang).
inline std::vector<DescriptorLayoutBinding> giMakeDescriptorBindings(
    const std::vector<DescriptorLayoutBinding> &sceneBindings)
{
    if (sceneBindings.size() != GI_BINDING_SCENE_COUNT)
        throw std::runtime_error("SSRC_GI: scene descriptor bindings: expected " +
                                 std::to_string(GI_BINDING_SCENE_COUNT) + ", got " +
                                 std::to_string(sceneBindings.size()));
    std::vector<DescriptorLayoutBinding> bindings = giMakeGIDescriptorBindings();
    for (uint32_t i = 0; i < GI_BINDING_SCENE_COUNT; ++i)
    {
        const GIBindingInfo &expected = kGIBindingInfos[SCENE_BINDING_BASE + i];
        const DescriptorLayoutBinding &b = sceneBindings[i];
        if (b.type != expected.type || b.flags != VK_SHADER_STAGE_COMPUTE_BIT)
            throw std::runtime_error(std::string("SSRC_GI: scene descriptor binding ") + expected.name +
                                     " (binding " + std::to_string(expected.binding) +
                                     "): expected descriptor type " + std::to_string(expected.type) +
                                     " with COMPUTE stage, got type " + std::to_string(b.type) +
                                     " stage flags " + std::to_string(b.flags));
        bindings.push_back(b);
    }
    return bindings;
}
