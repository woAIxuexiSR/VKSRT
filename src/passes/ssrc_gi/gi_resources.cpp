#include "gi_resources.h"

#include "gbuffer.h"
#include "gi_bluenoise_tables.h"
#include "gi_cpu_ref.h"
#include "imgui.h"
#include "ray_tracing_model.h"

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>

namespace
{
// ---------------------------------------------------------------------------------------------
// Fixed capacities: GI-1.0 defaults that are not exposed as ssrc_gi params.
// ---------------------------------------------------------------------------------------------
// Light grid and hash grid bucket capacities: kGILightGrid* / kGIHashGrid* in gi_resources.h.

// Ray visualization capacity, in elements of the
// Debug_visualize_ray_* buffers. The probe update ray line draw stores 2
// vertices per ray in Debug_visualize_ray_vertex and 1 colour per ray in
// Debug_visualize_ray_color, so they hold every ray of one probe.
constexpr uint32_t kDebugVisualizeRayCapacity = 512;
static_assert(kDebugVisualizeRayCapacity >= 2 * SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE,
              "Debug_SSRC_PrepareVisualizeProbeUpdateRays writes 2 line vertices per update ray of one probe");

constexpr uint32_t kShadingLUTSize = 32;

// tile_adaptive_probe_index is addressed as (rank % 16, rank / 16) * tile count + tile
// (gi_probes.slang), so it spans 16 x 16 screen tiles' worth of texels.
constexpr uint32_t kAdaptiveProbeIndexGrid = 16;

// probe_update_ray_counts / _offsets hold max_num_probes + kScanExtraElements entries: at least
// max_num_probes + 1 (the offset past the last probe), and the GIScanSum self-test lengths up to
// max_num_probes + 2.
constexpr uint64_t kScanExtraElements = SSRC_MAX_ADAPTIVE_PROBE_LAYERS;
static_assert(kScanExtraElements >= 2, "GISelfTestScan scans max_num_probes + 2 elements (>= max_num_probes + 1)");

// Debug buffers are only sized for real use in Debug builds; Release binds 1-element
// placeholders so every binding still has a valid descriptor.
#ifdef NDEBUG
constexpr bool kFullDebugBuffers = false;
#else
constexpr bool kFullDebugBuffers = true;
#endif

// Every GI image uses giTextureUsage(id) (gi_resources.h): kGIImageUsage, plus COLOR_ATTACHMENT
// for `debug`.
// Every GI storage buffer: TRANSFER_DST for the initial zero fill and CPU uploads
// (vkCmdUpdateBuffer, staging copies), TRANSFER_SRC for counter / self-test readback copies.
constexpr VkBufferUsageFlags kGIBufferUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

constexpr VkMemoryPropertyFlags kHostVisibleCoherent =
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

// ---------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------
constexpr uint64_t divRoundUp(uint64_t a, uint64_t b)
{
    return (a + b - 1) / b;
}

constexpr uint32_t ceilPow2(uint32_t v)
{
    uint64_t p = 1;
    while (p < v)
        p <<= 1;
    return static_cast<uint32_t>(p);
}

// Full mip chain length of a square of edge `size`.
constexpr uint32_t fullMipCount(uint32_t size)
{
    uint32_t levels = 1;
    while (size > 1)
    {
        size >>= 1;
        ++levels;
    }
    return levels;
}

static_assert(ceilPow2(1280) == 2048 && ceilPow2(720) == 1024 && ceilPow2(1024) == 1024, "");
static_assert(fullMipCount(1024) == 11 && fullMipCount(4096) == GI_NEAR_HZB_MAX_MIPS, "");

constexpr uint32_t formatBytes(VkFormat format)
{
    switch (format)
    {
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return 16;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return 8;
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R16G16_SFLOAT:
        return 4;
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R16_UINT:
        return 2;
    default:
        return 0;
    }
}

constexpr bool texTableValid()
{
    for (const GITexInfo &t : kGITexInfos)
    {
        if (formatBytes(t.format) == 0 || t.copies < 1 || t.copies > kGIMaxCopies)
            return false;
    }
    return true;
}

constexpr bool bufTableValid()
{
    for (const GIBufInfo &b : kGIBufInfos)
    {
        // Every element size is a multiple of 4, so vkCmdFillBuffer(VK_WHOLE_SIZE) covers the
        // whole buffer.
        if (b.elementBytes == 0 || b.elementBytes % 4 != 0 || b.copies < 1 || b.copies > kGIMaxCopies)
            return false;
    }
    return true;
}

static_assert(texTableValid(), "GI_TEX_TABLE: unknown format size or bad copy count");
static_assert(bufTableValid(), "GI_BUF_TABLE: bad element size or copy count");
static_assert(giBufInfo(GIBuf::INDIRECT_ARGS).elementBytes == 16, "gIndirectArgs slot stride is 16 bytes");
static_assert(giBufInfo(GIBuf::LIGHT_DATA).elementBytes == 64, "GI_Light_Buffer entry is 64 bytes");
static_assert(giBufInfo(GIBuf::RAY_TO_TRACE_ORIGIN).elementBytes == 12, "ray origin is 3 floats (no float3 padding)");

// Bytes of one image with `mips` levels (estimate for the allocation error messages; alignment not included).
VkDeviceSize imageBytes(VkExtent2D e, uint32_t mips, VkFormat format)
{
    VkDeviceSize total = 0;
    for (uint32_t level = 0; level < mips; ++level)
        total += VkDeviceSize(std::max(1u, e.width >> level)) * std::max(1u, e.height >> level) * formatBytes(format);
    return total;
}

std::string copyName(const char *name, uint32_t copy, uint32_t copies)
{
    return copies > 1 ? std::string(name) + "[" + std::to_string(copy) + "]" : std::string(name);
}

std::string formatBytesMiB(VkDeviceSize bytes)
{
    char mib[32];
    std::snprintf(mib, sizeof(mib), "%.2f", double(bytes) / (1024.0 * 1024.0));
    return std::to_string(bytes) + " bytes = " + mib + " MiB";
}

// Device::createBuffer / createImage only report fixed texts such as "failed to allocate
// buffer memory!". Rethrow with the resource name and the element-based byte estimate.
template <typename T, typename Make>
std::unique_ptr<T> createChecked(const std::string &name, VkDeviceSize requestedBytes, Make &&make)
{
    try
    {
        return make();
    }
    catch (const std::exception &e)
    {
        throw std::runtime_error("SSRC_GI: failed to create GI resource '" + name + "' (" +
                                 formatBytesMiB(requestedBytes) + " requested): " + e.what());
    }
}

const char *descriptorTypeName(VkDescriptorType type)
{
    switch (type)
    {
    case VK_DESCRIPTOR_TYPE_SAMPLER:
        return "SAMPLER";
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        return "SAMPLED_IMAGE";
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        return "STORAGE_IMAGE";
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        return "UNIFORM_BUFFER";
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        return "STORAGE_BUFFER";
    case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
        return "ACCELERATION_STRUCTURE_KHR";
    default:
        return "?";
    }
}

// ---------------------------------------------------------------------------------------------
// Binding -> resource map for the GI segment, one entry per binding in slot order. The scene
// segment comes from RayTracingModel::getDescriptorInfos(true).
//   TexCur      [cur] copy (copy p in set p); the only copy of single-copy textures
//   TexPrev     [prev] copy (copy 1 - p in set p); 2-copy textures only
//   NearHZBMip  single-mip view min(k, mips - 1) of near_HZB, k = binding - NEAR_HZB_MIP_0
//   Buf0 / Buf1 fixed copy 0 / 1, independent of the set parity
//   SharedGBuffer  image of VKSRT's GBuffer (id: GISharedGBufferImage), same for both parities
// ---------------------------------------------------------------------------------------------
enum class GISrcKind : uint8_t
{
    Uniform,
    LinearSampler,
    PointSampler,
    TexCur,
    TexPrev,
    NearHZBMip,
    Buf0,
    Buf1,
    SharedGBuffer,
};

// The three images of the shared GBuffer (src/scene/gbuffer.h), all R32G32B32A32_SFLOAT.
enum class GISharedGBufferImage : uint32_t
{
    Position,
    Normal,
    Albedo,
    COUNT
};
constexpr VkFormat kGISharedGBufferFormat = VK_FORMAT_R32G32B32A32_SFLOAT;

struct GIDescriptorSource
{
    uint32_t binding;
    GISrcKind kind;
    uint32_t id; // GITex or GIBuf, unused for Uniform / samplers
};

#define GI_SRC_UBO(b) {GIB_##b, GISrcKind::Uniform, 0}
#define GI_SRC_SAMPLER(b, kind) {GIB_##b, GISrcKind::kind, 0}
#define GI_SRC_TEX(b, t) {GIB_##b, GISrcKind::TexCur, static_cast<uint32_t>(GITex::t)}
#define GI_SRC_PREV(b, t) {GIB_##b, GISrcKind::TexPrev, static_cast<uint32_t>(GITex::t)}
#define GI_SRC_HZB_MIP(k) {GIB_NEAR_HZB_MIP_##k, GISrcKind::NearHZBMip, static_cast<uint32_t>(GITex::NEAR_HZB)}
#define GI_SRC_BUF(b, t) {GIB_##b, GISrcKind::Buf0, static_cast<uint32_t>(GIBuf::t)}
#define GI_SRC_BUF1(b, t) {GIB_##b, GISrcKind::Buf1, static_cast<uint32_t>(GIBuf::t)}
#define GI_SRC_SHARED_GBUFFER(b, i) {GIB_##b, GISrcKind::SharedGBuffer, static_cast<uint32_t>(GISharedGBufferImage::i)}

constexpr GIDescriptorSource kGIDescriptorSources[] = {
    // Core
    GI_SRC_UBO(UNIFORMS),
    GI_SRC_BUF(COUNTERS, COUNTERS),
    GI_SRC_BUF(INDIRECT_ARGS, INDIRECT_ARGS),
    GI_SRC_SAMPLER(LINEAR_CLAMP_SAMPLER, LinearSampler),
    GI_SRC_SAMPLER(POINT_CLAMP_SAMPLER, PointSampler),
    // G-buffer and screen-level textures
    GI_SRC_TEX(G_WORLD_POSITION, G_WORLD_POSITION),
    GI_SRC_TEX(G_WORLD_POSITION_SAMPLED, G_WORLD_POSITION),
    GI_SRC_TEX(G_DEPTH, G_DEPTH),
    GI_SRC_TEX(G_DEPTH_SAMPLED, G_DEPTH),
    GI_SRC_TEX(G_FILTERED_DEPTH, G_FILTERED_DEPTH),
    GI_SRC_TEX(G_FILTERED_DEPTH_SAMPLED, G_FILTERED_DEPTH),
    GI_SRC_PREV(G_FILTERED_DEPTH_PREV_SAMPLED, G_FILTERED_DEPTH),
    GI_SRC_TEX(G_ZDEPTH, G_ZDEPTH),
    GI_SRC_TEX(G_ZDEPTH_SAMPLED, G_ZDEPTH),
    GI_SRC_PREV(G_ZDEPTH_PREV_SAMPLED, G_ZDEPTH),
    GI_SRC_TEX(G_ALBEDO_ALPHA, G_ALBEDO_ALPHA),
    GI_SRC_TEX(G_ALBEDO_ALPHA_SAMPLED, G_ALBEDO_ALPHA),
    GI_SRC_TEX(G_MATERIAL, G_MATERIAL),
    GI_SRC_TEX(G_MATERIAL_SAMPLED, G_MATERIAL),
    GI_SRC_TEX(G_NORMAL, G_NORMAL),
    GI_SRC_TEX(G_NORMAL_SAMPLED, G_NORMAL),
    GI_SRC_PREV(G_NORMAL_PREV_SAMPLED, G_NORMAL),
    GI_SRC_TEX(G_EMISSION_ALPHA, G_EMISSION_ALPHA),
    GI_SRC_TEX(G_EMISSION_ALPHA_SAMPLED, G_EMISSION_ALPHA),
    GI_SRC_TEX(NEAR_HZB_SAMPLED, NEAR_HZB), // whole mip chain
    GI_SRC_HZB_MIP(0),
    GI_SRC_HZB_MIP(1),
    GI_SRC_HZB_MIP(2),
    GI_SRC_HZB_MIP(3),
    GI_SRC_HZB_MIP(4),
    GI_SRC_HZB_MIP(5),
    GI_SRC_HZB_MIP(6),
    GI_SRC_HZB_MIP(7),
    GI_SRC_HZB_MIP(8),
    GI_SRC_HZB_MIP(9),
    GI_SRC_HZB_MIP(10),
    GI_SRC_HZB_MIP(11),
    GI_SRC_HZB_MIP(12),
    GI_SRC_TEX(DEBUG, DEBUG_TEXTURE),
    GI_SRC_TEX(DEBUG_SAMPLED, DEBUG_TEXTURE),
    // Lighting textures
    GI_SRC_TEX(DIRECT_ILLUMINATION, DIRECT_ILLUMINATION),
    GI_SRC_TEX(DIRECT_ILLUMINATION_SAMPLED, DIRECT_ILLUMINATION),
    GI_SRC_PREV(DIRECT_ILLUMINATION_PREV_SAMPLED, DIRECT_ILLUMINATION),
    GI_SRC_TEX(FILTERED_DIRECT_ILLUMINATION, FILTERED_DIRECT_ILLUMINATION),
    GI_SRC_TEX(FILTERED_DIRECT_ILLUMINATION_SAMPLED, FILTERED_DIRECT_ILLUMINATION),
    GI_SRC_TEX(INDIRECT_ILLUMINATION, INDIRECT_ILLUMINATION),
    GI_SRC_TEX(INDIRECT_ILLUMINATION_SAMPLED, INDIRECT_ILLUMINATION),
    GI_SRC_PREV(INDIRECT_ILLUMINATION_PREV_SAMPLED, INDIRECT_ILLUMINATION),
    GI_SRC_TEX(FILTERED_INDIRECT_ILLUMINATION, FILTERED_INDIRECT_ILLUMINATION),
    GI_SRC_TEX(FILTERED_INDIRECT_ILLUMINATION_SAMPLED, FILTERED_INDIRECT_ILLUMINATION),
    GI_SRC_TEX(RADIANCE, RADIANCE),
    GI_SRC_TEX(RADIANCE_SAMPLED, RADIANCE),
    // radiance has a single copy: the history view is the same image, read before FinalComposition rewrites it.
    GI_SRC_TEX(RADIANCE_PREV_SAMPLED, RADIANCE),
    GI_SRC_TEX(HISTORY_DIFFUSE_RADIANCE_WITHOUT_EMISSION, HISTORY_DIFFUSE_RADIANCE_WITHOUT_EMISSION),
    GI_SRC_TEX(HISTORY_DIFFUSE_RADIANCE_WITHOUT_EMISSION_SAMPLED, HISTORY_DIFFUSE_RADIANCE_WITHOUT_EMISSION),
    GI_SRC_TEX(REFLECTION, REFLECTION),
    GI_SRC_PREV(REFLECTION_PREV_SAMPLED, REFLECTION),
    GI_SRC_TEX(FILTERED_REFLECTION, FILTERED_REFLECTION),
    GI_SRC_TEX(REFLECTION_DIRECTION, REFLECTION_DIRECTION),
    GI_SRC_TEX(REFLECTION_STD_RAY_DEPTH, REFLECTION_STD_RAY_DEPTH),
    GI_SRC_TEX(FILTERED_REFLECTION_STD_RAY_DEPTH, FILTERED_REFLECTION_STD_RAY_DEPTH),
    GI_SRC_TEX(FALLBACK_REFLECTION, FALLBACK_REFLECTION),
    GI_SRC_PREV(FALLBACK_REFLECTION_PREV_SAMPLED, FALLBACK_REFLECTION),
    GI_SRC_TEX(SHADING_LUT_SAMPLED, SHADING_LUT),
    // Probe textures
    GI_SRC_TEX(PROBE_SCREEN_COORDS, PROBE_SCREEN_COORDS),
    GI_SRC_PREV(PROBE_SCREEN_COORDS_PREV, PROBE_SCREEN_COORDS),
    GI_SRC_TEX(PROBE_LINEAR_DEPTH, PROBE_LINEAR_DEPTH),
    GI_SRC_PREV(PROBE_LINEAR_DEPTH_PREV, PROBE_LINEAR_DEPTH),
    GI_SRC_TEX(PROBE_WORLD_POSITION, PROBE_WORLD_POSITION),
    GI_SRC_PREV(PROBE_WORLD_POSITION_PREV, PROBE_WORLD_POSITION),
    GI_SRC_TEX(PROBE_NORMAL, PROBE_NORMAL),
    GI_SRC_PREV(PROBE_NORMAL_PREV, PROBE_NORMAL),
    GI_SRC_TEX(PROBE_COLOR, PROBE_COLOR),
    GI_SRC_PREV(PROBE_COLOR_PREV, PROBE_COLOR),
    GI_SRC_TEX(PROBE_SAMPLE_COLOR, PROBE_SAMPLE_COLOR),
    GI_SRC_TEX(PROBE_SAMPLE_COLOR_SAMPLED, PROBE_SAMPLE_COLOR),
    GI_SRC_TEX(PROBE_SH_COEFFICIENTS_R, PROBE_SH_COEFFICIENTS_R),
    GI_SRC_TEX(PROBE_SH_COEFFICIENTS_G, PROBE_SH_COEFFICIENTS_G),
    GI_SRC_TEX(PROBE_SH_COEFFICIENTS_B, PROBE_SH_COEFFICIENTS_B),
    GI_SRC_TEX(PROBE_IRRADIANCE, PROBE_IRRADIANCE),
    GI_SRC_TEX(PROBE_HISTORY_TRUST, PROBE_HISTORY_TRUST),
    GI_SRC_TEX(TILE_ADAPTIVE_PROBE_COUNT, TILE_ADAPTIVE_PROBE_COUNT),
    GI_SRC_PREV(TILE_ADAPTIVE_PROBE_COUNT_PREV, TILE_ADAPTIVE_PROBE_COUNT),
    GI_SRC_TEX(TILE_ADAPTIVE_PROBE_INDEX, TILE_ADAPTIVE_PROBE_INDEX),
    GI_SRC_PREV(TILE_ADAPTIVE_PROBE_INDEX_PREV, TILE_ADAPTIVE_PROBE_INDEX),
    // Light grid and lights
    GI_SRC_BUF(GRID_LIGHT_COUNT, GRID_LIGHT_COUNT),
    GI_SRC_BUF(GRID_LIGHT_LIST_OFFSET, GRID_LIGHT_LIST_OFFSET),
    GI_SRC_BUF(GRID_LIGHT_LIST, GRID_LIGHT_LIST),
    GI_SRC_BUF(GRID_RESERVOIR_WEIGHT, GRID_RESERVOIR_WEIGHT),
    GI_SRC_BUF(LIGHT_DATA, LIGHT_DATA),
    GI_SRC_BUF(LIGHT_HEADERS, LIGHT_HEADERS),
    // Hash grids
    GI_SRC_BUF(HASH_FREE_TILE_LIST, HASH_FREE_TILE_LIST),
    GI_SRC_BUF(HASH_TILE_TIMESTAMP, HASH_TILE_TIMESTAMP),
    GI_SRC_BUF(HASH_TILE_BUCKET_HASH, HASH_TILE_BUCKET_HASH),
    GI_SRC_BUF(HASH_UPDATE_TILE_LIST, HASH_UPDATE_TILE_LIST),
    GI_SRC_BUF(HASH_BUCKET_HASH, HASH_BUCKET_HASH),
    GI_SRC_BUF(HASH_BUCKET_TILE_INDEX, HASH_BUCKET_TILE_INDEX),
    GI_SRC_BUF(HASH_CELL_VALUE, HASH_CELL_VALUE),
    GI_SRC_BUF(HASH_UPDATE_CELL_VALUE_X, HASH_UPDATE_CELL_VALUE_X),
    GI_SRC_BUF(HASH_ACTIVE_TILE_LIST_0, HASH_ACTIVE_TILE_LIST),
    GI_SRC_BUF1(HASH_ACTIVE_TILE_LIST_1, HASH_ACTIVE_TILE_LIST),
    // Probe update rays
    GI_SRC_BUF(PROBE_UPDATE_RAY_COUNTS, PROBE_UPDATE_RAY_COUNTS),
    GI_SRC_BUF(PROBE_UPDATE_RAY_OFFSETS, PROBE_UPDATE_RAY_OFFSETS),
    GI_SRC_BUF(SCAN_PARTIAL_SUMS, SCAN_PARTIAL_SUMS),
    GI_SRC_BUF(PROBE_UPDATE_RAY_PROBE, PROBE_UPDATE_RAY_PROBE),
    GI_SRC_BUF(PROBE_UPDATE_RAY_DIRECTION, PROBE_UPDATE_RAY_DIRECTION),
    GI_SRC_BUF(PROBE_UPDATE_RAY_DEPTH, PROBE_UPDATE_RAY_DEPTH),
    GI_SRC_BUF(PROBE_UPDATE_RAY_HIT_SHADE_LIST, PROBE_UPDATE_RAY_HIT_SHADE_LIST),
    GI_SRC_BUF(PROBE_UPDATE_RAY_RESOLVE_BUCKET_AND_CELL_OFFSET, PROBE_UPDATE_RAY_RESOLVE_BUCKET_AND_CELL_OFFSET),
    GI_SRC_BUF(PROBE_UPDATE_RAY_RESULT, PROBE_UPDATE_RAY_RESULT),
    // Generic ray queue
    GI_SRC_BUF(RAY_TO_TRACE_LIST_0, RAY_TO_TRACE_LIST),
    GI_SRC_BUF1(RAY_TO_TRACE_LIST_1, RAY_TO_TRACE_LIST),
    GI_SRC_BUF(RAY_TO_TRACE_DIRECTION, RAY_TO_TRACE_DIRECTION),
    GI_SRC_BUF(RAY_TO_TRACE_ORIGIN, RAY_TO_TRACE_ORIGIN),
    GI_SRC_BUF(RAY_TO_TRACE_UV_POSITION, RAY_TO_TRACE_UV_POSITION),
    GI_SRC_BUF(RAY_TO_TRACE_FLAGS, RAY_TO_TRACE_FLAGS),
    GI_SRC_BUF(RAY_TO_TRACE_RESULT, RAY_TO_TRACE_RESULT),
    // Direct illumination rays
    GI_SRC_BUF(DI_RAY_OCCLUSION_THRESHOLD, DI_RAY_OCCLUSION_THRESHOLD),
    GI_SRC_BUF(DI_RAY_CONTRIBUTION, DI_RAY_CONTRIBUTION),
    GI_SRC_BUF(DI_RAY_PROBE_UPDATE_RAY_INDEX, DI_RAY_PROBE_UPDATE_RAY_INDEX),
    // Blue noise tables
    GI_SRC_BUF(BLUENOISE_SOBOL, BLUENOISE_SOBOL),
    GI_SRC_BUF(BLUENOISE_RANKING_TILE, BLUENOISE_RANKING_TILE),
    GI_SRC_BUF(BLUENOISE_SCRAMBLING_TILE, BLUENOISE_SCRAMBLING_TILE),
    // Debug buffers
    GI_SRC_BUF(DEBUG_DI_PIXEL_RAY_INDEX, DEBUG_DI_PIXEL_RAY_INDEX),
    GI_SRC_BUF(DEBUG_SSRC_PROBE_INDEX, DEBUG_SSRC_PROBE_INDEX),
    GI_SRC_BUF(DEBUG_VISUALIZE_RAY_VERTEX, DEBUG_VISUALIZE_RAY_VERTEX),
    GI_SRC_BUF(DEBUG_VISUALIZE_RAY_COLOR, DEBUG_VISUALIZE_RAY_COLOR),
    GI_SRC_BUF(DEBUG_VISUALIZE_RAY_RAY_INDEX, DEBUG_VISUALIZE_RAY_RAY_INDEX),
    // GPU self-tests
    GI_SRC_BUF(SELF_TEST, SELF_TEST),
    // VKSRT shared GBuffer
    GI_SRC_SHARED_GBUFFER(SHARED_GBUFFER_POSITION, Position),
    GI_SRC_SHARED_GBUFFER(SHARED_GBUFFER_NORMAL, Normal),
    GI_SRC_SHARED_GBUFFER(SHARED_GBUFFER_ALBEDO, Albedo),
    // Storage view of the shading LUT (GenerateShadingLUT, init only)
    GI_SRC_TEX(SHADING_LUT, SHADING_LUT),
    // Stability monitor (GIMeanLuminance)
    GI_SRC_BUF(MEAN_LUMINANCE_PARTIAL_SUMS, MEAN_LUMINANCE_PARTIAL_SUMS),
};

#undef GI_SRC_UBO
#undef GI_SRC_SAMPLER
#undef GI_SRC_TEX
#undef GI_SRC_PREV
#undef GI_SRC_HZB_MIP
#undef GI_SRC_BUF
#undef GI_SRC_BUF1
#undef GI_SRC_SHARED_GBUFFER

constexpr uint32_t kGIDescriptorSourceCount =
    static_cast<uint32_t>(sizeof(kGIDescriptorSources) / sizeof(kGIDescriptorSources[0]));

constexpr bool isTexSource(GISrcKind k)
{
    return k == GISrcKind::TexCur || k == GISrcKind::TexPrev || k == GISrcKind::NearHZBMip;
}

constexpr bool isBufSource(GISrcKind k)
{
    return k == GISrcKind::Buf0 || k == GISrcKind::Buf1;
}

// Descriptor type and (for images) format of the bound resource match the binding table.
constexpr bool sourceMatchesBinding(const GIDescriptorSource &s)
{
    if (s.binding >= GI_BINDING_GI_COUNT)
        return false;
    const GIBindingInfo &b = kGIBindingInfos[s.binding];
    switch (s.kind)
    {
    case GISrcKind::Uniform:
        return b.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    case GISrcKind::LinearSampler:
    case GISrcKind::PointSampler:
        return b.type == VK_DESCRIPTOR_TYPE_SAMPLER;
    case GISrcKind::TexCur:
    case GISrcKind::TexPrev:
    case GISrcKind::NearHZBMip:
    {
        if (s.id >= kGITexCount)
            return false;
        const GITexInfo &t = kGITexInfos[s.id];
        if (b.type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && b.type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
            return false;
        if (t.format != b.format)
            return false;
        if (s.kind == GISrcKind::TexPrev && t.copies != 2)
            return false;
        if (s.kind == GISrcKind::NearHZBMip)
            return b.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && s.id == static_cast<uint32_t>(GITex::NEAR_HZB) &&
                   s.binding >= GIB_NEAR_HZB_MIP_0 && s.binding <= GIB_NEAR_HZB_MIP_12;
        // Storage image views must be single-level: the mip chain is written through the
        // per-mip bindings only.
        return !(t.size == GITexSize::NearHZB && b.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    }
    case GISrcKind::Buf0:
    case GISrcKind::Buf1:
        if (s.id >= kGIBufCount || b.type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            return false;
        return s.kind == GISrcKind::Buf0 || kGIBufInfos[s.id].copies == 2;
    case GISrcKind::SharedGBuffer:
        return s.id < static_cast<uint32_t>(GISharedGBufferImage::COUNT) &&
               b.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && b.format == kGISharedGBufferFormat;
    }
    return false;
}

// Each shared GBuffer image is bound exactly once.
constexpr bool everySharedGBufferImageBoundOnce()
{
    for (uint32_t i = 0; i < static_cast<uint32_t>(GISharedGBufferImage::COUNT); ++i)
    {
        uint32_t n = 0;
        for (const GIDescriptorSource &s : kGIDescriptorSources)
        {
            if (s.kind == GISrcKind::SharedGBuffer && s.id == i)
                ++n;
        }
        if (n != 1)
            return false;
    }
    return true;
}

constexpr bool sourcesInSlotOrder()
{
    for (uint32_t i = 0; i < kGIDescriptorSourceCount; ++i)
    {
        if (kGIDescriptorSources[i].binding != i)
            return false;
    }
    return true;
}

constexpr bool sourcesMatchBindings()
{
    for (const GIDescriptorSource &s : kGIDescriptorSources)
    {
        if (!sourceMatchesBinding(s))
            return false;
    }
    return true;
}

// Every texture and buffer is bound; every 2-copy resource has both copies reachable.
constexpr bool everyResourceBound()
{
    for (uint32_t t = 0; t < kGITexCount; ++t)
    {
        bool cur = false, prev = false;
        for (const GIDescriptorSource &s : kGIDescriptorSources)
        {
            if (!isTexSource(s.kind) || s.id != t)
                continue;
            cur = cur || s.kind != GISrcKind::TexPrev;
            prev = prev || s.kind == GISrcKind::TexPrev;
        }
        if (!cur || (kGITexInfos[t].copies == 2 && !prev))
            return false;
    }
    for (uint32_t b = 0; b < kGIBufCount; ++b)
    {
        bool copy0 = false, copy1 = false;
        for (const GIDescriptorSource &s : kGIDescriptorSources)
        {
            if (!isBufSource(s.kind) || s.id != b)
                continue;
            copy0 = copy0 || s.kind == GISrcKind::Buf0;
            copy1 = copy1 || s.kind == GISrcKind::Buf1;
        }
        if (!copy0 || (kGIBufInfos[b].copies == 2 && !copy1))
            return false;
    }
    return true;
}

static_assert(kGIDescriptorSourceCount == GI_BINDING_GI_COUNT, "one descriptor source per GI binding");
static_assert(sourcesInSlotOrder(), "kGIDescriptorSources must list the GI bindings in slot order");
static_assert(sourcesMatchBindings(),
              "a GI binding is mapped to a resource of the wrong descriptor type, format or copy count");
static_assert(everyResourceBound(), "every GI texture / buffer (and both ping-pong copies) must be bound");
static_assert(everySharedGBufferImageBoundOnce(), "each shared GBuffer image needs exactly one binding");

// GBuffer::getXxxImageView() of the shared GBuffer image.
VkImageView sharedGBufferImageView(const GBuffer &gbuffer, GISharedGBufferImage image)
{
    switch (image)
    {
    case GISharedGBufferImage::Position:
        return gbuffer.getPositionImageView();
    case GISharedGBufferImage::Normal:
        return gbuffer.getNormalImageView();
    case GISharedGBufferImage::Albedo:
        return gbuffer.getAlbedoImageView();
    case GISharedGBufferImage::COUNT:
        break;
    }
    throw std::logic_error("SSRC_GI: invalid shared GBuffer image");
}
} // namespace

// =============================================================================================
// GIReadbackBuffer
// =============================================================================================
GIReadbackBuffer::GIReadbackBuffer(Device &_d, VkDeviceSize _size)
    : device(_d), size(_size)
{
    VkDevice dev = device.getDevice();
    try
    {
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = size;
        bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bufferInfo, nullptr, &buffer) != VK_SUCCESS)
        {
            buffer = VK_NULL_HANDLE;
            throw std::runtime_error("failed to create buffer!");
        }

        VkMemoryRequirements requirements;
        vkGetBufferMemoryRequirements(dev, buffer, &requirements);

        VkPhysicalDeviceMemoryProperties memProperties;
        vkGetPhysicalDeviceMemoryProperties(device.getPhysicalDevice(), &memProperties);

        // HOST_COHERENT in every option, so reads need no vkInvalidateMappedMemoryRanges.
        const VkMemoryPropertyFlags preferences[] = {
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | kHostVisibleCoherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | kHostVisibleCoherent,
            kHostVisibleCoherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            kHostVisibleCoherent,
        };
        uint32_t typeIndex = UINT32_MAX;
        for (VkMemoryPropertyFlags wanted : preferences)
        {
            for (uint32_t i = 0; i < memProperties.memoryTypeCount && typeIndex == UINT32_MAX; ++i)
            {
                if ((requirements.memoryTypeBits & (1u << i)) &&
                    (memProperties.memoryTypes[i].propertyFlags & wanted) == wanted)
                    typeIndex = i;
            }
            if (typeIndex != UINT32_MAX)
                break;
        }
        if (typeIndex == UINT32_MAX)
            throw std::runtime_error("failed to find a HOST_VISIBLE | HOST_COHERENT memory type!");

        const uint32_t heapIndex = memProperties.memoryTypes[typeIndex].heapIndex;
        deviceLocalHeap = (memProperties.memoryHeaps[heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;

        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = requirements.size;
        allocInfo.memoryTypeIndex = typeIndex;
        if (vkAllocateMemory(dev, &allocInfo, nullptr, &memory) != VK_SUCCESS)
        {
            memory = VK_NULL_HANDLE;
            throw std::runtime_error("failed to allocate buffer memory!");
        }
        if (vkBindBufferMemory(dev, buffer, memory, 0) != VK_SUCCESS)
            throw std::runtime_error("failed to bind buffer memory!");
        if (vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
        {
            mapped = nullptr;
            throw std::runtime_error("failed to map buffer memory!");
        }
        std::memset(mapped, 0, static_cast<size_t>(size));
    }
    catch (...)
    {
        destroy();
        throw;
    }
}

GIReadbackBuffer::~GIReadbackBuffer()
{
    destroy();
}

void GIReadbackBuffer::destroy()
{
    VkDevice dev = device.getDevice();
    if (mapped != nullptr)
        vkUnmapMemory(dev, memory);
    if (buffer != VK_NULL_HANDLE)
        vkDestroyBuffer(dev, buffer, nullptr);
    if (memory != VK_NULL_HANDLE)
        vkFreeMemory(dev, memory, nullptr);
    mapped = nullptr;
    buffer = VK_NULL_HANDLE;
    memory = VK_NULL_HANDLE;
}

// =============================================================================================
// GIResources: construction and teardown
// =============================================================================================
GIResources::GIResources(Device &_device, RayTracingModel *_scene, GBuffer *_gbuffer, const GIConfig &_config,
                         VkExtent2D _extent)
    : device(_device), scene(_scene), gbuffer(_gbuffer), config(_config)
{
    if (scene == nullptr)
        throw std::invalid_argument("SSRC_GI: GIResources needs a scene (RayTracingModel)");
    if (gbuffer == nullptr)
        throw std::invalid_argument("SSRC_GI: GIResources needs the shared GBuffer (setGBuffer)");

    // Members already built are released by their unique_ptrs if anything below throws; the raw
    // Vulkan handles are released by destroyHandles().
    try
    {
        computeSizes(_extent);
        buildLightData();
        createDescriptorObjects();
        createFrameResources();

        std::vector<ImageResource *> newImages;
        std::vector<StorageBufferResource *> newBuffers;
        createTextures(newImages);
        createBuffers(newBuffers);
        initializeNewResources(newImages, newBuffers);

        writeDescriptors();
        warnIfHostVisibleOutsideDeviceLocalHeap();
        updateMemoryReport();
    }
    catch (...)
    {
        destroyHandles();
        throw;
    }
}

GIResources::~GIResources()
{
    destroyHandles();
}

void GIResources::destroyHandles()
{
    VkDevice dev = device.getDevice();
    // Destroying the pool frees both descriptor sets.
    if (descriptorPool != VK_NULL_HANDLE)
        vkDestroyDescriptorPool(dev, descriptorPool, nullptr);
    if (descriptorSetLayout != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(dev, descriptorSetLayout, nullptr);
    if (linearClampSampler != VK_NULL_HANDLE)
        vkDestroySampler(dev, linearClampSampler, nullptr);
    if (pointClampSampler != VK_NULL_HANDLE)
        vkDestroySampler(dev, pointClampSampler, nullptr);
    descriptorPool = VK_NULL_HANDLE;
    descriptorSetLayout = VK_NULL_HANDLE;
    linearClampSampler = VK_NULL_HANDLE;
    pointClampSampler = VK_NULL_HANDLE;
    descriptorSets = {VK_NULL_HANDLE, VK_NULL_HANDLE};
}

void GIResources::computeSizes(VkExtent2D newExtent)
{
    const GISizes newSizes = GISizes::compute(newExtent, config, scene->getLightCount());
    // SSRCGIPass::validateResolutionLimits (near HZB check) reports this first; kept as a backstop.
    if (newSizes.nearHZBMipLevels > GI_NEAR_HZB_MAX_MIPS)
        throw std::runtime_error("SSRC_GI: near HZB for " + std::to_string(newExtent.width) + "x" +
                                 std::to_string(newExtent.height) + " needs " +
                                 std::to_string(newSizes.nearHZBMipLevels) + " mip levels (edge " +
                                 std::to_string(newSizes.nearHZBSize) + "), the GI descriptor set has " +
                                 std::to_string(GI_NEAR_HZB_MAX_MIPS));
    sizes = newSizes;
}

void GIResources::buildLightData()
{
    // NumLights = 1 + getLightCount() (sizes.lightCapacity), never the length of
    // RayTracingModel's GPU light buffer, which holds a placeholder when the scene has no lights.
    const std::vector<WorldLightTriangle> &triangles = scene->getWorldLightTriangles();
    if (triangles.size() + 1 != sizes.lightCapacity)
        throw std::logic_error("SSRC_GI: the scene has " + std::to_string(triangles.size()) +
                               " world-space light triangles but getLightCount() = " +
                               std::to_string(sizes.lightCapacity - 1) + "; GI_Light_Buffer needs one per LightTriangle");
    lightData = giBuildLightData<GILightData>(triangles, config.skyRadiance);
}

void GIResources::createDescriptorObjects()
{
    VkDevice dev = device.getDevice();

    // GI segment + the scene's 9 bindings (giMakeDescriptorBindings validates the scene part).
    bindings = giMakeDescriptorBindings(scene->getDescriptorBindings(VK_SHADER_STAGE_COMPUTE_BIT, true));
    if (bindings.size() != GI_BINDING_TOTAL_COUNT)
        throw std::logic_error("SSRC_GI: GI descriptor layout has " + std::to_string(bindings.size()) +
                               " bindings, expected " + std::to_string(GI_BINDING_TOTAL_COUNT));
    for (uint32_t i = 0; i < GI_BINDING_TOTAL_COUNT; ++i)
    {
        if (bindings[i].type != kGIBindingInfos[i].type)
            throw std::logic_error(std::string("SSRC_GI: binding ") + std::to_string(i) + " (" + giBindingName(i) +
                                   ") is " + descriptorTypeName(bindings[i].type) + " in the layout, " +
                                   descriptorTypeName(kGIBindingInfos[i].type) + " in kGIBindingInfos");
    }

    // The two GI samplers (g_LinearClampSampler / g_PointClampSampler).
    linearClampSampler = device.createSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    pointClampSampler = device.createSampler(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);

    // Same create info as Pipeline::createDescriptorSetLayout (binding i = element i, one
    // descriptor each, no immutable samplers, no flags), so this layout is identically defined
    // to the one every GI ComputePipeline builds from getBindings() and the sets are compatible
    // with any GI pipeline layout.
    std::vector<VkDescriptorSetLayoutBinding> layoutBindings(bindings.size());
    for (size_t i = 0; i < bindings.size(); ++i)
    {
        layoutBindings[i].binding = static_cast<uint32_t>(i);
        layoutBindings[i].descriptorCount = 1;
        layoutBindings[i].descriptorType = bindings[i].type;
        layoutBindings[i].pImmutableSamplers = nullptr;
        layoutBindings[i].stageFlags = bindings[i].flags;
    }
    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = static_cast<uint32_t>(layoutBindings.size());
    layoutInfo.pBindings = layoutBindings.data();
    if (vkCreateDescriptorSetLayout(dev, &layoutInfo, nullptr, &descriptorSetLayout) != VK_SUCCESS)
    {
        descriptorSetLayout = VK_NULL_HANDLE;
        throw std::runtime_error("SSRC_GI: failed to create the GI descriptor set layout!");
    }

    // Pool for exactly two sets (frame parity 0 / 1).
    std::vector<VkDescriptorPoolSize> poolSizes;
    for (const DescriptorLayoutBinding &b : bindings)
    {
        auto it = std::find_if(poolSizes.begin(), poolSizes.end(),
                               [&](const VkDescriptorPoolSize &s) { return s.type == b.type; });
        if (it == poolSizes.end())
            poolSizes.push_back({b.type, 2});
        else
            it->descriptorCount += 2;
    }
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    poolInfo.maxSets = 2;
    if (vkCreateDescriptorPool(dev, &poolInfo, nullptr, &descriptorPool) != VK_SUCCESS)
    {
        descriptorPool = VK_NULL_HANDLE;
        throw std::runtime_error("SSRC_GI: failed to create the GI descriptor pool!");
    }

    const VkDescriptorSetLayout layouts[2] = {descriptorSetLayout, descriptorSetLayout};
    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = descriptorPool;
    allocInfo.descriptorSetCount = 2;
    allocInfo.pSetLayouts = layouts;
    if (vkAllocateDescriptorSets(dev, &allocInfo, descriptorSets.data()) != VK_SUCCESS)
    {
        descriptorSets = {VK_NULL_HANDLE, VK_NULL_HANDLE};
        throw std::runtime_error("SSRC_GI: failed to allocate the GI descriptor sets!");
    }
}

void GIResources::createFrameResources()
{
    for (uint32_t frame = 0; frame < 2; ++frame)
    {
        uniformBuffers[frame] = createChecked<UniformBufferResource>(
            copyName("GI_Uniforms", frame, 2), sizeof(GIUniformBlock),
            [&]() { return std::make_unique<UniformBufferResource>(device, sizeof(GIUniformBlock),
                                                                   VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT); });
        // UBO contents start as zero (SSRCGIPass::update() overwrites them every frame).
        std::vector<uint8_t> zeros(sizeof(GIUniformBlock), 0);
        uniformBuffers[frame]->update(zeros.data());

        const VkDeviceSize readbackBytes = VkDeviceSize(GI_COUNTER_COUNT) * sizeof(uint32_t);
        readbackBuffers[frame] = createChecked<GIReadbackBuffer>(
            copyName("counter_readback", frame, 2), readbackBytes,
            [&]() { return std::make_unique<GIReadbackBuffer>(device, readbackBytes); });
    }
    createLuminanceReadbackBuffers();
}

void GIResources::createLuminanceReadbackBuffers()
{
    const VkDeviceSize bytes = sizes.bufferBytes(GIBuf::MEAN_LUMINANCE_PARTIAL_SUMS, config);
    for (uint32_t frame = 0; frame < 2; ++frame)
    {
        std::unique_ptr<GIReadbackBuffer> &slot = luminanceReadbackBuffers[frame];
        if (slot && slot->getSize() == bytes)
            continue;
        slot.reset(); // free the old allocation before making the new one
        slot = createChecked<GIReadbackBuffer>(copyName("mean_luminance_readback", frame, 2), bytes,
                                               [&]() { return std::make_unique<GIReadbackBuffer>(device, bytes); });
    }
}

// =============================================================================================
// GISizes: sizes of the GI resources for any extent
// =============================================================================================
GISizes GISizes::compute(VkExtent2D extent, const GIConfig &config, int sceneLightCount)
{
    if (extent.width == 0 || extent.height == 0)
        throw std::invalid_argument("SSRC_GI: GI extent must be non-zero, got " + std::to_string(extent.width) + "x" +
                                    std::to_string(extent.height));
    GISizes s;
    s.extent = extent;

    // Probe map: one column per 16-pixel tile column, enough rows for max_num_probes.
    const uint32_t tilesX = static_cast<uint32_t>(divRoundUp(extent.width, TILE_SIZE));
    const uint32_t maxNumProbes = std::max(config.maxNumProbes, 1u);
    s.probeMapExtent = {tilesX, static_cast<uint32_t>(divRoundUp(maxNumProbes, tilesX))};

    // Near HZB: a complete power-of-two mip tree.
    s.nearHZBSize = giNearHZBSize(extent.width, extent.height); // same B as UB.MainCamera's HZB fields
    s.nearHZBMipLevels = fullMipCount(s.nearHZBSize);

    const uint64_t pixels = uint64_t(extent.width) * extent.height;
    // Ray queue: at least one ray per pixel; DI ray buffers: per pixel or per probe update ray.
    s.rayQueueCapacity = static_cast<uint32_t>(std::max<uint64_t>(config.maxNumRays, pixels));
    s.diRayCapacity = static_cast<uint32_t>(std::max<uint64_t>(pixels, config.maxNumProbeUpdateRays));
    // Index 0 is the sky, 1..N the emissive triangles (GI_Light_Buffer layout; only the
    // sky without emissive triangles). GIResources::uploadLightTables fills both light buffers.
    s.lightCapacity = 1u + static_cast<uint32_t>(std::max(sceneLightCount, 0));
    return s;
}

VkDeviceSize GISizes::bufferBytes(GIBuf id, const GIConfig &config) const
{
    return VkDeviceSize(giBufInfo(id).elementBytes) * bufferElementCount(id, config);
}

uint32_t GISizes::textureMipLevels(GITex id) const
{
    return giTexInfo(id).size == GITexSize::NearHZB ? nearHZBMipLevels : 1u;
}

// =============================================================================================
// GIResources: sizes
// =============================================================================================
VkExtent2D GIResources::textureExtent(GITex id) const
{
    return sizes.textureExtent(id);
}

uint32_t GIResources::textureMipLevels(GITex id) const
{
    return sizes.textureMipLevels(id);
}

uint64_t GIResources::bufferElementCount(GIBuf id) const
{
    return sizes.bufferElementCount(id, config);
}

VkExtent2D GISizes::textureExtent(GITex id) const
{
    const uint32_t tilesX = static_cast<uint32_t>(divRoundUp(extent.width, TILE_SIZE));
    const uint32_t tilesY = static_cast<uint32_t>(divRoundUp(extent.height, TILE_SIZE));
    const uint32_t wp = probeMapExtent.width;
    const uint32_t hp = probeMapExtent.height;
    switch (giTexInfo(id).size)
    {
    case GITexSize::Screen:
        return extent;
    case GITexSize::NearHZB:
        return {nearHZBSize, nearHZBSize};
    case GITexSize::Probe:
        return probeMapExtent;
    case GITexSize::ProbeAtlas:
        return {wp * SSRC_PROBE_TEXTURE_SIZE, hp * SSRC_PROBE_TEXTURE_SIZE};
    case GITexSize::ProbeAtlasPadded:
        return {wp * (1 + SSRC_PROBE_TEXTURE_SIZE + 1), hp * (1 + SSRC_PROBE_TEXTURE_SIZE + 1)};
    case GITexSize::ProbeSH:
        return {wp * 2, hp};
    case GITexSize::TileAdaptiveIndex:
        // Real addressing range (16 x 16 texels per screen tile).
        return {tilesX * kAdaptiveProbeIndexGrid, tilesY * kAdaptiveProbeIndexGrid};
    case GITexSize::ShadingLUT:
        return {kShadingLUTSize, kShadingLUTSize};
    }
    throw std::logic_error("SSRC_GI: unknown texture size class");
}

uint64_t GISizes::bufferElementCount(GIBuf id, const GIConfig &config) const
{
    const uint64_t pixels = uint64_t(extent.width) * extent.height;
    const uint64_t maxTiles = config.hashGridMaxNumTiles;
    const uint64_t maxProbes = config.maxNumProbes;
    const uint64_t maxProbeRays = config.maxNumProbeUpdateRays;
    uint64_t count = 0;
    switch (id)
    {
    case GIBuf::COUNTERS:
        count = GI_COUNTER_COUNT;
        break;
    case GIBuf::INDIRECT_ARGS:
        count = GI_INDIRECT_SLOT_COUNT;
        break;
    case GIBuf::GRID_LIGHT_COUNT:
    case GIBuf::GRID_LIGHT_LIST_OFFSET:
        count = kGILightGridNumCells;
        break;
    case GIBuf::GRID_LIGHT_LIST:
    case GIBuf::GRID_RESERVOIR_WEIGHT:
        count = kGILightGridMaxNumEntries;
        break;
    case GIBuf::LIGHT_DATA:
    case GIBuf::LIGHT_HEADERS:
        count = lightCapacity;
        break;
    case GIBuf::HASH_FREE_TILE_LIST:
    case GIBuf::HASH_TILE_TIMESTAMP:
    case GIBuf::HASH_TILE_BUCKET_HASH:
    case GIBuf::HASH_UPDATE_TILE_LIST:
    case GIBuf::HASH_ACTIVE_TILE_LIST:
        count = maxTiles;
        break;
    case GIBuf::HASH_BUCKET_HASH:
    case GIBuf::HASH_BUCKET_TILE_INDEX:
        count = uint64_t(kGIHashGridNumBuckets) * kGIHashGridSlotsPerBucket;
        break;
    case GIBuf::HASH_CELL_VALUE:
        count = maxTiles * HASHGRIDS_NUM_CELLS_PER_TILE;
        break;
    case GIBuf::HASH_UPDATE_CELL_VALUE_X:
        count = maxTiles * HASHGRIDS_TILE_CELL_MIP_OFFSET_1; // mip 0 cells only
        break;
    case GIBuf::PROBE_UPDATE_RAY_COUNTS:
    case GIBuf::PROBE_UPDATE_RAY_OFFSETS:
        // GIScanSum input / output. max_num_probes + 1 would do for the frame;
        // max_num_probes + SSRC_MAX_ADAPTIVE_PROBE_LAYERS lets the scan also cover the
        // self-test length max_num_probes + 2 in these bound buffers.
        count = maxProbes + kScanExtraElements;
        break;
    case GIBuf::SCAN_PARTIAL_SUMS:
        // One partial sum per subgroup-sized block of the scan input. Not used by the
        // single-workgroup GIScanSum, which keeps its partial sums in groupshared memory.
        count = divRoundUp(maxProbes + kScanExtraElements, WAVE_SIZE);
        break;
    case GIBuf::PROBE_UPDATE_RAY_PROBE:
        count = divRoundUp(maxProbeRays, WAVE_SIZE); // one entry per wave of update rays
        break;
    case GIBuf::PROBE_UPDATE_RAY_DIRECTION:
    case GIBuf::PROBE_UPDATE_RAY_DEPTH:
    case GIBuf::PROBE_UPDATE_RAY_HIT_SHADE_LIST:
    case GIBuf::PROBE_UPDATE_RAY_RESOLVE_BUCKET_AND_CELL_OFFSET:
    case GIBuf::PROBE_UPDATE_RAY_RESULT:
        count = maxProbeRays;
        break;
    case GIBuf::RAY_TO_TRACE_LIST:
    case GIBuf::RAY_TO_TRACE_DIRECTION:
    case GIBuf::RAY_TO_TRACE_ORIGIN:
    case GIBuf::RAY_TO_TRACE_UV_POSITION:
    case GIBuf::RAY_TO_TRACE_FLAGS:
    case GIBuf::RAY_TO_TRACE_RESULT:
        count = rayQueueCapacity;
        break;
    case GIBuf::DI_RAY_OCCLUSION_THRESHOLD:
    case GIBuf::DI_RAY_CONTRIBUTION:
    case GIBuf::DI_RAY_PROBE_UPDATE_RAY_INDEX:
        // max(W*H, max_num_probe_update_rays) elements for all three (uints for the last one).
        count = diRayCapacity;
        break;
    case GIBuf::BLUENOISE_SOBOL:
        count = sizeof(kGIBlueNoiseSobol256x256) / sizeof(int32_t);
        break;
    case GIBuf::BLUENOISE_RANKING_TILE:
        count = sizeof(kGIBlueNoiseRankingTiles) / sizeof(int32_t);
        break;
    case GIBuf::BLUENOISE_SCRAMBLING_TILE:
        count = sizeof(kGIBlueNoiseScramblingTiles) / sizeof(int32_t);
        break;
    case GIBuf::DEBUG_DI_PIXEL_RAY_INDEX:
        count = kFullDebugBuffers ? pixels : 1;
        break;
    case GIBuf::DEBUG_SSRC_PROBE_INDEX:
        count = 1;
        break;
    case GIBuf::DEBUG_VISUALIZE_RAY_VERTEX:
    case GIBuf::DEBUG_VISUALIZE_RAY_COLOR:
        // Full size in Release too (8 KiB each): the probe update ray line draw
        // (debug_visualize_probe_update_rays) works in every build.
        count = kDebugVisualizeRayCapacity;
        break;
    case GIBuf::DEBUG_VISUALIZE_RAY_RAY_INDEX:
        count = kFullDebugBuffers ? kDebugVisualizeRayCapacity : 1;
        break;
    case GIBuf::SELF_TEST:
        // Full size in Release too: init() always runs GISelfTestSubgroupConfig.
        count = GI_SELFTEST_BUFFER_UINTS;
        break;
    case GIBuf::MEAN_LUMINANCE_PARTIAL_SUMS:
        // One partial sum per GIMeanLuminance workgroup, i.e. per 16 x 16 screen tile
        // (3600 at 1280x720). Full size in Release too: the stability monitor always runs.
        count = divRoundUp(extent.width, TILE_SIZE) * divRoundUp(extent.height, TILE_SIZE);
        break;
    case GIBuf::COUNT:
        throw std::logic_error("SSRC_GI: GIBuf::COUNT is not a buffer");
    }
    // A zero-sized VkBuffer is invalid; zero limits are rejected by the param validation anyway.
    return std::max<uint64_t>(count, 1);
}

// =============================================================================================
// GIResources: creation, clearing, uploads
// =============================================================================================
void GIResources::createTextures(std::vector<ImageResource *> &created)
{
    for (uint32_t t = 0; t < kGITexCount; ++t)
    {
        const GITex id = static_cast<GITex>(t);
        const GITexInfo &info = kGITexInfos[t];
        const VkExtent2D e = textureExtent(id);
        const uint32_t mips = textureMipLevels(id);
        for (uint32_t c = 0; c < info.copies; ++c)
        {
            std::unique_ptr<ImageResource> &slot = textures[t][c];
            if (slot && slot->getExtent().width == e.width && slot->getExtent().height == e.height &&
                slot->getMipLevels() == mips)
                continue;
            slot.reset(); // free the old allocation before making the new one
            slot = createChecked<ImageResource>(copyName(info.name, c, info.copies), imageBytes(e, mips, info.format), [&]() {
                return std::make_unique<ImageResource>(device, info.format, e, giTextureUsage(id), VK_IMAGE_ASPECT_COLOR_BIT,
                                                       VK_FALSE, VK_COMPARE_OP_NEVER, mips);
            });
            created.push_back(slot.get());
        }
    }
}

void GIResources::createBuffers(std::vector<StorageBufferResource *> &created)
{
    for (uint32_t b = 0; b < kGIBufCount; ++b)
    {
        const GIBuf id = static_cast<GIBuf>(b);
        const GIBufInfo &info = kGIBufInfos[b];
        const VkDeviceSize bytes = sizes.bufferBytes(id, config);
        VkBufferUsageFlags usage = kGIBufferUsage;
        if (id == GIBuf::INDIRECT_ARGS)
            usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT; // vkCmdDispatchIndirect / vkCmdDrawIndirect source
        for (uint32_t c = 0; c < info.copies; ++c)
        {
            std::unique_ptr<StorageBufferResource> &slot = buffers[b][c];
            if (slot && slot->getSize() == bytes)
                continue;
            slot.reset();
            slot = createChecked<StorageBufferResource>(copyName(info.name, c, info.copies), bytes, [&]() {
                return std::make_unique<StorageBufferResource>(device, bytes, usage);
            });
            created.push_back(slot.get());
        }
    }
}

void GIResources::initializeNewResources(const std::vector<ImageResource *> &images,
                                         const std::vector<StorageBufferResource *> &newBuffers)
{
    if (!images.empty() || !newBuffers.empty())
    {
        VkCommandBuffer cmd = device.beginSingleTimeCommands();
        const VkClearColorValue zero{}; // all-zero bits: 0.0f / 0u in every GI format

        for (ImageResource *img : images)
        {
            const uint32_t mips = img->getMipLevels();
            device.imageBarrier(cmd, img->getImage(),
                                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                0, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, mips);
            VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
            vkCmdClearColorImage(cmd, img->getImage(), VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
        }
        for (StorageBufferResource *buf : newBuffers)
            vkCmdFillBuffer(cmd, buf->getBuffer(), 0, VK_WHOLE_SIZE, 0);

        // Make the clears visible to everything that follows (GI kernels, copies, uploads).
        device.memoryBarrier(cmd,
                             VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        device.endSingleTimeCommands(cmd); // waits for queue idle
    }
    uploadBlueNoiseTables(newBuffers);
    uploadLightTables(newBuffers);
}

void GIResources::uploadBlueNoiseTables(const std::vector<StorageBufferResource *> &newBuffers)
{
    struct Table
    {
        GIBuf id;
        const int32_t *data;
        VkDeviceSize bytes;
    };
    const Table tables[] = {
        {GIBuf::BLUENOISE_SOBOL, kGIBlueNoiseSobol256x256, sizeof(kGIBlueNoiseSobol256x256)},
        {GIBuf::BLUENOISE_RANKING_TILE, kGIBlueNoiseRankingTiles, sizeof(kGIBlueNoiseRankingTiles)},
        {GIBuf::BLUENOISE_SCRAMBLING_TILE, kGIBlueNoiseScramblingTiles, sizeof(kGIBlueNoiseScramblingTiles)},
    };
    for (const Table &table : tables)
    {
        StorageBufferResource &buf = buffer(table.id);
        if (std::find(newBuffers.begin(), newBuffers.end(), &buf) == newBuffers.end())
            continue; // unchanged since the last upload
        if (buf.getSize() != table.bytes)
            throw std::logic_error(std::string("SSRC_GI: ") + giBufInfo(table.id).name + " size mismatch");
        try
        {
            buf.update(table.data, table.bytes, 0); // staging copy, waits for queue idle
        }
        catch (const std::exception &e)
        {
            throw std::runtime_error(std::string("SSRC_GI: failed to upload GI resource '") + giBufInfo(table.id).name +
                                     "' (" + formatBytesMiB(table.bytes) + " staging buffer requested): " + e.what());
        }
    }
}

void GIResources::uploadLightTables(const std::vector<StorageBufferResource *> &newBuffers)
{
    // Both buffers are resolution-independent: only the constructor creates them, recreate()
    // keeps them (and the sky entry recordSkyLightUpdate wrote).
    auto upload = [&](GIBuf id, const void *data, VkDeviceSize bytes) {
        StorageBufferResource &buf = buffer(id);
        if (std::find(newBuffers.begin(), newBuffers.end(), &buf) == newBuffers.end())
            return;
        if (buf.getSize() != bytes)
            throw std::logic_error(std::string("SSRC_GI: ") + giBufInfo(id).name + " is " +
                                   std::to_string(buf.getSize()) + " bytes, its contents " + std::to_string(bytes));
        try
        {
            buf.update(data, bytes, 0); // staging copy, waits for queue idle
        }
        catch (const std::exception &e)
        {
            throw std::runtime_error(std::string("SSRC_GI: failed to upload GI resource '") + giBufInfo(id).name +
                                     "' (" + formatBytesMiB(bytes) + " staging buffer requested): " + e.what());
        }
    };

    upload(GIBuf::LIGHT_DATA, lightData.data(), VkDeviceSize(lightData.size()) * sizeof(GILightData));

    // No light is valid until the first UpdateLightHeaders has run.
    static_assert(sizeof(glm::uvec2) == 2 * sizeof(uint32_t), "g_LightBuffer entries are uint2");
    std::vector<glm::uvec2> headers(lightData.size());
    for (size_t i = 0; i < lightData.size(); ++i)
        headers[i] = giPackInvalidLightHeader(lightData[i].type);
    upload(GIBuf::LIGHT_HEADERS, headers.data(), VkDeviceSize(headers.size()) * sizeof(glm::uvec2));
}

void GIResources::recordSkyLightUpdate(VkCommandBuffer cmd, glm::vec3 skyRadiance)
{
    static_assert(sizeof(GILightData) % 4 == 0 && sizeof(GILightData) <= 65536,
                  "vkCmdUpdateBuffer: size must be a multiple of 4 and at most 65536 bytes");
    lightData[0] = giMakeSkyLightData<GILightData>(skyRadiance);
    // The data is copied into the command buffer when recorded.
    vkCmdUpdateBuffer(cmd, buffer(GIBuf::LIGHT_DATA).getBuffer(), 0, sizeof(GILightData), &lightData[0]);
}

void GIResources::warnIfHostVisibleOutsideDeviceLocalHeap() const
{
    // Images and storage buffers use VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, which a memory type has
    // if and only if its heap is DEVICE_LOCAL. The UBOs (UniformBufferResource: first HOST_VISIBLE
    // | HOST_COHERENT type) and the readback buffers are host-visible; on a GPU with a single
    // DEVICE_LOCAL heap every memory type is in it, elsewhere they may not be.
    VkPhysicalDeviceMemoryProperties memProperties;
    vkGetPhysicalDeviceMemoryProperties(device.getPhysicalDevice(), &memProperties);

    std::string outside;
    for (uint32_t frame = 0; frame < 2; ++frame)
    {
        VkMemoryRequirements requirements;
        vkGetBufferMemoryRequirements(device.getDevice(), uniformBuffers[frame]->getBuffer(), &requirements);
        const uint32_t typeIndex = device.findMemoryType(requirements.memoryTypeBits, kHostVisibleCoherent);
        const uint32_t heapIndex = memProperties.memoryTypes[typeIndex].heapIndex;
        if ((memProperties.memoryHeaps[heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0)
            outside += (outside.empty() ? "" : ", ") + copyName("GI_Uniforms", frame, 2);
        if (!readbackBuffers[frame]->isInDeviceLocalHeap())
            outside += (outside.empty() ? "" : ", ") + copyName("counter_readback", frame, 2);
        if (!luminanceReadbackBuffers[frame]->isInDeviceLocalHeap())
            outside += (outside.empty() ? "" : ", ") + copyName("mean_luminance_readback", frame, 2);
    }
    if (!outside.empty())
        std::cout << "SSRC_GI: warning: host-visible GI buffers are not in a DEVICE_LOCAL heap: " << outside
                  << std::endl;
}

// =============================================================================================
// GIResources: descriptor sets
// =============================================================================================
VkDescriptorSet GIResources::getDescriptorSet(uint32_t frameParity) const
{
    if (frameParity > 1)
        throw std::out_of_range("SSRC_GI: descriptor set parity must be 0 or 1, got " + std::to_string(frameParity));
    return descriptorSets[frameParity];
}

void GIResources::writeDescriptors()
{
    const std::vector<std::vector<DescriptorInfo>> sceneInfos = scene->getDescriptorInfos(true);
    if (sceneInfos.size() != GI_BINDING_SCENE_COUNT)
        throw std::logic_error("SSRC_GI: scene provides " + std::to_string(sceneInfos.size()) +
                               " descriptor infos, expected " + std::to_string(GI_BINDING_SCENE_COUNT));

    // The written descriptor type must be the one in the layout actually created.
    auto requireType = [&](uint32_t b, VkDescriptorType expected) {
        if (bindings[b].type != expected)
            throw std::logic_error(std::string("SSRC_GI: binding ") + std::to_string(b) + " (" + giBindingName(b) +
                                   ") is " + descriptorTypeName(bindings[b].type) + " in the layout but written as " +
                                   descriptorTypeName(expected));
    };
    auto requireImage = [&](uint32_t b, const ImageResource &img) {
        const VkDescriptorType type = bindings[b].type;
        if (type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
            requireType(b, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
        if (img.getFormat() != kGIBindingInfos[b].format)
            throw std::logic_error(std::string("SSRC_GI: binding ") + std::to_string(b) + " (" + giBindingName(b) +
                                   ") expects VkFormat " + std::to_string(kGIBindingInfos[b].format) +
                                   ", the bound image has " + std::to_string(img.getFormat()));
    };

    for (uint32_t p = 0; p < 2; ++p)
    {
        std::array<VkDescriptorImageInfo, GI_BINDING_TOTAL_COUNT> imageInfos{};
        std::array<VkDescriptorBufferInfo, GI_BINDING_TOTAL_COUNT> bufferInfos{};
        std::array<VkWriteDescriptorSetAccelerationStructureKHR, GI_BINDING_TOTAL_COUNT> asInfos{};
        std::array<VkWriteDescriptorSet, GI_BINDING_TOTAL_COUNT> writes{};
        for (uint32_t b = 0; b < GI_BINDING_TOTAL_COUNT; ++b)
        {
            writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[b].dstSet = descriptorSets[p];
            writes[b].dstBinding = b;
            writes[b].dstArrayElement = 0;
            writes[b].descriptorCount = 1;
            writes[b].descriptorType = bindings[b].type;
        }

        // GI segment.
        for (const GIDescriptorSource &s : kGIDescriptorSources)
        {
            const uint32_t b = s.binding;
            VkWriteDescriptorSet &w = writes[b];
            switch (s.kind)
            {
            case GISrcKind::Uniform:
                requireType(b, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
                bufferInfos[b] = {uniformBuffers[p]->getBuffer(), 0, VK_WHOLE_SIZE};
                w.pBufferInfo = &bufferInfos[b];
                break;
            case GISrcKind::LinearSampler:
            case GISrcKind::PointSampler:
                requireType(b, VK_DESCRIPTOR_TYPE_SAMPLER);
                imageInfos[b] = {s.kind == GISrcKind::LinearSampler ? linearClampSampler : pointClampSampler,
                                 VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
                w.pImageInfo = &imageInfos[b];
                break;
            case GISrcKind::TexCur:
            case GISrcKind::TexPrev:
            {
                const GITex id = static_cast<GITex>(s.id);
                ImageResource &img = s.kind == GISrcKind::TexCur ? currentImage(id, p) : previousImage(id, p);
                requireImage(b, img);
                imageInfos[b] = {VK_NULL_HANDLE, img.getImageView(), VK_IMAGE_LAYOUT_GENERAL};
                w.pImageInfo = &imageInfos[b];
                break;
            }
            case GISrcKind::NearHZBMip:
            {
                ImageResource &img = image(GITex::NEAR_HZB);
                requireType(b, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
                requireImage(b, img);
                // Bindings past the real mip count point at the last mip.
                const uint32_t level = std::min(b - GIB_NEAR_HZB_MIP_0, img.getMipLevels() - 1);
                imageInfos[b] = {VK_NULL_HANDLE, img.getMipImageView(level), VK_IMAGE_LAYOUT_GENERAL};
                w.pImageInfo = &imageInfos[b];
                break;
            }
            case GISrcKind::Buf0:
            case GISrcKind::Buf1:
            {
                requireType(b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
                StorageBufferResource &buf = buffer(static_cast<GIBuf>(s.id), s.kind == GISrcKind::Buf1 ? 1 : 0);
                bufferInfos[b] = {buf.getBuffer(), 0, VK_WHOLE_SIZE};
                w.pBufferInfo = &bufferInfos[b];
                break;
            }
            case GISrcKind::SharedGBuffer:
            {
                // GBuffer images are R32G32B32A32_SFLOAT by class definition (gbuffer.h); the
                // static_asserts above tie the binding format to it. SSRCGIPass keeps them in
                // GENERAL, the layout every pass binds them with.
                requireType(b, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
                imageInfos[b] = {VK_NULL_HANDLE,
                                 sharedGBufferImageView(*gbuffer, static_cast<GISharedGBufferImage>(s.id)),
                                 VK_IMAGE_LAYOUT_GENERAL};
                w.pImageInfo = &imageInfos[b];
                break;
            }
            }
        }

        // Scene segment, same for both parities.
        for (uint32_t i = 0; i < GI_BINDING_SCENE_COUNT; ++i)
        {
            const uint32_t b = GI_BINDING_SCENE_BASE + i;
            if (sceneInfos[i].size() != 1)
                throw std::logic_error(std::string("SSRC_GI: scene binding ") + giBindingName(b) + " has " +
                                       std::to_string(sceneInfos[i].size()) + " infos, expected 1");
            VkWriteDescriptorSet &w = writes[b];
            std::visit(
                [&](const auto &info) {
                    using T = std::decay_t<decltype(info)>;
                    if constexpr (std::is_same_v<T, VkDescriptorBufferInfo>)
                    {
                        requireType(b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
                        bufferInfos[b] = info;
                        w.pBufferInfo = &bufferInfos[b];
                    }
                    else if constexpr (std::is_same_v<T, VkWriteDescriptorSetAccelerationStructureKHR>)
                    {
                        requireType(b, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);
                        asInfos[b] = info;
                        w.pNext = &asInfos[b];
                    }
                    else
                    {
                        throw std::logic_error(std::string("SSRC_GI: scene binding ") + giBindingName(b) +
                                               " unexpectedly provides an image descriptor");
                    }
                },
                sceneInfos[i][0]);
        }

        for (uint32_t b = 0; b < GI_BINDING_TOTAL_COUNT; ++b)
        {
            const VkWriteDescriptorSet &w = writes[b];
            if (w.pBufferInfo == nullptr && w.pImageInfo == nullptr && w.pNext == nullptr)
                throw std::logic_error(std::string("SSRC_GI: binding ") + std::to_string(b) + " (" +
                                       giBindingName(b) + ") has no descriptor");
        }

        vkUpdateDescriptorSets(device.getDevice(), GI_BINDING_TOTAL_COUNT, writes.data(), 0, nullptr);
    }
}

// =============================================================================================
// GIResources: accessors
// =============================================================================================
ImageResource &GIResources::image(GITex id, uint32_t copy)
{
    const uint32_t t = static_cast<uint32_t>(id);
    if (t >= kGITexCount)
        throw std::out_of_range("SSRC_GI: invalid GITex " + std::to_string(t));
    if (copy >= kGITexInfos[t].copies || !textures[t][copy])
        throw std::out_of_range(std::string("SSRC_GI: texture ") + kGITexInfos[t].name + " has no copy " +
                                std::to_string(copy));
    return *textures[t][copy];
}

ImageResource &GIResources::currentImage(GITex id, uint32_t frameParity)
{
    if (frameParity > 1)
        throw std::out_of_range("SSRC_GI: frame parity must be 0 or 1, got " + std::to_string(frameParity));
    return image(id, giTexInfo(id).copies == 2 ? frameParity : 0);
}

ImageResource &GIResources::previousImage(GITex id, uint32_t frameParity)
{
    if (frameParity > 1)
        throw std::out_of_range("SSRC_GI: frame parity must be 0 or 1, got " + std::to_string(frameParity));
    return image(id, giTexInfo(id).copies == 2 ? 1 - frameParity : 0);
}

StorageBufferResource &GIResources::buffer(GIBuf id, uint32_t copy)
{
    const uint32_t b = static_cast<uint32_t>(id);
    if (b >= kGIBufCount)
        throw std::out_of_range("SSRC_GI: invalid GIBuf " + std::to_string(b));
    if (copy >= kGIBufInfos[b].copies || !buffers[b][copy])
        throw std::out_of_range(std::string("SSRC_GI: buffer ") + kGIBufInfos[b].name + " has no copy " +
                                std::to_string(copy));
    return *buffers[b][copy];
}

UniformBufferResource &GIResources::uniformBuffer(uint32_t currentFrame)
{
    if (currentFrame > 1)
        throw std::out_of_range("SSRC_GI: GI depends on MAX_FRAMES_IN_FLIGHT == 2, got currentFrame " +
                                std::to_string(currentFrame));
    return *uniformBuffers[currentFrame];
}

void GIResources::uploadUniforms(uint32_t currentFrame, const GIUniformBlock &block)
{
    // UniformBufferResource::update copies sizeof(GIUniformBlock) bytes and does not modify block.
    uniformBuffer(currentFrame).update(const_cast<GIUniformBlock *>(&block));
}

GIReadbackBuffer &GIResources::readbackBuffer(uint32_t currentFrame)
{
    if (currentFrame > 1)
        throw std::out_of_range("SSRC_GI: GI depends on MAX_FRAMES_IN_FLIGHT == 2, got currentFrame " +
                                std::to_string(currentFrame));
    return *readbackBuffers[currentFrame];
}

GIReadbackBuffer &GIResources::luminanceReadbackBuffer(uint32_t currentFrame)
{
    if (currentFrame > 1)
        throw std::out_of_range("SSRC_GI: GI depends on MAX_FRAMES_IN_FLIGHT == 2, got currentFrame " +
                                std::to_string(currentFrame));
    return *luminanceReadbackBuffers[currentFrame];
}

// =============================================================================================
// GIResources: resize and memory accounting
// =============================================================================================
void GIResources::recreate(VkExtent2D newExtent)
{
    // The old images, buffers and both descriptor sets may still be used by frames in flight.
    vkDeviceWaitIdle(device.getDevice());

    computeSizes(newExtent);

    // The pass output (radiance, or debug while a debug view is on) is the input of the next pass,
    // which detects a replaced image by comparing its view and sampler handles
    // (PassBase::inputSlotChanged). createTextures() frees an old image before it creates the new
    // one, so a driver could hand out the freed handle values again and the downstream pass would
    // keep a descriptor of a destroyed view. The two output candidates are therefore kept alive
    // until their replacements exist (2 screen textures of 8 bytes per pixel at most).
    std::vector<std::unique_ptr<ImageResource>> retiredOutputs;
    for (GITex id : {GITex::RADIANCE, GITex::DEBUG_TEXTURE})
    {
        std::unique_ptr<ImageResource> &slot = textures[static_cast<uint32_t>(id)][0];
        const VkExtent2D e = textureExtent(id);
        if (slot && (slot->getExtent().width != e.width || slot->getExtent().height != e.height ||
                     slot->getMipLevels() != textureMipLevels(id)))
            retiredOutputs.push_back(std::move(slot));
    }

    std::vector<ImageResource *> newImages;
    std::vector<StorageBufferResource *> newBuffers;
    createTextures(newImages);
    retiredOutputs.clear();
    createBuffers(newBuffers);
    createLuminanceReadbackBuffers();
    initializeNewResources(newImages, newBuffers);
    writeDescriptors();
    updateMemoryReport();
}

namespace
{
constexpr double kBytesPerMiB = 1024.0 * 1024.0;
constexpr double kBytesPerMB = 1000.0 * 1000.0;

double toMiB(double bytes)
{
    return bytes / kBytesPerMiB;
}

double toMB(double bytes)
{
    return bytes / kBytesPerMB;
}

// "SSRC_GI:   <indent><label, padded>   12.34 MiB    12.94 MB"
std::string memoryLine(const char *label, int indent, double bytes)
{
    constexpr int kLabelColumn = 52;
    char line[256];
    std::snprintf(line, sizeof(line), "SSRC_GI:   %*s%-*s %9.2f MiB %9.2f MB", indent, "", kLabelColumn - indent, label,
                  toMiB(bytes), toMB(bytes));
    return line;
}

std::string allocationSuffix(uint32_t count)
{
    return "  (" + std::to_string(count) + (count == 1 ? " allocation)" : " allocations)");
}
} // namespace

void GIResources::updateMemoryReport()
{
    latestMemoryReport = queryMemoryReport();
    logMemoryReport();
}

GIMemoryReport GIResources::queryMemoryReport() const
{
    VkDevice dev = device.getDevice();
    GIMemoryReport report;
    report.extent = sizes.extent;
    report.budgetApplies = sizes.extent.width == kGIMemoryBudgetWidth && sizes.extent.height == kGIMemoryBudgetHeight &&
                           config.hasDefaultResourceLimits();

    auto add = [&report](GIMemoryGroup group, const VkMemoryRequirements &requirements, VkDeviceSize requestedBytes) {
        const uint32_t g = static_cast<uint32_t>(group);
        report.groupBytes[g] += requirements.size;
        report.groupRequestedBytes[g] += requestedBytes;
        report.groupAllocations[g] += 1;
        report.totalBytes += requirements.size;
        report.totalRequestedBytes += requestedBytes;
        report.allocationCount += 1;
    };

    VkMemoryRequirements requirements{};
    for (uint32_t t = 0; t < kGITexCount; ++t)
    {
        const GIMemoryGroup group = giTexMemoryGroup(static_cast<GITex>(t));
        for (const std::unique_ptr<ImageResource> &img : textures[t])
        {
            if (!img)
                continue;
            vkGetImageMemoryRequirements(dev, img->getImage(), &requirements);
            add(group, requirements, imageBytes(img->getExtent(), img->getMipLevels(), img->getFormat()));
        }
    }
    for (uint32_t b = 0; b < kGIBufCount; ++b)
    {
        const GIMemoryGroup group = giBufMemoryGroup(static_cast<GIBuf>(b));
        for (const std::unique_ptr<StorageBufferResource> &buf : buffers[b])
        {
            if (!buf)
                continue;
            vkGetBufferMemoryRequirements(dev, buf->getBuffer(), &requirements);
            add(group, requirements, buf->getSize());
        }
    }
    // The MiscBuffers group also counts the UBOs and the readback buffers.
    for (const std::unique_ptr<UniformBufferResource> &ubo : uniformBuffers)
    {
        if (!ubo)
            continue;
        vkGetBufferMemoryRequirements(dev, ubo->getBuffer(), &requirements);
        add(GIMemoryGroup::MiscBuffers, requirements, sizeof(GIUniformBlock));
    }
    for (const std::unique_ptr<GIReadbackBuffer> &readback : luminanceReadbackBuffers)
    {
        if (!readback)
            continue;
        vkGetBufferMemoryRequirements(dev, readback->getBuffer(), &requirements);
        add(GIMemoryGroup::MiscBuffers, requirements, readback->getSize());
    }
    for (const std::unique_ptr<GIReadbackBuffer> &readback : readbackBuffers)
    {
        if (!readback)
            continue;
        vkGetBufferMemoryRequirements(dev, readback->getBuffer(), &requirements);
        add(GIMemoryGroup::MiscBuffers, requirements, readback->getSize());
    }
    return report;
}

VkDeviceSize GIResources::totalAllocatedBytes() const
{
    return queryMemoryReport().totalBytes;
}

void GIResources::logMemoryReport() const
{
    const GIMemoryReport &r = latestMemoryReport;
    const double total = static_cast<double>(r.totalBytes);
    const double budgeted = static_cast<double>(r.budgetedBytes());
    const double budget = static_cast<double>(kGIMemoryBudgetBytes);

    std::cout << "SSRC_GI: GI memory at " << r.extent.width << "x" << r.extent.height
              << " (VkMemoryRequirements::size, alignment included"
              << (kFullDebugBuffers ? "" : "; Release build, debug buffers are 1-element placeholders") << "):\n";
    for (uint32_t g = 0; g < static_cast<uint32_t>(kGIFirstBufferMemoryGroup); ++g)
        std::cout << memoryLine(giMemoryGroupName(static_cast<GIMemoryGroup>(g)), 0,
                                static_cast<double>(r.groupBytes[g]))
                  << allocationSuffix(r.groupAllocations[g]) << "\n";
    std::cout << memoryLine("Buffers (incl. debug)", 0, static_cast<double>(r.bufferBytes()))
              << allocationSuffix(r.bufferAllocations()) << "\n";
    for (uint32_t g = static_cast<uint32_t>(kGIFirstBufferMemoryGroup); g < kGIMemoryGroupCount; ++g)
        std::cout << memoryLine(giMemoryGroupName(static_cast<GIMemoryGroup>(g)), 2,
                                static_cast<double>(r.groupBytes[g]))
                  << allocationSuffix(r.groupAllocations[g]) << "\n";
    std::cout << memoryLine("Total", 0, total) << allocationSuffix(r.allocationCount) << "\n";
    std::cout << memoryLine("  of which alignment (vs element-based sizes)", 0,
                            total - static_cast<double>(r.totalRequestedBytes))
              << "\n";
    std::cout << memoryLine("Budgeted total (Total minus debug buffers)", 0, budgeted)
              << allocationSuffix(r.budgetedAllocations()) << "\n";

    if (r.budgetApplies)
    {
        std::cout << memoryLine("Memory budget (1280x720, default limits)", 0, budget)
                  << "  (compared with the budgeted total; debug buffers excluded)\n";
        if (!r.overBudget())
        {
            char share[64];
            std::snprintf(share, sizeof(share), "  (%.1f%% of the budget)", 100.0 * (budget - budgeted) / budget);
            std::cout << memoryLine("Margin", 0, budget - budgeted) << share << "\n";
        }
    }
    else
    {
        std::cout << "SSRC_GI:   Memory budget (420 MB, debug buffers excluded) not checked: it applies at "
                  << kGIMemoryBudgetWidth << "x" << kGIMemoryBudgetHeight
                  << " with the four resource limits at their defaults ("
                  << (config.hasDefaultResourceLimits() ? "limits are default" : "limits are not default") << ")\n";
    }
    std::cout << std::flush;

    if (r.overBudget())
    {
        char message[512];
        std::snprintf(message, sizeof(message),
                      "SSRC_GI: warning: GI memory excluding debug buffers %.2f MB (%.2f MiB) exceeds the memory "
                      "budget of %.0f MB at 1280x720 with default limits by %.2f MB (total including debug buffers "
                      "%.2f MB); a GI resource change took more than the budget margin",
                      toMB(budgeted), toMiB(budgeted), toMB(budget), toMB(budgeted - budget), toMB(total));
        std::cout << message << std::endl;
    }
}

void GIResources::drawBudgetUI() const
{
    const GIMemoryReport &r = latestMemoryReport;
    const double total = static_cast<double>(r.totalBytes);
    const double budgeted = static_cast<double>(r.budgetedBytes());
    const double budget = static_cast<double>(kGIMemoryBudgetBytes);

    ImGui::Text("GI memory at %ux%u: %.2f MiB (%.2f MB)", r.extent.width, r.extent.height, toMiB(total), toMB(total));

    const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingFixedFit;
    if (ImGui::BeginTable("##gi_memory_groups", 4, flags))
    {
        ImGui::TableSetupColumn("Group");
        ImGui::TableSetupColumn("MiB");
        ImGui::TableSetupColumn("MB");
        ImGui::TableSetupColumn("Allocs");
        ImGui::TableHeadersRow();
        auto row = [](const char *label, bool indent, double bytes, uint32_t allocations) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::Text("%s%s", indent ? "  " : "", label);
            ImGui::TableNextColumn();
            ImGui::Text("%.2f", toMiB(bytes));
            ImGui::TableNextColumn();
            ImGui::Text("%.2f", toMB(bytes));
            ImGui::TableNextColumn();
            ImGui::Text("%u", allocations);
        };
        for (uint32_t g = 0; g < static_cast<uint32_t>(kGIFirstBufferMemoryGroup); ++g)
            row(giMemoryGroupName(static_cast<GIMemoryGroup>(g)), false, static_cast<double>(r.groupBytes[g]),
                r.groupAllocations[g]);
        row("Buffers (incl. debug)", false, static_cast<double>(r.bufferBytes()), r.bufferAllocations());
        for (uint32_t g = static_cast<uint32_t>(kGIFirstBufferMemoryGroup); g < kGIMemoryGroupCount; ++g)
            row(giMemoryGroupName(static_cast<GIMemoryGroup>(g)), true, static_cast<double>(r.groupBytes[g]),
                r.groupAllocations[g]);
        row("Total", false, total, r.allocationCount);
        row("Budgeted (Total minus debug)", false, budgeted, r.budgetedAllocations());
        ImGui::EndTable();
    }
    ImGui::Text("Alignment vs element-based sizes: %.2f MiB", toMiB(total - static_cast<double>(r.totalRequestedBytes)));

    if (r.budgetApplies)
    {
        const bool over = r.overBudget();
        const float fraction = static_cast<float>(budgeted / budget);
        char overlay[64];
        std::snprintf(overlay, sizeof(overlay), "%.1f / %.0f MB (%.1f%%)", toMB(budgeted), toMB(budget),
                      100.0 * budgeted / budget);
        ImGui::TextUnformatted("Memory budget (excludes debug buffers):");
        if (over)
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, ImVec4(0.85f, 0.25f, 0.25f, 1.0f));
        ImGui::ProgressBar(std::min(fraction, 1.0f), ImVec2(-FLT_MIN, 0.0f), overlay);
        if (over)
        {
            ImGui::PopStyleColor();
            ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.4f, 1.0f), "Over the memory budget by %.2f MB (excl. debug buffers)",
                               toMB(budgeted - budget));
        }
        else
        {
            ImGui::Text("Budget margin: %.2f MiB (%.2f MB, excl. debug buffers)", toMiB(budget - budgeted),
                        toMB(budget - budgeted));
        }
    }
    else
    {
        ImGui::TextDisabled("Memory budget (420 MB, excl. debug buffers) applies at %ux%u with default limits only",
                            kGIMemoryBudgetWidth, kGIMemoryBudgetHeight);
    }
}
