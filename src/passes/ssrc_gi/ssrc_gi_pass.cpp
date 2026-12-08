#include "ssrc_gi_pass.h"

#include "camera.h"
#include "gbuffer.h"
#include "gi_cpu_ref.h"
#include "gi_panel.h"
#include "imgui.h"
#include "pass_params.h"
#include "ray_tracing_model.h"
#include "window.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

REGISTER_RENDER_PASS_CPP(SSRCGIPass, "ssrc_gi");

namespace
{
// Every params key except the stage switches, which come from kGIStageInfos.
constexpr const char *kKnownParams[] = {
    "max_num_rays",
    "max_num_probe_update_rays",
    "hash_grid_max_num_tiles",
    "max_num_probes",
    "sky_radiance",
    "secondary_vertex_radiance_clamp",
    "reflection_enabled",
    "reflection_max_roughness",
    "use_ssrt",
    "use_adaptive_probes",
    "fixed_rays_per_probe",
    "hash_grid_reset",
    "convergence_frames",
    "convergence_luminance_threshold",
    "offline_warmup_frames",
    "all_barriers_full",
    "debug_channel",
    "debug_hzb_mip",
    "debug_light_grid_cascade",
    "debug_visualize_probes",
    "debug_visualize_probe_update_rays",
};

// Recommended range of II_SecondaryVertexRadianceClamping; outside it loadParams only warns.
// Also the range of its panel slider (Stage 2).
constexpr float kSecondaryVertexRadianceClampSourceMin = kGISecondaryVertexRadianceClampRange.min;
constexpr float kSecondaryVertexRadianceClampSourceMax = kGISecondaryVertexRadianceClampRange.max;

// Counter names for the statistics panel, in GICounter order.
constexpr const char *kGICounterNames[] = {
#define GI_X(name) #name,
    GI_COUNTER_LIST(GI_X)
#undef GI_X
};
static_assert(sizeof(kGICounterNames) / sizeof(kGICounterNames[0]) == GI_COUNTER_ENUM_COUNT,
              "one name per GICounter");

bool isKnownParam(const std::string &key)
{
    if (std::find(std::begin(kKnownParams), std::end(kKnownParams), key) != std::end(kKnownParams))
        return true;
    for (const GIStageInfo &stage : kGIStageInfos)
    {
        if (key == stage.paramKey)
            return true;
    }
    return false;
}

std::string formatNumber(double v)
{
    std::ostringstream os;
    os << v;
    return os.str();
}

// ---------------------------------------------------------------------------------------------
// Validation of the JSON params
// ---------------------------------------------------------------------------------------------
[[noreturn]] void throwInvalid(const char *key, const std::string &requirement, const std::string &actual)
{
    throw std::runtime_error(std::string("SSRC_GI: param '") + key + "' must be " + requirement + ", got " + actual);
}

void requireNonZero(const char *key, uint32_t value)
{
    if (value == 0)
        throwInvalid(key, "> 0 (a zero capacity degenerates the indirect arguments and the scan)", "0");
}

// max_num_probe_update_rays <= ray queue capacity max(max_num_rays, W x H). Depends on the
// extent, so loadParams checks it for the initial extent and validateResolutionLimits for a resize.
void requireProbeUpdateRaysFitRayQueue(const GIConfig &c, VkExtent2D extent)
{
    const uint64_t pixels = uint64_t(extent.width) * extent.height;
    const uint64_t rayQueueCapacity = std::max<uint64_t>(c.maxNumRays, pixels);
    if (c.maxNumProbeUpdateRays > rayQueueCapacity)
        throwInvalid("max_num_probe_update_rays",
                     "<= the ray queue capacity max(max_num_rays, W x H) = max(" + std::to_string(c.maxNumRays) +
                         ", " + std::to_string(extent.width) + " x " + std::to_string(extent.height) + ") = " +
                         std::to_string(rayQueueCapacity),
                     std::to_string(c.maxNumProbeUpdateRays));
}

// ceil(C * 2048) and UB.HashGrids_MaxSamplesPerCellPerFrame = floor((2^32 - 1) / ceil(C * 2048))
// (HashGrids radiance quantization) come from gi_cpu_ref.h
// (giHashGridsQuantizedRadianceClamp, giHashGridsMaxSamplesPerCellPerFrame), which
// GISelfTestQuant checks against the GPU accumulation.

// ---------------------------------------------------------------------------------------------
// GIUniformBlock fields that are neither ssrc_gi params, nor panel tunables (GITunables,
// writeTunables), nor derived per frame: fixed GI-1.0 default values (the default-quality
// settings). Fields set elsewhere in writeUniforms are not touched here.
// ---------------------------------------------------------------------------------------------
constexpr float kSourceHashGridsCascadeRadius = 4.0f; // hash grid cascade radius (world units)

void writeSourceDefaults(GIUniformBlock &ub)
{
    ub.opaqueThreshold = 0.6f;
    ub.ssrtMaxTraceDistance = 5.0f;
    ub.ssrtRelativeTexelThickness = 0.002f;
    ub.debugLightPosition = glm::vec3(0.0f);
    ub.ssrtMaxNumIterations = 50;

    // Light grid. LightGrid_GridCascadeMin/Max and LightGrid_GridSize follow the camera every
    // frame: writeUniforms computes them with giComputeLightGridCascades. The two
    // minimum weights are GITunables.
    ub.lightGridGridResolution = kGILightGridSize;
    ub.lightGridGridResolution2 = kGILightGridSize * kGILightGridSize;
    ub.lightGridGridResolution3 = kGILightGridSize * kGILightGridSize * kGILightGridSize;
    ub.lightGridNumGridCascades = kGILightGridNumCascades;
    ub.lightGridMaxNumEntries = kGILightGridMaxNumEntries;

    // Direct illumination: every DI_* field is a GITunables field.
    // Indirect illumination (II_SecondaryVertexRadianceClamping is a param, the II denoiser
    // fields and II_SecondaryVertexNormalOffset are GITunables).
    ub.iiEnvironmentOnly = 0;

    // Reflections: Reflection_MaxRoughness and NoReflection come from the params, the filter
    // radius, the sample roughness and the denoiser fields are GITunables.

    // Screen probes (counts, seeds, SSRC_ResetCache, SSRC_BaseUpdateRayWaves and
    // SSRC_NoAdaptiveProbes are set per frame / from the params; SSRC_ProbeFiltering,
    // SSRC_NoImportanceSampling, SSRC_ProbeTemporalBlendFactor and ProbeNormalWeightFactor are
    // GITunables).
    ub.ssrcFixedProbeUpdateRaySampleSeed = 0;

    // Hash grids (HashGrids_MaxNumTiles is a param, HashGrids_Center the camera position; the
    // cell size, tile lifespan and sample counts are GITunables).
    ub.hashGridsInvCascadeRadius = 1.0f / kSourceHashGridsCascadeRadius;
    ub.hashGridsNumBuckets = kGIHashGridNumBuckets;
    ub.hashGridsNumInterleavedEntriesPerBucket = kGIHashGridSlotsPerBucket;
    ub.hashGridsMaxNumEntriesSearchedPerBucket = 8;
    static_assert(8 <= HASHGRIDS_MAX_NUM_ENTRIES_SEARCHED_PER_BUCKET,
                  "HashGrids_MaxNumEntriesSearchedPerBucket must not exceed the shader limit");

    // G-buffer and composition (DepthFilterRadius, UseReconstructedNormals and
    // NoDirectDiffuseIllumination are GITunables). OriginalNormalWeight is read only by the
    // ReconstructNormals branch without reconstructed normals, which GI never records
    // (ReconstructNormals runs only with them), so it is not tunable.
    ub.originalNormalWeight = 6.0f;
    ub.noIndirectDiffuseIllumination = 0;
    ub.ssrtRayContinuationBackwardBiasFactor = 8e-3f;

    // Debug switches (DebugMode is the debug_channel param, Debug_CursorPixelCoords the mouse).
    ub.debugVisualizeLightGridCascade = 0;
    ub.debugSsrcVisualizeProbeUpdateRays = 0;
    ub.debugSsrcVisualizeProbes = 0;
}

// GITunables (gi_config.h; tuned in the Stage panels) -> the block, with the fields derived from
// them (DI_InvFilterGaussianRadius{2}, Reflection_InvFilterRadius{2}). Called by writeUniforms
// right after writeSourceDefaults.
void writeTunables(GIUniformBlock &ub, const GITunables &t)
{
    // Stage 0
    ub.depthFilterRadius = t.depthFilterRadius;
    ub.useReconstructedNormals = t.useReconstructedNormals ? 1u : 0u;

    // Stage 1
    ub.diOcclusionThresholdMinFactor = t.diOcclusionThresholdMinFactor;
    ub.diOcclusionThresholdMaxFactor = t.diOcclusionThresholdMaxFactor;
    ub.diFilterGaussianRadius = t.diFilterGaussianRadius;
    ub.diInvFilterGaussianRadius2 = 1.0f / (t.diFilterGaussianRadius * t.diFilterGaussianRadius);
    ub.diInvFilterGaussianRadius = 1.0f / t.diFilterGaussianRadius;
    ub.diNoSpatialDenoising = t.diNoSpatialDenoising ? 1u : 0u;
    ub.lightGridMinLightContributionForInjection = t.lightGridMinLightContributionForInjection;
    ub.lightGridMinResampleWeightForDirectIllumiation = t.lightGridMinResampleWeightForDirectIllumination;

    // Stage 2
    ub.hashGridsCellSize = t.hashGridsCellSize;
    ub.hashGridsTileLifespan = t.hashGridsTileLifespan;
    ub.hashGridsTargetSampleCount = t.hashGridsTargetSampleCount;
    ub.hashGridsMaxNumSamples = t.hashGridsMaxNumSamples;

    // Stage 3
    ub.ssrcProbeFiltering = t.ssrcProbeFiltering ? 1u : 0u;
    ub.ssrcNoImportanceSampling = t.ssrcNoImportanceSampling ? 1u : 0u;
    ub.ssrcProbeTemporalBlendFactor = t.ssrcProbeTemporalBlendFactor;
    ub.iiSecondaryVertexNormalOffset = t.iiSecondaryVertexNormalOffset;

    // Stage 4
    ub.probeNormalWeightFactor = t.probeNormalWeightFactor;

    // Stage 5
    ub.reflectionMaxSampleRoughness = t.reflectionMaxSampleRoughness;
    ub.reflectionFilterRadius = t.reflectionFilterRadius;
    ub.reflectionInvFilterRadius2 = 1.0f / (t.reflectionFilterRadius * t.reflectionFilterRadius);
    ub.reflectionInvFilterRadius = 1.0f / t.reflectionFilterRadius;
    ub.denoiserReflectionMaxSampleCount = t.denoiserReflectionMaxSampleCount;
    ub.fallbackReflectionNoTemporalDenoising = t.fallbackReflectionNoTemporalDenoising ? 1u : 0u;
    ub.fallbackReflectionDenoiserTargetNumSamples = t.fallbackReflectionDenoiserTargetNumSamples;

    // Stage 6
    ub.diNoTemporalDenoising = t.diNoTemporalDenoising ? 1u : 0u;
    ub.diDenoiserTargetNumSamples = t.diDenoiserTargetNumSamples;
    ub.iiNoTemporalDenoising = t.iiNoTemporalDenoising ? 1u : 0u;
    ub.iiDenoiserTargetNumSamples = t.iiDenoiserTargetNumSamples;
    ub.diDenoiserDepthThreshold = t.diDenoiserDepthThreshold;
    ub.noDirectDiffuseIllumination = t.noDirectDiffuseIllumination ? 1u : 0u;
}

// ---------------------------------------------------------------------------------------------
// Initialization checks: naming helpers and tables
// ---------------------------------------------------------------------------------------------
std::string hex(uint32_t v)
{
    char s[16];
    std::snprintf(s, sizeof(s), "0x%x", v);
    return s;
}

std::string join(const std::vector<std::string> &items, const char *separator)
{
    std::string out;
    for (const std::string &item : items)
        out += (out.empty() ? "" : separator) + item;
    return out;
}

std::string extentString(VkExtent2D e)
{
    return std::to_string(e.width) + "x" + std::to_string(e.height);
}

[[noreturn]] void throwCheckFailed(const char *check, const std::string &details)
{
    throw std::runtime_error(std::string("SSRC_GI: ") + check + ": " + details);
}

// Subgroup operations check: the GroupNonUniform* capabilities the GI kernels use (GroupNonUniform, Vote,
// Arithmetic, Ballot, Shuffle).
struct GISubgroupOperation
{
    VkSubgroupFeatureFlagBits bit;
    const char *name;
};
constexpr GISubgroupOperation kGIRequiredSubgroupOperations[] = {
    {VK_SUBGROUP_FEATURE_BASIC_BIT, "VK_SUBGROUP_FEATURE_BASIC_BIT"},
    {VK_SUBGROUP_FEATURE_VOTE_BIT, "VK_SUBGROUP_FEATURE_VOTE_BIT"},
    {VK_SUBGROUP_FEATURE_ARITHMETIC_BIT, "VK_SUBGROUP_FEATURE_ARITHMETIC_BIT"},
    {VK_SUBGROUP_FEATURE_BALLOT_BIT, "VK_SUBGROUP_FEATURE_BALLOT_BIT"},
    {VK_SUBGROUP_FEATURE_SHUFFLE_BIT, "VK_SUBGROUP_FEATURE_SHUFFLE_BIT"},
};

std::string formatName(VkFormat format)
{
    switch (format)
    {
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return "VK_FORMAT_R32G32B32A32_SFLOAT";
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return "VK_FORMAT_R16G16B16A16_SFLOAT";
    case VK_FORMAT_R32_SFLOAT:
        return "VK_FORMAT_R32_SFLOAT";
    case VK_FORMAT_R8G8B8A8_UNORM:
        return "VK_FORMAT_R8G8B8A8_UNORM";
    case VK_FORMAT_R32_UINT:
        return "VK_FORMAT_R32_UINT";
    case VK_FORMAT_R16G16_SFLOAT:
        return "VK_FORMAT_R16G16_SFLOAT";
    case VK_FORMAT_R8G8_UNORM:
        return "VK_FORMAT_R8G8_UNORM";
    case VK_FORMAT_R16_UINT:
        return "VK_FORMAT_R16_UINT";
    default:
        return "VkFormat " + std::to_string(format);
    }
}

// Image format check: format features GI needs, with the reason reported when one is missing.
struct GIFormatFeature
{
    VkFormatFeatureFlagBits bit;
    const char *name;
    const char *reason;
};
constexpr GIFormatFeature kGIFormatFeatures[] = {
    {VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT, "STORAGE_IMAGE_BIT",
     "GI images are created with STORAGE usage and bound as storage images"},
    {VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT, "SAMPLED_IMAGE_BIT",
     "GI images are created with SAMPLED usage and bound as sampled images"},
    {VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT, "STORAGE_IMAGE_ATOMIC_BIT",
     "image atomics on r32ui storage images"},
    {VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT, "SAMPLED_IMAGE_FILTER_LINEAR_BIT",
     "sampled image bindings share the set with g_LinearClampSampler"},
    {VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT, "COLOR_ATTACHMENT_BIT",
     "`debug` is the color attachment of the probe update ray line draw"},
};

// Descriptor count check: descriptor categories as the Vulkan limits count them. Every GI binding has
// descriptorCount 1 (GIResources / Pipeline create the layout that way) and only the COMPUTE
// stage, and GI pipelines use this one set, so per-stage and per-set counts are the same.
struct GIDescriptorCategory
{
    const char *name;
    std::vector<VkDescriptorType> types;
    uint32_t perStageLimit;
    const char *perStageLimitName;
    uint32_t perSetLimit; // ignored when perSetLimitName is null
    const char *perSetLimitName;
};

// Workgroup check: workgroup shapes of the GI kernels (thread group classes of gi_kernels.h).
// Every GI pipeline is created with requiredSubgroupSize = WAVE_SIZE, so each
// shape must also fit maxComputeWorkgroupSubgroups x WAVE_SIZE invocations.
struct GIWorkgroupShape
{
    const char *name;
    uint32_t x;
    uint32_t y;
};
constexpr GIWorkgroupShape kGIWorkgroupShapes[] = {
    {"W (32 x 1, full subgroups)", WAVE_SIZE, 1},
    {"flattened 1D 64 x 1 (full subgroups)", 64, 1},
    {"flattened 1D 256 x 1 (full subgroups)", 256, 1},
    {"T x T (16 x 16)", TILE_SIZE, TILE_SIZE},
    {"S x S (8 x 8)", SMALL_TILE_SIZE, SMALL_TILE_SIZE},
    {"GIScanSum (GI_SCAN_THREADS x 1, single workgroup, full subgroups)", GI_SCAN_THREADS, 1},
};

// Workgroup check: the largest number of workgroups a GI dispatch can request, by what drives it.
struct GIDispatchBound
{
    std::string driver;  // param name (or resolution) and how the group count follows from it
    uint64_t groupsX;
    uint64_t groupsY;    // 1 for 1D dispatches
    const char *kernels; // dispatches bounded by this entry
    std::string remedy;
};
} // namespace

// =============================================================================================
// Construction and initialization
// =============================================================================================
SSRCGIPass::SSRCGIPass(Device &_d, SwapChain &_sc, const json &params)
    : PassBase(_d, _sc), barriers(_d, config)
{
    loadParams(params);
}

SSRCGIPass::~SSRCGIPass()
{
    // Modules own pipelines built on GIResources and reference the shared ones; release them
    // before anything else.
    gbufferStage = nullptr;
    hashGridStage = nullptr;
    probeStage = nullptr;
    stabilityMonitor.reset();
    debugModule.reset();
    for (std::unique_ptr<GIStageBase> &stage : stages)
        stage.reset();
    compactRayTracesPipeline.reset();
    scanSumPipeline.reset();
    generateDispatchIndirectPipeline.reset();
    clearCountersPipeline.reset();
    if (descriptorBindLayout != VK_NULL_HANDLE)
        vkDestroyPipelineLayout(device.getDevice(), descriptorBindLayout, nullptr);
}

void SSRCGIPass::loadParams(const json &params)
{
    // main.cpp passes json::object() when "params" is missing; null is accepted too.
    if (!params.is_null() && !params.is_object())
        throw std::runtime_error("SSRC_GI: params must be a JSON object, got " + describeJson(params));

    if (params.is_object())
    {
        std::string unknown;
        for (auto it = params.begin(); it != params.end(); ++it)
        {
            if (!isKnownParam(it.key()))
                unknown += (unknown.empty() ? "" : ", ") + it.key();
        }
        if (!unknown.empty())
            std::cout << "SSRC_GI: warning: ignoring unknown params: " << unknown << std::endl;
    }

    const PassParams p("SSRC_GI", params);
    GIConfig c; // defaults for every missing field
    c.maxNumRays = p.readUint("max_num_rays", c.maxNumRays);
    c.maxNumProbeUpdateRays = p.readUint("max_num_probe_update_rays", c.maxNumProbeUpdateRays);
    c.hashGridMaxNumTiles = p.readUint("hash_grid_max_num_tiles", c.hashGridMaxNumTiles);
    c.maxNumProbes = p.readUint("max_num_probes", c.maxNumProbes);
    c.skyRadiance = p.readVec3("sky_radiance", c.skyRadiance);
    c.secondaryVertexRadianceClamp = p.readFloat("secondary_vertex_radiance_clamp", c.secondaryVertexRadianceClamp);
    c.reflectionEnabled = p.readBool("reflection_enabled", c.reflectionEnabled);
    c.reflectionMaxRoughness = p.readFloat("reflection_max_roughness", c.reflectionMaxRoughness);
    c.useSsrt = p.readBool("use_ssrt", c.useSsrt);
    c.useAdaptiveProbes = p.readBool("use_adaptive_probes", c.useAdaptiveProbes);
    c.fixedRaysPerProbe = p.readUint("fixed_rays_per_probe", c.fixedRaysPerProbe);
    c.hashGridReset = p.readBool("hash_grid_reset", c.hashGridReset);
    c.convergenceFrames = p.readUint("convergence_frames", c.convergenceFrames);
    c.convergenceLuminanceThreshold =
        p.readFloat("convergence_luminance_threshold", c.convergenceLuminanceThreshold);
    c.offlineWarmupFrames = p.readUint("offline_warmup_frames", c.offlineWarmupFrames);
    c.allBarriersFull = p.readBool("all_barriers_full", c.allBarriersFull);
    for (uint32_t i = 0; i < kGIStageCount; ++i)
        c.stageEnabled[i] = p.readBool(kGIStageInfos[i].paramKey, c.stageEnabled[i]);

    const std::string channelName = p.readString("debug_channel", giDebugChannelName(c.debugChannel));
    {
        const auto *begin = std::begin(kGIDebugChannelNames);
        const auto *end = std::end(kGIDebugChannelNames);
        const auto *it = std::find_if(begin, end, [&](const char *name) { return channelName == name; });
        if (it == end)
        {
            std::string valid;
            for (const char *name : kGIDebugChannelNames)
                valid += (valid.empty() ? "" : ", ") + std::string(name);
            throwInvalid("debug_channel", "one of: " + valid, "\"" + channelName + "\"");
        }
        c.debugChannel = static_cast<GIDebugChannel>(it - begin);
    }
    // Near HZB level shown by "near_hzb": the mip count follows the extent GI is created with
    // (the swapchain extent, as for max_num_probe_update_rays below). GIDebugModule clamps it
    // again if a resize shrinks the chain.
    c.debugHzbMip = p.readUint("debug_hzb_mip", c.debugHzbMip);
    {
        const VkExtent2D extent = swapChain.getExtent();
        const uint32_t mips = giNearHZBMipLevels(extent.width, extent.height);
        if (c.debugHzbMip >= mips)
            throwInvalid("debug_hzb_mip",
                         "a near HZB mip level in [0, " + std::to_string(mips - 1) + "] (" + std::to_string(mips) +
                             " levels at " + extentString(extent) + ")",
                         std::to_string(c.debugHzbMip));
    }
    // Cascade tested by "light_grid_cascade": one of the kGILightGridNumCascades
    // cascades UB.LightGrid_NumGridCascades always holds.
    c.debugLightGridCascade = p.readUint("debug_light_grid_cascade", c.debugLightGridCascade);
    if (c.debugLightGridCascade >= kGILightGridNumCascades)
        throwInvalid("debug_light_grid_cascade",
                     "a light grid cascade in [0, " + std::to_string(kGILightGridNumCascades - 1) + "] (0 is the "
                     "finest)",
                     std::to_string(c.debugLightGridCascade));
    // Probe overlays, drawn into `debug` over the debug_channel image or a copy
    // of radiance.
    c.debugVisualizeProbes = p.readBool("debug_visualize_probes", c.debugVisualizeProbes);
    c.debugVisualizeProbeUpdateRays =
        p.readBool("debug_visualize_probe_update_rays", c.debugVisualizeProbeUpdateRays);

    // ---- Validation (any violation is fatal) ----
    requireNonZero("max_num_rays", c.maxNumRays);
    requireNonZero("max_num_probe_update_rays", c.maxNumProbeUpdateRays);
    requireNonZero("hash_grid_max_num_tiles", c.hashGridMaxNumTiles);
    requireNonZero("max_num_probes", c.maxNumProbes);

    // Probe update rays are allocated in whole waves and traced through the generic ray queue,
    // whose capacity is max(max_num_rays, W x H). W x H is the swapchain
    // extent GI is created with; validateResolutionLimits re-checks it for a resize.
    if (c.maxNumProbeUpdateRays % WAVE_SIZE != 0)
        throwInvalid("max_num_probe_update_rays", "a multiple of " + std::to_string(WAVE_SIZE),
                     std::to_string(c.maxNumProbeUpdateRays));
    requireProbeUpdateRaysFitRayQueue(c, swapChain.getExtent());

    // Every wave of update rays must belong to one probe (Wave intrinsics section).
    if (c.fixedRaysPerProbe % WAVE_SIZE != 0 || c.fixedRaysPerProbe < WAVE_SIZE ||
        c.fixedRaysPerProbe > SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE)
        throwInvalid("fixed_rays_per_probe",
                     "a multiple of " + std::to_string(WAVE_SIZE) + " in [" + std::to_string(WAVE_SIZE) + ", " +
                         std::to_string(SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE) + "]",
                     std::to_string(c.fixedRaysPerProbe));

    if (!(std::isfinite(c.reflectionMaxRoughness) && c.reflectionMaxRoughness >= 0.0f &&
          c.reflectionMaxRoughness <= 1.0f))
        throwInvalid("reflection_max_roughness", "in [0, 1]", formatNumber(c.reflectionMaxRoughness));

    // Negative or non-finite sky radiance would spread through the miss path into every cache.
    for (int i = 0; i < 3; ++i)
    {
        if (!(std::isfinite(c.skyRadiance[i]) && c.skyRadiance[i] >= 0.0f))
            throwInvalid("sky_radiance", "3 finite components >= 0",
                         "[" + formatNumber(c.skyRadiance.x) + ", " + formatNumber(c.skyRadiance.y) + ", " +
                             formatNumber(c.skyRadiance.z) + "]");
    }

    // HashGrids_MaxSamplesPerCellPerFrame = floor((2^32 - 1) / ceil(C * 2048)) must be >= 1.
    {
        const float clamp = c.secondaryVertexRadianceClamp;
        if (!(std::isfinite(clamp) && clamp > 0.0f))
            throwInvalid("secondary_vertex_radiance_clamp", "finite and > 0", formatNumber(clamp));
        if (giHashGridsQuantizedRadianceClamp(clamp) > 4294967295.0)
            throwInvalid("secondary_vertex_radiance_clamp",
                         "small enough that ceil(C x 2048) <= 2^32 - 1 (C <= " +
                             formatNumber(4294967295.0 / HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER) + ")",
                         formatNumber(clamp));
        if (clamp < kSecondaryVertexRadianceClampSourceMin || clamp > kSecondaryVertexRadianceClampSourceMax)
            std::cout << "SSRC_GI: warning: secondary_vertex_radiance_clamp = " << formatNumber(clamp)
                      << " is outside the recommended range [" << kSecondaryVertexRadianceClampSourceMin << ", "
                      << kSecondaryVertexRadianceClampSourceMax << "]" << std::endl;
    }

    if (c.convergenceFrames < 1)
        throwInvalid("convergence_frames", ">= 1", std::to_string(c.convergenceFrames));
    // The monitor's relative change |L1 - L0| / max(|L1|, |L0|) is <= 1 for non-negative means,
    // so a threshold >= 1 would accept every frame (GIStabilityMonitor).
    if (!giIsValidConvergenceLuminanceThreshold(c.convergenceLuminanceThreshold))
        throwInvalid("convergence_luminance_threshold", "finite and in (0, 1)",
                     formatNumber(c.convergenceLuminanceThreshold));

    config = c;
}

// =============================================================================================
// Initialization checks
// =============================================================================================
void SSRCGIPass::checkDeviceCapabilities() const
{
    // ---- Dependency injection ----
    {
        std::vector<std::string> missing;
        if (scene == nullptr)
            missing.push_back("scene (RayTracingModel, setScene)");
        if (camera == nullptr)
            missing.push_back("camera (Camera, setCamera)");
        // GBufferPrimaryRays writes it for bilateral / taa; bound in the GI set.
        if (gbuffer == nullptr)
            missing.push_back("shared G-buffer (GBuffer, setGBuffer)");
        if (!missing.empty())
            throwCheckFailed("dependency injection",
                             "missing " + join(missing, ", ") + "; they must be injected before init()");
    }

    // ---- Ray query and acceleration structures ----
    // Device enables exactly the extensions in deviceExtensions (device.h) and requests rayQuery
    // and accelerationStructure unconditionally (createLogicalDevice), so with the extensions
    // listed a feature is enabled if and only if the physical device supports it.
    {
        std::vector<std::string> missing;
        for (const char *extension : {VK_KHR_RAY_QUERY_EXTENSION_NAME, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME})
        {
            const bool listed = std::any_of(deviceExtensions.begin(), deviceExtensions.end(),
                                            [&](const char *e) { return std::strcmp(e, extension) == 0; });
            if (!listed)
                missing.push_back(std::string("device extension ") + extension + " is not enabled");
        }
        if (!missing.empty())
            throwCheckFailed("ray tracing", join(missing, "; ") + " (GI traces every ray with RayQuery)");

        VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeatures{};
        asFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeatures{};
        rayQueryFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        rayQueryFeatures.pNext = &asFeatures;
        VkPhysicalDeviceFeatures2 features2{};
        features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features2.pNext = &rayQueryFeatures;
        vkGetPhysicalDeviceFeatures2(device.getPhysicalDevice(), &features2);
        if (rayQueryFeatures.rayQuery != VK_TRUE)
            missing.push_back("feature rayQuery = 0, required 1");
        if (asFeatures.accelerationStructure != VK_TRUE)
            missing.push_back("feature accelerationStructure = 0, required 1");
        if (!missing.empty())
            throwCheckFailed("ray tracing", join(missing, "; ") + " (GI traces every ray with RayQuery)");
    }

    // ---- Subgroup size control ----
    // subgroupSize is deliberately not checked: it is only the width reported for shaders without
    // a required size, and Intel Arc GPUs compile those at 8, 16 or 32 lanes.
    const VkPhysicalDeviceSubgroupSizeControlProperties sizeControl = device.getSubgroupSizeControlProperties();
    {
        const VkPhysicalDeviceSubgroupSizeControlFeatures enabled = device.getSubgroupSizeControlFeatures();
        const bool rangeOk = sizeControl.minSubgroupSize <= WAVE_SIZE && WAVE_SIZE <= sizeControl.maxSubgroupSize;
        const bool stagesOk = (sizeControl.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
        const bool controlOk = enabled.subgroupSizeControl == VK_TRUE;
        const bool fullOk = enabled.computeFullSubgroups == VK_TRUE;
        if (!(rangeOk && stagesOk && controlOk && fullOk))
        {
            auto verdict = [](bool ok) { return ok ? std::string(" [ok]") : std::string(" [FAILED]"); };
            throwCheckFailed(
                "subgroup size control",
                "GI creates every compute pipeline with requiredSubgroupSize = " + std::to_string(WAVE_SIZE) +
                    ": minSubgroupSize = " + std::to_string(sizeControl.minSubgroupSize) +
                    ", maxSubgroupSize = " + std::to_string(sizeControl.maxSubgroupSize) + ", required range containing " +
                    std::to_string(WAVE_SIZE) + verdict(rangeOk) +
                    "; requiredSubgroupSizeStages = " + hex(sizeControl.requiredSubgroupSizeStages) +
                    ", required to contain VK_SHADER_STAGE_COMPUTE_BIT (" + hex(VK_SHADER_STAGE_COMPUTE_BIT) + ")" +
                    verdict(stagesOk) + "; subgroupSizeControl (enabled) = " + std::to_string(enabled.subgroupSizeControl) +
                    ", required 1" + verdict(controlOk) +
                    "; computeFullSubgroups (enabled) = " + std::to_string(enabled.computeFullSubgroups) + ", required 1" +
                    verdict(fullOk));
        }
    }

    // ---- Subgroup operations ----
    const VkPhysicalDeviceSubgroupProperties subgroup = device.getSubgroupProperties();
    {
        std::vector<std::string> missingOperations;
        for (const GISubgroupOperation &op : kGIRequiredSubgroupOperations)
        {
            if ((subgroup.supportedOperations & op.bit) == 0)
                missingOperations.push_back(op.name);
        }
        const bool stageOk = (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
        if (!stageOk || !missingOperations.empty())
            throwCheckFailed(
                "subgroup operations",
                "supportedStages = " + hex(subgroup.supportedStages) +
                    (stageOk ? std::string(" (contains COMPUTE)")
                             : std::string(", required to contain VK_SHADER_STAGE_COMPUTE_BIT [FAILED]")) +
                    "; supportedOperations = " + hex(subgroup.supportedOperations) +
                    (missingOperations.empty() ? std::string(" (complete)")
                                               : ", missing " + join(missingOperations, ", ")));
    }

    // ---- Descriptor counts ----
    const VkPhysicalDeviceProperties properties = device.getPhysicalDeviceProperties();
    const VkPhysicalDeviceLimits &limits = properties.limits;
    std::string descriptorSummary;
    {
        // The layout GIResources creates: GI segment + the scene's 9 compute bindings.
        const std::vector<DescriptorLayoutBinding> bindings =
            giMakeDescriptorBindings(scene->getDescriptorBindings(VK_SHADER_STAGE_COMPUTE_BIT, true));
        auto count = [&](const std::vector<VkDescriptorType> &types) {
            uint32_t n = 0;
            for (const DescriptorLayoutBinding &b : bindings)
            {
                if (std::find(types.begin(), types.end(), b.type) != types.end())
                    ++n;
            }
            return n;
        };
        const VkPhysicalDeviceAccelerationStructurePropertiesKHR as = device.getPhysicalDeviceASProperties();
        const GIDescriptorCategory categories[] = {
            {"samplers",
             {VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
             limits.maxPerStageDescriptorSamplers, "maxPerStageDescriptorSamplers",
             limits.maxDescriptorSetSamplers, "maxDescriptorSetSamplers"},
            {"uniform buffers",
             {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC},
             limits.maxPerStageDescriptorUniformBuffers, "maxPerStageDescriptorUniformBuffers",
             limits.maxDescriptorSetUniformBuffers, "maxDescriptorSetUniformBuffers"},
            {"storage buffers",
             {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC},
             limits.maxPerStageDescriptorStorageBuffers, "maxPerStageDescriptorStorageBuffers",
             limits.maxDescriptorSetStorageBuffers, "maxDescriptorSetStorageBuffers"},
            {"sampled images",
             {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
              VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER},
             limits.maxPerStageDescriptorSampledImages, "maxPerStageDescriptorSampledImages",
             limits.maxDescriptorSetSampledImages, "maxDescriptorSetSampledImages"},
            {"storage images",
             {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER},
             limits.maxPerStageDescriptorStorageImages, "maxPerStageDescriptorStorageImages",
             limits.maxDescriptorSetStorageImages, "maxDescriptorSetStorageImages"},
            {"acceleration structures",
             {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
             as.maxPerStageDescriptorAccelerationStructures, "maxPerStageDescriptorAccelerationStructures",
             as.maxDescriptorSetAccelerationStructures, "maxDescriptorSetAccelerationStructures"},
            // Everything but samplers and acceleration structures counts against maxPerStageResources.
            {"resources",
             {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
              VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT},
             limits.maxPerStageResources, "maxPerStageResources", 0, nullptr},
        };
        std::vector<std::string> over;
        std::vector<std::string> counts;
        for (const GIDescriptorCategory &c : categories)
        {
            const uint32_t n = count(c.types);
            counts.push_back(std::to_string(n) + " " + c.name);
            if (n > c.perStageLimit)
                over.push_back(std::string(c.name) + ": " + std::to_string(n) + " needed, " + c.perStageLimitName +
                               " = " + std::to_string(c.perStageLimit));
            if (c.perSetLimitName != nullptr && n > c.perSetLimit)
                over.push_back(std::string(c.name) + ": " + std::to_string(n) + " needed, " + c.perSetLimitName +
                               " = " + std::to_string(c.perSetLimit));
        }
        descriptorSummary = std::to_string(bindings.size()) + " bindings (" + join(counts, ", ") + ")";
        if (!over.empty())
            throwCheckFailed("descriptor counts",
                             "the unified GI descriptor set (" + std::to_string(bindings.size()) +
                                 " bindings of one descriptor each, COMPUTE stage) exceeds the device limits: " +
                                 join(over, "; "));
    }

    // ---- Image formats ----
    {
        if (!device.isShaderStorageImageExtendedFormatsEnabled())
            throwCheckFailed("image formats",
                             "shaderStorageImageExtendedFormats (enabled) = 0, required 1: GI storage images use "
                             "VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R8G8_UNORM and VK_FORMAT_R16_UINT");

        // Required optimal-tiling features per format:
        //   every GI texture format: what giTextureUsage needs (STORAGE / SAMPLED, and
        //   COLOR_ATTACHMENT for `debug`);
        //   storage image bindings: STORAGE_IMAGE, plus STORAGE_IMAGE_ATOMIC for r32ui (the only
        //   format GI uses image atomics on);
        //   sampled image bindings: SAMPLED_IMAGE and SAMPLED_IMAGE_FILTER_LINEAR. Which of them
        //   the kernels combine with g_LinearClampSampler may change with the kernels, so
        //   every sampled format is required to filter linearly (optional in the spec for
        //   R32_SFLOAT and R32G32B32A32_SFLOAT).
        std::vector<std::pair<VkFormat, VkFormatFeatureFlags>> required;
        auto require = [&](VkFormat format, VkFormatFeatureFlags features) {
            for (std::pair<VkFormat, VkFormatFeatureFlags> &r : required)
            {
                if (r.first == format)
                {
                    r.second |= features;
                    return;
                }
            }
            required.push_back({format, features});
        };
        for (uint32_t t = 0; t < kGITexCount; ++t)
        {
            const VkImageUsageFlags usage = giTextureUsage(static_cast<GITex>(t));
            VkFormatFeatureFlags usageFeatures = 0;
            if (usage & VK_IMAGE_USAGE_STORAGE_BIT)
                usageFeatures |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
            if (usage & VK_IMAGE_USAGE_SAMPLED_BIT)
                usageFeatures |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
            if (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
                usageFeatures |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
            require(kGITexInfos[t].format, usageFeatures);
        }
        for (uint32_t b = 0; b < GI_BINDING_GI_COUNT; ++b)
        {
            const GIBindingInfo &info = kGIBindingInfos[b];
            if (info.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                require(info.format, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
                                         (info.format == VK_FORMAT_R32_UINT ? VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT : 0));
            else if (info.type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
                require(info.format, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT);
        }

        std::vector<std::string> problems;
        for (const std::pair<VkFormat, VkFormatFeatureFlags> &r : required)
        {
            VkFormatProperties formatProperties{};
            vkGetPhysicalDeviceFormatProperties(device.getPhysicalDevice(), r.first, &formatProperties);
            const VkFormatFeatureFlags missing = r.second & ~formatProperties.optimalTilingFeatures;
            if (missing == 0)
                continue;
            std::vector<std::string> bits;
            for (const GIFormatFeature &feature : kGIFormatFeatures)
            {
                if (missing & feature.bit)
                    bits.push_back(std::string(feature.name) + " (" + feature.reason + ")");
            }
            problems.push_back(formatName(r.first) + " (optimalTilingFeatures = " +
                               hex(formatProperties.optimalTilingFeatures) + ") lacks " + join(bits, ", "));
        }
        if (!problems.empty())
            throwCheckFailed("image formats", join(problems, "; "));
    }

    std::cout << "SSRC_GI: device checks passed: subgroup sizes [" << sizeControl.minSubgroupSize << ", "
              << sizeControl.maxSubgroupSize << "] (pipelines force " << WAVE_SIZE << "), supportedOperations "
              << hex(subgroup.supportedOperations) << "; GI set " << descriptorSummary << std::endl;

    // ---- Resolution-dependent limits ----
    validateResolutionLimits(swapChain.getExtent());
}

void SSRCGIPass::validateResolutionLimits(VkExtent2D extent) const
{
    if (scene == nullptr)
        throw std::logic_error("SSRC_GI: validateResolutionLimits needs the scene (dependency injection)");

    // Param check that depends on W x H (JSON parameter validation; loadParams runs it for the
    // initial extent).
    requireProbeUpdateRaysFitRayQueue(config, extent);

    // The sizes GIResources would allocate at this extent.
    const GISizes sizes = GISizes::compute(extent, config, scene->getLightCount());
    const VkPhysicalDeviceProperties properties = device.getPhysicalDeviceProperties();
    const VkPhysicalDeviceLimits &limits = properties.limits;
    const std::string resolution = extentString(extent);
    const std::string limitsText = "max_num_rays = " + std::to_string(config.maxNumRays) +
                                   ", max_num_probe_update_rays = " + std::to_string(config.maxNumProbeUpdateRays) +
                                   ", hash_grid_max_num_tiles = " + std::to_string(config.hashGridMaxNumTiles) +
                                   ", max_num_probes = " + std::to_string(config.maxNumProbes);

    // ---- Buffer sizes ----
    // Every GI storage buffer is bound whole (VK_WHOLE_SIZE), so its size is the descriptor range.
    GIBuf largestBuffer = GIBuf::COUNTERS;
    VkDeviceSize largestBufferBytes = 0;
    {
        std::vector<std::string> over;
        for (uint32_t b = 0; b < kGIBufCount; ++b)
        {
            const GIBuf id = static_cast<GIBuf>(b);
            const VkDeviceSize bytes = sizes.bufferBytes(id, config);
            if (bytes > largestBufferBytes)
            {
                largestBuffer = id;
                largestBufferBytes = bytes;
            }
            if (bytes > limits.maxStorageBufferRange)
                over.push_back(std::string(kGIBufInfos[b].name) + " = " + std::to_string(bytes) +
                               " bytes > maxStorageBufferRange = " + std::to_string(limits.maxStorageBufferRange));
        }
        if (sizeof(GIUniformBlock) > limits.maxUniformBufferRange)
            over.push_back("GIUniformBlock = " + std::to_string(sizeof(GIUniformBlock)) +
                           " bytes > maxUniformBufferRange = " + std::to_string(limits.maxUniformBufferRange));
        if (!over.empty())
            throwCheckFailed("buffer sizes", "at " + resolution + " with " + limitsText + ": " + join(over, "; ") +
                                                     "; lower the limit that sizes the buffer");
    }

    // ---- Workgroup counts and sizes ----
    // GIGenerateDispatchIndirect clamps every counter to its capacity before computing the group
    // count, so the capacities below bound every direct and indirect dispatch.
    const uint32_t tilesX = giDivRoundUp(extent.width, TILE_SIZE);
    const uint32_t tilesY = giDivRoundUp(extent.height, TILE_SIZE);
    uint64_t mostGroups = 0;
    std::string mostGroupsDriver;
    {
        const uint64_t pixels = uint64_t(extent.width) * extent.height;
        const uint32_t hzbGroups = giDivRoundUp(sizes.nearHZBSize, TILE_SIZE);
        const std::vector<GIDispatchBound> bounds = {
            {"ray queue capacity max(max_num_rays = " + std::to_string(config.maxNumRays) + ", W x H = " + resolution +
                 " = " + std::to_string(pixels) + ") = " + std::to_string(sizes.rayQueueCapacity) + " rays at " +
                 std::to_string(WAVE_SIZE) + " per workgroup",
             giDivRoundUp(sizes.rayQueueCapacity, WAVE_SIZE), 1,
             "the ray queue kernels of Stages 1, 3 and 5 (TraceRaysInScreenSpace*, CompactRayTraces, Trace*Rays, "
             "Resolve*)",
             config.maxNumRays >= pixels ? "lower max_num_rays" : "lower the resolution"},
            {"max_num_probe_update_rays = " + std::to_string(config.maxNumProbeUpdateRays) + " at " +
                 std::to_string(WAVE_SIZE) + " per workgroup",
             giDivRoundUp(config.maxNumProbeUpdateRays, WAVE_SIZE), 1,
             "the probe update ray kernels (indirect slots PR_SSRT, PR_DEPTH, PR_SAMPLE_LIGHT, PR_RESOLVE_CELLS)",
             "lower max_num_probe_update_rays"},
            {"hash_grid_max_num_tiles = " + std::to_string(config.hashGridMaxNumTiles) + " at one workgroup per tile",
             config.hashGridMaxNumTiles, 1, "SSRC_FilterHashGrids (indirect slot HG_FILTER)",
             "lower hash_grid_max_num_tiles"},
            {"hash_grid_max_num_tiles = " + std::to_string(config.hashGridMaxNumTiles) + " at one thread per tile",
             giDivRoundUp(config.hashGridMaxNumTiles, WAVE_SIZE), 1,
             "SSRC_ResetHashGrids, SSRC_ReInsertHashGridTiles (indirect slot HG_REINSERT)",
             "lower hash_grid_max_num_tiles"},
            {"max_num_probes = " + std::to_string(config.maxNumProbes) + " at one workgroup per probe",
             config.maxNumProbes, 1,
             "the per-probe kernels (indirect slot PG: SSRC_ReprojectProbeHistory, SSRC_SampleProbeUpdateRays, "
             "SSRC_UpdateProbes, SSRC_FilterProbes, SSRC_PadProbeTextureEdges)",
             "lower max_num_probes"},
            {"max_num_probes = " + std::to_string(config.maxNumProbes) + " at one thread per probe",
             giDivRoundUp(config.maxNumProbes, WAVE_SIZE), 1,
             "SSRC_AllocateProbeUpdateRays (indirect slot PL)", "lower max_num_probes"},
            {"16 adaptive probe candidates per 16x16 tile of " + resolution + " (" + std::to_string(tilesX) + " x " +
                 std::to_string(tilesY) + " tiles) at " + std::to_string(WAVE_SIZE) + " per workgroup",
             giDivRoundUp(16u * tilesX * tilesY, WAVE_SIZE), 1,
             "SSRC_AllocateAdaptiveProbes layer 1 (direct; layer 0 has 4 candidates per tile)",
             "lower the resolution"},
            {"light count 1 (sky) + emissive triangles = " + std::to_string(sizes.lightCapacity) +
                 " at one thread per light",
             giDivRoundUp(sizes.lightCapacity, WAVE_SIZE), 1, "UpdateLightHeaders",
             "use a scene with fewer emissive triangles"},
            {"16x16 tiles of " + resolution, tilesX, tilesY,
             "the T x T kernels (GBufferPrimaryRays, SampleLightRays, SSRC_Integrate, ...) and GIMeanLuminance",
             "lower the resolution"},
            {"8x8 tiles of " + resolution, giDivRoundUp(extent.width, SMALL_TILE_SIZE),
             giDivRoundUp(extent.height, SMALL_TILE_SIZE), "the S x S kernels (FixupIndirectRadianceHoles)",
             "lower the resolution"},
            {"near HZB mip 0 of " + std::to_string(sizes.nearHZBSize) + " x " + std::to_string(sizes.nearHZBSize) +
                 " for " + resolution + " in 16x16 tiles",
             hzbGroups, hzbGroups, "GenerateNearHZB", "lower the resolution"},
        };

        std::vector<std::string> over;
        for (const GIDispatchBound &d : bounds)
        {
            if (d.groupsX > mostGroups)
            {
                mostGroups = d.groupsX;
                mostGroupsDriver = d.driver;
            }
            if (d.groupsX > limits.maxComputeWorkGroupCount[0])
                over.push_back(d.driver + " needs " + std::to_string(d.groupsX) + " workgroups in X for " + d.kernels +
                               ", maxComputeWorkGroupCount[0] = " + std::to_string(limits.maxComputeWorkGroupCount[0]) +
                               " (" + d.remedy + ")");
            if (d.groupsY > limits.maxComputeWorkGroupCount[1])
                over.push_back(d.driver + " needs " + std::to_string(d.groupsY) + " workgroups in Y for " + d.kernels +
                               ", maxComputeWorkGroupCount[1] = " + std::to_string(limits.maxComputeWorkGroupCount[1]) +
                               " (" + d.remedy + ")");
        }

        // Workgroup sizes; with requiredSubgroupSize = 32 a group may hold at most
        // maxComputeWorkgroupSubgroups subgroups.
        const uint64_t subgroupInvocationLimit =
            uint64_t(device.getSubgroupSizeControlProperties().maxComputeWorkgroupSubgroups) * WAVE_SIZE;
        for (const GIWorkgroupShape &s : kGIWorkgroupShapes)
        {
            const uint64_t invocations = uint64_t(s.x) * s.y;
            const std::string shape = std::string(s.name) + " workgroups: ";
            if (s.x > limits.maxComputeWorkGroupSize[0])
                over.push_back(shape + "X = " + std::to_string(s.x) + " > maxComputeWorkGroupSize[0] = " +
                               std::to_string(limits.maxComputeWorkGroupSize[0]));
            if (s.y > limits.maxComputeWorkGroupSize[1])
                over.push_back(shape + "Y = " + std::to_string(s.y) + " > maxComputeWorkGroupSize[1] = " +
                               std::to_string(limits.maxComputeWorkGroupSize[1]));
            if (invocations > limits.maxComputeWorkGroupInvocations)
                over.push_back(shape + std::to_string(invocations) + " invocations > maxComputeWorkGroupInvocations = " +
                               std::to_string(limits.maxComputeWorkGroupInvocations));
            if (invocations > subgroupInvocationLimit)
                over.push_back(shape + std::to_string(invocations) +
                               " invocations > maxComputeWorkgroupSubgroups x " + std::to_string(WAVE_SIZE) + " = " +
                               std::to_string(subgroupInvocationLimit));
        }
        if (!over.empty())
            throwCheckFailed("workgroup counts", "at " + resolution + ": " + join(over, "; "));
    }

    // ---- Near HZB mip count ----
    if (sizes.nearHZBMipLevels > GI_NEAR_HZB_MAX_MIPS)
        throwCheckFailed("near HZB",
                         resolution + " needs a near HZB of " + std::to_string(sizes.nearHZBSize) + " x " +
                             std::to_string(sizes.nearHZBSize) + " (max(ceilPow2(W), ceilPow2(H)) / 2) with " +
                             std::to_string(sizes.nearHZBMipLevels) +
                             " mip levels, the GI descriptor set has GI_NEAR_HZB_MAX_MIPS = " +
                             std::to_string(GI_NEAR_HZB_MAX_MIPS) + " (width and height up to 8192)");

    // ---- Uniform probes ----
    const uint64_t uniformProbes = uint64_t(tilesX) * tilesY;
    if (uniformProbes > config.maxNumProbes)
        throwCheckFailed("uniform probes",
                         resolution + " needs ceil(W/16) x ceil(H/16) = " + std::to_string(tilesX) + " x " +
                             std::to_string(tilesY) + " = " + std::to_string(uniformProbes) +
                             " uniform probes, max_num_probes = " + std::to_string(config.maxNumProbes) +
                             "; raise max_num_probes to at least " + std::to_string(uniformProbes));

    std::cout << "SSRC_GI: resolution checks passed at " << resolution << ": largest buffer " << giBufInfo(largestBuffer).name
              << " = " << largestBufferBytes << " bytes (maxStorageBufferRange " << limits.maxStorageBufferRange
              << "); most workgroups " << mostGroups << " (" << mostGroupsDriver << ") of maxComputeWorkGroupCount[0] "
              << limits.maxComputeWorkGroupCount[0] << "; GIScanSum " << GI_SCAN_THREADS
              << " threads (maxComputeWorkGroupInvocations " << limits.maxComputeWorkGroupInvocations << "); near HZB "
              << sizes.nearHZBMipLevels << " of " << GI_NEAR_HZB_MAX_MIPS << " mips; " << uniformProbes
              << " uniform probes of max_num_probes " << config.maxNumProbes << std::endl;
}

void SSRCGIPass::createDescriptorBindLayout()
{
    // Identically defined to the layout of every GI ComputePipeline (one set with the
    // GIResources bindings, one COMPUTE push constant range of sizeof(GIPushConstants) at 0), so
    // a set bound with it stays valid for all GI pipelines bound afterwards in the frame.
    const VkDescriptorSetLayout setLayout = resources->getLayout();
    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(GIPushConstants);

    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = 1;
    info.pSetLayouts = &setLayout;
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &pushRange;
    if (vkCreatePipelineLayout(device.getDevice(), &info, nullptr, &descriptorBindLayout) != VK_SUCCESS)
    {
        descriptorBindLayout = VK_NULL_HANDLE;
        throw std::runtime_error("SSRC_GI: failed to create the GI descriptor binding pipeline layout!");
    }
}

std::unique_ptr<ComputePipeline> SSRCGIPass::createGIPipeline(const std::string &spv, const std::string &entry,
                                                              bool requireFullSubgroups) const
{
    return giCreateComputePipeline(device, *resources, spv, entry, requireFullSubgroups);
}

std::unique_ptr<ComputePipeline> SSRCGIPass::createGIPipeline(GIKernel kernel) const
{
    const GIKernelInfo &info = giKernelInfo(kernel);
    return createGIPipeline(info.spv, info.entry, info.fullSubgroups);
}

void SSRCGIPass::recordHistoryReset(VkCommandBuffer commandBuffer, uint32_t currentFrame)
{
    // Every texture with 2 copies is a cross-frame history (gi_resources.h, "Ping-pong"); the
    // descriptor set of currentFrame binds copy 1 - currentFrame to its _PREV views, which is
    // what previousImage() returns. The [cur] copies are rewritten by this frame's kernels.
    // The frame-begin barrier already ordered these clears after every earlier access (the
    // previous frame's GI and downstream passes); all images are in GENERAL (last frame's output
    // since that barrier).
    for (uint32_t t = 0; t < kGITexCount; ++t)
    {
        const GITex id = static_cast<GITex>(t);
        if (giTexInfo(id).copies != 2)
            continue;
        ImageResource &prev = resources->previousImage(id, currentFrame);
        barriers.clearColorImage(commandBuffer, prev.getImage(), prev.getMipLevels());
    }
    // Single-copy histories that are read before they are rewritten in the frame. `radiance` may
    // have come from UNDEFINED in the frame-begin barrier, so it must be cleared
    // before its first read.
    for (GITex id : {GITex::RADIANCE, GITex::HISTORY_DIFFUSE_RADIANCE_WITHOUT_EMISSION})
    {
        ImageResource &img = resources->image(id);
        barriers.clearColorImage(commandBuffer, img.getImage(), img.getMipLevels());
    }
}

// =============================================================================================
// GPU self-tests
// =============================================================================================
GISelfTestContext SSRCGIPass::makeSelfTestContext() const
{
    if (!resources || !generateDispatchIndirectPipeline || !scanSumPipeline || descriptorBindLayout == VK_NULL_HANDLE)
        throw std::logic_error("SSRC_GI: GPU self-tests need an initialized ssrc_gi pass (call init() first)");
    return GISelfTestContext{device,
                             *resources,
                             barriers,
                             config,
                             descriptorBindLayout,
                             *generateDispatchIndirectPipeline,
                             *scanSumPipeline};
}

void SSRCGIPass::runInitSelfTests()
{
    // Runs before the first frame, so nothing GI uses is in flight; every submission waits for
    // the queue to go idle.
    const GISelfTestContext ctx = makeSelfTestContext();

    // Subgroup configuration self-test (every build): every GI subgroup configuration on this device.
    const GISelfTestResult subgroup = giSelfTestSubgroupConfig(ctx);
    if (!subgroup.passed)
        throw std::runtime_error("SSRC_GI: subgroup configuration self-test failed: " + subgroup.failure);
    std::cout << "SSRC_GI: subgroup configuration self-test passed: " << subgroup.summary << std::endl;

#ifndef NDEBUG
    // Uniform block echo (Debug builds): GIUniformBlock layout as the GPU sees it. Leaves the echo pattern in
    // UBO[kGISelfTestParity]; update() / recordCommand rewrite the UBO before every frame.
    const GISelfTestResult echo = giSelfTestUniformEcho(ctx);
    uniformsWritten = false;
    if (!echo.passed)
        throw std::runtime_error("SSRC_GI: uniform block echo failed: " + echo.failure);
    std::cout << "SSRC_GI: uniform block echo passed: " << echo.summary << std::endl;
#endif
}

std::vector<GISelfTestResult> SSRCGIPass::runSelfTests()
{
    const GISelfTestContext ctx = makeSelfTestContext();
    // Frames in flight use the same GI buffers and UBOs.
    vkDeviceWaitIdle(device.getDevice());
    const uint32_t seed = kGISelfTestDefaultSeed + selfTestRuns++;
    selfTestResults = giRunSelfTests(ctx, seed);
    // GIUniformEcho left its pattern block in UBO[kGISelfTestParity].
    uniformsWritten = false;
    return selfTestResults;
}

void SSRCGIPass::init()
{
    // main.cpp applies the pass-level "enabled" after construction. At the head of the chain
    // the input slot is empty and cannot be forwarded, so the pass stays enabled there.
    if (!enabled && !canDisable())
    {
        std::cout << "SSRC_GI: warning: ssrc_gi is the first pass of the chain and cannot be disabled "
                     "(its empty input slot cannot be forwarded); ignoring \"enabled\": false"
                  << std::endl;
        enabled = true;
    }

    // All device checks happen before any GI allocation.
    checkDeviceCapabilities();

    // Projection convention (CameraDescription): Z * flipY * Camera's projection must be the
    // D3D-style perspectiveRH_ZO the GI kernels expect. Fails if Camera changes its convention or
    // GLM_FORCE_DEPTH_ZERO_TO_ONE gets defined. The dependency injection check guaranteed the
    // camera.
    {
        const glm::mat4 giProjection = giVulkanClipToGIClip(camera->getProjectionMatrix());
        const glm::mat4 reference =
            glm::perspectiveRH_ZO(glm::radians(camera->fov), camera->aspect, camera->near, camera->far);
        const double error = giMatrixRelativeError(giProjection, reference);
        if (!(error < 1e-5))
            throw std::runtime_error("SSRC_GI: camera projection check failed: Z * flipY * "
                                     "Camera::getProjectionMatrix() differs from glm::perspectiveRH_ZO(fov = " +
                                     formatNumber(camera->fov) + ", aspect = " + formatNumber(camera->aspect) +
                                     ", near = " + formatNumber(camera->near) + ", far = " + formatNumber(camera->far) +
                                     ") by a relative error of " + formatNumber(error) + ", required < 1e-5");
        std::cout << "SSRC_GI: camera projection check passed (relative error " << error << " < 1e-5)" << std::endl;
    }

    // GPU timer: logs timestampComputeAndGraphics / timestampValidBits; disabled, not fatal,
    // without timestamp support.
    timer = std::make_unique<GITimer>(device);

    // GI renders at the swapchain extent. GIResources prints its memory report.
    resources = std::make_unique<GIResources>(device, scene, gbuffer, config, swapChain.getExtent());
    createDescriptorBindLayout();

    // Kernels shared across Stages (one pipeline each).
    clearCountersPipeline = createGIPipeline(GIKernel::CLEAR_COUNTERS);
    generateDispatchIndirectPipeline = createGIPipeline(GIKernel::GENERATE_DISPATCH_INDIRECT);
    scanSumPipeline = createGIPipeline(GIKernel::SCAN_SUM);
    compactRayTracesPipeline = createGIPipeline(GIKernel::COMPACT_RAY_TRACES);

    // Stage modules; the shared pipelines are passed by reference.
    {
        auto stage = std::make_unique<GIGBufferStage>(device, *resources, config, barriers, *clearCountersPipeline,
                                                      uniforms, *gbuffer);
        gbufferStage = stage.get();
        stages[static_cast<uint32_t>(GIStage::GBuffer)] = std::move(stage);
    }
    // Stage 1: direct lighting. Its ray statistics are in the root panel (drawRayStatisticsUI).
    stages[static_cast<uint32_t>(GIStage::Direct)] =
        std::make_unique<GIDirectStage>(device, *resources, config, barriers, uniforms,
                                        *generateDispatchIndirectPipeline, *compactRayTracesPipeline, rayListParity);
    // Stage 2: hash grid reset (reset frames only) and re-insertion; the tile clear and the
    // filter are recorded by Stage 3.
    {
        auto stage = std::make_unique<GIHashGridStage>(device, *resources, config, barriers, uniforms,
                                                       *generateDispatchIndirectPipeline);
        hashGridStage = stage.get();
        stages[static_cast<uint32_t>(GIStage::HashGrid)] = std::move(stage);
    }
    // Stage 3: screen probes (placement, history, update ray generation, tracing, hit shading
    // and the hash grid cache with Stage 2's tile clear and filter, probe update). Recorded after
    // Stage 2 by the Stage loop.
    {
        auto stage = std::make_unique<GIProbeStage>(device, *resources, config, barriers, uniforms, *scanSumPipeline,
                                                    *generateDispatchIndirectPipeline, *compactRayTracesPipeline,
                                                    rayListParity, *hashGridStage);
        probeStage = stage.get();
        stages[static_cast<uint32_t>(GIStage::Probe)] = std::move(stage);
    }
    // Stage 4: per-frame clear, SSRC_Integrate, FixupIndirectRadianceHoles
    // x 3 with the copies. While it is active, FinalComposition composes the indirect diffuse
    // term (writeUniforms).
    stages[static_cast<uint32_t>(GIStage::Integrate)] =
        std::make_unique<GIIntegrateStage>(device, *resources, config, barriers, uniforms);
    // Stage 5: reflection rays (spawn, SSRT, ray query, resolve; spatial filter x 3,
    // temporal denoiser). While it is active (stage_reflection_enabled and reflection_enabled),
    // FinalComposition composes the glossy term (writeUniforms, UB.NoReflection).
    stages[static_cast<uint32_t>(GIStage::Reflection)] =
        std::make_unique<GIReflectionStage>(device, *resources, config, barriers, uniforms,
                                            *generateDispatchIndirectPipeline, *compactRayTracesPipeline, rayListParity);
    // Stage 6: TemporalDenoiseLighting, history copies, FinalComposition; its init()
    // also generates the shading LUT.
    stages[static_cast<uint32_t>(GIStage::Denoise)] =
        std::make_unique<GIDenoiseStage>(device, *resources, config, barriers, uniforms);
    for (uint32_t i = 0; i < kGIStageCount; ++i)
    {
        if (!stages[i])
            continue;
        stages[i]->setEnabled(config.stageEnabled[i]);
        stages[i]->init();
    }
    // GIDebugModule: enabled whenever a debug channel is selected (GIDebugModule::isActive).
    debugModule = std::make_unique<GIDebugModule>(device, *resources, config, barriers);
    debugModule->init();
    // Stability monitor. main.cpp calls setOfflineMode() before init();
    // offline it prints one log line per GI frame.
    stabilityMonitor = std::make_unique<GIStabilityMonitor>(device, *resources, config, barriers);
    stabilityMonitor->init();
    stabilityMonitor->setLogEnabled(isOfflineMode());

    // The init self-tests need the resources and pipelines above.
    runInitSelfTests();

    // First frame: cleared history and a hash grid reset. GIResources zero-filled the hash grid
    // buffers, so until SSRC_ResetHashGrids runs the free tile count is 0 and nothing can be
    // allocated.
    frameIndex = 0;
    // Light grid jitter sequence restarts with frame 0.
    lightGridRng.seed(0u);
    lightGridRandomValid = false;
    invalidateHistory();
    hashGridResetPending = true;
}

PassImageSlot SSRCGIPass::getOutputSlot() const
{
    if (!resources)
        return {};
    // `debug` and `radiance` have the same format and extent (R16G16B16A16_SFLOAT, screen size)
    // and both have kGIImageUsage (debug also COLOR_ATTACHMENT, giTextureUsage). Downstream passes
    // rebind when the slot changes (inputSlotChanged).
    ImageResource &output = resources->image(outputTexture());
    return {
        output.getImage(),
        output.getImageView(),
        output.getSampler(),
        output.getFormat(),
        output.getExtent(),
        VK_IMAGE_LAYOUT_GENERAL,
    };
}

// =============================================================================================
// Frame
// =============================================================================================
GITex SSRCGIPass::outputTexture() const
{
    // Same condition as GIDebugModule::isActive(): in exactly the frames that output `debug`,
    // GIDebugVisualizeChannel writes every on-film pixel of it or the radiance copy covers all of
    // it before the probe overlays draw on top.
    return config.isDebugOutputActive() ? GITex::DEBUG_TEXTURE : GITex::RADIANCE;
}

void SSRCGIPass::invalidateHistory()
{
    historyValid = false;
    resetCachePending = true;
    uniformsWritten = false; // the block carries SSRC_ResetCache
}

bool SSRCGIPass::isStageActive(GIStage stage) const
{
    if (!config.isStageEnabled(stage))
        return false;
    // reflection_enabled = false skips Stage 5 too (UB.NoReflection then keeps FinalComposition
    // from reading stale reflections).
    if (stage == GIStage::Reflection && !config.reflectionEnabled)
        return false;
    return true;
}

void SSRCGIPass::setStageEnabled(GIStage stage, bool e)
{
    const uint32_t i = static_cast<uint32_t>(stage);
    config.stageEnabled[i] = e;
    if (stages[i])
        stages[i]->setEnabled(e);
    uniformsWritten = false; // UB.NoIndirectDiffuseIllumination / NoReflection follow Stage 4 / 5
    if (stabilityMonitor)
        stabilityMonitor->markSceneChanged(); // the composed image changes, the camera does not
}

void SSRCGIPass::writeUniforms(uint32_t currentFrame)
{
    GIUniformBlock &ub = uniforms;
    std::memset(&ub, 0, sizeof(ub)); // trivially copyable (gi_uniforms.h); every unset field is 0
    writeSourceDefaults(ub);
    // Panel tunables; their defaults are the GI-1.0 values.
    writeTunables(ub, config.tunables);

    // GI renders at the extent of its textures (the swapchain extent it was created with).
    const VkExtent2D extent = resources->getExtent();

    // Cameras (CameraDescription). Camera::getPrevViewProjectionMatrix() is the
    // view-projection of the last submitted frame: main.cpp calls updatePrevMatrices() after the
    // submission and before the next update(). Not between offline warm-up frames: from
    // the second warm-up frame up to the first offline frame, the view-projection of the last
    // warm-up frame is used instead.
    GICameraInputs cameraInputs;
    cameraInputs.view = camera->getViewMatrix();
    cameraInputs.projection = camera->getProjectionMatrix();
    cameraInputs.prevViewProjection =
        warmupPrevViewProjectionValid ? warmupPrevViewProjection : camera->getPrevViewProjectionMatrix();
    cameraInputs.fovY = camera->fov;
    cameraInputs.aspect = camera->aspect;
    cameraInputs.nearPlane = camera->near;
    cameraInputs.farPlane = camera->far;
    cameraInputs.width = extent.width;
    cameraInputs.height = extent.height;
    cameraInputs.hasPrevious = historyValid;
    ub.mainCamera = giBuildCameraDescription(cameraInputs);
    // Without valid history (first frame, after a resize or re-enabling) both cameras are equal
    // and MainCamera.Reprojection is the identity.
    ub.previousMainCamera = historyValid ? previousMainCamera : ub.mainCamera;

    // Screen and dispatch: 16x16 tiles and 8x8 small tiles, rounded up.
    const glm::ivec2 tiles(static_cast<int32_t>(giDivRoundUp(extent.width, TILE_SIZE)),
                           static_cast<int32_t>(giDivRoundUp(extent.height, TILE_SIZE)));
    ub.indirectThreadGroupSize = WAVE_SIZE;
    ub.screenDimensions = glm::ivec2(static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height));
    ub.tileDimensions = tiles;
    ub.invScreenDimensions = glm::vec2(glm::dvec2(1.0) / glm::dvec2(ub.screenDimensions));
    ub.invTileDimensions = glm::vec2(glm::dvec2(1.0) / glm::dvec2(ub.tileDimensions));
    ub.smallTileDimensions = glm::ivec2(static_cast<int32_t>(giDivRoundUp(extent.width, SMALL_TILE_SIZE)),
                                        static_cast<int32_t>(giDivRoundUp(extent.height, SMALL_TILE_SIZE)));
    ub.rtMaxTraceDistance = camera->far; // the camera far plane

    // Frame bookkeeping.
    ub.frameIndex = static_cast<int32_t>(frameIndex);
    // Hash grid list parity (selects active_tile_list / HASH_ACTIVE_TILE_COUNT [FrameParity] and
    // [1 - FrameParity], GIClearCounters keeps the latter): the number of earlier GI frames in which Stage 2
    // recorded, mod 2. Equal to FrameIndex & 1 while Stage 2 always runs. A GI frame with Stage 2
    // off writes no list, so it must not flip the parity: GIClearCounters would otherwise clear
    // the count of the list the last Stage 2 frame wrote, and the next SSRC_ReInsertHashGridTiles
    // would re-insert none of its tiles
    // (all of them lost to the free list until a reset).
    ub.frameParity = hashGridFrameCount & 1u;
    // History reset frames (no valid history) always carry SSRC_ResetCache = 1.
    ub.ssrcResetCache = (resetCachePending || !historyValid) ? 1u : 0u;
    // Probe tile jitter (not camera jitter): frame % 8.
    ub.ssrcTileJitterFrameSeed = frameIndex % 8u;
    ub.ssrcPreviousTileJitterFrameSeed = historyValid ? previousTileJitterFrameSeed : ub.ssrcTileJitterFrameSeed;
    ub.ssrcProbeUpdateRaySampleSeed = frameIndex; // a new seed every frame

    // Screen probes: one uniform probe per tile, the rest of max_num_probes is adaptive
    // The uniform probe check guarantees uniform <= max_num_probes at this extent.
    // SSRC_AllocateAdaptiveProbes records adaptive probe indices in the R16_UINT table
    // tile_adaptive_probe_index, so the cap is also limited to the 65536 indices it can hold
    // (only reached with max_num_probes > 65536 + uniform; the default 16384 gives 12784 at
    // 1280x720).
    const uint32_t uniformProbes = static_cast<uint32_t>(tiles.x) * static_cast<uint32_t>(tiles.y);
    constexpr uint32_t kMaxAdaptiveProbeIndices = 65536u; // R16_UINT tile_adaptive_probe_index
    ub.ssrcNumUniformScreenProbes = uniformProbes;
    ub.ssrcMaxNumAdaptiveProbes =
        std::min(config.maxNumProbes > uniformProbes ? config.maxNumProbes - uniformProbes : 0u,
                 kMaxAdaptiveProbeIndices);

    // Hash grid cascades are centred on the camera.
    ub.hashGridsCenter = ub.mainCamera.position;

    // Light grid cascades: around the camera position of MainCamera (the eye of inverse(view)),
    // sized by the scene AABB, jittered per frame. The three random floats are drawn once per GI
    // frame in the order x, y, z, so a second writeUniforms() in the same frame keeps the same
    // cascades. Not camera jitter.
    {
        if (!lightGridRandomValid || lightGridRandomFrameIndex != frameIndex)
        {
            // A fresh std::uniform_real_distribution<float>(0, 1) per call.
            auto nextFloat = [this]() { return std::uniform_real_distribution<float>(0.0f, 1.0f)(lightGridRng); };
            const float x = nextFloat();
            const float y = nextFloat();
            const float z = nextFloat();
            lightGridRandom = glm::vec3(x, y, z);
            lightGridRandomFrameIndex = frameIndex;
            lightGridRandomValid = true;
        }
        glm::vec3 sceneMin, sceneMax;
        scene->getSceneBounds(sceneMin, sceneMax);
        const GILightGridCascades cascades =
            giComputeLightGridCascades(ub.mainCamera.position, sceneMin, sceneMax,
                                       giLightGridJitter(frameIndex, lightGridRandom), ub.lightGridGridResolution,
                                       ub.lightGridNumGridCascades);
        for (uint32_t i = 0; i < LIGHT_GRID_MAX_NUM_CASCADES; ++i)
        {
            ub.lightGridGridCascadeMin[i] = cascades.cascadeMin[i];
            ub.lightGridGridCascadeMax[i] = cascades.cascadeMax[i];
        }
        ub.lightGridGridSize = cascades.gridSize;
    }

    // No camera jitter: TAAJitterUV and PreviousTAAJitterUV stay (0, 0).
    ub.taaJitterUV = glm::vec2(0.0f);
    ub.previousTAAJitterUV = glm::vec2(0.0f);

    ub.debugCursorPixelCoords = cursorPixelCoords;

    // GI light table size, sky slot 0 included: 1 + scene->getLightCount(), not the length of
    // RayTracingModel's light buffer. GIResources uploads the table itself.
    ub.numLights = resources->getLightCapacity();

    // From the params.
    ub.skyRadiance = config.skyRadiance;
    ub.maxNumRays = resources->getRayQueueCapacity(); // max(max_num_rays, W x H)
    ub.maxNumProbeUpdateRays = config.maxNumProbeUpdateRays;
    ub.maxNumProbes = config.maxNumProbes;
    ub.hashGridsMaxNumTiles = config.hashGridMaxNumTiles;
    ub.iiSecondaryVertexRadianceClamping = config.secondaryVertexRadianceClamp;
    ub.hashGridsMaxSamplesPerCellPerFrame = giHashGridsMaxSamplesPerCellPerFrame(config.secondaryVertexRadianceClamp);
    ub.reflectionMaxRoughness = config.reflectionMaxRoughness;
    // FinalComposition (6.3) adds the indirect diffuse and the reflection term to radiance only
    // while their Stage module exists and is active: without the module the textures hold no
    // data, and while a Stage is switched off they hold stale
    // contents (Stage 4: the copy written two frames before the switch-off). Reflection is also
    // off while reflection_enabled is false (isStageActive; NoReflection =
    // !reflection_enabled). setStageEnabled() and the reflection_enabled
    // checkbox re-upload the block, so a panel toggle applies to the frame recorded next.
    const bool integrateStagePresent = stages[static_cast<uint32_t>(GIStage::Integrate)] != nullptr;
    const bool reflectionStagePresent = stages[static_cast<uint32_t>(GIStage::Reflection)] != nullptr;
    ub.noIndirectDiffuseIllumination = (integrateStagePresent && isStageActive(GIStage::Integrate)) ? 0u : 1u;
    ub.noReflection = (reflectionStagePresent && isStageActive(GIStage::Reflection)) ? 0u : 1u;
    // use_adaptive_probes also selects the trust-based update ray counts (see
    // SSRC_AllocateProbeUpdateRays); SSRC_BaseUpdateRayWaves is the fixed count with adaptive
    // probes off and the count of a fully trusted probe with them on.
    ub.ssrcNoAdaptiveProbes = config.useAdaptiveProbes ? 0u : 1u;
    ub.ssrcBaseUpdateRayWaves = config.fixedRaysPerProbe / WAVE_SIZE;
    // SSRC_NoImportanceSampling (default 0: SSRC_SampleProbeUpdateRays importance-samples the
    // update ray directions from probe_color[cur]) and SSRC_ProbeFiltering (default 1:
    // SSRC_FilterProbes filters the probe texels spatially before the SH projection) are
    // GITunables, written by writeTunables above.
    ub.debugMode = static_cast<uint32_t>(config.debugChannel);
    // Flag of the light grid cascade view, set while its channel is selected.
    // GIDebugVisualizeChannel draws the view; no kernel reads the flag.
    ub.debugVisualizeLightGridCascade = config.debugChannel == GIDebugChannel::LIGHT_GRID_CASCADE ? 1u : 0u;
    // Flags of the probe overlays. The host decides what
    // GIDebugModule records; no kernel reads them.
    ub.debugSsrcVisualizeProbeUpdateRays = config.debugVisualizeProbeUpdateRays ? 1u : 0u;
    ub.debugSsrcVisualizeProbes = config.debugVisualizeProbes ? 1u : 0u;

    resources->uploadUniforms(currentFrame, ub);
    uniformsWritten = true;
}

void SSRCGIPass::consumeCounterReadback(uint32_t currentFrame)
{
    if (!resources || !readbackPending[currentFrame])
        return;
    const GIReadbackBuffer &readback = resources->readbackBuffer(currentFrame);
    const size_t bytes = std::min(sizeof(latestCounters), static_cast<size_t>(readback.getSize()));
    std::memcpy(latestCounters.data(), readback.data(), bytes);
    latestCountersFrameIndex = readbackFrameIndex[currentFrame];
    latestRayCapacity = readbackRayCapacity[currentFrame];
    latestProbeRayCapacity = readbackProbeRayCapacity[currentFrame];
    latestMaxNumTiles = readbackMaxNumTiles[currentFrame];
    latestActiveTileCounter = readbackActiveTileCounter[currentFrame];
    hasLatestCounters = true;
    readbackPending[currentFrame] = false;

    // Every recorded GI frame is read back exactly once (its slot is consumed
    // before it is recorded again), so each clamped frame is counted once. The appending kernels
    // add their unclamped requests to STAT_RAYS_REQUESTED; GIGenerateDispatchIndirect clamped the
    // lists to the same capacity on the GPU.
    ++framesReadBack;
    const uint32_t requested = latestCounters[GI_COUNTER_STAT_RAYS_REQUESTED];
    if (requested > latestRayCapacity)
    {
        ++rayClampedFrames;
        if (!rayClampWarningPrinted)
        {
            rayClampWarningPrinted = true;
            std::cout << "SSRC_GI: warning: GI frame " << latestCountersFrameIndex << " requested " << requested
                      << " rays, more than the ray queue capacity " << latestRayCapacity
                      << " (UB.MaxNumRays = max(max_num_rays, W x H)); the excess rays were dropped. "
                         "Further clamped frames are counted in the panel (printed once)"
                      << std::endl;
        }
    }

    // SSRC_SetRayCounts adds the unclamped probe update ray total to
    // STAT_PROBE_RAYS_REQUESTED and clamps PROBE_ALL_UPDATE_RAY_COUNT to UB.MaxNumProbeUpdateRays.
    const uint32_t probeRaysRequested = latestCounters[GI_COUNTER_STAT_PROBE_RAYS_REQUESTED];
    if (probeRaysRequested > latestProbeRayCapacity)
    {
        ++probeRayClampedFrames;
        if (!probeRayClampWarningPrinted)
        {
            probeRayClampWarningPrinted = true;
            std::cout << "SSRC_GI: warning: GI frame " << latestCountersFrameIndex << " requested "
                      << probeRaysRequested << " probe update rays, more than max_num_probe_update_rays = "
                      << latestProbeRayCapacity
                      << "; the rays of the probes last in scan order were dropped. Further clamped frames "
                         "are counted in the panel (printed once)"
                      << std::endl;
        }
    }

    // FinalComposition counts the pixels with a non-finite radiance or
    // history_diffuse_radiance_without_emission value in Debug builds (always 0 in Release
    // builds and in frames without Stage 6).
    const uint32_t nonFinitePixels = latestCounters[GI_COUNTER_STAT_NONFINITE_PIXELS];
    if (nonFinitePixels > 0)
    {
        ++nonFiniteFrames;
        lastNonFiniteFrameIndex = latestCountersFrameIndex;
        lastNonFinitePixels = nonFinitePixels;
        if (!nonFiniteWarningPrinted)
        {
            nonFiniteWarningPrinted = true;
            std::cout << "SSRC_GI: warning: GI frame " << latestCountersFrameIndex << " composed " << nonFinitePixels
                      << " pixels with a NaN / Inf radiance or history_diffuse_radiance_without_emission value "
                         "(STAT_NONFINITE_PIXELS). Further frames with non-finite pixels are counted in the "
                         "panel (printed once)"
                      << std::endl;
        }
    }
}

void SSRCGIPass::update(uint32_t currentFrame, InputState &inputState)
{
    // UB.Debug_CursorPixelCoords, the pixel whose probe Debug_SSRC_PrepareVisualizeProbeUpdateRays
    // visualizes: the GLFW cursor position in window coordinates online, the screen centre
    // (W / 2, H / 2) offline, where the hidden window gets no cursor events. Only that kernel
    // reads it.
    if (isOfflineMode() && resources)
    {
        const VkExtent2D extent = resources->getExtent();
        cursorPixelCoords = glm::ivec2(static_cast<int32_t>(extent.width / 2), static_cast<int32_t>(extent.height / 2));
    }
    else
        cursorPixelCoords =
            glm::ivec2(static_cast<int32_t>(inputState.mouseX), static_cast<int32_t>(inputState.mouseY));

    // One UBO, one readback buffer and one descriptor set per frame in flight.
    if (currentFrame >= 2)
        throw std::runtime_error("SSRC_GI: currentFrame = " + std::to_string(currentFrame) +
                                 ", but GI keeps one UBO, one counter readback buffer and one descriptor set per "
                                 "frame in flight and requires MAX_FRAMES_IN_FLIGHT == 2 (currentFrame 0 or 1)");

    uniformsWritten = false;

    // The fence of the last submission that used currentFrame has been waited (acquireNextImage
    // online, vkWaitForFences offline), so its counter copy is visible: statistics lag 2 frames.
    // The same holds for the timestamps of that frame; a slot whose last use was a disabled
    // frame has nothing pending and keeps the previous results.
    consumeCounterReadback(currentFrame);
    // Online the luminance readback follows the counters; offline endFrame() already consumed it.
    if (stabilityMonitor)
        stabilityMonitor->consumeReadback(currentFrame);
    if (timer)
        timer->readResults(currentFrame);

    // "Run GPU self-tests" was pressed in the last drawn panel. Runs before this frame's UBO
    // upload (the echo test overwrites a UBO) and restores the GI buffers it touches.
    if (selfTestRequested)
    {
        selfTestRequested = false;
        for (const GISelfTestResult &r : runSelfTests())
            std::cout << "SSRC_GI: GPU self-test " << r.name << (r.passed ? " passed: " : " FAILED: ")
                      << (r.passed ? r.summary : r.failure) << std::endl;
    }

    // Disabled: upload nothing; the next enabled frame starts from cleared history.
    if (!enabled)
    {
        disabledSinceLastRun = true;
        return;
    }
    if (disabledSinceLastRun)
    {
        invalidateHistory();
        disabledSinceLastRun = false;
    }

    // Resize: main.cpp's recreateSwapChain rebuilds only the swapchain and tells no pass.
    // GI renders at the swapchain extent, so a different non-zero extent rebuilds its resources
    // before anything below uses them (the warm-up, the camera aspect check, the UBO). A zero width or
    // height (minimized window) skips the check this frame. While ssrc_gi is disabled the check
    // waits for the first enabled update().
    {
        const VkExtent2D swapExtent = swapChain.getExtent();
        const VkExtent2D giExtent = resources->getExtent();
        if (swapExtent.width != 0 && swapExtent.height != 0 &&
            (swapExtent.width != giExtent.width || swapExtent.height != giExtent.height))
            onResize(swapExtent);
    }

    // Offline warm-up: the first enabled update() in offline mode renders the warm-up frames first; this
    // frame is then recorded with valid history and the next FrameIndex.
    if (offlineWarmupPending && isOfflineMode())
        runOfflineWarmup(currentFrame);

    // hash_grid_reset: reset the hash grid every frame. Re-enabling above only
    // invalidated the history; the hash grid is not reset for it.
    if (config.hashGridReset)
        hashGridResetPending = true;

    // Camera aspect: main.cpp does not update Camera::aspect on a resize, and the window size it was
    // created with can differ from the swapchain extent. giBuildCameraDescription then rebuilds
    // the projection with W / H, which keeps Focal and Right consistent with it.
    {
        const VkExtent2D extent = resources->getExtent();
        if (!aspectWarningPrinted && giCameraAspectMismatch(camera->aspect, extent.width, extent.height))
        {
            aspectWarningPrinted = true;
            std::cout << "SSRC_GI: warning: camera aspect " << camera->aspect << " differs from the render extent "
                      << extentString(extent) << " (W / H = " << double(extent.width) / double(extent.height)
                      << ") by more than " << GI_CAMERA_ASPECT_TOLERANCE * 100.0
                      << " %; GI rebuilds its projection with W / H (printed once)" << std::endl;
        }
    }

    writeUniforms(currentFrame);
}

void SSRCGIPass::onResize(VkExtent2D newExtent)
{
    const VkExtent2D oldExtent = resources->getExtent();
    std::cout << "SSRC_GI: resize: swapchain extent changed " << extentString(oldExtent) << " -> "
              << extentString(newExtent) << ", rebuilding the resolution-dependent GI resources" << std::endl;
    const auto start = std::chrono::steady_clock::now();

    // The other frame in flight may still use the old resources, both descriptor sets and both
    // UBOs (main.cpp's recreateSwapChain already waited once; a later frame may have been
    // submitted since).
    vkDeviceWaitIdle(device.getDevice());

    // Every recorded frame is complete: read its counters and luminance now, like the offline
    // warm-up does. recreate() replaces the luminance readback buffers when the tile count
    // changes, and each GI frame is still read back exactly once (statistics). The
    // counter readback buffers and GITimer's query pools do not depend on the extent; the pool
    // of the other frame stays pending and is read when that frame comes round, as usual.
    for (uint32_t f = 0; f < 2; ++f)
    {
        consumeCounterReadback(f);
        stabilityMonitor->consumeReadback(f);
    }

    // The resolution checks at the new extent before anything is freed. A failure throws
    // "SSRC_GI: <check> ..." exactly as at initialization; nothing has been changed then.
    validateResolutionLimits(newExtent);

    const VkImageView oldOutputView = resources->image(outputTexture()).getImageView();
    // Rebuilds the extent-dependent textures and buffers (incl. the ray queue and DI ray buffers
    // sized from W x H), clears them, rewrites both GI descriptor sets (also the shared GBuffer
    // bindings) and prints the memory report. The hash grid, light grid, light tables, blue noise
    // and shading LUT keep their contents.
    resources->recreate(newExtent);
    // The probe update ray draw's own descriptor set points at G_depth.
    debugModule->onResourcesRecreated();

    // First frame at the new extent: the history reset clears every history and carries
    // SSRC_ResetCache = 1, MainCamera.Reprojection is the identity, SSRC_ResetHashGrids resets
    // the hash grid.
    invalidateHistory();
    hashGridResetPending = true;
    // radiance / debug are new images (GENERAL after recreate's clear); the frame-begin barrier
    // starts from UNDEFINED.
    lastOutputLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    // The history reset frame is not static anyway; the panel's static run restarts here explicitly.
    stabilityMonitor->markSceneChanged();
    // The camera aspect is checked again at the new extent (printed once per extent).
    aspectWarningPrinted = false;

    const VkImageView newOutputView = resources->image(outputTexture()).getImageView();
    if (newOutputView == oldOutputView)
        std::cout << "SSRC_GI: warning: the pass output view handle did not change on resize; downstream passes "
                     "will not rebind it"
                  << std::endl;

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    const VkExtent2D tiles{giDivRoundUp(newExtent.width, TILE_SIZE), giDivRoundUp(newExtent.height, TILE_SIZE)};
    std::cout << "SSRC_GI: resize done: " << extentString(oldExtent) << " -> " << extentString(newExtent) << " in "
              << std::fixed << std::setprecision(1) << ms << std::defaultfloat << std::setprecision(6)
              << " ms; ray queue capacity " << resources->getRayQueueCapacity() << ", " << tiles.width * tiles.height
              << " uniform probes, near HZB " << resources->getNearHZBSize() << " x " << resources->getNearHZBSize()
              << " with " << resources->getNearHZBMipLevels() << " mips, probe map "
              << extentString(resources->getProbeMapExtent())
              << "; the next frame clears the history and resets the hash grid" << std::endl;
}

void SSRCGIPass::setOfflineMode(bool offline)
{
    const bool changed = offline != isOfflineMode();
    PassBase::setOfflineMode(offline);
    if (!changed)
        return;
    // The next recorded frame starts from cleared history (history reset, SSRC_ResetCache = 1). The
    // hash grid is not reset for it (see the header comment).
    invalidateHistory();
    offlineWarmupPending = offline;
    // Before init() the monitor does not exist yet; init() sets its log from isOfflineMode().
    if (stabilityMonitor)
        stabilityMonitor->setLogEnabled(offline);
}

void SSRCGIPass::runOfflineWarmup(uint32_t currentFrame)
{
    offlineWarmupPending = false;
    const uint32_t n = config.offlineWarmupFrames;
    if (n == 0)
    {
        std::cout << "SSRC_GI: offline warm-up skipped (offline_warmup_frames = 0)" << std::endl;
        return;
    }

    // main.cpp switches the mode before init(), when nothing is in flight. A switch during an
    // online run may leave the other frame in flight, and the warm-up rewrites both UBOs and
    // every GI resource. That frame is complete now: read its counters and luminance before the
    // warm-up frames reuse the readback buffers (its timer pool is not reused by the warm-up and
    // stays pending for update()).
    vkDeviceWaitIdle(device.getDevice());
    for (uint32_t f = 0; f < 2; ++f)
    {
        consumeCounterReadback(f);
        stabilityMonitor->consumeReadback(f);
    }

    const uint32_t firstFrameIndex = frameIndex;
    std::cout << "SSRC_GI: offline warm-up: rendering " << n << " GI frames (FrameIndex " << firstFrameIndex
              << " - " << (firstFrameIndex + n - 1u) << ") before the first offline frame" << std::endl;
    const auto start = std::chrono::steady_clock::now();

    warmupInProgress = true;
    stabilityMonitor->setLogWarmup(true);
    for (uint32_t k = 0; k < n; ++k)
    {
        // Descriptor set and UBO parity of warm-up frame k: alternates like currentFrame and ends
        // with 1 - currentFrame at k = N - 1, so the first offline frame (parity currentFrame)
        // binds the copies the last warm-up frame wrote as its [prev] views. Set p binds UBO p.
        const uint32_t parity = (currentFrame + (n - k)) & 1u;

        // update()'s per-frame part. There is no panel and no self-test request, and no readback
        // is left to consume: every warm-up frame is read back right after its submission.
        if (config.hashGridReset)
            hashGridResetPending = true;
        writeUniforms(parity);

        // recordCommand's GI frame without an upstream image (upstream passes do not run).
        // endSingleTimeCommands submits to the graphics queue and waits for it to go idle, so
        // UBO[parity], the readbacks and every GI resource are free again afterwards.
        VkCommandBuffer commandBuffer = device.beginSingleTimeCommands();
        recordCommand(commandBuffer, PassImageSlot{}, parity, 0);
        device.endSingleTimeCommands(commandBuffer);

        // The readback of this frame is complete: read the counters now (statistics and clamp
        // warnings count every GI frame once); endFrame() reads the luminance (offline).
        consumeCounterReadback(parity);

        // Static camera: this frame's view-projection is the next frame's previous one, what
        // Camera::updatePrevMatrices() would store after a frame of the chain.
        warmupPrevViewProjection = camera->getProjectionMatrix() * camera->getViewMatrix();
        warmupPrevViewProjectionValid = true;

        endFrame();
    }
    stabilityMonitor->setLogWarmup(false);
    warmupInProgress = false;

    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "SSRC_GI: offline warm-up done: " << n << " GI frames in " << std::fixed << std::setprecision(3)
              << seconds << " s (" << std::setprecision(2) << seconds * 1000.0 / double(n)
              << " ms per frame, each waiting for the queue to go idle); the first offline frame is GI frame "
              << frameIndex << std::defaultfloat << std::setprecision(6) << std::endl;
}

PassImageSlot SSRCGIPass::recordCommand(VkCommandBuffer commandBuffer, const PassImageSlot &inputSlot,
                                        uint32_t currentFrame, uint32_t imageIndex)
{
    (void)imageIndex;

    // Disabled: forward the input, record nothing.
    if (!enabled)
        return inputSlot;

    // Re-enabled in ImGui after this frame's update(): treat it like the first frame after
    // being disabled. UBO[currentFrame] is not in use (its fence was waited before update()).
    if (disabledSinceLastRun)
    {
        invalidateHistory();
        disabledSinceLastRun = false;
    }
    if (!uniformsWritten)
        writeUniforms(currentFrame);

    // SSRC_ResetHashGrids runs in this frame if a reset is pending and Stage 2 records; otherwise the request
    // stays pending (endFrame clears it only after a frame that carried it).
    hashGridRecordedThisFrame = isStageActive(GIStage::HashGrid);
    hashGridResetThisFrame = hashGridResetPending && hashGridRecordedThisFrame;
    hashGridStage->setResetThisFrame(hashGridResetThisFrame);
    // Stage 3 records its hash grid commands only in frames in which Stage 2 rebuilds the
    // bucket table and tile lists (gi_probe_stage.h).
    probeStage->setHashGridActive(hashGridRecordedThisFrame);

    // GPU timer: reset this frame's query pool, then the "whole GI frame" begin timestamp. Offline
    // warm-up frames record no queries and leave the pools as they were, so the panel's
    // GPU times and their average cover frames of the chain only.
    GITimer *frameTimer = warmupInProgress ? nullptr : timer.get();
    if (frameTimer)
        frameTimer->recordFrameBegin(commandBuffer, currentFrame);

    // GI ignores its input (it traces its own G-buffer) but, like every consumer in the chain,
    // leaves an upstream image in SHADER_READ_ONLY_OPTIMAL: upstream passes with history (e.g.
    // path_tracing) transition their output from that layout in the next frame.
    if (inputSlot.image != VK_NULL_HANDLE)
        device.imageBarrier(commandBuffer, inputSlot.image,
                            inputSlot.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 1);

    // Frame-begin barrier. The downstream pass moved last frame's output to
    // SHADER_READ_ONLY_OPTIMAL (after an offline warm-up frame it is still in GENERAL;
    // lastOutputLayout records which); the other one of radiance / debug stayed in GENERAL.
    // `radiance` is the screen history of the reflection screen trace and
    // ResolveReflectionTraceResults and keeps its contents while the history is valid; without
    // valid history they are discarded (the history reset below clears it). `debug` is rewritten
    // on every on-film pixel by GIDebugVisualizeChannel (or wholly by the radiance copy) in each
    // frame that outputs it, so its contents are never
    // needed (UNDEFINED).
    {
        const bool keepContents = lastOutputTexture == GITex::RADIANCE && historyValid;
        barriers.frameBegin(commandBuffer, resources->image(lastOutputTexture).getImage(),
                            keepContents ? lastOutputLayout : VK_IMAGE_LAYOUT_UNDEFINED);
    }

    // One bind for the whole frame: every GI pipeline layout is compatible with this one.
    const VkDescriptorSet descriptorSet = resources->getDescriptorSet(currentFrame);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, descriptorBindLayout, 0, 1,
                            &descriptorSet, 0, nullptr);

    // Transfers before the first kernel, ordered after every earlier access by the frame-begin barrier and made
    // visible to this frame's kernels by one TC.
    bool transferRecorded = false;
    // History reset: no valid history (first frame, re-enabled, offline mode switch, resize).
    // After an offline warm-up the first offline frame has valid history and records no reset.
    // UB.SSRC_ResetCache = 1 in this frame's block (writeUniforms above).
    if (!historyValid)
    {
        recordHistoryReset(commandBuffer, currentFrame);
        transferRecorded = true;
    }
    // Stage 5 records again after a frame without it (reflection_enabled or
    // stage_reflection_enabled switched back on): TemporalDenoiseReflection's histories are stale.
    // reflection[prev] still holds its last output before the switch-off (a ghost of that frame's
    // reflections); fallback_reflection[prev] holds SSRC_Integrate's undenoised 1-sample value of
    // the previous frame, or older contents if Stage 4 was off too. Both are cleared, so
    // TemporalDenoiseReflection restarts from this frame's values as after a history reset (it
    // treats a zero history as no history).
    const bool reflectionRecordedThisFrame =
        stages[static_cast<uint32_t>(GIStage::Reflection)] != nullptr && isStageActive(GIStage::Reflection);
    if (historyValid && reflectionRecordedThisFrame && !reflectionRecordedLastFrame)
    {
        for (GITex id : {GITex::REFLECTION, GITex::FALLBACK_REFLECTION})
        {
            ImageResource &prev = resources->previousImage(id, currentFrame);
            barriers.clearColorImage(commandBuffer, prev.getImage(), prev.getMipLevels());
        }
        transferRecorded = true;
    }
    reflectionRecordedLastFrame = reflectionRecordedThisFrame;
    // sky_radiance changed in the panel: rewrite only GI_Light_Buffer[0] (64 bytes).
    // writeUniforms() above already carries the new UB.SkyRadiance.
    if (skyLightUpdatePending)
    {
        resources->recordSkyLightUpdate(commandBuffer, config.skyRadiance);
        transferRecorded = true;
        skyLightUpdatePending = false;
    }
    if (transferRecorded)
        barriers.tc(commandBuffer);

    // Ray list compaction parity: every GI frame starts with list 0; the Stage modules advance it
    // with each compaction.
    rayListParity.p = 0;

    // Stage 0 -> 6. Barriers between dependent dispatches are recorded by the modules; GITimer
    // brackets every Stage, also an empty or inactive one (it then measures ~0 ms).
    for (uint32_t i = 0; i < kGIStageCount; ++i)
    {
        const GIStage stage = static_cast<GIStage>(i);
        if (frameTimer)
            frameTimer->recordStageBegin(commandBuffer, stage);
        if (stages[i] && isStageActive(stage))
            stages[i]->record(commandBuffer, currentFrame);
        else if (stage == GIStage::GBuffer)
        {
            // Stage 0 off: GIClearCounters + CC still runs. Every Stage counts into
            // gCounters and the readback reads them, so the per-frame counters are cleared in every
            // GI frame; the G-buffer and near HZB keep their old contents.
            gbufferStage->recordClearCounters(commandBuffer);
        }
        if (frameTimer)
            frameTimer->recordStageEnd(commandBuffer, stage);
    }

    // GIDebugModule: GIDebugVisualizeChannel writes the selected channel into `debug` (a radiance
    // copy instead when only a probe overlay is on), the probe overlays draw on top; `debug` is
    // then this frame's output and
    // `radiance` keeps the composed image. Not part of any Stage's GITimer bracket.
    debugModule->record(commandBuffer, currentFrame);

    // GIMeanLuminance reads radiance (ordered after FinalComposition by Stage 6's CC) and
    // writes one luminance partial sum per 16 x 16 tile. Recorded in every GI frame, also while
    // Stage 6 is off (radiance then keeps its last composed image); outside every Stage's GITimer
    // bracket, like the debug module.
    stabilityMonitor->record(commandBuffer, currentFrame);

    // Readback: counters -> readback[currentFrame] and the luminance partial sums ->
    // luminance readback[currentFrame], read on the CPU when currentFrame comes round again and
    // its fence has been waited (offline: in endFrame, after drawOffline's fence wait). The CT
    // orders GIMeanLuminance's and every earlier kernel's writes before both copies.
    StorageBufferResource &counters = resources->buffer(GIBuf::COUNTERS);
    GIReadbackBuffer &readback = resources->readbackBuffer(currentFrame);
    barriers.ct(commandBuffer);
    barriers.copyBuffer(commandBuffer, counters.getBuffer(), readback.getBuffer(),
                        std::min(counters.getSize(), readback.getSize()));
    stabilityMonitor->recordReadback(commandBuffer, currentFrame, frameIndex, uniforms.mainCamera, historyValid);
    barriers.hostRead(commandBuffer);
    recordedCurrentFrame = currentFrame;
    readbackPending[currentFrame] = true;
    readbackFrameIndex[currentFrame] = frameIndex;
    // The block this frame was recorded with.
    readbackRayCapacity[currentFrame] = uniforms.maxNumRays;
    readbackProbeRayCapacity[currentFrame] = uniforms.maxNumProbeUpdateRays;
    readbackMaxNumTiles[currentFrame] = uniforms.hashGridsMaxNumTiles;
    // The active tile list the next SSRC_ReInsertHashGridTiles re-inserts: this frame's if Stage 2
    // wrote it, else the previous copy, which GIClearCounters kept (gi_gbuffer.slang
    // giIsPersistentCounter).
    {
        const uint32_t parity = uniforms.frameParity & 1u;
        readbackActiveTileCounter[currentFrame] =
            GI_COUNTER_HASH_ACTIVE_TILE_COUNT_0 + (hashGridRecordedThisFrame ? parity : 1u - parity);
    }

    // GPU timer: "whole GI frame" end; update() reads the pool when currentFrame comes round.
    if (frameTimer)
        frameTimer->recordFrameEnd(commandBuffer);

    frameRecorded = true;

    // Output: `debug` while the debug module recorded (a debug channel or a probe overlay), else
    // `radiance` (GIConfig::isDebugOutputActive, the condition of GIDebugModule::isActive).
    // tonemap's input barrier (ALL_COMMANDS / MEMORY_WRITE) covers GI's writes and moves the
    // image to SHADER_READ_ONLY_OPTIMAL; the next frame-begin barrier moves it back. An offline
    // warm-up frame has no downstream pass: its output stays in GENERAL.
    lastOutputTexture = outputTexture();
    lastOutputLayout = warmupInProgress ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    return getOutputSlot();
}

void SSRCGIPass::endFrame()
{
    // Called by main.cpp (not by runOfflineWarmup): main.cpp has just called
    // Camera::updatePrevMatrices(), so the camera's previous view-projection is valid again and
    // the warm-up's stand-in is dropped.
    if (!warmupInProgress)
        warmupPrevViewProjectionValid = false;

    // main.cpp calls this only while enabled; the guard also covers a disable in ImGui between
    // update() and recordCommand().
    if (!frameRecorded)
        return;
    frameRecorded = false;

    // Offline, Application::drawOffline waits for this frame's fence before endFrame(), so the
    // stability sample of the frame just rendered (the saved image, for the last one) is read
    // now instead of 2 frames later. Online the fence is not waited here; update() reads it.
    if (isOfflineMode())
        stabilityMonitor->consumeReadback(recordedCurrentFrame);

    resources->swapPingPong();
    // History of the frame that just ended:
    // `uniforms` is the block that frame was recorded with.
    previousMainCamera = uniforms.mainCamera;
    previousTileJitterFrameSeed = uniforms.ssrcTileJitterFrameSeed;
    ++frameIndex;
    historyValid = true;
    resetCachePending = false; // SSRC_ResetCache was carried by the frame that just ended
    // The frame that just ended recorded SSRC_ResetHashGrids (Stage 2 active): the request is served. A request
    // made while Stage 2 was off stays pending. hash_grid_reset sets it again in update().
    if (hashGridResetThisFrame)
        hashGridResetPending = false;
    hashGridResetThisFrame = false;
    // UB.FrameParity of the next frame (writeUniforms): flips only after a frame whose Stage 2
    // wrote active_tile_list[FrameParity].
    if (hashGridRecordedThisFrame)
        ++hashGridFrameCount;
    hashGridRecordedThisFrame = false;
}

// =============================================================================================
// ImGui
// =============================================================================================
void SSRCGIPass::drawStatisticsUI()
{
    if (!hasLatestCounters)
    {
        ImGui::TextDisabled("No counter readback yet");
        return;
    }
    ImGui::Text("GPU counters of GI frame %u (read back %u frames later)", latestCountersFrameIndex,
                frameIndex - latestCountersFrameIndex);
    const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingFixedFit;
    if (ImGui::BeginTable("##gi_counters", 2, flags))
    {
        ImGui::TableSetupColumn("Counter");
        ImGui::TableSetupColumn("Value");
        ImGui::TableHeadersRow();
        for (uint32_t i = 0; i < GI_COUNTER_ENUM_COUNT; ++i)
        {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(kGICounterNames[i]);
            ImGui::TableNextColumn();
            ImGui::Text("%u", latestCounters[i]);
        }
        ImGui::EndTable();
    }
}

void SSRCGIPass::drawRayStatisticsUI()
{
    if (!hasLatestCounters)
    {
        ImGui::TextDisabled("Rays: no counter readback yet");
        return;
    }
    // STAT_RAYS_REQUESTED: unclamped requests of Stage 1 SampleLightRays, the only batch that can
    // exceed the capacity (Stage 3's shadow rays and Stage 5's reflection rays are not counted,
    // gi_probe_stage.h, gi_reflection.slang). RAY_COUNT: the ray count of the last batch
    // that set it after the clamp to its capacity (the DI_SSRT generate for Stage 1; with Stage 3
    // active, the probe update rays of SSRC_SetRayCounts, whose requests are counted in
    // STAT_PROBE_RAYS_REQUESTED instead; with Stage 5 active, the reflection rays of the RF_SSRT
    // generate).
    const uint32_t requested = latestCounters[GI_COUNTER_STAT_RAYS_REQUESTED];
    ImGui::Text("Rays (GI frame %u): %u requested, %u queued (RAY_COUNT), capacity %u", latestCountersFrameIndex,
                requested, latestCounters[GI_COUNTER_RAY_COUNT], latestRayCapacity);
    const bool clampedNow = requested > latestRayCapacity;
    if (rayClampedFrames > 0)
        ImGui::TextColored(ImVec4(1.0f, 0.6f, 0.2f, 1.0f), "Ray-clamped frames: %u of %u read back%s",
                           rayClampedFrames, framesReadBack, clampedNow ? ", the latest one included" : "");
    else
        ImGui::Text("Ray-clamped frames: 0 of %u read back", framesReadBack);

    // Probes and probe update rays of the same frame. The uniform probe
    // count is fixed by the extent (UB.SSRC_NumUniformScreenProbes, 3600 at 1280x720); the total
    // adds ADAPTIVE_PROBE_COUNT after SSRC_PrepareProbeProcessing's clamp (0 while
    // use_adaptive_probes is off: SSRC_AllocateAdaptiveProbes is not recorded and GIClearCounters
    // cleared the counter).
    // PROBE_ALL_UPDATE_RAY_COUNT is SSRC_SetRayCounts' total after the clamp, STAT_PROBE_RAYS_REQUESTED the
    // total before it. The counters are 0 in frames without Stage 3.
    const uint32_t uniformProbes = uniforms.ssrcNumUniformScreenProbes;
    const uint32_t adaptiveProbes = latestCounters[GI_COUNTER_ADAPTIVE_PROBE_COUNT];
    ImGui::Text("Probes: %u uniform + %u adaptive = %u total", uniformProbes, adaptiveProbes,
                uniformProbes + adaptiveProbes);
    ImGui::Text("Probe update rays: %u (of %u requested, cap %u)", latestCounters[GI_COUNTER_PROBE_ALL_UPDATE_RAY_COUNT],
                latestCounters[GI_COUNTER_STAT_PROBE_RAYS_REQUESTED], latestProbeRayCapacity);
    const bool probeClampedNow = latestCounters[GI_COUNTER_STAT_PROBE_RAYS_REQUESTED] > latestProbeRayCapacity;
    if (probeRayClampedFrames > 0)
        ImGui::TextColored(ImVec4(1.0f, 0.6f, 0.2f, 1.0f), "Probe-ray-clamped frames: %u of %u read back%s",
                           probeRayClampedFrames, framesReadBack, probeClampedNow ? ", the latest one included" : "");
    else
        ImGui::Text("Probe-ray-clamped frames: 0 of %u read back", framesReadBack);
}

void SSRCGIPass::drawHashGridStatisticsUI()
{
    if (!hasLatestCounters)
    {
        ImGui::TextDisabled("Hash grid tiles: no counter readback yet");
        return;
    }
    // HASH_FREE_TILE_COUNT is an int on the GPU (gi_hashgrids.slang): SSRC_SampleLightRays
    // decrements it below 0 when the free list runs dry and SSRC_PrepareClearNewHashGridTileCells
    // clips it back to >= 0, so the end-of-frame value read
    // here is >= 0; the signed reading and the clamp only guard against a frame cut short.
    const uint32_t maxTiles = latestMaxNumTiles;
    const int32_t freeSigned = static_cast<int32_t>(latestCounters[GI_COUNTER_HASH_FREE_TILE_COUNT]);
    const uint32_t freeTiles = std::min(static_cast<uint32_t>(std::max(freeSigned, 0)), maxTiles);
    const uint32_t usedTiles = maxTiles - freeTiles;
    const double occupancy = maxTiles > 0 ? 100.0 * double(usedTiles) / double(maxTiles) : 0.0;
    const uint32_t activeTiles = latestCounters[latestActiveTileCounter];
    const uint32_t failed = latestCounters[GI_COUNTER_STAT_TILE_ALLOC_FAILED];
    ImGui::Text("Hash grid tiles (GI frame %u): %u of %u used (%.2f %%), %u free, %u active", latestCountersFrameIndex,
                usedTiles, maxTiles, occupancy, freeTiles, activeTiles);
    // Every tile is either free or on the active list the frame left behind (tile bookkeeping
    // invariant, gi_hashgrid_kernels.slang).
    if (activeTiles != usedTiles)
        ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "  active (%u) != used (%u): tiles leaked or duplicated",
                           activeTiles, usedTiles);
    if (failed > 0)
        ImGui::TextColored(ImVec4(1.0f, 0.6f, 0.2f, 1.0f), "Tile allocation failures: %u (free list exhausted)",
                           failed);
    else
        ImGui::Text("Tile allocation failures: 0");
}

void SSRCGIPass::drawNonFiniteStatisticsUI()
{
    // Counted by FinalComposition in Debug builds only (GIDenoiseStage pushes arg0).
    if (!kGICountNonFinitePixels)
    {
        ImGui::TextDisabled("Non-finite pixels: counted in Debug builds only");
        return;
    }
    if (!hasLatestCounters)
    {
        ImGui::TextDisabled("Non-finite pixels: no counter readback yet");
        return;
    }
    const uint32_t latest = latestCounters[GI_COUNTER_STAT_NONFINITE_PIXELS];
    if (latest > 0)
        ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f),
                           "Warning: %u non-finite pixels (NaN / Inf) in GI frame %u; %u of %u read-back "
                           "frames had some",
                           latest, latestCountersFrameIndex, nonFiniteFrames, framesReadBack);
    else if (nonFiniteFrames > 0)
        ImGui::TextColored(ImVec4(1.0f, 0.6f, 0.2f, 1.0f),
                           "Non-finite pixels: 0 in GI frame %u; last %u in GI frame %u; %u of %u read-back frames "
                           "had some",
                           latestCountersFrameIndex, lastNonFinitePixels, lastNonFiniteFrameIndex, nonFiniteFrames,
                           framesReadBack);
    else
        ImGui::Text("Non-finite pixels: 0 in all %u read-back frames", framesReadBack);
    if (!isStageActive(GIStage::Denoise))
        ImGui::TextDisabled("  Stage 6 is off: FinalComposition does not run, nothing is counted");
}

void SSRCGIPass::drawUI()
{
    if (!resources)
        return;

    // Edits of this draw: the root sections and every module's drawUI report what
    // they changed through panel; applyPanelChanges() acts on it at the end.
    GIPanelContext panel(config);

    const VkExtent2D extent = resources->getExtent();
    ImGui::Text("%ux%u, GI frame %u", extent.width, extent.height, frameIndex);
    ImGui::Text("History: %s, hash grid reset: %s", historyValid ? "valid" : "reset next frame",
                config.hashGridReset ? "every frame (hash_grid_reset)"
                                     : (hashGridResetPending ? "pending" : "no"));

    // ---- Summary: GPU time, rays, probes, tiles, clamped frames, memory, NumLights, stability
    // Counters, timestamps and luminance lag 2 frames.
    ImGui::SeparatorText("Summary");
    if (timer)
        timer->drawSummaryUI();
    // Rays, probes and probe update rays of the latest read-back frame and the ray-clamped /
    // probe-ray-clamped frame counts.
    drawRayStatisticsUI();
    // Hash grid tile occupancy and allocation failures.
    drawHashGridStatisticsUI();
    // Non-finite pixels of FinalComposition (Debug builds).
    drawNonFiniteStatisticsUI();
    drawMemorySummaryUI();
    // UB.NumLights: sky slot + emissive triangles.
    const uint32_t numLights = resources->getLightCapacity();
    ImGui::Text("NumLights: %u (sky + %u emissive triangles)", numLights, numLights - 1u);
    // Mean luminance, static frames and the convergence verdict.
    stabilityMonitor->drawSummaryUI();
    // Stage 0..6 times, their sum and the whole GI frame.
    if (timer && ImGui::CollapsingHeader("GPU time", ImGuiTreeNodeFlags_DefaultOpen))
    {
        std::array<bool, kGIStageCount> stageActive{};
        for (uint32_t i = 0; i < kGIStageCount; ++i)
            stageActive[i] = isStageActive(static_cast<GIStage>(i));
        timer->drawUI(stageActive);
        // GIHashGridStage's helpers are recorded inside Stage 3's sequence (and its bracket).
        ImGui::TextDisabled("Stage 2 covers its own record() only; its kernels ClearNewHashGridTileCells and "
                            "FilterHashGrids run inside Stage 3 and count as Stage 3 time");
    }

    // ---- Switches of several Stages ----
    ImGui::SeparatorText("Global");
    drawGlobalUI(panel);

    // ---- One panel per Stage module: enable switch + the module's drawUI ----
    ImGui::SeparatorText("Stages");
    for (uint32_t i = 0; i < kGIStageCount; ++i)
    {
        const GIStage stage = static_cast<GIStage>(i);
        const std::string label = "Stage " + std::to_string(i) + ": " + kGIStageInfos[i].name +
                                  (isStageActive(stage) ? "" : " (off)") + "###gi_stage_" + std::to_string(i);
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::CollapsingHeader(label.c_str()))
        {
            bool stageOn = config.stageEnabled[i];
            if (ImGui::Checkbox("Enabled", &stageOn))
                setStageEnabled(stage, stageOn);
            giPanelTooltip(kGIStageInfos[i].paramKey);
            if (stages[i])
                stages[i]->drawUI(panel);
            else
                ImGui::TextDisabled("No kernels yet");
        }
        ImGui::PopID();
    }
    // GIDebugModule: enabled by its own selection (GIDebugModule::isActive).
    const std::string debugLabel =
        std::string("Debug output") + (debugModule->isActive() ? " (active)" : "") + "###gi_debug_output";
    if (ImGui::CollapsingHeader(debugLabel.c_str()))
        drawDebugUI(panel);

    // ---- Details ----
    ImGui::SeparatorText("Details");
    if (ImGui::CollapsingHeader("Stability monitor"))
        stabilityMonitor->drawUI(panel);
    if (ImGui::CollapsingHeader("Resource limits"))
    {
        // Read-only: changing them needs a reallocation.
        ImGui::Text("max_num_rays: %u (ray queue capacity %u)", config.maxNumRays, resources->getRayQueueCapacity());
        ImGui::Text("max_num_probe_update_rays: %u", config.maxNumProbeUpdateRays);
        ImGui::Text("hash_grid_max_num_tiles: %u", config.hashGridMaxNumTiles);
        ImGui::Text("max_num_probes: %u", config.maxNumProbes);
        ImGui::TextDisabled("Read-only: they size the GI buffers; change them in the JSON params");
    }
    if (ImGui::CollapsingHeader("GPU memory"))
        resources->drawBudgetUI();
    if (ImGui::CollapsingHeader("Statistics"))
        drawStatisticsUI();
    if (ImGui::CollapsingHeader("GPU self-tests"))
        drawSelfTestUI();

    applyPanelChanges(panel);
}

void SSRCGIPass::drawGlobalUI(GIPanelContext &panel)
{
    // all_barriers_full: changes no image, so the monitor is not told.
    giPanelCheckbox("all_barriers_full", config.allBarriersFull,
                    "Every GI barrier becomes a full pipeline barrier, plus one after every dispatch, copy and "
                    "clear. Must not change the image. JSON default false");
    // use_ssrt: read by Stages 1, 3 and 5 when they record, so the change applies from
    // the next recorded frame. No UB field or history depends on it.
    if (giPanelCheckbox("use_ssrt", config.useSsrt,
                        "Screen-space tracing before ray query for the shadow (1.5), probe update (3.9) and "
                        "reflection (5.3) rays; off: every ray is traced by ray query. JSON default true"))
        panel.imageChanged = true;
    // Constant sky. Same rule as the JSON param: finite and non-negative.
    float sky[3] = {config.skyRadiance.x, config.skyRadiance.y, config.skyRadiance.z};
    if (ImGui::DragFloat3("sky_radiance", sky, 0.01f, 0.0f, std::numeric_limits<float>::max(), "%.3f",
                          ImGuiSliderFlags_AlwaysClamp))
    {
        for (float &c : sky)
            c = std::isfinite(c) && c > 0.0f ? c : 0.0f;
        const glm::vec3 newSky(sky[0], sky[1], sky[2]);
        if (newSky != config.skyRadiance)
        {
            config.skyRadiance = newSky;
            skyLightUpdatePending = true; // GI_Light_Buffer[0]
            panel.imageParamChanged();    // UB.SkyRadiance
        }
    }
    giPanelTooltip("UB.SkyRadiance and light slot 0: radiance of every ray that misses the scene; 3 finite "
                   "components >= 0 (JSON validation). JSON default [0, 0, 0]");
    // One-shot reset of the hash grid's persistent state (SSRC_ResetHashGrids in the next recorded
    // frame in which Stage 2 runs). The history is not touched.
    if (ImGui::Button("Reset hash grid"))
    {
        panel.hashGridResetRequested = true;
        panel.imageChanged = true;
    }
    giPanelTooltip("Reset the hash grid once (2.1 in the next frame in which Stage 2 runs); hash_grid_reset in the "
                   "Stage 2 panel resets it in every frame");
}

void SSRCGIPass::drawMemorySummaryUI() const
{
    // GIResources' report of the last allocation (no Vulkan calls); details in "GPU memory".
    const GIMemoryReport &r = resources->memoryReport();
    const double totalMiB = static_cast<double>(r.totalBytes) / (1024.0 * 1024.0);
    const double budgetedMB = static_cast<double>(r.budgetedBytes()) / 1e6;
    const double budgetMB = static_cast<double>(kGIMemoryBudgetBytes) / 1e6;
    if (!r.budgetApplies)
        ImGui::Text("GPU memory: %.2f MiB total, %.2f MB without debug buffers (memory budget checked at %ux%u "
                    "with default limits only)",
                    totalMiB, budgetedMB, kGIMemoryBudgetWidth, kGIMemoryBudgetHeight);
    else if (r.overBudget())
        ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f),
                           "GPU memory: %.2f MiB total, %.2f MB without debug buffers: over the memory budget of "
                           "%.0f MB",
                           totalMiB, budgetedMB, budgetMB);
    else
        ImGui::Text("GPU memory: %.2f MiB total, %.2f MB without debug buffers of the %.0f MB budget (%.1f %%)",
                    totalMiB, budgetedMB, budgetMB, 100.0 * budgetedMB / budgetMB);
}

void SSRCGIPass::applyPanelChanges(const GIPanelContext &panel)
{
    // Online the panel is drawn between update() and recordCommand(), so the re-upload in
    // recordCommand and the reset apply to the frame recorded next.
    if (panel.uniformsChanged)
        uniformsWritten = false;
    if (panel.imageChanged)
        stabilityMonitor->markSceneChanged();
    if (panel.hashGridResetRequested)
        hashGridResetPending = true;
}

void SSRCGIPass::drawDebugUI(GIPanelContext &panel)
{
    // The selection, its ranges and the legends are the module's.
    debugModule->drawUI(panel);
    if (config.debugVisualizeProbeUpdateRays)
        ImGui::Text("Probe of pixel (%d, %d) (%s)", cursorPixelCoords.x, cursorPixelCoords.y,
                    isOfflineMode() ? "screen centre" : "mouse");
}

void SSRCGIPass::drawSelfTestUI()
{
    if (selfTestRequested)
        ImGui::TextDisabled("Running at the start of the next frame...");
    else if (ImGui::Button("Run GPU self-tests"))
        selfTestRequested = true;

    if (selfTestResults.empty())
    {
        ImGui::TextDisabled("Not run yet (init() ran the subgroup configuration check)");
        return;
    }
    for (size_t i = 0; i < selfTestResults.size(); ++i)
    {
        const GISelfTestResult &r = selfTestResults[i];
        ImGui::PushID(static_cast<int>(i));
        ImGui::TextColored(r.passed ? ImVec4(0.4f, 1.0f, 0.4f, 1.0f) : ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "%s",
                           r.passed ? "PASS" : "FAIL");
        ImGui::SameLine();
        if (ImGui::TreeNode("##details", "%s", r.name.c_str()))
        {
            ImGui::TextWrapped("%s", r.summary.c_str());
            for (const std::string &line : r.details)
                ImGui::BulletText("%s", line.c_str());
            ImGui::TreePop();
        }
        ImGui::PopID();
    }
}
