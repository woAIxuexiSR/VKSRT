#pragma once
// Parsed ssrc_gi JSON params. CPU only, never uploaded as such, so there are no layout
// constraints; the parts the kernels need are copied into GIUniformBlock by SSRCGIPass every
// frame.
//
// SSRCGIPass::loadParams fills this struct and validates it. Every default below is the value
// used when the field is missing.
// GIConfig::tunables holds the UB fields that only the Stage panels change (no JSON keys).
#include "gi_constants.h" // GI_DEBUG_CHANNEL_LIST

#include <glm/glm.hpp>

#include <array>
#include <cstdint>

// ---------------------------------------------------------------------------------------------
// Stage modules, in recording order. Each one has its own ImGui section and its own JSON switch
// stage_<key>_enabled.
// ---------------------------------------------------------------------------------------------
enum class GIStage : uint32_t
{
    GBuffer,    // Stage 0, GIGBufferStage
    Direct,     // Stage 1, GIDirectStage
    HashGrid,   // Stage 2, GIHashGridStage
    Probe,      // Stage 3, GIProbeStage
    Integrate,  // Stage 4, GIIntegrateStage
    Reflection, // Stage 5, GIReflectionStage
    Denoise,    // Stage 6, GIDenoiseStage
    COUNT
};

inline constexpr uint32_t kGIStageCount = static_cast<uint32_t>(GIStage::COUNT);

struct GIStageInfo
{
    const char *name;     // ImGui label
    const char *paramKey; // JSON params key
};

inline constexpr GIStageInfo kGIStageInfos[] = {
    {"GBuffer", "stage_gbuffer_enabled"},
    {"Direct", "stage_direct_enabled"},
    {"HashGrid", "stage_hash_grid_enabled"},
    {"Probe", "stage_probe_enabled"},
    {"Integrate", "stage_integrate_enabled"},
    {"Reflection", "stage_reflection_enabled"},
    {"Denoise", "stage_denoise_enabled"},
};
static_assert(sizeof(kGIStageInfos) / sizeof(kGIStageInfos[0]) == kGIStageCount, "one GIStageInfo per GIStage");

constexpr const GIStageInfo &giStageInfo(GIStage stage) { return kGIStageInfos[static_cast<uint32_t>(stage)]; }

// ---------------------------------------------------------------------------------------------
// debug_channel values. GI_DEBUG_CHANNEL_LIST(X) lives in gi_constants.h, X(ID, JSON
// name), so that gi_debug.slang numbers the channels from the same list. The enum value is what
// UB.DebugMode and GIDebugVisualizeChannel's push constant receive. loadParams accepts exactly
// the names in this list and lists them when it rejects an unknown one.
// ---------------------------------------------------------------------------------------------
enum class GIDebugChannel : uint32_t
{
#define GI_X(id, name) id,
    GI_DEBUG_CHANNEL_LIST(GI_X)
#undef GI_X
    COUNT
};

inline constexpr uint32_t kGIDebugChannelCount = static_cast<uint32_t>(GIDebugChannel::COUNT);

inline constexpr const char *kGIDebugChannelNames[] = {
#define GI_X(id, name) name,
    GI_DEBUG_CHANNEL_LIST(GI_X)
#undef GI_X
};
static_assert(sizeof(kGIDebugChannelNames) / sizeof(kGIDebugChannelNames[0]) == kGIDebugChannelCount,
              "one name per GIDebugChannel");
static_assert(static_cast<uint32_t>(GIDebugChannel::NONE) == 0, "\"none\" must be the first debug channel");

constexpr const char *giDebugChannelName(GIDebugChannel channel)
{
    return kGIDebugChannelNames[static_cast<uint32_t>(channel)];
}

// ---------------------------------------------------------------------------------------------
// Panel slider ranges. Every slider of the root and Stage panels is drawn with
// ImGuiSliderFlags_AlwaysClamp over one of these inclusive ranges (gi_panel.h), so the panel
// cannot produce a value loadParams would reject.
// ---------------------------------------------------------------------------------------------
template <typename T>
struct GIRange
{
    T min;
    T max;
};

// JSON params with a run-time slider; each range is a subset of the values loadParams accepts.
inline constexpr GIRange<float> kGIReflectionMaxRoughnessRange{0.0f, 1.0f}; // reflection_max_roughness: [0, 1]
// secondary_vertex_radiance_clamp: the recommended range. loadParams accepts any finite C > 0
// with ceil(C x 2048) <= 2^32 - 1 and only warns outside this range.
inline constexpr GIRange<float> kGISecondaryVertexRadianceClampRange{1.0f, 200.0f};
// fixed_rays_per_probe in waves of 32 (UB.SSRC_BaseUpdateRayWaves): a multiple of 32 in [32, 128].
inline constexpr GIRange<uint32_t> kGIFixedRayWavesRange{1u, SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE / WAVE_SIZE};

// ---------------------------------------------------------------------------------------------
// GITunables: GIUniformBlock fields that are not ssrc_gi JSON params, tuned in the Stage panels
// only. The defaults are the GI-1.0 tuning values (the default-quality settings).
// SSRCGIPass::writeUniforms copies them into the block every frame, after the fixed defaults
// (writeSourceDefaults); fields derived from one of them (the inverse filter radii) are derived
// there. Each range is the usual tuning range of the value, or the noted choice where it has none.
// None of them sizes a resource: the four resource limits stay read-only (GIConfig).
// ---------------------------------------------------------------------------------------------
struct GITunables
{
    // ---- Stage 0 (GBuffer) ----
    int32_t depthFilterRadius{1};        // UB.DepthFilterRadius (FilterDepth)
    bool useReconstructedNormals{false}; // UB.UseReconstructedNormals (ReconstructNormals)

    // ---- Stage 1 (Direct) ----
    // Shadow ray length = light distance x lerp(min, max, noise) (TraceShadowRays /
    // ResolveDirectLighting; also TraceShadowRaysNoIndirection /
    // SSRC_ResolveHitDirectLightingFromTraceResult).
    float diOcclusionThresholdMinFactor{0.97f}; // UB.DI_OcclusionThresholdMinFactor
    float diOcclusionThresholdMaxFactor{0.99f}; // UB.DI_OcclusionThresholdMaxFactor
    float diFilterGaussianRadius{1.7f};         // UB.DI_FilterGaussianRadius (SpatialFilterDirectIllumination)
    bool diNoSpatialDenoising{false};           // UB.DI_NoSpatialDenoising (skips SpatialFilterDirectIllumination)
    float lightGridMinLightContributionForInjection{1e-4f};     // UB.LightGrid_MinLightContributionForInjection (InjectLights)
    float lightGridMinResampleWeightForDirectIllumination{1e-4f}; // UB.LightGrid_MinResampleWeightForDirectIllumiation (SampleLightRays, SSRC_SampleLightRays)

    // ---- Stage 2 (HashGrid) ----
    float hashGridsCellSize{0.08f};          // UB.HashGrids_CellSize (a change also resets the hash grid)
    uint32_t hashGridsTileLifespan{30};      // UB.HashGrids_TileLifespan (HG_REINSERT generate)
    uint32_t hashGridsTargetSampleCount{96}; // UB.HashGrids_TargetSampleCount (cell queries of SSRC_ResolveProbeUpdateRayRadianceFromCells / ResolveReflectionTraceResults)
    uint32_t hashGridsMaxNumSamples{192};    // UB.HashGrids_MaxNumSamples (SSRC_FilterHashGrids)

    // ---- Stage 3 (Probe) ----
    bool ssrcProbeFiltering{true};             // UB.SSRC_ProbeFiltering (SSRC_FilterProbes)
    bool ssrcNoImportanceSampling{false};      // UB.SSRC_NoImportanceSampling (SSRC_SampleProbeUpdateRays)
    float ssrcProbeTemporalBlendFactor{0.75f}; // UB.SSRC_ProbeTemporalBlendFactor, INITIAL_TEMPORAL_PROBE_REUSE_FACTOR (SSRC_UpdateProbes)
    float iiSecondaryVertexNormalOffset{1e-2f}; // UB.II_SecondaryVertexNormalOffset (SSRC_SampleLightRays)

    // ---- Stage 4 (Integrate) ----
    float probeNormalWeightFactor{2.0f}; // UB.ProbeNormalWeightFactor (probe weights of SSRC_Integrate; also SSRC_AllocateAdaptiveProbes, SSRC_ReprojectProbeHistory)

    // ---- Stage 5 (Reflection) ----
    float reflectionMaxSampleRoughness{0.1f};          // UB.Reflection_MaxSampleRoughness (SpawnReflectionRays)
    float reflectionFilterRadius{2.8f};                // UB.Reflection_FilterRadius (SpatialFilterReflection)
    float denoiserReflectionMaxSampleCount{32.0f};     // UB.Denoiser_Reflection_MaxSampleCount (TemporalDenoiseReflection)
    bool fallbackReflectionNoTemporalDenoising{false}; // UB.FallbackReflection_NoTemporalDenoising (TemporalDenoiseReflection)
    float fallbackReflectionDenoiserTargetNumSamples{16.0f}; // UB.FallbackReflection_Denoiser_TargetNumSamples, DENOISER_TARGET_NUM_SAMPLES

    // ---- Stage 6 (Denoise) ----
    bool diNoTemporalDenoising{false};       // UB.DI_NoTemporalDenoising (TemporalDenoiseLighting)
    float diDenoiserTargetNumSamples{30.0f}; // UB.DI_Denoiser_TargetNumSamples (TemporalDenoiseLighting)
    bool iiNoTemporalDenoising{false};       // UB.II_NoTemporalDenoising (TemporalDenoiseLighting)
    float iiDenoiserTargetNumSamples{16.0f}; // UB.II_Denoiser_TargetNumSamples, DENOISER_TARGET_NUM_SAMPLES (TemporalDenoiseLighting)
    float diDenoiserDepthThreshold{1e-3f};   // UB.DI_Denoiser_DepthThreshold (TemporalDenoiseLighting, TemporalDenoiseReflection)
    bool noDirectDiffuseIllumination{false}; // UB.NoDirectDiffuseIllumination (FinalComposition)
};

// Slider ranges of GITunables, in field order.
inline constexpr GIRange<int32_t> kGIDepthFilterRadiusRange{0, 3};
inline constexpr GIRange<float> kGIDIOcclusionThresholdFactorRange{0.5f, 1.0f};    // chosen range; min <= max kept
inline constexpr GIRange<float> kGIDIFilterGaussianRadiusRange{0.5f, 4.0f};
inline constexpr GIRange<float> kGILightGridMinWeightRange{1e-6f, 1e-1f};         // chosen range; logarithmic
inline constexpr GIRange<float> kGIHashGridsCellSizeRange{0.01f, 0.3f};
inline constexpr GIRange<uint32_t> kGIHashGridsTileLifespanRange{1u, 60u};
inline constexpr GIRange<uint32_t> kGIHashGridsTargetSampleCountRange{1u, 128u};
// The minimum is 1: 0 would stop every cell from taking samples (SSRC_FilterHashGrids blends
// with weight 0).
inline constexpr GIRange<uint32_t> kGIHashGridsMaxNumSamplesRange{1u, 256u};
inline constexpr GIRange<float> kGISSRCProbeTemporalBlendFactorRange{0.5f, 1.0f};
inline constexpr GIRange<float> kGIIISecondaryVertexNormalOffsetRange{0.0f, 0.5f};
inline constexpr GIRange<float> kGIProbeNormalWeightFactorRange{1.0f, 10.0f};
inline constexpr GIRange<float> kGIReflectionMaxSampleRoughnessRange{0.001f, 1.0f};
inline constexpr GIRange<float> kGIReflectionFilterRadiusRange{1.0f, 5.0f};
inline constexpr GIRange<float> kGIDenoiserReflectionMaxSampleCountRange{1.0f, 64.0f};
inline constexpr GIRange<float> kGIFallbackReflectionTargetNumSamplesRange{1.0f, 64.0f};
inline constexpr GIRange<float> kGIDIDenoiserTargetNumSamplesRange{1.0f, 256.0f};
inline constexpr GIRange<float> kGIIIDenoiserTargetNumSamplesRange{1.0f, 64.0f};
inline constexpr GIRange<float> kGIDIDenoiserDepthThresholdRange{1e-5f, 1e-1f};      // chosen range; logarithmic

// ---------------------------------------------------------------------------------------------
// GIConfig. Field order follows the params table; the JSON key is in the comment.
// ---------------------------------------------------------------------------------------------
struct GIConfig
{
    // Resource limits. They size the GI buffers and are also the run-time clamps. Read-only at
    // run time: changing them needs a reallocation.
    uint32_t maxNumRays{2097152};            // max_num_rays
    uint32_t maxNumProbeUpdateRays{1048576}; // max_num_probe_update_rays
    uint32_t hashGridMaxNumTiles{32768};     // hash_grid_max_num_tiles
    uint32_t maxNumProbes{16384};            // max_num_probes

    // Constant sky radiance, the only radiance of rays that miss all geometry.
    glm::vec3 skyRadiance{0.0f, 0.0f, 0.0f}; // sky_radiance

    // UB.II_SecondaryVertexRadianceClamping (recommended range [1, 200]).
    float secondaryVertexRadianceClamp{100.0f}; // secondary_vertex_radiance_clamp

    bool reflectionEnabled{true};      // reflection_enabled (UB.NoReflection = !value)
    float reflectionMaxRoughness{0.4f}; // reflection_max_roughness (UB.Reflection_MaxRoughness)
    bool useSsrt{true};                // use_ssrt
    bool useAdaptiveProbes{false};     // use_adaptive_probes (UB.SSRC_NoAdaptiveProbes = !value)
    // Rays per probe with adaptive probes off; a multiple of 32 in [32, 128]
    // (UB.SSRC_BaseUpdateRayWaves = value / 32).
    uint32_t fixedRaysPerProbe{64}; // fixed_rays_per_probe
    // Reset the hash grid every frame (debugging only; disables cross-frame reuse).
    bool hashGridReset{false}; // hash_grid_reset

    // Convergence check (GIStabilityMonitor, gi_stability_monitor.h); not uploaded.
    // A frame is judged only once the camera has been static for more than convergence_frames
    // frames; it counts as converged while the largest frame-to-frame relative change of the mean
    // radiance luminance over the last kGIStabilityWindowFrames static frames is below
    // convergence_luminance_threshold, which must be finite and in (0, 1) (the relative change is
    // <= 1 by definition).
    uint32_t convergenceFrames{64};               // convergence_frames
    float convergenceLuminanceThreshold{0.005f}; // convergence_luminance_threshold
    // Offline warm-up frames before accumulation starts.
    uint32_t offlineWarmupFrames{64}; // offline_warmup_frames
    // Debug switch: every GI barrier becomes a full pipeline barrier and one is also recorded
    // after every dispatch, copy and clear. Can be toggled in ImGui.
    bool allBarriersFull{false}; // all_barriers_full

    // stage_<key>_enabled per GIStage. Toggled in ImGui at run time.
    std::array<bool, kGIStageCount> stageEnabled{true, true, true, true, true, true, true};

    GIDebugChannel debugChannel{GIDebugChannel::NONE}; // debug_channel
    // Near HZB mip level shown by debug_channel "near_hzb"; < the mip count at the render extent
    // (log2(B) + 1, 11 at 1280x720). Toggled in ImGui at run time.
    uint32_t debugHzbMip{0}; // debug_hzb_mip
    // Light grid cascade tested by debug_channel "light_grid_cascade"; < the cascade count
    // (kGILightGridNumCascades = 3). The default 2 is the coarsest cascade. Toggled in ImGui at
    // run time.
    uint32_t debugLightGridCascade{2}; // debug_light_grid_cascade
    // Probe overlays drawn into `debug` on top of the debug_channel image, or of a copy of
    // radiance with debug_channel "none" (UB.Debug_SSRC_VisualizeProbes /
    // Debug_SSRC_VisualizeProbeUpdateRays). Toggled in ImGui at run time.
    bool debugVisualizeProbes{false};          // debug_visualize_probes (Debug_SSRC_VisualizeProbes)
    bool debugVisualizeProbeUpdateRays{false}; // debug_visualize_probe_update_rays (probe update ray lines)

    // Not JSON params: the UB fields the Stage panels tune (GITunables).
    GITunables tunables;

    bool isStageEnabled(GIStage stage) const { return stageEnabled[static_cast<uint32_t>(stage)]; }

    // GIDebugModule records something and `debug` is the pass output.
    bool isDebugOutputActive() const
    {
        return debugChannel != GIDebugChannel::NONE || debugVisualizeProbes || debugVisualizeProbeUpdateRays;
    }

    // True when the four limits equal the defaults above. Together with a 1280x720 extent this
    // is the condition of the default memory budget (GIResources::queryMemoryReport).
    bool hasDefaultResourceLimits() const
    {
        const GIConfig defaults{};
        return maxNumRays == defaults.maxNumRays && maxNumProbeUpdateRays == defaults.maxNumProbeUpdateRays &&
               hashGridMaxNumTiles == defaults.hashGridMaxNumTiles && maxNumProbes == defaults.maxNumProbes;
    }
};
