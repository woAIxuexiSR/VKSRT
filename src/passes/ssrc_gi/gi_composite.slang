// Denoise and composition kernels (GIDenoiseStage). Entries:
//   TemporalDenoiseLighting  T x T, one thread per pixel: temporal accumulation of
//                            direct_illumination[cur] / indirect_illumination[cur] with their
//                            [prev] histories -> filtered_direct_illumination /
//                            filtered_indirect_illumination (GIDenoiseStage copies them back
//                            into [cur])
//   FinalComposition         T x T, one thread per pixel: direct + indirect diffuse +
//                            reflection + emission (+ sky on empty pixels) -> radiance, and the
//                            diffuse part -> history_diffuse_radiance_without_emission; counts
//                            the pixels with non-finite output into STAT_NONFINITE_PIXELS while
//                            arg0 != 0 (Debug builds)
// Tone mapping is the job of the downstream tonemap pass; the debug views live in
// gi_debug.slang (GIDebugVisualizeChannel).
// Every pipeline is created with requiredSubgroupSize = 32 (gi_kernels.h). Only FinalComposition
// uses wave intrinsics: a per-wave counter append, WaveActiveCountBits (BALLOT) +
// WaveIsFirstLane (BASIC) + one InterlockedAdd per wave, correct for any lane layout and any
// split of the subgroup.

#include "gi_constants.h"

import gi_bindings;
import gi_common;      // GetCameraDescription, film / NDC helpers, texture getters, FetchMaterial,
                       // ZDepthToLinear, ReprojectToPreviousNDCFromNDC, NDC2ToUV
import gi_material;    // GIMaterial, EvaluateLambertian, giDiffuseCompensation, giSpecularAlbedo
import math_utils;     // PI, interleavedGradientNoise

// arg0 (FinalComposition only) = 1: count the non-finite pixels into
// gCounters[GI_COUNTER_STAT_NONFINITE_PIXELS]. GIDenoiseStage pushes 1 in Debug builds and 0 in
// Release builds (the .spv is built once for both configurations). TemporalDenoiseLighting uses no
// push constants.
[[vk::push_constant]]
GIPushConstants pc;

// ---------------------------------------------------------------------------------------------
// TemporalDenoiseLighting
// ---------------------------------------------------------------------------------------------
// T x T, direct, ceil(W / 16) x ceil(H / 16) groups, one thread per pixel, no push constants.
// Runs after the direct, probe, integrate and reflection stages. Inputs:
//   direct_illumination[cur]    GIDirectStage (spatially filtered; a = sum of the filter
//                               weights)
//   indirect_illumination[cur]  GIIntegrateStage (a = 1 where the probes covered the pixel,
//                               <= 0.25 on holes filled by FixupIndirectRadianceHoles, 0 on
//                               holes left)
//   the [prev] copies of both   the previous frame's denoised values (copied back in that
//                               frame)
// Outputs, copied back into the [cur] copies by GIDenoiseStage (for FinalComposition and as
// the next frame's history):
//   filtered_direct_illumination    (denoised DI, sample count)
//   filtered_indirect_illumination  (denoised II, sample count)
//
// History validity. The pixel center at its G_zdepth[cur] goes through
// UB.MainCamera.Reprojection to the previous frame. A reprojection inside the previous screen
// ([-1, 1]^2) gives the 2 x 2 previous-frame texels around it with bilinear weights, multiplied by
//   occlusion  1 if |d_hist - d_prev| < d_prev x UB.DI_Denoiser_DepthThreshold x
//              lerp(0.5, 1.5, interleaved gradient noise) / clamp(saturate(N.V), 0.1, 1), else 0;
//              d_hist from G_zdepth[prev], d_prev = the reprojected linear depth
//   normal     1 if dot(N_hist, N) > 0.5, else 0; N_hist from G_normal[prev]
// and normalised by max(sum, 1e-6). The history value (rgb and sample count a) is the weighted
// sum of the texels. Then, for DI with the UB.DI_* fields and II with the UB.II_* fields:
//   old count = history a (0 while UB.*_NoTemporalDenoising), clamped to
//   max(UB.*_Denoiser_TargetNumSamples - new.a, 0); count = clamped old + new.a;
//   output = (lerp(new.rgb, old.rgb, clamped old / max(count, 1e-4)), count).
// A reprojection outside the previous screen outputs the current value (new.rgb, new.a).
// Frames without valid history: a history reset clears every [prev] copy, so every history
// count is 0 and both outputs restart from the current values.
//
// Notes:
//   - The fallback reflection is denoised by TemporalDenoiseReflection (gi_reflection) with the
//     same weights (occlusion x bilinear); this kernel denoises DI and II only.
//   - Normal test: a history texel whose G_normal[prev] is more than 60 degrees from the
//     pixel's normal (dot <= 0.5, the same threshold as the probe history tests) shows another
//     surface, e.g. the other side of a crease at the same depth, and is not used. In a static
//     scene a surface keeps its world normal, so the texels of the same surface keep weight 1.
//   - The history taps are Loads of the 2 x 2 texels clamped to the screen, as in
//     TemporalDenoiseReflection, in the order (00, 10, 01, 11).
//   - Pixels below UB.OpaqueThreshold (empty pixels) write 0 to both outputs, which is what the
//     frame-start clears give, without depending on the direct / integrate stages having run
//     this frame.
//   - A history texel with a non-finite component is invalid history: its tap gets weight 0
//     before the normalisation (per texture), so a pixel whose taps are all invalid restarts
//     from the current value. A non-finite current value is taken as 0 (no sample).

// Minimum cosine between the pixel's normal and a history texel's normal (see above).
static const float kLightingHistoryMinNormalDot = 0.5f;

// True if every component is finite.
bool giLightingIsFinite(float4 V)
{
    return !(any(isnan(V)) || any(isinf(V)));
}

// Previous-frame 2 x 2 bilinear footprint, taps in the order (00, 10, 01, 11); the same as
// giGetReflectionHistoryFootprint (gi_reflection.slang).
struct GILightingHistoryFootprint
{
    int2 Texel[4];
    float4 BilinearWeights;
};

GILightingHistoryFootprint giGetLightingHistoryFootprint(float2 PreviousNDC2)
{
    GILightingHistoryFootprint F;
    const float2 PreviousScreenPosition = NDC2ToScreen(PreviousNDC2);
    // Make sure the billinear weights are consistent with gathered texels
    const float2 HistoryBillinearPos = PreviousScreenPosition - 0.5f;
    const float2 HistoryBillinearSubPixel = frac(HistoryBillinearPos);
    const int2 HistoryBillinearPixel = int2(floor(HistoryBillinearPos));
    // Point clamp sampler: taps outside the screen read the edge texel.
    const int2 MaxTexel = max(UB.ScreenDimensions - int2(1), int2(0));
    F.Texel[0] = clamp(HistoryBillinearPixel, int2(0), MaxTexel);
    F.Texel[1] = clamp(HistoryBillinearPixel + int2(1, 0), int2(0), MaxTexel);
    F.Texel[2] = clamp(HistoryBillinearPixel + int2(0, 1), int2(0), MaxTexel);
    F.Texel[3] = clamp(HistoryBillinearPixel + int2(1, 1), int2(0), MaxTexel);
    F.BilinearWeights = float4(
        (1.0f - HistoryBillinearSubPixel.x) * (1.0f - HistoryBillinearSubPixel.y),
        HistoryBillinearSubPixel.x * (1.0f - HistoryBillinearSubPixel.y),
        (1.0f - HistoryBillinearSubPixel.x) * HistoryBillinearSubPixel.y,
        HistoryBillinearSubPixel.x * HistoryBillinearSubPixel.y
    );
    return F;
}

// Weighted history value (rgb and sample count) of the footprint. Weights are the tap weights
// before normalisation; a non-finite texel is invalid history and gets weight 0 (and is not
// read into the sum). The weights are normalised by max(sum of the valid ones, 1e-6).
float4 giLightingResolveHistory(Texture2D<float4> History, GILightingHistoryFootprint F, float4 Weights)
{
    float4 Texels[4];
    for (uint t = 0u; t < 4u; ++t)
    {
        const float4 Texel = History.Load(int3(F.Texel[t], 0));
        const bool bValid = giLightingIsFinite(Texel);
        Texels[t] = bValid ? Texel : float4(0.0f);
        Weights[t] = bValid ? Weights[t] : 0.0f;
    }
    Weights = Weights / max(dot(Weights, float4(1.0f)), 1e-6f);
    return Texels[0] * Weights.x + Texels[1] * Weights.y + Texels[2] * Weights.z + Texels[3] * Weights.w;
}

// Sample-count blend: New = (rgb, count) of this frame, Old =
// the resolved history (rgb, count).
float4 giLightingTemporalBlend(float4 New, float4 Old, bool bNoTemporalDenoising, float TargetNumSamples)
{
    float OldSampleCount = Old.a;
    if (bNoTemporalDenoising)
        OldSampleCount = 0.0f;
    const float ClampedOldSampleCount = min(OldSampleCount, max(TargetNumSamples - New.a, 0.0f));
    const float SampleCount = ClampedOldSampleCount + New.a;
    const float BlendingFactor = ClampedOldSampleCount / max(SampleCount, 1e-4f);
    return float4(lerp(New.rgb, Old.rgb, BlendingFactor), SampleCount);
}

[shader("compute")]
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void TemporalDenoiseLighting(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 DispatchID = dispatchThreadID.xy;
    CameraDescription C = GetCameraDescription();
    if (IsOutOfFilm(C, DispatchID))
        return;
    const int2 PixelCoords = int2(DispatchID);
    const GIMaterial M = FetchMaterial(C, PixelCoords);
    if (M.Alpha < UB.OpaqueThreshold)
    {
        // Empty pixel: what the frame-start clears give (see above).
        GetRWFilteredDirectIlluminationTexture(C)[DispatchID] = float4(0.0f);
        GetRWFilteredIndirectIlluminationTexture(C)[DispatchID] = float4(0.0f);
        return;
    }
    const float PixelZDepth = GetZDepthTexture(C).Load(int3(PixelCoords, 0));
    const float2 ScreenPosition = float2(PixelCoords) + 0.5f;
    const float3 NDC = float3(ScreenToNDC2(ScreenPosition), PixelZDepth);
    const float3 PreviousNDC = ReprojectToPreviousNDCFromNDC(C, NDC);
    const float3 ViewDirection = -NDC2ToCameraDirection(C, NDC.xy);

    // Current values; a non-finite texel counts as 0 (no sample).
    float4 NewDirectIllumination = GetDirectIlluminationTexture(C).Load(int3(PixelCoords, 0));
    if (!giLightingIsFinite(NewDirectIllumination))
        NewDirectIllumination = float4(0.0f);
    float4 NewIndirectIllumination_Diffuse = GetIndirectIlluminationTexture(C).Load(int3(PixelCoords, 0));
    if (!giLightingIsFinite(NewIndirectIllumination_Diffuse))
        NewIndirectIllumination_Diffuse = float4(0.0f);

    // TODO: the normal should be a low frequency one (it is not denoised).
    const float3 GeometryNormal = normalize(GetNormalTexture(C).Load(int3(PixelCoords, 0)).xyz - 0.5f);

    float4 DenoisedDI = NewDirectIllumination;
    float4 DenoisedII_Diffuse = NewIndirectIllumination_Diffuse;
    if (all(PreviousNDC.xy >= -1.0f) && all(PreviousNDC.xy <= 1.0f))
    {
        const GILightingHistoryFootprint F = giGetLightingHistoryFootprint(PreviousNDC.xy);
        const float PrevLinearDepth = ZDepthToLinear(C, PreviousNDC.z);
        float4 HistoryLinearDepths;
        float4 NormalWeights;
        for (uint t = 0u; t < 4u; ++t)
        {
            HistoryLinearDepths[t] = ZDepthToLinear(C, GetHistoryZDepthTexture(C).Load(int3(F.Texel[t], 0)));
            const float3 HistoryNormal =
                normalize(2.0f * GetHistoryNormalTexture(C).Load(int3(F.Texel[t], 0)).xyz - 1.0f);
            NormalWeights[t] = dot(HistoryNormal, GeometryNormal) > kLightingHistoryMinNormalDot ? 1.0f : 0.0f;
        }
        const float4 DepthDistances = abs(HistoryLinearDepths - PrevLinearDepth);
        const float Noise = interleavedGradientNoise(NDC2ToUV(NDC.xy) * float2(C.FilmDimensions),
                                                     float(UB.FrameIndex));
        float4 DepthThresholds = float4(UB.DI_Denoiser_DepthThreshold * lerp(0.5f, 1.5f, Noise));
        // UE's resolution for disocclusion misses on geometry edges
        DepthThresholds /= clamp(saturate(dot(ViewDirection, GeometryNormal)), 0.1f, 1.0f);
        const float4 OcclusionWeights =
            select(DepthDistances < PrevLinearDepth * DepthThresholds, float4(1.0f), float4(0.0f));
        const float4 Weights = OcclusionWeights * NormalWeights * F.BilinearWeights;

        const float4 OldDirectIllumination =
            giLightingResolveHistory(GetHistoryDirectIlluminationTexture(C), F, Weights);
        const float4 OldIndirectIllumination_Diffuse =
            giLightingResolveHistory(GetHistoryIndirectIlluminationTexture(C), F, Weights);
        DenoisedDI = giLightingTemporalBlend(NewDirectIllumination, OldDirectIllumination,
                                             UB.DI_NoTemporalDenoising != 0u, UB.DI_Denoiser_TargetNumSamples);
        DenoisedII_Diffuse = giLightingTemporalBlend(NewIndirectIllumination_Diffuse, OldIndirectIllumination_Diffuse,
                                                     UB.II_NoTemporalDenoising != 0u, UB.II_Denoiser_TargetNumSamples);
    }
    // Store the results; GIDenoiseStage copies them back to the direct / indirect illumination
    // buffers.
    GetRWFilteredDirectIlluminationTexture(C)[DispatchID] = DenoisedDI;
    GetRWFilteredIndirectIlluminationTexture(C)[DispatchID] = DenoisedII_Diffuse;
}

// ---------------------------------------------------------------------------------------------
// FinalComposition
// ---------------------------------------------------------------------------------------------
// Reads the [cur] lighting textures of this frame (after the copy back: the temporally
// denoised DI / II of TemporalDenoiseLighting), the G-buffer and the reflections, and writes
//   radiance                                   rgb = the terms below that are switched on, a = 1
//   history_diffuse_radiance_without_emission  rgb = direct + indirect diffuse (always both),
//                                              a = coverage (G_albedo_alpha.a, 0 below
//                                              UB.OpaqueThreshold)
// Terms:
//   1. direct diffuse    DirectIllumination * Albedo / PI * DiffuseCompensation
//                        (skipped in radiance while UB.NoDirectDiffuseIllumination)
//   2. indirect diffuse  IndirectIllumination * Albedo / PI * DiffuseCompensation
//                        (skipped in radiance while UB.NoIndirectDiffuseIllumination)
//   3. glossy            SpecularAlbedo(shading LUT) * Reflection, Reflection blended from the
//                        fine and the fallback reflection by roughness (skipped in radiance while
//                        UB.NoReflection)
//   4. emission          G_emission_alpha.rgb
//   5. sky               UB.SkyRadiance on empty pixels (G_depth == 0, GBufferPrimaryRays' miss
//                        marker)
// The No* switches only decide what radiance shows; the history texture always gets 1 + 2.
//
// Notes:
//   - Material: GIMaterial from the GI G-buffer (gi_common FetchMaterial). The diffuse
//     compensation and the specular albedo go through giDiffuseCompensation /
//     giSpecularAlbedo (gi_material, "Split-sum composition helpers"): materials without a
//     specular lobe (VKSRT MAT_LAMBERTIAN, MAT_EMISSIVE) keep their whole albedo in the diffuse
//     term and get no reflection.
//   - Sky: with the ray-traced G-buffer the alpha is 1 on every hit and 0 on every miss, and
//     G_depth is 0 exactly on the misses, so the sky is added where G_depth == 0.
//     EvaluateSkyRadiance returns UB.SkyRadiance.
//   - Reflection blend (term 3): the fine reflection is used only where M.Roughness <=
//     UB.Reflection_MaxRoughness, the pixels for which SpawnReflectionRays may trace; rougher
//     pixels take the fallback alone. Without that test, a reflection_max_roughness below
//     kMidRoughnessThreshold (0.4, the default) would blend in an empty (0) fine reflection.
// While the integrate / reflection stages have no module or are switched off, SSRCGIPass sets
// UB.NoIndirectDiffuseIllumination / UB.NoReflection, so their empty or stale textures do not
// reach radiance. The indirect term reads indirect_illumination[cur]: SSRC_Integrate's output
// with the holes filled by FixupIndirectRadianceHoles, after the temporal denoise (holes the 3
// fix-up rounds did not reach stay 0 without history).
//
// Inputs and their writers in the frame:
//   direct_illumination[cur], indirect_illumination[cur]  GIDenoiseStage's copies of the
//                                       denoised filtered_* textures (TC before this kernel),
//                                       so the composed lighting is the temporally denoised one
//   reflection[cur], fallback_reflection[cur]  TemporalDenoiseReflection (GIReflectionStage
//                                       ends with CC); written by no GIDenoiseStage command
//   G-buffer planes (G_albedo_alpha, G_material, G_normal[cur], G_emission_alpha, G_depth)
//                                       GIGBufferStage
//   shading_LUT                         GenerateShadingLUT at init
// history_diffuse_radiance_without_emission was cleared by GIDenoiseStage and is rewritten here
// on every on-film pixel. While GIDenoiseStage is switched off, none of its commands is
// recorded (as for every stage module, gi_stage_base.h): radiance keeps the last composed
// image and the frame counts no pixels. The DI_ / II_NoTemporalDenoising switches only remove
// the history from TemporalDenoiseLighting; the copies and FinalComposition still run.
//
// Non-finite statistics. While arg0 != 0 (GIDenoiseStage: Debug builds), a pixel counts
// into gCounters[GI_COUNTER_STAT_NONFINITE_PIXELS] if a component of either value this kernel
// writes for it is NaN or +-Inf: radiance.rgb (the terms switched on, i.e. what the tonemap pass
// reads) or history_diffuse_radiance_without_emission (direct + indirect diffuse and coverage,
// read by the next frame's direct and probe stages). The values are tested as computed in fp32 before the
// RGBA16F store; both are written unchanged (no sanitising), so the counter reports what
// reaches the textures and the output is the same with and without counting. Off-film lanes
// count nothing. One atomic per wave: every lane, also the off-film ones, reaches the ballot,
// and the uniform arg0 branch keeps it in uniform control flow. GIClearCounters clears the
// counter every frame; SSRCGIPass reads it back 2 frames later and warns in the root panel.

// Roughness thresholds of the 3-level reflection blend.
static const float kLowRoughnessThreshold = 0.2f;
static const float kMidRoughnessThreshold = 0.4f;

// Composes the on-film pixel DispatchID and writes radiance and
// history_diffuse_radiance_without_emission. Returns true if a component of a value written is
// non-finite (statistics, see above).
bool giFinalComposePixel(CameraDescription C, uint2 DispatchID)
{
    const int3 Location = int3(int2(DispatchID), 0);

    const float3 ViewDirection = -NDC2ToCameraDirection(C, FilmToNDC2(C, float2(DispatchID) + 0.5f));
    const GIMaterial M = FetchMaterial(C, DispatchID);
    const float3 DiffuseCompensation = giDiffuseCompensation(M, ViewDirection);

    const float3 DirectIllumination = GetDirectIlluminationTexture(C).Load(Location).rgb;
    const float3 IndirectIllumination = GetIndirectIlluminationTexture(C).Load(Location).rgb;

    float4 RadianceW = float4(0.0f);
    // Alpha; forced transparent below the opaque threshold.
    RadianceW.w = GetColorTexture(C).Load(Location).a;
    if (RadianceW.w < UB.OpaqueThreshold)
        RadianceW.w = 0.0f;
    float4 VisualizeRadianceW = RadianceW;

    // 1. Direct diffuse illumination
    const float3 DiffuseBRDF = EvaluateLambertian(M.Albedo);
    const float3 DirectDiffuse = DirectIllumination * DiffuseBRDF * DiffuseCompensation;
    RadianceW.rgb += DirectDiffuse;
    if (UB.NoDirectDiffuseIllumination == 0u)
        VisualizeRadianceW.rgb += DirectDiffuse;

    // 2. Indirect diffuse illumination
    const float3 IndirectDiffuse = IndirectIllumination * DiffuseBRDF * DiffuseCompensation;
    RadianceW.rgb += IndirectDiffuse;
    if (UB.NoIndirectDiffuseIllumination == 0u)
        VisualizeRadianceW.rgb += IndirectDiffuse;

    // Intermediate result: diffuse radiance without emission (read by the screen traces and
    // SSRC_ResolveHitLightingFromScreenHistory of the next frame before GIDenoiseStage clears
    // it). Metal and glass pixels add their specular reflection as diffuse here
    // (giIndirectDiffuseAlbedo minus the diffuse albedo, 0 for the other types), so probe rays
    // that hit them see the light they pass on; radiance below does not include it.
    float4 HistoryW = RadianceW;
    const float3 SpecularAsDiffuse = giIndirectDiffuseAlbedo(M) - M.Albedo;
    HistoryW.rgb += (DirectIllumination + IndirectIllumination) * EvaluateLambertian(SpecularAsDiffuse);
    g_RW_HistoryDiffuseRadianceWithoutEmission[DispatchID] = HistoryW;
    const bool bHistoryFinite = giLightingIsFinite(HistoryW);

    // 3. Glossy / specular, split-sum approximation. Three levels from rough to smooth:
    //    below kLowRoughnessThreshold the fine reflection, up to kMidRoughnessThreshold a blend of
    //    fine and fallback, above it the fallback reflection alone.
    float3 Glossy = float3(0.0f);
    {
        float3 Reflection = float3(0.0f);
        float4 FallbackReflection = g_RWFallbackReflectionTexture[DispatchID];
        // The hemispherical incoming radiance approximated as a constant.
        const float3 DirectRadiance = DirectIllumination / PI;
        FallbackReflection.rgb += DirectRadiance;
        // Pixels rougher than UB.Reflection_MaxRoughness have no fine reflection
        // (SpawnReflectionRays spawns no ray for them) and use the screen probe fallback alone.
        if (M.Roughness < kMidRoughnessThreshold && M.Roughness <= UB.Reflection_MaxRoughness)
        {
            const float4 FineReflection = g_RWReflectionTexture[DispatchID];
            float MixFactor = saturate((M.Roughness - kLowRoughnessThreshold) /
                                       (kMidRoughnessThreshold - kLowRoughnessThreshold));
            const float WX = FallbackReflection.w * MixFactor;
            const float WY = FineReflection.w * (1.0f - MixFactor);
            MixFactor = WX / max(WX + WY, 1e-4f);
            Reflection = lerp(FineReflection.rgb, FallbackReflection.rgb, MixFactor);
        }
        else
        {
            Reflection = FallbackReflection.rgb;
        }
        const float2 LUT = g_ShadingLUTTexture.SampleLevel(
            g_LinearClampSampler, float2(saturate(dot(M.Normal, ViewDirection)), M.Roughness), 0.0f).xy;
        const float3 SpecularAlbedo = giSpecularAlbedo(M, LUT);
        Glossy = SpecularAlbedo * Reflection;
    }
    RadianceW.rgb += Glossy;
    if (UB.NoReflection == 0u)
        VisualizeRadianceW.rgb += Glossy;

    // 4. Emission
    const float3 Emission = GetEmissionAlphaTexture(C).Load(Location).rgb;
    RadianceW.rgb += Emission;
    VisualizeRadianceW.rgb += Emission;

    // 5. Constant sky on empty pixels (lod 0; ignored by EvaluateSkyRadiance).
    const bool bEmpty = GetDepthTexture(C).Load(Location).r == 0.0f;
    if (bEmpty)
    {
        const float3 SkyRadiance = EvaluateSkyRadiance(ViewDirection, 0.0f);
        RadianceW.rgb += SkyRadiance;
        VisualizeRadianceW.rgb += SkyRadiance;
    }

    const float4 Radiance = float4(VisualizeRadianceW.rgb, 1.0f);
    GetRWRadianceTexture(C)[DispatchID] = Radiance;
    return !(bHistoryFinite && giLightingIsFinite(Radiance));
}

[shader("compute")]
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void FinalComposition(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 DispatchID = dispatchThreadID.xy;
    CameraDescription C = GetCameraDescription();
    bool bNonFinite = false;
    if (!IsOutOfFilm(C, DispatchID))
        bNonFinite = giFinalComposePixel(C, DispatchID);

    // Non-finite statistics (Debug builds): one InterlockedAdd per wave.
    if (pc.arg0 != 0u)
    {
        const uint WaveNonFiniteCount = WaveActiveCountBits(bNonFinite);
        if (WaveIsFirstLane() && WaveNonFiniteCount > 0u)
            InterlockedAdd(gCounters[GI_COUNTER_STAT_NONFINITE_PIXELS], WaveNonFiniteCount);
    }
}
