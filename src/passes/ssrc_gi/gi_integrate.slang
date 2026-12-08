// Integrate stage kernels (GIIntegrateStage). Entries:
//   SSRC_Integrate   T x T, direct, ceil(W / 16) x ceil(H / 16) groups (80 x 45 at 720p,
//                    UB.TileDimensions), one thread per pixel: diffuse indirect
//                    irradiance interpolated from the neighbouring screen probes ->
//                    indirect_illumination[cur], and the low-frequency specular fallback ->
//                    fallback_reflection[cur]
//   FixupIndirectRadianceHoles
//                    S x S, direct, ceil(W / 8) x ceil(H / 8) groups (160 x 90),
//                    one thread per pixel, 3 rounds (arg0 = round, not read): holes of
//                    indirect_illumination[cur] (alpha 0) filled from their 4 neighbours ->
//                    filtered_indirect_illumination (copied back into [cur] by the stage)
//
// Every pipeline is created with requiredSubgroupSize = 32 (gi_kernels.h); no kernel here uses
// wave intrinsics (thread group classes TxT and SxS). SSRC_Integrate has no push constants.

#include "gi_constants.h"

import gi_bindings;
import gi_common;     // GetCameraDescription, IsOutOfFilm, RecoverWorldSpacePosition, texture
                      // getters, FetchMaterial
import gi_material;   // GIMaterial, calculateGGXSpecularDirection
import octahedral;    // unitVectorToHemiOctahedron01A
import gi_probes;     // ProbeHeader, SSRC_SampleData, CalculateSSRCSampleWeights,
                      // GetScreenProbeHeader, GetScreenProbeSHCoefficients,
                      // SSRC_PADDED_PROBE_TEXTURE_SIZE
import spherical_harmonics; // shGetCoefficientsClampedCosineCone
import onb;           // ONB, buildONB

// ---------------------------------------------------------------------------------------------
// Probe lookups
// ---------------------------------------------------------------------------------------------

// Irradiance of the probe's SH2 (probe_irradiance = band 0, probe_SH_coefficients_R/G/B = bands
// 1 - 2, written by SSRC_FilterProbes) for the clamped cosine lobe around `normal`, restricted
// to the bent cone of the ambient occlusion ao (1 = unoccluded: a hemisphere). Modified from
// AMD Capsaicin GI-1.0. Same irradiance convention as direct_illumination: FinalComposition
// multiplies it by Albedo / PI.
float3 ProbeIntegrateBentCone(float3 normal, float ao, int2 ProbeIndex)
{
    float ClampedCosineSH[9];
    shGetCoefficientsClampedCosineCone(normal, acos(sqrt(saturate(1.0f - ao))), ClampedCosineSH);

    float3 irradiance = float3(0.0f);
    float3 ProbeSH[9];
    GetScreenProbeSHCoefficients(ProbeIndex, ProbeSH);
    for (uint i = 0u; i < 9u; ++i)
        irradiance += ClampedCosineSH[i] * ProbeSH[i];

    return max(irradiance, float3(0.0f));
}

// Bilinear sample of the probe's padded 10 x 10 block of probe_sample_color in the probe-local
// direction LocalDirection (z = along the probe normal, upper hemisphere). SSRC_PadProbeTextureEdges
// fills the block with the probe's unfiltered probe_color[cur] texels (interior) and
// repeats the nearest edge texel into the 1-texel border, so the 2 x 2 footprint (positions
// in [10 P + 1, 10 P + 9]) never reads a neighbouring probe.
float4 SampleScreenProbeRadianceDepth(int2 ProbeIndex, float3 LocalDirection)
{
    const float2 TexelPosition = float(SSRC_PROBE_TEXTURE_SIZE) * unitVectorToHemiOctahedron01A(LocalDirection);
    const float2 AtlasPosition = TexelPosition + float2(ProbeIndex * SSRC_PADDED_PROBE_TEXTURE_SIZE) + float2(1.0f);
    uint2 Dimensions;
    g_ProbeSampleColorTexture.GetDimensions(Dimensions.x, Dimensions.y);
    const float2 AtlasUV = AtlasPosition / float2(Dimensions);
    return g_ProbeSampleColorTexture.SampleLevel(g_LinearClampSampler, AtlasUV, 0.0f);
}

// ---------------------------------------------------------------------------------------------
// SSRC_Integrate
// ---------------------------------------------------------------------------------------------
// Per pixel with geometry (G_filtered_depth[cur] > 0):
//   1. CalculateSSRCSampleWeights (gi_probes): the 2 x 2 neighbouring uniform probes (adaptive
//      probes replace corners whose weight is <= 0.01), weighted bilinearly in screen space and
//      by depth (distance of the probe's surface point to the pixel's tangent plane) and normal
//      consistency; then normalised by max(sum, 0.01).
//   2. If the normalised weights sum to more than 0.99 (some probe has a usable weight):
//        indirect_illumination[cur] = (sum_i w_i * ProbeIntegrateBentCone(N, AO = 1, probe_i), 1)
//        fallback_reflection[cur]   = (sum_i w_i * probe_i radiance in the GGX specular peak
//                                      direction, for probes that see it in their hemisphere, 1)
//      otherwise (every weight ~0: probes occluded or across a geometry edge):
//        indirect_illumination[cur] = 0, alpha 0 marks the hole for FixupIndirectRadianceHoles
//        fallback_reflection[cur]   = (0, 0, 0, 1)
// Empty pixels (filtered depth 0) get indirect = 0 and fallback_reflection = 0 (alpha 0).
// AO is a constant 1 (SSAO is a TODO); the high-frequency and near-field terms are a constant 0.
//
// Readers: FixupIndirectRadianceHoles fills the holes of indirect_illumination[cur] (a filled
// hole gets alpha <= 0.25), TemporalDenoiseLighting denoises the result, GIDenoiseStage copies
// it back, and FinalComposition composes it while UB.NoIndirectDiffuseIllumination is 0 and
// reads fallback_reflection[cur] for the reflection term (shown only while UB.NoReflection is
// 0, i.e. while the reflection stage is active and reflection_enabled is true;
// TemporalDenoiseReflection denoises it first).
//
// Notes:
//   - IsOutOfFilm guard: the dispatch is rounded up to multiples of 16.
//   - Material: GIMaterial from the GI G-buffer (gi_common FetchMaterial); M.Roughness is the
//     perceptual roughness calculateGGXSpecularDirection expects.
[shader("compute")]
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void SSRC_Integrate(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 DispatchID = dispatchThreadID.xy;
    CameraDescription C = GetCameraDescription();
    if (IsOutOfFilm(C, DispatchID))
        return;

    const int2 TexCoords = int2(DispatchID);
    const int3 Location = int3(TexCoords, 0);
    float4 IndirectIllumination = float4(0.0f);
    float4 FallbackReflection = float4(0.0f);

    const float LinearDepth = GetFilteredDepthTexture(C).Load(Location);
    if (LinearDepth > 0.0f)
    {
        const float3 WorldPosition = RecoverWorldSpacePosition(C, float2(TexCoords) + 0.5f, LinearDepth);
        const float3 Normal = normalize(2.0f * GetNormalTexture(C).Load(Location).xyz - 1.0f);
        const GIMaterial M = FetchMaterial(C, DispatchID);
        const float3 ViewDirection = normalize(C.Position - WorldPosition);

        SSRC_SampleData Sample;
        CalculateSSRCSampleWeights(float2(TexCoords) + 0.5f, WorldPosition, LinearDepth, Normal, true, Sample);

        ProbeHeader Headers[4];
        float3 ProbeTangents[4];
        float3 ProbeBitangents[4];
        for (int i = 0; i < 4; i++)
        {
            Headers[i] = GetScreenProbeHeader(Sample.Index[i]);
            const ONB ProbeBasis = buildONB(Headers[i].Normal);
            ProbeTangents[i] = ProbeBasis.u;
            ProbeBitangents[i] = ProbeBasis.v;
        }
        // Normalize weights
        Sample.Weights /= max(dot(Sample.Weights, float4(1.0f)), 0.01f);
        if (dot(Sample.Weights, float4(1.0f)) > 0.99f)
        {
            // TODO: SSAO for enhanced visual quality
            const float AO = 1.0f;
            const float3 ReflectionDirection = calculateGGXSpecularDirection(Normal, ViewDirection, M.Roughness);

            // LowFreq-Diffuse shading
            float3 LowFreq_Diffuse = float3(0.0f);
            [unroll]
            for (int CornerIndex = 0; CornerIndex < 4; CornerIndex++)
            {
                if (Sample.Weights[CornerIndex] > 0.0f)
                {
                    const float3 Irradiance = ProbeIntegrateBentCone(Normal, AO, Sample.Index[CornerIndex]);
                    const float3 WeightedIrradiance = Irradiance * Sample.Weights[CornerIndex];
                    LowFreq_Diffuse += WeightedIrradiance * AO;
                }
            }

            // Use radiance values from probes directly for low frequency specular
            float3 LowFreq_Specular = float3(0.0f);
            for (int CornerIndex = 0; CornerIndex < 4; CornerIndex++)
            {
                if (Sample.Weights[CornerIndex] > 0.0f)
                {
                    const float3 LocalReflectionDirection = float3(
                        dot(ProbeTangents[CornerIndex], ReflectionDirection),
                        dot(ProbeBitangents[CornerIndex], ReflectionDirection),
                        dot(Headers[CornerIndex].Normal, ReflectionDirection));
                    if (LocalReflectionDirection.z > 0.0f)
                    {
                        const float4 RadianceDepth =
                            SampleScreenProbeRadianceDepth(Sample.Index[CornerIndex], LocalReflectionDirection);
                        LowFreq_Specular += RadianceDepth.xyz * Sample.Weights[CornerIndex];
                    }
                }
            }

            const float3 HighFreq_Diffuse = float3(0.0f);

            // Composite final lighting
            const float3 FarFieldIrradiance = HighFreq_Diffuse + LowFreq_Diffuse;
            const float3 NearFieldIrradiance = float3(0.0f);
            FallbackReflection = float4(LowFreq_Specular * AO, 1.0f);

            IndirectIllumination = float4(FarFieldIrradiance + NearFieldIrradiance, 1.0f);
        }
        // else: failed, a fallback is needed (alpha 0: hole for FixupIndirectRadianceHoles)
        FallbackReflection.w = 1.0f;
    }
    GetRWIndirectIlluminationTexture(C)[DispatchID] = IndirectIllumination;
    g_RWFallbackReflectionTexture[DispatchID] = FallbackReflection;
}

// ---------------------------------------------------------------------------------------------
// FixupIndirectRadianceHoles
// ---------------------------------------------------------------------------------------------
// S x S, direct, ceil(W / 8) x ceil(H / 8) groups (160 x 90 at 720p, UB.SmallTileDimensions),
// one thread per pixel, recorded 3 times. Fills the holes SSRC_Integrate left, where the
// probes are fully occluded.
//
// A hole is a pixel with geometry (G_filtered_depth[cur] > 0) whose indirect_illumination[cur]
// alpha is 0: SSRC_Integrate writes (0, 0, 0, 0) there when the normalised probe weights do not
// sum to more than 0.99, i.e. no neighbouring probe has a usable weight, and alpha 1
// on every other pixel with geometry. Every other pixel returns without writing.
//
// For a hole, each of the 4 direct neighbours (left, right, up, down; skipped outside the screen
// or without geometry) with depth weight w = GetFilterPositionWeight(neighbour depth, depth, 2)
// (a loose relative depth test) and value (rgb, a) from indirect_illumination[cur] adds
//   Fixup += w * (a * rgb, a),   SumWeight += w
// (a neighbour that is a hole itself adds to SumWeight only). If SumWeight > 1e-3 and
// Fixup.a > 1e-3, the hole gets
//   filtered_indirect_illumination = (Fixup.rgb / Fixup.a, min(Fixup.a / SumWeight, 2) * 0.25)
// i.e. the alpha-weighted neighbour mean, with a sample count of at most 0.25
// (every neighbour alpha is at most 1) so that TemporalDenoiseLighting does not keep it
// long. Otherwise the pixel stays a hole.
//
// Rounds (GIIntegrateStage): a copy before the first round copies indirect[cur] ->
// filtered_indirect, each round reads indirect[cur] and writes only the holes it can fill into
// filtered_indirect, and the copy after the round brings the result back into indirect[cur]. A
// filled hole has alpha > 0, so later rounds leave it alone; a hole whose 4 neighbours are all
// holes is filled in a later round from the neighbours filled before. Three rounds fill holes up
// to 3 pixels from a covered pixel (along a chain of direct neighbours with similar depth).
// Pixels the reads and the write touch are in different images, so the result does not depend
// on the order in which workgroups run.
//
// Push constant arg0 = round (0, 1, 2). The rounds differ neither in resources nor in
// constants, so the body does not read arg0 and needs no per-round specialisation.
//
// Notes:
//   - IsOutOfFilm guard: the dispatch is rounded up to multiples of 8.
//   - The neighbour block is one function called in the order left, right, up, down, so the
//     sums are always accumulated in that order. Its bounds test checks both coordinates.

// Same as gi_direct / gi_reflection (the GI kernel files are compiled separately).
// Similar to Lumen
float GetFilterPositionWeight(float NeighborLinearDepth, float LinearDepth, float Factor = 2000.0f)
{
    float DepthDifference = abs(NeighborLinearDepth - LinearDepth);
    float RelativeDepthDifference = DepthDifference / LinearDepth;
    return exp2(-Factor * (RelativeDepthDifference * RelativeDepthDifference));
}

// One neighbour block of FixupIndirectRadianceHoles. Depth > 0 is the hole's filtered depth.
void AccumulateFixupNeighbor(CameraDescription C, int2 NeighborCoords, float Depth, float DiffScale,
                             inout float4 FixupRadiance, inout float SumWeight)
{
    if (IsOutOfFilm(C, NeighborCoords))
        return;
    const float NeighborDepth = GetFilteredDepthTexture(C).Load(int3(NeighborCoords, 0));
    if (NeighborDepth > 0.0f)
    {
        const float DepthDistance = GetFilterPositionWeight(NeighborDepth, Depth, DiffScale);
        const float Weight = DepthDistance;
        const float4 NeighborRadiance = GetIndirectIlluminationTexture(C).Load(int3(NeighborCoords, 0));
        FixupRadiance += Weight * float4(NeighborRadiance.w * NeighborRadiance.rgb, NeighborRadiance.w);
        SumWeight += Weight;
    }
}

[shader("compute")]
[numthreads(SMALL_TILE_SIZE, SMALL_TILE_SIZE, 1)]
void FixupIndirectRadianceHoles(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 DispatchID = dispatchThreadID.xy;
    CameraDescription C = GetCameraDescription();
    if (IsOutOfFilm(C, DispatchID))
        return;

    const float Depth = GetFilteredDepthTexture(C).Load(int3(int2(DispatchID), 0));
    if (Depth == 0.0f)
        return;
    const float4 OriginalRadiance = GetIndirectIlluminationTexture(C).Load(int3(int2(DispatchID), 0));
    if (OriginalRadiance.w > 0.0f)
        return; // No need to fixup

    const int2 PixelCoords = int2(DispatchID);
    float4 FixupRadiance = float4(0.0f);
    float SumWeight = 0.0f;
    // Set a loose threshold for depth difference
    const float DiffScale = 2.0f;
    AccumulateFixupNeighbor(C, PixelCoords + int2(-1, 0), Depth, DiffScale, FixupRadiance, SumWeight); // Left
    AccumulateFixupNeighbor(C, PixelCoords + int2(1, 0), Depth, DiffScale, FixupRadiance, SumWeight);  // Right
    AccumulateFixupNeighbor(C, PixelCoords + int2(0, -1), Depth, DiffScale, FixupRadiance, SumWeight); // Up
    AccumulateFixupNeighbor(C, PixelCoords + int2(0, 1), Depth, DiffScale, FixupRadiance, SumWeight);  // Down

    // Fixup if possible
    if (SumWeight > 1e-3f && FixupRadiance.w > 1e-3f)
    {
        const float FixupSampleCount = FixupRadiance.w / SumWeight;
        FixupRadiance.rgb /= FixupRadiance.w;
        // Decay the sample count to less than 1/2 as we dont want it to be kept a long time with
        // temporal denoising
        FixupRadiance.w = min(FixupSampleCount, 2.0f) * 0.25f;
        // Write to output
        GetRWFilteredIndirectIlluminationTexture(C)[DispatchID] = FixupRadiance;
    }
}
