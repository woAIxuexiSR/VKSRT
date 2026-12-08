// Direct lighting kernels (GIDirectStage). Entries:
//   UpdateLightHeaders  W, one thread per light (ceil(NumLights / 32) groups): GI_Light_Buffer
//                       entry + this frame's light grid cascades -> packed header in g_LightBuffer
//   InjectLights        W, one thread per light grid cell (3 x 16^3 = 12288 cells, 384
//                       groups): up to LIGHT_GRID_MAX_NUM_GRID_LIGHTS lights per cell (A-Res
//                       reservoir) -> grid light count / offset / list and reservoir weight
//   SampleLightRays     T x T, one thread per pixel (80 x 45 groups at 720p): resamples
//                       one light of the pixel's light grid cell -> one shadow ray appended to
//                       the ray queue (list 0, RAY_TO_TRACE_COUNT_0) and the DI ray buffers
//   TraceRaysInScreenSpace
//                       W, indirect DI_SSRT, one thread per ray of list p (push constant
//                       arg0 = p, arg1 = 0): near HZB screen trace -> ray_to_trace_flags (hit
//                       bit + hit distance, or the continuation distance on a miss)
//   CompactRayTraces    W, indirect, one thread per ray of list p (arg0 = p): rays without the
//                       hit bit -> list p + 1 (RAY_TO_TRACE_COUNT_{p+1}). One pipeline, owned
//                       by SSRCGIPass and shared by the direct, probe and reflection rays
//   TraceShadowRays     W, indirect DI_SHADOW, one thread per ray of list p (arg0 = p):
//                       ray query visibility test -> ray_to_trace_flags (hit bit + distance)
//   ResolveDirectLighting
//                       W, indirect DI_RESOLVE, one thread per ray before compaction
//                       (RAY_COUNT): shadow test + stored light sample -> direct_illumination[cur]
//   SpatialFilterDirectIllumination
//                       T x T, one thread per pixel, recorded twice (arg0 = round 0 / 1):
//                       2-round a-trous filter, direct_illumination[cur] ->
//                       filtered_direct_illumination -> direct_illumination[cur]
// Every pipeline is created with requiredSubgroupSize = 32 and, for the W kernels, full
// subgroups (gi_kernels.h). Wave intrinsics: SampleLightRays (the 16 x 16 group has no
// full-subgroup guarantee, so nothing there depends on the lane <-> pixel mapping or on a full
// wave), and CompactRayTraces (one atomic per wave; correct for any subgroup split as well).

#include "gi_constants.h"

import gi_bindings;
import gi_bluenoise;   // BlueNoise_Sample1D, BlueNoise_Sample2D
import gi_common;      // GetNumLights, IsInvalid, camera / film helpers, ray queue, FetchMaterial
import packing;        // packUnorm16x2, unpackUnorm16x2, packFp16NonNeg, unpackFp16x4
import gi_lightgrid;   // Light, header packing, cascade lookup, light sampling
import gi_material;    // GIMaterial
import math_utils;     // PI, TWO_PI, saturateDown, rgbAverage
import rng;            // Random, makeRandom
import gi_raytrace;    // giTraceOccluded
import gi_ssrt;        // traceRaysInScreenSpace, MODE_DI, GetScreenTraceBiasedOrigin

// arg0 = compaction parity p (TraceRaysInScreenSpace, CompactRayTraces, TraceShadowRays) or the
// filter round (SpatialFilterDirectIllumination), arg1 = SSRT "do not trace" flag
// (TraceRaysInScreenSpace, always 0 for direct lighting: with use_ssrt off the dispatch is
// skipped). The other entries of this file use no push constants.
[[vk::push_constant]]
GIPushConstants pc;

// ---------------------------------------------------------------------------------------------
// UpdateLightHeaders
// ---------------------------------------------------------------------------------------------
// Rewrites every light header each frame: the light grid cascades follow the camera and are
// jittered per frame (SSRCGIPass writes UB.LightGrid_GridCascadeMin/Max and
// UB.LightGrid_GridSize before GIDirectStage), so the grid index and local position of a light
// change even though the scene is static.
//   index 0 (sky):       Type = SKY, Intensity = average luminance of the sky over the six axis
//                        directions * PI = rgbAverage(UB.SkyRadiance) * PI (constant sky)
//   index >= 1 (area):   center = (V0 + V1 + V2) / 3, GridIndex = finest cascade cell holding
//                        it, LocalPosition = (center - cell min) / cell size (4 bits per axis),
//                        Intensity = rgbAverage(Radiance) * Area, Normal = geometric normal
//                        (7 + 7 bit octahedral); invalid if no cascade contains the center
//
// Notes:
//   - Light index layout: 0 = sky, 1..N = the emissive triangles (GI_Light_Buffer). GI has no
//     directional light.
//   - Area: GILightData.Area, computed on the CPU (0.5 |cross(V1 - V0, V2 - V0)|); the normal
//     is GetTriangleLightNormal.
//   - A triangle whose GILightData.Luminance is 0 is marked invalid without touching its
//     vertices. The CPU writes Luminance 0 for degenerate triangles (area < 1e-12), whose
//     normalize(cross(...)) would be NaN; an emitter with zero radiance has intensity 0 and would
//     never pass the injection threshold either way.
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void UpdateLightHeaders(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint DispatchID = dispatchThreadID.x;
    const uint NumLights = uint(GetNumLights());
    if (DispatchID >= NumLights)
        return;
    const uint LightIndex = DispatchID;
    GILightData LD = FetchLightDetails(LightIndex);
    Light L = MakeEmptyLight();
    L.Type = LIGHT_TYPE_AREA;
    if (DispatchID == 0u)
    {
        L.Type = LIGHT_TYPE_SKY;
        float SumLuminance = 0.0f;
        // Sample the average radiance of all faces of the sky box (constant sky: every face
        // returns UB.SkyRadiance)
        for (int i = 0; i < 6; i++)
        {
            float3 Direction = GetSkyBoxDirection(i);
            float3 Radiance = EvaluateSkyRadiance(Direction, 99.0f);
            SumLuminance += rgbAverage(Radiance);
        }
        L.Intensity = SumLuminance / 6.0f * PI;
    }
    else if (!(LD.Luminance > 0.0f))
    {
        // Degenerate (or non-emitting) triangle
        L.bInvalid = true;
    }
    else
    {
        float3 WorldCenter = (LD.V0 + LD.V1 + LD.V2) / 3.0f;
        uint4 GridIndex = LightGrid_GetGridIndex(WorldCenter);
        if (!IsInvalid(GridIndex.w))
        {
            float GridSize;
            float3 GridMin = LightGrid_GetGridBounds(GridIndex, GridSize);
            float3 LocalCenter = saturateDown((WorldCenter - GridMin) / GridSize);
            L.Intensity = rgbAverage(LD.Radiance) * LD.Area;
            L.GridIndex = int4(GridIndex);
            L.LocalPosition = LocalCenter;
            L.Normal = GetTriangleLightNormal(LD);
        }
        else
        {
            L.bInvalid = true;
        }
    }
    WriteLightHeader(LightIndex, L);
}

// ---------------------------------------------------------------------------------------------
// InjectLights
// ---------------------------------------------------------------------------------------------
// One thread per cell of the cascaded light grid (DispatchID = x + y R + z R^2 + cascade R^3).
// Every thread walks all light headers and estimates each light's contribution to the cell with
// the point light approximation EstimateLightGridContribution (sky: its intensity; triangle:
// Intensity * |cos| / max(d^2, 1e-6) from the quantized light center to the cell center). A light
// enters the cell if w = log2(estimate + 1) >= UB.LightGrid_MinLightContributionForInjection.
// The first LIGHT_GRID_MAX_NUM_GRID_LIGHTS (8) entries go straight into the reservoir; after
// that, A-Res weighted sampling without replacement keeps 8 (keys u / w, u stratified per slot).
// Outputs per cell:
//   g_LightGrid_GridReservoirWeightBuffer[cell]  sum of all entering weights / sum of the kept
//                                                weights (compensates overflowed lights)
//   g_LightGrid_GridLightListOffsetBuffer[cell]  first entry in g_LightGrid_GridLightListBuffer,
//                                                allocated with gCounters[LIGHT_GRID_LIST_ALLOCATOR]
//                                                (cleared by GIClearCounters)
//   g_LightGrid_GridLightCountBuffer[cell]       number of kept lights (<= 8)
//   g_LightGrid_GridLightListBuffer[offset + i]  their light indices
//
// Notes:
//   - The triangle cosine inside EstimateLightGridContribution is abs(dot(...)): VKSRT emitters
//     are two-sided (gi_lightgrid).
//   - A cell without any entering light gets reservoir weight 0 instead of 0 / 0 (NaN).
//   - An invalid header (bInvalid) gets weight 0 before its contribution is estimated, in the
//     A-Res loop too, so a possibly NaN estimate is never computed for it.
//   - The list clamp min(n, LightGrid_MaxNumEntries - base) cannot underflow: a base at or past
//     the capacity keeps 0 lights. Never reached with the default sizes (12288 cells x 8 =
//     LightGrid_MaxNumEntries).
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void InjectLights(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint DispatchID = dispatchThreadID.x;
    const uint NumLights = uint(GetNumLights());
    uint4 GridIndex = LightGrid_GetGridIndex(DispatchID);
    if (GridIndex.w >= UB.LightGrid_NumGridCascades)
        return;
    float3 GridMin;
    float GridSize;
    GridMin = LightGrid_GetGridBounds(GridIndex, GridSize);
    float GridLightU[LIGHT_GRID_MAX_NUM_GRID_LIGHTS];
    uint  GridLightIndices[LIGHT_GRID_MAX_NUM_GRID_LIGHTS];
    float GridLightWeights[LIGHT_GRID_MAX_NUM_GRID_LIGHTS];
    float GridLightWeightSum = 0.0f;
    // Scatter random numbers for RIS.
    Random rng = makeRandom(9918293u + DispatchID, uint(UB.FrameIndex));
    [ForceUnroll]
    for (uint i = 0u; i < uint(LIGHT_GRID_MAX_NUM_GRID_LIGHTS); i++)
    {
        GridLightU[i] = saturateDown((float(i) + rng.rand()) / float(LIGHT_GRID_MAX_NUM_GRID_LIGHTS));
        GridLightIndices[i] = INVALID_U32;
        GridLightWeights[i] = 0.0f;
    }
    uint LastLight = 0u;
    uint ActiveLightCount = 0u;
    for (; LastLight < NumLights && ActiveLightCount < uint(LIGHT_GRID_MAX_NUM_GRID_LIGHTS); LastLight++)
    {
        Light L = FetchLightHeader(LastLight);
        if (L.bInvalid)
            continue;
        float LightWeight = log2(EstimateLightGridContribution(L, GridMin, GridSize) + 1.0f);
        if (LightWeight >= UB.LightGrid_MinLightContributionForInjection)
        {
            GridLightU[ActiveLightCount] *= 1.0f / LightWeight;
            GridLightIndices[ActiveLightCount] = LastLight;
            GridLightWeights[ActiveLightCount] = LightWeight;
            GridLightWeightSum += LightWeight;
            ActiveLightCount++;
        }
    }
    float InjectedLightWeightSum = GridLightWeightSum;
    // A-Res algorithm, see: https://www.sciencedirect.com/science/article/pii/S002001900500298X
    // Sampling without replacement using LightWeight as target pdf (in case overflow happens).
    // O(MxN) Brute force algorithm. Assume that there're not many lights.
    for (uint LightIndex = LastLight; LightIndex < NumLights; LightIndex++)
    {
        Light L = FetchLightHeader(LightIndex);
        float LightWeight = L.bInvalid ? 0.0f : log2(EstimateLightGridContribution(L, GridMin, GridSize) + 1.0f);
        if (LightWeight >= UB.LightGrid_MinLightContributionForInjection)
        {
            float NewGridLightWeightSum = GridLightWeightSum + LightWeight;
            float LightU = rng.rand() / LightWeight;
            uint MinLightIndex = 0u;
            for (uint i = 1u; i < uint(LIGHT_GRID_MAX_NUM_GRID_LIGHTS); i++)
            {
                if (GridLightU[i] < GridLightU[MinLightIndex])
                {
                    MinLightIndex = i;
                }
            }
            if (LightU < GridLightU[MinLightIndex])
            {
                GridLightU[MinLightIndex] = LightU;
                GridLightIndices[MinLightIndex] = LightIndex;
                InjectedLightWeightSum += LightWeight - GridLightWeights[MinLightIndex];
                GridLightWeights[MinLightIndex] = LightWeight;
            }
            GridLightWeightSum = NewGridLightWeightSum;
        }
    }
    // Keep a weight for a simple approximation of overflowed lighting (if that happened).
    // No light entered the cell -> 0 instead of 0 / 0.
    g_LightGrid_GridReservoirWeightBuffer[DispatchID] =
        InjectedLightWeightSum > 0.0f ? GridLightWeightSum / InjectedLightWeightSum : 0.0f;
    uint NumGridLights = 0u;
    [ForceUnroll]
    for (uint i = 0u; i < uint(LIGHT_GRID_MAX_NUM_GRID_LIGHTS); i++)
    {
        if (GridLightIndices[i] != INVALID_U32)
        {
            NumGridLights++;
        }
    }
    uint LightGridListIndexBase = 0u;
    InterlockedAdd(gCounters[GI_COUNTER_LIGHT_GRID_LIST_ALLOCATOR], NumGridLights, LightGridListIndexBase);
    g_LightGrid_GridLightListOffsetBuffer[DispatchID] = LightGridListIndexBase;
    // Clamp the number of lights to avoid overflowing the list buffer
    const uint MaxNumEntries = UB.LightGrid_MaxNumEntries;
    NumGridLights = LightGridListIndexBase < MaxNumEntries ? min(NumGridLights, MaxNumEntries - LightGridListIndexBase) : 0u;
    g_LightGrid_GridLightCountBuffer[DispatchID] = NumGridLights;
    for (uint i = 0u; i < NumGridLights; i++)
    {
        uint LightGridListIndex = LightGridListIndexBase + i;
        g_LightGrid_GridLightListBuffer[LightGridListIndex] = GridLightIndices[i];
    }
}

// ---------------------------------------------------------------------------------------------
// SampleLightRays
// ---------------------------------------------------------------------------------------------
// One thread per pixel (16 x 16 groups, one per screen tile). For a pixel with geometry inside
// the light grid:
//   1. Cooperative sampling: in each round the lanes of the wave whose light grid cell has the
//      smallest index (WaveActiveMin) resample the lights of that cell; the other lanes wait.
//      A tile usually falls into a single cell, so the cell reads are shared by the whole wave.
//      At most 16 rounds; pixels still unsampled after that get no ray.
//   2. Resampling within the cell: every light of the cell list gets one sample from
//      SampleLightDiffuseWithCosineWeight (gi_lightgrid): triangle = uniform area sample by
//      folding the unit square, area pdf 1 / Area converted to the solid angle pdf
//      d^2 / (Area |cos_L|), contribution Radiance saturate(cos_R) (no cos_L factor: the pdf
//      already holds it, see gi_lightgrid); sky = cosine hemisphere.
//      Weight log2(rgbAverage(Radiance / Pdf) + 1); one sample is kept with
//      probability weight / sum (streaming reservoir, one uniform U).
//   3. The kept sample's contribution is Radiance / Pdf * GridReservoirWeight * sum / weight
//      (GridReservoirWeight compensates the lights InjectLights dropped from a full cell).
//   4. One shadow ray per pixel with a valid sample, appended with one atomic per wave:
//      ray queue     direction (octahedral unorm16x2), flags = 0 (TMin 0, no hit), UV position
//                    (unorm16x2 of FilmPosition / FilmDimensions; the origin is recovered from
//                    it and the filtered depth by the consumers, so ray_to_trace_origin is not
//                    written), list 0 entry = ray index (gCounters[RAY_TO_TRACE_COUNT_0])
//      DI rays       occlusion threshold d = |P - Origin| (sky: UB.RT_MaxTraceDistance) and the
//                    contribution (fp16 x 4, A = 1)
//    The shadow test passes when the hit distance exceeds d x lerp(DI_OcclusionThresholdMinFactor,
//    DI_OcclusionThresholdMaxFactor, blue noise) (0.97 / 0.99). The factor is applied where the
//    threshold is consumed (GetDIShadowTestDistance); this kernel stores d itself.
//
// Notes:
//   - Uniform control flow for the wave operations. Without guaranteed reconvergence after
//     divergent exits, WaveActiveMin / WaveActiveAllTrue in the loop and the append
//     (WaveActiveCountBits ... WaveReadLaneFirst) could see a split set of lanes. So every lane
//     stays in the kernel: lanes outside the film and empty pixels (filtered depth 0) start with
//     bSampled = true (exactly like pixels outside the light grid) and request no ray, and the
//     append runs at the top level of the kernel with bWantsRay as the ballot predicate. The
//     result does not depend on which lanes share a subgroup or whether it is full.
//   - The ray index comes from the wave-aggregated InterlockedAdd on
//     gCounters[RAY_TO_TRACE_COUNT_0] (cleared by GIClearCounters); a ray whose index is
//     >= UB.MaxNumRays is not written, and the same per-wave count is added to
//     gCounters[STAT_RAYS_REQUESTED] (unclamped requests). The counter itself keeps the
//     unclamped total; GIGenerateDispatchIndirect clamps it. The DI ray buffers hold
//     max(W x H, max_num_probe_update_rays) entries and this kernel appends at most one ray per
//     pixel to an empty list, so RayIndex < W x H <= UB.MaxNumRays and the DI capacity.
//   - The triangle sample point uses blue noise: BlueNoise_Sample2D(pixel, FrameIndex,
//     dimension pair 2 + 2 i mod 8) for the i-th light of the cell, i.e. the optimized pairs
//     (2,3), (4,5), (6,7), (0,1) in turn. The resampling U is rng.rand().
//   - The sky light is ignored (Pdf = 0: the sky is treated as indirect light), so the
//     infinitely-far branch of the ray setup is kept but not reached for direct lighting.
//   - Every 1 / Pdf and 1 / weight is guarded: Radiance / Pdf only for Pdf > 0.01 (implies
//     Pdf > 0), the reservoir only accepts weights > 0 (even if
//     LightGrid_MinResampleWeightForDirectIllumiation is set to 0 or below), the kept sample
//     has Pdf > 0 and weight > 0. A cell without lights has GridReservoirWeight 0 (see InjectLights).
//   - Light details are GILightData; the light sampling takes the shading normal
//     (gi_lightgrid).
//   - fp16: packFp16NonNeg (NaN -> 0, clamp to [0, 65504]).
[shader("compute")]
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void SampleLightRays(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 DispatchID = dispatchThreadID.xy;
    CameraDescription C = GetCameraDescription();
    // No early return: lanes outside the film read texel 0 and are marked inactive (see above).
    const bool bInFilm = !IsOutOfFilm(C, DispatchID);
    const uint2 TexelCoords = bInFilm ? DispatchID : uint2(0u, 0u);
    // No need to jitter film positions (GI has no camera jitter)
    float2 FilmPosition = float2(DispatchID) + 0.5f;
    float LinearDepth = GetFilteredDepthTexture(C).Load(int3(int2(TexelCoords), 0));
    // Empty pixel: inactive, no early return
    const bool bActive = bInFilm && LinearDepth != 0.0f;
    float3 Origin = RecoverWorldSpacePosition(C, FilmPosition, LinearDepth);

    // Sample lights using light grid
    uint4 GridIndex = LightGrid_GetGridIndex(Origin);
    float GridSize;
    float3 GridMin = LightGrid_GetGridBounds(GridIndex, GridSize);
    uint WaveGridIndex1 = LightGrid_GetGridIndex1(GridIndex);

    // The light grid cascade debug view is the "light_grid_cascade" channel of
    // GIDebugVisualizeChannel (giDebugLightGridCascade, gi_debug.slang), so `debug` has one
    // writer.

    GIMaterial M = FetchMaterial(C, TexelCoords);

    float SampledLightResampleWeight = 0.0f;
    float SumResampleWeights = 0.0f;
    LightSample ReservedSample = MakeEmptyLightSample();
    uint Seed = DispatchID.x + (DispatchID.y * uint(C.FilmDimensions.x));
    Random rng = makeRandom(Seed ^ 0x51f49a7cu, uint(UB.FrameIndex));

    // Filter out invalid pixels falling outside of the light grid (and the early-out lanes)
    bool bSampled = !bActive || IsInvalid(GridIndex.w);
    int Iteration = 0;

    // A simple approximation to compensate for the lights overflowing the grid.
    float GridReservoirWeight = 0.0f;

    // Cooperative sampling. The loop condition, WaveActiveMin and the break on
    // WaveActiveAllTrue are uniform over the wave.
    while (Iteration < 16)
    {
        uint MinGridIndex1 = WaveActiveMin(bSampled ? 0x7fffffffu : WaveGridIndex1);
        // Sample lights for the pixels within the same light grid with minimum id.
        // Other threads keep idle.
        // It's likely that a tile is covered by a single light grid as light grids are large.
        // So the memory reads can be effectively broadcasted to all threads.
        if (!bSampled && WaveGridIndex1 == MinGridIndex1)
        {
            GridReservoirWeight = g_LightGrid_GridReservoirWeightBuffer[WaveGridIndex1];
            float U = rng.rand();
            uint NumGridLights = g_LightGrid_GridLightCountBuffer[WaveGridIndex1];
            uint LightGridListOffset = g_LightGrid_GridLightListOffsetBuffer[WaveGridIndex1];
            // Resample grid lights using luminance as the weight
            for (uint i = 0u; i < NumGridLights; i++)
            {
                uint LightIndex = g_LightGrid_GridLightListBuffer[LightGridListOffset + i];
                Light L = FetchLightHeader(LightIndex);
                // We have to produce a full sample of the light to accurately estimate the light contribution
                GILightData Details = FetchLightDetails(LightIndex);
                // Note: the returned sample is already cosine weighted
                float2 u2 = BlueNoise_Sample2D(DispatchID, uint(UB.FrameIndex), (2u + 2u * i) & 7u);
                LightSample Sample = SampleLightDiffuseWithCosineWeight(Origin, M.Normal, L.Type, Details, u2);
                // Ignore sky light (we regard sky light as an indirect light source due to it's
                // low frequency nature)
                if (L.Type == LIGHT_TYPE_SKY)
                    Sample.Pdf = 0.0f;
                // Clip samples with low pdf (potential fireflies)
                if (Sample.IsValid() && Sample.Pdf > 0.01f)
                {
                    // Resampling results in poor visual quality. So no RIS.
                    float LightGridWeight = 1.0f; // log2(EstimateLightGridContribution(L, GridMin, GridSize) + 1);
                    // Perception based weight (log (x + c))
                    float LightCurrWeight = log2(rgbAverage(Sample.Radiance / Sample.Pdf) + 1.0f);
                    // RIS
                    float ResampleWeight = LightCurrWeight / max(LightGridWeight, 1e-7f);
                    if (ResampleWeight > UB.LightGrid_MinResampleWeightForDirectIllumiation && ResampleWeight > 0.0f)
                    {
                        float NewSumResampleWeights = SumResampleWeights + ResampleWeight;
                        float CurrentLightU = ResampleWeight / NewSumResampleWeights;
                        if (CurrentLightU > U)
                        {
                            U /= CurrentLightU;
                            ReservedSample = Sample;
                            SampledLightResampleWeight = ResampleWeight;
                        }
                        else
                        {
                            U = (U - CurrentLightU) / max(1.0f - CurrentLightU, 1e-7f);
                        }
                        SumResampleWeights = NewSumResampleWeights;
                    }
                }
            }
            bSampled = true;
        }
        // All the pixels are sampled. Break.
        if (WaveActiveAllTrue(bSampled))
        {
            break;
        }
        Iteration++;
    }

    // Okay we have a sample for each pixel. Now encode a shadow ray for visibility testing.
    // A kept sample has Pdf > 0.01 and SampledLightResampleWeight > 0.
    const bool bWantsRay = ReservedSample.IsValid() && SampledLightResampleWeight > 0.0f;
    float3 Direction = float3(0.0f);
    float OcclusionThreshold = 0.0f;
    if (bWantsRay)
    {
        // Calculate the real sample contribution.
        // Resampling results in poor visual quality. So no RIS.
        // We just use a simple approximation (GridReservoirWeight) to compensate for all
        // the lights overflowing the grid.
        float Norm = GridReservoirWeight * SumResampleWeights / SampledLightResampleWeight;
        ReservedSample.Radiance *= Norm;
        ReservedSample.Radiance /= ReservedSample.Pdf;

        // Spawn shadow ray
        if (IsInfinitelyFarLightType(ReservedSample.LightType))
        {
            Direction = ReservedSample.Position;
            OcclusionThreshold = UB.RT_MaxTraceDistance;
        }
        else
        {
            Direction = normalize(ReservedSample.Position - Origin);
            OcclusionThreshold = length(ReservedSample.Position - Origin);
        }
    }

    // Allocate rays: one atomic per wave, in uniform control flow.
    const uint RayWarpCount = WaveActiveCountBits(bWantsRay);
    const uint RayWarpRank = WavePrefixCountBits(bWantsRay);
    uint RayIndexBase = 0u;
    if (WaveIsFirstLane() && RayWarpCount > 0u)
    {
        InterlockedAdd(gCounters[GI_COUNTER_RAY_TO_TRACE_COUNT_0], RayWarpCount, RayIndexBase);
        // Unclamped requests, compared with the capacity on the CPU
        InterlockedAdd(gCounters[GI_COUNTER_STAT_RAYS_REQUESTED], RayWarpCount);
    }
    RayIndexBase = WaveReadLaneFirst(RayIndexBase);
    const uint RayIndex = RayIndexBase + RayWarpRank;

    // A ray past the queue capacity is dropped (GIGenerateDispatchIndirect clamps the counter).
    if (bWantsRay && RayIndex < UB.MaxNumRays)
    {
        // Write ray to memory for compound ray tracing
        RayToTrace Ray = InitRayToTrace(UB.RT_MaxTraceDistance);
        Ray.Direction = Direction;
        WriteRayToTrace(int(RayIndex), Ray, false);
        g_RWRayToTraceUVPositionBuffer[RayIndex] = packUnorm16x2(FilmPosition / float2(C.FilmDimensions));
        WriteRayToTraceListEntry(0u, RayIndex, RayIndex);
        // Keep in mind the occulusion threshold for direct illumination visibility testing
        g_RWDirectIlluminationRayOcclusionThresholdBuffer[RayIndex] = OcclusionThreshold;
        // Store the sample contribution for direct illumination (if it passed the visibility test)
        g_RWDirectIlluminationRayContributionBuffer[RayIndex] = packFp16NonNeg(float4(ReservedSample.Radiance, 1.0f));
    }
}

// ---------------------------------------------------------------------------------------------
// Shadow test distance of a DI ray
// ---------------------------------------------------------------------------------------------
// d x lerp(DI_OcclusionThresholdMinFactor, DI_OcclusionThresholdMaxFactor, blue noise), with d
// the distance to the light sample stored by SampleLightRays and the noise of the ray's pixel
// (BlueNoise_Sample1D dimension 1). A ray is unoccluded when its ray_to_trace_flags distance
// exceeds this value. TraceShadowRays traces exactly up to it and ResolveDirectLighting
// compares against it; both call this function, so the two agree bit for bit.
float GetDIShadowTestDistance(int RayIndex, int2 PixelCoords)
{
    float Threshold = g_RWDirectIlluminationRayOcclusionThresholdBuffer[RayIndex];
    float Noise = BlueNoise_Sample1D(uint2(PixelCoords), uint(UB.FrameIndex), 1u);
    return Threshold * lerp(UB.DI_OcclusionThresholdMinFactor, UB.DI_OcclusionThresholdMaxFactor, Noise);
}

// ---------------------------------------------------------------------------------------------
// TraceRaysInScreenSpace (body in gi_ssrt traceRaysInScreenSpace<MODE_DI>)
// ---------------------------------------------------------------------------------------------
// Indirect DI_SSRT (ceil(RAY_TO_TRACE_COUNT_p / 32) groups, written by GIGenerateDispatchIndirect).
// One thread per rank of ray list p. The origin is recovered from the ray's screen UV and the
// filtered depth, pushed along the G-buffer normal (GetScreenTraceBiasedOrigin) and traced
// against the near HZB for at most UB.SSRT_MaxTraceDistance. Every ray that starts on screen
// gets ray_to_trace_flags rewritten:
//   hit       hit bit + distance from the biased origin to the hit. ResolveDirectLighting tests
//             it against GetDIShadowTestDistance: a hit on the light itself (or behind it) is
//             unoccluded, a closer hit occludes. The ray is resolved and not compacted.
//   no hit    TMin = distance to the last position known to be above the depth buffer, minus
//             min(LinearDepth x SSRT_RayContinuationBackwardBiasFactor, distance / 2): the ray
//             query trace (TraceShadowRays) resumes there.
// Rays whose biased origin is off screen keep the flags SampleLightRays wrote (no hit, TMin 0)
// and are traced by ray query from the start. Skipped (with the compaction after it) while
// use_ssrt is off; arg1 (the probe rays' "do not trace" mode) is 0 here.
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void TraceRaysInScreenSpace(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    traceRaysInScreenSpace<MODE_DI>(dispatchThreadID.x, pc.arg0, pc.arg1 != 0u);
}

// ---------------------------------------------------------------------------------------------
// CompactRayTraces
// ---------------------------------------------------------------------------------------------
// Used for direct, probe update and reflection rays; one pipeline, owned by SSRCGIPass and
// recorded through
// giRecordCompactRayTraces (gi_kernels.h), which first writes the indirect arguments
// ceil(RAY_TO_TRACE_COUNT_p / 32) and clears RAY_TO_TRACE_COUNT_{p+1}.
// One thread per rank of ray list p (push constant arg0 = p): rays whose ray_to_trace_flags
// have no hit bit (not resolved by the screen trace) are appended, in wave order, to list p + 1
// with one InterlockedAdd on RAY_TO_TRACE_COUNT_{p+1} per wave. The compacted list cannot
// overflow: it receives at most RAY_TO_TRACE_COUNT_p entries, which GIGenerateDispatchIndirect
// clamped to the capacity of both lists.
//
// Notes:
//   - Uniform control flow for the wave operations (as SampleLightRays): lanes past the count
//     do not return early, every lane reaches the append, with bCompact as the ballot
//     predicate, so the result does not depend on how the implementation reconverges divergent
//     lanes.
//   - Only ray_to_trace_flags is read.
//   - The InterlockedAdd is skipped for a wave without surviving rays.
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void CompactRayTraces(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint DispatchID = dispatchThreadID.x;
    const uint Parity = pc.arg0 & 1u;
    const uint CompactedParity = Parity ^ 1u;

    uint RayIndex = 0u;
    bool bCompact = false;
    if (DispatchID < GetRayToTraceCount(Parity))
    {
        RayIndex = FetchRayToTraceListEntry(Parity, DispatchID);
        bCompact = (g_RWRayToTraceFlagsBuffer[RayIndex] & RAY_FLAG_HIT_BIT) == 0u;
    }

    const uint RayWarpAllocation = WaveActiveCountBits(bCompact);
    const uint RayWarpRank = WavePrefixCountBits(bCompact);
    uint RayBaseRank = 0u;
    if (WaveIsFirstLane() && RayWarpAllocation > 0u)
    {
        InterlockedAdd(gCounters[GI_COUNTER_RAY_TO_TRACE_COUNT_0 + CompactedParity], RayWarpAllocation, RayBaseRank);
    }
    RayBaseRank = WaveReadLaneFirst(RayBaseRank);

    if (bCompact)
    {
        WriteRayToTraceListEntry(CompactedParity, RayBaseRank + RayWarpRank, RayIndex);
    }
}

// ---------------------------------------------------------------------------------------------
// TraceShadowRays
// ---------------------------------------------------------------------------------------------
// Indirect DI_SHADOW (ceil(RAY_TO_TRACE_COUNT_p / 32) groups, written by
// GIGenerateDispatchIndirect), one thread per rank of ray list p (push constant arg0 = p): the
// compacted list after SSRT, or the full list 0 while use_ssrt is off (the screen trace and
// the compaction are skipped then).
// Origin from the ray's screen UV + filtered depth, direction from the ray queue, TMin from
// ray_to_trace_flags (0, or the SSRT continuation distance); traced with giTraceOccluded
// (FORCE_OPAQUE | ACCEPT_FIRST_HIT_AND_END_SEARCH, no culling, mask 0xff).
// Writes ray_to_trace_flags with WriteRayTraceFlags(bHit, bHit ? HitDist : TMax), TMax = d (the
// stored light distance):
//   occluded     hit bit + distance of the accepted hit (<= the shadow test distance)
//   unoccluded   no hit bit, d (> the shadow test distance)
// so ResolveDirectLighting's test "shadow test distance < flags distance" decides the
// visibility of SSRT-resolved and ray-query-traced rays alike.
//
// Notes:
//   - The trace ends at the shadow test distance GetDIShadowTestDistance (d x 0.97 .. 0.99),
//     not at d. An accept-first-hit query reports an arbitrary hit, which could be the light
//     (at d) even with an occluder in front; ending the segment at the test distance excludes
//     the light, so any hit is an occluder (a hit exactly at the test distance occludes).
//   - Self-intersection: GI traces without culling (Cornell box walls and emitters are visible
//     from both sides), and the origin recovered from the filtered depth can lie slightly
//     behind the surface, so a shadow ray could hit its own surface at t ~ 0. The trace
//     therefore starts from the origin pushed along the G-buffer normal by the screen trace's
//     normal bias (GetScreenTraceBiasedOrigin, half a texel footprint or more). The SSRT
//     continuation distance is measured from the same biased origin.
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void TraceShadowRays(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint Parity = pc.arg0 & 1u;
    const uint RayRank = dispatchThreadID.x;
    if (RayRank >= GetRayToTraceCount(Parity))
        return;
    const int RayIndex = int(FetchRayToTraceListEntry(Parity, RayRank));
    CameraDescription C = GetCameraDescription();

    // Clamp to the distance to the light source for direct illumination shadow rays.
    // The origin lies within the screen, so it is not fetched from memory.
    const float TraceDistance = g_RWDirectIlluminationRayOcclusionThresholdBuffer[RayIndex];
    RayToTrace Ray = FetchRayToTrace(RayIndex, TraceDistance, false);
    float2 FilmPosition = unpackUnorm16x2(g_RWRayToTraceUVPositionBuffer[RayIndex]) * float2(C.FilmDimensions);
    const int2 PixelCoords = int2(FilmPosition);
    float LinearDepth = GetFilteredDepthTexture(C).Load(int3(PixelCoords, 0));
    Ray.Origin = RecoverWorldSpacePosition(C, FilmPosition, LinearDepth);
    // Early out if the ray is invalid (hit with TMin 0; never produced for DI rays)
    if (!Ray.IsValid())
        return;

    const float3 Origin = GetScreenTraceBiasedOrigin(C, Ray.Origin);
    const float ShadowTestDistance = GetDIShadowTestDistance(RayIndex, PixelCoords);
    float HitDistance;
    const bool bHit = giTraceOccluded(Origin, Ray.Direction, Ray.RayTMin, ShadowTestDistance, HitDistance);

    // Write the result to the output buffer
    WriteRayTraceFlags(RayIndex, bHit, bHit ? HitDistance : Ray.RayTMax);
}

// ---------------------------------------------------------------------------------------------
// ResolveDirectLighting
// ---------------------------------------------------------------------------------------------
// Indirect DI_RESOLVE (ceil(RAY_COUNT / 32) groups, written by GIGenerateDispatchIndirect).
// One thread per ray before compaction: SampleLightRays appended ray i as list 0 entry i, so the
// thread index is the ray index, and gCounters[RAY_COUNT] is the list 0 count, clamped to the
// queue capacity and copied by the DI_SSRT generate call. Rays resolved by SSRT and rays
// traced by ray query (TraceShadowRays) are resolved alike from ray_to_trace_flags:
//   visible   GetDIShadowTestDistance(ray) < flags distance (the SSRT hit distance; or what
//             TraceShadowRays wrote: the light distance d when unoccluded, the occluder distance
//             <= the test distance when occluded). Calls the same function as TraceShadowRays,
//             so the two agree bit for bit.
//   output    direct_illumination[cur][pixel] = (contribution * visible, 1), contribution = the
//             unshadowed light sample SampleLightRays stored (Radiance |cos_L| saturate(cos_R) /
//             pdf, fp16 x 4)
// The value is incident irradiance without the surface BSDF: FinalComposition applies the
// diffuse lobe of the G-buffer material (gi_material EvaluateLambertian *
// giDiffuseCompensation) and feeds DirectIllumination / PI into the specular fallback. The
// material is fetched here only for the coverage test (GIMaterial.Alpha).
// Pixels without a ray this frame (empty pixels, pixels without a valid light sample, rays
// dropped past the queue capacity) are not written and read 0: GIDirectStage clears
// direct_illumination[cur] at the start of every frame.
//
// Notes:
//   - The shadow test distance comes from GetDIShadowTestDistance, shared with
//     TraceShadowRays.
//   - Debug pixel -> ray index map: written only when
//     g_Debug_DirectIlluminationPixelRayIndexBuffer holds the whole film, i.e. in Debug builds
//     (Release binds a 1-element placeholder), and only after the film bounds test.
//   - The contribution is decoded with unpackFp16x4 (packing) and stays finite and
//     non-negative: SampleLightRays packed it with packFp16NonNeg.
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void ResolveDirectLighting(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint DispatchID = dispatchThreadID.x;
    CameraDescription C = GetCameraDescription();
    if (DispatchID >= gCounters[GI_COUNTER_RAY_COUNT])
        return;

    // Splat ray origins onto the film
    const int RayIndex = int(DispatchID);
    RayToTrace Ray = FetchRayToTrace(RayIndex, UB.RT_MaxTraceDistance, false);
    float2 FilmPosition = unpackUnorm16x2(g_RWRayToTraceUVPositionBuffer[RayIndex]) * float2(C.FilmDimensions);
    const int2 PixelCoords = int2(FilmPosition);

    if (IsOutOfFilm(C, PixelCoords))
        return;

    {
        // Build the mapping from pixel to ray index for debugging
        uint DebugLength = 0u;
        uint DebugStride = 0u;
        g_Debug_DirectIlluminationPixelRayIndexBuffer.GetDimensions(DebugLength, DebugStride);
        const uint NumPixels = uint(C.FilmDimensions.x) * uint(C.FilmDimensions.y);
        if (DebugLength >= NumPixels)
        {
            const uint PixelIndex = uint(PixelCoords.x) + uint(PixelCoords.y) * uint(C.FilmDimensions.x);
            g_Debug_DirectIlluminationPixelRayIndexBuffer[PixelIndex] = uint(RayIndex);
        }
    }

    GIMaterial M = FetchMaterial(C, PixelCoords);

    // Transparent
    if (M.Alpha < UB.OpaqueThreshold)
    {
        GetRWDirectIlluminationTexture(C)[uint2(PixelCoords)] = float4(0.0f);
        return;
    }

    const float ShadowTestDistance = GetDIShadowTestDistance(RayIndex, PixelCoords);
    float3 Radiance = unpackFp16x4(g_RWDirectIlluminationRayContributionBuffer[RayIndex]).xyz;
    Radiance *= (ShadowTestDistance < Ray.RayTMin) ? 1.0f : 0.0f;

    GetRWDirectIlluminationTexture(C)[uint2(PixelCoords)] = float4(Radiance, 1.0f);
}

// ---------------------------------------------------------------------------------------------
// SpatialFilterDirectIllumination
// ---------------------------------------------------------------------------------------------
// T x T, one thread per pixel (80 x 45 groups at 720p), recorded twice
// (push constant arg0 = round 0, then 1) unless UB.DI_NoSpatialDenoising. A 2-round
// a-trous filter over a 5 x 5 tap window (FILTER_RADIUS 2), tap step 1 << round:
//   round 0   direct_illumination[cur] -> filtered_direct_illumination
//   round 1   filtered_direct_illumination -> direct_illumination[cur]
// so the filtered result ends in direct_illumination[cur], which FinalComposition reads
// (with DI_NoSpatialDenoising it reads the unfiltered ResolveDirectLighting output there). Tap
// weight min(position weight * normal weight, Gaussian weight), with
//   position  exp2(-2000 (|d_n - d| / d)^2), d = filtered linear depth
//   normal    saturate(dot(N, N_n))^4 (G-buffer normals)
//   Gaussian  1 / sqrt(2 pi) / R * exp(-|offset|^2 / (2 R^2)), R = UB.DI_FilterGaussianRadius
//             (default 1.7) through UB.DI_InvFilterGaussianRadius{,2}, offset in pixels
// Output: (sum of weighted radiance / sum of weights, sum of weights). Pixels outside the film,
// below UB.OpaqueThreshold or without depth are skipped and keep the round's output texture
// unchanged.
//
// Notes:
//   - Both rounds are one entry with the round in push constant arg0. The round also selects
//     the input and output textures, so the entry branches once, uniformly, on arg0 and calls a
//     generic body specialized for each round (spatialFilterDirectIllumination<ROUND>): every
//     resource access stays fixed at compile time, no resource handle is selected at run time.
//   - Empty neighbours (filtered depth 0) are skipped rather than weighted by 0, which would
//     let a NaN normal weight or an Inf radiance of an empty pixel turn the sums into NaN.
//   - The output is written only when the sum of weights is positive (otherwise 0). The center
//     tap always has a positive weight for a valid pixel, so this changes nothing in practice;
//     it rules out 0 / 0 for a degenerate G-buffer normal.

// Similar to Lumen
float GetFilterPositionWeight(float NeighborLinearDepth, float LinearDepth, float Factor = 2000.0f)
{
    float DepthDifference = abs(NeighborLinearDepth - LinearDepth);
    float RelativeDepthDifference = DepthDifference / LinearDepth;
    return exp2(-Factor * (RelativeDepthDifference * RelativeDepthDifference));
}

float NormalWeight(float3 NormalA, float3 NormalB, float Factor = 4.0f)
{
    return pow(saturate(dot(NormalA, NormalB)), Factor);
}

float DilatedConvolutionKernelWeight(float2 Offset, float InvRadius, float InvRadius2)
{
    // Modified Gaussian kernel (radius is the standard deviation)
    return (1.0f / sqrt(TWO_PI)) * InvRadius * exp(-dot(Offset, Offset) * (0.5f * InvRadius2));
}

// Filter radius in taps (5 x 5 window).
static const int kDIFilterRadius = 2;

// Round 0: direct_illumination[cur] -> filtered_direct_illumination.
// Round 1: filtered_direct_illumination -> direct_illumination[cur].
float3 LoadDIFilterInput<let ROUND : uint>(CameraDescription C, int2 TexelCoords)
{
    if (ROUND == 0u)
        return GetDirectIlluminationTexture(C).Load(int3(TexelCoords, 0)).rgb;
    else
        return GetFilteredDirectIlluminationTexture(C).Load(int3(TexelCoords, 0)).rgb;
}

void WriteDIFilterOutput<let ROUND : uint>(CameraDescription C, uint2 PixelCoords, float4 Value)
{
    if (ROUND == 0u)
        GetRWFilteredDirectIlluminationTexture(C)[PixelCoords] = Value;
    else
        GetRWDirectIlluminationTexture(C)[PixelCoords] = Value;
}

[ForceInline]
void spatialFilterDirectIllumination<let ROUND : uint>(uint2 DispatchID)
{
    CameraDescription C = GetCameraDescription();
    if (IsOutOfFilm(C, DispatchID))
        return;
    const int2 PixelCoords = int2(DispatchID);
    GIMaterial M = FetchMaterial(C, PixelCoords);
    if (M.Alpha < UB.OpaqueThreshold)
        return;
    float PixelLinearDepth = GetFilteredDepthTexture(C).Load(int3(PixelCoords, 0));
    if (PixelLinearDepth == 0.0f)
    {
        // No depth: the relative depth weights below would divide by 0.
        return;
    }
    float3 PixelNormal = normalize(2.0f * GetNormalTexture(C).Load(int3(PixelCoords, 0)).xyz - 1.0f);
    float3 SumRadiance = float3(0.0f);
    float SumWeight = 0.0f;

    const int StepSize = 1 << int(ROUND);

    for (int dy = -kDIFilterRadius; dy <= kDIFilterRadius; dy++)
    {
        for (int dx = -kDIFilterRadius; dx <= kDIFilterRadius; dx++)
        {
            int2 Offset = int2(dx, dy) * StepSize;
            int2 TexelCoords = PixelCoords + Offset;
            if (IsOutOfFilm(C, TexelCoords))
                continue;
            float NeighborLinearDepth = GetFilteredDepthTexture(C).Load(int3(TexelCoords, 0));
            // Empty neighbour: skipped (see above)
            if (NeighborLinearDepth == 0.0f)
                continue;
            float3 NeighborNormal = normalize(2.0f * GetNormalTexture(C).Load(int3(TexelCoords, 0)).xyz - 1.0f);
            float3 NeighborRadiance = LoadDIFilterInput<ROUND>(C, TexelCoords);
            float Weight = GetFilterPositionWeight(NeighborLinearDepth, PixelLinearDepth);
            Weight *= NormalWeight(PixelNormal, NeighborNormal);
            float GaussianKernelWeight = DilatedConvolutionKernelWeight(
                float2(Offset), UB.DI_InvFilterGaussianRadius, UB.DI_InvFilterGaussianRadius2);
            Weight = min(Weight, GaussianKernelWeight);

            SumRadiance += NeighborRadiance * Weight;
            SumWeight += Weight;
        }
    }
    const float4 Output = SumWeight > 0.0f ? float4(SumRadiance / SumWeight, SumWeight) : float4(0.0f);
    WriteDIFilterOutput<ROUND>(C, DispatchID, Output);
}

[shader("compute")]
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void SpatialFilterDirectIllumination(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    // Uniform over the dispatch (push constant); round 0 unless arg0 = 1.
    if (pc.arg0 == 0u)
        spatialFilterDirectIllumination<0u>(dispatchThreadID.xy);
    else
        spatialFilterDirectIllumination<1u>(dispatchThreadID.xy);
}
