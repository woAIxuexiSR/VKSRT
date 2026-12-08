// Reflection kernels (GIReflectionStage). Entries:
//   SpawnReflectionRays   T x T, one thread per pixel (80 x 45 groups at 720p): one GGX
//                         reflection ray for every other pixel (checkerboard alternating per
//                         frame) of the surfaces with a specular lobe and a roughness <=
//                         UB.Reflection_MaxRoughness -> ray queue list p; the sampled direction
//                         of every covered pixel -> reflection_direction
//   TraceRaysInScreenSpaceForReflection
//                         W, indirect RF_SSRT, one thread per ray of list p (arg0 = p,
//                         arg1 = 0): near HZB screen trace; a hit that reprojects into the
//                         previous frame writes reflection[cur] / reflection_STD_ray_depth from
//                         the screen history (gi_ssrt traceRaysInScreenSpace<MODE_REFLECTION>)
//   TraceReflectionRays   W, indirect RF_TRACE, one thread per ray of list p (arg0 = p):
//                         ray query closest hit (gi_raytrace traceRays<MODE_REFLECTION, true>)
//   ResolveReflectionTraceResults
//                         W, indirect RF_RESOLVE, one thread per ray of list p (arg0 = p):
//                         hit radiance from the screen history, else emission + hash grid cache;
//                         miss: sky -> reflection[cur], reflection_STD_ray_depth.w
//   SpatialFilterReflection
//                         T x T, one thread per pixel, recorded 3 times (arg0 = round
//                         0, 1, 2): a-trous filter of reflection[cur] / reflection_STD_ray_depth
//                         -> filtered_reflection / filtered_reflection_STD_ray_depth (copied back
//                         after each round); fills the checkerboard holes
//   TemporalDenoiseReflection
//                         T x T, one thread per pixel: temporal accumulation of
//                         reflection[cur] (history reflection[prev], reprojected at the surface
//                         and at the mirrored hit) and of fallback_reflection[cur] (history
//                         fallback_reflection[prev]), both in place
// Every pipeline is created with requiredSubgroupSize = 32 and, for the W kernels, full
// subgroups (gi_kernels.h). Wave intrinsics: SpawnReflectionRays (one wave-aggregated atomic,
// correct for any subgroup split of the 16 x 16 group) and the screen trace (see gi_ssrt). The
// two filter kernels use none.
//
// Specular fallback: pixels rougher than UB.Reflection_MaxRoughness get no ray here; their
// specular term is the screen probe fallback fallback_reflection[cur] (SSRC_Integrate), which
// FinalComposition uses for them (it tests UB.Reflection_MaxRoughness too, gi_composite.slang).
//
// Ray queue use: the reflection rays are the last ray queue users of the frame (after the
// direct and probe update rays, which are resolved by then). GIReflectionStage first clears
// RAY_TO_TRACE_COUNT_p of the parity p the probe stage left (GIRayListParity);
// SpawnReflectionRays appends ray i as list p entry i. The rays are not added to
// gCounters[STAT_RAYS_REQUESTED]: the CPU compares that counter's frame total with the queue
// capacity, which assumes one batch, while every batch reuses the queue from index 0; this
// batch holds at most one ray per pixel, i.e. at most W x H <= UB.MaxNumRays rays, so it can
// never be clamped. The index guard RayIndex < UB.MaxNumRays stays.

#include "gi_constants.h"

import gi_bindings;
import gi_bluenoise;   // BlueNoise_Sample2D
import gi_common;      // GetCameraDescription, film / NDC helpers, ray queue, FetchMaterial,
                       // ZDepthToLinear, EvaluateSkyRadiance, IsValid, NDC2ToUV
import packing;        // packUnorm16x2, packNormal, unpackNormal, unpackRadianceU32,
                       // sanitizeNonNeg, FP16_MAX
import gi_hashgrids;   // HashGrids_GetEntryKey, HashGrids_Find, HashGrids_GetCellIndex,
                       // HashGrids_GetFilteredRadiance
import gi_material;    // GIMaterial, giHasSpecularLobe, giIsDeltaSpecular, sampleGGX, sampleGGXPDF
import math_utils;     // squared, TWO_PI, interleavedGradientNoise
import gi_raytrace;    // traceRays, giFetchScreenRayOrigin
import gi_ssrt;        // traceRaysInScreenSpace, MODE_REFLECTION, GetScreenTraceBiasedOrigin
import onb;            // ONB, buildONB

// arg0 = compaction parity p for the ray queue entries (SpawnReflectionRays to
// ResolveReflectionTraceResults), the filter round for SpatialFilterReflection; arg1 = SSRT
// "do not trace" flag (TraceRaysInScreenSpaceForReflection, always 0: with use_ssrt off the
// screen trace and its compaction are not recorded).
// TemporalDenoiseReflection reads no push constants.
[[vk::push_constant]]
GIPushConstants pc;

uint giReflectionRayListParity()
{
    return pc.arg0 & 1u;
}

// ---------------------------------------------------------------------------------------------
// ShouldTraceReflectionRay
// ---------------------------------------------------------------------------------------------
// Only surfaces with a specular lobe trace reflection rays (MAT_METAL with F0 = baseColor,
// MAT_DIELECTRIC with F0 = ((ior - 1) / (ior + 1))^2; MAT_LAMBERTIAN and MAT_EMISSIVE have
// none, gi_material giHasSpecularLobe), and only up to Reflection_MaxRoughness.
bool ShouldTraceReflectionRay(uint2 PixelCoords, GIMaterial M)
{
    if (!giHasSpecularLobe(M))
        return false;
    if (M.Roughness > UB.Reflection_MaxRoughness)
        return false;
    const int Diagonal = int((PixelCoords.x + PixelCoords.y) & 1u);
    // Only trace 1/2 of the pixels
    return Diagonal == (UB.FrameIndex & 1);
}

// ---------------------------------------------------------------------------------------------
// SpawnReflectionRays
// ---------------------------------------------------------------------------------------------
// T x T, direct, ceil(W / 16) x ceil(H / 16) groups, push constant arg0 = p.
// Per pixel with geometry (filtered linear depth > 0):
//   direction  reflection of the view direction about a GGX microfacet normal (bounded VNDF,
//              gi_material sampleGGX) drawn with blue noise BlueNoise_Sample2D(pixel,
//              FrameIndex, 3), in the frame of the G-buffer shading normal; the roughness is
//              clamped to UB.Reflection_MaxSampleRoughness (0.1, perceptual) to keep the ray
//              directions coherent. Perfect mirrors (gi_material
//              giIsDeltaSpecular: VKSRT roughness < DELTA_ROUGHNESS_THRESHOLD, e.g. the glass of
//              the Cornell box) take the mirror direction reflect(-V, N) itself.
//              -> reflection_direction (packNormal), for every such pixel
//   ray        if ShouldTraceReflectionRay: appended to ray list p (one InterlockedAdd on
//              RAY_TO_TRACE_COUNT_p per wave) as ray i = list entry i: direction, flags = no hit
//              / TMin 0, film position = the pixel centre (unorm16x2 UV), result = 0 (no
//              emission found yet). The origin is not stored; the consumers recover it from the
//              film position and the filtered depth (gi_raytrace giFetchScreenRayOrigin).
// The reflection textures are not written here; GIReflectionStage cleared them before.
//
// Notes:
//   - Material: GIMaterial of the GI G-buffer (gi_common FetchMaterial); lobe test and mirror
//     direction as above.
//   - Uniform control flow for the wave operations, as SampleLightRays (gi_direct): lanes
//     outside the film and empty pixels do not return early, every lane reaches the append,
//     with bShouldAllocateRay as the ballot predicate; lanes outside the film read texel 0 and
//     request nothing. The InterlockedAdd is skipped for a wave without rays.
//   - A ray whose index is >= UB.MaxNumRays is not written (never reached, see the file
//     header); the RF_SSRT generate call clamps the counter.
//   - The ray result is written as uint2(0).
//   - The origin is recovered at the pixel centre PixelCoords + 0.5; the G-buffer normal equals
//     M.Normal (FetchMaterial decodes the same texel).
[shader("compute")]
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void SpawnReflectionRays(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 DispatchID = dispatchThreadID.xy;
    const uint Parity = giReflectionRayListParity();
    CameraDescription C = GetCameraDescription();
    // No early return: lanes outside the film read texel 0 and are marked inactive (see above).
    const bool bInFilm = !IsOutOfFilm(C, DispatchID);
    const uint2 TexelCoords = bInFilm ? DispatchID : uint2(0u, 0u);
    const int2 PixelCoords = int2(TexelCoords);
    const float LinearDepth = GetFilteredDepthTexture(C).Load(int3(PixelCoords, 0));
    // Only pixels with geometry are active.
    const bool bActive = bInFilm && LinearDepth > 0.0f;

    const float3 WorldPosition = RecoverWorldSpacePosition(C, float2(PixelCoords) + 0.5f, LinearDepth);
    const GIMaterial M = FetchMaterial(C, TexelCoords);
    const float3 Normal = M.Normal;
    const bool bShouldAllocateRay = bActive && ShouldTraceReflectionRay(TexelCoords, M);

    const float3 ViewDirection = normalize(C.Position - WorldPosition);
    const ONB Basis = buildONB(Normal);
    const float3 Tangent = Basis.u;
    const float3 Bitangent = Basis.v;
    const float3 LocalView = float3(
        dot(Tangent, ViewDirection),
        dot(Bitangent, ViewDirection),
        dot(Normal, ViewDirection)
    );
    float3 LocalLightDirection;
    if (giIsDeltaSpecular(M))
    {
        // Perfect mirror: reflect(-V, N) in the local frame (N = +z)
        LocalLightDirection = float3(-LocalView.x, -LocalView.y, LocalView.z);
    }
    else
    {
        const float2 U = BlueNoise_Sample2D(TexelCoords, uint(UB.FrameIndex), 3u);
        // We want ray directions to be consistent when tracing reflection rays
        const float SampleRoughness = min(M.Roughness, UB.Reflection_MaxSampleRoughness);
        LocalLightDirection = sampleGGX(squared(SampleRoughness), LocalView, U);
    }
    const float3 LightDirection = Tangent * LocalLightDirection.x + Bitangent * LocalLightDirection.y
        + Normal * LocalLightDirection.z;

    // A valid reflection ray is spawned: queue it up for a ray trace (one atomic per wave,
    // uniform control flow).
    const uint WarpRayCount = WaveActiveCountBits(bShouldAllocateRay);
    const uint WarpRayRank = WavePrefixCountBits(bShouldAllocateRay);
    uint RayIndexBase = 0u;
    if (WaveIsFirstLane() && WarpRayCount > 0u)
        InterlockedAdd(gCounters[GI_COUNTER_RAY_TO_TRACE_COUNT_0 + Parity], WarpRayCount, RayIndexBase);
    RayIndexBase = WaveReadLaneFirst(RayIndexBase);
    const uint RayIndex = RayIndexBase + WarpRayRank;

    if (bShouldAllocateRay && RayIndex < UB.MaxNumRays)
    {
        RayToTrace Ray = InitRayToTrace(UB.RT_MaxTraceDistance);
        Ray.Direction = LightDirection;
        WriteRayToTrace(int(RayIndex), Ray, false);
        g_RWRayToTraceUVPositionBuffer[RayIndex] = packUnorm16x2(ScreenToUV(float2(PixelCoords) + 0.5f));
        WriteRayToTraceListEntry(Parity, RayIndex, RayIndex);
        // Clear result buffer
        g_RWRayToTraceResultBuffer[RayIndex] = uint2(0u, 0u);
    }
    // Also write the reflection direction buffer
    if (bActive)
        g_RWReflectionDirectionTexture[TexelCoords] = packNormal(LightDirection);
}

// ---------------------------------------------------------------------------------------------
// TraceRaysInScreenSpaceForReflection (body in gi_ssrt traceRaysInScreenSpace<MODE_REFLECTION>)
// ---------------------------------------------------------------------------------------------
// Indirect RF_SSRT (ceil(RAY_TO_TRACE_COUNT_p / 32) groups, written by GIGenerateDispatchIndirect).
// One thread per rank of ray list p. Origin from the ray's film position and the filtered depth,
// pushed along the G-buffer normal (GetScreenTraceBiasedOrigin), traced against the near HZB for
// at most UB.SSRT_MaxTraceDistance:
//   hit       hit bit + distance from the biased origin. If the hit also reprojects into the
//             previous frame's screen, reflection[cur] = (history radiance, 1) and
//             reflection_STD_ray_depth = (0, 0, 0, distance) at the ray's pixel; the ray is not
//             compacted and therefore not resolved by ResolveReflectionTraceResults.
//   no hit    TMin = continuation distance: the ray query trace (TraceReflectionRays) resumes
//             there.
// Rays whose biased origin is off screen keep the flags SpawnReflectionRays wrote. Not recorded
// (with the compaction after it) while use_ssrt is off; arg1 is 0.
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void TraceRaysInScreenSpaceForReflection(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    traceRaysInScreenSpace<MODE_REFLECTION>(dispatchThreadID.x, pc.arg0, pc.arg1 != 0u);
}

// ---------------------------------------------------------------------------------------------
// TraceReflectionRays
// ---------------------------------------------------------------------------------------------
// Indirect RF_TRACE (ceil(RAY_TO_TRACE_COUNT_p / 32) groups, written by
// GIGenerateDispatchIndirect). One thread per entry of ray list p: the compacted list (the rays
// the screen trace did not resolve), or the full list of SpawnReflectionRays while use_ssrt is
// off. Body: gi_raytrace traceRays<MODE_REFLECTION, true> (origin
// = normal-biased screen position, TMin from the flags, TMax = UB.RT_MaxTraceDistance, closest
// hit with FORCE_OPAQUE):
//   hit   ray_to_trace_flags = hit bit + hit distance; ray_to_trace_result = (packRadianceU32
//         of the hit emission, packNormal of the hit's geometric normal facing the origin)
//   miss  ray_to_trace_flags = UB.RT_MaxTraceDistance without the hit bit
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void TraceReflectionRays(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    traceRays<MODE_REFLECTION, true>(dispatchThreadID.x, pc.arg0);
}

// ---------------------------------------------------------------------------------------------
// ResolveReflectionTraceResults
// ---------------------------------------------------------------------------------------------
// Indirect RF_RESOLVE (ceil(RAY_COUNT / 32) groups, written by GIGenerateDispatchIndirect: every
// reflection ray before compaction), push constant arg0 = p. Threads past
// RAY_TO_TRACE_COUNT_p return: one thread per entry of ray list p, i.e. the rays traced by
// TraceReflectionRays. Rays resolved by the screen trace already wrote their pixel and are not
// in list p.
// Per ray, at its pixel (one ray per pixel at most):
//   hit, reprojectable   the hit point (biased origin + direction x hit distance) projects into
//                        the previous frame's view (w > 0, NDC xy in [-1, 1], z in [0, 1]) onto
//                        a texel with geometry (G_zdepth[prev] <= 1) whose normal G_normal[prev]
//                        has dot > 0.5 with the hit normal and whose linear depth is within 5 %
//                        of the hit's: radiance = that texel of the previous frame's radiance
//                        (g_HistoryRadiance, the full composite; BRDF already applied)
//   other hits           radiance = the hit emission (ray_to_trace_result.x) plus, if the hit's
//                        hash grid cell exists (HashGrids_Find on its key with view direction
//                        -direction and traveled distance = hit distance) and holds a valid tile,
//                        HashGrids_GetFilteredRadiance of that cell; the tile's timestamp is
//                        touched so that it is not recycled
//   miss                 radiance = EvaluateSkyRadiance (the constant sky_radiance), ray depth =
//                        UB.RT_MaxTraceDistance
// and writes reflection[cur] = (radiance, 1) and reflection_STD_ray_depth = (0, 0, 0, ray
// depth), ray depth = hit distance from the biased origin.
//
// Notes:
//   - The origin is giFetchScreenRayOrigin + GetScreenTraceBiasedOrigin, the origin
//     TraceReflectionRays traced from (see gi_raytrace traceRays<MODE_REFLECTION>), so the hit
//     point is the traced one; the screen trace distances are also measured from the biased
//     origin.
//   - The history texel int2(HistoryScreenPosition + 0.5) can be W or H at the right / bottom
//     edge; out-of-bounds loads are undefined in Vulkan, so such a hit is not reprojected (as
//     SSRC_ResolveHitLightingFromScreenHistory, gi_probe_kernels).
//   - Hash grid tile touch: timestamp UB.FrameIndex + 1, the convention of every GI hash grid
//     kernel (SSRC_ReInsertHashGridTiles recycles a tile whose timestamp + lifespan is below
//     FrameIndex + 1). The tile is not queued for SSRC_FilterHashGrids, which ran before the
//     reflection stage. A slot whose tile allocation failed this frame holds INVALID_U32
//     (gi_hashgrids) and is skipped, as is an index >= UB.HashGrids_MaxNumTiles.
//   - reflection_STD_ray_depth is written as a whole (0, 0, 0, depth).
//   - EvaluateSkyRadiance ignores its arguments (constant sky).

// True if the reflection hit at HitWorldPosition with normal HitNormal reprojects onto a
// matching previous-frame texel; Radiance then receives that texel's history radiance.
bool giResolveReflectionHitFromScreenHistory(CameraDescription C, float3 HitWorldPosition, float3 HitNormal,
                                             out float3 Radiance)
{
    Radiance = float3(0.0f);
    const float4 PreviousHomogeneousW = mul(GetCameraDescription(true).ProjectionView, float4(HitWorldPosition, 1.0f));
    if (!(PreviousHomogeneousW.w > 0.0f))
        return false;
    const float3 PreviousHomogeneous = PreviousHomogeneousW.xyz / PreviousHomogeneousW.w;
    if (!(all(PreviousHomogeneous.xy >= -1.0f) && all(PreviousHomogeneous.xy <= 1.0f) &&
          PreviousHomogeneous.z >= 0.0f && PreviousHomogeneous.z <= 1.0f))
        return false;
    const float2 HistoryScreenPosition = float2(UB.ScreenDimensions) * NDC2ToUV(PreviousHomogeneous.xy);
    const int2 HistoryScreenCoords = int2(HistoryScreenPosition + 0.5f);
    // Rounded past the right / bottom edge (see above)
    if (any(HistoryScreenCoords < int2(0)) || any(HistoryScreenCoords >= UB.ScreenDimensions))
        return false;
    const int3 Location = int3(HistoryScreenCoords, 0);
    const float HistoryZDepth = GetHistoryZDepthTexture(C).Load(Location);
    // No geometry in that texel last frame (ZDEPTH_INF)
    if (!(HistoryZDepth <= 1.0f))
        return false;
    const float3 HistoryNormal = normalize(GetHistoryNormalTexture(C).Load(Location).xyz * 2.0f - 1.0f);
    const float HistoryDepth = ZDepthToLinear(C, HistoryZDepth);
    const float PreviousDepth = ZDepthToLinear(C, PreviousHomogeneous.z);
    const bool bNormalVisible = dot(HistoryNormal, HitNormal) > 0.5f;
    // Both depths are >= the near plane (z in [0, 1]), so the denominator is > 0.
    const bool bDepthVisible = abs(HistoryDepth - PreviousDepth) / max(PreviousDepth, HistoryDepth) < 5e-2f;
    if (!(bNormalVisible && bDepthVisible))
        return false;
    Radiance = GetHistoryRadianceTexture(C).Load(Location).xyz;
    return true;
}

// Hash grid cache radiance at a reflection hit; 0 if the cell's tile does
// not exist. Touches the tile.
float3 giResolveReflectionHitFromHashGrid(float3 HitWorldPosition, float3 RayDirection, float HitDistance)
{
    // If reprojection failed, we have to query the hash grid radiance cache as last resort.
    const HashGridsKey CacheKey = HashGrids_GetEntryKey(HitWorldPosition, -RayDirection, HitDistance);
    const uint BucketSlotIndex = HashGrids_Find(CacheKey.BucketHash);
    if (!IsValid(BucketSlotIndex))
        return float3(0.0f);
    const uint TileIndex = g_HashGrids_BucketTileIndexBuffer[BucketSlotIndex];
    if (!IsValid(TileIndex) || TileIndex >= UB.HashGrids_MaxNumTiles)
        return float3(0.0f);
    // Touch the tile to prevent it from being recycled
    uint PrevTimestamp = 0u;
    InterlockedExchange(g_HashGrids_TileTimestampBuffer[TileIndex], uint(UB.FrameIndex) + 1u, PrevTimestamp);
    const uint CellIndex = HashGrids_GetCellIndex(TileIndex, CacheKey.CellOffset);
    return HashGrids_GetFilteredRadiance(CellIndex).rgb;
}

[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void ResolveReflectionTraceResults(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint DispatchID = dispatchThreadID.x;
    const uint Parity = giReflectionRayListParity();
    CameraDescription C = GetCameraDescription();
    if (DispatchID >= GetRayToTraceCount(Parity))
        return;
    const int RayIndex = int(FetchRayToTraceListEntry(Parity, DispatchID));
    RayToTrace Ray = FetchRayToTrace(RayIndex, UB.RT_MaxTraceDistance, false);
    int2 PixelCoords;
    Ray.Origin = giFetchScreenRayOrigin(C, RayIndex, PixelCoords);
    if (IsOutOfFilm(C, PixelCoords))
        return;
    const float3 TraceOrigin = GetScreenTraceBiasedOrigin(C, Ray.Origin);

    float4 ResolvedRadiance = float4(0.0f);
    if (Ray.bHit)
    {
        // Try to resolve radiance from screen history
        const float3 HitWorldPosition = TraceOrigin + Ray.Direction * Ray.RayTMin;
        const uint2 PackedHitResult = g_RWRayToTraceResultBuffer[uint(RayIndex)];
        const float3 HitNormal = unpackNormal(PackedHitResult.y);
        float3 HistoryRadiance;
        if (giResolveReflectionHitFromScreenHistory(C, HitWorldPosition, HitNormal, HistoryRadiance))
        {
            ResolvedRadiance = float4(HistoryRadiance, 1.0f);
        }
        else
        {
            // If an emissive object is hit, the emission is stored in the hit result buffer
            const float3 Emission = unpackRadianceU32(PackedHitResult.x);
            ResolvedRadiance = float4(Emission, 1.0f);
            ResolvedRadiance.rgb += giResolveReflectionHitFromHashGrid(HitWorldPosition, Ray.Direction, Ray.RayTMin);
        }
    }
    else
    {
        // Miss, sample radiance from sky
        const float3 SkyRadiance = EvaluateSkyRadiance(-Ray.Direction);
        ResolvedRadiance = float4(SkyRadiance, 1.0f);
        Ray.RayTMin = UB.RT_MaxTraceDistance;
    }
    g_RWReflectionTexture[uint2(PixelCoords)] = ResolvedRadiance;
    g_RWReflectionSTDRayDepthTexture[uint2(PixelCoords)] = float4(0.0f, 0.0f, 0.0f, Ray.RayTMin);
}

// ---------------------------------------------------------------------------------------------
// Shared helpers of SpatialFilterReflection / TemporalDenoiseReflection
// ---------------------------------------------------------------------------------------------

// True if every component is finite.
bool giReflectionIsFinite(float4 V)
{
    return !(any(isnan(V)) || any(isinf(V)));
}

// Rec. 709 luminance, which TemporalDenoiseReflection uses. math_utils rgbAverage() is the
// equal-weight RGB average used by the other GI kernels.
float giReflectionLuminance(float3 RGB)
{
    return dot(RGB, float3(0.2126f, 0.7152f, 0.0722f));
}

// Same as gi_direct (the GI kernel files are compiled separately).
// Similar to Lumen
float GetFilterPositionWeight(float NeighborLinearDepth, float LinearDepth, float Factor = 2000.0f)
{
    float DepthDifference = abs(NeighborLinearDepth - LinearDepth);
    float RelativeDepthDifference = DepthDifference / LinearDepth;
    return exp2(-Factor * (RelativeDepthDifference * RelativeDepthDifference));
}

float DilatedConvolutionKernelWeight(float2 Offset, float InvRadius, float InvRadius2)
{
    // Modified Gaussian kernel (radius is the standard deviation)
    return (1.0f / sqrt(TWO_PI)) * InvRadius * exp(-dot(Offset, Offset) * (0.5f * InvRadius2));
}

// ---------------------------------------------------------------------------------------------
// SpatialFilterReflection
// ---------------------------------------------------------------------------------------------
// T x T, direct, ceil(W / 16) x ceil(H / 16) groups (80 x 45 at 720p), one thread per pixel,
// recorded 3 times with push constant arg0 = round 0, 1, 2. Before each round GIReflection-
// Stage clears filtered_reflection and filtered_reflection_STD_ray_depth, after it copies them
// back over reflection[cur] and reflection_STD_ray_depth, so every round reads the previous
// round's result there.
//
// Per pixel with geometry (filtered linear depth > 0) and a specular lobe: an a-trous filter over
// 5 x 5 taps (FILTER_RADIUS 2) with step 1 << round, i.e. offsets up to 2 / 4 / 8 pixels. A tap
// (neighbor n in the film with geometry and reflection[cur].w > 0) has the weight
//   w_n = reflection[cur].w (n) x (1 for the center tap, else position x pdf x Gaussian)
//   position  exp2(-2000 (|d_n - d| / d)^2), d = filtered linear depth
//   pdf       saturate(sampleGGXPDF(alpha = Roughness^2 passed as alpha^2, ...)) of the
//             neighbor's reflection_direction L_n seen from this pixel's view direction and
//             G-buffer normal (0 if L_n is below the surface or the pdf is NaN)
//   Gaussian  1 / sqrt(2 pi) / R * exp(-|offset|^2 / (2 R^2)), R = UB.Reflection_FilterRadius
//             (default 2.8) through UB.Reflection_InvFilterRadius{,2}, offset in pixels
// and the outputs are, with S = sum of w_n:
//   filtered_reflection                rgb = sum w_n reflection_n.rgb / max(S, 1e-3), a = S
//   filtered_reflection_STD_ray_depth  rounds 0, 1: (mean of the squared radiance, mean ray
//                                      depth); round 0 squares reflection_n.rgb, round 1 takes
//                                      the means of round 0 (reflection_STD_ray_depth.xyz)
//                                      round 2: (sqrt(max(mean square - mean^2, 0)), mean ray
//                                      depth), the per-channel standard deviation that
//                                      TemporalDenoiseReflection clamps its history to
// A pixel without a ray this frame (checkerboard, or a screen trace hit without history) has
// reflection.w = 0 in round 0 and receives its neighbours' weighted mean; its a = S is then the
// sum of their weights. reflection.w = 1 on every ray pixel, so a > 0 after round 0 means "has a
// filtered value". Skipped pixels keep 0 from the clear (and get 0 copied back).
//
// Notes:
//   - The three rounds are one entry with the round in push constant arg0. The round only
//     changes constants (step, which squared radiance is averaged, the last round's standard
//     deviation), not the textures, but the entry still branches once, uniformly, on arg0 and
//     calls a body specialized per round (spatialFilterReflection<ROUND>) so that each round
//     compiles with constant step and mode. arg0 > 2 runs round 2.
//   - Pixels without a specular lobe (gi_material giHasSpecularLobe: VKSRT MAT_LAMBERTIAN and
//     MAT_EMISSIVE) are skipped and stay 0, as their reflection rays are
//     (ShouldTraceReflectionRay); FinalComposition gives them no glossy term (giSpecularAlbedo =
//     0). Their reflection.w is 0 in every round, so they are never taps either.
//   - The view direction is taken at the pixel corner (ScreenToNDC2 of the integer
//     coordinates), unlike SpawnReflectionRays' pixel center.

// Filter radius in taps (5 x 5 window).
static const int kReflectionFilterRadius = 2;
// Last round: writes the standard deviation.
static const uint kReflectionFilterLastRound = 2u;

[ForceInline]
void spatialFilterReflection<let ROUND : uint>(uint2 DispatchID)
{
    CameraDescription C = GetCameraDescription();
    if (IsOutOfFilm(C, DispatchID))
        return;
    const int2 PixelCoords = int2(DispatchID);
    const float LinearDepth = GetFilteredDepthTexture(C).Load(int3(PixelCoords, 0));
    if (LinearDepth == 0.0f)
        return; // Transparent
    const GIMaterial M = FetchMaterial(C, PixelCoords);
    // No specular lobe: no fine reflection (see above)
    if (!giHasSpecularLobe(M))
        return;
    const float3 ViewDirection = -NDC2ToCameraDirection(C, ScreenToNDC2(float2(PixelCoords)));
    const float RoughnessAlpha = squared(M.Roughness);
    const ONB Basis = buildONB(M.Normal);
    const float3 Tangent = Basis.u;
    const float3 Bitangent = Basis.v;
    const float3 LocalViewDirection = float3(
        dot(Tangent, ViewDirection),
        dot(Bitangent, ViewDirection),
        dot(M.Normal, ViewDirection)
    );

    float3 SumReflection = float3(0.0f);
    float4 SumSquaredReflectionRayDepth = float4(0.0f);
    float SumSampleCount = 0.0f;
    const int StepSize = 1 << int(ROUND);
    for (int i = -kReflectionFilterRadius; i <= kReflectionFilterRadius; i++)
    {
        for (int j = -kReflectionFilterRadius; j <= kReflectionFilterRadius; j++)
        {
            const int2 Offset = int2(i, j) * StepSize;
            const int2 NeighborCoords = PixelCoords + Offset;
            if (IsOutOfFilm(C, NeighborCoords))
                continue;
            const uint2 NeighborTexel = uint2(NeighborCoords);
            const float4 NeighborRadiance = g_RWReflectionTexture[NeighborTexel];
            const float NeighborLinearDepth = GetFilteredDepthTexture(C).Load(int3(NeighborCoords, 0));
            if (NeighborLinearDepth == 0.0f || NeighborRadiance.w == 0.0f)
                continue; // Transparent or no sample.
            const float DepthWeight = GetFilterPositionWeight(NeighborLinearDepth, LinearDepth);
            const float3 NeighborReflectionRayDirection = unpackNormal(g_RWReflectionDirectionTexture[NeighborTexel]);
            const float4 NeighborSTDRayDepth = g_RWReflectionSTDRayDepthTexture[NeighborTexel];
            const float NeighborReflectionRayDepth = NeighborSTDRayDepth.w;
            const float3 LightDirection = NeighborReflectionRayDirection;
            const float3 HalfVector = normalize(ViewDirection + LightDirection);
            const float DotNH = saturate(dot(M.Normal, HalfVector));
            const float DotNV = saturate(dot(M.Normal, ViewDirection));
            // The pdf weight helps little and is costly.
            float PdfWeight = dot(LightDirection, M.Normal) <= 0.0f
                ? 0.0f
                : sampleGGXPDF(RoughnessAlpha, DotNH, DotNV, LocalViewDirection);
            if (isnan(PdfWeight))
                PdfWeight = 0.0f;
            // Clamp to 1 (no more than 1 sample)
            PdfWeight = saturate(PdfWeight);
            const float GaussianWeight = DilatedConvolutionKernelWeight(
                float2(Offset), UB.Reflection_InvFilterRadius, UB.Reflection_InvFilterRadius2);
            float Similarity = DepthWeight * PdfWeight * GaussianWeight;
            // If the pixel is current pixel, overwrite the similarity to 1
            Similarity = all(Offset == int2(0)) ? 1.0f : Similarity;
            const float Weight = Similarity * NeighborRadiance.w;
            SumReflection += NeighborRadiance.rgb * Weight;
            float3 NeighborRadianceSquared;
            if (ROUND == 0u)
                NeighborRadianceSquared = NeighborRadiance.rgb * NeighborRadiance.rgb;
            else
                NeighborRadianceSquared = NeighborSTDRayDepth.xyz;
            SumSquaredReflectionRayDepth += float4(NeighborRadianceSquared, NeighborReflectionRayDepth) * Weight;
            SumSampleCount += Weight;
        }
    }
    const float3 AvgReflection = SumReflection / max(SumSampleCount, 1e-3f);
    g_RWFilteredReflectionTexture[DispatchID] = float4(AvgReflection, SumSampleCount);
    const float4 AvgSquaredRayDepth = SumSquaredReflectionRayDepth / max(SumSampleCount, 1e-3f);

    if (ROUND == kReflectionFilterLastRound)
    {
        const float3 STD = sqrt(max(AvgSquaredRayDepth.xyz - AvgReflection * AvgReflection, float3(0.0f)));
        g_RWFilteredReflectionSTDRayDepthTexture[DispatchID] = float4(STD, AvgSquaredRayDepth.w);
    }
    else
    {
        g_RWFilteredReflectionSTDRayDepthTexture[DispatchID] = AvgSquaredRayDepth;
    }
}

[shader("compute")]
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void SpatialFilterReflection(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    // Uniform over the dispatch (push constant).
    if (pc.arg0 == 0u)
        spatialFilterReflection<0u>(dispatchThreadID.xy);
    else if (pc.arg0 == 1u)
        spatialFilterReflection<1u>(dispatchThreadID.xy);
    else
        spatialFilterReflection<kReflectionFilterLastRound>(dispatchThreadID.xy);
}

// ---------------------------------------------------------------------------------------------
// TemporalDenoiseReflection (fine reflection and fallback reflection)
// ---------------------------------------------------------------------------------------------
// T x T, direct, ceil(W / 16) x ceil(H / 16) groups, one thread per pixel, no push constants.
// Runs after the 3 rounds of SpatialFilterReflection. Pixels outside the film or below
// UB.OpaqueThreshold (empty pixels) are skipped and keep both textures unchanged.
//
// Reprojection. The pixel center at its G_zdepth[cur] goes through UB.MainCamera.Reprojection
// to the previous frame ("world"), and so does the mirrored hit: the same screen position at
// linear depth d + ray depth (reflection_STD_ray_depth.w after the spatial filter), which
// assumes a locally planar reflector ("hit"). A reprojection inside the previous screen
// ([-1, 1]^2) gives the 2 x 2 previous-frame texels around it with bilinear weights,
// multiplied by
//   occlusion  1 if |d_hist - d_prev| < d_prev x UB.DI_Denoiser_DepthThreshold x
//              lerp(0.5, 1.5, interleaved gradient noise) / clamp(saturate(N.V), 0.1, 1), else 0;
//              d_hist from G_zdepth[prev], d_prev = the reprojected depth (world) or the current
//              depth d (hit)
//   normal     exp((saturate(N_hist . N) - 1) x 1.5), G_normal[prev] (world reflection only)
// and normalised by max(sum, 1e-3) (reflection) or max(sum, 1e-6) (fallback reflection, the
// weights of TemporalDenoiseLighting: occlusion x bilinear only). The history value is the
// weighted sum of the texels (rgb and sample count a).
//
// reflection[cur] (filtered; a clamped to 1) is blended with the two histories reflection[prev]:
//   each history weight = its sample count x saturate(exp2(-0.02 x lum(old - new))), both 1 if
//   new.a < 0.1; their weighted mean, each history colour clamped to new +- the standard
//   deviation of the spatial filter (reflection_STD_ray_depth.xyz), with count c = the weighted
//   mean of their counts, gives (colour x c, c); new is added as is (rgb with weight 1, a); the
//   sum is scaled down to the sample count limit clamp(8 x UB.Denoiser_Reflection_MaxSampleCount
//   x vignette, 1, UB.Denoiser_Reflection_MaxSampleCount) (vignette toward the screen edges
//   because of the screen traces), and reflection[cur] = (rgb / max(a, 0.5), a).
// fallback_reflection[cur] (SSRC_Integrate; a = 1 on covered pixels) is blended with the
// world history fallback_reflection[prev] when the world reprojection is on screen:
//   old count clamped to max(UB.FallbackReflection_Denoiser_TargetNumSamples - new.a, 0) (0 while
//   UB.FallbackReflection_NoTemporalDenoising), count = clamped old + new.a,
//   fallback_reflection[cur] = (lerp(new, old, clamped old / max(count, 1e-4)), count);
//   otherwise it is left as SSRC_Integrate wrote it.
// Frames without valid history (a history reset clears every [prev] copy): every history count
// is 0, so both textures restart from the current values.
//
// Notes:
//   - The fallback reflection is denoised here, with the weights of TemporalDenoiseLighting,
//     which only denoises direct / indirect illumination. While GIReflectionStage is not
//     recorded, fallback_reflection[cur] stays as SSRC_Integrate wrote it; FinalComposition
//     shows no glossy term then (UB.NoReflection = 1).
//   - The history taps are Loads of the 2 x 2 texels clamped to the screen, in the order
//     (00, 10, 01, 11). The interleaved gradient noise and the depth thresholds are computed
//     once and shared by every reprojection block.
//   - The luminance difference scale is fixed at 0.02 (= 1e-2 x exp2(1)): exposure belongs to
//     the downstream tonemap pass and is not in GIUniformBlock.
//   - A history texel (of either texture) with a non-finite component is invalid history:
//     its tap gets weight 0 before the normalisation and contributes nothing, so a pixel whose
//     taps are all invalid restarts from the current value. A non-finite current value
//     (reflection[cur] or fallback_reflection[cur] texel) is taken as 0 (no sample). The
//     standard deviation / ray depth texel goes through sanitizeNonNeg(., 65504): NaN -> 0,
//     +Inf (an fp16 overflow of the squared radiance in the spatial filter) -> 65504, i.e.
//     effectively no clamping.

// Luminance difference scale (see above).
static const float kReflectionLuminanceDiffScale = 0.02f;

// Previous-frame 2 x 2 bilinear footprint, taps in the order (00, 10, 01, 11).
struct GIReflectionHistoryFootprint
{
    int2 Texel[4];
    float4 BilinearWeights;
};

GIReflectionHistoryFootprint giGetReflectionHistoryFootprint(float2 PreviousNDC2)
{
    GIReflectionHistoryFootprint F;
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

// Depth occlusion weights (1 = the history texel shows the same surface).
float4 giReflectionHistoryOcclusionWeights(CameraDescription C, GIReflectionHistoryFootprint F,
                                           float PrevLinearDepth, float4 DepthThresholds)
{
    float4 HistoryLinearDepths;
    for (uint t = 0u; t < 4u; ++t)
        HistoryLinearDepths[t] = ZDepthToLinear(C, GetHistoryZDepthTexture(C).Load(int3(F.Texel[t], 0)));
    const float4 DepthDistances = abs(HistoryLinearDepths - PrevLinearDepth);
    return select(DepthDistances < PrevLinearDepth * DepthThresholds, float4(1.0f), float4(0.0f));
}

float4 giReflectionHistoryNormalWeights(CameraDescription C, GIReflectionHistoryFootprint F, float3 Normal)
{
    float4 NormalWeights;
    for (uint t = 0u; t < 4u; ++t)
    {
        const float3 HistoryNormal = normalize(2.0f * GetHistoryNormalTexture(C).Load(int3(F.Texel[t], 0)).xyz - 1.0f);
        NormalWeights[t] = dot(HistoryNormal, Normal);
    }
    return exp((saturate(NormalWeights) - 1.0f) * 1.5f);
}

// Weighted history value (rgb and sample count) of the footprint. Weights are the tap weights
// before normalisation; a non-finite texel is invalid history and gets weight 0 (and is not
// read into the sum). The weights are normalised by max(sum of the valid ones, MinWeightSum).
float4 giReflectionResolveHistory(Texture2D<float4> History, GIReflectionHistoryFootprint F, float4 Weights,
                                  float MinWeightSum)
{
    float4 Texels[4];
    for (uint t = 0u; t < 4u; ++t)
    {
        const float4 Texel = History.Load(int3(F.Texel[t], 0));
        const bool bValid = giReflectionIsFinite(Texel);
        Texels[t] = bValid ? Texel : float4(0.0f);
        Weights[t] = bValid ? Weights[t] : 0.0f;
    }
    Weights = Weights / max(dot(Weights, float4(1.0f)), MinWeightSum);
    return Texels[0] * Weights.x + Texels[1] * Weights.y + Texels[2] * Weights.z + Texels[3] * Weights.w;
}

[shader("compute")]
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void TemporalDenoiseReflection(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 DispatchID = dispatchThreadID.xy;
    CameraDescription C = GetCameraDescription();
    if (IsOutOfFilm(C, DispatchID))
        return;
    const int2 PixelCoords = int2(DispatchID);
    const GIMaterial M = FetchMaterial(C, PixelCoords);
    if (M.Alpha < UB.OpaqueThreshold)
        return;
    const float PixelZDepth = GetZDepthTexture(C).Load(int3(PixelCoords, 0));
    const float2 ScreenPosition = float2(PixelCoords) + 0.5f;
    const float3 WorldNDC = float3(ScreenToNDC2(ScreenPosition), PixelZDepth);
    const float WorldLinearDepth = ZDepthToLinear(C, WorldNDC.z);
    // NaN -> 0, Inf -> fp16 max (see above)
    const float4 STDRayDepth = sanitizeNonNeg(g_RWReflectionSTDRayDepthTexture[DispatchID], FP16_MAX);
    // By assuming the screen pixel lies on a local planar, we can do a second reprojection by
    // mirroring the hit.
    const float HitLinearDepth = WorldLinearDepth + STDRayDepth.w;
    const float3 HitNDC = float3(WorldNDC.xy, LinearToZDepth(C, HitLinearDepth));
    const float3 PreviousWorldNDC = ReprojectToPreviousNDCFromNDC(C, WorldNDC);
    const float3 PreviousHitNDC = ReprojectToPreviousNDCFromNDC(C, HitNDC);
    const float3 ViewDirection = -NDC2ToCameraDirection(C, WorldNDC.xy);
    const float3 Normal = normalize(GetNormalTexture(C).Load(int3(PixelCoords, 0)).xyz - 0.5f);

    // Shared by every reprojection block below.
    const float Noise = interleavedGradientNoise(NDC2ToUV(WorldNDC.xy) * float2(C.FilmDimensions),
                                                 float(UB.FrameIndex));
    float4 DepthThresholds = float4(UB.DI_Denoiser_DepthThreshold * lerp(0.5f, 1.5f, Noise));
    // UE's resolution for disocclusion misses on geometry edges
    DepthThresholds /= clamp(saturate(dot(ViewDirection, Normal)), 0.1f, 1.0f);

    // Current values; a non-finite texel counts as 0 (no sample).
    float4 NewReflection = g_RWReflectionTexture[DispatchID];
    if (!giReflectionIsFinite(NewReflection))
        NewReflection = float4(0.0f);
    float4 NewFallbackReflection = g_RWFallbackReflectionTexture[DispatchID];
    if (!giReflectionIsFinite(NewFallbackReflection))
        NewFallbackReflection = float4(0.0f);

    float4 OldWorldReflection = float4(0.0f);
    float4 OldHitReflection = float4(0.0f);
    float4 DenoisedFallbackReflection = NewFallbackReflection;
    // Reproject from previous pixel
    if (all(PreviousWorldNDC.xy >= -1.0f) && all(PreviousWorldNDC.xy <= 1.0f))
    {
        const GIReflectionHistoryFootprint F = giGetReflectionHistoryFootprint(PreviousWorldNDC.xy);
        const float PrevLinearDepth = ZDepthToLinear(C, PreviousWorldNDC.z);
        const float4 OcclusionWeights = giReflectionHistoryOcclusionWeights(C, F, PrevLinearDepth, DepthThresholds);
        const float4 NormalWeights = giReflectionHistoryNormalWeights(C, F, Normal);
        OldWorldReflection = giReflectionResolveHistory(
            g_HistoryReflectionTexture, F, OcclusionWeights * F.BilinearWeights * NormalWeights, 1e-3f);

        // Fallback reflection (TemporalDenoiseLighting)
        const float4 OldFallbackReflection = giReflectionResolveHistory(
            g_HistoryFallbackReflectionTexture, F, OcclusionWeights * F.BilinearWeights, 1e-6f);
        const float NewSampleCount_FallbackReflection = NewFallbackReflection.a;
        float OldSampleCount = OldFallbackReflection.a;
        if (UB.FallbackReflection_NoTemporalDenoising != 0u)
            OldSampleCount = 0.0f;
        const float ClampedOldSampleCount = min(OldSampleCount,
            max(UB.FallbackReflection_Denoiser_TargetNumSamples - NewSampleCount_FallbackReflection, 0.0f));
        const float SampleCount = ClampedOldSampleCount + NewSampleCount_FallbackReflection;
        const float BlendingFactor = ClampedOldSampleCount / max(SampleCount, 1e-4f);
        DenoisedFallbackReflection = float4(
            lerp(NewFallbackReflection.rgb, OldFallbackReflection.rgb, BlendingFactor),
            SampleCount
        );
    }
    // Reproject from previous hit
    if (all(PreviousHitNDC.xy >= -1.0f) && all(PreviousHitNDC.xy <= 1.0f))
    {
        const GIReflectionHistoryFootprint F = giGetReflectionHistoryFootprint(PreviousHitNDC.xy);
        // Just reuse current frame's depth
        const float PrevLinearDepth = WorldLinearDepth;
        const float4 OcclusionWeights = giReflectionHistoryOcclusionWeights(C, F, PrevLinearDepth, DepthThresholds);
        OldHitReflection = giReflectionResolveHistory(
            g_HistoryReflectionTexture, F, OcclusionWeights * F.BilinearWeights, 1e-3f);
    }

    // Clamping and blending
    NewReflection.a = min(NewReflection.a, 1.0f); // Clamp to 1
    float4 DenoisedReflection = float4(0.0f);
    {
        float HistoryHitW = OldHitReflection.a *
            saturate(exp2(-kReflectionLuminanceDiffScale * giReflectionLuminance(OldHitReflection.rgb - NewReflection.rgb)));
        float HistoryWorldW = OldWorldReflection.a *
            saturate(exp2(-kReflectionLuminanceDiffScale * giReflectionLuminance(OldWorldReflection.rgb - NewReflection.rgb)));
        if (NewReflection.w < 1e-1f)
        {
            // Insufficient new samples found, drop dual blending heuristics from local reflection
            // distribution
            HistoryHitW = 1.0f;
            HistoryWorldW = 1.0f;
        }
        const float DualWeight = max(HistoryHitW + HistoryWorldW, 1e-7f);
        const float3 NeighborSTD = STDRayDepth.xyz;
        const float Scale = 1.0f;
        const float3 NeighborMin = NewReflection.rgb - NeighborSTD * Scale;
        const float3 NeighborMax = NewReflection.rgb + NeighborSTD * Scale;
        const float3 DualColor = (HistoryHitW * clamp(OldHitReflection.rgb, NeighborMin, NeighborMax) +
                                  HistoryWorldW * clamp(OldWorldReflection.rgb, NeighborMin, NeighborMax)) / DualWeight;
        const float DualCount = (HistoryHitW * OldHitReflection.w + HistoryWorldW * OldWorldReflection.w) / DualWeight;
        // Pre-multiply the sample count for later blending
        DenoisedReflection = float4(DualColor * DualCount, DualCount);
    }
    DenoisedReflection += NewReflection;

    // Vignette reflections around the screen (because we've used some screen tracing techniques)
    float MaxSampleCount = 0.0f;
    {
        const float2 UV = (float2(PixelCoords) + 0.5f) / float2(UB.ScreenDimensions);
        const float2 EdgeDistances = UV * (1.0f - UV.yx);
        const float Vignette = pow(15.0f * EdgeDistances.x * EdgeDistances.y, 0.25f);
        MaxSampleCount = clamp(8.0f * UB.Denoiser_Reflection_MaxSampleCount * Vignette, 1.0f,
                               UB.Denoiser_Reflection_MaxSampleCount);
    }
    if (DenoisedReflection.a > MaxSampleCount)
    {
        const float Factor = MaxSampleCount / DenoisedReflection.a;
        DenoisedReflection.rgb *= Factor;
        DenoisedReflection.a = MaxSampleCount;
    }
    g_RWReflectionTexture[DispatchID] = float4(
        DenoisedReflection.rgb / max(DenoisedReflection.a, 0.5f), // A larger divisor to prevent fireflies
        DenoisedReflection.a
    );
    g_RWFallbackReflectionTexture[DispatchID] = DenoisedFallbackReflection;
}
