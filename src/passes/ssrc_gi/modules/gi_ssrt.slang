// Screen-space ray tracing against the near HZB, plus the shared kernel body of the three
// screen trace entries as the generic traceRaysInScreenSpace<MODE>().
//
// Usage: `import gi_ssrt;` from a GI kernel file under src/passes/ssrc_gi/ (this module imports
// gi_bindings, found through -I src/passes/ssrc_gi/modules). The three
// entries are one line each:
//
//   [[vk::push_constant]] GIPushConstants pc;
//   [shader("compute")] [numthreads(WAVE_SIZE, 1, 1)]
//   void TraceRaysInScreenSpace(uint3 id : SV_DispatchThreadID)                 // gi_direct
//   { traceRaysInScreenSpace<MODE_DI>(id.x, pc.arg0, pc.arg1 != 0u); }
//   ... TraceRaysInScreenSpaceForSSRC       -> traceRaysInScreenSpace<MODE_SSRC>      // gi_probe_kernels
//   ... TraceRaysInScreenSpaceForReflection -> traceRaysInScreenSpace<MODE_REFLECTION> // gi_reflection
//
// Arguments of traceRaysInScreenSpace (all from GIPushConstants):
//   DispatchID      SV_DispatchThreadID.x
//   RayListParity   compaction parity p: the kernel reads
//                   gCounters[GI_COUNTER_RAY_TO_TRACE_COUNT_0 + p] and
//                   g_RWRayToTraceListBuffer_p
//   bSkipTrace      "do not trace" mode of TraceRaysInScreenSpaceForSSRC (use_ssrt off). The
//                   kernel returns without touching the ray. SSRC_SampleProbeUpdateRays already
//                   wrote every valid ray as not hit with TMin 0 and every invalid ray as hit
//                   with TMin 0, so the following compaction hands every valid ray to ray
//                   query. This is equivalent to skipping the dispatch.
//
// Mode differences:
//   MODE_DI          origin from the ray's screen UV + filtered depth; no hit shading
//   MODE_SSRC        origin = screen probe world position; a reprojectable hit writes the
//                    probe update ray result from g_HistoryDiffuseRadianceWithoutEmission with
//                    bBypass set
//   MODE_REFLECTION  origin as MODE_DI; a reprojectable hit writes g_RWReflectionTexture and
//                    g_RWReflectionSTDRayDepthTexture at the ray's pixel from g_HistoryRadiance
// The mode is a generic value parameter (macros do not cross import boundaries), so each entry
// is specialized at compile time and only the resources of its mode are accessed.
//
// GetScreenTraceBiasedOrigin (the kernel's normal bias, factored out) is public: the ray query
// trace of the same rays (TraceShadowRays) starts from the same biased origin.
//
// The kernels run as W ([numthreads(32, 1, 1)], full subgroups). ScreenSpaceRayTrace has an
// optional low-occupancy early exit (WaveActiveCountBits(true) compared with a fixed
// threshold); it is compiled out, see SSRT_TERMINATE_ON_LOW_OCCUPANCY below.
//
// Private helpers (internal, ssrt_ prefix): minimal copies of what the SSRT path needs from
// gi_common / gi_probes (gi_common is imported only for the matrix and NDC / UV helpers).
// They could be replaced by the gi_common / gi_probes originals:
//   gi_common: ssrt_GetCameraType, ssrt_FilmToNDC2,
//     ssrt_NDC2ToCameraDirectionUnnormalized, ssrt_NDC2ToCameraOrigin,
//     ssrt_RecoverWorldSpacePositionNDC2, ssrt_RecoverWorldSpacePosition, ssrt_ZDepthToLinear,
//     ssrt_ReprojectToPreviousUVWFromUVW, ray queue access (SSRT_RAY_FLAG_*,
//     ssrt_FetchRayToTraceCount, ssrt_FetchRayToTraceListEntry, ssrt_FetchRayDirection,
//     ssrt_WriteRayTraceFlags)
//   gi_probes: ssrt_ProbeUpdateRayResult, ssrt_FetchProbeUpdateRayResult,
//     ssrt_WriteProbeUpdateRayResult, ssrt_GetProbeUpdateRayProbeIndex,
//     ssrt_GetScreenProbePosition
//
// Run-to-run determinism:
//   - MODE_SSRC returns without touching an invalid probe update ray of
//     SSRC_SampleProbeUpdateRays (InvPdf 0, hit with TMin 0, direction not written), as
//     bSkipTrace does; tracing it would follow whatever direction is left in the queue.
//   - The history depth test noise of MODE_DI / MODE_REFLECTION is seeded by the ray's pixel,
//     not by RayIndex, which SampleLightRays / SpawnReflectionRays assign with atomics.
module gi_ssrt;

#include "gi_constants.h"

import gi_bindings;
import gi_common; // ClipMatrix, NDC2ToUV, UVToNDC2
import math_utils;
import octahedral;
import packing;

// ---------------------------------------------------------------------------------------------
// Modes of traceRaysInScreenSpace<MODE>, also the MODE values of gi_raytrace's
// traceRays<MODE, INDIRECT> (ray query entries), which imports them from here.
// ---------------------------------------------------------------------------------------------
public static const uint MODE_DI = 0u;          // direct lighting shadow rays (TraceRaysInScreenSpace)
public static const uint MODE_SSRC = 1u;        // probe update rays (..ForSSRC)
public static const uint MODE_REFLECTION = 2u;  // reflection rays (..ForReflection)

// Low-occupancy early exit of the HZB traversal loop; off.
static const bool SSRT_TERMINATE_ON_LOW_OCCUPANCY = false;

// ---------------------------------------------------------------------------------------------
// Private copies of gi_common helpers
// ---------------------------------------------------------------------------------------------

// ray_to_trace_flags = hit bit | asuint(TMin)
static const uint SSRT_RAY_FLAG_HIT_BIT = 0x80000000u;
static const uint SSRT_RAY_FLAG_TMIN_MASK = 0x7fffffffu;

int ssrt_GetCameraType(CameraDescription C)
{
    // Lowest 4 bits specify the camera type
    return int(C.Flags & 0xfu);
}

float2 ssrt_FilmToNDC2(CameraDescription C, float2 Film)
{
    float2 UV = Film / float2(C.FilmDimensions);
    return UVToNDC2(UV);
}

float3 ssrt_NDC2ToCameraDirectionUnnormalized(CameraDescription C, float2 NDC2)
{
    if (ssrt_GetCameraType(C) == CAMERA_TYPE_ORTHOGRAPHIC)
    {
        return C.Direction;
    }
    return C.Right * NDC2.x + C.Up * NDC2.y + C.Direction;
}

float3 ssrt_NDC2ToCameraOrigin(CameraDescription C, float2 NDC2)
{
    if (ssrt_GetCameraType(C) == CAMERA_TYPE_ORTHOGRAPHIC)
    {
        return C.Position + C.Right * NDC2.x + C.Up * NDC2.y;
    }
    return C.Position;
}

float3 ssrt_RecoverWorldSpacePositionNDC2(CameraDescription C, float2 NDC2, float LinearDepth)
{
    float3 Direction = ssrt_NDC2ToCameraDirectionUnnormalized(C, NDC2);
    float3 Origin = ssrt_NDC2ToCameraOrigin(C, NDC2);
    return Origin + LinearDepth * Direction;
}

float3 ssrt_RecoverWorldSpacePosition(CameraDescription C, float2 FilmPosition, float LinearDepth)
{
    float2 NDC2 = ssrt_FilmToNDC2(C, FilmPosition);
    return ssrt_RecoverWorldSpacePositionNDC2(C, NDC2, LinearDepth);
}

float ssrt_ZDepthToLinear(CameraDescription C, float ZDepth)
{
    if (ssrt_GetCameraType(C) == CAMERA_TYPE_ORTHOGRAPHIC)
    {
        return ZDepth * (C.FarPlane - C.NearPlane) + C.NearPlane;
    }
    return -C.NearPlane * C.FarPlane / (-C.FarPlane + ZDepth * (C.FarPlane - C.NearPlane));
}

float3 ssrt_ReprojectToPreviousUVWFromUVW(CameraDescription C, float3 UVW)
{
    float3 NDC = float3(UVToNDC2(UVW.xy), UVW.z);
    float3 ReprojectedNDC = transformPointWithPerspectiveDivide(C.Reprojection, NDC);
    return float3(NDC2ToUV(ReprojectedNDC.xy), ReprojectedNDC.z);
}

// Ray queue (SoA). Parity p selects RAY_TO_TRACE_COUNT_p and ray_to_trace_list[p].
uint ssrt_FetchRayToTraceCount(uint Parity)
{
    return gCounters[GI_COUNTER_RAY_TO_TRACE_COUNT_0 + Parity];
}

uint ssrt_FetchRayToTraceListEntry(uint Parity, uint Index)
{
    return Parity == 0u ? g_RWRayToTraceListBuffer_0[Index] : g_RWRayToTraceListBuffer_1[Index];
}

// FetchRayToTrace(RayIndex, ..., bFetchOrigin = false).Direction
float3 ssrt_FetchRayDirection(uint RayIndex)
{
    return octahedron01ToUnitVector(unpackUnorm16x2(g_RWRayToTraceDirectionBuffer[RayIndex]));
}

void ssrt_WriteRayTraceFlags(uint RayIndex, bool bHit, float TMin)
{
    uint Flags = (bHit ? SSRT_RAY_FLAG_HIT_BIT : 0u) | asuint(abs(TMin));
    g_RWRayToTraceFlagsBuffer[RayIndex] = Flags;
}

// ---------------------------------------------------------------------------------------------
// Private copies of gi_probes helpers
// ---------------------------------------------------------------------------------------------
struct ssrt_ProbeUpdateRayResult
{
    bool   bBypass;
    float  InvPdf;
    float3 Radiance;
};

// Bits: x = f16(R) | f16(G) << 16 with bBypass in bit 31, y = f16(B) | f16(InvPdf) << 16.
ssrt_ProbeUpdateRayResult ssrt_FetchProbeUpdateRayResult(uint RayIndex)
{
    uint2 Packed = g_RWProbeUpdateRayResultBuffer[RayIndex];
    ssrt_ProbeUpdateRayResult Result;
    Result.bBypass = (Packed.x & 0x80000000u) != 0u;
    Packed.x &= 0x7fffffffu;
    float4 RadianceInvPdf = unpackFp16x4(Packed);
    Result.InvPdf = RadianceInvPdf.w;
    Result.Radiance = RadianceInvPdf.xyz;
    return Result;
}

void ssrt_WriteProbeUpdateRayResult(uint RayIndex, ssrt_ProbeUpdateRayResult Result)
{
    // packFp16NonNeg leaves the fp16 sign bits 0, so bit 31 is free for bBypass.
    uint2 Packed = packFp16NonNeg(float4(Result.Radiance, Result.InvPdf));
    if (Result.bBypass)
        Packed.x |= 0x80000000u;
    g_RWProbeUpdateRayResultBuffer[RayIndex] = Packed;
}

int2 ssrt_GetProbeUpdateRayProbeIndex(uint RayIndex)
{
    return unpackUint16x2(g_RWProbeUpdateRayProbeBuffer[RayIndex / uint(WAVE_SIZE)]);
}

float3 ssrt_GetScreenProbePosition(int2 ProbeIndex)
{
    return g_RWProbeWorldPositionTexture[uint2(ProbeIndex)].xyz;
}

// ---------------------------------------------------------------------------------------------
// Screen-space ray tracing
// ---------------------------------------------------------------------------------------------

// Copy-pasted from UE
/*
* Clips a ray to an AABB.  Does not handle rays parallel to any of the planes.
*
* @param RayOrigin - The origin of the ray in world space.
* @param RayEnd - The end of the ray in world space.
* @param BoxMin - The minimum extrema of the box.
* @param BoxMax - The maximum extrema of the box.
* @return - Returns the closest intersection along the ray in x, and furthest in y.
*			If the ray did not intersect the box, then the furthest intersection <= the closest intersection.
*			The intersections will always be in the range [0,1], which corresponds to [RayOrigin, RayEnd] in worldspace.
*			To find the world space position of either intersection, simply plug it back into the ray equation:
*			WorldPos = RayOrigin + (RayEnd - RayOrigin) * Intersection;
*/
public float2 LineBoxIntersect(float3 RayOrigin, float3 RayEnd, float3 BoxMin, float3 BoxMax)
{
    float3 InvRayDir = 1.0f / (RayEnd - RayOrigin);

    // find the ray intersection with each of the 3 planes defined by the minimum extrema.
    float3 FirstPlaneIntersections = (BoxMin - RayOrigin) * InvRayDir;
    // find the ray intersection with each of the 3 planes defined by the maximum extrema.
    float3 SecondPlaneIntersections = (BoxMax - RayOrigin) * InvRayDir;
    // get the closest of these intersections along the ray
    float3 ClosestPlaneIntersections = min(FirstPlaneIntersections, SecondPlaneIntersections);
    // get the furthest of these intersections along the ray
    float3 FurthestPlaneIntersections = max(FirstPlaneIntersections, SecondPlaneIntersections);

    float2 BoxIntersections;
    // find the furthest near intersection
    BoxIntersections.x = max(ClosestPlaneIntersections.x, max(ClosestPlaneIntersections.y, ClosestPlaneIntersections.z));
    // find the closest far intersection
    BoxIntersections.y = min(FurthestPlaneIntersections.x, min(FurthestPlaneIntersections.y, FurthestPlaneIntersections.z));
    // clamp the intersections to be between RayOrigin and RayEnd on the ray
    return saturate(BoxIntersections);
}

// Modified from UE5's SSRT implementation. Stackless near-HZB traversal: mip -1 is the full resolution z depth
// (ZDepthTexture, sampled in screen UV), mips 0.. are NearHZBTexture (sampled in HZB UV).
// Depths are D3D-style z in [0, 1]; the near HZB stores the nearest z per texel.
//   bHit              a trustworthy hit was found
//   OutHitUVZ         screen UV + z of the hit (or of the last position if no hit)
//   OutLastVisibleUVZ screen UV + z of the last position known to be above the surface
//   OutHitTileZ       z of the depth texel at the hit (0 if the ray never went below)
// MinWarpOccupancy is only read when SSRT_TERMINATE_ON_LOW_OCCUPANCY is enabled.
public void ScreenSpaceRayTrace(
    CameraDescription C,
    Texture2D<float> ZDepthTexture,
    Texture2D<float> NearHZBTexture,
    float3 RayWorldOrigin,
    float3 RayWorldDirection,
    float  MaxTraceDistance,
    int    MaxNumIterations,
    float  RelTexelThickness,
    int    MinWarpOccupancy,
    inout  bool   bHit,
    inout  float3 OutHitUVZ,
    inout  float3 OutLastVisibleUVZ,
    inout  float  OutHitTileZ)
{
    // UV + Linear Depth
    float3 RayStartUVW;
    {
        float3 Homogeneous = transformPointWithPerspectiveDivide(C.ProjectionView, RayWorldOrigin);
        RayStartUVW = float3(
            NDC2ToUV(Homogeneous.xy) * C.UVToHZB_ScaleOffset.xy,
            Homogeneous.z
        );
    }
    // UV + Linear Depth
    float3 RayEndUVW;
    {
        float3 ViewRayDirection = transformVector(ClipMatrix(C.View), RayWorldDirection);
        float OriginLinearDepth = -mul(C.View, float4(RayWorldOrigin, 1.0f)).z;
        // Clamp the ray end to the near plane, avoid bad homogenous coordinates
        float RayEndWorldDistance = ViewRayDirection.z > 0.0f
            ? min(0.99f * (OriginLinearDepth - C.NearPlane) / ViewRayDirection.z, MaxTraceDistance)
            : MaxTraceDistance;

        float3 RayWorldEnd = RayWorldOrigin + RayWorldDirection * RayEndWorldDistance;
        float3 Homogeneous = transformPointWithPerspectiveDivide(C.ProjectionView, RayWorldEnd);
        RayEndUVW = float3(NDC2ToUV(Homogeneous.xy) * C.UVToHZB_ScaleOffset.xy, Homogeneous.z);

        float2 ScreenEdgeIntersections = LineBoxIntersect(RayStartUVW, RayEndUVW, float3(0.0f, 0.0f, 0.0f),
            float3(C.UVToHZB_ScaleOffset.xy, 1.0f));

        // Recalculate end point where it leaves the screen
        RayEndUVW = RayStartUVW + (RayEndUVW - RayStartUVW) * ScreenEdgeIntersections.y;
    }

    float3 RayDirectionUVW = RayEndUVW - RayStartUVW;
    // Offset to pick which XY boundary planes to intersect
    //  First Texel
    // +------------+ << this boundary is tested agains first.
    // |   \        |
    // |    \       |
    // |     x      | << ray origin
    // |            |
    // +------------+

    float2 FloorOffset = select(RayDirectionUVW.xy < 0.0f, float2(0.0f, 0.0f), float2(1.0f, 1.0f));

    // Tracing states
    int MipLevel = -1;  // -1 stands for the full resolution depth buffer
    float CurrentT = 0.0f;  // Ray T
    float3 CurrentUVW = RayStartUVW;

    // Step out of current tile (HZB texel) without hit test to avoid self-intersection
    bool bStepOutOfCurrentTile = true;

    if (bStepOutOfCurrentTile)
    {
        float MipLevelForStepOut = float(MipLevel);
        float2 CurrentMipTexelSize = exp2(MipLevelForStepOut) * C.HZBBaseTexelSize;
        float2 CurrentMipResolution = 1.0f / CurrentMipTexelSize;

        // Go a little further from the current texel
        float2 UVOffset = 0.005f * CurrentMipTexelSize;
        UVOffset = select(RayDirectionUVW.xy < 0.0f, -UVOffset, UVOffset);

        float2 XYPlane = floor(CurrentUVW.xy * CurrentMipResolution) + FloorOffset;
        XYPlane = XYPlane * CurrentMipTexelSize + UVOffset;

        float2 PlaneIntersections = (XYPlane - RayStartUVW.xy) / RayDirectionUVW.xy;
        CurrentT = min(PlaneIntersections.x, PlaneIntersections.y);
        CurrentUVW = RayStartUVW + CurrentT * RayDirectionUVW;
    }

    int Iteration = 0;
    bHit = false;
    OutHitTileZ = 0.0f;

    float LastAboveSurfaceT = CurrentT;

    // Stackless HZB traversal
    while (MipLevel >= -1
        && Iteration < MaxNumIterations
        && CurrentT < 1.0f)
    {
        if (SSRT_TERMINATE_ON_LOW_OCCUPANCY)
        {
            // Stop once at most MinWarpOccupancy lanes are still tracing.
            if (int(WaveActiveCountBits(true)) <= MinWarpOccupancy)
                break;
        }

        float2 CurrentMipTexelSize = exp2(float(MipLevel)) * C.HZBBaseTexelSize;
        float2 CurrentMipResolution = 1.0f / CurrentMipTexelSize;

        float2 UVOffset = 0.005f * CurrentMipTexelSize;
        UVOffset = select(RayDirectionUVW.xy < 0.0f, -UVOffset, UVOffset);

        float2 XYPlane = floor(CurrentUVW.xy * CurrentMipResolution) + FloorOffset;
        XYPlane = XYPlane * CurrentMipTexelSize + UVOffset;

        float TileZ;

        if (MipLevel < 0)
        {
            // Sample from full resolution depth buffer
            float2 FullResUV = CurrentUVW.xy * C.HZBToUV_ScaleOffset.xy;
            TileZ = ZDepthTexture.SampleLevel(g_PointClampSampler, FullResUV, 0.0f);
        }
        else
        {
            // Sample from HZB
            TileZ = NearHZBTexture.SampleLevel(g_PointClampSampler, CurrentUVW.xy, float(MipLevel));
        }

        float3 BoundaryPlanes = float3(XYPlane, TileZ);

        float3 PlaneIntersections = (BoundaryPlanes - RayStartUVW) / RayDirectionUVW;
        // Do not intersect with the Z-plane when the ray is heading toward the camera (may miss a closer hit)
        PlaneIntersections.z = RayDirectionUVW.z > 0.0f ? PlaneIntersections.z : 1.0f;
        // Ray T used to update the current T
        float UpdateT = min(PlaneIntersections.x, PlaneIntersections.y);

        bool bAboveSurface = CurrentUVW.z < TileZ;
        bool bSkippedTile = bAboveSurface;

        UpdateT = min(UpdateT, PlaneIntersections.z);
        bSkippedTile = bSkippedTile && (UpdateT != PlaneIntersections.z);

        if (bSkippedTile)
        {
            LastAboveSurfaceT = saturate(UpdateT);
        }

        CurrentT = bAboveSurface ? UpdateT : CurrentT;
        CurrentUVW = RayStartUVW + min(CurrentT, 1.0f) * RayDirectionUVW;
        MipLevel += bSkippedTile ? 1 : -1;

        Iteration++;
    }

    // Somehow went below the surface
    if (MipLevel < -1 && CurrentT < 1.0f)
    {
        float2 FullResUV = CurrentUVW.xy * C.HZBToUV_ScaleOffset.xy;
        float TileZ = ZDepthTexture.SampleLevel(g_PointClampSampler, FullResUV, 0.0f);

        OutHitTileZ = TileZ;

        float HitLinearDepth = ssrt_ZDepthToLinear(C, TileZ);
        float CurLinearDepth = ssrt_ZDepthToLinear(C, CurrentUVW.z);

        bHit = (CurLinearDepth - HitLinearDepth) < RelTexelThickness * max(HitLinearDepth, 0.00001f);

        if (!bHit)
        {
            // We went below the surface and couldn't count it as a hit, rewind to the last time we were above
            CurrentUVW = RayStartUVW + LastAboveSurfaceT * RayDirectionUVW;
        }
    }

    OutHitUVZ = float3(CurrentUVW.xy * C.HZBToUV_ScaleOffset.xy, CurrentUVW.z);
    float3 LastVisibleUVW = RayStartUVW + LastAboveSurfaceT * RayDirectionUVW;
    OutLastVisibleUVZ = float3(LastVisibleUVW.xy * C.HZBToUV_ScaleOffset.xy, LastVisibleUVW.z);
}

// ---------------------------------------------------------------------------------------------
// Normal bias of a trace origin (factored out of the kernel body below)
// ---------------------------------------------------------------------------------------------
// RayOrigin pushed along the G-buffer normal at its screen position, to avoid self-intersecting
// camera facing scene depth texels: HZB traversal uses point filtering, so scene depth texels
// stick out from the plane they are representing. The bias is twice the projection of the
// half-texel corner offset onto the normal, at least half a texel footprint.
// Also used by the ray query shadow trace (gi_direct TraceShadowRays) as its self-intersection
// guard: GI traces without back-face culling (gi_raytrace), and the origin recovered from the
// filtered depth can lie slightly behind the surface, so a shadow ray could otherwise hit its
// own surface at t ~ 0. Starting from the same biased origin also keeps the SSRT continuation
// distance (measured from it) consistent.
public float3 GetScreenTraceBiasedOrigin(CameraDescription C, float3 RayOrigin)
{
    float3 OriginUVW = transformPointWithPerspectiveDivide(C.ProjectionView, RayOrigin);
    OriginUVW.xy = NDC2ToUV(OriginUVW.xy);
    float3 TexelNormal = normalize(
        2.0f * g_GNormalTexture.SampleLevel(g_PointClampSampler, OriginUVW.xy, 0.0f).xyz - 1.0f
    );

    float NormalBias = 0.0f;
    {
        float2 CornerUV = OriginUVW.xy + 0.5f * C.FilmTexelSize;
        float3 CornerWorldPosition = ssrt_RecoverWorldSpacePositionNDC2(C, UVToNDC2(CornerUV),
            ssrt_ZDepthToLinear(C, OriginUVW.z));
        float TexelSize = length(CornerWorldPosition - RayOrigin);
        // Project texel corner onto normal
        NormalBias = abs(max(dot(CornerWorldPosition - RayOrigin, TexelNormal), TexelSize * 0.25f)) * 2.0f;
    }

    return RayOrigin + NormalBias * TexelNormal;
}

// ---------------------------------------------------------------------------------------------
// Kernel body of the screen trace entries. Compound ray tracing: trace rays in screen
// space first to cull the easy rays, then the rest goes to ray query after compaction.
// Writes ray_to_trace_flags for every processed ray: hit bit + TMin. On a miss TMin is the
// continuation distance (the last visible distance minus a backward bias), so the ray query
// trace resumes there.
// ---------------------------------------------------------------------------------------------
public void traceRaysInScreenSpace<let MODE : uint>(uint DispatchID, uint RayListParity, bool bSkipTrace)
{
    const uint Parity = RayListParity & 1u;
    if (DispatchID >= ssrt_FetchRayToTraceCount(Parity))
        return;
    if (bSkipTrace)
        return;
    uint RayIndex = ssrt_FetchRayToTraceListEntry(Parity, DispatchID);
    // An invalid ray of SSRC_SampleProbeUpdateRays (InvPdf 0) stays resolved, as with
    // bSkipTrace (determinism, see the header).
    if (MODE == MODE_SSRC && ssrt_FetchProbeUpdateRayResult(RayIndex).InvPdf == 0.0f)
        return;
    float3 RayDirection = ssrt_FetchRayDirection(RayIndex);
    float3 RayOrigin;
    CameraDescription C = UB.MainCamera;
    int2 PixelCoords = int2(0, 0);
    if (MODE == MODE_SSRC)
    {
        // SSRC probe update ray tracing for indirect illumination:
        // unpack the trace origin from probe headers
        int2 ProbeIndex = ssrt_GetProbeUpdateRayProbeIndex(RayIndex);
        RayOrigin = ssrt_GetScreenProbePosition(ProbeIndex);
    }
    else
    {
        // Unpack origins from recorded screen UVs:
        // manually recover the origin from the screen position
        float2 FilmPosition = unpackUnorm16x2(g_RWRayToTraceUVPositionBuffer[RayIndex])
            * float2(C.FilmDimensions);
        PixelCoords = int2(FilmPosition);
        float LinearDepth = g_GFilteredDepthTexture.Load(int3(PixelCoords, 0));
        RayOrigin = ssrt_RecoverWorldSpacePosition(C, FilmPosition, LinearDepth);
    }

    // Bias along the normal to avoid self-intersecting camera facing scene depth texels
    float3 BiasedOrigin = GetScreenTraceBiasedOrigin(C, RayOrigin);
    float3 RayStartUVW = transformPointWithPerspectiveDivide(C.ProjectionView, BiasedOrigin);
    RayStartUVW.xy = NDC2ToUV(RayStartUVW.xy);
    // Skip screen traces if the normal bias pushed our starting point off-screen, as TraceScreen() doesn't handle this
    if (any(RayStartUVW.xy < 0.0f) || any(RayStartUVW.xy >= 1.0f))
    {
        return;
    }

    bool bHit = false;
    float3 HitUVW = float3(0.0f, 0.0f, 0.0f);
    float3 LastVisibleUVW = float3(0.0f, 0.0f, 0.0f);
    float Unused = 0.0f;

    float MaxTraceDistance = UB.SSRT_MaxTraceDistance;
    float RelativeTexelThickness = UB.SSRT_RelativeTexelThickness;

    ScreenSpaceRayTrace(
        C,
        g_GZDepthTexture,
        g_NearHZBTexture,
        BiasedOrigin,
        RayDirection,
        MaxTraceDistance,
        int(UB.SSRT_MaxNumIterations),
        RelativeTexelThickness,
        0,
        bHit,
        HitUVW,
        LastVisibleUVW,
        Unused
    );

    float3 HitWorldPosition = ssrt_RecoverWorldSpacePositionNDC2(C, UVToNDC2(HitUVW.xy), ssrt_ZDepthToLinear(C, HitUVW.z));
    float HitDistance = min(length(HitWorldPosition - BiasedOrigin), MaxTraceDistance);

    if (bHit)
    {
        float2 NoiseUV = float2(
            float(RayIndex % 1024u),
            float(RayIndex / 1024u)
        ) / 1.3f;
        // Queue indices of these rays come from atomics, so seed by the pixel (determinism).
        if (MODE != MODE_SSRC)
            NoiseUV = float2(PixelCoords) / 1.3f;
        float Noise = interleavedGradientNoise(NoiseUV, float(UB.FrameIndex));
        // No vignetting for screen traces for now.
        if (bHit)
        {
            float3 PreviousUVW = ssrt_ReprojectToPreviousUVWFromUVW(C, HitUVW);
            if (all(PreviousUVW.xy >= 0.0f) && all(PreviousUVW.xy < 1.0f))
            {
                // Calculate the expected depth of the pixel last frame
                float PrevZDepth = PreviousUVW.z;

                // Lookup the actual depth at the same screen position last frame
                float HistoryZDepth = g_HistoryZDepthTexture.SampleLevel(g_PointClampSampler, PreviousUVW.xy, 0.0f);

                bHit = abs(HistoryZDepth - PrevZDepth) < RelativeTexelThickness * 0.5f * lerp(0.5f, 2.0f, Noise);
            }
        }
        if (MODE == MODE_SSRC || MODE == MODE_REFLECTION)
        {
            if (bHit)
            {
                float3 PreviousUVW = ssrt_ReprojectToPreviousUVWFromUVW(C, HitUVW);
                if (all(PreviousUVW.xy >= 0.0f) && all(PreviousUVW.xy < 1.0f))
                {
                    if (MODE == MODE_SSRC)
                    {
                        float3 Radiance = g_HistoryDiffuseRadianceWithoutEmission.SampleLevel(g_PointClampSampler, PreviousUVW.xy, 0.0f).xyz;
                        // BRDF already multiplied for radiances in g_HistoryDiffuseRadianceWithoutEmission
                        ssrt_ProbeUpdateRayResult Result = ssrt_FetchProbeUpdateRayResult(RayIndex);
                        if (UB.II_EnvironmentOnly == 0u)
                        {
                            Result.Radiance = Radiance;
                        }
                        Result.bBypass = true;
                        ssrt_WriteProbeUpdateRayResult(RayIndex, Result);
                    }
                    else
                    {
                        float3 Radiance = g_HistoryRadiance.SampleLevel(g_PointClampSampler, PreviousUVW.xy, 0.0f).xyz;
                        // BRDF already multiplied for radiances in g_HistoryRadiance
                        g_RWReflectionTexture[uint2(PixelCoords)] = float4(Radiance, 1.0f);
                        g_RWReflectionSTDRayDepthTexture[uint2(PixelCoords)] = float4(0.0f, 0.0f, 0.0f, HitDistance);
                    }
                }
            }
        }
    }

    // If not hit, backward the ray a little from the last visible position for ray continuation
    if (!bHit)
    {
        float LinearDepth = ssrt_ZDepthToLinear(C, LastVisibleUVW.z);
        float3 LastVisibleWorldPosition = ssrt_RecoverWorldSpacePositionNDC2(C,
            UVToNDC2(LastVisibleUVW.xy), LinearDepth
        );
        HitDistance = min(length(LastVisibleWorldPosition - BiasedOrigin), MaxTraceDistance);
        float Bias = min(LinearDepth * UB.SSRT_RayContinuationBackwardBiasFactor, HitDistance * 0.5f);
        HitDistance = max(HitDistance - Bias, 0.0f);
    }
    // Remember to reduce the texel relative thickness on SSRT if there're too many false hits.
    ssrt_WriteRayTraceFlags(RayIndex, bHit, HitDistance);
}
