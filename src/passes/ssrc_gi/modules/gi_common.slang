// Common GI helpers: ray queue access, camera / screen helpers, G-buffer readers, the constant
// sky and the light count.
//
// Imports gi_bindings, which lives next to it in src/passes/ssrc_gi/modules/. It resolves for
// every GI kernel file in src/passes/ssrc_gi/, because the CMake rule compiles those with
// -I<kernel directory> and -I src/passes/ssrc_gi/modules; other shaders cannot import this
// module.
//
// Notes:
//   - The sky is a constant (EvaluateSkyRadiance returns UB.SkyRadiance); the GI G-buffer comes
//     from GBufferPrimaryRays.
//   - RayToTrace has no seed: no GI ray trace consumes a per-ray random seed.
//   - g_RWRayToTraceOriginBuffer holds 3 floats per ray (FetchRayToTraceOrigin /
//     WriteRayToTraceOrigin).
//   - The ray list and its count exist twice (compaction parity p from push constants):
//     GetRayToTraceCount / FetchRayToTraceListEntry / WriteRayToTraceListEntry select them.
//   - G-buffer material reads return GIMaterial (gi_material.slang); GetMaterialTexture is
//     float2 (R = roughness, G = metallic).
//   - GetNumLights reads UB.NumLights.
// The kernel feature switches (HIGH_QUALITY_NORMAL_RECONSTRUCTION,
// BACKUP_RADIANCE_ON_PROBE_TEXELS, PROBE_NORMAL_WEIGTHS) are macros and do not cross import;
// they live in gi_constants.h, which every kernel #includes.
module gi_common;

#include "gi_constants.h"

import gi_bindings;
import math_utils;
import octahedral;
import packing;
import gi_material;

// ---------------------------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------------------------
// Z depth stored for empty pixels (1 + eps, just behind the far plane).
public static const float ZDEPTH_INF = 1.0f + FLT_EPSILON;

// ray_to_trace_flags: bit 31 = a closest hit was found, bits 30..0 = asuint(TMin) (or hit
// distance after tracing; always non-negative, so the sign bit is free).
public static const uint RAY_FLAG_HIT_BIT = 0x80000000u;
public static const uint RAY_FLAG_TMIN_MASK = 0x7fffffffu;

// ---------------------------------------------------------------------------------------------
// Matrix helpers
// ---------------------------------------------------------------------------------------------
public float3x3 ClipMatrix(float3x4 M)
{
    return float3x3(
        M[0][0], M[0][1], M[0][2],
        M[1][0], M[1][1], M[1][2],
        M[2][0], M[2][1], M[2][2]
    );
}

public float3x4 ClipMatrix(float4x4 M)
{
    return float3x4(
        M[0][0], M[0][1], M[0][2], M[0][3],
        M[1][0], M[1][1], M[1][2], M[1][3],
        M[2][0], M[2][1], M[2][2], M[2][3]
    );
}

public float4x4 ExpandMatrixWithIdentities(float3x4 M)
{
    return float4x4(
        M[0][0], M[0][1], M[0][2], M[0][3],
        M[1][0], M[1][1], M[1][2], M[1][3],
        M[2][0], M[2][1], M[2][2], M[2][3],
        0.0f, 0.0f, 0.0f, 1.0f
    );
}

public float3x4 Identity3x4()
{
    return float3x4(
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f
    );
}

public void Swap(inout float a, inout float b)
{
    float temp = a;
    a = b;
    b = temp;
}
public void Swap(inout int a, inout int b)
{
    int temp = a;
    a = b;
    b = temp;
}
public void Swap(inout uint a, inout uint b)
{
    uint temp = a;
    a = b;
    b = temp;
}

// ---------------------------------------------------------------------------------------------
// NDC <-> UV (D3D convention: UV y points down, NDC y points up)
// ---------------------------------------------------------------------------------------------
public float2 NDC2ToUV(float2 NDC2)
{
    return float2(0.5f, -0.5f) * NDC2 + float2(0.5f, 0.5f);
}

public float2 UVToNDC2(float2 UV)
{
    return float2(2.0f, -2.0f) * (UV - float2(0.5f, 0.5f));
}

// ---------------------------------------------------------------------------------------------
// General helpers
// ---------------------------------------------------------------------------------------------
public bool IsInvalid(uint Value)
{
    return Value == INVALID_U32;
}

public bool IsValid(uint Value)
{
    return Value != INVALID_U32;
}

// Lowest 4 bits of CameraDescription.Flags. VKSRT cameras are always CAMERA_TYPE_PERSPECTIVE;
// the orthographic branches below are kept but never taken.
public int GetCameraType(CameraDescription C)
{
    return int(C.Flags & 0xfu);
}

// Current (or previous-frame) main camera.
public CameraDescription GetCameraDescription(bool bPrevious = false)
{
    if (bPrevious)
        return UB.PreviousMainCamera;
    return UB.MainCamera;
}

// Number of GI_Light_Buffer entries, sky slot included.
public int GetNumLights()
{
    return int(UB.NumLights);
}

// ---------------------------------------------------------------------------------------------
// Screen / film / NDC conversions
// ---------------------------------------------------------------------------------------------
// NDC2 [-1, 1] -> screen [0, ScreenDimensions]
public float2 NDC2ToScreen(float2 NDC2)
{
    float2 T = float2(NDC2.x, -NDC2.y);
    return 0.5f * float2(UB.ScreenDimensions) * (T + 1.0f);
}

public float2 NDC2ToFilm(CameraDescription C, float2 NDC2)
{
    float2 UV = NDC2ToUV(NDC2);
    return UV * float2(C.FilmDimensions);
}

public float2 ScreenToUV(float2 Screen)
{
    return Screen / float2(UB.ScreenDimensions);
}

// Screen [0, ScreenDimensions] -> NDC2 [-1, 1]
public float2 ScreenToNDC2(float2 Screen)
{
    float2 UV = ScreenToUV(Screen);
    return UVToNDC2(UV);
}

public float2 FilmToNDC2(CameraDescription C, float2 Film)
{
    float2 UV = Film / float2(C.FilmDimensions);
    return UVToNDC2(UV);
}

// Film-space NDC -> world-space direction, not normalised.
public float3 NDC2ToCameraDirectionUnnormalized(CameraDescription C, float2 NDC2)
{
    if (GetCameraType(C) == CAMERA_TYPE_ORTHOGRAPHIC)
        return C.Direction;
    return C.Right * NDC2.x + C.Up * NDC2.y + C.Direction;
}

public float3 NDC2ToCameraDirection(CameraDescription Camera, float2 NDC2)
{
    return normalize(NDC2ToCameraDirectionUnnormalized(Camera, NDC2));
}

public float3 NDC2ToCameraOrigin(CameraDescription C, float2 NDC2)
{
    if (GetCameraType(C) == CAMERA_TYPE_ORTHOGRAPHIC)
        return C.Position + C.Right * NDC2.x + C.Up * NDC2.y;
    return C.Position;
}

// Scaled and padded screen position packed as unorm16x2 (always inside [0, 1)).
public uint PackPadScreenPosition(float2 ScreenPosition, float2 InvScreenDimensions)
{
    float2 ScaledScreenPosition = saturateDown(0.5f * ScreenPosition * InvScreenDimensions + 0.25f);
    return packUnorm16x2(ScaledScreenPosition);
}

public bool IsOutOfFilm(CameraDescription C, int2 FilmPosition)
{
    return any(FilmPosition < int2(0)) || any(FilmPosition >= C.FilmDimensions);
}
public bool IsOutOfFilm(CameraDescription C, uint2 FilmPosition)
{
    return any(FilmPosition >= uint2(max(C.FilmDimensions, int2(0))));
}

// World-space position from film-space NDC and linear depth (distance along the unnormalised
// camera direction).
public float3 RecoverWorldSpacePositionNDC2(CameraDescription C, float2 NDC2, float LinearDepth)
{
    float3 Direction = NDC2ToCameraDirectionUnnormalized(C, NDC2);
    float3 Origin = NDC2ToCameraOrigin(C, NDC2);
    return Origin + LinearDepth * Direction;
}

public float3 RecoverWorldSpacePosition(CameraDescription C, float2 FilmPosition, float LinearDepth)
{
    float2 NDC2 = FilmToNDC2(C, FilmPosition);
    return RecoverWorldSpacePositionNDC2(C, NDC2, LinearDepth);
}

public float LinearToZDepth(CameraDescription C, float LinearDepth)
{
    if (GetCameraType(C) == CAMERA_TYPE_ORTHOGRAPHIC)
        return (LinearDepth - C.NearPlane) / (C.FarPlane - C.NearPlane);
    float A = C.Projection[2][2];
    float B = C.Projection[2][3];
    return (-A * LinearDepth + B) / LinearDepth;
}

public float ZDepthToLinear(CameraDescription C, float ZDepth)
{
    if (GetCameraType(C) == CAMERA_TYPE_ORTHOGRAPHIC)
        return ZDepth * (C.FarPlane - C.NearPlane) + C.NearPlane;
    return -C.NearPlane * C.FarPlane / (-C.FarPlane + ZDepth * (C.FarPlane - C.NearPlane));
}

public float3 ReprojectToPreviousUVWFromUVW(CameraDescription C, float3 UVW)
{
    float3 NDC = float3(UVToNDC2(UVW.xy), UVW.z);
    float3 ReprojectedNDC = transformPointWithPerspectiveDivide(C.Reprojection, NDC);
    return float3(NDC2ToUV(ReprojectedNDC.xy), ReprojectedNDC.z);
}

public float3 ReprojectToPreviousNDCFromNDC(CameraDescription C, float3 NDC)
{
    return transformPointWithPerspectiveDivide(C.Reprojection, NDC);
}

// ---------------------------------------------------------------------------------------------
// Constant sky
// ---------------------------------------------------------------------------------------------
// Every ray miss ends here. Direction and LOD are ignored; they stay in the signature so the
// call sites would not change for a non-constant sky.
public float3 EvaluateSkyRadiance(float3 Direction, float LOD = 0.0f)
{
    return UB.SkyRadiance;
}

// The six axis directions the sky is sampled with for the sky light header intensity.
public float3 GetSkyBoxDirection(int i)
{
    float3 Directions[6] = {
        float3(1.0f, 0.0f, 0.0f),
        float3(-1.0f, 0.0f, 0.0f),
        float3(0.0f, 1.0f, 0.0f),
        float3(0.0f, -1.0f, 0.0f),
        float3(0.0f, 0.0f, 1.0f),
        float3(0.0f, 0.0f, -1.0f)
    };
    return Directions[i];
}

// ---------------------------------------------------------------------------------------------
// Ray queue (SoA): ray_to_trace_* buffers
// ---------------------------------------------------------------------------------------------
public struct RayToTrace
{
    public float3 Direction;
    public float3 Origin;
    public float  RayTMin;
    public float  RayTMax;
    // At least one hit has been found (RAY_FLAG_HIT_BIT)
    public bool   bHit;

    public bool IsValid()
    {
        return !bHit || RayTMin > 0.0f;
    }
};

public RayToTrace InitRayToTrace(float RayTMax)
{
    RayToTrace Ray;
    Ray.Direction = float3(0.0f);
    Ray.Origin = float3(0.0f);
    Ray.RayTMin = 0.0f;
    Ray.RayTMax = RayTMax;
    Ray.bHit = false;
    return Ray;
}

// ray_to_trace_origin, 3 floats per ray (a float3 element would have a 16-byte std430 stride).
public float3 FetchRayToTraceOrigin(int RayIndex)
{
    uint Base = uint(RayIndex) * 3u;
    return float3(
        g_RWRayToTraceOriginBuffer[Base + 0u],
        g_RWRayToTraceOriginBuffer[Base + 1u],
        g_RWRayToTraceOriginBuffer[Base + 2u]);
}

public void WriteRayToTraceOrigin(int RayIndex, float3 Origin)
{
    uint Base = uint(RayIndex) * 3u;
    g_RWRayToTraceOriginBuffer[Base + 0u] = Origin.x;
    g_RWRayToTraceOriginBuffer[Base + 1u] = Origin.y;
    g_RWRayToTraceOriginBuffer[Base + 2u] = Origin.z;
}

public RayToTrace FetchRayToTrace(int RayIndex, float RayTMax, bool bFetchOrigin = true)
{
    RayToTrace Ray = InitRayToTrace(RayTMax);
    Ray.Direction = octahedron01ToUnitVector(unpackUnorm16x2(g_RWRayToTraceDirectionBuffer[RayIndex]));
    if (bFetchOrigin)
        Ray.Origin = FetchRayToTraceOrigin(RayIndex);
    uint Flags = g_RWRayToTraceFlagsBuffer[RayIndex];
    Ray.RayTMax = RayTMax;
    Ray.RayTMin = asfloat(Flags & RAY_FLAG_TMIN_MASK);
    Ray.bHit = (Flags & RAY_FLAG_HIT_BIT) != 0u;
    return Ray;
}

public void WriteRayToTrace(int RayIndex, RayToTrace Ray, bool bWriteOrigin = true)
{
    g_RWRayToTraceDirectionBuffer[RayIndex] = packUnorm16x2(unitVectorToOctahedron01(Ray.Direction));
    if (bWriteOrigin)
        WriteRayToTraceOrigin(RayIndex, Ray.Origin);
    uint Flags = (Ray.bHit ? RAY_FLAG_HIT_BIT : 0u) | asuint(abs(Ray.RayTMin));
    g_RWRayToTraceFlagsBuffer[RayIndex] = Flags;
}

public void WriteRayTraceFlags(int RayIndex, bool bHit, float TMin)
{
    uint Flags = (bHit ? RAY_FLAG_HIT_BIT : 0u) | asuint(abs(TMin));
    g_RWRayToTraceFlagsBuffer[RayIndex] = Flags;
}

public float4 FetchRayTraceResult(int RayIndex)
{
    return unpackRadianceA16(g_RWRayToTraceResultBuffer[RayIndex]);
}

public float FetchRayTraceHitT(int RayIndex)
{
    uint Flags = g_RWRayToTraceFlagsBuffer[RayIndex];
    return asfloat(Flags & RAY_FLAG_TMIN_MASK);
}

// ray_to_trace_list_{0,1} and gCounters[RAY_TO_TRACE_COUNT_{0,1}]; Parity = compaction parity.
public uint GetRayToTraceCount(uint Parity)
{
    return gCounters[GI_COUNTER_RAY_TO_TRACE_COUNT_0 + (Parity & 1u)];
}

public uint FetchRayToTraceListEntry(uint Parity, uint Rank)
{
    return (Parity & 1u) == 0u ? g_RWRayToTraceListBuffer_0[Rank] : g_RWRayToTraceListBuffer_1[Rank];
}

public void WriteRayToTraceListEntry(uint Parity, uint Rank, uint RayIndex)
{
    if ((Parity & 1u) == 0u)
        g_RWRayToTraceListBuffer_0[Rank] = RayIndex;
    else
        g_RWRayToTraceListBuffer_1[Rank] = RayIndex;
}

// Camera ray through a film position (TMin / TMax at the near / far plane).
public RayToTrace SpawnCameraRay(CameraDescription C, float2 ScreenPosition)
{
    RayToTrace Ray = InitRayToTrace(UB.RT_MaxTraceDistance);
    float2 NDC2 = FilmToNDC2(C, ScreenPosition);
    Ray.Origin = NDC2ToCameraOrigin(C, NDC2);
    float3 DirectionUnnormalized = NDC2ToCameraDirectionUnnormalized(C, NDC2);
    float Length = length(DirectionUnnormalized);
    Ray.RayTMin = Length * C.NearPlane;
    Ray.RayTMax = Length * C.FarPlane;
    Ray.Direction = normalize(DirectionUnnormalized);
    return Ray;
}

// ---------------------------------------------------------------------------------------------
// G-buffer and screen texture getters
// ---------------------------------------------------------------------------------------------
public Texture2D<float2> GetDepthTexture(CameraDescription C) { return g_GDepthTexture; }
public RWTexture2D<float2> GetRWDepthTexture(CameraDescription C) { return g_RW_GDepthTexture; }
// Albedo + F0 (see gi_material) and alpha.
public Texture2D<float4> GetColorTexture(CameraDescription C) { return g_GColorTexture; }
public RWTexture2D<float4> GetRWColorTexture(CameraDescription C) { return g_RW_GColorTexture; }
public Texture2D<float4> GetNormalTexture(CameraDescription C) { return g_GNormalTexture; }
public Texture2D<float4> GetHistoryNormalTexture(CameraDescription C) { return g_HistoryNormalTexture; }
public RWTexture2D<float4> GetRWNormalTexture(CameraDescription C) { return g_RW_GNormalTexture; }
// R = roughness (perceptual), G = metallic.
public Texture2D<float2> GetMaterialTexture(CameraDescription C) { return g_GMaterialTexture; }
public Texture2D<float> GetFilteredDepthTexture(CameraDescription C) { return g_GFilteredDepthTexture; }
public RWTexture2D<float> GetRWFilteredDepthTexture(CameraDescription C) { return g_RW_GFilteredDepthTexture; }
public Texture2D<float> GetZDepthTexture(CameraDescription C) { return g_GZDepthTexture; }
public RWTexture2D<float> GetRWZDepthTexture(CameraDescription C) { return g_RW_GZDepthTexture; }
public Texture2D<float> GetHistoryZDepthTexture(CameraDescription C) { return g_HistoryZDepthTexture; }
public Texture2D<float> GetNearHZBTexture(CameraDescription C) { return g_NearHZBTexture; }
public Texture2D<float4> GetRadianceTexture(CameraDescription C) { return g_Radiance; }
public RWTexture2D<float4> GetRWRadianceTexture(CameraDescription C) { return g_RW_Radiance; }
public Texture2D<float4> GetHistoryRadianceTexture(CameraDescription C) { return g_HistoryRadiance; }
public Texture2D<float4> GetDirectIlluminationTexture(CameraDescription C) { return g_DirectIllumination; }
public RWTexture2D<float4> GetRWDirectIlluminationTexture(CameraDescription C) { return g_RW_DirectIllumination; }
public Texture2D<float4> GetHistoryDirectIlluminationTexture(CameraDescription C) { return g_HistoryDirectIllumination; }
public Texture2D<float4> GetFilteredDirectIlluminationTexture(CameraDescription C) { return g_FilteredDirectIllumination; }
public RWTexture2D<float4> GetRWFilteredDirectIlluminationTexture(CameraDescription C) { return g_RW_FilteredDirectIllumination; }
public Texture2D<float4> GetIndirectIlluminationTexture(CameraDescription C) { return g_IndirectIllumination; }
public RWTexture2D<float4> GetRWIndirectIlluminationTexture(CameraDescription C) { return g_RW_IndirectIllumination; }
public Texture2D<float4> GetHistoryIndirectIlluminationTexture(CameraDescription C) { return g_HistoryIndirectIllumination; }
public Texture2D<float4> GetFilteredIndirectIlluminationTexture(CameraDescription C) { return g_FilteredIndirectIllumination; }
public RWTexture2D<float4> GetRWFilteredIndirectIlluminationTexture(CameraDescription C) { return g_RW_FilteredIndirectIllumination; }
public Texture2D<float4> GetEmissionAlphaTexture(CameraDescription C) { return g_GEmissionAlphaTexture; }
public RWTexture2D<float4> GetRWEmissionAlphaTexture(CameraDescription C) { return g_RW_GEmissionAlphaTexture; }

public float3 GetTexelNormalFromTextureUV(Texture2D<float4> NormalTexture, float2 UV)
{
    return normalize(NormalTexture.SampleLevel(g_PointClampSampler, UV, 0.0f).xyz * 2.0f - 1.0f);
}

// G-buffer material of a pixel.
public GIMaterial FetchMaterial(CameraDescription C, uint2 TexelCoords)
{
    int3 Location = int3(int2(TexelCoords), 0);
    float3 Normal = normalize(2.0f * GetNormalTexture(C).Load(Location).xyz - 1.0f);
    float4 AlbedoAlpha = GetColorTexture(C).Load(Location);
    float2 RoughnessMetallic = GetMaterialTexture(C).Load(Location);
    float3 Emission = GetEmissionAlphaTexture(C).Load(Location).rgb;
    return giDecodeGBufferMaterial(Normal, AlbedoAlpha, RoughnessMetallic, Emission);
}
public GIMaterial FetchMaterial(CameraDescription C, int2 TexelCoords)
{
    return FetchMaterial(C, uint2(TexelCoords));
}

public bool IsMaterialValid(GIMaterial M)
{
    return M.Alpha >= UB.OpaqueThreshold;
}

// Hit material cached in ray_to_trace_result.x by the probe update ray trace:
// Albedo + perceptual roughness as unorm8x4. Secondary vertices are shaded as Lambertian with
// this albedo; pass GIMaterial.Albedo (the diffuse lobe of giMakeMaterial).
public uint PackCachedMaterial(float3 Albedo, float Roughness)
{
    return packUnorm8x4Safe(float4(Albedo, Roughness));
}

public GIMaterial UnpackCachedMaterial(uint Packed)
{
    float4 Unpacked = unpackUnorm8x4(Packed);
    return MakeMaterial(float3(0.0f), Unpacked.xyz, Unpacked.w);
}

// ---------------------------------------------------------------------------------------------
// Debug colours
// ---------------------------------------------------------------------------------------------
static const float3 kDebugColorTable[15] = {
    float3(1.0f, 0.0f, 0.0f),
    float3(0.0f, 1.0f, 0.0f),
    float3(0.0f, 0.0f, 1.0f),
    float3(1.0f, 1.0f, 0.0f),
    float3(1.0f, 0.0f, 1.0f),
    float3(0.0f, 1.0f, 1.0f),
    float3(1.0f, 0.5f, 0.0f),
    float3(0.0f, 1.0f, 0.5f),
    float3(0.5f, 0.0f, 1.0f),
    float3(1.0f, 0.0f, 0.5f),
    float3(0.0f, 0.5f, 1.0f),
    float3(0.5f, 1.0f, 0.0f),
    float3(1.0f, 0.5f, 0.5f),
    float3(0.5f, 1.0f, 0.5f),
    float3(0.5f, 0.5f, 1.0f)
};

public float3 DebugColorTable(int Index)
{
    return kDebugColorTable[Index % 15];
}

// Heat map colour for h in [0, 1].
public float3 DebugColorHeatMap(float h)
{
    float H = saturate(1.0f - h) * 5.0f;
    float R = saturate(min(H - 1.5f, 4.5f - H));
    float G = saturate(min(H - 0.5f, 3.5f - H));
    float B = saturate(min(H + 0.5f, 2.5f - H));
    return float3(R, G, B);
}
