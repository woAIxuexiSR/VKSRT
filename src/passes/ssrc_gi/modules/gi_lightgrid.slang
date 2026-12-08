// Light grid: packed light headers, 3-level cascaded light grid lookup, injection weight
// estimate, and light sampling for the sky and emissive triangles (used by
// UpdateLightHeaders / InjectLights / SampleLightRays).
//
// Usage: `import gi_lightgrid;` from a GI kernel. This module imports gi_bindings
// (src/passes/ssrc_gi/modules/). It resolves because every GI kernel file is compiled with
// -I src/passes/ssrc_gi/modules, plus its own directory (src/passes/ssrc_gi, where
// gi_constants.h lives) on the include path (compile_slang_shader passes
// -I<dir of the .slang file>). The module is therefore only usable
// from kernel files under src/passes/ssrc_gi/, which is the only place GI kernels live.
//
// Light table (GI_Light_Buffer, g_LightDataBuffer, one GILightData per light):
//   index 0       LIGHT_TYPE_SKY   constant sky, Radiance = sky_radiance
//   index 1 .. N  LIGHT_TYPE_AREA  emissive triangles, world-space V0 / V1 / V2 and Area
// Directional lights do not exist in GI. LIGHT_TYPE_DIRECTIONAL keeps its header encoding
// (type 0) only to reserve that value of the 2-bit type field.
//
// Notes:
//   - GILightData holds { V0, V1, V2, Area, Radiance, ... }; FetchLightDetails returns it.
//   - fp16 goes through packFp16Signed / unpackFp16 (packing), never f32tof16 /
//     f16tof32. The header intensity is signed: a negative value marks an invalid light.
//   - EstimateLightGridContribution: the triangle cosine is abs(dot(L.Normal, Direction)).
//     VKSRT emitters are two-sided (path_tracing.slang hits emissive faces regardless of
//     orientation and its NEE uses abs(dot(lightNormal, -lightDir))); a one-sided estimate
//     would leave the back side darker than the path tracing reference.
//   - SampleAreaLightArea: the area pdf is 1 / Area with the Area stored in GILightData. A zero
//     Area yields pdf 0, i.e. an invalid sample, instead of +Inf.
//   - SampleLightDiffuseWithCosineWeight (triangle): Radiance = LD.Radiance * saturate(cos_R)
//     without a light cosine, which the solid angle pdf already accounts for (see the
//     function). EstimateLightGridContribution keeps its single |cos_L| (point light solid
//     angle Area |cos_L| / d^2); it is only an injection weight.
//   - PackLightHeader masks every field to its bit width before shifting it into place. The sky
//     light has a zero normal, so the octahedral mapping divides 0 by 0; SPIR-V leaves the
//     NaN float-to-uint conversion undefined, and an unmasked garbage value would overwrite the
//     type and intensity bits.
//   - LightGrid_GetGridBounds clamps the cascade index to LIGHT_GRID_MAX_NUM_CASCADES - 1 for
//     the uniform array access, and computes 2^level with an integer shift (exact, consistent
//     with the doubling loop of LightGrid_GetGridIndex). A kernel may query the bounds of the
//     invalid grid index 0xffffffff (SampleLightRays does, then ignores the result);
//     out-of-bounds uniform reads are undefined in SPIR-V.
//   - GetNumLights is not defined here: it lives in gi_common and returns UB.NumLights.
//   - LightSample and SampleLightDiffuseWithCosineWeight live here because both SampleLightRays
//     (gi_direct) and SSRC_SampleLightRays (gi_probe_kernels) call them. They take the shading
//     normal instead of a material, so this module does not depend on gi_material. The sky
//     branch reads UB.SkyRadiance directly: gi_common's EvaluateSkyRadiance returns exactly
//     that for every direction.
module gi_lightgrid;

#include "gi_constants.h"

import gi_bindings;
import math_utils;
import octahedral;
import onb;
import packing;

// ---------------------------------------------------------------------------------------------
// Unpacked light header
// ---------------------------------------------------------------------------------------------
public struct Light
{
    // LIGHT_TYPE_SKY or LIGHT_TYPE_AREA
    public uint   Type;
    // Information used to approximate the light contribution to grids:
    // sky: rgbAverage(SkyRadiance) * PI; triangle: rgbAverage(Radiance) * Area
    public float  Intensity;
    // Grid index (xyz cell, w cascade)
    public int4   GridIndex;
    // Grid local position, [0, 1)^3 (low precision)
    public float3 LocalPosition;
    // Light normal (low precision)
    public float3 Normal;
    public bool   bInvalid;
};

// Zero-initialized Light.
public Light MakeEmptyLight()
{
    Light L;
    L.Type = 0u;
    L.Intensity = 0.0f;
    L.GridIndex = int4(0, 0, 0, 0);
    L.LocalPosition = float3(0.0f, 0.0f, 0.0f);
    L.Normal = float3(0.0f, 0.0f, 0.0f);
    L.bInvalid = false;
    return L;
}

// ---------------------------------------------------------------------------------------------
// Light header packing (g_LightBuffer, uint2 per light)
//   x: [5:0] grid x, [11:6] grid y, [17:12] grid z, [19:18] cascade,
//      [23:20] / [27:24] / [31:28] local position x / y / z (4 bits each)
//   y: [1:0] type, [8:2] / [15:9] octahedral normal (7 bits each), [31:16] fp16 intensity
//      (negative = invalid)
// ---------------------------------------------------------------------------------------------
public Light UnpackLightHeader(uint2 Packed)
{
    Light L = MakeEmptyLight();
    // Grid index: 6 x 3 + 2 = 20 bits
    L.GridIndex = int4(
        int(Packed.x & 0x3fu),
        int((Packed.x >> 6u) & 0x3fu),
        int((Packed.x >> 12u) & 0x3fu),
        int((Packed.x >> 18u) & 0x3u)
    );
    // Grid local position: 3 x 4 bits
    L.LocalPosition = float3(
        float((Packed.x >> 20u) & 0xfu),
        float((Packed.x >> 24u) & 0xfu),
        float((Packed.x >> 28u) & 0xfu)
    ) * (1.0f / 16.0f) + (1.0f / 32.0f);
    // Light type: 2 bits
    L.Type = Packed.y & 0x3u;
    // Light normal: 2 x 7 bits
    float2 Oct0128 = float2(
        float((Packed.y >> 2u) & 0x7fu),
        float((Packed.y >> 9u) & 0x7fu)
    );
    L.Normal = octahedron01ToUnitVector((Oct0128 + 0.5f) / 128.0f);
    // Intensity: fp16
    L.Intensity = unpackFp16(Packed.y >> 16u);
    L.bInvalid = L.Intensity < 0.0f;
    return L;
}

public uint2 PackLightHeader(Light L)
{
    uint2 Packed = uint2(0u, 0u);
    // Grid index: 6 x 3 + 2 = 20 bits
    Packed.x |= (uint(L.GridIndex.x) & 0x3fu);
    Packed.x |= (uint(L.GridIndex.y) & 0x3fu) << 6u;
    Packed.x |= (uint(L.GridIndex.z) & 0x3fu) << 12u;
    Packed.x |= (uint(L.GridIndex.w) & 0x3u) << 18u;
    // Grid local position: 3 x 4 bits
    Packed.x |= (uint(saturateDown(L.LocalPosition.x) * 16.0f) & 0xfu) << 20u;
    Packed.x |= (uint(saturateDown(L.LocalPosition.y) * 16.0f) & 0xfu) << 24u;
    Packed.x |= (uint(saturateDown(L.LocalPosition.z) * 16.0f) & 0xfu) << 28u;
    // Light type: 2 bits
    Packed.y |= L.Type & 0x3u;
    // Light normal: 2 x 7 bits
    uint2 Oct01 = uint2(saturateDown(unitVectorToOctahedron01(L.Normal)) * 128.0f) & 0x7fu;
    Packed.y |= (Oct01.x << 2u) | (Oct01.y << 9u);
    // Intensity: fp16 (signed: -1 marks an invalid light)
    Packed.y |= packFp16Signed(L.bInvalid ? -1.0f : L.Intensity) << 16u;
    return Packed;
}

public Light FetchLightHeader(uint LightIndex)
{
    return UnpackLightHeader(g_LightBuffer[LightIndex]);
}

public void WriteLightHeader(uint LightIndex, Light L)
{
    g_LightBuffer[LightIndex] = PackLightHeader(L);
}

// One GI_Light_Buffer entry (CPU-built, see GILightData in gi_shared).
public GILightData FetchLightDetails(uint LightIndex)
{
    return g_LightDataBuffer[LightIndex];
}

// Geometric normal of a triangle light.
public float3 GetTriangleLightNormal(GILightData LD)
{
    return normalize(cross(LD.V1 - LD.V0, LD.V2 - LD.V0));
}

// ---------------------------------------------------------------------------------------------
// Light grid addressing. LightGrid_GridResolution{,2,3} = R, R^2, R^3 with R = 16 per cascade.
// ---------------------------------------------------------------------------------------------
public uint LightGrid_GetGridIndex1(uint4 GridIndex)
{
    return (GridIndex.x + GridIndex.y * UB.LightGrid_GridResolution
         + GridIndex.z * UB.LightGrid_GridResolution2) + GridIndex.w * UB.LightGrid_GridResolution3;
}

public uint4 LightGrid_GetGridIndex(uint GridIndex1)
{
    uint4 GridIndex;
    GridIndex.w = GridIndex1 / UB.LightGrid_GridResolution3;
    GridIndex1 -= GridIndex.w * UB.LightGrid_GridResolution3;
    GridIndex.z = GridIndex1 / UB.LightGrid_GridResolution2;
    GridIndex1 -= GridIndex.z * UB.LightGrid_GridResolution2;
    GridIndex.y = GridIndex1 / UB.LightGrid_GridResolution;
    GridIndex.x = GridIndex1 - GridIndex.y * UB.LightGrid_GridResolution;
    return GridIndex;
}

// Returns the world-space minimum corner of the grid cell; GridSize receives its edge length.
// Cascade i has cells of UB.LightGrid_GridSize * 2^i.
public float3 LightGrid_GetGridBounds(int4 GridIndex, out float GridSize)
{
    // Valid cascade indices are 0 .. LightGrid_NumGridCascades - 1 (<= 3). The clamp only keeps
    // the uniform array access in bounds for invalid indices (results are unused then).
    const uint Level = min(uint(GridIndex.w), uint(LIGHT_GRID_MAX_NUM_CASCADES - 1));
    GridSize = UB.LightGrid_GridSize * float(1u << Level);
    return UB.LightGrid_GridCascadeMin[Level].xyz + GridSize * float3(GridIndex.xyz);
}

public float3 LightGrid_GetGridBounds(uint4 GridIndex, out float GridSize)
{
    return LightGrid_GetGridBounds(int4(GridIndex), GridSize);
}

public bool LightGrid_IsInsideGrid(int4 GridIndex, float3 Position)
{
    float GridSize;
    float3 GridMin = LightGrid_GetGridBounds(GridIndex, GridSize);
    return all(Position >= GridMin) && all(Position < GridMin + GridSize);
}

public bool LightGrid_IsInsideAnyCascade(float3 Position)
{
    // Check if the position is inside the largest cascade of grids
    const uint Last = min(UB.LightGrid_NumGridCascades, uint(LIGHT_GRID_MAX_NUM_CASCADES)) - 1u;
    return all(Position >= UB.LightGrid_GridCascadeMin[Last].xyz)
        && all(Position < UB.LightGrid_GridCascadeMax[Last].xyz);
}

// Grid index of the finest cascade containing Position; INVALID_U32 in every component if no
// cascade contains it.
// The loop runs over all LIGHT_GRID_MAX_NUM_CASCADES levels and keeps the first match: an
// unrolled loop that returns from inside (break + return around the uniform array reads) made
// slangc emit an OpConvertUToPtr null pointer that spirv-val rejects.
public uint4 LightGrid_GetGridIndex(float3 Position)
{
    float GridSize = UB.LightGrid_GridSize;
    uint4 Result = uint4(INVALID_U32, INVALID_U32, INVALID_U32, INVALID_U32);
    bool bFound = false;

    [ForceUnroll]
    for (uint i = 0u; i < uint(LIGHT_GRID_MAX_NUM_CASCADES); i++)
    {
        const float3 CascadeMin = UB.LightGrid_GridCascadeMin[i].xyz;
        const float3 CascadeMax = UB.LightGrid_GridCascadeMax[i].xyz;
        if (!bFound && i < UB.LightGrid_NumGridCascades
            && all(Position >= CascadeMin) && all(Position < CascadeMax))
        {
            Result = uint4(uint3(int3((Position - CascadeMin) / GridSize)), i);
            bFound = true;
        }
        GridSize = GridSize * 2.0f;
    }
    return Result;
}

// ---------------------------------------------------------------------------------------------
// Light sampling
// ---------------------------------------------------------------------------------------------

// Cosine-weighted direction in the hemisphere around Normal; Pdf = cos / PI (solid angle).
public float3 SampleSkyLight(float3 Normal, float2 u, out float Pdf)
{
    float3 LocalDirection = cosineSampleHemisphere(u);
    ONB Basis = buildONB(Normal);
    Pdf = cosineSampleHemispherePdf(LocalDirection.z);
    return localToWorld(Basis, LocalDirection);
}

// Uniform point on the triangle (V0, V1, V2) by folding the unit square:
// u.x + u.y > 1 -> u = 1 - u, then P = V0 + u.x (V1 - V0) + u.y (V2 - V0).
// AreaPdf = 1 / Area with the stored world-space Area; 0 for a degenerate triangle.
public float3 SampleAreaLightArea(float3 V0, float3 V1, float3 V2, float Area, float2 u, out float AreaPdf)
{
    if (u.x + u.y > 1.0f)
    {
        u = 1.0f - u;
    }
    float3 Position = interpolateBarycentrics(V0, V1, V2, u);
    AreaPdf = Area > 0.0f ? 1.0f / Area : 0.0f;
    return Position;
}

public float3 SampleAreaLightArea(GILightData LD, float2 u, out float AreaPdf)
{
    return SampleAreaLightArea(LD.V0, LD.V1, LD.V2, LD.Area, u, AreaPdf);
}

public float3 GetLightWorldPosition(Light L)
{
    float GridSize;
    float3 GridMin = LightGrid_GetGridBounds(L.GridIndex, GridSize);
    return GridMin + L.LocalPosition * GridSize;
}

// A coarse estimation used for light grid injection
public float EstimateLightGridContribution(Light L, float3 GridMin, float GridSize)
{
    if (L.Type == LIGHT_TYPE_SKY)
    {
        // The estimated irradiance is constant across the scene for the sky light
        return L.Intensity; // Irradiance
    }
    else if (L.Type == LIGHT_TYPE_AREA)
    {
        // Estimate the contribution from the area light using approximated solid angle
        // Here, L.Intensity is the luminance of the light x the area of the light

        // Calculate the distance from the light to the grid
        float3 LightPosition = GetLightWorldPosition(L);
        float3 GridCenter = GridMin + GridSize * 0.5f;
        // Offset the light position according to the light normal for conservative estimation
        float3 OffsetedLightPosition = LightPosition; // - L.Normal * GridSize * sqrt(3.f);
        float VolumeFactor = 1.0f; // saturate((dot(GridCenter - LightPosition, L.Normal) + sqrt(0.75f)) / sqrt(3.f));
        float3 Direction = normalize(GridCenter - OffsetedLightPosition);
        float Distance = length(GridCenter - LightPosition);

        // Assume that the light is small enough compared to the grid, estimate the solid angle.
        // Two-sided emitter: abs, not saturate.
        float CosineFactor = abs(dot(L.Normal, Direction));
        float SolidAngle = CosineFactor / max(Distance * Distance, 1e-6f);

        // TODO: there're seemingly artifacts rendering small lights far away from camera
        return L.Intensity * SolidAngle * VolumeFactor;
    }
    // This should never happen
    return 0.0f;
}

public bool IsInfinitelyFarLightType(uint Type)
{
    return Type == LIGHT_TYPE_SKY;
}

// ---------------------------------------------------------------------------------------------
// Light sample for direct lighting (LightSample / SampleLightDiffuseWithCosineWeight)
// ---------------------------------------------------------------------------------------------
public struct LightSample
{
    public uint   LightType;
    // If the sampled light is infinitely far (sky), Position holds the direction to the light.
    public float3 Position;
    // Solid angle pdf; 0 marks an invalid sample
    public float  Pdf;
    public float3 Radiance;

    public bool IsValid()
    {
        return Pdf > 0.0f;
    }
};

// Zero-initialized LightSample.
public LightSample MakeEmptyLightSample()
{
    LightSample S;
    S.LightType = 0u;
    S.Position = float3(0.0f, 0.0f, 0.0f);
    S.Pdf = 0.0f;
    S.Radiance = float3(0.0f, 0.0f, 0.0f);
    return S;
}

// Samples light LD (of type LightType) as seen from Position with shading normal Normal.
// Radiance is already cosine weighted (receiver cosine); divide by Pdf after checking Pdf > 0.
// Radiance / Pdf is the irradiance estimate E = L cos_R / pdf_w of one sample.
//   sky:      cosine-weighted hemisphere around Normal, Pdf = cos_R / PI,
//             Radiance = SkyRadiance * saturate(cos_R), so Radiance / Pdf = PI * SkyRadiance
//   triangle: uniform area sample, area pdf converted to solid angle
//             Pdf = (1 / Area) * d^2 / |cos_L|, Radiance = LD.Radiance * saturate(cos_R),
//             so Radiance / Pdf = L cos_R |cos_L| Area / d^2 (the area light estimator)
// Radiance carries no light cosine: the solid angle pdf already divides by |cos_L|, so also
// multiplying it into Radiance would count it twice (Radiance / Pdf ~ cos_L^2) and darken the
// direct lighting well below path_tracing. Two-sided emitters (abs(cos_L) in the pdf) as in
// path_tracing.slang.
public LightSample SampleLightDiffuseWithCosineWeight(float3 Position, float3 Normal, uint LightType, GILightData LD, float2 u2)
{
    LightSample Result = MakeEmptyLightSample();
    Result.LightType = LightType;
    if (LightType == LIGHT_TYPE_SKY)
    {
        Result.Position = SampleSkyLight(Normal, u2, Result.Pdf);
        float ReceiverCosine = saturate(dot(Result.Position, Normal));
        // Constant sky: equals EvaluateSkyRadiance(-Result.Position)
        Result.Radiance = UB.SkyRadiance * ReceiverCosine;
    }
    else if (LightType == LIGHT_TYPE_AREA)
    {
        Result.Position = SampleAreaLightArea(LD, u2, Result.Pdf);
        // Convert area pdf to solid angle pdf
        float Distance = length(Result.Position - Position);
        float3 Direction = normalize(Result.Position - Position);
        float3 LightNormal = GetTriangleLightNormal(LD);
        float Cosine = abs(dot(LightNormal, -Direction));
        float ReceiverCosine = dot(Direction, Normal);
        // Grazing or degenerate: Pdf = 0 drops the sample without dividing by zero.
        Result.Pdf = Cosine > 0.0f ? Result.Pdf * (Distance * Distance / Cosine) : 0.0f;
        // The light cosine is in Pdf only (see above).
        Result.Radiance = LD.Radiance * saturate(ReceiverCosine);
    }
    return Result;
}
