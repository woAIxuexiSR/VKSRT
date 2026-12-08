// Screen probes: probe headers, the probe atlas, adaptive probe addressing, the probe update
// ray -> probe mapping and the probe update ray result packing. Also holds the probe
// interpolation weights (CalculateSSRCSampleWeights and its helpers), which several GI kernel
// files share (see that section).
// CPU mirror of the update ray result packing: src/passes/ssrc_gi/gi_cpu_ref.h
// (giPackProbeUpdateRayResult / giUnpackProbeUpdateRayResult).
//
// Usage: `import gi_probes;` from a GI kernel, which also imports gi_bindings for UB and the
// g_* resources and #includes "gi_constants.h" for TILE_SIZE / WAVE_SIZE /
// SSRC_PROBE_TEXTURE_SIZE. This module imports gi_bindings (src/passes/ssrc_gi/modules/).
// It resolves because every GI kernel file is compiled with -I src/passes/ssrc_gi/modules,
// plus its own directory (src/passes/ssrc_gi, where gi_constants.h lives) on the include path
// (compile_slang_shader passes -I<dir of the .slang file>). The module is therefore only
// usable from kernel files under
// src/passes/ssrc_gi/, which is the only place GI kernels live.
//
// Probe update ray result (g_RWProbeUpdateRayResultBuffer, one uint2 per ray; same bits as GIPackedProbeUpdateRayResult in gi_shared.slang):
//   x: [15:0] f16(Radiance.r), [30:16] f16(Radiance.g) without its sign bit, [31] bBypass
//   y: [15:0] f16(Radiance.b), [31:16] f16(InvPdf)
// bBypass: the hit reprojects onto the previous frame, or may leak light through the hash grid;
// the ray neither writes nor reads the radiance cache.
// PackProbeUpdateRayResult / UnpackProbeUpdateRayResult are the pure halves of
// WriteProbeUpdateRayResult / FetchProbeUpdateRayResult (GPU self-tests, CPU mirror).
//
// Probe atlas: probe textures are indexed by a 2D probe index. Uniform probes occupy
// [0, UB.TileDimensions) (one per 16x16 tile); adaptive probe i is stored at linear index
// UB.SSRC_NumUniformScreenProbes + i, i.e. int2(n % TileDimensions.x, n / TileDimensions.x).
// Adaptive probe addressing (g_RW{,Previous}TileAdaptiveProbeIndexTexture, R16_UINT): the
// rank-th adaptive probe of tile TileCoords is recorded at
//   (rank % 16, rank / 16) * UB.TileDimensions + TileCoords
// The texture is 16 * TileDimensions texels (gi_resources.cpp), so rank must be < 16 * 16; the
// two adaptive layers (SSRC_MAX_ADAPTIVE_PROBE_LAYERS: 8 px and 4 px sub-tiles, skipping those
// that coincide with the coarser layer) place at most 3 + 12 per tile.
//
// Update ray -> probe mapping (g_RWProbeUpdateRayProbeBuffer, one packUint16x2(ProbeIndex) per
// 32 rays): every probe's update ray count is a multiple of WAVE_SIZE (SSRC_BaseUpdateRayWaves;
// fixed_rays_per_probe is validated as a multiple of 32) and its ray offset is the exclusive scan
// of those counts, so each aligned block of 32 ray indices belongs to one probe.
// GetProbeUpdateRayProbeIndex is a per-lane load and is valid for any ray index, including
// indices fetched from a compacted ray list (whose lanes come from different probes). A W kernel
// whose lanes hold RayIndex = GroupID * 32 + LocalID (full subgroups) may instead read the entry
// once per wave with WaveReadLaneFirst (GetProbeUpdateRayProbeIndexWaveUniform).
// SSRC_SampleProbeUpdateRays (gi_probe_kernels.slang) writes the entries.
//
// Notes:
//   - Resources are declared in gi_bindings. The probe counters live in gCounters
//     (GI_COUNTER_ADAPTIVE_PROBE_COUNT, PROBE_ALL_UPDATE_RAY_COUNT,
//     PROBE_UPDATE_RAY_REDUCE_COUNT, PROBE_HIT_SHADE_COUNT); the probe dispatch commands are
//     gIndirectArgs slots.
//   - WriteProbeUpdateRayResult packs with packFp16NonNeg, so a negative G cannot set bit 31
//     and read back as bBypass. Bit 31 is also cleared before bBypass is written: the
//     sanitizing clamp may keep -0.0 (GLSL.std.450 FMax returns x for max(-0.0, +0.0), and
//     Vulkan does not guarantee signed zeros), which packs as 0x8000 and would otherwise raise
//     bBypass. Clearing it turns f16(G) = -0 into +0.
//   - GetTileJitter computes hammersley16(i, 8, 0) * TILE_SIZE with integers (exact; the float
//     version divides, which Vulkan allows to be off by ULPs before the float -> int
//     truncation). The jitter index is seed % 8.
//   - Textures are indexed with uint2 (probe indices are non-negative).
//
// Private copies to deduplicate later (they must stay bit-identical with this module):
//   gi_ssrt.slang ssrt_ProbeUpdateRayResult, ssrt_FetchProbeUpdateRayResult,
//   ssrt_WriteProbeUpdateRayResult, ssrt_GetProbeUpdateRayProbeIndex,
//   ssrt_GetScreenProbePosition. ssrt_WriteProbeUpdateRayResult does not clear bit 31 first; it
//   is only called with bBypass = true, so its output equals WriteProbeUpdateRayResult's.
module gi_probes;

#include "gi_constants.h"

import gi_bindings;
import octahedral;
import packing;
import gi_common; // GetCameraDescription, RecoverWorldSpacePositionNDC2 (probe interpolation weights),
                  // UVToNDC2

// ---------------------------------------------------------------------------------------------
// Probe update ray results
// ---------------------------------------------------------------------------------------------
public static const uint PROBE_UPDATE_RAY_RESULT_BYPASS_BIT = 0x80000000u;

public struct ProbeUpdateRayResult
{
    // Whether we should bypass radiance cache for this ray.
    // Hits that can be projected onto the previous frame are bypassed.
    // Hits that are likely to cause hash grid light leaking are also bypassed.
    public bool   bBypass;
    public float  InvPdf;
    public float3 Radiance;
};

// Radiance and InvPdf through packFp16NonNeg (NaN -> 0, clamp to [0, 65504]), bBypass in x[31].
public uint2 PackProbeUpdateRayResult(ProbeUpdateRayResult Result)
{
    uint2 Packed = packFp16NonNeg(float4(Result.Radiance, Result.InvPdf));
    // f16(G) >= +0 except for -0 (see the header); its sign bit is replaced by bBypass.
    Packed.x &= ~PROBE_UPDATE_RAY_RESULT_BYPASS_BIT;
    if (Result.bBypass)
        Packed.x |= PROBE_UPDATE_RAY_RESULT_BYPASS_BIT;
    return Packed;
}

// Reads bBypass first, then clears the bit before decoding G.
public ProbeUpdateRayResult UnpackProbeUpdateRayResult(uint2 Packed)
{
    ProbeUpdateRayResult Result;
    Result.bBypass = (Packed.x & PROBE_UPDATE_RAY_RESULT_BYPASS_BIT) != 0u;
    Packed.x &= ~PROBE_UPDATE_RAY_RESULT_BYPASS_BIT;
    float4 RadianceInvPdf = unpackFp16x4(Packed);
    Result.InvPdf = RadianceInvPdf.w;
    Result.Radiance = RadianceInvPdf.xyz;
    return Result;
}

public ProbeUpdateRayResult FetchProbeUpdateRayResult(int RayIndex)
{
    return UnpackProbeUpdateRayResult(g_RWProbeUpdateRayResultBuffer[uint(RayIndex)]);
}

public void WriteProbeUpdateRayResult(int RayIndex, ProbeUpdateRayResult Result)
{
    g_RWProbeUpdateRayResultBuffer[uint(RayIndex)] = PackProbeUpdateRayResult(Result);
}

// Probe of an update ray: one entry per WAVE_SIZE rays (see the header).
public int2 GetProbeUpdateRayProbeIndex(int RayIndex)
{
    return unpackUint16x2(g_RWProbeUpdateRayProbeBuffer[uint(RayIndex) / uint(WAVE_SIZE)]);
}

// The same entry read once per wave: the first active lane's ray index selects it and
// WaveReadLaneFirst broadcasts it. Only for W kernels (requiredSubgroupSize 32, full subgroups) in which lane i of
// workgroup g handles RayIndex = g * WAVE_SIZE + i, so that every active lane's ray lies in the
// same aligned block of WAVE_SIZE rays, i.e. belongs to the same probe. Not valid for ray
// indices fetched from a compacted ray list; use GetProbeUpdateRayProbeIndex there.
public int2 GetProbeUpdateRayProbeIndexWaveUniform(int RayIndex)
{
    const uint WaveRayIndex = WaveReadLaneFirst(uint(RayIndex));
    return unpackUint16x2(g_RWProbeUpdateRayProbeBuffer[WaveRayIndex / uint(WAVE_SIZE)]);
}

// ---------------------------------------------------------------------------------------------
// Probe headers
// ---------------------------------------------------------------------------------------------
public struct ProbeHeader
{
    // Screen pixel coords of the probe
    public int2   ScreenCoords;
    public bool   bValid;
    public float  LinearDepth;
    public float3 Position;
    public float3 Normal;
};

public struct SSRC_SampleData
{
    // Base atlas coords
    public int2   Index[4];
    // Interpolation weights
    public float4 Weights;
};

public struct ScreenProbeMaterial
{
    public float3 Position;
    public float  Depth;
    public float3 GeometryNormal;
    public bool   bValid;
};

// g_RW{,Previous}ProbeNormalTexture: packUnorm16x2(unitVectorToOctahedron(N) * 0.5 + 0.5).
public uint PackProbeNormal(float3 Normal)
{
    return packUnorm16x2(unitVectorToOctahedron(Normal) * 0.5f + 0.5f);
}

public float3 UnpackProbeNormal(uint Packed)
{
    return octahedronToUnitVector(unpackUnorm16x2(Packed) * 2.0f - 1.0f);
}

public float3 GetScreenProbePosition(int2 ProbeIndex, bool bPrevious = false)
{
    return bPrevious ? g_RWPreviousProbeWorldPositionTexture[uint2(ProbeIndex)].xyz
                     : g_RWProbeWorldPositionTexture[uint2(ProbeIndex)].xyz;
}

public float GetScreenProbeLinearDepth(int2 ProbeIndex, bool bPrevious = false)
{
    return bPrevious ? g_RWPreviousProbeLinearDepthTexture[uint2(ProbeIndex)]
                     : g_RWProbeLinearDepthTexture[uint2(ProbeIndex)];
}

public float3 GetScreenProbeNormal(int2 ProbeIndex, bool bPrevious = false)
{
    return UnpackProbeNormal(bPrevious ? g_RWPreviousProbeNormalTexture[uint2(ProbeIndex)]
                                       : g_RWProbeNormalTexture[uint2(ProbeIndex)]);
}

public ProbeHeader GetScreenProbeHeader(int2 ProbeIndex, bool bPrevious = false)
{
    ProbeHeader Header;
    Header.ScreenCoords = unpackUint16x2(
        bPrevious
        ? g_RWPreviousProbeScreenCoordsTexture[uint2(ProbeIndex)]
        : g_RWProbeScreenCoordsTexture[uint2(ProbeIndex)]
    );
    Header.LinearDepth = GetScreenProbeLinearDepth(ProbeIndex, bPrevious);
    Header.Position    = GetScreenProbePosition(ProbeIndex, bPrevious);
    Header.Normal      = GetScreenProbeNormal(ProbeIndex, bPrevious);
    Header.bValid      = Header.LinearDepth > 0.0f;
    return Header;
}

// Writes the current-frame header (bValid is implied by LinearDepth > 0).
public void WriteScreenProbeHeader(int2 ProbeIndex, ProbeHeader Header)
{
    g_RWProbeScreenCoordsTexture[uint2(ProbeIndex)]  = packUint16x2(Header.ScreenCoords);
    g_RWProbeLinearDepthTexture[uint2(ProbeIndex)]   = Header.LinearDepth;
    g_RWProbeWorldPositionTexture[uint2(ProbeIndex)] = float4(Header.Position, 0.0f);
    g_RWProbeNormalTexture[uint2(ProbeIndex)]        = PackProbeNormal(Header.Normal);
}

public bool IsScreenProbeValid(int2 Index)
{
    return g_RWProbeLinearDepthTexture[uint2(Index)] > 0.0f;
}

// ---------------------------------------------------------------------------------------------
// Tile jitter and probe screen positions
// ---------------------------------------------------------------------------------------------

// hammersley16(FrameSeed % 8, 8, 0) * TILE_SIZE, computed exactly with integers:
//   x = floor(i / 8 * TILE_SIZE),  y = floor((reversebits(i) >> 16) / 65536 * TILE_SIZE).
public int2 ComputeTileJitter(uint FrameSeed)
{
    uint i = FrameSeed % 8u;
    uint x = (i * uint(TILE_SIZE)) / 8u;
    uint y = ((reversebits(i) >> 16u) * uint(TILE_SIZE)) >> 16u;
    return int2(int(x), int(y));
}

public int2 GetTileJitter(bool bPrevious = false)
{
    return ComputeTileJitter(bPrevious ? UB.SSRC_PreviousTileJitterFrameSeed : UB.SSRC_TileJitterFrameSeed);
}

public int2 GetScreenProbeScreenCoords(int2 ProbeIndex, bool bPrevious = false)
{
    int2 TileJitter = GetTileJitter(bPrevious);
    int2 UniformScreenProbeScreenCoords = ProbeIndex * TILE_SIZE + TileJitter;
    if (any(ProbeIndex >= UB.TileDimensions))
    {
        // Adaptive probe: its position is not implied by the index
        ProbeHeader Header = GetScreenProbeHeader(ProbeIndex, bPrevious);
        UniformScreenProbeScreenCoords = Header.ScreenCoords;
    }
    return UniformScreenProbeScreenCoords;
}

public int2 GetUniformScreenProbeScreenCoords(int2 TileCoords, bool bPrevious = false)
{
    return TileCoords * TILE_SIZE + GetTileJitter(bPrevious);
}

public float2 GetUniformScreenProbeScreenUV(int2 TileCoords, bool bPrevious = false)
{
    return (float2(GetUniformScreenProbeScreenCoords(TileCoords, bPrevious)) + 0.5f) * UB.InvScreenDimensions;
}

// ---------------------------------------------------------------------------------------------
// Adaptive probe addressing (the indexing rules are the same as Lumen)
// ---------------------------------------------------------------------------------------------

// Coords of the AdaptiveProbeListIndex-th adaptive probe of TileCoords within the adaptive probe
// index texture: (rank % 16, rank / 16) * TileDimensions + TileCoords. Pure.
public int2 ComputeAdaptiveProbeIndexCoords(int2 TileCoords, int AdaptiveProbeListIndex, int2 TileDimensions)
{
    int2 CoordsWithinTile = int2(
        AdaptiveProbeListIndex % TILE_SIZE,
        AdaptiveProbeListIndex / TILE_SIZE
    );
    return CoordsWithinTile * TileDimensions + TileCoords;
}

// Reads UB.TileDimensions.
public int2 GetAdaptiveProbeIndexCoords(int2 TileCoords, int AdaptiveProbeListIndex)
{
    return ComputeAdaptiveProbeIndexCoords(TileCoords, AdaptiveProbeListIndex, UB.TileDimensions);
}

// Index i of an adaptive probe (atlas linear index UB.SSRC_NumUniformScreenProbes + i).
public int GetAdaptiveProbeIndex(int2 TileCoords, int AdaptiveProbeListIndex, bool bPrevious = false)
{
    uint2 IndexCoords = uint2(GetAdaptiveProbeIndexCoords(TileCoords, AdaptiveProbeListIndex));
    return int(bPrevious ? g_RWPreviousTileAdaptiveProbeIndexTexture[IndexCoords]
                         : g_RWTileAdaptiveProbeIndexTexture[IndexCoords]);
}

// ---------------------------------------------------------------------------------------------
// Probe radiance atlas (8x8 texels per probe, RGB radiance + linear depth)
// ---------------------------------------------------------------------------------------------
public float GetBasisOrderWeight(int Order)
{
    return 1.0f / float(1u << uint(Order));
}

// Probe texel of a probe-local direction, from its hemi-octahedral coordinates OctahedronUV =
// unitVectorToHemiOctahedron01A(local direction):
// clamp(int(uv * SSRC_PROBE_TEXTURE_SIZE), 0, SSRC_PROBE_TEXTURE_SIZE - 1) per axis. Used by
// SSRC_UpdateProbes, the probe_update_ray_radiance debug channel and GISelfTestOcta; CPU mirror:
// giProbeOctahedronTexelCoords (gi_cpu_ref.h). GatherProbeRadiance (SSRC_FilterProbes) uses a
// clamp-then-truncate form, which gives the same texel for every finite uv.
public int2 GetProbeOctahedronTexelCoords(float2 OctahedronUV)
{
    return clamp(int2(int(OctahedronUV.x * float(SSRC_PROBE_TEXTURE_SIZE)),
                      int(OctahedronUV.y * float(SSRC_PROBE_TEXTURE_SIZE))),
                 int2(0), int2(SSRC_PROBE_TEXTURE_SIZE - 1));
}

public float4 GetScreenProbeOctahedronRadianceDepth(int2 ProbeIndex, int2 TexelCoords, bool bPrevious = false)
{
    uint2 Coords = uint2(ProbeIndex * SSRC_PROBE_TEXTURE_SIZE + TexelCoords);
    return bPrevious ? g_RWPreviousProbeColorTexture[Coords] : g_RWProbeColorTexture[Coords];
}

public void WriteScreenProbeOctahedronRadianceDepth(int2 ProbeIndex, int2 TexelCoords, float4 RadianceDepth,
                                                    bool bPrevious = false)
{
    uint2 Coords = uint2(ProbeIndex * SSRC_PROBE_TEXTURE_SIZE + TexelCoords);
    if (!bPrevious)
        g_RWProbeColorTexture[Coords] = RadianceDepth;
    else
        g_RWPreviousProbeColorTexture[Coords] = RadianceDepth;
}

// ---------------------------------------------------------------------------------------------
// Padded probe atlas (g_RWProbeSampleColorTexture / g_ProbeSampleColorTexture, RGBA16F,
// 10 x 10 texels per probe: the 8 x 8 octahedral texels at offset (1, 1) of the probe's block
// and a 1-texel border that SSRC_PadProbeTextureEdges copies from the nearest edge
// texel (B(u, v) = T(clamp(u - 1, 0, 7), clamp(v - 1, 0, 7))), so that bilinear sampling never
// reads a neighbouring probe)
// ---------------------------------------------------------------------------------------------
public static const int SSRC_PADDED_PROBE_TEXTURE_SIZE = SSRC_PROBE_TEXTURE_SIZE + 2;

// Atlas coords of texel TexelCoords (in [0, 8)^2) of the probe: ProbeIndex * 10 + TexelCoords + 1.
public int2 GetScreenProbeSampleColorCoords(int2 ProbeIndex, int2 TexelCoords)
{
    return ProbeIndex * SSRC_PADDED_PROBE_TEXTURE_SIZE + TexelCoords + int2(1, 1);
}

// ---------------------------------------------------------------------------------------------
// SH2 coefficients
// ---------------------------------------------------------------------------------------------
// probe_irradiance[p].rgb = SH[0] (band 0, RGB); per colour channel c in {R, G, B}:
//   probe_SH_coefficients_c[p]                          = (SH[1].c, SH[2].c, SH[3].c, SH[4].c)
//   probe_SH_coefficients_c[p + (TileDimensions.x, 0)]  = (SH[5].c, SH[6].c, SH[7].c, SH[8].c)
// (the SH textures are 2 x the probe map wide; the probe map is TileDimensions.x wide).
// probe_irradiance.a is never read; it is written as 0.
public void WriteScreenProbeSHCoefficients(int2 ProbeIndex, float3 SHCoefficients[9])
{
    float4 R1 = float4(SHCoefficients[1].x, SHCoefficients[2].x, SHCoefficients[3].x, SHCoefficients[4].x);
    float4 R2 = float4(SHCoefficients[5].x, SHCoefficients[6].x, SHCoefficients[7].x, SHCoefficients[8].x);
    float4 G1 = float4(SHCoefficients[1].y, SHCoefficients[2].y, SHCoefficients[3].y, SHCoefficients[4].y);
    float4 G2 = float4(SHCoefficients[5].y, SHCoefficients[6].y, SHCoefficients[7].y, SHCoefficients[8].y);
    float4 B1 = float4(SHCoefficients[1].z, SHCoefficients[2].z, SHCoefficients[3].z, SHCoefficients[4].z);
    float4 B2 = float4(SHCoefficients[5].z, SHCoefficients[6].z, SHCoefficients[7].z, SHCoefficients[8].z);
    float3 RGB0 = SHCoefficients[0];
    const uint2 Coords1 = uint2(ProbeIndex);
    const uint2 Coords2 = uint2(ProbeIndex + int2(UB.TileDimensions.x, 0));
    g_RWProbeIrradianceTexture[Coords1] = float4(RGB0, 0.0f);
    g_RWProbeSHCoefficientsRTexture[Coords1] = R1;
    g_RWProbeSHCoefficientsRTexture[Coords2] = R2;
    g_RWProbeSHCoefficientsBTexture[Coords1] = B1;
    g_RWProbeSHCoefficientsBTexture[Coords2] = B2;
    g_RWProbeSHCoefficientsGTexture[Coords1] = G1;
    g_RWProbeSHCoefficientsGTexture[Coords2] = G2;
}

public void GetScreenProbeSHCoefficients(int2 ProbeIndex, out float3 ProbeSH[9])
{
    const uint2 Coords1 = uint2(ProbeIndex);
    const uint2 Coords2 = uint2(ProbeIndex + int2(UB.TileDimensions.x, 0));
    float4 R1 = g_RWProbeSHCoefficientsRTexture[Coords1];
    float4 R2 = g_RWProbeSHCoefficientsRTexture[Coords2];
    float4 G1 = g_RWProbeSHCoefficientsGTexture[Coords1];
    float4 G2 = g_RWProbeSHCoefficientsGTexture[Coords2];
    float4 B1 = g_RWProbeSHCoefficientsBTexture[Coords1];
    float4 B2 = g_RWProbeSHCoefficientsBTexture[Coords2];
    float3 RGB0 = g_RWProbeIrradianceTexture[Coords1].xyz;
    ProbeSH[0] = RGB0;
    ProbeSH[1] = float3(R1.x, G1.x, B1.x);
    ProbeSH[2] = float3(R1.y, G1.y, B1.y);
    ProbeSH[3] = float3(R1.z, G1.z, B1.z);
    ProbeSH[4] = float3(R1.w, G1.w, B1.w);
    ProbeSH[5] = float3(R2.x, G2.x, B2.x);
    ProbeSH[6] = float3(R2.y, G2.y, B2.y);
    ProbeSH[7] = float3(R2.z, G2.z, B2.z);
    ProbeSH[8] = float3(R2.w, G2.w, B2.w);
}

// ---------------------------------------------------------------------------------------------
// Probe interpolation weights (RecoverScreenProbePosition,
// CalculateSSRCSampleWeightsForUniformScreenProbes, CalculateSSRCSampleWeights)
// ---------------------------------------------------------------------------------------------
// Readers: SSRC_AllocateAdaptiveProbes (gi_probe_kernels.slang), SSRC_GetProbeReprojection-
// Sample (SSRC_ReprojectProbeHistory, bPrevious = true) and SSRC_Integrate (gi_integrate.slang).
//
// For a surface point (ScreenPosition = pixel centre in pixels, world Position, LinearDepth,
// geometry Normal):
//   1. The 2 x 2 uniform probes around the point: the probe grid is the tile grid shifted by the
//      tile jitter; TileCoordsX00 (the top-left probe) is clamped so that all four probes lie in
//      [0, TileDimensions).
//   2. Screen-space weights (bScreenSpaceWeight): bilinear in the point's position between the
//      four probe pixels, padded by BilinearExpand = 1 pixel on either side,
//      Bilinear = (clamp(offset, 0, 16) + 1) / 18 (the padding fixes darkening around sharp
//      edges of geometries).
//   3. Depth (plane) weight exp2(-10000 * (d / LinearDepth)^2), d = distance of the probe's
//      surface point (recovered from the probe pixel and its linear depth, without the normal
//      offset of SSRC_AllocateUniformProbes) to the point's tangent plane; 0 for an invalid
//      probe (linear depth -1).
//   4. Normal weight (PROBE_NORMAL_WEIGTHS, gi_constants.h):
//      saturate(dot(Normal, probe normal))^UB.ProbeNormalWeightFactor.
//   5. CalculateSSRCSampleWeights only: a corner whose weight is <= 0.01 is replaced by the best
//      adaptive probe of that corner's tile, weighted by depth (plane distance relative to the
//      probe's depth), normal and, with bScreenSpaceWeight, 1 - min(|dx|, |dy|) / 16 of the
//      pixel offset to the probe. tile_adaptive_probe_count is 0 while
//      SSRC_AllocateAdaptiveProbes is not recorded (use_adaptive_probes off:
//      SSRC_AllocateUniformProbes clears it every frame).
// The weights are not normalised; SSRC_Integrate divides them by their sum.
//
// Notes: the adaptive probe loop runs at most kSSRCMaxAdaptiveProbesPerTile times
// (1 << (SSRC_MAX_ADAPTIVE_PROBE_LAYERS * 2); SSRC_AllocateAdaptiveProbes places at most
// 3 + 12 probes per tile) and skips an index >= UB.SSRC_MaxNumAdaptiveProbes. In
// SSRC_AllocateAdaptiveProbes the [cur] tables are read while other workgroups of the same
// dispatch append to them ("same-layer visibility" there), so a count may be read before the
// matching index entry is written; the entry then holds an older index. Every index
// SSRC_AllocateAdaptiveProbes writes is < SSRC_MaxNumAdaptiveProbes (and the textures start at
// 0), so the guard never skips a probe; it keeps the header reads inside the probe map
// independently of that argument. SSRC_ReprojectProbeHistory ([prev]) and SSRC_Integrate
// ([cur], after the allocation) read complete tables.
public static const uint kSSRCMaxAdaptiveProbesPerTile = 1u << (SSRC_MAX_ADAPTIVE_PROBE_LAYERS * 2);

// World position of a uniform probe's surface point from its pixel and linear depth. Uses the
// camera coordinate system, whose rays go through the (TAA jittered) G-buffer samples; the TAA
// jitter is always 0 in GI.
public float3 RecoverScreenProbePosition(int2 TileCoords, float LinearDepth, bool bPrevious = false)
{
    const float2 UV = GetUniformScreenProbeScreenUV(TileCoords, bPrevious) +
                      (bPrevious ? UB.PreviousTAAJitterUV : UB.TAAJitterUV);
    const float2 NDC2 = UVToNDC2(UV);
    return RecoverWorldSpacePositionNDC2(GetCameraDescription(bPrevious), NDC2, LinearDepth);
}

// Normal weight. Module-private; gi_direct.slang has its own copy.
float SSRC_ProbeNormalWeight(float3 NormalA, float3 NormalB, float Factor)
{
    return pow(saturate(dot(NormalA, NormalB)), Factor);
}

// Steps 1 - 4 above. Weights = (X00, X10, X01, X11) for the probes TileCoordsX00 + (0, 0),
// (1, 0), (0, 1), (1, 1).
public void CalculateSSRCSampleWeightsForUniformScreenProbes(float2 ScreenPosition, float3 Position,
                                                             float LinearDepth, float3 Normal,
                                                             bool bScreenSpaceWeight, out int2 TileCoordsX00,
                                                             out float4 Weights, bool bPrevious = false)
{
    const float2 ScreenPositionProbeGrid = ScreenPosition - 0.5f - float2(GetTileJitter(bPrevious));
    const int2 ScreenCoordsProbeGrid =
        int2(clamp(ScreenPositionProbeGrid, float2(0.0f), float2(UB.ScreenDimensions - TILE_SIZE - 1)));
    TileCoordsX00 = min(ScreenCoordsProbeGrid / TILE_SIZE, UB.TileDimensions - 2);
    // Pad the bilinear filtering weights. Values larger than 1 cause SG to leak into neighbouring
    // probes.
    const int BilinearExpand = 1;
    const float2 Bilinear =
        (clamp(ScreenPositionProbeGrid - float2(TileCoordsX00 * TILE_SIZE), float2(0.0f), float2(float(TILE_SIZE))) +
         float(BilinearExpand)) /
        float(TILE_SIZE + 2 * BilinearExpand);
    float4 CornerLinearDepths;
    CornerLinearDepths.x = GetScreenProbeLinearDepth(TileCoordsX00 + int2(0, 0), bPrevious);
    CornerLinearDepths.y = GetScreenProbeLinearDepth(TileCoordsX00 + int2(1, 0), bPrevious);
    CornerLinearDepths.z = GetScreenProbeLinearDepth(TileCoordsX00 + int2(0, 1), bPrevious);
    CornerLinearDepths.w = GetScreenProbeLinearDepth(TileCoordsX00 + int2(1, 1), bPrevious);
    if (bScreenSpaceWeight)
        Weights = float4((1.0f - Bilinear.x) * (1.0f - Bilinear.y),
                         Bilinear.x * (1.0f - Bilinear.y),
                         (1.0f - Bilinear.x) * Bilinear.y,
                         Bilinear.x * Bilinear.y);
    else
        Weights = float4(1.0f);
    const float4 PixelPlane = float4(Normal, dot(Position, Normal));
    const float3 PositionX00 = RecoverScreenProbePosition(TileCoordsX00 + int2(0, 0), CornerLinearDepths.x, bPrevious);
    const float3 PositionX10 = RecoverScreenProbePosition(TileCoordsX00 + int2(1, 0), CornerLinearDepths.y, bPrevious);
    const float3 PositionX01 = RecoverScreenProbePosition(TileCoordsX00 + int2(0, 1), CornerLinearDepths.z, bPrevious);
    const float3 PositionX11 = RecoverScreenProbePosition(TileCoordsX00 + int2(1, 1), CornerLinearDepths.w, bPrevious);
    float4 PlaneDistances;
    PlaneDistances.x = abs(dot(PixelPlane, float4(PositionX00, -1.0f)));
    PlaneDistances.y = abs(dot(PixelPlane, float4(PositionX10, -1.0f)));
    PlaneDistances.z = abs(dot(PixelPlane, float4(PositionX01, -1.0f)));
    PlaneDistances.w = abs(dot(PixelPlane, float4(PositionX11, -1.0f)));
    const float4 RelativeDepthDifference = PlaneDistances / LinearDepth;
    // Negative depths stand for invalid probes
    const float4 DepthWeights = select(CornerLinearDepths > 0.0f,
                                       exp2(-10000.0f * (RelativeDepthDifference * RelativeDepthDifference)),
                                       float4(0.0f));
    Weights *= DepthWeights;
#ifdef PROBE_NORMAL_WEIGTHS
    // Normal weights get rid of the impact of normal artifacts; the hole fixing
    // (FixupIndirectRadianceHoles) handles the pixels they reject.
    const float4 NormalWeights = float4(
        SSRC_ProbeNormalWeight(Normal, GetScreenProbeNormal(TileCoordsX00 + int2(0, 0), bPrevious), UB.ProbeNormalWeightFactor),
        SSRC_ProbeNormalWeight(Normal, GetScreenProbeNormal(TileCoordsX00 + int2(1, 0), bPrevious), UB.ProbeNormalWeightFactor),
        SSRC_ProbeNormalWeight(Normal, GetScreenProbeNormal(TileCoordsX00 + int2(0, 1), bPrevious), UB.ProbeNormalWeightFactor),
        SSRC_ProbeNormalWeight(Normal, GetScreenProbeNormal(TileCoordsX00 + int2(1, 1), bPrevious), UB.ProbeNormalWeightFactor));
    Weights *= NormalWeights;
#endif
}

// Steps 1 - 5 above: the four uniform corner probes, each replaced by the best adaptive probe of
// its tile when its own weight is <= 0.01.
public void CalculateSSRCSampleWeights(float2 ScreenPosition, float3 Position, float LinearDepth, float3 Normal,
                                       bool bScreenSpaceWeight, out SSRC_SampleData Sample, bool bPrevious = false)
{
    int2 TileCoordsX00;
    float4 Weights;
    CalculateSSRCSampleWeightsForUniformScreenProbes(ScreenPosition, Position, LinearDepth, Normal, bScreenSpaceWeight,
                                                     TileCoordsX00, Weights, bPrevious);
    Sample.Weights = Weights;
    Sample.Index[0] = TileCoordsX00 + int2(0, 0);
    Sample.Index[1] = TileCoordsX00 + int2(1, 0);
    Sample.Index[2] = TileCoordsX00 + int2(0, 1);
    Sample.Index[3] = TileCoordsX00 + int2(1, 1);

    // Weight the adaptive probes and search within the nearest tiles
    const float Epsilon = 0.01f;
    const float4 PixelPlane = float4(Normal, dot(Position, Normal));
    for (uint CornerIndex = 0u; CornerIndex < 4u; CornerIndex++)
    {
        if (Sample.Weights[CornerIndex] > Epsilon)
            continue;
        const int2 TileCoords = TileCoordsX00 + int2(int(CornerIndex % 2u), int(CornerIndex / 2u));
        const uint NumAdaptiveProbes =
            min(bPrevious ? g_RWPreviousTileAdaptiveProbeCountTexture[uint2(TileCoords)]
                          : g_RWTileAdaptiveProbeCountTexture[uint2(TileCoords)],
                kSSRCMaxAdaptiveProbesPerTile);
        for (uint AdaptiveProbeListIndex = 0u; AdaptiveProbeListIndex < NumAdaptiveProbes; AdaptiveProbeListIndex++)
        {
            const int AdaptiveProbeIndex1 = GetAdaptiveProbeIndex(TileCoords, int(AdaptiveProbeListIndex), bPrevious);
            // Range guard (see the header): keeps the header reads inside the probe map for an
            // entry read while SSRC_AllocateAdaptiveProbes is still writing the table.
            if (uint(AdaptiveProbeIndex1) >= UB.SSRC_MaxNumAdaptiveProbes)
                continue;
            const int ScreenProbeIndex1 = AdaptiveProbeIndex1 + int(UB.SSRC_NumUniformScreenProbes);
            const int2 ScreenProbeIndex =
                int2(ScreenProbeIndex1 % UB.TileDimensions.x, ScreenProbeIndex1 / UB.TileDimensions.x);

            const ProbeHeader Header = GetScreenProbeHeader(ScreenProbeIndex, bPrevious);
            const float2 ProbeScreenPosition = float2(Header.ScreenCoords) + 0.5f;
            const float ProbeLinearDepth = Header.LinearDepth;

            const float PlaneDistance = abs(dot(float4(Header.Position, -1.0f), PixelPlane));
            const float RelativeDepthDifference = PlaneDistance / ProbeLinearDepth;
            const float NewDepthWeight = exp2(-10000.0f * (RelativeDepthDifference * RelativeDepthDifference));

            float NewNormalWeight = 1.0f;
#ifdef PROBE_NORMAL_WEIGTHS
            NewNormalWeight = SSRC_ProbeNormalWeight(Normal, Header.Normal, UB.ProbeNormalWeightFactor);
#endif

            const float2 DistanceToScreenProbe = abs(ProbeScreenPosition - ScreenPosition);
            const float NewCornerWeight =
                1.0f - saturate(min(DistanceToScreenProbe.x, DistanceToScreenProbe.y) / float(TILE_SIZE));
            const float NewInterpolationWeight =
                NewNormalWeight * NewDepthWeight * (bScreenSpaceWeight ? NewCornerWeight : 1.0f);

            if (NewInterpolationWeight > Sample.Weights[CornerIndex])
            {
                Sample.Weights[CornerIndex] = NewInterpolationWeight;
                Sample.Index[CornerIndex] = ScreenProbeIndex;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Totals
// ---------------------------------------------------------------------------------------------

// Uniform + adaptive probes of this frame (the adaptive count is clamped to
// UB.SSRC_MaxNumAdaptiveProbes before any reader runs).
public int SSRC_GetTotalProbeCount()
{
    return int(UB.SSRC_NumUniformScreenProbes + gCounters[GI_COUNTER_ADAPTIVE_PROBE_COUNT]);
}

// Exclusive scan entry past the last probe = sum of all update ray counts.
public int SSRC_GetTotalUpdateRayCount()
{
    return int(g_RWProbeUpdateRayOffsetsBuffer[uint(SSRC_GetTotalProbeCount())]);
}
