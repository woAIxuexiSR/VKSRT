// GI debug kernels. GPU self-tests, read back and judged by gi_selftest.cpp:
//   GISelfTestSubgroup1D32   [numthreads(32, 1, 1)],  class W,       full subgroups
//   GISelfTestSubgroup1D256  [numthreads(256, 1, 1)], class Flat1D,  full subgroups
//   GISelfTestSubgroup1D64   [numthreads(64, 1, 1)],  class Flat1D,  full subgroups
//   GISelfTestSubgroup2D16   [numthreads(16, 16, 1)], class T x T
//   GISelfTestSubgroup2D8    [numthreads(8, 8, 1)],   class S x S
//   GIUniformEcho            [numthreads(1, 1, 1)],   class 1
//   GISelfTestHashKey        [numthreads(32, 1, 1)],  class W,       full subgroups (no wave ops)
//   GISelfTestQuant          [numthreads(32, 1, 1)],  class W,       full subgroups (no wave ops)
//   GISelfTestOcta           [numthreads(32, 1, 1)],  class W,       full subgroups (no wave ops)
// The pipelines come from GI_KERNEL_TABLE (gi_kernels.h), so they use exactly the creation
// parameters of the GI kernels of the same class: requiredSubgroupSize = 32 for all, full
// subgroups for W and Flat1D.
// Debug view kernels, recorded by GIDebugModule:
//   GIDebugVisualizeChannel  [numthreads(16, 16, 1)], class T x T: selected intermediate
//                            buffer (G-buffer, lighting, reflection), hash grid cell radiance,
//                            probe update ray radiance, light grid cascade test or diffuse mask
//                            -> debug
//   Debug_SSRC_VisualizeProbes  [numthreads(32, 1, 1)], class W, full subgroups (no wave ops):
//                            one marker pixel per screen probe -> debug
//   Debug_SSRC_PrepareVisualizeProbeUpdateRays  [numthreads(32, 1, 1)], class W, full subgroups
//                            (no wave ops): line vertices / colours of the update rays of the
//                            probe at UB.Debug_CursorPixelCoords and the arguments of the line
//                            draw (the draw itself: gi_debug_draw.slang)
// Stability monitor kernel, recorded by
// GIStabilityMonitor in every GI frame:
//   GIMeanLuminance          [numthreads(256, 1, 1)], class Flat1D, full subgroups: per 16 x 16
//                            tile sum of rgbAverage(radiance.rgb) -> mean_luminance_partial_sums

#include "gi_constants.h"

import gi_bindings;
import gi_common;      // GetCameraDescription, IsOutOfFilm, G-buffer getters, ZDepthToLinear, IsValid,
                       // RecoverWorldSpacePosition
import packing;        // unpackNormal, (un)packUnorm16x2
import gi_hashgrids;   // HashGrids_GetEntryKey, HashGrids_Find, HashGrids_GetFilteredRadiance,
                       // (Un)PackBucketSlotAndCellOffset, HashGrids_AccumulateSamplesToCell, ...
import gi_lightgrid;   // LightGrid_GetGridIndex (light_grid_cascade)
import gi_material;    // GIMaterial (diffuse_mask)
import material;       // MAT_LAMBERTIAN (diffuse_mask)
import octahedral;     // unitVectorToHemiOctahedron01A, hemiOctahedron01ToUnitVectorA,
                       // unitVectorToOctahedron01, octahedron01ToUnitVector
import gi_probes;      // GetScreenProbeHeader, FetchProbeUpdateRayResult, GetProbeOctahedronTexelCoords,
                       // (Un)PackProbeNormal, GetUniformScreenProbeScreenCoords, IsScreenProbeValid,
                       // GetAdaptiveProbeIndex, CalculateSSRCSampleWeights, GetScreenProbePosition
import math_utils;     // rgbAverage (GIMeanLuminance)
import onb;            // ONB, buildONB

// The [numthreads] literals below are the GI thread group shapes.
#if WAVE_SIZE != 32 || TILE_SIZE != 16 || SMALL_TILE_SIZE != 8
#error "gi_debug.slang: self-test thread group shapes assume WAVE_SIZE 32, TILE_SIZE 16, SMALL_TILE_SIZE 8"
#endif

// Self-tests: arg0 = first uint of this dispatch's region in g_SelfTestBuffer; arg1..arg3 unused
// except by GISelfTestHashKey / GISelfTestQuant / GISelfTestOcta (see there). GIDebugVisualizeChannel: arg0 =
// debug channel, arg1 = near HZB mip, arg2 = light grid cascade. GIMeanLuminance: arg0 = workgroups in X (ceil(W / 16)).
// Debug_SSRC_VisualizeProbes / Debug_SSRC_PrepareVisualizeProbeUpdateRays: no push constants.
[[vk::push_constant]]
GIPushConstants pc;

// ---------------------------------------------------------------------------------------------
// GISelfTestSubgroup*: one record of 2 uints per invocation,
//   g_SelfTestBuffer[arg0 + 2 * t + 0] = WaveGetLaneCount()
//   g_SelfTestBuffer[arg0 + 2 * t + 1] = WaveActiveCountBits(true)
// with t = SV_GroupID.x * threadsPerGroup + SV_GroupIndex. The host dispatches a 1D grid of
// workgroups (the workgroup shape is what is under test), pre-fills the region with a sentinel
// and checks that every invocation wrote its record. Both values are taken at the top of the
// entry, before any branch, so every invocation of the workgroup is active: for a full
// subgroup WaveActiveCountBits(true) is the subgroup size. The length check comes afterwards.
// Wave intrinsics: SubgroupSize (BASIC), subgroup ballot + bit count (BALLOT).
// ---------------------------------------------------------------------------------------------
void giSelfTestStoreSubgroupRecord(uint groupID, uint threadsPerGroup, uint groupIndex,
                                   uint laneCount, uint activeLanes)
{
    uint length = 0u;
    uint stride = 0u;
    g_SelfTestBuffer.GetDimensions(length, stride);
    const uint index = pc.arg0 + 2u * (groupID * threadsPerGroup + groupIndex);
    if (index + 1u < length)
    {
        g_SelfTestBuffer[index + 0u] = laneCount;
        g_SelfTestBuffer[index + 1u] = activeLanes;
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void GISelfTestSubgroup1D32(uint3 groupID : SV_GroupID, uint groupIndex : SV_GroupIndex)
{
    const uint laneCount = WaveGetLaneCount();
    const uint activeLanes = WaveActiveCountBits(true);
    giSelfTestStoreSubgroupRecord(groupID.x, 32u, groupIndex, laneCount, activeLanes);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void GISelfTestSubgroup1D256(uint3 groupID : SV_GroupID, uint groupIndex : SV_GroupIndex)
{
    const uint laneCount = WaveGetLaneCount();
    const uint activeLanes = WaveActiveCountBits(true);
    giSelfTestStoreSubgroupRecord(groupID.x, 256u, groupIndex, laneCount, activeLanes);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void GISelfTestSubgroup1D64(uint3 groupID : SV_GroupID, uint groupIndex : SV_GroupIndex)
{
    const uint laneCount = WaveGetLaneCount();
    const uint activeLanes = WaveActiveCountBits(true);
    giSelfTestStoreSubgroupRecord(groupID.x, 64u, groupIndex, laneCount, activeLanes);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void GISelfTestSubgroup2D16(uint3 groupID : SV_GroupID, uint groupIndex : SV_GroupIndex)
{
    const uint laneCount = WaveGetLaneCount();
    const uint activeLanes = WaveActiveCountBits(true);
    giSelfTestStoreSubgroupRecord(groupID.x, 256u, groupIndex, laneCount, activeLanes);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void GISelfTestSubgroup2D8(uint3 groupID : SV_GroupID, uint groupIndex : SV_GroupIndex)
{
    const uint laneCount = WaveGetLaneCount();
    const uint activeLanes = WaveActiveCountBits(true);
    giSelfTestStoreSubgroupRecord(groupID.x, 64u, groupIndex, laneCount, activeLanes);
}

// ---------------------------------------------------------------------------------------------
// GIUniformEcho (checks the C++ / Slang uniform block layout at init): copies the raw bits
// of key UB fields to g_SelfTestBuffer[arg0 + k], k in [0, GI_SELFTEST_ECHO_WORD_COUNT), in this
// order (kGIUniformEchoFields in gi_selftest.cpp lists the same fields with their C++ offsets):
//    0- 2  MainCamera.Position.xyz           (offset    256)
//    3- 5  PreviousMainCamera.Position.xyz   (offset    672)
//    6     LightGrid_GridSize                (offset   1056)
//    7     HashGrids_CellSize                (offset   1216)
//    8-10  SkyRadiance.xyz                   (offset   1360)
//   11     NumLights                         (offset   1372)
//   12-15  HashGrids_MaxSamplesPerCellPerFrame, Padding8, Padding9, Padding10
//          (the last row, offsets 1392-1404; Padding10 is the last word of the block)
// asuint only reinterprets, so the words are the bits the std140 load returned.
// ---------------------------------------------------------------------------------------------
#if GI_SELFTEST_ECHO_WORD_COUNT != 16
#error "GIUniformEcho writes 16 words; update it together with kGIUniformEchoFields"
#endif

[shader("compute")]
[numthreads(1, 1, 1)]
void GIUniformEcho()
{
    uint length = 0u;
    uint stride = 0u;
    g_SelfTestBuffer.GetDimensions(length, stride);
    const uint base = pc.arg0;
    if (base >= length || length - base < GI_SELFTEST_ECHO_WORD_COUNT)
        return;

    const uint3 mainPosition = asuint(UB.MainCamera.Position);
    const uint3 previousPosition = asuint(UB.PreviousMainCamera.Position);
    const uint3 skyRadiance = asuint(UB.SkyRadiance);

    g_SelfTestBuffer[base + 0u] = mainPosition.x;
    g_SelfTestBuffer[base + 1u] = mainPosition.y;
    g_SelfTestBuffer[base + 2u] = mainPosition.z;
    g_SelfTestBuffer[base + 3u] = previousPosition.x;
    g_SelfTestBuffer[base + 4u] = previousPosition.y;
    g_SelfTestBuffer[base + 5u] = previousPosition.z;
    g_SelfTestBuffer[base + 6u] = asuint(UB.LightGrid_GridSize);
    g_SelfTestBuffer[base + 7u] = asuint(UB.HashGrids_CellSize);
    g_SelfTestBuffer[base + 8u] = skyRadiance.x;
    g_SelfTestBuffer[base + 9u] = skyRadiance.y;
    g_SelfTestBuffer[base + 10u] = skyRadiance.z;
    g_SelfTestBuffer[base + 11u] = UB.NumLights;
    g_SelfTestBuffer[base + 12u] = UB.HashGrids_MaxSamplesPerCellPerFrame;
    g_SelfTestBuffer[base + 13u] = UB.Padding8;
    g_SelfTestBuffer[base + 14u] = UB.Padding9;
    g_SelfTestBuffer[base + 15u] = UB.Padding10;
}

// ---------------------------------------------------------------------------------------------
// GISelfTestHashKey: hash grid entry keys and the packed bucket slot +
// cell offset, through the functions the GI kernels call. Push constants: arg0 = first uint of
// the input cases, arg1 = case count n, arg2 = offset of the outputs relative to arg0.
// Thread t < n reads case t, GI_SELFTEST_HASHKEY_INPUT_UINTS uints at arg0 + 8 t:
//   0-2  WorldPosition.xyz (float bits)
//   3-5  ViewDirection.xyz (float bits)
//   6    TraveledDistance (float bits)
//   7    BucketSlotIndex (< 2^26, or INVALID_U32)
// and writes GI_SELFTEST_HASHKEY_OUTPUT_UINTS uints at arg0 + arg2 + 7 t:
//   0    Key.BucketHash         Key = HashGrids_GetEntryKey(WorldPosition, ViewDirection,
//   1-2  Key.CellOffset.xy            TraveledDistance), UB.HashGrids_Center / InvCascadeRadius / CellSize
//   3    Packed = PackBucketSlotAndCellOffset(BucketSlotIndex, Key.CellOffset)
//   4    BucketSlotIndex of UnpackBucketSlotAndCellOffset(Packed)
//   5-6  CellOffset.xy of UnpackBucketSlotAndCellOffset(Packed)
// No wave ops.
// ---------------------------------------------------------------------------------------------
#if GI_SELFTEST_HASHKEY_INPUT_UINTS != 8 || GI_SELFTEST_HASHKEY_OUTPUT_UINTS != 7
#error "GISelfTestHashKey reads 8 and writes 7 uints per case; update it together with gi_selftest.cpp"
#endif

[shader("compute")]
[numthreads(32, 1, 1)]
void GISelfTestHashKey(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint length = 0u;
    uint stride = 0u;
    g_SelfTestBuffer.GetDimensions(length, stride);
    const uint t = dispatchThreadID.x;
    if (t >= pc.arg1)
        return;
    const uint inBase = pc.arg0 + GI_SELFTEST_HASHKEY_INPUT_UINTS * t;
    const uint outBase = pc.arg0 + pc.arg2 + GI_SELFTEST_HASHKEY_OUTPUT_UINTS * t;
    if (inBase + GI_SELFTEST_HASHKEY_INPUT_UINTS > length || outBase + GI_SELFTEST_HASHKEY_OUTPUT_UINTS > length)
        return;

    const float3 worldPosition = asfloat(uint3(g_SelfTestBuffer[inBase + 0u], g_SelfTestBuffer[inBase + 1u],
                                               g_SelfTestBuffer[inBase + 2u]));
    const float3 viewDirection = asfloat(uint3(g_SelfTestBuffer[inBase + 3u], g_SelfTestBuffer[inBase + 4u],
                                               g_SelfTestBuffer[inBase + 5u]));
    const float traveledDistance = asfloat(g_SelfTestBuffer[inBase + 6u]);
    const uint bucketSlotIndex = g_SelfTestBuffer[inBase + 7u];

    const HashGridsKey key = HashGrids_GetEntryKey(worldPosition, viewDirection, traveledDistance);
    const uint packed = PackBucketSlotAndCellOffset(bucketSlotIndex, key.CellOffset);
    uint unpackedSlot = 0u;
    uint2 unpackedOffset = uint2(0u, 0u);
    UnpackBucketSlotAndCellOffset(packed, unpackedSlot, unpackedOffset);

    g_SelfTestBuffer[outBase + 0u] = key.BucketHash;
    g_SelfTestBuffer[outBase + 1u] = key.CellOffset.x;
    g_SelfTestBuffer[outBase + 2u] = key.CellOffset.y;
    g_SelfTestBuffer[outBase + 3u] = packed;
    g_SelfTestBuffer[outBase + 4u] = unpackedSlot;
    g_SelfTestBuffer[outBase + 5u] = unpackedOffset.x;
    g_SelfTestBuffer[outBase + 6u] = unpackedOffset.y;
}

// ---------------------------------------------------------------------------------------------
// GISelfTestQuant: fixed-point radiance accumulation into
// g_HashGrids_UpdateCellValueXBuffer with the functions the GI kernels call, clamp
// UB.II_SecondaryVertexRadianceClamping and limit UB.HashGrids_MaxSamplesPerCellPerFrame.
// gi_selftest.cpp zero-fills the compact cells it uses (and saves / restores them).
// arg3 = 0, accumulate: arg0 = first uint of the sample records, arg1 = record count S,
//   arg2 = sample count N. Record r is GI_SELFTEST_QUANT_RECORD_UINTS uints at arg0 + 4 r:
//   radiance.xyz (float bits, any value) and the compact cell index. Thread t < N adds record
//   t % S with HashGrids_AccumulateSamplesToCell; thread t < S also writes
//   HashGrids_QuantilizeRadiance(record t) to arg0 + 4 S + 3 t (GI_SELFTEST_QUANT_QUANTIZED_UINTS).
// arg3 = 1, recover (after a CC): arg0 = first output uint, arg1 = cell count K. Thread t < K
//   writes the float bits of HashGrids_GetUpdateCellRadiance(t) to arg0 + 4 t
//   (GI_SELFTEST_QUANT_CELL_UINTS).
// Atomics on uint buffers only; no wave ops.
// ---------------------------------------------------------------------------------------------
#if GI_SELFTEST_QUANT_RECORD_UINTS != 4 || GI_SELFTEST_QUANT_QUANTIZED_UINTS != 3 || GI_SELFTEST_QUANT_CELL_UINTS != 4
#error "GISelfTestQuant record layout changed; update it together with gi_selftest.cpp"
#endif

[shader("compute")]
[numthreads(32, 1, 1)]
void GISelfTestQuant(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint length = 0u;
    uint stride = 0u;
    g_SelfTestBuffer.GetDimensions(length, stride);
    uint cellWords = 0u;
    g_HashGrids_UpdateCellValueXBuffer.GetDimensions(cellWords, stride);
    const uint t = dispatchThreadID.x;

    if (pc.arg3 == 0u)
    {
        const uint recordCount = pc.arg1;
        if (t >= pc.arg2 || recordCount == 0u)
            return;
        const uint r = t % recordCount;
        const uint recordBase = pc.arg0 + GI_SELFTEST_QUANT_RECORD_UINTS * r;
        if (recordBase + GI_SELFTEST_QUANT_RECORD_UINTS > length)
            return;
        const float3 radiance = asfloat(uint3(g_SelfTestBuffer[recordBase + 0u], g_SelfTestBuffer[recordBase + 1u],
                                              g_SelfTestBuffer[recordBase + 2u]));
        const uint compactCellIndex = g_SelfTestBuffer[recordBase + 3u];
        if (compactCellIndex < cellWords / GI_SELFTEST_QUANT_CELL_UINTS)
            HashGrids_AccumulateSamplesToCell(compactCellIndex, radiance);

        if (t < recordCount)
        {
            const uint3 quantized = HashGrids_QuantilizeRadiance(radiance, UB.II_SecondaryVertexRadianceClamping);
            const uint outBase = pc.arg0 + GI_SELFTEST_QUANT_RECORD_UINTS * recordCount +
                                 GI_SELFTEST_QUANT_QUANTIZED_UINTS * t;
            if (outBase + GI_SELFTEST_QUANT_QUANTIZED_UINTS <= length)
            {
                g_SelfTestBuffer[outBase + 0u] = quantized.x;
                g_SelfTestBuffer[outBase + 1u] = quantized.y;
                g_SelfTestBuffer[outBase + 2u] = quantized.z;
            }
        }
    }
    else
    {
        if (t >= pc.arg1 || t >= cellWords / GI_SELFTEST_QUANT_CELL_UINTS)
            return;
        const uint outBase = pc.arg0 + GI_SELFTEST_QUANT_CELL_UINTS * t;
        if (outBase + GI_SELFTEST_QUANT_CELL_UINTS > length)
            return;
        const uint4 recovered = asuint(HashGrids_GetUpdateCellRadiance(t));
        g_SelfTestBuffer[outBase + 0u] = recovered.x;
        g_SelfTestBuffer[outBase + 1u] = recovered.y;
        g_SelfTestBuffer[outBase + 2u] = recovered.z;
        g_SelfTestBuffer[outBase + 3u] = recovered.w;
    }
}

// ---------------------------------------------------------------------------------------------
// GISelfTestOcta: the octahedral mappings through the functions the GI
// kernels call, on the expressions they use. Push constants: arg0 = first uint of the input
// cases, arg1 = case count n, arg2 = offset of the outputs relative to arg0, arg3 = mode.
// arg3 = 0, direction cases: thread t < n reads a unit direction D (float3 bits) at arg0 + 3 t
//   and writes GI_SELFTEST_OCTA_DIRECTION_OUTPUT_UINTS uints at arg0 + arg2 + 23 t:
//    0- 1  UV = unitVectorToHemiOctahedron01A(D)                 (probe-local direction -> uv)
//    2- 3  Texel = GetProbeOctahedronTexelCoords(UV)             (SSRC_UpdateProbes, int bits)
//    4- 6  hemiOctahedron01ToUnitVectorA(UV)                     (continuous round trip)
//    7- 9  hemiOctahedron01ToUnitVectorA((Texel + 0.5) / 8)      (texel centre, SSRC_FilterProbes)
//   10-11  Oct = unitVectorToOctahedron01(D)                     (full sphere)
//   12-14  octahedron01ToUnitVector(Oct)
//   15     Packed = packUnorm16x2(Oct)                           (WriteRayToTrace)
//   16-18  octahedron01ToUnitVector(unpackUnorm16x2(Packed))     (FetchRayToTrace)
//   19     PackProbeNormal(D)                                    (probe normal texture)
//   20-22  UnpackProbeNormal(PackProbeNormal(D))
//   The host judges the hemisphere outputs (0-9) only for D.z >= 0, the probes' domain.
// arg3 = 1, texel cases: thread t < n reads Texel (uint2, in [0, 8)^2) and TexelUV (float2 bits,
//   the position inside the texel, [0, 1)^2) at arg0 + 4 t and writes
//   GI_SELFTEST_OCTA_TEXEL_OUTPUT_UINTS uints at arg0 + arg2 + 7 t:
//    0- 2  Direction = hemiOctahedron01ToUnitVectorA((TexelUV + Texel) * (1 / 8))
//                                                                (SSRC_SampleProbeUpdateRays)
//    3- 4  UV = unitVectorToHemiOctahedron01A(Direction)
//    5- 6  GetProbeOctahedronTexelCoords(UV)                     (int bits)
// No wave ops.
// ---------------------------------------------------------------------------------------------
#if GI_SELFTEST_OCTA_DIRECTION_INPUT_UINTS != 3 || GI_SELFTEST_OCTA_DIRECTION_OUTPUT_UINTS != 23 || \
    GI_SELFTEST_OCTA_TEXEL_INPUT_UINTS != 4 || GI_SELFTEST_OCTA_TEXEL_OUTPUT_UINTS != 7
#error "GISelfTestOcta record layout changed; update it together with gi_selftest.cpp"
#endif

void giSelfTestStoreFloat2(uint Base, float2 V)
{
    g_SelfTestBuffer[Base + 0u] = asuint(V.x);
    g_SelfTestBuffer[Base + 1u] = asuint(V.y);
}

void giSelfTestStoreFloat3(uint Base, float3 V)
{
    g_SelfTestBuffer[Base + 0u] = asuint(V.x);
    g_SelfTestBuffer[Base + 1u] = asuint(V.y);
    g_SelfTestBuffer[Base + 2u] = asuint(V.z);
}

void giSelfTestStoreInt2(uint Base, int2 V)
{
    g_SelfTestBuffer[Base + 0u] = asuint(V.x);
    g_SelfTestBuffer[Base + 1u] = asuint(V.y);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void GISelfTestOcta(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint length = 0u;
    uint stride = 0u;
    g_SelfTestBuffer.GetDimensions(length, stride);
    const uint t = dispatchThreadID.x;
    if (t >= pc.arg1)
        return;

    if (pc.arg3 == 0u)
    {
        const uint inBase = pc.arg0 + GI_SELFTEST_OCTA_DIRECTION_INPUT_UINTS * t;
        const uint outBase = pc.arg0 + pc.arg2 + GI_SELFTEST_OCTA_DIRECTION_OUTPUT_UINTS * t;
        if (inBase + GI_SELFTEST_OCTA_DIRECTION_INPUT_UINTS > length ||
            outBase + GI_SELFTEST_OCTA_DIRECTION_OUTPUT_UINTS > length)
            return;
        const float3 D = asfloat(uint3(g_SelfTestBuffer[inBase + 0u], g_SelfTestBuffer[inBase + 1u],
                                       g_SelfTestBuffer[inBase + 2u]));

        // Screen probe texels (area preserving hemisphere mapping).
        const float2 UV = unitVectorToHemiOctahedron01A(D);
        const int2 Texel = GetProbeOctahedronTexelCoords(UV);
        const float3 HemiDecoded = hemiOctahedron01ToUnitVectorA(UV);
        const float2 TexelCentreUV = (float2(Texel) + 0.5f) / float(SSRC_PROBE_TEXTURE_SIZE);
        const float3 TexelCentre = hemiOctahedron01ToUnitVectorA(TexelCentreUV);
        // Full sphere: ray directions and probe normals (unorm16 x 2).
        const float2 Oct = unitVectorToOctahedron01(D);
        const float3 OctDecoded = octahedron01ToUnitVector(Oct);
        const uint Packed = packUnorm16x2(Oct);
        const float3 PackedDecoded = octahedron01ToUnitVector(unpackUnorm16x2(Packed));
        const uint ProbeNormal = PackProbeNormal(D);
        const float3 ProbeNormalDecoded = UnpackProbeNormal(ProbeNormal);

        giSelfTestStoreFloat2(outBase + 0u, UV);
        giSelfTestStoreInt2(outBase + 2u, Texel);
        giSelfTestStoreFloat3(outBase + 4u, HemiDecoded);
        giSelfTestStoreFloat3(outBase + 7u, TexelCentre);
        giSelfTestStoreFloat2(outBase + 10u, Oct);
        giSelfTestStoreFloat3(outBase + 12u, OctDecoded);
        g_SelfTestBuffer[outBase + 15u] = Packed;
        giSelfTestStoreFloat3(outBase + 16u, PackedDecoded);
        g_SelfTestBuffer[outBase + 19u] = ProbeNormal;
        giSelfTestStoreFloat3(outBase + 20u, ProbeNormalDecoded);
    }
    else
    {
        const uint inBase = pc.arg0 + GI_SELFTEST_OCTA_TEXEL_INPUT_UINTS * t;
        const uint outBase = pc.arg0 + pc.arg2 + GI_SELFTEST_OCTA_TEXEL_OUTPUT_UINTS * t;
        if (inBase + GI_SELFTEST_OCTA_TEXEL_INPUT_UINTS > length ||
            outBase + GI_SELFTEST_OCTA_TEXEL_OUTPUT_UINTS > length)
            return;
        const int2 TexelCoords = int2(int(g_SelfTestBuffer[inBase + 0u]), int(g_SelfTestBuffer[inBase + 1u]));
        const float2 TexelUV = asfloat(uint2(g_SelfTestBuffer[inBase + 2u], g_SelfTestBuffer[inBase + 3u]));

        // Same expression as SSRC_SampleProbeUpdateRays.
        const float2 OctahedronUV = (TexelUV + float2(TexelCoords)) * (1.0f / float(SSRC_PROBE_TEXTURE_SIZE));
        const float3 Direction = hemiOctahedron01ToUnitVectorA(OctahedronUV);
        const float2 UV = unitVectorToHemiOctahedron01A(Direction);
        const int2 Texel = GetProbeOctahedronTexelCoords(UV);

        giSelfTestStoreFloat3(outBase + 0u, Direction);
        giSelfTestStoreFloat2(outBase + 3u, UV);
        giSelfTestStoreInt2(outBase + 5u, Texel);
    }
}

// ---------------------------------------------------------------------------------------------
// Debug channel numbers: GI_DEBUG_CHANNEL_LIST (gi_constants.h), the same list the C++
// GIDebugChannel enum (gi_config.h) is expanded from, so both number the channels 0, 1, 2, ...
// in list order. Slang enums do not convert to integers implicitly; the uint constants below are
// what the kernel compares with.
// ---------------------------------------------------------------------------------------------
#define GI_X(id, name) id,
enum GIDebugChannelId : uint
{
    GI_DEBUG_CHANNEL_LIST(GI_X)
    ENUM_COUNT
};
#undef GI_X

#define GI_X(id, name) static const uint GI_DEBUG_CHANNEL_##id = uint(GIDebugChannelId.id);
GI_DEBUG_CHANNEL_LIST(GI_X)
#undef GI_X

// ---------------------------------------------------------------------------------------------
// GIDebugVisualizeChannel
// ---------------------------------------------------------------------------------------------
// One thread per pixel writes float4(colour, 1) of the channel in arg0 into `debug` (every
// on-film pixel); `debug` is then the pass output and tonemap maps it like any HDR frame;
// `radiance` keeps the composed image. The kernel runs after GIDenoiseStage, so it shows this
// frame's final contents of each buffer. Channels (empty pixels: what GBufferPrimaryRays writes
// on a miss, see gi_gbuffer.slang):
//   world_position     G_world_position.xyz, raw world coordinates (0 on empty pixels)
//   normal             G_normal[cur].xyz as stored, N * 0.5 + 0.5
//   depth              G_depth.r (linear view depth) * kDebugDepthScale (0 on empty pixels)
//   zdepth             G_zdepth[cur] converted back to linear depth (ZDepthToLinear) *
//                      kDebugDepthScale, 0 where z > 1 (ZDEPTH_INF, empty); matches "depth" when
//                      the projection is consistent
//   albedo             G_albedo_alpha.rgb, Albedo + F0
//   alpha              G_albedo_alpha.a
//   roughness          G_material.r, perceptual roughness
//   metallic           G_material.g
//   emission           G_emission_alpha.rgb (HDR)
//   filtered_depth     G_filtered_depth[cur] * kDebugDepthScale
//   near_hzb           near_HZB mip arg1 (clamped by the host), texel pixel >> (arg1 + 1) (mip 0
//                      is half resolution: GenerateNearHZB reduces 2 x 2 pixels of G_zdepth),
//                      linearised and scaled like "zdepth"; a texel shows the nearest surface of
//                      the pixels it covers
//   direct_illumination           direct_illumination[cur].rgb (HDR): GIDirectStage's result
//                      after GIDenoiseStage copied the temporally denoised value into it
//   filtered_direct_illumination  filtered_direct_illumination.rgb (HDR): the temporal
//                      denoiser's output (the spatial filter's round 0 intermediate while
//                      GIDenoiseStage is off)
//   hash_grid_cells    hash grid cache radiance at the pixel's surface point
//                      (giDebugHashGridCells): HashGrids_GetFilteredRadiance of the cell, i.e.
//                      what SSRC_ResolveProbeUpdateRayRadianceFromCells hands a probe update ray
//                      that hits there (the finest mip with at least HashGrids_TargetSampleCount
//                      samples, else mip 3), so blocks are cells of that mip. Magenta
//                      (kDebugNoCellColor): no tile holds the point for any searched view
//                      direction; black on empty pixels
//   probe_update_ray_radiance     this frame's probe update ray results
//                      (giDebugProbeUpdateRayRadiance): every 16 x 16 screen tile shows its
//                      uniform probe's rays on the 8 x 8 hemi-octahedral probe texel grid (2 x 2
//                      pixels per texel, texel (0, 0) at the tile's top-left), each texel the
//                      InvPdf-weighted mean radiance of the rays that fall into it, mapped and
//                      filtered as SSRC_UpdateProbes will: a preview of probe_color[cur]. Dark
//                      blue (kDebugEmptyTexelColor): no valid ray in the texel; black: invalid
//                      probe (no surface at the probe pixel) or no update rays this frame
//                      (GIProbeStage off)
//   indirect_illumination         indirect_illumination[cur].rgb (HDR): the diffuse indirect
//                      irradiance (no albedo) that SSRC_Integrate interpolated from the probes,
//                      holes (no probe with a usable weight) filled from their neighbours by
//                      FixupIndirectRadianceHoles, temporally denoised by
//                      TemporalDenoiseLighting (copied back by GIDenoiseStage); black on holes
//                      the 3 fix-up rounds did not reach and without history, and on empty
//                      pixels
//   reflection         reflection[cur].rgb (HDR): the fine reflection after
//                      TemporalDenoiseReflection, i.e. the incoming radiance along the
//                      reflection rays, spatially filtered and temporally accumulated, without
//                      the BSDF (FinalComposition applies the split-sum specular albedo). Black
//                      on pixels without a specular lobe (Lambertian, emissive) or rougher than
//                      reflection_max_roughness, and on empty pixels
//   fallback_reflection  fallback_reflection[cur].rgb (HDR): the screen probe fallback of
//                      SSRC_Integrate, temporally denoised by TemporalDenoiseReflection, without
//                      the BSDF and without the DirectIllumination / PI that FinalComposition
//                      adds to it
//   light_grid_cascade (giDebugLightGridCascade): 1 where the pixel's surface point lies inside
//                      light grid cascade arg2 (debug_light_grid_cascade), 0 elsewhere
//   diffuse_mask       GI_DEBUG_DIFFUSE_MASK_VALUE (1000) on visible pixels (G_depth > 0) whose
//                      G-buffer material decodes as MAT_LAMBERTIAN (FetchMaterial: no emission
//                      and metallic < 0.5, i.e. the pixels with a diffuse lobe; metal, glass and
//                      emitters are excluded), 0 elsewhere. tonemap maps it to exactly 1.0 / 0.0
//                      (255 / 0 in the PNG) at any exposure >= 0.00725
// The probe overlays are separate kernels (debug_visualize_probes /
// debug_visualize_probe_update_rays, below).
// The two reflection channels show the textures' last contents while GIReflectionStage is not
// recorded (stage_reflection_enabled or reflection_enabled false; fallback_reflection is then
// SSRC_Integrate's undenoised value). The debug view never reaches radiance: copying `debug`
// over `radiance` would feed it into the next frame's screen history and make "reflection"
// converge to a darkened feedback image.
// Unknown channel numbers (never sent by the host) write black.
// Every channel reads its texel with Load at the pixel.

// Display scale of linear depths.
static const float kDebugDepthScale = 0.2f;

// D3D z (G_zdepth, near_HZB) -> linear view depth for display; 0 for empty pixels (ZDEPTH_INF,
// any z > 1) and for NaN.
float giDebugLinearDepthFromZ(CameraDescription C, float ZDepth)
{
    if (!(ZDepth <= 1.0f))
        return 0.0f;
    return ZDepthToLinear(C, ZDepth);
}

// ---------------------------------------------------------------------------------------------
// light_grid_cascade
// ---------------------------------------------------------------------------------------------
// Computed here rather than in SampleLightRays so that `debug` has one writer and every pixel
// is written. Origin is the surface point SampleLightRays reconstructs (G_filtered_depth[cur]
// at the pixel centre), tested against this frame's jittered cascade bounds. Pixels without a
// surface, or outside every cascade (LightGrid_GetGridIndex invalid), are 0. Level is clamped
// like LightGrid_GetGridBounds does for the uniform array access (the host already keeps it
// below UB.LightGrid_NumGridCascades).
float giDebugLightGridCascade(CameraDescription C, uint2 Pixel, uint Level)
{
    const float LinearDepth = GetFilteredDepthTexture(C).Load(int3(int2(Pixel), 0));
    if (LinearDepth == 0.0f)
        return 0.0f;
    const float3 Origin = RecoverWorldSpacePosition(C, float2(Pixel) + 0.5f, LinearDepth);
    const uint4 GridIndex = LightGrid_GetGridIndex(Origin);
    if (IsInvalid(GridIndex.w))
        return 0.0f;
    const uint CascadeLevel = min(Level, uint(LIGHT_GRID_MAX_NUM_CASCADES - 1));
    const bool bInGrid = all(UB.LightGrid_GridCascadeMin[CascadeLevel].xyz <= Origin) &&
                         all(Origin < UB.LightGrid_GridCascadeMax[CascadeLevel].xyz);
    return bInGrid ? 1.0f : 0.0f;
}

// ---------------------------------------------------------------------------------------------
// diffuse_mask
// ---------------------------------------------------------------------------------------------
// Visible pixels with a diffuse lobe. FetchMaterial reconstructs Bsdf.type from the G-buffer
// (giDecodeGBufferMaterial): MAT_EMISSIVE when the emission is > 0, MAT_METAL when metallic >= 0.5
// (G_material.g is 1 for both MAT_METAL and MAT_DIELECTRIC, whose colour is F0), otherwise
// MAT_LAMBERTIAN. So the mask is "Lambertian": not metal, not glass, not emissive. A Lambertian
// surface with black albedo is still inside.
static const float kDebugDiffuseMaskValue = float(GI_DEBUG_DIFFUSE_MASK_VALUE);

float giDebugDiffuseMask(CameraDescription C, uint2 Pixel)
{
    if (!(GetDepthTexture(C).Load(int3(int2(Pixel), 0)).r > 0.0f))
        return 0.0f; // no surface (G_depth is 0 on empty pixels)
    const GIMaterial M = FetchMaterial(C, Pixel);
    return M.Bsdf.type == MAT_LAMBERTIAN ? kDebugDiffuseMaskValue : 0.0f;
}

// ---------------------------------------------------------------------------------------------
// hash_grid_cells
// ---------------------------------------------------------------------------------------------
// A tile is keyed by its position, its cell size level, bWithinTile (traveled distance < tile
// size) and the quantized view direction of the ray that allocated it (HashGrids_ComputeEntryKey:
// q = floor(0.5 + 4 * (v * 0.5 + 0.5)) per component, 5 bins); the cell inside the tile also
// depends on the dominant axis of that direction. A probe update ray hitting the pixel's surface
// could have come from any direction of its hemisphere, and the camera direction rarely matches
// one of them (no probe lies between the camera and the surface), so the lookup searches every
// feasible bin:
//   - bins: the 74 q in [0, 4]^3 that some unit vector quantizes to (squared component ranges
//     per bin, giDebugBinMinSq / giDebugBinMaxSq), each represented by V = (q - 2) / 2, whose
//     components -1, -0.5, 0, 0.5, 1 quantize back to q exactly. Bins with
//     dot(normalize(V), N) <= kDebugMinBinAlignment (pointing into the surface) are skipped.
//   - dominant axis: unique unless the largest |V| components tie (two or three of them are
//     0.5); then the tied axis with the largest |N| component is scaled to 0.6 (same bin), so
//     that its cells are blocks on the surface when that axis is the surface's.
//   - traveled distance: bWithinTile false first (FLT_MAX), then true (0).
// The position is offset like the hit positions of SSRC_SampleLightRays
// (P + N * II_SecondaryVertexNormalOffset,
// N facing the camera). Of the keys found in the bucket table with a valid tile, the one whose
// bin is best aligned with N wins (the first one on ties); its cell's filtered radiance is
// shown. Every pixel of a planar surface inside one 3D tile region tests the same keys, so the
// whole region uses one bin and its cells appear as blocks. Up to 2 lookups per searched bin;
// a bin is only looked up if it could beat the current best.
// The camera view direction alone finds no tile for most surface pixels, and averaging every
// found bin mixes surfaces (bins with another dominant axis project the other surfaces of the
// tile onto the same cells), hence the best-aligned bin.
static const float3 kDebugNoCellColor = float3(1.0f, 0.0f, 1.0f);
static const float kDebugMinBinAlignment = -0.5f;
static const float kDebugFarTraveledDistance = 3.402823466e38f; // FLT_MAX: never within a tile

// Range of v^2 for the view direction component v of bin q: q 0 / 4: |v| in [0.75, 1],
// q 1 / 3: [0.25, 0.75), q 2: [0, 0.25).
float giDebugBinMinSq(uint q)
{
    return q == 2u ? 0.0f : ((q == 1u || q == 3u) ? 0.0625f : 0.5625f);
}

float giDebugBinMaxSq(uint q)
{
    return q == 2u ? 0.0625f : ((q == 1u || q == 3u) ? 0.5625f : 1.0f);
}

// Filtered radiance of the cell holding Position for this key, if the bucket table maps the key
// to a valid tile (the same checks as SSRC_ResolveProbeUpdateRayRadianceFromCells: the slot
// exists and its tile index is valid and in range; a slot whose allocation failed holds
// INVALID_U32).
bool giDebugFindCellRadiance(float3 Position, float3 ViewDirection, float TraveledDistance, out float3 Radiance)
{
    Radiance = float3(0.0f);
    const HashGridsKey Key = HashGrids_GetEntryKey(Position, ViewDirection, TraveledDistance);
    const uint BucketSlotIndex = HashGrids_Find(Key.BucketHash);
    if (!IsValid(BucketSlotIndex))
        return false;
    const uint TileIndex = g_HashGrids_BucketTileIndexBuffer[BucketSlotIndex];
    if (!IsValid(TileIndex) || TileIndex >= UB.HashGrids_MaxNumTiles)
        return false;
    Radiance = HashGrids_GetFilteredRadiance(HashGrids_GetCellIndex(TileIndex, Key.CellOffset)).xyz;
    return true;
}

// WorldPosition / Normal: G-buffer surface point and unit normal facing the camera.
float3 giDebugHashGridCells(float3 WorldPosition, float3 Normal)
{
    const float3 Position = WorldPosition + Normal * UB.II_SecondaryVertexNormalOffset;
    const float3 AbsNormal = abs(Normal);
    float BestAlignment = kDebugMinBinAlignment;
    float3 Result = kDebugNoCellColor;
    for (uint BinIndex = 0u; BinIndex < 125u; BinIndex++)
    {
        const uint3 Q = uint3(BinIndex % 5u, (BinIndex / 5u) % 5u, BinIndex / 25u);
        const float MinSq = giDebugBinMinSq(Q.x) + giDebugBinMinSq(Q.y) + giDebugBinMinSq(Q.z);
        const float MaxSq = giDebugBinMaxSq(Q.x) + giDebugBinMaxSq(Q.y) + giDebugBinMaxSq(Q.z);
        if (MinSq > 1.0f || MaxSq < 1.0f)
            continue; // no unit vector quantizes to Q
        float3 V = (float3(Q) - 2.0f) * 0.5f;
        const float Alignment = dot(normalize(V), Normal);
        if (Alignment <= BestAlignment)
            continue; // cannot beat the best key found so far (or points into the surface)

        // Dominant axis on ties: the tied axis closest to the normal.
        const float3 AbsV = abs(V);
        const float MaxComponent = max(AbsV.x, max(AbsV.y, AbsV.z));
        uint NumTied = 0u;
        int Axis = 0;
        float AxisWeight = -1.0f;
        [ForceUnroll]
        for (int i = 0; i < 3; i++)
        {
            if (AbsV[i] == MaxComponent)
            {
                NumTied++;
                if (AbsNormal[i] > AxisWeight)
                {
                    AxisWeight = AbsNormal[i];
                    Axis = i;
                }
            }
        }
        if (NumTied > 1u)
            V[Axis] *= 1.2f; // 0.5 -> 0.6, -0.5 -> -0.6: same bin, now the unique largest

        float3 Radiance;
        if (giDebugFindCellRadiance(Position, V, kDebugFarTraveledDistance, Radiance) ||
            giDebugFindCellRadiance(Position, V, 0.0f, Radiance))
        {
            BestAlignment = Alignment;
            Result = Radiance;
        }
    }
    return Result;
}

// ---------------------------------------------------------------------------------------------
// probe_update_ray_radiance
// ---------------------------------------------------------------------------------------------
// Pixel -> uniform probe of its 16 x 16 tile (probe index = pixel / 16, linear index
// x + y * TileDimensions.x, as SSRC_SampleProbeUpdateRays numbers them) -> probe texel
// (pixel % 16) / 2. The probe's rays are probe_update_ray_offsets[p] + [0, counts[p]), limited
// to PROBE_ALL_UPDATE_RAY_COUNT (rays past the update ray cap were not written). A ray counts
// if InvPdf > 0 and dot(direction, probe normal) > 0 (the SSRC_UpdateProbes test); its
// texel is clamp(int(unitVectorToHemiOctahedron01A(local direction) * 8), 0, 7)
// (GetProbeOctahedronTexelCoords) in the probe's buildONB(normal) frame. Each texel
// shows sum(Radiance * InvPdf) / sum(InvPdf) of its rays. Adaptive probes have no tile of their
// own and are not shown.
#if TILE_SIZE != 2 * SSRC_PROBE_TEXTURE_SIZE
#error "probe_update_ray_radiance draws 2 x 2 pixels per probe texel"
#endif
static const float3 kDebugEmptyTexelColor = float3(0.0f, 0.0f, 0.05f);

float3 giDebugProbeUpdateRayRadiance(uint2 Pixel)
{
    const int2 ProbeIndex = int2(Pixel / uint(TILE_SIZE));
    if (any(ProbeIndex >= UB.TileDimensions))
        return float3(0.0f);
    const ProbeHeader Header = GetScreenProbeHeader(ProbeIndex);
    if (!Header.bValid)
        return float3(0.0f);
    const uint ProbeIndex1 = uint(ProbeIndex.x) + uint(ProbeIndex.y) * uint(UB.TileDimensions.x);
    const uint RayCount = min(g_RWProbeUpdateRayCountsBuffer[ProbeIndex1], uint(SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE));
    const uint RayOffset = g_RWProbeUpdateRayOffsetsBuffer[ProbeIndex1];
    const uint NumWrittenRays = gCounters[GI_COUNTER_PROBE_ALL_UPDATE_RAY_COUNT];
    if (RayCount == 0u || RayOffset >= NumWrittenRays)
        return float3(0.0f);
    const int2 Texel = int2((Pixel % uint(TILE_SIZE)) / 2u);

    const ONB ProbeBasis = buildONB(Header.Normal);
    const float3 ProbeTangent = ProbeBasis.u;
    const float3 ProbeBitangent = ProbeBasis.v;
    float3 RadianceSum = float3(0.0f);
    float WeightSum = 0.0f;
    const uint RayEnd = min(RayOffset + RayCount, NumWrittenRays);
    for (uint RayIndex = RayOffset; RayIndex < RayEnd; RayIndex++)
    {
        const ProbeUpdateRayResult Result = FetchProbeUpdateRayResult(int(RayIndex));
        if (!(Result.InvPdf > 0.0f))
            continue; // invalid ray (its direction was not written)
        const float3 RayDirection = unpackNormal(g_RWProbeUpdateRayDirectionBuffer[RayIndex]);
        if (!(dot(RayDirection, Header.Normal) > 0.0f))
            continue;
        const float3 LocalDirection = float3(dot(ProbeTangent, RayDirection), dot(ProbeBitangent, RayDirection),
                                             dot(Header.Normal, RayDirection));
        const float2 OctahedronUV = unitVectorToHemiOctahedron01A(LocalDirection);
        const int2 RayTexel = GetProbeOctahedronTexelCoords(OctahedronUV);
        if (all(RayTexel == Texel))
        {
            RadianceSum += Result.Radiance * Result.InvPdf;
            WeightSum += Result.InvPdf;
        }
    }
    return WeightSum > 0.0f ? RadianceSum / WeightSum : kDebugEmptyTexelColor;
}

[shader("compute")]
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void GIDebugVisualizeChannel(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadID.xy;
    CameraDescription C = GetCameraDescription();
    if (IsOutOfFilm(C, pixel))
        return;
    const int3 Location = int3(int2(pixel), 0);
    const uint Channel = pc.arg0; // uniform across the dispatch

    float3 Color = float3(0.0f);
    if (Channel == GI_DEBUG_CHANNEL_WORLD_POSITION)
        Color = g_GWorldPositionTexture.Load(Location).xyz;
    else if (Channel == GI_DEBUG_CHANNEL_NORMAL)
        Color = GetNormalTexture(C).Load(Location).xyz;
    else if (Channel == GI_DEBUG_CHANNEL_DEPTH)
        Color = float3(GetDepthTexture(C).Load(Location).r * kDebugDepthScale);
    else if (Channel == GI_DEBUG_CHANNEL_ZDEPTH)
        Color = float3(giDebugLinearDepthFromZ(C, GetZDepthTexture(C).Load(Location)) * kDebugDepthScale);
    else if (Channel == GI_DEBUG_CHANNEL_ALBEDO)
        Color = GetColorTexture(C).Load(Location).rgb;
    else if (Channel == GI_DEBUG_CHANNEL_ALPHA)
        Color = float3(GetColorTexture(C).Load(Location).a);
    else if (Channel == GI_DEBUG_CHANNEL_ROUGHNESS)
        Color = float3(GetMaterialTexture(C).Load(Location).r);
    else if (Channel == GI_DEBUG_CHANNEL_METALLIC)
        Color = float3(GetMaterialTexture(C).Load(Location).g);
    else if (Channel == GI_DEBUG_CHANNEL_EMISSION)
        Color = GetEmissionAlphaTexture(C).Load(Location).rgb;
    else if (Channel == GI_DEBUG_CHANNEL_FILTERED_DEPTH)
        Color = float3(GetFilteredDepthTexture(C).Load(Location) * kDebugDepthScale);
    else if (Channel == GI_DEBUG_CHANNEL_NEAR_HZB)
    {
        const uint Mip = pc.arg1;
        const int2 Texel = int2(pixel >> (Mip + 1u));
        const float ZDepth = GetNearHZBTexture(C).Load(int3(Texel, int(Mip)));
        Color = float3(giDebugLinearDepthFromZ(C, ZDepth) * kDebugDepthScale);
    }
    else if (Channel == GI_DEBUG_CHANNEL_DIRECT_ILLUMINATION)
        Color = GetDirectIlluminationTexture(C).Load(Location).rgb;
    else if (Channel == GI_DEBUG_CHANNEL_FILTERED_DIRECT_ILLUMINATION)
        Color = GetFilteredDirectIlluminationTexture(C).Load(Location).rgb;
    else if (Channel == GI_DEBUG_CHANNEL_HASH_GRID_CELLS)
    {
        // G_world_position.w is 1 on a hit, 0 on an empty pixel (gi_gbuffer.slang).
        const float4 WorldPosition = g_GWorldPositionTexture.Load(Location);
        if (WorldPosition.w > 0.0f)
        {
            const float3 Normal = normalize(GetNormalTexture(C).Load(Location).xyz * 2.0f - 1.0f);
            Color = giDebugHashGridCells(WorldPosition.xyz, Normal);
        }
    }
    else if (Channel == GI_DEBUG_CHANNEL_PROBE_UPDATE_RAY_RADIANCE)
        Color = giDebugProbeUpdateRayRadiance(pixel);
    else if (Channel == GI_DEBUG_CHANNEL_INDIRECT_ILLUMINATION)
        Color = GetIndirectIlluminationTexture(C).Load(Location).rgb;
    else if (Channel == GI_DEBUG_CHANNEL_REFLECTION)
        Color = g_RWReflectionTexture[pixel].rgb;
    else if (Channel == GI_DEBUG_CHANNEL_FALLBACK_REFLECTION)
        Color = g_RWFallbackReflectionTexture[pixel].rgb;
    else if (Channel == GI_DEBUG_CHANNEL_LIGHT_GRID_CASCADE)
        Color = float3(giDebugLightGridCascade(C, pixel, pc.arg2));
    else if (Channel == GI_DEBUG_CHANNEL_DIFFUSE_MASK)
        Color = float3(giDebugDiffuseMask(C, pixel));

    g_RW_DebugTexture[pixel] = float4(Color, 1.0f);
}

// ---------------------------------------------------------------------------------------------
// Probe overlays
// ---------------------------------------------------------------------------------------------
// GIDebugModule records them after the base image of `debug`: GIDebugVisualizeChannel with a
// debug_channel, else a copy of radiance. The base image is written once, so both overlays can
// be shown at once.

// Marker value: HDR white, near white after tone mapping.
static const float3 kDebugProbeMarkerColor = float3(10.0f, 10.0f, 10.0f);

bool giDebugIsOnScreen(int2 Coords)
{
    return all(Coords >= int2(0)) && all(Coords < UB.ScreenDimensions);
}

// Debug_SSRC_VisualizeProbes: one thread per uniform probe, ceil(SSRC_NumUniformScreenProbes
// / 32) workgroups. Writes the marker at the uniform probe's pixel (tile * 16 + tile jitter) if
// the probe is valid (has a surface), and at the pixel of every adaptive probe of the tile
// (header screen coords). Pixels outside the screen are skipped, the adaptive probe count is
// limited to kSSRCMaxAdaptiveProbesPerTile and an index >= SSRC_MaxNumAdaptiveProbes is
// skipped (the same guards as CalculateSSRCSampleWeights, gi_probes.slang).
// tile_adaptive_probe_count is 0 while use_adaptive_probes is off (SSRC_AllocateUniformProbes
// clears it), so only uniform probes are marked then. While GIProbeStage is off the probe
// textures keep their last contents.
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void Debug_SSRC_VisualizeProbes(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const int DispatchID = int(dispatchThreadID.x);
    const int2 ProbeIndex = int2(DispatchID % UB.TileDimensions.x, DispatchID / UB.TileDimensions.x);
    if (ProbeIndex.x >= UB.TileDimensions.x || ProbeIndex.y >= UB.TileDimensions.y)
        return;
    const int2 UniformProbeScreenCoords = GetUniformScreenProbeScreenCoords(ProbeIndex);
    if (giDebugIsOnScreen(UniformProbeScreenCoords) && IsScreenProbeValid(ProbeIndex))
        g_RW_DebugTexture[uint2(UniformProbeScreenCoords)] = float4(kDebugProbeMarkerColor, 1.0f);

    // Adaptive probes of this tile
    const uint AdaptiveProbeCount =
        min(g_RWTileAdaptiveProbeCountTexture[uint2(ProbeIndex)], kSSRCMaxAdaptiveProbesPerTile);
    for (uint i = 0u; i < AdaptiveProbeCount; i++)
    {
        const int AdaptiveProbeIndex1 = GetAdaptiveProbeIndex(ProbeIndex, int(i));
        if (uint(AdaptiveProbeIndex1) >= UB.SSRC_MaxNumAdaptiveProbes)
            continue;
        const int ScreenProbeIndex1 = AdaptiveProbeIndex1 + int(UB.SSRC_NumUniformScreenProbes);
        const int2 AdaptiveProbeIndex =
            int2(ScreenProbeIndex1 % UB.TileDimensions.x, ScreenProbeIndex1 / UB.TileDimensions.x);
        const ProbeHeader Header = GetScreenProbeHeader(AdaptiveProbeIndex);
        if (giDebugIsOnScreen(Header.ScreenCoords))
            g_RW_DebugTexture[uint2(Header.ScreenCoords)] = float4(kDebugProbeMarkerColor, 1.0f);
    }
}

// Debug_SSRC_PrepareVisualizeProbeUpdateRays: one workgroup of 32 threads.
// Probe selection: the surface point at pixel UB.Debug_CursorPixelCoords
// (G_filtered_depth, G_normal; the mouse position online, the screen centre offline, see
// SSRCGIPass::update) gets its 4 probe interpolation weights from CalculateSSRCSampleWeights
// (screen-space weights on, adaptive probes included, as SSRC_Integrate weighs them); the probe
// with the largest weight is selected if that weight is > 0. No probe is selected for a pixel
// outside the screen or without a surface. Every thread computes the same selection.
// Output: ray r of the probe (r < probe_update_ray_counts[p], at most
// SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE, limited to the rays written this frame,
// PROBE_ALL_UPDATE_RAY_COUNT, and to the line buffer capacity) is written by thread r % 32 as
//   g_Debug_VisualizeRayVertexBuffer[2 r], [2 r + 1] = the probe position and
//       position + direction * |depth| (probe_update_ray_depth; negative depths are back-face
//       hits, hence abs()), each as Vulkan clip coordinates (see giDebugToVulkanClip), and
//   g_Debug_VisualizeRayColorBuffer[r] = float4(ray radiance (probe_update_ray_result), 1).
// A ray without a result (InvPdf <= 0, its direction was not written this frame) gets alpha 0,
// which the fragment shader discards, and two vertices outside the view volume, so no stale
// direction is drawn. Thread 0 writes the draw arguments, a VkDrawIndirectCommand in
// gIndirectArgs[DEBUG_VISUALIZE_RAYS_DRAW] (ThreadGroupCountX..Padding0 = vertexCount,
// instanceCount, firstVertex, firstInstance): {2 n, n > 0 ? 1 : 0, 0, 0} for n rays (one
// instance of 2 n vertices lets the vertex shader index by SV_VertexID alone), and the
// selected probe index (or (-1, -1)) into g_Debug_SSRC_ProbeIndexBuffer[0].
// Debug_SSRC_VisualizeProbeUpdateRays (gi_debug_draw.slang) draws the line list into `debug`.
static const float4 kDebugClippedVertex = float4(2.0f, 2.0f, 0.5f, 1.0f); // x > w: outside the view volume

// GI clip space (D3D: y up, z in [0, 1]) -> Vulkan clip space (y down): only y flips. w is the
// linear view depth (perspectiveRH_ZO), which the fragment shader compares with G_depth.
float4 giDebugToVulkanClip(CameraDescription C, float3 WorldPosition)
{
    float4 Clip = mul(C.ProjectionView, float4(WorldPosition, 1.0f));
    Clip.y = -Clip.y;
    return Clip;
}

// Rays the two line buffers can hold.
uint giDebugLineCapacity()
{
    uint VertexCount = 0u;
    uint ColorCount = 0u;
    uint Stride = 0u;
    g_Debug_VisualizeRayVertexBuffer.GetDimensions(VertexCount, Stride);
    g_Debug_VisualizeRayColorBuffer.GetDimensions(ColorCount, Stride);
    return min(VertexCount / 2u, ColorCount);
}

[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void Debug_SSRC_PrepareVisualizeProbeUpdateRays(uint3 groupThreadID : SV_GroupThreadID)
{
    const uint Lane = groupThreadID.x;
    CameraDescription C = GetCameraDescription();
    const int2 TexCoords = UB.Debug_CursorPixelCoords;

    bool bSelected = false;
    int2 ProbeIndex = int2(-1, -1);
    if (!IsOutOfFilm(C, TexCoords))
    {
        const float LinearDepth = GetFilteredDepthTexture(C).Load(int3(TexCoords, 0));
        if (LinearDepth > 0.0f)
        {
            const float2 ScreenPosition = float2(TexCoords) + 0.5f;
            const float3 DebugCursorWorldPos = RecoverWorldSpacePosition(C, ScreenPosition, LinearDepth);
            const float3 GeometryNormal = normalize(2.0f * GetNormalTexture(C).Load(int3(TexCoords, 0)).xyz - 1.0f);
            SSRC_SampleData Sample;
            CalculateSSRCSampleWeights(ScreenPosition, DebugCursorWorldPos, LinearDepth, GeometryNormal, true, Sample);
            int MaxIndex = Sample.Weights[0] > Sample.Weights[1] ? 0 : 1;
            if (Sample.Weights[2] > Sample.Weights[MaxIndex])
                MaxIndex = 2;
            if (Sample.Weights[3] > Sample.Weights[MaxIndex])
                MaxIndex = 3;
            // The weights are >= 0, so > 0 equals != 0 except that it also rejects NaN.
            if (Sample.Weights[MaxIndex] > 0.0f)
            {
                bSelected = true;
                ProbeIndex = Sample.Index[MaxIndex];
            }
        }
    }

    uint NumRays = 0u;
    uint RayOffset = 0u;
    float3 ProbePosition = float3(0.0f);
    if (bSelected)
    {
        const uint ProbeIndex1 = uint(ProbeIndex.x + ProbeIndex.y * UB.TileDimensions.x);
        const uint NumWrittenRays = gCounters[GI_COUNTER_PROBE_ALL_UPDATE_RAY_COUNT];
        const uint RayCount =
            min(g_RWProbeUpdateRayCountsBuffer[ProbeIndex1], uint(SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE));
        RayOffset = g_RWProbeUpdateRayOffsetsBuffer[ProbeIndex1];
        if (RayOffset < NumWrittenRays)
            NumRays = min(min(RayCount, NumWrittenRays - RayOffset), giDebugLineCapacity());
        ProbePosition = GetScreenProbePosition(ProbeIndex);
    }

    const float4 ProbeClip = giDebugToVulkanClip(C, ProbePosition);
    for (uint RayRank = Lane; RayRank < NumRays; RayRank += uint(WAVE_SIZE))
    {
        const uint RayIndex = RayOffset + RayRank;
        const ProbeUpdateRayResult Result = FetchProbeUpdateRayResult(int(RayIndex));
        float4 V0 = kDebugClippedVertex;
        float4 V1 = kDebugClippedVertex;
        float4 Color = float4(0.0f);
        if (Result.InvPdf > 0.0f)
        {
            const float3 RayDirection = unpackNormal(g_RWProbeUpdateRayDirectionBuffer[RayIndex]);
            const float RayLinearDepth = abs(g_RWProbeUpdateRayDepthBuffer[RayIndex]);
            V0 = ProbeClip;
            V1 = giDebugToVulkanClip(C, ProbePosition + RayDirection * RayLinearDepth);
            Color = float4(Result.Radiance, 1.0f);
        }
        g_Debug_VisualizeRayVertexBuffer[2u * RayRank + 0u] = V0;
        g_Debug_VisualizeRayVertexBuffer[2u * RayRank + 1u] = V1;
        g_Debug_VisualizeRayColorBuffer[RayRank] = Color;
    }

    if (Lane == 0u)
    {
        GIDispatchIndirectCommand Command; // VkDrawIndirectCommand
        Command.ThreadGroupCountX = 2u * NumRays;             // vertexCount
        Command.ThreadGroupCountY = NumRays > 0u ? 1u : 0u;   // instanceCount
        Command.ThreadGroupCountZ = 0u;                       // firstVertex
        Command.Padding0 = 0u;                                // firstInstance
        gIndirectArgs[GI_INDIRECT_SLOT_DEBUG_VISUALIZE_RAYS_DRAW] = Command;
        g_Debug_SSRC_ProbeIndexBuffer[0] = ProbeIndex;
    }
}

// ---------------------------------------------------------------------------------------------
// GIMeanLuminance: per-tile luminance sums of radiance for GIStabilityMonitor. No atomics.
// ---------------------------------------------------------------------------------------------
// Dispatch: ceil(W / 16) x ceil(H / 16) workgroups of 256 threads, one per 16 x 16 screen tile;
// push constant arg0 = ceil(W / 16). Recorded after GIDenoiseStage and GIDebugVisualizeChannel
// in every GI frame (the CC after FinalComposition orders its radiance write before it; a CT
// orders this write before the readback copy).
//
// Each workgroup writes
//   g_RWMeanLuminancePartialSumsBuffer[tile.y * arg0 + tile.x] =
//       sum over the tile's pixels inside radiance of rgbAverage(radiance[pixel].rgb)
// with rgbAverage() of math_utils (equal-weight RGB average, the luminance every GI kernel
// uses). Pixels outside the image (right and bottom tile borders) add 0. Non-finite radiance is
// summed as is, so a NaN / Inf pixel makes its tile's sum (and the CPU mean) non-finite: the
// monitor reports such a frame instead of hiding it (STAT_NONFINITE_PIXELS counts the pixels
// separately).
// GIStabilityMonitor adds the partial sums in index order in double precision and divides by
// W x H, giving the mean luminance of the whole radiance image.
//
// Reduction: WaveActiveSum over each 32-lane subgroup, the first lane of subgroup s stores the
// subgroup sum in gsMeanLuminanceSubgroupSums[s], and after a workgroup barrier thread 0 adds the
// 8 subgroup sums in subgroup order. Indexing groupshared by SV_GroupIndex / WAVE_SIZE needs
// every subgroup to be one whole block of WAVE_SIZE consecutive invocations, so the 16 x 16
// tile is a flattened [numthreads(256, 1, 1)] workgroup created with full subgroups
// (GIThreadGroupClass::Flat1D). As in GIScanSum, the element of a thread is
// subgroup * WAVE_SIZE + WaveGetLaneIndex(), mapped row-major to the tile pixel
// (i % 16, i / 16). WaveActiveSum runs in uniform control flow (the bounds test only selects the
// value). Wave intrinsics: WaveGetLaneIndex (BASIC), WaveActiveSum (ARITHMETIC).
// ---------------------------------------------------------------------------------------------
static const uint kMeanLuminanceThreads = TILE_SIZE * TILE_SIZE;
static const uint kMeanLuminanceSubgroups = kMeanLuminanceThreads / WAVE_SIZE;

groupshared float gsMeanLuminanceSubgroupSums[kMeanLuminanceSubgroups];

[shader("compute")]
[numthreads(256, 1, 1)]
void GIMeanLuminance(uint3 groupID : SV_GroupID, uint groupIndex : SV_GroupIndex)
{
    uint width = 0u;
    uint height = 0u;
    g_RW_Radiance.GetDimensions(width, height);

    const uint subgroup = groupIndex / WAVE_SIZE;
    const uint lane = WaveGetLaneIndex();
    const uint element = subgroup * WAVE_SIZE + lane;
    const uint2 pixel = groupID.xy * TILE_SIZE + uint2(element % TILE_SIZE, element / TILE_SIZE);

    float pixelLuminance = 0.0f;
    if (pixel.x < width && pixel.y < height)
        pixelLuminance = rgbAverage(g_RW_Radiance[pixel].rgb);
    const float subgroupSum = WaveActiveSum(pixelLuminance);
    if (lane == 0u)
        gsMeanLuminanceSubgroupSums[subgroup] = subgroupSum;
    GroupMemoryBarrierWithGroupSync();

    if (groupIndex == 0u)
    {
        float tileSum = 0.0f;
        for (uint s = 0u; s < kMeanLuminanceSubgroups; ++s)
            tileSum += gsMeanLuminanceSubgroupSums[s];
        uint length = 0u;
        uint stride = 0u;
        g_RWMeanLuminancePartialSumsBuffer.GetDimensions(length, stride);
        const uint index = groupID.y * pc.arg0 + groupID.x;
        if (groupID.x < pc.arg0 && index < length)
            g_RWMeanLuminancePartialSumsBuffer[index] = tileSum;
    }
}
