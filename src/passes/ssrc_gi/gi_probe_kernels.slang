// Screen probe kernels (GIProbeStage). Entries, in recording order:
//   SSRC_AllocateUniformProbes    W, direct, ceil(SSRC_NumUniformScreenProbes / 32) groups,
//                                 one thread per 16x16 tile: the uniform probe's header [cur]
//                                 (screen coords, linear depth, world position, normal) and
//                                 tile_adaptive_probe_count[cur] = 0 for the tile
//   SSRC_PrepareProbeProcessing   1 thread, direct: clamps ADAPTIVE_PROBE_COUNT and writes
//                                 gIndirectArgs[PG] = {probes, 1, 1} (one workgroup per probe)
//                                 and gIndirectArgs[PL] = {ceil(probes / 32), 1, 1} (one lane per
//                                 probe)
//   SSRC_ReprojectProbeHistory    W, indirect PG, one 32-lane workgroup per probe: the
//                                 probe's history trust -> probe_history_trust, and the [prev]
//                                 probes' texels reprojected onto the probe's hemisphere ->
//                                 probe_color[cur] (for probes with history)
//   SSRC_AllocateProbeUpdateRays  W, indirect PL, one thread per probe:
//                                 probe_update_ray_counts[probe] (a multiple of 32, 0 for an
//                                 invalid probe)
//   SSRC_SetRayCounts             1 thread, direct, arg0 = ray list parity p: clamps the
//                                 total update ray count to UB.MaxNumProbeUpdateRays
//   SSRC_SampleProbeUpdateRays    W, indirect PG, one 32-lane workgroup per probe,
//                                 arg0 = p: update ray directions -> ray queue, ray list p,
//                                 probe_update_ray_probe / _direction / _result
//   TraceRaysInScreenSpaceForSSRC W, indirect PR_SSRT, one thread per entry of ray list p
//                                 (arg0 = p, arg1 = 1: do not trace, use_ssrt off): near HZB
//                                 screen trace from the probe position -> ray_to_trace_flags,
//                                 probe_update_ray_result (bBypass) of reprojectable hits
//   TraceProbeUpdateRays          W, indirect PR_TRACE, one thread per entry of the
//                                 compacted ray list p (arg0 = p): ray query closest hit ->
//                                 ray_to_trace_flags (hit bit + distance), ray_to_trace_result
//   SSRC_ResolveRayDepths         W, indirect PR_DEPTH, one thread per update ray:
//                                 ray_to_trace_flags -> probe_update_ray_depth
//   SSRC_ResolveHitLightingFromScreenHistory
//                                 W, indirect PR_SCREEN_HISTORY, one thread per entry of
//                                 the compacted ray list p (arg0 = p): reprojectable hits ->
//                                 history radiance + bBypass, misses -> sky radiance + bBypass,
//                                 other hits -> probe_update_ray_hit_shade_list
//                                 (PROBE_HIT_SHADE_COUNT), bBypass for hits closer than a cell
//   SSRC_SampleLightRays          W, indirect PR_SAMPLE_LIGHT, one thread per hit shade
//                                 entry (arg0 = p): hash grid tile allocation ->
//                                 resolve_bucket_and_cell_offset, one light sample + shadow ray
//                                 -> ray queue (RAY_TO_TRACE_COUNT_p) and DI ray buffers
//   TraceShadowRaysNoIndirection  W, indirect PR_SHADOW, ray index = thread index
//                                 (arg0 = p): ray query visibility -> ray_to_trace_flags
//   SSRC_ResolveHitDirectLightingFromTraceResult
//                                 W, indirect PR_RESOLVE_DI, ray index = thread index
//                                 (arg0 = p): shadowed Lambertian direct light of the hit ->
//                                 update_cell_value_X (fixed point), update_tile_list, and the
//                                 probe update ray result of bypassed rays
//   SSRC_ResolveProbeUpdateRayRadianceFromCells
//                                 W, indirect PR_RESOLVE_CELLS, one thread per hit shade
//                                 entry: filtered cell radiance -> probe update ray result of
//                                 rays that do not bypass the cache
//   SSRC_UpdateProbes             W, indirect PG, one 32-lane workgroup per probe: the
//                                 InvPdf-weighted mean of the written update rays per 8 x 8
//                                 hemi-octahedral texel (radiance, depth), blended with the
//                                 reprojected history by min(trust, SSRC_ProbeTemporalBlendFactor);
//                                 texels without rays keep the history (probes with history)
//                                 -> probe_color[cur]
//   SSRC_FilterProbes             W, indirect PG, one 32-lane workgroup per probe:
//                                 spatial filter (UB.SSRC_ProbeFiltering, default 1),
//                                 filtered texels -> probe_color[prev] (the next frame's
//                                 SSRC_SampleProbeUpdateRays input for trust-0 probes), SH2
//                                 projection of the filtered texels -> probe_irradiance
//                                 (band 0) and probe_SH_coefficients_R/G/B
//   SSRC_PadProbeTextureEdges     W, indirect PG, one 32-lane workgroup per probe: the
//                                 probe's 8 x 8 probe_color[cur] texels (SSRC_UpdateProbes,
//                                 unfiltered) -> the interior of its 10 x 10 probe_sample_color
//                                 block, and the nearest edge texel -> each of the 36 border
//                                 texels
// SSRC_AllocateAdaptiveProbes runs after SSRC_AllocateUniformProbes while use_adaptive_probes
// is on. GIScanSum (gi_scan.slang) runs between SSRC_AllocateProbeUpdateRays and
// SSRC_SetRayCounts and writes probe_update_ray_offsets = exclusive scan of
// probe_update_ray_counts. CompactRayTraces (gi_direct.slang, one pipeline for direct, probe
// and reflection rays) compacts ray list p into list p + 1 between
// TraceRaysInScreenSpaceForSSRC and TraceProbeUpdateRays. The hash grid kernels
// (gi_hashgrid_kernels.slang) clear new tile cells after SSRC_SampleLightRays and filter the
// cells after SSRC_ResolveHitDirectLightingFromTraceResult.
//
// Every pipeline is created with requiredSubgroupSize = 32 and, for the W kernels, full
// subgroups (gi_kernels.h), so one workgroup of a W kernel is exactly one 32-wide subgroup.
// Wave intrinsics:
//   SSRC_SampleProbeUpdateRays  WavePrefixSum (ARITHMETIC), WaveReadLaneAt with the constant
//                               lane WAVE_SIZE - 1 (broadcast, BALLOT) and WaveIsFirstLane
//                               (BASIC), all in workgroup-uniform control flow except
//                               WaveIsFirstLane (see the kernel).
//   SSRC_ResolveHitLightingFromScreenHistory, SSRC_SampleLightRays
//                               one list append per wave (WaveActiveCountBits,
//                               WavePrefixCountBits, WaveIsFirstLane, WaveReadLaneFirst), reached
//                               by every lane of the workgroup with the append condition as the
//                               ballot predicate. SSRC_SampleLightRays also reaches the failure
//                               count of HashGrids_AllocateTile (gi_hashgrids), a
//                               WaveActiveCountBits / WaveIsFirstLane pair in divergent control
//                               flow that counts each failing lane once for any lane grouping.
//   SSRC_ReprojectProbeHistory, SSRC_UpdateProbes, SSRC_FilterProbes
//                               WaveActiveSum (ARITHMETIC) and, in SSRC_ReprojectProbeHistory
//                               and SSRC_FilterProbes, WaveIsFirstLane (BASIC), in
//                               workgroup-uniform control flow.
//   SSRC_PadProbeTextureEdges   none (lane i copies fixed texels of its workgroup's probe).
//
// Push constants: arg0 = ray list parity p (SSRC_SetRayCounts, SSRC_SampleProbeUpdateRays,
// TraceRaysInScreenSpaceForSSRC, TraceProbeUpdateRays, SSRC_ResolveHitLightingFromScreenHistory,
// SSRC_SampleLightRays, TraceShadowRaysNoIndirection,
// SSRC_ResolveHitDirectLightingFromTraceResult), i.e. the list / counter that the last
// compaction of this frame left current; arg1 = SSRT "do not trace" flag
// (TraceRaysInScreenSpaceForSSRC only). The other entries use no push constants.
//
// Probe update ray layout (gi_probes.slang header): every probe's ray count is a multiple of
// WAVE_SIZE and its first ray index is the exclusive scan of those counts, so each aligned
// block of 32 ray indices belongs to one probe and probe_update_ray_probe holds one entry per
// block. Kernels that map lane i of workgroup g to ray g * 32 + i may read that entry once per
// wave (GetProbeUpdateRayProbeIndexWaveUniform).
//
// Notes (see each kernel for details):
//   - SSRC_AllocateUniformProbes: one thread per uniform probe (DispatchID >=
//     NumUniformScreenProbes returns, so no thread writes the first adaptive slot); a probe
//     whose jittered screen coords fall outside the screen (only when W or H is not a
//     multiple of 16) reads depth 0 (invalid) instead of an out-of-bounds texel (undefined in
//     Vulkan); an invalid probe's position is the unoffset recovered position instead of NaN
//     (normalize of a zero view vector). Readers skip invalid probes.
//   - SSRC_PrepareProbeProcessing does not touch PROBE_UPDATE_RAY_REDUCE_COUNT: GIScanSum takes
//     its element count as a push constant (the buffer length, GIProbeStage) and writes the
//     scan total to that counter.
//   - SSRC_AllocateProbeUpdateRays: with SSRC_NoAdaptiveProbes (use_adaptive_probes false, the
//     default) every valid probe gets the fixed count SSRC_BaseUpdateRayWaves * 32 =
//     fixed_rays_per_probe. The trust-based count runs only with use_adaptive_probes; a
//     non-finite or out-of-range history trust reads as 0 (no history).
//   - SSRC_SetRayCounts clamps the total to UB.MaxNumProbeUpdateRays and adds the unclamped
//     total to STAT_PROBE_RAYS_REQUESTED. The total is read from
//     probe_update_ray_offsets[probes]: GIScanSum scans the whole buffer, so its total
//     (PROBE_UPDATE_RAY_REDUCE_COUNT) equals this value only while the entries past the last
//     probe are 0, which a frame with fewer probes than an earlier one would break.
//   - SSRC_SampleProbeUpdateRays writes only rays with index < UB.MaxNumProbeUpdateRays: the
//     probes last in scan order lose their rays first. u3 is still drawn (unused) to keep the
//     random sequence. The ray result is written as uint2(0). The importance sampling weights
//     read the probe_color texels through sanitizeNonNeg (a NaN texel would make every prefix
//     sum NaN and every ray of the probe invalid).
//   - TraceRaysInScreenSpaceForSSRC has a "do not trace" mode (arg1 = 1) for use_ssrt off.
//   - TraceProbeUpdateRays is a compute entry with ray query (gi_raytrace traceRays<MODE_SSRC,
//     true>).

#include "gi_constants.h"

import gi_bindings;
import gi_common;      // GetCameraDescription, RecoverWorldSpacePosition, ScreenToUV, ray queue,
                       // ZDepthToLinear, EvaluateSkyRadiance, UnpackCachedMaterial, IsValid,
                       // NDC2ToUV
import packing;        // packUnorm16x2, packUint16x2, packNormal, unpackNormal,
                       // packFp16NonNeg, unpackFp16x4, sanitizeNonNeg / Signed, FP16_MAX
import gi_hashgrids;   // HashGrids_* (tile allocation, cell addressing, accumulation, queries)
import gi_lightgrid;   // Light, LightSample, light grid lookup, SampleLightDiffuseWithCosineWeight
import gi_material;    // GIMaterial, EvaluateLambertian
import math_utils;     // TWO_PI, uniformSampleHemisphere(Pdf), interleavedGradientNoise, rgbAverage
import octahedral;     // unitVectorToHemiOctahedron01A, hemiOctahedron01ToUnitVectorA
import gi_probes;      // ProbeHeader, probe header access, update ray results, totals
import rng;            // Random, makeRandom
import gi_raytrace;    // traceRays, giTraceOccluded
import spherical_harmonics; // shGetCoefficients
import gi_ssrt;        // traceRaysInScreenSpace, MODE_SSRC
import onb;            // ONB, buildONB

[[vk::push_constant]]
GIPushConstants pc;

uint giProbeRayListParity()
{
    return pc.arg0 & 1u;
}

// Linear probe index -> 2D probe atlas index (uniform probes first, one row per tile row).
int2 giProbeIndexFromLinear(uint ProbeIndex1)
{
    const uint Width = uint(UB.TileDimensions.x);
    return int2(int(ProbeIndex1 % Width), int(ProbeIndex1 / Width));
}

// ---------------------------------------------------------------------------------------------
// SSRC_AllocateUniformProbes
// ---------------------------------------------------------------------------------------------
// One thread per 16x16 tile, DispatchID < SSRC_NumUniformScreenProbes, probe index
// (DispatchID % TileDimensions.x, DispatchID / TileDimensions.x). The probe sits at the jittered
// pixel tile * 16 + GetTileJitter() (SSRC_TileJitterFrameSeed):
//   LinearDepth  G_filtered_depth[cur] at that pixel; -1 (invalid) where it is 0 (no geometry)
//   Normal       G_normal[cur] at that pixel, flipped to face the camera
//   Position     recovered world position + normalize(view + normal) * depth * 1e-4
//                (SSRC_PROBE_NORMAL_OFFSET); for an invalid probe the unoffset position
// and clears the tile's adaptive probe count for SSRC_AllocateAdaptiveProbes.
float3 GetProbeOffsetAdaptiveNormal(float3 GeometryNormal, float3 ViewDirection)
{
    // Halfway between the view direction and the geometry normal (no bent normal refinement).
    return normalize(ViewDirection + GeometryNormal);
}

[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void SSRC_AllocateUniformProbes(uint3 DispatchThreadID : SV_DispatchThreadID)
{
    const uint DispatchID = DispatchThreadID.x;
    if (DispatchID >= UB.SSRC_NumUniformScreenProbes)
        return;
    CameraDescription C = GetCameraDescription();
    const int2 ProbeIndex = giProbeIndexFromLinear(DispatchID);

    ProbeHeader Header;
    Header.ScreenCoords = GetUniformScreenProbeScreenCoords(ProbeIndex);
    // Off-screen probe pixel (W or H not a multiple of TILE_SIZE): no texel to read, invalid.
    const bool bOnScreen = all(Header.ScreenCoords < UB.ScreenDimensions);
    const int3 Location = int3(bOnScreen ? Header.ScreenCoords : int2(0, 0), 0);
    const float LinearDepth = bOnScreen ? GetFilteredDepthTexture(C).Load(Location) : 0.0f;
    const bool bValid = LinearDepth != 0.0f;

    // Negative depths stands for invalid probes
    Header.LinearDepth = bValid ? LinearDepth : -1.0f;
    Header.bValid = bValid;
    // High resolution recovery for accurate probe placement (otherwise may cause artifacts
    // because of inaccurate occlusions)
    const float3 WorldPosition = RecoverWorldSpacePosition(C, float2(Header.ScreenCoords) + 0.5f, LinearDepth);
    // Offset the probe along adaptive "normal".
    const float3 NormalTexel = bOnScreen ? GetNormalTexture(C).Load(Location).xyz : float3(0.0f);
    float3 Normal = normalize(NormalTexel * 2.0f - 1.0f);
    // Invalid probe: WorldPosition is the camera position and ViewDirection NaN; the comparison
    // is then false and the normal stays as read.
    const float3 ViewDirection = normalize(C.Position - WorldPosition);
    if (dot(Normal, ViewDirection) < 0.0f)
        Normal = -Normal;
    float3 ProbePosition = WorldPosition;
    if (bValid)
    {
        const float3 AdaptiveNormal = GetProbeOffsetAdaptiveNormal(Normal, ViewDirection);
        ProbePosition += AdaptiveNormal * Header.LinearDepth * SSRC_PROBE_NORMAL_OFFSET;
    }
    Header.Position = ProbePosition;
    Header.Normal = Normal;
    WriteScreenProbeHeader(ProbeIndex, Header);

    // Also, clear the tile adaptive probe count for later adaptive allocation
    g_RWTileAdaptiveProbeCountTexture[uint2(ProbeIndex)] = 0u;
}

// ---------------------------------------------------------------------------------------------
// SSRC_AllocateAdaptiveProbes
// ---------------------------------------------------------------------------------------------
// Recorded only while use_adaptive_probes is on (UB.SSRC_NoAdaptiveProbes = 0; the kernel also
// returns at once otherwise). Two direct dispatches after SSRC_AllocateUniformProbes' CC,
// arg0 = layer L (0, then 1, a CC after each). The entry branches once on arg0 (uniform over
// the dispatch) into SSRC_AllocateAdaptiveProbesLayer<L>. Layer L places candidates on a grid
// of F = TILE_SIZE / (2 << L) pixels (8 for layer 0, 4 for layer 1), shifted by the tile jitter
// like the uniform probes; GIProbeStage dispatches ceil((4 << 2L) * SSRC_NumUniformScreenProbes
// / 32) groups (1 thread per candidate: 450 / 1800 groups at 1280x720).
//   1. Thread i -> candidate a = (i % D.x, i / D.x), D = ScreenDimensions / F. Candidates with
//      both coordinates even coincide with a probe of the coarser layer (layer 0: the uniform
//      probe grid) and are skipped, so a 16 x 16 tile gets at most 3 layer-0 and 12 layer-1
//      candidates (rank < 15 < kSSRCMaxAdaptiveProbesPerTile). A candidate needs its pixel
//      a * F + jitter on the screen and geometry there (G_filtered_depth[cur] > 0).
//   2. CalculateSSRCSampleWeights (gi_probes) at the candidate pixel with its surface point and
//      camera-facing normal: the 2 x 2 uniform probes [cur], corners with weight <= 0.01
//      replaced by the best adaptive probe already listed for that corner's tile. The weights
//      are normalized by max(sum, 0.01); the candidate is allocated when their sum is < 0.99,
//      i.e. when the raw sum is below ~0.01 (no probe interpolates this point: a geometric
//      discontinuity, i.e. a region with complex geometry).
//   3. The workgroup reserves its candidates with one InterlockedAdd on
//      gCounters[ADAPTIVE_PROBE_COUNT] (first lane); the first max(SSRC_MaxNumAdaptiveProbes -
//      offset, 0) of them get indices offset + rank. The counter itself is not clamped here:
//      SSRC_PrepareProbeProcessing clamps it to SSRC_MaxNumAdaptiveProbes. Each allocated probe
//      takes the next rank of its 16 x 16 tile T = (pixel - jitter) / 16 with an image atomic on
//      tile_adaptive_probe_count[cur] (r32ui; SSRC_AllocateUniformProbes cleared it to 0 for
//      every tile this frame), records its index at ComputeAdaptiveProbeIndexCoords(T, rank) of
//      tile_adaptive_probe_index[cur], and writes its probe header [cur] at atlas linear index
//      SSRC_NumUniformScreenProbes + index (same fields as the uniform probes: screen coords,
//      linear depth > 0, position offset along the adaptive normal, camera-facing normal).
// Outputs per tile: count = number of adaptive probes of the tile (<= 15), index entries for
// ranks 0 .. count - 1, a permutation of the allocated indices [0, min(counter,
// SSRC_MaxNumAdaptiveProbes)). Readers: layer 1 (after layer 0's CC),
// SSRC_PrepareProbeProcessing (counter), SSRC_ReprojectProbeHistory of the next frame ([prev]
// tables), and every per-probe kernel through PG / PL; SSRC_Integrate through
// CalculateSSRCSampleWeights.
//
// Same-layer visibility (as in Lumen): step 2 reads the tile counts, index entries and headers
// that other workgroups of the same dispatch are writing. Whether a candidate sees an adaptive
// probe placed by another workgroup of its own layer therefore depends on scheduling (a seen
// probe on the same surface usually makes the candidate unnecessary), so the probe count can
// vary slightly from run to run; layer 1 always sees every layer-0 probe (CC in between). Every
// value read in the race is this frame's or an older content of the same texel, and
// CalculateSSRCSampleWeights clamps the count to kSSRCMaxAdaptiveProbesPerTile and skips
// indices >= SSRC_MaxNumAdaptiveProbes, so every read stays inside the textures.
//
// Notes:
//   - The layer is a push constant + generic value parameter.
//   - Range guards that never act: the tile of an allocated probe is checked against
//     TileDimensions (its pixel is on the screen, so it always is) and the rank against
//     kSSRCMaxAdaptiveProbesPerTile before the table writes; a probe failing either keeps its
//     header but no table entry (no reader finds it).
// Wave intrinsics: WaveIsFirstLane (BASIC) in workgroup-uniform control flow (one 32-lane
// subgroup per workgroup, full subgroups), as "first thread of the workgroup".
groupshared int LocalNumProbesToAllocate;
groupshared int LocalAdaptiveProbeOffset;
groupshared int2 LocalProbeScreenCoordsToAllocate[WAVE_SIZE];

void SSRC_AllocateAdaptiveProbesLayer<let LAYER : int>(uint DispatchID, uint LocalID)
{
    const int AdaptiveProbeDownsampleFactor = TILE_SIZE / (2 << LAYER);
    const int2 DownsampledTileDimensions = UB.ScreenDimensions / AdaptiveProbeDownsampleFactor;
    const int2 AdaptiveTileCoords = int2(int(DispatchID % uint(DownsampledTileDimensions.x)),
                                         int(DispatchID / uint(DownsampledTileDimensions.x)));
    if (WaveIsFirstLane())
        LocalNumProbesToAllocate = 0;
    GroupMemoryBarrierWithGroupSync();
    CameraDescription C = GetCameraDescription();

    // Omit the adaptive probe that overlaps with the previous layer
    if (any((AdaptiveTileCoords & 1) != 0))
    {
        // Compute the screen coords for current adaptive probe
        const int2 AdaptiveProbeScreenCoords = AdaptiveTileCoords * AdaptiveProbeDownsampleFactor + GetTileJitter();
        if (all(AdaptiveProbeScreenCoords < UB.ScreenDimensions))
        {
            const int3 Location = int3(AdaptiveProbeScreenCoords, 0);
            const float LinearDepth = GetFilteredDepthTexture(C).Load(Location);
            if (LinearDepth > 0.0f)
            {
                const float3 WorldPosition =
                    RecoverWorldSpacePosition(C, float2(AdaptiveProbeScreenCoords) + 0.5f, LinearDepth);
                float3 GeometryNormal = normalize(GetNormalTexture(C).Load(Location).xyz * 2.0f - 1.0f);
                if (dot(GeometryNormal, C.Position - WorldPosition) < 0.0f)
                    GeometryNormal = -GeometryNormal;
                SSRC_SampleData Sample;
                CalculateSSRCSampleWeights(float2(AdaptiveProbeScreenCoords) + 0.5f, WorldPosition, LinearDepth,
                                           GeometryNormal, true, Sample);
                const float Epsilon = 0.01f;
                Sample.Weights /= max(dot(Sample.Weights, float4(1.0f)), Epsilon);
                const bool bLightingIsValid = dot(Sample.Weights, float4(1.0f)) >= 1.0f - Epsilon;
                if (!bLightingIsValid)
                {
                    int ListIndex;
                    InterlockedAdd(LocalNumProbesToAllocate, 1, ListIndex);
                    LocalProbeScreenCoordsToAllocate[uint(ListIndex)] = AdaptiveProbeScreenCoords;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Allocate probes
    if (WaveIsFirstLane())
    {
        uint Offset = 0u;
        InterlockedAdd(gCounters[GI_COUNTER_ADAPTIVE_PROBE_COUNT], uint(LocalNumProbesToAllocate), Offset);
        LocalAdaptiveProbeOffset = int(Offset);
    }
    GroupMemoryBarrierWithGroupSync();

    const int NumProbeToAllocateClipped =
        min(max(int(UB.SSRC_MaxNumAdaptiveProbes) - LocalAdaptiveProbeOffset, 0), LocalNumProbesToAllocate);
    const int AdaptiveProbeIndex = LocalAdaptiveProbeOffset + int(LocalID);
    if (int(LocalID) < NumProbeToAllocateClipped)
    {
        const int2 ScreenCoords = LocalProbeScreenCoordsToAllocate[LocalID];
        // The tile that the LocalID-th probe belongs to
        const int2 TileCoords = (ScreenCoords - GetTileJitter()) / TILE_SIZE;
        if (all(TileCoords < UB.TileDimensions))
        {
            // Allocate the index slot and record the index of the adaptive probe
            uint TileAdaptiveProbeRank = 0u;
            InterlockedAdd(g_RWTileAdaptiveProbeCountTexture[uint2(TileCoords)], 1u, TileAdaptiveProbeRank);
            if (TileAdaptiveProbeRank < kSSRCMaxAdaptiveProbesPerTile)
            {
                const int2 IndexCoords = GetAdaptiveProbeIndexCoords(TileCoords, int(TileAdaptiveProbeRank));
                g_RWTileAdaptiveProbeIndexTexture[uint2(IndexCoords)] = uint(AdaptiveProbeIndex);
            }
        }
        // The probe here is guaranteed to be valid upon allocation.
        const int3 Location = int3(ScreenCoords, 0);
        ProbeHeader Header;
        Header.ScreenCoords = ScreenCoords;
        float3 GeometryNormal = normalize(GetNormalTexture(C).Load(Location).xyz * 2.0f - 1.0f);
        const float LinearDepth = GetFilteredDepthTexture(C).Load(Location);
        Header.LinearDepth = LinearDepth;
        Header.bValid = LinearDepth > 0.0f;
        // High resolution recovery for accurate probe placement (otherwise may cause artifacts
        // because of inaccurate occlusions)
        const float3 WorldPosition = RecoverWorldSpacePosition(C, float2(ScreenCoords) + 0.5f, LinearDepth);
        const float3 ViewDirection = normalize(C.Position - WorldPosition);
        if (dot(GeometryNormal, ViewDirection) < 0.0f)
            GeometryNormal = -GeometryNormal;
        const float3 AdaptiveNormal = GetProbeOffsetAdaptiveNormal(GeometryNormal, ViewDirection);
        Header.Position = WorldPosition + AdaptiveNormal * Header.LinearDepth * SSRC_PROBE_NORMAL_OFFSET;
        Header.Normal = GeometryNormal;
        WriteScreenProbeHeader(giProbeIndexFromLinear(uint(AdaptiveProbeIndex) + UB.SSRC_NumUniformScreenProbes),
                               Header);
    }
}

[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void SSRC_AllocateAdaptiveProbes(uint3 DispatchThreadID : SV_DispatchThreadID, uint3 GroupThreadID : SV_GroupThreadID)
{
    if (UB.SSRC_NoAdaptiveProbes != 0u)
        return;
    // Uniform over the dispatch (push constant): layer 0 unless arg0 = 1.
    if (pc.arg0 == 0u)
        SSRC_AllocateAdaptiveProbesLayer<0>(DispatchThreadID.x, GroupThreadID.x);
    else
        SSRC_AllocateAdaptiveProbesLayer<1>(DispatchThreadID.x, GroupThreadID.x);
}

// ---------------------------------------------------------------------------------------------
// SSRC_PrepareProbeProcessing
// ---------------------------------------------------------------------------------------------
// After the probe allocation: ADAPTIVE_PROBE_COUNT = min(count, SSRC_MaxNumAdaptiveProbes) (0
// while SSRC_AllocateAdaptiveProbes is not recorded: GIClearCounters cleared it), probes =
// SSRC_NumUniformScreenProbes + adaptive <= max_num_probes (checked at init, and
// SSRC_MaxNumAdaptiveProbes = max_num_probes - uniform), so both group counts are within the
// device limits SSRCGIPass checks at init.
[shader("compute")]
[numthreads(1, 1, 1)]
void SSRC_PrepareProbeProcessing()
{
    // Clip the number of allocated adaptive probes
    const uint NumAdaptiveProbes = min(gCounters[GI_COUNTER_ADAPTIVE_PROBE_COUNT], UB.SSRC_MaxNumAdaptiveProbes);
    gCounters[GI_COUNTER_ADAPTIVE_PROBE_COUNT] = NumAdaptiveProbes;
    const uint NumProbes = UB.SSRC_NumUniformScreenProbes + NumAdaptiveProbes;

    GIDispatchIndirectCommand Command;
    Command.ThreadGroupCountX = NumProbes;
    Command.ThreadGroupCountY = 1u;
    Command.ThreadGroupCountZ = 1u;
    Command.Padding0 = 0u;
    gIndirectArgs[GI_INDIRECT_SLOT_PG] = Command;

    Command.ThreadGroupCountX = NumProbes / uint(WAVE_SIZE) + ((NumProbes % uint(WAVE_SIZE)) != 0u ? 1u : 0u);
    gIndirectArgs[GI_INDIRECT_SLOT_PL] = Command;
}

// ---------------------------------------------------------------------------------------------
// SSRC_AllocateProbeUpdateRays
// ---------------------------------------------------------------------------------------------
// One thread per probe (DispatchID < SSRC_GetTotalProbeCount()):
//   invalid probe (LinearDepth <= 0)        0
//   SSRC_NoAdaptiveProbes (fixed)            SSRC_BaseUpdateRayWaves * 32 = fixed_rays_per_probe
//   otherwise (use_adaptive_probes,          32 * max(1, Bonus) <= SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE,
//   trust-based)                             Bonus = int(Base + (1 - Trust) * (128 / 32 - Base)),
//                                            0 while SSRC_ResetCache
// With the default Base = 2 (fixed_rays_per_probe 64): trust > 0.5 -> 64 rays, 0 < trust <= 0.5
// -> 96, trust 0 -> 128, and 32 for every probe in an SSRC_ResetCache frame.
// Every count is a multiple of WAVE_SIZE and <= SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE (the
// "probe index uniform within a wave" premise); GIScanSum turns them into offsets, so the
// probes' ray ranges are contiguous in probe (scan) order. probe_history_trust comes from
// SSRC_ReprojectProbeHistory (0 for every probe while SSRC_ResetCache).
uint SSRC_GetProbeUpdateRayCount(int2 ProbeIndex)
{
    const int MaxWaves = SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE / WAVE_SIZE;
    const int BaseWaves = int(clamp(UB.SSRC_BaseUpdateRayWaves, 1u, uint(MaxWaves)));
    if (UB.SSRC_NoAdaptiveProbes != 0u)
        return uint(BaseWaves * WAVE_SIZE);

    // Naive strategy: allocate more rays for probes that failed in reprojection
    float Trust = g_RWProbeHistoryTrustTexture[uint2(ProbeIndex)];
    // NaN and negative values fail the first test: no usable history.
    Trust = Trust >= 0.0f ? min(Trust, 1.0f) : 0.0f;
    int Bonus = int(float(BaseWaves) + (1.0f - Trust) * float(MaxWaves - BaseWaves));
    if (UB.SSRC_ResetCache != 0u)
        Bonus = 0;
    return uint(min(WAVE_SIZE * max(1, Bonus), SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE));
}

[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void SSRC_AllocateProbeUpdateRays(uint3 DispatchThreadID : SV_DispatchThreadID)
{
    const uint DispatchID = DispatchThreadID.x;
    if (DispatchID >= uint(SSRC_GetTotalProbeCount()))
        return;
    // NOTE: the allocation number must be a multiple of WAVE_SIZE
    // NOTE: and no greater than SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE
    const int2 ProbeIndex = giProbeIndexFromLinear(DispatchID);
    // Invalid probe (only the linear depth of the header is read)
    if (GetScreenProbeLinearDepth(ProbeIndex) <= 0.0f)
    {
        g_RWProbeUpdateRayCountsBuffer[DispatchID] = 0u;
        return;
    }
    g_RWProbeUpdateRayCountsBuffer[DispatchID] = SSRC_GetProbeUpdateRayCount(ProbeIndex);
}

// ---------------------------------------------------------------------------------------------
// SSRC_SetRayCounts
// ---------------------------------------------------------------------------------------------
// After GIScanSum (over the whole buffers):
//   Requested = probe_update_ray_offsets[probes] (sum of the counts of this frame's probes)
//   PROBE_ALL_UPDATE_RAY_COUNT = RAY_TO_TRACE_COUNT_p = RAY_COUNT = min(Requested,
//     UB.MaxNumProbeUpdateRays)
//   STAT_PROBE_RAYS_REQUESTED += Requested (unclamped; compared with the cap on the CPU)
// The update rays reuse the ray queue from index 0 (the direct lighting rays are resolved by
// now), and
// UB.MaxNumProbeUpdateRays <= UB.MaxNumRays (validated), so every ray index below the clamped
// count is inside the ray queue, the ray lists and the probe update ray buffers.
[shader("compute")]
[numthreads(1, 1, 1)]
void SSRC_SetRayCounts()
{
    uint OffsetsLength = 0u;
    uint Stride = 0u;
    g_RWProbeUpdateRayOffsetsBuffer.GetDimensions(OffsetsLength, Stride);
    // probes <= max_num_probes < the buffer length (max_num_probes + 2), so the clamp never acts.
    const uint ProbeCount = min(uint(SSRC_GetTotalProbeCount()), OffsetsLength - 1u);
    const uint Requested = g_RWProbeUpdateRayOffsetsBuffer[ProbeCount];
    const uint Count = min(Requested, UB.MaxNumProbeUpdateRays);

    gCounters[GI_COUNTER_PROBE_ALL_UPDATE_RAY_COUNT] = Count;
    gCounters[GI_COUNTER_RAY_TO_TRACE_COUNT_0 + giProbeRayListParity()] = Count;
    gCounters[GI_COUNTER_RAY_COUNT] = Count;
    gCounters[GI_COUNTER_STAT_PROBE_RAYS_REQUESTED] += Requested;
}

// ---------------------------------------------------------------------------------------------
// SSRC_SampleProbeUpdateRays
// ---------------------------------------------------------------------------------------------
// Workgroup g = probe g (linear index; PG has one workgroup per probe), lane i draws rays
// RayRankBase + i for RayRankBase = 0, 32, ... < probe_update_ray_counts[g]; the global ray
// index is probe_update_ray_offsets[g] + rank.
//   1. Sample weights (r + g + b + 1e-4, sanitized texel) of the 64 octahedral texels of
//      probe_color[cur] and their exclusive prefix sums, in groupshared. probe_color[cur]
//      holds, for a probe with history (trust > 0), the radiance SSRC_ReprojectProbeHistory
//      reprojected from the previous frame's probes this frame; for a probe without history
//      (trust 0: the reprojection did not write it), the spatially filtered texels that the
//      previous frame's SSRC_FilterProbes stored into its probe_color[prev] (= this frame's
//      [cur]) for the probe of the same slot (uniform and adaptive). Before any such store the
//      copy is zero (resource creation), i.e. uniform weights.
//   2. Per ray: a texel by binary search on the prefix sums and a uniform point in it, mapped
//      to the probe's upper hemisphere (importance sampling, pdf = weight / sum * 64 / 2 pi,
//      treating the hemi-octahedral map as equal-area; the InvPdf-weighted estimate of a
//      hemisphere integral stays unbiased because the Jacobian cancels in E[1 / pdf] = 2 pi);
//      with SSRC_NoImportanceSampling a uniform hemisphere direction (pdf 1 / 2 pi) instead.
//   3. Ray index >= UB.MaxNumProbeUpdateRays: nothing is written. Otherwise:
//      probe_update_ray_probe[index / 32] = probe (written by the first lane), list p entry =
//      index, and either a ray to trace (direction, flags 0, UV position of the probe pixel,
//      probe_update_ray_direction, result InvPdf = 1 / pdf) or, for a pdf < 1e-3 or a
//      direction not strictly above the probe plane, a completed invalid ray (hit flag with
//      TMin 0, result InvPdf = 0).
// The ray offset and count are multiples of 32, so the 32 lanes of a wave hold one aligned
// block of ray indices: the capacity test is uniform in the wave and index / 32 is the same in every
// lane, which is why the first active lane writes the block's probe entry.
static const float MIN_PDF_TO_TRACE = 1e-3f;

groupshared float LocalOctahedronSampleWeight[SSRC_PROBE_TEXTURE_TEXEL_COUNT];
groupshared float LocalOctahedronSampleWeightPrefixSum[SSRC_PROBE_TEXTURE_TEXEL_COUNT];

float RadianceToSampleWeight(float3 Radiance)
{
    return dot(Radiance, float3(1.0f)) + 1e-4f;
}

#if (SSRC_PROBE_TEXTURE_TEXEL_COUNT % WAVE_SIZE) != 0
#error "SSRC_PROBE_TEXTURE_TEXEL_COUNT must be a multiple of WAVE_SIZE"
#endif
#if (SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE % WAVE_SIZE) != 0
#error "SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE must be a multiple of WAVE_SIZE"
#endif

[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void SSRC_SampleProbeUpdateRays(uint3 GroupThreadID : SV_GroupThreadID, uint3 GroupID3 : SV_GroupID)
{
    const float Epsilon = 1e-7f;
    const uint LocalID = GroupThreadID.x;
    const uint GroupID = GroupID3.x;
    const uint Parity = giProbeRayListParity();
    // We assume that ray count is always a multiple of WAVE_SIZE
    const uint ProbeIndex1 = GroupID;
    const int2 ProbeIndex = giProbeIndexFromLinear(ProbeIndex1);
    const uint RayCount = min(g_RWProbeUpdateRayCountsBuffer[ProbeIndex1], uint(SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE));
    const ProbeHeader Header = GetScreenProbeHeader(ProbeIndex);
    // Prepare probe local coordinate system
    const ONB ProbeBasis = buildONB(Header.Normal);
    const float3 ProbeTangent = ProbeBasis.u;
    const float3 ProbeBitangent = ProbeBasis.v;

    float SumSizeOctahedronOriginal = 0.0f;
    // Load octahedron sample weights
    {
        float SavedPrefixSum = 0.0f;
        for (uint BaseProbeTexelIndex = 0u; BaseProbeTexelIndex < uint(SSRC_PROBE_TEXTURE_TEXEL_COUNT);
             BaseProbeTexelIndex += uint(WAVE_SIZE))
        {
            const uint ProbeTexelIndex = BaseProbeTexelIndex + LocalID;
            const int2 ProbeTexelCoords = int2(int(ProbeTexelIndex % uint(SSRC_PROBE_TEXTURE_SIZE)),
                                               int(ProbeTexelIndex / uint(SSRC_PROBE_TEXTURE_SIZE)));
            const float4 RadianceDepth = GetScreenProbeOctahedronRadianceDepth(ProbeIndex, ProbeTexelCoords);
            // AreaCorrectionFactor = 1. NaN -> 0, clamp to [0, 65504] (every writer of
            // probe_color already sanitizes, so this is a guard).
            const float SampleWeight = RadianceToSampleWeight(sanitizeNonNeg(RadianceDepth.xyz, FP16_MAX));
            LocalOctahedronSampleWeight[ProbeTexelIndex] = SampleWeight;
            const float PrefixSum = WavePrefixSum(SampleWeight) + SavedPrefixSum;
            LocalOctahedronSampleWeightPrefixSum[ProbeTexelIndex] = PrefixSum;
            SavedPrefixSum = WaveReadLaneAt(PrefixSum + SampleWeight, WAVE_SIZE - 1);
        }
        SumSizeOctahedronOriginal = SavedPrefixSum;
    }
    GroupMemoryBarrierWithGroupSync();

    Random rng = makeRandom((GroupID * uint(WAVE_SIZE) + LocalID) ^ 0x718f3a21u, UB.SSRC_ProbeUpdateRaySampleSeed);
    const uint RayOffset = g_RWProbeUpdateRayOffsetsBuffer[ProbeIndex1];
    const uint ProbeUVPosition = packUnorm16x2(ScreenToUV(float2(Header.ScreenCoords) + 0.5f));

    // Allocate a number of rays to sample the probe octahedron (a multiple of WAVE_SIZE).
    // Unrolled with a constant bound and a RayRankBase < RayCount guard.
    [ForceUnroll]
    for (uint RayWave = 0u; RayWave < uint(SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE / WAVE_SIZE); RayWave++)
    {
        const uint RayRankBase = RayWave * uint(WAVE_SIZE);
        if (RayRankBase < RayCount)
        {
            const uint RayRank = RayRankBase + LocalID;
            const float u = rng.rand();
            const float2 u2 = rng.rand2();
            rng.rand(); // u3, unused; still drawn to keep the sequence

            // Sample probe octahedron
            const float U = u * SumSizeOctahedronOriginal;
            int L = 0;
            int R = SSRC_PROBE_TEXTURE_TEXEL_COUNT;
            for (int i = 0; i < SSRC_PROBE_TEXTURE_TEXEL_COUNT_L2; i++)
            {
                const int Mid = (L + R) / 2;
                if (LocalOctahedronSampleWeightPrefixSum[Mid] < U)
                    L = Mid;
                else
                    R = Mid;
            }
            float OctPdf = LocalOctahedronSampleWeight[L] / max(SumSizeOctahedronOriginal, Epsilon) *
                           float(SSRC_PROBE_TEXTURE_TEXEL_COUNT);
            const float2 TexelUV = u2;
            const int2 TexelCoords = int2(L % SSRC_PROBE_TEXTURE_SIZE, L / SSRC_PROBE_TEXTURE_SIZE);
            const float2 OctahedronUV = (TexelUV + float2(TexelCoords)) * (1.0f / float(SSRC_PROBE_TEXTURE_SIZE));
            float3 RayDirection = hemiOctahedron01ToUnitVectorA(OctahedronUV);
            RayDirection = RayDirection.x * ProbeTangent + RayDirection.y * ProbeBitangent + RayDirection.z * Header.Normal;
            // Convert from [0, 1]^2 to S^2 (AreaCorrectionFactor = 1)
            OctPdf = OctPdf * (1.0f / TWO_PI);

            float RayPdf = OctPdf;
            if (UB.SSRC_NoImportanceSampling != 0u)
            {
                RayPdf = uniformSampleHemispherePdf();
                RayDirection = uniformSampleHemisphere(u2);
                RayDirection = normalize(ProbeTangent * RayDirection.x + ProbeBitangent * RayDirection.y +
                                         Header.Normal * RayDirection.z);
            }
            // This must be checked otherwise there're precision issues
            const bool bValid = dot(RayDirection, Header.Normal) > 0.0f;
            const uint RayIndex = RayRank + RayOffset;

            // Rays past the probe update ray capacity are dropped.
            if (RayIndex < UB.MaxNumProbeUpdateRays)
            {
                if (WaveIsFirstLane())
                {
                    // Record the probe index for the (wave of) ray
                    g_RWProbeUpdateRayProbeBuffer[RayIndex / uint(WAVE_SIZE)] = packUint16x2(ProbeIndex);
                }
                // Setup ray to trace indirection list (for later compound tracing)
                WriteRayToTraceListEntry(Parity, RayIndex, RayIndex);
                if (RayPdf >= MIN_PDF_TO_TRACE && bValid)
                {
                    // A valid update ray is spawned
                    // Queue up for a ray trace (the origin is the probe position, not stored)
                    RayToTrace Ray = InitRayToTrace(UB.RT_MaxTraceDistance);
                    Ray.Direction = RayDirection;
                    WriteRayToTrace(int(RayIndex), Ray, false);
                    g_RWRayToTraceResultBuffer[RayIndex] = uint2(0u, 0u);
                    g_RWRayToTraceUVPositionBuffer[RayIndex] = ProbeUVPosition;
                    // Keep extra data for later probe update
                    g_RWProbeUpdateRayDirectionBuffer[RayIndex] = packNormal(RayDirection);
                    ProbeUpdateRayResult Result;
                    Result.bBypass = false;
                    Result.Radiance = float3(0.0f);
                    Result.InvPdf = 1.0f / RayPdf;
                    WriteProbeUpdateRayResult(int(RayIndex), Result);
                }
                else
                {
                    // Invalid ray, mark it as completed with TMin 0 (invalid)
                    WriteRayTraceFlags(int(RayIndex), true, 0.0f);
                    g_RWRayToTraceResultBuffer[RayIndex] = uint2(0u, 0u);
                    // Makes no contribution and is invalid
                    ProbeUpdateRayResult Result;
                    Result.bBypass = false;
                    Result.Radiance = float3(0.0f);
                    // InvPdf == 0 indicates that the ray is invalid
                    Result.InvPdf = 0.0f;
                    WriteProbeUpdateRayResult(int(RayIndex), Result);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// TraceRaysInScreenSpaceForSSRC (body in gi_ssrt traceRaysInScreenSpace<MODE_SSRC>)
// ---------------------------------------------------------------------------------------------
// Indirect PR_SSRT (ceil(PROBE_ALL_UPDATE_RAY_COUNT / 32) groups, written by
// GIGenerateDispatchIndirect). One thread per entry of ray list p (the identity list of
// SSRC_SampleProbeUpdateRays, RAY_TO_TRACE_COUNT_p = PROBE_ALL_UPDATE_RAY_COUNT). The origin
// is the probe's world position, pushed along the
// G-buffer normal at its screen position (GetScreenTraceBiasedOrigin) and traced against the
// near HZB for at most UB.SSRT_MaxTraceDistance. Every ray whose biased origin is on screen gets
// ray_to_trace_flags rewritten:
//   hit     hit bit + distance from the biased origin. If the hit also reprojects into the
//           previous frame, probe_update_ray_result takes the radiance of
//           history_diffuse_radiance_without_emission (unless II_EnvironmentOnly) and bBypass;
//           InvPdf is kept. CompactRayTraces drops the ray.
//   no hit  TMin = continuation distance (last visible distance minus the backward bias):
//           TraceProbeUpdateRays resumes there, from the unbiased probe position.
// arg1 = 1 (use_ssrt off): the kernel returns before touching the ray. SSRC_SampleProbeUpdateRays
// wrote every valid ray as not hit with TMin 0 and every invalid one as hit with TMin 0, so the
// compaction hands every valid ray to ray query and the invalid ones stay resolved.
// An invalid ray of SSRC_SampleProbeUpdateRays (pdf < 1e-3 or a direction on the probe plane;
// InvPdf 0) is skipped like in the arg1 = 1 mode and stays resolved: its
// ray_to_trace_direction is stale (left by the direct lighting rays, whose queue indices come
// from atomics), so tracing it would make runs differ through the hash grid.
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void TraceRaysInScreenSpaceForSSRC(uint3 DispatchThreadID : SV_DispatchThreadID)
{
    traceRaysInScreenSpace<MODE_SSRC>(DispatchThreadID.x, pc.arg0, pc.arg1 != 0u);
}

// ---------------------------------------------------------------------------------------------
// TraceProbeUpdateRays
// ---------------------------------------------------------------------------------------------
// Indirect PR_TRACE (ceil(RAY_TO_TRACE_COUNT_p / 32) groups, written by
// GIGenerateDispatchIndirect). One thread per entry of ray list p, the compacted list (the rays
// the screen trace did not resolve; every valid ray when use_ssrt is off). Body: gi_raytrace
// traceRays<MODE_SSRC, true> (origin = probe position, TMin from the flags,
// TMax = UB.RT_MaxTraceDistance, closest hit with FORCE_OPAQUE):
//   hit   ray_to_trace_flags = hit bit + hit distance; ray_to_trace_result =
//         (PackCachedMaterial(albedo, roughness), packNormal(geometric normal))
//   miss  ray_to_trace_flags = UB.RT_MaxTraceDistance without the hit bit
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void TraceProbeUpdateRays(uint3 DispatchThreadID : SV_DispatchThreadID)
{
    traceRays<MODE_SSRC, true>(DispatchThreadID.x, pc.arg0);
}

// ---------------------------------------------------------------------------------------------
// SSRC_ResolveRayDepths
// ---------------------------------------------------------------------------------------------
// Indirect PR_DEPTH (ceil(PROBE_ALL_UPDATE_RAY_COUNT / 32) groups, written by
// GIGenerateDispatchIndirect). One thread per update ray, ray index = thread index
// (SSRC_SampleProbeUpdateRays laid the rays out in that order), bounded by gCounters[RAY_COUNT],
// which SSRC_SetRayCounts set to PROBE_ALL_UPDATE_RAY_COUNT:
//   probe_update_ray_depth[ray] = flags hit bit ? flags distance : UB.RT_MaxTraceDistance
// i.e. the screen trace hit distance (from its biased origin), the ray query hit distance (from
// the probe position), 0 for an invalid ray, or UB.RT_MaxTraceDistance for a miss.
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void SSRC_ResolveRayDepths(uint3 DispatchThreadID : SV_DispatchThreadID)
{
    const int RayIndex = int(DispatchThreadID.x);
    if (uint(RayIndex) >= gCounters[GI_COUNTER_RAY_COUNT])
        return; // Same as PROBE_ALL_UPDATE_RAY_COUNT
    RayToTrace Ray = FetchRayToTrace(RayIndex, UB.RT_MaxTraceDistance, false);
    g_RWProbeUpdateRayDepthBuffer[uint(RayIndex)] = Ray.bHit ? Ray.RayTMin : UB.RT_MaxTraceDistance;
}

// ---------------------------------------------------------------------------------------------
// SSRC_ResolveHitLightingFromScreenHistory
// ---------------------------------------------------------------------------------------------
// Indirect PR_SCREEN_HISTORY (ceil(RAY_TO_TRACE_COUNT_p / 32) groups, written by
// GIGenerateDispatchIndirect). One thread per entry of ray list p, the compacted list traced by
// TraceProbeUpdateRays (the rays the screen trace did not resolve; every valid ray while
// use_ssrt is off). Ray.RayTMin is the ray query hit distance from the
// probe position, so the hit is probe position + direction x RayTMin.
//   hit, reprojectable   the hit projects into the previous frame's view (w > 0, NDC xy in
//                        [-1, 1], z in [0, 1]) onto a texel with geometry (G_zdepth[prev] <= 1)
//                        whose normal G_normal[prev] has dot > 0.5 with the hit normal and whose
//                        linear depth is within 5 % of the hit's: probe_update_ray_result takes
//                        history_diffuse_radiance_without_emission of that texel (unless
//                        II_EnvironmentOnly) and bBypass; InvPdf is kept. Not shaded further.
//   other hits           appended to probe_update_ray_hit_shade_list (PROBE_HIT_SHADE_COUNT,
//                        cleared by GIClearCounters) for the hit shading kernels
//                        (SSRC_SampleLightRays .. SSRC_ResolveProbeUpdateRayRadianceFromCells).
//                        bBypass is set as well when the hit is closer to the probe than the
//                        hash grid cell size at the probe (GI-1.0: no cache for short rays,
//                        against light leaking through the cache filter);
//                        SSRC_ResolveHitDirectLightingFromTraceResult then writes the ray's own
//                        direct light result.
//   miss                 probe_update_ray_result = sky radiance (EvaluateSkyRadiance, the
//                        constant sky_radiance) and bBypass: the sky is indirect light here.
//
// Notes:
//   - Uniform control flow for the wave operations: lanes past the count do not return early,
//     every lane reaches the append, with bShade as the ballot predicate (as CompactRayTraces),
//     so the list does not depend on how divergent lanes reconverge. The InterlockedAdd is
//     skipped for a wave without entries.
//   - The history texel int2(HistoryScreenPosition + 0.5) can be W or H at the right / bottom
//     edge; out of bounds loads are undefined in Vulkan, so such a hit is not reprojected.
//   - A hit shade entry is written only below UB.MaxNumProbeUpdateRays (the list capacity).
//     Never reached: the entries are a subset of list p, whose count the PR_SCREEN_HISTORY
//     generate call clamped and which holds probe update rays only
//     (<= PROBE_ALL_UPDATE_RAY_COUNT <= MaxNumProbeUpdateRays).
//   - Only the probe position is read from the probe header. SSRC_SampleLightRays rebuilds the
//     hit position and view direction from probe_update_ray_depth / _direction, so they are
//     not stored here.
//   - EvaluateSkyRadiance ignores its arguments (constant sky).

// True if the hit of probe update ray RayIndex (Ray.Origin = probe position, Ray.RayTMin = hit
// distance) reprojects onto a matching previous-frame texel; the ray's result then holds that
// texel's history radiance and bBypass.
bool giResolveHitFromScreenHistory(CameraDescription C, int RayIndex, RayToTrace Ray)
{
    const float3 HitWorldPosition = Ray.Origin + Ray.Direction * Ray.RayTMin;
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
    const uint2 PackedHitResult = g_RWRayToTraceResultBuffer[uint(RayIndex)];
    const float3 HitNormal = unpackNormal(PackedHitResult.y);
    const float HistoryDepth = ZDepthToLinear(C, HistoryZDepth);
    const float PreviousDepth = ZDepthToLinear(C, PreviousHomogeneous.z);
    const bool bNormalVisible = dot(HistoryNormal, HitNormal) > 0.5f;
    // Both depths are >= the near plane (z in [0, 1]), so the denominator is > 0.
    const bool bDepthVisible = abs(HistoryDepth - PreviousDepth) / max(PreviousDepth, HistoryDepth) < 5e-2f;
    if (!(bNormalVisible && bDepthVisible))
        return false;

    // The irradiance is directly attained from reprojected history radiance.
    // The radiance has been multiplied by BRDF. So no need to do shading again.
    const float3 HistoryRadiance = g_HistoryDiffuseRadianceWithoutEmission.Load(Location).xyz;
    ProbeUpdateRayResult Result = FetchProbeUpdateRayResult(RayIndex);
    if (UB.II_EnvironmentOnly == 0u)
        Result.Radiance = HistoryRadiance;
    Result.bBypass = true;
    WriteProbeUpdateRayResult(RayIndex, Result);
    return true;
}

[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void SSRC_ResolveHitLightingFromScreenHistory(uint3 DispatchThreadID : SV_DispatchThreadID)
{
    const uint DispatchID = DispatchThreadID.x;
    const uint Parity = giProbeRayListParity();
    const bool bActive = DispatchID < GetRayToTraceCount(Parity);
    const int RayIndex = bActive ? int(FetchRayToTraceListEntry(Parity, DispatchID)) : 0;
    RayToTrace Ray = InitRayToTrace(UB.RT_MaxTraceDistance);
    if (bActive)
        Ray = FetchRayToTrace(RayIndex, UB.RT_MaxTraceDistance, false);
    CameraDescription C = GetCameraDescription();

    // Whether we should bypass the second level radiance cache.
    bool bBypass = false;
    if (bActive && Ray.bHit)
    {
        // The origin of a probe update ray is its probe's position (not stored in the queue)
        Ray.Origin = GetScreenProbePosition(GetProbeUpdateRayProbeIndex(RayIndex));
        bBypass = giResolveHitFromScreenHistory(C, RayIndex, Ray);
    }

    // Queue up all hits that failed in reprojection and require direct lighting shading
    // (one atomic per wave, uniform control flow).
    const bool bShade = bActive && Ray.bHit && !bBypass;
    const uint HitCountNoBypass = WaveActiveCountBits(bShade);
    const uint HitRank = WavePrefixCountBits(bShade);
    uint HitCountListOffset = 0u;
    if (WaveIsFirstLane() && HitCountNoBypass > 0u)
        InterlockedAdd(gCounters[GI_COUNTER_PROBE_HIT_SHADE_COUNT], HitCountNoBypass, HitCountListOffset);
    HitCountListOffset = WaveReadLaneFirst(HitCountListOffset);

    if (bShade)
    {
        const uint ShadeHitIndex = HitCountListOffset + HitRank;
        if (ShadeHitIndex < UB.MaxNumProbeUpdateRays)
            g_RWProbeUpdateRayHitShadeListBuffer[ShadeHitIndex] = uint(RayIndex);
        // According to GI1.0, bypass the cache when the ray length from
        // primary vertex to secondary vertex is less than hash grid cell size.
        // (Avoid light leaking though cache filtering)
        const float CellSize = HashGrids_GetCellSize(Ray.Origin);
        if (Ray.RayTMin < CellSize)
        {
            ProbeUpdateRayResult Result = FetchProbeUpdateRayResult(RayIndex);
            Result.bBypass = true;
            WriteProbeUpdateRayResult(RayIndex, Result);
        }
    }
    else if (bActive && !Ray.bHit)
    {
        // A miss indicates that the ray has reached the sky
        // Sample the sky radiance and store it in the result buffer
        // Note: sky radiance is considered as an indirect lighting source
        // due to it's low frequency and high coherence nature
        ProbeUpdateRayResult Result = FetchProbeUpdateRayResult(RayIndex);
        Result.Radiance = EvaluateSkyRadiance(-Ray.Direction);
        Result.bBypass = true;
        WriteProbeUpdateRayResult(RayIndex, Result);
    }
}

// ---------------------------------------------------------------------------------------------
// SSRC_SampleLightRays
// ---------------------------------------------------------------------------------------------
// Indirect PR_SAMPLE_LIGHT (ceil(PROBE_HIT_SHADE_COUNT / 32) groups, written by its
// GIGenerateDispatchIndirect call, which also copied HASH_ACTIVE_TILE_COUNT_{FrameParity} into
// HASH_ACTIVE_TILE_COUNT_BEFORE_ALLOC and cleared RAY_TO_TRACE_COUNT_p). One thread per hit
// shade entry i (probe update ray r = list[i]):
//   1. Secondary vertex: P = probe position + direction x probe_update_ray_depth (both from the
//      probe update ray buffers), view direction V = -direction, normal = the hit normal of
//      ray_to_trace_result.y flipped to face V (a grazing hit may store a normal with
//      dot(n, direction) slightly > 0), P += normal x II_SecondaryVertexNormalOffset.
//   2. Light sample: every light of P's light grid cell gets one sample from
//      SampleLightDiffuseWithCosineWeight (rng.rand2(); the sky is sampled too, unlike the
//      direct lighting of primary vertices); samples with Pdf > 0.01 enter a streaming reservoir
//      with weight log2(rgbAverage(Radiance / Pdf) + 1); the kept sample's contribution is
//      Radiance x GridReservoirWeight x sum / (Pdf x weight).
//   3. Hash grid: HashGrids_AllocateTile(P, V, depth) finds or claims the bucket slot of P's
//      cell key and, for a new slot, pops a tile from the free list (appended to
//      active_tile_list[FrameParity], queued for SSRC_FilterHashGrids) ->
//      resolve_bucket_and_cell_offset[r] = PackBucketSlotAndCellOffset(slot, cell). Free list
//      empty: the slot's tile index is set to INVALID_U32, the slot comes back as INVALID_U32
//      and the packed value is all ones, so SSRC_ResolveHitDirectLightingFromTraceResult and
//      SSRC_ResolveProbeUpdateRayRadianceFromCells neither write nor read the cache for this
//      hit; the failure was already added to STAT_TILE_ALLOC_FAILED by HashGrids_AllocateTile
//      (once per failed call, wave-aggregated), so it is not counted again here.
//   4. One shadow ray per entry, appended with one atomic per wave to RAY_TO_TRACE_COUNT_p
//      (no list entry: TraceShadowRaysNoIndirection and
//      SSRC_ResolveHitDirectLightingFromTraceResult use ray index = thread index): ray queue
//      direction, origin P, flags 0 (TMin 0, not hit) or, without a light sample, hit with
//      TMin 0 (invalid, never traced); DI ray buffers: occlusion threshold
//      d = |light point - P| (sky: RT_MaxTraceDistance, 0 for an invalid ray), contribution
//      (fp16 x 4, A = 1) and r.
// Rays and DI entries reuse indices from 0, overwriting the probe update rays' ray queue
// entries (direction, flags, origin) at those indices: their depths are in
// probe_update_ray_depth since SSRC_ResolveRayDepths, and ray_to_trace_result (hit material,
// normal), which SSRC_ResolveHitDirectLightingFromTraceResult still reads per probe update ray,
// is written neither here nor by TraceShadowRaysNoIndirection.
//
// Notes:
//   - Uniform control flow for the append (WaveActiveCountBits / WavePrefixCountBits /
//     WaveIsFirstLane / WaveReadLaneFirst with bActive as the predicate); lanes past the count
//     do not return early.
//   - The light loop runs over the lane's own NumGridLights.
//   - P outside every light grid cascade (LightGrid_GetGridIndex invalid): no light, reservoir
//     weight 0, and the grid buffers are not indexed with the invalid index.
//   - Every 1 / Pdf and 1 / weight is guarded: kept samples have Pdf > 0.01 and a weight
//     > max(LightGrid_MinResampleWeightForDirectIllumiation, 0).
//   - An invalid shadow ray gets the hit normal as its direction instead of the zero vector
//     (whose octahedral encoding is NaN); it is never traced or read.
//   - A ray is written only below UB.MaxNumProbeUpdateRays (<= UB.MaxNumRays and the DI ray
//     capacity max(W x H, max_num_probe_update_rays)). Never reached: there is one ray per
//     hit shade entry and PROBE_HIT_SHADE_COUNT <= MaxNumProbeUpdateRays. These rays are not
//     added to STAT_RAYS_REQUESTED: this batch can never be clamped, and the CPU compares that
//     counter's frame total with the ray queue capacity, which assumes a single batch (the
//     direct lighting rays are resolved before the probe rays reuse the queue from index 0).
//   - The light sampler takes the hit normal (gi_lightgrid).
//   - fp16: packFp16NonNeg (NaN -> 0, clamp to [0, 65504]).
//   - Random seed (determinism): makeRandom(r ^ 0xa18b71c0, FrameIndex) with r = the probe
//     update ray index, not the hit shade list position i. SSRC_ResolveHitLightingFromScreenHistory
//     fills the list with wave-aggregated atomics, so the position of a hit changes from run to
//     run.
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void SSRC_SampleLightRays(uint3 DispatchThreadID : SV_DispatchThreadID)
{
    const uint DispatchID = DispatchThreadID.x;
    const uint Parity = giProbeRayListParity();
    const bool bActive = DispatchID < gCounters[GI_COUNTER_PROBE_HIT_SHADE_COUNT];

    uint ProbeUpdateRayIndex = 0u;
    float3 HitPosition = float3(0.0f);
    float3 NewRayDirection = float3(0.0f, 0.0f, 1.0f);
    float OcclusionThreshold = 0.0f;
    float3 SampleContribution = float3(0.0f);
    bool bValidRay = false;
    if (bActive)
    {
        ProbeUpdateRayIndex = g_RWProbeUpdateRayHitShadeListBuffer[DispatchID];
        const int2 ProbeIndex = GetProbeUpdateRayProbeIndex(int(ProbeUpdateRayIndex));
        const float ProbeUpdateRayDepth = g_RWProbeUpdateRayDepthBuffer[ProbeUpdateRayIndex];
        const float3 ProbeUpdateRayDirection = unpackNormal(g_RWProbeUpdateRayDirectionBuffer[ProbeUpdateRayIndex]);
        HitPosition = ProbeUpdateRayDirection * ProbeUpdateRayDepth + GetScreenProbePosition(ProbeIndex);
        const float3 HitViewDirection = -ProbeUpdateRayDirection;
        // Till now rays to be traced have identical indices with the probe update rays.
        // After this kernel, rays to be traced are re-assigned shadow rays for DI calculation.
        const uint2 PackedHitResult = g_RWRayToTraceResultBuffer[ProbeUpdateRayIndex];
        float3 HitNormal = unpackNormal(PackedHitResult.y);
        if (dot(HitNormal, HitViewDirection) < 0.0f)
        {
            HitNormal = -HitNormal;
        }
        // Offset the hit position to avoid self-intersection
        HitPosition += HitNormal * UB.II_SecondaryVertexNormalOffset;

        // Sample lights using light grid
        const uint4 GridIndex = LightGrid_GetGridIndex(HitPosition);
        const bool bInLightGrid = !IsInvalid(GridIndex.w);
        const uint GridIndex1 = bInLightGrid ? LightGrid_GetGridIndex1(GridIndex) : 0u;
        const float GridReservoirWeight = bInLightGrid ? g_LightGrid_GridReservoirWeightBuffer[GridIndex1] : 0.0f;
        const uint NumGridLights = bInLightGrid ? g_LightGrid_GridLightCountBuffer[GridIndex1] : 0u;
        const uint LightGridListOffset = bInLightGrid ? g_LightGrid_GridLightListOffsetBuffer[GridIndex1] : 0u;

        float SampledLightResampleWeight = 0.0f;
        float SumResampleWeights = 0.0f;
        LightSample ReservedSample = MakeEmptyLightSample();
        // Seeded by the probe update ray index, not by the hit shade list position DispatchID:
        // the list order comes from atomics and changes between runs.
        Random rng = makeRandom(ProbeUpdateRayIndex ^ 0xa18b71c0u, uint(UB.FrameIndex));
        float U = rng.rand();
        // Sample grid lights using luminance as the weight
        for (uint i = 0u; i < NumGridLights; i++)
        {
            const float2 u2 = rng.rand2();
            const uint LightIndex = g_LightGrid_GridLightListBuffer[LightGridListOffset + i];
            if (IsInvalid(LightIndex))
                continue;
            const Light L = FetchLightHeader(LightIndex);
            // We have to produce a full sample of the light to accurately estimate the light contribution
            const GILightData Details = FetchLightDetails(LightIndex);
            // Note: the returned sample is already cosine weighted (receiver cosine term included, but bsdf is not included)
            const LightSample Sample = SampleLightDiffuseWithCosineWeight(HitPosition, HitNormal, L.Type, Details, u2);
            // We assume that secondary vertices are always diffuse. Also, clip the samples with low pdf (potential fireflies).
            if (Sample.IsValid() && Sample.Pdf > 0.01f)
            {
                const float LightGridWeight = 1.0f; // log2(EstimateLightGridContribution(L, GridMin, GridSize) + 1);
                // Perception based weight (log (x + c))
                const float LightCurrWeight = log2(rgbAverage(Sample.Radiance / Sample.Pdf) + 1.0f);
                // RIS
                const float ResampleWeight = LightCurrWeight / max(LightGridWeight, 1e-7f);
                if (ResampleWeight > UB.LightGrid_MinResampleWeightForDirectIllumiation && ResampleWeight > 0.0f)
                {
                    const float NewSumResampleWeights = SumResampleWeights + ResampleWeight;
                    const float CurrentLightU = ResampleWeight / NewSumResampleWeights;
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

        // Allocate an hash grid cache cell for the hit position
        // (Only points outside of the screen are cached in the hash grid cache)
        // Store indirections
        uint BucketSlotIndex = INVALID_U32;
        uint2 CellOffset;
        HashGrids_AllocateTile(HitPosition, HitViewDirection, ProbeUpdateRayDepth, BucketSlotIndex, CellOffset);
        // Probe update ray results should be resolved from this cell (all ones: no cell)
        g_RWProbeUpdateRayResolveBucketAndCellOffsetBuffer[ProbeUpdateRayIndex] =
            PackBucketSlotAndCellOffset(BucketSlotIndex, CellOffset);

        // Spawn shadow ray
        bValidRay = ReservedSample.IsValid() && SampledLightResampleWeight > 0.0f;
        NewRayDirection = HitNormal; // invalid ray: never traced
        if (bValidRay)
        {
            // Calculate the real sample contribution.
            // Resampling results in poor visual quality. So no RIS.
            // We just use a simple approximation (GridReservoirWeight) to compensate for all
            // the lights overflowing the grid.
            SampleContribution = ReservedSample.Radiance * (GridReservoirWeight * SumResampleWeights /
                                                            (ReservedSample.Pdf * SampledLightResampleWeight));
            if (IsInfinitelyFarLightType(ReservedSample.LightType))
            {
                NewRayDirection = ReservedSample.Position;
                OcclusionThreshold = UB.RT_MaxTraceDistance;
            }
            else
            {
                NewRayDirection = normalize(ReservedSample.Position - HitPosition);
                OcclusionThreshold = length(ReservedSample.Position - HitPosition);
            }
        }
    }

    // Allocate rays: one per active lane, one atomic per wave, uniform control flow.
    const uint NewRayWarpCount = WaveActiveCountBits(bActive);
    const uint NewRayWarpRank = WavePrefixCountBits(bActive);
    uint NewRayIndexBase = 0u;
    if (WaveIsFirstLane() && NewRayWarpCount > 0u)
        InterlockedAdd(gCounters[GI_COUNTER_RAY_TO_TRACE_COUNT_0 + Parity], NewRayWarpCount, NewRayIndexBase);
    NewRayIndexBase = WaveReadLaneFirst(NewRayIndexBase);
    const uint NewRayIndex = NewRayIndexBase + NewRayWarpRank;

    // Capacity guard (never reached, see above)
    if (bActive && NewRayIndex < UB.MaxNumProbeUpdateRays)
    {
        // Write ray to memory for HWRT
        RayToTrace NewRay = InitRayToTrace(UB.RT_MaxTraceDistance);
        NewRay.Direction = NewRayDirection;
        NewRay.Origin = HitPosition;
        if (!bValidRay)
        {
            // Mark the ray as invalid
            NewRay.bHit = true;
            NewRay.RayTMin = 0.0f;
        }
        WriteRayToTrace(int(NewRayIndex), NewRay, true);
        // No need to write ray to trace indirections (no compound tracing)
        // Keep in mind the occulusion threshold for direct illumination visibility testing
        g_RWDirectIlluminationRayOcclusionThresholdBuffer[NewRayIndex] = OcclusionThreshold;
        // Store the sample contribution for direct illumination (if it passed the visibility test)
        g_RWDirectIlluminationRayContributionBuffer[NewRayIndex] = packFp16NonNeg(float4(SampleContribution, 1.0f));
        // Trace results are used to shade the hit of a probe update ray. Store indirections
        g_RWDirectIlluminationRayProbeUpdateRayIndexBuffer[NewRayIndex] = ProbeUpdateRayIndex;
    }
}

// ---------------------------------------------------------------------------------------------
// Shadow test distance of a probe hit shadow ray
// ---------------------------------------------------------------------------------------------
// d x lerp(DI_OcclusionThresholdMinFactor, DI_OcclusionThresholdMaxFactor, Noise), d = the
// occlusion threshold stored by SSRC_SampleLightRays, Noise = rng.rand() of
// makeRandom(r ^ 0x81c61f7e, FrameIndex), r = the probe update ray of shadow ray RayIndex
// (direct_illumination_ray_probe_update_ray_index, written by SSRC_SampleLightRays). The seed
// is not RayIndex itself: SSRC_SampleLightRays assigns the shadow ray's queue index with a
// wave-aggregated atomic, which changes between runs.
// The ray is unoccluded when its ray_to_trace_flags distance exceeds this value.
// TraceShadowRaysNoIndirection traces exactly up to it and
// SSRC_ResolveHitDirectLightingFromTraceResult compares against it; both call this function, so
// the two agree bit for bit (as GetDIShadowTestDistance in gi_direct).
float GetSSRCShadowTestDistance(int RayIndex)
{
    float Threshold = g_RWDirectIlluminationRayOcclusionThresholdBuffer[uint(RayIndex)];
    const uint Seed = g_RWDirectIlluminationRayProbeUpdateRayIndexBuffer[uint(RayIndex)] ^ 0x81c61f7eu;
    Random rng = makeRandom(Seed, uint(UB.FrameIndex));
    const float Noise = rng.rand();
    return Threshold * lerp(UB.DI_OcclusionThresholdMinFactor, UB.DI_OcclusionThresholdMaxFactor, Noise);
}

// ---------------------------------------------------------------------------------------------
// TraceShadowRaysNoIndirection
// ---------------------------------------------------------------------------------------------
// Indirect PR_SHADOW (ceil(RAY_TO_TRACE_COUNT_p / 32) groups, written by
// GIGenerateDispatchIndirect). Ray index = thread index (no list), bounded by
// RAY_TO_TRACE_COUNT_p (the shadow rays of SSRC_SampleLightRays). Origin and direction from the
// ray queue (the origin was stored, bFetchOrigin = true), TMin from ray_to_trace_flags (0). An
// invalid ray (hit with TMin 0: no light sample) is not traced and keeps its flags. Traced with
// giTraceOccluded (FORCE_OPAQUE | ACCEPT_FIRST_HIT_AND_END_SEARCH, no culling, mask 0xff):
//   occluded     hit bit + distance of the accepted hit (<= the shadow test distance)
//   unoccluded   no hit bit, UB.RT_MaxTraceDistance (> the test distance)
// so the test "!bHit || test distance < flags distance" of
// SSRC_ResolveHitDirectLightingFromTraceResult decides the visibility. ray_to_trace_result is
// not written (the resolve reads the probe update rays' hit materials there).
//
// Notes:
//   - The trace ends at the shadow test distance GetSSRCShadowTestDistance (d x 0.97 .. 0.99),
//     as TraceShadowRays (gi_direct): an accept-first-hit query reports an arbitrary hit, which
//     could be the light itself (at d), so the segment ends at the test distance; any hit on it
//     occludes.
//   - No back-face culling (VKSRT walls and emitters are two-sided). The origin is already
//     offset along the hit normal by II_SecondaryVertexNormalOffset (SSRC_SampleLightRays), and
//     kept light samples lie above the hit plane.
//   - The test distance noise is seeded by the ray's probe update ray index, not by the ray
//     index (see GetSSRCShadowTestDistance).
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void TraceShadowRaysNoIndirection(uint3 DispatchThreadID : SV_DispatchThreadID)
{
    const uint Parity = giProbeRayListParity();
    const int RayIndex = int(DispatchThreadID.x);
    if (uint(RayIndex) >= GetRayToTraceCount(Parity))
        return;
    RayToTrace Ray = FetchRayToTrace(RayIndex, UB.RT_MaxTraceDistance, true);
    // Early out if the ray is invalid
    if (!Ray.IsValid())
        return;

    const float ShadowTestDistance = GetSSRCShadowTestDistance(RayIndex);
    float HitDistance;
    const bool bHit = giTraceOccluded(Ray.Origin, Ray.Direction, Ray.RayTMin, ShadowTestDistance, HitDistance);

    // Write the result to the output buffer
    WriteRayTraceFlags(RayIndex, bHit, bHit ? HitDistance : Ray.RayTMax);
}

// ---------------------------------------------------------------------------------------------
// SSRC_ResolveHitDirectLightingFromTraceResult
// ---------------------------------------------------------------------------------------------
// Indirect PR_RESOLVE_DI (ceil(RAY_TO_TRACE_COUNT_p / 32) groups, written by
// GIGenerateDispatchIndirect). Ray index = thread index (no indirection), bounded by
// RAY_TO_TRACE_COUNT_p; r = the
// probe update ray of shadow ray i (DI ray buffer):
//   Radiance   valid ray: contribution x visible x EvaluateLambertian(albedo), visible =
//              !bHit || GetSSRCShadowTestDistance(i) < flags distance, albedo = the cached hit
//              material of r (ray_to_trace_result[r].x, giIndirectDiffuseAlbedo: the diffuse
//              albedo, the averaged Fresnel term for metal and glass, 0 for emitters). Invalid
//              ray (no light sample): 0. Lambertian only for secondary vertices.
//   cache      resolve_bucket_and_cell_offset[r] valid and the slot's tile index valid: the tile
//              is touched (timestamp = FrameIndex + 1; queued once per frame on
//              update_tile_list / HASH_UPDATE_TILE_COUNT for SSRC_FilterHashGrids) and Radiance
//              is added to the mip0 cell's update_cell_value_X with
//              HashGrids_AccumulateSamplesToCell: NaN -> 0, max(c, 0),
//              min(c, secondary_vertex_radiance_clamp) per channel, then round-half-up(c x 2048)
//              atomic adds after the sample count, which caps the adds at
//              HashGrids_MaxSamplesPerCellPerFrame per cell. A hit without a light sample still
//              adds a sample of 0.
//   result     r's bBypass set (short ray, see SSRC_ResolveHitLightingFromScreenHistory):
//              probe_update_ray_result[r].Radiance = Radiance (unless II_EnvironmentOnly),
//              unclamped.
// The CC after SSRC_ClearNewHashGridTileCells ordered the clear of this frame's new tiles
// before these adds; the CC after this dispatch orders them before SSRC_FilterHashGrids.
//
// Notes:
//   - The shadow test distance comes from GetSSRCShadowTestDistance, shared with
//     TraceShadowRaysNoIndirection.
//   - The slot's tile index is also range checked (< HashGrids_MaxNumTiles) before it addresses
//     the cell buffers; SSRC_ReInsertHashGridTiles and SSRC_SampleLightRays only ever write
//     valid indices or INVALID_U32.
//   - The clamp to II_SecondaryVertexRadianceClamping is done by
//     HashGrids_AccumulateSamplesToCell.
//   - The contribution is decoded with unpackFp16x4 and is finite and non-negative
//     (packFp16NonNeg in SSRC_SampleLightRays).
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void SSRC_ResolveHitDirectLightingFromTraceResult(uint3 DispatchThreadID : SV_DispatchThreadID)
{
    const uint Parity = giProbeRayListParity();
    const int RayIndex = int(DispatchThreadID.x); // No indirection
    if (uint(RayIndex) >= GetRayToTraceCount(Parity))
        return;
    const RayToTrace Ray = FetchRayToTrace(RayIndex, UB.RT_MaxTraceDistance, false);
    const uint ProbeUpdateRayIndex = g_RWDirectIlluminationRayProbeUpdateRayIndexBuffer[uint(RayIndex)];

    float3 Radiance = float3(0.0f);
    if (Ray.IsValid())
    {
        const float ShadowTestDistance = GetSSRCShadowTestDistance(RayIndex);
        Radiance = unpackFp16x4(g_RWDirectIlluminationRayContributionBuffer[uint(RayIndex)]).xyz;
        Radiance *= (!Ray.bHit || (ShadowTestDistance < Ray.RayTMin)) ? 1.0f : 0.0f;

        // Shadow ray tracing will not overwrite RayToTraceResultBuffer.
        const GIMaterial M = UnpackCachedMaterial(g_RWRayToTraceResultBuffer[ProbeUpdateRayIndex].x);
        // Lambertian only for secondary vertices
        Radiance *= EvaluateLambertian(M.Albedo);
    }

    // Accumulate the radiance to the hash grid cell
    uint BucketSlotIndex = INVALID_U32;
    uint2 CellOffset;
    UnpackBucketSlotAndCellOffset(g_RWProbeUpdateRayResolveBucketAndCellOffsetBuffer[ProbeUpdateRayIndex],
                                  BucketSlotIndex, CellOffset);
    if (IsValid(BucketSlotIndex))
    {
        const uint TileIndex = g_HashGrids_BucketTileIndexBuffer[BucketSlotIndex];
        if (IsValid(TileIndex) && TileIndex < UB.HashGrids_MaxNumTiles)
        {
            // Update tile timestamp and queue it up for update.
            HashGrids_TouchTile(TileIndex);
            const uint CellIndex = HashGrids_GetCellIndex(TileIndex, CellOffset);
            const uint CompactCellIndex = HashGrids_CellIndexToCompactCellIndex(CellIndex);
            // Clamp the outliers (due to inadequate light sampling): inside the accumulation
            HashGrids_AccumulateSamplesToCell(CompactCellIndex, Radiance);
        }
    }
    // Bypass the hash grid cache for the probe update ray if required
    ProbeUpdateRayResult Result = FetchProbeUpdateRayResult(int(ProbeUpdateRayIndex));
    // Bypass hash grid cache, directly transfer radiance from DI results
    if (Result.bBypass)
    {
        if (UB.II_EnvironmentOnly == 0u)
        {
            Result.Radiance = Radiance;
        }
        WriteProbeUpdateRayResult(int(ProbeUpdateRayIndex), Result);
    }
}

// ---------------------------------------------------------------------------------------------
// SSRC_ResolveProbeUpdateRayRadianceFromCells
// ---------------------------------------------------------------------------------------------
// Indirect PR_RESOLVE_CELLS (ceil(PROBE_HIT_SHADE_COUNT / 32) groups, written by
// GIGenerateDispatchIndirect), after SSRC_FilterHashGrids filtered the cells (CC). One thread
// per hit shade entry
// (probe update ray r = list[i]): if resolve_bucket_and_cell_offset[r] is valid and its slot
// holds a valid tile, and r does not bypass the cache, probe_update_ray_result[r].Radiance =
// HashGrids_GetFilteredRadiance of the mip0 cell (the finest mip with at least
// HashGrids_TargetSampleCount samples, else mip 3), unless II_EnvironmentOnly. Entries whose
// tile allocation failed keep the radiance written by SSRC_SampleProbeUpdateRays (0).
//
// The slot's tile index is also range checked (< HashGrids_MaxNumTiles), as in
// SSRC_ResolveHitDirectLightingFromTraceResult. No push constants.
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void SSRC_ResolveProbeUpdateRayRadianceFromCells(uint3 DispatchThreadID : SV_DispatchThreadID)
{
    const uint DispatchID = DispatchThreadID.x;
    if (DispatchID >= gCounters[GI_COUNTER_PROBE_HIT_SHADE_COUNT])
        return;
    const int ProbeUpdateRayIndex = int(g_RWProbeUpdateRayHitShadeListBuffer[DispatchID]);
    uint BucketSlotIndex = INVALID_U32;
    uint2 CellOffset;
    UnpackBucketSlotAndCellOffset(g_RWProbeUpdateRayResolveBucketAndCellOffsetBuffer[uint(ProbeUpdateRayIndex)],
                                  BucketSlotIndex, CellOffset);
    if (IsValid(BucketSlotIndex))
    {
        const uint TileIndex = g_HashGrids_BucketTileIndexBuffer[BucketSlotIndex];
        if (IsValid(TileIndex) && TileIndex < UB.HashGrids_MaxNumTiles)
        {
            const uint CellIndex = HashGrids_GetCellIndex(TileIndex, CellOffset);
            const float4 Radiance = HashGrids_GetFilteredRadiance(CellIndex);
            ProbeUpdateRayResult Result = FetchProbeUpdateRayResult(ProbeUpdateRayIndex);
            if (!Result.bBypass)
            {
                // Resolve radiance from hash grid cache if no bypass is specified
                if (UB.II_EnvironmentOnly == 0u)
                {
                    Result.Radiance = Radiance.xyz;
                }
                WriteProbeUpdateRayResult(ProbeUpdateRayIndex, Result);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Probe history trust (SSRC_ReprojectProbeHistory output) as read by SSRC_UpdateProbes /
// SSRC_FilterProbes
// ---------------------------------------------------------------------------------------------
// probe_history_trust[probe] in [0, 1]; NaN and negative values read as 0 (no usable history),
// values above 1 as 1. SSRC_ReprojectProbeHistory writes it for every probe of the
// frame (0 while SSRC_ResetCache, for invalid probes and for failed reprojections).
float SSRC_GetProbeHistoryTrust(int2 ProbeIndex)
{
    const float Trust = g_RWProbeHistoryTrustTexture[uint2(ProbeIndex)];
    return Trust >= 0.0f ? min(Trust, 1.0f) : 0.0f;
}

// ---------------------------------------------------------------------------------------------
// Groupshared fixed-point accumulation of probe texels
// ---------------------------------------------------------------------------------------------
// Per texel: sum of quantized weighted radiance (xyz) and weighted ray depth (w), and the sum
// of quantized ray weights, accumulated with groupshared atomics (SSRC_UpdateProbes, Noise 0.5
// = round half up; SSRC_ReprojectProbeHistory, Noise = interleaved gradient noise in [0, 1)).
//   radiance / depth  int(floor(clamp(v, 0, 1000) * 16384 + Noise)), recovered as / 16384
//   weight            uint(floor(clamp(w, 0, 128) * 131072 + Noise)), recovered as / 131072
// Range in SSRC_UpdateProbes: a texel receives at most SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE = 128
// rays, so the sums are <= 128 * 1000 * 16384 = 2097152000 < 2^31 and <= 128 * 128 * 131072 =
// 2^31 < 2^32. Range in SSRC_ReprojectProbeHistory: see that kernel.
//
// Notes:
//   - The inputs are sanitized first: NaN -> 0 and a clamp to [0, max]. Every input is
//     non-negative (radiance and InvPdf come from packFp16NonNeg, depths are distances).
//   - The weight is clamped to 128 and summed as uint, which keeps the 128-ray sum in range.
//     The callers clamp the ray weight with SSRC_ClampProbeRayWeight before they weight the
//     radiance, so the weighted mean is unchanged: every ray of a texel has the same pdf
//     (uniform sampling: 1 / 2 pi; importance sampling: the texel's pdf), hence the same
//     clamped weight.
static const float SSRC_QUANT_RADIANCE_MAX   = 1000.0f;
static const float SSRC_QUANT_RADIANCE_SCALE = 16384.0f;
static const float SSRC_QUANT_WEIGHT_MAX     = 128.0f;
static const float SSRC_QUANT_WEIGHT_SCALE   = 131072.0f;

#if SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE > 128
#error "the probe texel fixed-point sums assume at most 128 rays per texel"
#endif

int QuantilizeRadiance(float V, float Noise)
{
    return int(floor(sanitizeNonNeg(V, SSRC_QUANT_RADIANCE_MAX) * SSRC_QUANT_RADIANCE_SCALE + Noise));
}
float4 RecoverRadiance(int4 V)
{
    return float4(V) / SSRC_QUANT_RADIANCE_SCALE;
}
uint QuantilizeWeight(float V, float Noise)
{
    return uint(floor(sanitizeNonNeg(V, SSRC_QUANT_WEIGHT_MAX) * SSRC_QUANT_WEIGHT_SCALE + Noise));
}
float RecoverWeight(uint V)
{
    return float(V) / SSRC_QUANT_WEIGHT_SCALE;
}
float SSRC_ClampProbeRayWeight(float InvPdf)
{
    return sanitizeNonNeg(InvPdf, SSRC_QUANT_WEIGHT_MAX);
}

// Radiance + depth, weight (sample count)
groupshared int4 LocalProbeTexelsQuantilized[SSRC_PROBE_TEXTURE_TEXEL_COUNT];
groupshared uint LocalProbeTexelSampleWeightQuantilized[SSRC_PROBE_TEXTURE_TEXEL_COUNT];

// True if every component is finite.
bool SSRC_IsFinite(float4 V)
{
    return !(any(isnan(V)) || any(isinf(V)));
}

// ---------------------------------------------------------------------------------------------
// SSRC_ReprojectProbeHistory (and SSRC_GetProbeReprojectionSample)
// ---------------------------------------------------------------------------------------------
// Indirect PG (one 32-lane workgroup per probe, written by SSRC_PrepareProbeProcessing), after
// the probe allocation, no push constants. Workgroup g = probe g (linear index,
// giProbeIndexFromLinear), whose header [cur] SSRC_AllocateUniformProbes (or
// SSRC_AllocateAdaptiveProbes) wrote this frame.
// History inputs: the descriptor set of currentFrame binds copy 1 - currentFrame as [prev],
// i.e. what the previous GI frame wrote as [cur]: probe headers (screen coords, linear depth,
// world position, normal), probe_color (SSRC_UpdateProbes' output), tile_adaptive_probe_count /
// _index; plus UB.PreviousMainCamera and UB.SSRC_PreviousTileJitterFrameSeed
// (SSRCGIPass::endFrame caches both). On a frame without valid history a history reset has
// cleared every [prev] copy and UB.SSRC_ResetCache = 1.
//   1. No history (trust 0, probe_color[cur] not written; SSRC_UpdateProbes then resets the
//      probe): UB.SSRC_ResetCache, an invalid probe, or a probe behind the previous camera
//      (w <= 0 after PreviousMainCamera.ProjectionView).
//   2. Reprojection sample: the probe position projected with PreviousMainCamera gives a pixel
//      of the previous frame, clamped into the previous probe grid
//      [jitter + 0.5, screen - 16 + jitter + 0.5]; CalculateSSRCSampleWeights(..., bPrevious =
//      true) (gi_probes) weighs the 2 x 2 previous uniform probes around it (bilinear with the
//      1-pixel pad, plane distance and normal weights; a corner <= 0.01 is replaced by the best
//      previous adaptive probe of its tile). Trust = min(sum of the weights, 1) * out-of-range
//      decay max(1 - 2 * |distance outside the grid| / 16, 0) -> probe_history_trust (first
//      lane). The weights are then divided by max(sum, 0.01).
//   3. Reprojected radiance distribution: for each corner with weight w > 0, each of its 64
//      [prev] texels is a ray (texel centre direction in the corner probe's buildONB
//      frame, the texel's depth) whose hit point is re-seen from this probe; if the new
//      direction lies strictly above this probe's plane, w * radiance, w * new distance and w
//      are added (fixed point, groupshared) to the texel of the new direction.
//   4. Texel = sum / weight where the weight is >= 0.01; other texels take the backup value
//      (mean of the means of the texels that received anything / number of texels that did
//      not, depth FarPlane). Written to probe_color[cur], which SSRC_SampleProbeUpdateRays
//      importance-samples and SSRC_UpdateProbes blends with (by min(trust,
//      SSRC_ProbeTemporalBlendFactor)).
// Fixed-point range (shared quantization block above): the corner weights sum to <= 1 after the
// normalization and every corner sends each of its 64 texels to one texel, so a texel receives
// <= 256 contributions of total weight <= 64. With radiance and depth clamped to 1000 before the
// weighting, the radiance / depth sums are <= 64 * 1000 * 16384 + 256 < 2^31 and the weight sum
// is <= 64 * 131072 + 256 < 2^32.
//
// Notes:
//   - Invalid probes (LinearDepth <= 0) write trust 0 and return: SSRC_AllocateProbeUpdateRays
//     gives them no rays, SSRC_UpdateProbes / SSRC_FilterProbes skip them, and the next frame
//     weighs invalid [prev] probes 0.
//   - SSRC_GetProbeReprojectionSample returns the trust instead of writing it; the kernel writes
//     it once per probe (first lane). The reprojected position has no noise offset. A NaN trust
//     is written as 0.
//   - A [prev] texel with a non-finite component is no history and is skipped.
//   - Radiance and reprojected depth are clamped to 1000 before the weighting (overflow guard,
//     see above).
//   - The output is sanitized to [0, 65504] (RGBA16F store; a no-op for the weighted means).
// Wave intrinsics: WaveActiveSum (ARITHMETIC) and WaveIsFirstLane (BASIC) in workgroup-uniform
// control flow (every branch before them depends on the workgroup's probe only).

// Returns false when the probe lies behind the previous camera; then Sample is zero and
// HistoryTrust 0.
bool SSRC_GetProbeReprojectionSample(float3 ProbeNormal, float3 ProbePosition, float ProbeLinearDepth,
                                     out SSRC_SampleData Sample, out float HistoryTrust)
{
    for (uint CornerIndex = 0u; CornerIndex < 4u; CornerIndex++)
        Sample.Index[CornerIndex] = int2(0);
    Sample.Weights = float4(0.0f);
    HistoryTrust = 0.0f;

    // Reproject probe to find adjacent 4 probes from the last frame
    const float4 PrevHomogeneousW = mul(GetCameraDescription(true).ProjectionView, float4(ProbePosition, 1.0f));
    // The probe is totally out of the screen on the last frame, so we should reset the probe
    if (!(PrevHomogeneousW.w > 0.0f))
        return false;
    const float3 PrevHomogeneous = PrevHomogeneousW.xyz / PrevHomogeneousW.w;
    const float2 PrevScreenPosition = float2(UB.ScreenDimensions) * NDC2ToUV(PrevHomogeneous.xy);
    const float2 PrevTileJitter = float2(GetTileJitter(true));
    const float2 PrevProbeHistoryDimensionsMin = PrevTileJitter + 0.5f;
    const float2 PrevProbeHistoryDimensionsMax = float2(UB.ScreenDimensions - TILE_SIZE) + PrevTileJitter + 0.5f;
    const float2 PrevScreenPositionClamped =
        clamp(PrevScreenPosition, PrevProbeHistoryDimensionsMin, PrevProbeHistoryDimensionsMax);
    // ~~~Exclude screen space weight when doing reprojection (which UE told me to do so...)~~~
    // That will introduce too many bias (colors flowing in a fixed direction in screen space)
    CalculateSSRCSampleWeights(PrevScreenPositionClamped, ProbePosition, ProbeLinearDepth, ProbeNormal,
                               true, Sample, true);
    float2 OutOfRangeDecay2 = max(PrevScreenPosition - PrevProbeHistoryDimensionsMax,
                                  PrevProbeHistoryDimensionsMin - PrevScreenPosition);
    OutOfRangeDecay2 = max(OutOfRangeDecay2, float2(0.0f));
    const float OutOfRangeDecay = max(1.0f - 2.0f * length(OutOfRangeDecay2) / float(TILE_SIZE), 0.0f);
    // 1.5 ~ 3 probes. No noise on the trust: it would make the cache unstable.
    const float WeightSum = dot(Sample.Weights, float4(1.0f));
    HistoryTrust = min(WeightSum, 1.0f) * OutOfRangeDecay;
    const float Epsilon = 0.01f;
    Sample.Weights /= max(WeightSum, Epsilon);
    // Successful reprojection
    return true;
}

[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void SSRC_ReprojectProbeHistory(uint3 GroupThreadID : SV_GroupThreadID, uint3 GroupID3 : SV_GroupID)
{
    const uint LocalID = GroupThreadID.x;
    const uint GroupID = GroupID3.x;
    const int2 ProbeIndex = giProbeIndexFromLinear(GroupID);
    CameraDescription C = GetCameraDescription();
    const ProbeHeader Header = GetScreenProbeHeader(ProbeIndex);
    if (UB.SSRC_ResetCache != 0u || !Header.bValid)
    {
        if (WaveIsFirstLane())
        {
            // Clear probe history
            g_RWProbeHistoryTrustTexture[uint2(ProbeIndex)] = 0.0f;
        }
        // The reset for probes that have zero trust is delayed to SSRC_UpdateProbes
        return;
    }
    const ONB ProbeBasis = buildONB(Header.Normal);
    const float3 ProbeTangent = ProbeBasis.u;
    const float3 ProbeBitangent = ProbeBasis.v;

    SSRC_SampleData Sample;
    float HistoryTrust;
    const bool ReprojectionSucceeded =
        SSRC_GetProbeReprojectionSample(Header.Normal, Header.Position, Header.LinearDepth, Sample, HistoryTrust);
    if (WaveIsFirstLane())
    {
        // Failed reprojection: clear probe history
        g_RWProbeHistoryTrustTexture[uint2(ProbeIndex)] =
            (ReprojectionSucceeded && !isnan(HistoryTrust)) ? HistoryTrust : 0.0f;
    }
    if (!ReprojectionSucceeded)
    {
        // The reset for probes that have zero trust is delayed to SSRC_UpdateProbes
        return;
    }

    // Reproject Octahedron
    const float Q_Noise = interleavedGradientNoise(
        float2(ProbeIndex * SSRC_PROBE_TEXTURE_SIZE +
               int2(int(LocalID % uint(SSRC_PROBE_TEXTURE_SIZE)), int(LocalID / uint(SSRC_PROBE_TEXTURE_SIZE)))),
        float(UB.FrameIndex));

    for (uint BaseProbeTexelIndex = 0u; BaseProbeTexelIndex < uint(SSRC_PROBE_TEXTURE_TEXEL_COUNT);
         BaseProbeTexelIndex += uint(WAVE_SIZE))
    {
        const uint ProbeTexelIndex = BaseProbeTexelIndex + LocalID;
        LocalProbeTexelsQuantilized[ProbeTexelIndex] = int4(0);
        LocalProbeTexelSampleWeightQuantilized[ProbeTexelIndex] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint CornerIndex = 0u; CornerIndex < 4u; CornerIndex++)
    {
        const float Weight = Sample.Weights[CornerIndex];
        // A probe with a weight greater than 0 must be valid
        if (Weight > 0.0f)
        {
            const int2 SrcProbeIndex = Sample.Index[CornerIndex];
            const ProbeHeader SrcProbeHeader = GetScreenProbeHeader(SrcProbeIndex, true);
            const ONB Basis = buildONB(SrcProbeHeader.Normal);
            const float3 Tangent = Basis.u;
            const float3 Bitangent = Basis.v;
            for (uint BaseProbeTexelIndex = 0u; BaseProbeTexelIndex < uint(SSRC_PROBE_TEXTURE_TEXEL_COUNT);
                 BaseProbeTexelIndex += uint(WAVE_SIZE))
            {
                const uint SrcTexelIndex = BaseProbeTexelIndex + LocalID;
                const int2 ProbeTexelCoords = int2(int(SrcTexelIndex % uint(SSRC_PROBE_TEXTURE_SIZE)),
                                                   int(SrcTexelIndex / uint(SSRC_PROBE_TEXTURE_SIZE)));
                const float4 RadianceDepth = GetScreenProbeOctahedronRadianceDepth(SrcProbeIndex, ProbeTexelCoords, true);
                // A non-finite history value is no history.
                if (!SSRC_IsFinite(RadianceDepth))
                    continue;
                const float3 RayRadiance = min(RadianceDepth.xyz, float3(SSRC_QUANT_RADIANCE_MAX));
                const float RayDepth = RadianceDepth.w;
                float3 RayDirection =
                    hemiOctahedron01ToUnitVectorA((float2(ProbeTexelCoords) + 0.5f) / float(SSRC_PROBE_TEXTURE_SIZE));
                RayDirection = RayDirection.x * Tangent + RayDirection.y * Bitangent + RayDirection.z * SrcProbeHeader.Normal;
                const float3 RayHitPosition = SrcProbeHeader.Position + RayDirection * RayDepth;
                const float3 ReprojectedRayDirection = normalize(RayHitPosition - Header.Position);
                const float ReprojectedRayDepth = min(length(RayHitPosition - Header.Position), SSRC_QUANT_RADIANCE_MAX);
                if (dot(ReprojectedRayDirection, Header.Normal) > 0.0f)
                {
                    // Successful reprojection
                    const float3 LocalReprojectedRayDirection = float3(dot(ReprojectedRayDirection, ProbeTangent),
                                                                       dot(ReprojectedRayDirection, ProbeBitangent),
                                                                       dot(ReprojectedRayDirection, Header.Normal));
                    const float2 ReprojectedProbeTexelUV = unitVectorToHemiOctahedron01A(LocalReprojectedRayDirection);
                    const int2 ReprojectedProbeTexelCoords = GetProbeOctahedronTexelCoords(ReprojectedProbeTexelUV);
                    const uint ReprojectedProbeTexelIndex =
                        uint(ReprojectedProbeTexelCoords.y * SSRC_PROBE_TEXTURE_SIZE + ReprojectedProbeTexelCoords.x);
                    const float3 WeightedRayRadiance = Weight * RayRadiance;
                    InterlockedAdd(LocalProbeTexelsQuantilized[ReprojectedProbeTexelIndex].x,
                                   QuantilizeRadiance(WeightedRayRadiance.x, Q_Noise));
                    InterlockedAdd(LocalProbeTexelsQuantilized[ReprojectedProbeTexelIndex].y,
                                   QuantilizeRadiance(WeightedRayRadiance.y, Q_Noise));
                    InterlockedAdd(LocalProbeTexelsQuantilized[ReprojectedProbeTexelIndex].z,
                                   QuantilizeRadiance(WeightedRayRadiance.z, Q_Noise));
                    InterlockedAdd(LocalProbeTexelsQuantilized[ReprojectedProbeTexelIndex].w,
                                   QuantilizeRadiance(ReprojectedRayDepth * Weight, Q_Noise));
                    InterlockedAdd(LocalProbeTexelSampleWeightQuantilized[ReprojectedProbeTexelIndex],
                                   QuantilizeWeight(Weight, Q_Noise));
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // GI10: Calculate the radiance backup value to be used for unvisited cells
    // Simply average the radiance values among probe samples.
    float4 BackupRadianceSum = float4(0.0f);
    for (uint BaseProbeTexelIndex = 0u; BaseProbeTexelIndex < uint(SSRC_PROBE_TEXTURE_TEXEL_COUNT);
         BaseProbeTexelIndex += uint(WAVE_SIZE))
    {
        const uint ProbeTexelIndex = BaseProbeTexelIndex + LocalID;
        const float Weight = RecoverWeight(LocalProbeTexelSampleWeightQuantilized[ProbeTexelIndex]);
        const float V = Weight > 0.0f ? 1.0f : 0.0f;
        const float3 Radiance = RecoverRadiance(LocalProbeTexelsQuantilized[ProbeTexelIndex]).xyz / max(Weight, 1e-4f);
        BackupRadianceSum += float4(Radiance, V);
    }
    BackupRadianceSum = WaveActiveSum(BackupRadianceSum);

    float4 BackupRadianceDepth;
    {
        const float3 Radiance = BackupRadianceSum.xyz / max(BackupRadianceSum.w, 1.0f);
        const float NumEmptyCells = float(SSRC_PROBE_TEXTURE_TEXEL_COUNT) - BackupRadianceSum.w;
        // Fill holes if there're only a tiny amount of empty cells
        // Otherwise decay the radiance they received
        BackupRadianceDepth = float4(Radiance / max(NumEmptyCells, 1.0f), C.FarPlane);
    }

    // Write the reprojected probe texel
    for (uint BaseProbeTexelIndex = 0u; BaseProbeTexelIndex < uint(SSRC_PROBE_TEXTURE_TEXEL_COUNT);
         BaseProbeTexelIndex += uint(WAVE_SIZE))
    {
        const uint ProbeTexelIndex = BaseProbeTexelIndex + LocalID;
        const int2 ProbeTexelCoords = int2(int(ProbeTexelIndex % uint(SSRC_PROBE_TEXTURE_SIZE)),
                                           int(ProbeTexelIndex / uint(SSRC_PROBE_TEXTURE_SIZE)));
        const float Weight = RecoverWeight(LocalProbeTexelSampleWeightQuantilized[ProbeTexelIndex]);
        float4 RadianceDepth = RecoverRadiance(LocalProbeTexelsQuantilized[ProbeTexelIndex]);
        if (Weight < 0.01f)
            RadianceDepth = BackupRadianceDepth;
        else
            RadianceDepth = RadianceDepth / Weight;
        WriteScreenProbeOctahedronRadianceDepth(ProbeIndex, ProbeTexelCoords, sanitizeNonNeg(RadianceDepth, FP16_MAX));
    }
}

// ---------------------------------------------------------------------------------------------
// SSRC_UpdateProbes (with AccumulateOctahedronRadiance)
// ---------------------------------------------------------------------------------------------
// Indirect PG (one 32-lane workgroup per probe, written by SSRC_PrepareProbeProcessing), after
// SSRC_ResolveProbeUpdateRayRadianceFromCells (or SSRC_ResolveHitLightingFromScreenHistory
// while the hash grid stage is off, see gi_probe_stage.h) resolved every update ray's radiance.
// Workgroup g = probe g (linear index, giProbeIndexFromLinear); invalid probes return (their
// texels keep old contents, which no reader uses: readers test the probe header first).
//   1. Accumulate: lane i takes rays probe_update_ray_offsets[g] + RayRankBase + i for
//      RayRankBase = 0, 32, ... < probe_update_ray_counts[g]. A ray counts if its index is
//      < PROBE_ALL_UPDATE_RAY_COUNT (written by SSRC_SampleProbeUpdateRays; rays past the
//      update ray cap were not), its InvPdf > 0 and its direction lies strictly above the probe
//      plane. It adds Radiance * w and Depth * w (w = InvPdf, clamped) to its texel
//      clamp(int(unitVectorToHemiOctahedron01A(local direction) * 8), 0, 7)
//      (GetProbeOctahedronTexelCoords, gi_probes) in the buildONB(normal) frame, and w
//      to the texel's weight. The same mapping and test as the probe_update_ray_radiance debug
//      channel; GISelfTestOcta checks the mapping.
//   2. Texel value = sum(L w) / sum(w) and sum(d w) / sum(w): the InvPdf-weighted mean of the
//      rays that were written and fell into the texel (normalized by the number of rays
//      actually written, since rays past the update ray cap are not written; with uniform
//      hemisphere sampling every w is 2 pi, i.e. the plain mean).
//      Backup value (BACKUP_RADIANCE_ON_PROBE_TEXELS, gi_constants.h):
//      radiance = (sum of the traced texels' means / number of traced texels) / number of
//      untraced texels, depth = FarPlane; 0 radiance when no texel was traced (every ray of the
//      probe invalid). It is the value of a texel without rays this frame (untraced) only when
//      the texel is reset in step 3; an untraced texel that is not reset keeps its history.
//   3. Per texel, with probe_color[cur] as the history (SSRC_ReprojectProbeHistory's
//      reprojected texels; the same copy this kernel writes, read and rewritten texel by texel
//      by the same lane), then sanitized to [0, 65504] and written to probe_color[cur]:
//        reset texel: the probe has trust 0 (SSRC_ResetCache, a failed reprojection, the first
//          frame), or the history texel has a non-finite component (reset with the current
//          value) -> the texel value of step 2 as computed (blend factor 0), the backup value
//          for an untraced texel;
//        traced texel of a probe with history -> lerp(texel, history, min(trust,
//          SSRC_ProbeTemporalBlendFactor));
//        untraced texel of a probe with history -> the history texel unchanged (see below).
//      A probe with history whose rays were all cut off by the update ray cap (ray offset >=
//      PROBE_ALL_UPDATE_RAY_COUNT) has only untraced texels and returns before step 1, which
//      gives the same result without the work: probe_color[cur] keeps the reprojected texels
//      (SSRC_ReprojectProbeHistory writes all 64 texels of a probe with trust > 0, sanitized,
//      so none of them would be reset). Without history such a probe is reset to radiance 0,
//      depth FarPlane.
//
// Notes:
//   - Untraced texels of a probe with history keep their history. Blending in the backup value
//     (the mean of the traced texels divided by the number of untraced texels) instead would
//     pull them every frame towards a value that shrinks as fewer rays are traced, so the
//     converged radiance would depend on the ray count. Reset texels still take the backup
//     value.
//   - The ray loop has a constant bound (SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE / 32 waves) with a
//     guard, and skips rays at or past PROBE_ALL_UPDATE_RAY_COUNT.
//   - A probe with history that lost every ray to the cap keeps its reprojected history for
//     the frame; blending it with the all-zero estimate would make a probe that stays past the
//     cap decay to black.
//     A ray's direction is read only when its InvPdf > 0 (SSRC_SampleProbeUpdateRays does not
//     write the direction of an invalid ray).
//   - Probe reset (trust 0): the reset value (0, 0, 0, FarPlane) is used as the history
//     directly instead of being written to probe_color[cur] and read back; every texel is
//     rewritten below and the blend factor is 0, so the output is the same.
//   - A history texel that is not finite is invalid history; the texel is reset with the
//     current value (blend factor 0). Trust is read through SSRC_GetProbeHistoryTrust (NaN /
//     negative -> 0). SSRC_ReprojectProbeHistory writes only finite texels, so neither guard
//     acts in practice.
//   - Fixed point: see the quantization block above (sanitized inputs, uint weights).
//   - The output is sanitized with sanitizeNonNeg(x, 65504): it is stored as RGBA16F.
// Wave intrinsics: WaveActiveSum (ARITHMETIC) in workgroup-uniform control flow (the only early
// return depends on the workgroup's probe).
void AccumulateOctahedronRadiance(float3 RayDirection, float3 RayRadiance, float RayDepth, float RayWeight,
                                  float Q_Noise, float3 ProbeTangent, float3 ProbeBitangent, float3 ProbeNormal)
{
    // Accumulate the weighted radiance
    const float3 ProbeRayDirection = float3(dot(ProbeTangent, RayDirection), dot(ProbeBitangent, RayDirection),
                                            dot(ProbeNormal, RayDirection));
    const float2 OctahedronUV = unitVectorToHemiOctahedron01A(ProbeRayDirection);
    const int2 OctahedronTexelCoords = GetProbeOctahedronTexelCoords(OctahedronUV);
    const uint OctahedronTexelIndex = uint(OctahedronTexelCoords.y * SSRC_PROBE_TEXTURE_SIZE + OctahedronTexelCoords.x);
    // Re-weight the importance of each ray within each pixel with the inverse of their pdf
    // to avoid biased estimation of average radiance within the probe octahedron texel.
    const float3 WeightedTargetRadiance = RayRadiance * RayWeight;
    const float WeightedRayDepth = RayDepth * RayWeight;
    InterlockedAdd(LocalProbeTexelsQuantilized[OctahedronTexelIndex].x, QuantilizeRadiance(WeightedTargetRadiance.x, Q_Noise));
    InterlockedAdd(LocalProbeTexelsQuantilized[OctahedronTexelIndex].y, QuantilizeRadiance(WeightedTargetRadiance.y, Q_Noise));
    InterlockedAdd(LocalProbeTexelsQuantilized[OctahedronTexelIndex].z, QuantilizeRadiance(WeightedTargetRadiance.z, Q_Noise));
    InterlockedAdd(LocalProbeTexelsQuantilized[OctahedronTexelIndex].w, QuantilizeRadiance(WeightedRayDepth, Q_Noise));
    InterlockedAdd(LocalProbeTexelSampleWeightQuantilized[OctahedronTexelIndex], QuantilizeWeight(RayWeight, Q_Noise));
}

[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void SSRC_UpdateProbes(uint3 GroupThreadID : SV_GroupThreadID, uint3 GroupID3 : SV_GroupID)
{
    CameraDescription C = GetCameraDescription();
    const uint LocalID = GroupThreadID.x;
    const uint GroupID = GroupID3.x;

    const int2 ProbeIndex = giProbeIndexFromLinear(GroupID);
    const ProbeHeader Header = GetScreenProbeHeader(ProbeIndex);
    // Thread group early out if the probe is not valid
    if (!Header.bValid)
        return;

    // Retrieve tangent space for current probe
    const ONB ProbeBasis = buildONB(Header.Normal);
    const float3 ProbeTangent = ProbeBasis.u;
    const float3 ProbeBitangent = ProbeBasis.v;

    const uint ProbeRayCount = min(g_RWProbeUpdateRayCountsBuffer[GroupID], uint(SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE));
    const uint ProbeRayOffset = g_RWProbeUpdateRayOffsetsBuffer[GroupID];
    // SSRC_SampleProbeUpdateRays wrote exactly the rays below the clamped total.
    const uint NumWrittenRays = gCounters[GI_COUNTER_PROBE_ALL_UPDATE_RAY_COUNT];

    const float ReprojectionTrust = SSRC_GetProbeHistoryTrust(ProbeIndex);
    // Re-initialize the probe if it is not trusted at all (the reset value is used as the
    // history below instead of being written first).
    const bool bResetProbe = !(ReprojectionTrust > 0.0f);
    const float4 ResetRadianceDepth = float4(0.0f, 0.0f, 0.0f, C.FarPlane);

    // The update ray cap cut off every ray of this probe, so there is no sample this frame. A
    // probe with history keeps the radiance SSRC_ReprojectProbeHistory reprojected into
    // probe_color[cur] (blend factor 1)
    // instead of blending towards an all-zero estimate; without history it is reset below.
    // Workgroup-uniform (one probe per workgroup), so the barriers and wave intrinsics below are
    // skipped by the whole workgroup.
    if (!bResetProbe && ProbeRayOffset >= NumWrittenRays)
        return;

    // Clear accumulation buffer for octahedron radiance
    for (uint BaseProbeTexelIndex = 0u; BaseProbeTexelIndex < uint(SSRC_PROBE_TEXTURE_TEXEL_COUNT);
         BaseProbeTexelIndex += uint(WAVE_SIZE))
    {
        const uint ProbeTexelIndex = BaseProbeTexelIndex + LocalID;
        LocalProbeTexelsQuantilized[ProbeTexelIndex] = int4(0);
        LocalProbeTexelSampleWeightQuantilized[ProbeTexelIndex] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    // Noise for octahedron radiance quantilization
    const float Q_Noise = 0.5f; // no noise for now
    // Backup radiance value for untraced probe texels in current update
    float3 BackupRadianceSum = float3(0.0f);
    float BackupRadianceWeightSum = 0.0f;

    // TODO: sometimes not stable enough
    const float3 ImpactFactors = float3(1.0f - ReprojectionTrust);

    // Update probe octahedron radiance
    {
        // Enumerate rays and accumulate. Unrolled with a constant bound and a
        // RayRankBase < ProbeRayCount guard.
        [ForceUnroll]
        for (uint RayWave = 0u; RayWave < uint(SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE / WAVE_SIZE); RayWave++)
        {
            const uint RayRankBase = RayWave * uint(WAVE_SIZE);
            if (RayRankBase < ProbeRayCount)
            {
                const uint RayRank = RayRankBase + LocalID;
                const uint RayIndex = ProbeRayOffset + RayRank;
                // Rays past the cap were never written.
                if (RayIndex < NumWrittenRays)
                {
                    const ProbeUpdateRayResult Result = FetchProbeUpdateRayResult(int(RayIndex));
                    // InvPdf == 0 marks an invalid ray (its direction was not written)
                    if (Result.InvPdf > 0.0f)
                    {
                        const float3 RayDirection = unpackNormal(g_RWProbeUpdateRayDirectionBuffer[RayIndex]);
                        // Check for valid update rays
                        if (dot(RayDirection, Header.Normal) > 0.0f)
                        {
                            const float RayDepth = g_RWProbeUpdateRayDepthBuffer[RayIndex];
                            const float3 TargetRadiance = Result.Radiance;
                            const float SampleWeight = SSRC_ClampProbeRayWeight(Result.InvPdf);
                            // Accumulate the weighted radiance
                            AccumulateOctahedronRadiance(RayDirection, TargetRadiance, RayDepth, SampleWeight, Q_Noise,
                                                         ProbeTangent, ProbeBitangent, Header.Normal);
                        }
                    }
                }
            }
        }
        // BACKUP_RADIANCE_ON_PROBE_TEXELS
        GroupMemoryBarrierWithGroupSync();
        // Accumulate backup radiance
        for (uint BaseTexelIndex = 0u; BaseTexelIndex < uint(SSRC_PROBE_TEXTURE_TEXEL_COUNT);
             BaseTexelIndex += uint(WAVE_SIZE))
        {
            const uint TexelIndex = BaseTexelIndex + LocalID;
            const float3 Radiance = RecoverRadiance(LocalProbeTexelsQuantilized[TexelIndex]).rgb;
            const float Weight = RecoverWeight(LocalProbeTexelSampleWeightQuantilized[TexelIndex]);
            BackupRadianceSum += Radiance / max(Weight, 1e-4f);
            BackupRadianceWeightSum += (Weight != 0.0f) ? 1.0f : 0.0f;
        }
        BackupRadianceSum = WaveActiveSum(BackupRadianceSum);
        BackupRadianceWeightSum = WaveActiveSum(BackupRadianceWeightSum);
        // Clamp to zero for negative radiance
        BackupRadianceSum = max(BackupRadianceSum, float3(0.0f));
        // Compute the backup radiance
        float3 BackupRadiance = float3(0.0f);
        {
            // Count untraced probe texels in current update
            uint NumUntracedTexels = 0u;
            for (uint BaseProbeTexelIndex = 0u; BaseProbeTexelIndex < uint(SSRC_PROBE_TEXTURE_TEXEL_COUNT);
                 BaseProbeTexelIndex += uint(WAVE_SIZE))
            {
                const uint ProbeTexelIndex = BaseProbeTexelIndex + LocalID;
                NumUntracedTexels += (LocalProbeTexelSampleWeightQuantilized[ProbeTexelIndex] == 0u) ? 1u : 0u;
            }
            NumUntracedTexels = WaveActiveSum(NumUntracedTexels);
            // Compute the backup radiance
            BackupRadiance = BackupRadianceSum / max(BackupRadianceWeightSum, 1e-4f);
            BackupRadiance = BackupRadiance / max(float(NumUntracedTexels), 1.0f);
        }
        for (uint BaseProbeTexelIndex = 0u; BaseProbeTexelIndex < uint(SSRC_PROBE_TEXTURE_TEXEL_COUNT);
             BaseProbeTexelIndex += uint(WAVE_SIZE))
        {
            const uint ProbeTexelIndex = BaseProbeTexelIndex + LocalID;
            const int2 ProbeTexelCoords = int2(int(ProbeTexelIndex % uint(SSRC_PROBE_TEXTURE_SIZE)),
                                               int(ProbeTexelIndex / uint(SSRC_PROBE_TEXTURE_SIZE)));
            const int4 Quantilized = LocalProbeTexelsQuantilized[ProbeTexelIndex];
            float4 RadianceDepthSum = RecoverRadiance(Quantilized);
            float4 OldRadianceDepth = ResetRadianceDepth;
            bool bResetTexel = bResetProbe;
            if (!bResetProbe)
            {
                OldRadianceDepth = GetScreenProbeOctahedronRadianceDepth(ProbeIndex, ProbeTexelCoords);
                // A non-finite history value is invalid history: reset the texel with the
                // current value.
                if (!SSRC_IsFinite(OldRadianceDepth))
                {
                    OldRadianceDepth = ResetRadianceDepth;
                    bResetTexel = true;
                }
            }

            const uint QuantilizedWeight = LocalProbeTexelSampleWeightQuantilized[ProbeTexelIndex];
            const bool bTracedTexel = QuantilizedWeight != 0u;
            const float Weight = bTracedTexel ? RecoverWeight(QuantilizedWeight) : 1.0f;
            // Overwrite the radiance depth with backup values if the texel is not traced in current update
            if (!bTracedTexel)
                RadianceDepthSum = float4(BackupRadiance, C.FarPlane);
            const float4 RadianceDepth = RadianceDepthSum / Weight;

            // A constant blend factor (no luminance-based hysteresis).
            float TemporalBlend = UB.SSRC_ProbeTemporalBlendFactor;
            // Clamp the lerping factor with impact factors from our pipeline
            TemporalBlend = min(max(1.0f - ImpactFactors.x, 0.0f), TemporalBlend);
            // Reset probe: min(max(1 - 1, 0), f) = 0, explicit for a NaN factor; reset texel:
            // non-finite history.
            if (bResetTexel)
                TemporalBlend = 0.0f;
            // Untraced texel of a probe with valid (finite) history: keep the reprojected history
            // as it is (no blend towards the backup value, see the kernel header). The backup
            // value only fills texels that are reset.
            const bool bKeepHistory = !bResetTexel && !bTracedTexel;
            float4 UpdatedRadianceDepth =
                bKeepHistory ? OldRadianceDepth : lerp(RadianceDepth, OldRadianceDepth, TemporalBlend);
            UpdatedRadianceDepth = sanitizeNonNeg(UpdatedRadianceDepth, FP16_MAX);
            WriteScreenProbeOctahedronRadianceDepth(ProbeIndex, ProbeTexelCoords, UpdatedRadianceDepth);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// SSRC_FilterProbes (GetFilterPositionWeightForProbeGather from Lumen)
// ---------------------------------------------------------------------------------------------
// Indirect PG (one 32-lane workgroup per probe, uniform and adaptive, written by
// SSRC_PrepareProbeProcessing), after SSRC_UpdateProbes' CC. Workgroup g = probe g (linear
// index, giProbeIndexFromLinear); invalid probes return. Lane i handles texels i and i + 32 of
// the 8 x 8 probe:
//   1. Texel direction: hemiOctahedron01ToUnitVectorA((texel + 0.5) / 8) in the probe's
//      buildONB(normal) frame, mapped to world space; texel radiance / depth from
//      probe_color[cur] (SSRC_UpdateProbes).
//   2. Spatial filter (UB.SSRC_ProbeFiltering != 0): the texel's hit point (probe position +
//      direction * depth) is looked up in the uniform probes of the 4 tiles next to the tile of
//      the probe's pixel (ScreenCoords / 16, for adaptive probes too), and of
//      8 more (distance 2 and diagonals) while the probe's history trust is < 0.8. Each
//      neighbour weighs exp2(-1000 (relative depth difference)^2) * (1 - relative hit distance
//      difference)^6; the own texel weighs max(trust, 0.1, largest neighbour weight).
//      UB.SSRC_ProbeFiltering: default 1 (GITunables, probe stage panel); with 0 the result is
//      the texel itself (weight max(trust, 0.1)).
//   3. Filtered radiance (and the texel's depth) -> probe_color[prev] at the probe's texel
//      (see below).
//   4. SH2 projection in world space: SH[i] = 2 pi / 64 * sum over the 64 texels of
//      Y_i(direction) * filtered radiance (Monte Carlo over the upper hemisphere: the texels are
//      equal-area, AreaCorrection = 1) -> probe_irradiance.rgb = SH[0], probe_SH_coefficients_*
//      = SH[1..8] (WriteScreenProbeSHCoefficients, gi_probes), written by the first lane.
//
// Notes:
//   - Every probe is processed, adaptive probes included: an adaptive probe without SH and
//     probe_irradiance would add 0 irradiance to every corner CalculateSSRCSampleWeights
//     replaced by it in SSRC_Integrate, so pixels interpolated only from adaptive probes would
//     come out black instead of being left as holes. The kernel body finds the neighbours from
//     the tile of the probe's pixel, so it works for adaptive probes unchanged.
//   - Output of the filtered texels: only probe_color[prev]
//     (WriteScreenProbeOctahedronRadianceDepth(..., true)) and the SH. probe_sample_color is
//     not written here: SSRC_PadProbeTextureEdges fills each valid probe's whole 10 x 10 block
//     from the unfiltered probe_color[cur]. So the filter reaches the diffuse term (SH ->
//     SSRC_Integrate's irradiance) and the next frame's importance sampling of trust-0 probes,
//     while the low-frequency specular fallback of SSRC_Integrate samples the unfiltered
//     texels.
//     The probe_color[prev] store exists because the next frame's SSRC_SampleProbeUpdateRays
//     reads it: the descriptor sets swap the two copies every GI frame, so this frame's [prev]
//     is the next frame's [cur], which SSRC_ReprojectProbeHistory rewrites only for probes with
//     history (trust > 0). A probe without history (trust 0) then importance-samples the
//     filtered texels this kernel stored for the same probe slot one frame earlier; without the
//     store it would sample the SSRC_UpdateProbes output of two frames earlier. The next
//     frame's SSRC_ReprojectProbeHistory reads that frame's [prev] copy (this frame's [cur],
//     the unfiltered SSRC_UpdateProbes output), so the store does not change the reprojected
//     history, and the next frame's SSRC_UpdateProbes resets a trust-0 probe without reading its
//     [cur] texels. No kernel of this frame reads probe_color[prev] after
//     SSRC_ReprojectProbeHistory (the CCs in between order the write after that read).
//   - The workgroup index is range checked against SSRC_GetTotalProbeCount() (PG has exactly
//     that many groups); trust is read through SSRC_GetProbeHistoryTrust.
//   - The SH coefficients are sanitized to [-65504, 65504] before the RGBA16F stores.
// Wave intrinsics: WaveActiveSum (ARITHMETIC) and WaveIsFirstLane (BASIC) in workgroup-uniform
// control flow.

// From Lumen
float GetFilterPositionWeightForProbeGather(float NeighborLinearDepth, float LinearDepth)
{
    const float DepthDifference = abs(NeighborLinearDepth - LinearDepth);
    const float RelativeDepthDifference = DepthDifference / LinearDepth;
    return exp2(-1000.0f * (RelativeDepthDifference * RelativeDepthDifference));
}

void GatherProbeRadiance(float3 Position, float LinearDepth, float3 HitPosition, int2 NeighborProbeIndex,
                         inout float3 SumRadiance, inout float SumWeight, inout float MaxWeight)
{
    if (all(NeighborProbeIndex >= 0) && all(NeighborProbeIndex < UB.TileDimensions))
    {
        const float NeighborLinearDepth = GetScreenProbeLinearDepth(NeighborProbeIndex);
        if (NeighborLinearDepth > 0.0f) // Valid
        {
            const float PositionWeight = GetFilterPositionWeightForProbeGather(NeighborLinearDepth, LinearDepth);
            if (PositionWeight > 0.0f)
            {
                const float3 NeighborWorldPosition = GetScreenProbePosition(NeighborProbeIndex);
                const float3 ToNeighbor = HitPosition - NeighborWorldPosition;
                const float ToNeighborLength = max(length(ToNeighbor), 1e-3f);
                const float3 ToNeighborUnit = ToNeighbor / ToNeighborLength;
                const float3 NeighborProbeNormal = GetScreenProbeNormal(NeighborProbeIndex);
                const ONB Basis = buildONB(NeighborProbeNormal);
                const float3 Tangent = Basis.u;
                const float3 Bitangent = Basis.v;
                const float3 NeighborProbeLocalDirection = float3(dot(Tangent, ToNeighborUnit),
                                                                  dot(Bitangent, ToNeighborUnit),
                                                                  dot(NeighborProbeNormal, ToNeighborUnit));
                if (NeighborProbeLocalDirection.z > 0.0f)
                {
                    const float2 NeighborProbeUV = unitVectorToHemiOctahedron01A(NeighborProbeLocalDirection);
                    // int2 = clamp(float2, 0, 7), i.e. clamp first, then truncate.
                    const int2 NeighborTexelCoords = int2(clamp(NeighborProbeUV * float(SSRC_PROBE_TEXTURE_SIZE),
                                                                float2(0.0f), float2(float(SSRC_PROBE_TEXTURE_SIZE - 1))));
                    const float4 NeighborRadianceDepth =
                        GetScreenProbeOctahedronRadianceDepth(NeighborProbeIndex, NeighborTexelCoords);
                    const float3 NeighborRadiance = NeighborRadianceDepth.xyz;
                    const float NeighborDepth = NeighborRadianceDepth.w;
                    float DepthWeight = 1.0f - abs(NeighborDepth - ToNeighborLength) /
                                                   max(1e-3f, max(NeighborDepth, ToNeighborLength));
                    DepthWeight = pow(saturate(DepthWeight), 6.0f);
                    const float Weight = PositionWeight * DepthWeight;
                    MaxWeight = max(Weight, MaxWeight);
                    SumRadiance += NeighborRadiance * Weight;
                    SumWeight += Weight;
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void SSRC_FilterProbes(uint3 GroupThreadID : SV_GroupThreadID, uint3 GroupID3 : SV_GroupID)
{
    const uint LocalID = GroupThreadID.x;
    const uint GroupID = GroupID3.x;
    if (GroupID >= uint(SSRC_GetTotalProbeCount()))
        return;

    const int2 ProbeIndex = giProbeIndexFromLinear(GroupID);
    const ProbeHeader Header = GetScreenProbeHeader(ProbeIndex);
    // Thread group early out if the probe is not valid
    if (!Header.bValid)
        return;

    const int2 ProbeScreenCoords = Header.ScreenCoords;
    const int2 TileIndex = ProbeScreenCoords / TILE_SIZE;
    const float ReprojectionTrust = SSRC_GetProbeHistoryTrust(ProbeIndex);

    const ONB Basis = buildONB(Header.Normal);
    const float3 Tangent = Basis.u;
    const float3 Bitangent = Basis.v;

    float3 SH_Coefficients[9];
    for (int i = 0; i < 9; i++)
    {
        SH_Coefficients[i] = float3(0.0f);
    }

    for (uint BaseProbeTexelIndex = 0u; BaseProbeTexelIndex < uint(SSRC_PROBE_TEXTURE_TEXEL_COUNT);
         BaseProbeTexelIndex += uint(WAVE_SIZE))
    {
        const uint ProbeTexelIndex = BaseProbeTexelIndex + LocalID;
        const int2 ProbeTexelCoords = int2(int(ProbeTexelIndex % uint(SSRC_PROBE_TEXTURE_SIZE)),
                                           int(ProbeTexelIndex / uint(SSRC_PROBE_TEXTURE_SIZE)));
        const float2 ProbeTexelUV = (float2(ProbeTexelCoords) + 0.5f) / float(SSRC_PROBE_TEXTURE_SIZE);
        const float3 ProbeLocalTexelDirection = hemiOctahedron01ToUnitVectorA(ProbeTexelUV);
        const float3 ProbeWorldTexelDirection = Tangent * ProbeLocalTexelDirection.x +
                                                Bitangent * ProbeLocalTexelDirection.y +
                                                Header.Normal * ProbeLocalTexelDirection.z;
        const float4 TexelRadianceDepth = GetScreenProbeOctahedronRadianceDepth(ProbeIndex, ProbeTexelCoords);
        const float3 HitPosition = Header.Position + ProbeWorldTexelDirection * TexelRadianceDepth.w;

        float MaxWeight = max(ReprojectionTrust, 0.1f);
        float3 SumRadiance = float3(0.0f);
        float SumWeight = 0.0f;

        if (UB.SSRC_ProbeFiltering != 0u)
        {
            int2 Offsets[4];
            Offsets[0] = int2(-1, 0);
            Offsets[1] = int2(1, 0);
            Offsets[2] = int2(0, -1);
            Offsets[3] = int2(0, 1);
            for (uint OffsetIndex = 0u; OffsetIndex < 4u; OffsetIndex++)
            {
                GatherProbeRadiance(Header.Position, Header.LinearDepth, HitPosition, TileIndex + Offsets[OffsetIndex],
                                    SumRadiance, SumWeight, MaxWeight);
            }
        }

        if (UB.SSRC_ProbeFiltering != 0u && ReprojectionTrust < 0.8f)
        {
            int2 Offsets[8];
            Offsets[0] = int2(-2, 0);
            Offsets[1] = int2(2, 0);
            Offsets[2] = int2(0, -2);
            Offsets[3] = int2(0, 2);
            Offsets[4] = int2(-1, 1);
            Offsets[5] = int2(1, 1);
            Offsets[6] = int2(-1, -1);
            Offsets[7] = int2(1, -1);
            for (uint OffsetIndex = 0u; OffsetIndex < 8u; OffsetIndex++)
            {
                GatherProbeRadiance(Header.Position, Header.LinearDepth, HitPosition, TileIndex + Offsets[OffsetIndex],
                                    SumRadiance, SumWeight, MaxWeight);
            }
        }

        SumRadiance += TexelRadianceDepth.xyz * MaxWeight;
        SumWeight += MaxWeight;

        const float3 NewRadiance = SumRadiance / SumWeight;
        const float4 NewRadianceDepth = sanitizeNonNeg(float4(NewRadiance, TexelRadianceDepth.w), FP16_MAX);
        // The probe_color[prev] store, read by the next frame's SSRC_SampleProbeUpdateRays for
        // probes without history (see above).
        WriteScreenProbeOctahedronRadianceDepth(ProbeIndex, ProbeTexelCoords, NewRadianceDepth, true);

        // Accumulate SH coefficients
        float Coefficients[9];
        shGetCoefficients(ProbeWorldTexelDirection, Coefficients);
        const float AreaCorrection = 1.0f;
        for (int i = 0; i < 9; i++)
        {
            SH_Coefficients[i] += Coefficients[i] * NewRadiance * AreaCorrection;
        }
    }

    // Write SH coefficients
    for (int i = 0; i < 9; i++)
    {
        // Multiply by TWO_PI to monte-carlo integrate to retrieve the coefficients
        // (TWO_PI: Hemispherical integration)
        SH_Coefficients[i] = WaveActiveSum(SH_Coefficients[i]) * (1.0f / float(SSRC_PROBE_TEXTURE_TEXEL_COUNT)) * TWO_PI;
        SH_Coefficients[i] = sanitizeSigned(SH_Coefficients[i], FP16_MAX);
    }
    if (WaveIsFirstLane())
    {
        WriteScreenProbeSHCoefficients(ProbeIndex, SH_Coefficients);
    }
}

// ---------------------------------------------------------------------------------------------
// SSRC_PadProbeTextureEdges
// ---------------------------------------------------------------------------------------------
// Indirect PG (one 32-lane workgroup per probe, uniform and adaptive, written by
// SSRC_PrepareProbeProcessing), after SSRC_FilterProbes' CC. Workgroup g = probe g
// (giProbeIndexFromLinear); invalid probes return and leave their block as it was. For a valid
// probe P with 8 x 8 texels T(x, y) = probe_color[cur] at P * 8 + (x, y) (SSRC_UpdateProbes'
// output; SSRC_FilterProbes does not change [cur]) and 10 x 10 block
// B(u, v) = probe_sample_color at P * 10 + (u, v), u, v in [0, 10):
//   B(u, v) = T(clamp(u - 1, 0, 7), clamp(v - 1, 0, 7))
// i.e. the interior B(x + 1, y + 1) = T(x, y) and each border texel repeats the nearest edge
// texel of the same probe (corners: the corner texel). Clamp-to-edge, no wrap across the
// hemi-octahedral seams: SampleScreenProbeRadianceDepth (gi_integrate) samples bilinearly at
// P * 10 + 1 + 8 * unitVectorToHemiOctahedron01A(direction), a position in
// [P * 10 + 1, P * 10 + 9] (texel units), so its 2 x 2 footprint covers texels P * 10 + [0, 9]
// only, i.e. stays inside the block. Within half a texel of the interior edge the footprint
// includes the border, which repeats the edge texel, so such a sample returns the edge texel's
// value instead of blending with the next probe's block.
// Lanes: lane u < 10 writes the top row B(u, 0) and bottom row B(u, 9), lane v < 8 the left
// column B(0, v + 1) and right column B(9, v + 1), and every lane 2 interior texels.
//
// Data: the unfiltered texels of g_RWProbeColorTexture (= [cur]): the spatial filter of
// SSRC_FilterProbes reaches only the SH and probe_color[prev] (see SSRC_FilterProbes).
// Reader: SSRC_Integrate, low-frequency specular fallback -> fallback_reflection[cur] (the only
// reader of probe_sample_color).
//
// The workgroup index is range checked against SSRC_GetTotalProbeCount() (PG has exactly that
// many groups).
// Wave intrinsics: none.
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void SSRC_PadProbeTextureEdges(uint3 GroupThreadID : SV_GroupThreadID, uint3 GroupID3 : SV_GroupID)
{
    const int LocalID = int(GroupThreadID.x);
    const uint GroupID = GroupID3.x;
    if (GroupID >= uint(SSRC_GetTotalProbeCount()))
        return;

    const int2 ProbeIndex = giProbeIndexFromLinear(GroupID);
    const ProbeHeader Header = GetScreenProbeHeader(ProbeIndex);
    // Thread group early out if the probe is not valid
    if (!Header.bValid)
        return;

    const int2 BaseDstTexCoords = ProbeIndex * SSRC_PADDED_PROBE_TEXTURE_SIZE;
    const int LastTexel = SSRC_PROBE_TEXTURE_SIZE - 1;

    // Top (v = 0) and bottom (v = 9) rows, corners included.
    if (LocalID < SSRC_PADDED_PROBE_TEXTURE_SIZE)
    {
        const int SrcX = clamp(LocalID - 1, 0, LastTexel);
        g_RWProbeSampleColorTexture[uint2(BaseDstTexCoords + int2(LocalID, 0))] =
            GetScreenProbeOctahedronRadianceDepth(ProbeIndex, int2(SrcX, 0));
        g_RWProbeSampleColorTexture[uint2(BaseDstTexCoords + int2(LocalID, SSRC_PROBE_TEXTURE_SIZE + 1))] =
            GetScreenProbeOctahedronRadianceDepth(ProbeIndex, int2(SrcX, LastTexel));
    }
    // Left (u = 0) and right (u = 9) columns between the rows.
    if (LocalID < SSRC_PROBE_TEXTURE_SIZE)
    {
        g_RWProbeSampleColorTexture[uint2(BaseDstTexCoords + int2(0, LocalID + 1))] =
            GetScreenProbeOctahedronRadianceDepth(ProbeIndex, int2(0, LocalID));
        g_RWProbeSampleColorTexture[uint2(BaseDstTexCoords + int2(SSRC_PROBE_TEXTURE_SIZE + 1, LocalID + 1))] =
            GetScreenProbeOctahedronRadianceDepth(ProbeIndex, int2(LastTexel, LocalID));
    }
    // Interior: B(x + 1, y + 1) = T(x, y).
    for (int BaseTexelRank = 0; BaseTexelRank < SSRC_PROBE_TEXTURE_TEXEL_COUNT; BaseTexelRank += WAVE_SIZE)
    {
        const int TexelRank = BaseTexelRank + LocalID;
        const int2 TexelCoords = int2(TexelRank % SSRC_PROBE_TEXTURE_SIZE, TexelRank / SSRC_PROBE_TEXTURE_SIZE);
        g_RWProbeSampleColorTexture[uint2(GetScreenProbeSampleColorCoords(ProbeIndex, TexelCoords))] =
            GetScreenProbeOctahedronRadianceDepth(ProbeIndex, TexelCoords);
    }
}
