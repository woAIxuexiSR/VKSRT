// G-buffer stage kernels (GIGBufferStage) and the shared indirect argument generator. Entries:
//   GIClearCounters             W, 1 workgroup: per-frame counters -> 0
//   GIGenerateDispatchIndirect  1 thread, recorded before every indirect dispatch: counter ->
//                               indirect dispatch arguments, clamped
//   GBufferPrimaryRays          T x T, one thread per pixel: RayQuery primary rays -> the
//                               GI G-buffer planes and VKSRT's shared GBuffer
//   FilterDepth                 T x T, one thread per pixel: G_depth -> G_filtered_depth[cur]
//   GenerateNearHZB             T x T, one dispatch per mip k (push constant arg0 = k):
//                               near_HZB mip k = 2x2 min of mip k - 1 (of G_zdepth[cur] for k = 0)
//   ReconstructNormals          T x T, one thread per pixel: normals from G_filtered_depth
//                               -> G_normal[cur]; dispatched only if UB.UseReconstructedNormals
// Every pipeline is created with requiredSubgroupSize = 32 (gi_kernels.h); no kernel here uses
// wave intrinsics.

#include "gi_constants.h"

import gi_bindings;
import gi_common;      // GetCameraDescription, film / NDC helpers, ZDEPTH_INF
import packing;        // sanitizeNonNeg, FP16_MAX
import gi_material;    // giEncodeGBufferMaterial
import gi_raytrace;    // giTraceClosest
import material;       // Material (g_SceneMaterialBuffer elements)

// Shared by every entry of this file. GIGenerateDispatchIndirect: GI_GDI_* layout below;
// GenerateNearHZB: arg0 = mip level k.
[[vk::push_constant]]
GIPushConstants pc;

// ---------------------------------------------------------------------------------------------
// GIClearCounters
// ---------------------------------------------------------------------------------------------
// Clears every gCounters entry except the hash grid state that persists across frames:
//   HASH_FREE_TILE_COUNT                      size of the free tile list
//   HASH_ACTIVE_TILE_COUNT_{1 - FrameParity}  previous frame's active tile count, read by the
//                                             tile re-insertion of this frame
//                                             (SSRC_ReInsertHashGridTiles)
// HASH_ACTIVE_TILE_COUNT_{FrameParity}, the copy this frame fills, is cleared. The other
// cleared counters are rebuilt from scratch every frame (ray queues, light grid list allocator,
// probe counts, hit shade list, update tile list, debug counts, STAT_*).
// Entries past GI_COUNTER_ENUM_COUNT are unused and cleared as well.
bool giIsPersistentCounter(uint counter, uint frameParity)
{
    if (counter == GI_COUNTER_HASH_FREE_TILE_COUNT)
        return true;
    if (counter == GI_COUNTER_HASH_ACTIVE_TILE_COUNT_0 + (1u - frameParity))
        return true;
    return false;
}

[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void GIClearCounters(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint counter = dispatchThreadID.x;
    if (counter >= GI_COUNTER_COUNT)
        return;
    if (giIsPersistentCounter(counter, UB.FrameParity & 1u))
        return;
    gCounters[counter] = 0;
}

// ---------------------------------------------------------------------------------------------
// GIGenerateDispatchIndirect (indirect arguments plus an optional counter copy / clear)
// ---------------------------------------------------------------------------------------------
// Push constants (GI_GDI_* in gi_constants.h, packed by giPackIndirectArgsRequest):
//   arg0 = source counter | slot << 8 | copy target << 16 | clear target << 24 (GI_GDI_NONE = none)
//   arg1 = limit, arg2 = threads per workgroup, arg3 = copy source
// Order: clamp and write back, indirect arguments, copy, clear. The copy source is read after
// the write-back, so copying the source counter copies the clamped count.
uint giGdiField(uint packed, uint shift)
{
    return (packed >> shift) & GI_GDI_FIELD_MASK;
}

// ceil(count / groupSize) without the uint overflow of (count + groupSize - 1) / groupSize
// (giDivRoundUp in gi_cpu_ref.h).
uint giDivRoundUp(uint count, uint groupSize)
{
    return count / groupSize + ((count % groupSize) != 0u ? 1u : 0u);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void GIGenerateDispatchIndirect()
{
    const uint sourceCounter = giGdiField(pc.arg0, GI_GDI_SOURCE_SHIFT);
    const uint slot = giGdiField(pc.arg0, GI_GDI_SLOT_SHIFT);
    const uint copyTarget = giGdiField(pc.arg0, GI_GDI_COPY_TARGET_SHIFT);
    const uint clearTarget = giGdiField(pc.arg0, GI_GDI_CLEAR_TARGET_SHIFT);
    const uint limit = pc.arg1;
    const uint groupSize = max(pc.arg2, 1u);
    const uint copySource = pc.arg3;

    // The CPU validates every index; out-of-range values (never packed) do nothing.
    if (sourceCounter >= GI_COUNTER_COUNT || slot >= GI_INDIRECT_SLOT_COUNT)
        return;

    // The downstream kernels see at most `limit` items.
    const uint count = min(gCounters[sourceCounter], limit);
    gCounters[sourceCounter] = count;

    GIDispatchIndirectCommand command;
    command.ThreadGroupCountX = giDivRoundUp(count, groupSize);
    command.ThreadGroupCountY = 1u;
    command.ThreadGroupCountZ = 1u;
    command.Padding0 = 0u;
    gIndirectArgs[slot] = command;

    if (copyTarget < GI_COUNTER_COUNT && copySource < GI_COUNTER_COUNT)
        gCounters[copyTarget] = gCounters[copySource];
    if (clearTarget < GI_COUNTER_COUNT)
        gCounters[clearTarget] = 0u;
}

// ---------------------------------------------------------------------------------------------
// GBufferPrimaryRays (ray-traced GI G-buffer)
// ---------------------------------------------------------------------------------------------
// One primary ray per pixel through the pixel centre: NDC2 = UVToNDC2((pixel + 0.5) / film), so
// row 0 is the top of the view (NDC y = +1, as path_tracing), direction
// normalize(Direction + Right * NDC2.x + Up * NDC2.y) (MainCamera's Right / Up are scaled by the
// field of view, see CameraDescription), TMin = 0, TMax = FarPlane, traced with
// giTraceClosest (no culling, FORCE_OPAQUE).
//
// Plane contents, written in the encoding the readers decode (FetchMaterial, FilterDepth,
// ZDepthToLinear users, FinalComposition):
//   plane                  hit                                       miss (empty pixel)
//   G_world_position       (world position, 1)                       0
//   G_normal[cur]   rgba8  (N * 0.5 + 0.5, 1); readers decode        0 (decodes to
//                          normalize(2 n - 1)                        normalize(-1, -1, -1))
//   G_depth         rg16f  (linear depth, 1): view-space depth along  (0, 0): 0 = infinitely far
//                          Direction, so that RecoverWorldSpacePosition
//                          (C, film, depth) = hit; weight 1
//   G_zdepth[cur]   r32f   ProjectionView * hit, z / w (D3D z in [0, 1]) ZDEPTH_INF (readers test <= 1)
//   G_albedo_alpha  rgba8  (Albedo + F0, 1)                          0: alpha < OpaqueThreshold marks
//                                                                    the pixel empty (FilterDepth)
//   G_material      rg8    (sqrt(Material.roughness), metallic)      0
//   G_emission_alpha rgba16f (emission.rgb * emission.a, 1)          0
// N is GIHit.shadingNormal (interpolated vertex normal facing the ray); albedo / material / emission come from giEncodeGBufferMaterial (gi_material
// header). Emission is clamped to the fp16 range so that a very bright emitter cannot store +Inf.
//
// Shared GBuffer (readers bilateral.slang, taa.slang): the values path_tracing.slang
// writes at depth 0, i.e. (position, 1), (N, 1), (Material.baseColor.rgb, 1) on a hit and 0 on a
// miss. Written only inside the GBuffer's own extent, which main.cpp fixes at start-up and which
// can differ from the GI extent after a resize.
[shader("compute")]
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void GBufferPrimaryRays(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadID.xy;
    CameraDescription C = GetCameraDescription();
    if (IsOutOfFilm(C, pixel))
        return;

    const float2 NDC2 = FilmToNDC2(C, float2(pixel) + 0.5f);
    const float3 Origin = NDC2ToCameraOrigin(C, NDC2);
    // Direction + Right * NDC2.x + Up * NDC2.y; its component along the unit Direction is 1.
    const float3 DirectionUnnormalized = NDC2ToCameraDirectionUnnormalized(C, NDC2);
    const float DirectionLength = length(DirectionUnnormalized);
    const float3 Direction = DirectionUnnormalized / DirectionLength;

    const GIHit Hit = giTraceClosest(Origin, Direction, 0.0f, C.FarPlane);

    float4 WorldPosition = float4(0.0f);
    float4 PackedNormal = float4(0.0f);
    float2 Depth = float2(0.0f);
    float ZDepth = ZDEPTH_INF;
    float4 AlbedoAlpha = float4(0.0f);
    float2 RoughnessMetallic = float2(0.0f);
    float4 EmissionAlpha = float4(0.0f);
    float4 SharedNormal = float4(0.0f);
    float4 SharedAlbedo = float4(0.0f);

    if (Hit.hit)
    {
        const Material M = g_SceneMaterialBuffer[Hit.materialIndex];
        const GIGBufferMaterial G = giEncodeGBufferMaterial(M);
        const float3 N = Hit.shadingNormal;

        WorldPosition = float4(Hit.position, 1.0f);
        PackedNormal = float4(N * 0.5f + 0.5f, 1.0f);
        // t along the unit ray = LinearDepth * |DirectionUnnormalized|.
        Depth = float2(Hit.t / DirectionLength, 1.0f);

        // Clip space of the GI projection (perspectiveRH_ZO): w = view depth > 0 for any hit
        // with t > 0. A hit at the eye (t = 0) has no defined z; store the near plane's.
        const float4 Clip = mul(C.ProjectionView, float4(Hit.position, 1.0f));
        ZDepth = Clip.w > 0.0f ? Clip.z / Clip.w : 0.0f;

        AlbedoAlpha = G.AlbedoAlpha;
        RoughnessMetallic = G.RoughnessMetallic;
        EmissionAlpha = float4(min(G.EmissionAlpha.rgb, float3(FP16_MAX)), G.EmissionAlpha.a);

        SharedNormal = float4(N, 1.0f);
        SharedAlbedo = float4(M.baseColor.rgb, 1.0f);
    }

    g_RW_GWorldPositionTexture[pixel] = WorldPosition;
    g_RW_GNormalTexture[pixel] = PackedNormal;
    g_RW_GDepthTexture[pixel] = Depth;
    g_RW_GZDepthTexture[pixel] = ZDepth;
    g_RW_GColorTexture[pixel] = AlbedoAlpha;
    g_RW_GMaterialTexture[pixel] = RoughnessMetallic;
    g_RW_GEmissionAlphaTexture[pixel] = EmissionAlpha;

    uint2 SharedDimensions;
    g_RWSharedGBufferPositionTexture.GetDimensions(SharedDimensions.x, SharedDimensions.y);
    if (all(pixel < SharedDimensions))
    {
        g_RWSharedGBufferPositionTexture[pixel] = WorldPosition;
        g_RWSharedGBufferNormalTexture[pixel] = SharedNormal;
        g_RWSharedGBufferAlbedoTexture[pixel] = SharedAlbedo;
    }
}

// ---------------------------------------------------------------------------------------------
// FilterDepth
// ---------------------------------------------------------------------------------------------
// Weighted average of the linear depth over a
// (2 DepthFilterRadius + 1)^2 window, tap weight opacity / (1 + |dx| + |dy|); taps with
// alpha < OpaqueThreshold are skipped, and a pixel that is itself below the threshold (or whose
// summed weight is) gets 0, "infinitely far".
//
// Inputs, as GBufferPrimaryRays wrote them:
//   G_depth.r        linear depth of the hit, 0 on a miss (G_depth.g, the weight, is always 1)
//   G_albedo_alpha.a 1 on a hit, 0 on a miss
// Hence miss pixels stay 0, hit pixels next to misses average their hit neighbours only, and
// with DepthFilterRadius = 0 the result is G_depth.r of every hit pixel. With the default
// DepthFilterRadius = 1, pixels on depth discontinuities average the depths on both sides.
float TapDepth(CameraDescription C, int2 TapCoords)
{
    TapCoords = clamp(TapCoords, int2(0), C.FilmDimensions - 1);
    return GetDepthTexture(C).Load(int3(TapCoords, 0)).r;
}

[shader("compute")]
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void FilterDepth(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 DispatchID = dispatchThreadID.xy;
    CameraDescription C = GetCameraDescription();
    if (IsOutOfFilm(C, DispatchID))
        return;

    float SumWeight = 0.0f;
    float SumDepth = 0.0f;
    bool bTransparent = false;
    const int Radius = UB.DepthFilterRadius;
    for (int dx = -Radius; dx <= Radius; dx++)
    {
        for (int dy = -Radius; dy <= Radius; dy++)
        {
            const int2 TapCoords = int2(DispatchID) + int2(dx, dy);
            if (IsOutOfFilm(C, TapCoords))
                continue;
            const float Depth = TapDepth(C, TapCoords);
            float Opacity = GetColorTexture(C).Load(int3(TapCoords, 0)).w;
            if (Opacity < UB.OpaqueThreshold)
            {
                // Do not let semi-transparent pixels with large error leak into
                // the depth buffer.
                Opacity = 0.0f;
                if (dx == 0 && dy == 0)
                    bTransparent = true;
                continue;
            }
            const float Weight = Opacity * (1.0f / float(1 + abs(dx) + abs(dy)));
            SumWeight += Weight;
            SumDepth += Depth * Weight;
        }
    }

    if (SumWeight <= UB.OpaqueThreshold || bTransparent)
        SumDepth = 0.0f;
    const float FilteredDepth = SumDepth / max(SumWeight, 1e-6f);
    GetRWFilteredDepthTexture(C)[DispatchID] = FilteredDepth;
}

// ---------------------------------------------------------------------------------------------
// GenerateNearHZB
// ---------------------------------------------------------------------------------------------
// near_HZB is B x B with B = max(ceilPow2(W), ceilPow2(H)) / 2 and log2(B) + 1 mips.
// SSRCGIPass records one dispatch per mip k = 0 .. mips - 1 with arg0 = k and a CC barrier
// after each, and the switch below picks the two statically known storage images of
// level k:
//   k = 0   G_zdepth[cur] (W x H, D3D z, ZDEPTH_INF on empty pixels) -> g_RWNearHZBMip0Texture
//   k > 0   g_RWNearHZBMip<k-1>Texture                               -> g_RWNearHZBMip<k>Texture
// Binding k views mip min(k, mips - 1), so for every k < mips the two bindings are two
// different mips and binding k is mip k.
//
// Reduction ("near" = nearest surface): out[p] = min over the 2x2 taps 2p + {0,1}^2 of the
// input. A tap outside the input's extent contributes 0 (the initial value), so mip 0
// texels that cover pixels beyond W x H hold 0. The SSRT clips rays to the screen
// (gi_ssrt.slang, LineBoxIntersect with UVToHZB_ScaleOffset), so it never relies on those texels.
// Mips k >= 1 always have all 4 taps in range (B is a power of two).
#if GI_NEAR_HZB_MAX_MIPS != 13
#error "GenerateNearHZB: the switch below covers exactly 13 near HZB mip bindings"
#endif

void giDownsampleNearHZB(RWTexture2D<float> InTexture, RWTexture2D<float> OutTexture, uint2 DispatchID)
{
    uint2 Dimensions;
    uint2 OutDimensions;
    InTexture.GetDimensions(Dimensions.x, Dimensions.y);
    OutTexture.GetDimensions(OutDimensions.x, OutDimensions.y);
    if (any(DispatchID >= OutDimensions))
        return;

    const uint2 BaseCoords = DispatchID * 2u;
    float4 ZDepths = float4(0.0f);
    [unroll]
    for (uint dx = 0u; dx < 2u; dx++)
    {
        [unroll]
        for (uint dy = 0u; dy < 2u; dy++)
        {
            const uint2 TapCoords = BaseCoords + uint2(dx, dy);
            if (any(TapCoords >= Dimensions))
                continue;
            ZDepths[dx + dy * 2u] = InTexture[TapCoords];
        }
    }
    const float MinZDepth = min(min(ZDepths.x, ZDepths.y), min(ZDepths.z, ZDepths.w));
    OutTexture[DispatchID] = MinZDepth;
}

[shader("compute")]
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void GenerateNearHZB(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 DispatchID = dispatchThreadID.xy;
    // Uniform across the dispatch: no divergence.
    switch (pc.arg0)
    {
    case 0u:  giDownsampleNearHZB(g_RW_GZDepthTexture,     g_RWNearHZBMip0Texture,  DispatchID); break;
    case 1u:  giDownsampleNearHZB(g_RWNearHZBMip0Texture,  g_RWNearHZBMip1Texture,  DispatchID); break;
    case 2u:  giDownsampleNearHZB(g_RWNearHZBMip1Texture,  g_RWNearHZBMip2Texture,  DispatchID); break;
    case 3u:  giDownsampleNearHZB(g_RWNearHZBMip2Texture,  g_RWNearHZBMip3Texture,  DispatchID); break;
    case 4u:  giDownsampleNearHZB(g_RWNearHZBMip3Texture,  g_RWNearHZBMip4Texture,  DispatchID); break;
    case 5u:  giDownsampleNearHZB(g_RWNearHZBMip4Texture,  g_RWNearHZBMip5Texture,  DispatchID); break;
    case 6u:  giDownsampleNearHZB(g_RWNearHZBMip5Texture,  g_RWNearHZBMip6Texture,  DispatchID); break;
    case 7u:  giDownsampleNearHZB(g_RWNearHZBMip6Texture,  g_RWNearHZBMip7Texture,  DispatchID); break;
    case 8u:  giDownsampleNearHZB(g_RWNearHZBMip7Texture,  g_RWNearHZBMip8Texture,  DispatchID); break;
    case 9u:  giDownsampleNearHZB(g_RWNearHZBMip8Texture,  g_RWNearHZBMip9Texture,  DispatchID); break;
    case 10u: giDownsampleNearHZB(g_RWNearHZBMip9Texture,  g_RWNearHZBMip10Texture, DispatchID); break;
    case 11u: giDownsampleNearHZB(g_RWNearHZBMip10Texture, g_RWNearHZBMip11Texture, DispatchID); break;
    case 12u: giDownsampleNearHZB(g_RWNearHZBMip11Texture, g_RWNearHZBMip12Texture, DispatchID); break;
    default: break; // the init check keeps the mip count <= GI_NEAR_HZB_MAX_MIPS
    }
}

// ---------------------------------------------------------------------------------------------
// ReconstructNormals
// ---------------------------------------------------------------------------------------------
// Normal from the filtered depth of the 4-neighbourhood
// (HIGH_QUALITY_NORMAL_RECONSTRUCTION, defined in gi_constants.h: 2 taps per side, the side
// with the smaller second difference wins), facing the camera. SSRCGIPass dispatches it only
// while UB.UseReconstructedNormals != 0 (default 0: the ray-traced G_normal is kept), so the
// else branch below, which blends the reconstructed normal into G_normal, is not reached.
//
// In-place update of G_normal[cur]: each thread reads G_normal only at its own pixel (else
// branch) and writes only its own pixel; the neighbourhood reads go to G_filtered_depth[cur]
// (sampled view, written by FilterDepth before the CC barrier). There is no cross-thread
// hazard.
//
// A pixel whose neighbours have depth 0 (misses) gets a NaN normal. Vulkan does not define the
// UNORM store of NaN, so giPackNormalUnorm converts explicitly (NaN -> 0, clamp to [0, 1]). 0 is
// also what GBufferPrimaryRays writes on a miss.
float4 giPackNormalUnorm(float3 Normal)
{
    return float4(sanitizeNonNeg(Normal * 0.5f + 0.5f, 1.0f), 1.0f);
}

float TapDepthFiltered(CameraDescription C, int2 TapCoords)
{
    if (any(TapCoords < int2(0)) || any(TapCoords >= C.FilmDimensions))
        return 0.0f;
    return GetFilteredDepthTexture(C).Load(int3(TapCoords, 0));
}

[shader("compute")]
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void ReconstructNormals(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 DispatchID = dispatchThreadID.xy;
    CameraDescription C = GetCameraDescription();
    if (IsOutOfFilm(C, DispatchID))
        return;
    const int2 TexCoords = int2(DispatchID);
    const float Depth = TapDepthFiltered(C, TexCoords);
    const float3 CameraDirection = NDC2ToCameraDirection(C, FilmToNDC2(C, float2(TexCoords) + 0.5f));

#ifndef HIGH_QUALITY_NORMAL_RECONSTRUCTION
    const float4 Depths = float4(
        TapDepthFiltered(C, TexCoords - int2(1, 0)),
        TapDepthFiltered(C, TexCoords + int2(1, 0)),
        TapDepthFiltered(C, TexCoords - int2(0, 1)),
        TapDepthFiltered(C, TexCoords + int2(0, 1)));
    const float3 Left = RecoverWorldSpacePosition(C, float2(TexCoords - int2(1, 0)) + 0.5f, Depths.x);
    const float3 Right = RecoverWorldSpacePosition(C, float2(TexCoords + int2(1, 0)) + 0.5f, Depths.y);
    const float3 Up = RecoverWorldSpacePosition(C, float2(TexCoords - int2(0, 1)) + 0.5f, Depths.z);
    const float3 Down = RecoverWorldSpacePosition(C, float2(TexCoords + int2(0, 1)) + 0.5f, Depths.w);
    const float3 HorizontalDerivative = normalize(Right - Left);
    const float3 VerticalDerivative = normalize(Down - Up);
    float3 Normal = normalize(cross(HorizontalDerivative, VerticalDerivative));
    if (dot(Normal, CameraDirection) > 0.0f)
        Normal = -Normal;
#else
    // Reference: https://atyuwen.github.io/posts/normal-reconstruction/
    // Horizontal 4 points
    const float4 H = float4(
        TapDepthFiltered(C, TexCoords - int2(1, 0)),
        TapDepthFiltered(C, TexCoords + int2(1, 0)),
        TapDepthFiltered(C, TexCoords - int2(2, 0)),
        TapDepthFiltered(C, TexCoords + int2(2, 0)));
    const float2 HError = abs(2.0f * H.xy - H.zw - Depth);
    float3 HDerivative = float3(0.0f);
    if (H.x != 0.0f && H.z != 0.0f && HError.x < HError.y)
    {
        const float3 A = RecoverWorldSpacePosition(C, float2(TexCoords - int2(1, 0)) + 0.5f, H.x);
        const float3 B = RecoverWorldSpacePosition(C, float2(TexCoords - int2(2, 0)) + 0.5f, H.z);
        HDerivative = normalize(B - A);
    }
    else
    {
        const float3 A = RecoverWorldSpacePosition(C, float2(TexCoords + int2(1, 0)) + 0.5f, H.y);
        const float3 B = RecoverWorldSpacePosition(C, float2(TexCoords + int2(2, 0)) + 0.5f, H.w);
        HDerivative = normalize(A - B);
    }
    // Vertical 4 points
    const float4 V = float4(
        TapDepthFiltered(C, TexCoords - int2(0, 1)),
        TapDepthFiltered(C, TexCoords + int2(0, 1)),
        TapDepthFiltered(C, TexCoords - int2(0, 2)),
        TapDepthFiltered(C, TexCoords + int2(0, 2)));
    const float2 VError = abs(2.0f * V.xy - V.zw - Depth);
    float3 VDerivative = float3(0.0f);
    if (V.x != 0.0f && V.z != 0.0f && VError.x < VError.y)
    {
        const float3 A = RecoverWorldSpacePosition(C, float2(TexCoords - int2(0, 1)) + 0.5f, V.x);
        const float3 B = RecoverWorldSpacePosition(C, float2(TexCoords - int2(0, 2)) + 0.5f, V.z);
        VDerivative = normalize(B - A);
    }
    else
    {
        const float3 A = RecoverWorldSpacePosition(C, float2(TexCoords + int2(0, 1)) + 0.5f, V.y);
        const float3 B = RecoverWorldSpacePosition(C, float2(TexCoords + int2(0, 2)) + 0.5f, V.w);
        VDerivative = normalize(A - B);
    }
    float3 Normal = normalize(cross(HDerivative, VDerivative));
    if (dot(Normal, CameraDirection) > 0.0f)
        Normal = -Normal;
#endif

    if (UB.UseReconstructedNormals != 0u)
    {
        GetRWNormalTexture(C)[DispatchID] = giPackNormalUnorm(Normal);
    }
    else
    {
        // Just fine tune the normal in case it's broken (not reached, see above).
        const float3 OriginalNormal = normalize(GetRWNormalTexture(C)[DispatchID].xyz * 2.0f - 1.0f);
        const float OriginalNormalTrust =
            UB.OriginalNormalWeight * sqrt(saturate(10.0f * dot(OriginalNormal, -CameraDirection)));
        const float3 CompositeNormal = normalize(OriginalNormalTrust * OriginalNormal + Normal);
        GetRWNormalTexture(C)[DispatchID] = giPackNormalUnorm(CompositeNormal);
    }
}
