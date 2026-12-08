// Inline ray tracing (compute RayQuery) for the GI kernels.
//
// Every GI trace (the four trace entries and GBufferPrimaryRays) calls one of:
//   giTraceClosest   RayQuery<RAY_FLAG_FORCE_OPAQUE>, returns the committed hit's attributes
//   giTraceOccluded  adds RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH (visibility only)
// traceRays<MODE, INDIRECT> (end of this file) is the shared body of the stochastic trace
// entries on top of giTraceClosest; its MODE values are the MODE_* constants of gi_ssrt.
// Shared choices:
//   - No back-face culling. RayTracingModel already disables facing culling on its TLAS
//     instances, and Cornell box walls and emitters are seen from both sides,
//     as in path_tracing.
//   - Instance mask 0xff (VKSRT instances all use 0xFF).
//   - Every geometry is opaque (FORCE_OPAQUE, BLAS built with VK_GEOMETRY_OPAQUE_BIT_KHR), so
//     there are no candidates to process and one Proceed() call completes the traversal.
//   - A ray with tMax <= tMin (or NaN bounds) is not traced and reported as a miss with
//     t = tMax; RayQuery requires 0 <= tMin <= tMax. Negative tMin is clamped to 0.
// Hit attributes are fetched from the scene segment of the unified descriptor set the way
// wf_extend.slang:93-118 does: CommittedInstanceID() indexes g_SceneMeshInfoBuffer, the triangle's
// indices come from (indexOffset + primitive) * 3, vertex attributes from index + vertexOffset,
// barycentrics from CommittedTriangleBarycentrics(), transforms from
// CommittedObjectToWorld3x4() / CommittedWorldToObject3x4().
// The trace entries compute their payload from GIHit: hit flag and distance,
// packNormal(normal), PackCachedMaterial / packRadianceU32(emission) of
// g_SceneMaterialBuffer[materialIndex] via gi_material.
//
// Imports gi_bindings (src/passes/ssrc_gi/modules/): see gi_common.slang for where this resolves.
module gi_raytrace;

import gi_bindings;
import gi_common;      // EvaluateSkyRadiance, ray queue access, PackCachedMaterial, camera helpers
import packing;        // packNormal, packRadianceU32, unpackUnorm16x2
import gi_material;    // GIMaterial, giMakeMaterial, giEmission
import gi_probes;      // GetProbeUpdateRayProbeIndex, GetScreenProbePosition
import gi_ssrt;        // MODE_SSRC / MODE_REFLECTION (the MODE values of traceRays),
                       // GetScreenTraceBiasedOrigin
import math_utils;     // transformPosition
import material;       // Material (g_SceneMaterialBuffer elements)
import wavefront_structs; // MeshInfo

public struct GIHit
{
    public bool   hit;
    public float  t;               // rq.CommittedRayT(); tMax on a miss
    public float3 position;        // world space: barycentric interpolation, then ObjectToWorld
    // Both normals are unit length and flipped to face the incoming ray (dot(n, dir) <= 0), as
    // path_tracing.slang:198-205 does for its shading normal.
    public float3 shadingNormal;   // interpolated vertex normal, WorldToObject transposed
    public float3 geometricNormal; // world-space triangle face normal
    public float2 uv;              // interpolated texcoords (currently unused by the GI)
    public uint   materialIndex;   // MeshInfo.matIndex, index into g_SceneMaterialBuffer
    // Miss only: EvaluateSkyRadiance (the constant sky); 0 on a hit.
    public float3 skyRadiance;
};

// n flipped so that it faces against dir.
public float3 giFaceForward(float3 n, float3 dir)
{
    return dot(n, dir) > 0.0f ? -n : n;
}

float3 giSceneVertex(uint index)
{
    uint base = index * 3u;
    return float3(g_SceneVertexBuffer[base], g_SceneVertexBuffer[base + 1u], g_SceneVertexBuffer[base + 2u]);
}

float3 giSceneNormal(uint index)
{
    uint base = index * 3u;
    return float3(g_SceneNormalBuffer[base], g_SceneNormalBuffer[base + 1u], g_SceneNormalBuffer[base + 2u]);
}

// Object-space normal -> world space with the transpose of WorldToObject's 3x3 part
// (math_utils.slang transformNormal, not normalised here).
float3 giTransformNormal(float3x4 worldToObject, float3 objectNormal)
{
    float3x3 normalMatrix = float3x3(
        float3(worldToObject[0][0], worldToObject[1][0], worldToObject[2][0]),
        float3(worldToObject[0][1], worldToObject[1][1], worldToObject[2][1]),
        float3(worldToObject[0][2], worldToObject[1][2], worldToObject[2][2]));
    return mul(normalMatrix, objectNormal);
}

GIHit giMakeMiss(float3 dir, float tMax)
{
    GIHit h;
    h.hit = false;
    h.t = tMax;
    h.position = float3(0.0f);
    h.shadingNormal = float3(0.0f);
    h.geometricNormal = float3(0.0f);
    h.uv = float2(0.0f);
    h.materialIndex = 0u;
    // The constant sky ignores the direction.
    h.skyRadiance = EvaluateSkyRadiance(-dir, 0.0f);
    return h;
}

// Attributes of a committed triangle hit.
GIHit giMakeHit(float3 dir, float t, uint instanceIndex, uint primitiveIndex, float2 bary2,
                float3x4 objectToWorld, float3x4 worldToObject)
{
    float3 bary = float3(1.0f - bary2.x - bary2.y, bary2.x, bary2.y);
    MeshInfo mi = g_SceneMeshInfoBuffer[instanceIndex];

    uint triBase = (uint(mi.indexOffset) + primitiveIndex) * 3u;
    uint i0 = g_SceneIndexBuffer[triBase + 0u] + uint(mi.vertexOffset);
    uint i1 = g_SceneIndexBuffer[triBase + 1u] + uint(mi.vertexOffset);
    uint i2 = g_SceneIndexBuffer[triBase + 2u] + uint(mi.vertexOffset);

    float3 w0 = transformPosition(objectToWorld, giSceneVertex(i0));
    float3 w1 = transformPosition(objectToWorld, giSceneVertex(i1));
    float3 w2 = transformPosition(objectToWorld, giSceneVertex(i2));

    float3 objN = bary.x * giSceneNormal(i0) + bary.y * giSceneNormal(i1) + bary.z * giSceneNormal(i2);
    float3 shadingN = giTransformNormal(worldToObject, objN);
    float3 faceN = cross(w1 - w0, w2 - w0);

    // Degenerate data: fall back to the other normal (or the reversed ray direction).
    bool faceValid = dot(faceN, faceN) > 1e-30f;
    bool shadingValid = dot(shadingN, shadingN) > 1e-30f;
    float3 geometric = faceValid ? normalize(faceN) : (shadingValid ? normalize(shadingN) : -dir);
    float3 shading = shadingValid ? normalize(shadingN) : geometric;

    GIHit h;
    h.hit = true;
    h.t = t;
    h.position = bary.x * w0 + bary.y * w1 + bary.z * w2;
    h.shadingNormal = giFaceForward(shading, dir);
    h.geometricNormal = giFaceForward(geometric, dir);
    h.uv = bary.x * g_SceneTexcoordBuffer[i0] + bary.y * g_SceneTexcoordBuffer[i1] + bary.z * g_SceneTexcoordBuffer[i2];
    h.materialIndex = uint(mi.matIndex);
    h.skyRadiance = float3(0.0f);
    return h;
}

// Closest opaque hit along origin + t * dir, t in [tMin, tMax]. dir must be normalised for t to
// be a distance (the GI always passes unit directions).
public GIHit giTraceClosest(float3 origin, float3 dir, float tMin, float tMax)
{
    tMin = max(tMin, 0.0f);
    if (!(tMax > tMin))
        return giMakeMiss(dir, tMax);

    RayDesc ray;
    ray.Origin = origin;
    ray.TMin = tMin;
    ray.Direction = dir;
    ray.TMax = tMax;

    RayQuery<RAY_FLAG_FORCE_OPAQUE> rq;
    rq.TraceRayInline(g_HWRT_AccelerationStructure, RAY_FLAG_FORCE_OPAQUE, 0xff, ray);
    rq.Proceed();

    if (rq.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
        return giMakeMiss(dir, tMax);

    return giMakeHit(dir, rq.CommittedRayT(), rq.CommittedInstanceID(), rq.CommittedPrimitiveIndex(),
                     rq.CommittedTriangleBarycentrics(), rq.CommittedObjectToWorld3x4(),
                     rq.CommittedWorldToObject3x4());
}

// True if any opaque geometry lies on origin + t * dir, t in [tMin, tMax] (shadow rays).
// hitT: distance of the accepted hit (rq.CommittedRayT(), in [tMin, tMax]), tMax on a miss.
// With ACCEPT_FIRST_HIT_AND_END_SEARCH the accepted hit is the first occluder the traversal
// finds, not necessarily the closest one on the segment.
public bool giTraceOccluded(float3 origin, float3 dir, float tMin, float tMax, out float hitT)
{
    hitT = tMax;
    tMin = max(tMin, 0.0f);
    if (!(tMax > tMin))
        return false;

    RayDesc ray;
    ray.Origin = origin;
    ray.TMin = tMin;
    ray.Direction = dir;
    ray.TMax = tMax;

    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rq;
    rq.TraceRayInline(g_HWRT_AccelerationStructure,
                      RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xff, ray);
    rq.Proceed();
    if (rq.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
        return false;
    hitT = rq.CommittedRayT();
    return true;
}

public bool giTraceOccluded(float3 origin, float3 dir, float tMin, float tMax)
{
    float hitT;
    return giTraceOccluded(origin, dir, tMin, tMax, hitT);
}

// ---------------------------------------------------------------------------------------------
// Origin of a screen ray (MODE_REFLECTION rays)
// ---------------------------------------------------------------------------------------------
// A ray spawned on a screen pixel (SpawnReflectionRays) stores no origin: the consumers recover
// it from the ray's film position (ray_to_trace_UV_position, unorm16x2) and the filtered linear
// depth of the pixel that position falls in. PixelCoords receives that pixel. The ray query
// trace (traceRays<MODE_REFLECTION>) and ResolveReflectionTraceResults both call this function
// and push the result along the G-buffer normal with gi_ssrt GetScreenTraceBiasedOrigin, so the
// hit distance stored by the trace rebuilds the same hit point in the resolve.
public float3 giFetchScreenRayOrigin(CameraDescription C, int RayIndex, out int2 PixelCoords)
{
    const float2 FilmPosition = unpackUnorm16x2(g_RWRayToTraceUVPositionBuffer[uint(RayIndex)]) * float2(C.FilmDimensions);
    PixelCoords = int2(FilmPosition);
    const float LinearDepth = GetFilteredDepthTexture(C).Load(int3(PixelCoords, 0));
    return RecoverWorldSpacePosition(C, FilmPosition, LinearDepth);
}

// ---------------------------------------------------------------------------------------------
// traceRays<MODE, INDIRECT>: stochastic trace entries
// ---------------------------------------------------------------------------------------------
// Generic entry body, instantiated per mode:
//   MODE      MODE_* of gi_ssrt (the same values as traceRaysInScreenSpace<MODE>)
//   INDIRECT  true: thread i handles entry i of ray list p; false: thread i handles ray i (no
//             ray indirection list). Either way threads with i >= RAY_TO_TRACE_COUNT_p return,
//             because the indirect compute dispatch is rounded up to 32 threads.
// RayListParity is the compaction parity p (GIPushConstants.arg0 of the entry).
//
// Modes:
//   MODE_SSRC        probe update rays (TraceProbeUpdateRays)
//   MODE_REFLECTION  reflection rays (TraceReflectionRays)
// Shadow rays are visibility queries on giTraceOccluded (gi_direct TraceShadowRays;
// TraceShadowRaysNoIndirection). Any other MODE fails to compile (static_assert).
//
// MODE_SSRC, per ray:
//   origin     the screen probe's world position (probe_world_position[cur] of
//              probe_update_ray_probe[ray / 32]). Not normal biased: the probe
//              position is already offset from its surface by SSRC_AllocateUniformProbes
//              (bent normal x depth x SSRC_PROBE_NORMAL_OFFSET), every valid update ray points
//              into the probe's upper hemisphere, and the later kernels rebuild the hit position
//              as probe position + direction x probe_update_ray_depth, which is exact only for a
//              trace that starts there.
//   direction  ray_to_trace_direction (octahedral unorm16x2)
//   TMin       ray_to_trace_flags: 0, or the SSRT continuation distance (measured by
//              traceRaysInScreenSpace from its normal-biased origin)
//   TMax       UB.RT_MaxTraceDistance
//   invalid    a ray marked hit with TMin 0 (SSRC_SampleProbeUpdateRays: pdf too low or
//              direction below the probe plane) is not traced and keeps its flags
// and writes:
//   ray_to_trace_flags   hit: hit bit | hit distance (rq.CommittedRayT(), from the probe
//                        position); miss: TMax without the hit bit
//   ray_to_trace_result  hit only: x = PackCachedMaterial(albedo, perceptual roughness) of the
//                        hit material, with albedo = giIndirectDiffuseAlbedo (the diffuse
//                        albedo; metal and glass reflect with their averaged Fresnel term,
//                        emitters 0),
//                        y = packNormal(geometric normal facing the ray origin); a miss keeps the
//                        value SSRC_SampleProbeUpdateRays wrote (0)
// A committed hit at distance exactly 0 counts as a miss.
//
// MODE_REFLECTION, per ray:
//   origin     giFetchScreenRayOrigin (ray film position + filtered depth) pushed along the
//              G-buffer normal by GetScreenTraceBiasedOrigin (gi_ssrt), as TraceShadowRays
//              (gi_direct) does: GI traces without back-face culling, so without the bias a
//              reflection ray could hit its own surface at t ~ 0 when the origin recovered from
//              the filtered depth lies slightly behind it. The SSRT continuation distance in
//              TMin is measured from the same biased origin (traceRaysInScreenSpace), so the
//              trace resumes where the screen trace stopped. ResolveReflectionTraceResults
//              rebuilds the hit point from the same biased origin.
//   direction  ray_to_trace_direction (octahedral unorm16x2, SpawnReflectionRays)
//   TMin       ray_to_trace_flags: 0, or the SSRT continuation distance
//   TMax       UB.RT_MaxTraceDistance
//   invalid    hit with TMin 0; never produced for reflection rays (SpawnReflectionRays writes
//              no hit, TMin 0; compaction drops the SSRT hits), handled like MODE_SSRC
// and writes:
//   ray_to_trace_flags   hit: hit bit | hit distance (from the biased origin); miss: TMax
//                        without the hit bit
//   ray_to_trace_result  hit only: x = packRadianceU32 of the hit material's emission
//                        (giEmission: emission.rgb * emission.a for MAT_EMISSIVE, else 0),
//                        y = packNormal(geometric normal facing the ray origin); a miss keeps
//                        the 0 SpawnReflectionRays wrote
//
// Both modes trace without back-face culling, FORCE_OPAQUE, with one Proceed() (see
// giTraceClosest).
public void traceRays<let MODE : uint, let INDIRECT : bool>(uint DispatchID, uint RayListParity)
{
    static_assert(MODE == MODE_SSRC || MODE == MODE_REFLECTION,
                  "traceRays<MODE, INDIRECT>: only MODE_SSRC and MODE_REFLECTION are supported");

    const uint Parity = RayListParity & 1u;
    if (DispatchID >= GetRayToTraceCount(Parity))
        return;
    const int RayIndex = INDIRECT ? int(FetchRayToTraceListEntry(Parity, DispatchID)) : int(DispatchID);

    // The origin is not stored in the ray queue for probe update and reflection rays
    // (bFetchOrigin = false).
    RayToTrace Ray = FetchRayToTrace(RayIndex, UB.RT_MaxTraceDistance, false);
    float3 TraceOrigin;
    if (MODE == MODE_SSRC)
    {
        // Recover probe update ray origin from probe position
        const int2 ProbeIndex = GetProbeUpdateRayProbeIndex(RayIndex);
        Ray.Origin = GetScreenProbePosition(ProbeIndex);
        TraceOrigin = Ray.Origin;
    }
    else
    {
        // Recover the reflection ray origin from its screen position (normal biased, see above)
        const CameraDescription C = GetCameraDescription();
        int2 PixelCoords;
        Ray.Origin = giFetchScreenRayOrigin(C, RayIndex, PixelCoords);
        TraceOrigin = GetScreenTraceBiasedOrigin(C, Ray.Origin);
    }
    // Early out if the ray is invalid
    if (!Ray.IsValid())
        return;

    const GIHit Hit = giTraceClosest(TraceOrigin, Ray.Direction, Ray.RayTMin, Ray.RayTMax);

    // Write the result to the output buffer
    const bool bHit = Hit.hit && Hit.t != 0.0f;
    WriteRayTraceFlags(RayIndex, bHit, bHit ? Hit.t : Ray.RayTMax);
    // Extra hit results
    if (bHit)
    {
        const Material SceneMaterial = g_SceneMaterialBuffer[Hit.materialIndex];
        if (MODE == MODE_SSRC)
        {
            const GIMaterial M = giMakeMaterial(SceneMaterial, Hit.geometricNormal);
            g_RWRayToTraceResultBuffer[uint(RayIndex)] =
                uint2(PackCachedMaterial(giIndirectDiffuseAlbedo(M), M.Roughness), packNormal(Hit.geometricNormal));
        }
        else
        {
            // If an emissive object is hit, the emission is stored in the hit result buffer
            g_RWRayToTraceResultBuffer[uint(RayIndex)] =
                uint2(packRadianceU32(giEmission(SceneMaterial)), packNormal(Hit.geometricNormal));
        }
    }
}
