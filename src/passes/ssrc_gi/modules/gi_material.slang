// GI material model on top of the VKSRT material model: GIMaterial, G-buffer encoding, GGX
// evaluation / sampling helpers and the split-sum composition helpers.
//
// This module has no resource bindings, so it resolves from any shader compiled with
// -I src/shaders and -I src/passes/ssrc_gi/modules.
//
// GIMaterial
//   Named GIMaterial because VKSRT's material.slang already exports Material. Two views of the
//   same surface:
//     - Composition view (Albedo, F0, Roughness): the per-type lobe weights below, used by the
//       split-sum composition of the GI kernels (EvaluateLambertian, fresnel /
//       diffuseCompensationTerm, shading LUT):
//         type             Albedo (diffuse)   F0 (specular)              note
//         MAT_LAMBERTIAN   baseColor          0 (no reflection)
//         MAT_METAL        0                  baseColor                  delta if roughness < 0.001
//         MAT_DIELECTRIC   0                  ((ior-1)/(ior+1))^2        Fresnel reflection only,
//                                                                        no transmission (known limit)
//         MAT_EMISSIVE     0                  0                          Emission carries the radiance;
//                                                                        path_tracing.slang:156-195 stops
//                                                                        at emitters, so no bounce
//       Indirect transport (the radiance caches) uses giIndirectDiffuseAlbedo instead, which
//       gives MAT_METAL and MAT_DIELECTRIC a diffuse albedo of F0 + (1 - F0) / 21.
//     - Bsdf: a VKSRT Material handed to brdfEval / brdfSample / brdfPdf (EvaluateBSDFDotNL,
//       SampleBDSF, EvaluateBSDFPdf). From giMakeMaterial it is the scene material itself; from
//       the G-buffer it is reconstructed (see giDecodeGBufferMaterial).
//   Note: brdf.slang's MAT_LAMBERTIAN does have a GGX lobe with F0 = ((1-ior)/(1+ior))^2 (0.04 at
//   the default ior 1.5) and scales its diffuse term by (1 - F). The composition view uses the
//   table above instead (full diffuse albedo, no specular lobe). For the rough walls of the
//   Cornell box (roughness 1) both have nearly the same total reflectance; the Bsdf entry points
//   evaluate the full brdf.slang lobes.
//
// Roughness convention
//   VKSRT Material.roughness is the GGX alpha (brdf.slang: D_GGX(NdotH, alpha), alpha squared
//   internally). The GI kernels treat Roughness as perceptual roughness with
//   alpha = Roughness^2 (every call site writes squared(M.Roughness); the shading LUT,
//   Reflection_MaxRoughness and Reflection_MaxSampleRoughness are perceptual).
//   GIMaterial.Roughness is therefore sqrt(Material.roughness), and G_material.R stores that
//   value, so those call sites hand brdf.slang's alpha to the GGX helpers below.
//
// G-buffer encoding (giEncodeGBufferMaterial, written by GBufferPrimaryRays)
//   G_albedo_alpha   rgb = Albedo + F0 (one of them is 0 for every VKSRT type), a = 1
//   G_material       R = sqrt(Material.roughness), G = metallic: 1 when the colour is F0
//                    (MAT_METAL, MAT_DIELECTRIC), 0 when it is the diffuse albedo
//                    (MAT_LAMBERTIAN, MAT_EMISSIVE)
//   G_emission_alpha rgb = emission.rgb * emission.a for MAT_EMISSIVE, else 0; a = 1
//   MAT_DIELECTRIC writes metallic = 1: with metallic = 0, Lambertian and dielectric pixels
//   would encode identically and the reader could not tell diffuse albedo from F0. Writing
//   metallic = 1 with colour = F0 keeps the decode type-free and exact for any ior. Readers:
//   FetchMaterial (gi_common).
//
// The GGX helpers (fresnel, diffuseCompensationTerm, evaluateGGX, sampleGGX, sampleGGXPDF,
// calculateGGXSpecularDirection, ...) take a GGX alpha, not a material, and describe the same
// distribution as brdf.slang for the same alpha.
module gi_material;

import material;   // VKSRT Material, MAT_*, DELTA_ROUGHNESS_THRESHOLD
import brdf;       // brdfEval / brdfSample / brdfPdf, BRDFSample
import onb;        // buildONB / worldToLocal / localToWorld
import math_utils;

// ---------------------------------------------------------------------------------------------
// GIMaterial
// ---------------------------------------------------------------------------------------------
public struct GIMaterial
{
    // Composition view
    public float3 Normal;     // world-space shading normal, unit length
    public float3 Albedo;     // diffuse albedo (0 for types without a diffuse lobe)
    public float  Alpha;      // coverage, tested against UB.OpaqueThreshold (1 on geometry)
    public float3 F0;         // specular reflectance at normal incidence
    public float  Roughness;  // perceptual roughness, GGX alpha = Roughness^2

    // Encoding and BSDF view
    public float  Metallic;   // G_material.G (see the encoding above)
    public float3 Emission;   // emitted radiance, emission.rgb * emission.a
    public Material Bsdf;     // VKSRT material for brdfEval / brdfSample / brdfPdf
};

// Colour, coverage and roughness / metallic as stored in the GI G-buffer.
public struct GIGBufferMaterial
{
    public float4 AlbedoAlpha;        // G_albedo_alpha (rgba8)
    public float2 RoughnessMetallic;  // G_material (rg8)
    public float4 EmissionAlpha;      // G_emission_alpha (rgba16f)
};

// ((ior - 1) / (ior + 1))^2, the same value brdf.slang's dielectricF0 computes.
public float giDielectricF0(float Ior)
{
    float r = (1.0f - Ior) / (1.0f + Ior);
    return r * r;
}

// Material.roughness (GGX alpha) -> perceptual roughness, and back.
public float giPerceptualRoughness(float VksrtRoughness)
{
    return sqrt(saturate(VksrtRoughness));
}
public float giVksrtRoughness(float PerceptualRoughness)
{
    return PerceptualRoughness * PerceptualRoughness;
}

// Emitted radiance of a scene material; path_tracing.slang:156-158 counts it for MAT_EMISSIVE
// only.
public float3 giEmission(Material m)
{
    return (m.type == MAT_EMISSIVE) ? m.emission.rgb * m.emission.a : float3(0.0f);
}

// Scene material -> G-buffer values (table in the header).
public GIGBufferMaterial giEncodeGBufferMaterial(Material m)
{
    float3 colour = float3(0.0f);
    float metallic = 0.0f;
    switch (m.type)
    {
    case MAT_METAL:
        colour = m.baseColor.rgb;
        metallic = 1.0f;
        break;
    case MAT_DIELECTRIC:
        colour = float3(giDielectricF0(m.ior));
        metallic = 1.0f;
        break;
    case MAT_EMISSIVE:
        break;
    default: // MAT_LAMBERTIAN (and unknown types)
        colour = m.baseColor.rgb;
        break;
    }

    GIGBufferMaterial g;
    g.AlbedoAlpha = float4(saturate(colour), 1.0f);
    g.RoughnessMetallic = float2(giPerceptualRoughness(m.roughness), metallic);
    g.EmissionAlpha = float4(giEmission(m), 1.0f);
    return g;
}

// G-buffer values -> GIMaterial. Bsdf is reconstructed: MAT_EMISSIVE when Emission > 0,
// MAT_METAL with baseColor = F0 when metallic >= 0.5 (a dielectric pixel therefore evaluates as
// a Fresnel-only reflector, which is how the GI treats glass), otherwise MAT_LAMBERTIAN with
// the VKSRT default ior 1.5 (src/scene/material.h; the G-buffer does not store ior).
public GIMaterial giDecodeGBufferMaterial(float3 Normal, float4 AlbedoAlpha, float2 RoughnessMetallic,
                                          float3 Emission)
{
    GIMaterial M;
    M.Normal = Normal;
    M.Alpha = AlbedoAlpha.a;
    // Roughness floor.
    M.Roughness = max(RoughnessMetallic.x, 0.001f);
    M.Metallic = saturate(RoughnessMetallic.y);
    M.Albedo = AlbedoAlpha.rgb * (1.0f - M.Metallic);
    M.F0 = AlbedoAlpha.rgb * M.Metallic;
    M.Emission = Emission;

    Material b;
    b.baseColor = float4(AlbedoAlpha.rgb, 1.0f);
    b.emission = float4(Emission, 1.0f);
    b.metallic = M.Metallic;
    b.roughness = giVksrtRoughness(M.Roughness);
    b.ior = 1.5f;
    b.type = any(Emission > 0.0f) ? MAT_EMISSIVE : (M.Metallic >= 0.5f ? MAT_METAL : MAT_LAMBERTIAN);
    b.diffuseTexIndex = -1;
    b.styleType = 0;
    b.styleParam0 = 0.0f;
    b._pad2 = 0;
    M.Bsdf = b;
    return M;
}

// Scene material at a ray hit (GIHit.materialIndex) -> GIMaterial. Same composition view as a
// G-buffer pixel of that material (without the 8-bit quantisation); Bsdf is the material itself.
public GIMaterial giMakeMaterial(Material m, float3 Normal)
{
    GIGBufferMaterial g = giEncodeGBufferMaterial(m);
    GIMaterial M = giDecodeGBufferMaterial(Normal, g.AlbedoAlpha, g.RoughnessMetallic, g.EmissionAlpha.rgb);
    M.Bsdf = m;
    return M;
}

// A diffuse surface. F0 = 0, because the MAT_LAMBERTIAN row of the composition view has no
// specular lobe. Bsdf is a VKSRT MAT_LAMBERTIAN with the default ior. Used by UnpackCachedMaterial (gi_common) for secondary vertices.
public GIMaterial MakeMaterial(float3 Normal, float3 Albedo, float Roughness = 0.5f)
{
    Material m;
    m.baseColor = float4(Albedo, 1.0f);
    m.emission = float4(0.0f);
    m.metallic = 0.0f;
    m.roughness = giVksrtRoughness(Roughness);
    m.ior = 1.5f;
    m.type = MAT_LAMBERTIAN;
    m.diffuseTexIndex = -1;
    m.styleType = 0;
    m.styleParam0 = 0.0f;
    m._pad2 = 0;

    GIMaterial M;
    M.Normal = Normal;
    M.Albedo = Albedo;
    M.Alpha = 1.0f;
    M.F0 = float3(0.0f);
    M.Roughness = Roughness;
    M.Metallic = 0.0f;
    M.Emission = float3(0.0f);
    M.Bsdf = m;
    return M;
}

// Lobe queries for the kernels (ShouldTraceReflectionRay, FinalComposition, ...).
public bool giHasDiffuseLobe(GIMaterial M)
{
    return any(M.Albedo > 0.0f);
}
public bool giHasSpecularLobe(GIMaterial M)
{
    return any(M.F0 > 0.0f);
}

// Diffuse albedo used for indirect transport, i.e. what the radiance caches (hash grid cells,
// the screen history of history_diffuse_radiance_without_emission) see. The caches only carry
// view-independent diffuse radiance, so a surface without a diffuse lobe would act as a black
// absorber for the light it reflects onto other surfaces. MAT_METAL and MAT_DIELECTRIC
// (Metallic = 1) therefore reflect diffusely with the cosine-weighted hemispherical average of
// Schlick's Fresnel term, F0 + (1 - F0) / 21; the reflection direction is lost, the energy and
// colour are kept. Glass transmission is still missing. MAT_LAMBERTIAN and MAT_EMISSIVE
// (Metallic = 0) keep M.Albedo. Not used for what the camera sees: metals still show only their
// specular term on screen.
public float3 giIndirectDiffuseAlbedo(GIMaterial M)
{
    const float3 SpecularAverage = M.F0 + (1.0f - M.F0) * (1.0f / 21.0f);
    return M.Albedo + M.Metallic * SpecularAverage;
}
// Perfect mirror (MAT_METAL below DELTA_ROUGHNESS_THRESHOLD, glass at roughness 0): the
// reflection direction is the mirror direction.
public bool giIsDeltaSpecular(GIMaterial M)
{
    return giVksrtRoughness(M.Roughness) < DELTA_ROUGHNESS_THRESHOLD;
}

// ---------------------------------------------------------------------------------------------
// Material evaluation
// ---------------------------------------------------------------------------------------------

// Schlick Fresnel. dotHV may be negative for flipped half vectors, hence abs().
public float3 fresnel(float3 F0, float dotHV)
{
    float3 F90 = float3(1.0f);
    return F0 + (F90 - F0) * pow(1.0f - saturate(abs(dotHV)), 5.0f);
}

// Diffuse weight of a combined BRDF (Hammon 2017, "PBR Diffuse Lighting for GGX + Smith
// Microsurfaces").
public float3 diffuseCompensationTerm(float3 f, float dotHV)
{
    return (float3(1.0f) - f) * 1.05f * (1.0f - pow(1.0f - saturate(abs(dotHV)), 5.0f));
}

public float3 diffuseCompensation(float3 F0, float dotHV)
{
    return diffuseCompensationTerm(fresnel(F0, dotHV), dotHV);
}

// Trowbridge-Reitz NDF; roughnessAlphaSqr = alpha^2.
public float evaluateNDFTrowbridgeReitz(float roughnessAlphaSqr, float dotNH)
{
    if (dotNH < 0.0f)
        return 0.0f;
    float denom = dotNH * dotNH * (roughnessAlphaSqr - 1.0f) + 1.0f;
    return roughnessAlphaSqr / (PI * denom * denom);
}

// Reciprocal of the GGX visibility term (abs() keeps back-facing shading normals finite).
public float evaluateVisibilityGGX(float roughnessAlphaSqr, float dotNL, float dotNV)
{
    float rMod = 1.0f - roughnessAlphaSqr;
    float recipG1 = abs(dotNL) + sqrt(roughnessAlphaSqr + (rMod * dotNL * dotNL));
    float recipG2 = abs(dotNV) + sqrt(roughnessAlphaSqr + (rMod * dotNV * dotNV));
    return recipG1 * recipG2;
}

public float3 evaluateGGX(float roughnessAlpha, float roughnessAlphaSqr, float3 F0, float dotHV, float dotNH,
                          float dotNL, float dotNV, out float3 fOut)
{
    fOut = fresnel(F0, dotHV);
    float d = evaluateNDFTrowbridgeReitz(roughnessAlphaSqr, dotNH);
    float recipV = evaluateVisibilityGGX(roughnessAlphaSqr, dotNL, dotNV);
    return (fOut * d) / recipV;
}

public float3 evaluateLambert(float3 albedo)
{
    return albedo / PI;
}

// ---------------------------------------------------------------------------------------------
// Material sampling (directions in the local frame, z = normal)
// ---------------------------------------------------------------------------------------------

// Bounded VNDF sampling for Smith-GGX reflections (Eto and Tokuyoshi 2023). Returns the sampled
// microfacet normal.
public float3 sampleGGXVNDFBounded(float roughnessAlpha, float3 localView, float2 samples)
{
    float3 wiStd = normalize(float3(roughnessAlpha * localView.xy, localView.z));

    float phi = 2.0f * PI * samples.y;
    float a = roughnessAlpha;
    float s = 1.0f + float(sign(1.0f - a)) * length(float2(localView.x, localView.y));
    float a2 = a * a;
    float s2 = s * s;
    float k = (1.0f - a2) * s2 / (s2 + a2 * localView.z * localView.z);
    float b = localView.z > 0.0f ? k * wiStd.z : wiStd.z;

    float z = mad(-b, samples.x, 1.0f - samples.x);
    float sinTheta = sqrt(saturate(1.0f - z * z));
    float x = sinTheta * cos(phi);
    float y = sinTheta * sin(phi);
    float3 c = float3(x, y, z);
    float3 wmStd = c + wiStd;

    return normalize(float3(roughnessAlpha * wmStd.xy, wmStd.z));
}

// Cosine-weighted hemisphere direction (Shirley, "Sampling Transformations Zoo").
public float3 sampleHemisphere(float2 samples)
{
    float a = sqrt(samples.x);
    float b = TWO_PI * samples.y;
    return float3(a * cos(b), a * sin(b), sqrt(1.0f - samples.x));
}

// GGX reflection direction (local space) for the given alpha.
public float3 sampleGGX(float roughnessAlpha, float3 localView, float2 samples)
{
    float3 sampledNormal = sampleGGXVNDFBounded(roughnessAlpha, localView, samples);
    return reflect(-localView, sampledNormal);
}

// pdf of sampleGGXVNDFBounded's reflected direction; roughnessAlphaSqr = alpha^2.
public float sampleGGXVNDFBoundedPDF(float roughnessAlphaSqr, float dotNH, float3 localView)
{
    float ndf = evaluateNDFTrowbridgeReitz(roughnessAlphaSqr, dotNH);
    float roughnessAlpha = sqrt(roughnessAlphaSqr);
    float2 ai = roughnessAlpha * localView.xy;
    float len2 = dot(ai, ai);
    float t = sqrt(len2 + localView.z * localView.z);
    if (localView.z >= 0.0f)
    {
        float a = roughnessAlpha;
        float s = 1.0f + float(sign(1.0f - a)) * length(float2(localView.x, localView.y));
        float a2 = a * a;
        float s2 = s * s;
        float k = (1.0f - a2) * s2 / (s2 + a2 * localView.z * localView.z);
        return ndf / (2.0f * (k * localView.z + t));
    }
    return ndf * (t - localView.z) / (2.0f * len2);
}

public float sampleGGXPDF(float roughnessAlphaSqr, float dotNH, float dotNV, float3 localView)
{
    return sampleGGXVNDFBoundedPDF(roughnessAlphaSqr, dotNH, localView);
}

// Approximate direction of the specular peak (Frostbite PBR 3.0, p. 69); roughness is
// perceptual.
public float3 calculateGGXSpecularDirection(float3 normal, float3 viewDirection, float roughness)
{
    float3 reflection = reflect(-viewDirection, normal);
    float smoothness = saturate(1.0f - roughness);
    float lerpFactor = smoothness * (sqrt(smoothness) + roughness);
    return normalize(lerp(normal, reflection, float3(lerpFactor)));
}

public float3 sampleLambert(float3 albedo, float2 samples)
{
    return sampleHemisphere(samples);
}

public float sampleLambertPDF(float dotNL)
{
    return saturate(dotNL) / PI;
}

// ---------------------------------------------------------------------------------------------
// BSDF entry points, routed to VKSRT brdf.slang
// ---------------------------------------------------------------------------------------------

// Diffuse BRDF of the composition view (brdf.slang's Lambertian diffuse term without (1 - F)).
public float3 EvaluateLambertian(float3 Albedo)
{
    return Albedo / PI;
}

// f(L, V) * saturate(N.L) of M.Bsdf. L and V point away from the surface. Delta lobes return 0
// (brdfEval cannot represent them).
public float3 EvaluateBSDFDotNL(GIMaterial M, float3 LightDirection, float3 ViewDirection)
{
    ONB basis = buildONB(M.Normal);
    float3 wi = worldToLocal(basis, LightDirection);
    float3 wo = worldToLocal(basis, ViewDirection);
    return brdfEval(wi, wo, M.Bsdf) * saturate(wi.z);
}

// Solid-angle pdf with which SampleBDSF picks LightDirection (brdfPdf; 0 for delta lobes).
public float EvaluateBSDFPdf(GIMaterial M, float3 LightDirection, float3 ViewDirection)
{
    ONB basis = buildONB(M.Normal);
    float3 wi = worldToLocal(basis, LightDirection);
    float3 wo = worldToLocal(basis, ViewDirection);
    return brdfPdf(wi, wo, M.Bsdf);
}

// Samples M.Bsdf with brdfSample. Returns the solid-angle pdf of SampledDirection, or 0 when
// there is no usable sample: brdfSample rejected it (below the horizon, MAT_EMISSIVE), or it
// came from a delta lobe, whose value cannot be expressed as EvaluateBSDFDotNL / pdf (callers
// that need mirror / glass paths call brdfSample themselves). Callers must test pdf > 0 before
// dividing by it.
public float SampleBDSF(GIMaterial M, float3 ViewDirection, float3 U, out float3 SampledDirection)
{
    ONB basis = buildONB(M.Normal);
    float3 wo = worldToLocal(basis, ViewDirection);
    BRDFSample s = brdfSample(wo, M.Bsdf, U);
    SampledDirection = normalize(localToWorld(basis, s.wi));
    if (!s.valid || s.isDelta || !(s.pdf > 0.0f))
        return 0.0f;
    return s.pdf;
}

// Takes 2 random numbers; brdfSample takes 3: U.x selects the lobe of a MAT_LAMBERTIAN BSDF
// and is then rescaled to [0, 1) for the direction. The selection probability mirrors
// brdfSample's MAT_LAMBERTIAN branch (Schlick F with F0 from ior at wo.z); the other types
// consume U unchanged.
public float SampleBDSF(GIMaterial M, float3 ViewDirection, float2 U, out float3 SampledDirection)
{
    float3 U3 = float3(U, 0.0f);
    if (M.Bsdf.type == MAT_LAMBERTIAN)
    {
        float cosO = saturate(dot(M.Normal, ViewDirection));
        float F0 = giDielectricF0(M.Bsdf.ior);
        float p = F0 + (1.0f - F0) * pow(1.0f - cosO, 5.0f);
        U3.z = U.x;
        U3.x = (U.x < p) ? U.x / max(p, FLT_MIN) : (U.x - p) / max(1.0f - p, FLT_MIN);
        U3.x = min(U3.x, 1.0f - FLT_EPSILON);
    }
    return SampleBDSF(M, ViewDirection, U3, SampledDirection);
}

// ---------------------------------------------------------------------------------------------
// Split-sum composition helpers (used by FinalComposition). Materials without a specular lobe
// put all their reflectance into the diffuse term.
// ---------------------------------------------------------------------------------------------

// Diffuse weight of the composition view.
public float3 giDiffuseCompensation(GIMaterial M, float3 ViewDirection)
{
    if (!giHasSpecularLobe(M))
        return float3(1.0f);
    float3 ReflectionDirection = calculateGGXSpecularDirection(M.Normal, ViewDirection, M.Roughness);
    float3 HalfVector = normalize(ReflectionDirection + ViewDirection);
    float DotSpecHV = saturate(dot(HalfVector, ViewDirection));
    float3 FresnelTerm = fresnel(M.F0, DotSpecHV);
    return diffuseCompensationTerm(FresnelTerm, DotSpecHV);
}

// Directional specular albedo from the shading LUT (x = F0 scale, y = F90 bias); 0 without a
// specular lobe, so MAT_LAMBERTIAN and MAT_EMISSIVE pixels get no reflection.
public float3 giSpecularAlbedo(GIMaterial M, float2 LUT)
{
    if (!giHasSpecularLobe(M))
        return float3(0.0f);
    return saturate(M.F0 * LUT.x + (float3(1.0f) - M.F0) * LUT.y);
}
