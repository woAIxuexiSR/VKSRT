// Shading LUT kernel. Entries:
//   GenerateShadingLUT  S x S, one thread per texel of the 32 x 32 shading_LUT; recorded once
//                       by GIDenoiseStage::init()
// Every pipeline is created with requiredSubgroupSize = 32 (gi_kernels.h); no wave intrinsics.

#include "gi_constants.h"

import gi_bindings;
import gi_material; // sampleGGX, sampleGGXPDF, evaluateNDFTrowbridgeReitz, evaluateVisibilityGGX, fresnel

// ---------------------------------------------------------------------------------------------
// GenerateShadingLUT (32 x 32 texels, 4096 samples per texel)
// ---------------------------------------------------------------------------------------------
// Split-sum pre-integration of the GGX specular lobe for F0 = 0 and F0 = 1. Texel (i, j) holds,
// for dotNV = (i + 0.5) / 32 and perceptual roughness r = (j + 0.5) / 32 (GGX alpha = r^2),
//   x = integral of D * V * cosL            (scale of F0)
//   y = integral of Fc * D * V * cosL       (scale of 1 - F0), Fc = (1 - dotHV)^5
// with V = G2 / (4 cosL cosV) the separable Smith visibility, estimated with 4096 bounded-VNDF
// samples on a Hammersley set. FinalComposition reads it with
// SampleLevel(float2(saturate(N.V), Roughness)) and forms F0 * x + (1 - F0) * y (giSpecularAlbedo).
//
// Integrated distribution: the LUT must match brdf.slang. Its MAT_METAL / MAT_LAMBERTIAN
// specular lobe is D_GGX(NdotH, alpha) * G_SmithGGX (separable G1(V) G1(L)) * F /
// (4 NdotV NdotL) with alpha = Material.roughness. gi_material's evaluateNDFTrowbridgeReitz /
// evaluateVisibilityGGX evaluate the same D and the same G / (4 NdotV NdotL) for the same alpha,
// and GIMaterial.Roughness^2 = Material.roughness (gi_material header, "Roughness convention").
//
// Notes:
//   - GD is computed as D * V directly instead of FGD / F, which is 0 / 0 when the half vector
//     equals the view direction (F = 0 for F0 = 0).
//   - Samples with pdf <= 0 (below the horizon, degenerate microfacet) are skipped instead of
//     dividing by 0; their limit contribution is 0 anyway (saturate(dotNL) = 0).
//   - The LUT size comes from the storage image (GetDimensions).
static const uint kShadingLUTSampleCount = 4096u;

// i-th point of the 2D Hammersley set of N points (radical inverse via reversebits).
float2 Hammersley2D(uint i, uint N)
{
    const uint bits = reversebits(i);
    const float rdi = float(bits) * 2.3283064365386963e-10f;
    return float2(float(i) / float(N), rdi);
}

[shader("compute")]
[numthreads(SMALL_TILE_SIZE, SMALL_TILE_SIZE, 1)]
void GenerateShadingLUT(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 did = dispatchThreadID.xy;
    uint2 LutSize;
    g_RWShadingLUTTexture.GetDimensions(LutSize.x, LutSize.y);
    if (any(did >= LutSize))
        return;

    const float2 uv = (float2(did) + 0.5f) / float2(LutSize);
    const float dotNV = uv.x;
    const float roughness = uv.y;
    const float alpha = roughness * roughness;
    const float alpha2 = alpha * alpha;
    const float3 wo = float3(sqrt(1.0f - dotNV * dotNV), 0.0f, dotNV);

    float2 lutValue = float2(0.0f);
    for (uint i = 0u; i < kShadingLUTSampleCount; ++i)
    {
        const float2 xi = Hammersley2D(i, kShadingLUTSampleCount);
        const float3 wi = sampleGGX(alpha, wo, xi);
        const float3 h = normalize(wo + wi);
        const float dotHV = saturate(dot(h, wo));
        const float dotNH = clamp(h.z, -1.0f, 1.0f);
        const float dotNL = clamp(wi.z, -1.0f, 1.0f);

        const float pdf = sampleGGXPDF(alpha2, dotNH, dotNV, wo);
        if (!(pdf > 0.0f))
            continue;
        const float D = evaluateNDFTrowbridgeReitz(alpha2, dotNH);
        const float V = 1.0f / evaluateVisibilityGGX(alpha2, dotNL, dotNV);
        const float Fc = fresnel(float3(0.0f), dotHV).x; // Schlick with F0 = 0
        const float GD = D * V;
        const float FGD = Fc * GD;
        // saturate(dotNL) = abs(dotNL) * Heaviside for the upper hemisphere.
        lutValue += float2(GD, FGD) * saturate(dotNL) / pdf;
    }
    lutValue /= float(kShadingLUTSampleCount);
    g_RWShadingLUTTexture[did] = lutValue;
}
