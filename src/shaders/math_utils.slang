// Shared math utility functions
module math_utils;

public static const float PI = 3.14159265358979323846;

// Shared epsilons for path-tracing style integrators.
// COS_EPSILON: minimum |cos(theta)| for geometric/normal-weighting terms before a sample is discarded.
// PDF_EPSILON: minimum pdf value before a sample is discarded (avoid division blow-up).
public static const float COS_EPSILON = 1e-4;
public static const float PDF_EPSILON = 1e-6;

// Cosine-weighted hemisphere sampling (z-up)
public float3 cosineSampleHemisphere(float2 u)
{
    float phi = 2.0 * PI * u.x;
    float cosTheta = sqrt(1.0 - u.y);
    float sinTheta = sqrt(u.y);
    return float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
}

// Uniform sampling on a unit sphere
public float3 randomOnSphere(float2 u)
{
    float z = 1.0 - 2.0 * u.x;
    float r = sqrt(max(0.0, 1.0 - z * z));
    float phi = 2.0 * PI * u.y;
    return float3(r * cos(phi), r * sin(phi), z);
}

// Schlick's Fresnel approximation
public float schlickFresnel(float cosTheta, float etaRatio)
{
    float r0 = (1.0 - etaRatio) / (1.0 + etaRatio);
    r0 = r0 * r0;
    float x = 1.0 - cosTheta;
    return r0 + (1.0 - r0) * x * x * x * x * x;
}

// Uniformly sample a point on a triangle given two random numbers in [0,1)
public float3 samplePointOnTriangle(float3 v0, float3 v1, float3 v2, float2 u)
{
    float su0 = sqrt(u.x);
    float b0 = 1.0 - su0;
    float b1 = u.y * su0;
    return b0 * v0 + b1 * v1 + (1.0 - b0 - b1) * v2;
}

// Power heuristic for MIS (balance heuristic with power=2)
public float powerHeuristic(float pdfA, float pdfB)
{
    float a2 = pdfA * pdfA;
    float b2 = pdfB * pdfB;
    return a2 / (a2 + b2);
}

// ============================================================
// Instance transform utilities
// ============================================================

// Transform object-space position to world space using a 3x4 row-major matrix
public float3 transformPosition(float3x4 objectToWorld, float3 objectPos)
{
    return mul(objectToWorld, float4(objectPos, 1.0));
}

// Transform object-space normal to world space using inverse-transpose
// worldToObject = inverse of objectToWorld (3x4 row-major)
public float3 transformNormal(float3x4 worldToObject, float3 objectNormal)
{
    // normal transform = transpose of the 3x3 part of worldToObject
    float3x3 normalMatrix = float3x3(
        float3(worldToObject[0][0], worldToObject[1][0], worldToObject[2][0]),
        float3(worldToObject[0][1], worldToObject[1][1], worldToObject[2][1]),
        float3(worldToObject[0][2], worldToObject[1][2], worldToObject[2][2]));
    return normalize(mul(normalMatrix, objectNormal));
}

// ============================================================
// GGX Microfacet utilities
// ============================================================

// GGX (Trowbridge-Reitz) Normal Distribution Function
// alpha = roughness (NOT pre-squared; squared internally)
public float D_GGX(float NdotH, float alpha)
{
    if (NdotH <= 0.0) return 0.0;
    float a2 = alpha * alpha;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

// Smith G1 masking function for GGX
public float G1_SmithGGX(float NdotX, float alpha)
{
    if (NdotX <= 0.0) return 0.0;
    float a2 = alpha * alpha;
    return 2.0 * NdotX / (NdotX + sqrt(a2 + (1.0 - a2) * NdotX * NdotX));
}

// Smith separable G2 = G1(V) * G1(L)
public float G_SmithGGX(float NdotV, float NdotL, float alpha)
{
    return G1_SmithGGX(NdotV, alpha) * G1_SmithGGX(NdotL, alpha);
}

// GGX VNDF importance sampling (Heitz 2018, simplified spherical cap variant)
// Ve: view direction in local space (z-up), must have Ve.z > 0
// alpha: roughness (squared internally by D_GGX/G1; here used as stretch factor)
// u: float2 uniform random in [0,1)
// Returns: sampled half-vector (microfacet normal) in local space
public float3 sampleGGXVNDF(float3 Ve, float alpha, float2 u)
{
    // Stretch the view vector to the hemisphere configuration
    float3 Vh = normalize(float3(alpha * Ve.x, alpha * Ve.y, Ve.z));

    // Build orthonormal basis around Vh
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    float3 T1 = lensq > 0.0 ? float3(-Vh.y, Vh.x, 0.0) / sqrt(lensq) : float3(1.0, 0.0, 0.0);
    float3 T2 = cross(Vh, T1);

    // Sample a point on the hemisphere (spherical cap method)
    float r = sqrt(u.x);
    float phi = 2.0 * PI * u.y;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s) * sqrt(1.0 - t1 * t1) + s * t2;

    // Compute the normal on the hemisphere
    float3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;

    // Unstretch
    return normalize(float3(alpha * Nh.x, alpha * Nh.y, max(0.0, Nh.z)));
}

// PDF of VNDF sampling for the reflected direction wi
// Ve: view/outgoing direction in local space (z-up)
// H: half-vector (microfacet normal) in local space
// alpha: roughness (same as passed to D_GGX / sampleGGXVNDF)
// Returns: pdf in solid angle measure of the reflected direction
public float ggxReflectionPdf(float3 Ve, float3 H, float alpha)
{
    float NdotH = H.z;
    float VdotH = max(dot(Ve, H), 0.0);
    if (VdotH <= 0.0 || NdotH <= 0.0) return 0.0;

    // VNDF pdf for half-vector: D(H) * G1(V) * VdotH / Ve.z
    float D = D_GGX(NdotH, alpha);
    float G1 = G1_SmithGGX(Ve.z, alpha);
    float pdfH = D * G1 * VdotH / Ve.z;

    // Jacobian: dH/dwi for reflection = 1 / (4 * VdotH)
    return pdfH / (4.0 * VdotH);
}

// Vector Fresnel (Schlick) — for metallic materials where F0 = baseColor
public float3 fresnelSchlickVec3(float cosTheta, float3 F0)
{
    float x = 1.0 - cosTheta;
    float x5 = x * x * x * x * x;
    return F0 + (float3(1.0) - F0) * x5;
}

// ============================================================
// Constants
// ============================================================

public static const float QUARTER_PI  = 0.78539816339744830961566084581988f;  // pi/4
public static const float HALF_PI     = 1.5707963267948966192313216916398f;   // pi/2
public static const float TWO_PI      = 6.283185307179586476925286766559f;    // 2pi
public static const float FOUR_PI     = 12.566370614359172953850573533118f;   // 4pi
public static const float INV_TWO_PI  = 0.15915494309189533576888376337251f;  // 1/(2pi)
public static const float INV_FOUR_PI = 0.07957747154594766788444188168626f;  // 1/(4pi)

public static const uint UINT_MAX = 0xFFFFFFFFu;
public static const int  INT_MAX  = 2147483647;
public static const int  INT_MIN  = -2147483647 - 1;

public static const float FLT_MAX     = 3.402823466e+38f;
public static const float FLT_MIN     = 1.175494351e-38f;
public static const float FLT_EPSILON = 1.192092896e-07f;

// ============================================================
// Scalar / vector helpers
// ============================================================

public float squared(float x)
{
    return x * x;
}

// Clamp to [0, 1)
public float saturateDown(float value)
{
    return clamp(value, 0.0f, 1.0f - FLT_EPSILON);
}
public float2 saturateDown(float2 value)
{
    return clamp(value, float2(0.0f), float2(1.0f - FLT_EPSILON));
}
public float3 saturateDown(float3 value)
{
    return clamp(value, float3(0.0f), float3(1.0f - FLT_EPSILON));
}
public float4 saturateDown(float4 value)
{
    return clamp(value, float4(0.0f), float4(1.0f - FLT_EPSILON));
}

// Clamp to (0, 1]
public float saturateUp(float value)
{
    return clamp(value, FLT_EPSILON, 1.0f);
}
public float2 saturateUp(float2 value)
{
    return clamp(value, float2(FLT_EPSILON), float2(1.0f));
}

// Barycentric interpolation of three vertex attributes; uv = (b1, b2), b0 = 1 - b1 - b2.
public float interpolateBarycentrics(float a, float b, float c, float2 uv)
{
    return a * (1.0f - uv.x - uv.y) + b * uv.x + c * uv.y;
}
public float3 interpolateBarycentrics(float3 a, float3 b, float3 c, float2 uv)
{
    return a * (1.0f - uv.x - uv.y) + b * uv.x + c * uv.y;
}

// Horizontal add of the components.
public uint hadd(uint2 value)
{
    return value.x + value.y;
}
public uint hadd(uint3 value)
{
    return value.x + value.y + value.z;
}
public uint hadd(uint4 value)
{
    return value.x + value.y + value.z + value.w;
}

// ============================================================
// Sampling (local frame, z up)
// ============================================================

public float3 uniformSampleHemisphere(float2 u)
{
    float2 SinCos;
    sincos(2.0f * PI * u.x, SinCos.x, SinCos.y);
    float Z = u.y;
    float R = sqrt(max(1.0f - Z * Z, 0.0f));
    return float3(R * SinCos.y, R * SinCos.x, Z);
}

public float uniformSampleHemispherePdf()
{
    return 1.0f / TWO_PI;
}

// z = 1 - 2 u.y, phi = 2 pi u.x (randomOnSphere above takes z from u.x and phi from u.y).
public float3 uniformSampleSphere(float2 u)
{
    float2 SinCos;
    sincos(2.0f * PI * u.x, SinCos.x, SinCos.y);
    float Z = 1.0f - 2.0f * u.y;
    float R = sqrt(max(1.0f - Z * Z, 0.0f));
    return float3(R * SinCos.y, R * SinCos.x, Z);
}

public float uniformSampleSpherePdf()
{
    return 1.0f / FOUR_PI;
}

// Pdf (solid angle) of cosine-weighted hemisphere sampling, e.g. cosineSampleHemisphere.
public float cosineSampleHemispherePdf(float cosTheta)
{
    return cosTheta * (1.0f / PI);
}

public float cosineSampleHemispherePdf(float3 direction, float3 normal)
{
    return max(0.0f, dot(direction, normal)) * (1.0f / PI);
}

// Hammersley point index of numSamples, with a 16-bit random offset per dimension.
public float2 hammersley16(uint index, uint numSamples, uint2 randomBits)
{
    float E1 = frac(float(index) / float(numSamples) + float(randomBits.x) * (1.0f / 65536.0f));
    float E2 = float((reversebits(index) >> 16u) ^ randomBits.y) * (1.0f / 65536.0f);
    return float2(E1, E2);
}

// Interleaved gradient noise: high-frequency dither pattern that looks almost random without
// banding steps, about 7 ALU operations. From "Next Generation Post Processing in Call of Duty:
// Advanced Warfare" (Jimenez, SIGGRAPH 2014,
// http://advances.realtimerendering.com/s2014/index.html), extended by a frame offset as in UE.
// Returns a value in [0, 1).
public float interleavedGradientNoise(float2 uv, float frameId)
{
    // magic values are found by experimentation
    uv += frameId * (float2(47.0f, 17.0f) * 0.695f);

    const float3 magic = float3(0.06711056f, 0.00583715f, 52.9829189f);
    return frac(magic.z * frac(dot(uv, magic.xy)));
}

// ============================================================
// Rotation / transform helpers
// Matrices are M[row][col]; mul(M, v) treats v as a column vector.
// ============================================================

// Rotation matrix of the unit quaternion q = (x, y, z, w).
public float3x3 evaluateRotationMatrix(float4 q)
{
    float3x3 R = float3x3(
        1.0f - 2.0f * (q.y * q.y + q.z * q.z), 2.0f * (q.x * q.y - q.w * q.z), 2.0f * (q.x * q.z + q.w * q.y),
        2.0f * (q.x * q.y + q.w * q.z), 1.0f - 2.0f * (q.x * q.x + q.z * q.z), 2.0f * (q.y * q.z - q.w * q.x),
        2.0f * (q.x * q.z - q.w * q.y), 2.0f * (q.y * q.z + q.w * q.x), 1.0f - 2.0f * (q.x * q.x + q.y * q.y)
    );
    return R;
}

// S * R
public float3x3 getScaleRotationTransform(float3 scale, float4 rotation)
{
    // Scaling matrix
    float3x3 S = float3x3(
        scale.x, 0.0f, 0.0f,
        0.0f, scale.y, 0.0f,
        0.0f, 0.0f, scale.z
    );
    // Rotation matrix
    float3x3 R = evaluateRotationMatrix(rotation);
    return mul(S, R);
}

// R * S
public float3x3 getRotationScaleTransform(float4 rotation, float3 scale)
{
    // Rotation matrix
    float3x3 R = evaluateRotationMatrix(rotation);
    // Scaling matrix
    float3x3 S = float3x3(
        scale.x, 0.0f, 0.0f,
        0.0f, scale.y, 0.0f,
        0.0f, 0.0f, scale.z
    );
    return mul(R, S);
}

public float3 quaternionRotate(float3 v, float4 quaternion)
{
    float3 q = quaternion.xyz;
    float3 t = 2.0f * cross(q, v);
    return v + quaternion.w * t + cross(q, t);
}

public float4 quaternionConjugate(float4 quaternion)
{
    return float4(-quaternion.x, -quaternion.y, -quaternion.z, quaternion.w);
}

public float3 quaternionInverseRotate(float3 v, float4 quaternion)
{
    float4 Conjugate = quaternionConjugate(quaternion);
    return quaternionRotate(v, Conjugate);
}

// mul(transform, float4(position, 1)) followed by the perspective divide; with max1 the divisor is
// max(w, 1).
public float3 transformPointWithPerspectiveDivide(float4x4 transform, float3 position, bool max1 = false)
{
    float4 Homogeneous = mul(transform, float4(position, 1.0f));
    if (!max1)
        return Homogeneous.xyz / Homogeneous.w;
    else
        return Homogeneous.xyz / max(Homogeneous.w, 1.0f);
}

// Transform a direction by the linear part of an affine 3x4 matrix (w = 0, no translation).
// Unlike transformNormal this is not the inverse transpose.
public float3 transformVector(float3x4 transform, float3 v)
{
    return mul(transform, float4(v, 0.0f)).xyz;
}

public float3 transformVector(float3x3 transform, float3 v)
{
    return mul(transform, v);
}

// ============================================================
// Radiometry
// ============================================================

// Map color to radiance (using a simple inverse gamma correction)
public float3 colorToRadiance(float3 color, float gamma = 2.2f)
{
    return pow(color, float3(gamma));
}

// Map radiance to color (using a simple gamma correction)
public float3 radianceToColor(float3 radiance, float gamma = 2.2f)
{
    return pow(radiance, float3(1.0f / gamma));
}

// Equal-weight RGB average (1/3 each). Not photometric luminance: use Rec. 709 weights
// (0.2126, 0.7152, 0.0722) when that is needed. GI uses this as its luminance measure;
// GILightData::luminance on the C++ side uses the same weights.
public float rgbAverage(float3 radiance)
{
    return dot(radiance, float3(0.33333333f, 0.33333333f, 0.33333333f));
}
