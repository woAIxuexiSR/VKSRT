#pragma once
// CPU reference implementations of the pure GI logic, used by the CPU and GPU self-tests.
// Each function mirrors a GPU-side counterpart so that CPU property tests, GPU self-tests
// (GISelfTest*) and runtime code (resource sizing, light conversion, camera setup) share one
// definition. Depends only on gi_constants.h, gi_uniforms.h (itself glm only), glm and the
// standard library: no Vulkan, no shader code.
//
// Contents
//   exclusive scan              <-> GIScanSum (gi_scan.slang)
//   indirect args / clamping    <-> GIGenerateDispatchIndirect (gi_gbuffer.slang)
//   fp16 packing                <-> packing.slang (packFp16*, unpackFp16x*),
//                                   probe update ray result (gi_probes.slang)
//   unorm16 packing             <-> packing.slang (packUnorm16x2 / unpackUnorm16x2)
//   octahedral mappings         <-> octahedral.slang (full sphere and area preserving hemisphere)
//   camera description          <-> UB.MainCamera (gi_uniforms.slang CameraDescription)
//   light table                 <-> GI_Light_Buffer / g_LightBuffer (gi_lightgrid.slang),
//                                   rgbAverage (math_utils.slang)
//   light grid cascades         <-> UB.LightGrid_GridCascadeMin/Max, UB.LightGrid_GridSize (read by
//                                   gi_lightgrid.slang)
//   hash grids                  <-> gi_hashgrids.slang: entry keys, bucket slots, cell indices,
//                                   packed bucket slot + cell offset, fixed-point quantization and
//                                   accumulation (pcgHash(uint4) of rng.slang)
#include "gi_constants.h"
#include "gi_uniforms.h"
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

// =============================================================================================
// Exclusive scan
// =============================================================================================

// out[0] = 0, out[i] = in[0] + ... + in[i - 1], with uint32 wrap-around like the GPU kernel.
// Returns the total sum (= out[n - 1] + in[n - 1] for n > 0). in and out may alias.
inline uint32_t giExclusiveScan(const uint32_t *in, uint32_t *out, size_t n)
{
    uint32_t sum = 0;
    for (size_t i = 0; i < n; ++i)
    {
        uint32_t value = in[i];
        out[i] = sum;
        sum += value;
    }
    return sum;
}

inline std::vector<uint32_t> giExclusiveScan(const std::vector<uint32_t> &in)
{
    std::vector<uint32_t> out(in.size());
    giExclusiveScan(in.data(), out.data(), in.size());
    return out;
}

// =============================================================================================
// Indirect dispatch arguments and count clamping (Properties 2 and 3)
// =============================================================================================

// ceil(count / groupSize) without the uint32 overflow of (count + groupSize - 1) / groupSize.
// groupSize must be non-zero.
inline uint32_t giDivRoundUp(uint32_t count, uint32_t groupSize)
{
    return count / groupSize + (count % groupSize != 0 ? 1u : 0u);
}

// Number of items downstream kernels process: min(requested, limit).
inline uint32_t giClampCount(uint32_t requested, uint32_t limit)
{
    return std::min(requested, limit);
}

// True iff the request was clamped; the CPU then increments the clamp statistic for the frame.
inline bool giIsCountClamped(uint32_t requested, uint32_t limit)
{
    return requested > limit;
}

// What GIGenerateDispatchIndirect writes for one source counter.
struct GIIndirectArgsRef
{
    uint32_t threadGroupCountX; // gIndirectArgs[slot].ThreadGroupCountX
    uint32_t threadGroupCountY; // always 1
    uint32_t threadGroupCountZ; // always 1
    uint32_t clampedCount;      // value written back to the source counter
};

// Workgroups = ceil(min(count, limit) / groupSize); the counter is clamped to limit.
// groupSize is UB.IndirectThreadGroupSize (= WAVE_SIZE) for every GI indirect dispatch.
inline GIIndirectArgsRef giGenerateDispatchIndirect(uint32_t count, uint32_t limit,
                                                    uint32_t groupSize = WAVE_SIZE)
{
    GIIndirectArgsRef args = {};
    args.clampedCount = giClampCount(count, limit);
    args.threadGroupCountX = giDivRoundUp(args.clampedCount, groupSize);
    args.threadGroupCountY = 1;
    args.threadGroupCountZ = 1;
    return args;
}

// =============================================================================================
// fp16 packing
// =============================================================================================
// The GPU converts with GLSL.std.450 PackHalf2x16 / UnpackHalf2x16, whose rounding mode is
// implementation-defined. The CPU reference rounds to nearest even, the usual hardware
// behaviour; tolerances in tests must allow one fp16 ulp if the device truncates instead.

inline uint32_t giFloatToBits(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

inline float giBitsToFloat(uint32_t bits)
{
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// float -> fp16 bits in [15:0], round to nearest even. Overflow -> +-Inf, NaN -> quiet NaN.
// (F. Giesen, float_to_half_fast3_rtne.)
inline uint32_t giF32ToF16(float value)
{
    const uint32_t f32Infinity = 255u << 23;
    const uint32_t f16Overflow = (127u + 16u) << 23;        // 65536.0f
    const uint32_t f16MinNormal = (127u - 14u) << 23;       // 2^-14
    const uint32_t denormMagic = ((127u - 15u) + (23u - 10u) + 1u) << 23; // 0.5f

    uint32_t f = giFloatToBits(value);
    const uint32_t sign = f & 0x80000000u;
    f ^= sign;

    uint32_t h;
    if (f >= f16Overflow)
    {
        h = (f > f32Infinity) ? 0x7E00u : 0x7C00u;
    }
    else if (f < f16MinNormal)
    {
        // Subnormal or zero: the float addition performs the round-to-nearest-even shift.
        float t = giBitsToFloat(f) + giBitsToFloat(denormMagic);
        h = giFloatToBits(t) - denormMagic;
    }
    else
    {
        // Rebias the exponent (127 -> 15) and add 0xFFF + the lowest kept mantissa bit, so the
        // truncating shift rounds to nearest even. Mantissa carries propagate into the
        // exponent, which turns values in [65520, 65536) into Inf as required.
        const uint32_t mantissaOdd = (f >> 13) & 1u;
        f = f - ((127u - 15u) << 23) + 0xFFFu + mantissaOdd;
        h = f >> 13;
    }
    return h | (sign >> 16);
}

// fp16 bits in [15:0] -> float (exact). Upper bits are ignored, like UnpackHalf2x16().x.
inline float giF16ToF32(uint32_t packed)
{
    const uint32_t h = packed & 0xFFFFu;
    const uint32_t sign = (h & 0x8000u) << 16;
    const uint32_t exponent = (h >> 10) & 0x1Fu;
    const uint32_t mantissa = h & 0x3FFu;
    uint32_t bits;
    if (exponent == 0)
    {
        // Zero or subnormal: mantissa * 2^-24 is exact in fp32.
        bits = giFloatToBits(float(mantissa) * (1.0f / 16777216.0f)) | sign;
    }
    else if (exponent == 31)
    {
        bits = sign | 0x7F800000u | (mantissa << 13);
    }
    else
    {
        bits = sign | ((exponent + (127u - 15u)) << 23) | (mantissa << 13);
    }
    return giBitsToFloat(bits);
}

// GLSL.std.450 PackHalf2x16 / UnpackHalf2x16.
inline uint32_t giPackHalf2x16(glm::vec2 v)
{
    return giF32ToF16(v.x) | (giF32ToF16(v.y) << 16);
}

inline glm::vec2 giUnpackHalf2x16(uint32_t packed)
{
    return glm::vec2(giF16ToF32(packed), giF16ToF32(packed >> 16));
}

inline float giUnpackHalf(uint32_t packed)
{
    return giF16ToF32(packed);
}

// Largest finite fp16 value.
constexpr float GI_FP16_MAX = 65504.0f;

// NaN -> 0, then clamp to [0, maxValue].
inline float giSanitizeNonNeg(float x, float maxValue)
{
    return std::isnan(x) ? 0.0f : std::min(std::max(x, 0.0f), maxValue);
}

// NaN -> 0, then clamp to [-maxAbs, maxAbs].
inline float giSanitizeSigned(float x, float maxAbs)
{
    return std::isnan(x) ? 0.0f : std::min(std::max(x, -maxAbs), maxAbs);
}

// Non-negative quantities: NaN -> 0, clamp to [0, 65504]; the fp16 sign bit is always 0.
inline uint32_t giPackHalfNonNeg(float x)
{
    return giF32ToF16(giSanitizeNonNeg(x, GI_FP16_MAX));
}
inline uint32_t giPackHalfNonNeg(glm::vec2 v)
{
    return giPackHalfNonNeg(v.x) | (giPackHalfNonNeg(v.y) << 16);
}
// Layout of packFp16NonNeg(float3): x = f16(x) | f16(y) << 16, y = f16(z)
inline glm::uvec2 giPackHalfNonNeg(glm::vec3 v)
{
    return glm::uvec2(giPackHalfNonNeg(glm::vec2(v.x, v.y)), giPackHalfNonNeg(v.z));
}
// Layout of packFp16NonNeg(float4): x = f16(x) | f16(y) << 16, y = f16(z) | f16(w) << 16
inline glm::uvec2 giPackHalfNonNeg(glm::vec4 v)
{
    return glm::uvec2(giPackHalfNonNeg(glm::vec2(v.x, v.y)), giPackHalfNonNeg(glm::vec2(v.z, v.w)));
}

// Signed quantities: NaN -> 0, clamp to [-65504, 65504].
inline uint32_t giPackHalfSigned(float x)
{
    return giF32ToF16(giSanitizeSigned(x, GI_FP16_MAX));
}
inline uint32_t giPackHalfSigned(glm::vec2 v)
{
    return giPackHalfSigned(v.x) | (giPackHalfSigned(v.y) << 16);
}
inline glm::uvec2 giPackHalfSigned(glm::vec3 v)
{
    return glm::uvec2(giPackHalfSigned(glm::vec2(v.x, v.y)), giPackHalfSigned(v.z));
}
inline glm::uvec2 giPackHalfSigned(glm::vec4 v)
{
    return glm::uvec2(giPackHalfSigned(glm::vec2(v.x, v.y)), giPackHalfSigned(glm::vec2(v.z, v.w)));
}

inline glm::vec4 giUnpackFp16x4(glm::uvec2 packed)
{
    return glm::vec4(giUnpackHalf2x16(packed.x), giUnpackHalf2x16(packed.y));
}

inline glm::vec3 giUnpackFp16x3(glm::uvec2 packed)
{
    return glm::vec3(giUnpackHalf2x16(packed.x), giUnpackHalf(packed.y));
}

// Probe update ray result (probe_update_ray_result, one uint2 per ray; mirrors
// GIPackedProbeUpdateRayResult in gi_shared.h and PackProbeUpdateRayResult /
// UnpackProbeUpdateRayResult in gi_probes.slang):
//   x: [15:0] f16(R), [30:16] f16(G) without its sign bit, [31] bBypass
//   y: [15:0] f16(B), [31:16] f16(InvPdf)
// G is packed with giPackHalfNonNeg, so its sign bit is free for bBypass. The one exception is
// -0.0: giSanitizeNonNeg keeps it (std::max(-0.0f, 0.0f) returns its first argument, like
// GLSL.std.450 FMax), and it packs as 0x8000. Bit 31 is therefore cleared before bBypass is
// written, which turns f16(G) = -0 into +0. Unpacking reads bBypass first, then clears the bit.
constexpr uint32_t GI_PROBE_UPDATE_RAY_RESULT_BYPASS_BIT = 0x80000000u;

struct GIProbeUpdateRayResultRef
{
    bool bypass;
    float invPdf;
    glm::vec3 radiance;
};

inline glm::uvec2 giPackProbeUpdateRayResult(const GIProbeUpdateRayResultRef &result)
{
    glm::uvec2 packed = giPackHalfNonNeg(glm::vec4(result.radiance, result.invPdf));
    packed.x &= ~GI_PROBE_UPDATE_RAY_RESULT_BYPASS_BIT;
    if (result.bypass)
        packed.x |= GI_PROBE_UPDATE_RAY_RESULT_BYPASS_BIT;
    return packed;
}

inline GIProbeUpdateRayResultRef giUnpackProbeUpdateRayResult(glm::uvec2 packed)
{
    GIProbeUpdateRayResultRef result = {};
    result.bypass = (packed.x & GI_PROBE_UPDATE_RAY_RESULT_BYPASS_BIT) != 0;
    packed.x &= ~GI_PROBE_UPDATE_RAY_RESULT_BYPASS_BIT;
    glm::vec4 radianceInvPdf = giUnpackFp16x4(packed);
    result.invPdf = radianceInvPdf.w;
    result.radiance = glm::vec3(radianceInvPdf);
    return result;
}

// =============================================================================================
// unorm16 packing (ray directions are stored as packUnorm16x2(unitVectorToOctahedron01(d)))
// =============================================================================================

constexpr float GI_FLT_EPSILON = 1.192092896e-07f;

// Clamp to [0, 1): saturateDown in math_utils.slang.
inline float giSaturateDown(float value)
{
    return std::min(std::max(value, 0.0f), 1.0f - GI_FLT_EPSILON);
}

inline uint32_t giPackUnorm16x2(glm::vec2 v)
{
    return uint32_t(giSaturateDown(v.x) * 65536.0f) + (uint32_t(giSaturateDown(v.y) * 65536.0f) << 16);
}

inline glm::vec2 giUnpackUnorm16x2(uint32_t packed)
{
    return glm::vec2(float(packed & 0xFFFFu) / 65535.0f, float(packed >> 16) / 65535.0f);
}

// =============================================================================================
// Octahedral mappings, same operations as octahedral.slang
// =============================================================================================

// Full sphere, output in [-1, 1]^2.
inline glm::vec2 giUnitVectorToOctahedron(glm::vec3 n)
{
    const float l1 = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    glm::vec2 oct(n.x / l1, n.y / l1);
    if (n.z <= 0.0f)
    {
        const glm::vec2 folded(1.0f - std::abs(oct.y), 1.0f - std::abs(oct.x));
        oct = glm::vec2(folded.x * (oct.x >= 0.0f ? 1.0f : -1.0f),
                        folded.y * (oct.y >= 0.0f ? 1.0f : -1.0f));
    }
    return oct;
}

// Full sphere, output in [0, 1]^2.
inline glm::vec2 giUnitVectorToOctahedron01(glm::vec3 n)
{
    return (giUnitVectorToOctahedron(n) + 1.0f) * 0.5f;
}

inline glm::vec3 giOctahedronToUnitVector(glm::vec2 oct)
{
    glm::vec3 n(oct.x, oct.y, 1.0f - std::abs(oct.x) - std::abs(oct.y));
    const float t = std::max(-n.z, 0.0f);
    n.x += n.x >= 0.0f ? -t : t;
    n.y += n.y >= 0.0f ? -t : t;
    return glm::normalize(n);
}

inline glm::vec3 giOctahedron01ToUnitVector(glm::vec2 oct01)
{
    return giOctahedronToUnitVector(oct01 * 2.0f - 1.0f);
}

// Area preserving hemisphere mapping used by the 8x8 screen probe texels, output in [0, 1]^2.
// Intended for local directions with z >= 0 (z < 0 is mirrored onto the upper hemisphere).
inline glm::vec2 giUnitVectorToHemiOctahedron01A(glm::vec3 direction)
{
    const glm::vec3 absDir = glm::abs(direction);

    const float radius = std::sqrt(1.0f - absDir.z);
    const float a = std::max(absDir.x, absDir.y);
    float b = std::min(absDir.x, absDir.y);
    b = a == 0.0f ? 0.0f : b / a;

    float phi = std::atan(b) * (2.0f / 3.1415926535897932384626433832795f);
    phi = (absDir.x >= absDir.y) ? phi : 1.0f - phi;

    const float t = phi * radius;
    const float s = radius - t;
    glm::vec2 st(s, t);
    st *= glm::vec2(glm::sign(direction.x), glm::sign(direction.y));

    st = glm::vec2(st.x + st.y, st.x - st.y);
    return 0.5f * st + 0.5f;
}

// Inverse of giUnitVectorToHemiOctahedron01A, returns z >= 0.
inline glm::vec3 giHemiOctahedron01ToUnitVectorA(glm::vec2 mapped)
{
    glm::vec2 st = 2.0f * mapped - 1.0f;
    st = glm::vec2(st.x + st.y, st.x - st.y) * 0.5f;

    const glm::vec2 absMapped = glm::abs(st);
    const float distance = 1.0f - (absMapped.x + absMapped.y);
    const float radius = 1.0f - std::abs(distance);

    const float quarterPi = 0.78539816339744830961566084581988f;
    const float phi = (radius == 0.0f) ? 0.0f : quarterPi * ((absMapped.y - absMapped.x) / radius + 1.0f);
    const float radiusSqr = radius * radius;
    const float sinTheta = radius * std::sqrt(2.0f - radiusSqr);
    const float x = sinTheta * glm::sign(st.x) * std::cos(phi);
    const float y = sinTheta * glm::sign(st.y) * std::sin(phi);
    const float z = glm::sign(distance) * (1.0f - radiusSqr);
    return glm::vec3(x, y, z);
}

// Probe texel of hemi-octahedral coordinates uv (GetProbeOctahedronTexelCoords, gi_probes.slang):
// clamp(int(uv * SSRC_PROBE_TEXTURE_SIZE), 0, SSRC_PROBE_TEXTURE_SIZE - 1) per axis. uv must be
// finite (int() of NaN or of a value outside the int range is undefined).
inline glm::ivec2 giProbeOctahedronTexelCoords(glm::vec2 uv)
{
    const int size = SSRC_PROBE_TEXTURE_SIZE;
    return glm::ivec2(std::min(std::max(int(uv.x * float(size)), 0), size - 1),
                      std::min(std::max(int(uv.y * float(size)), 0), size - 1));
}

// Probe texel that accumulates a local direction (AccumulateOctahedronRadiance, gi_probe_kernels.slang).
inline glm::ivec2 giHemiOctahedronTexelCoords(glm::vec3 localDirection)
{
    return giProbeOctahedronTexelCoords(giUnitVectorToHemiOctahedron01A(localDirection));
}

// Local direction at the centre of a probe texel: hemiOctahedron01ToUnitVectorA((texel + 0.5) / 8).
inline glm::vec3 giHemiOctahedronTexelDirection(glm::ivec2 texel)
{
    const float invSize = 1.0f / float(SSRC_PROBE_TEXTURE_SIZE);
    return giHemiOctahedron01ToUnitVectorA((glm::vec2(texel) + 0.5f) * invSize);
}

// =============================================================================================
// Camera description (UB.MainCamera)
// =============================================================================================
// VKSRT's Camera::getProjectionMatrix() is flipY * glm::perspective(): OpenGL depth range
// (z in [-1, 1], GLM_FORCE_DEPTH_ZERO_TO_ONE is not defined) and y pointing down. The GI
// kernels expect D3D-style clip space: y up, z in [0, 1], right-handed view space looking down
// -z, uv = (ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5). Row 0 of the GI images is the top of the view.

// Z: clip z from [-1, 1] to [0, 1] (z' = 0.5 z + 0.5 w). glm is column-major: m[column][row].
inline glm::mat4 giClipDepthZeroToOne()
{
    glm::mat4 m(1.0f);
    m[2][2] = 0.5f;
    m[3][2] = 0.5f;
    return m;
}

// Camera::flipY (y' = -y), its own inverse.
inline glm::mat4 giFlipY()
{
    glm::mat4 m(1.0f);
    m[1][1] = -1.0f;
    return m;
}

// VKSRT clip space -> GI clip space: Z * flipY * m. For m = Camera::getProjectionMatrix() the
// result equals glm::perspectiveRH_ZO(radians(fov), aspect, near, far) (checked at init).
inline glm::mat4 giVulkanClipToGIClip(const glm::mat4 &m)
{
    return giClipDepthZeroToOne() * giFlipY() * m;
}

// max_ij |a_ij - b_ij| / max_ij |b_ij|, b being the reference (0 if both are all zero).
inline double giMatrixRelativeError(const glm::mat4 &a, const glm::mat4 &b)
{
    double maxDiff = 0.0;
    double maxRef = 0.0;
    for (int c = 0; c < 4; ++c)
    {
        for (int r = 0; r < 4; ++r)
        {
            maxDiff = std::max(maxDiff, std::abs(double(a[c][r]) - double(b[c][r])));
            maxRef = std::max(maxRef, std::abs(double(b[c][r])));
        }
    }
    if (maxRef == 0.0)
        return maxDiff == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    return maxDiff / maxRef;
}

// Camera::aspect differs from the render extent's W / H by more than this (relative).
constexpr double GI_CAMERA_ASPECT_TOLERANCE = 1e-3;

inline bool giCameraAspectMismatch(float cameraAspect, uint32_t width, uint32_t height)
{
    const double a = double(width) / double(height);
    return !(std::abs(double(cameraAspect) - a) <= GI_CAMERA_ASPECT_TOLERANCE * a);
}

// Smallest power of two >= v (1 for v = 0).
constexpr uint32_t giCeilPow2(uint32_t v)
{
    uint64_t p = 1;
    while (p < v)
        p <<= 1;
    return static_cast<uint32_t>(p);
}

// Near HZB edge B = max(ceilPow2(W), ceilPow2(H)) / 2, at least 1. GISizes::nearHZBSize uses
// this as well.
constexpr uint32_t giNearHZBSize(uint32_t width, uint32_t height)
{
    return std::max(1u, std::max(giCeilPow2(width), giCeilPow2(height)) / 2);
}
static_assert(giNearHZBSize(1280, 720) == 1024 && giNearHZBSize(1600, 1200) == 1024 && giNearHZBSize(1, 1) == 1, "");

// Mip levels of the near HZB: the full chain of the B x B square, log2(B) + 1 (B is a power of
// two). The value GISizes::nearHZBMipLevels allocates; SSRCGIPass::loadParams checks
// debug_hzb_mip against it.
constexpr uint32_t giNearHZBMipLevels(uint32_t width, uint32_t height)
{
    uint32_t size = giNearHZBSize(width, height);
    uint32_t levels = 1;
    while (size > 1)
    {
        size >>= 1;
        ++levels;
    }
    return levels;
}
static_assert(giNearHZBMipLevels(1280, 720) == 11 && giNearHZBMipLevels(1, 1) == 1, "");

// What giBuildCameraDescription reads from VKSRT's Camera, in Camera's own conventions.
struct GICameraInputs
{
    glm::mat4 view{1.0f};               // Camera::getViewMatrix()
    glm::mat4 projection{1.0f};         // Camera::getProjectionMatrix() (flipY * perspective)
    glm::mat4 prevViewProjection{1.0f}; // Camera::getPrevViewProjectionMatrix(), same convention
    float fovY{45.0f};                  // Camera::fov, vertical, degrees
    float aspect{1.0f};                 // Camera::aspect, the aspect `projection` was built with
    float nearPlane{0.1f};              // Camera::near
    float farPlane{100.0f};             // Camera::far
    uint32_t width{1};                  // render extent W (GI textures, swapchain extent)
    uint32_t height{1};                 // render extent H
    // false on the first frame, after a resize and whenever historyValid is false: Reprojection
    // is then the identity, matching PreviousMainCamera = MainCamera.
    bool hasPrevious{false};
};

// Builds the CameraDescription from the VKSRT camera. If Camera::aspect does not match W / H
// (giCameraAspectMismatch),
// the projection is rebuilt with W / H, and the previous view-projection gets the same x scale
// correction (perspective x scale is 1 / (aspect * t)), so a static camera still reprojects to
// the identity.
//
// Position is the eye of the view matrix, inverse(view)[3], not Camera::pos: getViewMatrix()
// applies the yaw / pitch rotations on top of lookAt(pos, ...) about the world origin, so the
// eye only equals Camera::pos while yaw = pitch = 0. path_tracing uses the same origin
// (camera.slang generatePrimaryRay: viewInverse * (0, 0, 0, 1)), and only this origin is
// consistent with ProjectionView.
inline GICameraDescription giBuildCameraDescription(const GICameraInputs &in)
{
    const uint32_t w = in.width;
    const uint32_t h = in.height;
    const double a = double(w) / double(h);
    const double tanHalfFovY = std::tan(double(glm::radians(in.fovY)) / 2.0);
    const float twoTanHalfFovY = float(tanHalfFovY * 2.0);

    glm::mat4 projection = giVulkanClipToGIClip(in.projection);
    glm::mat4 prevProjectionViewVk = in.prevViewProjection;
    if (giCameraAspectMismatch(in.aspect, w, h))
    {
        projection = glm::perspectiveRH_ZO(glm::radians(in.fovY), float(a), in.nearPlane, in.farPlane);
        glm::mat4 xScale(1.0f);
        xScale[0][0] = float(double(in.aspect) / a);
        prevProjectionViewVk = xScale * prevProjectionViewVk;
    }

    GICameraDescription d = {};
    d.view = in.view;
    d.projection = projection;
    d.projectionView = projection * in.view;
    if (in.hasPrevious)
    {
        // Clip -> previous clip.
        const glm::mat4 prevProjectionView = giVulkanClipToGIClip(prevProjectionViewVk);
        d.reprojection = glm::mat4(glm::dmat4(prevProjectionView) * glm::inverse(glm::dmat4(d.projectionView)));
    }
    else
    {
        d.reprojection = glm::mat4(1.0f);
    }

    const glm::dmat4 invView = glm::inverse(glm::dmat4(in.view));
    d.position = glm::vec3(invView[3]);
    d.nearPlane = in.nearPlane;

    // normalize(Direction + Right * ndc.x + Up * ndc.y) is the primary ray through ndc.
    d.direction = glm::vec3(-glm::normalize(glm::dvec3(invView[2])));
    d.farPlane = in.farPlane;

    d.focal = glm::vec2(float(w), float(h)) / twoTanHalfFovY;
    d.fieldOfView = glm::vec2(float(a * twoTanHalfFovY), twoTanHalfFovY);

    d.filmDimensions = glm::ivec2(int32_t(w), int32_t(h));
    d.invFilmDimensions = glm::vec2(1.0 / double(w), 1.0 / double(h));

    d.right = glm::vec3(glm::normalize(glm::dvec3(invView[0])) * (tanHalfFovY * a));
    d.flags = CAMERA_TYPE_PERSPECTIVE & 0xFu;

    d.up = glm::vec3(glm::normalize(glm::dvec3(invView[1])) * tanHalfFovY);
    d.padding = 0;

    const uint32_t b = giNearHZBSize(w, h);
    d.filmTexelSize = glm::vec2(1.0 / double(w), 1.0 / double(h));
    d.hzbBaseTexelSize = glm::vec2(float(1.0 / double(b)));

    d.hzbDimensions = glm::ivec2(int32_t(b));
    d.invHZBDimensions = glm::vec2(float(1.0 / double(b)));

    d.uvToHZBScaleOffset = glm::vec4(float(0.5 * w / b), float(0.5 * h / b), 0.0f, 0.0f);
    d.hzbToUVScaleOffset = glm::vec4(float(2.0 * b / w), float(2.0 * b / h), 0.0f, 0.0f);
    return d;
}

// =============================================================================================
// GI light table (GI_Light_Buffer built from the emissive triangles)
// =============================================================================================
// GI_Light_Buffer index 0 is the constant sky, 1..N are the emissive triangles in
// RayTracingModel's LightTriangle order: entry i + 1 has sourceIndex i. N is
// RayTracingModel::getLightCount(), so NumLights = 1 + N (just the sky slot without
// emissive triangles; the placeholder RayTracingModel puts into its own GPU light buffer is not
// part of the list).
//
// The record type is a template parameter so that this header stays free of vulkan.h: runtime
// code passes GILightData (gi_shared.h), whose fields are v0, type, v1, area, v2, sourceIndex,
// radiance and luminance. The triangle type needs world-space v0, v1, v2 and radiance
// (emission.rgb * emission.a), e.g. WorldLightTriangle (ray_tracing_model.h).

// Triangles below this area keep their entry, so indices stay aligned with LightTriangle, but
// get luminance 0; UpdateLightHeaders turns that into an invalid header.
constexpr float GI_LIGHT_MIN_TRIANGLE_AREA = 1e-12f;

// rgbAverage() in math_utils.slang: plain RGB average with the same constant.
inline float giLuminance(glm::vec3 radiance)
{
    return glm::dot(radiance, glm::vec3(0.33333333f));
}

// 0.5 |cross(v1 - v0, v2 - v0)|, the expression RayTracingModel::buildLightBuffer uses for
// LightTriangle::area and WorldLightTriangle::area.
inline float giTriangleArea(glm::vec3 v0, glm::vec3 v1, glm::vec3 v2)
{
    return 0.5f * glm::length(glm::cross(v1 - v0, v2 - v0));
}

// Entry 0: vertices and area 0, sourceIndex INVALID_U32. Also what SSRCGIPass rewrites
// (vkCmdUpdateBuffer, 64 bytes) when sky_radiance changes in the panel.
template <class LightData>
LightData giMakeSkyLightData(glm::vec3 skyRadiance)
{
    LightData d = {};
    d.v0 = glm::vec3(0.0f);
    d.type = LIGHT_TYPE_SKY;
    d.v1 = glm::vec3(0.0f);
    d.area = 0.0f;
    d.v2 = glm::vec3(0.0f);
    d.sourceIndex = INVALID_U32;
    d.radiance = skyRadiance;
    d.luminance = giLuminance(skyRadiance);
    return d;
}

// Entry sourceIndex + 1. A NaN area counts as degenerate.
template <class LightData, class Triangle>
LightData giMakeTriangleLightData(const Triangle &triangle, uint32_t sourceIndex)
{
    LightData d = {};
    d.v0 = triangle.v0;
    d.type = LIGHT_TYPE_AREA;
    d.v1 = triangle.v1;
    d.area = giTriangleArea(triangle.v0, triangle.v1, triangle.v2);
    d.v2 = triangle.v2;
    d.sourceIndex = sourceIndex;
    d.radiance = triangle.radiance;
    d.luminance = d.area >= GI_LIGHT_MIN_TRIANGLE_AREA ? giLuminance(triangle.radiance) : 0.0f;
    return d;
}

// The whole table: 1 + worldTriangles.size() entries.
template <class LightData, class Triangle>
std::vector<LightData> giBuildLightData(const std::vector<Triangle> &worldTriangles, glm::vec3 skyRadiance)
{
    std::vector<LightData> lights;
    lights.reserve(worldTriangles.size() + 1);
    lights.push_back(giMakeSkyLightData<LightData>(skyRadiance));
    for (size_t i = 0; i < worldTriangles.size(); ++i)
        lights.push_back(giMakeTriangleLightData<LightData>(worldTriangles[i], static_cast<uint32_t>(i)));
    return lights;
}

// Initial g_LightBuffer entry, before UpdateLightHeaders first runs: PackLightHeader
// (gi_lightgrid.slang) of a light of the given type with bInvalid = true and every other field
// 0, i.e. x = 0, y = type | fp16(-1) << 16.
inline glm::uvec2 giPackInvalidLightHeader(uint32_t type)
{
    return glm::uvec2(0u, (type & 0x3u) | (giPackHalfSigned(-1.0f) << 16));
}

// =============================================================================================
// Light grid cascades
// =============================================================================================
// The cascades are axis-aligned cubes around the camera, recomputed every frame and written to
// UB.LightGrid_GridCascadeMin/Max and UB.LightGrid_GridSize:
//   R    = largest Chebyshev distance from the camera to the 8 corners of the scene AABB, plus
//          2R / (resolution - 1) so that the jitter cannot push scene points out of the grid,
//          then at least GI_LIGHT_GRID_MIN_RADIUS (a point-sized scene AABB with the camera
//          on it would otherwise give 0-sized cells)
//   R_i  = R / 2^(numCascades - 1 - i), cascade 0 the finest
//   w_i  = 2 R_i / resolution (cell edge), UB.LightGrid_GridSize = w_0
//   c_i  = camera position + w_i (jitter - 0.5)
//   min / max = c_i -+ R_i
// Radii, cell edges and centres are computed in double and rounded to float at the end. The
// jitter moves the light grid, not the camera.

// Floor of the light grid radius.
constexpr float GI_LIGHT_GRID_MIN_RADIUS = 1e-3f;

// Per-frame light grid jitter in [0, 1)^3: frame % 8 picks an octant through the mapping
// {0, 7, 1, 6, 2, 5, 3, 4} (bit k set = upper half on axis k), and random01 (three floats in
// [0, 1)) places the point inside it.
inline glm::vec3 giLightGridJitter(uint32_t frameIndex, glm::vec3 random01)
{
    constexpr uint32_t kFrameMapping[8] = {0, 7, 1, 6, 2, 5, 3, 4};
    const uint32_t mapped = kFrameMapping[frameIndex % 8u];
    const glm::vec3 octant(float(mapped & 1u), float((mapped & 2u) != 0u), float((mapped & 4u) != 0u));
    return glm::vec3(0.5f) * octant + 0.5f * random01;
}

struct GILightGridCascades
{
    float radius;   // R after the margin and the floor: half-extent of the coarsest cascade
    float gridSize; // w_0, cell edge of cascade 0 (UB.LightGrid_GridSize)
    // UB.LightGrid_GridCascadeMin/Max; w = 0, entries past numCascades stay 0.
    glm::vec4 cascadeMin[LIGHT_GRID_MAX_NUM_CASCADES];
    glm::vec4 cascadeMax[LIGHT_GRID_MAX_NUM_CASCADES];
};

// resolution: cells per axis and cascade (UB.LightGrid_GridResolution, >= 2); numCascades is
// clamped to LIGHT_GRID_MAX_NUM_CASCADES. jitter: giLightGridJitter(...).
inline GILightGridCascades giComputeLightGridCascades(glm::vec3 cameraPosition, glm::vec3 sceneMin,
                                                      glm::vec3 sceneMax, glm::vec3 jitter, uint32_t resolution,
                                                      uint32_t numCascades)
{
    GILightGridCascades result = {};
    const glm::vec3 corners[8] = {
        sceneMin,
        glm::vec3(sceneMax.x, sceneMin.y, sceneMin.z),
        glm::vec3(sceneMin.x, sceneMax.y, sceneMin.z),
        glm::vec3(sceneMax.x, sceneMax.y, sceneMin.z),
        glm::vec3(sceneMin.x, sceneMin.y, sceneMax.z),
        glm::vec3(sceneMax.x, sceneMin.y, sceneMax.z),
        glm::vec3(sceneMin.x, sceneMax.y, sceneMax.z),
        sceneMax,
    };
    float radius = 0.0f;
    for (const glm::vec3 &corner : corners)
    {
        const glm::vec3 p = glm::abs(cameraPosition - corner);
        radius = std::max(radius, std::max(std::max(p.x, p.y), p.z));
    }
    // Expand the radius to make sure jittering won't let pixels go out of the grid.
    const uint32_t cells = std::max(resolution, 2u);
    radius += 2.0f * radius / float(cells - 1u);
    // Radius floor (also catches a NaN camera position).
    if (!(radius >= GI_LIGHT_GRID_MIN_RADIUS))
        radius = GI_LIGHT_GRID_MIN_RADIUS;
    result.radius = radius;

    const uint32_t n = std::min(numCascades, uint32_t(LIGHT_GRID_MAX_NUM_CASCADES));
    for (uint32_t i = 0; i < n; ++i)
    {
        const double cascadeRadius = double(radius) / double(1u << (n - i - 1u));
        const double cascadeGridWidth = 2.0 * cascadeRadius / double(cells);
        const glm::dvec3 cascadeCenter =
            glm::dvec3(cameraPosition) + cascadeGridWidth * glm::dvec3(jitter - glm::vec3(0.5f));
        result.cascadeMin[i] = glm::vec4(glm::vec3(cascadeCenter - glm::dvec3(cascadeRadius)), 0.0f);
        result.cascadeMax[i] = glm::vec4(glm::vec3(cascadeCenter + glm::dvec3(cascadeRadius)), 0.0f);
        if (i == 0)
            result.gridSize = float(cascadeGridWidth);
    }
    return result;
}

// =============================================================================================
// Hash grids (gi_hashgrids.slang: keys, cell addresses, fixed-point radiance)
// =============================================================================================
// Same operations in the same order as the Slang code. Integer parts (hashes, packing, cell and
// slot indices) and the quantization match bit for bit. The key matches bit for bit except when
// the cell size level is decided within a few ULP of a power of two: the GPU's distance()
// (sqrt) is not correctly rounded and may use FMA, the CPU's is std::sqrt. Inputs are expected
// to be finite; the float -> integer helpers below avoid C++ undefined behaviour for other
// inputs, where the GPU result is undefined and need not match.

// float -> uint32 truncation: NaN and values <= 0 give 0, values >= 2^32 give 0xffffffff.
inline uint32_t giFloatToUintTrunc(float x)
{
    if (!(x > 0.0f))
        return 0u;
    if (x >= 4294967296.0f)
        return 0xFFFFFFFFu;
    return static_cast<uint32_t>(x);
}

// float -> int32 truncation: NaN gives 0, out-of-range values saturate.
inline int32_t giFloatToIntTrunc(float x)
{
    if (std::isnan(x))
        return 0;
    if (x >= 2147483648.0f)
        return std::numeric_limits<int32_t>::max();
    if (x < -2147483648.0f)
        return std::numeric_limits<int32_t>::min();
    return static_cast<int32_t>(x);
}

// pcgHash(uint4) of rng.slang (Jarzynski, "Hash Functions for GPU Rendering"), uint32
// wrap-around arithmetic.
inline uint32_t giPcgHash(glm::uvec4 values)
{
    uint32_t x = values.x * 1664525u + 1013904223u;
    uint32_t y = values.y * 1664525u + 1013904223u;
    uint32_t z = values.z * 1664525u + 1013904223u;
    uint32_t w = values.w * 1664525u + 1013904223u;
    x += y * w;
    y += z * x;
    z += x * y;
    w += y * z;
    x ^= x >> 16;
    y ^= y >> 16;
    z ^= z >> 16;
    w ^= w >> 16;
    x += y * w;
    y += z * x;
    z += x * y;
    w += y * z;
    return x + y + z + w;
}

// HashGrids_FloorLog2: unbiased exponent, floor(log2(x)) for finite x >= 2^-126.
inline int32_t giHashGridsFloorLog2(float x)
{
    return int32_t((giFloatToBits(x) >> 23) & 0xFFu) - 127;
}

// HashGrids_Exp2i: 2^e built from bits, e clamped to [-126, 127].
inline float giHashGridsExp2i(int32_t e)
{
    e = std::min(std::max(e, -126), 127);
    return giBitsToFloat(uint32_t(e + 127) << 23);
}

// Inputs of the key computation, i.e. UB.HashGrids_Center (eye position),
// UB.HashGrids_InvCascadeRadius (1 / 4) and UB.HashGrids_CellSize (0.08).
struct GIHashGridsKeyParams
{
    glm::vec3 center{0.0f};
    float invCascadeRadius{0.25f};
    float cellSize{0.08f};
};

// HashGridsKey: bucketHash is never 0, cellOffset components are in [0, 7].
struct GIHashGridsKeyRef
{
    uint32_t bucketHash;
    glm::uvec2 cellOffset;
};

// HashGrids_ComputeCellSizeLevel: floor(log2(max(invCascadeRadius * distance * cellSize, cellSize))).
inline int32_t giHashGridsCellSizeLevel(glm::vec3 worldPosition, const GIHashGridsKeyParams &p)
{
    const glm::vec3 d = p.center - worldPosition;
    const float distance = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    const float cellSize = std::max(p.invCascadeRadius * distance * p.cellSize, p.cellSize);
    return giHashGridsFloorLog2(cellSize);
}

// HashGrids_ComputeCellSize: 2^level.
inline float giHashGridsCellSize(glm::vec3 worldPosition, const GIHashGridsKeyParams &p)
{
    return giHashGridsExp2i(giHashGridsCellSizeLevel(worldPosition, p));
}

// Offset HashGrids_ComputeEntryKey adds to the world position before anything else (against
// artifacts on axis-aligned planes at multiples of the tile size).
inline glm::vec3 giHashGridsKeyPositionBias()
{
    return glm::vec3(0.00007893f, 0.00008461f, 0.00002847f);
}

// HashGrids_ComputeEntryKey from its cell size level on: the key of biasedWorldPosition (world
// position + giHashGridsKeyPositionBias()) when the level is `level`. giHashGridsEntryKey passes
// giHashGridsCellSizeLevel(biasedWorldPosition); GISelfTestHashKey also evaluates the adjacent
// levels for positions whose level the GPU may decide differently (see the section header).
inline GIHashGridsKeyRef giHashGridsEntryKeyAtLevel(glm::vec3 biasedWorldPosition, glm::vec3 viewDirection,
                                                    float traveledDistance, int32_t level)
{
    const glm::vec3 worldPosition = biasedWorldPosition;
    const float tileSize = giHashGridsExp2i(level + HASHGRIDS_TILE_CELL_WIDTH_L2);
    const float invTileSize = giHashGridsExp2i(-(level + HASHGRIDS_TILE_CELL_WIDTH_L2));
    const float invCellSize = giHashGridsExp2i(-level);
    int32_t tileIndex[3];
    for (int c = 0; c < 3; ++c)
        tileIndex[c] = giFloatToIntTrunc(std::floor(worldPosition[c] * invTileSize));

    const bool withinTile = traveledDistance < tileSize;
    const glm::uvec4 features0(uint32_t(tileIndex[0]), uint32_t(tileIndex[1]), uint32_t(tileIndex[2]),
                               uint32_t(std::max(0, 100 + level)) + (withinTile ? 200u : 0u));
    glm::uvec3 features1;
    for (int c = 0; c < 3; ++c)
        features1[c] = giFloatToUintTrunc(std::floor(0.5f + 4.0f * (viewDirection[c] * 0.5f + 0.5f)));
    uint32_t bucketHash = giPcgHash(glm::uvec4(features1, giPcgHash(features0)));
    bucketHash = std::max(bucketHash, 1u);

    // int multiply with wrap-around, then int -> float, as float3(TileIndex * 8) on the GPU.
    float cellOffset3[3];
    for (int c = 0; c < 3; ++c)
        cellOffset3[c] = worldPosition[c] * invCellSize -
                         float(int32_t(uint32_t(tileIndex[c]) * uint32_t(HASHGRIDS_TILE_CELL_WIDTH)));

    const glm::vec3 normal = glm::abs(viewDirection);
    const float maxComponent = std::max(normal.x, std::max(normal.y, normal.z));
    glm::uvec2 cellOffset;
    if (normal.x == maxComponent)
        cellOffset = glm::uvec2(giFloatToUintTrunc(cellOffset3[1]), giFloatToUintTrunc(cellOffset3[2]));
    else if (normal.y == maxComponent)
        cellOffset = glm::uvec2(giFloatToUintTrunc(cellOffset3[0]), giFloatToUintTrunc(cellOffset3[2]));
    else
        cellOffset = glm::uvec2(giFloatToUintTrunc(cellOffset3[0]), giFloatToUintTrunc(cellOffset3[1]));

    GIHashGridsKeyRef key = {};
    key.bucketHash = bucketHash;
    key.cellOffset = glm::min(cellOffset, glm::uvec2(HASHGRIDS_TILE_CELL_WIDTH - 1));
    return key;
}

// HashGrids_ComputeEntryKey.
inline GIHashGridsKeyRef giHashGridsEntryKey(glm::vec3 worldPosition, glm::vec3 viewDirection,
                                             float traveledDistance, const GIHashGridsKeyParams &p)
{
    worldPosition += giHashGridsKeyPositionBias();
    return giHashGridsEntryKeyAtLevel(worldPosition, viewDirection, traveledDistance,
                                      giHashGridsCellSizeLevel(worldPosition, p));
}

// HashGrids_GetBucketSlotIndex: slot probed at tileRank for bucketIndex (= bucketHash %
// numBuckets), wrapped to the table of numBuckets * entriesPerBucket slots.
inline uint32_t giHashGridsBucketSlotIndex(uint32_t bucketIndex, uint32_t tileRank, uint32_t numBuckets,
                                           uint32_t entriesPerBucket)
{
    return (bucketIndex * entriesPerBucket + tileRank) % (numBuckets * entriesPerBucket);
}

// HashGrids_GetCellIndex: tileIndex * 85 + mipOffset[mip] + x + y * (8 >> mip), mip clamped to 3.
inline uint32_t giHashGridsCellIndex(uint32_t tileIndex, glm::uvec2 cellOffset, uint32_t mipLevel = 0)
{
    constexpr uint32_t kMipOffsets[4] = {HASHGRIDS_TILE_CELL_MIP_OFFSET_0, HASHGRIDS_TILE_CELL_MIP_OFFSET_1,
                                         HASHGRIDS_TILE_CELL_MIP_OFFSET_2, HASHGRIDS_TILE_CELL_MIP_OFFSET_3};
    const uint32_t mip = std::min(mipLevel, 3u);
    return tileIndex * HASHGRIDS_NUM_CELLS_PER_TILE + kMipOffsets[mip] + cellOffset.x +
           cellOffset.y * (uint32_t(HASHGRIDS_TILE_CELL_WIDTH) >> mip);
}

// HashGrids_CellIndexToCompactCellIndex: index of a mip0 cell in update_cell_value_X.
inline uint32_t giHashGridsCompactCellIndex(uint32_t cellIndex)
{
    return (cellIndex / HASHGRIDS_NUM_CELLS_PER_TILE) * HASHGRIDS_TILE_CELL_MIP_OFFSET_1 +
           cellIndex % HASHGRIDS_NUM_CELLS_PER_TILE;
}

// PackBucketSlotAndCellOffset: [5:0] = x + y * 8, [31:6] = bucket slot (< 2^26);
// INVALID_U32 in, INVALID_U32 out. Slot 2^26 - 1 with cell offset (7, 7) also packs to
// INVALID_U32; table slots are < 2^17, so this never happens.
inline uint32_t giPackBucketSlotAndCellOffset(uint32_t bucketSlotIndex, glm::uvec2 cellOffset)
{
    if (bucketSlotIndex == INVALID_U32)
        return INVALID_U32;
    const uint32_t cellOffset1 = cellOffset.x + cellOffset.y * HASHGRIDS_TILE_CELL_WIDTH;
    return (bucketSlotIndex << (HASHGRIDS_TILE_CELL_WIDTH_L2 * 2)) | (cellOffset1 & HASHGRIDS_TILE_CELL_INDEX_MASK);
}

struct GIBucketSlotAndCellOffsetRef
{
    uint32_t bucketSlotIndex; // INVALID_U32 for the invalid entry
    glm::uvec2 cellOffset;    // (INVALID_U32, INVALID_U32) for the invalid entry
};

// UnpackBucketSlotAndCellOffset.
inline GIBucketSlotAndCellOffsetRef giUnpackBucketSlotAndCellOffset(uint32_t packed)
{
    GIBucketSlotAndCellOffsetRef r = {};
    if (packed == INVALID_U32)
    {
        r.bucketSlotIndex = INVALID_U32;
        r.cellOffset = glm::uvec2(INVALID_U32);
        return r;
    }
    r.bucketSlotIndex = packed >> (HASHGRIDS_TILE_CELL_WIDTH_L2 * 2);
    const uint32_t cellOffset1 = packed & HASHGRIDS_TILE_CELL_INDEX_MASK;
    r.cellOffset = glm::uvec2(cellOffset1 % HASHGRIDS_TILE_CELL_WIDTH, cellOffset1 / HASHGRIDS_TILE_CELL_WIDTH);
    return r;
}

// HashGrids_RoundHalfUp: exact round half up for finite x >= 0 (floor and frac are exact).
// Deliberately not std::round / floor(x + 0.5f), see gi_hashgrids.slang.
inline float giHashGridsRoundHalfUp(float x)
{
    const float f = std::floor(x);
    return (x - f) >= 0.5f ? f + 1.0f : f;
}

// HashGrids_QuantilizeRadiance: per channel NaN -> 0, max(c, 0), min(c, clamp), then
// round(c * 2048). clamp is secondary_vertex_radiance_clamp (finite, > 0, ceil(clamp * 2048)
// <= 2^32 - 1); each result is <= ceil(clamp * 2048).
inline glm::uvec3 giHashGridsQuantizeRadiance(glm::vec3 radiance, float clamp)
{
    glm::uvec3 q;
    for (int c = 0; c < 3; ++c)
    {
        const float s = giSanitizeNonNeg(radiance[c], clamp);
        q[c] = giFloatToUintTrunc(giHashGridsRoundHalfUp(s * HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER));
    }
    return q;
}

// ceil(clamp * 2048): the largest fixed-point value of one clamped radiance channel.
inline double giHashGridsQuantizedRadianceClamp(float clamp)
{
    return std::ceil(static_cast<double>(clamp) * static_cast<double>(HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER));
}

// UB.HashGrids_MaxSamplesPerCellPerFrame = floor((2^32 - 1) / ceil(clamp * 2048)): the number of
// clamped samples one uint channel can sum without overflowing. 0 if clamp is out of range
// (not finite, <= 0, or ceil(clamp * 2048) > 2^32 - 1).
inline uint32_t giHashGridsMaxSamplesPerCellPerFrame(float clamp)
{
    const double q = giHashGridsQuantizedRadianceClamp(clamp);
    if (!(q >= 1.0) || q > 4294967295.0)
        return 0;
    return static_cast<uint32_t>(std::floor(4294967295.0 / q));
}

// HashGrids_RecoverRadianceSampleCount: xyz / 2048, w as a float.
inline glm::vec4 giHashGridsRecoverRadianceSampleCount(glm::uvec4 q)
{
    return glm::vec4(float(q.x) / HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER,
                     float(q.y) / HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER,
                     float(q.z) / HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER, float(q.w));
}

// HashGrids_AccumulateSamplesToCell applied sequentially to one update_cell_value_X entry
// (xyz = fixed-point sums, w = sample count). The GPU order of concurrent samples differs, but
// integer addition commutes, so the final cell equals this for any order. maxSamples is
// UB.HashGrids_MaxSamplesPerCellPerFrame.
inline void giHashGridsAccumulateSample(glm::uvec4 &cell, glm::vec3 radiance, float clamp, uint32_t maxSamples)
{
    const uint32_t prevSampleCount = cell.w;
    cell.w += 1u;
    if (prevSampleCount >= maxSamples)
        return;
    const glm::uvec3 q = giHashGridsQuantizeRadiance(radiance, clamp);
    cell.x += q.x;
    cell.y += q.y;
    cell.z += q.z;
}

// HashGrids_GetUpdateCellRadiance: the cell as read by SSRC_FilterHashGrids, with the sample
// count limited to maxSamples (the samples whose radiance was added).
inline glm::vec4 giHashGridsUpdateCellRadiance(glm::uvec4 cell, uint32_t maxSamples)
{
    cell.w = std::min(cell.w, maxSamples);
    return giHashGridsRecoverRadianceSampleCount(cell);
}
