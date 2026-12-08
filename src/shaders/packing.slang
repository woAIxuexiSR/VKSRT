// Bit packing helpers: fp16 conversion on 32-bit types, NaN-safe fp16 packing, and unorm /
// uint / normal / radiance packing into 32-bit words.
// CPU mirror of the fp16 and unorm16 packing: src/passes/ssrc_gi/gi_cpu_ref.h.
//
// fp16 conversion
//   slangc lowers f32tof16 / f16tof32 through 16-bit types, which adds OpCapability Float16 +
//   Int16 to the SPIR-V; VKSRT enables neither shaderFloat16 nor shaderInt16. All fp16
//   conversion here therefore goes through packFp16x2 / unpackFp16x2, which emit GLSL.std.450
//   PackHalf2x16 / UnpackHalf2x16 on 32-bit types only. Code that imports this module should
//   not call f32tof16 / f16tof32 directly, nor use half / min16float / float16_t.
//
// packFp16NonNeg / packFp16Signed first replace NaN with 0 and then clamp, because
// PackHalf2x16 packs NaN as NaN (sign possibly set) and GLSL.std.450 FClamp is undefined for
// NaN operands. packFp16NonNeg clamps to [0, 65504], so its sign bit is always 0 and can carry
// a flag.
module packing;

import math_utils; // saturateDown

// ---------------------------------------------------------------------------------------------
// fp16 primitives (32-bit types only, no Float16 capability)
// ---------------------------------------------------------------------------------------------

// GLSL.std.450 PackHalf2x16: v.x -> bits [15:0], v.y -> bits [31:16].
public uint packFp16x2(float2 v)
{
    return spirv_asm {
        result:$$uint = OpExtInst glsl450 PackHalf2x16 $v
    };
}

// GLSL.std.450 UnpackHalf2x16: bits [15:0] -> .x, bits [31:16] -> .y.
public float2 unpackFp16x2(uint packed)
{
    return spirv_asm {
        result:$$float2 = OpExtInst glsl450 UnpackHalf2x16 $packed
    };
}

// fp16 bits of x in [15:0], upper bits 0. Like f32tof16 without range handling.
public uint packFp16(float x)
{
    return packFp16x2(float2(x, 0.0f));
}

// Decodes the fp16 value in bits [15:0]; upper bits are ignored. Like f16tof32.
public float unpackFp16(uint packed)
{
    return unpackFp16x2(packed & 0xFFFFu).x;
}

// NaN -> 0, then clamp. The clamp result for a NaN lane may be undefined, but the isnan test
// discards it, so it never reaches the output.
public float sanitizeNonNeg(float x, float maxValue)
{
    return isnan(x) ? 0.0f : clamp(x, 0.0f, maxValue);
}
public float2 sanitizeNonNeg(float2 x, float maxValue)
{
    return select(isnan(x), float2(0.0f), clamp(x, float2(0.0f), float2(maxValue)));
}
public float3 sanitizeNonNeg(float3 x, float maxValue)
{
    return select(isnan(x), float3(0.0f), clamp(x, float3(0.0f), float3(maxValue)));
}
public float4 sanitizeNonNeg(float4 x, float maxValue)
{
    return select(isnan(x), float4(0.0f), clamp(x, float4(0.0f), float4(maxValue)));
}

public float sanitizeSigned(float x, float maxAbs)
{
    return isnan(x) ? 0.0f : clamp(x, -maxAbs, maxAbs);
}
public float2 sanitizeSigned(float2 x, float maxAbs)
{
    return select(isnan(x), float2(0.0f), clamp(x, float2(-maxAbs), float2(maxAbs)));
}
public float3 sanitizeSigned(float3 x, float maxAbs)
{
    return select(isnan(x), float3(0.0f), clamp(x, float3(-maxAbs), float3(maxAbs)));
}
public float4 sanitizeSigned(float4 x, float maxAbs)
{
    return select(isnan(x), float4(0.0f), clamp(x, float4(-maxAbs), float4(maxAbs)));
}

// Largest finite fp16 value.
public static const float FP16_MAX = 65504.0f;

// ---------------------------------------------------------------------------------------------
// Safe fp16 packing
// ---------------------------------------------------------------------------------------------

// Non-negative quantities (radiance RGB, InvPdf, depth). NaN -> 0, clamp to [0, 65504]:
// +Inf -> 65504, -Inf and negatives -> 0. The fp16 sign bit of each half is always 0.
public uint packFp16NonNeg(float x)
{
    return packFp16x2(float2(sanitizeNonNeg(x, FP16_MAX), 0.0f));
}
// [15:0] = x, [31:16] = y
public uint packFp16NonNeg(float2 v)
{
    return packFp16x2(sanitizeNonNeg(v, FP16_MAX));
}
// x = x | y << 16, y = z (upper half 0)
public uint2 packFp16NonNeg(float3 v)
{
    v = sanitizeNonNeg(v, FP16_MAX);
    return uint2(packFp16x2(v.xy), packFp16x2(float2(v.z, 0.0f)));
}
// x = x | y << 16, y = z | w << 16
public uint2 packFp16NonNeg(float4 v)
{
    v = sanitizeNonNeg(v, FP16_MAX);
    return uint2(packFp16x2(v.xy), packFp16x2(v.zw));
}

// Signed quantities (e.g. the light header fp16 intensity, where negative = invalid).
// NaN -> 0, clamp to [-65504, 65504].
public uint packFp16Signed(float x)
{
    return packFp16x2(float2(sanitizeSigned(x, FP16_MAX), 0.0f));
}
public uint packFp16Signed(float2 v)
{
    return packFp16x2(sanitizeSigned(v, FP16_MAX));
}
public uint2 packFp16Signed(float3 v)
{
    v = sanitizeSigned(v, FP16_MAX);
    return uint2(packFp16x2(v.xy), packFp16x2(float2(v.z, 0.0f)));
}
public uint2 packFp16Signed(float4 v)
{
    v = sanitizeSigned(v, FP16_MAX);
    return uint2(packFp16x2(v.xy), packFp16x2(v.zw));
}

public float4 unpackFp16x4(uint2 packed)
{
    return float4(unpackFp16x2(packed.x), unpackFp16x2(packed.y));
}

public float3 unpackFp16x3(uint2 packed)
{
    return float3(unpackFp16x2(packed.x), unpackFp16(packed.y));
}

// ---------------------------------------------------------------------------------------------
// unorm / uint packing
// ---------------------------------------------------------------------------------------------
public float unpackUnorm16(uint packed)
{
    return float(packed) / 65535.0f;
}

public uint packUnorm16(float unpacked)
{
    unpacked = saturateDown(unpacked);
    return uint(unpacked * 65536.0f);
}

public float2 unpackUnorm16x2(uint packed)
{
    return float2(
        float(packed & 0xFFFFu) / 65535.0f,
        float(packed >> 16u) / 65535.0f
    );
}

public uint packUnorm16x2(float2 unpacked)
{
    unpacked = saturateDown(unpacked);
    return uint(unpacked.x * 65536.0f) + (uint(unpacked.y * 65536.0f) << 16u);
}

public int2 unpackUint16x2(uint packed)
{
    return int2(
        int(packed & 0xFFFFu),
        int(packed >> 16u)
    );
}

public uint packUint16x2(int2 unpacked)
{
    return uint(unpacked.x) + (uint(unpacked.y) << 16u);
}

// RGB as fp16 (non-negative, see packFp16NonNeg), A as unorm16 in y[31:16].
public uint2 packRadianceA16(float4 unpacked)
{
    uint2 RGBPacked = packFp16NonNeg(unpacked.xyz);
    return uint2(
        RGBPacked.x,
        RGBPacked.y | (packUnorm16(unpacked.w) << 16u)
    );
}

public float4 unpackRadianceA16(uint2 packed)
{
    float3 RGBUnpacked = unpackFp16x3(packed);
    float AUnpacked = unpackUnorm16(packed.y >> 16u);
    return float4(RGBUnpacked, AUnpacked);
}

public uint packRgba8(float4 unpacked)
{
    unpacked = saturateDown(unpacked);
    return uint(unpacked.x * 256.0f)
        | (uint(unpacked.y * 256.0f) << 8u)
        | (uint(unpacked.z * 256.0f) << 16u)
        | (uint(unpacked.w * 256.0f) << 24u);
}

public float4 unpackRgba8(uint packed)
{
    return float4(
        float(packed & 0xFFu) / 256.0f,
        float((packed >> 8u) & 0xFFu) / 256.0f,
        float((packed >> 16u) & 0xFFu) / 256.0f,
        float((packed >> 24u) & 0xFFu) / 256.0f
    );
}

public uint packNormal(float3 normal)
{
    normal = saturateDown((normal + 1.0f) * 0.5f);
    return uint(normal.x * 1024.0f)
        | (uint(normal.y * 1024.0f) << 10u)
        | (uint(normal.z * 4096.0f) << 20u);
}

public float3 unpackNormal(uint packed)
{
    return normalize(float3(
        float(packed & 0x3FFu) / 1024.0f + (1.0f / 2048.0f),
        float((packed >> 10u) & 0x3FFu) / 1024.0f + (1.0f / 2048.0f),
        float((packed >> 20u) & 0xFFFu) / 4096.0f + (1.0f / 8192.0f)
    ) * 2.0f - 1.0f);
}

public uint packUnorm8x4Safe(float4 unpacked)
{
    unpacked = saturateDown(unpacked);
    return uint(unpacked.x * 256.0f)
        | (uint(unpacked.y * 256.0f) << 8u)
        | (uint(unpacked.z * 256.0f) << 16u)
        | (uint(unpacked.w * 256.0f) << 24u);
}

public float4 unpackUnorm8x4(uint packed)
{
    return float4(
        float(packed & 0xFFu) / 256.0f,
        float((packed >> 8u) & 0xFFu) / 256.0f,
        float((packed >> 16u) & 0xFFu) / 256.0f,
        float((packed >> 24u) & 0xFFu) / 256.0f
    );
}

// 11:11:10 fp16-mantissa packing of a non-negative radiance (emission in hit results).
// NaN and negatives map to 0 and the rest is clamped to 64512 (min() alone is undefined for
// NaN, and the masks below would drop the sign anyway).
public uint packRadianceU32(float3 radiance)
{
    radiance = sanitizeNonNeg(radiance, asfloat(0x477C0000u)); // 64512.0f
    uint RG = packFp16x2(radiance.xy);
    uint HX = RG & 0xFFFFu;
    uint HY = RG >> 16u;
    uint HZ = packFp16(radiance.z);
    uint X = ((HX + 8u) >> 4u) & 0x000007FFu;
    uint Y = ((HY + 8u) << 7u) & 0x003FF800u;
    uint Z = ((HZ + 16u) << 17u) & 0xFFC00000u;
    return X | Y | Z;
}

public float3 unpackRadianceU32(uint packed)
{
    float X = unpackFp16((packed << 4u) & 0x7FF0u);
    float Y = unpackFp16((packed >> 7u) & 0x7FF0u);
    float Z = unpackFp16((packed >> 17u) & 0x7FE0u);
    return float3(X, Y, Z);
}
