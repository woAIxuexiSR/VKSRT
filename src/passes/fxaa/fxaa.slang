// FXAA compute shader: a simplified FXAA in the style of mattdesl/glsl-fxaa. The classic
// FXAA_REDUCE_MIN / FXAA_REDUCE_MUL / FXAA_SPAN_MAX constants are push constants here. Reads an
// LDR image through a linear clamp-to-edge sampler (edge taps must not wrap around) and writes
// an R8G8B8A8_UNORM storage image of the same size.

// Mirrors FXAAPushConstants in fxaa_pass.h (12 bytes).
struct FXAAPushConstants
{
    float reduceMin; // FXAA_REDUCE_MIN, default 1/128
    float reduceMul; // FXAA_REDUCE_MUL, default 1/8
    float spanMax;   // FXAA_SPAN_MAX, default 8 (pixels)
};

[[vk::push_constant]]
FXAAPushConstants pc;

[[vk::binding(0)]]
Sampler2D<float4> inputImage;

[[vk::binding(1)]]
[[vk::image_format("rgba8")]]
RWTexture2D<float4> outputImage;

static const float3 kLuma = float3(0.299, 0.587, 0.114);

float3 sampleRGB(float2 uv)
{
    return inputImage.SampleLevel(uv, 0).xyz;
}

// fragCoord is the pixel centre in pixels (what SV_Position would be in a fragment shader).
float4 fxaaResolve(float2 fragCoord, float2 inverseVP,
                   float2 uvNW, float2 uvNE, float2 uvSW, float2 uvSE, float2 uvM)
{
    float3 rgbNW = sampleRGB(uvNW);
    float3 rgbNE = sampleRGB(uvNE);
    float3 rgbSW = sampleRGB(uvSW);
    float3 rgbSE = sampleRGB(uvSE);
    float4 texColor = inputImage.SampleLevel(uvM, 0);
    float3 rgbM = texColor.xyz;

    float lumaNW = dot(rgbNW, kLuma);
    float lumaNE = dot(rgbNE, kLuma);
    float lumaSW = dot(rgbSW, kLuma);
    float lumaSE = dot(rgbSE, kLuma);
    float lumaM = dot(rgbM, kLuma);
    float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
    float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));

    float2 dir;
    dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
    dir.y = ((lumaNW + lumaSW) - (lumaNE + lumaSE));

    float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * (0.25 * pc.reduceMul), pc.reduceMin);

    // reduce_min = 0 is a legal setting, and then a black neighbourhood (or reduce_mul = 0 with
    // one zero axis) makes denom 0, so a plain division would give 0 / 0 = NaN sample offsets.
    // For denom == 0 use the limit of the clamped expression instead: each non-zero component
    // goes to +-spanMax, a zero component stays 0.
    float denom = min(abs(dir.x), abs(dir.y)) + dirReduce;
    float2 scaledDir;
    if (denom > 0.0)
    {
        float rcpDirMin = 1.0 / denom;
        scaledDir = dir * rcpDirMin;
    }
    else
    {
        scaledDir = sign(dir) * pc.spanMax;
    }
    dir = min(float2(pc.spanMax, pc.spanMax),
              max(float2(-pc.spanMax, -pc.spanMax), scaledDir)) * inverseVP;

    float2 uvCentre = fragCoord * inverseVP;
    float3 rgbA = 0.5 * (sampleRGB(uvCentre + dir * (1.0 / 3.0 - 0.5)) +
                         sampleRGB(uvCentre + dir * (2.0 / 3.0 - 0.5)));
    float3 rgbB = rgbA * 0.5 + 0.25 * (sampleRGB(uvCentre + dir * -0.5) +
                                       sampleRGB(uvCentre + dir * 0.5));

    float lumaB = dot(rgbB, kLuma);
    if ((lumaB < lumaMin) || (lumaB > lumaMax))
        return float4(rgbA, texColor.a);
    return float4(rgbB, texColor.a);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint2 dims;
    outputImage.GetDimensions(dims.x, dims.y);
    if (dispatchThreadID.x >= dims.x || dispatchThreadID.y >= dims.y)
        return;

    float2 resolution = float2(dims);
    float2 inverseVP = 1.0 / resolution;
    float2 fragCoord = float2(dispatchThreadID.xy) + 0.5;
    float2 uv = fragCoord * inverseVP;

    float2 uvNW = uv + float2(-1.0, -1.0) * inverseVP;
    float2 uvNE = uv + float2(1.0, -1.0) * inverseVP;
    float2 uvSW = uv + float2(-1.0, 1.0) * inverseVP;
    float2 uvSE = uv + float2(1.0, 1.0) * inverseVP;

    outputImage[dispatchThreadID.xy] = fxaaResolve(fragCoord, inverseVP, uvNW, uvNE, uvSW, uvSE, uv);
}
