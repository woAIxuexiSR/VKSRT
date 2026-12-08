// Blue noise sampler of Heitz et al. 2019, "A Low-Discrepancy Sampler that Distributes Monte
// Carlo Errors as a Blue Noise in Screen Space", as shipped with AMD Capsaicin, animated over
// frames with the golden ratio.
//
// The three tables live in src/passes/ssrc_gi/gi_bluenoise_tables.h and are uploaded once by
// GIResources:
//   g_SobolBuffer          256 samples x 256 dimensions, [dimension + sample * 256]
//   g_RankingTileBuffer    128 x 128 pixels x 8 keys,   [key + (x + y * 128) * 8]
//   g_ScramblingTileBuffer 128 x 128 pixels x 8 keys,   [key + (x + y * 128) * 8]
// They are declared in gi_bindings as StructuredBuffer<int>; every value is in [0, 255], so
// signed and unsigned give the same bits and the same arithmetic below.
//
// Usage: `import gi_bluenoise;` from a GI kernel file under src/passes/ssrc_gi/ (this module
// imports gi_bindings, found through -I src/passes/ssrc_gi/modules).
// Callers may pass int2 pixels and the int UB.FrameIndex; Slang converts them to the uint
// parameters implicitly.
module gi_bluenoise;

import gi_bindings;

/**********************************************************************
Copyright (c) 2024 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
********************************************************************/

// Module-internal; nothing else uses it.
static const float GOLDEN_RATIO = 1.61803398874989484820f;

public float samplerBlueNoiseErrorDistribution_128x128_OptimizedFor_2d2d2d2d_1spp(int pixel_i, int pixel_j, int sampleIndex, int sampleDimension)
{
    // A Low-Discrepancy Sampler that Distributes Monte Carlo Errors as a Blue Noise in Screen Space - Heitz etal

    // wrap arguments
    pixel_i = (pixel_i & 127);
    pixel_j = (pixel_j & 127);
    sampleIndex = (sampleIndex & 255);
    sampleDimension = (sampleDimension & 255);

    // xor index based on optimized ranking
    int rankedSampleIndex = sampleIndex ^ g_RankingTileBuffer[sampleDimension + (pixel_i + pixel_j * 128) * 8];

    // fetch value in sequence
    int value = g_SobolBuffer[sampleDimension + rankedSampleIndex * 256];

    // If the dimension is optimized, xor sequence value based on optimized scrambling
    value = value ^ g_ScramblingTileBuffer[(sampleDimension % 8) + (pixel_i + pixel_j * 128) * 8];

    // convert to float and return
    return (0.5f + float(value)) / 256.0f;
}

public float BlueNoise_Sample1D(uint2 pixel, uint sample_index, uint dimension_offset)
{
    // https://blog.demofox.org/2017/10/31/animating-noise-for-integration-over-time/
    float s = samplerBlueNoiseErrorDistribution_128x128_OptimizedFor_2d2d2d2d_1spp(
        int(pixel.x), int(pixel.y), 0, int(dimension_offset));

    return fmod(s + float(sample_index & 255u) * GOLDEN_RATIO, 1.0f);
}

public float BlueNoise_Sample1D(uint2 pixel, uint sample_index)
{
    return BlueNoise_Sample1D(pixel, sample_index, 0u);
}

public float2 BlueNoise_Sample2D(uint2 pixel, uint sample_index, uint dimension_offset)
{
    // https://blog.demofox.org/2017/10/31/animating-noise-for-integration-over-time/
    float2 s = float2(
        samplerBlueNoiseErrorDistribution_128x128_OptimizedFor_2d2d2d2d_1spp(int(pixel.x), int(pixel.y), 0, int(dimension_offset + 0u)),
        samplerBlueNoiseErrorDistribution_128x128_OptimizedFor_2d2d2d2d_1spp(int(pixel.x), int(pixel.y), 0, int(dimension_offset + 1u)));

    return fmod(s + float(sample_index & 255u) * GOLDEN_RATIO, float2(1.0f, 1.0f));
}

public float2 BlueNoise_Sample2D(uint2 pixel, uint sample_index)
{
    return BlueNoise_Sample2D(pixel, sample_index, 0u);
}

public float3 BlueNoise_Sample3D(uint2 pixel, uint sample_index, uint dimension_offset)
{
    // https://blog.demofox.org/2017/10/31/animating-noise-for-integration-over-time/
    float3 s = float3(
        samplerBlueNoiseErrorDistribution_128x128_OptimizedFor_2d2d2d2d_1spp(int(pixel.x), int(pixel.y), 0, int(dimension_offset + 0u)),
        samplerBlueNoiseErrorDistribution_128x128_OptimizedFor_2d2d2d2d_1spp(int(pixel.x), int(pixel.y), 0, int(dimension_offset + 1u)),
        samplerBlueNoiseErrorDistribution_128x128_OptimizedFor_2d2d2d2d_1spp(int(pixel.x), int(pixel.y), 0, int(dimension_offset + 2u)));

    return fmod(s + float(sample_index & 255u) * GOLDEN_RATIO, float3(1.0f, 1.0f, 1.0f));
}

public float3 BlueNoise_Sample3D(uint2 pixel, uint sample_index)
{
    return BlueNoise_Sample3D(pixel, sample_index, 0u);
}
