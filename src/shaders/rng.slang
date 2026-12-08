// Shared RNG module with two generators:
//   - wangHash / randFloat*: Wang hash based PRNG on a uint seed.
//   - Random / makeRandom: PCG based PRNG, plus the PCG / xxHash / trig hash functions
//     (from AMD Capsaicin, license below).
module rng;

import math_utils; // hadd

public uint wangHash(uint seed)
{
    seed = (seed ^ 61u) ^ (seed >> 16u);
    seed *= 9u;
    seed = seed ^ (seed >> 4u);
    seed *= 0x27d4eb2du;
    seed = seed ^ (seed >> 15u);
    return seed;
}

public float randFloat(inout uint seed)
{
    seed = wangHash(seed);
    return float(seed) / 4294967296.0;
}

public float2 randFloat2(inout uint seed)
{
    return float2(randFloat(seed), randFloat(seed));
}

public float3 randFloat3(inout uint seed)
{
    return float3(randFloat(seed), randFloat(seed), randFloat(seed));
}

// ============================================================
// PCG based generator and hash functions (AMD Capsaicin)
// ============================================================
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

/**
 * Hash an input value based on PCG hashing function.
 * @param value The input value to hash.
 * @return The calculated hash value.
 */
public uint pcgHash(uint value)
{
    // https://www.pcg-random.org/
    uint state = value * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

/**
 * Hash two input values based on PCG hashing function.
 * @param values The input values to hash.
 * @return The calculated hash value.
 */
public uint pcgHash(uint2 values)
{
    values = values * 1664525u + 1013904223u;
    values.x += values.y * 1664525u;
    values.y += values.x * 1664525u;
    values = values ^ (values >> 16u);
    values.x += values.y * 1664525u;
    values.y += values.x * 1664525u;
    values = values ^ (values >> 16u);
    return hadd(values);
}

/**
 * Hash three input values based on PCG hashing function.
 * @param values The input values to hash.
 * @return The calculated hash value.
 */
public uint pcgHash(uint3 values)
{
    // Hash Functions for GPU Rendering - Jarzynski
    values = values * 1664525u + 1013904223u;
    values.x += values.y * values.z;
    values.y += values.z * values.x;
    values.z += values.x * values.y;
    values ^= values >> 16u;
    values.x += values.y * values.z;
    values.y += values.z * values.x;
    values.z += values.x * values.y;
    return hadd(values);
}

/**
 * Hash four input values based on PCG hashing function.
 * @param values The input values to hash.
 * @return The calculated hash value.
 */
public uint pcgHash(uint4 values)
{
    values = values * 1664525u + 1013904223u;
    values.x += values.y * values.w;
    values.y += values.z * values.x;
    values.z += values.x * values.y;
    values.w += values.y * values.z;
    values ^= values >> 16u;
    values.x += values.y * values.w;
    values.y += values.z * values.x;
    values.z += values.x * values.y;
    values.w += values.y * values.z;
    return hadd(values);
}

/**
 * Hash an input value based on xxHash hashing function.
 * @param value The input value to hash.
 * @return The calculated hash value.
 */
public uint xxHash(uint value)
{
    // xxhash (https://github.com/Cyan4973/xxHash)
    const uint prime32_2 = 2246822519u, prime32_3 = 3266489917u;
    const uint prime32_4 = 668265263u,  prime32_5 = 374761393u;
    uint ret = value + prime32_5;
    ret = prime32_4 * ((ret << 17u) | (ret >> (32u - 17u)));
    ret = prime32_2 * (ret ^ (ret >> 15u));
    ret = prime32_3 * (ret ^ (ret >> 13u));
    return ret ^ (ret >> 16u);
}

/**
 * Hash two input values based on xxHash hashing function.
 * @param values The input values to hash.
 * @return The calculated hash value.
 */
public uint xxHash(uint2 values)
{
    // xxhash (https://github.com/Cyan4973/xxHash)
    const uint prime32_2 = 2246822519u, prime32_3 = 3266489917u;
    const uint prime32_4 = 668265263u,  prime32_5 = 374761393u;
    uint ret = values.y + prime32_5 + values.x * prime32_3;
    ret = prime32_4 * ((ret << 17u) | (ret >> (32u - 17u)));
    ret = prime32_2 * (ret ^ (ret >> 15u));
    ret = prime32_3 * (ret ^ (ret >> 13u));
    return ret ^ (ret >> 16u);
}

/**
 * Hash three input values based on xxHash hashing function.
 * @param values The input values to hash.
 * @return The calculated hash value.
 */
public uint xxHash(uint3 values)
{
    // xxhash (https://github.com/Cyan4973/xxHash)
    const uint prime32_2 = 2246822519u, prime32_3 = 3266489917u;
    const uint prime32_4 = 668265263u,  prime32_5 = 374761393u;
    uint ret = values.z + prime32_5 + values.x * prime32_3;
    ret = prime32_4 * ((ret << 17u) | (ret >> (32u - 17u)));
    ret += values.y * prime32_3;
    ret = prime32_4 * ((ret << 17u) | (ret >> (32u - 17u)));
    ret = prime32_2 * (ret ^ (ret >> 15u));
    ret = prime32_3 * (ret ^ (ret >> 13u));
    return ret ^ (ret >> 16u);
}

/**
 * Hash four input values based on xxHash hashing function.
 * @param values The input values to hash.
 * @return The calculated hash value.
 */
public uint xxHash(uint4 values)
{
    // xxhash (https://github.com/Cyan4973/xxHash)
    const uint prime32_2 = 2246822519u, prime32_3 = 3266489917u;
    const uint prime32_4 = 668265263u,  prime32_5 = 374761393u;
    uint ret = values.w + prime32_5 + values.x * prime32_3;
    ret = prime32_4 * ((ret << 17u) | (ret >> (32u - 17u)));
    ret += values.y * prime32_3;
    ret = prime32_4 * ((ret << 17u) | (ret >> (32u - 17u)));
    ret += values.z * prime32_3;
    ret = prime32_4 * ((ret << 17u) | (ret >> (32u - 17u)));
    ret = prime32_2 * (ret ^ (ret >> 15u));
    ret = prime32_3 * (ret ^ (ret >> 13u));
    return ret ^ (ret >> 16u);
}

/**
 * Converts an input integer [0, UINT_MAX) to float [0, 1).
 * @param value The input value to convert.
 * @return The converted float value.
 */
public float hashToFloat(uint value)
{
    // Note: Use the upper 24 bits to avoid a bias due to floating point rounding error.
    float ret = float(value >> 8u) * 5.9604644775390625e-8f; // 2^-24
    return ret;
}

/**
 * Hash two input values based on trig hashing function.
 * @param values The input values to hash.
 * @return The calculated hash value.
 */
public float trigHash(float2 value)
{
    // On generating random numbers, with help of y= [(a+x)sin(bx)] mod 1 - Rey
    return frac(43757.5453f * sin(dot(value, float2(12.9898f, 78.233f))));
}

/**
 * Hash three input values based on trig hashing function.
 * @param values The input values to hash.
 * @return The calculated hash value.
 */
public float trigHash(float3 values)
{
    return trigHash(float2(trigHash(values.xy), values.z));
}

/**
 * Hash four input values based on trig hashing function.
 * @param values The input values to hash.
 * @return The calculated hash value.
 */
public float trigHash(float4 values)
{
    return trigHash(float3(trigHash(values.xy), values.z, values.w));
}

// PCG random number generator. Struct methods are [mutating] so they can advance rngState.
public struct Random
{
    public uint rngState;

    /**
     * Generate a random uint.
     * @return The new random number (range  [0, 2^32)).
     */
    [mutating]
    public uint randInt()
    {
        // Using PCG hash function
        uint state = rngState;
        rngState = rngState * 747796405u + 2891336453u;
        uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        word = (word >> 22u) ^ word;
        return word;
    }

    /**
     * Generate a random uint between 0 and a requested maximum value.
     * @return The new random number (range  [0, max)).
     */
    [mutating]
    public uint randInt(uint maxValue)
    {
        uint ret = randInt() % maxValue; // Has some bias depending on value of max
        return ret;
    }

    /**
     * Generate a random number.
     * @return The new random number (range [0->1.0)).
     */
    [mutating]
    public float rand()
    {
        // Note: Use the upper 24 bits to avoid a bias due to floating point rounding error.
        float ret = float(randInt() >> 8u) * 5.9604644775390625e-8f; // 2^-24
        return ret;
    }

    /**
     * Generate 2 random numbers.
     * @return The new numbers (range [0->1.0)).
     */
    [mutating]
    public float2 rand2()
    {
        // Separate statements keep the x-before-y evaluation order explicit.
        float x = rand();
        float y = rand();
        return float2(x, y);
    }

    /**
     * Generate 3 random numbers.
     * @return The new numbers (range [0->1.0)).
     */
    [mutating]
    public float3 rand3()
    {
        float x = rand();
        float y = rand();
        float z = rand();
        return float3(x, y, z);
    }
};

/**
 * Make a new random number generator.
 * @param seed The seed value to use when initliasing the random generator.
 * @returns The new random number generator.
 */
public Random makeRandom(uint seed)
{
    Random ret;
    ret.rngState = seed * 747796405u + 2891336453u;
    return ret;
}

/**
 * Make a new random number generator.
 * @param seed Seed value to initialise random with (e.g. 1D pixel index).
 * @param frame Temporal seed value to initialise random with (e.g. frame number).
 * @return The created random number generator.
 */
public Random makeRandom(uint seed, uint frame)
{
    const uint inc = (frame << 1u) | 1u;
    Random ret;
    ret.rngState = (seed + inc) * 747796405u + inc;
    return ret;
}
