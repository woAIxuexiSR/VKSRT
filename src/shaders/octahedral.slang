// Octahedral mappings between unit vectors and 2D coordinates: the full-sphere octahedral
// mapping and the hemisphere variants (the area-preserving one is used for screen probe texels).
// CPU mirror of the full-sphere and area-preserving hemisphere mappings:
// src/passes/ssrc_gi/gi_cpu_ref.h.
module octahedral;

import math_utils;

// Full-sphere octahedral mapping, output in [-1, 1]^2.
public float2 unitVectorToOctahedron(float3 n)
{
    n.xy /= dot(float3(1.0f, 1.0f, 1.0f), abs(n));
    if (n.z <= 0.0f)
    {
        n.xy = (1.0f - abs(n.yx)) * select(n.xy >= 0.0f, float2(1.0f, 1.0f), float2(-1.0f, -1.0f));
    }
    return n.xy;
}

// Full-sphere octahedral mapping, output in [0, 1]^2.
public float2 unitVectorToOctahedron01(float3 n)
{
    return (unitVectorToOctahedron(n) + 1.0f) * 0.5f;
}

// Inverse of unitVectorToOctahedron, oct in [-1, 1]^2.
public float3 octahedronToUnitVector(float2 oct)
{
    float3 N = float3(oct, 1.0f - dot(float2(1.0f, 1.0f), abs(oct)));
    float t = max(-N.z, 0.0f);
    N.xy += select(N.xy >= 0.0f, float2(-t, -t), float2(t, t));
    return normalize(N);
}

// Inverse of unitVectorToOctahedron01, oct in [0, 1]^2.
public float3 octahedron01ToUnitVector(float2 oct)
{
    return octahedronToUnitVector(oct * 2.0f - 1.0f);
}

// Hemi-octahedral mapping of the z >= 0 hemisphere, output in [-1, 1]^2.
public float2 unitVectorToHemiOctahedron(float3 n)
{
    n.xy /= dot(float3(1.0f, 1.0f, 1.0f), abs(n));
    return float2(n.x + n.y, n.x - n.y);
}

// Area preserving hemi-octahedral mapping, output in [0, 1]^2 (screen probe texels).
// Modified version of "Fast Equal-Area Mapping of the (Hemi)Sphere using SIMD" - Clarberg.
public float2 unitVectorToHemiOctahedron01A(float3 direction)
{
    float3 absDir = abs(direction);

    float radius = sqrt(1.0f - absDir.z);
    float a = max(absDir.x, absDir.y);
    float b = min(absDir.x, absDir.y);
    b = a == 0.0f ? 0.0f : b / a;

    float phi = atan(b) * (2.0f / PI);
    phi = (absDir.x >= absDir.y) ? phi : 1.0f - phi;

    float t = phi * radius;
    float s = radius - t;
    float2 st = float2(s, t);
    st *= float2(sign(direction).xy);

    // Since we only care about the hemisphere above the surface we rescale and center the
    // output value range so it occupies the whole unit square
    st = float2(st.x + st.y, st.x - st.y);

    // Transform from [-1,1] to [0,1]
    st = 0.5f * st + 0.5f;

    return st;
}

// Inverse of unitVectorToHemiOctahedron, returns z >= 0.
public float3 hemiOctahedronToUnitVector(float2 oct)
{
    oct = float2(oct.x + oct.y, oct.x - oct.y);
    float3 N = float3(oct, 2.0f - dot(float2(1.0f, 1.0f), abs(oct)));
    return normalize(N);
}

// Inverse of unitVectorToHemiOctahedron01A (area preserving), returns z >= 0.
public float3 hemiOctahedron01ToUnitVectorA(float2 mapped)
{
    // Transform from [0,1] to [-1,1]
    float2 st = 2.0f * mapped - 1.0f;

    // Transform from unit square to diamond corresponding to +hemisphere
    st = float2(st.x + st.y, st.x - st.y) * 0.5f;

    float2 absMapped = abs(st);
    float distance = 1.0f - (absMapped.x + absMapped.y);
    float radius = 1.0f - abs(distance);

    float phi = (radius == 0.0f) ? 0.0f : QUARTER_PI * ((absMapped.y - absMapped.x) / radius + 1.0f);
    float radiusSqr = radius * radius;
    float sinTheta = radius * sqrt(2.0f - radiusSqr);
    float sinPhi, cosPhi;
    sincos(phi, sinPhi, cosPhi);
    float x = sinTheta * float(sign(st.x)) * cosPhi;
    float y = sinTheta * float(sign(st.y)) * sinPhi;
    float z = float(sign(distance)) * (1.0f - radiusSqr);

    return float3(x, y, z);
}
