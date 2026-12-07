#pragma once

#include <glm/glm.hpp>

enum MaterialType : int
{
    MAT_LAMBERTIAN = 0,
    MAT_METAL = 1,
    MAT_DIELECTRIC = 2,
    MAT_EMISSIVE = 3,
};

struct Material
{
    glm::vec4 baseColor{0.8f, 0.8f, 0.8f, 1.0f};
    glm::vec4 emission{0.0f, 0.0f, 0.0f, 0.0f};
    float metallic{0.0f};
    float roughness{1.0f};
    float ior{1.5f};
    int type{MAT_LAMBERTIAN};
    int diffuseTexIndex{-1};
    int styleType{0};        // 0 = STYLE_NONE, future: 1, 2, ... for different g functions
    float styleParam0{0.0f}; // parameter for stylization function g (e.g. gamma)
    int _pad2{0};
};
// Must match src/shaders/material.slang layout exactly
static_assert(sizeof(Material) == 64, "Material must be 64 bytes to match Slang layout");

struct LightTriangle
{
    float area;          // world-space triangle surface area
    int indexOffset;     // triangle index in global index buffer (which triangle)
    int vertexOffset;    // vertex offset in global vertex buffer
    int matIndex;        // material index for emission lookup
    int instanceIndex;   // TLAS instance index (for transform lookup in NEE)
};
static_assert(sizeof(LightTriangle) == 20, "LightTriangle must be 20 bytes to match Slang layout");

// CPU-side world-space copy of one emissive triangle. Entry i corresponds to entry i of the
// GPU LightTriangle buffer (for i < getLightCount()). CPU only: never uploaded, so it has no
// Slang mirror and no layout constraint.
struct WorldLightTriangle
{
    glm::vec3 v0, v1, v2; // world-space vertices (instanceTransforms applied)
    float area;           // world-space surface area
    glm::vec3 radiance;   // emission.rgb * emission.a (same formula as path_tracing.slang)
};

// Scene-wide surface-triangle sampling table: one entry per non-emissive, non-delta
// triangle, in cumulative-area order. Used by Neural Radiosity to sample surface
// points area-weighted via binary search on cumArea.
struct SurfaceTriangle
{
    float cumArea;       // cumulative area up to and including this triangle
    int indexOffset;     // absolute triangle index in global index buffer
    int vertexOffset;    // vertex offset in global vertex buffer
    int matIndex;        // material index
    int instanceIndex;   // TLAS instance index (for transform lookup)
};
static_assert(sizeof(SurfaceTriangle) == 20, "SurfaceTriangle must be 20 bytes to match Slang layout");
