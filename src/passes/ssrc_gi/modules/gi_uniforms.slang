// Per-frame GI constant block, bound as ConstantBuffer<UniformBlock> UB (std140).
// Mirrors src/passes/ssrc_gi/gi_uniforms.h, which documents the layout rules and
// static_asserts the offsets. Keep field order and padding identical to the C++ struct.
module gi_uniforms;

#include "gi_constants.h"

// 416 bytes, one 16-byte row per line.
public struct GICameraDescription
{
    // View space: rhs, camera direction aligned to -z
    public float4x4 View;
    // NDC: lhs, camera direction aligned to z, [-1, 1]*[-1, 1]*[0, 1]
    public float4x4 Projection;
    public float4x4 ProjectionView;
    // Previous-frame ProjectionView * inverse(ProjectionView), clip -> clip
    public float4x4 Reprojection;

    public float3 Position;
    public float  NearPlane;

    public float3 Direction;
    public float  FarPlane;

    // FilmDimension / (2 * tan(FOV / 2))
    public float2 Focal;
    // 2 * tan(FOV / 2)
    public float2 FieldOfView;

    public int2   FilmDimensions;
    public float2 InvFilmDimensions;

    public float3 Right;
    public uint   Flags;

    public float3 Up;
    public uint   Padding;

    public float2 FilmTexelSize;
    // Size of each pixel on the HZB at mip 0
    public float2 HZBBaseTexelSize;

    public int2   HZBDimensions;
    public float2 InvHZBDimensions;

    // Screen uv -> HZB uv
    public float4 UVToHZB_ScaleOffset;
    // HZB uv -> screen uv
    public float4 HZBToUV_ScaleOffset;
};
public typealias CameraDescription = GICameraDescription;

// 1408 bytes. Each blank line ends a 16-byte row; offsets on the right.
public struct GIUniformBlock
{
    public GICameraDescription MainCamera;          //    0
    public GICameraDescription PreviousMainCamera;  //  416

    public int   IndirectThreadGroupSize;           //  832
    public uint  Padding0;
    public uint  Padding1;
    public uint  Padding2;

    public int2  ScreenDimensions;                  //  848
    public int2  TileDimensions;

    public float2 InvScreenDimensions;              //  864
    public float2 InvTileDimensions;

    public int2  SmallTileDimensions;               //  880
    public int   FrameIndex;
    public uint  DebugMode;

    public float OpaqueThreshold;                   //  896
    public float RT_MaxTraceDistance;
    public float SSRT_MaxTraceDistance;
    public float SSRT_RelativeTexelThickness;

    public float3 Debug_LightPosition;              //  912
    public uint   SSRT_MaxNumIterations;

    public float4 LightGrid_GridCascadeMin[LIGHT_GRID_MAX_NUM_CASCADES]; //  928

    public float4 LightGrid_GridCascadeMax[LIGHT_GRID_MAX_NUM_CASCADES]; //  992

    public float LightGrid_GridSize;                // 1056
    public uint  LightGrid_GridResolution;
    public uint  LightGrid_GridResolution2;
    public uint  LightGrid_GridResolution3;

    public uint  LightGrid_NumGridCascades;         // 1072
    public float LightGrid_MinLightContributionForInjection;
    public float LightGrid_MinResampleWeightForDirectIllumiation;
    public uint  LightGrid_MaxNumEntries;

    public float DI_OcclusionThresholdMinFactor;    // 1088
    public float DI_OcclusionThresholdMaxFactor;
    public float DI_FilterGaussianRadius;
    public float DI_InvFilterGaussianRadius2;

    public float DI_Denoiser_DepthThreshold;        // 1104
    public uint  DI_NoTemporalDenoising;
    public uint  DI_NoSpatialDenoising;
    public float DI_Denoiser_TargetNumSamples;

    public uint  II_NoTemporalDenoising;            // 1120
    public float II_Denoiser_TargetNumSamples;
    public float II_SecondaryVertexNormalOffset;
    public float II_SecondaryVertexRadianceClamping;

    public float FallbackReflection_Denoiser_TargetNumSamples; // 1136
    public float Reflection_InvFilterRadius;
    public float DI_InvFilterGaussianRadius;
    public uint  SSRC_ProbeFiltering;

    public uint  SSRC_NoImportanceSampling;         // 1152
    public uint  SSRC_NumUniformScreenProbes;
    public uint  SSRC_BaseUpdateRayWaves;
    public uint  SSRC_ResetCache;

    public uint  SSRC_MaxNumAdaptiveProbes;         // 1168
    public uint  SSRC_NoAdaptiveProbes;
    public uint  SSRC_TileJitterFrameSeed;
    public uint  SSRC_PreviousTileJitterFrameSeed;

    public float2 TAAJitterUV;                      // 1184 (always 0)
    public uint   HashGrids_MaxNumSamples;
    public uint   HashGrids_MaxNumTiles;

    public float3 HashGrids_Center;                 // 1200
    public float  HashGrids_InvCascadeRadius;

    public float HashGrids_CellSize;                // 1216
    public uint  HashGrids_NumBuckets;
    public uint  HashGrids_NumInterleavedEntriesPerBucket;
    public uint  HashGrids_TargetSampleCount;

    public uint   HashGrids_TileLifespan;           // 1232
    public uint   HashGrids_MaxNumEntriesSearchedPerBucket;
    public float2 PreviousTAAJitterUV;              //      (always 0)

    public float Reflection_MaxRoughness;           // 1248
    public float Reflection_FilterRadius;
    public float Reflection_InvFilterRadius2;
    public uint  FallbackReflection_NoTemporalDenoising;

    public int   DepthFilterRadius;                 // 1264
    public float Denoiser_Reflection_MaxSampleCount;
    public float Reflection_MaxSampleRoughness;
    public uint  UseReconstructedNormals;

    public float OriginalNormalWeight;              // 1280
    public uint  NoDirectDiffuseIllumination;
    public uint  NoIndirectDiffuseIllumination;
    public uint  NoReflection;

    public float SSRT_RayContinuationBackwardBiasFactor; // 1296
    public float ProbeNormalWeightFactor;
    public float SSRC_ProbeTemporalBlendFactor;
    public uint  II_EnvironmentOnly;

    public uint  Debug_VisualizeLightGridCascade;   // 1312
    public uint  Padding3;
    public uint  Padding4;
    public uint  Padding5;

    public int2  Debug_CursorPixelCoords;           // 1328
    public uint  Debug_SSRC_VisualizeProbeUpdateRays;
    public uint  Debug_SSRC_VisualizeProbes;

    public uint  SSRC_ProbeUpdateRaySampleSeed;     // 1344
    public uint  SSRC_FixedProbeUpdateRaySampleSeed;
    public uint  Padding6;
    public uint  Padding7;

    // ---- GI-only fields ----
    public float3 SkyRadiance;                      // 1360 constant sky radiance (sky_radiance)
    public uint   NumLights;                        //      GI light table size, sky slot included

    public uint  MaxNumRays;                        // 1376 ray queue capacity
    public uint  MaxNumProbeUpdateRays;
    public uint  MaxNumProbes;
    public uint  FrameParity;                       //      hash grid list parity (frame index & 1)

    public uint  HashGrids_MaxSamplesPerCellPerFrame; // 1392
    public uint  Padding8;
    public uint  Padding9;
    public uint  Padding10;
};
public typealias UniformBlock = GIUniformBlock;
