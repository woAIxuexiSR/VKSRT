#pragma once
// C++ mirror of src/passes/ssrc_gi/modules/gi_uniforms.slang: the per-frame GI constant block (std140).
// Slang uses the PascalCase field names of the AMD Capsaicin GI-1.0 shaders (noted after each
// C++ field), so the kernels read UB.Field; C++ uses camelCase. The two sides are matched by
// field order plus the sizeof / offsetof checks below, not by name.
//
// Layout rules:
//   1. Fields keep the relative order of the GI-1.0 uniform block; fields GI does not use are
//      left out.
//   2. Kept fields are repacked into 16-byte rows with no implicit std140 padding. A field
//      starts at the current offset only if that offset meets its std140 alignment (8 for
//      2-component vectors, 16 for 3/4-component vectors and arrays) and the field fits in
//      the row; otherwise the rest of the row is filled with explicit uint PaddingN.
//   3. GI-only fields are appended at the end, each group on whole rows.
//   4. Offsets checked below; GIUniformEcho cross-checks the GPU side at run time.
#include "gi_constants.h"
#include <glm/glm.hpp>
#include <cstddef>
#include <cstdint>
#include <type_traits>

// Camera description (UB.MainCamera). Already one 16-byte row per line, so plain glm members give the
// std140 offsets.
struct GICameraDescription
{
    glm::mat4  view;                                         //   0  View
    glm::mat4  projection;                                   //  64  Projection
    glm::mat4  projectionView;                               // 128  ProjectionView
    glm::mat4  reprojection;                                 // 192  Reprojection
    glm::vec3  position;       float     nearPlane;          // 256  Position, NearPlane
    glm::vec3  direction;      float     farPlane;           // 272  Direction, FarPlane
    glm::vec2  focal;          glm::vec2 fieldOfView;        // 288  Focal, FieldOfView
    glm::ivec2 filmDimensions; glm::vec2 invFilmDimensions;  // 304  FilmDimensions, InvFilmDimensions
    glm::vec3  right;          uint32_t  flags;              // 320  Right, Flags
    glm::vec3  up;             uint32_t  padding;            // 336  Up, Padding
    glm::vec2  filmTexelSize;  glm::vec2 hzbBaseTexelSize;   // 352  FilmTexelSize, HZBBaseTexelSize
    glm::ivec2 hzbDimensions;  glm::vec2 invHZBDimensions;   // 368  HZBDimensions, InvHZBDimensions
    glm::vec4  uvToHZBScaleOffset;                           // 384  UVToHZB_ScaleOffset
    glm::vec4  hzbToUVScaleOffset;                           // 400  HZBToUV_ScaleOffset
};
static_assert(sizeof(GICameraDescription) == 416, "CameraDescription must be 416 bytes (std140)");
static_assert(offsetof(GICameraDescription, view) == 0, "");
static_assert(offsetof(GICameraDescription, projection) == 64, "");
static_assert(offsetof(GICameraDescription, projectionView) == 128, "");
static_assert(offsetof(GICameraDescription, reprojection) == 192, "");
static_assert(offsetof(GICameraDescription, position) == 256, "");
static_assert(offsetof(GICameraDescription, direction) == 272, "");
static_assert(offsetof(GICameraDescription, focal) == 288, "");
static_assert(offsetof(GICameraDescription, filmDimensions) == 304, "");
static_assert(offsetof(GICameraDescription, right) == 320, "");
static_assert(offsetof(GICameraDescription, up) == 336, "");
static_assert(offsetof(GICameraDescription, filmTexelSize) == 352, "");
static_assert(offsetof(GICameraDescription, hzbDimensions) == 368, "");
static_assert(offsetof(GICameraDescription, uvToHZBScaleOffset) == 384, "");
static_assert(offsetof(GICameraDescription, hzbToUVScaleOffset) == 400, "");

struct GIUniformBlock
{
    // Cameras
    GICameraDescription mainCamera;                             //    0  MainCamera
    GICameraDescription previousMainCamera;                     //  416  PreviousMainCamera

    // Screen and dispatch
    int32_t    indirectThreadGroupSize;                         //  832  IndirectThreadGroupSize
    uint32_t   padding0;                                        //  836  Padding0
    uint32_t   padding1;                                        //  840  Padding1
    uint32_t   padding2;                                        //  844  Padding2

    glm::ivec2 screenDimensions;                                //  848  ScreenDimensions
    glm::ivec2 tileDimensions;                                  //  856  TileDimensions

    glm::vec2  invScreenDimensions;                             //  864  InvScreenDimensions
    glm::vec2  invTileDimensions;                               //  872  InvTileDimensions

    glm::ivec2 smallTileDimensions;                             //  880  SmallTileDimensions
    int32_t    frameIndex;                                      //  888  FrameIndex
    uint32_t   debugMode;                                       //  892  DebugMode

    float      opaqueThreshold;                                 //  896  OpaqueThreshold
    float      rtMaxTraceDistance;                              //  900  RT_MaxTraceDistance
    float      ssrtMaxTraceDistance;                            //  904  SSRT_MaxTraceDistance
    float      ssrtRelativeTexelThickness;                      //  908  SSRT_RelativeTexelThickness

    glm::vec3  debugLightPosition;                              //  912  Debug_LightPosition
    uint32_t   ssrtMaxNumIterations;                            //  924  SSRT_MaxNumIterations

    // Light grid
    glm::vec4  lightGridGridCascadeMin[LIGHT_GRID_MAX_NUM_CASCADES]; //  928  LightGrid_GridCascadeMin[4]
    glm::vec4  lightGridGridCascadeMax[LIGHT_GRID_MAX_NUM_CASCADES]; //  992  LightGrid_GridCascadeMax[4]

    float      lightGridGridSize;                               // 1056  LightGrid_GridSize
    uint32_t   lightGridGridResolution;                         // 1060  LightGrid_GridResolution
    uint32_t   lightGridGridResolution2;                        // 1064  LightGrid_GridResolution2
    uint32_t   lightGridGridResolution3;                        // 1068  LightGrid_GridResolution3

    uint32_t   lightGridNumGridCascades;                        // 1072  LightGrid_NumGridCascades
    float      lightGridMinLightContributionForInjection;       // 1076  LightGrid_MinLightContributionForInjection
    float      lightGridMinResampleWeightForDirectIllumiation;  // 1080  LightGrid_MinResampleWeightForDirectIllumiation (sic)
    uint32_t   lightGridMaxNumEntries;                          // 1084  LightGrid_MaxNumEntries

    // Direct and indirect illumination
    float      diOcclusionThresholdMinFactor;                   // 1088  DI_OcclusionThresholdMinFactor
    float      diOcclusionThresholdMaxFactor;                   // 1092  DI_OcclusionThresholdMaxFactor
    float      diFilterGaussianRadius;                          // 1096  DI_FilterGaussianRadius
    float      diInvFilterGaussianRadius2;                      // 1100  DI_InvFilterGaussianRadius2

    float      diDenoiserDepthThreshold;                        // 1104  DI_Denoiser_DepthThreshold
    uint32_t   diNoTemporalDenoising;                           // 1108  DI_NoTemporalDenoising
    uint32_t   diNoSpatialDenoising;                            // 1112  DI_NoSpatialDenoising
    float      diDenoiserTargetNumSamples;                      // 1116  DI_Denoiser_TargetNumSamples

    uint32_t   iiNoTemporalDenoising;                           // 1120  II_NoTemporalDenoising
    float      iiDenoiserTargetNumSamples;                      // 1124  II_Denoiser_TargetNumSamples
    float      iiSecondaryVertexNormalOffset;                   // 1128  II_SecondaryVertexNormalOffset
    float      iiSecondaryVertexRadianceClamping;               // 1132  II_SecondaryVertexRadianceClamping

    float      fallbackReflectionDenoiserTargetNumSamples;      // 1136  FallbackReflection_Denoiser_TargetNumSamples
    float      reflectionInvFilterRadius;                       // 1140  Reflection_InvFilterRadius
    float      diInvFilterGaussianRadius;                       // 1144  DI_InvFilterGaussianRadius
    uint32_t   ssrcProbeFiltering;                              // 1148  SSRC_ProbeFiltering

    // Screen probes
    uint32_t   ssrcNoImportanceSampling;                        // 1152  SSRC_NoImportanceSampling
    uint32_t   ssrcNumUniformScreenProbes;                      // 1156  SSRC_NumUniformScreenProbes
    uint32_t   ssrcBaseUpdateRayWaves;                          // 1160  SSRC_BaseUpdateRayWaves
    uint32_t   ssrcResetCache;                                  // 1164  SSRC_ResetCache

    uint32_t   ssrcMaxNumAdaptiveProbes;                        // 1168  SSRC_MaxNumAdaptiveProbes
    uint32_t   ssrcNoAdaptiveProbes;                            // 1172  SSRC_NoAdaptiveProbes
    uint32_t   ssrcTileJitterFrameSeed;                         // 1176  SSRC_TileJitterFrameSeed
    uint32_t   ssrcPreviousTileJitterFrameSeed;                 // 1180  SSRC_PreviousTileJitterFrameSeed

    // Hash grids (TAAJitterUV kept but always 0: GI does not jitter the camera)
    glm::vec2  taaJitterUV;                                     // 1184  TAAJitterUV
    uint32_t   hashGridsMaxNumSamples;                          // 1192  HashGrids_MaxNumSamples
    uint32_t   hashGridsMaxNumTiles;                            // 1196  HashGrids_MaxNumTiles

    glm::vec3  hashGridsCenter;                                 // 1200  HashGrids_Center
    float      hashGridsInvCascadeRadius;                       // 1212  HashGrids_InvCascadeRadius

    float      hashGridsCellSize;                               // 1216  HashGrids_CellSize
    uint32_t   hashGridsNumBuckets;                             // 1220  HashGrids_NumBuckets
    uint32_t   hashGridsNumInterleavedEntriesPerBucket;         // 1224  HashGrids_NumInterleavedEntriesPerBucket
    uint32_t   hashGridsTargetSampleCount;                      // 1228  HashGrids_TargetSampleCount

    uint32_t   hashGridsTileLifespan;                           // 1232  HashGrids_TileLifespan
    uint32_t   hashGridsMaxNumEntriesSearchedPerBucket;         // 1236  HashGrids_MaxNumEntriesSearchedPerBucket
    glm::vec2  previousTAAJitterUV;                             // 1240  PreviousTAAJitterUV (always 0)

    // Reflections
    float      reflectionMaxRoughness;                          // 1248  Reflection_MaxRoughness
    float      reflectionFilterRadius;                          // 1252  Reflection_FilterRadius
    float      reflectionInvFilterRadius2;                      // 1256  Reflection_InvFilterRadius2
    uint32_t   fallbackReflectionNoTemporalDenoising;           // 1260  FallbackReflection_NoTemporalDenoising

    // G-buffer, composition and misc
    int32_t    depthFilterRadius;                               // 1264  DepthFilterRadius
    float      denoiserReflectionMaxSampleCount;                // 1268  Denoiser_Reflection_MaxSampleCount
    float      reflectionMaxSampleRoughness;                    // 1272  Reflection_MaxSampleRoughness
    uint32_t   useReconstructedNormals;                         // 1276  UseReconstructedNormals

    float      originalNormalWeight;                            // 1280  OriginalNormalWeight
    uint32_t   noDirectDiffuseIllumination;                     // 1284  NoDirectDiffuseIllumination
    uint32_t   noIndirectDiffuseIllumination;                   // 1288  NoIndirectDiffuseIllumination
    uint32_t   noReflection;                                    // 1292  NoReflection

    float      ssrtRayContinuationBackwardBiasFactor;           // 1296  SSRT_RayContinuationBackwardBiasFactor
    float      probeNormalWeightFactor;                         // 1300  ProbeNormalWeightFactor
    float      ssrcProbeTemporalBlendFactor;                    // 1304  SSRC_ProbeTemporalBlendFactor
    uint32_t   iiEnvironmentOnly;                               // 1308  II_EnvironmentOnly

    // Debug
    uint32_t   debugVisualizeLightGridCascade;                  // 1312  Debug_VisualizeLightGridCascade
    uint32_t   padding3;                                        // 1316  Padding3
    uint32_t   padding4;                                        // 1320  Padding4
    uint32_t   padding5;                                        // 1324  Padding5

    glm::ivec2 debugCursorPixelCoords;                          // 1328  Debug_CursorPixelCoords
    uint32_t   debugSsrcVisualizeProbeUpdateRays;               // 1336  Debug_SSRC_VisualizeProbeUpdateRays
    uint32_t   debugSsrcVisualizeProbes;                        // 1340  Debug_SSRC_VisualizeProbes

    uint32_t   ssrcProbeUpdateRaySampleSeed;                    // 1344  SSRC_ProbeUpdateRaySampleSeed
    uint32_t   ssrcFixedProbeUpdateRaySampleSeed;               // 1348  SSRC_FixedProbeUpdateRaySampleSeed
    uint32_t   padding6;                                        // 1352  Padding6
    uint32_t   padding7;                                        // 1356  Padding7

    // ---- GI-only fields (rule 3) ----
    glm::vec3  skyRadiance;                                     // 1360  SkyRadiance (sky_radiance)
    uint32_t   numLights;                                       // 1372  NumLights (GI light table size, sky slot included)

    uint32_t   maxNumRays;                                      // 1376  MaxNumRays = max(max_num_rays, W*H)
    uint32_t   maxNumProbeUpdateRays;                           // 1380  MaxNumProbeUpdateRays
    uint32_t   maxNumProbes;                                    // 1384  MaxNumProbes
    uint32_t   frameParity;                                     // 1388  FrameParity: hash grid list parity (Stage 2 frames & 1)

    uint32_t   hashGridsMaxSamplesPerCellPerFrame;              // 1392  HashGrids_MaxSamplesPerCellPerFrame
    uint32_t   padding8;                                        // 1396  Padding8
    uint32_t   padding9;                                        // 1400  Padding9
    uint32_t   padding10;                                       // 1404  Padding10
};

// Rule 4 offsets.
static_assert(sizeof(GIUniformBlock) % 16 == 0, "GIUniformBlock must be whole 16-byte rows");
static_assert(sizeof(GIUniformBlock) == 1408, "GIUniformBlock size changed: update gi_uniforms.slang too");
static_assert(offsetof(GIUniformBlock, mainCamera) == 0, "");
static_assert(offsetof(GIUniformBlock, previousMainCamera) == 416, "");
static_assert(offsetof(GIUniformBlock, indirectThreadGroupSize) == 832, "first scalar after the cameras");
static_assert(offsetof(GIUniformBlock, lightGridGridCascadeMin) % 16 == 0, "float4 arrays start a row");
static_assert(offsetof(GIUniformBlock, skyRadiance) % 16 == 0, "appended rows start on a row");

// Rule 2 alignment: float3 / float4 arrays on a row start, 2-component vectors on 8 bytes.
static_assert(offsetof(GIUniformBlock, lightGridGridCascadeMax) % 16 == 0, "");
static_assert(offsetof(GIUniformBlock, debugLightPosition) % 16 == 0, "");
static_assert(offsetof(GIUniformBlock, hashGridsCenter) % 16 == 0, "");
static_assert(offsetof(GIUniformBlock, screenDimensions) % 8 == 0, "");
static_assert(offsetof(GIUniformBlock, tileDimensions) % 8 == 0, "");
static_assert(offsetof(GIUniformBlock, invScreenDimensions) % 8 == 0, "");
static_assert(offsetof(GIUniformBlock, invTileDimensions) % 8 == 0, "");
static_assert(offsetof(GIUniformBlock, smallTileDimensions) % 8 == 0, "");
static_assert(offsetof(GIUniformBlock, taaJitterUV) % 8 == 0, "");
static_assert(offsetof(GIUniformBlock, previousTAAJitterUV) % 8 == 0, "");
static_assert(offsetof(GIUniformBlock, debugCursorPixelCoords) % 8 == 0, "");

// Absolute offsets of the fields GIUniformEcho reads back, and of the appended rows.
static_assert(offsetof(GIUniformBlock, lightGridGridCascadeMin) == 928, "");
static_assert(offsetof(GIUniformBlock, lightGridGridSize) == 1056, "");
static_assert(offsetof(GIUniformBlock, hashGridsCellSize) == 1216, "");
static_assert(offsetof(GIUniformBlock, ssrcFixedProbeUpdateRaySampleSeed) == 1348, "");
static_assert(offsetof(GIUniformBlock, skyRadiance) == 1360, "");
static_assert(offsetof(GIUniformBlock, numLights) == 1372, "SkyRadiance and NumLights share a row");
static_assert(offsetof(GIUniformBlock, maxNumRays) == 1376, "");
static_assert(offsetof(GIUniformBlock, frameParity) == 1388, "");
static_assert(offsetof(GIUniformBlock, hashGridsMaxSamplesPerCellPerFrame) == 1392, "");

static_assert(std::is_standard_layout<GIUniformBlock>::value, "offsetof needs standard layout");
static_assert(std::is_trivially_copyable<GIUniformBlock>::value, "GIUniformBlock is memcpy'd into the UBO");
