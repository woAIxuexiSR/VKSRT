// Unified GI descriptor set (set 0), shared by every GI compute kernel.
//
// Usage: a GI kernel file writes `import gi_bindings;` and then uses UB and the g_* globals
// directly. This module re-exports gi_uniforms (UniformBlock / CameraDescription) and gi_shared
// (GI structs, GI_COUNTER_* / GI_INDIRECT_SLOT_* constants). Macros are not exported through
// import: a kernel that needs GI_BINDING_* or other gi_constants.h macros #includes it itself.
// This file is import-only (src/passes/ssrc_gi/modules/); CMake makes it a dependency of every
// ssrc_gi multi-entry shader and never compiles it on its own.
//
// Rules:
//   - Every binding slot comes from a GI_BINDING_* macro in gi_constants.h. The C++ side
//     (gi_bindings.h) builds the layout from the same macros and static_asserts that the table
//     is dense, so slot numbers cannot drift. Slots a kernel does not use stay in the layout.
//   - One declaration per binding. The GI segment has exactly kGiBindingsSlangCount
//     declarations; adding one means: new GI_BINDING_* macro + kGiBindingsSlangCount bump in
//     gi_constants.h, new row in GI_BINDING_TABLE (gi_bindings.h), new line here.
//   - Globals use g_* names in the style of the AMD Capsaicin GI-1.0 shaders the algorithm is
//     based on.
//   - [prev] views (g_History*, g_RWPrevious*) have their own bindings; which physical copy they
//     see is decided by the descriptor set parity on the C++ side.
//   - Every RWTexture2D states its format with [[vk::image_format]]. The VkFormat of the bound
//     image must match (rgba32f = R32G32B32A32_SFLOAT, rgba16f = R16G16B16A16_SFLOAT,
//     r32f = R32_SFLOAT, rgba8 = R8G8B8A8_UNORM, r32ui = R32_UINT, rg16f = R16G16_SFLOAT,
//     rg8 = R8G8_UNORM, r16ui = R16_UINT); the format column of GI_BINDING_TABLE mirrors this.
//     rg16f / rg8 / r16ui need shaderStorageImageExtendedFormats.
//   - Textures and samplers are separate descriptors (SAMPLED_IMAGE + SAMPLER).
//
// Notes on the declarations:
//   - gCounters / gIndirectArgs hold every counter and every indirect dispatch command; index
//     them with GI_COUNTER_* / GI_INDIRECT_SLOT_*.
//   - Near HZB: each mip k has its own storage image g_RWNearHZBMip<k>Texture (bindings past
//     the real mip count point at the last mip), so no rebinding per mip is needed;
//     g_NearHZBTexture views the whole chain for SampleLevel.
//   - Both copies of the hash grid active tile list and of the ray-to-trace list are bound at
//     once (suffix _0 / _1): the active tile list is selected by UB.FrameParity, the ray list
//     by the compaction parity in push constants.
//   - G_material is RG8 (R = roughness, G = metallic), so its views are float2.
//   - g_RWRayToTraceOriginBuffer holds 3 floats per ray (a float3 element would have a std430
//     stride of 16 bytes).
//   - g_LightDataBuffer holds one GILightData per light.
//   - g_Debug_VisualizeRay{Vertex,Color}Buffer are float4 (w unused).
//   - g_RWShadingLUTTexture is the storage view of the image g_ShadingLUTTexture samples.
//   - Scene segment (VKSRT RayTracingModel, getDescriptorBindings(COMPUTE, true) order): the TLAS
//     is g_HWRT_AccelerationStructure; the other 8 use VKSRT layouts (see wf_extend.slang) under
//     g_Scene* names.
module gi_bindings;

#include "gi_constants.h"

__exported import gi_uniforms;
__exported import gi_shared;
import material;           // Material, LightTriangle (scene segment)
import wavefront_structs;  // MeshInfo (scene segment)

// ---------------------------------------------------------------------------------------------
// Core
// ---------------------------------------------------------------------------------------------
[[vk::binding(GI_BINDING_UNIFORMS)]]                public ConstantBuffer<UniformBlock> UB;
[[vk::binding(GI_BINDING_COUNTERS)]]                public RWStructuredBuffer<uint> gCounters;      // [GI_COUNTER_COUNT]
[[vk::binding(GI_BINDING_INDIRECT_ARGS)]]           public RWStructuredBuffer<GIDispatchIndirectCommand> gIndirectArgs; // [GI_INDIRECT_SLOT_COUNT]
[[vk::binding(GI_BINDING_LINEAR_CLAMP_SAMPLER)]]    public SamplerState g_LinearClampSampler;
[[vk::binding(GI_BINDING_POINT_CLAMP_SAMPLER)]]     public SamplerState g_PointClampSampler;

// ---------------------------------------------------------------------------------------------
// G-buffer and screen-level textures
// ---------------------------------------------------------------------------------------------
[[vk::binding(GI_BINDING_G_WORLD_POSITION)]]              [[vk::image_format("rgba32f")]] public RWTexture2D<float4> g_RW_GWorldPositionTexture;
[[vk::binding(GI_BINDING_G_WORLD_POSITION_SAMPLED)]]                                      public Texture2D<float4>   g_GWorldPositionTexture;
[[vk::binding(GI_BINDING_G_DEPTH)]]                       [[vk::image_format("rg16f")]]   public RWTexture2D<float2> g_RW_GDepthTexture;
[[vk::binding(GI_BINDING_G_DEPTH_SAMPLED)]]                                               public Texture2D<float2>   g_GDepthTexture;
[[vk::binding(GI_BINDING_G_FILTERED_DEPTH)]]              [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RW_GFilteredDepthTexture;
[[vk::binding(GI_BINDING_G_FILTERED_DEPTH_SAMPLED)]]                                      public Texture2D<float>    g_GFilteredDepthTexture;
[[vk::binding(GI_BINDING_G_FILTERED_DEPTH_PREV_SAMPLED)]]                                 public Texture2D<float>    g_HistoryFilteredDepthTexture;
[[vk::binding(GI_BINDING_G_ZDEPTH)]]                      [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RW_GZDepthTexture;
[[vk::binding(GI_BINDING_G_ZDEPTH_SAMPLED)]]                                              public Texture2D<float>    g_GZDepthTexture;
[[vk::binding(GI_BINDING_G_ZDEPTH_PREV_SAMPLED)]]                                         public Texture2D<float>    g_HistoryZDepthTexture;
[[vk::binding(GI_BINDING_G_ALBEDO_ALPHA)]]                [[vk::image_format("rgba8")]]   public RWTexture2D<float4> g_RW_GColorTexture;
[[vk::binding(GI_BINDING_G_ALBEDO_ALPHA_SAMPLED)]]                                        public Texture2D<float4>   g_GColorTexture;
[[vk::binding(GI_BINDING_G_MATERIAL)]]                    [[vk::image_format("rg8")]]     public RWTexture2D<float2> g_RW_GMaterialTexture;
[[vk::binding(GI_BINDING_G_MATERIAL_SAMPLED)]]                                            public Texture2D<float2>   g_GMaterialTexture;
[[vk::binding(GI_BINDING_G_NORMAL)]]                      [[vk::image_format("rgba8")]]   public RWTexture2D<float4> g_RW_GNormalTexture;
[[vk::binding(GI_BINDING_G_NORMAL_SAMPLED)]]                                              public Texture2D<float4>   g_GNormalTexture;
[[vk::binding(GI_BINDING_G_NORMAL_PREV_SAMPLED)]]                                         public Texture2D<float4>   g_HistoryNormalTexture;
[[vk::binding(GI_BINDING_G_EMISSION_ALPHA)]]              [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RW_GEmissionAlphaTexture;
[[vk::binding(GI_BINDING_G_EMISSION_ALPHA_SAMPLED)]]                                      public Texture2D<float4>   g_GEmissionAlphaTexture;

// Near HZB: whole chain for sampling, plus one single-mip storage image per level.
[[vk::binding(GI_BINDING_NEAR_HZB_SAMPLED)]]                                              public Texture2D<float>    g_NearHZBTexture;
[[vk::binding(GI_BINDING_NEAR_HZB_MIP_0)]]                [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RWNearHZBMip0Texture;
[[vk::binding(GI_BINDING_NEAR_HZB_MIP_1)]]                [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RWNearHZBMip1Texture;
[[vk::binding(GI_BINDING_NEAR_HZB_MIP_2)]]                [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RWNearHZBMip2Texture;
[[vk::binding(GI_BINDING_NEAR_HZB_MIP_3)]]                [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RWNearHZBMip3Texture;
[[vk::binding(GI_BINDING_NEAR_HZB_MIP_4)]]                [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RWNearHZBMip4Texture;
[[vk::binding(GI_BINDING_NEAR_HZB_MIP_5)]]                [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RWNearHZBMip5Texture;
[[vk::binding(GI_BINDING_NEAR_HZB_MIP_6)]]                [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RWNearHZBMip6Texture;
[[vk::binding(GI_BINDING_NEAR_HZB_MIP_7)]]                [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RWNearHZBMip7Texture;
[[vk::binding(GI_BINDING_NEAR_HZB_MIP_8)]]                [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RWNearHZBMip8Texture;
[[vk::binding(GI_BINDING_NEAR_HZB_MIP_9)]]                [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RWNearHZBMip9Texture;
[[vk::binding(GI_BINDING_NEAR_HZB_MIP_10)]]               [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RWNearHZBMip10Texture;
[[vk::binding(GI_BINDING_NEAR_HZB_MIP_11)]]               [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RWNearHZBMip11Texture;
[[vk::binding(GI_BINDING_NEAR_HZB_MIP_12)]]               [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RWNearHZBMip12Texture;

[[vk::binding(GI_BINDING_DEBUG)]]                         [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RW_DebugTexture;
[[vk::binding(GI_BINDING_DEBUG_SAMPLED)]]                                                 public Texture2D<float4>   g_DebugTexture;

// ---------------------------------------------------------------------------------------------
// Lighting textures
// ---------------------------------------------------------------------------------------------
[[vk::binding(GI_BINDING_DIRECT_ILLUMINATION)]]                [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RW_DirectIllumination;
[[vk::binding(GI_BINDING_DIRECT_ILLUMINATION_SAMPLED)]]                                        public Texture2D<float4>   g_DirectIllumination;
[[vk::binding(GI_BINDING_DIRECT_ILLUMINATION_PREV_SAMPLED)]]                                   public Texture2D<float4>   g_HistoryDirectIllumination;
[[vk::binding(GI_BINDING_FILTERED_DIRECT_ILLUMINATION)]]       [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RW_FilteredDirectIllumination;
[[vk::binding(GI_BINDING_FILTERED_DIRECT_ILLUMINATION_SAMPLED)]]                               public Texture2D<float4>   g_FilteredDirectIllumination;
[[vk::binding(GI_BINDING_INDIRECT_ILLUMINATION)]]              [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RW_IndirectIllumination;
[[vk::binding(GI_BINDING_INDIRECT_ILLUMINATION_SAMPLED)]]                                      public Texture2D<float4>   g_IndirectIllumination;
[[vk::binding(GI_BINDING_INDIRECT_ILLUMINATION_PREV_SAMPLED)]]                                 public Texture2D<float4>   g_HistoryIndirectIllumination;
[[vk::binding(GI_BINDING_FILTERED_INDIRECT_ILLUMINATION)]]     [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RW_FilteredIndirectIllumination;
[[vk::binding(GI_BINDING_FILTERED_INDIRECT_ILLUMINATION_SAMPLED)]]                             public Texture2D<float4>   g_FilteredIndirectIllumination;
[[vk::binding(GI_BINDING_RADIANCE)]]                           [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RW_Radiance;
[[vk::binding(GI_BINDING_RADIANCE_SAMPLED)]]                                                   public Texture2D<float4>   g_Radiance;
[[vk::binding(GI_BINDING_RADIANCE_PREV_SAMPLED)]]                                              public Texture2D<float4>   g_HistoryRadiance; // same image as g_Radiance (single copy)
[[vk::binding(GI_BINDING_HISTORY_DIFFUSE_RADIANCE_WITHOUT_EMISSION)]] [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RW_HistoryDiffuseRadianceWithoutEmission;
[[vk::binding(GI_BINDING_HISTORY_DIFFUSE_RADIANCE_WITHOUT_EMISSION_SAMPLED)]]                  public Texture2D<float4>   g_HistoryDiffuseRadianceWithoutEmission;
[[vk::binding(GI_BINDING_REFLECTION)]]                         [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RWReflectionTexture;
[[vk::binding(GI_BINDING_REFLECTION_PREV_SAMPLED)]]                                            public Texture2D<float4>   g_HistoryReflectionTexture;
[[vk::binding(GI_BINDING_FILTERED_REFLECTION)]]                [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RWFilteredReflectionTexture;
[[vk::binding(GI_BINDING_REFLECTION_DIRECTION)]]               [[vk::image_format("r32ui")]]   public RWTexture2D<uint>   g_RWReflectionDirectionTexture;
[[vk::binding(GI_BINDING_REFLECTION_STD_RAY_DEPTH)]]           [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RWReflectionSTDRayDepthTexture;
[[vk::binding(GI_BINDING_FILTERED_REFLECTION_STD_RAY_DEPTH)]]  [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RWFilteredReflectionSTDRayDepthTexture;
[[vk::binding(GI_BINDING_FALLBACK_REFLECTION)]]                [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RWFallbackReflectionTexture;
[[vk::binding(GI_BINDING_FALLBACK_REFLECTION_PREV_SAMPLED)]]                                   public Texture2D<float4>   g_HistoryFallbackReflectionTexture;
[[vk::binding(GI_BINDING_SHADING_LUT_SAMPLED)]]                                                public Texture2D<float2>   g_ShadingLUTTexture; // RG16F, 32x32

// ---------------------------------------------------------------------------------------------
// Probe textures
// ---------------------------------------------------------------------------------------------
[[vk::binding(GI_BINDING_PROBE_SCREEN_COORDS)]]           [[vk::image_format("r32ui")]]   public RWTexture2D<uint>   g_RWProbeScreenCoordsTexture;
[[vk::binding(GI_BINDING_PROBE_SCREEN_COORDS_PREV)]]      [[vk::image_format("r32ui")]]   public RWTexture2D<uint>   g_RWPreviousProbeScreenCoordsTexture;
[[vk::binding(GI_BINDING_PROBE_LINEAR_DEPTH)]]            [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RWProbeLinearDepthTexture;
[[vk::binding(GI_BINDING_PROBE_LINEAR_DEPTH_PREV)]]       [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RWPreviousProbeLinearDepthTexture;
[[vk::binding(GI_BINDING_PROBE_WORLD_POSITION)]]          [[vk::image_format("rgba32f")]] public RWTexture2D<float4> g_RWProbeWorldPositionTexture;
[[vk::binding(GI_BINDING_PROBE_WORLD_POSITION_PREV)]]     [[vk::image_format("rgba32f")]] public RWTexture2D<float4> g_RWPreviousProbeWorldPositionTexture;
[[vk::binding(GI_BINDING_PROBE_NORMAL)]]                  [[vk::image_format("r32ui")]]   public RWTexture2D<uint>   g_RWProbeNormalTexture;
[[vk::binding(GI_BINDING_PROBE_NORMAL_PREV)]]             [[vk::image_format("r32ui")]]   public RWTexture2D<uint>   g_RWPreviousProbeNormalTexture;
[[vk::binding(GI_BINDING_PROBE_COLOR)]]                   [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RWProbeColorTexture;
[[vk::binding(GI_BINDING_PROBE_COLOR_PREV)]]              [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RWPreviousProbeColorTexture;
[[vk::binding(GI_BINDING_PROBE_SAMPLE_COLOR)]]            [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RWProbeSampleColorTexture;
[[vk::binding(GI_BINDING_PROBE_SAMPLE_COLOR_SAMPLED)]]                                    public Texture2D<float4>   g_ProbeSampleColorTexture;
[[vk::binding(GI_BINDING_PROBE_SH_COEFFICIENTS_R)]]       [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RWProbeSHCoefficientsRTexture;
[[vk::binding(GI_BINDING_PROBE_SH_COEFFICIENTS_G)]]       [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RWProbeSHCoefficientsGTexture;
[[vk::binding(GI_BINDING_PROBE_SH_COEFFICIENTS_B)]]       [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RWProbeSHCoefficientsBTexture;
[[vk::binding(GI_BINDING_PROBE_IRRADIANCE)]]              [[vk::image_format("rgba16f")]] public RWTexture2D<float4> g_RWProbeIrradianceTexture;
[[vk::binding(GI_BINDING_PROBE_HISTORY_TRUST)]]           [[vk::image_format("r32f")]]    public RWTexture2D<float>  g_RWProbeHistoryTrustTexture;
// Image atomics (InterlockedAdd) need R32_UINT; keep this resource R32_UINT.
[[vk::binding(GI_BINDING_TILE_ADAPTIVE_PROBE_COUNT)]]     [[vk::image_format("r32ui")]]   public RWTexture2D<uint>   g_RWTileAdaptiveProbeCountTexture;
[[vk::binding(GI_BINDING_TILE_ADAPTIVE_PROBE_COUNT_PREV)]] [[vk::image_format("r32ui")]]  public RWTexture2D<uint>   g_RWPreviousTileAdaptiveProbeCountTexture;
[[vk::binding(GI_BINDING_TILE_ADAPTIVE_PROBE_INDEX)]]     [[vk::image_format("r16ui")]]   public RWTexture2D<uint>   g_RWTileAdaptiveProbeIndexTexture;
[[vk::binding(GI_BINDING_TILE_ADAPTIVE_PROBE_INDEX_PREV)]] [[vk::image_format("r16ui")]]  public RWTexture2D<uint>   g_RWPreviousTileAdaptiveProbeIndexTexture;

// ---------------------------------------------------------------------------------------------
// Light grid and lights
// ---------------------------------------------------------------------------------------------
[[vk::binding(GI_BINDING_GRID_LIGHT_COUNT)]]              public RWStructuredBuffer<uint>  g_LightGrid_GridLightCountBuffer;
[[vk::binding(GI_BINDING_GRID_LIGHT_LIST_OFFSET)]]        public RWStructuredBuffer<uint>  g_LightGrid_GridLightListOffsetBuffer;
[[vk::binding(GI_BINDING_GRID_LIGHT_LIST)]]               public RWStructuredBuffer<uint>  g_LightGrid_GridLightListBuffer;
[[vk::binding(GI_BINDING_GRID_RESERVOIR_WEIGHT)]]         public RWStructuredBuffer<float> g_LightGrid_GridReservoirWeightBuffer;
// GI_Light_Buffer: index 0 = constant sky, 1..N = emissive triangles. Uploaded by the CPU.
[[vk::binding(GI_BINDING_LIGHT_DATA)]]                    public StructuredBuffer<GILightData> g_LightDataBuffer;
// Packed light headers, written by UpdateLightHeaders.
[[vk::binding(GI_BINDING_LIGHT_HEADERS)]]                 public RWStructuredBuffer<uint2> g_LightBuffer;

// ---------------------------------------------------------------------------------------------
// Hash grids
// ---------------------------------------------------------------------------------------------
[[vk::binding(GI_BINDING_HASH_FREE_TILE_LIST)]]           public RWStructuredBuffer<int>  g_HashGrids_FreeTileListBuffer;
[[vk::binding(GI_BINDING_HASH_TILE_TIMESTAMP)]]           public RWStructuredBuffer<uint> g_HashGrids_TileTimestampBuffer;
[[vk::binding(GI_BINDING_HASH_TILE_BUCKET_HASH)]]         public RWStructuredBuffer<uint> g_HashGrids_TileBucketHashBuffer;
[[vk::binding(GI_BINDING_HASH_UPDATE_TILE_LIST)]]         public RWStructuredBuffer<uint> g_HashGrids_UpdateTileListBuffer;
[[vk::binding(GI_BINDING_HASH_BUCKET_HASH)]]              public RWStructuredBuffer<uint> g_HashGrids_BucketHashBuffer;
[[vk::binding(GI_BINDING_HASH_BUCKET_TILE_INDEX)]]        public RWStructuredBuffer<uint> g_HashGrids_BucketTileIndexBuffer;
[[vk::binding(GI_BINDING_HASH_CELL_VALUE)]]               public RWStructuredBuffer<uint> g_HashGrids_CellValueBuffer;        // 2 per cell
[[vk::binding(GI_BINDING_HASH_UPDATE_CELL_VALUE_X)]]      public RWStructuredBuffer<uint> g_HashGrids_UpdateCellValueXBuffer; // 4 per mip0 cell
// Selected by UB.FrameParity: [FrameParity] = this frame, [1 - FrameParity] = previous frame.
[[vk::binding(GI_BINDING_HASH_ACTIVE_TILE_LIST_0)]]       public RWStructuredBuffer<uint> g_HashGrids_ActiveTileListBuffer_0;
[[vk::binding(GI_BINDING_HASH_ACTIVE_TILE_LIST_1)]]       public RWStructuredBuffer<uint> g_HashGrids_ActiveTileListBuffer_1;

// ---------------------------------------------------------------------------------------------
// Probe update rays
// ---------------------------------------------------------------------------------------------
[[vk::binding(GI_BINDING_PROBE_UPDATE_RAY_COUNTS)]]       public RWStructuredBuffer<uint>  g_RWProbeUpdateRayCountsBuffer;
[[vk::binding(GI_BINDING_PROBE_UPDATE_RAY_OFFSETS)]]      public RWStructuredBuffer<uint>  g_RWProbeUpdateRayOffsetsBuffer;
[[vk::binding(GI_BINDING_SCAN_PARTIAL_SUMS)]]             public RWStructuredBuffer<uint>  g_RWScanPartialSumsBuffer; // reserved; GIScanSum uses groupshared
[[vk::binding(GI_BINDING_PROBE_UPDATE_RAY_PROBE)]]        public RWStructuredBuffer<uint>  g_RWProbeUpdateRayProbeBuffer;
[[vk::binding(GI_BINDING_PROBE_UPDATE_RAY_DIRECTION)]]    public RWStructuredBuffer<uint>  g_RWProbeUpdateRayDirectionBuffer;
[[vk::binding(GI_BINDING_PROBE_UPDATE_RAY_DEPTH)]]        public RWStructuredBuffer<float> g_RWProbeUpdateRayDepthBuffer;
[[vk::binding(GI_BINDING_PROBE_UPDATE_RAY_HIT_SHADE_LIST)]] public RWStructuredBuffer<uint> g_RWProbeUpdateRayHitShadeListBuffer;
[[vk::binding(GI_BINDING_PROBE_UPDATE_RAY_RESOLVE_BUCKET_AND_CELL_OFFSET)]] public RWStructuredBuffer<uint> g_RWProbeUpdateRayResolveBucketAndCellOffsetBuffer;
[[vk::binding(GI_BINDING_PROBE_UPDATE_RAY_RESULT)]]       public RWStructuredBuffer<uint2> g_RWProbeUpdateRayResultBuffer;

// ---------------------------------------------------------------------------------------------
// Generic ray queue (SoA)
// ---------------------------------------------------------------------------------------------
// Selected by the compaction parity p from push constants (counter GI_COUNTER_RAY_TO_TRACE_COUNT_0 + p).
[[vk::binding(GI_BINDING_RAY_TO_TRACE_LIST_0)]]           public RWStructuredBuffer<uint>  g_RWRayToTraceListBuffer_0;
[[vk::binding(GI_BINDING_RAY_TO_TRACE_LIST_1)]]           public RWStructuredBuffer<uint>  g_RWRayToTraceListBuffer_1;
[[vk::binding(GI_BINDING_RAY_TO_TRACE_DIRECTION)]]        public RWStructuredBuffer<uint>  g_RWRayToTraceDirectionBuffer;
[[vk::binding(GI_BINDING_RAY_TO_TRACE_ORIGIN)]]           public RWStructuredBuffer<float> g_RWRayToTraceOriginBuffer; // 3 floats per ray
[[vk::binding(GI_BINDING_RAY_TO_TRACE_UV_POSITION)]]      public RWStructuredBuffer<uint>  g_RWRayToTraceUVPositionBuffer;
[[vk::binding(GI_BINDING_RAY_TO_TRACE_FLAGS)]]            public RWStructuredBuffer<uint>  g_RWRayToTraceFlagsBuffer;
[[vk::binding(GI_BINDING_RAY_TO_TRACE_RESULT)]]           public RWStructuredBuffer<uint2> g_RWRayToTraceResultBuffer;

// ---------------------------------------------------------------------------------------------
// Direct illumination rays
// ---------------------------------------------------------------------------------------------
[[vk::binding(GI_BINDING_DI_RAY_OCCLUSION_THRESHOLD)]]    public RWStructuredBuffer<float> g_RWDirectIlluminationRayOcclusionThresholdBuffer;
[[vk::binding(GI_BINDING_DI_RAY_CONTRIBUTION)]]           public RWStructuredBuffer<uint2> g_RWDirectIlluminationRayContributionBuffer;
[[vk::binding(GI_BINDING_DI_RAY_PROBE_UPDATE_RAY_INDEX)]] public RWStructuredBuffer<uint>  g_RWDirectIlluminationRayProbeUpdateRayIndexBuffer;

// ---------------------------------------------------------------------------------------------
// Blue noise tables (gi_bluenoise_tables.h; int, as in the C++ tables and the sampler arithmetic)
// ---------------------------------------------------------------------------------------------
[[vk::binding(GI_BINDING_BLUENOISE_SOBOL)]]               public StructuredBuffer<int> g_SobolBuffer;
[[vk::binding(GI_BINDING_BLUENOISE_RANKING_TILE)]]        public StructuredBuffer<int> g_RankingTileBuffer;
[[vk::binding(GI_BINDING_BLUENOISE_SCRAMBLING_TILE)]]     public StructuredBuffer<int> g_ScramblingTileBuffer;

// ---------------------------------------------------------------------------------------------
// Debug buffers (1-element placeholders in Release builds)
// ---------------------------------------------------------------------------------------------
[[vk::binding(GI_BINDING_DEBUG_DI_PIXEL_RAY_INDEX)]]      public RWStructuredBuffer<uint>   g_Debug_DirectIlluminationPixelRayIndexBuffer;
[[vk::binding(GI_BINDING_DEBUG_SSRC_PROBE_INDEX)]]        public RWStructuredBuffer<int2>   g_Debug_SSRC_ProbeIndexBuffer;
[[vk::binding(GI_BINDING_DEBUG_VISUALIZE_RAY_VERTEX)]]    public RWStructuredBuffer<float4> g_Debug_VisualizeRayVertexBuffer; // xyz, w unused
[[vk::binding(GI_BINDING_DEBUG_VISUALIZE_RAY_COLOR)]]     public RWStructuredBuffer<float4> g_Debug_VisualizeRayColorBuffer;  // rgb, w unused
[[vk::binding(GI_BINDING_DEBUG_VISUALIZE_RAY_RAY_INDEX)]] public RWStructuredBuffer<uint>   g_Debug_VisualizeRayRayIndexBuffer;

// ---------------------------------------------------------------------------------------------
// GPU self-tests (gi_debug.slang GISelfTest* / GIUniformEcho; read back by gi_selftest.cpp)
// ---------------------------------------------------------------------------------------------
[[vk::binding(GI_BINDING_SELF_TEST)]]                     public RWStructuredBuffer<uint>   g_SelfTestBuffer; // [GI_SELFTEST_BUFFER_UINTS]

// ---------------------------------------------------------------------------------------------
// VKSRT shared GBuffer (src/scene/gbuffer.h): the GBuffer's own RGBA32F images, written
// by GBufferPrimaryRays for bilateral / taa. Same contents as path_tracing.slang writes:
// (xyz, 1) on a hit, 0 on a miss. Their extent is the GBuffer's, which may differ from the GI
// extent; writers check GetDimensions.
// ---------------------------------------------------------------------------------------------
[[vk::binding(GI_BINDING_SHARED_GBUFFER_POSITION)]]       [[vk::image_format("rgba32f")]] public RWTexture2D<float4> g_RWSharedGBufferPositionTexture;
[[vk::binding(GI_BINDING_SHARED_GBUFFER_NORMAL)]]         [[vk::image_format("rgba32f")]] public RWTexture2D<float4> g_RWSharedGBufferNormalTexture;
[[vk::binding(GI_BINDING_SHARED_GBUFFER_ALBEDO)]]         [[vk::image_format("rgba32f")]] public RWTexture2D<float4> g_RWSharedGBufferAlbedoTexture;

// ---------------------------------------------------------------------------------------------
// Storage view of shading_LUT: written once at init by GenerateShadingLUT (gi_brdf_lut.slang);
// every other kernel reads the sampled view g_ShadingLUTTexture. Appended after the shared
// GBuffer so the earlier slots keep their numbers.
// ---------------------------------------------------------------------------------------------
[[vk::binding(GI_BINDING_SHADING_LUT)]]                   [[vk::image_format("rg16f")]]   public RWTexture2D<float2> g_RWShadingLUTTexture;

// ---------------------------------------------------------------------------------------------
// Stability monitor: GIMeanLuminance (gi_debug.slang) writes one float per
// 16 x 16 tile, the sum of rgbAverage(radiance.rgb) over the tile's on-film pixels, at index
// tile.y * ceil(W / 16) + tile.x. Read back by GIStabilityMonitor. Appended after the shading LUT
// so the earlier slots keep their numbers.
// ---------------------------------------------------------------------------------------------
[[vk::binding(GI_BINDING_MEAN_LUMINANCE_PARTIAL_SUMS)]]   public RWStructuredBuffer<float>  g_RWMeanLuminancePartialSumsBuffer; // [ceil(W/16) * ceil(H/16)]

// ---------------------------------------------------------------------------------------------
// Scene segment, starting at GI_BINDING_SCENE_BASE == GI_BINDING_GI_COUNT. Same order and types
// as RayTracingModel::getDescriptorBindings(VK_SHADER_STAGE_COMPUTE_BIT, true).
// ---------------------------------------------------------------------------------------------
[[vk::binding(GI_BINDING_SCENE_TLAS)]]                    public RaytracingAccelerationStructure g_HWRT_AccelerationStructure;
[[vk::binding(GI_BINDING_SCENE_VERTICES)]]                public StructuredBuffer<float>         g_SceneVertexBuffer;            // 3 floats per vertex, object space
[[vk::binding(GI_BINDING_SCENE_INDICES)]]                 public StructuredBuffer<uint>          g_SceneIndexBuffer;             // 3 per triangle
[[vk::binding(GI_BINDING_SCENE_MATERIALS)]]               public StructuredBuffer<Material>      g_SceneMaterialBuffer;
[[vk::binding(GI_BINDING_SCENE_NORMALS)]]                 public StructuredBuffer<float>         g_SceneNormalBuffer;            // 3 floats per vertex, object space
[[vk::binding(GI_BINDING_SCENE_TEXCOORDS)]]               public StructuredBuffer<float2>        g_SceneTexcoordBuffer;
[[vk::binding(GI_BINDING_SCENE_LIGHTS)]]                  public StructuredBuffer<LightTriangle> g_SceneLightTriangleBuffer;
[[vk::binding(GI_BINDING_SCENE_INSTANCE_TRANSFORMS)]]     public StructuredBuffer<float3x4>      g_SceneInstanceTransformBuffer; // object -> world
[[vk::binding(GI_BINDING_SCENE_MESH_INFO)]]               public StructuredBuffer<MeshInfo>      g_SceneMeshInfoBuffer;          // indexed by instance ID
