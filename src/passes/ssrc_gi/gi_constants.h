// Constants shared by the C++ side (src/passes/ssrc_gi/*.h) and the Slang side
// (src/passes/ssrc_gi/modules/*.slang, src/passes/ssrc_gi/*.slang) of the ssrc_gi pass.
//
// Rules for this file:
//   - Only #define. No types, functions or #include, so the C++ and the Slang preprocessors
//     both accept it. gi_shared.h / gi_uniforms.h include it on the C++ side; on the Slang side
//     every module or kernel that needs a macro #includes it itself, because macros are not
//     exported through `import`.
//   - Derived values are checked with static_assert in src/passes/ssrc_gi/gi_shared.h.
//   - CMake lists this file as an explicit dependency of the GI compute shaders (the *.slang
//     glob does not match it), so editing it recompiles them.
//   - Comments inside the multi-line X-macro lists must be /* */: a // comment would swallow
//     the line-continuation backslash.
#ifndef GI_CONSTANTS_H
#define GI_CONSTANTS_H

// ---------------------------------------------------------------------------------------------
// General
// ---------------------------------------------------------------------------------------------
#define INVALID_U32 (0xffffffffu)

// Subgroup width every GI kernel is written for. Equals the requiredSubgroupSize passed when
// creating each GI compute pipeline.
#define WAVE_SIZE 32

#define TILE_SIZE 16
#define SMALL_TILE_SIZE 8

#define CAMERA_TYPE_PERSPECTIVE 0
#define CAMERA_TYPE_ORTHOGRAPHIC 1 // kept for parity, never used (VKSRT only has perspective)

// ---------------------------------------------------------------------------------------------
// Kernel feature switches, shader-only. They are here because macros do not cross Slang import
// boundaries and every GI kernel includes this file.
// ---------------------------------------------------------------------------------------------
// ReconstructNormals: 5-tap instead of 4-tap reconstruction (fewer rim lights at round edges).
#define HIGH_QUALITY_NORMAL_RECONSTRUCTION
// Probe kernels keep a backup radiance on the probe texels.
#define BACKUP_RADIANCE_ON_PROBE_TEXELS
// Probe normals weight the probe samples (the macro name keeps the WEIGTHS spelling).
#define PROBE_NORMAL_WEIGTHS

// ---------------------------------------------------------------------------------------------
// Light grid and lights
// ---------------------------------------------------------------------------------------------
#define LIGHT_GRID_MAX_NUM_CASCADES 4
#define LIGHT_GRID_MAX_NUM_GRID_LIGHTS 8
#define LIGHT_GRID_MAX_GRID_SIZE 32

// Light header type field is 2 bits. Directional lights never occur in the GI light table.
#define LIGHT_TYPE_DIRECTIONAL 0
#define LIGHT_TYPE_SKY 1
#define LIGHT_TYPE_AREA 2

// ---------------------------------------------------------------------------------------------
// Screen probes
// ---------------------------------------------------------------------------------------------
#define SSRC_PROBE_TEXTURE_SIZE 8
#define SSRC_PROBE_TEXTURE_TEXEL_COUNT (SSRC_PROBE_TEXTURE_SIZE * SSRC_PROBE_TEXTURE_SIZE)
#define SSRC_PROBE_TEXTURE_TEXEL_COUNT_L2 6
#define SSRC_PROBE_NORMAL_OFFSET (1e-4f)
#define SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE 128
#define SSRC_MAX_ADAPTIVE_PROBE_LAYERS 2

// ---------------------------------------------------------------------------------------------
// Hash grids
// ---------------------------------------------------------------------------------------------
#define HASHGRIDS_TILE_CELL_WIDTH 8
#define HASHGRIDS_TILE_CELL_WIDTH_L2 3
#define HASHGRIDS_MAX_NUM_ENTRIES_SEARCHED_PER_BUCKET 8
#define HASHGRIDS_TILE_CELL_MIP_OFFSET_0 0
#define HASHGRIDS_TILE_CELL_MIP_OFFSET_1 (HASHGRIDS_TILE_CELL_WIDTH * HASHGRIDS_TILE_CELL_WIDTH)
#define HASHGRIDS_TILE_CELL_MIP_OFFSET_2 (HASHGRIDS_TILE_CELL_MIP_OFFSET_1 + (HASHGRIDS_TILE_CELL_MIP_OFFSET_1 / 4))
#define HASHGRIDS_TILE_CELL_MIP_OFFSET_3 (HASHGRIDS_TILE_CELL_MIP_OFFSET_2 + (HASHGRIDS_TILE_CELL_MIP_OFFSET_1 / 16))
#define HASHGRIDS_NUM_CELLS_PER_TILE (HASHGRIDS_TILE_CELL_MIP_OFFSET_3 + 1)
// Mip0 cell index inside a tile (low 6 bits of a packed slot).
#define HASHGRIDS_TILE_CELL_INDEX_MASK (HASHGRIDS_TILE_CELL_WIDTH * HASHGRIDS_TILE_CELL_WIDTH - 1)
// Fixed-point scale of update_cell_value_X.
#define HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER 2048.f

// ---------------------------------------------------------------------------------------------
// Capacities
// ---------------------------------------------------------------------------------------------
// Single-mip storage image bindings for near_HZB; covers an HZB edge of up to 4096 (width up
// to 8K). Bindings past the real mip count point at the last mip.
#define GI_NEAR_HZB_MAX_MIPS 13
// Element count of gIndirectArgs (16 B per slot) and of gCounters (uint per counter).
#define GI_INDIRECT_SLOT_COUNT 32
#define GI_COUNTER_COUNT 32
// Threads of the single GIScanSum workgroup: [numthreads(GI_SCAN_THREADS, 1, 1)],
// i.e. WAVE_SIZE subgroups of WAVE_SIZE lanes, so the per-subgroup partial sums (groupshared,
// indexed by SV_GroupIndex / WAVE_SIZE) are scanned by exactly one subgroup. Must stay a
// multiple of WAVE_SIZE (full subgroups). SSRCGIPass checks it at init against
// maxComputeWorkGroupSize[0], maxComputeWorkGroupInvocations and
// maxComputeWorkgroupSubgroups x WAVE_SIZE. A literal, so [numthreads] needs no expression.
#define GI_SCAN_THREADS 1024

// GPU self-tests (kernels in src/passes/ssrc_gi/gi_debug.slang, host side in gi_selftest.cpp).
// Element count (uint) of g_SelfTestBuffer. gi_selftest.cpp lays out its regions in it and
// static_asserts that they fit; the kernels write at push-constant offsets and check the length
// with GetDimensions.
#define GI_SELFTEST_BUFFER_UINTS 12288
// Words GIUniformEcho writes, in the order listed in gi_debug.slang and gi_selftest.cpp.
#define GI_SELFTEST_ECHO_WORD_COUNT 16
// GISelfTestHashKey: uints per input case (WorldPosition, ViewDirection,
// TraveledDistance, BucketSlotIndex) and per output record (key, packed, unpacked).
#define GI_SELFTEST_HASHKEY_INPUT_UINTS 8
#define GI_SELFTEST_HASHKEY_OUTPUT_UINTS 7
// GISelfTestQuant: uints per sample record (radiance bits, compact cell index), per
// quantized record output (uint3) and per recovered cell (float4 bits).
#define GI_SELFTEST_QUANT_RECORD_UINTS 4
#define GI_SELFTEST_QUANT_QUANTIZED_UINTS 3
#define GI_SELFTEST_QUANT_CELL_UINTS 4
// GISelfTestOcta: uints per direction case (direction bits) and its outputs (hemi
// uv, probe texel, decoded directions, full-sphere oct, unorm16 codes), per texel case (texel
// coords, position inside the texel) and its outputs (direction, uv, probe texel).
#define GI_SELFTEST_OCTA_DIRECTION_INPUT_UINTS 3
#define GI_SELFTEST_OCTA_DIRECTION_OUTPUT_UINTS 23
#define GI_SELFTEST_OCTA_TEXEL_INPUT_UINTS 4
#define GI_SELFTEST_OCTA_TEXEL_OUTPUT_UINTS 7

// ---------------------------------------------------------------------------------------------
// debug_channel values (GIDebugModule)
// ---------------------------------------------------------------------------------------------
// X(ID, JSON name), numbered 0, 1, 2, ... in this order. The C++ side (gi_config.h) expands it
// into GIDebugChannel and the accepted debug_channel names, the Slang side (gi_debug.slang)
// into GI_DEBUG_CHANNEL_<ID> constants for GIDebugVisualizeChannel, which receives the
// channel in push constant arg0. NONE must stay first (0): GIDebugVisualizeChannel is then not
// recorded (the debug output is off unless a probe overlay, debug_visualize_probes /
// _probe_update_rays, is on). What each channel shows is documented at
// GIDebugVisualizeChannel. New channels are appended here.
#define GI_DEBUG_CHANNEL_LIST(X)                                          \
    X(NONE,                         "none")                               \
    X(WORLD_POSITION,               "world_position")                     \
    X(NORMAL,                       "normal")                             \
    X(DEPTH,                        "depth")                              \
    X(ZDEPTH,                       "zdepth")                             \
    X(ALBEDO,                       "albedo")                             \
    X(ALPHA,                        "alpha")                              \
    X(ROUGHNESS,                    "roughness")                          \
    X(METALLIC,                     "metallic")                           \
    X(EMISSION,                     "emission")                           \
    X(FILTERED_DEPTH,               "filtered_depth")                     \
    X(NEAR_HZB,                     "near_hzb")                           \
    X(DIRECT_ILLUMINATION,          "direct_illumination")                \
    X(FILTERED_DIRECT_ILLUMINATION, "filtered_direct_illumination")       \
    X(HASH_GRID_CELLS,              "hash_grid_cells")                    \
    X(PROBE_UPDATE_RAY_RADIANCE,    "probe_update_ray_radiance")          \
    X(INDIRECT_ILLUMINATION,        "indirect_illumination")              \
    X(REFLECTION,                   "reflection")                         \
    X(FALLBACK_REFLECTION,          "fallback_reflection")                \
    X(LIGHT_GRID_CASCADE,           "light_grid_cascade")                 \
    X(DIFFUSE_MASK,                 "diffuse_mask")

// HDR value of the "diffuse_mask" channel inside the mask (0 outside). tonemap's ACES curve
// reaches exactly 1.0 for exposure * value >= 7.25, so the mask comes out as 255 / 0 after
// tonemap for any exposure >= 0.00725 (the tonemap slider goes down to 0.1). Exactly
// representable in the RGBA16F `debug` image.
#define GI_DEBUG_DIFFUSE_MASK_VALUE 1000.0

// ---------------------------------------------------------------------------------------------
// gCounters indices (GICounter in gi_shared.h / gi_shared.slang)
// ---------------------------------------------------------------------------------------------
// One list, expanded on both sides into GI_COUNTER_<NAME> constants numbered 0, 1, 2, ... in
// this order:
//   RAY_COUNT                            rays before compaction
//   RAY_TO_TRACE_COUNT_0/1               ray-to-trace list sizes; compaction parity p comes from
//                                        push constants (_0 + p)
//   LIGHT_GRID_LIST_ALLOCATOR            light grid list allocator
//   HASH_FREE_TILE_COUNT                 free hash grid tiles (persistent across frames)
//   HASH_UPDATE_TILE_COUNT               hash grid tiles updated this frame
//   HASH_ACTIVE_TILE_COUNT_BEFORE_ALLOC  active tiles before this frame's allocations
//   HASH_ACTIVE_TILE_COUNT_0/1           active tiles; selected by UB.FrameParity
//                                        (_0 + FrameParity), the previous frame's copy is
//                                        persistent
//   PROBE_ALL_UPDATE_RAY_COUNT           probe update rays of all probes
//   PROBE_UPDATE_RAY_REDUCE_COUNT        GIScanSum total
//   PROBE_HIT_SHADE_COUNT                probe update rays whose hit needs shading
//   ADAPTIVE_PROBE_COUNT                 allocated adaptive probes
//   DEBUG_VISUALIZE_RAY_COUNT            rays of the probe update ray debug draw
//   STAT_RAYS_REQUESTED                  unclamped ray requests
//   STAT_PROBE_RAYS_REQUESTED            unclamped probe update ray requests
//   STAT_TILE_ALLOC_FAILED               failed hash grid tile allocations
//   STAT_NONFINITE_PIXELS                non-finite pixels seen by FinalComposition
// No entry may be named COUNT: GI_COUNTER_COUNT is the capacity macro above.
#define GI_COUNTER_LIST(X)                  \
    X(RAY_COUNT)                            \
    X(RAY_TO_TRACE_COUNT_0)                 \
    X(RAY_TO_TRACE_COUNT_1)                 \
    X(LIGHT_GRID_LIST_ALLOCATOR)            \
    X(HASH_FREE_TILE_COUNT)                 \
    X(HASH_UPDATE_TILE_COUNT)               \
    X(HASH_ACTIVE_TILE_COUNT_BEFORE_ALLOC)  \
    X(HASH_ACTIVE_TILE_COUNT_0)             \
    X(HASH_ACTIVE_TILE_COUNT_1)             \
    X(PROBE_ALL_UPDATE_RAY_COUNT)           \
    X(PROBE_UPDATE_RAY_REDUCE_COUNT)        \
    X(PROBE_HIT_SHADE_COUNT)                \
    X(ADAPTIVE_PROBE_COUNT)                 \
    X(DEBUG_VISUALIZE_RAY_COUNT)            \
    X(STAT_RAYS_REQUESTED)                  \
    X(STAT_PROBE_RAYS_REQUESTED)            \
    X(STAT_TILE_ALLOC_FAILED)               \
    X(STAT_NONFINITE_PIXELS)

// ---------------------------------------------------------------------------------------------
// gIndirectArgs slots (GIIndirectSlot in gi_shared.h / gi_shared.slang)
// ---------------------------------------------------------------------------------------------
// Expanded into GI_INDIRECT_SLOT_<NAME> = 0, 1, 2, ... Each indirect call site owns one slot;
// the vkCmdDispatchIndirect offset is slot * 16.
//   DI_*      direct lighting rays (GIDirectStage)
//   HG_*      hash grid kernels (re-insert, clear new tile cells, filter)
//   PG / PL   per-probe group / per-probe lane, both written by SSRC_PrepareProbeProcessing
//   PR_*      probe update rays (GIProbeStage)
//   RF_*      reflection rays (GIReflectionStage)
//   DEBUG_VISUALIZE_RAYS_DRAW  VkDrawIndirectCommand (same 16 B) for the probe update ray line
//             draw, written by Debug_SSRC_PrepareVisualizeProbeUpdateRays
// No entry may be named COUNT: GI_INDIRECT_SLOT_COUNT is the capacity macro above.
#define GI_INDIRECT_SLOT_LIST(X)  \
    X(DI_SSRT)                    \
    X(DI_COMPACT)                 \
    X(DI_SHADOW)                  \
    X(DI_RESOLVE)                 \
    X(HG_REINSERT)                \
    X(PG)                         \
    X(PL)                         \
    X(PR_SSRT)                    \
    X(PR_COMPACT)                 \
    X(PR_TRACE)                   \
    X(PR_DEPTH)                   \
    X(PR_SCREEN_HISTORY)          \
    X(PR_SAMPLE_LIGHT)            \
    X(HG_CLEAR_NEW)               \
    X(PR_SHADOW)                  \
    X(PR_RESOLVE_DI)              \
    X(HG_FILTER)                  \
    X(PR_RESOLVE_CELLS)           \
    X(RF_SSRT)                    \
    X(RF_COMPACT)                 \
    X(RF_TRACE)                   \
    X(RF_RESOLVE)                 \
    X(DEBUG_VISUALIZE_RAYS_DRAW)

// ---------------------------------------------------------------------------------------------
// GIGenerateDispatchIndirect push constants (GIPushConstants)
// ---------------------------------------------------------------------------------------------
// Four counter / slot fields share arg0, one byte each:
//   arg0 [7:0]   source counter       GI_COUNTER_*; clamped to arg1 and written back
//        [15:8]  indirect slot        GI_INDIRECT_SLOT_*; receives ceil(min(count, arg1) / arg2)
//        [23:16] copy target counter  GI_GDI_NONE: no copy; else receives gCounters[arg3]
//        [31:24] clear target counter GI_GDI_NONE: no clear; else set to 0 (last write)
//   arg1 limit: capacity of the buffer the source counter indexes (ray queue capacity,
//        max_num_probe_update_rays, hash_grid_max_num_tiles, ...)
//   arg2 threads per workgroup of the indirect dispatch: WAVE_SIZE for W kernels, 1 where every
//        item gets a whole workgroup (HG_FILTER: one 8x8 group per tile)
//   arg3 copy source counter, read after the clamped source counter is written back: equal to
//        the source counter to copy the clamped count (DI_SSRT / RF_SSRT: -> RAY_COUNT), or
//        another counter (PR_SAMPLE_LIGHT: HASH_ACTIVE_TILE_COUNT_{FrameParity} ->
//        ..._BEFORE_ALLOC)
#define GI_GDI_NONE 0xFFu
#define GI_GDI_FIELD_MASK 0xFFu
#define GI_GDI_SOURCE_SHIFT 0
#define GI_GDI_SLOT_SHIFT 8
#define GI_GDI_COPY_TARGET_SHIFT 16
#define GI_GDI_CLEAR_TARGET_SHIFT 24

// ---------------------------------------------------------------------------------------------
// Unified GI descriptor set: binding slots (set 0)
// ---------------------------------------------------------------------------------------------
// One binding per resource view. Each comment gives the descriptor type, the storage image
// format where relevant, and the gi_bindings.slang global declared at the slot.
// Suffixes: none = storage view of the current copy (or the only copy); _SAMPLED = sampled
// image view of the current copy; _PREV = storage view of the [prev] copy; _PREV_SAMPLED =
// sampled view of the [prev] copy. Which physical copy is [cur] / [prev] is decided by the
// descriptor set parity, so kernels never switch bindings.
// Abbreviations: UBO = uniform buffer, SSBO = storage buffer, SI = storage image,
// TEX = sampled image, SMP = sampler.

// Core
#define GI_BINDING_UNIFORMS                                     0  // UBO   ConstantBuffer<UniformBlock> UB
#define GI_BINDING_COUNTERS                                     1  // SSBO  uint[GI_COUNTER_COUNT] gCounters
#define GI_BINDING_INDIRECT_ARGS                                2  // SSBO  GIDispatchIndirectCommand[GI_INDIRECT_SLOT_COUNT] gIndirectArgs
#define GI_BINDING_LINEAR_CLAMP_SAMPLER                         3  // SMP   g_LinearClampSampler
#define GI_BINDING_POINT_CLAMP_SAMPLER                          4  // SMP   g_PointClampSampler

// G-buffer and screen-level textures
#define GI_BINDING_G_WORLD_POSITION                             5  // SI rgba32f  g_RW_GWorldPositionTexture
#define GI_BINDING_G_WORLD_POSITION_SAMPLED                     6  // TEX         g_GWorldPositionTexture
#define GI_BINDING_G_DEPTH                                      7  // SI rg16f    g_RW_GDepthTexture
#define GI_BINDING_G_DEPTH_SAMPLED                              8  // TEX         g_GDepthTexture
#define GI_BINDING_G_FILTERED_DEPTH                             9  // SI r32f     g_RW_GFilteredDepthTexture
#define GI_BINDING_G_FILTERED_DEPTH_SAMPLED                     10 // TEX         g_GFilteredDepthTexture
#define GI_BINDING_G_FILTERED_DEPTH_PREV_SAMPLED                11 // TEX         g_HistoryFilteredDepthTexture ([prev] copy)
#define GI_BINDING_G_ZDEPTH                                     12 // SI r32f     g_RW_GZDepthTexture
#define GI_BINDING_G_ZDEPTH_SAMPLED                             13 // TEX         g_GZDepthTexture
#define GI_BINDING_G_ZDEPTH_PREV_SAMPLED                        14 // TEX         g_HistoryZDepthTexture
#define GI_BINDING_G_ALBEDO_ALPHA                               15 // SI rgba8    g_RW_GColorTexture
#define GI_BINDING_G_ALBEDO_ALPHA_SAMPLED                       16 // TEX         g_GColorTexture
#define GI_BINDING_G_MATERIAL                                   17 // SI rg8      g_RW_GMaterialTexture (R = roughness, G = metallic)
#define GI_BINDING_G_MATERIAL_SAMPLED                           18 // TEX         g_GMaterialTexture
#define GI_BINDING_G_NORMAL                                     19 // SI rgba8    g_RW_GNormalTexture
#define GI_BINDING_G_NORMAL_SAMPLED                             20 // TEX         g_GNormalTexture
#define GI_BINDING_G_NORMAL_PREV_SAMPLED                        21 // TEX         g_HistoryNormalTexture
#define GI_BINDING_G_EMISSION_ALPHA                             22 // SI rgba16f  g_RW_GEmissionAlphaTexture
#define GI_BINDING_G_EMISSION_ALPHA_SAMPLED                     23 // TEX         g_GEmissionAlphaTexture
#define GI_BINDING_NEAR_HZB_SAMPLED                             24 // TEX         g_NearHZBTexture (whole mip chain)
#define GI_BINDING_NEAR_HZB_MIP_0                               25 // SI r32f     g_RWNearHZBMip<k>Texture, one mip each
#define GI_BINDING_NEAR_HZB_MIP_1                               26 // SI r32f
#define GI_BINDING_NEAR_HZB_MIP_2                               27 // SI r32f
#define GI_BINDING_NEAR_HZB_MIP_3                               28 // SI r32f
#define GI_BINDING_NEAR_HZB_MIP_4                               29 // SI r32f
#define GI_BINDING_NEAR_HZB_MIP_5                               30 // SI r32f
#define GI_BINDING_NEAR_HZB_MIP_6                               31 // SI r32f
#define GI_BINDING_NEAR_HZB_MIP_7                               32 // SI r32f
#define GI_BINDING_NEAR_HZB_MIP_8                               33 // SI r32f
#define GI_BINDING_NEAR_HZB_MIP_9                               34 // SI r32f
#define GI_BINDING_NEAR_HZB_MIP_10                              35 // SI r32f
#define GI_BINDING_NEAR_HZB_MIP_11                              36 // SI r32f
#define GI_BINDING_NEAR_HZB_MIP_12                              37 // SI r32f     last of GI_NEAR_HZB_MAX_MIPS
#define GI_BINDING_DEBUG                                        38 // SI rgba16f  g_RW_DebugTexture
#define GI_BINDING_DEBUG_SAMPLED                                39 // TEX         g_DebugTexture

// Lighting textures
#define GI_BINDING_DIRECT_ILLUMINATION                          40 // SI rgba16f  g_RW_DirectIllumination
#define GI_BINDING_DIRECT_ILLUMINATION_SAMPLED                  41 // TEX         g_DirectIllumination
#define GI_BINDING_DIRECT_ILLUMINATION_PREV_SAMPLED             42 // TEX         g_HistoryDirectIllumination
#define GI_BINDING_FILTERED_DIRECT_ILLUMINATION                 43 // SI rgba16f  g_RW_FilteredDirectIllumination
#define GI_BINDING_FILTERED_DIRECT_ILLUMINATION_SAMPLED         44 // TEX         g_FilteredDirectIllumination
#define GI_BINDING_INDIRECT_ILLUMINATION                        45 // SI rgba16f  g_RW_IndirectIllumination
#define GI_BINDING_INDIRECT_ILLUMINATION_SAMPLED                46 // TEX         g_IndirectIllumination
#define GI_BINDING_INDIRECT_ILLUMINATION_PREV_SAMPLED           47 // TEX         g_HistoryIndirectIllumination
#define GI_BINDING_FILTERED_INDIRECT_ILLUMINATION               48 // SI rgba16f  g_RW_FilteredIndirectIllumination
#define GI_BINDING_FILTERED_INDIRECT_ILLUMINATION_SAMPLED       49 // TEX         g_FilteredIndirectIllumination
#define GI_BINDING_RADIANCE                                     50 // SI rgba16f  g_RW_Radiance
#define GI_BINDING_RADIANCE_SAMPLED                             51 // TEX         g_Radiance
#define GI_BINDING_RADIANCE_PREV_SAMPLED                        52 // TEX         g_HistoryRadiance; radiance has a single copy, so this
                                                                   //             views the same image (last frame's content until FinalComposition)
#define GI_BINDING_HISTORY_DIFFUSE_RADIANCE_WITHOUT_EMISSION    53 // SI rgba16f  g_RW_HistoryDiffuseRadianceWithoutEmission
#define GI_BINDING_HISTORY_DIFFUSE_RADIANCE_WITHOUT_EMISSION_SAMPLED 54 // TEX    g_HistoryDiffuseRadianceWithoutEmission
#define GI_BINDING_REFLECTION                                   55 // SI rgba16f  g_RWReflectionTexture
#define GI_BINDING_REFLECTION_PREV_SAMPLED                      56 // TEX         g_HistoryReflectionTexture
#define GI_BINDING_FILTERED_REFLECTION                          57 // SI rgba16f  g_RWFilteredReflectionTexture
#define GI_BINDING_REFLECTION_DIRECTION                         58 // SI r32ui    g_RWReflectionDirectionTexture
#define GI_BINDING_REFLECTION_STD_RAY_DEPTH                     59 // SI rgba16f  g_RWReflectionSTDRayDepthTexture
#define GI_BINDING_FILTERED_REFLECTION_STD_RAY_DEPTH            60 // SI rgba16f  g_RWFilteredReflectionSTDRayDepthTexture
#define GI_BINDING_FALLBACK_REFLECTION                          61 // SI rgba16f  g_RWFallbackReflectionTexture
#define GI_BINDING_FALLBACK_REFLECTION_PREV_SAMPLED             62 // TEX         g_HistoryFallbackReflectionTexture
#define GI_BINDING_SHADING_LUT_SAMPLED                          63 // TEX rg16f   g_ShadingLUTTexture (32x32)

// Probe textures
#define GI_BINDING_PROBE_SCREEN_COORDS                          64 // SI r32ui    g_RWProbeScreenCoordsTexture
#define GI_BINDING_PROBE_SCREEN_COORDS_PREV                     65 // SI r32ui    g_RWPreviousProbeScreenCoordsTexture
#define GI_BINDING_PROBE_LINEAR_DEPTH                           66 // SI r32f     g_RWProbeLinearDepthTexture
#define GI_BINDING_PROBE_LINEAR_DEPTH_PREV                      67 // SI r32f     g_RWPreviousProbeLinearDepthTexture
#define GI_BINDING_PROBE_WORLD_POSITION                         68 // SI rgba32f  g_RWProbeWorldPositionTexture
#define GI_BINDING_PROBE_WORLD_POSITION_PREV                    69 // SI rgba32f  g_RWPreviousProbeWorldPositionTexture
#define GI_BINDING_PROBE_NORMAL                                 70 // SI r32ui    g_RWProbeNormalTexture
#define GI_BINDING_PROBE_NORMAL_PREV                            71 // SI r32ui    g_RWPreviousProbeNormalTexture
#define GI_BINDING_PROBE_COLOR                                  72 // SI rgba16f  g_RWProbeColorTexture
#define GI_BINDING_PROBE_COLOR_PREV                             73 // SI rgba16f  g_RWPreviousProbeColorTexture
#define GI_BINDING_PROBE_SAMPLE_COLOR                           74 // SI rgba16f  g_RWProbeSampleColorTexture
#define GI_BINDING_PROBE_SAMPLE_COLOR_SAMPLED                   75 // TEX         g_ProbeSampleColorTexture
#define GI_BINDING_PROBE_SH_COEFFICIENTS_R                      76 // SI rgba16f  g_RWProbeSHCoefficientsRTexture
#define GI_BINDING_PROBE_SH_COEFFICIENTS_G                      77 // SI rgba16f  g_RWProbeSHCoefficientsGTexture
#define GI_BINDING_PROBE_SH_COEFFICIENTS_B                      78 // SI rgba16f  g_RWProbeSHCoefficientsBTexture
#define GI_BINDING_PROBE_IRRADIANCE                             79 // SI rgba16f  g_RWProbeIrradianceTexture
#define GI_BINDING_PROBE_HISTORY_TRUST                          80 // SI r32f     g_RWProbeHistoryTrustTexture
#define GI_BINDING_TILE_ADAPTIVE_PROBE_COUNT                    81 // SI r32ui    g_RWTileAdaptiveProbeCountTexture (image atomics)
#define GI_BINDING_TILE_ADAPTIVE_PROBE_COUNT_PREV               82 // SI r32ui    g_RWPreviousTileAdaptiveProbeCountTexture
#define GI_BINDING_TILE_ADAPTIVE_PROBE_INDEX                    83 // SI r16ui    g_RWTileAdaptiveProbeIndexTexture
#define GI_BINDING_TILE_ADAPTIVE_PROBE_INDEX_PREV               84 // SI r16ui    g_RWPreviousTileAdaptiveProbeIndexTexture

// Light grid buffers
#define GI_BINDING_GRID_LIGHT_COUNT                             85 // SSBO uint   g_LightGrid_GridLightCountBuffer
#define GI_BINDING_GRID_LIGHT_LIST_OFFSET                       86 // SSBO uint   g_LightGrid_GridLightListOffsetBuffer
#define GI_BINDING_GRID_LIGHT_LIST                              87 // SSBO uint   g_LightGrid_GridLightListBuffer
#define GI_BINDING_GRID_RESERVOIR_WEIGHT                        88 // SSBO float  g_LightGrid_GridReservoirWeightBuffer

// Lights
#define GI_BINDING_LIGHT_DATA                                   89 // SSBO GILightData  g_LightDataBuffer (GI_Light_Buffer)
#define GI_BINDING_LIGHT_HEADERS                                90 // SSBO uint2  g_LightBuffer (packed light headers)

// Hash grid buffers
#define GI_BINDING_HASH_FREE_TILE_LIST                          91 // SSBO int    g_HashGrids_FreeTileListBuffer
#define GI_BINDING_HASH_TILE_TIMESTAMP                          92 // SSBO uint   g_HashGrids_TileTimestampBuffer
#define GI_BINDING_HASH_TILE_BUCKET_HASH                        93 // SSBO uint   g_HashGrids_TileBucketHashBuffer
#define GI_BINDING_HASH_UPDATE_TILE_LIST                        94 // SSBO uint   g_HashGrids_UpdateTileListBuffer
#define GI_BINDING_HASH_BUCKET_HASH                             95 // SSBO uint   g_HashGrids_BucketHashBuffer
#define GI_BINDING_HASH_BUCKET_TILE_INDEX                       96 // SSBO uint   g_HashGrids_BucketTileIndexBuffer
#define GI_BINDING_HASH_CELL_VALUE                              97 // SSBO uint   g_HashGrids_CellValueBuffer (2 per cell)
#define GI_BINDING_HASH_UPDATE_CELL_VALUE_X                     98 // SSBO uint   g_HashGrids_UpdateCellValueXBuffer (4 per mip0 cell)
#define GI_BINDING_HASH_ACTIVE_TILE_LIST_0                      99 // SSBO uint   g_HashGrids_ActiveTileListBuffer_0 / _1;
#define GI_BINDING_HASH_ACTIVE_TILE_LIST_1                      100 // SSBO uint  both bound at once, selected by UB.FrameParity

// Probe update rays
#define GI_BINDING_PROBE_UPDATE_RAY_COUNTS                      101 // SSBO uint  g_RWProbeUpdateRayCountsBuffer (GIScanSum input)
#define GI_BINDING_PROBE_UPDATE_RAY_OFFSETS                     102 // SSBO uint  g_RWProbeUpdateRayOffsetsBuffer (GIScanSum output)
#define GI_BINDING_SCAN_PARTIAL_SUMS                            103 // SSBO uint  g_RWScanPartialSumsBuffer: reserved scan scratch (single-workgroup GIScanSum does not use it)
#define GI_BINDING_PROBE_UPDATE_RAY_PROBE                       104 // SSBO uint  g_RWProbeUpdateRayProbeBuffer
#define GI_BINDING_PROBE_UPDATE_RAY_DIRECTION                   105 // SSBO uint  g_RWProbeUpdateRayDirectionBuffer
#define GI_BINDING_PROBE_UPDATE_RAY_DEPTH                       106 // SSBO float g_RWProbeUpdateRayDepthBuffer
#define GI_BINDING_PROBE_UPDATE_RAY_HIT_SHADE_LIST              107 // SSBO uint  g_RWProbeUpdateRayHitShadeListBuffer
#define GI_BINDING_PROBE_UPDATE_RAY_RESOLVE_BUCKET_AND_CELL_OFFSET 108 // SSBO uint g_RWProbeUpdateRayResolveBucketAndCellOffsetBuffer
#define GI_BINDING_PROBE_UPDATE_RAY_RESULT                      109 // SSBO uint2 g_RWProbeUpdateRayResultBuffer

// Generic ray queue (SoA)
#define GI_BINDING_RAY_TO_TRACE_LIST_0                          110 // SSBO uint  g_RWRayToTraceListBuffer_0 / _1;
#define GI_BINDING_RAY_TO_TRACE_LIST_1                          111 // SSBO uint  both bound, compaction parity from push constants
#define GI_BINDING_RAY_TO_TRACE_DIRECTION                       112 // SSBO uint  g_RWRayToTraceDirectionBuffer
#define GI_BINDING_RAY_TO_TRACE_ORIGIN                          113 // SSBO float g_RWRayToTraceOriginBuffer (3 floats per ray)
#define GI_BINDING_RAY_TO_TRACE_UV_POSITION                     114 // SSBO uint  g_RWRayToTraceUVPositionBuffer
#define GI_BINDING_RAY_TO_TRACE_FLAGS                           115 // SSBO uint  g_RWRayToTraceFlagsBuffer
#define GI_BINDING_RAY_TO_TRACE_RESULT                          116 // SSBO uint2 g_RWRayToTraceResultBuffer

// Direct illumination rays
#define GI_BINDING_DI_RAY_OCCLUSION_THRESHOLD                   117 // SSBO float g_RWDirectIlluminationRayOcclusionThresholdBuffer
#define GI_BINDING_DI_RAY_CONTRIBUTION                          118 // SSBO uint2 g_RWDirectIlluminationRayContributionBuffer
#define GI_BINDING_DI_RAY_PROBE_UPDATE_RAY_INDEX                119 // SSBO uint  g_RWDirectIlluminationRayProbeUpdateRayIndexBuffer

// Blue noise tables (gi_bluenoise_tables.h)
#define GI_BINDING_BLUENOISE_SOBOL                              120 // SSBO int   g_SobolBuffer
#define GI_BINDING_BLUENOISE_RANKING_TILE                       121 // SSBO int   g_RankingTileBuffer
#define GI_BINDING_BLUENOISE_SCRAMBLING_TILE                    122 // SSBO int   g_ScramblingTileBuffer

// Debug buffers (1-element placeholders in Release builds)
#define GI_BINDING_DEBUG_DI_PIXEL_RAY_INDEX                     123 // SSBO uint  g_Debug_DirectIlluminationPixelRayIndexBuffer
#define GI_BINDING_DEBUG_SSRC_PROBE_INDEX                       124 // SSBO int2  g_Debug_SSRC_ProbeIndexBuffer
#define GI_BINDING_DEBUG_VISUALIZE_RAY_VERTEX                   125 // SSBO       g_Debug_VisualizeRayVertexBuffer (float4: a float3 element would
#define GI_BINDING_DEBUG_VISUALIZE_RAY_COLOR                    126 // SSBO       g_Debug_VisualizeRayColorBuffer   still have a 16-byte std430 stride)
#define GI_BINDING_DEBUG_VISUALIZE_RAY_RAY_INDEX                127 // SSBO uint  g_Debug_VisualizeRayRayIndexBuffer

// GPU self-tests (full size in every build, the subgroup self-test runs at every init)
#define GI_BINDING_SELF_TEST                                    128 // SSBO uint  g_SelfTestBuffer[GI_SELFTEST_BUFFER_UINTS]

// VKSRT shared GBuffer (src/scene/gbuffer.h, injected with setGBuffer). Storage views
// of the GBuffer's own images, written by GBufferPrimaryRays in the layout path_tracing /
// wavefront_pt use: xyz + w = 1 on a hit, all zero on a miss.
#define GI_BINDING_SHARED_GBUFFER_POSITION                      129 // SI rgba32f g_RWSharedGBufferPositionTexture (world position)
#define GI_BINDING_SHARED_GBUFFER_NORMAL                        130 // SI rgba32f g_RWSharedGBufferNormalTexture (shading normal facing the ray)
#define GI_BINDING_SHARED_GBUFFER_ALBEDO                        131 // SI rgba32f g_RWSharedGBufferAlbedoTexture (Material.baseColor.rgb)

// Storage view of shading_LUT, written once at init by GenerateShadingLUT
// (gi_brdf_lut.slang); FinalComposition reads the sampled view GI_BINDING_SHADING_LUT_SAMPLED.
// Appended here so that the earlier slots keep their numbers.
#define GI_BINDING_SHADING_LUT                                  132 // SI rg16f   g_RWShadingLUTTexture (32x32)

// Stability monitor: GIMeanLuminance (gi_debug.slang) writes one float per 16 x 16 pixel
// tile, the sum of rgbAverage(radiance.rgb) over the tile's on-film pixels; the buffer is then
// copied to a host-visible readback buffer for GIStabilityMonitor. Appended so that the
// earlier slots keep their numbers.
#define GI_BINDING_MEAN_LUMINANCE_PARTIAL_SUMS                  133 // SSBO float g_RWMeanLuminancePartialSumsBuffer[ceil(W/16) * ceil(H/16)]

// Number of GI-owned bindings. GI_BINDING_GI_COUNT is derived from the last slot above;
// kGiBindingsSlangCount is the number of GI-segment [[vk::binding]] declarations in
// src/passes/ssrc_gi/modules/gi_bindings.slang. Both must be updated when a binding is added, and
// gi_shared.h static_asserts that they agree.
#define GI_BINDING_GI_COUNT (GI_BINDING_MEAN_LUMINANCE_PARTIAL_SUMS + 1)
#define kGiBindingsSlangCount 134

// Scene segment: RayTracingModel::getDescriptorBindings(VK_SHADER_STAGE_COMPUTE_BIT, true),
// appended right after the GI segment in the same order.
#define GI_BINDING_SCENE_BASE GI_BINDING_GI_COUNT
#define GI_BINDING_SCENE_TLAS                (GI_BINDING_SCENE_BASE + 0) // acceleration structure
#define GI_BINDING_SCENE_VERTICES            (GI_BINDING_SCENE_BASE + 1) // SSBO
#define GI_BINDING_SCENE_INDICES             (GI_BINDING_SCENE_BASE + 2) // SSBO
#define GI_BINDING_SCENE_MATERIALS           (GI_BINDING_SCENE_BASE + 3) // SSBO
#define GI_BINDING_SCENE_NORMALS             (GI_BINDING_SCENE_BASE + 4) // SSBO
#define GI_BINDING_SCENE_TEXCOORDS           (GI_BINDING_SCENE_BASE + 5) // SSBO
#define GI_BINDING_SCENE_LIGHTS              (GI_BINDING_SCENE_BASE + 6) // SSBO
#define GI_BINDING_SCENE_INSTANCE_TRANSFORMS (GI_BINDING_SCENE_BASE + 7) // SSBO
#define GI_BINDING_SCENE_MESH_INFO           (GI_BINDING_SCENE_BASE + 8) // SSBO
#define GI_BINDING_SCENE_COUNT 9
#define GI_BINDING_TOTAL_COUNT (GI_BINDING_GI_COUNT + GI_BINDING_SCENE_COUNT)

#endif // GI_CONSTANTS_H
