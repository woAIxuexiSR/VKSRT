#pragma once
// GPU self-tests of the GI kernels.
// Each test dispatches GI kernels on synthetic input, copies the results into a host-visible
// GIReadbackBuffer and compares them with the expected values on the CPU:
//
//   GISelfTestSubgroupConfig  One kernel per subgroup
//                             configuration GI uses (gi_debug.slang), created with the same
//                             parameters as the GI kernels of that class. Every invocation must
//                             see WaveGetLaneCount() == 32; the full-subgroup configurations
//                             (1D 32 / 256 / 64) also WaveActiveCountBits(true) == 32. The 2D
//                             configurations (16 x 16, 8 x 8) only record the latter.
//   GISelfTestScan            GIScanSum on random non-negative
//                             arrays (lengths include max_num_probes and max_num_probes + 2)
//                             against giExclusiveScan (gi_cpu_ref.h).
//   GISelfTestIndirect        GIGenerateDispatchIndirect
//                             on random counts and limits against giGenerateDispatchIndirect:
//                             gIndirectArgs and the clamped counters (copy / clear included).
//   GISelfTestHashKey         HashGrids_GetEntryKey and
//                             (Un)PackBucketSlotAndCellOffset (gi_debug.slang GISelfTestHashKey) on
//                             random world positions, view directions, traveled distances and
//                             bucket slots, in 8 batches with their own UB key parameters (batch 0:
//                             the values ssrc_gi uploads), against giHashGridsEntryKey and
//                             giPack / giUnpackBucketSlotAndCellOffset: equal keys, BucketHash != 0,
//                             CellOffset in [0, 7], pack -> unpack round trip; repeated cases in
//                             other lanes and a repeated batch must give identical outputs. A key
//                             may differ only where the cell size level is decided within 2^-17
//                             of a power of two (GPU distance() is not correctly rounded), and
//                             then must equal the CPU key at the adjacent level; such cases are
//                             counted and reported.
//   GISelfTestQuant           HashGrids_AccumulateSamplesToCell into
//                             update_cell_value_X cells [0, 128) and HashGrids_GetUpdateCellRadiance
//                             (gi_debug.slang GISelfTestQuant) on random radiance (NaN, +-Inf,
//                             negative, > C, halfway values) for several clamps C, with sample
//                             counts below, at and past HashGrids_MaxSamplesPerCellPerFrame:
//                             per-sample quantization equals giHashGridsQuantizeRadiance and is
//                             <= ceil(C x 2048); cell sums equal the CPU sequential model (or lie
//                             between the smallest / largest `limit` samples when the order
//                             decides which ones count), never overflow; dequantized means are
//                             within 1/4096 of the clamped radiance.
//   GISelfTestOcta            The octahedral mappings through the functions
//                             the GI kernels call (gi_debug.slang GISelfTestOcta), against the
//                             gi_cpu_ref.h mirrors. Direction cases (Fibonacci sphere, random,
//                             axes / seams / diagonals with +-0, poles, equator, |x| = |y|, CPU-
//                             decoded texel edges and corners): for z >= 0 (the probe hemisphere)
//                             unitVectorToHemiOctahedron01A in [0, 1]^2 and within 2^-20 of the
//                             CPU, GetProbeOctahedronTexelCoords in [0, 7]^2 and equal to the CPU
//                             texel, hemiOctahedron01ToUnitVectorA round trip dot >= 1 - 1e-4 and
//                             |length - 1| <= 1e-4 (GPU sincos), dot(D, texel centre) >= 0.95
//                             (the 8 x 8 quantization); on the whole sphere
//                             unitVectorToOctahedron01 (ray directions, probe normals) within 2^-20
//                             of the CPU, decode dot >= 1 - 1e-5 directly and through the unorm16
//                             x 2 storage, packUnorm16x2 bit-exact, PackProbeNormal equal to it.
//                             Texel cases (every texel: centre, corners, edge midpoints, random):
//                             the SSRC_SampleProbeUpdateRays direction of a position inside a
//                             texel maps back to that texel. A texel may differ by one across an
//                             edge only if the reference uv lies within the uv tolerance of that
//                             edge; such cases are counted and reported.
//   GIUniformEcho             Uploads a pattern block with a distinct
//                             finite float bit pattern in every 32-bit word; the GPU echoes key
//                             UB fields, which must equal the uploaded words bit for bit. A
//                             wrong std140 offset on either side reads a different word.
//
// Triggers: SSRCGIPass::init() always runs GISelfTestSubgroupConfig and, in Debug
// builds, GIUniformEcho; a failure throws. The full suite (giRunSelfTests) runs from the
// ssrc_gi root panel button "Run GPU self-tests".
//
// Execution: every submission is a one-time command buffer (Device::beginSingleTimeCommands)
// that starts with a FULL barrier, binds the GI descriptor set of parity kGISelfTestParity with
// the pass's bind layout, and ends with Device::endSingleTimeCommands (queue wait idle). The
// caller makes sure no GI frame is in flight (init() before the first frame, or
// vkDeviceWaitIdle). Self-test pipelines are created per run and destroyed afterwards; nothing
// here is recorded into frame command buffers.
//
// State the tests overwrite:
//   all tests             g_SelfTestBuffer (self-test scratch only)
//   GISelfTestScan        probe_update_ray_counts / _offsets, gCounters
//   GISelfTestIndirect    gCounters, gIndirectArgs
//   GISelfTestHashKey     UBO[kGISelfTestParity] (zero except the hash grid key fields)
//   GISelfTestQuant       update_cell_value_X compact cells [0, 128) (the first 2 KiB),
//                         UBO[kGISelfTestParity] (zero except clamp and per-frame sample limit)
//   GISelfTestOcta        nothing besides g_SelfTestBuffer (no UB fields, no GI buffers)
//   GIUniformEcho         UBO[kGISelfTestParity] (left holding the pattern block)
// giRunSelfTests saves gCounters, gIndirectArgs, the two scan buffers and the first 2 KiB of
// update_cell_value_X before the suite and restores them afterwards, so persistent counters
// (hash grid free / active tile counts) and the hash grid's per-frame scratch (zero between
// frames) survive a run from the panel. The caller re-uploads the UBO (SSRCGIPass marks its
// uniforms as not written).
#include "gi_barriers.h"
#include "gi_config.h"
#include "gi_kernels.h"
#include "gi_resources.h"

#include <cstdint>
#include <string>
#include <vector>

// Descriptor set parity (and so UBO) the self-tests bind.
inline constexpr uint32_t kGISelfTestParity = 0;
// Seed of the random inputs of GISelfTestScan / GISelfTestIndirect / GISelfTestHashKey /
// GISelfTestQuant / GISelfTestOcta of the first full run; printed in the summaries so that a
// failure can be reproduced.
inline constexpr uint32_t kGISelfTestDefaultSeed = 0x5EED4A5u;

struct GISelfTestResult
{
    std::string name;                 // GISelfTestSubgroupConfig, GISelfTestScan, ...
    bool passed{false};
    std::string summary;              // one line
    std::vector<std::string> details; // one line per configuration / case / batch
    std::string failure;              // first failure (empty iff passed); body of the init failure message
};

// What the tests need from SSRCGIPass. References must stay valid during the call.
struct GISelfTestContext
{
    Device &device;
    GIResources &resources;
    const GIBarriers &barriers;
    const GIConfig &config;
    // Pipeline layout identically defined to every GI pipeline's (SSRCGIPass::descriptorBindLayout).
    VkPipelineLayout descriptorBindLayout;
    ComputePipeline &generateDispatchIndirect; // GIKernel::GENERATE_DISPATCH_INDIRECT
    ComputePipeline &scanSum;                  // GIKernel::SCAN_SUM
};

// Single tests. They throw only for Vulkan / pipeline creation failures; mismatches are
// reported in the result.
GISelfTestResult giSelfTestSubgroupConfig(const GISelfTestContext &ctx);
GISelfTestResult giSelfTestScan(const GISelfTestContext &ctx, uint32_t seed);
GISelfTestResult giSelfTestIndirect(const GISelfTestContext &ctx, uint32_t seed);
GISelfTestResult giSelfTestHashKey(const GISelfTestContext &ctx, uint32_t seed);
GISelfTestResult giSelfTestQuant(const GISelfTestContext &ctx, uint32_t seed);
GISelfTestResult giSelfTestOcta(const GISelfTestContext &ctx, uint32_t seed);
GISelfTestResult giSelfTestUniformEcho(const GISelfTestContext &ctx);

// Full suite in the order above, with the state save / restore described at the top. An
// exception inside one test becomes a failed result for that test; the restore always runs.
std::vector<GISelfTestResult> giRunSelfTests(const GISelfTestContext &ctx, uint32_t seed = kGISelfTestDefaultSeed);
