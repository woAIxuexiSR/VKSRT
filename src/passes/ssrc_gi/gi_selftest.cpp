#include "gi_selftest.h"

#include "gi_cpu_ref.h"
#include "gi_shared.h"
#include "gi_uniforms.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
// =============================================================================================
// g_SelfTestBuffer layout (uint offsets)
// =============================================================================================
//   [0, kEchoBase)                       subgroup records, one region per configuration
//   [kEchoBase, + ECHO_WORD_COUNT)       GIUniformEcho output
constexpr uint32_t kSubgroupThreadsPerConfig = 1024; // invocations dispatched per configuration
constexpr uint32_t kSubgroupRecordUints = 2;          // WaveGetLaneCount(), WaveActiveCountBits(true)
constexpr uint32_t kSubgroupRegionUints = kSubgroupThreadsPerConfig * kSubgroupRecordUints;

// One entry per subgroup configuration GI uses (thread group classes of gi_kernels.h).
struct GISubgroupConfig
{
    const char *name;  // entry point
    const char *shape; // thread group shape
    GIKernel kernel;
    uint32_t threadsPerGroup;
};

constexpr GISubgroupConfig kGISubgroupConfigs[] = {
    {"GISelfTestSubgroup1D32", "32 x 1", GIKernel::SELF_TEST_SUBGROUP_1D32, 32},
    {"GISelfTestSubgroup1D256", "256 x 1", GIKernel::SELF_TEST_SUBGROUP_1D256, 256},
    {"GISelfTestSubgroup1D64", "64 x 1", GIKernel::SELF_TEST_SUBGROUP_1D64, 64},
    {"GISelfTestSubgroup2D16", "16 x 16", GIKernel::SELF_TEST_SUBGROUP_2D16, 256},
    {"GISelfTestSubgroup2D8", "8 x 8", GIKernel::SELF_TEST_SUBGROUP_2D8, 64},
};
constexpr uint32_t kSubgroupConfigCount =
    static_cast<uint32_t>(sizeof(kGISubgroupConfigs) / sizeof(kGISubgroupConfigs[0]));

constexpr uint32_t kEchoBase = kSubgroupConfigCount * kSubgroupRegionUints;
static_assert(kEchoBase + GI_SELFTEST_ECHO_WORD_COUNT <= GI_SELFTEST_BUFFER_UINTS,
              "self-test regions must fit g_SelfTestBuffer (GI_SELFTEST_BUFFER_UINTS)");

// GISelfTestHashKey and GISelfTestQuant run after the tests above and reuse the buffer from 0:
//   GISelfTestHashKey   [0, kHashKeyOutputBase)                  input cases (8 uints each)
//                       [kHashKeyOutputBase, kHashKeyRegionUints) outputs (7 uints each)
//   GISelfTestQuant     [0, 4 S)                                 sample records, S <= kQuantMaxRecords
//                       [4 S, 7 S)                               quantized records
//                       [kQuantCellOutputBase, + 4 K)            recovered cells, K <= kQuantMaxCells
constexpr uint32_t kHashKeyCasesPerBatch = 512;
constexpr uint32_t kHashKeyUniqueCases = 384; // the rest repeat earlier cases of the batch
constexpr uint32_t kHashKeyOutputBase = kHashKeyCasesPerBatch * GI_SELFTEST_HASHKEY_INPUT_UINTS;
constexpr uint32_t kHashKeyRegionUints = kHashKeyOutputBase + kHashKeyCasesPerBatch * GI_SELFTEST_HASHKEY_OUTPUT_UINTS;
static_assert(kHashKeyRegionUints <= GI_SELFTEST_BUFFER_UINTS, "GISelfTestHashKey must fit g_SelfTestBuffer");
static_assert(kHashKeyUniqueCases > 0 && kHashKeyUniqueCases < kHashKeyCasesPerBatch, "unique cases and repeats");

constexpr uint32_t kQuantMaxRecords = 1024;
// Compact update_cell_value_X cells [0, kQuantMaxCells) GISelfTestQuant accumulates into; saved
// and restored by giRunSelfTests (2 tiles of 64 cells).
constexpr uint32_t kQuantMaxCells = 128;
constexpr uint32_t kQuantCellOutputBase =
    kQuantMaxRecords * (GI_SELFTEST_QUANT_RECORD_UINTS + GI_SELFTEST_QUANT_QUANTIZED_UINTS);
constexpr uint32_t kQuantRegionUints = kQuantCellOutputBase + kQuantMaxCells * GI_SELFTEST_QUANT_CELL_UINTS;
static_assert(kQuantRegionUints <= GI_SELFTEST_BUFFER_UINTS, "GISelfTestQuant must fit g_SelfTestBuffer");
constexpr VkDeviceSize kQuantCellBytes = VkDeviceSize(GI_SELFTEST_QUANT_CELL_UINTS) * sizeof(uint32_t);

constexpr bool subgroupConfigsValid()
{
    for (const GISubgroupConfig &c : kGISubgroupConfigs)
    {
        if (c.threadsPerGroup == 0 || kSubgroupThreadsPerConfig % c.threadsPerGroup != 0)
            return false;
    }
    return true;
}
static_assert(subgroupConfigsValid(), "every configuration dispatches whole workgroups");
// Same creation parameters as the GI kernels of each class: full subgroups exactly
// for the 1D configurations.
static_assert(giKernelInfo(GIKernel::SELF_TEST_SUBGROUP_1D32).fullSubgroups &&
                  giKernelInfo(GIKernel::SELF_TEST_SUBGROUP_1D256).fullSubgroups &&
                  giKernelInfo(GIKernel::SELF_TEST_SUBGROUP_1D64).fullSubgroups &&
                  !giKernelInfo(GIKernel::SELF_TEST_SUBGROUP_2D16).fullSubgroups &&
                  !giKernelInfo(GIKernel::SELF_TEST_SUBGROUP_2D8).fullSubgroups,
              "self-test kernel classes must match the GI kernels they stand for");

// Fill values of regions a kernel is expected to overwrite (or to leave alone).
constexpr uint32_t kUnwritten = 0xFFFFFFFFu;       // subgroup / echo regions (a NaN, never a pattern word)
constexpr uint32_t kScanSentinel = 0xA5A5A5A5u;    // probe_update_ray_offsets and the scan total
constexpr uint32_t kScanTailMarker = 0x00C0FFEEu;  // probe_update_ray_counts[n, length): must not be summed
constexpr uint32_t kIndirectSentinel = 0xCDCDCDCDu; // gIndirectArgs slots no request writes

constexpr const char *kCounterNames[] = {
#define GI_X(name) #name,
    GI_COUNTER_LIST(GI_X)
#undef GI_X
};
static_assert(sizeof(kCounterNames) / sizeof(kCounterNames[0]) == GI_COUNTER_ENUM_COUNT, "one name per GICounter");

constexpr const char *kSlotNames[] = {
#define GI_X(name) #name,
    GI_INDIRECT_SLOT_LIST(GI_X)
#undef GI_X
};
static_assert(sizeof(kSlotNames) / sizeof(kSlotNames[0]) == GI_INDIRECT_SLOT_ENUM_COUNT, "one name per GIIndirectSlot");

// =============================================================================================
// Helpers
// =============================================================================================
std::string hex32(uint32_t v)
{
    char s[16];
    std::snprintf(s, sizeof(s), "0x%08x", v);
    return s;
}

std::string counterName(uint32_t c)
{
    if (c == GI_GDI_NONE)
        return "none";
    return c < GI_COUNTER_ENUM_COUNT ? kCounterNames[c] : "counter " + std::to_string(c);
}

std::string slotName(uint32_t s)
{
    return s < GI_INDIRECT_SLOT_ENUM_COUNT ? kSlotNames[s] : "slot " + std::to_string(s);
}

// "{32: 1024}" (value: number of invocations).
std::string histogramText(const std::map<uint32_t, uint32_t> &histogram)
{
    std::string out = "{";
    for (const auto &entry : histogram)
    {
        if (out.size() > 1)
            out += ", ";
        out += std::to_string(entry.first) + ": " + std::to_string(entry.second);
    }
    return out + "}";
}

// Records `record` into a one-time command buffer and submits it; returns after the queue went
// idle (Device::endSingleTimeCommands). The leading FULL barrier orders it after every earlier
// submission on the queue (staging uploads, previous frames); the GI descriptor set of parity
// kGISelfTestParity is bound once, as recordCommand does for a frame.
template <typename Record>
void submitOneTime(const GISelfTestContext &ctx, Record &&record)
{
    VkCommandBuffer cmd = ctx.device.beginSingleTimeCommands();
    try
    {
        ctx.barriers.full(cmd);
        const VkDescriptorSet set = ctx.resources.getDescriptorSet(kGISelfTestParity);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx.descriptorBindLayout, 0, 1, &set, 0,
                                nullptr);
        record(cmd);
    }
    catch (...)
    {
        vkEndCommandBuffer(cmd);
        vkFreeCommandBuffers(ctx.device.getDevice(), ctx.device.getCommandPool(), 1, &cmd);
        throw;
    }
    ctx.device.endSingleTimeCommands(cmd);
}

// vkCmdUpdateBuffer in chunks of at most 65536 bytes (its dataSize limit). bytes and dstOffset
// must be multiples of 4.
void recordUpload(VkCommandBuffer cmd, VkBuffer dst, VkDeviceSize dstOffset, const void *data, VkDeviceSize bytes)
{
    constexpr VkDeviceSize kMaxUpdateBytes = 65536;
    const uint8_t *src = static_cast<const uint8_t *>(data);
    for (VkDeviceSize done = 0; done < bytes; done += kMaxUpdateBytes)
        vkCmdUpdateBuffer(cmd, dst, dstOffset + done, std::min(kMaxUpdateBytes, bytes - done), src + done);
}

const uint32_t *readbackWords(const GIReadbackBuffer &readback)
{
    return static_cast<const uint32_t *>(readback.data());
}

uint32_t uniformU32(std::mt19937 &rng, uint32_t lo, uint32_t hi)
{
    return std::uniform_int_distribution<uint32_t>(lo, hi)(rng);
}

uint32_t randomU32(std::mt19937 &rng)
{
    return static_cast<uint32_t>(rng());
}

GISelfTestResult exceptionResult(const char *name, const std::exception &e)
{
    GISelfTestResult result;
    result.name = name;
    result.passed = false;
    result.failure = std::string("exception: ") + e.what();
    result.summary = "FAILED: " + result.failure;
    return result;
}

// =============================================================================================
// State backup for giRunSelfTests: GPU copies of what GISelfTestScan, GISelfTestIndirect and
// GISelfTestQuant overwrite (whole buffers, or the leading bytes a test uses), restored after
// the suite.
// =============================================================================================
class GISelfTestStateBackup
{
public:
    explicit GISelfTestStateBackup(const GISelfTestContext &_ctx) : ctx(_ctx)
    {
        struct Range
        {
            GIBuf id;
            VkDeviceSize bytes; // VK_WHOLE_SIZE: the whole buffer
        };
        const Range ranges[] = {
            {GIBuf::COUNTERS, VK_WHOLE_SIZE},
            {GIBuf::INDIRECT_ARGS, VK_WHOLE_SIZE},
            {GIBuf::PROBE_UPDATE_RAY_COUNTS, VK_WHOLE_SIZE},
            {GIBuf::PROBE_UPDATE_RAY_OFFSETS, VK_WHOLE_SIZE},
            // GISelfTestQuant: compact cells [0, kQuantMaxCells) (zero between frames, as
            // SSRC_FilterHashGrids clears the cells it reads).
            {GIBuf::HASH_UPDATE_CELL_VALUE_X, VkDeviceSize(kQuantMaxCells) * kQuantCellBytes},
        };
        VkDeviceSize total = 0;
        for (const Range &r : ranges)
        {
            StorageBufferResource &buffer = ctx.resources.buffer(r.id);
            const VkDeviceSize bytes = std::min(r.bytes, buffer.getSize());
            entries.push_back({&buffer, total, bytes});
            total += bytes;
        }
        storage = std::make_unique<StorageBufferResource>(
            ctx.device, total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        copy(true);
    }

    void restore() { copy(false); }

private:
    struct Entry
    {
        StorageBufferResource *buffer;
        VkDeviceSize offset; // in storage
        VkDeviceSize bytes;  // copied from offset 0 of buffer
    };

    void copy(bool save)
    {
        submitOneTime(ctx, [&](VkCommandBuffer cmd) {
            for (const Entry &e : entries)
            {
                if (save)
                    ctx.barriers.copyBuffer(cmd, e.buffer->getBuffer(), storage->getBuffer(), e.bytes, 0, e.offset);
                else
                    ctx.barriers.copyBuffer(cmd, storage->getBuffer(), e.buffer->getBuffer(), e.bytes, e.offset, 0);
            }
            ctx.barriers.full(cmd);
        });
    }

    const GISelfTestContext &ctx;
    std::vector<Entry> entries;
    std::unique_ptr<StorageBufferResource> storage;
};
} // namespace

// =============================================================================================
// GISelfTestSubgroupConfig
// =============================================================================================
GISelfTestResult giSelfTestSubgroupConfig(const GISelfTestContext &ctx)
{
    GISelfTestResult result;
    result.name = "GISelfTestSubgroupConfig";

    std::array<std::unique_ptr<ComputePipeline>, kSubgroupConfigCount> pipelines;
    for (uint32_t i = 0; i < kSubgroupConfigCount; ++i)
        pipelines[i] = giCreateComputePipeline(ctx.device, ctx.resources, kGISubgroupConfigs[i].kernel);

    StorageBufferResource &selfTest = ctx.resources.buffer(GIBuf::SELF_TEST);
    const VkDeviceSize regionBytes = VkDeviceSize(kEchoBase) * sizeof(uint32_t);
    GIReadbackBuffer readback(ctx.device, regionBytes);

    submitOneTime(ctx, [&](VkCommandBuffer cmd) {
        ctx.barriers.fillBuffer(cmd, selfTest.getBuffer(), 0, regionBytes, kUnwritten);
        ctx.barriers.tc(cmd);
        // Disjoint output regions: no barrier needed between the dispatches.
        for (uint32_t i = 0; i < kSubgroupConfigCount; ++i)
        {
            GIPushConstants pc{};
            pc.arg0 = i * kSubgroupRegionUints;
            pipelines[i]->bindPipeline(cmd);
            pipelines[i]->pushConstants(cmd, &pc);
            ctx.barriers.dispatch(cmd, kSubgroupThreadsPerConfig / kGISubgroupConfigs[i].threadsPerGroup);
        }
        ctx.barriers.ct(cmd);
        ctx.barriers.copyBuffer(cmd, selfTest.getBuffer(), readback.getBuffer(), regionBytes);
        ctx.barriers.hostRead(cmd);
    });

    const uint32_t *words = readbackWords(readback);
    std::string recorded2D; // WaveActiveCountBits of the configurations without full subgroups
    std::string fullNames;
    for (uint32_t i = 0; i < kSubgroupConfigCount; ++i)
    {
        const GISubgroupConfig &config = kGISubgroupConfigs[i];
        const bool full = giKernelInfo(config.kernel).fullSubgroups;
        const std::string label = std::string(config.name) + " (" + config.shape + ", requiredSubgroupSize " +
                                  std::to_string(WAVE_SIZE) + (full ? ", full subgroups)" : ")");
        const uint32_t *records = words + i * kSubgroupRegionUints;

        std::map<uint32_t, uint32_t> laneCounts;
        std::map<uint32_t, uint32_t> activeCounts;
        uint32_t missing = 0;
        std::string firstFailure;
        for (uint32_t t = 0; t < kSubgroupThreadsPerConfig; ++t)
        {
            const uint32_t laneCount = records[2 * t + 0];
            const uint32_t activeLanes = records[2 * t + 1];
            const std::string where = label + ": invocation " + std::to_string(t % config.threadsPerGroup) +
                                      " (SV_GroupIndex) of workgroup " + std::to_string(t / config.threadsPerGroup);
            std::string failure;
            if (laneCount == kUnwritten && activeLanes == kUnwritten)
            {
                ++missing;
                failure = where + " wrote no record";
            }
            else
            {
                ++laneCounts[laneCount];
                ++activeCounts[activeLanes];
                if (laneCount != WAVE_SIZE)
                    failure = where + " observed WaveGetLaneCount() = " + std::to_string(laneCount) + ", required " +
                              std::to_string(WAVE_SIZE);
                else if (full && activeLanes != WAVE_SIZE)
                    failure = where + " observed WaveActiveCountBits(true) = " + std::to_string(activeLanes) +
                              ", required " + std::to_string(WAVE_SIZE) + " (full subgroup)";
            }
            if (!failure.empty() && firstFailure.empty())
                firstFailure = failure;
        }

        std::string line = label + ": " + std::to_string(kSubgroupThreadsPerConfig / config.threadsPerGroup) +
                           " workgroups x " + std::to_string(config.threadsPerGroup) +
                           " invocations; WaveGetLaneCount() " + histogramText(laneCounts) +
                           "; WaveActiveCountBits(true) " + histogramText(activeCounts) +
                           (full ? " (required 32)" : " (recorded only)");
        if (missing != 0)
            line += "; " + std::to_string(missing) + " invocations wrote no record";
        if (!firstFailure.empty())
        {
            line += "  FAILED";
            if (result.failure.empty())
                result.failure = firstFailure;
        }
        result.details.push_back(line);

        const std::string shortName = std::string(config.name).substr(std::strlen("GISelfTestSubgroup"));
        if (full)
            fullNames += (fullNames.empty() ? "" : ", ") + shortName;
        else
            recorded2D += (recorded2D.empty() ? "" : ", ") + shortName + " " + histogramText(activeCounts);
    }

    result.passed = result.failure.empty();
    if (result.passed)
        result.summary = "WaveGetLaneCount() == " + std::to_string(WAVE_SIZE) + " in all " +
                         std::to_string(kSubgroupConfigCount) + " configurations; WaveActiveCountBits(true) == " +
                         std::to_string(WAVE_SIZE) + " in the full-subgroup ones (" + fullNames +
                         "); recorded WaveActiveCountBits(true) for " + recorded2D;
    else
        result.summary = "FAILED: " + result.failure;
    return result;
}

// =============================================================================================
// GISelfTestScan
// =============================================================================================
namespace
{
enum class GIScanValues
{
    Rays,     // uniform in [0, SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE]
    RayWaves, // multiples of WAVE_SIZE in [0, SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE] (real counts)
    Zero,     // all 0
    Full32,   // uniform uint32: the sum wraps around like the GPU's uint arithmetic
    Max,      // all 0xFFFFFFFF
};

const char *scanValuesName(GIScanValues v)
{
    switch (v)
    {
    case GIScanValues::Rays:
        return "random in [0, 128]";
    case GIScanValues::RayWaves:
        return "random multiples of 32 in [0, 128]";
    case GIScanValues::Zero:
        return "all 0";
    case GIScanValues::Full32:
        return "random 32-bit (wraps)";
    case GIScanValues::Max:
        return "all 0xFFFFFFFF (wraps)";
    }
    return "?";
}

uint32_t scanValue(std::mt19937 &rng, GIScanValues v)
{
    switch (v)
    {
    case GIScanValues::Rays:
        return uniformU32(rng, 0, SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE);
    case GIScanValues::RayWaves:
        return WAVE_SIZE * uniformU32(rng, 0, SSRC_MAX_NUM_UPDATE_RAY_PER_PROBE / WAVE_SIZE);
    case GIScanValues::Zero:
        return 0;
    case GIScanValues::Full32:
        return randomU32(rng);
    case GIScanValues::Max:
        return 0xFFFFFFFFu;
    }
    return 0;
}

// "max_num_probes + 2" style label of an element count.
std::string scanLengthLabel(uint64_t n, uint32_t maxProbes, uint32_t length)
{
    std::string label = "n = " + std::to_string(n);
    if (n == maxProbes)
        label += " (max_num_probes)";
    else if (n > maxProbes && n <= uint64_t(maxProbes) + 2)
        label += " (max_num_probes + " + std::to_string(n - maxProbes) + ")";
    else if (n + 1 == maxProbes)
        label += " (max_num_probes - 1)";
    if (n > length)
        label += ", above the buffer length " + std::to_string(length) + ": scans " + std::to_string(length);
    return label;
}
} // namespace

GISelfTestResult giSelfTestScan(const GISelfTestContext &ctx, uint32_t seed)
{
    GISelfTestResult result;
    result.name = "GISelfTestScan";

    StorageBufferResource &counts = ctx.resources.buffer(GIBuf::PROBE_UPDATE_RAY_COUNTS);
    StorageBufferResource &offsets = ctx.resources.buffer(GIBuf::PROBE_UPDATE_RAY_OFFSETS);
    StorageBufferResource &counters = ctx.resources.buffer(GIBuf::COUNTERS);
    // GIScanSum clamps n to the shorter of the two bound buffers.
    const uint32_t length = static_cast<uint32_t>(std::min(counts.getSize(), offsets.getSize()) / sizeof(uint32_t));
    const uint32_t maxProbes = ctx.config.maxNumProbes;
    const VkDeviceSize totalOffset = VkDeviceSize(GI_COUNTER_PROBE_UPDATE_RAY_REDUCE_COUNT) * sizeof(uint32_t);

    struct ScanCase
    {
        uint64_t n; // GIScanSum element count (push constant arg0, may exceed the buffers)
        GIScanValues values;
    };
    const ScanCase cases[] = {
        {0, GIScanValues::Rays},
        {1, GIScanValues::Rays},
        {31, GIScanValues::Rays},
        {32, GIScanValues::Rays},
        {33, GIScanValues::Rays},
        {GI_SCAN_THREADS - 1, GIScanValues::Rays},
        {GI_SCAN_THREADS, GIScanValues::Rays},
        {GI_SCAN_THREADS + 1, GIScanValues::Rays},
        {3 * GI_SCAN_THREADS + 17, GIScanValues::Full32},
        {uint64_t(maxProbes) - 1, GIScanValues::RayWaves},
        {maxProbes, GIScanValues::RayWaves},
        {maxProbes, GIScanValues::Rays},
        {uint64_t(maxProbes) + 1, GIScanValues::Rays},
        {uint64_t(maxProbes) + 2, GIScanValues::Rays},
        {uint64_t(maxProbes) + 2, GIScanValues::RayWaves},
        {uint64_t(maxProbes) + 2, GIScanValues::Zero},
        {uint64_t(maxProbes) + 2, GIScanValues::Full32},
        {uint64_t(maxProbes) + 2, GIScanValues::Max},
        {uint64_t(length) + 1000, GIScanValues::Rays},
    };

    // Offsets [0, length), then the scan total.
    GIReadbackBuffer readback(ctx.device, (VkDeviceSize(length) + 1) * sizeof(uint32_t));
    std::mt19937 rng(seed);
    uint32_t caseIndex = 0;
    for (const ScanCase &c : cases)
    {
        ++caseIndex;
        const uint32_t pushN = static_cast<uint32_t>(std::min<uint64_t>(c.n, std::numeric_limits<uint32_t>::max()));
        const uint32_t n = std::min(pushN, length);

        std::vector<uint32_t> input(length, kScanTailMarker);
        for (uint32_t i = 0; i < n; ++i)
            input[i] = scanValue(rng, c.values);
        std::vector<uint32_t> expected(n);
        const uint32_t expectedTotal = giExclusiveScan(input.data(), expected.data(), n);

        submitOneTime(ctx, [&](VkCommandBuffer cmd) {
            recordUpload(cmd, counts.getBuffer(), 0, input.data(), VkDeviceSize(length) * sizeof(uint32_t));
            ctx.barriers.fillBuffer(cmd, offsets.getBuffer(), 0, VK_WHOLE_SIZE, kScanSentinel);
            ctx.barriers.fillBuffer(cmd, counters.getBuffer(), totalOffset, sizeof(uint32_t), kScanSentinel);
            ctx.barriers.tc(cmd);
            giRecordScanSum(cmd, ctx.scanSum, ctx.barriers, pushN);
            ctx.barriers.ct(cmd);
            ctx.barriers.copyBuffer(cmd, offsets.getBuffer(), readback.getBuffer(),
                                    VkDeviceSize(length) * sizeof(uint32_t));
            ctx.barriers.copyBuffer(cmd, counters.getBuffer(), readback.getBuffer(), sizeof(uint32_t), totalOffset,
                                    VkDeviceSize(length) * sizeof(uint32_t));
            ctx.barriers.hostRead(cmd);
        });

        const uint32_t *words = readbackWords(readback);
        const std::string label = "case " + std::to_string(caseIndex) + ", " + scanLengthLabel(c.n, maxProbes, length) +
                                  ", values " + scanValuesName(c.values);
        std::string failure;
        uint32_t mismatches = 0;
        for (uint32_t i = 0; i < length; ++i)
        {
            const uint32_t want = i < n ? expected[i] : kScanSentinel;
            if (words[i] == want)
                continue;
            if (mismatches++ == 0)
                failure = label + ": probe_update_ray_offsets[" + std::to_string(i) + "] = " + std::to_string(words[i]) +
                          (i < n ? ", expected the exclusive prefix " + std::to_string(want)
                                 : ", expected the untouched fill " + hex32(want) + " (index >= n)");
        }
        const uint32_t total = words[length];
        if (total != expectedTotal && failure.empty())
            failure = label + ": PROBE_UPDATE_RAY_REDUCE_COUNT = " + std::to_string(total) + ", expected " +
                      std::to_string(expectedTotal);
        if (mismatches > 1)
            failure += " (" + std::to_string(mismatches) + " mismatching offsets)";

        std::string line = label + ": total " + std::to_string(total);
        if (n > 0)
            line += ", offsets[n - 1] + counts[n - 1] = " + std::to_string(uint32_t(words[n - 1] + input[n - 1]));
        line += failure.empty() ? "  OK" : "  FAILED";
        result.details.push_back(line);
        if (!failure.empty() && result.failure.empty())
            result.failure = failure;
    }

    result.passed = result.failure.empty();
    if (result.passed)
        result.summary = std::to_string(caseIndex) + " cases (lengths up to max_num_probes + 2 = " +
                         std::to_string(uint64_t(maxProbes) + 2) + ", buffer length " + std::to_string(length) +
                         ") equal giExclusiveScan; offsets past n untouched; seed " + hex32(seed);
    else
        result.summary = "FAILED: " + result.failure;
    return result;
}

// =============================================================================================
// GISelfTestIndirect
// =============================================================================================
namespace
{
using GICounterArray = std::array<uint32_t, GI_COUNTER_COUNT>;
using GIIndirectArray = std::array<GIDispatchIndirectCommand, GI_INDIRECT_SLOT_COUNT>;

// CPU model of one GIGenerateDispatchIndirect dispatch (gi_gbuffer.slang): clamp + write back,
// indirect arguments (giGenerateDispatchIndirect), copy, clear, in this order.
void applyIndirectRequest(const GIIndirectArgsRequest &r, GICounterArray &counters, GIIndirectArray &args)
{
    const GIIndirectArgsRef ref = giGenerateDispatchIndirect(counters[r.sourceCounter], r.limit, r.threadsPerGroup);
    counters[r.sourceCounter] = ref.clampedCount;
    args[r.slot] = {ref.threadGroupCountX, ref.threadGroupCountY, ref.threadGroupCountZ, 0u};
    if (r.copyTarget != GI_GDI_NONE)
        counters[r.copyTarget] = counters[r.copySource == GI_GDI_NONE ? r.sourceCounter : r.copySource];
    if (r.clearTarget != GI_GDI_NONE)
        counters[r.clearTarget] = 0u;
}

std::string describeRequest(const GIIndirectArgsRequest &r, uint32_t count)
{
    std::string s = counterName(r.sourceCounter) + " = " + std::to_string(count) + " -> " + slotName(r.slot) +
                    ", limit " + std::to_string(r.limit) + ", " + std::to_string(r.threadsPerGroup) + " threads/group";
    if (r.copyTarget != GI_GDI_NONE)
        s += ", copy " + counterName(r.copySource == GI_GDI_NONE ? r.sourceCounter : r.copySource) + " -> " +
             counterName(r.copyTarget);
    if (r.clearTarget != GI_GDI_NONE)
        s += ", clear " + counterName(r.clearTarget);
    return s;
}

struct GIIndirectBatch
{
    std::string name;
    GICounterArray initialCounters{};
    std::vector<GIIndirectArgsRequest> requests;
};

GIIndirectArgsRequest makeRequest(uint32_t source, uint32_t slot, uint32_t limit, uint32_t threadsPerGroup = WAVE_SIZE,
                                  uint32_t copyTarget = GI_GDI_NONE, uint32_t copySource = GI_GDI_NONE,
                                  uint32_t clearTarget = GI_GDI_NONE)
{
    GIIndirectArgsRequest r{};
    r.sourceCounter = source;
    r.slot = slot;
    r.limit = limit;
    r.threadsPerGroup = threadsPerGroup;
    r.copyTarget = copyTarget;
    r.copySource = copySource;
    r.clearTarget = clearTarget;
    return r;
}

// Hand-picked boundaries, using the real limits of this configuration.
GIIndirectBatch edgeCaseBatch(const GISelfTestContext &ctx)
{
    const uint32_t rayLimit = ctx.resources.getRayQueueCapacity();
    const uint32_t probeRayLimit = ctx.config.maxNumProbeUpdateRays;
    const uint32_t tileLimit = ctx.config.hashGridMaxNumTiles;
    const uint32_t exactGroups = 65536u * WAVE_SIZE; // the workgroup count limit: exactly 65536 workgroups

    GIIndirectBatch batch;
    batch.name = "edge cases";
    for (uint32_t i = 0; i < GI_COUNTER_COUNT; ++i)
        batch.initialCounters[i] = 1000u + i; // distinct values for counters nobody writes
    GICounterArray &c = batch.initialCounters;
    std::vector<GIIndirectArgsRequest> &q = batch.requests;
    uint32_t slot = 0;

    c[GI_COUNTER_RAY_COUNT] = 0;
    q.push_back(makeRequest(GI_COUNTER_RAY_COUNT, slot++, 100)); // 0 items -> 0 groups
    c[GI_COUNTER_RAY_TO_TRACE_COUNT_1] = 1;
    q.push_back(makeRequest(GI_COUNTER_RAY_TO_TRACE_COUNT_1, slot++, 100)); // 1 -> 1 group
    c[GI_COUNTER_LIGHT_GRID_LIST_ALLOCATOR] = 32;                          // 32 -> 1 group, then cleared
    q.push_back(makeRequest(GI_COUNTER_LIGHT_GRID_LIST_ALLOCATOR, slot++, 100, WAVE_SIZE, GI_GDI_NONE, GI_GDI_NONE,
                            GI_COUNTER_LIGHT_GRID_LIST_ALLOCATOR));
    c[GI_COUNTER_HASH_FREE_TILE_COUNT] = 33;
    q.push_back(makeRequest(GI_COUNTER_HASH_FREE_TILE_COUNT, slot++, 100)); // 33 -> 2 groups
    // Ray limit: clamp to the ray queue capacity and copy to RAY_COUNT (Stage 1 DI_SSRT generate).
    c[GI_COUNTER_RAY_TO_TRACE_COUNT_0] = rayLimit + 5u;
    q.push_back(makeRequest(GI_COUNTER_RAY_TO_TRACE_COUNT_0, slot++, rayLimit, WAVE_SIZE, GI_COUNTER_RAY_COUNT));
    // Probe update ray limit.
    c[GI_COUNTER_PROBE_ALL_UPDATE_RAY_COUNT] = probeRayLimit + 77u;
    q.push_back(makeRequest(GI_COUNTER_PROBE_ALL_UPDATE_RAY_COUNT, slot++, probeRayLimit));
    // No uint overflow in ceil(count / group size).
    c[GI_COUNTER_HASH_UPDATE_TILE_COUNT] = 0xFFFFFFFFu;
    q.push_back(makeRequest(GI_COUNTER_HASH_UPDATE_TILE_COUNT, slot++, 0xFFFFFFFFu));
    c[GI_COUNTER_DEBUG_VISUALIZE_RAY_COUNT] = 0xFFFFFFFFu;
    q.push_back(makeRequest(GI_COUNTER_DEBUG_VISUALIZE_RAY_COUNT, slot++, 0xFFFFFFFFu, 1));
    c[GI_COUNTER_ADAPTIVE_PROBE_COUNT] = 5000;
    q.push_back(makeRequest(GI_COUNTER_ADAPTIVE_PROBE_COUNT, slot++, 0)); // limit 0 -> 0 groups
    // PR_SAMPLE_LIGHT generate pattern: copy another counter (HASH_ACTIVE_TILE_COUNT_1) into ..._BEFORE_ALLOC.
    c[GI_COUNTER_STAT_TILE_ALLOC_FAILED] = 7;
    c[GI_COUNTER_HASH_ACTIVE_TILE_COUNT_1] = 999;
    q.push_back(makeRequest(GI_COUNTER_STAT_TILE_ALLOC_FAILED, slot++, 3, 1, GI_COUNTER_HASH_ACTIVE_TILE_COUNT_BEFORE_ALLOC,
                            GI_COUNTER_HASH_ACTIVE_TILE_COUNT_1));
    // Copy and clear of the same counter: the clear is the last write.
    c[GI_COUNTER_PROBE_HIT_SHADE_COUNT] = 64;
    q.push_back(makeRequest(GI_COUNTER_PROBE_HIT_SHADE_COUNT, slot++, rayLimit, WAVE_SIZE,
                            GI_COUNTER_STAT_NONFINITE_PIXELS, GI_GDI_NONE, GI_COUNTER_STAT_NONFINITE_PIXELS));
    // Exactly 65536 workgroups, and one item more than the limit.
    c[GI_COUNTER_STAT_RAYS_REQUESTED] = exactGroups;
    q.push_back(makeRequest(GI_COUNTER_STAT_RAYS_REQUESTED, slot++, exactGroups));
    c[GI_COUNTER_PROBE_UPDATE_RAY_REDUCE_COUNT] = exactGroups + 1u;
    q.push_back(makeRequest(GI_COUNTER_PROBE_UPDATE_RAY_REDUCE_COUNT, slot++, exactGroups));
    // One workgroup per item (HG_FILTER), limited by hash_grid_max_num_tiles.
    c[GI_COUNTER_HASH_ACTIVE_TILE_COUNT_0] = tileLimit + 3u;
    q.push_back(makeRequest(GI_COUNTER_HASH_ACTIVE_TILE_COUNT_0, slot++, tileLimit, 1));
    c[GI_COUNTER_STAT_PROBE_RAYS_REQUESTED] = 31;
    q.push_back(makeRequest(GI_COUNTER_STAT_PROBE_RAYS_REQUESTED, slot++, 31));
    return batch;
}

uint32_t randomCounterValue(std::mt19937 &rng, uint32_t rayLimit)
{
    switch (uniformU32(rng, 0, 5))
    {
    case 0:
        return 0;
    case 1:
        return uniformU32(rng, 1, 64);
    case 2:
        return uniformU32(rng, 0, 1u << 20);
    case 3:
        return uniformU32(rng, 0, rayLimit > 0x3FFFFFFFu ? 0xFFFFFFFFu : 4u * rayLimit);
    case 4:
        return 0xFFFFFFFFu;
    default:
        return randomU32(rng);
    }
}

// Random requests; `model` is the CPU state before each request, so limits can be picked
// relative to the current count (exact fit, one below, one above).
GIIndirectBatch randomBatch(const GISelfTestContext &ctx, std::mt19937 &rng, uint32_t index, uint32_t requestCount)
{
    const uint32_t rayLimit = ctx.resources.getRayQueueCapacity();
    GIIndirectBatch batch;
    batch.name = "random batch " + std::to_string(index);
    for (uint32_t i = 0; i < GI_COUNTER_COUNT; ++i)
        batch.initialCounters[i] = randomCounterValue(rng, rayLimit);

    GICounterArray model = batch.initialCounters;
    GIIndirectArray args{};
    for (uint32_t k = 0; k < requestCount; ++k)
    {
        GIIndirectArgsRequest r{};
        r.sourceCounter = uniformU32(rng, 0, GI_COUNTER_ENUM_COUNT - 1);
        r.slot = uniformU32(rng, 0, GI_INDIRECT_SLOT_ENUM_COUNT - 1);
        const uint32_t current = model[r.sourceCounter];
        switch (uniformU32(rng, 0, 9))
        {
        case 0:
            r.limit = 0;
            break;
        case 1:
            r.limit = 1;
            break;
        case 2:
            r.limit = current;
            break;
        case 3:
            r.limit = current == 0 ? 0 : current - 1;
            break;
        case 4:
            r.limit = current == 0xFFFFFFFFu ? current : current + 1;
            break;
        case 5:
            r.limit = rayLimit;
            break;
        case 6:
            r.limit = ctx.config.maxNumProbeUpdateRays;
            break;
        case 7:
            r.limit = ctx.config.hashGridMaxNumTiles;
            break;
        case 8:
            r.limit = 0xFFFFFFFFu;
            break;
        default:
            r.limit = randomU32(rng);
            break;
        }
        switch (uniformU32(rng, 0, 7))
        {
        case 0:
            r.threadsPerGroup = 1;
            break;
        case 1:
            r.threadsPerGroup = uniformU32(rng, 1, 1024);
            break;
        case 2:
            r.threadsPerGroup = 0xFFFFFFFFu;
            break;
        default:
            r.threadsPerGroup = WAVE_SIZE;
            break;
        }
        r.copyTarget = uniformU32(rng, 0, 9) < 4 ? uniformU32(rng, 0, GI_COUNTER_ENUM_COUNT - 1) : GI_GDI_NONE;
        r.copySource = uniformU32(rng, 0, 1) == 0 ? uniformU32(rng, 0, GI_COUNTER_ENUM_COUNT - 1) : GI_GDI_NONE;
        r.clearTarget = uniformU32(rng, 0, 3) == 0 ? uniformU32(rng, 0, GI_COUNTER_ENUM_COUNT - 1) : GI_GDI_NONE;
        batch.requests.push_back(r);
        applyIndirectRequest(r, model, args);
    }
    return batch;
}
} // namespace

GISelfTestResult giSelfTestIndirect(const GISelfTestContext &ctx, uint32_t seed)
{
    GISelfTestResult result;
    result.name = "GISelfTestIndirect";

    StorageBufferResource &counters = ctx.resources.buffer(GIBuf::COUNTERS);
    StorageBufferResource &indirectArgs = ctx.resources.buffer(GIBuf::INDIRECT_ARGS);
    const VkDeviceSize counterBytes = VkDeviceSize(GI_COUNTER_COUNT) * sizeof(uint32_t);
    const VkDeviceSize argsBytes = VkDeviceSize(GI_INDIRECT_SLOT_COUNT) * sizeof(GIDispatchIndirectCommand);
    if (counters.getSize() != counterBytes || indirectArgs.getSize() != argsBytes)
        throw std::logic_error("SSRC_GI: GISelfTestIndirect: unexpected gCounters / gIndirectArgs sizes");
    GIReadbackBuffer readback(ctx.device, counterBytes + argsBytes);

    std::mt19937 rng(seed ^ 0x9E3779B9u);
    std::vector<GIIndirectBatch> batches;
    batches.push_back(edgeCaseBatch(ctx));
    constexpr uint32_t kRandomBatches = 8;
    constexpr uint32_t kRequestsPerBatch = 16;
    for (uint32_t b = 1; b <= kRandomBatches; ++b)
        batches.push_back(randomBatch(ctx, rng, b, kRequestsPerBatch));

    uint32_t totalRequests = 0;
    for (const GIIndirectBatch &batch : batches)
    {
        // Expected state, and which request last wrote each counter / slot (for the report).
        GICounterArray expectedCounters = batch.initialCounters;
        GIIndirectArray expectedArgs;
        expectedArgs.fill({kIndirectSentinel, kIndirectSentinel, kIndirectSentinel, kIndirectSentinel});
        std::vector<int> counterWriter(GI_COUNTER_COUNT, -1);
        std::vector<int> slotWriter(GI_INDIRECT_SLOT_COUNT, -1);
        std::vector<uint32_t> countBefore;
        for (size_t k = 0; k < batch.requests.size(); ++k)
        {
            const GIIndirectArgsRequest &r = batch.requests[k];
            giPackIndirectArgsRequest(r); // validates the indices before anything is recorded
            countBefore.push_back(expectedCounters[r.sourceCounter]);
            applyIndirectRequest(r, expectedCounters, expectedArgs);
            counterWriter[r.sourceCounter] = static_cast<int>(k);
            if (r.copyTarget != GI_GDI_NONE)
                counterWriter[r.copyTarget] = static_cast<int>(k);
            if (r.clearTarget != GI_GDI_NONE)
                counterWriter[r.clearTarget] = static_cast<int>(k);
            slotWriter[r.slot] = static_cast<int>(k);
        }

        submitOneTime(ctx, [&](VkCommandBuffer cmd) {
            recordUpload(cmd, counters.getBuffer(), 0, batch.initialCounters.data(), counterBytes);
            ctx.barriers.fillBuffer(cmd, indirectArgs.getBuffer(), 0, VK_WHOLE_SIZE, kIndirectSentinel);
            ctx.barriers.tc(cmd);
            // Each call records CI, which orders the next request after this one.
            for (const GIIndirectArgsRequest &r : batch.requests)
                giRecordGenerateDispatchIndirect(cmd, ctx.generateDispatchIndirect, ctx.barriers, r);
            ctx.barriers.ct(cmd);
            ctx.barriers.copyBuffer(cmd, counters.getBuffer(), readback.getBuffer(), counterBytes);
            ctx.barriers.copyBuffer(cmd, indirectArgs.getBuffer(), readback.getBuffer(), argsBytes, 0, counterBytes);
            ctx.barriers.hostRead(cmd);
        });
        totalRequests += static_cast<uint32_t>(batch.requests.size());

        const uint32_t *words = readbackWords(readback);
        auto writerText = [&](int k) {
            return k < 0 ? std::string("no request writes it")
                         : "last written by request " + std::to_string(k) + " (" +
                               describeRequest(batch.requests[k], countBefore[k]) + ")";
        };
        std::string failure;
        uint32_t mismatches = 0;
        for (uint32_t i = 0; i < GI_COUNTER_COUNT; ++i)
        {
            if (words[i] == expectedCounters[i])
                continue;
            if (mismatches++ == 0)
                failure = batch.name + ": gCounters[" + counterName(i) + "] = " + std::to_string(words[i]) +
                          ", expected " + std::to_string(expectedCounters[i]) + "; " + writerText(counterWriter[i]);
        }
        const uint32_t *argWords = words + GI_COUNTER_COUNT;
        for (uint32_t s = 0; s < GI_INDIRECT_SLOT_COUNT; ++s)
        {
            const GIDispatchIndirectCommand &e = expectedArgs[s];
            const uint32_t want[4] = {e.threadGroupCountX, e.threadGroupCountY, e.threadGroupCountZ, e.padding0};
            for (uint32_t w = 0; w < 4; ++w)
            {
                if (argWords[4 * s + w] == want[w])
                    continue;
                if (mismatches++ == 0)
                    failure = batch.name + ": gIndirectArgs[" + slotName(s) + "]." + "xyzw"[w] + " = " +
                              std::to_string(argWords[4 * s + w]) + ", expected " + std::to_string(want[w]) + "; " +
                              writerText(slotWriter[s]);
            }
        }
        if (mismatches > 1)
            failure += " (" + std::to_string(mismatches) + " mismatching words)";

        result.details.push_back(batch.name + ": " + std::to_string(batch.requests.size()) +
                                 " requests, gCounters and gIndirectArgs " + (failure.empty() ? "match  OK" : "FAILED"));
        if (!failure.empty() && result.failure.empty())
            result.failure = failure;
    }

    result.passed = result.failure.empty();
    if (result.passed)
        result.summary = std::to_string(batches.size()) + " batches, " + std::to_string(totalRequests) +
                         " GIGenerateDispatchIndirect calls: indirect arguments and clamped / copied / cleared "
                         "counters equal the CPU reference (ray limit " +
                         std::to_string(ctx.resources.getRayQueueCapacity()) + ", probe update ray limit " +
                         std::to_string(ctx.config.maxNumProbeUpdateRays) + "); seed " + hex32(seed);
    else
        result.summary = "FAILED: " + result.failure;
    return result;
}

// =============================================================================================
// GIUniformEcho (GIUniformBlock layout as the GPU sees it)
// =============================================================================================
namespace
{
struct GIUniformEchoField
{
    const char *name;
    size_t offset; // byte offset in GIUniformBlock
};

constexpr size_t kMainCameraPosition = offsetof(GIUniformBlock, mainCamera) + offsetof(GICameraDescription, position);
constexpr size_t kPreviousCameraPosition =
    offsetof(GIUniformBlock, previousMainCamera) + offsetof(GICameraDescription, position);

// Same order as the stores in gi_debug.slang GIUniformEcho.
constexpr GIUniformEchoField kGIUniformEchoFields[] = {
    {"MainCamera.Position.x", kMainCameraPosition + 0},
    {"MainCamera.Position.y", kMainCameraPosition + 4},
    {"MainCamera.Position.z", kMainCameraPosition + 8},
    {"PreviousMainCamera.Position.x", kPreviousCameraPosition + 0},
    {"PreviousMainCamera.Position.y", kPreviousCameraPosition + 4},
    {"PreviousMainCamera.Position.z", kPreviousCameraPosition + 8},
    {"LightGrid_GridSize", offsetof(GIUniformBlock, lightGridGridSize)},
    {"HashGrids_CellSize", offsetof(GIUniformBlock, hashGridsCellSize)},
    {"SkyRadiance.x", offsetof(GIUniformBlock, skyRadiance) + 0},
    {"SkyRadiance.y", offsetof(GIUniformBlock, skyRadiance) + 4},
    {"SkyRadiance.z", offsetof(GIUniformBlock, skyRadiance) + 8},
    {"NumLights", offsetof(GIUniformBlock, numLights)},
    {"HashGrids_MaxSamplesPerCellPerFrame", offsetof(GIUniformBlock, hashGridsMaxSamplesPerCellPerFrame)},
    {"Padding8", offsetof(GIUniformBlock, padding8)},
    {"Padding9", offsetof(GIUniformBlock, padding9)},
    {"Padding10", offsetof(GIUniformBlock, padding10)},
};
static_assert(sizeof(kGIUniformEchoFields) / sizeof(kGIUniformEchoFields[0]) == GI_SELFTEST_ECHO_WORD_COUNT,
              "one kGIUniformEchoFields entry per GIUniformEcho word");
static_assert(kMainCameraPosition == 256 && kPreviousCameraPosition == 672, "camera Position offsets (gi_debug.slang)");
static_assert(kGIUniformEchoFields[GI_SELFTEST_ECHO_WORD_COUNT - 1].offset == sizeof(GIUniformBlock) - 4,
              "the echo ends with the last word of the block");

constexpr uint32_t kUniformBlockWords = static_cast<uint32_t>(sizeof(GIUniformBlock) / sizeof(uint32_t));

// Word i holds (-1)^i * (1 + i / 1024) * 2^(i % 7 - 3): finite, normal and distinct for every
// i < 1024 (the mantissa encodes i), so a load from any other offset returns a different word.
std::array<uint32_t, kUniformBlockWords> uniformEchoPattern()
{
    static_assert(kUniformBlockWords < 1024, "the pattern encodes the word index in 10 mantissa bits");
    std::array<uint32_t, kUniformBlockWords> words{};
    for (uint32_t i = 0; i < kUniformBlockWords; ++i)
    {
        const float magnitude = std::ldexp(1.0f + float(i) / 1024.0f, int(i % 7) - 3);
        words[i] = giFloatToBits((i & 1u) ? -magnitude : magnitude);
    }
    return words;
}
} // namespace

GISelfTestResult giSelfTestUniformEcho(const GISelfTestContext &ctx)
{
    GISelfTestResult result;
    result.name = "GIUniformEcho";

    const std::array<uint32_t, kUniformBlockWords> pattern = uniformEchoPattern();
    GIUniformBlock block;
    std::memcpy(&block, pattern.data(), sizeof(block));
    // Host-coherent UBO: the write is visible to the submission below.
    ctx.resources.uploadUniforms(kGISelfTestParity, block);

    std::unique_ptr<ComputePipeline> echo = giCreateComputePipeline(ctx.device, ctx.resources, GIKernel::UNIFORM_ECHO);
    StorageBufferResource &selfTest = ctx.resources.buffer(GIBuf::SELF_TEST);
    const VkDeviceSize echoOffset = VkDeviceSize(kEchoBase) * sizeof(uint32_t);
    const VkDeviceSize echoBytes = VkDeviceSize(GI_SELFTEST_ECHO_WORD_COUNT) * sizeof(uint32_t);
    GIReadbackBuffer readback(ctx.device, echoBytes);

    submitOneTime(ctx, [&](VkCommandBuffer cmd) {
        ctx.barriers.fillBuffer(cmd, selfTest.getBuffer(), echoOffset, echoBytes, kUnwritten);
        ctx.barriers.tc(cmd);
        GIPushConstants pc{};
        pc.arg0 = kEchoBase;
        echo->bindPipeline(cmd);
        echo->pushConstants(cmd, &pc);
        ctx.barriers.dispatch(cmd, 1);
        ctx.barriers.ct(cmd);
        ctx.barriers.copyBuffer(cmd, selfTest.getBuffer(), readback.getBuffer(), echoBytes, echoOffset, 0);
        ctx.barriers.hostRead(cmd);
    });

    const uint32_t *words = readbackWords(readback);
    for (uint32_t k = 0; k < GI_SELFTEST_ECHO_WORD_COUNT; ++k)
    {
        const GIUniformEchoField &field = kGIUniformEchoFields[k];
        const uint32_t expected = pattern[field.offset / sizeof(uint32_t)];
        const uint32_t actual = words[k];
        char line[256];
        std::snprintf(line, sizeof(line), "%s (offset %u): uploaded 0x%08x (%g), read back 0x%08x (%g)%s", field.name,
                      static_cast<unsigned>(field.offset), expected, giBitsToFloat(expected), actual,
                      giBitsToFloat(actual), actual == expected ? "" : "  FAILED");
        result.details.push_back(line);
        if (actual != expected && result.failure.empty())
        {
            std::string failure = std::string(field.name) + " (C++ offset " + std::to_string(field.offset) +
                                  "): expected " + hex32(expected) + ", read back " + hex32(actual);
            if (actual == kUnwritten)
                failure += " (not written by the kernel)";
            else
            {
                // Name the word the GPU actually read, if it is a pattern word.
                for (uint32_t i = 0; i < kUniformBlockWords; ++i)
                {
                    if (pattern[i] == actual)
                    {
                        failure += " = the uploaded word at C++ offset " + std::to_string(i * 4);
                        break;
                    }
                }
            }
            result.failure = failure;
        }
    }

    result.passed = result.failure.empty();
    if (result.passed)
        result.summary = std::to_string(GI_SELFTEST_ECHO_WORD_COUNT) +
                         " UB words (both camera Positions, LightGrid_GridSize, HashGrids_CellSize, SkyRadiance, "
                         "NumLights, last row) read back bit-exact from a pattern block with a distinct word at "
                         "every offset";
    else
        result.summary = "FAILED: " + result.failure;
    return result;
}

// =============================================================================================
// Shared helpers of GISelfTestHashKey and GISelfTestQuant
// =============================================================================================
namespace
{
std::string floatText(float v)
{
    char s[32];
    std::snprintf(s, sizeof(s), "%.9g", v);
    return s;
}

std::string vec3Text(glm::vec3 v)
{
    return "(" + floatText(v.x) + ", " + floatText(v.y) + ", " + floatText(v.z) + ")";
}

std::string uvec2Text(glm::uvec2 v)
{
    return "(" + std::to_string(v.x) + ", " + std::to_string(v.y) + ")";
}

std::string uvec3Text(glm::uvec3 v)
{
    return "(" + std::to_string(v.x) + ", " + std::to_string(v.y) + ", " + std::to_string(v.z) + ")";
}

// Value and bits of each channel (NaN payloads and -0 are part of the input).
std::string radianceText(glm::vec3 v)
{
    char s[192];
    std::snprintf(s, sizeof(s), "(%.9g [0x%08x], %.9g [0x%08x], %.9g [0x%08x])", v.x, giFloatToBits(v.x), v.y,
                  giFloatToBits(v.y), v.z, giFloatToBits(v.z));
    return s;
}

std::string numberText(double v)
{
    char s[48];
    std::snprintf(s, sizeof(s), "%.6g", v);
    return s;
}

float uniformF(std::mt19937 &rng, float lo, float hi)
{
    return std::uniform_real_distribution<float>(lo, hi)(rng);
}

// 2^u, u uniform in [log2(lo), log2(hi)].
float logUniformF(std::mt19937 &rng, float lo, float hi)
{
    return std::exp2(uniformF(rng, std::log2(lo), std::log2(hi)));
}

glm::vec3 randomUnitVector(std::mt19937 &rng)
{
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (;;)
    {
        const float x = normal(rng);
        const float y = normal(rng);
        const float z = normal(rng);
        const float length2 = x * x + y * y + z * z;
        if (length2 > 1e-6f)
            return glm::vec3(x, y, z) / std::sqrt(length2);
    }
}

// Upload a UB that is zero except for the given fields (the self-test kernels read nothing
// else); SSRCGIPass re-uploads its own block before the next frame.
template <typename Fill>
void uploadSelfTestUniforms(const GISelfTestContext &ctx, Fill &&fill)
{
    GIUniformBlock block;
    std::memset(&block, 0, sizeof(block));
    fill(block);
    // Host-coherent UBO: the write is visible to the next submission.
    ctx.resources.uploadUniforms(kGISelfTestParity, block);
}

// =============================================================================================
// GISelfTestHashKey inputs
// =============================================================================================
struct GIHashKeyCase
{
    glm::vec3 position;  // WorldPosition (before the key's position bias)
    glm::vec3 direction; // ViewDirection
    float traveled;      // TraveledDistance
    uint32_t slot;       // BucketSlotIndex packed with the key's cell offset
};

struct GIHashKeyBatch
{
    std::string name;
    GIHashGridsKeyParams params;       // uploaded as UB.HashGrids_Center / InvCascadeRadius / CellSize
    std::vector<GIHashKeyCase> cases;  // kHashKeyCasesPerBatch
    std::vector<uint32_t> repeatSource; // case kHashKeyUniqueCases + j repeats case repeatSource[j]
    int repeatOfBatch{-1};              // >= 0: same params and cases as that batch
};

// Bucket slots of the table (HashGrids_NumBuckets x NumInterleavedEntriesPerBucket). The packed
// word holds the slot in [31:6]; slot 2^26 - 1 with CellOffset (7, 7) would pack to INVALID_U32,
// so the round trip holds for slots < 2^26 - 1 only, which every slot of the table is.
constexpr uint32_t kHashKeyLastSlot = kGIHashGridNumBuckets * kGIHashGridSlotsPerBucket - 1u;
static_assert(kHashKeyLastSlot < (1u << (32 - 2 * HASHGRIDS_TILE_CELL_WIDTH_L2)) - 1u,
              "every bucket slot must pack to a word other than INVALID_U32");

// Relative distance from a power of two below which the cell size level may legitimately differ
// between GPU and CPU (2^-17, about 64 float ULP; the GPU's distance() is a few ULP off and may
// use FMA, gi_cpu_ref.h "Hash grids").
constexpr double kHashKeyNearPowerOfTwo = 1.0 / 131072.0;

// True if InvCascadeRadius * distance * CellSize at biasedPosition, computed exactly (double),
// lies within kHashKeyNearPowerOfTwo of a power of two 2^k > CellSize. Below that the max() with
// CellSize decides the level on both sides, and at 2^k == CellSize both sides get level k.
bool hashKeyLevelNearBoundary(glm::vec3 biasedPosition, const GIHashGridsKeyParams &p)
{
    const double dx = double(p.center.x) - double(biasedPosition.x);
    const double dy = double(p.center.y) - double(biasedPosition.y);
    const double dz = double(p.center.z) - double(biasedPosition.z);
    const double cellSize = double(p.invCascadeRadius) * std::sqrt(dx * dx + dy * dy + dz * dz) * double(p.cellSize);
    if (!(cellSize > 0.0))
        return false;
    const double powerOfTwo = std::ldexp(1.0, int(std::lround(std::log2(cellSize))));
    return std::abs(cellSize / powerOfTwo - 1.0) < kHashKeyNearPowerOfTwo && powerOfTwo > double(p.cellSize);
}

// Axes (ties of the plane pick), diagonals (exact ties after normalize) and components +-0.25 /
// +-0.75, where 4 (v / 2 + 1 / 2) + 1 / 2 of QuantilizedViewDirection is an integer.
glm::vec3 specialDirection(std::mt19937 &rng)
{
    const glm::vec3 directions[] = {
        {1.0f, 0.0f, 0.0f},
        {-1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, -1.0f, 0.0f},
        {0.0f, 0.0f, 1.0f},
        {0.0f, 0.0f, -1.0f},
        glm::normalize(glm::vec3(1.0f, 1.0f, 0.0f)),
        glm::normalize(glm::vec3(-1.0f, 0.0f, 1.0f)),
        glm::normalize(glm::vec3(0.0f, 1.0f, -1.0f)),
        glm::normalize(glm::vec3(1.0f, 1.0f, 1.0f)),
        glm::normalize(glm::vec3(-1.0f, -1.0f, 1.0f)),
        {0.75f, std::sqrt(1.0f - 0.5625f), 0.0f},
        {-0.25f, 0.0f, std::sqrt(1.0f - 0.0625f)},
        {0.0f, -0.75f, -std::sqrt(1.0f - 0.5625f)},
        {0.25f, 0.75f, std::sqrt(1.0f - 0.625f)},
    };
    constexpr uint32_t count = static_cast<uint32_t>(sizeof(directions) / sizeof(directions[0]));
    return directions[uniformU32(rng, 0, count - 1)];
}

GIHashKeyCase randomHashKeyCase(std::mt19937 &rng, const GIHashGridsKeyParams &p)
{
    const float inf = std::numeric_limits<float>::infinity();
    GIHashKeyCase c{};
    c.direction = uniformU32(rng, 0, 3) == 0 ? specialDirection(rng) : randomUnitVector(rng);

    const uint32_t kind = uniformU32(rng, 0, 99);
    if (kind < 35)
    {
        // Around the camera (fine levels).
        const glm::vec3 direction = randomUnitVector(rng);
        c.position = p.center + direction * logUniformF(rng, 1e-3f, 200.0f);
    }
    else if (kind < 50)
    {
        // Far away (coarse levels).
        const glm::vec3 direction = randomUnitVector(rng);
        c.position = p.center + direction * logUniformF(rng, 200.0f, 2e4f);
    }
    else if (kind < 60)
    {
        // On multiples of a power-of-two step near the camera: cell / tile boundaries and the
        // axis-aligned planes the key's position bias is for.
        const float step = giHashGridsExp2i(giHashGridsFloorLog2(p.cellSize) + int32_t(uniformU32(rng, 0, 6)));
        for (int a = 0; a < 3; ++a)
            c.position[a] = std::floor(p.center[a] / step) * step + float(int32_t(uniformU32(rng, 0, 64)) - 32) * step;
    }
    else if (kind < 65)
    {
        // At the camera: the level is that of CellSize.
        c.position = p.center;
    }
    else if (kind < 85)
    {
        // InvCascadeRadius * distance * CellSize at a power of two 2^k > CellSize (up to float
        // rounding of the position), optionally one ULP off in one component.
        const int32_t k = giHashGridsFloorLog2(p.cellSize) + 1 + int32_t(uniformU32(rng, 0, 8));
        const double distance = std::ldexp(1.0, k) / (double(p.invCascadeRadius) * double(p.cellSize));
        const glm::dvec3 target = glm::dvec3(p.center) + glm::dvec3(randomUnitVector(rng)) * distance -
                                  glm::dvec3(giHashGridsKeyPositionBias());
        c.position = glm::vec3(target);
        if (uniformU32(rng, 0, 1) == 0)
        {
            const int a = int(uniformU32(rng, 0, 2));
            c.position[a] = std::nextafter(c.position[a], uniformU32(rng, 0, 1) == 0 ? -inf : inf);
        }
    }
    else
    {
        // Large world coordinates anywhere.
        for (int a = 0; a < 3; ++a)
            c.position[a] = uniformF(rng, -1e5f, 1e5f);
    }

    const glm::vec3 biased = c.position + giHashGridsKeyPositionBias();
    const float tileSize = giHashGridsExp2i(giHashGridsCellSizeLevel(biased, p) + HASHGRIDS_TILE_CELL_WIDTH_L2);
    switch (uniformU32(rng, 0, 9))
    {
    case 0:
    case 1:
    case 2:
    case 3:
        c.traveled = 0.0f; // HashGrids_GetEntryKey's default
        break;
    case 4:
        c.traveled = tileSize; // bWithinTile false at exactly the tile size
        break;
    case 5:
        c.traveled = std::nextafter(tileSize, 0.0f);
        break;
    case 6:
        c.traveled = logUniformF(rng, 1e3f, 1e6f);
        break;
    default:
        c.traveled = uniformF(rng, 0.0f, 2.0f * tileSize);
        break;
    }

    switch (uniformU32(rng, 0, 15))
    {
    case 0:
        c.slot = INVALID_U32;
        break;
    case 1:
        c.slot = 0;
        break;
    case 2:
        c.slot = kHashKeyLastSlot;
        break;
    default:
        c.slot = uniformU32(rng, 0, kHashKeyLastSlot);
        break;
    }
    return c;
}

// Batch 0 uses the key parameters ssrc_gi uploads (GIHashGridsKeyParams defaults: InvCascadeRadius
// 1 / 4, CellSize 0.08) around a camera near the origin; the others random ones, batch 3 with a
// power-of-two CellSize.
GIHashKeyBatch makeHashKeyBatch(std::mt19937 &rng, uint32_t index)
{
    GIHashKeyBatch batch;
    GIHashGridsKeyParams &p = batch.params;
    if (index == 0)
    {
        p = GIHashGridsKeyParams{};
        for (int a = 0; a < 3; ++a)
            p.center[a] = uniformF(rng, -10.0f, 10.0f);
    }
    else
    {
        for (int a = 0; a < 3; ++a)
            p.center[a] = uniformU32(rng, 0, 3) == 0 ? 0.0f : uniformF(rng, -1000.0f, 1000.0f);
        p.invCascadeRadius = 1.0f / logUniformF(rng, 0.5f, 64.0f);
        p.cellSize = index == 3 ? 0.0625f : logUniformF(rng, 1.0f / 256.0f, 4.0f);
    }
    batch.name = "batch " + std::to_string(index) + " (HashGrids_Center " + vec3Text(p.center) + ", InvCascadeRadius " +
                 floatText(p.invCascadeRadius) + ", CellSize " + floatText(p.cellSize) +
                 (index == 0 ? ", the ssrc_gi values)" : ")");
    for (uint32_t i = 0; i < kHashKeyUniqueCases; ++i)
        batch.cases.push_back(randomHashKeyCase(rng, p));
    for (uint32_t i = kHashKeyUniqueCases; i < kHashKeyCasesPerBatch; ++i)
    {
        const uint32_t source = uniformU32(rng, 0, kHashKeyUniqueCases - 1);
        batch.repeatSource.push_back(source);
        batch.cases.push_back(batch.cases[source]);
    }
    return batch;
}
} // namespace

// =============================================================================================
// GISelfTestHashKey
// =============================================================================================
GISelfTestResult giSelfTestHashKey(const GISelfTestContext &ctx, uint32_t seed)
{
    GISelfTestResult result;
    result.name = "GISelfTestHashKey";

    constexpr uint32_t kRandomBatches = 8;
    std::mt19937 rng(seed ^ 0x48A5C3E1u);
    std::vector<GIHashKeyBatch> batches;
    for (uint32_t b = 0; b < kRandomBatches; ++b)
        batches.push_back(makeHashKeyBatch(rng, b));
    {
        GIHashKeyBatch again = batches[0];
        again.name = "batch 0 again (separate submission, same UB and cases)";
        again.repeatOfBatch = 0;
        batches.push_back(std::move(again));
    }

    std::unique_ptr<ComputePipeline> pipeline =
        giCreateComputePipeline(ctx.device, ctx.resources, GIKernel::SELF_TEST_HASH_KEY);
    StorageBufferResource &selfTest = ctx.resources.buffer(GIBuf::SELF_TEST);
    const VkDeviceSize inputBytes = VkDeviceSize(kHashKeyOutputBase) * sizeof(uint32_t);
    const uint32_t outputWords = kHashKeyCasesPerBatch * GI_SELFTEST_HASHKEY_OUTPUT_UINTS;
    const VkDeviceSize outputBytes = VkDeviceSize(outputWords) * sizeof(uint32_t);
    GIReadbackBuffer readback(ctx.device, outputBytes);

    std::vector<std::vector<uint32_t>> outputs; // per batch, for the repeated submission
    uint32_t generatedCases = 0;
    uint32_t checkedCases = 0;
    uint32_t nearBoundaryCases = 0;
    uint32_t adjacentLevelCases = 0;
    uint32_t invalidSlotCases = 0;
    int32_t minLevel = std::numeric_limits<int32_t>::max();
    int32_t maxLevel = std::numeric_limits<int32_t>::min();
    std::vector<std::string> adjacentLevelExamples;

    for (const GIHashKeyBatch &batch : batches)
    {
        const GIHashGridsKeyParams &p = batch.params;
        uploadSelfTestUniforms(ctx, [&](GIUniformBlock &block) {
            block.hashGridsCenter = p.center;
            block.hashGridsInvCascadeRadius = p.invCascadeRadius;
            block.hashGridsCellSize = p.cellSize;
        });

        std::vector<uint32_t> input(kHashKeyOutputBase);
        for (uint32_t i = 0; i < kHashKeyCasesPerBatch; ++i)
        {
            const GIHashKeyCase &c = batch.cases[i];
            uint32_t *w = input.data() + GI_SELFTEST_HASHKEY_INPUT_UINTS * i;
            for (int a = 0; a < 3; ++a)
            {
                w[a] = giFloatToBits(c.position[a]);
                w[3 + a] = giFloatToBits(c.direction[a]);
            }
            w[6] = giFloatToBits(c.traveled);
            w[7] = c.slot;
        }

        submitOneTime(ctx, [&](VkCommandBuffer cmd) {
            recordUpload(cmd, selfTest.getBuffer(), 0, input.data(), inputBytes);
            ctx.barriers.fillBuffer(cmd, selfTest.getBuffer(), inputBytes, outputBytes, kUnwritten);
            ctx.barriers.tc(cmd);
            GIPushConstants pc{};
            pc.arg0 = 0;
            pc.arg1 = kHashKeyCasesPerBatch;
            pc.arg2 = kHashKeyOutputBase;
            pipeline->bindPipeline(cmd);
            pipeline->pushConstants(cmd, &pc);
            ctx.barriers.dispatch(cmd, (kHashKeyCasesPerBatch + WAVE_SIZE - 1) / WAVE_SIZE);
            ctx.barriers.ct(cmd);
            ctx.barriers.copyBuffer(cmd, selfTest.getBuffer(), readback.getBuffer(), outputBytes, inputBytes, 0);
            ctx.barriers.hostRead(cmd);
        });
        const uint32_t *words = readbackWords(readback);
        outputs.emplace_back(words, words + outputWords);
        const uint32_t *out = outputs.back().data();

        std::string failure;
        uint32_t mismatches = 0;
        auto fail = [&](const std::string &message) {
            if (mismatches++ == 0)
                failure = batch.name + ", " + message;
        };
        const bool counted = batch.repeatOfBatch < 0; // statistics over the generated cases only
        uint32_t batchNear = 0;
        uint32_t batchAdjacent = 0;
        int32_t batchMinLevel = std::numeric_limits<int32_t>::max();
        int32_t batchMaxLevel = std::numeric_limits<int32_t>::min();

        for (uint32_t i = 0; i < kHashKeyCasesPerBatch; ++i)
        {
            const GIHashKeyCase &c = batch.cases[i];
            const uint32_t *o = out + GI_SELFTEST_HASHKEY_OUTPUT_UINTS * i;
            const uint32_t hash = o[0];
            const glm::uvec2 offset(o[1], o[2]);
            const uint32_t packed = o[3];
            const uint32_t unpackedSlot = o[4];
            const glm::uvec2 unpackedOffset(o[5], o[6]);
            const std::string where = "case " + std::to_string(i) + " (WorldPosition " + vec3Text(c.position) +
                                      ", ViewDirection " + vec3Text(c.direction) + ", TraveledDistance " +
                                      floatText(c.traveled) + ", BucketSlotIndex " + hex32(c.slot) + ")";
            ++checkedCases;
            if (std::all_of(o, o + GI_SELFTEST_HASHKEY_OUTPUT_UINTS, [](uint32_t v) { return v == kUnwritten; }))
            {
                fail(where + ": GISelfTestHashKey wrote no output");
                continue;
            }

            // Key against giHashGridsEntryKey (same input -> same key as the CPU reference).
            const glm::vec3 biased = c.position + giHashGridsKeyPositionBias();
            const int32_t level = giHashGridsCellSizeLevel(biased, p);
            const bool near = hashKeyLevelNearBoundary(biased, p);
            const bool unique = counted && i < kHashKeyUniqueCases;
            if (unique)
            {
                ++generatedCases;
                batchMinLevel = std::min(batchMinLevel, level);
                batchMaxLevel = std::max(batchMaxLevel, level);
                if (near)
                    ++batchNear;
                if (c.slot == INVALID_U32)
                    ++invalidSlotCases;
            }
            auto sameKey = [&](const GIHashGridsKeyRef &k) { return k.bucketHash == hash && k.cellOffset == offset; };
            const GIHashGridsKeyRef ref = giHashGridsEntryKeyAtLevel(biased, c.direction, c.traveled, level);
            if (!sameKey(ref))
            {
                bool adjacent = false;
                int32_t adjacentLevel = level;
                for (int32_t d : {-1, 1})
                {
                    if (!adjacent && sameKey(giHashGridsEntryKeyAtLevel(biased, c.direction, c.traveled, level + d)))
                    {
                        adjacent = true;
                        adjacentLevel = level + d;
                    }
                }
                if (adjacent && near)
                {
                    if (unique)
                    {
                        ++batchAdjacent;
                        if (adjacentLevelExamples.size() < 4)
                            adjacentLevelExamples.push_back(batch.name.substr(0, batch.name.find(' ', 6)) + " " +
                                                            where + ": CPU level " + std::to_string(level) +
                                                            ", GPU level " + std::to_string(adjacentLevel));
                    }
                }
                else
                {
                    std::string message = where + ": HashGrids_GetEntryKey = {BucketHash " + hex32(hash) +
                                          ", CellOffset " + uvec2Text(offset) + "}, giHashGridsEntryKey = {" +
                                          hex32(ref.bucketHash) + ", " + uvec2Text(ref.cellOffset) +
                                          "} at cell size level " + std::to_string(level);
                    if (adjacent)
                        message += "; the GPU key is the CPU key at level " + std::to_string(adjacentLevel) +
                                   ", but InvCascadeRadius x distance x CellSize is not within 2^-17 of a power "
                                   "of two";
                    fail(message);
                }
            }
            if (hash == 0u)
                fail(where + ": BucketHash 0 (reserved for empty bucket slots)");
            if (offset.x >= HASHGRIDS_TILE_CELL_WIDTH || offset.y >= HASHGRIDS_TILE_CELL_WIDTH)
                fail(where + ": CellOffset " + uvec2Text(offset) + " outside [0, 7]");

            // Packing: equal to the CPU reference, and unpack(pack(slot, offset)) == (slot, offset).
            const uint32_t expectedPacked = giPackBucketSlotAndCellOffset(c.slot, offset);
            if (packed != expectedPacked)
                fail(where + ": PackBucketSlotAndCellOffset(" + hex32(c.slot) + ", " + uvec2Text(offset) +
                     ") = " + hex32(packed) + ", giPackBucketSlotAndCellOffset = " + hex32(expectedPacked));
            const GIBucketSlotAndCellOffsetRef unpackRef = giUnpackBucketSlotAndCellOffset(packed);
            if (unpackedSlot != unpackRef.bucketSlotIndex || unpackedOffset != unpackRef.cellOffset)
                fail(where + ": UnpackBucketSlotAndCellOffset(" + hex32(packed) + ") = {" + hex32(unpackedSlot) +
                     ", " + uvec2Text(unpackedOffset) + "}, giUnpackBucketSlotAndCellOffset = {" +
                     hex32(unpackRef.bucketSlotIndex) + ", " + uvec2Text(unpackRef.cellOffset) + "}");
            const bool roundTrip =
                c.slot == INVALID_U32
                    ? packed == INVALID_U32 && unpackedSlot == INVALID_U32 && unpackedOffset == glm::uvec2(INVALID_U32)
                    : unpackedSlot == c.slot && unpackedOffset == offset;
            if (!roundTrip)
                fail(where + ": unpack(pack) = {" + hex32(unpackedSlot) + ", " + uvec2Text(unpackedOffset) +
                     "}, expected {" + hex32(c.slot) + ", " +
                     (c.slot == INVALID_U32 ? std::string("(INVALID, INVALID)") : uvec2Text(offset)) + "}");
        }

        // Same input, same output: repeated cases in other lanes / workgroups of this dispatch.
        for (uint32_t i = kHashKeyUniqueCases; i < kHashKeyCasesPerBatch; ++i)
        {
            const uint32_t source = batch.repeatSource[i - kHashKeyUniqueCases];
            const uint32_t *a = out + GI_SELFTEST_HASHKEY_OUTPUT_UINTS * i;
            const uint32_t *b = out + GI_SELFTEST_HASHKEY_OUTPUT_UINTS * source;
            if (!std::equal(a, a + GI_SELFTEST_HASHKEY_OUTPUT_UINTS, b))
                fail("case " + std::to_string(i) + " repeats case " + std::to_string(source) +
                     " but its outputs differ (BucketHash " + hex32(a[0]) + " vs " + hex32(b[0]) + ", packed " +
                     hex32(a[3]) + " vs " + hex32(b[3]) + ")");
        }
        // Same input in a later submission.
        if (batch.repeatOfBatch >= 0)
        {
            const std::vector<uint32_t> &first = outputs[static_cast<size_t>(batch.repeatOfBatch)];
            for (uint32_t w = 0; w < outputWords; ++w)
            {
                if (out[w] != first[w])
                {
                    fail("case " + std::to_string(w / GI_SELFTEST_HASHKEY_OUTPUT_UINTS) + ": output word " +
                         std::to_string(w % GI_SELFTEST_HASHKEY_OUTPUT_UINTS) + " = " + hex32(out[w]) +
                         ", the first submission wrote " + hex32(first[w]));
                    break;
                }
            }
        }
        if (mismatches > 1)
            failure += " (" + std::to_string(mismatches) + " failed checks in this batch)";

        std::string line = batch.name + ": " + std::to_string(kHashKeyCasesPerBatch) + " cases (" +
                           std::to_string(kHashKeyCasesPerBatch - kHashKeyUniqueCases) + " repeats)";
        if (counted)
        {
            line += ", cell size levels " + std::to_string(batchMinLevel) + ".." + std::to_string(batchMaxLevel) + ", " +
                    std::to_string(batchNear) + " near a power of two (" + std::to_string(batchAdjacent) +
                    " at the adjacent level on the GPU)";
            nearBoundaryCases += batchNear;
            adjacentLevelCases += batchAdjacent;
            minLevel = std::min(minLevel, batchMinLevel);
            maxLevel = std::max(maxLevel, batchMaxLevel);
        }
        else
        {
            line += ", outputs bit-identical to the first submission";
        }
        line += failure.empty() ? "  OK" : "  FAILED";
        result.details.push_back(line);
        if (!failure.empty() && result.failure.empty())
            result.failure = failure;
    }
    for (const std::string &example : adjacentLevelExamples)
        result.details.push_back("accepted adjacent level: " + example);

    result.passed = result.failure.empty();
    if (result.passed)
        result.summary =
            std::to_string(batches.size()) + " submissions, " + std::to_string(checkedCases) + " cases (" +
            std::to_string(generatedCases) + " generated, " + std::to_string(invalidSlotCases) +
            " with INVALID_U32 slots): HashGrids_GetEntryKey equals giHashGridsEntryKey, BucketHash != 0, "
            "CellOffset in [0, 7], repeated cases and the repeated batch bit-identical, pack / unpack equal the "
            "CPU reference and round-trip; cell size levels " +
            std::to_string(minLevel) + ".." + std::to_string(maxLevel) + "; " + std::to_string(nearBoundaryCases) +
            " cases within 2^-17 of a power of two, " + std::to_string(adjacentLevelCases) +
            " of them at the adjacent level on the GPU (accepted); seed " + hex32(seed);
    else
        result.summary = "FAILED: " + result.failure;
    return result;
}

// =============================================================================================
// GISelfTestQuant inputs
// =============================================================================================
namespace
{
enum class GIQuantValues
{
    Mixed,      // per channel: [0, C], [0, 2C], halfway values, special values, negative or tiny
    Halfway,    // per channel: (k + 1/2) / 2048 or one ULP below / above it
    Saturating, // per channel >= C (C, the next float, 2C, 1e30, +Inf, FLT_MAX): quantizes to round(C x 2048)
};

float quantHalfway(std::mt19937 &rng, float clamp)
{
    // (k + 0.5) / 2048 is exact for k < 2^23.
    const double top = std::min(4194304.0, std::floor(double(clamp) * 2048.0) + 64.0);
    const uint32_t k = uniformU32(rng, 0, static_cast<uint32_t>(top));
    const float v = (float(k) + 0.5f) / 2048.0f;
    switch (uniformU32(rng, 0, 2))
    {
    case 0:
        return v;
    case 1:
        return std::nextafter(v, 0.0f);
    default:
        return std::nextafter(v, std::numeric_limits<float>::infinity());
    }
}

float quantSpecial(std::mt19937 &rng, float clamp)
{
    const float inf = std::numeric_limits<float>::infinity();
    const float values[] = {
        giBitsToFloat(0x7FC00000u), // quiet NaN
        giBitsToFloat(0xFFC00000u), // negative quiet NaN
        giBitsToFloat(0x7F800001u), // signalling NaN
        giBitsToFloat(0x7FFFFFFFu), // NaN, all payload bits set
        inf,
        -inf,
        -0.0f,
        0.0f,
        std::numeric_limits<float>::max(),
        -std::numeric_limits<float>::max(),
        giBitsToFloat(0x00000001u), // smallest subnormal
        std::numeric_limits<float>::min(),
        -1.0f,
        clamp,
        std::nextafter(clamp, 0.0f),
        std::nextafter(clamp, inf),
        1.0f / 4096.0f, // half a step: rounds up to 1
        std::nextafter(1.0f / 4096.0f, 0.0f),
        1.0f / 2048.0f,
        3.0f / 4096.0f,
    };
    constexpr uint32_t count = static_cast<uint32_t>(sizeof(values) / sizeof(values[0]));
    return values[uniformU32(rng, 0, count - 1)];
}

float quantValue(std::mt19937 &rng, float clamp, GIQuantValues kind)
{
    const float inf = std::numeric_limits<float>::infinity();
    if (kind == GIQuantValues::Halfway)
        return quantHalfway(rng, clamp);
    if (kind == GIQuantValues::Saturating)
    {
        const float values[] = {clamp, std::nextafter(clamp, inf), 2.0f * clamp, 1e30f, inf,
                                std::numeric_limits<float>::max()};
        return values[uniformU32(rng, 0, static_cast<uint32_t>(sizeof(values) / sizeof(values[0])) - 1)];
    }
    switch (uniformU32(rng, 0, 9))
    {
    case 0:
    case 1:
    case 2:
        return uniformF(rng, 0.0f, clamp);
    case 3:
    case 4:
        return uniformF(rng, 0.0f, 2.0f * clamp);
    case 5:
        return quantHalfway(rng, clamp);
    case 6:
    case 7:
        return quantSpecial(rng, clamp);
    case 8:
        return -logUniformF(rng, 1e-6f, 2.0f * clamp);
    default:
        return uniformF(rng, 0.0f, 1.0f / 1024.0f);
    }
}

// One GISelfTestQuant dispatch pair: N = repeats x records samples, sample t adding record
// t % records to compact cell cell[t % records] of [0, cellCount).
struct GIQuantBatch
{
    std::string name;
    float clamp{1.0f};      // UB.II_SecondaryVertexRadianceClamping
    uint32_t cellCount{1};  // cells zeroed, accumulated into and read back
    uint32_t repeats{1};
    std::vector<glm::vec3> radiance;
    std::vector<uint32_t> cell;

    void add(std::mt19937 &rng, uint32_t targetCell, GIQuantValues kind, uint32_t count = 1)
    {
        for (uint32_t i = 0; i < count; ++i)
        {
            const float x = quantValue(rng, clamp, kind);
            const float y = quantValue(rng, clamp, kind);
            const float z = quantValue(rng, clamp, kind);
            radiance.push_back(glm::vec3(x, y, z));
            cell.push_back(targetCell);
        }
    }
};

std::vector<GIQuantBatch> makeQuantBatches(std::mt19937 &rng, float configClamp)
{
    std::vector<GIQuantBatch> batches;
    auto begin = [&](const std::string &name, float clamp, uint32_t cellCount, uint32_t repeats) -> GIQuantBatch & {
        batches.emplace_back();
        GIQuantBatch &b = batches.back();
        b.name = name;
        b.clamp = clamp;
        b.cellCount = cellCount;
        b.repeats = repeats;
        return b;
    };
    {
        // The clamp of this config, random radiance, all cells below the limit; the last cell
        // stays empty.
        GIQuantBatch &b = begin("secondary_vertex_radiance_clamp of this config", configClamp, kQuantMaxCells, 1);
        for (uint32_t i = 0; i < kQuantMaxRecords; ++i)
            b.add(rng, uniformU32(rng, 0, kQuantMaxCells - 2), GIQuantValues::Mixed);
    }
    {
        // The default clamp (limit 20971): 512 repeats of 128 records, 65536 samples.
        GIQuantBatch &b = begin("default clamp, past the per-frame limit", 100.0f, 8, 512);
        b.add(rng, 0, GIQuantValues::Saturating, 48); // 24576 samples, all round(C x 2048)
        b.add(rng, 1, GIQuantValues::Mixed, 48);      // 24576 samples, which ones count is order dependent
        for (uint32_t c = 2; c < 6; ++c)
            b.add(rng, c, GIQuantValues::Mixed, 8); // 4096 samples each
    }
    {
        // ceil(C x 2048) = 1431655680, limit 3: the saturated sum is 4294967040 = 2^32 - 256.
        GIQuantBatch &b = begin("largest sum below 2^32", 699050.625f, 8, 1);
        b.add(rng, 0, GIQuantValues::Saturating, 16);
        b.add(rng, 1, GIQuantValues::Mixed, 3); // exactly the limit
        b.add(rng, 2, GIQuantValues::Mixed, 4); // one past the limit
        b.add(rng, 3, GIQuantValues::Mixed, 2);
        b.add(rng, 4, GIQuantValues::Mixed, 1);
        b.add(rng, 5, GIQuantValues::Mixed, 1);
        b.add(rng, 6, GIQuantValues::Saturating, 3);
    }
    {
        // ceil(C x 2048) = 2^31, limit 1.
        GIQuantBatch &b = begin("limit of one sample", 1048576.0f, 4, 1);
        b.add(rng, 0, GIQuantValues::Saturating, 8);
        b.add(rng, 1, GIQuantValues::Mixed, 1);
        b.add(rng, 2, GIQuantValues::Mixed, 5);
    }
    {
        // Round half up.
        GIQuantBatch &b = begin("halfway values", 1.0f, 64, 1);
        for (uint32_t i = 0; i < kQuantMaxRecords; ++i)
            b.add(rng, uniformU32(rng, 0, 63), GIQuantValues::Halfway);
    }
    {
        // round(C x 2048) = 2048 < ceil(C x 2048) = 2049.
        GIQuantBatch &b = begin("round(C x 2048) < ceil(C x 2048)", 1.0001f, 32, 1);
        b.add(rng, 0, GIQuantValues::Saturating, 32);
        for (uint32_t i = 0; i < 224; ++i)
            b.add(rng, uniformU32(rng, 1, 31), GIQuantValues::Mixed);
    }
    // Interleave the cells within each dispatch (contended and uncontended atomics per wave).
    for (GIQuantBatch &b : batches)
    {
        for (size_t i = b.radiance.size(); i > 1; --i)
        {
            const size_t j = uniformU32(rng, 0, static_cast<uint32_t>(i - 1));
            std::swap(b.radiance[i - 1], b.radiance[j]);
            std::swap(b.cell[i - 1], b.cell[j]);
        }
    }
    return batches;
}

// |recovered - Q / 2048| relative to Q / 2048: uint -> float rounding (2^-24) plus the
// division by 2048 (exact in practice, 2.5 ULP allowed by Vulkan).
constexpr double kQuantConversionTolerance = 1.0 / 2097152.0; // 2^-21
} // namespace

// =============================================================================================
// GISelfTestQuant
// =============================================================================================
GISelfTestResult giSelfTestQuant(const GISelfTestContext &ctx, uint32_t seed)
{
    GISelfTestResult result;
    result.name = "GISelfTestQuant";

    StorageBufferResource &selfTest = ctx.resources.buffer(GIBuf::SELF_TEST);
    StorageBufferResource &cells = ctx.resources.buffer(GIBuf::HASH_UPDATE_CELL_VALUE_X);
    if (cells.getSize() < VkDeviceSize(kQuantMaxCells) * kQuantCellBytes)
        throw std::runtime_error("SSRC_GI: GISelfTestQuant needs " + std::to_string(kQuantMaxCells) +
                                 " update_cell_value_X cells, the buffer holds " +
                                 std::to_string(cells.getSize() / kQuantCellBytes));

    std::mt19937 rng(seed ^ 0x51A7C0DEu);
    const std::vector<GIQuantBatch> batches = makeQuantBatches(rng, ctx.config.secondaryVertexRadianceClamp);

    std::unique_ptr<ComputePipeline> pipeline = giCreateComputePipeline(ctx.device, ctx.resources, GIKernel::SELF_TEST_QUANT);
    const VkDeviceSize selfTestBytes = VkDeviceSize(kQuantRegionUints) * sizeof(uint32_t);
    GIReadbackBuffer readback(ctx.device, selfTestBytes + VkDeviceSize(kQuantMaxCells) * kQuantCellBytes);

    uint32_t totalRecords = 0;
    uint64_t totalSamples = 0;
    uint32_t exactCells = 0, saturatedCells = 0, boundedCells = 0, emptyCells = 0;
    double maxSampleError = 0.0; // |q / 2048 - c| x 4096 over all records and channels
    double maxMeanError = 0.0;   // |mean(dequantized) - mean(c)| x 4096 over cells whose samples are known
    uint64_t largestSum = 0;

    for (const GIQuantBatch &batch : batches)
    {
        const uint32_t S = static_cast<uint32_t>(batch.radiance.size());
        const uint32_t K = batch.cellCount;
        const uint32_t R = batch.repeats;
        const uint64_t N = uint64_t(S) * R;
        if (S == 0 || S > kQuantMaxRecords || K == 0 || K > kQuantMaxCells || N > (1u << 24))
            throw std::logic_error("SSRC_GI: GISelfTestQuant: batch layout out of range");
        for (uint32_t c : batch.cell)
            if (c >= K)
                throw std::logic_error("SSRC_GI: GISelfTestQuant: record cell out of range");

        const float C = batch.clamp;
        const uint32_t limit = giHashGridsMaxSamplesPerCellPerFrame(C);
        const double ceilQDouble = giHashGridsQuantizedRadianceClamp(C);
        const uint64_t ceilQ = static_cast<uint64_t>(ceilQDouble);
        char header[256];
        std::snprintf(header, sizeof(header),
                      "C = %.9g (%s; ceil(C x 2048) = %llu, HashGrids_MaxSamplesPerCellPerFrame = %u, "
                      "limit x ceil = %llu)",
                      C, batch.name.c_str(), static_cast<unsigned long long>(ceilQ), limit,
                      static_cast<unsigned long long>(uint64_t(limit) * ceilQ));
        const std::string label = header;

        std::string failure;
        uint32_t mismatches = 0;
        auto fail = [&](const std::string &message) {
            if (mismatches++ == 0)
                failure = label + ", " + message;
        };
        // The limit: limit x ceil(C x 2048) <= 2^32 - 1 < (limit + 1) x ceil(C x 2048).
        if (limit == 0 || uint64_t(limit) * ceilQ > 0xFFFFFFFFull || (uint64_t(limit) + 1) * ceilQ <= 0xFFFFFFFFull)
            fail("HashGrids_MaxSamplesPerCellPerFrame is not floor((2^32 - 1) / ceil(C x 2048))");

        uploadSelfTestUniforms(ctx, [&](GIUniformBlock &block) {
            block.iiSecondaryVertexRadianceClamping = C;
            block.hashGridsMaxSamplesPerCellPerFrame = limit;
        });

        std::vector<uint32_t> records(size_t(S) * GI_SELFTEST_QUANT_RECORD_UINTS);
        for (uint32_t r = 0; r < S; ++r)
        {
            uint32_t *w = records.data() + GI_SELFTEST_QUANT_RECORD_UINTS * r;
            w[0] = giFloatToBits(batch.radiance[r].x);
            w[1] = giFloatToBits(batch.radiance[r].y);
            w[2] = giFloatToBits(batch.radiance[r].z);
            w[3] = batch.cell[r];
        }
        const VkDeviceSize recordBytes = VkDeviceSize(records.size()) * sizeof(uint32_t);
        const VkDeviceSize quantizedBytes = VkDeviceSize(S) * GI_SELFTEST_QUANT_QUANTIZED_UINTS * sizeof(uint32_t);
        const VkDeviceSize cellOutputOffset = VkDeviceSize(kQuantCellOutputBase) * sizeof(uint32_t);
        const VkDeviceSize cellBytes = VkDeviceSize(K) * kQuantCellBytes;

        submitOneTime(ctx, [&](VkCommandBuffer cmd) {
            recordUpload(cmd, selfTest.getBuffer(), 0, records.data(), recordBytes);
            ctx.barriers.fillBuffer(cmd, selfTest.getBuffer(), recordBytes, quantizedBytes, kUnwritten);
            ctx.barriers.fillBuffer(cmd, selfTest.getBuffer(), cellOutputOffset, cellBytes, kUnwritten);
            ctx.barriers.fillBuffer(cmd, cells.getBuffer(), 0, cellBytes, 0u);
            ctx.barriers.tc(cmd);
            pipeline->bindPipeline(cmd);
            GIPushConstants accumulate{};
            accumulate.arg0 = 0;
            accumulate.arg1 = S;
            accumulate.arg2 = static_cast<uint32_t>(N);
            accumulate.arg3 = 0;
            pipeline->pushConstants(cmd, &accumulate);
            ctx.barriers.dispatch(cmd, static_cast<uint32_t>((N + WAVE_SIZE - 1) / WAVE_SIZE));
            ctx.barriers.cc(cmd);
            GIPushConstants recover{};
            recover.arg0 = kQuantCellOutputBase;
            recover.arg1 = K;
            recover.arg3 = 1;
            pipeline->pushConstants(cmd, &recover);
            ctx.barriers.dispatch(cmd, (K + WAVE_SIZE - 1) / WAVE_SIZE);
            ctx.barriers.ct(cmd);
            ctx.barriers.copyBuffer(cmd, selfTest.getBuffer(), readback.getBuffer(), selfTestBytes);
            ctx.barriers.copyBuffer(cmd, cells.getBuffer(), readback.getBuffer(), cellBytes, 0, selfTestBytes);
            ctx.barriers.hostRead(cmd);
        });
        totalRecords += S;
        totalSamples += N;

        const uint32_t *words = readbackWords(readback);
        const uint32_t *gpuQuantized = words + GI_SELFTEST_QUANT_RECORD_UINTS * S;
        const uint32_t *gpuRecovered = words + kQuantCellOutputBase;
        const uint32_t *gpuCells = words + selfTestBytes / sizeof(uint32_t);

        // ---- Records: HashGrids_QuantilizeRadiance against giHashGridsQuantizeRadiance, the
        // bound ceil(C x 2048) and the per-sample error |q / 2048 - c| <= 1 / 4096.
        std::vector<glm::uvec3> q(S);
        std::vector<glm::dvec3> clamped(S);
        double batchSampleError = 0.0;
        for (uint32_t r = 0; r < S; ++r)
        {
            const glm::vec3 &radiance = batch.radiance[r];
            const glm::uvec3 ref = giHashGridsQuantizeRadiance(radiance, C);
            const glm::uvec3 gpu(gpuQuantized[3 * r + 0], gpuQuantized[3 * r + 1], gpuQuantized[3 * r + 2]);
            q[r] = ref;
            const std::string where = "record " + std::to_string(r) + " (radiance " + radianceText(radiance) + ")";
            if (gpu != ref)
                fail(where + ": HashGrids_QuantilizeRadiance = " + uvec3Text(gpu) + ", giHashGridsQuantizeRadiance = " +
                     uvec3Text(ref));
            for (int ch = 0; ch < 3; ++ch)
            {
                clamped[r][ch] = double(giSanitizeNonNeg(radiance[ch], C));
                if (uint64_t(gpu[ch]) > ceilQ || uint64_t(ref[ch]) > ceilQ)
                    fail(where + ": channel " + std::to_string(ch) + " quantized to " + std::to_string(gpu[ch]) +
                         " (CPU " + std::to_string(ref[ch]) + "), above ceil(C x 2048) = " + std::to_string(ceilQ));
                const double error = std::abs(double(gpu[ch]) / 2048.0 - clamped[r][ch]) * 4096.0;
                batchSampleError = std::max(batchSampleError, error);
                if (error > 1.0 + 1e-9)
                    fail(where + ": channel " + std::to_string(ch) + " dequantizes to " +
                         numberText(double(gpu[ch]) / 2048.0) + ", " + numberText(error) +
                         " / 4096 away from the clamped radiance " + numberText(clamped[r][ch]));
            }
        }

        // ---- Cells: sums against the CPU sequential model, the sample count, and the values
        // HashGrids_GetUpdateCellRadiance recovers.
        std::vector<std::vector<uint32_t>> recordsOfCell(K);
        for (uint32_t r = 0; r < S; ++r)
            recordsOfCell[batch.cell[r]].push_back(r);
        uint32_t batchExact = 0, batchSaturated = 0, batchBounded = 0, batchEmpty = 0;
        double batchMeanError = 0.0;
        uint64_t batchLargestSum = 0;
        for (uint32_t k = 0; k < K; ++k)
        {
            const std::vector<uint32_t> &rs = recordsOfCell[k];
            const uint64_t count = uint64_t(R) * rs.size();
            const uint64_t added = std::min<uint64_t>(count, limit);
            const glm::uvec4 gpu(gpuCells[4 * k + 0], gpuCells[4 * k + 1], gpuCells[4 * k + 2], gpuCells[4 * k + 3]);
            const glm::vec4 recovered(giBitsToFloat(gpuRecovered[4 * k + 0]), giBitsToFloat(gpuRecovered[4 * k + 1]),
                                      giBitsToFloat(gpuRecovered[4 * k + 2]), giBitsToFloat(gpuRecovered[4 * k + 3]));
            const std::string where = "cell " + std::to_string(k) + " (" + std::to_string(count) + " samples of " +
                                      std::to_string(rs.size()) + " records)";
            if (uint64_t(gpu.w) != count)
                fail(where + ": sample count w = " + std::to_string(gpu.w) + ", expected " + std::to_string(count));

            // All samples added (count <= limit): the CPU sequential model, valid for any order.
            glm::uvec4 model(0u);
            if (count <= limit)
            {
                for (uint32_t rep = 0; rep < R; ++rep)
                    for (uint32_t r : rs)
                        giHashGridsAccumulateSample(model, batch.radiance[r], C, limit);
                if (uint64_t(model.w) != count)
                    fail(where + ": giHashGridsAccumulateSample counted " + std::to_string(model.w) + " samples");
            }

            bool known = true; // the set of added samples is determined (no order dependence)
            for (int ch = 0; ch < 3; ++ch)
            {
                std::vector<uint32_t> values;
                values.reserve(rs.size());
                for (uint32_t r : rs)
                    values.push_back(q[r][ch]);
                uint64_t lo = 0;
                uint64_t hi = 0;
                if (count <= limit)
                {
                    uint64_t sum = 0;
                    for (uint32_t v : values)
                        sum += uint64_t(v) * R;
                    if (sum != model[ch])
                        fail(where + ": channel " + std::to_string(ch) + ": giHashGridsAccumulateSample sums to " +
                             std::to_string(model[ch]) + ", the uint64 sum is " + std::to_string(sum) + " (overflow)");
                    lo = hi = sum;
                }
                else
                {
                    // Only `limit` samples are added; which ones depends on the atomic order. The
                    // sum lies between the smallest and the largest `limit` of the multiset (each
                    // record R times); equal if all records quantize alike.
                    std::sort(values.begin(), values.end());
                    uint64_t remaining = limit;
                    for (size_t i = 0; i < values.size() && remaining > 0; ++i)
                    {
                        const uint64_t take = std::min<uint64_t>(R, remaining);
                        lo += take * values[i];
                        remaining -= take;
                    }
                    remaining = limit;
                    for (size_t i = values.size(); i > 0 && remaining > 0; --i)
                    {
                        const uint64_t take = std::min<uint64_t>(R, remaining);
                        hi += take * values[i - 1];
                        remaining -= take;
                    }
                    if (lo != hi)
                        known = false;
                }
                if (hi > 0xFFFFFFFFull)
                    fail(where + ": channel " + std::to_string(ch) + ": the CPU model sums to " + std::to_string(hi) +
                         " > 2^32 - 1, so HashGrids_MaxSamplesPerCellPerFrame does not prevent overflow");
                if (uint64_t(gpu[ch]) < lo || uint64_t(gpu[ch]) > hi)
                    fail(where + ": channel " + std::to_string(ch) + " sum = " + std::to_string(gpu[ch]) +
                         (lo == hi ? ", CPU sequential model " + std::to_string(lo)
                                   : ", expected within [" + std::to_string(lo) + ", " + std::to_string(hi) +
                                         "] (the smallest / largest " + std::to_string(limit) + " samples)"));
                batchLargestSum = std::max<uint64_t>(batchLargestSum, gpu[ch]);
            }
            if (count == 0)
                ++batchEmpty;
            else if (count <= limit)
                ++batchExact;
            else if (known)
                ++batchSaturated;
            else
                ++batchBounded;

            // HashGrids_GetUpdateCellRadiance: w = min(count, limit), xyz = sum / 2048.
            if (double(recovered.w) != double(added))
                fail(where + ": recovered w = " + floatText(recovered.w) + ", expected min(count, limit) = " +
                     std::to_string(added));
            for (int ch = 0; ch < 3; ++ch)
            {
                const double sum = double(gpu[ch]); // dequantized sum x 2048, exact
                const double value = double(recovered[ch]);
                if (!(std::abs(value - sum / 2048.0) <= sum / 2048.0 * kQuantConversionTolerance))
                    fail(where + ": channel " + std::to_string(ch) + " recovered " + floatText(recovered[ch]) +
                         ", sum / 2048 = " + numberText(sum / 2048.0));
                if (added == 0)
                    continue;
                // Mean of the dequantized samples, sum / (2048 added), against the mean of the
                // clamped radiance: each sample is off by at most 1 / 4096. Computed in units of
                // 1 / 4096 as |sum - 2048 x (sum of c)| x 2 / added, which stays exact in double.
                double cMin = std::numeric_limits<double>::max();
                double cMax = 0.0;
                double cSum = 0.0;
                for (uint32_t r : rs)
                {
                    cMin = std::min(cMin, clamped[r][ch]);
                    cMax = std::max(cMax, clamped[r][ch]);
                    cSum += clamped[r][ch] * R;
                }
                const double a = double(added);
                if (count <= limit || cMin == cMax)
                {
                    const double cTotal = count <= limit ? cSum : cMin * a;
                    const double error = std::abs(sum - 2048.0 * cTotal) * 2.0 / a;
                    batchMeanError = std::max(batchMeanError, error);
                    if (error > 1.0 + 1e-6)
                        fail(where + ": channel " + std::to_string(ch) + " dequantized mean " +
                             numberText(sum / 2048.0 / a) + ", clamped radiance mean " + numberText(cTotal / a) +
                             ": error " + numberText(error) + " / 4096");
                }
                else if (sum < 2048.0 * cMin * a - 0.5 * a - 1e-6 * a || sum > 2048.0 * cMax * a + 0.5 * a + 1e-6 * a)
                {
                    fail(where + ": channel " + std::to_string(ch) + " dequantized mean " +
                         numberText(sum / 2048.0 / a) + " outside the clamped radiance range [" + numberText(cMin) +
                         ", " + numberText(cMax) + "] +- 1 / 4096");
                }
            }
        }
        if (mismatches > 1)
            failure += " (" + std::to_string(mismatches) + " failed checks in this batch)";

        exactCells += batchExact;
        saturatedCells += batchSaturated;
        boundedCells += batchBounded;
        emptyCells += batchEmpty;
        maxSampleError = std::max(maxSampleError, batchSampleError);
        maxMeanError = std::max(maxMeanError, batchMeanError);
        largestSum = std::max(largestSum, batchLargestSum);

        char line[512];
        std::snprintf(line, sizeof(line),
                      "%s: %u records x %u = %llu samples into %u cells (%u exact, %u saturated at the limit, %u "
                      "bounded past the limit, %u empty); max sample error %.4f / 4096, max cell mean error %.4f / "
                      "4096, largest channel sum %llu%s",
                      label.c_str(), S, R, static_cast<unsigned long long>(N), K, batchExact, batchSaturated,
                      batchBounded, batchEmpty, batchSampleError, batchMeanError,
                      static_cast<unsigned long long>(batchLargestSum), failure.empty() ? "  OK" : "  FAILED");
        result.details.push_back(line);
        if (!failure.empty() && result.failure.empty())
            result.failure = failure;
    }

    result.passed = result.failure.empty();
    if (result.passed)
    {
        char summary[768];
        std::snprintf(summary, sizeof(summary),
                      "%zu batches, %u records, %llu samples: HashGrids_QuantilizeRadiance equals "
                      "giHashGridsQuantizeRadiance (NaN, +-Inf, negative, > C and halfway inputs), <= ceil(C x 2048), "
                      "within 1/4096 of the clamped radiance (max %.4f / 4096); cell sums equal the CPU sequential "
                      "model (%u exact, %u saturated at HashGrids_MaxSamplesPerCellPerFrame, %u bounded, %u empty), "
                      "no overflow (largest sum %llu); dequantized cell means within 1/4096 (max %.4f / 4096); seed "
                      "%s",
                      batches.size(), totalRecords, static_cast<unsigned long long>(totalSamples), maxSampleError,
                      exactCells, saturatedCells, boundedCells, emptyCells, static_cast<unsigned long long>(largestSum),
                      maxMeanError, hex32(seed).c_str());
        result.summary = summary;
    }
    else
    {
        result.summary = "FAILED: " + result.failure;
    }
    return result;
}

// =============================================================================================
// GISelfTestOcta inputs
// =============================================================================================
namespace
{
// g_SelfTestBuffer layout of one GISelfTestOcta submission (from uint 0):
//   direction batch  [0, kOctaDirectionOutputBase)        cases, 3 uints each
//                    [kOctaDirectionOutputBase, + 23 B)   outputs, B <= kOctaDirectionCasesPerBatch
//   texel batch      [0, kOctaTexelOutputBase)            cases, 4 uints each
//                    [kOctaTexelOutputBase, + 7 T)        outputs, T <= kOctaTexelCasesPerBatch
constexpr uint32_t kOctaDirectionCasesPerBatch = 448;
constexpr uint32_t kOctaDirectionOutputBase = kOctaDirectionCasesPerBatch * GI_SELFTEST_OCTA_DIRECTION_INPUT_UINTS;
constexpr uint32_t kOctaDirectionRegionUints =
    kOctaDirectionOutputBase + kOctaDirectionCasesPerBatch * GI_SELFTEST_OCTA_DIRECTION_OUTPUT_UINTS;
static_assert(kOctaDirectionRegionUints <= GI_SELFTEST_BUFFER_UINTS, "GISelfTestOcta direction batch must fit");
constexpr uint32_t kOctaTexelCasesPerBatch = 1024;
constexpr uint32_t kOctaTexelOutputBase = kOctaTexelCasesPerBatch * GI_SELFTEST_OCTA_TEXEL_INPUT_UINTS;
constexpr uint32_t kOctaTexelRegionUints =
    kOctaTexelOutputBase + kOctaTexelCasesPerBatch * GI_SELFTEST_OCTA_TEXEL_OUTPUT_UINTS;
static_assert(kOctaTexelRegionUints <= GI_SELFTEST_BUFFER_UINTS, "GISelfTestOcta texel batch must fit");

// GISelfTestOcta bounds; "measured" = Intel Arc iGPU, seed 0x5EED4A5.
// The decoded directions must be finite with 1 - dot(D, decoded) <= epsilon and
// |length - 1| <= epsilon:
//   kOctaRoundTripEpsilon (1e-5): full sphere, unitVectorToOctahedron01 -> octahedron01ToUnitVector,
//     directly and through the unorm16 x 2 storage of ray directions and probe normals (no
//     transcendentals, normalized). Measured max 2.5e-7, the float rounding of the inputs and of
//     the dot (CPU mirror: 2.4e-7). 1e-5 is 40x that and 0.26 degrees.
//   kOctaHemiRoundTripEpsilon (1e-4): hemiOctahedron01ToUnitVectorA (continuous round trip, texel
//     centres, texel -> direction against the CPU decode). It builds x, y from sincos without
//     normalizing; the GPU's sin / cos are off by up to ~1.7e-5 absolute (Vulkan allows 2^-11),
//     which shows up mostly as a length error: measured max 1 - dot 2.8e-5 and |length - 1|
//     3.0e-5 (CPU mirror ~1e-7), max angle to D 1.5e-5 rad. 1e-4 is 3.3x the measured value; a
//     wrong constant or term in the mapping shows up far above it.
// kOctaTexelCentreMinDot: dot(D, centre of D's texel), the 8 x 8 quantization. The CPU
// mirror's worst case over the hemisphere is 0.9536 (the texel
// corners); measured 0.953467 on GPU and CPU. 0.95 leaves 0.0035.
constexpr double kOctaRoundTripEpsilon = 1e-5;
constexpr double kOctaHemiRoundTripEpsilon = 1e-4;
constexpr double kOctaTexelCentreMinDot = 0.95;
// GPU against CPU on the same float input (max-norm, uv units), and the texel -> direction ->
// texel round trip. A probe texel may differ from the CPU mirror's / the sampled texel only by one
// in an axis whose edge lies within the same tolerance of the reference uv (counted, reported).
//   kOctaHemiUvTolerance (2^-20 = 9.5e-7): unitVectorToHemiOctahedron01A (GPU sqrt, b / a and
//     atan are not correctly rounded). Measured max 1.2e-7 (1-2 float steps).
//   kOctaFullUvTolerance (2^-20): unitVectorToOctahedron01 (one division). Measured max 6.0e-8.
//   octaRoundTripUvTolerance(uv): unitVectorToHemiOctahedron01A(hemiOctahedron01ToUnitVectorA(uv)).
//     2^-18 (measured max 3.7e-7, CPU mirror 1.2e-7) plus the loss at the pole: near it the
//     decoded z = 1 - r^2 is a float in [0.5, 1] (error below 2^-24 with the rounding of r^2), so
//     the encoder's sqrt(1 - z) recovers the radius r = max(|2u - 1|, |2v - 1|) only to
//     min(2^-25 / r, 2^-12) and uv (half the radius error) to min(2^-26 / r, 2^-13).
constexpr double kOctaHemiUvTolerance = 1.0 / 1048576.0;      // 2^-20
constexpr double kOctaFullUvTolerance = 1.0 / 1048576.0;      // 2^-20
constexpr double kOctaRoundTripUvTolerance = 1.0 / 262144.0;  // 2^-18, away from the pole

double octaRoundTripUvTolerance(glm::vec2 uv)
{
    const double r = std::max(std::abs(2.0 * uv.x - 1.0), std::abs(2.0 * uv.y - 1.0));
    const double pole = r > 0.0 ? std::min(std::ldexp(1.0, -26) / r, std::ldexp(1.0, -13)) : std::ldexp(1.0, -13);
    return kOctaRoundTripUvTolerance + pole;
}

enum GIOctaSet : uint32_t
{
    kOctaSetFibonacci,
    kOctaSetRandom,
    kOctaSetSeams,
    kOctaSetPolesEquator,
    kOctaSetDiagonals,
    kOctaSetTexelEdges,
    kOctaSetCount
};

constexpr const char *kOctaSetNames[kOctaSetCount] = {
    "Fibonacci sphere",
    "random uniform sphere",
    "axes, octant seams and diagonals with +-0 components",
    "near the poles and the equator",
    "near |x| = |y| (phi = 1/2, texel edge uv = 1/2)",
    "probe texel edges and corners (CPU decode of uv = k / 8)",
};

struct GIOctaDirections
{
    std::vector<glm::vec3> directions;
    std::vector<uint32_t> set;

    void add(uint32_t s, glm::vec3 d)
    {
        directions.push_back(d);
        set.push_back(s);
    }
};

// Unit vector computed in double and rounded per component: |component| <= 1, signs of zero kept.
glm::vec3 octaUnitFloat(double x, double y, double z)
{
    const double l = std::sqrt(x * x + y * y + z * z);
    return glm::vec3(float(x / l), float(y / l), float(z / l));
}

GIOctaDirections makeOctaDirections(std::mt19937 &rng)
{
    const double pi = 3.14159265358979323846;
    const float zeros[2] = {0.0f, -0.0f};
    const double signs[2] = {1.0, -1.0};
    std::uniform_real_distribution<double> azimuth(0.0, 2.0 * pi);
    GIOctaDirections out;

    // Fibonacci sphere: z uniform in equal-area bands, golden-angle azimuth. Its upper half is a
    // Fibonacci hemisphere for the probe mapping.
    constexpr uint32_t kFibonacci = 2048;
    const double golden = pi * (3.0 - std::sqrt(5.0));
    for (uint32_t i = 0; i < kFibonacci; ++i)
    {
        const double z = 1.0 - (2.0 * i + 1.0) / kFibonacci;
        const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
        out.add(kOctaSetFibonacci, octaUnitFloat(r * std::cos(golden * i), r * std::sin(golden * i), z));
    }

    // Uniform random directions (normalized Gaussian).
    constexpr uint32_t kRandom = 2048;
    std::normal_distribution<double> normal(0.0, 1.0);
    for (uint32_t i = 0; i < kRandom;)
    {
        const double x = normal(rng);
        const double y = normal(rng);
        const double z = normal(rng);
        if (x * x + y * y + z * z < 1e-12)
            continue;
        out.add(kOctaSetRandom, octaUnitFloat(x, y, z));
        ++i;
    }

    // Axes with every sign of the zero components.
    for (int a = 0; a < 3; ++a)
        for (double s : signs)
            for (float z1 : zeros)
                for (float z2 : zeros)
                {
                    glm::vec3 v;
                    v[a] = float(s);
                    v[(a + 1) % 3] = z1;
                    v[(a + 2) % 3] = z2;
                    out.add(kOctaSetSeams, v);
                }
    // Diagonals of the coordinate planes (third component +-0) and of space.
    const float h = octaUnitFloat(1.0, 1.0, 0.0).x;
    const int pairs[3][3] = {{0, 1, 2}, {0, 2, 1}, {1, 2, 0}};
    for (const auto &p : pairs)
        for (double sa : signs)
            for (double sb : signs)
                for (float zc : zeros)
                {
                    glm::vec3 v;
                    v[p[0]] = float(sa) * h;
                    v[p[1]] = float(sb) * h;
                    v[p[2]] = zc;
                    out.add(kOctaSetSeams, v);
                }
    for (double sx : signs)
        for (double sy : signs)
            for (double sz : signs)
                out.add(kOctaSetSeams, octaUnitFloat(sx, sy, sz));
    // Equator (z = +-0: the probe hemisphere's rim and the full-sphere fold seam).
    for (float zc : zeros)
        for (int k = 0; k < 32; ++k)
        {
            glm::vec3 v = octaUnitFloat(std::cos(k * pi / 16.0), std::sin(k * pi / 16.0), 0.0);
            v.z = zc;
            out.add(kOctaSetSeams, v);
        }
    // Meridians: x or y = +-0 with z != 0 (fold sign of a zero component below the equator).
    for (double z : {0.3, 0.8, -0.3, -0.8})
        for (int zeroAxis = 0; zeroAxis < 2; ++zeroAxis)
            for (float zc : zeros)
                for (double so : signs)
                {
                    const double r = std::sqrt(1.0 - z * z);
                    glm::vec3 v = zeroAxis == 0 ? octaUnitFloat(0.0, so * r, z) : octaUnitFloat(so * r, 0.0, z);
                    v[zeroAxis] = zc;
                    out.add(kOctaSetSeams, v);
                }

    // Near the poles: z = +-(1 - delta).
    for (double delta : {std::ldexp(1.0, -24), std::ldexp(1.0, -22), std::ldexp(1.0, -20), 1e-5, 1e-4, 1e-3})
        for (double sz : signs)
            for (int k = 0; k < 4; ++k)
            {
                const double z = sz * (1.0 - delta);
                const double r = std::sqrt(1.0 - z * z);
                const double phi = azimuth(rng);
                out.add(kOctaSetPolesEquator, octaUnitFloat(r * std::cos(phi), r * std::sin(phi), z));
            }
    // At the poles with tiny (also subnormal) x, y. No subnormal x, y below the equator: there
    // the full-sphere encoding folds by the sign of x and y, so a GPU that flushes subnormals to
    // zero legitimately picks another (equivalent) corner of the square for the same direction.
    const float denormMin = std::numeric_limits<float>::denorm_min();
    const glm::vec3 polar[] = {
        {1e-30f, 3e-31f, 1.0f}, {-1e-30f, 1e-30f, 1.0f}, {1e-38f, -0.0f, 1.0f},
        {denormMin, 0.0f, 1.0f}, {0.0f, -denormMin, 1.0f}, {1e-30f, -1e-30f, -1.0f},
    };
    for (const glm::vec3 &v : polar)
        out.add(kOctaSetPolesEquator, v);
    // Near the equator: z = +-0, +-denorm_min, +-FLT_MIN, +-2^-24, +-1e-6, +-1e-3.
    const float equatorZ[] = {0.0f,
                              -0.0f,
                              denormMin,
                              -denormMin,
                              std::numeric_limits<float>::min(),
                              -std::numeric_limits<float>::min(),
                              std::ldexp(1.0f, -24),
                              -std::ldexp(1.0f, -24),
                              1e-6f,
                              -1e-6f,
                              1e-3f,
                              -1e-3f};
    for (float z : equatorZ)
        for (int k = 0; k < 4; ++k)
        {
            const double r = std::sqrt(1.0 - double(z) * double(z));
            const double phi = azimuth(rng);
            glm::vec3 v(float(r * std::cos(phi)), float(r * std::sin(phi)), z);
            out.add(kOctaSetPolesEquator, v);
        }

    // |x| = |y| exactly (atan(1): phi = 1/2 puts uv on the texel edge 4 / 8) and 1 or 4 float
    // steps off it, in every quadrant.
    for (float z : {0.0f, 0.1f, 0.35f, 0.6f, 0.85f, 0.97f, -0.5f})
        for (double sx : signs)
            for (double sy : signs)
                for (int steps : {0, 1, -1, 4, -4})
                {
                    const float c = float(std::sqrt((1.0 - double(z) * double(z)) / 2.0));
                    float y = c;
                    for (int s = 0; s < std::abs(steps); ++s)
                        y = std::nextafter(y, steps > 0 ? 2.0f : 0.0f);
                    out.add(kOctaSetDiagonals, glm::vec3(float(sx) * c, float(sy) * y, z));
                }

    // Probe texel corners (i / 8, j / 8) and points on the inner texel edges, decoded by the CPU
    // mirror: their uv lies on (or within float rounding of) a texel edge.
    auto addDecoded = [&](glm::vec2 uv) {
        const glm::vec3 d = giHemiOctahedron01ToUnitVectorA(uv);
        out.add(kOctaSetTexelEdges, octaUnitFloat(d.x, d.y, d.z));
    };
    const float inv = 1.0f / float(SSRC_PROBE_TEXTURE_SIZE);
    for (int j = 0; j <= SSRC_PROBE_TEXTURE_SIZE; ++j)
        for (int i = 0; i <= SSRC_PROBE_TEXTURE_SIZE; ++i)
            addDecoded(glm::vec2(float(i) * inv, float(j) * inv));
    for (int k = 1; k < SSRC_PROBE_TEXTURE_SIZE; ++k)
        for (int axis = 0; axis < 2; ++axis)
            for (int n = 0; n < 4; ++n)
            {
                glm::vec2 uv;
                uv[axis] = float(k) * inv;
                uv[1 - axis] = uniformF(rng, 0.0f, 1.0f);
                addDecoded(uv);
            }
    return out;
}

struct GIOctaTexelCase
{
    glm::ivec2 texel;
    glm::vec2 texelUV; // position inside the texel, [0, 1)^2 (SSRC_SampleProbeUpdateRays' u2)
};

// Every texel: centre, the 4 corners, the 4 edge midpoints and 7 random positions; the largest
// float below 1 stands for the far edges (u2 < 1).
std::vector<GIOctaTexelCase> makeOctaTexelCases(std::mt19937 &rng)
{
    const float oneMinus = std::nextafter(1.0f, 0.0f);
    const glm::vec2 fixedUV[] = {
        {0.5f, 0.5f},     {0.0f, 0.0f},     {0.0f, oneMinus}, {oneMinus, 0.0f},     {oneMinus, oneMinus},
        {0.5f, 0.0f},     {0.0f, 0.5f},     {0.5f, oneMinus}, {oneMinus, 0.5f},
    };
    constexpr uint32_t kRandomPerTexel = 7;
    std::vector<GIOctaTexelCase> cases;
    for (int y = 0; y < SSRC_PROBE_TEXTURE_SIZE; ++y)
        for (int x = 0; x < SSRC_PROBE_TEXTURE_SIZE; ++x)
        {
            for (const glm::vec2 &uv : fixedUV)
                cases.push_back({glm::ivec2(x, y), uv});
            for (uint32_t r = 0; r < kRandomPerTexel; ++r)
                cases.push_back({glm::ivec2(x, y), glm::vec2(std::min(uniformF(rng, 0.0f, 1.0f), oneMinus),
                                                             std::min(uniformF(rng, 0.0f, 1.0f), oneMinus))});
        }
    return cases;
}

std::string vec2Text(glm::vec2 v)
{
    return "(" + floatText(v.x) + ", " + floatText(v.y) + ")";
}

std::string ivec2Text(glm::ivec2 v)
{
    return "(" + std::to_string(v.x) + ", " + std::to_string(v.y) + ")";
}

// Value and bits of each component (signs of zero are part of the input).
std::string directionText(glm::vec3 v)
{
    return radianceText(v);
}

glm::vec2 wordsToVec2(const uint32_t *w)
{
    return glm::vec2(giBitsToFloat(w[0]), giBitsToFloat(w[1]));
}

glm::vec3 wordsToVec3(const uint32_t *w)
{
    return glm::vec3(giBitsToFloat(w[0]), giBitsToFloat(w[1]), giBitsToFloat(w[2]));
}

glm::ivec2 wordsToIvec2(const uint32_t *w)
{
    return glm::ivec2(static_cast<int32_t>(w[0]), static_cast<int32_t>(w[1]));
}

double dotD(glm::vec3 a, glm::vec3 b)
{
    return double(a.x) * double(b.x) + double(a.y) * double(b.y) + double(a.z) * double(b.z);
}

double lengthD(glm::vec3 a)
{
    return std::sqrt(dotD(a, a));
}

// Angle (rad) between a and b, independent of their lengths.
double angleD(glm::vec3 a, glm::vec3 b)
{
    const double cx = double(a.y) * double(b.z) - double(a.z) * double(b.y);
    const double cy = double(a.z) * double(b.x) - double(a.x) * double(b.z);
    const double cz = double(a.x) * double(b.y) - double(a.y) * double(b.x);
    return std::atan2(std::sqrt(cx * cx + cy * cy + cz * cz), dotD(a, b));
}

bool finite3(glm::vec3 v)
{
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool inUnitSquare(glm::vec2 v)
{
    return v.x >= 0.0f && v.x <= 1.0f && v.y >= 0.0f && v.y <= 1.0f;
}

bool texelInRange(glm::ivec2 t)
{
    return t.x >= 0 && t.x < SSRC_PROBE_TEXTURE_SIZE && t.y >= 0 && t.y < SSRC_PROBE_TEXTURE_SIZE;
}

double maxAbsDiff(glm::vec2 a, glm::vec2 b)
{
    return std::max(std::abs(double(a.x) - double(b.x)), std::abs(double(a.y) - double(b.y)));
}

// True if `texel` differs from `reference` only by one texel in an axis whose shared edge lies
// within `tolerance` (uv units) of referenceUV, i.e. the two uv straddle a texel edge.
bool octaEdgeNeighbour(glm::ivec2 texel, glm::ivec2 reference, glm::vec2 referenceUV, double tolerance)
{
    for (int a = 0; a < 2; ++a)
    {
        if (texel[a] == reference[a])
            continue;
        if (std::abs(texel[a] - reference[a]) != 1)
            return false;
        const double edge = double(std::max(texel[a], reference[a])) / double(SSRC_PROBE_TEXTURE_SIZE);
        if (!(std::abs(double(referenceUV[a]) - edge) <= tolerance))
            return false;
    }
    return true;
}

// Worst values over a set of direction cases.
struct GIOctaDirectionStats
{
    uint32_t cases{0};
    uint32_t hemiCases{0};
    uint32_t edgeNeighbours{0};      // GPU probe texel != CPU mirror texel, accepted at an edge
    double hemiRoundTrip{0.0};       // max 1 - dot(D, hemiOctahedron01ToUnitVectorA(UV))
    double fullRoundTrip{0.0};       // max 1 - dot(D, octahedron01ToUnitVector(Oct))
    double packedRoundTrip{0.0};     // max 1 - dot, unorm16 x 2 ray direction
    double probeNormalRoundTrip{0.0}; // max 1 - dot, probe normal
    double lengthError{0.0};         // max |length - 1| of the decoded directions
    double hemiAngle{0.0};           // max angle (rad) between D and hemiOctahedron01ToUnitVectorA(UV)
    double minCentreDot{1.0};        // min dot(D, centre of the GPU texel)
    double minCentreDotCpu{1.0};     // min dot(D, centre of the CPU mirror texel), CPU only
    double hemiUvDiff{0.0};          // max |UV_GPU - UV_CPU|
    double fullUvDiff{0.0};          // max |Oct_GPU - Oct_CPU|

    void merge(const GIOctaDirectionStats &o)
    {
        cases += o.cases;
        hemiCases += o.hemiCases;
        edgeNeighbours += o.edgeNeighbours;
        hemiRoundTrip = std::max(hemiRoundTrip, o.hemiRoundTrip);
        fullRoundTrip = std::max(fullRoundTrip, o.fullRoundTrip);
        packedRoundTrip = std::max(packedRoundTrip, o.packedRoundTrip);
        probeNormalRoundTrip = std::max(probeNormalRoundTrip, o.probeNormalRoundTrip);
        lengthError = std::max(lengthError, o.lengthError);
        hemiAngle = std::max(hemiAngle, o.hemiAngle);
        minCentreDot = std::min(minCentreDot, o.minCentreDot);
        minCentreDotCpu = std::min(minCentreDotCpu, o.minCentreDotCpu);
        hemiUvDiff = std::max(hemiUvDiff, o.hemiUvDiff);
        fullUvDiff = std::max(fullUvDiff, o.fullUvDiff);
    }
};

std::string sciText(double v)
{
    char s[32];
    std::snprintf(s, sizeof(s), "%.3g", v);
    return s;
}
} // namespace

// =============================================================================================
// GISelfTestOcta
// =============================================================================================
GISelfTestResult giSelfTestOcta(const GISelfTestContext &ctx, uint32_t seed)
{
    GISelfTestResult result;
    result.name = "GISelfTestOcta";

    std::mt19937 rng(seed ^ 0x0C7A4ED5u);
    const GIOctaDirections dirs = makeOctaDirections(rng);
    const std::vector<GIOctaTexelCase> texelCases = makeOctaTexelCases(rng);
    if (texelCases.size() > kOctaTexelCasesPerBatch)
        throw std::logic_error("SSRC_GI: GISelfTestOcta: too many texel cases for one batch");

    std::unique_ptr<ComputePipeline> pipeline = giCreateComputePipeline(ctx.device, ctx.resources, GIKernel::SELF_TEST_OCTA);
    StorageBufferResource &selfTest = ctx.resources.buffer(GIBuf::SELF_TEST);
    const uint32_t maxOutputWords = std::max(kOctaDirectionCasesPerBatch * GI_SELFTEST_OCTA_DIRECTION_OUTPUT_UINTS,
                                             kOctaTexelCasesPerBatch * GI_SELFTEST_OCTA_TEXEL_OUTPUT_UINTS);
    GIReadbackBuffer readback(ctx.device, VkDeviceSize(maxOutputWords) * sizeof(uint32_t));

    // One submission: upload the cases, pre-fill the outputs, dispatch, copy the outputs back.
    auto dispatch = [&](uint32_t mode, const std::vector<uint32_t> &input, uint32_t count, uint32_t outputBase,
                        uint32_t outputUintsPerCase) {
        const VkDeviceSize inputBytes = VkDeviceSize(input.size()) * sizeof(uint32_t);
        const VkDeviceSize outputOffset = VkDeviceSize(outputBase) * sizeof(uint32_t);
        const VkDeviceSize outputBytes = VkDeviceSize(count) * outputUintsPerCase * sizeof(uint32_t);
        submitOneTime(ctx, [&](VkCommandBuffer cmd) {
            recordUpload(cmd, selfTest.getBuffer(), 0, input.data(), inputBytes);
            ctx.barriers.fillBuffer(cmd, selfTest.getBuffer(), outputOffset, outputBytes, kUnwritten);
            ctx.barriers.tc(cmd);
            GIPushConstants pc{};
            pc.arg0 = 0;
            pc.arg1 = count;
            pc.arg2 = outputBase;
            pc.arg3 = mode;
            pipeline->bindPipeline(cmd);
            pipeline->pushConstants(cmd, &pc);
            ctx.barriers.dispatch(cmd, (count + WAVE_SIZE - 1) / WAVE_SIZE);
            ctx.barriers.ct(cmd);
            ctx.barriers.copyBuffer(cmd, selfTest.getBuffer(), readback.getBuffer(), outputBytes, outputOffset, 0);
            ctx.barriers.hostRead(cmd);
        });
        return readbackWords(readback);
    };

    uint32_t failedChecks = 0;
    auto fail = [&](const std::string &message) {
        if (failedChecks++ == 0)
            result.failure = message;
    };
    std::vector<std::string> edgeExamples;

    // ---- Direction cases: D -> uv -> texel / decode, full sphere, unorm16 storage.
    std::array<GIOctaDirectionStats, kOctaSetCount> setStats{};
    std::array<uint32_t, kOctaSetCount> setFailures{};
    const uint32_t directionCount = static_cast<uint32_t>(dirs.directions.size());
    uint32_t directionBatches = 0;
    for (uint32_t first = 0; first < directionCount; first += kOctaDirectionCasesPerBatch)
    {
        const uint32_t count = std::min(kOctaDirectionCasesPerBatch, directionCount - first);
        std::vector<uint32_t> input(size_t(count) * GI_SELFTEST_OCTA_DIRECTION_INPUT_UINTS);
        for (uint32_t j = 0; j < count; ++j)
            for (int a = 0; a < 3; ++a)
                input[GI_SELFTEST_OCTA_DIRECTION_INPUT_UINTS * j + a] = giFloatToBits(dirs.directions[first + j][a]);
        const uint32_t *out = dispatch(0u, input, count, kOctaDirectionOutputBase, GI_SELFTEST_OCTA_DIRECTION_OUTPUT_UINTS);
        ++directionBatches;

        for (uint32_t j = 0; j < count; ++j)
        {
            const uint32_t i = first + j;
            const glm::vec3 d = dirs.directions[i];
            const uint32_t s = dirs.set[i];
            GIOctaDirectionStats &st = setStats[s];
            const uint32_t failedBefore = failedChecks;
            ++st.cases;
            const uint32_t *o = out + GI_SELFTEST_OCTA_DIRECTION_OUTPUT_UINTS * j;
            const std::string where =
                "direction case " + std::to_string(i) + " (" + kOctaSetNames[s] + ", D = " + directionText(d) + ")";
            if (std::all_of(o, o + GI_SELFTEST_OCTA_DIRECTION_OUTPUT_UINTS, [](uint32_t v) { return v == kUnwritten; }))
            {
                fail(where + ": GISelfTestOcta wrote no output");
                ++setFailures[s];
                continue;
            }
            const glm::vec2 uv = wordsToVec2(o + 0);
            const glm::ivec2 texel = wordsToIvec2(o + 2);
            const glm::vec3 hemiDecoded = wordsToVec3(o + 4);
            const glm::vec3 centre = wordsToVec3(o + 7);
            const glm::vec2 oct = wordsToVec2(o + 10);
            const glm::vec3 octDecoded = wordsToVec3(o + 12);
            const uint32_t packed = o[15];
            const glm::vec3 packedDecoded = wordsToVec3(o + 16);
            const uint32_t probeNormal = o[19];
            const glm::vec3 probeNormalDecoded = wordsToVec3(o + 20);

            // A decoded direction: finite, 1 - dot(D, decoded) <= epsilon, |length - 1| <= epsilon.
            auto checkDecoded = [&](const char *what, glm::vec3 decoded, double epsilon, double &worst) {
                const double dotValue = dotD(d, decoded);
                const double lengthError = std::abs(lengthD(decoded) - 1.0);
                if (!finite3(decoded))
                {
                    fail(where + ": " + what + " = " + vec3Text(decoded) + " is not finite");
                    return;
                }
                worst = std::max(worst, 1.0 - dotValue);
                st.lengthError = std::max(st.lengthError, lengthError);
                if (!(dotValue >= 1.0 - epsilon))
                    fail(where + ": " + what + " = " + vec3Text(decoded) + ", dot with D = " + numberText(dotValue) +
                         " < 1 - " + sciText(epsilon));
                if (!(lengthError <= epsilon))
                    fail(where + ": " + what + " = " + vec3Text(decoded) + " has length " +
                         numberText(lengthD(decoded)) + " (|length - 1| > " + sciText(epsilon) + ")");
            };

            // Screen probe hemisphere (probe-local z >= 0).
            if (!(d.z < 0.0f))
            {
                ++st.hemiCases;
                const glm::vec2 uvRef = giUnitVectorToHemiOctahedron01A(d);
                const glm::ivec2 texelRef = giProbeOctahedronTexelCoords(uvRef);
                if (!inUnitSquare(uv))
                    fail(where + ": unitVectorToHemiOctahedron01A = " + vec2Text(uv) + " outside [0, 1]^2");
                const double uvDiff = maxAbsDiff(uv, uvRef);
                st.hemiUvDiff = std::max(st.hemiUvDiff, std::isnan(uvDiff) ? 1.0 : uvDiff);
                if (!(uvDiff <= kOctaHemiUvTolerance))
                    fail(where + ": unitVectorToHemiOctahedron01A = " + vec2Text(uv) +
                         ", giUnitVectorToHemiOctahedron01A = " + vec2Text(uvRef) + ": differ by " + sciText(uvDiff) +
                         " (tolerance " + sciText(kOctaHemiUvTolerance) + ")");
                if (!texelInRange(texel))
                    fail(where + ": GetProbeOctahedronTexelCoords = " + ivec2Text(texel) + " outside [0, 7]^2");
                else if (inUnitSquare(uv) && texel != giProbeOctahedronTexelCoords(uv))
                    fail(where + ": GetProbeOctahedronTexelCoords(" + vec2Text(uv) + ") = " + ivec2Text(texel) +
                         ", clamp(int(uv * 8), 0, 7) = " + ivec2Text(giProbeOctahedronTexelCoords(uv)));
                if (texel != texelRef)
                {
                    if (texelInRange(texel) && octaEdgeNeighbour(texel, texelRef, uvRef, kOctaHemiUvTolerance))
                    {
                        ++st.edgeNeighbours;
                        if (edgeExamples.size() < 6)
                            edgeExamples.push_back("D = " + directionText(d) + ": GPU uv " + vec2Text(uv) + " texel " +
                                                   ivec2Text(texel) + ", CPU uv " + vec2Text(uvRef) + " texel " +
                                                   ivec2Text(texelRef));
                    }
                    else
                    {
                        fail(where + ": probe texel " + ivec2Text(texel) + " (uv " + vec2Text(uv) +
                             "), CPU mirror texel " + ivec2Text(texelRef) + " (uv " + vec2Text(uvRef) +
                             "): not a neighbour across a texel edge within " + sciText(kOctaHemiUvTolerance));
                    }
                }
                checkDecoded("hemiOctahedron01ToUnitVectorA(UV)", hemiDecoded, kOctaHemiRoundTripEpsilon,
                             st.hemiRoundTrip);
                if (finite3(hemiDecoded))
                    st.hemiAngle = std::max(st.hemiAngle, angleD(d, hemiDecoded));

                // 8 x 8 quantization: D against the centre of its texel.
                const double centreDot = dotD(d, centre);
                st.minCentreDot = std::min(st.minCentreDot, std::isnan(centreDot) ? -1.0 : centreDot);
                st.minCentreDotCpu = std::min(st.minCentreDotCpu, dotD(d, giHemiOctahedronTexelDirection(texelRef)));
                if (!(centreDot >= kOctaTexelCentreMinDot))
                    fail(where + ": dot(D, centre of texel " + ivec2Text(texel) + " = " + vec3Text(centre) + ") = " +
                         numberText(centreDot) + " < " + numberText(kOctaTexelCentreMinDot));
                if (texelInRange(texel))
                {
                    const glm::vec3 centreRef = giHemiOctahedronTexelDirection(texel);
                    const double centreAgreement = dotD(centre, centreRef);
                    if (!(centreAgreement >= 1.0 - kOctaHemiRoundTripEpsilon))
                        fail(where + ": centre of texel " + ivec2Text(texel) + " = " + vec3Text(centre) +
                             ", giHemiOctahedronTexelDirection = " + vec3Text(centreRef) + " (dot " +
                             numberText(centreAgreement) + ")");
                }
            }

            // Full sphere (ray directions, probe normals).
            const glm::vec2 octRef = giUnitVectorToOctahedron01(d);
            if (!inUnitSquare(oct))
                fail(where + ": unitVectorToOctahedron01 = " + vec2Text(oct) + " outside [0, 1]^2");
            const double octDiff = maxAbsDiff(oct, octRef);
            st.fullUvDiff = std::max(st.fullUvDiff, std::isnan(octDiff) ? 1.0 : octDiff);
            if (!(octDiff <= kOctaFullUvTolerance))
                fail(where + ": unitVectorToOctahedron01 = " + vec2Text(oct) + ", giUnitVectorToOctahedron01 = " +
                     vec2Text(octRef) + ": differ by " + sciText(octDiff) + " (tolerance " +
                     sciText(kOctaFullUvTolerance) + ")");
            checkDecoded("octahedron01ToUnitVector(Oct)", octDecoded, kOctaRoundTripEpsilon, st.fullRoundTrip);
            const uint32_t packedRef = giPackUnorm16x2(oct);
            if (packed != packedRef)
                fail(where + ": packUnorm16x2(" + vec2Text(oct) + ") = " + hex32(packed) + ", giPackUnorm16x2 = " +
                     hex32(packedRef));
            checkDecoded("octahedron01ToUnitVector(unpackUnorm16x2(packUnorm16x2(Oct)))", packedDecoded,
                         kOctaRoundTripEpsilon, st.packedRoundTrip);
            if (probeNormal != packed)
                fail(where + ": PackProbeNormal = " + hex32(probeNormal) + ", packUnorm16x2(unitVectorToOctahedron01) = " +
                     hex32(packed) + " (the same encoding)");
            checkDecoded("UnpackProbeNormal(PackProbeNormal(D))", probeNormalDecoded, kOctaRoundTripEpsilon,
                         st.probeNormalRoundTrip);

            if (failedChecks != failedBefore)
                ++setFailures[s];
        }
    }

    GIOctaDirectionStats total;
    for (uint32_t s = 0; s < kOctaSetCount; ++s)
    {
        const GIOctaDirectionStats &st = setStats[s];
        total.merge(st);
        char line[512];
        std::snprintf(line, sizeof(line),
                      "%s: %u cases (%u in the probe hemisphere z >= 0); max 1 - dot: hemi %.3g (angle %.3g rad), "
                      "full sphere %.3g, unorm16 ray direction %.3g, probe normal %.3g; max |length - 1| %.3g; min "
                      "dot(D, texel centre) %.6f (CPU mirror %.6f); max |uv - CPU| hemi %.3g, full %.3g; %u GPU "
                      "texels at the neighbour across an edge%s",
                      kOctaSetNames[s], st.cases, st.hemiCases, st.hemiRoundTrip, st.hemiAngle, st.fullRoundTrip,
                      st.packedRoundTrip, st.probeNormalRoundTrip, st.lengthError, st.minCentreDot,
                      st.minCentreDotCpu, st.hemiUvDiff, st.fullUvDiff, st.edgeNeighbours,
                      setFailures[s] == 0 ? "  OK" : ("  FAILED (" + std::to_string(setFailures[s]) + " cases)").c_str());
        result.details.push_back(line);
    }

    // ---- Texel cases: texel -> direction (SSRC_SampleProbeUpdateRays) -> uv -> texel.
    std::vector<uint32_t> texelInput(texelCases.size() * GI_SELFTEST_OCTA_TEXEL_INPUT_UINTS);
    for (size_t j = 0; j < texelCases.size(); ++j)
    {
        uint32_t *w = texelInput.data() + GI_SELFTEST_OCTA_TEXEL_INPUT_UINTS * j;
        w[0] = static_cast<uint32_t>(texelCases[j].texel.x);
        w[1] = static_cast<uint32_t>(texelCases[j].texel.y);
        w[2] = giFloatToBits(texelCases[j].texelUV.x);
        w[3] = giFloatToBits(texelCases[j].texelUV.y);
    }
    const uint32_t texelCount = static_cast<uint32_t>(texelCases.size());
    const uint32_t *texelOut = dispatch(1u, texelInput, texelCount, kOctaTexelOutputBase, GI_SELFTEST_OCTA_TEXEL_OUTPUT_UINTS);
    uint32_t texelFailures = 0;
    uint32_t texelEdgeNeighbours = 0;
    uint32_t centreCases = 0;
    uint32_t centresBack = 0;       // texel centres whose direction maps back to their own texel
    double texelDecodeError = 0.0;  // max 1 - dot(GPU decode, CPU decode)
    double texelLengthError = 0.0;  // max |length - 1|
    double roundTripUvError = 0.0;  // max |UV' - UV|, GPU
    double roundTripUvErrorCpu = 0.0; // the same through the CPU mirror
    std::vector<std::string> texelEdgeExamples;
    for (uint32_t j = 0; j < texelCount; ++j)
    {
        const GIOctaTexelCase &c = texelCases[j];
        const uint32_t *o = texelOut + GI_SELFTEST_OCTA_TEXEL_OUTPUT_UINTS * j;
        const uint32_t failedBefore = failedChecks;
        const glm::vec2 uvIn = (c.texelUV + glm::vec2(c.texel)) * (1.0f / float(SSRC_PROBE_TEXTURE_SIZE));
        const std::string where = "texel case " + std::to_string(j) + " (texel " + ivec2Text(c.texel) +
                                  ", position in texel " + vec2Text(c.texelUV) + ", uv " + vec2Text(uvIn) + ")";
        if (c.texelUV == glm::vec2(0.5f))
            ++centreCases;
        if (std::all_of(o, o + GI_SELFTEST_OCTA_TEXEL_OUTPUT_UINTS, [](uint32_t v) { return v == kUnwritten; }))
        {
            fail(where + ": GISelfTestOcta wrote no output");
            ++texelFailures;
            continue;
        }
        const glm::vec3 direction = wordsToVec3(o + 0);
        const glm::vec2 uv = wordsToVec2(o + 3);
        const glm::ivec2 texel = wordsToIvec2(o + 5);

        const glm::vec3 directionRef = giHemiOctahedron01ToUnitVectorA(uvIn);
        roundTripUvErrorCpu = std::max(roundTripUvErrorCpu, maxAbsDiff(giUnitVectorToHemiOctahedron01A(directionRef), uvIn));
        if (!finite3(direction) || direction.z < 0.0f)
        {
            fail(where + ": hemiOctahedron01ToUnitVectorA = " + vec3Text(direction) +
                 " is not a finite direction with z >= 0");
        }
        else
        {
            const double agreement = dotD(direction, directionRef);
            const double lengthError = std::abs(lengthD(direction) - 1.0);
            texelDecodeError = std::max(texelDecodeError, 1.0 - agreement);
            texelLengthError = std::max(texelLengthError, lengthError);
            if (!(agreement >= 1.0 - kOctaHemiRoundTripEpsilon))
                fail(where + ": hemiOctahedron01ToUnitVectorA = " + vec3Text(direction) +
                     ", giHemiOctahedron01ToUnitVectorA = " + vec3Text(directionRef) + " (dot " +
                     numberText(agreement) + " < 1 - " + sciText(kOctaHemiRoundTripEpsilon) + ")");
            if (!(lengthError <= kOctaHemiRoundTripEpsilon))
                fail(where + ": hemiOctahedron01ToUnitVectorA = " + vec3Text(direction) + " has length " +
                     numberText(lengthD(direction)) + " (|length - 1| > " + sciText(kOctaHemiRoundTripEpsilon) + ")");
        }
        if (!inUnitSquare(uv))
            fail(where + ": unitVectorToHemiOctahedron01A(direction) = " + vec2Text(uv) + " outside [0, 1]^2");
        const double uvTolerance = octaRoundTripUvTolerance(uvIn);
        const double uvError = maxAbsDiff(uv, uvIn);
        roundTripUvError = std::max(roundTripUvError, std::isnan(uvError) ? 1.0 : uvError);
        if (!(uvError <= uvTolerance))
            fail(where + ": round trip uv " + vec2Text(uv) + " differs by " + sciText(uvError) + " (tolerance " +
                 sciText(uvTolerance) + ")");
        if (!texelInRange(texel))
            fail(where + ": GetProbeOctahedronTexelCoords = " + ivec2Text(texel) + " outside [0, 7]^2");
        else if (inUnitSquare(uv) && texel != giProbeOctahedronTexelCoords(uv))
            fail(where + ": GetProbeOctahedronTexelCoords(" + vec2Text(uv) + ") = " + ivec2Text(texel) +
                 ", clamp(int(uv * 8), 0, 7) = " + ivec2Text(giProbeOctahedronTexelCoords(uv)));
        if (c.texelUV == glm::vec2(0.5f) && texel == c.texel)
            ++centresBack;
        if (texel != c.texel)
        {
            if (texelInRange(texel) && octaEdgeNeighbour(texel, c.texel, uvIn, uvTolerance))
            {
                ++texelEdgeNeighbours;
                if (texelEdgeExamples.size() < 4)
                    texelEdgeExamples.push_back("texel " + ivec2Text(c.texel) + ", position " + vec2Text(c.texelUV) +
                                                " (uv " + vec2Text(uvIn) + ") -> uv " + vec2Text(uv) + " texel " +
                                                ivec2Text(texel));
            }
            else
            {
                fail(where + ": the sampled direction maps back to texel " + ivec2Text(texel) + " (uv " +
                     vec2Text(uv) + "), not to its own texel or a neighbour across an edge within " +
                     sciText(uvTolerance));
            }
        }
        if (failedChecks != failedBefore)
            ++texelFailures;
    }
    {
        char line[512];
        std::snprintf(line, sizeof(line),
                      "texel -> direction -> texel: %u cases (%d texels x 16: centre, 4 corners, 4 edge midpoints, 7 "
                      "random); max 1 - dot(GPU decode, CPU decode) %.3g, max |length - 1| %.3g; max round-trip uv "
                      "error %.3g (CPU mirror %.3g); %u of %u texel centres back in their texel; %u at the neighbour "
                      "across an edge%s",
                      texelCount, SSRC_PROBE_TEXTURE_TEXEL_COUNT, texelDecodeError, texelLengthError, roundTripUvError,
                      roundTripUvErrorCpu, centresBack, centreCases, texelEdgeNeighbours,
                      texelFailures == 0 ? "  OK" : ("  FAILED (" + std::to_string(texelFailures) + " cases)").c_str());
        result.details.push_back(line);
    }
    for (const std::string &example : edgeExamples)
        result.details.push_back("accepted edge neighbour (direction): " + example);
    for (const std::string &example : texelEdgeExamples)
        result.details.push_back("accepted edge neighbour (texel round trip): " + example);
    if (failedChecks > 1)
        result.failure += " (" + std::to_string(failedChecks) + " failed checks)";

    result.passed = result.failure.empty();
    if (result.passed)
    {
        char summary[1024];
        std::snprintf(
            summary, sizeof(summary),
            "%u directions (%u in the probe hemisphere; Fibonacci, random, seams, poles, equator, texel edges; %u "
            "batches) and %u texel cases: hemi uv in [0, 1]^2 within %.3g of the CPU mirror (max %.3g), probe texel in "
            "[0, 7]^2 and equal to the CPU mirror except %u at the neighbour across an edge; hemi round trip 1 - dot "
            "and |length - 1| <= %.0e (max %.3g / %.3g, angle %.3g rad, texel decode vs CPU %.3g); full sphere "
            "<= %.0e (max %.3g, unorm16 ray direction %.3g, probe normal %.3g); dot(D, texel centre) >= %.2f (min "
            "%.6f, CPU mirror %.6f); sampled texel directions map back to their texel except %u at an edge (max uv "
            "error %.3g); seed %s",
            total.cases, total.hemiCases, directionBatches, texelCount, kOctaHemiUvTolerance, total.hemiUvDiff,
            total.edgeNeighbours, kOctaHemiRoundTripEpsilon, total.hemiRoundTrip,
            std::max(total.lengthError, texelLengthError), total.hemiAngle, texelDecodeError, kOctaRoundTripEpsilon,
            total.fullRoundTrip, total.packedRoundTrip, total.probeNormalRoundTrip, kOctaTexelCentreMinDot,
            total.minCentreDot, total.minCentreDotCpu, texelEdgeNeighbours, roundTripUvError, hex32(seed).c_str());
        result.summary = summary;
    }
    else
    {
        result.summary = "FAILED: " + result.failure;
    }
    return result;
}

// =============================================================================================
// Full suite
// =============================================================================================
std::vector<GISelfTestResult> giRunSelfTests(const GISelfTestContext &ctx, uint32_t seed)
{
    GISelfTestStateBackup backup(ctx);
    std::vector<GISelfTestResult> results;
    auto run = [&](const char *name, auto &&test) {
        try
        {
            results.push_back(test());
        }
        catch (const std::exception &e)
        {
            results.push_back(exceptionResult(name, e));
        }
    };
    run("GISelfTestSubgroupConfig", [&] { return giSelfTestSubgroupConfig(ctx); });
    run("GISelfTestScan", [&] { return giSelfTestScan(ctx, seed); });
    run("GISelfTestIndirect", [&] { return giSelfTestIndirect(ctx, seed); });
    run("GISelfTestHashKey", [&] { return giSelfTestHashKey(ctx, seed); });
    run("GISelfTestQuant", [&] { return giSelfTestQuant(ctx, seed); });
    run("GISelfTestOcta", [&] { return giSelfTestOcta(ctx, seed); });
    run("GIUniformEcho", [&] { return giSelfTestUniformEcho(ctx); });
    backup.restore();
    return results;
}
