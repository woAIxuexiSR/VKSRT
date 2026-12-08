// GIScanSum: exclusive prefix sum of the per-probe update ray counts.
//
//   input   g_RWProbeUpdateRayCountsBuffer[0, n)
//   output  g_RWProbeUpdateRayOffsetsBuffer[i] = counts[0] + ... + counts[i - 1], i in [0, n)
//           gCounters[GI_COUNTER_PROBE_UPDATE_RAY_REDUCE_COUNT] = counts[0] + ... + counts[n - 1]
//                                                              = offsets[n - 1] + counts[n - 1]
//   push constants  arg0 = n (element count); arg1..arg3 unused.
//           n is clamped to the lengths of both bound buffers, so an oversized n scans the
//           whole buffers instead of writing out of bounds. The probe stage passes the buffer
//           length. Offsets at index >= n are not written.
//   arithmetic  uint32 with wrap-around, like giExclusiveScan in gi_cpu_ref.h.
//
// Dispatch: exactly one workgroup of GI_SCAN_THREADS (1024) threads, 1D. The pipeline is created
// with requiredSubgroupSize = WAVE_SIZE and full subgroups (GIThreadGroupClass::Flat1D in
// gi_kernels.h): the kernel indexes groupshared by subgroup with SV_GroupIndex / WAVE_SIZE, so it
// needs every subgroup to be one whole block of WAVE_SIZE consecutive invocations.
//
// Algorithm: the input is processed in blocks of GI_SCAN_THREADS elements; the running total
// of the previous blocks (the carry) is kept in a register, identical in every thread.
//   1. each subgroup scans its WAVE_SIZE elements (WavePrefixSum) and its first lane writes the
//      subgroup total (WaveActiveSum) to gsSubgroupOffsets[subgroup];
//   2. subgroup 0 scans the GI_SCAN_THREADS / WAVE_SIZE subgroup totals (they fit one subgroup)
//      and writes their exclusive prefixes back, plus the block total to gsBlockSum;
//   3. every thread writes carry + gsSubgroupOffsets[subgroup] + its lane prefix and adds the
//      block total to its carry.
// A workgroup barrier separates the phases, and a third one keeps the next block from
// overwriting groupshared memory that is still being read. Elements past n read as 0. The
// element of a thread is subgroup * WAVE_SIZE + WaveGetLaneIndex() of the block: equal to
// SV_GroupIndex when lanes are numbered in invocation order, and still in WavePrefixSum's lane
// order if a driver numbers them differently inside the subgroup.
//
// Wave intrinsics: WaveGetLaneIndex (BASIC), WavePrefixSum / WaveActiveSum (ARITHMETIC), all in
// subgroup-uniform control flow (the block loop bound and the carry are workgroup-uniform).
// g_RWScanPartialSumsBuffer is not used: one workgroup keeps its partial sums in groupshared.

#include "gi_constants.h"

import gi_bindings;

#if (GI_SCAN_THREADS % WAVE_SIZE) != 0
#error "GI_SCAN_THREADS must be a multiple of WAVE_SIZE (GIScanSum uses full subgroups)"
#endif
#if (GI_SCAN_THREADS / WAVE_SIZE) > WAVE_SIZE
#error "GIScanSum scans its per-subgroup totals with one subgroup: GI_SCAN_THREADS <= WAVE_SIZE * WAVE_SIZE"
#endif

static const uint kScanSubgroupCount = GI_SCAN_THREADS / WAVE_SIZE;

[[vk::push_constant]]
GIPushConstants pc;

// Phase 1: total of each subgroup's elements. Phase 2: exclusive prefix of those totals.
groupshared uint gsSubgroupOffsets[kScanSubgroupCount];
// Sum of the current block's elements.
groupshared uint gsBlockSum;

[shader("compute")]
[numthreads(GI_SCAN_THREADS, 1, 1)]
void GIScanSum(uint groupIndex : SV_GroupIndex)
{
    uint countsLength = 0u;
    uint offsetsLength = 0u;
    uint stride = 0u;
    g_RWProbeUpdateRayCountsBuffer.GetDimensions(countsLength, stride);
    g_RWProbeUpdateRayOffsetsBuffer.GetDimensions(offsetsLength, stride);
    const uint n = min(pc.arg0, min(countsLength, offsetsLength));

    const uint subgroup = groupIndex / WAVE_SIZE;
    const uint lane = WaveGetLaneIndex();
    const uint blockIndex = subgroup * WAVE_SIZE + lane;

    uint carry = 0u;
    for (uint blockStart = 0u; blockStart < n; blockStart += GI_SCAN_THREADS)
    {
        // ---- Phase 1: scan inside each subgroup ----
        const uint i = blockStart + blockIndex;
        const uint value = i < n ? g_RWProbeUpdateRayCountsBuffer[i] : 0u;
        const uint lanePrefix = WavePrefixSum(value);
        const uint subgroupSum = WaveActiveSum(value);
        if (lane == 0u)
            gsSubgroupOffsets[subgroup] = subgroupSum;
        GroupMemoryBarrierWithGroupSync();

        // ---- Phase 2: scan the subgroup totals with subgroup 0 ----
        if (subgroup == 0u)
        {
            const uint total = lane < kScanSubgroupCount ? gsSubgroupOffsets[lane] : 0u;
            const uint totalPrefix = WavePrefixSum(total);
            const uint blockSum = WaveActiveSum(total);
            if (lane < kScanSubgroupCount)
                gsSubgroupOffsets[lane] = totalPrefix;
            if (lane == 0u)
                gsBlockSum = blockSum;
        }
        GroupMemoryBarrierWithGroupSync();

        // ---- Phase 3: write the offsets, carry the block total ----
        if (i < n)
            g_RWProbeUpdateRayOffsetsBuffer[i] = carry + gsSubgroupOffsets[subgroup] + lanePrefix;
        carry += gsBlockSum;
        // The next block overwrites gsSubgroupOffsets / gsBlockSum.
        GroupMemoryBarrierWithGroupSync();
    }

    if (groupIndex == 0u)
        gCounters[GI_COUNTER_PROBE_UPDATE_RAY_REDUCE_COUNT] = carry;
}
