// World-space hash grid radiance cache: keys, bucket lookup and insertion, tile allocation,
// cell addressing, packed bucket slot + cell offset, and fixed-point accumulation.
// CPU mirror of the pure parts (key, bucket slot, cell index, packing, quantization):
// src/passes/ssrc_gi/gi_cpu_ref.h ("Hash grids").
//
// Usage: `import gi_hashgrids;` from a GI kernel, which also #includes "gi_constants.h" for the
// HASHGRIDS_* macros. This module imports gi_bindings (src/passes/ssrc_gi/modules/). It
// resolves because every GI kernel file is compiled with -I src/passes/ssrc_gi/modules, plus
// its own directory (src/passes/ssrc_gi, where gi_constants.h lives) on the include path
// (compile_slang_shader passes -I<dir of the .slang file>). The module is therefore only
// usable from kernel files under
// src/passes/ssrc_gi/, which is the only place GI kernels live.
//
// Layout:
//   - A tile holds 8x8 mip0 cells plus 4x4 + 2x2 + 1 coarser cells: 85 cells. Cell linear
//     address: TileIndex * 85 + MipOffset[mip] + x + y * (8 >> mip), MipOffset = {0, 64, 80, 84}.
//   - g_HashGrids_CellValueBuffer: 2 uint per cell (filtered radiance + sample count, fp16x4).
//   - g_HashGrids_UpdateCellValueXBuffer: 4 uint per mip0 cell ("compact" index
//     TileIndex * 64 + cell): this frame's fixed-point sums, xyz = sum of round(c * 2048),
//     w = sample count.
//   - Bucket table (g_HashGrids_BucketHashBuffer / g_HashGrids_BucketTileIndexBuffer):
//     NumBuckets * NumInterleavedEntriesPerBucket slots; BucketHash 0 marks an empty slot.
//   - Packed bucket slot + cell offset (one uint): [5:0] = CellOffset.x + CellOffset.y * 8,
//     [31:6] = bucket slot index (< 2^26), all ones = invalid.
//
// Notes:
//   - Counters live in gCounters: HASH_FREE_TILE_COUNT, HASH_UPDATE_TILE_COUNT and
//     HASH_ACTIVE_TILE_COUNT_{UB.FrameParity}. The free tile count has int semantics and goes
//     negative when the free list runs dry (clipped by SSRC_PrepareClearNewHashGridTileCells);
//     gCounters is uint, so the decrement adds 0xffffffff and the old value is read back with
//     asint (same two's complement bits).
//     The active tile list written this frame is g_HashGrids_ActiveTileListBuffer_{FrameParity}
//     (HashGrids_WriteActiveTileListEntry / HashGrids_FetchActiveTileListEntry).
//   - Key computation (HashGrids_ComputeCellSizeLevel / HashGrids_ComputeEntryKey):
//     floor(log2(CellSize)) is read from the float exponent bits and 2^k is built from bits,
//     and the divisions by CellSize / TileSize (powers of two) are multiplications by their
//     exact reciprocals. Vulkan allows ULP errors in log2, exp2 (also for integer arguments) and
//     division, which would make TileSize a non-power-of-two and could push a cell offset to 8.
//     The cell offset is clamped to 7 (only reachable for non-finite positions, whose
//     float -> uint conversion is undefined in SPIR-V).
//     HashGrids_GetCellSize / HashGrids_GetEntryKey read UB.HashGrids_Center /
//     InvCascadeRadius / CellSize; the Compute* variants take them as arguments (CPU mirror,
//     GPU self-tests).
//   - Bucket slots wrap around the table: slot = (bucket * entries + rank) % (buckets * entries).
//     Probing HashGrids_MaxNumEntriesSearchedPerBucket (8) slots from
//     bucket * NumInterleavedEntriesPerBucket (2) would otherwise read and compare-exchange past
//     the end of the table for the last buckets (out-of-bounds, undefined in Vulkan).
//   - HashGrids_AllocateTile, free list empty: the claimed slot's tile index is set to
//     INVALID_U32, because g_HashGrids_BucketTileIndexBuffer is not cleared per frame and a
//     stale entry would make later readers of the slot use an unrelated tile. Every reader of
//     the slot in this frame skips it, BucketSlotIndex is returned as INVALID_U32 (the caller
//     then packs the invalid resolve entry), and the failure is added to
//     gCounters[GI_COUNTER_STAT_TILE_ALLOC_FAILED] here, once per failed call; callers must not
//     count it again. A full bucket (no slot found) also returns INVALID_U32 but is not counted:
//     the statistic only covers free list exhaustion.
//   - Fixed-point accumulation (HashGrids_AccumulateSamplesToCell): each channel is sanitized
//     (NaN -> 0, max(c, 0), min(c, UB.II_SecondaryVertexRadianceClamping)) before quantization;
//     w is incremented first and xyz is only added while the previous w is below
//     UB.HashGrids_MaxSamplesPerCellPerFrame = floor((2^32 - 1) / ceil(C * 2048)), so no channel
//     can overflow. HashGrids_GetUpdateCellRadiance reads the sample count as
//     min(w, HashGrids_MaxSamplesPerCellPerFrame), the number of samples whose radiance was
//     actually added. Each call adds exactly one sample, which is what the overflow bound counts.
//   - Rounding of the quantization: round half up, computed exactly as floor(x) + (frac >= 0.5)
//     (HashGrids_RoundHalfUp). SPIR-V Round leaves the direction of halfway cases
//     implementation-defined, and floor(x + 0.5) is off by one for x = 0.5 - 2^-25 and for odd
//     integers >= 2^23. The per-sample error stays <= 1/4096.
//   - HashGrids_QuantilizeRadiance sanitizes and takes the clamp;
//     HashGrids_RecoverRadianceSampleCount is its inverse.
//   - IsValid / IsInvalid (gi_common) are written out as comparisons with INVALID_U32, so this
//     module does not import gi_common.
//   - HashGrids_GetCellIndex clamps MipLevel to 3 (it indexes a 4-element local array;
//     out-of-range indices are undefined in SPIR-V). Call sites pass 0..3.
module gi_hashgrids;

#include "gi_constants.h"

import gi_bindings;
import rng;
import packing;

// ---------------------------------------------------------------------------------------------
// Fixed-point radiance (update_cell_value_X)
// ---------------------------------------------------------------------------------------------

// Round half up for finite x >= 0, exact for every such float: floor and frac are exact, so
// no addition can round. Values >= 2^23 are integers and are returned unchanged.
public float HashGrids_RoundHalfUp(float x)
{
    float f = floor(x);
    return (x - f) >= 0.5f ? f + 1.0f : f;
}

// round(c * 2048) per channel after NaN -> 0, max(c, 0), min(c, Clamp). Clamp is
// UB.II_SecondaryVertexRadianceClamping (finite, > 0, ceil(Clamp * 2048) <= 2^32 - 1, checked by
// SSRCGIPass::loadParams), so each result is <= ceil(Clamp * 2048) and fits a uint.
public uint3 HashGrids_QuantilizeRadiance(float3 Radiance, float Clamp)
{
    float3 c = sanitizeNonNeg(Radiance, Clamp);
    return uint3(
        uint(HashGrids_RoundHalfUp(c.x * HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER)),
        uint(HashGrids_RoundHalfUp(c.y * HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER)),
        uint(HashGrids_RoundHalfUp(c.z * HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER))
    );
}

// xyz / 2048 (exact scaling of the uint -> float conversion), w as a float.
public float4 HashGrids_RecoverRadianceSampleCount(uint4 QuantilizedRadiance)
{
    return float4(
        float(QuantilizedRadiance.x) / HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER,
        float(QuantilizedRadiance.y) / HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER,
        float(QuantilizedRadiance.z) / HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER,
        float(QuantilizedRadiance.w)
    );
}

// ---------------------------------------------------------------------------------------------
// Exact powers of two
// ---------------------------------------------------------------------------------------------

// floor(log2(x)) for finite x >= 2^-126 (the unbiased exponent; the sign is ignored).
// Subnormals and 0 give -127, Inf and NaN give 128.
public int HashGrids_FloorLog2(float x)
{
    return int((asuint(x) >> 23u) & 0xFFu) - 127;
}

// 2^e, exact; e is clamped to the normal range [-126, 127].
public float HashGrids_Exp2i(int e)
{
    return asfloat(uint(clamp(e, -126, 127) + 127) << 23u);
}

// ---------------------------------------------------------------------------------------------
// Keys
// ---------------------------------------------------------------------------------------------
public struct HashGridsKey
{
    public uint  BucketHash;  // never 0 (0 marks an empty bucket slot)
    public uint2 CellOffset;  // mip0 cell inside the tile, each component in [0, 7]
};

// log2 of the cell size at WorldPosition: floor(log2(max(InvCascadeRadius * distance * BaseCellSize,
// BaseCellSize))). Center = UB.HashGrids_Center (eye position), InvCascadeRadius =
// UB.HashGrids_InvCascadeRadius, BaseCellSize = UB.HashGrids_CellSize.
public int HashGrids_ComputeCellSizeLevel(float3 WorldPosition, float3 Center, float InvCascadeRadius,
                                          float BaseCellSize)
{
    float Distance = distance(Center, WorldPosition);
    float CellSize = max(InvCascadeRadius * Distance * BaseCellSize, BaseCellSize);
    return HashGrids_FloorLog2(CellSize);
}

public float HashGrids_ComputeCellSize(float3 WorldPosition, float3 Center, float InvCascadeRadius,
                                       float BaseCellSize)
{
    return HashGrids_Exp2i(HashGrids_ComputeCellSizeLevel(WorldPosition, Center, InvCascadeRadius, BaseCellSize));
}

public float HashGrids_GetCellSize(float3 WorldPosition)
{
    return HashGrids_ComputeCellSize(WorldPosition, UB.HashGrids_Center, UB.HashGrids_InvCascadeRadius,
                                     UB.HashGrids_CellSize);
}

// Key of the cell containing WorldPosition, seen along ViewDirection (unit vector pointing from
// the cell towards the viewer) after TraveledDistance. Pure: reads no resources.
public HashGridsKey HashGrids_ComputeEntryKey(float3 WorldPosition, float3 ViewDirection, float TraveledDistance,
                                              float3 Center, float InvCascadeRadius, float BaseCellSize)
{
    // Get rid of artifacts along axis-aligned planes that are exactly multiple of tile sizes (due to hash grid quantization)
    WorldPosition += float3(0.00007893f, 0.00008461f, 0.00002847f);
    int   L2CellSize  = HashGrids_ComputeCellSizeLevel(WorldPosition, Center, InvCascadeRadius, BaseCellSize);
    float TileSize    = HashGrids_Exp2i(L2CellSize + HASHGRIDS_TILE_CELL_WIDTH_L2);
    float InvTileSize = HashGrids_Exp2i(-(L2CellSize + HASHGRIDS_TILE_CELL_WIDTH_L2));
    float InvCellSize = HashGrids_Exp2i(-L2CellSize);
    int3  TileIndex   = int3(floor(WorldPosition * InvTileSize));
    // Geometries smaller than a tile may have different radiance responses for queries
    // come from outside of the tile and inside of the tile, so we hash them separately
    // Imagine a box small enough to fit in a tile, light queries from within the box
    // should get different values than queries from outside of the box
    bool bWithinTile = TraveledDistance < TileSize;
    uint4 Features0 = uint4(asuint(TileIndex), uint(max(0, 100 + L2CellSize)) + (bWithinTile ? 200u : 0u));
    float3 QuantilizedViewDirection = floor(0.5f + 4.0f * (ViewDirection * 0.5f + 0.5f));
    uint3 Features1 = uint3(QuantilizedViewDirection);
    uint BucketHash = pcgHash(uint4(Features1, pcgHash(Features0)));
    BucketHash = max(BucketHash, 1u); // 0 is reserved for empty tile marker
    // In [0, 8) exactly: WorldPosition * InvCellSize = 8 * (WorldPosition * InvTileSize).
    float3 CellOffset3 = WorldPosition * InvCellSize - float3(TileIndex * HASHGRIDS_TILE_CELL_WIDTH);
    // Pick a plane with the most normal component
    float3 Normal = abs(ViewDirection);
    float  MaxComponent = max(Normal.x, max(Normal.y, Normal.z));
    uint2 CellOffset;
    if (Normal.x == MaxComponent)
    {
        CellOffset = uint2(uint(CellOffset3.y), uint(CellOffset3.z));
    }
    else if (Normal.y == MaxComponent)
    {
        CellOffset = uint2(uint(CellOffset3.x), uint(CellOffset3.z));
    }
    else
    {
        CellOffset = uint2(uint(CellOffset3.x), uint(CellOffset3.y));
    }
    HashGridsKey Result;
    Result.BucketHash = BucketHash;
    Result.CellOffset = min(CellOffset, uint2(HASHGRIDS_TILE_CELL_WIDTH - 1));
    return Result;
}

// Reads UB.HashGrids_Center / InvCascadeRadius / CellSize.
public HashGridsKey HashGrids_GetEntryKey(float3 WorldPosition, float3 ViewDirection, float TraveledDistance = 0.0f)
{
    return HashGrids_ComputeEntryKey(WorldPosition, ViewDirection, TraveledDistance, UB.HashGrids_Center,
                                     UB.HashGrids_InvCascadeRadius, UB.HashGrids_CellSize);
}

// ---------------------------------------------------------------------------------------------
// Cell addressing
// ---------------------------------------------------------------------------------------------

// Linear cell address: TileIndex * 85 + MipOffset[mip] + x + y * (8 >> mip).
public uint HashGrids_GetCellIndex(uint TileIndex, uint2 CellOffset, uint MipLevel = 0u)
{
    uint Offsets[4] = {
        HASHGRIDS_TILE_CELL_MIP_OFFSET_0,
        HASHGRIDS_TILE_CELL_MIP_OFFSET_1,
        HASHGRIDS_TILE_CELL_MIP_OFFSET_2,
        HASHGRIDS_TILE_CELL_MIP_OFFSET_3
    };
    uint Mip = min(MipLevel, 3u);
    return TileIndex * HASHGRIDS_NUM_CELLS_PER_TILE + Offsets[Mip]
         + CellOffset.x + CellOffset.y * (uint(HASHGRIDS_TILE_CELL_WIDTH) >> Mip);
}

// Index of a mip0 cell in g_HashGrids_UpdateCellValueXBuffer (64 cells per tile).
public uint HashGrids_CellIndexToCompactCellIndex(uint CellIndex)
{
    uint TileIndex = CellIndex / HASHGRIDS_NUM_CELLS_PER_TILE;
    uint CellRank  = CellIndex % HASHGRIDS_NUM_CELLS_PER_TILE;
    return TileIndex * HASHGRIDS_TILE_CELL_MIP_OFFSET_1 + CellRank;
}

// ---------------------------------------------------------------------------------------------
// Packed bucket slot + cell offset (g_RWProbeUpdateRayResolveBucketAndCellOffsetBuffer)
// ---------------------------------------------------------------------------------------------
public uint PackBucketSlotAndCellOffset(uint BucketSlotIndex, uint2 CellOffset)
{
    if (BucketSlotIndex == INVALID_U32)
        return INVALID_U32;
    uint CellOffset1 = CellOffset.x + CellOffset.y * HASHGRIDS_TILE_CELL_WIDTH;
    return (BucketSlotIndex << (HASHGRIDS_TILE_CELL_WIDTH_L2 * 2))
         | (CellOffset1 & HASHGRIDS_TILE_CELL_INDEX_MASK);
}

public void UnpackBucketSlotAndCellOffset(uint Packed, out uint BucketSlotIndex, out uint2 CellOffset)
{
    if (Packed == INVALID_U32)
    {
        BucketSlotIndex = INVALID_U32;
        CellOffset = uint2(INVALID_U32, INVALID_U32);
        return;
    }
    BucketSlotIndex = Packed >> (HASHGRIDS_TILE_CELL_WIDTH_L2 * 2);
    uint CellOffset1 = Packed & HASHGRIDS_TILE_CELL_INDEX_MASK;
    CellOffset = uint2(
        CellOffset1 % HASHGRIDS_TILE_CELL_WIDTH,
        CellOffset1 / HASHGRIDS_TILE_CELL_WIDTH
    );
}

// ---------------------------------------------------------------------------------------------
// Bucket table
// ---------------------------------------------------------------------------------------------

// Slot probed at TileRank for BucketIndex, wrapped to the table size (see the header).
public uint HashGrids_GetBucketSlotIndex(uint BucketIndex, uint TileRank)
{
    uint NumSlots = UB.HashGrids_NumBuckets * UB.HashGrids_NumInterleavedEntriesPerBucket;
    return (BucketIndex * UB.HashGrids_NumInterleavedEntriesPerBucket + TileRank) % NumSlots;
}

// Find and (if not found) allocate a slot in the hash table
// Return the slot index in the hash table, INVALID_U32 if all searched slots hold other hashes.
public uint HashGrids_FindAndAllocate(uint BucketHash, out bool bIsNewSlot)
{
    uint BucketIndex = BucketHash % UB.HashGrids_NumBuckets;
    uint Result = INVALID_U32;
    bIsNewSlot = false;
    for (uint TileRank = 0u; TileRank < UB.HashGrids_MaxNumEntriesSearchedPerBucket; TileRank++)
    {
        uint BucketSlotIndex = HashGrids_GetBucketSlotIndex(BucketIndex, TileRank);
        // Try to allocate a tile (if it is empty)
        uint PrevBucketHash = 0u;
        InterlockedCompareExchange(g_HashGrids_BucketHashBuffer[BucketSlotIndex], 0u, BucketHash, PrevBucketHash);
        // 0: allocated a new tile; BucketHash: found existing tile
        if (PrevBucketHash == 0u || PrevBucketHash == BucketHash)
        {
            bIsNewSlot = PrevBucketHash == 0u;
            Result = BucketSlotIndex;
            break;
        }
    }
    return Result;
}

// Find a slot in the hash table
// Return the slot index in the hash table, INVALID_U32 if not found.
public uint HashGrids_Find(uint BucketHash)
{
    uint BucketIndex = BucketHash % UB.HashGrids_NumBuckets;
    uint Result = INVALID_U32;
    for (uint TileRank = 0u; TileRank < UB.HashGrids_MaxNumEntriesSearchedPerBucket; TileRank++)
    {
        uint BucketSlotIndex = HashGrids_GetBucketSlotIndex(BucketIndex, TileRank);
        uint PrevBucketHash = g_HashGrids_BucketHashBuffer[BucketSlotIndex];
        if (PrevBucketHash == BucketHash)
        {
            Result = BucketSlotIndex; // Found existing tile
            break;
        }
        if (PrevBucketHash == 0u)
        {
            break; // Not found, terminate the search
        }
    }
    return Result;
}

// ---------------------------------------------------------------------------------------------
// Active tile lists (selected by parity; this frame's list is UB.FrameParity)
// ---------------------------------------------------------------------------------------------
public uint HashGrids_FetchActiveTileListEntry(uint Parity, uint ListIndex)
{
    return Parity == 0u ? g_HashGrids_ActiveTileListBuffer_0[ListIndex] : g_HashGrids_ActiveTileListBuffer_1[ListIndex];
}

public void HashGrids_WriteActiveTileListEntry(uint Parity, uint ListIndex, uint TileIndex)
{
    if (Parity == 0u)
        g_HashGrids_ActiveTileListBuffer_0[ListIndex] = TileIndex;
    else
        g_HashGrids_ActiveTileListBuffer_1[ListIndex] = TileIndex;
}

// ---------------------------------------------------------------------------------------------
// Tile allocation and touching
// ---------------------------------------------------------------------------------------------

// Queue a tile for SSRC_FilterHashGrids this frame.
void HashGrids_QueueTileUpdate(uint TileIndex)
{
    uint UpdateListIndex = 0u;
    InterlockedAdd(gCounters[GI_COUNTER_HASH_UPDATE_TILE_COUNT], 1u, UpdateListIndex);
    g_HashGrids_UpdateTileListBuffer[UpdateListIndex] = TileIndex;
}

// Return the tile index of a newly allocated tile, INVALID_U32 otherwise (existing slot or
// failure). BucketSlotIndex receives the slot (existing or new), or INVALID_U32 if the bucket is
// full or the free list is empty; CellOffset receives the key's cell offset.
// ViewDirection is the view direction "watching" the cell
public uint HashGrids_AllocateTile(float3 WorldPosition, float3 ViewDirection, float TravelDistance,
                                   inout uint BucketSlotIndex, out uint2 CellOffset)
{
    HashGridsKey Key = HashGrids_GetEntryKey(WorldPosition, ViewDirection, TravelDistance);
    CellOffset = Key.CellOffset;
    bool bIsNewSlot = false;
    BucketSlotIndex = HashGrids_FindAndAllocate(Key.BucketHash, bIsNewSlot);
    if (BucketSlotIndex == INVALID_U32)
        return INVALID_U32;
    uint TileIndex = INVALID_U32;
    if (bIsNewSlot)
    {
        // No previous tile found, allocate a new one (free count: int semantics, see header)
        uint PrevFreeTileCount = 0u;
        InterlockedAdd(gCounters[GI_COUNTER_HASH_FREE_TILE_COUNT], 0xFFFFFFFFu, PrevFreeTileCount);
        int TileFreeListIndex = asint(PrevFreeTileCount) - 1;
        if (TileFreeListIndex >= 0)
        {
            TileIndex = uint(g_HashGrids_FreeTileListBuffer[TileFreeListIndex]);
            // Register the tile to the active list
            uint ActiveListIndex = 0u;
            InterlockedAdd(gCounters[GI_COUNTER_HASH_ACTIVE_TILE_COUNT_0 + UB.FrameParity], 1u, ActiveListIndex);
            HashGrids_WriteActiveTileListEntry(UB.FrameParity, ActiveListIndex, TileIndex);
            // Keep the key to index the tile for re-insertion
            g_HashGrids_TileBucketHashBuffer[TileIndex] = Key.BucketHash;
            // Record the mapping from bucket slot to tile index for future lookups in this frame
            g_HashGrids_BucketTileIndexBuffer[BucketSlotIndex] = TileIndex;
        }
        else
        {
            // Free list exhausted: nobody may use this slot's stale tile index.
            g_HashGrids_BucketTileIndexBuffer[BucketSlotIndex] = INVALID_U32;
            BucketSlotIndex = INVALID_U32;
            uint NumFailed = WaveActiveCountBits(true);
            if (WaveIsFirstLane())
                InterlockedAdd(gCounters[GI_COUNTER_STAT_TILE_ALLOC_FAILED], NumFailed);
        }
    }
    if (TileIndex != INVALID_U32)
    {
        uint Timestamp = uint(UB.FrameIndex) + 1u, PrevTimestamp = 0u;
        InterlockedExchange(g_HashGrids_TileTimestampBuffer[TileIndex], Timestamp, PrevTimestamp);
        // This tile is touched (for the first time in this frame), queue it up for update.
        HashGrids_QueueTileUpdate(TileIndex);
    }
    return TileIndex;
}

public void HashGrids_TouchTile(uint TileIndex)
{
    if (TileIndex != INVALID_U32)
    {
        uint Timestamp = uint(UB.FrameIndex) + 1u, PrevTimestamp = 0u;
        InterlockedExchange(g_HashGrids_TileTimestampBuffer[TileIndex], Timestamp, PrevTimestamp);
        if (PrevTimestamp != Timestamp)
        {
            // This tile is touched (for the first time in this frame), queue it up for update.
            HashGrids_QueueTileUpdate(TileIndex);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Cell values
// ---------------------------------------------------------------------------------------------
public float4 HashGrids_GetCellRadiance(uint CellIndex)
{
    return unpackFp16x4(uint2(g_HashGrids_CellValueBuffer[CellIndex * 2u + 0u],
                              g_HashGrids_CellValueBuffer[CellIndex * 2u + 1u]));
}

// This frame's fixed-point sums of a mip0 cell as floats (radiance sums, not means);
// w = min(sample count, UB.HashGrids_MaxSamplesPerCellPerFrame).
public float4 HashGrids_GetUpdateCellRadiance(uint CompactCellIndex)
{
    uint4 Q = uint4(
        g_HashGrids_UpdateCellValueXBuffer[CompactCellIndex * 4u + 0u],
        g_HashGrids_UpdateCellValueXBuffer[CompactCellIndex * 4u + 1u],
        g_HashGrids_UpdateCellValueXBuffer[CompactCellIndex * 4u + 2u],
        g_HashGrids_UpdateCellValueXBuffer[CompactCellIndex * 4u + 3u]
    );
    Q.w = min(Q.w, UB.HashGrids_MaxSamplesPerCellPerFrame);
    return HashGrids_RecoverRadianceSampleCount(Q);
}

public float4 HashGrids_GetFilteredRadiance(uint CellIndexMip0)
{
    uint TileIndex = CellIndexMip0 / HASHGRIDS_NUM_CELLS_PER_TILE;
    uint CellRank = CellIndexMip0 % HASHGRIDS_NUM_CELLS_PER_TILE;
    uint2 CellOffset = uint2(CellRank % HASHGRIDS_TILE_CELL_WIDTH, CellRank / HASHGRIDS_TILE_CELL_WIDTH);
    uint CellIndexMip1 = HashGrids_GetCellIndex(TileIndex, CellOffset / 2u, 1u);
    uint CellIndexMip2 = HashGrids_GetCellIndex(TileIndex, CellOffset / 4u, 2u);
    uint CellIndexMip3 = HashGrids_GetCellIndex(TileIndex, CellOffset / 8u, 3u);
    float TargetSampleCount = float(UB.HashGrids_TargetSampleCount);
    // Select best mip
    float4 Radiance;

    // Mip 0
    Radiance = HashGrids_GetCellRadiance(CellIndexMip0);

    // Mip 1
    Radiance = Radiance.w < TargetSampleCount ? HashGrids_GetCellRadiance(CellIndexMip1) : Radiance;

    // Mip 2
    Radiance = Radiance.w < TargetSampleCount ? HashGrids_GetCellRadiance(CellIndexMip2) : Radiance;

    // Mip 3
    Radiance = Radiance.w < TargetSampleCount ? HashGrids_GetCellRadiance(CellIndexMip3) : Radiance;

    return Radiance;
}

// Add one radiance sample to a mip0 cell of this frame's update buffer (see the header for the
// overflow guard). Radiance is sanitized and clamped to UB.II_SecondaryVertexRadianceClamping.
public void HashGrids_AccumulateSamplesToCell(uint CompactCellIndex, float3 Radiance)
{
    uint PrevSampleCount = 0u;
    InterlockedAdd(g_HashGrids_UpdateCellValueXBuffer[CompactCellIndex * 4u + 3u], 1u, PrevSampleCount);
    if (PrevSampleCount >= UB.HashGrids_MaxSamplesPerCellPerFrame)
        return;
    uint3 QuantilizedRadiance = HashGrids_QuantilizeRadiance(Radiance, UB.II_SecondaryVertexRadianceClamping);
    if ((QuantilizedRadiance.x | QuantilizedRadiance.y | QuantilizedRadiance.z) != 0u)
    {
        InterlockedAdd(g_HashGrids_UpdateCellValueXBuffer[CompactCellIndex * 4u + 0u], QuantilizedRadiance.x);
        InterlockedAdd(g_HashGrids_UpdateCellValueXBuffer[CompactCellIndex * 4u + 1u], QuantilizedRadiance.y);
        InterlockedAdd(g_HashGrids_UpdateCellValueXBuffer[CompactCellIndex * 4u + 2u], QuantilizedRadiance.z);
    }
}
