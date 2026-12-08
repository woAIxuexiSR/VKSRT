// Hash grid kernels (GIHashGridStage). Entries:
//   SSRC_ResetHashGrids                  W, direct, ceil(hash_grid_max_num_tiles / 32)
//                                        groups, one thread per tile; only in frames with
//                                        hashGridResetPending: every tile back on the free list,
//                                        previous frame's active list empty, cell data cleared
//   SSRC_ReInsertHashGridTiles           W, indirect HG_REINSERT, one thread per entry of
//                                        active_tile_list[1 - FrameParity]: expired tiles back
//                                        to the free list, the others into the bucket table
//                                        and active_tile_list[FrameParity]
//   SSRC_PrepareClearNewHashGridTileCells
//                                        1 thread, direct: clips the free tile count and
//                                        writes gIndirectArgs[HG_CLEAR_NEW] = one workgroup per
//                                        tile allocated this frame
//   SSRC_ClearNewHashGridTileCells       W, indirect HG_CLEAR_NEW, one workgroup per new
//                                        tile: cell_value and update_cell_value_X of the tile -> 0
//   SSRC_FilterHashGrids                 S x S (8 x 8), indirect HG_FILTER (one workgroup per
//                                        entry of update_tile_list), one thread per mip0 cell:
//                                        temporal accumulation of this frame's samples, then the
//                                        mip 1-3 box filter
// The tile reset / re-insertion run at the start of the frame; the clear of new tile cells and
// the filter run inside the probe update (GIProbeStage), after the tile allocation of
// SSRC_SampleLightRays and the accumulation of SSRC_ResolveHitDirectLightingFromTraceResult.
// Every pipeline is created with requiredSubgroupSize = 32 and, for the W kernels, full
// subgroups (gi_kernels.h). No kernel here uses wave intrinsics (the ones in
// HashGrids_AllocateTile are not reached from this file). No push constants.
//
// Persistent state: the free tile count (HASH_FREE_TILE_COUNT) and free_tile_list, the
// previous frame's active tile count (HASH_ACTIVE_TILE_COUNT_{1 - FrameParity}) and list,
// tile_timestamp and tile_bucket_hash survive from frame to frame; GIClearCounters does not
// touch these two counters and clears HASH_ACTIVE_TILE_COUNT_{FrameParity},
// HASH_ACTIVE_TILE_COUNT_BEFORE_ALLOC and HASH_UPDATE_TILE_COUNT. Both active tile lists and
// their counters are selected by UB.FrameParity ([FrameParity] = this frame,
// [1 - FrameParity] = previous frame), not by the descriptor set parity.
//
// Tile bookkeeping invariant, at the end of SSRC_PrepareClearNewHashGridTileCells in every
// frame:
//   HASH_FREE_TILE_COUNT + HASH_ACTIVE_TILE_COUNT_{FrameParity} == HashGrids_MaxNumTiles,
// with every tile index exactly once in free_tile_list[0, free count) or in
// active_tile_list[FrameParity][0, active count). SSRC_ResetHashGrids establishes it (all
// free, previous list empty), SSRC_ReInsertHashGridTiles moves each tile of the previous list
// to exactly one of the two lists, and HashGrids_AllocateTile (SSRC_SampleLightRays) moves
// tiles from the free list to the active list; the decrements past an empty free list leave a
// negative count that SSRC_PrepareClearNewHashGridTileCells clips back to 0.
//
// Notes (see each kernel):
//   - SSRC_ResetHashGrids also clears cell_value, update_cell_value_X and tile_timestamp of
//     every tile, so a reset leaves no stale cache data (SSRC_ClearNewHashGridTileCells still
//     clears every tile allocated later).
//   - SSRC_ReInsertHashGridTiles frees a tile whose bucket hash is already in the table, so the
//     tile is not lost until the next reset (unreachable while every live tile has a distinct
//     hash, which tile allocation guarantees).
//   - Range guards on tile indices and list positions turn out-of-bounds accesses (undefined in
//     Vulkan) into no-ops; none of them triggers while the invariant above holds.
//   - SSRC_FilterHashGrids reads the sample count of this frame as
//     min(w, UB.HashGrids_MaxSamplesPerCellPerFrame) (HashGrids_GetUpdateCellRadiance), the
//     number of samples whose radiance was actually added; the blend factor is 0 when the
//     combined sample count is 0 (saturate(0 / 0) is undefined for SPIR-V FClamp).
//   - fp16 packing: packFp16NonNeg (NaN -> 0, clamp to [0, 65504]).

#include "gi_constants.h"

import gi_bindings;
import packing;        // packFp16NonNeg
import gi_hashgrids;   // HashGrids_* (bucket table, active lists, cell addressing and values)

// Number of uint words per tile in g_HashGrids_CellValueBuffer (2 per cell, mips 0-3) and in
// g_HashGrids_UpdateCellValueXBuffer (4 per mip0 cell).
static const uint kHashGridsCellValueWordsPerTile = HASHGRIDS_NUM_CELLS_PER_TILE * 2u;
static const uint kHashGridsUpdateCellWordsPerTile = HASHGRIDS_TILE_CELL_MIP_OFFSET_1 * 4u;

uint giHashGridsFrameParity()
{
    return UB.FrameParity & 1u;
}

// Pushes TileIndex onto the free list (InterlockedAdd on the free count, the old value is the
// list position). The count is >= 0 here: SSRC_PrepareClearNewHashGridTileCells clipped it in
// the previous frame and nothing decrements it before the tile allocation of this frame.
void giHashGridsFreeTile(uint TileIndex)
{
    uint FreeListIndex = 0u;
    InterlockedAdd(gCounters[GI_COUNTER_HASH_FREE_TILE_COUNT], 1u, FreeListIndex);
    int Index = asint(FreeListIndex);
    if (Index >= 0 && uint(Index) < UB.HashGrids_MaxNumTiles)
        g_HashGrids_FreeTileListBuffer[Index] = int(TileIndex);
}

void giHashGridsWriteCellRadiance(uint CellIndex, float4 Radiance)
{
    uint2 PackedValue = packFp16NonNeg(Radiance);
    g_HashGrids_CellValueBuffer[CellIndex * 2u + 0u] = PackedValue.x;
    g_HashGrids_CellValueBuffer[CellIndex * 2u + 1u] = PackedValue.y;
}

// ---------------------------------------------------------------------------------------------
// SSRC_ResetHashGrids
// ---------------------------------------------------------------------------------------------
// One thread per tile, DispatchID < HashGrids_MaxNumTiles:
//   free_tile_list[i] = MaxNumTiles - 1 - i (tile 0 is popped first, from the end of the list),
//   thread 0: HASH_FREE_TILE_COUNT = MaxNumTiles, HASH_ACTIVE_TILE_COUNT_{1 - FrameParity} = 0
//   (SSRC_ReInsertHashGridTiles then re-inserts nothing). HASH_ACTIVE_TILE_COUNT_{FrameParity}
//   was cleared by GIClearCounters.
// Also tile_timestamp[i] = 0 and every word of cell_value / update_cell_value_X = 0, written
// with a grid-stride loop over all tiles (stride = MaxNumTiles threads) so that neighbouring
// lanes write neighbouring words. The bucket table is cleared every frame by a buffer fill.
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void SSRC_ResetHashGrids(uint3 DispatchThreadID : SV_DispatchThreadID)
{
    const uint DispatchID = DispatchThreadID.x;
    const uint NumTiles = UB.HashGrids_MaxNumTiles;
    if (DispatchID >= NumTiles)
        return;
    if (DispatchID == 0u)
    {
        gCounters[GI_COUNTER_HASH_ACTIVE_TILE_COUNT_0 + (1u - giHashGridsFrameParity())] = 0u;
        gCounters[GI_COUNTER_HASH_FREE_TILE_COUNT] = NumTiles;
    }
    g_HashGrids_FreeTileListBuffer[DispatchID] = int(NumTiles - DispatchID - 1u);
    g_HashGrids_TileTimestampBuffer[DispatchID] = 0u;

    const uint NumCellValueWords = NumTiles * kHashGridsCellValueWordsPerTile;
    for (uint Word = DispatchID; Word < NumCellValueWords; Word += NumTiles)
        g_HashGrids_CellValueBuffer[Word] = 0u;
    const uint NumUpdateCellWords = NumTiles * kHashGridsUpdateCellWordsPerTile;
    for (uint Word = DispatchID; Word < NumUpdateCellWords; Word += NumTiles)
        g_HashGrids_UpdateCellValueXBuffer[Word] = 0u;
}

// ---------------------------------------------------------------------------------------------
// SSRC_ReInsertHashGridTiles
// ---------------------------------------------------------------------------------------------
// One thread per entry of the previous frame's active list (active_tile_list[1 - FrameParity],
// HASH_ACTIVE_TILE_COUNT_{1 - FrameParity}, clamped to hash_grid_max_num_tiles by the
// HG_REINSERT generate call). The bucket table was cleared by the buffer fill before, so every
// surviving tile is inserted again:
//   - expired: tile_timestamp + HashGrids_TileLifespan < FrameIndex + 1 (the timestamp is the
//     FrameIndex + 1 of the last frame that allocated or touched the tile), i.e. not touched
//     during the last HashGrids_TileLifespan frames -> free list;
//   - bucket full (no free slot among the HashGrids_MaxNumEntriesSearchedPerBucket probed) ->
//     free list;
//   - hash already in the table (another tile with the same tile_bucket_hash) -> free list;
//   - otherwise the slot gets tile_bucket_hash (already written by the compare-exchange of
//     HashGrids_FindAndAllocate) and bucket_tile_index = tile, and the tile is appended to
//     active_tile_list[FrameParity] (HASH_ACTIVE_TILE_COUNT_{FrameParity}, cleared by
//     GIClearCounters).
// Its timestamp is left unchanged: re-insertion does not count as a touch.
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void SSRC_ReInsertHashGridTiles(uint3 DispatchThreadID : SV_DispatchThreadID)
{
    const uint DispatchID = DispatchThreadID.x;
    const uint Parity = giHashGridsFrameParity();
    const uint HistoryParity = 1u - Parity;
    const uint NumHistoryTiles = min(gCounters[GI_COUNTER_HASH_ACTIVE_TILE_COUNT_0 + HistoryParity],
                                     UB.HashGrids_MaxNumTiles);
    if (DispatchID >= NumHistoryTiles)
        return;
    const uint TileIndex = HashGrids_FetchActiveTileListEntry(HistoryParity, DispatchID);
    if (TileIndex >= UB.HashGrids_MaxNumTiles)
        return; // never written by any kernel (see the invariant in the header)

    const uint CurrentTimestamp = uint(UB.FrameIndex) + 1u;
    const uint TileTimestamp = g_HashGrids_TileTimestampBuffer[TileIndex];
    bool bShouldFreeTile = TileTimestamp + UB.HashGrids_TileLifespan < CurrentTimestamp;

    // Keep the tile (and insert to the hash table)
    const uint TileBucketHash = g_HashGrids_TileBucketHashBuffer[TileIndex];
    bool bIsNewSlot = false;
    uint SlotIndex = INVALID_U32;
    if (!bShouldFreeTile)
    {
        // The hash table has been cleared, so just simply re-insert all living tiles
        SlotIndex = HashGrids_FindAndAllocate(TileBucketHash, bIsNewSlot);
    }
    // Hash table full (bucket), or the hash is already held by another tile: drop the tile
    if (SlotIndex == INVALID_U32 || !bIsNewSlot)
        bShouldFreeTile = true;

    if (bShouldFreeTile)
    {
        giHashGridsFreeTile(TileIndex);
        return;
    }

    // Register the tile on the active list
    uint ActiveListIndex = 0u;
    InterlockedAdd(gCounters[GI_COUNTER_HASH_ACTIVE_TILE_COUNT_0 + Parity], 1u, ActiveListIndex);
    if (ActiveListIndex < UB.HashGrids_MaxNumTiles)
        HashGrids_WriteActiveTileListEntry(Parity, ActiveListIndex, TileIndex);
    // Insert the tile to the hash table
    g_HashGrids_BucketHashBuffer[SlotIndex] = TileBucketHash;
    g_HashGrids_BucketTileIndexBuffer[SlotIndex] = TileIndex;
}

// ---------------------------------------------------------------------------------------------
// SSRC_PrepareClearNewHashGridTileCells
// ---------------------------------------------------------------------------------------------
// Runs after the tile allocation of SSRC_SampleLightRays, whose HashGrids_AllocateTile
// decrements the free tile count once per new bucket slot, below 0 when the free list runs dry
// (int semantics, see gi_hashgrids.slang). Then:
//   HASH_FREE_TILE_COUNT = max(asint(count), 0)
//   gIndirectArgs[HG_CLEAR_NEW] = {new tiles, 1, 1}, new tiles = HASH_ACTIVE_TILE_COUNT_{FrameParity}
//     - HASH_ACTIVE_TILE_COUNT_BEFORE_ALLOC (copied before the allocation), 0 if negative. The
//     active count is <= HashGrids_MaxNumTiles (invariant in the header), so the group count is
//     <= hash_grid_max_num_tiles, which SSRCGIPass checks at init against
//     maxComputeWorkGroupCount[0].
[shader("compute")]
[numthreads(1, 1, 1)]
void SSRC_PrepareClearNewHashGridTileCells()
{
    // Clip counters
    if (asint(gCounters[GI_COUNTER_HASH_FREE_TILE_COUNT]) < 0)
        gCounters[GI_COUNTER_HASH_FREE_TILE_COUNT] = 0u;

    const uint NumActiveTiles = min(gCounters[GI_COUNTER_HASH_ACTIVE_TILE_COUNT_0 + giHashGridsFrameParity()],
                                    UB.HashGrids_MaxNumTiles);
    const uint NumActiveTilesBeforeAllocation = gCounters[GI_COUNTER_HASH_ACTIVE_TILE_COUNT_BEFORE_ALLOC];

    GIDispatchIndirectCommand Command;
    Command.ThreadGroupCountX = NumActiveTiles > NumActiveTilesBeforeAllocation
                                    ? NumActiveTiles - NumActiveTilesBeforeAllocation
                                    : 0u;
    Command.ThreadGroupCountY = 1u;
    Command.ThreadGroupCountZ = 1u;
    Command.Padding0 = 0u;
    gIndirectArgs[GI_INDIRECT_SLOT_HG_CLEAR_NEW] = Command;
}

// ---------------------------------------------------------------------------------------------
// SSRC_ClearNewHashGridTileCells
// ---------------------------------------------------------------------------------------------
// Workgroup g clears the tile active_tile_list[FrameParity][HASH_ACTIVE_TILE_COUNT_BEFORE_ALLOC + g]
// (the tiles appended by this frame's allocation): its 85 x 2 cell_value words and 64 x 4
// update_cell_value_X words, 32 consecutive words per loop iteration. The CC after this
// dispatch orders the clear before the accumulation of
// SSRC_ResolveHitDirectLightingFromTraceResult.
[shader("compute")]
[numthreads(WAVE_SIZE, 1, 1)]
void SSRC_ClearNewHashGridTileCells(uint3 GroupID : SV_GroupID, uint3 GroupThreadID : SV_GroupThreadID)
{
    const uint LocalID = GroupThreadID.x;
    const uint ListIndex = GroupID.x + gCounters[GI_COUNTER_HASH_ACTIVE_TILE_COUNT_BEFORE_ALLOC];
    if (ListIndex >= UB.HashGrids_MaxNumTiles)
        return;
    const uint TileIndex = HashGrids_FetchActiveTileListEntry(giHashGridsFrameParity(), ListIndex);
    if (TileIndex >= UB.HashGrids_MaxNumTiles)
        return;

    uint Start = TileIndex * kHashGridsCellValueWordsPerTile;
    for (uint BaseCellOffset = 0u; BaseCellOffset < kHashGridsCellValueWordsPerTile; BaseCellOffset += WAVE_SIZE)
    {
        const uint DWordIndex = BaseCellOffset + LocalID;
        if (DWordIndex < kHashGridsCellValueWordsPerTile)
            g_HashGrids_CellValueBuffer[Start + DWordIndex] = 0u;
    }
    Start = TileIndex * kHashGridsUpdateCellWordsPerTile;
    for (uint BaseCellOffset = 0u; BaseCellOffset < kHashGridsUpdateCellWordsPerTile; BaseCellOffset += WAVE_SIZE)
    {
        const uint DWordIndex = BaseCellOffset + LocalID;
        if (DWordIndex < kHashGridsUpdateCellWordsPerTile)
            g_HashGrids_UpdateCellValueXBuffer[Start + DWordIndex] = 0u;
    }
}

// ---------------------------------------------------------------------------------------------
// SSRC_FilterHashGrids
// ---------------------------------------------------------------------------------------------
// Workgroup g filters tile update_tile_list[g] (tiles allocated or touched this frame, queued by
// HashGrids_AllocateTile / HashGrids_TouchTile); thread (x, y) owns mip0 cell (x, y).
//   mip 0: Old = cell_value (radiance, sample count), New = this frame's sums with
//          w = min(w, HashGrids_MaxSamplesPerCellPerFrame), New.rgb /= max(New.w, 1);
//          N = min(Old.w + New.w, HashGrids_MaxNumSamples);
//          cell_value = (lerp(Old.rgb, New.rgb, saturate(New.w / N)), N)  (factor 0 if N == 0);
//          update_cell_value_X of the cell -> 0 (scratch for the next frame).
//   mip k = 1..3: box filter of the 2 x 2 cells of mip k - 1 weighted by their sample counts
//          (groupshared, radiance * count and count), cell_value = (sum rgb / max(sum w, 1), sum w).
// The early return depends only on the workgroup ID, so every barrier below is reached by the
// whole workgroup or by none of it.
groupshared float4 LocalHashGridTileRadiance[HASHGRIDS_TILE_CELL_WIDTH][HASHGRIDS_TILE_CELL_WIDTH];

[shader("compute")]
[numthreads(HASHGRIDS_TILE_CELL_WIDTH, HASHGRIDS_TILE_CELL_WIDTH, 1)]
void SSRC_FilterHashGrids(uint3 GroupID : SV_GroupID, uint3 GroupThreadID : SV_GroupThreadID)
{
    if (GroupID.x >= UB.HashGrids_MaxNumTiles)
        return;
    const uint TileIndex = g_HashGrids_UpdateTileListBuffer[GroupID.x];
    if (TileIndex >= UB.HashGrids_MaxNumTiles)
        return;
    const uint2 CellOffset = GroupThreadID.xy;

    // MIP 0
    {
        const uint CellIndex = HashGrids_GetCellIndex(TileIndex, CellOffset, 0u);
        const uint CompactCellIndex = HashGrids_CellIndexToCompactCellIndex(CellIndex);

        // Temporal accumulation
        const float4 OldRadiance = HashGrids_GetCellRadiance(CellIndex);
        float4 NewRadiance = HashGrids_GetUpdateCellRadiance(CompactCellIndex);
        NewRadiance.rgb /= max(NewRadiance.w, 1.0f);
        const float SampleCount = min(OldRadiance.w + NewRadiance.w, float(UB.HashGrids_MaxNumSamples));
        const float BlendFactor = SampleCount > 0.0f ? saturate(NewRadiance.w / SampleCount) : 0.0f;

        const float4 Radiance = float4(lerp(OldRadiance.rgb, NewRadiance.rgb, BlendFactor), SampleCount);

        LocalHashGridTileRadiance[CellOffset.y][CellOffset.x] = float4(Radiance.rgb * SampleCount, SampleCount);
        giHashGridsWriteCellRadiance(CellIndex, Radiance);

        // Clear scratch
        g_HashGrids_UpdateCellValueXBuffer[4u * CompactCellIndex + 0u] = 0u;
        g_HashGrids_UpdateCellValueXBuffer[4u * CompactCellIndex + 1u] = 0u;
        g_HashGrids_UpdateCellValueXBuffer[4u * CompactCellIndex + 2u] = 0u;
        g_HashGrids_UpdateCellValueXBuffer[4u * CompactCellIndex + 3u] = 0u;
    }

    // MIP 1
    GroupMemoryBarrierWithGroupSync();
    if (all(CellOffset < uint2(HASHGRIDS_TILE_CELL_WIDTH / 2)))
    {
        const uint CellIndex = HashGrids_GetCellIndex(TileIndex, CellOffset, 1u);

        // Box filter
        const float4 Radiance00 = LocalHashGridTileRadiance[2u * CellOffset.y + 0u][2u * CellOffset.x + 0u];
        const float4 Radiance01 = LocalHashGridTileRadiance[2u * CellOffset.y + 0u][2u * CellOffset.x + 1u];
        const float4 Radiance10 = LocalHashGridTileRadiance[2u * CellOffset.y + 1u][2u * CellOffset.x + 0u];
        const float4 Radiance11 = LocalHashGridTileRadiance[2u * CellOffset.y + 1u][2u * CellOffset.x + 1u];

        const float4 Radiance = Radiance00 + Radiance01 + Radiance10 + Radiance11;

        // Only this thread reads the 2 x 2 block it overwrites here.
        LocalHashGridTileRadiance[2u * CellOffset.y][2u * CellOffset.x] = Radiance;
        giHashGridsWriteCellRadiance(CellIndex, float4(Radiance.rgb / max(Radiance.w, 1.0f), Radiance.w));
    }

    // MIP 2
    GroupMemoryBarrierWithGroupSync();
    if (all(CellOffset < uint2(HASHGRIDS_TILE_CELL_WIDTH / 4)))
    {
        const uint CellIndex = HashGrids_GetCellIndex(TileIndex, CellOffset, 2u);

        // Box filter
        const float4 Radiance00 = LocalHashGridTileRadiance[4u * CellOffset.y + 0u][4u * CellOffset.x + 0u];
        const float4 Radiance01 = LocalHashGridTileRadiance[4u * CellOffset.y + 0u][4u * CellOffset.x + 2u];
        const float4 Radiance10 = LocalHashGridTileRadiance[4u * CellOffset.y + 2u][4u * CellOffset.x + 0u];
        const float4 Radiance11 = LocalHashGridTileRadiance[4u * CellOffset.y + 2u][4u * CellOffset.x + 2u];

        const float4 Radiance = Radiance00 + Radiance01 + Radiance10 + Radiance11;

        LocalHashGridTileRadiance[4u * CellOffset.y][4u * CellOffset.x] = Radiance;
        giHashGridsWriteCellRadiance(CellIndex, float4(Radiance.rgb / max(Radiance.w, 1.0f), Radiance.w));
    }

    // MIP 3
    GroupMemoryBarrierWithGroupSync();
    if (all(CellOffset < uint2(HASHGRIDS_TILE_CELL_WIDTH / 8)))
    {
        const uint CellIndex = HashGrids_GetCellIndex(TileIndex, CellOffset, 3u);

        // Box filter
        const float4 Radiance00 = LocalHashGridTileRadiance[8u * CellOffset.y + 0u][8u * CellOffset.x + 0u];
        const float4 Radiance01 = LocalHashGridTileRadiance[8u * CellOffset.y + 0u][8u * CellOffset.x + 4u];
        const float4 Radiance10 = LocalHashGridTileRadiance[8u * CellOffset.y + 4u][8u * CellOffset.x + 0u];
        const float4 Radiance11 = LocalHashGridTileRadiance[8u * CellOffset.y + 4u][8u * CellOffset.x + 4u];

        const float4 Radiance = Radiance00 + Radiance01 + Radiance10 + Radiance11;

        giHashGridsWriteCellRadiance(CellIndex, float4(Radiance.rgb / max(Radiance.w, 1.0f), Radiance.w));
    }
}
