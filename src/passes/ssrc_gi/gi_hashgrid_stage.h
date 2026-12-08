#pragma once
// GIHashGridStage: Stage 2, maintenance of the world-space hash grid radiance cache (reset,
// bucket table rebuild, tile re-insertion), plus the tile clear and cell filter commands that
// Stage 3 records.
//
// record() (Stage 2, between Stage 1 and Stage 3):
//   kernel / operation                 group  dispatch                                barrier after
//   SSRC_ResetHashGrids                W      ceil(hash_grid_max_num_tiles / 32)       CT
//                                             groups; only in frames with a reset
//                                             (setResetThisFrame(true))
//   vkCmdFillBuffer(bucket_hash, 0)    -      transfer, every frame (the bucket table  TC
//                                             is rebuilt from the surviving tiles)
//   generate HG_REINSERT               1      HASH_ACTIVE_TILE_COUNT_{1 - FrameParity} CI
//                                             -> HG_REINSERT, clamped to
//                                             hash_grid_max_num_tiles, 32 threads/group
//   SSRC_ReInsertHashGridTiles         W      indirect HG_REINSERT                     CC (bucket_*, tile_*,
//                                                                                      active_tile_list
//                                                                                      [FrameParity], free list)
//
// Recorded by Stage 3 (GIProbeStage) in the middle of its sequence, through the public helpers
// below; their GPU time counts towards Stage 3's GITimer bracket:
//   SSRC_PrepareClearNewHashGridTileCells  1      direct, 1 group                     CI (HG_CLEAR_NEW)
//   SSRC_ClearNewHashGridTileCells         W      indirect HG_CLEAR_NEW               CC (new tiles'
//                                                                                     cell_value,
//                                                                                     update_cell_value_X)
//   generate HG_FILTER                     1      HASH_UPDATE_TILE_COUNT -> HG_FILTER, CI
//                                                 clamped to hash_grid_max_num_tiles,
//                                                 1 thread/group (one group per tile)
//   SSRC_FilterHashGrids                   S x S  indirect HG_FILTER                  CC (cell_value)
// Stage 3's PR_SAMPLE_LIGHT generate copies HASH_ACTIVE_TILE_COUNT_{FrameParity} to
// HASH_ACTIVE_TILE_COUNT_BEFORE_ALLOC before SSRC_SampleLightRays allocates tiles;
// SSRC_PrepareClearNewHashGridTileCells reads both to count the new tiles.
//
// FrameParity: UB.FrameParity of the block uploaded for the frame being recorded, read from
// SSRCGIPass's `uniforms`: the number of earlier GI frames in which this module recorded, mod 2
// (= FrameIndex & 1 while Stage 2 is never switched off). Both active tile lists and their
// counters are selected by it, not by the descriptor set parity (currentFrame), so that a frame
// recorded after ssrc_gi or Stage 2 was off for any number of frames reads the list that the
// last Stage 2 frame wrote, and the GIClearCounters of the frames in between keeps that list's
// count.
//
// Persistent state: HASH_FREE_TILE_COUNT and free_tile_list, HASH_ACTIVE_TILE_COUNT_{1 -
// FrameParity} and active_tile_list[1 - FrameParity], tile_timestamp, tile_bucket_hash and the
// cell values survive from frame to frame; GIClearCounters does not clear them. Only
// SSRC_ResetHashGrids resets them. SSRCGIPass owns the reset request (hashGridResetPending:
// first frame after init(), every frame with hash_grid_reset, one frame per press of the
// "Reset hash grid" button, and the first frame after a resize) and passes it to
// setResetThisFrame() before record() in every GI frame. Re-enabling ssrc_gi or Stage 2 and the
// offline mode switch do not reset the hash grid (the first and the last only invalidate the
// history).
//
// Stage switch off (stage_hash_grid_enabled = false): SSRCGIPass skips record(), so neither the
// reset nor the bucket table rebuild runs, and Stage 3 skips its hash grid commands (from the
// PR_SAMPLE_LIGHT generate to SSRC_ResolveProbeUpdateRayRadianceFromCells), which would allocate
// tiles through the stale bucket table. UB.FrameParity does not flip in such a frame, so the hash
// grid buffers and the persistent counters keep their contents (no tile is lost) and a pending
// reset waits for the next frame in which Stage 2 runs. recordClearNewTiles() / recordFilter()
// do not check the switch; their caller decides.
#include "gi_stage_base.h"
#include "gi_uniforms.h"

#include <memory>

class GIHashGridStage : public GIStageBase
{
public:
    // uniforms: SSRCGIPass's copy of the block uploaded for the frame being recorded (UB.FrameParity
    // selects the previous frame's active tile count for the HG_REINSERT generate; UB.FrameIndex
    // and the tile lifespan for the panel). generateDispatchIndirect: SSRCGIPass's shared
    // GIGenerateDispatchIndirect pipeline (HG_REINSERT, HG_FILTER). Both outlive this module.
    GIHashGridStage(Device &_device, GIResources &_resources, const GIConfig &_config, const GIBarriers &_barriers,
                    const GIUniformBlock &_uniforms, ComputePipeline &_generateDispatchIndirect);
    ~GIHashGridStage() override;

    void init() override;
    // SSRC_ResetHashGrids (only if setResetThisFrame(true) was called for this frame), the bucket
    // table clear, the HG_REINSERT generate and SSRC_ReInsertHashGridTiles with their barriers.
    void record(VkCommandBuffer cmd, uint32_t currentFrame) override;
    // secondary_vertex_radiance_clamp and hash_grid_reset (JSON params), HashGrids_CellSize (a
    // change requests a hash grid reset: every cell key depends on it), _TileLifespan,
    // _TargetSampleCount and _MaxNumSamples (GITunables), the tile limit, then the kernel rows.
    void drawUI(GIPanelContext &panel) override;

    // Whether the next record() records SSRC_ResetHashGrids. SSRCGIPass sets it in every GI frame before the
    // Stage loop (hashGridResetPending while Stage 2 is active).
    void setResetThisFrame(bool reset) { resetThisFrame = reset; }
    bool isResetThisFrame() const { return resetThisFrame; }

    // SSRC_PrepareClearNewHashGridTileCells + CI, SSRC_ClearNewHashGridTileCells (indirect
    // HG_CLEAR_NEW) + CC. Call after SSRC_SampleLightRays (tile allocation) and its CC, before the
    // radiance accumulation of SSRC_ResolveHitDirectLightingFromTraceResult. The caller re-binds
    // its own pipeline afterwards.
    void recordClearNewTiles(VkCommandBuffer cmd) const;
    // HG_FILTER generate (HASH_UPDATE_TILE_COUNT -> HG_FILTER, one workgroup per tile) + CI,
    // SSRC_FilterHashGrids (indirect HG_FILTER) + CC. Call after
    // SSRC_ResolveHitDirectLightingFromTraceResult and its CC, before the cell queries of
    // SSRC_ResolveProbeUpdateRayRadianceFromCells. The caller re-binds its own pipeline afterwards.
    void recordFilter(VkCommandBuffer cmd) const;

private:
    // SSRC_ResetHashGrids + CT.
    void recordReset(VkCommandBuffer cmd) const;
    // Bucket table clear + TC.
    void recordClearBucketTable(VkCommandBuffer cmd) const;
    // HG_REINSERT generate + CI, SSRC_ReInsertHashGridTiles + CC.
    void recordReInsertTiles(VkCommandBuffer cmd) const;

    const GIUniformBlock &uniforms;
    ComputePipeline &generateDispatchIndirectPipeline;

    std::unique_ptr<ComputePipeline> resetHashGridsPipeline;
    std::unique_ptr<ComputePipeline> reInsertHashGridTilesPipeline;
    std::unique_ptr<ComputePipeline> prepareClearNewHashGridTileCellsPipeline;
    std::unique_ptr<ComputePipeline> clearNewHashGridTileCellsPipeline;
    std::unique_ptr<ComputePipeline> filterHashGridsPipeline;

    bool resetThisFrame{false};
    // Panel: frames in which record() recorded SSRC_ResetHashGrids, and UB.FrameIndex of the last one.
    uint32_t resetsRecorded{0};
    uint32_t lastResetFrameIndex{0};
};
