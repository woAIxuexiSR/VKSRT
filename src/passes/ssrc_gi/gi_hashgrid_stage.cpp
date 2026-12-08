#include "gi_hashgrid_stage.h"

#include "gi_cpu_ref.h"
#include "gi_panel.h"
#include "gi_resources.h"
#include "imgui.h"

GIHashGridStage::GIHashGridStage(Device &_device, GIResources &_resources, const GIConfig &_config,
                                 const GIBarriers &_barriers, const GIUniformBlock &_uniforms,
                                 ComputePipeline &_generateDispatchIndirect)
    : GIStageBase(_device, _resources, _config, _barriers), uniforms(_uniforms),
      generateDispatchIndirectPipeline(_generateDispatchIndirect)
{
}

GIHashGridStage::~GIHashGridStage() = default;

void GIHashGridStage::init()
{
    resetHashGridsPipeline = createPipeline(GIKernel::RESET_HASH_GRIDS);
    reInsertHashGridTilesPipeline = createPipeline(GIKernel::REINSERT_HASH_GRID_TILES);
    prepareClearNewHashGridTileCellsPipeline = createPipeline(GIKernel::PREPARE_CLEAR_NEW_HASH_GRID_TILE_CELLS);
    clearNewHashGridTileCellsPipeline = createPipeline(GIKernel::CLEAR_NEW_HASH_GRID_TILE_CELLS);
    filterHashGridsPipeline = createPipeline(GIKernel::FILTER_HASH_GRIDS);
}

void GIHashGridStage::record(VkCommandBuffer cmd, uint32_t currentFrame)
{
    // Every hash grid buffer has one copy (both active tile lists are bound at once and chosen
    // by UB.FrameParity), so nothing here depends on the descriptor set parity.
    (void)currentFrame;
    if (resetThisFrame)
    {
        recordReset(cmd);
        ++resetsRecorded;
        lastResetFrameIndex = static_cast<uint32_t>(uniforms.frameIndex);
    }
    recordClearBucketTable(cmd);
    recordReInsertTiles(cmd);
}

void GIHashGridStage::recordReset(VkCommandBuffer cmd) const
{
    // SSRC_ResetHashGrids: one lane per tile: free_tile_list = all tiles,
    // HASH_FREE_TILE_COUNT = hash_grid_max_num_tiles, HASH_ACTIVE_TILE_COUNT_{1 - FrameParity} = 0
    // (SSRC_ReInsertHashGridTiles then re-inserts nothing), tile timestamps and cell data -> 0.
    // No push constants.
    resetHashGridsPipeline->bindPipeline(cmd);
    barriers.dispatch(cmd, giDivRoundUp(config.hashGridMaxNumTiles, WAVE_SIZE));
    // The bucket table fill follows. Its TC also makes the reset's writes (counters, free list,
    // timestamps, cells) visible to the re-insertion and to Stage 3: CT makes them available, TC
    // visible.
    barriers.ct(cmd);
}

void GIHashGridStage::recordClearBucketTable(VkCommandBuffer cmd) const
{
    // Every frame, only HashGrids_bucket_hash is cleared: the bucket table is rebuilt from the
    // surviving tiles' tile_bucket_hash by SSRC_ReInsertHashGridTiles, so its contents carry over
    // and this is not a reset. bucket_tile_index is rewritten for every slot that
    // SSRC_ReInsertHashGridTiles or SSRC_SampleLightRays fills; an empty slot (hash 0) is never
    // read through it. The earlier accesses of the previous frame are ordered by the frame-begin
    // barrier; nothing in this frame touches the table before this fill.
    const StorageBufferResource &bucketHash = resources.buffer(GIBuf::HASH_BUCKET_HASH);
    barriers.fillBuffer(cmd, bucketHash.getBuffer(), 0, VK_WHOLE_SIZE, 0u);
    barriers.tc(cmd);
}

void GIHashGridStage::recordReInsertTiles(VkCommandBuffer cmd) const
{
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();
    const uint32_t historyParity = 1u - (uniforms.frameParity & 1u);

    // HG_REINSERT generate: the previous frame's active tile count (persistent, not cleared by
    // GIClearCounters; 0 after a reset),
    // clamped to the capacity of the active tile lists and written back, ceil(count / 32)
    // groups into HG_REINSERT + CI.
    {
        GIIndirectArgsRequest request{};
        request.sourceCounter = GI_COUNTER_HASH_ACTIVE_TILE_COUNT_0 + historyParity;
        request.slot = GI_INDIRECT_SLOT_HG_REINSERT;
        request.limit = config.hashGridMaxNumTiles;
        giRecordGenerateDispatchIndirect(cmd, generateDispatchIndirectPipeline, barriers, request);
    }

    // SSRC_ReInsertHashGridTiles: one lane per entry of active_tile_list[1 - FrameParity]: expired tiles back to the
    // free list, the others into the bucket table and active_tile_list[FrameParity].
    giRecordDispatchIndirect(cmd, *reInsertHashGridTilesPipeline, barriers, indirectArgs,
                             GI_INDIRECT_SLOT_HG_REINSERT, GIPushConstants{});
    // bucket_hash / bucket_tile_index, tile state, active_tile_list[FrameParity] and its count,
    // free list and HASH_FREE_TILE_COUNT -> Stage 3 (SSRC_SampleLightRays allocation,
    // PR_SAMPLE_LIGHT generate count copy).
    barriers.cc(cmd);
}

void GIHashGridStage::recordClearNewTiles(VkCommandBuffer cmd) const
{
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();

    // SSRC_PrepareClearNewHashGridTileCells: clips HASH_FREE_TILE_COUNT at 0 and writes
    // {new tiles, 1, 1} into HG_CLEAR_NEW, new tiles = HASH_ACTIVE_TILE_COUNT_{FrameParity} -
    // HASH_ACTIVE_TILE_COUNT_BEFORE_ALLOC (<= hash_grid_max_num_tiles, see the workgroup count
    // init check) + CI.
    prepareClearNewHashGridTileCellsPipeline->bindPipeline(cmd);
    barriers.dispatch(cmd, 1);
    barriers.ci(cmd);

    // SSRC_ClearNewHashGridTileCells: one 32-lane workgroup per new tile, cell_value and
    // update_cell_value_X of the tile -> 0. The CC orders the clear before the atomic
    // accumulation of SSRC_ResolveHitDirectLightingFromTraceResult.
    giRecordDispatchIndirect(cmd, *clearNewHashGridTileCellsPipeline, barriers, indirectArgs,
                             GI_INDIRECT_SLOT_HG_CLEAR_NEW, GIPushConstants{});
    barriers.cc(cmd);
}

void GIHashGridStage::recordFilter(VkCommandBuffer cmd) const
{
    const VkBuffer indirectArgs = resources.buffer(GIBuf::INDIRECT_ARGS).getBuffer();

    // HG_FILTER generate: HASH_UPDATE_TILE_COUNT clamped to the update tile list capacity
    // (hash_grid_max_num_tiles) and written back, one workgroup per tile (threadsPerGroup 1)
    // into HG_FILTER + CI.
    {
        GIIndirectArgsRequest request{};
        request.sourceCounter = GI_COUNTER_HASH_UPDATE_TILE_COUNT;
        request.slot = GI_INDIRECT_SLOT_HG_FILTER;
        request.limit = config.hashGridMaxNumTiles;
        request.threadsPerGroup = 1u;
        giRecordGenerateDispatchIndirect(cmd, generateDispatchIndirectPipeline, barriers, request);
    }

    // SSRC_FilterHashGrids: one 8 x 8 workgroup per entry of update_tile_list. The CC orders the
    // filtered cell_value before the cell queries of SSRC_ResolveProbeUpdateRayRadianceFromCells.
    giRecordDispatchIndirect(cmd, *filterHashGridsPipeline, barriers, indirectArgs, GI_INDIRECT_SLOT_HG_FILTER,
                             GIPushConstants{});
    barriers.cc(cmd);
}

void GIHashGridStage::drawUI(GIPanelContext &panel)
{
    GIConfig &c = panel.config;
    GITunables &t = c.tunables;
    if (giPanelSliderFloat("secondary_vertex_radiance_clamp", c.secondaryVertexRadianceClamp,
                           kGISecondaryVertexRadianceClampRange, "%.1f",
                           "UB.II_SecondaryVertexRadianceClamping: secondary vertex radiance is clamped to this before "
                           "the fixed-point accumulation into the cells (SSRC_ResolveHitDirectLightingFromTraceResult); "
                           "also sets HashGrids_MaxSamplesPerCellPerFrame = floor((2^32 - 1) / ceil(C x 2048)). JSON "
                           "default 100; panel range [1, 200] (the JSON param accepts more with a warning)"))
        panel.imageParamChanged();
    ImGui::TextDisabled("  HashGrids_MaxSamplesPerCellPerFrame = %u", uniforms.hashGridsMaxSamplesPerCellPerFrame);
    if (giPanelSliderFloat("HashGrids_CellSize", t.hashGridsCellSize, kGIHashGridsCellSizeRange, "%.3f",
                           "UB.HashGrids_CellSize: edge of a base level cell in world units. Every cell key depends "
                           "on it, so a change also resets the hash grid (in the next frame). Default "
                           "0.08, range [0.01, 0.3]"))
    {
        panel.imageParamChanged();
        panel.hashGridResetRequested = true;
    }
    if (giPanelSliderUint("HashGrids_TileLifespan", t.hashGridsTileLifespan, kGIHashGridsTileLifespanRange,
                          "UB.HashGrids_TileLifespan: the tile re-insertion frees a tile not visited for more than "
                          "this many frames. Default 30, range [1, 60]"))
        panel.imageParamChanged();
    if (giPanelSliderUint("HashGrids_TargetSampleCount", t.hashGridsTargetSampleCount,
                          kGIHashGridsTargetSampleCountRange,
                          "UB.HashGrids_TargetSampleCount: a cell query (SSRC_ResolveProbeUpdateRayRadianceFromCells, "
                          "ResolveReflectionTraceResults) takes the finest cell mip with at least this many samples. "
                          "Default 96, range [1, 128]"))
        panel.imageParamChanged();
    if (giPanelSliderUint("HashGrids_MaxNumSamples", t.hashGridsMaxNumSamples, kGIHashGridsMaxNumSamplesRange,
                          "UB.HashGrids_MaxNumSamples: sample count cap of a cell when FilterHashGrids blends "
                          "the new samples in. Default 192; panel range [1, 256] (0 "
                          "would stop every cell from taking samples)"))
        panel.imageParamChanged();
    if (giPanelCheckbox("hash_grid_reset", c.hashGridReset,
                        "Reset the hash grid in every frame (debugging; no reuse across frames). Applies "
                        "from the next update(). JSON default false"))
        panel.imageChanged = true; // read by update(), not uploaded
    ImGui::TextDisabled("Limit (read-only): hash_grid_max_num_tiles %u", config.hashGridMaxNumTiles);

    if (ImGui::TreeNode("Kernels"))
    {
        const uint32_t maxTiles = config.hashGridMaxNumTiles;
        ImGui::Text("Tiles: %u (hash_grid_max_num_tiles), %u cells each; bucket table %u buckets x %u slots",
                    maxTiles, static_cast<uint32_t>(HASHGRIDS_NUM_CELLS_PER_TILE), kGIHashGridNumBuckets,
                    kGIHashGridSlotsPerBucket);
        ImGui::Text("ResetHashGrids: %u groups of 32, only in reset frames", giDivRoundUp(maxTiles, WAVE_SIZE));
        if (resetsRecorded > 0)
            ImGui::Text("Resets recorded: %u, the last one in GI frame %u", resetsRecorded, lastResetFrameIndex);
        else
            ImGui::Text("Resets recorded: 0");
        ImGui::Text("Bucket table clear + ReInsertHashGridTiles: every frame, tile lifespan %u "
                    "frames",
                    uniforms.hashGridsTileLifespan);
        ImGui::Text("FrameParity %u: re-inserts active_tile_list[%u] into active_tile_list[%u]",
                    uniforms.frameParity & 1u, 1u - (uniforms.frameParity & 1u), uniforms.frameParity & 1u);
        ImGui::TextDisabled("FrameParity flips only after GI frames in which Stage 2 ran, so switching it off loses "
                            "no tile");
        ImGui::TextDisabled("ClearNewHashGridTileCells and FilterHashGrids are recorded "
                            "inside Stage 3 and count towards its GPU time");
        ImGui::TreePop();
    }
    if (!enabled)
        ImGui::TextDisabled("Off: no Stage 2 command recorded and Stage 3 skips its hash grid commands; the hash grid keeps its "
                            "contents and a pending reset waits until Stage 2 runs again");
}
