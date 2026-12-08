#pragma once
// SSRCGIPass: the "ssrc_gi" render pass, global illumination with a screen-space radiance cache
// (SSRC).
//
// Origin: the algorithm is based on AMD Capsaicin GI-1.0 (screen-space probes backed by a
// world-space hash grid radiance cache), as used by the paper "Dynamic Global Illumination for
// Interactive Gaussian Splatting Scenes in Real Time" (arXiv 2503.17897). This pass applies it to
// VKSRT's triangle scenes with Vulkan compute shaders and ray queries.
//
// SSRCGIPass owns GIResources, the 7 Stage modules (GIGBufferStage, GIDirectStage,
// GIHashGridStage, GIProbeStage, GIIntegrateStage, GIReflectionStage and GIDenoiseStage),
// GIDebugModule, GIStabilityMonitor, GITimer and the per-frame bookkeeping; recordCommand is the
// only place that orders them.
//
// Frame structure:
//   update()        frames-in-flight check, counter, luminance (online) and GPU timer readback
//                   of the frame that last used this currentFrame, GPU self-tests if requested
//                   in the panel, the resize check (onResize), the offline warm-up (first
//                   enabled offline update() only: runOfflineWarmup), GIUniformBlock ->
//                   UBO[currentFrame]
//   recordCommand() GITimer frame begin, input slot -> SHADER_READ_ONLY_OPTIMAL, frame-begin
//                   barrier (last frame's output, radiance or debug, -> GENERAL plus a global
//                   barrier), bind the GIResources descriptor set once, history reset (only
//                   without valid history), the Stage 5 history clear (only when Stage 5 records
//                   again after a frame without it), sky light update (only after a panel
//                   change), one TC after any of them, Stage 0..6 (each bracketed by GITimer;
//                   Stage 0 = GIGBufferStage, only GIClearCounters while it is off; Stage 1 =
//                   GIDirectStage; Stage 2 = GIHashGridStage (SSRC_ResetHashGrids in reset frames
//                   only); Stage 3 = GIProbeStage, its hash grid commands (with GIHashGridStage's
//                   tile clear and filter) only while Stage 2 is active; Stage 4 =
//                   GIIntegrateStage; Stage 5 = GIReflectionStage, also skipped while
//                   reflection_enabled is false; Stage 6 = GIDenoiseStage; a switched-off Stage
//                   records nothing; the ray list parity starts at 0), GIDebugModule
//                   (GIDebugVisualizeChannel with a debug_channel other than "none", a radiance
//                   -> debug copy instead when only a probe overlay is on, then the probe
//                   overlays debug_visualize_probes / _probe_update_rays), GIMeanLuminance
//                   (GIStabilityMonitor), readback copies (gCounters -> readback[currentFrame],
//                   luminance partial sums -> luminance readback[currentFrame]), GITimer frame
//                   end, output (`debug` while the debug module records, `radiance` otherwise)
//   endFrame()      offline only: the stability monitor's sample of this frame (its fence was
//                   waited), then ping-pong parity, keep MainCamera / SSRC_TileJitterFrameSeed as
//                   the next frame's previous values, FrameIndex + 1, historyValid, clear
//                   SSRC_ResetCache and (after a frame that recorded SSRC_ResetHashGrids)
//                   hashGridResetPending, hash grid frame count + 1 after a frame in which Stage 2
//                   recorded
//
// Stage 2 / Stage 3 switches:
//   - Stage 3 off: none of its commands is recorded (Stage 2 still runs if it is on: tiles are
//     re-inserted, none is touched, so they expire after the tile lifespan). The probe textures
//     and update ray buffers keep their last contents; Stage 4 (SSRC_Integrate) and the probe
//     debug channel read those (gi_integrate_stage.h).
//   - Stage 4 off: its commands are not recorded and UB.NoIndirectDiffuseIllumination = 1, so
//     radiance has no indirect diffuse term (writeUniforms).
//   - Stage 2 off: its commands are not recorded and Stage 3 skips its hash grid commands
//     (gi_probe_stage.h). UB.FrameParity, which selects the hash grid's active tile list and
//     count, is the number of GI frames in which Stage 2 recorded, mod 2, not FrameIndex & 1:
//     such a frame does not flip it, so GIClearCounters keeps the count of the list the last
//     Stage 2 frame wrote and the next SSRC_ReInsertHashGridTiles re-inserts it. With
//     FrameIndex & 1, a switch-off loses the whole active tile set. Identical to
//     FrameIndex & 1 while Stage 2 is never switched off.
//   - GITimer: GIHashGridStage's tile clear and filter kernels are recorded inside Stage 3's
//     bracket and count as Stage 3 time; the GPU time panel says so.
//
// Hash grid reset: hashGridResetPending is set by init() (first frame), by onResize() (first
// frame at a new extent), by update() in every frame while hash_grid_reset is true and by the
// root panel button "Reset hash grid" (one frame; online the panel is drawn between update() and
// recordCommand(), so the frame recorded next carries the reset). recordCommand hands it to
// GIHashGridStage::setResetThisFrame() while Stage 2 is active, and endFrame() clears it after
// such a frame. While Stage 2 is off the reset is not recorded and the request stays pending
// until Stage 2 runs again. Re-enabling ssrc_gi and the offline mode switch only invalidate the
// history, re-enabling Stage 2 does not even that; none of them sets hashGridResetPending. A
// pending reset is served by the first offline warm-up frame, and hash_grid_reset sets it again
// before every warm-up frame, as update() does.
//
// Disabling: recordCommand forwards its input and records nothing; update() still runs but
// uploads nothing; endFrame() is not called by main.cpp, so FrameIndex stands still. The first
// frame after re-enabling resets the history. At the head of the chain the input slot is empty,
// so canDisable() is false there.
//
// Offline warm-up: setOfflineMode(true) invalidates the history and requests the warm-up; the
// first enabled update() in offline mode renders N = offline_warmup_frames GI-only frames through
// writeUniforms / recordCommand / endFrame (runOfflineWarmup) before it uploads its own block, so
// the first offline frame, the first sample the downstream passes accumulate, starts from N
// frames of temporal history. N = 0 skips it. Warm-up frames advance FrameIndex, the light grid
// jitter RNG, FrameParity and the hash grid reset bookkeeping exactly as frames of the chain do,
// so warm-up frame k is GI frame k of a run without warm-up. Interactions:
//   - Parity: warm-up frame k uses descriptor set and UBO (currentFrame + N - k) & 1; every
//     frame waits for the queue to go idle before the next one rewrites a UBO.
//   - Layout: radiance stays in GENERAL after a warm-up frame (lastOutputLayout); the first
//     offline frame's frame-begin barrier transitions it from there.
//   - Camera: static; the previous view-projection of warm-up frame k > 0 and of the first
//     offline frame is the current one (warmupPrevViewProjection). The shared Camera is not
//     written.
//   - GITimer: warm-up frames record no queries; the panel's times cover frames of the chain.
//   - Counters: read back right after each warm-up frame, so the statistics still count every
//     recorded GI frame once.
//   - Stability monitor: measures every warm-up frame, so the static run and the convergence
//     window continue into the offline frames. Offline log lines of warm-up frames carry the
//     prefix "SSRC_GI: stability (warm-up): " instead of "SSRC_GI: stability: ".
//
// Resize: main.cpp's recreateSwapChain rebuilds only the swapchain. Every enabled update()
// compares swapChain.getExtent() with GIResources::getExtent(); a different extent with non-zero
// width and height calls onResize() before the warm-up, the camera aspect check and the UBO
// upload (zero: minimized, skipped this frame; main.cpp's Window::checkIdle normally blocks
// before a zero-sized swapchain is created). onResize():
//   1. logs "SSRC_GI: resize: swapchain extent changed <old> -> <new> ...";
//   2. vkDeviceWaitIdle, then reads the counter and luminance readbacks of both frames (each GI
//      frame is still read back once; the luminance readback buffers may be replaced);
//   3. validateResolutionLimits(new). A failure throws "SSRC_GI: <check> ..." as at init();
//      nothing has been freed then, and the exception ends the application like an init
//      failure (main.cpp catches it, prints it and returns 1);
//   4. GIResources::recreate(new): extent-dependent textures and buffers (screen and probe
//      textures, near HZB, ray queue and DI ray buffers sized from W x H, mean luminance sums)
//      are rebuilt and cleared, both GI descriptor sets rewritten, the memory report reprinted;
//      the hash grid, light grid, light tables, blue noise and shading LUT keep their contents.
//      radiance / debug get handles different from the old ones, so tonemap's inputSlotChanged
//      rebinds the new output. GIDebugModule rewrites its draw descriptor set;
//   5. historyValid = false (history reset next frame, SSRC_ResetCache = 1, identity
//      reprojection), hashGridResetPending = true (SSRC_ResetHashGrids next frame),
//      lastOutputLayout = UNDEFINED, the stability monitor's static run restarts, the camera
//      aspect warning is re-armed (main.cpp does not update Camera::aspect; GI rebuilds its
//      projection with W / H);
//   6. logs "SSRC_GI: resize done: ..." with the new capacities.
// The UB screen / tile dimensions, probe counts, near HZB B and MaxNumRays follow from the new
// extent in writeUniforms. The shared GBuffer is created once by main.cpp at the start-up extent
// and never recreated: its bindings are rewritten with the same views, and GBufferPrimaryRays
// writes it only inside its own extent. After a resize to a larger extent the pixels beyond the
// GBuffer's extent are not written to it; after a smaller one its pixels outside the new extent
// keep their last values. No pass of the reference chain reads the shared GBuffer. Downstream
// passes keep their own sizes: tonemap's LDR image stays at the start-up extent.
#include "pass_base.h"

#include "gi_barriers.h"
#include "gi_config.h"
#include "gi_debug_module.h"
#include "gi_denoise_stage.h"
#include "gi_direct_stage.h"
#include "gi_gbuffer_stage.h"
#include "gi_hashgrid_stage.h"
#include "gi_integrate_stage.h"
#include "gi_kernels.h"
#include "gi_probe_stage.h"
#include "gi_reflection_stage.h"
#include "gi_resources.h"
#include "gi_selftest.h"
#include "gi_shared.h"
#include "gi_stability_monitor.h"
#include "gi_stage_base.h"
#include "gi_timer.h"
#include "gi_uniforms.h"

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

class SSRCGIPass : public PassBase
{
    REGISTER_RENDER_PASS(SSRCGIPass);

public:
    SSRCGIPass(Device &_d, SwapChain &_sc, const json &params);
    ~SSRCGIPass() override;

    std::string getName() const override { return "SSRCGI"; }
    // Forwarding the empty input slot at the head of the chain would hand tonemap an empty
    // image, so the pass can only be disabled when an upstream pass provides an image.
    bool canDisable() const override { return initInputSlot.image != VK_NULL_HANDLE; }
    // HDR R16G16B16A16_SFLOAT, layout GENERAL: `radiance` (FinalComposition), or `debug`
    // (GIDebugModule) while a debug_channel other than "none" or a probe overlay is selected
    // (outputTexture()).
    // `radiance` is never overwritten by the debug view: it stays the composed image that the
    // reflection screen trace and ResolveReflectionTraceResults read as the previous frame's
    // screen history.
    PassImageSlot getOutputSlot() const override;

    void setCamera(Camera *c) override { camera = c; }
    void setGBuffer(GBuffer *gb) override { gbuffer = gb; } // shared GBuffer, definition unchanged
    void setScene(RayTracingModel *s) override { scene = s; }
    // A switch of the mode invalidates the history (the next recorded frame resets it) and
    // switches the stability monitor's per-frame log; a switch to offline also
    // makes the next enabled update() run the offline warm-up (runOfflineWarmup). main.cpp
    // calls it before init(); calling it again with the current mode changes nothing.
    void setOfflineMode(bool offline) override;

    void init() override;
    void update(uint32_t currentFrame, InputState &inputState) override;
    PassImageSlot recordCommand(VkCommandBuffer commandBuffer, const PassImageSlot &inputSlot,
                                uint32_t currentFrame, uint32_t imageIndex) override;
    void endFrame() override;
    void drawUI() override;

    const GIConfig &getConfig() const { return config; }

    // Full GPU self-test suite (gi_selftest.h):
    // GISelfTestSubgroupConfig, GISelfTestScan, GISelfTestIndirect, GISelfTestHashKey,
    // GISelfTestQuant, GISelfTestOcta, GIUniformEcho, one result each. Waits for the device to go
    // idle first, restores the GI buffers the tests overwrite and re-uploads the UBO before the
    // next recorded frame. Call after init(); the root panel button "Run GPU self-tests" calls it
    // through the next update().
    std::vector<GISelfTestResult> runSelfTests();

private:
    // ---- Configuration and initialization ----
    // Reads every ssrc_gi param (missing ones keep their defaults), validates them and warns
    // about unknown keys. Throws "SSRC_GI: ...".
    void loadParams(const json &params);
    // Initialization checks, in this order, before any GI allocation: injected scene / camera
    // (dependency injection), ray query + acceleration structure, subgroup size control and
    // subgroup operations, descriptor counts, image formats, then
    // validateResolutionLimits(swapchain extent). The first failing check throws a
    // std::runtime_error "SSRC_GI: <check> ..." listing the actual and the required values.
    void checkDeviceCapabilities() const;
    // Buffer ranges, workgroup counts and sizes, near HZB mips and uniform probes for `extent`
    // (non-zero), plus the param check max_num_probe_update_rays <= ray queue capacity, which
    // also depends on W x H. Uses the GISizes formulas GIResources allocates with. Called by
    // checkDeviceCapabilities() and, on resize, before GIResources::recreate. Throws like
    // checkDeviceCapabilities(); allocates nothing.
    void validateResolutionLimits(VkExtent2D extent) const;
    void createDescriptorBindLayout();
    // Every GI compute pipeline: GIResources::getBindings(), descriptorSetCount 1,
    // sizeof(GIPushConstants), requiredSubgroupSize = 32, full subgroups as requested (W and
    // flattened 1D kernels). spv is relative to build/shaders. See gi_kernels.h.
    std::unique_ptr<ComputePipeline> createGIPipeline(const std::string &spv, const std::string &entry,
                                                      bool requireFullSubgroups) const;
    // The same for a GI_KERNEL_TABLE entry (file, entry and full-subgroup flag from the table).
    std::unique_ptr<ComputePipeline> createGIPipeline(GIKernel kernel) const;
    // History reset, recorded by recordCommand in frames without valid history, after the
    // frame-begin barrier and before Stage 0: vkCmdClearColorImage to
    // zero of the [prev] copy of every cross-frame ping-pong texture (the copy that the descriptor
    // set of currentFrame binds to the _PREV views), of `radiance` and of
    // history_diffuse_radiance_without_emission. Records no barrier: the caller records the TC
    // before the first kernel. The same frame carries UB.SSRC_ResetCache = 1 (writeUniforms).
    // The hash grid is not reset here (SSRC_ResetHashGrids, hashGridResetPending).
    void recordHistoryReset(VkCommandBuffer commandBuffer, uint32_t currentFrame);
    // References to the resources and shared pipelines for gi_selftest.h (after init()).
    GISelfTestContext makeSelfTestContext() const;
    // End of init(), after the resources and pipelines exist: GISelfTestSubgroupConfig in every
    // build, GIUniformEcho in Debug builds. Throws "SSRC_GI: subgroup configuration self-test
    // failed: ..." / "SSRC_GI: uniform block echo failed: ..." with the failing configuration or
    // field.
    void runInitSelfTests();

    // ---- Frame bookkeeping ----
    // Texture behind getOutputSlot(): DEBUG_TEXTURE while GIDebugModule::isActive()
    // (GIConfig::isDebugOutputActive), RADIANCE otherwise.
    GITex outputTexture() const;
    // historyValid = false and SSRC_ResetCache = 1 for the next recorded frame.
    void invalidateHistory();
    // stage_*_enabled, and for Stage 5 also reflection_enabled.
    bool isStageActive(GIStage stage) const;
    void setStageEnabled(GIStage stage, bool e);
    // Builds GIUniformBlock and writes it into UBO[currentFrame]: MainCamera from the injected
    // Camera (giBuildCameraDescription), PreviousMainCamera from the last recorded frame (or
    // MainCamera without valid history), the params and the fixed defaults for the rest.
    void writeUniforms(uint32_t currentFrame);
    // Copies readback[currentFrame] into latestCounters if a recorded frame wrote it. Called
    // after the fence of currentFrame was waited (update(); runOfflineWarmup after each frame).
    void consumeCounterReadback(uint32_t currentFrame);
    // Offline warm-up, run by the first enabled update() in offline mode before
    // that frame's UBO upload; nothing for offline_warmup_frames = 0. Waits for the device to go
    // idle, then renders N = offline_warmup_frames GI-only frames, one single-time submission
    // each (Device::endSingleTimeCommands waits for the queue to go idle): GI frame k = 0..N-1
    // writes UBO[p_k] and records recordCommand(empty input slot, p_k) with descriptor set
    // parity p_k = (currentFrame + N - k) & 1, then reads its counter readback and runs
    // endFrame(). p_{N-1} = 1 - currentFrame, so the first offline frame reads as [prev] what the
    // last warm-up frame wrote as [cur]. The camera stays as it is; downstream passes record
    // nothing. Logs the frame count and the wall-clock time.
    void runOfflineWarmup(uint32_t currentFrame);
    // Resize, called by update() when the swapchain extent is non-zero and differs from
    // GIResources::getExtent(); see "Resize" in the header comment. Logs the old and new extent.
    // Throws like init() if validateResolutionLimits fails at newExtent.
    void onResize(VkExtent2D newExtent);

    void drawStatisticsUI();
    // Root panel: rays of the latest read-back frame and the ray-clamped frame count; probe
    // update rays of that frame, probe count and the probe-ray-clamped frame count.
    void drawRayStatisticsUI();
    // Root panel: hash grid tile occupancy (MaxNumTiles - free) / MaxNumTiles and the tile
    // allocation failures of the latest read-back frame.
    void drawHashGridStatisticsUI();
    // Root panel: STAT_NONFINITE_PIXELS of the latest read-back frame (Debug builds), in red
    // while it is non-zero, and the last read-back frame that had non-finite pixels.
    void drawNonFiniteStatisticsUI();
    void drawSelfTestUI();
    // "Debug output" section: GIDebugModule's panel (selection and legends) and the cursor pixel
    // of the update ray overlay.
    void drawDebugUI(GIPanelContext &panel);
    // Root panel "Global" section: switches of several Stages (all_barriers_full, use_ssrt,
    // sky_radiance, the "Reset hash grid" button).
    void drawGlobalUI(GIPanelContext &panel);
    // Root panel summary line: GI memory total and the memory budget comparison (excl. debug
    // buffers) of GIResources::memoryReport().
    void drawMemorySummaryUI() const;
    // After drawUI: re-upload the block (uniformsWritten = false), restart the stability
    // monitor's static frame count, request the hash grid reset, as the panel reported.
    void applyPanelChanges(const GIPanelContext &panel);

    GIConfig config;
    GIBarriers barriers; // reads config.allBarriersFull on every call

    Camera *camera{nullptr};
    GBuffer *gbuffer{nullptr};
    RayTracingModel *scene{nullptr};

    // Declared before `stages`: the modules hold references to it and are destroyed first.
    std::unique_ptr<GIResources> resources;
    // Pipelines shared across Stages, one each, handed to the modules
    // by reference: GIClearCounters (GIGBufferStage); the "generate" rows of every Stage go
    // through giRecordGenerateDispatchIndirect with *generateDispatchIndirectPipeline. Declared
    // before `stages`, so the modules are destroyed first.
    std::unique_ptr<ComputePipeline> clearCountersPipeline;
    std::unique_ptr<ComputePipeline> generateDispatchIndirectPipeline;
    // GIScanSum (Flat1D, full subgroups): recorded by Stage 3 (GIProbeStage) and the GPU
    // self-test GISelfTestScan through giRecordScanSum, both handed *scanSumPipeline by reference.
    std::unique_ptr<ComputePipeline> scanSumPipeline;
    // CompactRayTraces (W, gi_direct.slang): the ray list compaction of Stages 1, 3 and 5,
    // recorded through giRecordCompactRayTraces with
    // *compactRayTracesPipeline handed to the modules by reference.
    std::unique_ptr<ComputePipeline> compactRayTracesPipeline;
    // Compaction parity p of the frame being recorded (gi_kernels.h): reset to 0 by
    // recordCommand before Stage 0, advanced by every compaction, shared by reference with the
    // Stage modules that use the ray queue (GIDirectStage, GIProbeStage, GIReflectionStage).
    GIRayListParity rayListParity{};
    // Stage 0..6 modules, indexed by GIStage, created in init(); an empty slot records nothing.
    std::array<std::unique_ptr<GIStageBase>, kGIStageCount> stages;
    // stages[GIStage::GBuffer] (non-owning): recordCommand calls its recordClearCounters() in
    // frames in which Stage 0 is switched off.
    GIGBufferStage *gbufferStage{nullptr};
    // stages[GIStage::HashGrid] (non-owning): recordCommand passes the frame's reset decision to
    // it; Stage 3 records its recordClearNewTiles() / recordFilter() mid-sequence.
    GIHashGridStage *hashGridStage{nullptr};
    // stages[GIStage::Probe] (non-owning): recordCommand tells it whether Stage 2 records in the
    // frame (GIProbeStage::setHashGridActive gates its hash grid commands).
    GIProbeStage *probeStage{nullptr};
    // GIDebugModule, recorded after Stage 6 while debug_channel != "none"
    // or a probe overlay is on; its `debug` image is then the pass output. Created in init(),
    // destroyed with the Stage modules.
    std::unique_ptr<GIDebugModule> debugModule;
    // Stability monitor (gi_stability_monitor.h): GIMeanLuminance after the debug module and the
    // partial sum copy in the readback, in every recorded frame; its readback is consumed in update()
    // online and in endFrame() offline (the fence is waited there). Created in init(), destroyed
    // with the Stage modules.
    std::unique_ptr<GIStabilityMonitor> stabilityMonitor;
    // currentFrame of the frame recordCommand recorded (endFrame consumes its luminance readback
    // in offline mode).
    uint32_t recordedCurrentFrame{0};

    // GPU time per Stage (disabled without timestamp support), created in init(). recordCommand
    // brackets the GI frame and every Stage, update() reads the pool of currentFrame.
    std::unique_ptr<GITimer> timer;

    // Pipeline layout {GIResources set layout, GIPushConstants range}, identically defined to the
    // layout of every GI ComputePipeline. Used to bind the GI descriptor set once per frame.
    VkPipelineLayout descriptorBindLayout{VK_NULL_HANDLE};

    GIUniformBlock uniforms{};   // last block written; endFrame() keeps its history fields below
    // MainCamera and SSRC_TileJitterFrameSeed of the last recorded frame. Used as
    // UB.PreviousMainCamera / SSRC_PreviousTileJitterFrameSeed only
    // while historyValid; otherwise the current frame's values are used.
    GICameraDescription previousMainCamera{};
    uint32_t previousTileJitterFrameSeed{0};
    // UB.Debug_CursorPixelCoords: InputState mouse position online, the screen centre offline.
    glm::ivec2 cursorPixelCoords{0, 0};
    bool aspectWarningPrinted{false};   // camera aspect warning is printed once
    uint32_t frameIndex{0};      // UB.FrameIndex: GI frames recorded so far (not currentFrame)
    // Light grid jitter (std::mt19937 seeded with 0): three uniform floats per GI frame, drawn
    // once per frameIndex so that repeated writeUniforms() calls in one frame keep the same
    // cascades. Seeded in init().
    std::mt19937 lightGridRng{0u};
    glm::vec3 lightGridRandom{0.5f};
    uint32_t lightGridRandomFrameIndex{0};
    bool lightGridRandomValid{false};
    bool historyValid{false};    // false: the next frame starts from cleared history (history reset)
    // UB.SSRC_ResetCache of the next recorded frame; writeUniforms also sets it while
    // !historyValid, so a history reset frame always carries 1. SSRC_ResetCache only resets the
    // screen probe history (SSRC_ReprojectProbeHistory, SSRC_AllocateProbeUpdateRays), not the
    // hash grid.
    bool resetCachePending{true};
    // Hash grid persistent state reset (SSRC_ResetHashGrids) requested: first frame after init(),
    // every frame with hash_grid_reset, the "Reset hash grid" button and the first frame after a
    // resize (onResize). Cleared by endFrame() after a frame that recorded the reset
    // (hashGridResetThisFrame).
    bool hashGridResetPending{true};
    bool disabledSinceLastRun{false}; // pass was disabled in a frame since the last GI frame
    bool uniformsWritten{false};      // UBO[currentFrame] holds this frame's block
    // sky_radiance was changed in the panel: the next recorded frame rewrites GI_Light_Buffer[0].
    bool skyLightUpdatePending{false};

    // Offline warm-up: requested by setOfflineMode(true), served by the next enabled
    // update(). warmupInProgress is true while runOfflineWarmup records and ends its frames:
    // recordCommand then records no GITimer queries (the timer only measures frames of the chain)
    // and records the output layout as GENERAL.
    bool offlineWarmupPending{false};
    bool warmupInProgress{false};
    // main.cpp calls Camera::updatePrevMatrices() only after its own frames, so during the warm-up
    // the camera's previous view-projection is still the one from before the first warm-up frame
    // (the identity at start-up). With the camera static, the previous view-projection of warm-up
    // frame k > 0 and of the first offline frame is the current one; runOfflineWarmup stores it
    // here after each warm-up frame (the product Camera::updatePrevMatrices() forms) and
    // writeUniforms uses it instead of the camera's while it is valid. The first endFrame() that
    // main.cpp calls (after its own updatePrevMatrices()) drops it. GI does not write the shared
    // Camera: downstream passes (e.g. taa) read its previous matrix too.
    bool warmupPrevViewProjectionValid{false};
    glm::mat4 warmupPrevViewProjection{1.0f};

    // GI frames recorded so far in which Stage 2 recorded; UB.FrameParity =
    // hashGridFrameCount & 1 (see the header comment). Advanced by endFrame().
    uint32_t hashGridFrameCount{0};

    // State of the frame recorded by recordCommand, consumed by endFrame.
    bool frameRecorded{false};
    // The recorded frame carries SSRC_ResetHashGrids: hashGridResetPending while Stage 2 was active.
    bool hashGridResetThisFrame{false};
    // Stage 2 was active in the recorded frame (it wrote active_tile_list[FrameParity]; Stage 3
    // recorded its hash grid commands).
    bool hashGridRecordedThisFrame{false};

    // Texture the last recorded frame returned as its output (outputTexture() at that time). The
    // downstream pass moved it to SHADER_READ_ONLY_OPTIMAL; the frame-begin barrier of the next
    // recorded frame moves it back to GENERAL (the other one of radiance / debug never leaves
    // GENERAL). RADIANCE before the first frame (the barrier then starts from UNDEFINED without
    // valid history).
    GITex lastOutputTexture{GITex::RADIANCE};
    // Layout record of lastOutputTexture: the layout the next frame-begin barrier transitions it
    // from while its contents are kept (radiance with valid history). SHADER_READ_ONLY_OPTIMAL
    // after a frame of the chain (the downstream pass moved it there), GENERAL after an offline
    // warm-up frame (no downstream pass ran, so the first offline frame's barrier starts from
    // GENERAL). UNDEFINED before the first frame.
    VkImageLayout lastOutputLayout{VK_IMAGE_LAYOUT_UNDEFINED};
    // Stage 5 recorded its commands in the last recorded frame. A frame that records them after
    // one that did not (reflection_enabled / stage_reflection_enabled switched back on) first
    // clears reflection[prev] and fallback_reflection[prev], the histories of
    // TemporalDenoiseReflection: the reflection copies still hold the frame before the
    // switch-off. Frames without valid history clear them anyway (history reset).
    bool reflectionRecordedLastFrame{true};

    // Counter readback: readback[f] holds the counters of GI frame readbackFrameIndex[f],
    // recorded with UB.MaxNumRays = readbackRayCapacity[f] (the ray queue capacity),
    // UB.MaxNumProbeUpdateRays = readbackProbeRayCapacity[f] and UB.HashGrids_MaxNumTiles
    // = readbackMaxNumTiles[f]. readbackActiveTileCounter[f] is the gCounters index of the
    // active tile count that frame left for the next SSRC_ReInsertHashGridTiles
    // (HASH_ACTIVE_TILE_COUNT_{FrameParity} if Stage 2 recorded, else _{1 - FrameParity}, the
    // copy GIClearCounters kept).
    std::array<bool, 2> readbackPending{false, false};
    std::array<uint32_t, 2> readbackFrameIndex{0, 0};
    std::array<uint32_t, 2> readbackRayCapacity{0, 0};
    std::array<uint32_t, 2> readbackProbeRayCapacity{0, 0};
    std::array<uint32_t, 2> readbackMaxNumTiles{0, 0};
    std::array<uint32_t, 2> readbackActiveTileCounter{GI_COUNTER_HASH_ACTIVE_TILE_COUNT_0,
                                                      GI_COUNTER_HASH_ACTIVE_TILE_COUNT_0};
    std::array<uint32_t, GI_COUNTER_ENUM_COUNT> latestCounters{};
    uint32_t latestCountersFrameIndex{0};
    uint32_t latestRayCapacity{0};
    uint32_t latestProbeRayCapacity{0};
    uint32_t latestMaxNumTiles{0};
    uint32_t latestActiveTileCounter{GI_COUNTER_HASH_ACTIVE_TILE_COUNT_0};
    bool hasLatestCounters{false};
    // Ray statistics of the root panel, updated once per consumed
    // readback: GI frames read back so far, and the "ray-clamped frames" among them, i.e. frames
    // whose STAT_RAYS_REQUESTED exceeded the UB.MaxNumRays they were recorded with.
    uint32_t framesReadBack{0};
    uint32_t rayClampedFrames{0};
    bool rayClampWarningPrinted{false}; // the first clamped frame is also logged, once
    // "Probe-ray-clamped frames": read-back frames whose STAT_PROBE_RAYS_REQUESTED
    // exceeded the UB.MaxNumProbeUpdateRays they were recorded with.
    uint32_t probeRayClampedFrames{0};
    bool probeRayClampWarningPrinted{false}; // the first one is also logged, once
    // Non-finite pixels (counted by FinalComposition in Debug builds only): read-back frames
    // whose STAT_NONFINITE_PIXELS was non-zero, and the GI frame index and count of the last one.
    uint32_t nonFiniteFrames{0};
    uint32_t lastNonFiniteFrameIndex{0};
    uint32_t lastNonFinitePixels{0};
    bool nonFiniteWarningPrinted{false}; // the first one is also logged, once

    // GPU self-tests from the root panel: the button sets selfTestRequested, the next update()
    // runs the suite. Each run uses kGISelfTestDefaultSeed + selfTestRuns (the first run uses the
    // default seed).
    bool selfTestRequested{false};
    uint32_t selfTestRuns{0};
    std::vector<GISelfTestResult> selfTestResults;
};
