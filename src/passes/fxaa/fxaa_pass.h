#pragma once

#include "pass_base.h"
#include "pipeline.h"
#include "resource.h"

#include <memory>

// Mirrors FXAAPushConstants in fxaa.slang. Defaults are the classic FXAA_* constants.
struct FXAAPushConstants
{
    float reduceMin{1.0f / 128.0f}; // JSON "reduce_min"
    float reduceMul{1.0f / 8.0f};   // JSON "reduce_mul"
    float spanMax{8.0f};            // JSON "span_max" (pixels)
};
static_assert(sizeof(FXAAPushConstants) == 12, "FXAAPushConstants must be 12 bytes");

// Standalone FXAA on an LDR image (normally placed after tonemap). Output has the input's
// extent and format VK_FORMAT_R8G8B8A8_UNORM. Pure-write output with no history; when
// disabled, recordCommand forwards the input slot unchanged.
class FXAAPass : public PassBase
{
    REGISTER_RENDER_PASS(FXAAPass);

private:
    std::unique_ptr<ComputePipeline> fxaaPipeline;
    std::unique_ptr<ImageResource> ldrImage; // recreated when the input extent changes
    VkSampler inputSampler{VK_NULL_HANDLE};  // linear, clamp-to-edge
    FXAAPushConstants pushConstants;

    void loadParams(const json &params);
    void createOutputImage(VkExtent2D extent);
    void writeDescriptors(const PassImageSlot &inputSlot);

public:
    FXAAPass(Device &_d, SwapChain &_sc, const json &params);
    ~FXAAPass() override;

    std::string getName() const override { return "FXAA"; }
    PassImageSlot getOutputSlot() const override;

    void init() override;
    void drawUI() override;
    PassImageSlot recordCommand(VkCommandBuffer commandBuffer,
                                const PassImageSlot &inputSlot,
                                uint32_t currentFrame, uint32_t imageIndex) override;
};
