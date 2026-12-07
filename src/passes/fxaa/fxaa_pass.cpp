#include "fxaa_pass.h"

#include "imgui.h"
#include "pass_params.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <sstream>
#include <stdexcept>

REGISTER_RENDER_PASS_CPP(FXAAPass, "fxaa");

namespace
{
constexpr const char *kKnownParams[] = {"reduce_min", "reduce_mul", "span_max"};

// ImGui slider ranges. The lower bounds are the JSON validation limits, so runtime tweaking
// cannot produce a value that loadParams would reject.
constexpr float kReduceMinMin = 0.0f, kReduceMinMax = 1.0f / 16.0f;
constexpr float kReduceMulMin = 0.0f, kReduceMulMax = 1.0f / 2.0f;
constexpr float kSpanMaxMin = 1.0f, kSpanMaxMax = 16.0f;

std::string formatFloat(float v)
{
    std::ostringstream os;
    os << v;
    return os.str();
}

void requireAtLeast(const char *key, float value, float minValue)
{
    if (!(std::isfinite(value) && value >= minValue))
        throw std::runtime_error(std::string("FXAA: param '") + key + "' must be a finite number >= " +
                                 formatFloat(minValue) + ", got " + formatFloat(value));
}
} // namespace

FXAAPass::FXAAPass(Device &_d, SwapChain &_sc, const json &params)
    : PassBase(_d, _sc)
{
    loadParams(params);
}

FXAAPass::~FXAAPass()
{
    if (inputSampler != VK_NULL_HANDLE)
        vkDestroySampler(device.getDevice(), inputSampler, nullptr);
}

void FXAAPass::loadParams(const json &params)
{
    if (!params.is_null() && !params.is_object())
        throw std::runtime_error("FXAA: params must be a JSON object, got " + params.dump());

    if (params.is_object())
    {
        std::string unknown;
        for (auto it = params.begin(); it != params.end(); ++it)
        {
            if (std::find(std::begin(kKnownParams), std::end(kKnownParams), it.key()) == std::end(kKnownParams))
                unknown += (unknown.empty() ? "" : ", ") + it.key();
        }
        if (!unknown.empty())
            std::cout << "FXAA: warning: ignoring unknown params: " << unknown << std::endl;
    }

    const PassParams p("FXAA", params);
    pushConstants.reduceMin = p.readFloat("reduce_min", pushConstants.reduceMin);
    pushConstants.reduceMul = p.readFloat("reduce_mul", pushConstants.reduceMul);
    pushConstants.spanMax = p.readFloat("span_max", pushConstants.spanMax);

    requireAtLeast("reduce_min", pushConstants.reduceMin, kReduceMinMin);
    requireAtLeast("reduce_mul", pushConstants.reduceMul, kReduceMulMin);
    requireAtLeast("span_max", pushConstants.spanMax, kSpanMaxMin);
}

void FXAAPass::createOutputImage(VkExtent2D extent)
{
    ldrImage.reset();
    ldrImage = std::make_unique<ImageResource>(
        device, VK_FORMAT_R8G8B8A8_UNORM, extent,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
}

void FXAAPass::writeDescriptors(const PassImageSlot &inputSlot)
{
    // Binding 0 uses this pass's own linear clamp sampler rather than inputSlot.sampler:
    // ImageResource samplers repeat, and FXAA's edge taps must clamp to the image border.
    fxaaPipeline->updateDescriptorSets({
        {VkDescriptorImageInfo{inputSampler, inputSlot.imageView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
        {VkDescriptorImageInfo{VK_NULL_HANDLE, ldrImage->getImageView(), VK_IMAGE_LAYOUT_GENERAL}},
    });
}

void FXAAPass::init()
{
    if (initInputSlot.image == VK_NULL_HANDLE || initInputSlot.imageView == VK_NULL_HANDLE)
        throw std::runtime_error("FXAA: no input image; fxaa needs an upstream pass that outputs an LDR image "
                                 "(e.g. place it after tonemap)");
    if (initInputSlot.format != VK_FORMAT_R8G8B8A8_UNORM)
        std::cout << "FXAA: warning: input format " << initInputSlot.format
                  << " is not VK_FORMAT_R8G8B8A8_UNORM; FXAA expects LDR input (place it after tonemap)"
                  << std::endl;

    VkExtent2D extent = initInputSlot.extent;
    if (extent.width == 0 || extent.height == 0)
        extent = swapChain.getExtent();
    createOutputImage(extent);

    inputSampler = device.createSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);

    fxaaPipeline = std::make_unique<ComputePipeline>(
        device, 1,
        std::vector<DescriptorLayoutBinding>{
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT}, // 0: inputImage
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT},          // 1: outputImage
        },
        shaderPath("fxaa/fxaa.spv"),
        sizeof(FXAAPushConstants));

    writeDescriptors(initInputSlot);
    markInputSlotBound(initInputSlot);
}

void FXAAPass::drawUI()
{
    ImGui::SliderFloat("Reduce Min", &pushConstants.reduceMin, kReduceMinMin, kReduceMinMax, "%.5f",
                       ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Reduce Mul", &pushConstants.reduceMul, kReduceMulMin, kReduceMulMax, "%.4f",
                       ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Span Max", &pushConstants.spanMax, kSpanMaxMin, kSpanMaxMax, "%.2f",
                       ImGuiSliderFlags_AlwaysClamp);
}

PassImageSlot FXAAPass::recordCommand(VkCommandBuffer commandBuffer,
                                      const PassImageSlot &inputSlot,
                                      uint32_t currentFrame, uint32_t imageIndex)
{
    if (!enabled)
        return inputSlot;

    // Nothing to anti-alias (e.g. an upstream pass forwarded an empty slot).
    if (inputSlot.image == VK_NULL_HANDLE || inputSlot.imageView == VK_NULL_HANDLE)
        return inputSlot;

    bool inputChanged = inputSlotChanged(inputSlot);

    // Output follows the input extent (R.8): upstream passes may be rebuilt at a new size.
    VkExtent2D outExtent = ldrImage->getExtent();
    bool resized = inputSlot.extent.width != 0 && inputSlot.extent.height != 0 &&
                   (inputSlot.extent.width != outExtent.width || inputSlot.extent.height != outExtent.height);

    if (inputChanged || resized)
    {
        vkDeviceWaitIdle(device.getDevice());
        if (resized)
        {
            std::cout << "FXAA: input extent changed " << outExtent.width << "x" << outExtent.height
                      << " -> " << inputSlot.extent.width << "x" << inputSlot.extent.height
                      << ", recreating output image" << std::endl;
            createOutputImage(inputSlot.extent);
        }
        writeDescriptors(inputSlot);
    }

    auto extent = ldrImage->getExtent();

    // Transition input -> SHADER_READ_ONLY for compute sampling
    device.imageBarrier(commandBuffer, inputSlot.image,
                        inputSlot.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 1);

    // Pure-write output: discard previous contents (old layout UNDEFINED)
    device.imageBarrier(commandBuffer, ldrImage->getImage(),
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                        0, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 1);

    fxaaPipeline->bindPipeline(commandBuffer);
    fxaaPipeline->bindDescriptorSets(commandBuffer, currentFrame);
    fxaaPipeline->pushConstants(commandBuffer, &pushConstants);
    uint32_t groupsX = (extent.width + 15) / 16;
    uint32_t groupsY = (extent.height + 15) / 16;
    vkCmdDispatch(commandBuffer, groupsX, groupsY, 1);

    return getOutputSlot();
}

PassImageSlot FXAAPass::getOutputSlot() const
{
    if (!ldrImage)
        return initInputSlot;
    return {
        ldrImage->getImage(),
        ldrImage->getImageView(),
        ldrImage->getSampler(),
        VK_FORMAT_R8G8B8A8_UNORM,
        ldrImage->getExtent(),
        VK_IMAGE_LAYOUT_GENERAL,
    };
}
