#include "resource.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <stdexcept>
#include <string>

ImageResource::ImageResource(Device &_d, VkFormat _f, VkExtent2D _e, VkImageUsageFlags usage,
                             VkImageAspectFlags _aspectMask, VkBool32 compareEnable, VkCompareOp compareOp,
                             uint32_t _mipLevels)
    : device(_d), format(_f), extent(_e), aspectMask(_aspectMask), mipLevels(_mipLevels)
{
    if (mipLevels == 0)
        throw std::invalid_argument("ImageResource: mipLevels must be at least 1");

    device.createImage(extent.width, extent.height, mipLevels, 1, VK_SAMPLE_COUNT_1_BIT,
                       format, VK_IMAGE_TILING_OPTIMAL, usage,
                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, image, imageMemory);

    imageView = device.createImageView(image, VK_IMAGE_VIEW_TYPE_2D, format, aspectMask, mipLevels);
    sampler = device.createSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, compareEnable, compareOp);

    mipImageViews.assign(mipLevels, VK_NULL_HANDLE);
}

ImageResource::~ImageResource()
{
    for (VkImageView view : mipImageViews)
    {
        if (view != VK_NULL_HANDLE)
            vkDestroyImageView(device.getDevice(), view, nullptr);
    }
    vkDestroySampler(device.getDevice(), sampler, nullptr);
    vkDestroyImageView(device.getDevice(), imageView, nullptr);
    vkDestroyImage(device.getDevice(), image, nullptr);
    vkFreeMemory(device.getDevice(), imageMemory, nullptr);
}

VkImageView ImageResource::getMipImageView(uint32_t level)
{
    if (level >= mipLevels)
        throw std::out_of_range("ImageResource::getMipImageView: level " + std::to_string(level) +
                                " out of range (mipLevels = " + std::to_string(mipLevels) + ")");

    VkImageView &view = mipImageViews[level];
    if (view != VK_NULL_HANDLE)
        return view;

    // Device::createImageView always starts at mip 0, so build the single-level view here.
    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = format;
    viewInfo.subresourceRange.aspectMask = aspectMask;
    viewInfo.subresourceRange.baseMipLevel = level;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;

    if (vkCreateImageView(device.getDevice(), &viewInfo, nullptr, &view) != VK_SUCCESS)
    {
        view = VK_NULL_HANDLE;
        throw std::runtime_error("ImageResource::getMipImageView: failed to create image view!");
    }

    return view;
}

StorageBufferResource::StorageBufferResource(Device &_d, VkDeviceSize _s, VkBufferUsageFlags usage)
    : device(_d), size(_s)
{
    device.createBuffer(size, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, buffer, bufferMemory);
}

StorageBufferResource::~StorageBufferResource()
{
    vkDestroyBuffer(device.getDevice(), buffer, nullptr);
    vkFreeMemory(device.getDevice(), bufferMemory, nullptr);
}

void StorageBufferResource::update(void *data)
{
    update(data, size, 0);
}

void StorageBufferResource::update(const void *data, VkDeviceSize srcSize, VkDeviceSize dstOffset)
{
    VkBuffer stagingBuffer;
    VkDeviceMemory stagingBufferMemory;
    device.createBuffer(srcSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        stagingBuffer, stagingBufferMemory);

    void *dst;
    vkMapMemory(device.getDevice(), stagingBufferMemory, 0, srcSize, 0, &dst);
    memcpy(dst, data, (size_t)srcSize);
    vkUnmapMemory(device.getDevice(), stagingBufferMemory);

    VkCommandBuffer cmd = device.beginSingleTimeCommands();
    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = dstOffset;
    region.size = srcSize;
    vkCmdCopyBuffer(cmd, stagingBuffer, buffer, 1, &region);
    device.endSingleTimeCommands(cmd);

    vkDestroyBuffer(device.getDevice(), stagingBuffer, nullptr);
    vkFreeMemory(device.getDevice(), stagingBufferMemory, nullptr);
}

void StorageBufferResource::download(void *data) const
{
    download(data, size, 0);
}

void StorageBufferResource::download(void *data, VkDeviceSize dstSize, VkDeviceSize srcOffset) const
{
    VkBuffer stagingBuffer;
    VkDeviceMemory stagingBufferMemory;
    device.createBuffer(dstSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        stagingBuffer, stagingBufferMemory);

    VkCommandBuffer cmd = device.beginSingleTimeCommands();
    VkBufferCopy region{};
    region.srcOffset = srcOffset;
    region.dstOffset = 0;
    region.size = dstSize;
    vkCmdCopyBuffer(cmd, buffer, stagingBuffer, 1, &region);
    device.endSingleTimeCommands(cmd);

    void *src;
    vkMapMemory(device.getDevice(), stagingBufferMemory, 0, dstSize, 0, &src);
    memcpy(data, src, (size_t)dstSize);
    vkUnmapMemory(device.getDevice(), stagingBufferMemory);

    vkDestroyBuffer(device.getDevice(), stagingBuffer, nullptr);
    vkFreeMemory(device.getDevice(), stagingBufferMemory, nullptr);
}

UniformBufferResource::UniformBufferResource(Device &_d, VkDeviceSize _s, VkBufferUsageFlags usage)
    : device(_d), size(_s)
{
    device.createBuffer(size, usage, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, buffer, bufferMemory);
    vkMapMemory(device.getDevice(), bufferMemory, 0, size, 0, &mappedMemory);
}

UniformBufferResource::~UniformBufferResource()
{
    vkUnmapMemory(device.getDevice(), bufferMemory);
    vkDestroyBuffer(device.getDevice(), buffer, nullptr);
    vkFreeMemory(device.getDevice(), bufferMemory, nullptr);
}
