#pragma once

#include "device.h"

#include <vector>

class ImageResource
{
private:
    Device &device;
    VkFormat format;
    VkExtent2D extent;
    VkImageAspectFlags aspectMask;
    uint32_t mipLevels;

    VkImage image;
    VkDeviceMemory imageMemory;
    VkImageView imageView; // covers all mip levels
    VkSampler sampler;

    // Lazily created single-level views (baseMipLevel = i, levelCount = 1).
    // Entries stay VK_NULL_HANDLE until requested via getMipImageView(i).
    std::vector<VkImageView> mipImageViews;

public:
    ImageResource(Device &_d, VkFormat _f, VkExtent2D _e, VkImageUsageFlags usage,
                  VkImageAspectFlags _aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                  VkBool32 compareEnable = VK_FALSE, VkCompareOp compareOp = VK_COMPARE_OP_NEVER,
                  uint32_t _mipLevels = 1);
    ~ImageResource();

    ImageResource(const ImageResource &) = delete;
    ImageResource &operator=(const ImageResource &) = delete;

    VkExtent2D getExtent() const { return extent; }
    VkFormat getFormat() const { return format; }
    uint32_t getMipLevels() const { return mipLevels; }
    VkImage getImage() const { return image; }
    VkImageView getImageView() const { return imageView; }
    VkSampler getSampler() const { return sampler; }

    // Returns a view of mip `level` only. Created on first use and owned by this resource.
    VkImageView getMipImageView(uint32_t level);
};

class StorageBufferResource
{
private:
    Device &device;
    VkDeviceSize size;
    VkBuffer buffer;
    VkDeviceMemory bufferMemory;

public:
    StorageBufferResource(Device &_d, VkDeviceSize _s, VkBufferUsageFlags usage);
    ~StorageBufferResource();

    StorageBufferResource(const StorageBufferResource &) = delete;
    StorageBufferResource &operator=(const StorageBufferResource &) = delete;

    void update(void *data);
    void update(const void *data, VkDeviceSize srcSize, VkDeviceSize dstOffset = 0);
    void download(void *data) const;
    void download(void *data, VkDeviceSize dstSize, VkDeviceSize srcOffset = 0) const;
    VkDeviceSize getSize() const { return size; }
    VkBuffer getBuffer() const { return buffer; }
};

class UniformBufferResource
{
private:
    Device &device;
    VkDeviceSize size;
    VkBuffer buffer;
    VkDeviceMemory bufferMemory;
    void *mappedMemory;

public:
    UniformBufferResource(Device &_d, VkDeviceSize _s, VkBufferUsageFlags usage);
    ~UniformBufferResource();

    UniformBufferResource(const UniformBufferResource &) = delete;
    UniformBufferResource &operator=(const UniformBufferResource &) = delete;

    void update(void *data) { memcpy(mappedMemory, data, (size_t)size); }
    VkBuffer getBuffer() const { return buffer; }
};
