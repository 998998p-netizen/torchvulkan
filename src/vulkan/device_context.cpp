#include "device_context.h"
#include "shader.h"
#include "autotuner.h"

#include <chrono>
#include <thread>

static constexpr double VRAM_USAGE_LIMIT = 0.95;
// how long releaseCachedBuffers waits for the kernel to finish releasing freed memory (it takes ~50 ms for 10 GB on an
// RX 6900 XT), and how close to the pre-free budget counts as done, since other processes may allocate meanwhile
static constexpr auto RELEASE_WAIT_LIMIT = std::chrono::milliseconds(500);
static constexpr size_t RELEASE_WAIT_SLACK = 64ull << 20;

void DeviceContext::flush()
{
    shader_manager->flush();
}

size_t DeviceContext::driverBudget()
{
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS];
    vmaGetHeapBudgets(allocator, budgets);
    double limit = support_memory_budget ? VRAM_USAGE_LIMIT : 1.0;
    return static_cast<size_t>(budgets[vram_heap_index].budget * limit);
}

size_t DeviceContext::memoryBudget()
{
    size_t budget = driverBudget();
    size_t held = held_budget.load();
    if (budget < held) return held;
    if (held != 0) held_budget.compare_exchange_strong(held, 0); // the driver has caught up with our last free
    return budget;
}

bool DeviceContext::releaseCachedBuffers(size_t size, MemoryUsage usage)
{
    // no cached buffer is in use once pending work has run
    shader_manager->flush();
    vmaSetCurrentFrameIndex(allocator, 0);
    size_t budget = memoryBudget();
    size_t driver = driverBudget();

    bool freed = false;
    while (size > budget || memoryUsage() > budget - size) {
        if (!cache.releaseOldestBuffer(usage)) break; // pool empty
        freed = true;
    }

    if (freed) {
        held_budget.store(std::max(held_budget.load(), driver));
        waitForReleasedMemory(driver, size);
        vmaSetCurrentFrameIndex(allocator, 0);
    }

    return size <= budget && memoryUsage() <= budget - size;
}

// radv lowers its budget as soon as buffers are freed, but raises it again only once the kernel has released their memory,
// a little later. memoryBudget() holds the pre-free value meanwhile, so callers see the memory as free at once; but buffers
// created before the kernel catches up can be placed in system memory (GTT) when VRAM looks full, and they stay there for
// as long as VRAM stays full: a model loaded right after another is unloaded then runs with part of its weights read over
// PCIe. So wait, briefly, until the driver's budget is back to its pre-free value, or the request fits within it.
void DeviceContext::waitForReleasedMemory(size_t pre_free_budget, size_t size)
{
    size_t target = pre_free_budget > RELEASE_WAIT_SLACK ? pre_free_budget - RELEASE_WAIT_SLACK : 0;
    auto deadline = std::chrono::steady_clock::now() + RELEASE_WAIT_LIMIT;
    while (true) {
        vmaSetCurrentFrameIndex(allocator, 0); // refreshes vma's copy of the driver budget
        size_t driver = driverBudget();
        if (driver >= target) return;
        if (size != SIZE_MAX && driver >= size && memoryUsage() <= driver - size) return;
        if (std::chrono::steady_clock::now() >= deadline) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void DeviceContext::releaseTuningBuffers()
{
    // no cached buffer is in use once pending work has run
    shader_manager->flush();
    vmaSetCurrentFrameIndex(allocator, 0);
    size_t driver = driverBudget();
    if (cache.releaseTuningBuffers()) {
        held_budget.store(std::max(held_budget.load(), driver));
        vmaSetCurrentFrameIndex(allocator, 0);
    }
}

namespace {
thread_local int tuning_depth = 0;
}

TuningScratch::TuningScratch(DeviceContext* device) : device_(device) { tuning_depth++; }

TuningScratch::~TuningScratch()
{
    if (--tuning_depth > 0) return;
    try {
        device_->releaseTuningBuffers();
    } catch (...) {
        // a lost device fails the next call anyway; the buffers stay cached until then
    }
}

bool TuningScratch::active() { return tuning_depth > 0; }

size_t DeviceContext::memoryUsage()
{
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS];
    vmaGetHeapBudgets(allocator, budgets);
    return budgets[vram_heap_index].usage;
}

size_t DeviceContext::memoryTotal()
{
    const VkPhysicalDeviceMemoryProperties* props = nullptr;
    vmaGetMemoryProperties(allocator, &props);
    return props->memoryHeaps[vram_heap_index].size;
}

size_t DeviceContext::memoryFree()
{
    vmaSetCurrentFrameIndex(allocator, 0);
    size_t budget = memoryBudget();
    size_t used = memoryUsage();
    return budget > used ? budget - used : 0;
}

namespace {
template <typename T>
void raise_peak(std::atomic<T>& peak, T now)
{
    T old = peak.load();
    while (now > old && !peak.compare_exchange_weak(old, now)) {}
}
}

void DeviceContext::recordAllocation(size_t bytes, size_t requested)
{
    raise_peak(peak_requested_bytes, requested_bytes.fetch_add(requested) + requested);
    total_requested_bytes.fetch_add(requested);
    raise_peak(peak_allocation_count, allocation_count.fetch_add(1) + 1);
    total_allocation_count.fetch_add(1);
    size_t now = allocated_bytes.fetch_add(bytes) + bytes;
    total_allocated_bytes.fetch_add(bytes);
    size_t peak = peak_allocated_bytes.load();
    while (now > peak && !peak_allocated_bytes.compare_exchange_weak(peak, now)) {}
    size_t reserved = reservedBytes();
    size_t peak_reserved = peak_reserved_bytes.load();
    while (reserved > peak_reserved && !peak_reserved_bytes.compare_exchange_weak(peak_reserved, reserved)) {}
}

void DeviceContext::recordFree(size_t bytes, size_t requested)
{
    requested_bytes.fetch_sub(requested);
    total_requested_freed_bytes.fetch_add(requested);
    allocation_count.fetch_sub(1);
    total_free_count.fetch_add(1);
    allocated_bytes.fetch_sub(bytes);
    total_freed_bytes.fetch_add(bytes);
}

void DeviceContext::trackBuffer(VulkanBuffer* buffer)
{
    if (buffer->usage() == MemoryUsage::DEVICE_ONLY && !buffer->imported()) {
        raise_peak(peak_buffer_count, buffer_count.fetch_add(1) + 1);
        total_buffer_count.fetch_add(1);
        total_buffer_bytes.fetch_add(buffer->size());
    }
    std::lock_guard<std::mutex> lock(live_mutex);
    buffer->live_next_ = live_head;
    if (live_head != nullptr) live_head->live_prev_ = buffer;
    live_head = buffer;
}

void DeviceContext::recordBufferFree(VulkanBuffer* buffer)
{
    buffer_count.fetch_sub(1);
    total_buffer_free_count.fetch_add(1);
    total_buffer_freed_bytes.fetch_add(buffer->size());
}

void DeviceContext::untrackBuffer(VulkanBuffer* buffer)
{
    // a spilled buffer leaves the stats when its tensor is freed, as it does reservedBytes(), not when destroyed after the flush
    if (buffer->usage() == MemoryUsage::DEVICE_ONLY && !buffer->imported() && buffer->deviceLocal()) recordBufferFree(buffer);
    std::lock_guard<std::mutex> lock(live_mutex);
    if (buffer->live_prev_ != nullptr) buffer->live_prev_->live_next_ = buffer->live_next_;
    else live_head = buffer->live_next_;
    if (buffer->live_next_ != nullptr) buffer->live_next_->live_prev_ = buffer->live_prev_;
    buffer->live_prev_ = buffer->live_next_ = nullptr;
}

void DeviceContext::destroy()
{
    // finish in-flight work before freeing anything it may still use
    if (device != VK_NULL_HANDLE) device_table.vkDeviceWaitIdle(device);

    delete tuner;
    tuner = nullptr;
    delete shader_manager;
    shader_manager = nullptr;

    cache.clear();

    // buffers still alive here belong to tensors Python never freed
    {
        std::lock_guard<std::mutex> lock(live_mutex);
        for (VulkanBuffer* buffer = live_head; buffer != nullptr;) 
        {
            VulkanBuffer* next = buffer->live_next_;
            buffer->live_prev_ = buffer->live_next_ = nullptr;
            buffer->release();
            buffer = next;
        }
        live_head = nullptr;
    }

    if (commandPool != VK_NULL_HANDLE) device_table.vkDestroyCommandPool(device, commandPool, nullptr);
    commandPool = VK_NULL_HANDLE;
    if (allocator != VK_NULL_HANDLE) vmaDestroyAllocator(allocator);
    allocator = VK_NULL_HANDLE;
    if (device != VK_NULL_HANDLE) device_table.vkDestroyDevice(device, nullptr);
    device = VK_NULL_HANDLE;
}

DeviceContext::~DeviceContext()
{
    destroy();
}
