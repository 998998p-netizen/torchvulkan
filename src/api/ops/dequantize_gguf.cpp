#include <algorithm>
#include <torch/extension.h>
#include "vulkan/vulkan_context.h"
#include "api/ops/helpers.h"

namespace {

constexpr uint32_t CODES_PER_WORKGROUP = 1024; // THREADS * CODES in dequantize_gguf.slang

struct BlockFormat {
    int64_t type; // ggml's number for it
    int64_t values, bytes; // of one block
};

constexpr BlockFormat FORMATS[] = {
    {2, 32, 18}, // Q4_0
    {3, 32, 20}, // Q4_1
    {8, 32, 34}, // Q8_0
    {10, 256, 84}, // Q2_K
    {12, 256, 144}, // Q4_K
    {13, 256, 176}, // Q5_K
    {14, 256, 210}, // Q6_K
};

// A weight as GGUF stores it, uint8 [..., bytes of whole blocks] -> [..., values]
at::Tensor dequantize_gguf(const at::Tensor& blocks, int64_t type, at::ScalarType dtype)
{
    const auto* format = std::find_if(std::begin(FORMATS), std::end(FORMATS), [&](const BlockFormat& f) { return f.type == type; });
    TORCH_CHECK(format != std::end(FORMATS), "dequantize_gguf: GGUF type ", type, " isn't supported (Q4_0, Q4_1, Q8_0, Q2_K, Q4_K, Q5_K and Q6_K are)");
    TORCH_CHECK(blocks.scalar_type() == at::kByte && blocks.dim() > 0 && blocks.size(-1) % format->bytes == 0, "dequantize_gguf: expected uint8 blocks of ",
        format->bytes, " bytes along the last dimension, but got ", blocks.scalar_type(), " ", blocks.sizes());

    DeviceContext* device = get_device_context(blocks);
    TORCH_CHECK(at::isFloatingType(dtype) && can_dispatch(device, torchvulkan::Kernel::DEQUANTIZE_GGUF, dtype), "dequantize_gguf: can't write ", dtype);

    at::DimVector sizes(blocks.sizes());
    sizes.back() = sizes.back() / format->bytes * format->values;
    at::Tensor src = blocks.contiguous();
    at::Tensor out = at::empty(sizes, blocks.options().dtype(dtype).memory_format(at::MemoryFormat::Contiguous));
    if (out.numel() == 0) return out;
    TORCH_CHECK(fits_32bit_indexing({src, out}), "dequantize_gguf: ", out.numel(), " values are too many for 32-bit indexing");

    Bindings io;
    kernels::DequantizeGguf::Push push{
        .blocks = io.read(src),
        .out = io.write(out),
        .numel = static_cast<uint32_t>(out.numel()),
        .block_values = static_cast<uint32_t>(format->values),
        .block_bytes = static_cast<uint32_t>(format->bytes),
    };
    dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::DEQUANTIZE_GGUF, dtype}, device->default_subgroup_size,
        kernels::DequantizeGguf::Spec{.FORMAT = static_cast<uint32_t>(type)}, push, io,
        get_group_count(static_cast<uint64_t>(out.numel()), CODES_PER_WORKGROUP));
    return out;
}

} // namespace

TORCH_LIBRARY_FRAGMENT(torchvulkan, m) { m.def("dequantize_gguf(Tensor blocks, int type, ScalarType dtype) -> Tensor"); }

TORCH_LIBRARY_IMPL(torchvulkan, PrivateUse1, m) { m.impl("dequantize_gguf", &dequantize_gguf); }
