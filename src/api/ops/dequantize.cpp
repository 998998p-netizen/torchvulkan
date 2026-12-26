#include <torch/extension.h>
#include "vulkan/vulkan_context.h"
#include "api/ops/helpers.h"

namespace {

constexpr uint32_t CODES_PER_WORKGROUP = 1024; // THREADS * CODES in dequantize_hadamard.slang

// A weight stored as int8 codes [N, K] rotated along K, in groups of `group`, by a regular Hadamard matrix
// (dequantize_hadamard.slang), with one scale for all of it or one per row
at::Tensor dequantize_int8_hadamard(const at::Tensor& codes, const at::Tensor& scale, int64_t group, at::ScalarType dtype)
{
    TORCH_CHECK(codes.scalar_type() == at::kChar && codes.dim() == 2, "dequantize_int8_hadamard: expected a 2-D int8 weight, but got ", codes.dim(), "-D ",
        codes.scalar_type());
    const int64_t rows = codes.size(0), columns = codes.size(1);
    TORCH_CHECK(group == 16 || group == 64 || group == 256, "dequantize_int8_hadamard: expected groups of 16, 64 or 256, but got ", group);
    TORCH_CHECK(columns % group == 0, "dequantize_int8_hadamard: ", columns, " columns don't divide into groups of ", group);
    TORCH_CHECK(
        scale.device() == codes.device(), "dequantize_int8_hadamard: expected both tensors on ", codes.device(), ", but the scale is on ", scale.device());
    TORCH_CHECK(at::isFloatingType(scale.scalar_type()) && (scale.numel() == 1 || (scale.numel() == rows && scale.size(0) == rows)),
        "dequantize_int8_hadamard: expected one scale or one per row (", rows, "), but got ", scale.scalar_type(), " ", scale.sizes());

    DeviceContext* device = get_device_context(codes);
    TORCH_CHECK(at::isFloatingType(dtype) && can_dispatch(device, torchvulkan::Kernel::DEQUANTIZE_HADAMARD, at::kChar, dtype),
        "dequantize_int8_hadamard: can't write ", dtype);

    at::Tensor src = codes.contiguous();
    at::Tensor scales = scale.to(at::kFloat).contiguous();
    at::Tensor out = at::empty(codes.sizes(), codes.options().dtype(dtype).memory_format(at::MemoryFormat::Contiguous));
    if (out.numel() == 0) return out;
    TORCH_CHECK(fits_32bit_indexing({src}), "dequantize_int8_hadamard: ", src.numel(), " codes are too many for 32-bit indexing");

    kernels::DequantizeHadamard::Spec spec{
        .GROUP = static_cast<uint32_t>(group),
        .SCALE_PER_ROW = scale.numel() > 1,
    };

    Bindings io;
    kernels::DequantizeHadamard::Push push{
        .codes = io.read(src),
        .scale = io.read(scales),
        .out = io.write(out),
        .numel = static_cast<uint32_t>(src.numel()),
        .columns = static_cast<uint32_t>(columns),
    };
    dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::DEQUANTIZE_HADAMARD, at::kChar, dtype}, device->default_subgroup_size, spec, push, io,
        get_group_count(static_cast<uint64_t>(src.numel()), CODES_PER_WORKGROUP));
    return out;
}

} // namespace

TORCH_LIBRARY(torchvulkan, m) { m.def("dequantize_int8_hadamard(Tensor codes, Tensor scale, int group, ScalarType dtype) -> Tensor"); }

TORCH_LIBRARY_IMPL(torchvulkan, PrivateUse1, m) { m.impl("dequantize_int8_hadamard", &dequantize_int8_hadamard); }
