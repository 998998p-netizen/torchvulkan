#include <torch/extension.h>
#include <ATen/ops/topk_meta.h>
#include <ATen/ops/sort_meta.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/WrapDimUtils.h>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <tuple>
#include <vector>
#include "vulkan/memory.h"
#include "vulkan/vulkan_context.h"
#include "api/ops/helpers.h"
#include "api/fallback.h"

namespace {

enum class SortMode : uint32_t {
    LOAD = 0,
    STEP = 1
};

std::optional<std::tuple<at::Tensor, at::Tensor>> dispatch_sort_shader(const at::Tensor& lines, bool descending)
{
    DeviceContext* device = get_device_context(lines);
    int64_t L = lines.size(0);
    int64_t n = lines.size(1);
    int64_t padded = 1;
    while (padded < n) padded <<= 1;

    if (!can_dispatch(device, torchvulkan::Kernel::SORT, lines.scalar_type()) || L * padded > std::numeric_limits<int32_t>::max()) return std::nullopt;

    // two copies of the keys and positions: each step reads one and writes the other
    at::Tensor keys[2] = {at::empty({L, padded}, lines.options()), at::empty({L, padded}, lines.options())};
    at::Tensor positions[2] = {at::empty({L, padded}, lines.options().dtype(at::kLong)), at::empty({L, padded}, lines.options().dtype(at::kLong))};
    int current = 0;
    uint32_t workgroupSizeX = get_dtype_workgroup_size(lines.scalar_type(), 1, device);

    auto dispatch = [&](SortMode mode, uint64_t threads, uint32_t block, uint32_t distance) {
        int next = mode == SortMode::LOAD ? current : 1 - current;

        kernels::Sort::Spec spec{
            .MODE = mode,
            .DESCENDING = descending,
            .WG_x = workgroupSizeX,
        };

        bool load = mode == SortMode::LOAD;
        const at::Tensor none;
        Bindings io;
        kernels::Sort::Push push{
            .keys_in = io.read(load ? none : keys[current]),
            .positions_in = io.read(load ? none : positions[current]),
            .keys_out = io.write(keys[next]),
            .positions_out = io.write(positions[next]),
            .input = io.read(load ? lines : none),
            .threads = threads,
            .n = static_cast<uint32_t>(n),
            .padded = static_cast<uint32_t>(padded),
            .block = block,
            .distance = distance,
        };

        dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::SORT, lines.scalar_type()}, device->default_subgroup_size, spec, push, io,
            get_group_count(threads, workgroupSizeX), 1, 1);
        current = next;
    };

    dispatch(SortMode::LOAD, static_cast<uint64_t>(L * padded), 0, 0);
    for (int64_t block = 2; block <= padded; block <<= 1) {
        for (int64_t distance = block >> 1; distance > 0; distance >>= 1) {
            dispatch(SortMode::STEP, static_cast<uint64_t>(L * padded / 2), static_cast<uint32_t>(block), static_cast<uint32_t>(distance));
        }
    }

    return std::make_tuple(keys[current].narrow(1, 0, n), positions[current].narrow(1, 0, n));
}

enum class RadixMode : uint32_t {
    REDUCE = 0,
    REDUCE_TOP = 1,
    LOAD = 2,
    COUNT = 3,
    SCAN = 4,
    SCATTER = 5,
    FINISH = 6
};

// radix_sort.slang's tile: 256 threads x 16 keys, 4 bits a pass
constexpr int64_t RADIX_TILE = 4096;
constexpr int64_t RADIX_BITS = 4;
constexpr int64_t RADIX_BINS = 16;
// below these the bitonic sort's few short steps win (lab/sort_bench.py, RX 6900 XT): it ties at 2^14 values and
// at lines of 128-512, and is 2.5-8x faster on many lines of 64 or fewer
constexpr int64_t RADIX_MIN_VALUES = int64_t(1) << 15;
constexpr int64_t RADIX_MIN_LINE = 1024;

// how radix_sort.slang reads a dtype: 0 signed integer, 1 unsigned integer, 2 floating point
std::optional<uint32_t> radix_kind(at::ScalarType dtype)
{
    switch (dtype) {
        case at::kLong:
        case at::kInt:
        case at::kShort:
        case at::kChar: return 0u;
        case at::kByte:
        case at::kBool:
        case at::kUInt16:
        case at::kUInt32:
        case at::kUInt64: return 1u;
        case at::kDouble:
        case at::kFloat:
        case at::kHalf:
        case at::kBFloat16: return 2u;
        default: return std::nullopt;
    }
}

int bit_width(uint64_t v)
{
    int bits = 0;
    while (v != 0) {
        bits++;
        v >>= 1;
    }
    return bits;
}

// lab only: TORCHVULKAN_SORT=bitonic or radix picks the path whatever the size
const char* forced_sort()
{
    const char* forced = std::getenv("TORCHVULKAN_SORT");
    return forced ? forced : "";
}

// A stable LSD radix sort (radix_sort.slang): about 3 dispatches per 4 key bits, where the bitonic sort takes one per
// compare step, log2(n)^2 / 2 of them, each reading and writing every key. nullopt where it doesn't apply
std::optional<std::tuple<at::Tensor, at::Tensor>> dispatch_radix_sort(const at::Tensor& lines, bool descending)
{
    DeviceContext* device = get_device_context(lines);
    at::ScalarType dtype = lines.scalar_type();
    int64_t L = lines.size(0);
    int64_t n = lines.size(1);
    int64_t total = L * n;
    std::optional<uint32_t> kind = radix_kind(dtype);
    bool forced_radix = std::strcmp(forced_sort(), "radix") == 0;
    if (!kind || std::strcmp(forced_sort(), "bitonic") == 0 || total > std::numeric_limits<int32_t>::max()) return std::nullopt;
    if ((total < RADIX_MIN_VALUES || n < RADIX_MIN_LINE) && !forced_radix) return std::nullopt;
    // the dtype-free passes run on the int32 variant
    if (!can_dispatch(device, torchvulkan::Kernel::RADIX_SORT, dtype) || !can_dispatch(device, torchvulkan::Kernel::RADIX_SORT, at::kInt)) {
        return std::nullopt;
    }

    int64_t tiles = (total + RADIX_TILE - 1) / RADIX_TILE;
    uint32_t grid_x = static_cast<uint32_t>(std::min<int64_t>(tiles, 65535));
    uint32_t grid_y = static_cast<uint32_t>((tiles + grid_x - 1) / grid_x);
    at::TensorOptions options = lines.options();

    struct Buffers {
        at::Tensor keys_in, payload_in, keys_out, payload_out, counts, range, values, indices;
    };
    auto dispatch = [&](RadixMode mode, bool typed, bool key64, uint32_t shift, const Buffers& b, bool one_group) {
        kernels::RadixSort::Spec spec{
            .MODE = mode,
            .KIND = typed ? *kind : 0u,
            .KEY64 = key64,
            .DESCENDING = typed && descending,
        };

        const at::Tensor none;
        bool reads_lines = mode == RadixMode::REDUCE || mode == RadixMode::LOAD || mode == RadixMode::FINISH;
        bool writes_counts = mode == RadixMode::REDUCE || mode == RadixMode::COUNT || mode == RadixMode::SCAN;
        Bindings io;
        kernels::RadixSort::Push push{
            .input = io.read(reads_lines ? lines : none),
            .keys_in = io.read(b.keys_in),
            .payload_in = io.read(b.payload_in),
            .keys_out = io.write(b.keys_out),
            .payload_out = io.write(b.payload_out),
            .counts = writes_counts ? io.write(b.counts) : io.read(b.counts),
            .range = mode == RadixMode::REDUCE_TOP ? io.write(b.range) : io.read(b.range),
            .values = io.write(b.values),
            .indices = io.write(b.indices),
            .total = static_cast<uint32_t>(total),
            .n = static_cast<uint32_t>(n),
            .tiles = static_cast<uint32_t>(tiles),
            .shift = shift,
            .grid_x = grid_x,
        };
        dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::RADIX_SORT, typed ? dtype : at::kInt}, device->default_subgroup_size, spec, push, io,
            one_group ? 1 : grid_x, one_group ? 1 : grid_y, 1);
    };

    // the keys' range, on the host: it sets the number of passes
    at::Tensor partial = at::empty({tiles, 2}, options.dtype(at::kLong));
    at::Tensor range = at::empty({2}, options.dtype(at::kLong));
    dispatch(RadixMode::REDUCE, true, false, 0, Buffers{.counts = partial}, false);
    dispatch(RadixMode::REDUCE_TOP, false, false, 0, Buffers{.counts = partial, .range = range}, true);
    at::Tensor host_range = range.cpu();
    uint64_t lo = static_cast<uint64_t>(host_range[0].item<int64_t>());
    uint64_t hi = static_cast<uint64_t>(host_range[1].item<int64_t>());
    int key_bits = bit_width(hi - lo);
    int line_bits = L > 1 ? bit_width(static_cast<uint64_t>(L - 1)) : 0;
    if (key_bits + line_bits > 64) return std::nullopt;
    bool key64 = key_bits + line_bits > 32;
    int64_t passes = (key_bits + line_bits + RADIX_BITS - 1) / RADIX_BITS;

    at::ScalarType key_dtype = key64 ? at::kLong : at::kInt;
    at::Tensor keys[2] = {at::empty({total}, options.dtype(key_dtype)), passes > 1 ? at::empty({total}, options.dtype(key_dtype)) : at::Tensor()};
    at::Tensor payload[2] = {at::empty({total}, options.dtype(at::kInt)), passes > 0 ? at::empty({total}, options.dtype(at::kInt)) : at::Tensor()};
    at::Tensor counts = at::empty({RADIX_BINS * tiles}, options.dtype(at::kInt));
    dispatch(RadixMode::LOAD, true, key64, static_cast<uint32_t>(key_bits), Buffers{.keys_out = keys[0], .payload_out = payload[0], .range = range}, false);

    int current = 0;
    for (int64_t pass = 0; pass < passes; pass++) {
        uint32_t shift = static_cast<uint32_t>(pass * RADIX_BITS);
        bool last = pass == passes - 1;
        int next = 1 - current;
        dispatch(RadixMode::COUNT, false, key64, shift, Buffers{.keys_in = keys[current], .counts = counts}, false);
        dispatch(RadixMode::SCAN, false, key64, shift, Buffers{.counts = counts}, true);
        // the last pass writes only positions: nothing reads its keys
        Buffers b{.keys_in = keys[current],
            .payload_in = payload[current],
            .keys_out = last ? at::Tensor() : keys[next],
            .payload_out = payload[next],
            .counts = counts};
        dispatch(RadixMode::SCATTER, false, key64, shift, b, false);
        current = next;
    }

    // an emulated dtype's store rounds NaNs to the canonical one, so its values come from the byte-copying gather
    bool emulated = device->dtype_mode[static_cast<size_t>(dtype)] != torchvulkan::DtypeMode::NATIVE;
    at::Tensor values = emulated ? at::Tensor() : at::empty({L, n}, options);
    at::Tensor indices = at::empty({L, n}, options.dtype(at::kLong));
    dispatch(RadixMode::FINISH, true, key64, 0, Buffers{.payload_in = payload[current], .values = values, .indices = indices}, false);
    if (emulated) values = at::gather(lines, 1, indices);
    return std::make_tuple(values, indices);
}

void check_selectable(const at::Tensor& self, const char* name)
{
    at::ScalarType dtype = self.scalar_type();
    TORCH_CHECK_NOT_IMPLEMENTED(dtype != at::kBool && !at::isComplexType(dtype), "\"", name, "\" not implemented for '", dtype, "'");
}

std::tuple<at::Tensor, at::Tensor> sort_along(const at::Tensor& self, int64_t dim, bool descending)
{
    if (self.dim() == 0) return std::make_tuple(self.clone(), at::zeros({}, self.options().dtype(at::kLong)));

    dim = c10::maybe_wrap_dim(dim, self.dim());
    int64_t n = self.size(dim);
    if (self.numel() == 0 || n == 1) {
        return std::make_tuple(self.clone(), at::zeros(self.sizes(), self.options().dtype(at::kLong)));
    }

    at::Tensor moved = self.movedim(dim, -1).contiguous();
    at::Tensor lines = moved.view({-1, n});

    auto sorted = dispatch_radix_sort(lines, descending);
    if (!sorted.has_value()) sorted = dispatch_sort_shader(lines, descending);
    if (!sorted.has_value()) {
        TORCHVULKAN_FALLBACK("A ", self.scalar_type(), " sort of this size can't run on the Vulkan device. Falling back to CPU.");
        auto [values, indices] = at::sort(self.cpu(), /*stable=*/true, dim, descending);
        return std::make_tuple(values.to(self.device()), indices.to(self.device()));
    }

    auto [values, indices] = *sorted;
    return std::make_tuple(values.reshape(moved.sizes()).movedim(-1, dim), indices.reshape(moved.sizes()).movedim(-1, dim));
}

std::tuple<at::Tensor&, at::Tensor&> sort_stable_out_vulkan(
    const at::Tensor& self,
    std::optional<bool> /* stable */,
    int64_t dim,
    bool descending,
    at::Tensor& values,
    at::Tensor& indices)
{
    auto [sorted_values, sorted_indices] = sort_along(normalize_bool(self), dim, descending);
    values.copy_(sorted_values);
    indices.copy_(sorted_indices);
    return std::forward_as_tuple(values, indices);
}

std::tuple<at::Tensor&, at::Tensor&> topk_out_vulkan(
    const at::Tensor& self,
    c10::SymInt k_,
    int64_t dim,
    bool largest,
    bool /* sorted */,
    at::Tensor& values,
    at::Tensor& indices)
{
    int64_t k = k_.guard_int(__FILE__, __LINE__);
    int64_t d = c10::maybe_wrap_dim(dim, self.dim(), /*wrap_scalar=*/true);

    auto [sorted_values, sorted_indices] = sort_along(self, d, /*descending=*/largest);
    if (self.dim() > 0) {
        sorted_values = sorted_values.narrow(d, 0, k);
        sorted_indices = sorted_indices.narrow(d, 0, k);
    }
    values.copy_(sorted_values);
    indices.copy_(sorted_indices);
    return std::forward_as_tuple(values, indices);
}

std::tuple<at::Tensor, at::Tensor> select_sorted(const at::Tensor& sorted, const at::Tensor& order, int64_t dim, const at::Tensor& position, bool keepdim)
{
    at::Tensor values = at::gather(sorted, dim, position);
    at::Tensor indices = at::gather(order, dim, position);
    if (!keepdim) {
        values = values.squeeze(dim);
        indices = indices.squeeze(dim);
    }
    return std::make_tuple(values, indices);
}

at::Tensor nan_count(const at::Tensor& self, int64_t dim)
{
    if (!at::isFloatingType(self.scalar_type())) return at::zeros({}, self.options().dtype(at::kLong));
    return at::sum(at::isnan(self), {dim}, /*keepdim=*/true, at::kLong);
}

// the stable sort orders ties by position and NaNs last, which is the element the CPU's selection returns
std::tuple<at::Tensor, at::Tensor> median_along(const at::Tensor& self, int64_t dim, bool keepdim, bool ignore_nan, const char* name)
{
    check_selectable(self, name);
    if (self.dim() == 0) return std::make_tuple(self.clone(), at::zeros({}, self.options().dtype(at::kLong)));
    int64_t d = c10::maybe_wrap_dim(dim, self.dim());
    int64_t n = self.size(d);
    TORCH_CHECK_INDEX(n > 0, name, "(): Expected reduction dim ", d, " to have non-zero size.");

    auto [sorted, order] = sort_along(self, d, /*descending=*/false);
    at::Tensor nans = nan_count(self, d);
    std::vector<int64_t> kept_shape(self.sizes().begin(), self.sizes().end());
    kept_shape[d] = 1;

    at::Tensor position;
    if (ignore_nan) {
        at::Tensor valid = at::rsub(nans, n);
        position = at::clamp_min(at::floor_divide(at::sub(valid, 1), 2), 0);
    } else {
        position = at::where(at::gt(nans, 0), at::rsub(nans, n), at::full_like(nans, (n - 1) / 2));
    }
    return select_sorted(sorted, order, d, position.expand(kept_shape).contiguous(), keepdim);
}

std::tuple<at::Tensor&, at::Tensor&> median_dim_values_vulkan(const at::Tensor& self, int64_t dim, bool keepdim, at::Tensor& values, at::Tensor& indices)
{
    return fill_outs(median_along(self, dim, keepdim, /*ignore_nan=*/false, "median"), values, indices);
}

std::tuple<at::Tensor&, at::Tensor&> nanmedian_dim_values_vulkan(const at::Tensor& self, int64_t dim, bool keepdim, at::Tensor& values, at::Tensor& indices)
{
    return fill_outs(median_along(self, dim, keepdim, /*ignore_nan=*/true, "nanmedian"), values, indices);
}

at::Tensor median_all(const at::Tensor& self, bool ignore_nan, const char* name)
{
    if (self.numel() == 0) {
        TORCH_CHECK(at::isFloatingType(self.scalar_type()), name, "() is not implemented for empty integer tensors");
        return at::full({}, std::numeric_limits<double>::quiet_NaN(), self.options());
    }
    return std::get<0>(median_along(self.reshape({-1}), 0, /*keepdim=*/false, ignore_nan, name));
}

at::Tensor median_vulkan(const at::Tensor& self)
{
    return median_all(self, /*ignore_nan=*/false, "median");
}

at::Tensor nanmedian_vulkan(const at::Tensor& self)
{
    return median_all(self, /*ignore_nan=*/true, "nanmedian");
}

std::tuple<at::Tensor&, at::Tensor&> kthvalue_values_vulkan(const at::Tensor& self, int64_t k, int64_t dim, bool keepdim, at::Tensor& values, at::Tensor& indices)
{
    int64_t d = c10::maybe_wrap_dim(dim, self.dim(), /*wrap_scalar=*/true);
    int64_t n = self.dim() == 0 ? 1 : self.size(d);
    TORCH_CHECK_INDEX(self.dim() == 0 || n > 0, "kthvalue(): Expected reduction dim ", d, " to have non-zero size.");
    TORCH_CHECK(k >= 1 && k <= n, "kthvalue(): selected number k out of range for dimension ", d);
    at::assert_no_overlap(self, values);
    check_selectable(self, "kthvalue");
    if (self.dim() == 0) return fill_outs(std::make_tuple(self.clone(), at::zeros({}, self.options().dtype(at::kLong))), values, indices);

    auto [sorted, order] = sort_along(self, d, /*descending=*/false);
    std::vector<int64_t> kept_shape(self.sizes().begin(), self.sizes().end());
    kept_shape[d] = 1;
    at::Tensor position = at::full(kept_shape, k - 1, self.options().dtype(at::kLong));
    return fill_outs(select_sorted(sorted, order, d, position, keepdim), values, indices);
}

// the most frequent value, the smallest on a tie, at the index of its last occurrence
std::tuple<at::Tensor, at::Tensor> mode_vulkan(const at::Tensor& self_, int64_t dim, bool keepdim)
{
    at::Tensor self = normalize_bool(self_);
    if (self.dim() == 0) return std::make_tuple(self.clone(), at::zeros({}, self.options().dtype(at::kLong)));
    int64_t d = c10::maybe_wrap_dim(dim, self.dim());
    int64_t n = self.size(d);
    TORCH_CHECK_INDEX(n > 0, "mode(): Expected reduction dim ", d, " to have non-zero size.");

    auto [sorted, order] = sort_along(self, d, /*descending=*/false);
    at::Tensor s = sorted.movedim(d, -1).contiguous();
    at::Tensor o = order.movedim(d, -1).contiguous();

    at::Tensor first = at::ones(s.sizes().vec(), s.options().dtype(at::kBool)).narrow(-1, 0, 1);
    at::Tensor starts = n == 1 ? first : at::cat({first, at::ne(s.narrow(-1, 1, n - 1), s.narrow(-1, 0, n - 1))}, -1);
    at::Tensor last = first.clone();
    at::Tensor ends = n == 1 ? last : at::cat({starts.narrow(-1, 1, n - 1), last}, -1);

    std::vector<int64_t> position_shape(s.dim(), 1);
    position_shape.back() = n;
    at::Tensor positions = at::arange(n, s.options().dtype(at::kLong)).view(position_shape).expand(s.sizes());
    at::Tensor run_start = std::get<0>(at::cummax(at::where(starts, positions, at::zeros_like(positions)), -1));
    at::Tensor run_length = at::where(ends, at::add(at::sub(positions, run_start), 1), at::zeros_like(positions));

    at::Tensor best = at::argmax(run_length, -1, /*keepdim=*/true);
    at::Tensor values = at::gather(s, -1, best).squeeze(-1);
    at::Tensor indices = at::gather(o, -1, best).squeeze(-1);
    if (keepdim) {
        values = values.unsqueeze(d);
        indices = indices.unsqueeze(d);
    }
    return std::make_tuple(values, indices);
}

// torch's mode.values takes only CPU, CUDA and XPU tensors
std::tuple<at::Tensor&, at::Tensor&> mode_out_vulkan(const at::Tensor& self, int64_t dim, bool keepdim, at::Tensor& values, at::Tensor& indices)
{
    TORCH_CHECK(values.device() == self.device(), "expected device '", self.device(), "' but got '", values.device(), "' for values output");
    TORCH_CHECK(indices.device() == self.device(), "expected device '", self.device(), "' but got '", indices.device(), "' for indices output");
    TORCH_CHECK(values.scalar_type() == self.scalar_type(), "expected scalar type '", self.scalar_type(), "' but got '", values.scalar_type(),
        "' for values output");
    TORCH_CHECK(indices.scalar_type() == at::kLong, "expected scalar type 'Long' but got '", indices.scalar_type(), "' for indices output");
    return fill_outs(mode_vulkan(self, dim, keepdim), values, indices);
}

} // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("sort.values_stable", &StructuredKernel<&sort_stable_out_vulkan, at::meta::structured_sort_stable>::out);
    m.impl("topk.values", &StructuredKernel<&topk_out_vulkan, at::meta::structured_topk>::out);
    m.impl("median", &median_vulkan);
    m.impl("median.dim_values", &median_dim_values_vulkan);
    m.impl("nanmedian", &nanmedian_vulkan);
    m.impl("nanmedian.dim_values", &nanmedian_dim_values_vulkan);
    m.impl("kthvalue.values", &kthvalue_values_vulkan);
    m.impl("mode.values", &mode_out_vulkan);
    m.impl("mode", &mode_vulkan);
}
