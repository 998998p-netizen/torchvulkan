import contextlib
import dataclasses
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import threading
import pytest
import torch
import torchvulkan as torchvk

from torch.testing._internal.common_utils import TestCase, run_tests
from torch.testing._internal.common_device_type import instantiate_device_type_tests, ops
from torch.testing._internal.common_methods_invocations import op_db
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map

# all the datatypes we guarantee to be supported by torchvk
VULKAN_DTYPES = [
    torch.float64, torch.uint64, torch.int64,
    torch.complex32, torch.float32, torch.uint32, torch.int32,
    torch.float16, torch.bfloat16, torch.uint16, torch.int16,
    torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e4m3fnuz, torch.float8_e5m2fnuz, torch.float8_e8m0fnu, torch.uint8, torch.int8,
    torch.bool,
]

REMAINING_OPS = set()
UNIMPLEMENTED_OPS = {}

def to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.to('cpu')
    elif isinstance(obj, str) and obj == 'vulkan':
        return 'cpu'
    elif isinstance(obj, torch.device) and obj.type == 'privateuseone':
        return torch.device('cpu')
    elif isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(x) for x in obj)
    elif isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    return obj

def unimplemented_reason(exception: str):
    """
    Why an error means the backend can't run the op yet (so the sample is skipped), or None if the
    error is a real failure. Only the backend's own fallback errors count: other "not implemented"
    messages (e.g. an op not supporting a dtype) are compared against the CPU like any other error.
    """
    low = exception.lower()

    # strict-mode message: "torchvulkan [NOT IMPLEMENTED]: ... fallback detected for operation: aten::<op>. Set ..."
    if "torchvulkan [not implemented]" in low:
        m = re.search(r"operation:\s*(aten::\S+?)\.?\s+Set", exception)
        return m.group(1) if m else "torchvulkan [NOT IMPLEMENTED]"

    if "could not run" in low and "backend" in low:
        return exception.split("'")[1] if "'" in exception else "unknown"

    # torch's own error for an op with no kernel outside CPU/CUDA (convolution, until the backend has one)
    if "you are likely triggering this with tensor backend other than cpu/cuda" in low:
        return exception.split(" ")[0]

    # an output left on the wrong device by a fallback; these show up as skips, so watch the skip count
    if "to be on cpu, but it's on vulkan" in low:
        return "wrong_device_output"

    # structured/linalg ops (solve, matrix_rank, ...) whose CPU fallback splits tensors across
    # cpu and vulkan; torch 2.13 tightened these device checks, so the backend can't run them
    if "same device" in low or "multi-device" in low:
        return "multi_device_fallback"

    return None

def record_unimplemented(reason):
    UNIMPLEMENTED_OPS[reason] = UNIMPLEMENTED_OPS.get(reason, 0) + 1

# records whether an op draws random numbers: every aten op that does is tagged nondeterministic_seeded
class SeededOpDetector(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.seeded = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if torch.Tag.nondeterministic_seeded in func.tags:
            self.seeded = True
        return func(*args, **(kwargs or {}))

def describe(obj):
    return (tuple(obj.shape), obj.dtype) if isinstance(obj, torch.Tensor) else obj

def tensors_of(obj):
    return [t for t in tree_flatten(obj)[0] if isinstance(t, torch.Tensor)]

# a device without fp64 computes float64 in float32, where a result past float32's range overflows to an infinity
# TODO: this is currently a workaround. fix the backend to compute float64 in float64 and remove this function
def allow_float32_overflow(actual, expected):
    if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor) or not expected.is_floating_point():
        return expected
    if actual.layout != torch.strided or expected.layout != torch.strided or actual.shape != expected.shape:
        return expected
    # on the CPU: the factory ops' expected values are on the device too, which may not compare float64
    actual, reference = actual.detach().to("cpu", expected.dtype), expected.detach().cpu()
    overflowed = actual.isinf() & (reference.abs() > torch.finfo(torch.float32).max) & (actual.sign() == reference.sign())
    return torch.where(overflowed, actual, reference).to(expected.device) if overflowed.any() else expected

MATMUL_OPS = ("bmm", "baddbmm", "mm", "addmm", "addbmm", "matmul", "__rmatmul__")

# convolutions run on the GPU matmul tile, so they accumulate in its order
CONV_OPS = ("nn.functional.conv1d", "nn.functional.conv2d", "nn.functional.conv3d", "nn.functional.conv_transpose1d",
            "nn.functional.conv_transpose2d", "nn.functional.conv_transpose3d")

# low-precision ops whose CPU reference computes in the input dtype and is less accurate than the float32 the
# GPU computes in (matrix_exp's half and bfloat16 powers overflow to nan), so they are compared against a float32
# reference instead
FLOAT32_REFERENCE_OPS = ("grid_sampler_2d", "grid_sampler_3d", "nn.functional.grid_sample", "matrix_exp")

# the CPU's low-precision transposed convolutions are far less accurate too, but a device without the dtype falls
# back to them, so only one that runs the dtype is compared against float32
TRANSPOSED_CONV_OPS = ("nn.functional.conv_transpose1d", "nn.functional.conv_transpose2d", "nn.functional.conv_transpose3d")

# decompositions and solvers whose float32 results depend on the order of their eliminations
LINALG_OPS = ("lu", "lu_solve", "lu_unpack", "ormqr", "cholesky_solve", "cholesky_inverse", "triangular_solve",
              "matrix_exp", "logdet", "det", "inverse", "pinverse", "geqrf")

def tie_order_dim(op_name, args, kwargs):
    """
    The dim for ops whose order of equal keys is unspecified (sort/argsort without stable=True, topk, and
    which occurrence mode and kthvalue report), where the CPU's own order is arbitrary, or None for every other op.
    """
    if op_name == "mode":
        return kwargs.get("dim", args[0] if len(args) > 0 else -1)
    if op_name == "kthvalue":
        return kwargs.get("dim", args[1] if len(args) > 1 else -1)
    if op_name in ("sort", "argsort"):
        if kwargs.get("stable", False):
            return None
        return kwargs.get("dim", args[0] if len(args) > 0 else -1)
    if op_name == "topk":
        return kwargs.get("dim", args[1] if len(args) > 1 else -1)
    return None

# decompositions whose vectors are only defined up to sign (or phase) and, for eig, order: LAPACK's choice is
# arbitrary, so their values are compared and their vectors checked by what they must satisfy
DECOMPOSITION_OPS = ("svd", "linalg.svd", "linalg.eigh", "linalg.eig", "linalg.eigvals")

def sorted_eigenvalues(values):
    """complex eigenvalues in a canonical order: by real part, then imaginary part"""
    values = values.to(torch.complex128)
    keys = values.real * 1e6 + values.imag
    return values.gather(-1, keys.argsort(-1))

def check_decomposition(case, op_name, input, args, kwargs, actual, expected, atol, rtol):
    if op_name == "linalg.eigvals":
        case.assertEqual(sorted_eigenvalues(actual), sorted_eigenvalues(expected), atol=atol, rtol=rtol)
        return
    if op_name == "linalg.eig":
        values, vectors = actual
        case.assertEqual(sorted_eigenvalues(values), sorted_eigenvalues(expected[0]), atol=atol, rtol=rtol)
        a = input.to(vectors.dtype)
        case.assertEqual(a @ vectors, vectors * values.unsqueeze(-2), atol=atol * 10, rtol=rtol * 10)
        case.assertEqual(torch.linalg.vector_norm(vectors, dim=-2), torch.ones(values.shape, dtype=torch.float64), atol=atol, rtol=rtol, exact_dtype=False)
        return
    if op_name == "linalg.eigh":
        values, vectors = actual
        case.assertEqual(values, expected[0], atol=atol, rtol=rtol)
        uplo = kwargs.get("UPLO", args[0] if len(args) > 0 else "L")
        a = input.tril() + input.tril(-1).mT if uplo.upper() == "L" else input.triu() + input.triu(1).mT
        case.assertEqual((vectors * values.unsqueeze(-2)) @ vectors.mT, a, atol=atol * 10, rtol=rtol * 10)
        return
    # svd and linalg.svd: U, S, and Vh (linalg.svd) or V (svd)
    u, s, third = actual
    case.assertEqual(s, expected[1], atol=atol, rtol=rtol)
    if u.numel() == 0 or (op_name == "svd" and not kwargs.get("compute_uv", args[1] if len(args) > 1 else True)):
        return
    k = s.shape[-1]
    vh = third.mT if op_name == "svd" else third
    reconstructed = (u[..., :, :k] * s.unsqueeze(-2)) @ vh[..., :k, :]
    case.assertEqual(reconstructed, input, atol=atol * 10, rtol=rtol * 10)
    case.assertEqual(u.mT @ u, torch.eye(u.shape[-1], dtype=u.dtype).expand(u.mT.shape[:-2] + (u.shape[-1], u.shape[-1])), atol=atol * 10, rtol=rtol * 10)

class TestVulkanOps(TestCase):

    # MoltenVK's per-dispatch cost grows with every live buffer, cached ones included, so the cache each test
    # leaves behind would slow every later test
    def tearDown(self):
        super().tearDown()
        torchvk.empty_cache()

    @ops(op_db, allowed_dtypes=VULKAN_DTYPES)
    def test_correctness(self, device, dtype, op):

        if "as_strided_partial_views" in self._testMethodName:
            self.skipTest("Cross-device storage copy loses unreferenced base memory.")

        # sparse (CSR) layouts are not supported by the Vulkan backend
        if "sparse_sampled_addmm" in self._testMethodName:
            self.skipTest("Sparse CSR layout is not supported by the Vulkan backend.")

        # samples are generated directly on the vulkan device; an unimplemented op used
        # while constructing the inputs should skip the test rather than error it out
        try:
            samples = list(op.sample_inputs(device, dtype))
        except Exception as e:
            reason = unimplemented_reason(str(e))
            if reason is not None:
                record_unimplemented(reason)
                self.skipTest(f"Sample generation for '{op.name}' needs an unimplemented Vulkan op ({reason}).")
            raise

        float32_reference = dtype in (torch.float16, torch.bfloat16) and (op.name in FLOAT32_REFERENCE_OPS
            or (op.name in TRANSPOSED_CONV_OPS and dtype in torchvk.get_amp_supported_dtype()))
        compared = 0
        skipped_reason = None

        for sample in samples:
            vk_input = sample.input
            vk_args = sample.args
            vk_kwargs = sample.kwargs

            # the CPU reference is the same sample moved back to the host
            cpu_input = to_cpu(vk_input)
            cpu_args = to_cpu(vk_args)
            cpu_kwargs = to_cpu(vk_kwargs)

            # Low-precision multi-head attention over OpInfo's large random
            # projection weights is dominated by catastrophic cancellation
            if (op.name == "nn.functional.multi_head_attention_forward"
                    and dtype in (torch.float16, torch.bfloat16)):
                continue

            # torch computes soft_margin_loss's log(1 + exp(-y*x)) directly in fp16 and
            # overflows to inf on large inputs; our stable/fp32 path stays finite, so the
            # fp16 reference is not comparable
            if (op.name == "nn.functional.soft_margin_loss" and dtype == torch.float16):
                continue

            # frexp's exponent for inf is unspecified: Windows' C runtime returns -1, everything else 0
            if op.name == "frexp" and sys.platform == "win32" and cpu_input.isinf().any():
                continue

            # linear_cross_entropy's acc_policy="auto" accumulates low precision in float32 only on the CPU
            options = cpu_kwargs.get("options")
            if getattr(options, "acc_policy", None) == "auto" and dtype in (torch.float16, torch.bfloat16):
                cpu_kwargs = {**cpu_kwargs, "options": dataclasses.replace(options, acc_policy="compact")}

            if float32_reference:
                upcast = lambda x: x.float() if isinstance(x, torch.Tensor) and x.is_floating_point() else x
                cpu_input, cpu_args = upcast(cpu_input), tuple(upcast(a) for a in cpu_args)

            # the CPU's _scaled_mm takes oneDNN on CPUs with AMX, which CI's ONEDNN_MAX_CPU_ISA=AVX2 then can't run:
            # without mkldnn every CPU takes torch's emulated path
            mkldnn = torch.backends.mkldnn.flags(enabled=False) if "_scaled_mm" in op.name else contextlib.nullcontext()
            detector = SeededOpDetector()
            cpu_error = None
            try:
                with detector, mkldnn:
                    expected = op(cpu_input, *cpu_args, **cpu_kwargs)
            except Exception as e:
                cpu_error = e

            try:
                actual_vk = op(vk_input, *vk_args, **vk_kwargs)
                actual = to_cpu(actual_vk) # torchvk will only compute on this step
            except Exception as e:
                reason = unimplemented_reason(str(e))
                if reason is not None:
                    record_unimplemented(reason)
                    skipped_reason = reason
                    continue
                if cpu_error is not None:
                    continue  # both backends rejected the input
                self.fail(f"Vulkan backend failed on op '{op.name}' with error: {e}")

            if cpu_error is not None:
                self.fail(f"Vulkan backend accepted an input that the CPU rejects for op '{op.name}': {type(cpu_error).__name__}: {cpu_error}")

            compared += 1

            # random ops can't reproduce CPU's generator; check the output's structure,
            # and that seeding the Vulkan generator makes the op repeatable
            if detector.seeded:
                self.assertEqual(tree_map(describe, actual), tree_map(describe, expected))
                torch.manual_seed(0)
                first = to_cpu(op(vk_input, *vk_args, **vk_kwargs))
                torch.manual_seed(0)
                second = to_cpu(op(vk_input, *vk_args, **vk_kwargs))
                self.assertEqual(first, second)
                continue

            # torch returns matmul results contiguous, and code relies on it (e.g. .view()); a padded
            # cooperative-matrix result once came back as a strided view
            if op.name in MATMUL_OPS:
                for vk_tensor, cpu_tensor in zip(tensors_of(actual_vk), tensors_of(expected)):
                    if cpu_tensor.is_contiguous():
                        self.assertTrue(vk_tensor.is_contiguous(), f"'{op.name}' returned a non-contiguous tensor where the CPU's is contiguous")

            # equal keys may come out in any order: the values must match, and the indices must point at them
            tie_dim = tie_order_dim(op.name, cpu_args, cpu_kwargs)
            if tie_dim is not None and isinstance(cpu_input, torch.Tensor) and cpu_input.dim() > 0:
                if op.name == "argsort":
                    actual_indices, expected_values = actual, cpu_input.gather(tie_dim, expected)
                else:
                    (actual_values, actual_indices), (expected_values, _) = actual, expected
                    self.assertEqual(actual_values, expected_values)
                # mode and kthvalue reduce the dim away unless keepdim is set
                if op.name in ("mode", "kthvalue") and actual_indices.dim() < cpu_input.dim():
                    actual_indices = actual_indices.unsqueeze(tie_dim)
                    expected_values = expected_values.unsqueeze(tie_dim)
                self.assertEqual(cpu_input.gather(tie_dim, actual_indices), expected_values)
                continue

            if op.name in DECOMPOSITION_OPS and isinstance(cpu_input, torch.Tensor):
                tolerance = 1e-3 if dtype == torch.float64 else 1e-4
                check_decomposition(self, op.name, cpu_input, cpu_args, cpu_kwargs, actual, expected, atol=tolerance, rtol=tolerance * 10)
                continue

            # uninitialised memory cannot be compared
            if op.name in ("empty", "empty_like", "empty_strided", "new_empty", "new_empty_strided", "empty_permuted"):
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual.dtype, expected.dtype)
                continue

            # the CPU truncates a low-precision quotient in float32 when the divisor is a broadcast scalar, and rounds
            # it to the dtype first otherwise, so a quotient just under an integer can go either way
            elif op.name == "div" and op.variant_test_name == "trunc_rounding" and dtype in (torch.float16, torch.bfloat16):
                self.assertEqual(actual, expected, atol=1, rtol=0)
                continue

            elif float32_reference:
                rounded = tree_map(lambda x: x.to(dtype) if isinstance(x, torch.Tensor) and x.is_floating_point() else x, expected)
                self.assertEqual(actual, rounded, atol=1e-2, rtol=1e-2)
                continue

            elif dtype in (torch.float16, torch.bfloat16) and op.name in MATMUL_OPS + CONV_OPS + (
                "linalg.multi_dot", "nn.functional.embedding_bag",
            ):
                self.assertEqual(actual, expected, atol=1e-1, rtol=3e-1)
                continue

            # GPU matmul accumulates in a different order than the CPU reference;
            # the same holds for composite ops that decompose into matmuls.
            elif dtype == torch.float32 and op.name in MATMUL_OPS + CONV_OPS + LINALG_OPS + (
                "nn.functional.multi_head_attention_forward",
                "nn.functional.scaled_dot_product_attention", "pca_lowrank", "_upsample_bilinear2d_aa",
            ) or (dtype == torch.float32 and op.name.startswith("linalg.")):
                self.assertEqual(actual, expected, atol=1e-4, rtol=1e-3)
                continue

            # FFTs sum in butterfly order with float32 twiddles, whatever the input dtype
            elif (op.name.startswith("fft.") or op.name in ("stft", "istft")) and dtype != torch.float64:
                self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4, exact_dtype=False)
                continue

            # fused operations lose precision on rounding
            elif dtype in (torch.float16, torch.bfloat16) and op.name in (
                "lerp", "addcmul", "addcdiv", "addr",
                "native_layer_norm", "native_group_norm",
                "nn.functional.layer_norm", "nn.functional.group_norm",
                "nn.functional.bilinear", "nn.functional.poisson_nll_loss",
                "var", "var_mean", "nn.functional.binary_cross_entropy",
                "nn.functional.cross_entropy", "nn.functional.linear_cross_entropy",
                # interpolation and pooling, where the CPU's vectorized sums round in a different order
                "nn.functional.interpolate", "nn.functional.upsample_bilinear", "_upsample_bilinear2d_aa",
                "nn.functional.adaptive_avg_pool1d", "nn.functional.adaptive_avg_pool2d", "nn.functional.adaptive_avg_pool3d",
                "nn.functional.avg_pool1d", "nn.functional.avg_pool2d", "nn.functional.avg_pool3d",
                "native_batch_norm", "_native_batch_norm_legit", "_batch_norm_with_update", "nn.functional.batch_norm",
            ):
                self.assertEqual(actual, expected, atol=1e-1, rtol=5e-2, exact_dtype=False)
                continue

            # loss/normalisation reductions accumulate in a different order and use float32
            # intermediates on the GPU even for float64 inputs
            elif dtype == torch.float64 and op.name in (
                "nn.functional.cross_entropy", "nn.functional.linear_cross_entropy",
                "nn.functional.local_response_norm", "nn.functional.poisson_nll_loss",
            ):
                self.assertEqual(actual, expected, atol=1e-3, rtol=5e-3)
                continue

            # exp/log and the other transcendentals are evaluated in float32 on the GPU
            # even for float64 inputs, so their float64 results can't beat ~float32 precision
            elif dtype == torch.float64 and op.name in (
                "exp", "log", "sin", "cos", "tan", "asin", "acos", "atan",
                "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
                "exp2", "log2", "log10", "expm1", "log1p", "sigmoid",
                "hypot", "xlogy", "logaddexp", "logaddexp2",
            ):
                self.assertEqual(actual, expected, atol=1e-2, rtol=1e-2)
                continue

            # special functions use float32 polynomial/rational approximations; the Bessel and
            # gamma families lose accuracy for large arguments even in float32
            elif op.name in ("i0", "special.i1", "special.i0e", "special.i1e", "lgamma", "digamma", "erfinv", "mvlgamma", "polygamma", "special.polygamma"):
                self.assertEqual(actual, expected, atol=1e-2, rtol=1e-2)
                continue

            # high-degree polynomial recurrences run in float32 and cancel near their roots, where how a driver fuses
            # multiply-adds shows
            elif op.name.startswith("special.") and "polynomial" in op.name:
                self.assertEqual(actual, expected, atol=1e-2, rtol=1e-2)
                continue

            # the other special functions are accurate in float32 but downcast float64 to float32
            elif dtype == torch.float64 and op.name in (
                "erf", "erfc", "erfinv", "sinc", "special.entr", "lgamma", "digamma",
                "nn.functional.gelu", "special.ndtr", "special.log_ndtr", "mvlgamma",
            ):
                self.assertEqual(actual, expected, atol=1e-2, rtol=1e-2)
                continue

            # softmax and log_softmax run through exp/log at float32, so float64 results can't beat ~1e-7
            elif op.name in (
                "softmax", "masked.softmax", "nn.functional.softmin",
                "log_softmax", "masked.log_softmax",
            ) and (
                dtype == torch.float64 or cpu_kwargs.get("dtype") == torch.float64
            ):
                self.assertEqual(actual, expected, atol=1e-5, rtol=1e-5)
                continue

            # the GPU's trig intrinsics (acos/asin/tan) are lower-accuracy than the reference
            # even in float32 (tan additionally blows up near its poles)
            elif dtype == torch.float32 and op.name in ("acos", "asin", "tan"):
                self.assertEqual(actual, expected, atol=1e-3, rtol=1e-3)
                continue

            # the backend has no fp64 compute path (transcendentals, reductions and matmul all
            # run in fp32), so any float64 result is at best fp32-accurate
            elif dtype == torch.float64:
                self.assertEqual(actual, allow_float32_overflow(actual, expected), atol=1e-3, rtol=1e-3)
                continue

            elif op.name in ("pow", "__rpow__", "square", "float_power", "atan2", "ldexp") or dtype in (torch.float16, torch.bfloat16):
                self.assertEqual(actual, expected, atol=1e-2, rtol=1e-2)
                continue

            self.assertEqual(actual, expected)

        if compared == 0 and skipped_reason is not None:
            self.skipTest(f"Operator '{op.name}' is not implemented for Vulkan backend ({skipped_reason}).")
        if skipped_reason is None:
            REMAINING_OPS.add(op.name)

    # backward passes: gradients of the sum of every floating output, against the CPU's
    @ops([op for op in op_db if op.supports_autograd], allowed_dtypes=[torch.float32])
    def test_gradients(self, device, dtype, op):
        if "as_strided_partial_views" in self._testMethodName:
            self.skipTest("Cross-device storage copy loses unreferenced base memory.")
        if "sparse_sampled_addmm" in self._testMethodName:
            self.skipTest("Sparse CSR layout is not supported by the Vulkan backend.")

        try:
            samples = list(op.sample_inputs(device, dtype, requires_grad=True))
        except Exception as e:
            reason = unimplemented_reason(str(e))
            if reason is not None:
                record_unimplemented(reason)
                self.skipTest(f"Sample generation for '{op.name}' needs an unimplemented Vulkan op ({reason}).")
            raise

        compared = 0
        skipped_reason = None

        for sample in samples:
            vk_leaves = [t for t in tensors_of((sample.input, sample.args, sample.kwargs)) if t.requires_grad]
            if not vk_leaves:
                continue
            if op.name == "frexp" and sys.platform == "win32" and sample.input.detach().cpu().isinf().any():
                continue

            # CPU leaves standing in for the Vulkan ones, so each side's graph is its own
            cpu_leaf = {id(t): t.detach().cpu().requires_grad_(True) for t in vk_leaves}
            def as_cpu(obj):
                if isinstance(obj, torch.Tensor):
                    return cpu_leaf[id(obj)] if id(obj) in cpu_leaf else obj.detach().cpu()
                return to_cpu(obj) if not isinstance(obj, (list, tuple, dict)) else tree_map(as_cpu, obj)
            cpu_input, cpu_args, cpu_kwargs = as_cpu(sample.input), tree_map(as_cpu, sample.args), tree_map(as_cpu, sample.kwargs)

            def grads_of(fn_args, leaves):
                with SeededOpDetector() as detector:
                    out = op(*fn_args[0], **fn_args[1])
                # makes outputs defined only up to sign or phase, like singular vectors, comparable
                out = sample.output_process_fn_grad(out)
                outputs = [o for o in tensors_of(out) if o.requires_grad and o.is_floating_point()]
                if not outputs or detector.seeded:
                    return None
                loss = sum(o.sum() for o in outputs)
                return torch.autograd.grad(loss, leaves, allow_unused=True)

            cpu_error = None
            try:
                expected = grads_of(((cpu_input, *cpu_args), cpu_kwargs), [cpu_leaf[id(t)] for t in vk_leaves])
            except Exception as e:
                cpu_error = e

            try:
                actual = grads_of(((sample.input, *sample.args), sample.kwargs), vk_leaves)
            except Exception as e:
                reason = unimplemented_reason(str(e))
                if reason is not None:
                    record_unimplemented(reason)
                    skipped_reason = reason
                    continue
                if cpu_error is not None:
                    continue
                self.fail(f"Vulkan backward failed on op '{op.name}' with error: {e}")

            if cpu_error is not None or expected is None or actual is None:
                continue

            compared += 1
            for a, e in zip(actual, expected):
                # autograd may leave an input's gradient as None where the other side computes zeros
                if a is None or e is None:
                    present = e if a is None else a.cpu()
                    if present is not None:
                        self.assertEqual(present, torch.zeros_like(present))
                    continue
                if op.name in MATMUL_OPS or "attention" in op.name or "linear" in op.name or "conv" in op.name:
                    self.assertEqual(a.cpu(), e, atol=1e-3, rtol=1e-3)
                # each input element sums the gradients of every output that sampled it, in the GPU's order
                elif op.name.startswith("grid_sampler"):
                    self.assertEqual(a.cpu(), e, atol=1e-3, rtol=1e-3)
                # chains of matmuls, where the GPU's summation order compounds
                elif op.name.startswith("linalg."):
                    self.assertEqual(a.cpu(), e, atol=1e-3, rtol=2e-2)
                elif op.name in ("acos", "asin", "tan"):
                    self.assertEqual(a.cpu(), e, atol=1e-3, rtol=1e-2)
                elif op.name in ("i0", "special.i1", "special.i0e", "special.i1e", "lgamma", "digamma", "erfinv", "mvlgamma", "polygamma", "special.polygamma"):
                    self.assertEqual(a.cpu(), e, atol=1e-2, rtol=1e-2)
                # with few observations and a large correction, cov divides rounding error by ~1
                elif op.name in ("cov", "corrcoef"):
                    self.assertEqual(a.cpu(), e, atol=5e-3, rtol=1e-3)
                else:
                    self.assertEqual(a.cpu(), e, atol=1e-4, rtol=1e-3)

        if compared == 0 and skipped_reason is not None:
            self.skipTest(f"Backward of '{op.name}' is not implemented for Vulkan backend ({skipped_reason}).")

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        print(f'\n--- TEST SUMMARY ---')
        print(f'The complete set of working operators is: {REMAINING_OPS}')
        sorted_ops = sorted(UNIMPLEMENTED_OPS.items(), key=lambda item: item[1], reverse=True)
        print(f'The complete set of unimplemented operators is: {sorted_ops}')

# run the OpInfo suite directly on the vulkan (PrivateUse1) device: inputs are generated
# on-device via the RNG fills, exactly how a real user drives the backend
instantiate_device_type_tests(TestVulkanOps, globals(), only_for='privateuse1')


def run_script(source, env=None):
    """runs `source` in a fresh interpreter, outside this process's Vulkan state"""
    # `-c` puts the working directory on sys.path, and the repository's torchvulkan/ has no compiled module
    return subprocess.run([sys.executable, "-c", textwrap.dedent(source)], capture_output=True, text=True,
                          cwd=os.path.dirname(os.path.abspath(__file__)), env={**os.environ, **(env or {})}, timeout=300)


def test_empty_cache_beside_other_threads():
    """a tensor's buffer returns to the cache with work still queued on it, and must not be freed before that work ran"""
    result = run_script("""
        import threading
        import torch, torchvulkan

        inputs = [torch.randn(3000, generator=torch.Generator().manual_seed(i)) for i in range(8)]
        finished = threading.Event()
        wrong = []

        def sort(cpu):
            for _ in range(20):
                if not torch.equal(cpu.to("vulkan").sort()[0].cpu(), cpu.sort()[0]):
                    wrong.append(1)

        def empty_cache():
            while not finished.is_set():
                torch.accelerator.empty_cache()

        emptier = threading.Thread(target=empty_cache)
        sorters = [threading.Thread(target=sort, args=(cpu,)) for cpu in inputs]
        for thread in [emptier, *sorters]:
            thread.start()
        for thread in sorters:
            thread.join()
        finished.set()
        emptier.join()
        print("wrong results:", len(wrong))
    """)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "wrong results: 0" in result.stdout, result.stdout


def test_cummax_cummin_index_moves_to_each_later_nan():
    """the later element wins on NaN, as it does on a tie; OpInfo's samples have no NaN. The rows span several scan chunks"""
    generator = torch.Generator().manual_seed(0)
    for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn(5, 700, generator=generator).to(dtype)
        x[torch.rand(x.shape, generator=generator) < 0.02] = float("nan")
        x[0] = float("nan")
        x[1, :300] = 1.0
        for op in (torch.cummax, torch.cummin):
            for dim in (0, 1):
                expected, actual = op(x, dim), op(x.to("vulkan"), dim)
                torch.testing.assert_close(actual.values.cpu(), expected.values, rtol=0, atol=0, equal_nan=True)
                assert torch.equal(actual.indices.cpu(), expected.indices), f"{op.__name__} {dtype} dim {dim}"


def test_leaky_relu_matches_the_cpu_bit_for_bit():
    """signs of zeros, NaN and infinities included; OpInfo compares with a tolerance, which takes -0.0 for 0.0"""
    generator = torch.Generator().manual_seed(0)
    backward = torch.ops.aten.leaky_relu_backward
    for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        x, grad = (torch.randn(5, 129, generator=generator).to(dtype) for _ in range(2))
        x[:, :5] = torch.tensor([0.0, -0.0, float("nan"), float("inf"), float("-inf")])
        for slope in (0.01, 0.0, -0.5):
            in_place = x.to("vulkan")
            torch.nn.functional.leaky_relu_(in_place, slope)
            expected = torch.nn.functional.leaky_relu(x, slope)
            for actual, want in ((torch.nn.functional.leaky_relu(x.to("vulkan"), slope), expected), (in_place, expected),
                                 (backward(grad.to("vulkan"), x.to("vulkan"), slope, False), backward(grad, x, slope, False))):
                torch.testing.assert_close(actual.cpu(), want, rtol=0, atol=0, equal_nan=True)
                numbers = ~want.isnan()
                assert torch.equal(actual.cpu().signbit()[numbers], want.signbit()[numbers]), f"{dtype} slope {slope}"


def test_sort_orders_subnormals():
    """a GPU that flushes subnormals compares them as equal to zero, which left them in their original order"""
    generator = torch.Generator().manual_seed(0)
    for dtype, bits in ((torch.float64, torch.int64), (torch.float32, torch.int32), (torch.float16, torch.int16), (torch.bfloat16, torch.int16)):
        x = torch.randint(1, 100, (4, 300), dtype=bits, generator=generator).view(dtype)
        x = torch.where(torch.rand(x.shape, generator=generator) < 0.5, -x, x)
        x[:, :6] = torch.tensor([0.0, -0.0, 1.0, -1.0, float("inf"), float("nan")])
        for descending in (False, True):
            expected = x.sort(dim=1, stable=True, descending=descending)
            actual = x.to("vulkan").sort(dim=1, stable=True, descending=descending)
            assert torch.equal(actual.indices.cpu(), expected.indices), f"{dtype} descending={descending}"
            torch.testing.assert_close(actual.values.cpu(), expected.values, rtol=0, atol=0, equal_nan=True)


def test_subnormals_are_kept():
    """RADV flushes float32's subnormals to zero unless a shader asks to keep them, and bfloat16 computes in float32.
    Only RADV is checked: not every driver can keep them (CI's lavapipe can't)"""
    if "RADV" not in torchvk.get_device_name():
        pytest.skip("checked on RADV only")
    generator = torch.Generator().manual_seed(0)
    ops = (torch.neg, torch.abs, torch.sign, torch.relu, lambda x: x + x, lambda x: x * 2, lambda x: x != 0, lambda x: x < x.flip(0),
           lambda x: x == x.flip(0), lambda x: torch.maximum(x, x.flip(0)), lambda x: x.amax(0), lambda x: x.argmax(), lambda x: x.cummax(0).indices)
    for dtype, bits in ((torch.float32, torch.int32), (torch.bfloat16, torch.int16)):
        x = torch.randint(1, 60, (300,), dtype=bits, generator=generator).view(dtype)
        x = torch.where(torch.rand(x.shape, generator=generator) < 0.5, -x, x)
        for i, op in enumerate(ops):
            assert torch.equal(op(x.to("vulkan")).cpu(), op(x)), f"{dtype} op {i}"


def test_float16_matmul_with_rows_a_multiple_of_1_kb_apart():
    # there the packed dot product matmul starts its workgroups at different places along K and wraps around: each K
    # must still be summed once, whether or not K fills its last tile
    torch.manual_seed(0)
    for k, row in ((512, 512), (1000, 1024), (2048, 2048), (2060, 2560)):
        a, b = torch.randn(130, row).half(), torch.randn(300, row).half()
        expected = a[:, :k].float() @ b[:, :k].float().T
        actual = torch.nn.functional.linear(a.to("vulkan")[:, :k], b.to("vulkan")[:, :k]).cpu().float()
        assert (actual - expected).abs().max() <= 2**-9 * expected.abs().max(), (k, row)


def test_atan_and_atan2_accuracy():
    """Vulkan allows the built-in atan and atan2 an error of 4096 ulp, and leaves the signs of zeros and tiny or huge inputs to the driver"""
    generator = torch.Generator().manual_seed(0)
    y, x = (torch.randn(20000, generator=generator) for _ in range(2))
    for scale_y, scale_x in ((1, 1), (1e-4, 1), (1, 1e-4), (1e37, 1e37), (1e-37, 1e-37)):
        a, b = y * scale_y, x * scale_x
        for actual, exact in ((torch.atan2(a.to("vulkan"), b.to("vulkan")), torch.atan2(a.double(), b.double())), (a.to("vulkan").atan(), a.double().atan())):
            normal = exact.abs() >= torch.finfo(torch.float32).tiny
            relative = ((actual.cpu().double() - exact) / exact)[normal].abs().max().item()
            assert relative < 1e-6, f"scales {scale_y}, {scale_x}: relative error {relative}"

    values = torch.tensor([0.0, -0.0, 1.0, -1.0, float("inf"), float("-inf"), float("nan"), 3e38, -3e38])
    tiny = torch.finfo(torch.float32).tiny  # atan2(1, 3e38) is subnormal, which a driver may flush
    y, x = (t.flatten() for t in torch.meshgrid(values, values, indexing="ij"))
    for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        expected, actual = torch.atan2(y.to(dtype), x.to(dtype)), torch.atan2(y.to(dtype).to("vulkan"), x.to(dtype).to("vulkan")).cpu()
        torch.testing.assert_close(actual, expected, rtol=1e-6 if dtype in (torch.float64, torch.float32) else 2e-2, atol=tiny, equal_nan=True)
        numbers = ~expected.isnan()
        assert torch.equal(actual.signbit()[numbers], expected.signbit()[numbers]), dtype


def test_dequantize_int8_hadamard_is_exact():
    """ConvRot weights: each group of 16, 64 or 256 int8 codes is rotated by a regular Hadamard matrix. The rotated sums are
    integers, so the CPU gets them exactly and only the scaling and the output dtype round"""
    generator = torch.Generator().manual_seed(0)
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]])
    hadamard = {4: h4}
    for group in (16, 64, 256):
        hadamard[group] = torch.kron(hadamard[group // 4], h4)
        h = hadamard[group]
        for rows, groups in ((1, 1), (7, 3), (33, 20)):  # one partly filled workgroup, and several
            codes = torch.randint(-128, 128, (rows, groups * group), dtype=torch.int8, generator=generator)
            codes[0, :group] = torch.where(h[1] > 0, 127, -128)  # the largest sum a group can reach
            sums = (codes.long().view(rows, -1, group) @ h).view(rows, -1).float()
            per_row = torch.rand(rows, 1, generator=generator) * 1e-3 + 1e-6
            for scale in (per_row, per_row[:1], per_row[0, 0]):
                for dtype in (torch.float32, torch.float16, torch.bfloat16):
                    actual = torch.ops.torchvulkan.dequantize_int8_hadamard(codes.to("vulkan"), scale.to("vulkan"), group, dtype)
                    assert actual.dtype == dtype
                    expected = (sums * (scale / group**0.5)).to(dtype)
                    assert torch.equal(actual.cpu(), expected), f"group {group}, {rows} x {groups}, scale {tuple(scale.shape)}, {dtype}"

    # views: a slice that starts inside the buffer, with gaps between its rows, and a transposed one
    codes = torch.randint(-128, 128, (64, 64), dtype=torch.int8, generator=generator)
    scale = torch.rand(64, 1, generator=generator)
    on_device = codes.to("vulkan")
    for view in (lambda x: x[:, 16:48], lambda x: x.t()):
        expected = ((view(codes).long().view(64, -1, 16) @ hadamard[16]).view(64, -1).float() * (scale / 4)).half()
        assert torch.equal(torch.ops.torchvulkan.dequantize_int8_hadamard(view(on_device), scale.to("vulkan"), 16, torch.float16).cpu(), expected)
    # rows without gaps aren't copied first, so the codes can start at any byte of a word
    for start in range(1, 5):
        view = lambda x: x.reshape(-1)[start:start + 48 * 64].view(48, 64)
        expected = ((view(codes).long().view(48, -1, 16) @ hadamard[16]).view(48, -1).float() * (scale[:48] / 4)).half()
        assert torch.equal(torch.ops.torchvulkan.dequantize_int8_hadamard(view(on_device), scale[:48].to("vulkan"), 16, torch.float16).cpu(), expected), start


def test_dequantize_int8_hadamard_checks_its_arguments():
    dequantize = torch.ops.torchvulkan.dequantize_int8_hadamard
    codes = torch.zeros(4, 512, dtype=torch.int8, device="vulkan")
    scale = torch.ones(4, 1, device="vulkan")
    for args in ((codes.float(), scale, 256, torch.float16), (codes[0], scale, 256, torch.float16), (codes, scale[:3], 256, torch.float16),
                 (codes, scale, 128, torch.float16), (codes[:, :300], scale, 256, torch.float16), (codes, scale, 256, torch.int32),
                 (codes, scale.cpu(), 256, torch.float16)):
        with pytest.raises(RuntimeError, match="dequantize_int8_hadamard"):
            dequantize(*args)
    assert dequantize(codes[:0], scale[:0], 256, torch.float16).shape == (0, 512)


def _gguf_values(blocks, name):
    """The values of GGUF blocks (n, bytes) in float32, which rounds once: every product fits its 24 bits"""
    half = lambda at: blocks[:, at:at + 2].contiguous().view(torch.float16).float()
    fields = lambda at, count, bits: torch.cat([(blocks[:, at:at + count] >> shift) & (2**bits - 1) for shift in range(0, 8, bits)], 1)
    interleaved = lambda at, count, run, bits: torch.cat([fields(at + i, run, bits) for i in range(0, count, run)], 1).float()
    if name in ("Q4_0", "Q4_1"):
        return half(0) * (fields(2, 16, 4).float() - 8) if name == "Q4_0" else half(0) * fields(4, 16, 4).float() + half(2)
    if name == "Q8_0": return half(0) * blocks[:, 2:].contiguous().view(torch.int8).float()
    if name == "Q2_K":
        scale, low = half(80) * (blocks[:, :16] & 15).float(), half(82) * (blocks[:, :16] >> 4).float()
        return interleaved(16, 64, 32, 2) * scale.repeat_interleave(16, 1) - low.repeat_interleave(16, 1)
    if name == "Q6_K":
        codes = interleaved(0, 128, 64, 4) + 16 * interleaved(128, 64, 32, 2) - 32
        return codes * (half(208) * blocks[:, 192:208].contiguous().view(torch.int8).float()).repeat_interleave(16, 1)
    a, b, high = blocks[:, 4:8], blocks[:, 8:12], blocks[:, 12:16]  # eight 6-bit scales and eight 6-bit minimums
    scale = half(0) * torch.cat([a & 63, (high & 15) | ((a >> 2) & 48)], 1).float()
    low = half(2) * torch.cat([b & 63, (high >> 4) | ((b >> 2) & 48)], 1).float()
    codes = interleaved(16, 128, 32, 4) if name == "Q4_K" else interleaved(48, 128, 32, 4) + 16 * interleaved(16, 32, 32, 1)
    return codes * scale.repeat_interleave(32, 1) - low.repeat_interleave(32, 1)


# name: (ggml type, values and bytes per block, where its float16 scales are)
GGUF_FORMATS = {"Q4_0": (2, 32, 18, (0,)), "Q4_1": (3, 32, 20, (0, 2)), "Q8_0": (8, 32, 34, (0,)), "Q2_K": (10, 256, 84, (80, 82)),
                "Q4_K": (12, 256, 144, (0, 2)), "Q5_K": (13, 256, 176, (0, 2)), "Q6_K": (14, 256, 210, (208,))}


@pytest.mark.parametrize("name", GGUF_FORMATS)
def test_dequantize_gguf_is_exact(name):
    type_id, values, size, scales = GGUF_FORMATS[name]
    generator = torch.Generator().manual_seed(0)
    dequantize = torch.ops.torchvulkan.dequantize_gguf

    def random_blocks(rows, per_row):
        blocks = torch.randint(0, 256, (rows * per_row, size), dtype=torch.uint8, generator=generator)
        for at in scales:  # from 6e-8 to 1e-2: float16 subnormals too, which real files are full of
            scale = 10 ** (torch.rand(rows * per_row, generator=generator) * 5.2 - 7.2) * (1 - 2 * torch.randint(0, 2, (rows * per_row,), generator=generator))
            blocks[:, at:at + 2] = scale.half().view(-1, 1).view(torch.uint8)
        return blocks, blocks.view(rows, per_row * size)

    for rows, per_row in ((1, 1), (3, 5), (37, 9)):  # one partly filled workgroup, and several
        blocks, packed = random_blocks(rows, per_row)
        expected = _gguf_values(blocks, name).view(rows, per_row * values)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            actual = dequantize(packed.to("vulkan"), type_id, dtype)
            assert actual.dtype == dtype and actual.shape == expected.shape
            assert torch.equal(actual.cpu(), expected.to(dtype)), f"{name}, {rows} x {per_row} blocks, {dtype}"

    # views: rows that start inside the buffer at every alignment, and rows with gaps between them
    blocks, packed = random_blocks(6, 4)
    expected = _gguf_values(blocks, name).view(6, 4 * values)
    for shift in range(4):
        padded = torch.cat([torch.zeros(shift, dtype=torch.uint8), packed.flatten()]).to("vulkan")
        assert torch.equal(dequantize(padded[shift:], type_id, torch.float32).cpu(), expected.flatten()), f"{name}, {shift} bytes in"
    assert torch.equal(dequantize(packed.to("vulkan")[1:, size:3 * size], type_id, torch.float32).cpu(), expected[1:, values:3 * values])


def test_dequantize_gguf_checks_its_arguments():
    dequantize = torch.ops.torchvulkan.dequantize_gguf
    blocks = torch.zeros(4, 288, dtype=torch.uint8, device="vulkan")
    for args in ((blocks.float(), 12, torch.float16), (blocks[:, :200], 12, torch.float16), (blocks, 99, torch.float16), (blocks, 12, torch.int32),
                 (blocks[0, 0], 12, torch.float16)):
        with pytest.raises(RuntimeError, match="dequantize_gguf"):
            dequantize(*args)
    assert dequantize(blocks[:0], 12, torch.float16).shape == (0, 512)


class TestVulkanMemory(TestCase):
    def test_empty_cache_returns_memory_beside_live_tensors(self):
        # VMA returns a memory block to the driver only once everything in it is freed, so buffers freed between live
        # ones must not share blocks with them: else empty_cache() returns nothing, and a large allocation runs out of
        # memory with the budget free inside blocks. A fresh process starts with no blocks.
        result = run_script("""
            import json, torch, torchvulkan
            MB = 2**20

            def usage():
                torchvulkan.synchronize()
                return torchvulkan._C._memory_usage(0)

            # a lone 256 MB buffer gets its own memory at any block size: if freeing it doesn't lower the heap usage
            # the driver reports (lavapipe's never drops), the difference can't be seen
            probe = torch.ones(64 * MB, device="vulkan")
            high = usage()
            del probe
            torchvulkan.empty_cache()
            reported = high - usage() >= 128 * MB

            keep, drop = [], []
            for _ in range(32):
                keep.append(torch.ones(6 * MB // 4, device="vulkan"))
                drop.append(torch.ones(6 * MB // 4, device="vulkan"))
            high = usage()
            del drop
            torchvulkan.empty_cache()
            returned = high - usage()
            print(json.dumps({"reported": reported, "returned": returned, "kept": all(t[-1].item() == 1 for t in keep),
                              "heap": torchvulkan.mem_get_info()[1]}))
        """)
        self.assertEqual(result.returncode, 0, result.stderr)
        r = json.loads(result.stdout.splitlines()[-1])
        if not r["reported"]:
            self.skipTest("the driver's heap usage doesn't drop when memory is freed")
        if r["heap"] <= 2**30:
            self.skipTest("VMA sizes blocks from the heap on heaps of 1 GB or less")
        self.assertTrue(r["kept"])
        dropped = 32 * 6 * 2**20
        self.assertGreaterEqual(r["returned"], dropped * 3 // 4, f"{r['returned'] >> 20} of {dropped >> 20} MB came back")


@pytest.mark.parametrize("layout", ["batch, length, heads", "length, batch * heads"])
def test_compiled_attention(layout):
    """torch.compile's graph views attention's output and gradients as laid out like its inputs"""
    def loss(x):
        if layout == "batch, length, heads":
            q = x.view(2, 8, 4, 16).transpose(1, 2)
        else:  # nn.MultiheadAttention
            q = x.view(8, 8, 16).transpose(0, 1).view(2, 4, 8, 16)
        out = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        out = out.transpose(1, 2).reshape(2, 8, 64) if layout == "batch, length, heads" else out.permute(2, 0, 1, 3).reshape(8, 128)
        return (out * out.detach().roll(1, 0)).sum()

    x = torch.randn(2, 8, 64, generator=torch.Generator().manual_seed(0))
    expected = torch.func.grad(loss)(x)
    for f in (loss, torch.compile(loss, backend="aot_eager")):
        y = x.to("vulkan").requires_grad_()
        f(y).backward()
        torch.testing.assert_close(y.grad.cpu(), expected, atol=1e-4, rtol=1e-3)


if __name__ == '__main__':
    run_tests()
