# torchvulkan 0.3.0 runs F.linear (x @ w.T) about 2x slower than x @ w with a
# contiguous weight (https://github.com/zainsharief/torchvulkan/issues/114).
# Model parameters on the vulkan device are restrided once so that w.T is
# contiguous (same shape and values, column-major storage); per-call weights,
# such as GGUF dequantized ones, are transposed on each call instead.
# Only plain tensors on the vulkan device are rerouted; everything else
# (quantized tensor subclasses, CPU, other devices) uses the stock op.
# Remove this file once torchvulkan's transposed-B matmul is fixed.
#
# LAB_LINEAR_FIX (lab setting): full (default) as above; params restrides model
# parameters only and passes per-call weights through (for a torchvulkan build
# that reads a transposed B at full speed); off disables the file.
import importlib.util
import os

import torch

NODE_CLASS_MAPPINGS = {}

_stock_linear = torch.nn.functional.linear
_PLAIN = (torch.Tensor, torch.nn.Parameter)
_MODE = os.environ.get("LAB_LINEAR_FIX", "full")


def linear(input, weight, bias=None):
    if (weight.device.type == "vulkan" and weight.dim() == 2 and type(weight) in _PLAIN
            and type(input) in _PLAIN and (bias is None or type(bias) in _PLAIN)
            and (_MODE == "full" or type(weight) is torch.nn.Parameter)):
        wt = weight.t()
        if not wt.is_contiguous():
            if type(weight) is torch.nn.Parameter:
                weight.data = wt.contiguous().t()
                wt = weight.t()
            else:
                wt = wt.contiguous()
        x = input.reshape(-1, input.shape[-1])
        out = torch.mm(x, wt) if bias is None else torch.addmm(bias, x, wt)
        return out.reshape(*input.shape[:-1], weight.shape[0])
    return _stock_linear(input, weight, bias)


if importlib.util.find_spec("torchvulkan") is not None and _MODE != "off":
    torch.nn.functional.linear = linear
