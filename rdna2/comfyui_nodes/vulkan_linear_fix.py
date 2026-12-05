# ComfyUI custom node: drop this file into ComfyUI/custom_nodes/.
#
# F.linear computes x @ w.T. With ComfyUI's model weights on the vulkan device this still runs well below
# x @ w with a contiguous weight (https://github.com/zainsharief/torchvulkan/issues/114): Anima 1024² is
# ~1.7 s/step without this file and ~1.45 s/step with it on an RX 6900 XT with the rdna2/combined build.
# It restrides each model parameter once so w.T is contiguous (same shape and values, column-major storage)
# and runs mm/addmm on it. Only plain tensors on the vulkan device are rerouted; quantized tensor subclasses
# (GGUF), CPU tensors and other devices use the stock op.
#
# TORCHVULKAN_LINEAR_FIX: params (default) restrides model parameters and passes per-call weights through;
# full also transposes per-call weights on every call (for builds without a fast transposed-B matmul);
# off disables the file. Remove this file once torchvulkan's F.linear is fixed upstream.
import importlib.util
import os

import torch

NODE_CLASS_MAPPINGS = {}

_stock_linear = torch.nn.functional.linear
_PLAIN = (torch.Tensor, torch.nn.Parameter)
_MODE = os.environ.get("TORCHVULKAN_LINEAR_FIX", "params")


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
