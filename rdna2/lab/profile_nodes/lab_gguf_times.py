# Lab-only, loaded with bench.py --profile; active when LAB_GGUF_TIMES=1. Times ComfyUI-GGUF's dequantize_tensor (by
# quant type and shape) and F.linear (by weight shape and layout) with a device sync around each call, and logs the
# totals once per sampling run. Syncing serializes the GPU: compare runs, not absolute speed.
import collections
import logging
import os
import sys
import time

import torch
import comfy.sample

NODE_CLASS_MAPPINGS = {}


def _sync():
    if hasattr(torch, "vulkan") and torch.vulkan.is_available():
        torch.vulkan.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()


if os.environ.get("LAB_GGUF_TIMES") == "1":
    _times = collections.defaultdict(float)
    _counts = collections.Counter()
    _active = [False]

    def _timed(key, fn, *args, **kwargs):
        if not _active[0]:
            return fn(*args, **kwargs)
        _sync(); t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        _sync(); _times[key] += time.perf_counter() - t0; _counts[key] += 1
        return out

    _linear = torch.nn.functional.linear

    def linear(input, weight, bias=None):
        key = ("linear", tuple(weight.shape), "K-major" if weight.dim() == 2 and weight.stride(-1) == 1 else "other",
               str(weight.dtype), weight.device.type)
        return _timed(key, _linear, input, weight, bias)

    torch.nn.functional.linear = linear

    def _patch_gguf():
        for name, mod in list(sys.modules.items()):
            if name.endswith(".ops") and hasattr(mod, "dequantize_tensor") and hasattr(mod, "GGMLOps") and not getattr(mod, "_lab_timed", False):
                inner = mod.dequantize_tensor

                def dequantize_tensor(tensor, dtype=None, dequant_dtype=None, inner=inner):
                    qt = getattr(getattr(tensor, "tensor_type", None), "name", str(getattr(tensor, "tensor_type", "plain")))
                    key = ("dequant", qt, tuple(getattr(tensor, "tensor_shape", tensor.shape)), str(dtype))
                    return _timed(key, inner, tensor, dtype, dequant_dtype)

                mod.dequantize_tensor = dequantize_tensor
                mod._lab_timed = True
                logging.info(f"lab_gguf_times: timing {name}.dequantize_tensor")

    _prev = comfy.sample.sample

    def sample(*args, **kwargs):
        _patch_gguf()
        _times.clear(); _counts.clear(); _active[0] = True
        try:
            return _prev(*args, **kwargs)
        finally:
            _active[0] = False
            lines = ["LAB-GGUF per key: total s, calls"]
            for k, t in sorted(_times.items(), key=lambda kv: -kv[1])[:16]:
                lines.append(f"LAB-GGUF {t:8.3f} s {_counts[k]:6d}x  {k}")
            logging.info("\n".join(lines))

    comfy.sample.sample = sample
