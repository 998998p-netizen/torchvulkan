# Lab-only, loaded with bench.py --profile; active when LAB_LINEAR_LOG=1. Counts the distinct kinds of F.linear call
# (input shape/contiguity/dtype, weight type/dtype/shape/strides, bias) during sampling and logs them once per run.
# Wraps whatever F.linear is at load time (vulkan_linear_fix's version if that file loaded first).
import collections
import logging
import os

import torch
import comfy.sample

NODE_CLASS_MAPPINGS = {}

if os.environ.get("LAB_LINEAR_LOG") == "1":
    _inner = torch.nn.functional.linear
    _seen = collections.Counter()
    _active = [False]

    def linear(input, weight, bias=None):
        if _active[0]:
            _seen[(tuple(input.shape), input.is_contiguous(), str(input.dtype), type(weight).__name__, str(weight.dtype),
                   tuple(weight.shape), tuple(weight.stride()), bias is not None)] += 1
        return _inner(input, weight, bias)

    torch.nn.functional.linear = linear
    _prev = comfy.sample.sample

    def sample(*args, **kwargs):
        _seen.clear(); _active[0] = True
        try:
            return _prev(*args, **kwargs)
        finally:
            _active[0] = False
            logging.info("LAB-LINEAR inner=%s.%s\n" % (_inner.__module__, _inner.__name__) + "\n".join(
                f"LAB-LINEAR {n:6d}x x{k[0]} contig={k[1]} {k[2]} | {k[3]} {k[4]} {k[5]} stride{k[6]} bias={k[7]}"
                for k, n in _seen.most_common(25)))

    comfy.sample.sample = sample
