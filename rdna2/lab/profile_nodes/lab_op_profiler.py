# Lab-only: loaded via lab/profile_paths.yaml when bench.py runs with --profile.
# Times every aten op inside comfy.sample.sample with a device sync on both sides,
# then logs the top ops. Syncing serializes the GPU, so totals are higher than a
# normal run; use it to compare where time goes, not for absolute speed.
import collections
import contextlib
import logging
import os
import time

import torch
from torch.utils._python_dispatch import TorchDispatchMode

import comfy.sample

NODE_CLASS_MAPPINGS = {}

try:
    import torchvulkan
    _sync = torchvulkan.synchronize
except ImportError:
    _sync = torch.cuda.synchronize

_SHAPED = {"mm", "conv2d", "addmm", "bmm", "baddbmm", "convolution", "_scaled_dot_product_flash_attention", "scaled_dot_product_attention",
           "_scaled_dot_product_efficient_attention", "_efficient_attention_forward",
           "rms_rope_split_half", "copy_", "clone", "_to_copy",
           "native_group_norm", "upsample_nearest2d", "add", "mul", "silu", "cat", "sub", "div"}


class OpTimer(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.time = collections.defaultdict(float)
        self.count = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        _sync()
        t0 = time.perf_counter()
        out = func(*args, **(kwargs or {}))
        _sync()
        name = func.overloadpacket.__name__
        if name in _SHAPED:
            name += " " + " x ".join(str(tuple(a.shape)) for a in args if isinstance(a, torch.Tensor))
        self.time[name] += time.perf_counter() - t0
        self.count[name] += 1
        return out


class _StageOnly(contextlib.nullcontext):
    """LAB_PROFILE_OPS=0: stage wall times only (the per-op dispatch hook breaks GGUF tensor subclasses)."""
    def __init__(self):
        super().__init__()
        self.time = {}
        self.count = collections.Counter()


def _timer():
    return OpTimer() if os.environ.get("LAB_PROFILE_OPS", "1") != "0" else _StageOnly()


def _report(timer, wall, what="sampler"):
    total = sum(timer.time.values())
    lines = [f"LAB-PROFILE {what} wall {wall:.2f} s, op time {total:.2f} s, {sum(timer.count.values())} ops"]
    for name, t in sorted(timer.time.items(), key=lambda kv: -kv[1])[:30]:
        lines.append(f"LAB-PROFILE {t:8.3f} s {100 * t / total:5.1f}% {timer.count[name]:7d}x  {name}")
    logging.info("\n".join(lines))


_sample = comfy.sample.sample


def sample(*args, **kwargs):
    timer = _timer()
    _sync()
    t0 = time.perf_counter()
    with timer:
        out = _sample(*args, **kwargs)
    _sync()
    _report(timer, time.perf_counter() - t0)
    return out


comfy.sample.sample = sample


# VAE decode too (full and tiled), reported separately
import comfy.sd


def _wrap_vae(name):
    orig = getattr(comfy.sd.VAE, name)

    def wrapped(self, *args, **kwargs):
        timer = _timer()
        _sync()
        t0 = time.perf_counter()
        with timer:
            out = orig(self, *args, **kwargs)
        _sync()
        _report(timer, time.perf_counter() - t0, f"vae.{name}")
        return out
    setattr(comfy.sd.VAE, name, wrapped)


for _n in ("decode", "decode_tiled"):
    _wrap_vae(_n)


# Autoregressive LM stages (ACE-Step 1.5 audio codes, YuE2 ABC/music tokens), reported separately.
# Shapes for the ops that matter in single-token decode.
_SHAPED.update({"sort", "topk", "multinomial", "softmax", "_softmax", "index_copy_", "scatter_", "embedding", "cumsum",
                "_scaled_dot_product_fused_attention_overrideable", "masked_fill_", "index_put_", "lt", "gt", "where"})


def _wrap_fn(owner, name, what):
    orig = getattr(owner, name)

    def wrapped(*args, **kwargs):
        timer = _timer()
        _sync()
        t0 = time.perf_counter()
        with timer:
            out = orig(*args, **kwargs)
        _sync()
        _report(timer, time.perf_counter() - t0, what)
        return out
    setattr(owner, name, wrapped)


import comfy.text_encoders.ace15
import comfy.text_encoders.yue2

_wrap_fn(comfy.text_encoders.ace15, "sample_manual_loop_no_classes", "ace_lm")
_wrap_fn(comfy.text_encoders.yue2.YuE2TEModel, "_generate", "yue2_lm")
