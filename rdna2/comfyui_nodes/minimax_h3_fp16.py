# ComfyUI custom node: drop this file into ComfyUI/custom_nodes/.
#
# MiniMax H3 computes in float32 on RDNA2: ComfyUI allows only bf16 or fp32 for it, RDNA2 has no bf16, and plain
# fp16 overflows. This file runs the four large linear layers of each of its 50 DiT blocks in float16 and keeps
# everything else (residual stream, attention, norms) in float32:
#   - attn.qkv_proj and mlp.fc1 stay well inside fp16's range (max |value| ~2500 measured at 768x432), so they
#     just run in fp16;
#   - attn.out_proj and mlp.fc2 exceed it (inputs up to ~90,000, outputs past 1,000,000), so their input is divided
#     by a power of two s before the fp16 matmul and the result multiplied by s in float32. s is computed on the GPU
#     from each call's largest input value, with room for outputs 2048x (out_proj) and 256x (fc2) larger than it;
#     the largest ratios measured were 176x and 55x. Scaling by a power of two is exact, so the only error is the
#     fp16 rounding of the inputs.
# On the vulkan device it also waits for the GPU after each block. Without that, torchvulkan queues work far enough
# ahead that a 768x432 clip spills VRAM to system RAM and runs ~2.7x slower
# (https://github.com/zainsharief/torchvulkan/issues/77).
#
# Video and audio come out as clean as in float32, with a slightly different take (the same happens between two
# float32 runs). MINIMAX_H3_FP16=off disables the file. Nothing else is changed; other models are not touched.
import logging
import os

import torch

NODE_CLASS_MAPPINGS = {}

_HEADROOM = {"attn.out_proj": 2048.0, "mlp.fc2": 256.0}


def _fp16(forward):
    def run(x, *args, **kwargs):
        return forward(x.to(torch.float16), *args, **kwargs).to(x.dtype)
    return run


def _scaled_fp16(forward, headroom):
    def run(x, *args, **kwargs):
        amax = x.detach().abs().amax().float()
        s = torch.exp2(torch.ceil(torch.log2(amax * (headroom / 32768.0)))).clamp_(min=1.0)
        return forward((x * (1.0 / s)).to(torch.float16), *args, **kwargs).to(x.dtype) * s
    return run


def _sync_after_block(module, args, output):
    out = output[0] if isinstance(output, (tuple, list)) else output
    if isinstance(out, torch.Tensor) and out.device.type == "vulkan":
        torch.vulkan.synchronize()


def _apply(model):
    n = 0
    for i, block in enumerate(model.blocks):
        block.attn.qkv_proj.forward = _fp16(block.attn.qkv_proj.forward)
        block.mlp.fc1.forward = _fp16(block.mlp.fc1.forward)
        block.attn.out_proj.forward = _scaled_fp16(block.attn.out_proj.forward, _HEADROOM["attn.out_proj"])
        block.mlp.fc2.forward = _scaled_fp16(block.mlp.fc2.forward, _HEADROOM["mlp.fc2"])
        block.register_forward_hook(_sync_after_block)
        n += 1
    logging.info(f"minimax_h3_fp16: {n} blocks run their linear layers in float16")


if os.environ.get("MINIMAX_H3_FP16", "on") != "off":
    try:
        import comfy.ldm.minimax.model as _minimax
    except ImportError:
        logging.warning("minimax_h3_fp16: this ComfyUI has no MiniMax H3 support; nothing to do")
    else:
        _init = _minimax.MiniMaxH3Model.__init__

        def __init__(self, *args, **kwargs):
            _init(self, *args, **kwargs)
            _apply(self)

        _minimax.MiniMaxH3Model.__init__ = __init__
