# ComfyUI custom node: drop this file into ComfyUI/custom_nodes/.
#
# "int8 convrot" model files hold each weight rotated by a 256-point Hadamard matrix and rounded to int8. ComfyUI
# unpacks such a weight every time its layer runs, on every step. comfy_kitchen has no vulkan kernel for that, so it
# takes four full passes over the weight, three of them in float32: convert, scale, multiply by the 256x256 matrix,
# convert to float16. This gives the op a vulkan version that does all of it in one pass, with torchvulkan's
# dequantize_int8_hadamard (rdna2/combined only).
#
# The rotation is exact there, in integers, so a weight is off only by the rounding to float16. comfy_kitchen's own
# version also rounds in every float32 addition, which leaves about 0.1% of the values one or two fp16 steps off.
#
# TORCHVULKAN_INT8_UNPACK=off disables the file. Remove it once comfy_kitchen has a vulkan kernel for this op.
import logging
import os

import torch

NODE_CLASS_MAPPINGS = {}
GROUP_SIZES = (16, 64, 256)


def _install():
    from comfy_kitchen.backends.eager import quantization as eager

    unpack = torch.ops.torchvulkan.dequantize_int8_hadamard

    def dequantize_int8_convrot_weight_dtype(q, scale, group_size, output_dtype_code):
        if group_size not in GROUP_SIZES:
            return eager.dequantize_int8_convrot_weight_dtype(q, scale, group_size, output_dtype_code)
        return unpack(q, scale, group_size, eager.DTYPE_CODE_TO_DTYPE[output_dtype_code])

    torch.library.register_kernel("comfy_kitchen::dequantize_int8_convrot_weight_dtype", "privateuseone", dequantize_int8_convrot_weight_dtype)
    logging.info("vulkan_int8_unpack: int8 convrot weights unpack in one pass")


if os.environ.get("TORCHVULKAN_INT8_UNPACK", "on") != "off":
    try:
        import torchvulkan  # noqa: F401
        import comfy_kitchen.backends.eager.quantization  # noqa: F401  (defines the op)
    except ImportError:
        logging.warning("vulkan_int8_unpack: torchvulkan or comfy_kitchen is missing; nothing to do")
    else:
        if hasattr(torch.ops.torchvulkan, "dequantize_int8_hadamard"):
            _install()
        else:
            logging.warning("vulkan_int8_unpack: this torchvulkan has no dequantize_int8_hadamard; nothing to do")
