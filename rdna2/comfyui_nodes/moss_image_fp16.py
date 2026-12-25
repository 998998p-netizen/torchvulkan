# ComfyUI custom node: drop this file into ComfyUI/custom_nodes/.
#
# Lets MOSS-Image compute in float16. ComfyUI allows it only bf16 or fp32; RDNA2 has no bf16, so it computes in fp32
# there, which is much slower than fp16. This adds fp16 to the allowed types after bf16, so devices with bf16 keep it.
#
# In fp16 the model also needs headroom. Each block adds to a running total (the residual stream), and that total comes
# close to fp16's limit of 65504. Largest value on an RX 6900 XT: 61280 at 1024x1024, 61952 at 1536x1536, and 64576
# (99% of the limit) at 2048x2048 with a 4-step LoRA. Past the limit it becomes infinite and the image breaks. So this
# keeps the total at a quarter of its size: what goes into it (the image and text embeddings, and the gate on each
# block's output) is multiplied by 1/4. Every block, and the final layer, normalises the total before using it, so the
# result is the same apart from rounding. It costs three small multiplications per model call, and the peak becomes 16144.
#
# Measured on an RX 6900 XT with this branch and Comfy-Org's int8 SFT file, 1024x1024, 8 steps: 4.43 s/step with and
# without the scaling, 11.7 in fp32; images 42 dB from fp32's (37.5-42 without the scaling).
#
# kijai noticed that MOSS-Image nearly overflows fp16, and mr-september measured it (both on ComfyUI pull request
# #17522). KornienkoDev's pull request #17684 clamps the total instead. Scaling it is ANEMLL's method for Gemma 3.
#
# MOSS_IMAGE_FP16=off disables the file. Other models are not touched.
import logging
import os

import torch
import comfy.supported_models
from comfy.ldm.moss_image.model import MOSSImage

NODE_CLASS_MAPPINGS = {}
SCALE = 0.25


def scale_embedding(module, args, out):
    return out * SCALE if out.dtype == torch.float16 else out


def scale_gates(module, args, out):
    # shift, scale and gate of the attention, then of the MLP
    if out.dtype != torch.float16:
        return out
    shift1, scale1, gate1, shift2, scale2, gate2 = out.chunk(6, dim=-1)
    return torch.cat((shift1, scale1, gate1 * SCALE, shift2, scale2, gate2 * SCALE), dim=-1)


if os.environ.get("MOSS_IMAGE_FP16", "on") != "off":
    original_init = MOSSImage.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.video_embedder.register_forward_hook(scale_embedding)
        self.text_embedder.register_forward_hook(scale_embedding)
        self.shared_block_modulation.register_forward_hook(scale_gates)

    MOSSImage.__init__ = init
    comfy.supported_models.MOSSImage.supported_inference_dtypes = [torch.bfloat16, torch.float16, torch.float32]
    logging.info("moss_image_fp16: MOSS-Image may compute in float16, with its residual stream scaled by 1/4")
