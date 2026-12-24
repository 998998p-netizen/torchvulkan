# ComfyUI custom node: drop this file into ComfyUI/custom_nodes/.
#
# Lets MOSS-Image compute in float16. ComfyUI allows it only bf16 or fp32; RDNA2 has no bf16, so it computes in fp32
# there, which is much slower than fp16. This adds fp16 to the allowed types after bf16, so devices with bf16 keep it.
# Unlike MiniMax H3, plain fp16 gave clean images in every run so far, so nothing is scaled (value ranges not measured).
#
# Measured on an RX 6900 XT with this branch and Comfy-Org's int8 SFT file: 512x512, 8 steps: 2.57 s/step against
# 4.18 in fp32, images 37.5 dB apart, no NaN. 1024x1024, 25 steps (the template's settings): 4.73 s/step warm
# (ROCm 7.14 with this file: 6.43). The layout template's poster rendered every word correctly in fp16.
#
# MOSS_IMAGE_FP16=off disables the file. Other models are not touched.
import logging
import os

import torch
import comfy.supported_models

NODE_CLASS_MAPPINGS = {}

if os.environ.get("MOSS_IMAGE_FP16", "on") != "off":
    comfy.supported_models.MOSSImage.supported_inference_dtypes = [torch.bfloat16, torch.float16, torch.float32]
    logging.info("moss_image_fp16: MOSS-Image may compute in float16")
