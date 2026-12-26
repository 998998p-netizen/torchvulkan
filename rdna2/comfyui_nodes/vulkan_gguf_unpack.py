# ComfyUI custom node: drop this file into ComfyUI/custom_nodes/.
#
# GGUF files hold each weight in small blocks of 2 to 8-bit codes with their scales. The GGUF loaders (city96's
# ComfyUI-GGUF and calcuis' gguf) unpack such a weight every time its layer runs, on every step, with 5 to 25 tensor
# operations that each go over the whole weight. This gives them torchvulkan's dequantize_gguf, which does it in one
# pass (rdna2/combined only), for weights on the vulkan device in Q4_0, Q4_1, Q8_0, Q2_K, Q4_K, Q5_K and Q6_K. Other
# formats and devices keep the loaders' own code.
#
# It computes in float32 and rounds once to the dtype asked for. The loaders compute in float16 unless told otherwise,
# and round at every operation, so images differ slightly.
#
# TORCHVULKAN_GGUF_UNPACK=off disables the file.
import logging
import os
import sys

import torch

NODE_CLASS_MAPPINGS = {}
FORMATS = {"Q4_0": 2, "Q4_1": 3, "Q8_0": 8, "Q2_K": 10, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14}  # ggml's type numbers


def _one_pass(stock, ggml_type):
    unpack = torch.ops.torchvulkan.dequantize_gguf

    def dequantize_blocks(blocks, block_size, type_size, dtype=None):
        if blocks.device.type != "vulkan":
            return stock(blocks, block_size, type_size, dtype)
        return unpack(blocks, ggml_type, dtype or torch.float16)

    dequantize_blocks.one_pass = True
    return dequantize_blocks


def install():
    """Replaces the unpackers of every GGUF loader imported so far."""
    for name, module in list(sys.modules.items()):
        table = vars(module).get("dequantize_functions") if name.endswith((".dequant", ".quant5a")) else None
        if not isinstance(table, dict):
            continue
        replaced = [q.name for q in table if q.name in FORMATS and not hasattr(table[q], "one_pass")]
        for q in list(table):
            if q.name in replaced:
                table[q] = _one_pass(table[q], FORMATS[q.name])
        if replaced:
            logging.info("vulkan_gguf_unpack: %s unpacks %s in one pass", os.path.basename(name.rsplit(".", 1)[0]), ", ".join(replaced))


def _on_prompt(data):
    install()
    return data


if os.environ.get("TORCHVULKAN_GGUF_UNPACK", "on") != "off":
    try:
        import torchvulkan  # noqa: F401
    except ImportError:
        logging.warning("vulkan_gguf_unpack: torchvulkan is missing; nothing to do")
    else:
        if hasattr(torch.ops.torchvulkan, "dequantize_gguf"):
            install()
            # custom nodes load in no fixed order: a loader that comes after this file is picked up at the first prompt
            try:
                from server import PromptServer
                PromptServer.instance.add_on_prompt_handler(_on_prompt)
            except (ImportError, AttributeError):
                pass
        else:
            logging.warning("vulkan_gguf_unpack: this torchvulkan has no dequantize_gguf; nothing to do")
