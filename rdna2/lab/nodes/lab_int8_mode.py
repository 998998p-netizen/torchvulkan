"""Lab switch: LAB_INT8_COMPUTE=0 makes ComfyUI dequantize int8 weights to the compute dtype
(weight-only int8) instead of running torch._int_mm. Default: ComfyUI's own choice."""
import logging, os
import comfy.model_management as mm
if os.environ.get("LAB_INT8_COMPUTE") == "0":
    mm.supports_int8_compute = lambda device=None: False
    logging.info("lab_int8_mode: int8 compute OFF (dequantize to fp16)")
else:
    logging.info("lab_int8_mode: int8 compute = ComfyUI default (%s)", mm.supports_int8_compute(mm.get_torch_device()))
NODE_CLASS_MAPPINGS = {}
