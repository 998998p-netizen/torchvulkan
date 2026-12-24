"""Lab switch: LAB_H3_FP16=1 lets MiniMax H3 run in fp16 (ComfyUI only allows bf16/fp32 for it; RDNA2 has no bf16)."""
import logging, os, torch
import comfy.supported_models as sm
if os.environ.get("LAB_H3_FP16") == "1":
    for c in (sm.MiniMaxH3, sm.MiniMaxH3Image):
        c.supported_inference_dtypes = [torch.float16, torch.bfloat16, torch.float32]
    logging.info("lab_h3_fp16: MiniMax H3 may run in fp16")
NODE_CLASS_MAPPINGS = {}
