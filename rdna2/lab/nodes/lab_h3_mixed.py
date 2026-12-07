# Lab-only. MiniMax H3 mixed precision for the per-block linears (none has a bias):
#   LAB_H3_MIXED=1: qkv_proj and mlp.fc1 run in float16 and return float32; everything else stays float32.
#   LAB_H3_MIXED=2: as 1, plus attn.out_proj and mlp.fc2 in float16 with power-of-two scaling, since their values
#                   overflow float16 (out_proj out <= 79,781, fc2 in <= 88,515 / out <= 1.03M on a 512x288 clip):
#                   y = s * fp16((x / s) W^T), s = 2^ceil(log2(amax(x) * R / 32768)) computed on the GPU per call
#                   (no sync), R = assumed max of amax(y) / amax(x) for the layer. Power-of-two scaling is exact.
#                   LAB_H3_STATS=1 also counts float16 overflows and records the largest actual amax(y)/amax(x)
#                   per layer type (on the GPU, read once per sampling run).
# Measured ranges for qkv_proj in/out <= 154 / 1971 and fc1 in/out <= 93 / 488 (fp16 max 65504).
# For GGUF weights, the layer's weight cast follows the input dtype, so the weight is dequantized straight to fp16.
import logging
import os
import re

import torch
import comfy.sample

NODE_CLASS_MAPPINGS = {}
_PLAIN = re.compile(r"blocks\.\d+\.(attn\.qkv_proj|mlp\.fc1)")
_SCALED = re.compile(r"blocks\.\d+\.(attn\.out_proj|mlp\.fc2)")
_RATIO = {"attn.out_proj": float(os.environ.get("LAB_H3_R_OUT", "2048")), "mlp.fc2": float(os.environ.get("LAB_H3_R_FC2", "256"))}
_prev_sample = comfy.sample.sample
_stats = {}


def _fp16_forward(orig, kind):
    def forward(x, *args, **kwargs):
        x16 = x.to(torch.float16)
        y16 = orig(x16, *args, **kwargs)
        if os.environ.get("LAB_H3_STATS") == "1":
            st = _stats.setdefault(kind, {"ovf": torch.zeros((), device=x.device), "in": torch.zeros((), device=x.device),
                                          "out": torch.zeros((), device=x.device)})
            st["ovf"] += (~torch.isfinite(x16)).sum().float() + (~torch.isfinite(y16)).sum().float()
            st["in"] = torch.maximum(st["in"], x.detach().abs().amax().float())
            st["out"] = torch.maximum(st["out"], y16.abs().amax().float())
        return y16.to(x.dtype)
    return forward


def _scaled_fp16_forward(orig, kind):
    ratio = _RATIO[kind]

    def forward(x, *args, **kwargs):
        amax = x.detach().abs().amax().float()
        s = torch.exp2(torch.ceil(torch.log2(amax * (ratio / 32768.0)))).clamp_(min=1.0)
        y16 = orig((x * (1.0 / s)).to(torch.float16), *args, **kwargs)
        if os.environ.get("LAB_H3_STATS") == "1":
            st = _stats.setdefault(kind, {"ovf": torch.zeros((), device=x.device), "ratio": torch.zeros((), device=x.device),
                                          "scale": torch.zeros((), device=x.device)})
            st["ovf"] += (~torch.isfinite(y16)).sum().float()
            st["ratio"] = torch.maximum(st["ratio"], y16.abs().amax().float() * s / amax.clamp(min=1e-30))
            st["scale"] = torch.maximum(st["scale"], s)
        return y16.to(x.dtype) * s
    return forward


def sample(model, *args, **kwargs):
    mode = os.environ.get("LAB_H3_MIXED")
    if mode in ("1", "2"):
        dm = model.model.diffusion_model
        if type(dm).__name__ == "MiniMaxH3Model" and getattr(dm, "_lab_mixed", None) != mode:
            assert not getattr(dm, "_lab_mixed", None), "lab_h3_mixed: mode changed within one server"
            n = m = 0
            for name, mod in dm.named_modules():
                if _PLAIN.fullmatch(name):
                    mod.forward = _fp16_forward(mod.forward, name.split(".", 2)[2]); n += 1
                elif mode == "2" and _SCALED.fullmatch(name):
                    mod.forward = _scaled_fp16_forward(mod.forward, name.split(".", 2)[2]); m += 1
            dm._lab_mixed = mode
            logging.info(f"lab_h3_mixed: {n} layers in float16 (qkv_proj, mlp.fc1), {m} in scaled float16 (out_proj, fc2; R {_RATIO})")
    try:
        return _prev_sample(model, *args, **kwargs)
    finally:
        if _stats:
            logging.info("lab_h3_mixed stats: " + "; ".join(
                (f"{k}: overflows {int(v['ovf'])}, max amax(y)/amax(x) {float(v['ratio']):.1f}, max scale {float(v['scale']):.0f}" if "ratio" in v
                 else f"{k}: overflows {int(v['ovf'])}, max |in| {float(v['in']):.0f}, max |out| {float(v['out']):.0f} (unscaled fp16)")
                for k, v in _stats.items()))
            _stats.clear()


comfy.sample.sample = sample
