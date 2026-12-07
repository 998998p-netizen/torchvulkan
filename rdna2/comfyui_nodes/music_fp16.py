# ComfyUI custom node: drop this file into ComfyUI/custom_nodes/.
#
# Speeds up two music models on RDNA2 by running their large linear layers in float16. ComfyUI allows only bf16 or
# fp32 for both, RDNA2 has no bf16, so on torchvulkan they compute in fp32, which is much slower than fp16 there.
# Everything not listed below (residual stream, norms, attention, KV cache, sampling) keeps ComfyUI's dtype.
#
# ACE-Step 1.5 diffusion model (DiT and its lyric/timbre/condition encoders, ~4.8B parameters), torchvulkan only:
#   ComfyUI would store its weights in fp32 (19 GB, more than a 16 GB card holds). This loads them as fp16 (10 GB)
#   and keeps compute in fp32, then runs every projection in fp16. Measured (max |value| over a 30 s song):
#   decoder residual 345k, decoder linears' outputs <= 8.1k, encoder.down_proj output 444k. So encoder.down_proj,
#   decoder.o_proj and decoder.down_proj get their input divided by a power of two s first (s from that call's
#   largest input, room for outputs 256x larger) and the fp16 result multiplied by s in fp32; scaling by a power of
#   two is exact. The other projections run in fp16 directly. Only files with "acestep" in their name are affected.
#   ACE-Step's language model (Qwen3-4B) stays in fp32: with this branch's few-row matmul kernel, fp32 is already
#   faster there than fp16 plus the casts and scaling it needs (its residual stream reaches 1.1 million).
#
# YuE2 (language model, then acoustic model), on any device:
#   - Its projections are stored int8, and ComfyUI dequantizes every one of them on every call: per token in the
#     language model. This dequantizes each once per generation to fp16 and runs a plain fp16 linear. Measured
#     ranges: language model residual 16.5k, projections in <= 1,614 / out <= 16,416; acoustic model residual 784,
#     projections in <= 305 / out <= 528. All far enough inside fp16 (max 65,504) that nothing needs scaling.
#   - lm_head (184,704 x 2,048, int8) is dequantized once per generation to the compute dtype (same math as
#     ComfyUI's per-call path, so the same tokens) instead of on every token.
#   - The dequantized copies (~6 GB in all) are kept while ComfyUI keeps the model loaded, so repeated runs don't
#     rebuild them, and freed whenever ComfyUI unloads the model (fully or partly) to make room. ComfyUI's memory
#     accounting doesn't see them, so its own estimate of free VRAM is that much too high while they exist.
#
# Measured on an RX 6900 XT with this branch (20 s YuE2 song; 30 s ACE-Step song):
#   YuE2 55 s first run, 54 s warm (215 s first run without this file; ROCm with it: 72-78 s first, 42 s warm);
#   ACE-Step 26-32 s warm (33 s without it; ROCm 32 s, where this file leaves ACE-Step alone).
# Audio is as clean as fp32: the YuE2 acoustic model in fp16 is 55 dB SNR from fp32 on the same tokens. A sampling
# language model may pick a different token now and then (as it does between any two builds), giving a different
# take of the same song.
#
# MUSIC_FP16=off disables the file. Other models are not touched.
import logging
import os

import torch

NODE_CLASS_MAPPINGS = {}

_PROJ = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "qkv_proj", "gate_up_proj"}
_ACE_SCALED = {"encoder.down_proj", "decoder.o_proj", "decoder.down_proj"}
_HEADROOM = 256.0


def _fp16(forward):
    def run(x, *args, **kwargs):
        if x.dtype == torch.float16:
            return forward(x, *args, **kwargs)
        return forward(x.to(torch.float16), *args, **kwargs).to(x.dtype)
    return run


def _scaled_fp16(forward):
    def run(x, *args, **kwargs):
        amax = x.detach().abs().amax().float()
        s = torch.exp2(torch.ceil(torch.log2(amax * (_HEADROOM / 32768.0)))).clamp_(min=1.0)
        return forward((x * (1.0 / s)).to(torch.float16), *args, **kwargs).to(x.dtype) * s
    return run


def _dequantized(forward, mod, dtype=None):
    """For int8 (QuantizedTensor) weights: dequantize once, to dtype (None: the input's dtype), on the input's
    device, and run a plain linear. Freed by _release() when ComfyUI unloads the model."""
    def run(x, *args, **kwargs):
        target = dtype or x.dtype
        w = getattr(mod, "_music_fp16_w", None)
        if w is None or w.device != x.device or w.dtype != target:
            # like ComfyUI's per-call path: retarget, then dequantize (dequantize() alone returns the stored bf16)
            w = mod.weight.to(dtype=target).dequantize().to(x.device)
            mod._music_fp16_w = w
            mod._music_fp16_b = None if mod.bias is None else mod.bias.to(x.device, target)
        return torch.nn.functional.linear(x, w, mod._music_fp16_b)
    return run


def _release(root):
    n = 0
    for mod in root.modules():
        if hasattr(mod, "_music_fp16_w"):
            del mod._music_fp16_w, mod._music_fp16_b
            n += 1
    if n:
        logging.info(f"music_fp16: freed {n} dequantized weight copies ({type(root).__name__} unloaded)")


def _apply(root, what, scaled=()):
    """Projections (by leaf name) run in fp16; "<top module>.<leaf>" names in scaled get input scaling; int8 weights
    are dequantized once to fp16."""
    from comfy.ops import QuantizedTensor
    if getattr(root, "_music_fp16", False):
        return
    n = s = q = 0
    for name, mod in root.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in _PROJ or not hasattr(mod, "weight"):
            continue
        if isinstance(mod.weight, QuantizedTensor):
            mod.forward = _dequantized(mod.forward, mod, torch.float16)
            q += 1
        if f"{name.split('.')[0]}.{leaf}" in scaled:
            mod.forward = _scaled_fp16(mod.forward)
            s += 1
        else:
            mod.forward = _fp16(mod.forward)
        # ComfyUI's fused paths (e.g. an RMS norm folded into gate_up_proj) read the weight directly and skip
        # forward(); this makes them call the module, i.e. the fp16 forward above
        mod.comfy_force_forward = True
        n += 1
    root._music_fp16 = True
    logging.info(f"music_fp16: {what}: {n} linear layers in float16 ({s} input-scaled, {q} int8 dequantized once)")


def _yue2_head(head):
    from comfy.ops import QuantizedTensor
    if getattr(head, "_music_fp16", False) or not isinstance(head.weight, QuantizedTensor):
        return
    head.forward = _dequantized(head.forward, head)
    head.comfy_force_forward = True
    head._music_fp16 = True


def _patch_yue2():
    try:
        import comfy.text_encoders.yue2 as yue2
    except ImportError:
        return
    model = yue2.YuE2TEModel

    def wrap(fn):
        def run(self, *args, **kwargs):
            _apply(self, "YuE2 language model")
            _yue2_head(self.model.lm_head)
            return fn(self, *args, **kwargs)
        return run
    # generate(): ABC tokens; encode_token_weights(): music tokens and the acoustic model's conditioning
    model.generate = wrap(model.generate)
    model.encode_token_weights = wrap(model.encode_token_weights)


def _patch_diffusion():
    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd

    _load = comfy.sd.load_diffusion_model

    def load_diffusion_model(unet_path, model_options={}, *args, **kwargs):
        if ("acestep" not in os.path.basename(str(unet_path)).lower() or "dtype" in model_options
                or mm.get_torch_device().type != "vulkan"):
            return _load(unet_path, model_options, *args, **kwargs)
        # fp16 weights; ComfyUI would then pick fp16 compute without checking the model's supported dtypes, so
        # make that choice respect them (fp32 here)
        _umc = mm.unet_manual_cast

        def unet_manual_cast(weight_dtype, inference_device, supported_dtypes=(torch.float16, torch.bfloat16, torch.float32)):
            if weight_dtype == torch.float16 and torch.float16 not in supported_dtypes:
                return torch.bfloat16 if torch.bfloat16 in supported_dtypes and mm.should_use_bf16(inference_device) else torch.float32
            return _umc(weight_dtype, inference_device, supported_dtypes)
        mm.unet_manual_cast = unet_manual_cast
        try:
            patcher = _load(unet_path, {**model_options, "dtype": torch.float16}, *args, **kwargs)
        finally:
            mm.unet_manual_cast = _umc
        patcher.model.diffusion_model._music_fp16_ace = True
        return patcher
    comfy.sd.load_diffusion_model = load_diffusion_model

    _sample = comfy.sample.sample

    def sample(model, *args, **kwargs):
        root = model.model.diffusion_model
        kind = type(root).__name__
        if kind == "AceStepConditionGenerationModel" and getattr(root, "_music_fp16_ace", False):
            _apply(root, "ACE-Step 1.5 diffusion model", _ACE_SCALED)
        elif kind == "YuE2":
            _apply(root, "YuE2 acoustic model")
        return _sample(model, *args, **kwargs)
    comfy.sample.sample = sample

    # free the dequantized copies whenever ComfyUI unloads a model (fully or partly) to make room
    _unload = mm.LoadedModel.model_unload

    def model_unload(self, *args, **kwargs):
        root = getattr(self.model, "model", None)
        if isinstance(root, torch.nn.Module):
            _release(root)
        return _unload(self, *args, **kwargs)
    mm.LoadedModel.model_unload = model_unload


if os.environ.get("MUSIC_FP16", "on") != "off":
    _patch_yue2()
    _patch_diffusion()
