# Lab switch (copied into both lab installs' custom_nodes): LAB_MUSIC_FP16=1 runs the linear layers of the
# autoregressive LMs of ACE-Step 1.5 (Qwen3-4B audio-code LM) and YuE2 (ABC + music tokens, acoustic KV prefill)
# in float16, keeping ComfyUI's compute dtype (fp32 on torchvulkan; bf16 on ROCm) for everything else:
# residual stream, norms, attention, KV cache.
#
# Why not plain fp16: ComfyUI allows only bf16/fp32 for these models, and the Qwen3-4B residual stream reaches
# ~1.13e6 (down_proj input up to 63,905 of fp16's 65,504; measured with lab/profile_nodes/lab_lm_range.py).
# So like the MiniMax H3 node: projections whose inputs/outputs stay small run in fp16 directly; down_proj's
# input is divided by a power of two s computed on the GPU from that call's max |x| (room for outputs
# HEADROOM x larger) and its fp16 result multiplied by s in the compute dtype. Power-of-two scaling is exact.
# The weights are stored fp16, so the per-call cast of every weight to fp32 (the main decode cost on Vulkan)
# disappears.
# LAB_MUSIC_FP16_SCALE_ALL=1 scales every projection (for models whose ranges weren't measured).
import logging
import os

import torch

NODE_CLASS_MAPPINGS = {}

HEADROOM = 256.0
SCALED = {"down_proj"}  # YuE2 qkv_proj/gate_up_proj measured: in <= 44, out <= 54 (fp32 run, 2026-12-06)
PROJ = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "qkv_proj", "gate_up_proj"}


def _fp16(forward):
    def run(x, *args, **kwargs):
        if x.dtype == torch.float16:
            return forward(x, *args, **kwargs)
        return forward(x.to(torch.float16), *args, **kwargs).to(x.dtype)
    return run


def _scaled_fp16(forward, headroom=HEADROOM):
    def run(x, *args, **kwargs):
        amax = x.detach().abs().amax().float()
        s = torch.exp2(torch.ceil(torch.log2(amax * (headroom / 32768.0)))).clamp_(min=1.0)
        return forward((x * (1.0 / s)).to(torch.float16), *args, **kwargs).to(x.dtype) * s
    return run


def _dequantized_fp16(forward, mod):
    """int8 (QuantizedTensor) weights: dequantize to fp16 once, on the weight's device, and run a plain fp16
    linear; ComfyUI would otherwise dequantize every call (per token). Lab only: the fp16 copy lives outside
    ComfyUI's memory accounting."""
    def run(x, *args, **kwargs):
        w = getattr(mod, "_lab_w16", None)
        if w is None or w.device != x.device:
            weight = mod.weight
            # as ComfyUI does per call: retarget, then dequantize (dequantize() alone rounds through the original bf16)
            w = weight.to(dtype=torch.float16).dequantize().to(x.device)
            mod._lab_w16 = w
            mod._lab_b16 = None if mod.bias is None else mod.bias.to(x.device, torch.float16)
        return torch.nn.functional.linear(x, w, mod._lab_b16)
    return run


def apply(root, what, scale_all=False, scale_kinds=None):
    """scale_kinds: set of "<top module>.<leaf>" (e.g. "layers.down_proj") to input-scale; None = SCALED by leaf."""
    from comfy.ops import QuantizedTensor
    if getattr(root, "_lab_music_fp16", False):
        return
    scale_all = scale_all or os.environ.get("LAB_MUSIC_FP16_SCALE_ALL") == "1"
    n = s = q = 0
    for name, mod in root.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in PROJ or not hasattr(mod, "weight"):
            continue  # lm_head, embeddings, anything unmeasured keep ComfyUI's dtype
        if isinstance(mod.weight, QuantizedTensor):
            mod.forward = _dequantized_fp16(mod.forward, mod)
            q += 1
        if scale_kinds is not None:
            scaled = scale_all or f"{name.split('.')[0]}.{leaf}" in scale_kinds
        else:
            scaled = scale_all or leaf in SCALED
        if scaled:
            mod.forward = _scaled_fp16(mod.forward)
            s += 1
        else:
            mod.forward = _fp16(mod.forward)
        # ComfyUI's fused paths (linear_input_act: rms_norm folded into gate_up_proj, residual adds) read the
        # weight directly and skip forward(); this makes them call the module, i.e. the fp16 forward above
        mod.comfy_force_forward = True
        n += 1
    root._lab_music_fp16 = True
    logging.info(f"lab_music_fp16: {what}: {n} linears in float16 ({s} with input scaling, {q} int8 dequantized once)")


def head_once(mod):
    """LAB_YUE2_HEAD=1: YuE2's lm_head (184,704 x 2048, int8) is dequantized by ComfyUI on every token. Dequantize it
    once, to the compute dtype (same math as the per-call path, so the same tokens)."""
    from comfy.ops import QuantizedTensor
    if getattr(mod, "_lab_head", False) or not isinstance(mod.weight, QuantizedTensor):
        return

    def run(x, *args, **kwargs):
        w = getattr(mod, "_lab_w", None)
        if w is None or w.device != x.device or w.dtype != x.dtype:
            w = mod.weight.to(dtype=x.dtype).dequantize().to(x.device)
            mod._lab_w = w
            mod._lab_b = None if mod.bias is None else mod.bias.to(x.device, x.dtype)
        return torch.nn.functional.linear(x, w, mod._lab_b)
    mod.forward = run
    mod.comfy_force_forward = True
    mod._lab_head = True
    logging.info("lab_music_fp16: YuE2 lm_head dequantized once")


def multinomial_nosync(p, num_samples, replacement=False, *, generator=None, out=None):
    """LAB_YUE2_NOSYNC=1: torchvulkan's multinomial reads its input checks back to the host, a full GPU sync per
    token. For one draw it computes argmax(p / Exp(1)); this is the same computation (same random draws) without
    the checks."""
    if num_samples != 1 or replacement or out is not None or p.device.type in ("cpu", "cuda"):
        return torch._C._VariableFunctions.multinomial(p, num_samples, replacement, generator=generator, out=out) if out is not None \
            else torch._C._VariableFunctions.multinomial(p, num_samples, replacement, generator=generator)
    return (p / torch.empty_like(p).exponential_(1, generator=generator)).argmax(-1, keepdim=True)


if os.environ.get("LAB_MUSIC_FP16") == "1":
    import comfy.text_encoders.ace15
    import comfy.text_encoders.yue2

    _ace = comfy.text_encoders.ace15.sample_manual_loop_no_classes

    def ace_lm(model, *args, **kwargs):
        apply(model, "ACE-Step 1.5 LM")
        return _ace(model, *args, **kwargs)
    comfy.text_encoders.ace15.sample_manual_loop_no_classes = ace_lm

    Y = comfy.text_encoders.yue2.YuE2TEModel
    _gen, _acoustic = Y._generate, Y._acoustic_conditioning

    # LAB_YUE2_NOSCALE=1: no input scaling on YuE2's down_proj either. Measured (2026-12-06, every prompt/phase the
    # same): down_proj in <= 1614, out <= 16416 (4x under fp16's 65504; the per-call scale only ever kicked in for
    # that one outlier channel). Saves ~9 small ops per layer per token.
    def yue2_apply(self):
        apply(self, "YuE2 LM", scale_kinds=set() if os.environ.get("LAB_YUE2_NOSCALE") == "1" else None)

    # LAB_YUE2_LM_FP16=1: token sampling (ABC + music phases) computes the whole LM in fp16 -- residual stream,
    # norms, rope, attention, KV cache -- instead of fp32: residual <= 16.5k (4x under fp16 max). Drops the fp16<->fp32
    # casts around every projection. Logits are cast to fp32 by distribution() as before. The acoustic-conditioning
    # prefill (KV handed to the acoustic model) keeps the original dtype.
    def gen(self, *args, **kwargs):
        yue2_apply(self)
        if os.environ.get("LAB_YUE2_LM_FP16") == "1":
            if "dtype" in kwargs:
                kwargs["dtype"] = torch.float16
            else:
                args = args[:4] + (torch.float16,) + args[5:]
        if os.environ.get("LAB_YUE2_HEAD") == "1":
            head_once(self.model.lm_head)
        if os.environ.get("LAB_YUE2_NOSYNC") != "1":
            return _gen(self, *args, **kwargs)
        multinomial = torch.multinomial
        torch.multinomial = multinomial_nosync
        try:
            return _gen(self, *args, **kwargs)
        finally:
            torch.multinomial = multinomial

    def acoustic(self, *args, **kwargs):
        yue2_apply(self)
        return _acoustic(self, *args, **kwargs)
    Y._generate, Y._acoustic_conditioning = gen, acoustic


# LAB_ACE_DIT_FP16=1: the ACE-Step 1.5 diffusion model (DiT + lyric/timbre/condition encoders, ~4.8B params).
# ComfyUI allows only bf16/fp32 for it, so on torchvulkan it stores 19 GB of fp32 weights (5.5 GB don't fit on a
# 16 GB card). This loads its weights as fp16 (10 GB) while keeping compute in a supported dtype (fp32 on
# torchvulkan, bf16 where available): ComfyUI's unet_manual_cast would otherwise pick pure fp16 compute for fp16
# weights without checking the model's supported dtypes. Then the projections run in fp16 like the LMs.
# Every projection is input-scaled (LAB_ACE_DIT_SCALED=all, default) until ranges are measured; or a comma list
# of kinds ("layers.down_proj,...") to scale only those.
if os.environ.get("LAB_ACE_DIT_FP16") == "1":
    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd

    _load = comfy.sd.load_diffusion_model

    def load_diffusion_model(unet_path, model_options={}, *args, **kwargs):
        if "acestep" not in os.path.basename(str(unet_path)).lower() or "dtype" in model_options:
            return _load(unet_path, model_options, *args, **kwargs)
        _umc = mm.unet_manual_cast

        def unet_manual_cast(weight_dtype, inference_device, supported_dtypes=(torch.float16, torch.bfloat16, torch.float32)):
            if weight_dtype == torch.float16 and torch.float16 not in supported_dtypes:
                return torch.bfloat16 if torch.bfloat16 in supported_dtypes and mm.should_use_bf16(inference_device) else torch.float32
            return _umc(weight_dtype, inference_device, supported_dtypes)
        mm.unet_manual_cast = unet_manual_cast
        try:
            return _load(unet_path, {**model_options, "dtype": torch.float16}, *args, **kwargs)
        finally:
            mm.unet_manual_cast = _umc
    comfy.sd.load_diffusion_model = load_diffusion_model

    _sample = comfy.sample.sample

    def sample(model, *args, **kwargs):
        root = model.model.diffusion_model
        if type(root).__name__ == "AceStepConditionGenerationModel":
            scaled = os.environ.get("LAB_ACE_DIT_SCALED", "all")
            apply(root, "ACE-Step 1.5 DiT", scale_all=scaled == "all", scale_kinds=set(scaled.split(",")))
        return _sample(model, *args, **kwargs)
    comfy.sample.sample = sample


# LAB_YUE2_DIT_FP16=1: YuE2's acoustic model (28 Qwen3-style layers, int8 convrot projections). ComfyUI dequantizes
# every projection on every step and computes in fp32 on torchvulkan (bf16/fp32 only). Measured ranges (fp32 run,
# 2026-12-06, lab/logs/yue2_dit_range.txt): residual <= 784, qkv in 42 / out 46, o_proj out 119, gate_up out 26,
# down_proj in 305 / out 528 -- far inside fp16, so every projection runs plain fp16 (no input scaling), from an fp16
# copy dequantized once. Norms, attention and the residual stream keep the compute dtype.
if os.environ.get("LAB_YUE2_DIT_FP16") == "1":
    import comfy.sample

    _sample_y = comfy.sample.sample

    def sample_yue2(model, *args, **kwargs):
        root = model.model.diffusion_model
        if type(root).__name__ == "YuE2":
            apply(root, "YuE2 acoustic DiT", scale_kinds=set())
        return _sample_y(model, *args, **kwargs)
    comfy.sample.sample = sample_yue2
