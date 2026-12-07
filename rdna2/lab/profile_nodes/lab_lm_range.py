# Lab-only (loaded with bench.py --profile): LAB_LM_RANGE=1 records the largest |value| each kind of
# layer sees while the autoregressive LMs run (ACE-Step 1.5 audio codes, YuE2 ABC/music tokens),
# to decide whether they can run in fp16 (max 65504). Run with LAB_PROFILE_OPS=0.
# Logged per stage as "LAB-RANGE <stage> <kind> in <max |x|> out <max |y|>", kinds = Linear name
# (q_proj, gate_proj, down_proj, ...), "layer" (decoder layer output = residual stream), "norm".
import logging
import os

import torch

NODE_CLASS_MAPPINGS = {}

if os.environ.get("LAB_LM_RANGE") == "1":
    import comfy.text_encoders.ace15
    import comfy.text_encoders.yue2

    PROJ = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "qkv_proj", "gate_up_proj"}

    def _amax(t):
        if isinstance(t, (tuple, list)):
            t = t[0]
        if not isinstance(t, torch.Tensor) or not t.is_floating_point():
            return None
        return t.detach().abs().amax().float()  # stays on the device; read once at the end

    def _probe(root, stage, fn, top=False):
        stats = {}  # kind -> [running max (in, out) on the device, calls]
        hooks = []
        for name, mod in root.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            if leaf in PROJ or isinstance(mod, torch.nn.Linear):  # int8 checkpoints use ComfyUI's MixedPrecisionOps.Linear (not nn.Linear)
                kind = f"{name.split('.')[0]}.{leaf}" if top else leaf
                # ComfyUI's fused linear_input_act paths (norm folded into qkv/gate_up) skip the module call, so
                # hooks wouldn't fire; force the eager module call (same math)
                mod.comfy_force_forward = True
            elif leaf.isdigit() and ".layers." in f".{name}":
                kind = f"{name.split('.')[0]}.layer" if top else "layer"
            elif "norm" in leaf:
                kind = f"{name.split('.')[0]}.norm" if top else "norm"
            else:
                continue

            def hook(m, args, out, kind=kind):
                a, b = _amax(args[0]) if args else None, _amax(out)
                if a is not None and b is not None:
                    v = torch.stack((a, b))  # inf/nan propagate through amax/maximum, so they show up
                    if kind in stats:
                        stats[kind][0] = torch.maximum(stats[kind][0], v)
                        stats[kind][1] += 1
                    else:
                        stats[kind] = [v, 1]
            hooks.append(mod.register_forward_hook(hook))
        try:
            return fn()
        finally:
            for h in hooks:
                h.remove()
            lines = []
            for kind, (m, calls) in sorted(stats.items()):
                m = m.cpu()
                lines.append(f"LAB-RANGE {stage} {kind:10s} in {m[0]:12.1f} out {m[1]:12.1f}  calls {calls}")
            logging.info("\n".join(lines) or f"LAB-RANGE {stage}: no hooks fired")

    _ace = comfy.text_encoders.ace15.sample_manual_loop_no_classes

    def ace_wrapped(model, *args, **kwargs):
        return _probe(model, "ace_lm", lambda: _ace(model, *args, **kwargs))
    comfy.text_encoders.ace15.sample_manual_loop_no_classes = ace_wrapped

    _yue = comfy.text_encoders.yue2.YuE2TEModel._generate

    def yue_wrapped(self, prefix, seed, max_tokens, phase, *args, **kwargs):
        return _probe(self, f"yue2_{phase}", lambda: _yue(self, prefix, seed, max_tokens, phase, *args, **kwargs))
    comfy.text_encoders.yue2.YuE2TEModel._generate = yue_wrapped

    # Diffusion models (ACE-Step 1.5 DiT and its condition encoders, YuE2 acoustic model): LAB_DIT_RANGE=1
    if os.environ.get("LAB_DIT_RANGE") == "1":
        import comfy.sample
        _sample = comfy.sample.sample

        def sample_wrapped(model, *args, **kwargs):
            root = model.model.diffusion_model
            return _probe(root, f"dit:{type(root).__name__}", lambda: _sample(model, *args, **kwargs), top=True)
        comfy.sample.sample = sample_wrapped
