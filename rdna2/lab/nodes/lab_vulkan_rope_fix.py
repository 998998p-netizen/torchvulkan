# comfy_kitchen has no fused rms_rope_split_half kernel for the vulkan device, so it runs the
# eager version: about eight full passes per tensor in float32, several of them broadcasting the
# (1, L, 1, D/2, 2, 2) rotation over batch and heads, which torchvulkan does at under half the speed
# of a same-shape op (~4 ms per call at Anima 1024 vs ~0.6 ms fused on ROCm).
#
# This registers a vulkan-device kernel for comfy_kitchen::rms_rope_split_half that writes the
# rotation as out = x * A + swap_halves(x) * B, with A and B the (…, L, 1, D) coefficient tables, and
# computes in the input dtype (float16): three same-size passes after the norm instead of eight.
# Max error ~1.5x the eager float32 path's, both at float16 rounding level. Broadcasting A and B is
# as fast as a same-shape op with the lab torchvulkan build (binary inner-vectorized mode); on the
# stock wheel it is slower but still beats the eager path.
# Anything else (partial rotary, other layouts or devices) goes to comfy_kitchen's eager kernel.
#
# LAB_ROPE_FIX=off disables it.
import os

import torch

NODE_CLASS_MAPPINGS = {}


def _coefficients(freqs_cis, dtype):
    A = torch.cat((freqs_cis[..., 0, 0], freqs_cis[..., 1, 1]), -1).to(dtype)
    B = torch.cat((freqs_cis[..., 0, 1], freqs_cis[..., 1, 0]), -1).to(dtype)
    return A, B


def _one(x, A, B, scale, epsilon):
    xn = torch.nn.functional.rms_norm(x, (x.shape[-1],), weight=scale, eps=epsilon)
    half = x.shape[-1] // 2
    swapped = torch.cat((xn[..., half:], xn[..., :half]), -1)
    return xn * A + swapped * B


def _supported(q, k, freqs_cis, rot_dim):
    D = q.shape[-1]
    return (q.shape == k.shape and q.dtype == k.dtype and q.dtype in (torch.float16, torch.bfloat16)
            and rot_dim in (0, D) and D % 2 == 0 and freqs_cis.dim() == q.dim() + 2
            and tuple(freqs_cis.shape[-3:]) == (D // 2, 2, 2)
            and torch.broadcast_shapes(freqs_cis.shape[:-3], q.shape[:-1]) == q.shape[:-1])


def _install():
    from comfy_kitchen.backends.eager import rope as eager

    def rms_rope_split_half(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6, rot_dim=0):
        if k_scale is None:
            k_scale = q_scale
        if not _supported(q, k, freqs_cis, rot_dim):
            return eager.rms_rope_split_half(q, k, freqs_cis, q_scale, k_scale, epsilon, rot_dim)
        A, B = _coefficients(freqs_cis, q.dtype)
        return _one(q, A, B, q_scale, epsilon), _one(k, A, B, k_scale, epsilon)

    torch.library.register_kernel("comfy_kitchen::rms_rope_split_half", "privateuseone", rms_rope_split_half)


if os.environ.get("LAB_ROPE_FIX", "on") != "off":
    try:
        import torchvulkan  # noqa: F401
        import comfy_kitchen.backends.eager.rope  # noqa: F401  (defines the op)
    except ImportError:
        pass
    else:
        _install()
