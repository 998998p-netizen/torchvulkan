# ComfyUI custom node: drop this file into ComfyUI/custom_nodes/.
#
# Anima (and other models built on Cosmos Predict2) normalize and rotate q and k with comfy_kitchen's
# rms_rope_split_half op. comfy_kitchen has no fused kernel for it on the vulkan device, so it runs its eager
# version: about eight full passes per tensor in float32, several of them broadcasting the rotation table
# over batch and heads (~4 ms per call at Anima 1024², against ~0.6 ms for the fused kernel on ROCm).
#
# This registers a vulkan-device version that writes the rotation as out = x * A + swap_halves(x) * B, with
# A and B built from the same rotation table, and computes in the input dtype (float16): three same-size passes
# after the norm instead of eight. Anima 1024² on an RX 6900 XT with the rdna2/combined build: ~1.46 s/step
# without this file, ~1.36 with it. Its largest error against a float64 reference is at most ~1.7x the
# eager version's, both at float16 rounding level.
# Only full-width rotation of float16/bfloat16 q and k with matching shapes is rerouted; anything else (partial
# rotary as in MiniMax H3, other dtypes or layouts, other devices) uses comfy_kitchen's own kernel.
#
# TORCHVULKAN_ROPE_FIX=off disables the file. Remove it once comfy_kitchen has a vulkan kernel for this op.
import logging
import os

import torch

NODE_CLASS_MAPPINGS = {}


def _coefficients(freqs_cis, dtype):
    # freqs_cis[..., i, j] is the 2x2 rotation per frequency: first half' = x0 * f00 + x1 * f01,
    # second half' = x1 * f11 + x0 * f10 (x0, x1 = first and second half of the head dimension).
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
    logging.info("vulkan_rope_fix: rms_rope_split_half has a vulkan kernel")


if os.environ.get("TORCHVULKAN_ROPE_FIX", "on") != "off":
    try:
        import torchvulkan  # noqa: F401
        import comfy_kitchen.backends.eager.rope  # noqa: F401  (defines the op)
    except ImportError:
        logging.warning("vulkan_rope_fix: torchvulkan or comfy_kitchen is missing; nothing to do")
    else:
        _install()
