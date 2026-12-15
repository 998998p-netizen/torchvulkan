"""Large 3x3 convolutions must not create full-image Winograd transforms."""
import os

import torch
import torch.nn.functional as F
import torchvulkan


def test_large_convolution_bounds_workspace_and_matches_gradients():
    generator = torch.Generator().manual_seed(731)
    x = torch.randn(1, 64, 512, 512, generator=generator).half()
    w = (torch.randn(64, 64, 3, 3, generator=generator) / 24).half()
    b = torch.randn(64, generator=generator).half()
    xd, wd, bd = (v.to('vulkan').requires_grad_() for v in (x, w, b))
    torchvulkan.synchronize()
    baseline = torchvulkan.memory_allocated()
    torchvulkan.reset_peak_memory_stats()
    result = F.conv2d(xd, wd, bd, padding=1)
    torchvulkan.synchronize()
    extra = torchvulkan.max_memory_allocated() - baseline
    # The old U/V/M tensors alone use over 256 MiB. Chunked Winograd needs
    # the 32 MiB output and one 64 MiB chunk of V and M.
    # Emulated FP16 uses the existing FP32 im2col composite instead of
    # implicit convolution/Winograd, so its temporary memory is different.
    if not os.environ.get('TORCHVULKAN_EMULATE') and torchvulkan.get_device_properties().has_fp16:
        assert extra < 128 * 1024 * 1024, f'convolution allocated {extra} extra bytes'

    xc, wc, bc = (v.float().requires_grad_() for v in (x, w, b))
    reference = F.conv2d(xc, wc, bc, padding=1)
    torch.testing.assert_close(result.cpu().float(), reference, rtol=4e-3, atol=4e-3)
    grad = (torch.randn(result.shape, generator=generator) / 512).half()
    result.backward(grad.to('vulkan'))
    reference.backward(grad.float())
    for got, expected in ((xd.grad, xc.grad), (wd.grad, wc.grad), (bd.grad, bc.grad)):
        torch.testing.assert_close(got.cpu().float(), expected, rtol=8e-3, atol=2e-3)


def test_chunked_convolution_matches_cpu():
    # 66,822 tiles of 16 + 48 float32 channels: V and M take 274 MB, so the forward and input-gradient
    # transforms run in chunks of 16,384 tiles, the last one partial and the boundaries inside image rows.
    # Padding 2 gives the input gradient padding 0.
    generator = torch.Generator().manual_seed(733)
    x = torch.randn(1, 16, 515, 513, generator=generator)
    w = torch.randn(48, 16, 3, 3, generator=generator) / 12
    b = torch.randn(48, generator=generator)
    xd, wd, bd = (v.to('vulkan').requires_grad_() for v in (x, w, b))
    torchvulkan.synchronize()
    baseline = torchvulkan.memory_allocated()
    torchvulkan.reset_peak_memory_stats()
    result = F.conv2d(xd, wd, bd, padding=2)
    torchvulkan.synchronize()
    extra = torchvulkan.max_memory_allocated() - baseline
    output = result.numel() * result.element_size()
    # One pass over every tile would add V and M (274 MB) to the output.
    if not os.environ.get('TORCHVULKAN_EMULATE'):
        assert extra < output + 128 * 1024 * 1024, f'convolution allocated {extra} bytes for a {output}-byte output'

    xc, wc, bc = (v.clone().requires_grad_() for v in (x, w, b))
    reference = F.conv2d(xc, wc, bc, padding=2)
    torch.testing.assert_close(result.cpu(), reference, rtol=2e-4, atol=2e-4)
    grad = torch.randn(result.shape, generator=generator) / 512
    result.backward(grad.to('vulkan'))
    reference.backward(grad)
    for got, expected in ((xd.grad, xc.grad), (wd.grad, wc.grad), (bd.grad, bc.grad)):
        torch.testing.assert_close(got.cpu(), expected, rtol=2e-4, atol=2e-4)
