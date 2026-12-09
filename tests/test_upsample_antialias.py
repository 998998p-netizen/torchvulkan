import pytest
import torch
import torch.nn.functional as F
import torchvulkan  # noqa: F401

# The CPU has no float16/bfloat16 antialiased resampling, so OpInfo only lists float32/float64 for it and
# test_pytorch_ops never runs these dtypes. CUDA does support them (SAM3's mask prompts take this path in
# float16), so they are checked here against the CPU in float32.

SIZES = [((2, 3, 64, 48), (23, 17)), ((2, 3, 16, 12), (40, 30)), ((1, 1, 288, 288), (256, 256))]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
@pytest.mark.parametrize("in_shape,out_size", SIZES)
def test_antialias_low_precision_matches_float32(dtype, mode, in_shape, out_size):
    x = torch.randn(in_shape).to(dtype)
    out = F.interpolate(x.to("vulkan"), size=out_size, mode=mode, align_corners=False, antialias=True)
    assert out.dtype == dtype
    ref = F.interpolate(x.float(), size=out_size, mode=mode, align_corners=False, antialias=True)
    torch.testing.assert_close(out.cpu(), ref.to(dtype), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
def test_antialias_low_precision_backward(dtype, mode):
    x = torch.randn(2, 3, 32, 24).to(dtype)
    grad = torch.randn(2, 3, 13, 11).to(dtype)
    xv = x.to("vulkan").requires_grad_()
    F.interpolate(xv, size=(13, 11), mode=mode, antialias=True).backward(grad.to("vulkan"))
    xr = x.float().requires_grad_()
    F.interpolate(xr, size=(13, 11), mode=mode, antialias=True).backward(grad.float())
    assert xv.grad.dtype == dtype
    torch.testing.assert_close(xv.grad.cpu(), xr.grad.to(dtype), atol=1e-2, rtol=1e-2)
