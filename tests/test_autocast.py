import warnings

import pytest
import torch
import torchvulkan  # noqa: F401


def test_float32_is_an_autocast_dtype():
    assert torch.float32 in torch.vulkan.get_amp_supported_dtype()


def test_float32_region_inside_float16_autocast():
    # The pattern mixed-precision models use to keep overflow-prone parts (e.g. AdaLN modulation, norms)
    # at full precision: autocast(float32) nested in autocast(float16). Without float32 in the supported
    # list torch disables the inner region with a warning and the linear stays float16.
    linear = torch.nn.Linear(64, 64).half().to("vulkan")
    x = torch.randn(8, 64, dtype=torch.float16, device="vulkan")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with torch.autocast("vulkan", dtype=torch.float16):
            assert linear(x).dtype == torch.float16
            with torch.autocast("vulkan", dtype=torch.float32):
                out = linear(x)
    assert out.dtype == torch.float32
    ref = torch.nn.functional.linear(x.cpu().float(), linear.weight.cpu().float(), linear.bias.cpu().float())
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-4, atol=1e-4)


def test_float32_region_keeps_values_past_float16_range():
    # 400 * 700 = 280000 overflows float16 (max 65504) but not float32.
    a = torch.full((4, 4), 400.0, dtype=torch.float16, device="vulkan")
    w = torch.eye(4, dtype=torch.float16, device="vulkan") * 700
    with torch.autocast("vulkan", dtype=torch.float16), torch.autocast("vulkan", dtype=torch.float32):
        out = a @ w
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    assert out.max().item() == pytest.approx(280000.0)
