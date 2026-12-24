"""Run a kohya sd-scripts training script on torchvulkan.

    cd sd-scripts
    venv/bin/python /path/to/torchvulkan/rdna2/sd-scripts/sdscripts_vulkan.py anima_train_network.py [sd-scripts args...]

Run it with plain python, not `accelerate launch`: one process, no distributed setup. Tested with
anima_train_network.py (LoRA, --mixed_precision fp16, --gradient_checkpointing).

What it changes, all inside this process:
  - accelerate's default device becomes vulkan, and its GradScaler torch.amp.GradScaler("vulkan").
  - sd-scripts' clean_memory_on_device and synchronize_device handle the vulkan device.
  - Anima's transformer blocks wait for the GPU after each block, so a training step is never one
    multi-second GPU submission. On Linux, amdgpu resets the GPU after a 2 s submission, which can
    hang the desktop. VK_BLOCK_SYNC=0 turns this off.
  - On a torchvulkan without float32 in its autocast dtype list (0.3.x releases), it adds it, so
    Anima's float32 autocast regions aren't silently run in float16 (NaN loss from the first step).
"""
import os
import runpy
import sys

import torch
import torchvulkan  # noqa: F401  registers the "vulkan" device

import accelerate.accelerator
import accelerate.state

VK = torch.device("vulkan")

# accelerate checks fp16 mixed precision against a device tuple written inside Accelerator.__init__
if 'supported_device = ("vulkan",' not in open(accelerate.accelerator.__file__).read():
    sys.exit(f'Add "vulkan" to accelerate\'s fp16 device list first:\n'
             f'  sed -i \'s/supported_device = ("xpu",/supported_device = ("vulkan", "xpu",/\' {accelerate.accelerator.__file__}')

if torch.float32 not in torch.vulkan.get_amp_supported_dtype():
    _amp_dtypes = torch.vulkan.get_amp_supported_dtype
    torch.vulkan.get_amp_supported_dtype = lambda: _amp_dtypes() + [torch.float32]

accelerate.state.PartialState.default_device = property(lambda self: VK)
accelerate.accelerator.get_grad_scaler = lambda distributed_type=None, **kw: torch.amp.GradScaler("vulkan", **kw)

script = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.dirname(script))

from library import device_utils  # noqa: E402

_clean, _sync = device_utils.clean_memory_on_device, device_utils.synchronize_device


def clean_memory_on_device(device):
    _clean(device)
    if device is not None and torch.device(device).type == "vulkan":
        torch.vulkan.empty_cache()


def synchronize_device(device):
    _sync(device)
    if device is not None and torch.device(device).type == "vulkan":
        torch.vulkan.synchronize()


device_utils.clean_memory_on_device = clean_memory_on_device
device_utils.synchronize_device = synchronize_device

if os.environ.get("VK_BLOCK_SYNC", "1") != "0":
    from library import anima_models

    _forward = anima_models.Block._forward

    def _forward_synced(self, *args, **kwargs):
        out = _forward(self, *args, **kwargs)
        torch.vulkan.synchronize()
        return out

    anima_models.Block._forward = _forward_synced

print(f"[sdscripts_vulkan] {torch.vulkan.get_device_name(0)}, block sync {os.environ.get('VK_BLOCK_SYNC', '1')}", flush=True)
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
