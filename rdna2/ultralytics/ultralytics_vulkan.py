"""Run Ultralytics YOLO (8.4) on torchvulkan's "vulkan" torch device, for predict and train.

    import torchvulkan, ultralytics_vulkan
    from ultralytics import YOLO
    ultralytics_vulkan.patch()                 # before building the model
    model = YOLO("yolo11n.pt")
    ultralytics_vulkan.fix_amp_scaler(model)   # only needed for amp=True (Ultralytics' default)
    model.train(data="coco8.yaml", device="vulkan")

Tested with Ultralytics 8.4.235; the code paths below are unchanged on main 8975cd8 (8.4.240). Ultralytics
doesn't support out-of-tree PyTorch devices: the report of both issues, ultralytics/ultralytics#27770, was closed
as not planned. Recheck these workarounds when Ultralytics changes its trainer.

Why patch() is needed:
  - Ultralytics reserves the device string "vulkan[:N]" for NCNN's Vulkan compute (nn/backends/ncnn.py), so
    select_device("vulkan") returns the string unchanged instead of a torch.device.
  - The predictor then calls self.device.type on that string; predict works only when given torch.device("vulkan").
  - The trainer turns any device back into a string with parse_device() before select_device()
    (engine/trainer.py:157-159), so training fails with either form:
    AttributeError: 'str' object has no attribute 'type'. Any out-of-tree torch device hits the same path.
  patch() makes select_device return torch.device for "vulkan" strings: in ultralytics.utils.torch_utils (where
  modules imported later pick it up) and in every Ultralytics module already imported. Side effect: an exported
  NCNN model given device="vulkan" then runs on the CPU, because NCNN only takes the string. It returns a function
  that undoes the patch.

Why fix_amp_scaler() is needed: see its docstring.
"""
import sys

import torch


def patch():
    import ultralytics.utils.torch_utils as torch_utils  # pyright: ignore[reportMissingImports]

    original = torch_utils.select_device
    if getattr(original, "_torchvulkan_original", None) is not None:
        return lambda: None  # already patched

    def select_device(device="", *args, **kwargs):
        out = original(device, *args, **kwargs)
        return torch.device(out) if isinstance(out, str) and out.startswith("vulkan") else out

    setattr(select_device, "_torchvulkan_original", original)
    patched = [m for name, m in list(sys.modules.items())
               if name.startswith("ultralytics") and getattr(m, "select_device", None) is original]
    for m in patched:
        setattr(m, "select_device", select_device)

    def undo():  # also the modules imported while patched, which took the patched function from torch_utils
        for name, m in list(sys.modules.items()):
            if name.startswith("ultralytics") and getattr(m, "select_device", None) is select_device:
                setattr(m, "select_device", original)

    return undo


def fix_amp_scaler(model):
    """AMP on a Vulkan device: Ultralytics' trainer builds torch.amp.GradScaler("cuda") for every device
    but XPU (engine/trainer.py:435). On a CPU-only torch build, as torchvulkan uses, that scaler warns "CUDA is not
    available" and disables itself, so amp=True trains fp16 autocast without loss scaling. This adds a callback to
    `model` (a YOLO) that swaps in GradScaler(<the trainer's device type>) after the trainer's setup, when AMP is on.
    """
    def swap(trainer):
        dev = trainer.device.type
        if trainer.amp and trainer.args.amp != "bf16" and getattr(trainer.scaler, "_device", dev) != dev:
            trainer.scaler = torch.amp.GradScaler(dev, enabled=True)

    model.add_callback("on_pretrain_routine_end", swap)
