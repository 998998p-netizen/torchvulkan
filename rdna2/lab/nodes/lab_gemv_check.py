"""Lab check (LAB_GEMV_CHECK=1): every matmul with at most 8 rows on the vulkan device, float16 or float32, is
recomputed on the CPU in float64 from the same inputs (F.linear, torch.matmul/mm/bmm/addmm/baddbmm wrapped), and its error logged per call signature (op, dtypes, shapes,
strides, 16-byte alignment, bias). Run with TORCHVULKAN_GEMV=0 and =1 to compare the old kernels' error with the GEMV
kernel's on the same calls. Checks the first CHECKS calls of each signature; counts the rest. Slow; lab only."""
import atexit
import logging
import os

import torch
import torch.nn.functional as F

CHECKS = int(os.environ.get("LAB_GEMV_CHECK_N", "3"))
stats = {}  # signature -> [calls, checked, worst rel err, worst row rel err]


def _on_vulkan(t):
    return isinstance(t, torch.Tensor) and t.device.type not in ("cpu", "cuda", "meta")


def _desc(t):
    return f"{tuple(t.shape)}/{tuple(t.stride())}/a{t.data_ptr() % 16}" if isinstance(t, torch.Tensor) else repr(t)


def _rows(name, args):
    a = args[1] if name in ("addmm", "baddbmm") else args[0]
    if name == "linear":
        return a.numel() // max(a.shape[-1], 1)
    return a.shape[-2] if a.dim() >= 2 else 1


def _wrap(name, fn):
    def run(*args, **kwargs):
        out = fn(*args, **kwargs)
        try:
            a = args[1] if name in ("addmm", "baddbmm") else args[0]
            if not (_on_vulkan(a) and type(a) is torch.Tensor and a.dtype in (torch.float16, torch.float32) and _rows(name, args) <= 8):
                return out
            tensors = [x for x in args if isinstance(x, torch.Tensor)] + [v for v in kwargs.values() if isinstance(v, torch.Tensor)]
            if any(type(x) is not torch.Tensor for x in tensors):
                return out
            sig = f"{name} {str(a.dtype)[6:]} " + " ".join(_desc(x) for x in args) + (f" {sorted(kwargs)}" if kwargs else "")
            s = stats.setdefault(sig, [0, 0, 0.0, 0.0])
            s[0] += 1
            if s[1] >= CHECKS:
                return out
            s[1] += 1
            cpu = lambda x: x.detach().to("cpu", torch.float64) if isinstance(x, torch.Tensor) else x
            ref = fn(*[cpu(x) for x in args], **{k: cpu(v) for k, v in kwargs.items()})
            got = out.detach().to("cpu", torch.float64)
            diff = (got - ref).abs()
            scale = ref.abs().max().item() or 1.0
            rows = ref.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
            bad = not torch.isfinite(got).all().item() and torch.isfinite(ref).all().item()
            s[2] = max(s[2], float("inf") if bad else diff.max().item() / scale)
            s[3] = max(s[3], float("inf") if bad else (diff / rows).max().item())
        except Exception as e:  # never break the run
            stats.setdefault(f"{name} CHECK FAILED {type(e).__name__}: {e}"[:200], [0, 0, 0.0, 0.0])[0] += 1
        return out
    return run


def _report():
    mode = os.environ.get("TORCHVULKAN_GEMV", "on")
    for sig, (calls, checked, err, row_err) in sorted(stats.items(), key=lambda kv: -kv[1][3]):
        logging.info(f"LAB-GEMV gemv={mode} calls {calls:6d} checked {checked} rel err {err:.3g} worst row {row_err:.3g}  {sig}")
    logging.info(f"LAB-GEMV gemv={mode} {len(stats)} signatures")


if os.environ.get("LAB_GEMV_CHECK") == "1":
    import execution

    F.linear = _wrap("linear", F.linear)
    for _n in ("matmul", "mm", "bmm", "addmm", "baddbmm"):
        setattr(torch, _n, _wrap(_n, getattr(torch, _n)))
    _execute = execution.PromptExecutor.execute

    def execute(self, *a, **k):
        r = _execute(self, *a, **k)
        _report()
        return r

    execution.PromptExecutor.execute = execute
    atexit.register(_report)
    logging.info("lab_gemv_check: checking matmuls with M <= 8 against float64")

NODE_CLASS_MAPPINGS = {}
