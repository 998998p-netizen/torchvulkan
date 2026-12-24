"""Correctness sweep and timing for the lab GEMV kernel (torchvulkan lab/gemv: matmuls with M <= 8).

    python gemv_check.py check            # every case vs a CPU float64 reference; prints failures and a summary
    python gemv_check.py time [--iters N] # decode shapes (Qwen3-4B, YuE2 3B), both weight layouts
    --dtypes f16,bf16,f32                 # the default is all three
    --shard 0/3                           # check: every third case from the first (lavapipe is slow in fp16)

Run once with TORCHVULKAN_GEMV=0 (old kernels) and once without, and compare.
Small tensors only (< 300 MB). Syncs after every op: an unsynced loop can pack work into one long submission and
trip the GPU job watchdog (upstream #105)."""
import itertools
import os
import sys
import time

import torch
import torch.nn.functional as F
import torchvulkan

DEV = "vulkan"
sync = torchvulkan.synchronize
TOL = {torch.float16: 3e-3, torch.bfloat16: 4e-3, torch.float32: 2e-5}
NAMES = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32}
DTYPES = [NAMES[n] for n in (sys.argv[sys.argv.index("--dtypes") + 1] if "--dtypes" in sys.argv else "f16,bf16,f32").split(",")]


SHARD, SHARDS = map(int, sys.argv[sys.argv.index("--shard") + 1].split("/")) if "--shard" in sys.argv else (0, 1)


def err(out, ref):
    out = out.to("cpu", torch.float64)
    scale = ref.abs().max().item() or 1.0
    return (out - ref).abs().max().item() / scale


def rnd(*shape, dtype=torch.float64):
    return torch.randn(*shape, dtype=dtype)


def cases():
    """(name, fn(dtype) -> (device result, float64 reference))"""
    def linear(m, k, n, bias, layout, lead=()):
        def run(dt):
            x = rnd(*lead, m, k)
            w = rnd(n, k) * k ** -0.5
            b = rnd(n) if bias else None
            xd = x.to(dt).to(DEV)
            wd = w.to(dt).to(DEV)
            if layout == "nmajor":  # the linear-fix layout: w.t() contiguous
                wd = wd.t().contiguous().t()
            bd = b.to(dt).to(DEV) if bias else None
            ref = F.linear(x.to(dt).double(), w.to(dt).double(), b.to(dt).double() if bias else None)
            out = F.linear(xd, wd, bd)
            return out, ref
        return run

    def addmm(m, k, n, alpha, beta, bias_shape):
        def run(dt):
            a, bm, c = rnd(m, k), rnd(k, n) * k ** -0.5, rnd(*bias_shape)
            a, bm, c = (t.to(dt).double() for t in (a, bm, c))
            out = torch.addmm(c.to(dt).to(DEV), a.to(dt).to(DEV), bm.to(dt).to(DEV), beta=beta, alpha=alpha)
            return out, torch.addmm(c, a, bm, beta=beta, alpha=alpha)
        return run

    def bmm(batch, m, k, n, b_t):
        def run(dt):
            a, bm = rnd(batch, m, k), rnd(batch, k, n) * k ** -0.5
            a, bm = a.to(dt).double(), bm.to(dt).double()
            bd = bm.to(dt).to(DEV)
            if b_t:
                bd = bm.transpose(1, 2).contiguous().to(dt).to(DEV).transpose(1, 2)
            return torch.bmm(a.to(dt).to(DEV), bd), torch.bmm(a, bm)
        return run

    def misaligned(m, k, n):
        # x sliced one element in: rows are 2 or 4 bytes off 16 -> must fall back to the old kernels and stay right
        def run(dt):
            x, w = rnd(m, k + 1), rnd(n, k) * k ** -0.5
            x, w = x.to(dt).double(), w.to(dt).double()
            xd = x.to(dt).to(DEV)[:, 1:]
            return F.linear(xd, w.to(dt).to(DEV)), F.linear(x[:, 1:], w)
        return run

    def gelu(m, k, n):
        def run(dt):
            a, bm, c = rnd(m, k), rnd(k, n) * k ** -0.5, rnd(n)
            a, bm, c = a.to(dt).double(), bm.to(dt).double(), c.to(dt).double()
            out = torch._addmm_activation(c.to(dt).to(DEV), a.to(dt).to(DEV), bm.to(dt).to(DEV), use_gelu=True)
            return out, F.gelu(torch.addmm(c, a, bm))
        return run

    for m, (k, n) in itertools.product(range(1, 10), [(8, 1), (8, 8), (64, 7), (64, 100), (136, 24), (2560, 1024), (2560, 4096), (4096, 2560), (9728, 2560), (2560, 9728)]):
        for layout in ("kmajor", "nmajor"):
            if layout == "nmajor" and n % 8:
                continue
            yield f"linear m={m} k={k} n={n} {layout}", linear(m, k, n, False, layout)
        if k <= 2560 and n <= 4096:
            yield f"linear+bias m={m} k={k} n={n}", linear(m, k, n, True, "kmajor")
            yield f"linear+bias m={m} k={k} n={n} nmajor", linear(m, k, n, True, "nmajor") if n % 8 == 0 else linear(m, k, n, True, "kmajor")
    for lead in [(1,), (2,), (1, 1)]:
        yield f"linear 3d lead={lead}", linear(1, 2560, 1024, True, "kmajor", lead)
    for m, n in [(1, 1000), (2, 2048), (5, 9)]:
        for alpha, beta, bias_shape in [(1.0, 1.0, (n,)), (0.5, 2.0, (m, n)), (2.0, 0.0, (n,)), (1.0, 1.0, (m, 1))]:
            yield f"addmm m={m} n={n} a={alpha} b={beta} bias={bias_shape}", addmm(m, 512, n, alpha, beta, bias_shape)
    for batch, m, k, n, b_t in [(3, 1, 128, 64, False), (3, 1, 128, 64, True), (8, 2, 64, 1000, False), (32, 1, 128, 333, True), (16, 1, 333, 64, False)]:
        yield f"bmm b={batch} m={m} k={k} n={n} bT={b_t}", bmm(batch, m, k, n, b_t)
    for m, k, n in [(1, 64, 64), (2, 2560, 1024), (3, 63, 17)]:
        yield f"misaligned m={m} k={k} n={n}", misaligned(m, k, n)
        yield f"gelu m={m} k={k} n={n}", gelu(m, k, n)
    yield "odd k=2562 m=1", linear(1, 2562, 512, True, "kmajor")
    yield "odd n=4097 m=2 kmajor", linear(2, 512, 4097, False, "kmajor")


def special_values(dt):
    """inf, NaN, overflow, signed zero and rounding ties through a one-hot row: the exact values the CPU gives, both layouts"""
    fi = torch.finfo(dt)
    one = 1.0 + fi.eps  # one ulp above 1; its products with 1 + eps and 1 + 3 eps need rounding
    vals = torch.tensor([float("inf"), -float("inf"), float("nan"), fi.max, -fi.max, 0.0, -0.0, 1.0, one, 1 + 3 * fi.eps, -one, 0.1, fi.tiny, 3e-3, 7.0, 1e4])
    bad = 0
    for layout, scale, m in itertools.product(("kmajor", "nmajor"), (1.0, one, 1 + 3 * fi.eps, 2.0), (1, 2)):
        w = torch.zeros(16, 8, dtype=dt)
        w[:, 3] = vals.to(dt)
        x = torch.zeros(m, 8, dtype=dt)
        x[:, 3] = scale
        wd = w.to(DEV)
        if layout == "nmajor":
            wd = wd.t().contiguous().t()
        out = F.linear(x.to(DEV), wd).cpu()
        ref = (x.double()[:, 3:4] * w.double()[:, 3]).float().to(dt)  # 16-bit products are exact in float32
        if not torch.allclose(out, ref, rtol=0 if dt != torch.float32 else 1e-7, atol=0, equal_nan=True):
            bad += 1
            print(f"FAIL special values {dt} {layout} scale={scale} m={m}:\n  got {out[0].tolist()}\n  ref {ref[0].tolist()}")
    return bad


def check():
    torch.manual_seed(0)
    worst, fails, total = {}, 0, 0
    for i, (name, run) in enumerate(cases()):
        if i % SHARDS != SHARD:
            continue
        for dt in DTYPES:
            out, ref = run(dt)
            sync()
            e = err(out, ref)
            total += 1
            bad = not (e <= TOL[dt]) or out.shape != ref.shape
            worst[dt] = max(worst.get(dt, 0.0), e)
            if bad:
                fails += 1
                print(f"FAIL {name} {dt}: rel err {e:.3g} shape {tuple(out.shape)} vs {tuple(ref.shape)}")
    for dt in DTYPES:
        bad = special_values(dt)
        fails, total = fails + bad, total + 16
    print(f"gemv={os.environ.get('TORCHVULKAN_GEMV', 'on')}: {total - fails}/{total} ok; worst rel err " +
          ", ".join(f"{str(d).split('.')[-1]} {e:.3g}" for d, e in worst.items()))
    return fails == 0


# decode linears: Qwen3-4B (ACE-Step LM; M = 2 with CFG) and YuE2 3B (M = 1, merged qkv / gate_up)
SHAPES = {"qwen q 4096x2560": (4096, 2560), "qwen kv 1024x2560": (1024, 2560), "qwen o 2560x4096": (2560, 4096),
          "qwen gate/up 9728x2560": (9728, 2560), "qwen down 2560x9728": (2560, 9728),
          "yue2 qkv 5120x3072": (5120, 3072), "yue2 gate_up 16384x3072": (16384, 3072), "yue2 down 3072x8192": (3072, 8192)}


def timing(iters):
    torch.manual_seed(0)
    w = torch.randn(1024, 1024, device=DEV)
    t0 = time.time()
    while time.time() - t0 < 0.5:  # clocks up
        w @ w
        sync()
    print(f"gemv={os.environ.get('TORCHVULKAN_GEMV', 'on')}  (us per call, synced each call)")
    for m in (1, 2, 4, 8):
        for name, (n, k) in SHAPES.items():
            row = [f"M={m} {name:24s}"]
            for dt, layout in [(d, l) for d in DTYPES for l in ("kmajor", "nmajor") if d != torch.float32 or l == "kmajor"]:
                x = torch.randn(m, k, device=DEV, dtype=dt)
                wd = (torch.randn(n, k, dtype=dt) * k ** -0.5).to(DEV)
                if layout == "nmajor":
                    wd = wd.t().contiguous().t()
                for _ in range(3):
                    F.linear(x, wd)
                    sync()
                t = time.perf_counter()
                for _ in range(iters):
                    F.linear(x, wd)
                    sync()
                us = (time.perf_counter() - t) / iters * 1e6
                gbs = n * k * x.element_size() / (us * 1e-6) / 1e9
                row.append(f"{str(dt).split('.')[-1]}/{layout} {us:7.1f} ({gbs:4.0f} GB/s)")
                del wd
            print("  ".join(row), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        sys.exit(0 if check() else 1)
    iters = int(sys.argv[sys.argv.index("--iters") + 1]) if "--iters" in sys.argv else 30
    timing(iters)
