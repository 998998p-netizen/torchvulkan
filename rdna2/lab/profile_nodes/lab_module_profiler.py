# Lab-only, loaded with bench.py --profile; active when LAB_PROFILE_MODULES=1 (set LAB_PROFILE_OPS=0 for GGUF models,
# whose tensor subclass the per-op hook breaks). Times diffusion-model submodules with forward hooks and a device sync
# on both sides, summed over blocks by name pattern ("blocks.*.attn.qkv_proj"). Syncing serializes the GPU: compare
# where time goes, not absolute speed.
import collections
import logging
import os
import re
import time

import torch
import comfy.sample

NODE_CLASS_MAPPINGS = {}

try:
    import torchvulkan  # noqa: F401
    _sync = torch.vulkan.synchronize
except ImportError:
    _sync = torch.cuda.synchronize

_prev_sample = comfy.sample.sample


def _pattern(name):
    return re.sub(r"\.\d+(?=\.|$)", ".*", name)


PATTERNS = {"1": r"blocks\.\d+", "2": r"blocks\.\d+\.(attn\.qkv_proj|attn\.out_proj|mlp\.fc1|mlp\.fc2)"}


def _sync_blocks(model, *args, **kwargs):
    # LAB_SYNC_BLOCKS=1: wait for the GPU after every top-level block, nothing else (tests whether queueing far ahead
    # is what pushes memory past the VRAM budget)
    handles = [m.register_forward_hook(lambda *a: _sync()) for n, m in model.model.diffusion_model.named_modules()
               if re.fullmatch(PATTERNS[os.environ.get("LAB_SYNC_BLOCKS")], n)]
    logging.info(f"LAB-SYNC-BLOCKS: syncing after {len(handles)} modules")
    try:
        return _prev_sample(model, *args, **kwargs)
    finally:
        for h in handles:
            h.remove()


def _ranges(model, *args, **kwargs):
    # LAB_RANGE=1: largest |value| into and out of every Linear, and out of every top-level block (the residual
    # stream), kept as running maxima on the device and read once at the end
    dm = model.model.diffusion_model
    stats, handles = {}, []

    def track(key, t):
        if not isinstance(t, torch.Tensor) or not t.is_floating_point():
            return
        m = t.detach().abs().amax().float()
        stats[key] = m if key not in stats else torch.maximum(stats[key], m)

    for name, mod in dm.named_modules():
        if isinstance(mod, torch.nn.Linear):
            def both(m, a, out, n=name):
                track(n + " in", a[0]); track(n + " out", out)  # returns None, so the output is left alone
            handles.append(mod.register_forward_hook(both))
        elif re.fullmatch(r"blocks\.\d+(\.mlp|\.attn)?", name):
            def outonly(m, a, out, n=name):
                track(n + " out", out)
            handles.append(mod.register_forward_hook(outonly))
    try:
        return _prev_sample(model, *args, **kwargs)
    finally:
        for h in handles:
            h.remove()
        vals = {k: float(v) for k, v in stats.items()}
        groups = collections.defaultdict(list)
        for k, v in vals.items():
            groups[_pattern(k)].append((v, k))
        lines = ["LAB-RANGE largest |value| per pattern (fp16 max 65504): max, median over blocks, where the max is"]
        for g, lst in sorted(groups.items(), key=lambda kv: -max(kv[1])[0]):
            lst.sort()
            lines.append(f"LAB-RANGE {lst[-1][0]:12.1f} {lst[len(lst)//2][0]:12.1f}  {g}  (max at {lst[-1][1]})")
        logging.info("\n".join(lines))


def sample(model, *args, **kwargs):
    if os.environ.get("LAB_RANGE") == "1":
        return _ranges(model, *args, **kwargs)
    if os.environ.get("LAB_SYNC_BLOCKS") in PATTERNS:
        return _sync_blocks(model, *args, **kwargs)
    if os.environ.get("LAB_PROFILE_MODULES") != "1":
        return _prev_sample(model, *args, **kwargs)
    dm = model.model.diffusion_model
    times, counts, starts, handles = collections.defaultdict(float), collections.Counter(), {}, []
    for name, mod in dm.named_modules():
        if name.count(".") > 3:
            continue
        key = _pattern(name) or "<diffusion_model>"

        def pre(m, a, key=key, mid=id(mod)):
            _sync(); starts[mid] = time.perf_counter()

        def post(m, a, out, key=key, mid=id(mod)):
            _sync(); times[key] += time.perf_counter() - starts.pop(mid); counts[key] += 1

        handles.append(mod.register_forward_pre_hook(pre))
        handles.append(mod.register_forward_hook(post))
    try:
        _sync(); t0 = time.perf_counter()
        out = _prev_sample(model, *args, **kwargs)
        _sync(); wall = time.perf_counter() - t0
    finally:
        for h in handles:
            h.remove()
    lines = [f"LAB-MODULES sampler wall {wall:.2f} s; per pattern: total s, calls"]
    for k, t in sorted(times.items(), key=lambda kv: -kv[1])[:40]:
        lines.append(f"LAB-MODULES {t:8.3f} s {counts[k]:6d}x  {k}")
    logging.info("\n".join(lines))
    return out


comfy.sample.sample = sample


# LAB_NODE_TIMES=1: wall time of every workflow node (synced on both sides), and how much of it was
# comfy.model_management.load_models_gpu (moving models onto the GPU, unloading others)
if os.environ.get("LAB_NODE_TIMES") == "1":
    import execution
    import comfy.model_management as _mm

    _load_time = [0.0]
    _prev_load = _mm.load_models_gpu

    def _timed_load(*a, **k):
        _sync(); t0 = time.perf_counter()
        try:
            return _prev_load(*a, **k)
        finally:
            _sync(); _load_time[0] += time.perf_counter() - t0

    _mm.load_models_gpu = _timed_load
    _prev_get_output = execution.get_output_data

    async def _timed_get_output(prompt_id, unique_id, obj, *a, **k):
        _sync(); _load_time[0] = 0.0; t0 = time.perf_counter()
        try:
            return await _prev_get_output(prompt_id, unique_id, obj, *a, **k)
        finally:
            _sync(); wall = time.perf_counter() - t0
            logging.info(f"LAB-NODE {wall:8.2f} s (model loads {_load_time[0]:6.2f} s)  {type(obj).__name__} #{unique_id}")

    execution.get_output_data = _timed_get_output


# LAB_MOVE_TIMES=1: log every call over 50 ms in ComfyUI's model move path (synced), nested by depth, with VRAM/GTT
if os.environ.get("LAB_MOVE_TIMES") == "1":
    import functools
    import comfy.model_management as _mm2
    import comfy.model_patcher as _mp

    _depth = [0]
    _D = "/sys/class/drm/card1/device/"

    def _mem():
        try:
            return "vram %d gtt %d MB" % tuple(int(open(_D + f"mem_info_{k}_used").read()) >> 20 for k in ("vram", "gtt"))
        except OSError:
            return ""

    def _wrap(owner, name, label):
        orig = getattr(owner, name)

        @functools.wraps(orig)
        def wrapped(*a, **k):
            _sync(); _depth[0] += 1; t0 = time.perf_counter(); before = _mem()
            prof = None
            if os.environ.get("LAB_MOVE_CPROFILE") == "1" and label.startswith("LoadedModel."):
                import cProfile
                prof = cProfile.Profile(); prof.enable()
            try:
                return orig(*a, **k)
            finally:
                if prof is not None:
                    import io, pstats
                    prof.disable(); _sync(); buf = io.StringIO()
                    pstats.Stats(prof, stream=buf).sort_stats("tottime").print_stats(14)
                    if time.perf_counter() - t0 > 0.5:
                        logging.info("LAB-CPROFILE " + label + "\n" + buf.getvalue()[-3500:])
                _sync(); dt = time.perf_counter() - t0; _depth[0] -= 1
                if dt > 0.05:
                    extra = ""
                    if a and hasattr(a[0], "model") and hasattr(a[0].model, "__class__"):
                        extra = type(getattr(a[0], "model", None)).__name__
                    logging.info(f"LAB-MOVE {'  ' * _depth[0]}{dt:7.2f} s {label} {extra}  [{before} -> {_mem()}]")
        setattr(owner, name, wrapped)

    for n in ("load", "partially_load", "partially_unload", "unpatch_model", "detach"):
        _wrap(_mp.ModelPatcher, n, "ModelPatcher." + n)
    for n in ("model_load", "model_unload"):
        _wrap(_mm2.LoadedModel, n, "LoadedModel." + n)
    for n in ("free_memory", "soft_empty_cache"):
        _wrap(_mm2, n, n)
    if hasattr(torch, "vulkan"):
        _wrap(torch.vulkan, "empty_cache", "torch.vulkan.empty_cache")


# LAB_TO_TRACE=1 (with LAB_MOVE_TIMES=1): time every Tensor.to inside LoadedModel.model_load/model_unload and log a
# size histogram plus the slowest calls
if os.environ.get("LAB_TO_TRACE") == "1" and os.environ.get("LAB_MOVE_TIMES") == "1":
    _trace = {"on": False, "calls": []}
    _orig_to = torch.Tensor.to

    def _traced_to(self, *a, **k):
        if not _trace["on"]:
            return _orig_to(self, *a, **k)
        import resource
        _sync(); t0 = time.perf_counter(); c0 = time.thread_time(); r0 = resource.getrusage(resource.RUSAGE_THREAD)
        out = _orig_to(self, *a, **k)
        _sync(); dt = time.perf_counter() - t0; cpu = time.thread_time() - c0; r1 = resource.getrusage(resource.RUSAGE_THREAD)
        if out is not self:
            _trace["cpu"] = _trace.get("cpu", 0.0) + cpu
            _trace["sys"] = _trace.get("sys", 0.0) + (r1.ru_stime - r0.ru_stime)
            _trace["flt"] = _trace.get("flt", 0) + (r1.ru_minflt - r0.ru_minflt)
            _trace["calls"].append((dt, self.numel() * self.element_size(), str(self.device), str(out.device), str(self.dtype),
                                    self.is_contiguous(), tuple(self.shape), type(self).__name__, self.untyped_storage().nbytes()))
        return out

    torch.Tensor.to = _traced_to

    for _n in ("model_load", "model_unload"):
        _o = getattr(_mm2.LoadedModel, _n)

        def _w(*a, _o=_o, _n=_n, **k):
            _trace["on"] = True; _trace["calls"] = []; _trace["cpu"] = 0.0; _trace["sys"] = 0.0; _trace["flt"] = 0
            try:
                return _o(*a, **k)
            finally:
                _trace["on"] = False
                calls = _trace["calls"]
                if calls and sum(c[0] for c in calls) > 0.3:
                    buckets = collections.defaultdict(lambda: [0, 0.0, 0])
                    for c in calls:
                        b = next(x for x in (1 << 20, 4 << 20, 16 << 20, 64 << 20, 1 << 40) if c[1] < x)
                        buckets[(c[2][:6] + "->" + c[3][:6], b)][0] += 1; buckets[(c[2][:6] + "->" + c[3][:6], b)][1] += c[0]; buckets[(c[2][:6] + "->" + c[3][:6], b)][2] += c[1]
                    lines = [f"LAB-TO {_n}: {len(calls)} copies, {sum(c[0] for c in calls):.2f} s wall, thread cpu {_trace['cpu']:.2f} s (kernel {_trace['sys']:.2f} s), minor faults {_trace['flt']}, {sum(c[1] for c in calls) / 1e9:.2f} GB"]
                    for (d, b), (n, t, by) in sorted(buckets.items()):
                        lines.append(f"LAB-TO   {d} <{b >> 20:>8} MB: {n:4d} copies {t:6.2f} s {by / 1e9:6.2f} GB = {by / max(t, 1e-9) / 1e9:5.2f} GB/s")
                    for c in sorted(calls, reverse=True)[:6]:
                        lines.append(f"LAB-TO   slow {c[0] * 1000:7.1f} ms {c[1] / 1e6:7.1f} MB {c[2]}->{c[3]} {c[4]} contig={c[5]} {c[6]} {c[7]} storage {c[8] / 1e6:.1f} MB")
                    if _n == "model_unload" and os.environ.get("LAB_TO_SYNTH") == "1":
                        size = 65 << 20
                        m0 = _mem()
                        g = [torch.full((size,), i % 251, dtype=torch.uint8, device=calls[0][2]) for i in range(16)]; _sync()
                        m1 = _mem()
                        import threading
                        tid = threading.get_native_id(); samples = collections.Counter(); stop = [False]

                        def _sampler():
                            while not stop[0]:
                                try:
                                    st = open(f"/proc/self/task/{tid}/stat").read().rsplit(")", 1)[1].split()[0]
                                    wc = open(f"/proc/self/task/{tid}/wchan").read().strip() or "-"
                                    samples[st + ":" + (wc if st != "R" else "running")] += 1
                                except OSError:
                                    pass
                                time.sleep(0.002)
                        th = threading.Thread(target=_sampler, daemon=True); th.start()
                        e0 = time.time(); t0 = time.perf_counter(); c = [_orig_to(x, "cpu") for x in g]; down = time.perf_counter() - t0
                        del g
                        m2 = _mem()
                        t0 = time.perf_counter(); g = [_orig_to(x, calls[0][2]) for x in c]; _sync(); up = time.perf_counter() - t0
                        m3 = _mem()
                        stop[0] = True; th.join()
                        tot = sum(samples.values()) or 1
                        lines.append("LAB-TO   copy thread states: " + ", ".join(f"{k} {v * 100 // tot}%" for k, v in samples.most_common(7)))
                        ok = int(g[-1][3]) == 15
                        del g, c
                        st = torch.vulkan.memory_stats(torch.device(calls[0][2])) if hasattr(torch, "vulkan") else {}
                        lines.append(f"LAB-TO   mem: start [{m0}] after 1 GB alloc [{m1}] after download+free [{m2}] after upload [{m3}]; torchvulkan reserved {st.get('reserved_bytes.all.current', 0) >> 20} MB")
                        def _tiny(label):
                            dv = torch.device(calls[0][2]); x = torch.ones(1024, device=dv); _sync()
                            t1 = time.perf_counter()
                            for _ in range(300): x.to("cpu")
                            dl = (time.perf_counter() - t1) / 300 * 1e3
                            hx = torch.ones(1024); t1 = time.perf_counter()
                            for _ in range(300): hx.to(dv)
                            _sync(); ul = (time.perf_counter() - t1) / 300 * 1e3
                            t1 = time.perf_counter()
                            for _ in range(300): x = x + 1
                            _sync(); ad = (time.perf_counter() - t1) / 300 * 1e3
                            size2 = 65 << 20
                            g2 = [torch.full((size2,), 1, dtype=torch.uint8, device=dv) for _ in range(8)]; _sync()
                            t1 = time.perf_counter(); c2 = [_orig_to(y, "cpu") for y in g2]; dn = 8 * size2 / (time.perf_counter() - t1) / 1e9
                            del g2, c2
                            st2 = torch.vulkan.memory_stats(dv)
                            lines.append(f"LAB-TO   {label}: 4 KB download {dl:.3f} ms, 4 KB upload {ul:.3f} ms, tiny add {ad * 1000:.0f} us; 65 MB downloads {dn:.2f} GB/s; "
                                         f"torchvulkan reserved {st2.get('reserved_bytes.all.current', 0) >> 20} MB, active {st2.get('active_bytes.all.current', 0) >> 20} MB, segments {st2.get('segment.all.current', '?')} [{_mem()}]")
                        if hasattr(torch, "vulkan"):
                            _tiny("per-submit costs now")
                            torch.vulkan.empty_cache(); _sync()
                            _tiny("after empty_cache   ")
                        lines.append(f"LAB-TO   synthetic at {e0:.2f}-{time.time():.2f}: 16 x 65 MB in this process: download {16 * size / down / 1e9:.2f} GB/s, upload {16 * size / up / 1e9:.2f} GB/s, ok={ok}")
                    logging.info("\n".join(lines))
        setattr(_mm2.LoadedModel, _n, _w)
