# Lab tools

The files used to measure and develop this branch's changes and the ComfyUI nodes in
[`../comfyui_nodes/`](../comfyui_nodes/), kept here as they were run. **None of them is needed to use the branch**;
the guide ([`../../RDNA2.md`](../../RDNA2.md)) only uses `../comfyui_nodes/`. Every node here does nothing unless its
`LAB_*` environment variable is set (the two `lab_vulkan_*` fixes excepted, see below). They were run on an
RX 6900 XT (RDNA2, gfx1030) with ComfyUI master of early December 2026, on torchvulkan and, for comparison, ROCm.

## `nodes/` (copy into `ComfyUI/custom_nodes/`)

| File | Switch | What it does |
|---|---|---|
| `lab_music_fp16.py` | `LAB_MUSIC_FP16=1`, `LAB_ACE_DIT_FP16=1`, `LAB_YUE2_HEAD=1`, `LAB_YUE2_DIT_FP16=1`, `LAB_YUE2_NOSCALE=1`, ... | The development version of `../comfyui_nodes/music_fp16.py`, with every variant that was measured: fp16 linears for the ACE-Step 1.5 and YuE2 language models (with or without input scaling), the ACE-Step DiT and the YuE2 acoustic model in fp16, YuE2's lm_head dequantized once, a multinomial without the host readback (`LAB_YUE2_NOSYNC`, no gain) and the whole YuE2 LM in fp16 (`LAB_YUE2_LM_FP16`, no gain, more VRAM). Unlike the reader version it keeps its dequantized fp16 copies after a run. |
| `lab_h3_mixed.py` | `LAB_H3_MIXED=1` / `2`, `LAB_H3_STATS=1` | The development version of `../comfyui_nodes/minimax_h3_fp16.py` (MiniMax H3 linears in fp16, power-of-two input scaling), with overflow and range statistics. |
| `lab_h3_fp16.py` | `LAB_H3_FP16=1` | Lets MiniMax H3 run in plain fp16 (it overflows to NaN; kept to show why the mixed version exists). |
| `lab_gguf_clip_fix.py` | (always on: adds a node) | The development version of `../comfyui_nodes/gguf_clip_5d_fix.py`. |
| `lab_int8_mode.py` | `LAB_INT8_COMPUTE=0` | ComfyUI dequantizes int8 weights instead of using `torch._int_mm`. Needed for YuE2's int8 checkpoint on ROCm/gfx1030, where hipBLASLt has no int8 kernels and the run fails. |
| `lab_gemv_check.py` | `LAB_GEMV_CHECK=1` | Recomputes every float16/float32 matmul with at most 8 rows on the vulkan device on the CPU in float64 and logs the error per call signature; run with `TORCHVULKAN_GEMV=0` and unset to compare the old kernels with the few-row (GEMV) kernel on a real workflow. Slow. |
| `lab_vulkan_linear_fix.py` | `LAB_LINEAR_FIX=full` (default) / `params` / `off` | The lab copy of `../comfyui_nodes/vulkan_linear_fix.py`, with the older default (`full`: per-call weights are transposed on every call). With the music nodes, which pass per-call fp16 weights, `full` makes the YuE2 language model ~2.5x slower; the music measurements used `params`. Active unless `off`. |
| `lab_vulkan_rope_fix.py` | `LAB_ROPE_FIX=off` disables | The lab copy of `../comfyui_nodes/vulkan_rope_fix.py`. Active unless `off`. |

## `profile_nodes/` (measurement only)

Loaded only for profiling runs, through ComfyUI's `--extra-model-paths-config` with a file like

```yaml
lab_profile:
    custom_nodes: /path/to/torchvulkan/rdna2/lab/profile_nodes/
```

| File | Switch | What it does |
|---|---|---|
| `lab_op_profiler.py` | on when loaded; `LAB_PROFILE_OPS=0` for stage times only | Times every aten op inside sampling (and the ACE-Step / YuE2 language models) with a device sync on both sides and logs the top ops. |
| `lab_module_profiler.py` | `LAB_PROFILE_MODULES=1`, `LAB_RANGE=1`, ... | Times diffusion-model submodules (summed by name pattern) and records value ranges per module. |
| `lab_lm_range.py` | `LAB_LM_RANGE=1`, `LAB_DIT_RANGE=1` | Records the largest \|value\| each kind of layer sees in the music models: the source of the fp16 range figures quoted in `music_fp16.py`. |
| `lab_linear_log.py` | `LAB_LINEAR_LOG=1` | Counts the distinct kinds of `F.linear` call (shapes, strides, dtypes) during sampling. |
| `lab_gguf_times.py` | `LAB_GGUF_TIMES=1` | Times ComfyUI-GGUF's dequantization and the linears it feeds. |

Syncing around every op serializes the GPU, so profiled runs are slower than normal ones: compare where the time
goes, not absolute speed.

## `gemv_check.py`

Correctness sweep and timing for the few-row matmul (GEMV) kernel, outside ComfyUI:

```
python gemv_check.py check            # every case (shapes, layouts, bias, addmm/bmm, misaligned, odd sizes) vs float64
python gemv_check.py time [--iters N] # language-model decode shapes, both weight layouts; --dtypes f16,bf16,f32
```

Run once with `TORCHVULKAN_GEMV=0` (the older kernels) and once without, and compare.
