# torchvulkan for RDNA2 (RX 6000) image, video and music generation, and LoRA training

This branch, `rdna2/combined`, is **unofficial**. It is upstream main as of #151 (1745194, 2026-12-23), with four open pull requests (#93, #118, #139, #158) and the changes below that aren't in a pull request yet, so that RX 6000 owners can try them in ComfyUI before they are reviewed and released. It needs PyTorch 2.16, as upstream main does. Pull requests this branch carried earlier are now upstream: #94 and #117 in the 0.3.1 release, #116, #134 and #135 on main. Upstream #132 replaced this branch's #119 and its wait-for-freed-VRAM fix. Use the official release (`pip install torchvulkan`) if you want a supported build: it already includes #94's float16 speedup, which is most of the gain over 0.3.0 shown below. This guide hasn't measured the branch against 0.3.1 yet.

RDNA2 has no matrix cores and only partial ROCm support (gfx1030). These changes make torchvulkan, which runs on plain Vulkan through Mesa's RADV driver, as fast as or faster than ROCm on an RX 6900 XT for the image and video models below. For the music models, see [Music](#music-ace-step-15-and-yue2).

This branch, the guide, its ComfyUI nodes, PRs #116–#119, #134, #135, #139 and #158 and the unsubmitted changes were written by Claude Code (Anthropic's AI coding agent), working at this fork owner's suggestion on their RX 6900 XT. They chose what to test and approved what to publish. The other changes are other people's work, credited below.

## What's in it

| PR | Author | What it does |
| --- | --- | --- |
| [#94](https://github.com/zainsharief/torchvulkan/pull/94) (merged upstream) | pdale-boop | float16 matmul and attention on RDNA2's packed `v_dot2` instructions. This is most of the speedup. |
| [#93](https://github.com/zainsharief/torchvulkan/pull/93) | hartmark | Faster group norm and nearest upsampling (VAE decoders) |
| [#116](https://github.com/zainsharief/torchvulkan/pull/116) (merged upstream) | Claude Code (this fork) | Tiled kernel for transposing copies (9 → 120 GB/s) |
| [#117](https://github.com/zainsharief/torchvulkan/pull/117) (merged upstream) | Claude Code (this fork) | Attention autotuning stays within VRAM (it could spill ~10 GB on the first run) |
| [#118](https://github.com/zainsharief/torchvulkan/pull/118) | Claude Code (this fork) | Faster broadcast elementwise ops |
| [#132](https://github.com/zainsharief/torchvulkan/pull/132) (merged upstream) | zainsharief | Keeps torchvulkan within its VRAM budget: past it, you get an out-of-memory error instead of other programs being pushed out of VRAM. **Without it, a model that fills VRAM can starve the desktop compositor** (garbled screen, sometimes a reboot). Replaces this branch's #119 and its wait-for-freed-VRAM fix. |
| [perf/simd-matmul-b-kmajor](https://github.com/998998p-netizen/torchvulkan/tree/perf/simd-matmul-b-kmajor) (submitted as [#139](https://github.com/zainsharief/torchvulkan/pull/139)) | Claude Code (this fork) | The SIMD matmul reads a transposed B (`x @ w.T`, the layout `F.linear` uses) along K instead of across it ([#114](https://github.com/zainsharief/torchvulkan/issues/114)) |
| [perf/same-layout-copy](https://github.com/998998p-netizen/torchvulkan/tree/perf/same-layout-copy) (fork only: stock ComfyUI on current main never copies such tensors, so it isn't submitted) | Claude Code (this fork) | Transposed and channels_last tensors copy between CPU and GPU as they are, instead of being transposed on one side and back on the other (0.7 → 10 GB/s up, 1.1 → 6 GB/s down) |
| [few-row matmul](https://github.com/998998p-netizen/torchvulkan/commit/b245f57) (proposed in issue [#140](https://github.com/zainsharief/torchvulkan/issues/140)) | Claude Code (this fork) | Matrix products with at most 8 rows (a language model generating one token at a time, single-row `F.linear`) run on a kernel that streams the weight once at full memory speed, instead of on a tiled kernel built for large matrices: 2–7× faster on those calls in fp16 and fp32. This is what makes the music models' language models usable here. Since 2026-12-23 it [takes bf16 too](https://github.com/998998p-netizen/torchvulkan/commit/d8729e9), 1.7–28× faster on those calls: Qwen3-4B in bf16 generates a token in 92 ms at 1K context (334 before, ROCm 263) and in 226 ms at 8K (463 before, ROCm 368), with logits as close to a float32 reference as the CPU's own bf16. `TORCHVULKAN_GEMV=0` turns it off |
| [fix/autocast-float32](https://github.com/998998p-netizen/torchvulkan/tree/fix/autocast-float32) (merged upstream as [#134](https://github.com/zainsharief/torchvulkan/pull/134)) | Claude Code (this fork) | `torch.autocast(dtype=torch.float32)` regions work instead of silently staying float16. **Without it, Anima LoRA training in kohya sd-scripts gives NaN loss from the first step and saves an all-zero LoRA** |
| [fix/upsample-aa-half](https://github.com/998998p-netizen/torchvulkan/tree/fix/upsample-aa-half) (merged upstream as [#135](https://github.com/zainsharief/torchvulkan/pull/135)) | Claude Code (this fork) | Antialiased resizing accepts float16 and bfloat16. **Without it, every SAM3 detection in ComfyUI fails** with `"upsample" not implemented for 'Half'` |
| [sorted distinct indices](https://github.com/998998p-netizen/torchvulkan/commit/564b6a7) (not submitted yet) | Claude Code (this fork) | `index_add` and row-wise scatters sort only their distinct indices instead of one key per element. With the radix sort below, BigBird's training step goes from 5.1 to 0.87 s and Reformer's from 2.8 to 0.44 s |
| [radix sort](https://github.com/998998p-netizen/torchvulkan/commit/6ef4bb9) (not submitted yet) | Claude Code (this fork) | Sorts of 32K values and more use a stable radix sort instead of a bitonic one: 24× faster at 16M int64 keys, and float32 and bfloat16 subnormals sort correctly. Longformer's training step goes from 9.8 to 1.3 s |
| [submission time cap](https://github.com/998998p-netizen/torchvulkan/commit/528fca7) (not submitted: upstream is working on its own fix for [#105](https://github.com/zainsharief/torchvulkan/issues/105) in [#153](https://github.com/zainsharief/torchvulkan/pull/153)) | Claude Code (this fork) | Work goes to the GPU before a batch of it passes about 250 ms of estimated time, so long runs without a sync stay under the 2 s compute timeout. **Without it, bge-m3 in float16 on a long padded batch hangs the GPU until the driver resets it** |
| [rfft real bins](https://github.com/998998p-netizen/torchvulkan/commit/1778cdc) (not submitted yet) | Claude Code (this fork) | rfft stores exact zeros in each row's DC and Nyquist bins, as the CPU does. **Without it, Kokoro TTS's audio drifts**: 21.4 dB from the CPU's output, 30.4 with it (ROCm 29.5) |
| [device check](https://github.com/998998p-netizen/torchvulkan/commit/4692d39) (not submitted yet) | Claude Code (this fork) | Ops refuse a CPU tensor among their arguments with PyTorch's usual "Expected all tensors to be on the same device" error. **Without it, a CPU index passed to `index_fill` or `scatter`, or CPU tensors passed to `lstsq` and other ops, can make the GPU fault and reset** |
| [perf/winograd-tile-chunks](https://github.com/998998p-netizen/torchvulkan/commit/ee44099) (offered on [#104](https://github.com/zainsharief/torchvulkan/pull/104)) | Claude Code (this fork) | Winograd convolutions run in chunks of tiles, so their workspace stays bounded instead of growing with the image, and large convolutions get faster. **Without it, SDXL's VAE runs out of memory decoding 1024² untiled** |
| [fix/vma-block-size](https://github.com/998998p-netizen/torchvulkan/tree/fix/vma-block-size) (not submitted yet) | Claude Code (this fork) | Buffers over 4 MB get their own memory (8 MB allocator blocks instead of 256 MB), so freeing one gives its VRAM back. Before, freed memory stayed trapped in blocks that still held a live tensor. **Without it, a Qwen3-0.6B LoRA fine-tune (Hugging Face Trainer, bfloat16) runs out of memory after about 30 steps** with gigabytes free inside those blocks. With it, 300 steps held under 14 GB match ROCm's loss curve, and step times are unchanged |
| [perf/attention-emulated-floats](https://github.com/998998p-netizen/torchvulkan/tree/perf/attention-emulated-floats) (not submitted yet) | Claude Code (this fork) | bfloat16 attention runs on the fused float32 kernel instead of PyTorch's math path, up to 8× faster a call (RDNA2 has no native bfloat16 in RADV, so the fused kernels skipped it). With the few-row matmul above, Qwen3-4B in bfloat16 at 8K context reads its prompt in 12.2 s (28.8 before, ROCm 18.3) and generates a token in 111 ms (463 before, ROCm 368). float16 attention is still about 2.5× faster on long prompts |
| [fix/attention-grad-layout](https://github.com/998998p-netizen/torchvulkan/tree/fix/attention-grad-layout) (not submitted yet) | Claude Code (this fork) | Attention returns its output and gradients in the memory layout PyTorch traces with. **Without it, training any model with attention under `torch.compile(backend="aot_eager")` fails** with `View size is not compatible with input tensor's size and stride` (GPT and ViT, for example) |
| [fix/release-while-recording](https://github.com/998998p-netizen/torchvulkan/tree/fix/release-while-recording) (submitted as [#158](https://github.com/zainsharief/torchvulkan/pull/158)) | Claude Code (this fork) | Cached memory is only freed once no thread has work queued on it. **Without it, a program that uses the GPU from several threads can crash** when one of them calls `torch.accelerator.empty_cache()`, or when VRAM runs low (seen as segfaults on lavapipe; never run unfixed on the RX 6900 XT, where it could be a GPU page fault) |
| [full reads in binary ops](https://github.com/998998p-netizen/torchvulkan/commit/30c50ff) (reported as issue [#159](https://github.com/zainsharief/torchvulkan/issues/159)) | Claude Code (this fork) | Elementwise ops on two tensors read whole vectors again. Upstream's #151 reads each element at its own offset, which makes a float16 `a * b` take 1.5 times as long |
| [staggered matmul](https://github.com/998998p-netizen/torchvulkan/commit/798d913) (not submitted yet) | Claude Code (this fork) | float16 matmuls whose rows are a multiple of 1 KB apart start their workgroups at different places along the row, so they don't all wait on the same memory channel. AMD's Tensile does the same (`StaggerU`). A 16384 → 6144 `F.linear` goes from 31.7 to 25.7 ms and 2048 → 2048 from 1.57 to 1.18 |
| [broadcast rows in binary ops](https://github.com/998998p-netizen/torchvulkan/commit/fab5e84) (not submitted yet) | Claude Code (this fork) | Multiplying or adding a single row of values to a large tensor reads that row in fewer, wider loads: 0.146 → 0.124 ms on a float16 `x * w` |
| [one-pass leaky_relu](https://github.com/998998p-netizen/torchvulkan/commit/37fe30b) (not submitted yet) | Claude Code (this fork) | `leaky_relu` and its backward run as one pass instead of four and three: 1.09 ms instead of 4.86 forward and 1.61 instead of 4.53 backward on 58.7M float32 elements |
| [atan and atan2](https://github.com/998998p-netizen/torchvulkan/commit/7773018) (not submitted yet) | Claude Code (this fork) | Computed without the driver's built-ins, which are up to 348 ulp off in float32: the worst error is now 2.2 ulp. `atan2(0, -0)` gives pi, and complex `angle`, `atan`, `sqrt` and `pow` get more accurate too. float32 runs at the same speed; bfloat16 is 18–30% slower and float64 1.7–2.6 times |
| [subnormals kept](https://github.com/998998p-netizen/torchvulkan/commit/32c1e9e) (not submitted yet) | Claude Code (this fork) | float32 and bfloat16 subnormals (magnitudes below about 1e-38) are kept, as PyTorch keeps them, instead of being flushed to zero. bfloat16 `pow` is 12–13% slower and a few other bfloat16 functions 4–8% |
| [subnormals sorted](https://github.com/998998p-netizen/torchvulkan/commit/bbb8e3f) (not submitted yet) | Claude Code (this fork) | `sort`, `topk`, `median` and `kthvalue` put subnormals in order instead of treating them as ties |
| [cummax and cummin with NaN](https://github.com/998998p-netizen/torchvulkan/commit/58e5209) (not submitted yet) | Claude Code (this fork) | The index moves to each later NaN, as PyTorch's does |
| [one-pass int8 unpacking](https://github.com/998998p-netizen/torchvulkan/commit/14d86eb) (fork only: it's a custom op, and upstream takes only PyTorch's own) | Claude Code (this fork) | ComfyUI's "int8 convrot" weights unpack in one pass instead of comfy_kitchen's four: 5.04 → 0.82 ms for a 16384 × 3072 weight. It needs `vulkan_int8_unpack.py` (ComfyUI step 3 below) |
| [one-pass GGUF unpacking](https://github.com/998998p-netizen/torchvulkan/commit/393ebc7) (fork only, for the same reason) | Claude Code (this fork) | GGUF weights (Q4_0, Q4_1, Q8_0, Q2_K, Q4_K, Q5_K and Q6_K) unpack in one pass instead of the loaders' 5 to 25: 3.9 → 0.6 ms for a 13824 × 5120 Q4_K weight. It needs `vulkan_gguf_unpack.py` (ComfyUI step 3 below). The int8 unpacking above now reads and writes whole words too, which takes another 2–3% off a step |

#118, #139 and #158 are included at their heads, unchanged. The other changes were carried over to upstream main 1745194 one commit each, because #151 changed how kernels are called; each commit says what the move changed, if anything. Two fixes come from a code review of the whole branch: the few-row matmul kernel doesn't pick configurations that overflow its shared memory on GPUs with 8-lane subgroups (not RDNA2), and #116's transpose kernel doesn't take broadcast copies, which it did correctly but slowly (that fix is part of #116 as merged). [`rdna2/lab/`](rdna2/lab/) has the lab nodes and scripts these results were measured with; you don't need them to use the branch.

## Results

**The ComfyUI table below was measured before the branch moved to upstream main 1745194 and PyTorch 2.16.** Its five models were rerun on the new base against the branch as it was before the move (PyTorch 2.15), two rounds with the order swapped, on the RX 6900 XT with Mesa 26.3.3. Seconds per step, old → new: SDXL 0.49 → 0.50, Anima 1.34 → 1.33, Klein 3.10 → 3.09, Wan 9.57 → 9.41, and Krea 2 (Q4_K_M) 4.95 → 5.19. SDXL's images are pixel-identical, and the others are 31–41 dB from the old build's. These are the sampler's own times, so they aren't exactly comparable with the table's.

**Krea 2's slowdown is fixed, and Krea 2 and Klein are now faster than before the move.** Krea 2's largest matmul has rows 32 KB apart, so all its workgroups asked the same memory channel for data at the same time. #151's new order of operations exposed that by starting this matmul first. Workgroups now start at different places along the row (the "staggered matmul" above). Seconds per step on the new base, without → with it, second run of each: Krea 2 Q4_K_M 5.16 → **4.58** (4 steps), Klein 3.04 → **2.74** (4 steps), Wan 9.41 → 9.36, Anima 1.33 → 1.32, SDXL 0.50 → 0.50. It changes images by rounding only: Krea 2, Klein, Anima and SDXL come out 32–44 dB from the same build without it, with no visible difference.

Other models, against the same earlier build: SD1.5, SDXL in float16 (25 steps at 1024² in 14 s, decode 0.84 s), sentence-transformers, SAM2, Depth Anything, YOLO11 inference and TorchBench's Longformer, BigBird and Reformer training steps all run within about 3% of it, with the same accuracy. bge-m3 in float32 can come out 8% slower or not, depending on which kernel the tuner picks, on both builds.

Tests on the new base, with `TORCHVULKAN_STRICT=1`: on lavapipe (Mesa 26.3.3) 5925 passed, 95 skipped and none failed, and the same with every dtype emulated. On the RX 6900 XT 5924 passed, 94 skipped and one failed, `grid_sampler_2d` in float64, which fails the same way on upstream main (that run came before the last change to group norm's output layout; the norm, convolution and upsampling tests were rerun after it and pass).

RX 6900 XT (16 GB), Linux, Mesa 26.3.1 RADV. Same ComfyUI commit, workflows and seeds on every backend. Seconds per sampling step come from the difference between two step counts, using warm runs (the first run tunes kernels). ROCm is the official torch 2.15.0 wheel, built for ROCm 7.14 or 10.0, with `TORCH_DISABLE_NATIVE_JIT=1` (without it, torch 2.15's bmm doesn't compile for gfx1030), in ComfyUI's fastest attention mode for each model:

| Model | ROCm 7.14 | ROCm 10.0 | this branch | vs best ROCm |
| --- | --- | --- | --- | --- |
| Wan 2.2 I2V 14B, Q4_K_M GGUF, 480×480, 33 frames | 11.5 (split) | 11.2 (split) | **9.3** | 1.2× faster |
| Anima, 1024², CFG 4 | 2.16–2.19 | 2.12 | **1.36** | 1.55× faster ² |
| Krea 2 Turbo, Q4_K_M GGUF, 1024², 8 steps | 6.3 | 6.4 | **5.1** | 1.2× faster |
| SDXL (Illustrious checkpoint), 1024², CFG 6 | 0.51 | 0.56 | **0.47–0.48** | 1.07× faster ¹ |
| Flux 2 Klein 9B, fp8, 1024², 4 steps | 3.4–3.75 | 3.85 | **3.1–3.4** | even |

For comparison, torchvulkan 0.3.0, before #94 and these PRs: Wan 25.8, Anima 3.00, SDXL 1.12, Klein 12.3. Krea 2 wasn't measured on 0.3.0: it filled VRAM and crashed the desktop compositor, which #132 now prevents.

¹ Per image, SDXL's fp32 VAE decode is ~1 s slower than ROCm's. With the fp16-fix VAE (see Tips below), a 10-step image takes 6.5 s.

² With `vulkan_rope_fix.py` (ComfyUI step 3 below). Earlier versions of this guide showed this figure without including that file; without it, Anima runs at 1.42–1.46 s/step (1.45×).

**ROCm attention modes.** On gfx1030, stock ComfyUI uses its sub-quadratic attention, because PyTorch has neither flash nor memory-efficient attention compiled for that GPU (in ROCm 7.14 or 10.0). That default is ROCm's fastest mode here for every model except Wan, where `--use-split-cross-attention` takes it from 20.6 to 11.5 s/step. `--use-pytorch-cross-attention` is slower on every model, and runs Wan out of memory. An earlier version of this table compared Wan against ROCm's default and showed 1.9×; thanks to PoizoneHelp on Reddit and misakaai-dev on [Discussion #122](https://github.com/zainsharief/torchvulkan/discussions/122) for catching it.

**TunableOp** doesn't help on gfx1030. Its hipBLASLt candidates fail because hipBLASLt has no gfx1030 kernels. With `PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED=0`, SDXL tuned to 0.50 s/step against 0.51, and tuning Klein crashed the process with a GPU memory fault.

Anima and SDXL images are 29–44 dB PSNR from ROCm's (same seeds, 10 and 20 steps), the same as with this branch's previous version; SDXL images, Klein images and Wan frames are pixel-identical to the previous version's. The few-row matmul kernel left every model in the table, and MiniMax H3, at the same speed (each run with it off and on, same build). It changes their outputs only by rounding: images 36–45 dB from the old kernels', the same spread as between two sessions with the old kernels (33–44 dB); MiniMax H3 22–27 dB, the same as between Vulkan and ROCm. Against a float64 reference its results are more accurate than the old kernels' (on MiniMax H3's few-row calls, relative error 1e-7–5e-7 against 1e-6–8e-6). `tests/test_pytorch_ops.py` and the group-norm and upsample tests: 5916 passed, 90 skipped, 1 failed (`grid_sampler_2d` float64, which also fails on upstream main and the 0.3.0 release). After upstream main 3afcd4f (with #94's final version and #117) was merged in, every workflow in this guide (the table above, MiniMax H3, ACE-Step and YuE2) ran at the same warm speed as before the merge. Images and video frames are 26–42 dB from the previous build's (MiniMax H3 22–27 dB) and ACE-Step audio 38–40 dB. YuE2 gave the identical song for one seed and a different take for the other, as a sampling language model can when its matmuls round differently; rerun, the new build reproduced both exactly. The tests above give the same result on it. After upstream main c73a4d2 (#131) and the float32 autocast and float16 antialias fixes were merged in, `tests/test_pytorch_ops.py` gave the same result (5817 passed, 86 skipped, the same 1 failure) and the fixes' own tests passed (19). On that build, Anima and Krea 2 ran at the same warm speed as before the merge (1.40 and 4.98 s/step with the guide's linear node and no rope node), with pixel-identical images for both seeds; the other models in the table weren't rerun. The tools and training below were also checked on it. After upstream main 93042b5 (#100, #116, #132) was merged in, with #118's reviewed version, on Mesa 26.3.2: Anima 1.34 and Krea 2 (Q4_K_M) 5.07 s/step, Krea 2 fp8 4.5–4.7 s/step, and MiniMax H3 (with its node, `--reserve-vram 3`) 76 s for the first run after starting ComfyUI and 4.97 s/step warm. That is as fast as before the merge or faster. Mesa 26.3.2 has a new pipeline cache ID, so kernels were tuned afresh and images aren't pixel-identical to the previous build's (Anima 35–43 dB). `tests/` on lavapipe (Mesa 26.3.2) with `TORCHVULKAN_STRICT=1`: 5936 passed, 90 skipped.

After the six fixes from 2026-12-12 were added, against the same branch without them (Mesa 26.3.2): TorchBench training steps (batch 4) Longformer 9770 → 1294 ms, BigBird 5054 → 870 ms and Reformer 2751 → 439 ms (ROCm 625, 477 and 210), with gradients unchanged against the CPU. Kokoro's audio goes from 21.4 to 30.4 dB from the CPU's (ROCm 29.5). SDXL in float16 decodes 1024² without tiling (out of memory before), and bge-m3's float16 padded batch, which hung the GPU before, passes. sentence-transformers, YOLO11, SAM2, Depth Anything and SD1.5 run at the same speed, alternating the two builds, with the same results. `tests/test_pytorch_ops.py` on lavapipe: 5818 passed on both builds (some fail on lavapipe's memory budget in long-lived test processes and pass in fresh ones). On this build, in the same session as ROCm (two alternating runs each, 25 steps): SD1.5 in float16 runs at 7.6–7.8 it/s against ROCm's 5.2–5.3 (1.46× faster), SD1.5 in float32 at 4.2 against 4.9 (0.85×), and SDXL in float16 at 1024², untiled, at 1.91–1.95 it/s against 1.00–1.01 (1.9× faster; 14.0 s per image against 25.5). The ComfyUI table above wasn't rerun.

## Build

Linux (Windows: see below), Python 3.12. You need the Vulkan headers and loader, a C++20 compiler and [Slang](https://github.com/shader-slang/slang/releases) (`slangc` on `PATH`; tested with 2026.10.2), as in the upstream [Building from source](README.md#building-from-source).

```bash
git clone --recursive -b rdna2/combined https://github.com/998998p-netizen/torchvulkan
python3.12 -m venv venv && . venv/bin/activate
pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install scikit-build-core setuptools_scm ninja
pip install --no-build-isolation ./torchvulkan
python -c "import torch, torchvulkan; print(torch.ones(2, device='vulkan') * 2)"
```

PyTorch must be the CPU build: torchvulkan supplies the GPU. Install torchvision from the same index, or ComfyUI's requirements may pull a CUDA build from PyPI.

### Windows

These steps are from [xpnrt](https://www.reddit.com/user/xpnrt/), who built and tested the branch on an RX 6800 under Windows. Install the [LunarG Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows) (they used 1.4.363.1; it includes `slangc`) and [Visual Studio Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) with "Desktop development with C++". Then, in a command prompt, from the folder where you want ComfyUI:

```bat
git clone https://github.com/Comfy-Org/ComfyUI
cd ComfyUI
python -m venv venv
venv\scripts\activate
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install scikit-build-core setuptools_scm ninja
git clone --recursive -b rdna2/combined https://github.com/998998p-netizen/torchvulkan
set "VULKAN_SDK=C:\VulkanSDK\1.4.363.1"
set "PATH=%VULKAN_SDK%\Bin;%PATH%"
pip install --no-build-isolation ./torchvulkan
python -c "import torch, torchvulkan; print(torch.ones(2, device='vulkan') * 2)"
pip install -r requirements.txt
git apply .\torchvulkan\rdna2\comfyui-vulkan-device.patch
copy .\torchvulkan\rdna2\comfyui_nodes\vulkan_linear_fix.py custom_nodes\
copy .\torchvulkan\rdna2\comfyui_nodes\vulkan_rope_fix.py custom_nodes\
copy .\torchvulkan\rdna2\comfyui_nodes\vulkan_int8_unpack.py custom_nodes\
copy .\torchvulkan\rdna2\comfyui_nodes\vulkan_gguf_unpack.py custom_nodes\
python main.py
```

Change the SDK path to where you installed it. The torchvulkan build takes a long time.

## ComfyUI

1. Install ComfyUI's requirements into the same venv: `pip install -r requirements.txt`. torch and torchvision are already satisfied by the CPU builds above.
2. Register the vulkan device. [ComfyUI PR #17681](https://github.com/Comfy-Org/ComfyUI/pull/17681) by softcookiepp would add this to ComfyUI itself; until it's merged, from your ComfyUI folder, `git apply /path/to/torchvulkan/rdna2/comfyui-vulkan-device.patch`. It is ~45 lines in `comfy/model_management.py` and applies to ComfyUI master as of 2026-12-03.
3. Copy `rdna2/comfyui_nodes/vulkan_linear_fix.py` and `rdna2/comfyui_nodes/vulkan_rope_fix.py` into `ComfyUI/custom_nodes/`. The first works around a slow `F.linear` path that is still open upstream (Anima: 1.7 → 1.45 s/step; images are pixel-identical with and without it). The second gives comfy_kitchen's fused RMS-norm + RoPE op, used by Anima, a vulkan version instead of its eight-pass fallback (Anima: 1.45 → 1.36 s/step; it computes in fp16, so images differ slightly, 32–44 dB from ROCm's against 36–43 without it). Neither affects the other models in the table.

   If you use "int8 convrot" model files (MOSS-Image, some Anima and Krea 2 files), also copy `rdna2/comfyui_nodes/vulkan_int8_unpack.py`. ComfyUI unpacks those weights again on every step, in four passes; this does it in one, with a kernel that only this branch has. At 1024², MOSS-Image with its 4-step LoRA went from 14.8 to 12.4 s an image and an int8 Anima Turbo file from 8.5 to 6.9 s (8 steps). The unpacked weights are exact, where the four passes left about 0.1% of the values one or two fp16 steps off, so images differ slightly.

   If you use GGUF model files, also copy `rdna2/comfyui_nodes/vulkan_gguf_unpack.py`. The GGUF loaders ([ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) and [gguf](https://github.com/calcuis/gguf)) unpack each weight again every time its layer runs, in 5 to 25 passes; this does it in one, also with a kernel that only this branch has. Seconds per step on the same build, without → with it: Krea 2 Turbo Q4_K_M at 1024² 4.57 → 3.89 (19.5 → 16.7 s an image at 4 steps), MiniMax H3 4.44 → 3.53 at 512×288 and 11.0 → 8.8 at 768×432, Wan 2.2 at 480×480 9.31 → 8.58. The loaders calculate in fp16 and round at every pass, which leaves many values one or two fp16 steps off; this rounds once at the end, so images differ slightly and an H3 clip can change small details. The outputs are pixel-identical to the loaders' own code run in fp32. No workflow changes; `TORCHVULKAN_GGUF_UNPACK=off` turns it off.
4. Start ComfyUI normally (`python main.py`). The log should say `Device: vulkan:0 AMD Radeon RX 6900 XT (RADV NAVI21)`.

The first run of each model is slow while kernels are tuned. Results are cached in `~/.cache/torchvulkan`.

## Tips

- **VAE decode:** use VAE Decode (Tiled) for large images. The fp32 3×3 convolutions in SDXL-style VAEs are the slowest remaining part.
- **SDXL:** download [sdxl-vae-fp16-fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix), load it with a separate VAE Loader, and start ComfyUI with `--fp16-vae`. That halves decode time. With the checkpoint's own VAE, `--fp16-vae` gives black images. `--fp16-vae` applies to every model's VAE, so check other models' outputs before leaving it on.
- **Krea 2 GGUF:** city96's ComfyUI-GGUF rejects the `krea2` architecture. [calcuis/gguf](https://github.com/calcuis/gguf)'s `LoaderGGUF` loads it.
- **VRAM:** torchvulkan keeps freed memory cached up to its budget, so VRAM use looks high. Since #132 it stops with an out-of-memory error rather than go past its budget, so a model that only just fits can fail when other programs hold VRAM. Krea 2 fp8 ran out with a browser open (625 MB of VRAM in use before ComfyUI started) and ran with it closed (253 MB). Close GPU-heavy programs, or use ComfyUI's `--reserve-vram`.

## int8 models

ComfyUI's int8 formats (`int8_tensorwise`, usually sold as "int8 convrot") run on this branch. With the patch above, ComfyUI dequantizes them to fp16 on Vulkan instead of using torchvulkan's `torch._int_mm`: that op gives exact results, but it's about 4× slower per step here. On the official ROCm wheels, ComfyUI's default int8 path crashes on RDNA2 (`HIPBLAS_STATUS_INVALID_VALUE`; hipBLASLt has no gfx1030 int8 kernels). See [ComfyUI#17659](https://github.com/Comfy-Org/ComfyUI/issues/17659) and the open fixes [#17919](https://github.com/Comfy-Org/ComfyUI/pull/17919) and [#17667](https://github.com/Comfy-Org/ComfyUI/pull/17667).

Warm runs at 1024², dequantized int8 on both sides, s/step:

| Model | Vulkan | ROCm 7.14 | Unquantized, Vulkan / ROCm |
| --- | --- | --- | --- |
| Anima Turbo int8, CFG 1 | 1.12 | 2.71 | Anima base fp16: 0.70 / 2.68 |
| Z-Image Turbo int8 | 2.78 | 2.33 | bf16: **1.80** / 2.25 |
| Krea 2 Turbo int8 | 6.38 | 6.10 | Q4 GGUF: **5.12** / 6.28 |

These runs are from before `vulkan_int8_unpack.py` (ComfyUI step 3 above), which makes the unpacking about 5–6 times faster. On the current version it takes Anima Turbo int8 from 0.93 to 0.71 s/step and MOSS-Image with its 4-step LoRA from 2.21 to 1.82. The Z-Image and Krea 2 int8 files haven't been timed with it.

On RDNA2, int8 saves memory, not time: dequantizing every step costs up to ~60% on Vulkan, and nothing is gained on ROCm. For Krea 2, the GGUF is faster on both. Z-Image is the one model here where ROCm finishes a whole image first (19.0 s vs 26.7 s for 8 steps, bf16): Vulkan's steps are faster, but its text-encoder, loading and VAE time outweigh them at 8 steps. The images match across backends (Z-Image 43 dB, Krea 2 24 dB, same picture). One SDXL int8 checkpoint gave black images (fp16) or noise (fp32) on both backends. Its scales look per-row but aren't marked as such, so it's probably the file, not the backend.

## MOSS-Image (text and layouts)

MOSS-Image is a 5B image model that is good at rendering text and at following a layout of boxes. ComfyUI allows only bf16 or fp32 for it, and RDNA2 has no bf16, so it computes in fp32. [`rdna2/comfyui_nodes/moss_image_fp16.py`](rdna2/comfyui_nodes/moss_image_fp16.py) lets it compute in fp16. Copy it into `custom_nodes`; it needs no workflow change, and `MOSS_IMAGE_FP16=off` turns it off.

**Update the node if you copied it before 2026-12-24.** The first version let the model run in plain fp16, which gave clean images here but had almost no headroom: the model's running total (the residual stream) reached 61,280 at 1024², 61,952 at 1536² and 64,576 at 2048² with a 4-step LoRA, and past 65,504 an fp16 value becomes infinite and breaks the image. The node now keeps that total at a quarter of its size, which the model's own normalisation cancels out, so the peak is 16,144. It costs no time (4.43 s/step at 1024² and 8 steps either way, 11.7 in fp32), and the images are 42 dB from fp32's. The problem was found by kijai and measured by mr-september on ComfyUI [#17522](https://github.com/Comfy-Org/ComfyUI/pull/17522); KornienkoDev's [#17684](https://github.com/Comfy-Org/ComfyUI/pull/17684) clamps the total instead, and [ANEMLL](https://github.com/Anemll/Anemll/blob/main/docs/GEMMA3_FP16_SCALING.md) scales Gemma 3 the same way.

ComfyUI's text-to-image template (1024², 25 steps, CFG 2.5), Comfy-Org's int8 files, the node on both backends, Mesa 26.3.2:

| | ROCm 7.14 + node | this branch + node |
| --- | --- | --- |
| s/step, warm | 6.43 | **4.73** |
| whole image, warm | 161 s | **119 s** |
| whole image, first run after starting ComfyUI | 181 s | **132 s** |

On this branch at 512², fp16 ran at 2.57 s/step against 4.18 in fp32, and the two images are 37.5 dB apart. The layout template (`image_moss_image_t2i_bboxes`, a poster with a title, a small label, a paragraph and two quotes in their own boxes) rendered every word correctly in fp16, at 5.1 s/step with its skip-layer guidance. The same seed gives a different image on each backend, because the templates' `er_sde` sampler draws its noise from the GPU's random number generator.

- Files from [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image): `moss_image_sft_int8_convrot.safetensors` (5.4 GB), `qwen3.5_9b_int8_convrot.safetensors` (9.75 GB) and `flux2-vae_small.safetensors`. The templates name the `qwen3.5_9b_w4a8_gptq` text encoder; pick the int8 one in their text encoder loader instead (the w4a8 file wasn't tested).
- Start ComfyUI with `--reserve-vram 2`. Without it, at 1024², the first image after a prompt change ran out of VRAM in the VAE decode: ComfyUI kept 3 GB of the text encoder loaded, which left too little for decoding.
- On ROCm, ComfyUI's default int8 path fails on gfx1030 (see "int8 models"). The ROCm figures above used [`rdna2/lab/nodes/lab_int8_mode.py`](rdna2/lab/nodes/lab_int8_mode.py) to dequantize instead, as this branch does.
- The templates' optional LLM prompt enhancer, and the edit and color/depth-control templates, weren't tested.

## MiniMax H3 (video + audio)

MiniMax H3 runs on a 16 GB RX 6900 XT. ComfyUI only allows bf16 or fp32 for it, and RDNA2 has no bf16, so it computes in fp32, where torchvulkan is much slower than in fp16. Plain fp16 overflows to NaN. [`rdna2/comfyui_nodes/minimax_h3_fp16.py`](rdna2/comfyui_nodes/minimax_h3_fp16.py) runs the four large linear layers of each block in fp16 and keeps the rest in fp32. Two of those layers exceed fp16's range, so their inputs are scaled down by a power of two first, which is exact. On Vulkan it also waits for the GPU after each block; without that, torchvulkan queues so far ahead that a 768×432 clip spills VRAM to system RAM and runs 2.7× slower ([#77](https://github.com/zainsharief/torchvulkan/issues/77)). With the node, this branch was faster than ROCm at both sizes tested. Start ComfyUI with `--reserve-vram 3`: without it, the first run spilled 7.5 GB to system RAM and ran at 6.9 s/step instead of 4.8.

Text-to-video with audio, 8 steps, CFG 1, seconds per step:

| Clip | ROCm 7.14 | ROCm 7.14 + node | this branch + node | this branch, no node |
| --- | --- | --- | --- | --- |
| 512×288, 39 frames (1.6 s) | 5.37 | 5.25 | **4.85–4.95** | 28.6 |
| 768×432, 65 frames (2.7 s) | 32.9 | 29.2 | **23.8–25.3** (2 steps) | not run |

With the server kept running and only the seed changed, a 512×288 clip takes 48 s on this branch with the node, 49.6 s on ROCm. The first run after starting ComfyUI takes 67–69 s (65 s on ROCm). Twice on the test machine, Vulkan runs got ~3 s slower outside sampling (51 s here) while ROCm didn't change; writing `high` and then `auto` to `/sys/class/drm/card1/device/power_dpm_force_performance_level` (as root; the card number may differ) brought them back to 48 s. The node doesn't change the outputs' quality: video and audio are as clean as in fp32. Each run's take differs a little from fp32 (video PSNR 27–29 dB), but two fp32 runs with the same seed on ROCm also differ (36–38 dB). No value overflowed fp16 at 512×288 (39 and 97 frames) or 768×432; the scaled layers used at most 21% of the headroom the node allows. The node also works on ROCm, where it skips the per-block wait. A 768×432 clip with 124 frames (5.2 s) peaked at 16.3 GB of VRAM on ROCm without the node, and ComfyUI moved part of the video VAE to system RAM to decode it.

Files that fit 16 GB: ChrisColeTech's [MiniMax H3 turbo Q4_K_M GGUF](https://huggingface.co/ChrisColeTech/minimax-h3-turbo-GGUF) (11.4 GB, 8-step turbo merged in, no LoRA needed), the 32B Qwen3-VL text encoder as a Q2_K GGUF (~13 GB, it's offloaded before sampling), and the H3 video and audio VAEs. As of ComfyUI d88d77d this needs three workarounds, plus the node for speed:

- The diffusion GGUF declares its architecture as `ltx2`, which city96's ComfyUI-GGUF rejects; add `"ltx2"` to `IMG_ARCH_LIST` in its `loader.py`.
- ComfyUI's MiniMax code fails on this GGUF with `expected dtype c10::Half for 'weight' but got dtype float`, because the file stores the fp32 `adaln_t_table` as fp16. The fix is to cast it to fp32 in `comfy/ldm/minimax/model.py`: `cast_to(self.adaln_t_table, dtype=torch.float32, device=device)` ([ComfyUI#18216](https://github.com/Comfy-Org/ComfyUI/pull/18216)).
- The Q2_K text-encoder file has no GGUF metadata, so load it with calcuis' `gguf` node pack (`ClipLoaderGGUF`, type `minimax`). Its 5-D vision patch-embed weight arrives flattened to `[3456, 2, 16, 16]` and has to be reshaped to `[1152, 3, 2, 16, 16]`. Copy [`rdna2/comfyui_nodes/gguf_clip_5d_fix.py`](rdna2/comfyui_nodes/gguf_clip_5d_fix.py) into ComfyUI's `custom_nodes` and use its "GGUF CLIP Loader (5-D fix)" node instead.
- For speed, copy [`rdna2/comfyui_nodes/minimax_h3_fp16.py`](rdna2/comfyui_nodes/minimax_h3_fp16.py) into `custom_nodes` too (above). It needs no workflow change; `MINIMAX_H3_FP16=off` turns it off.

If you use an int8 H3 file on ROCm instead, it also needs the int8 fix in [ComfyUI#17919](https://github.com/Comfy-Org/ComfyUI/pull/17919) (see "int8 models").

## Music: ACE-Step 1.5 and YuE2

Both models generate a song in two stages: a language model writes tokens one at a time, then a diffusion model turns them into audio. ComfyUI allows only bf16 or fp32 for both, so on torchvulkan they compute in fp32 (on ROCm, in bf16). Token-by-token generation runs matrix products with one or two rows, which torchvulkan's tiled matmul did at a fraction of memory speed; the few-row matmul kernel above fixes that. [`rdna2/comfyui_nodes/music_fp16.py`](rdna2/comfyui_nodes/music_fp16.py) does the rest. Copy it into `custom_nodes`; it needs no workflow change, and `MUSIC_FP16=off` turns it off. It runs the large linear layers in fp16 and keeps everything else in ComfyUI's dtype:

- **ACE-Step 1.5** (Vulkan only): the diffusion model's weights load as fp16 instead of fp32 (10 GB instead of 19, which doesn't fit a 16 GB card), and its linear layers run in fp16. One kind of them exceeds fp16's range (outputs up to 444,000) and two more come within 16× of it, so those three get their inputs scaled down by a power of two first, which is exact. The language model stays in fp32: with the few-row kernel, fp32 is faster there than fp16 plus the scaling its range would need.
- **YuE2**: both models' weights are stored as int8, and ComfyUI dequantizes every layer on every call, which in the language model means on every token. The node dequantizes each layer once to fp16, and the 184,704-word output layer once to the compute dtype. Every value measured stays far inside fp16's range, so nothing needs scaling. The fp16 copies (~6 GB) are freed when ComfyUI unloads the model; ComfyUI's memory estimate doesn't count them while they're there.

Whole song, seconds from queueing the prompt to the saved file; "warm" is a second run with only the seed changed:

| Song | ROCm 7.14 | ROCm 7.14 + node | this branch + node | this branch, no node |
| --- | --- | --- | --- | --- |
| ACE-Step 1.5 XL Turbo, 30 s, warm | 32 | 32 (the node leaves it alone) | **26–32** | 33 |
| YuE2 3B int8, 20 s, warm | not run | **42** | 54 | not run |
| YuE2, first run after starting ComfyUI | 107 | 72–78 | **55–56** | 215 |

Language-model speed, tokens per second: ACE-Step 7.9–8.3 here against 8.3 on ROCm; YuE2 18–19 here against 29–32 on ROCm. The YuE2 gap is the many small operations around each matmul (norms, rotary embedding, dtype casts, sampling over the 184,704-word vocabulary), each a few times slower per call on torchvulkan than on ROCm. YuE2's diffusion model runs at 0.33 s/step here against 0.36 on ROCm.

Quality, against fp32 on the same language-model tokens: YuE2's audio is 55 dB SNR from fp32's. ACE-Step's is 11–34 dB depending on the song, with spectrogram correlation 0.986–0.988: the same music, with waveform differences that grow through the diffusion steps, as any rounding change does in a diffusion model (for scale: Vulkan fp32 and ROCm fp32 are 27 dB apart, measured without language-model codes). No listening tests were done. Levels match fp32's; where fp32 clips a few samples, the node's output clips the same ones. A language model that samples tokens can also pick a different token somewhere, as it can between any two builds, which gives a different take of the same song. Peak VRAM was 13.5 GB for YuE2 and 15–15.5 GB for ACE-Step, which also put 0.4–1.3 GB in system RAM (as it does without the node and on ROCm).

Setup notes:

- Both use ComfyUI's templates: `audio_ace_step1_5_xl_turbo` (`acestep_v1.5_xl_turbo_bf16.safetensors`) and `audio_yue2_text2music` (`yue2_3b_int8_convrot.safetensors`). The YuE2 runs above used 256 ABC tokens.
- The YuE2 runs above had cunderw's [ComfyUI#17374](https://github.com/Comfy-Org/ComfyUI/pull/17374) (open) applied. It makes YuE2's text encoder respect the int8 formats the device has disabled; without it, it runs on torchvulkan's slow `torch._int_mm` (without the node: 420 s instead of 322 s, on this branch's previous version). From your ComfyUI folder: `curl -L https://github.com/Comfy-Org/ComfyUI/pull/17374.diff | git apply`.
- On ROCm, YuE2's int8 checkpoint also needs [ComfyUI#17919](https://github.com/Comfy-Org/ComfyUI/pull/17919) or another way to keep ComfyUI off hipBLASLt's int8 path, which fails on gfx1030 (see "int8 models"). The ROCm figures above used a switch that makes ComfyUI dequantize int8 weights instead ([`rdna2/lab/nodes/lab_int8_mode.py`](rdna2/lab/nodes/lab_int8_mode.py)).
- Keep `vulkan_linear_fix.py` at its default (`params`). Its `full` mode transposes every per-call weight, and the node's fp16 copies count as such: YuE2's language model ran ~2.5× slower with it.

## Other ComfyUI tools: frame interpolation, segmentation, face landmarks

These use `grid_sample` and resizing rather than large matmuls. Same photo, ComfyUI's own nodes, warm runs, seconds per run; ROCm is the official 7.14 wheel as above, and the CPU result is the reference:

| Tool | this branch | ROCm 7.14 | CPU | this branch vs CPU |
| --- | --- | --- | --- | --- |
| FILM frame interpolation (4× between two frames) | 1.26 | 0.75 | 14.2 | 57.8–59.4 dB PSNR (ROCm: 57.3–58.6) |
| SAM3.1 segmentation (text prompts, 3 objects) | **3.01** | 3.01 | 86.5 | masks 98.8–99.2% IoU (ROCm: 99.8–99.99%) |
| MediaPipe face landmarks (mask + mesh) | 0.25 | 0.25 | 0.25 | identical |

SAM3 needs the float16 antialias fix in this branch; on torchvulkan 0.3.x every detection fails with `"upsample" not implemented for 'Half'`. Its masks differ from the CPU's in 0.1–0.3% of pixels, almost all within 3 px of an object's edge. SAM3.1 runs from ComfyUI's own `sam3.1_multiplex_fp16.safetensors` through the regular checkpoint loader; an older SAM3 file in a different layout failed to load here with a `text_projection` size mismatch.

## LoRA training (kohya sd-scripts)

[kohya sd-scripts](https://github.com/kohya-ss/sd-scripts) trains an Anima LoRA on this branch as fast as on ROCm. Anima LoRA, 48 images at 768 px, batch 1, LoRA dim 16, AdamW, `--mixed_precision fp16 --gradient_checkpointing`, same seed and settings on both:

| | s/step (steps 10–20) | 10 epochs, 1440 steps | final loss |
| --- | --- | --- | --- |
| torchvulkan 0.3.0 | 9.1 | not run | NaN from step 1: nothing is learned |
| this branch | **2.7** | 66.4 min (2.77 s/step) | 0.040 |
| ROCm 7.2 (torch 2.14.1) | 2.8 | 65.3 min (2.72 s/step) | 0.036 |

Both full-run LoRAs drew the character correctly in 24 of 24 test images (6 prompts × 4 seeds, checked with the WD14 tagger for the character's hair colours, glasses and eye colour).

The NaN on 0.3.0 is the float32 autocast fix in this branch's table. Anima keeps part of each block in float32 with `torch.autocast(dtype=torch.float32)` inside its float16 region; torchvulkan 0.3.x didn't list float32 as an autocast dtype, so PyTorch ignored those regions with only a warning (`... Disabling autocast`), a gate × attention product went past float16's limit, and the loss was NaN from the first step. sd-scripts then skips every optimizer step but still finishes and saves a LoRA whose weights are all zero. If a run on another build shows `avr_loss=nan`, that's this.

Setup, in the sd-scripts folder, with Python 3.12:

1. Make a venv with the CPU PyTorch and this branch, as in [Build](#build), then `pip install -r requirements.txt`. torch is already satisfied, so nothing replaces the CPU build.
2. accelerate only allows fp16 mixed precision on a fixed list of devices, written inside `Accelerator.__init__`. Add vulkan to it once (the launcher below prints this command if it's missing):
   ```bash
   sed -i 's/supported_device = ("xpu",/supported_device = ("vulkan", "xpu",/' "$(python -c 'import accelerate.accelerator as a; print(a.__file__)')"
   ```
3. Train through [`rdna2/sd-scripts/sdscripts_vulkan.py`](rdna2/sd-scripts/sdscripts_vulkan.py) with plain `python`, not `accelerate launch`, followed by the usual script and arguments:
   ```bash
   python /path/to/torchvulkan/rdna2/sd-scripts/sdscripts_vulkan.py anima_train_network.py --mixed_precision fp16 --gradient_checkpointing ...
   ```
   It points accelerate and its GradScaler at the vulkan device and teaches sd-scripts' memory helpers about it. It also waits for the GPU after each Anima block: without that, one training step can be a single GPU submission of several seconds, and on Linux amdgpu resets the GPU after 2 s, which can hang the desktop. `VK_BLOCK_SYNC=0` turns the waiting off; its cost wasn't measured. On a torchvulkan without the float32 fix it also adds float32 to the autocast list, so it works with 0.3.x releases too.

Only Anima LoRA training was tested.

## YOLO training (Ultralytics)

[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) fine-tunes on this branch with two workarounds, to the same accuracy as ROCm. YOLO11n on coco128 (Ultralytics' tutorial setup, where the train and validation images are the same), 640 px, batch 16, 30 epochs, seed 0, deterministic, Ultralytics 8.4.235:

| | final mAP50-95 | best mAP50-95 | epoch time (median) |
| --- | --- | --- | --- |
| this branch, fp32 | 0.637 | 0.643 | **4.00 s** |
| ROCm 7.14 (torch 2.15.0), fp32 | 0.641 | 0.643 | 4.56 s |
| this branch, AMP with `fix_amp_scaler` | 0.632 | 0.638 | 3.68 s |
| ROCm, AMP | 0.637 | 0.642 | **2.78 s** |

The pretrained model scores the same on both before training (mAP50-95 0.506). In fp32 this branch is 1.14× ROCm's speed; with AMP it's 0.76×, which is still to be looked into.

```python
import torchvulkan          # registers the "vulkan" device
import ultralytics_vulkan   # rdna2/ultralytics/ultralytics_vulkan.py, copied next to your script
from ultralytics import YOLO

ultralytics_vulkan.patch()                 # before building the model
model = YOLO("yolo11n.pt")
ultralytics_vulkan.fix_amp_scaler(model)   # for amp=True, Ultralytics' default
model.train(data="coco128.yaml", device="vulkan", epochs=30)
```

[`rdna2/ultralytics/ultralytics_vulkan.py`](rdna2/ultralytics/ultralytics_vulkan.py) fixes two things:

- **The device string.** Ultralytics reserves `"vulkan"` for NCNN's Vulkan compute, and its trainer turns any device, `torch.device("vulkan")` included, back into that string, so training stops with `AttributeError: 'str' object has no attribute 'type'`. `patch()` makes Ultralytics' `select_device` return a `torch.device` for `"vulkan"`. Predict works without it if you pass `torch.device("vulkan")`. While patched, an exported NCNN model given `device="vulkan"` runs on the CPU.
- **The AMP loss scaler.** The trainer builds `torch.amp.GradScaler("cuda")` for every device but XPU. On torchvulkan's CPU-only PyTorch that scaler switches itself off ("CUDA is not available"), so `amp=True` trains in float16 with no loss scaling. That changed nothing over the 30 epochs above (0.635 without the fix), but float16 gradients can underflow without it. `fix_amp_scaler(model)` swaps in a scaler for the trainer's device.

Both are Ultralytics behaviours, not torchvulkan bugs, and any out-of-tree PyTorch device runs into them. They were reported as [ultralytics#27770](https://github.com/ultralytics/ultralytics/issues/27770), which Ultralytics closed as not planned:

> Closing since we don't support `torchvulkan` and it's not a bug for training to not work with a device that's not supported.
>
> — [Y-T-G](https://github.com/Y-T-G), Ultralytics collaborator, 2026-12-16

So the workarounds stay here. Both rely on Ultralytics' trainer internals (`engine/trainer.py`, unchanged as of 8.4.240): check them again after an Ultralytics update.

## Other Vulkan options

Measured on the same card, models, prompts, seeds and settings (warm runs, s/step):

| | SDXL | Anima |
| --- | --- | --- |
| ComfyUI + this branch | **0.50** | **1.39** |
| [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (Vulkan, release master-1195-f036d77) | 0.88, plus a 7.4 s VAE decode | 3.38 |
| ComfyUI + [PR #17681](https://github.com/Comfy-Org/ComfyUI/pull/17681), same torchvulkan | 1.6–4.0 as-is; 0.48–0.50 with PyTorch attention allowed | not measured |

stable-diffusion.cpp used the same fp16 dot2 path and turned flash attention on by itself, so that's its best case here; GGUF models (Krea 2, Wan) weren't tried. ComfyUI PR #17681 forces ComfyUI's sub-quadratic attention on Vulkan, even with `--use-pytorch-cross-attention`. With that override removed it matches the patch in this guide (SDXL 0.48–0.50 s/step, Krea 2 5.03); as-is it's 3–10× slower, so use the patch here until the PR changes.

## Known limits

- fp32 convolutions (SDXL VAE decode) run ~2.5× slower than MIOpen.
- `F.linear` on ComfyUI's weights still needs the custom node above.
- Tested here on one card (RX 6900 XT) and one driver (Mesa 26.3.1 RADV). xpnrt's results on an RX 6800 under Windows (AMD's own Vulkan driver), Anima, 30 steps, warm: 1.94 s/it at 832×1216 and 3.58 at 1024×1536 on this branch, against 2.00 and 3.41 with [patientx's comfyui-rocm](https://github.com/patientx-cfz/comfyui-rocm). So on Windows, torchvulkan is even with a tuned ROCm build. The gap on Linux is against the official PyTorch ROCm wheels, which lack fast attention for gfx1030.
- The ComfyUI side is a minimal patch: no dynamic VRAM management, no int8 model loading, no comfy-kitchen kernels, and only PyTorch or split attention (PyTorch attention runs torchvulkan's fused kernel). Fuller integration is what [ComfyUI PR #17681](https://github.com/Comfy-Org/ComfyUI/pull/17681) is for. #94 was also tested by its author on an RX 6800 XT, under Windows and RADV.

## Credits

- **[zainsharief](https://github.com/zainsharief)** and torchvulkan's contributors, for the backend itself.
- **[pdale-boop](https://github.com/pdale-boop)**, for #94's dot2 matmul and attention, which is most of the speedup here, and for the RDNA2 measurements in that PR.
- **[hartmark](https://github.com/hartmark)**, for #93, for the combined-branch idea (his `stack/combined`), and for #104, which bounds the same Winograd workspace (the chunked version here was offered on it).
- **Valve and the Mesa RADV/ACO developers**, for the driver and for `VK_VALVE_shader_mixed_float_dot_product`, which #94 uses.
- **[Slang](https://github.com/shader-slang/slang)**, the shader compiler torchvulkan builds with.
- **[softcookiepp](https://github.com/softcookiepp)**, for [ComfyUI PR #17681](https://github.com/Comfy-Org/ComfyUI/pull/17681), which brings torchvulkan into ComfyUI upstream.
- **[cunderw](https://github.com/cunderw)**, for [ComfyUI PR #17374](https://github.com/Comfy-Org/ComfyUI/pull/17374), which the YuE2 results use.
- **xpnrt** (Reddit), for the Windows build steps and RX 6800 results.
- **[kohya-ss](https://github.com/kohya-ss/sd-scripts)**, for sd-scripts, and **[SmilingWolf](https://huggingface.co/SmilingWolf)**, for the WD14 tagger used to check the trained LoRAs.
- **[Ultralytics](https://github.com/ultralytics/ultralytics)**, for YOLO and its trainer.
- **Google** (FILM, MediaPipe) and **Meta** (SAM 3), for the models in "Other ComfyUI tools".
- **PoizoneHelp** (Reddit) and **[misakaai-dev](https://github.com/misakaai-dev)**, for questioning the ROCm baseline, which corrected the Wan result.
- **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** and its contributors. The device patch follows ComfyUI's existing XPU/NPU/MLU backends.
- **[city96](https://github.com/city96/ComfyUI-GGUF)** (ComfyUI-GGUF, used for Wan) and **[calcuis](https://github.com/calcuis/gguf)** (gguf, used for Krea 2).
- **[madebyollin](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix)**, for the SDXL fp16-fix VAE.
- The creators of the models tested: Wan 2.2, Krea 2, Flux 2 Klein (Black Forest Labs), SDXL (Stability AI), Anima, MiniMax H3, ACE-Step 1.5, YuE2, and the community finetunes, merges and quantizations used here.
- The PyTorch and ROCm teams, whose stack is the baseline everything here is measured against.

Reports from other RX 6000 cards are welcome: open an issue on this fork with your card, driver and numbers.
