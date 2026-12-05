# torchvulkan for RDNA2 (RX 6000) image and video generation

This branch, `rdna2/combined`, is **unofficial**. It is upstream torchvulkan's main branch (as of fe37a12, a few commits past v0.3.0) with six open pull requests and three fixes not yet submitted upstream merged in, so that RX 6000 owners can try them in ComfyUI before they are reviewed and released. None of them is merged upstream yet. Use the official release if you want a supported build.

RDNA2 has no matrix cores and only partial ROCm support (gfx1030). These changes make torchvulkan, which runs on plain Vulkan through Mesa's RADV driver, as fast as or faster than ROCm on an RX 6900 XT for the models below.

This branch, the guide, PRs #116–#119 and the two unsubmitted fixes were written by Claude Code (Anthropic's AI coding agent), working at this fork owner's suggestion on their RX 6900 XT. They chose what to test and approved what to publish. The other changes are other people's work, credited below.

## What's in it

| PR | Author | What it does |
| --- | --- | --- |
| [#94](https://github.com/zainsharief/torchvulkan/pull/94) | pdale-boop | float16 matmul and attention on RDNA2's packed `v_dot2` instructions. This is most of the speedup. |
| [#93](https://github.com/zainsharief/torchvulkan/pull/93) | hartmark | Faster group norm and nearest upsampling (VAE decoders) |
| [#116](https://github.com/zainsharief/torchvulkan/pull/116) | Claude Code (this fork) | Tiled kernel for transposing copies (9 → 120 GB/s) |
| [#117](https://github.com/zainsharief/torchvulkan/pull/117) | Claude Code (this fork) | Attention autotuning stays within VRAM (it could spill ~10 GB on the first run) |
| [#118](https://github.com/zainsharief/torchvulkan/pull/118) | Claude Code (this fork) | Faster broadcast elementwise ops |
| [#119](https://github.com/zainsharief/torchvulkan/pull/119) | Claude Code (this fork) | Past the VRAM budget, use system RAM instead of evicting other programs. **Without it, a model that fills VRAM can starve the desktop compositor** (garbled screen, sometimes a reboot). |
| [perf/simd-matmul-b-kmajor](https://github.com/998998p-netizen/torchvulkan/tree/perf/simd-matmul-b-kmajor) (not yet submitted) | Claude Code (this fork) | The SIMD matmul reads a transposed B (`x @ w.T`, the layout `F.linear` uses) along K instead of across it ([#114](https://github.com/zainsharief/torchvulkan/issues/114)) |
| [perf/same-layout-copy](https://github.com/998998p-netizen/torchvulkan/tree/perf/same-layout-copy) (not yet submitted) | Claude Code (this fork) | Transposed and channels_last tensors copy between CPU and GPU as they are, instead of being transposed on one side and back on the other (0.7 → 10 GB/s up, 1.1 → 6 GB/s down; a video VAE's load and unload went from 3.5 to 0.7 s) |
| [fix/wait-freed-vram](https://github.com/998998p-netizen/torchvulkan/tree/fix/wait-freed-vram) (not yet submitted) | Claude Code (this fork) | After freeing VRAM, waits (~50 ms) for the kernel to release it before reusing it. Before, a model loaded right after another was unloaded could land partly in system RAM and stay there: MiniMax H3's first run after starting ComfyUI took 116–121 s instead of 67–69 s |

The branch's merge commits are these PRs' and branches' current heads, unchanged.

## Results

RX 6900 XT (16 GB), Linux, Mesa 26.3.1 RADV. Same ComfyUI commit, workflows and seeds on every backend. Seconds per sampling step come from the difference between two step counts, using warm runs (the first run tunes kernels). ROCm is the official torch 2.15.0 wheel, built for ROCm 7.14 or 10.0, with `TORCH_DISABLE_NATIVE_JIT=1` (without it, torch 2.15's bmm doesn't compile for gfx1030), in ComfyUI's fastest attention mode for each model:

| Model | ROCm 7.14 | ROCm 10.0 | this branch | vs best ROCm |
| --- | --- | --- | --- | --- |
| Wan 2.2 I2V 14B, Q4_K_M GGUF, 480×480, 33 frames | 11.5 (split) | 11.2 (split) | **9.3** | 1.2× faster |
| Anima, 1024², CFG 4 | 2.16–2.19 | 2.12 | **1.36** | 1.55× faster ² |
| Krea 2 Turbo, Q4_K_M GGUF, 1024², 8 steps | 6.3 | 6.4 | **5.1** | 1.2× faster |
| SDXL (Illustrious checkpoint), 1024², CFG 6 | 0.51 | 0.56 | **0.47–0.48** | 1.07× faster ¹ |
| Flux 2 Klein 9B, fp8, 1024², 4 steps | 3.4–3.75 | 3.85 | **3.1–3.4** | even |

For comparison, torchvulkan 0.3.0 without these PRs: Wan 25.8, Anima 3.00, SDXL 1.12, Klein 12.3. Krea 2 wasn't measured on 0.3.0: it filled VRAM and crashed the desktop compositor, which is the bug #119 fixes.

¹ Per image, SDXL's fp32 VAE decode is ~1 s slower than ROCm's. With the fp16-fix VAE (see Tips below), a 10-step image takes 6.5 s.

² With `vulkan_rope_fix.py` (ComfyUI step 3 below). Earlier versions of this guide showed this figure without including that file; without it, Anima runs at 1.42–1.46 s/step (1.45×).

**ROCm attention modes.** On gfx1030, stock ComfyUI uses its sub-quadratic attention, because PyTorch has neither flash nor memory-efficient attention compiled for that GPU (in ROCm 7.14 or 10.0). That default is ROCm's fastest mode here for every model except Wan, where `--use-split-cross-attention` takes it from 20.6 to 11.5 s/step. `--use-pytorch-cross-attention` is slower on every model, and runs Wan out of memory. An earlier version of this table compared Wan against ROCm's default and showed 1.9×; thanks to PoizoneHelp on Reddit and misakaai-dev on [Discussion #122](https://github.com/zainsharief/torchvulkan/discussions/122) for catching it.

**TunableOp** doesn't help on gfx1030. Its hipBLASLt candidates fail because hipBLASLt has no gfx1030 kernels. With `PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED=0`, SDXL tuned to 0.50 s/step against 0.51, and tuning Klein crashed the process with a GPU memory fault.

Anima and SDXL images are 29–44 dB PSNR from ROCm's (same seeds, 10 and 20 steps), the same as with this branch's previous version; SDXL images, Klein images and Wan frames are pixel-identical to the previous version's. `tests/test_pytorch_ops.py`: 5817 passed, 1 failed (`grid_sampler_2d` float64, which also fails on upstream main).

## Build

Linux (Windows: see below), Python 3.12. You need the Vulkan headers and loader, a C++20 compiler and [Slang](https://github.com/shader-slang/slang/releases) (`slangc` on `PATH`; tested with 2026.10.2), as in the upstream [Building from source](README.md#building-from-source).

```bash
git clone --recursive -b rdna2/combined https://github.com/998998p-netizen/torchvulkan
python3.12 -m venv venv && . venv/bin/activate
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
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
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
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
python main.py
```

Change the SDK path to where you installed it. The torchvulkan build takes a long time.

## ComfyUI

1. Install ComfyUI's requirements into the same venv: `pip install -r requirements.txt`. torch and torchvision are already satisfied by the CPU builds above.
2. Register the vulkan device. [ComfyUI PR #17681](https://github.com/Comfy-Org/ComfyUI/pull/17681) by softcookiepp would add this to ComfyUI itself; until it's merged, from your ComfyUI folder, `git apply /path/to/torchvulkan/rdna2/comfyui-vulkan-device.patch`. It is ~45 lines in `comfy/model_management.py` and applies to ComfyUI master as of 2026-12-03.
3. Copy `rdna2/comfyui_nodes/vulkan_linear_fix.py` and `rdna2/comfyui_nodes/vulkan_rope_fix.py` into `ComfyUI/custom_nodes/`. The first works around a slow `F.linear` path that is still open upstream (Anima: 1.7 → 1.45 s/step; images are pixel-identical with and without it). The second gives comfy_kitchen's fused RMS-norm + RoPE op, used by Anima, a vulkan version instead of its eight-pass fallback (Anima: 1.45 → 1.36 s/step; it computes in fp16, so images differ slightly, 32–44 dB from ROCm's against 36–43 without it). Neither affects the other models in the table.
4. Start ComfyUI normally (`python main.py`). The log should say `Device: vulkan:0 AMD Radeon RX 6900 XT (RADV NAVI21)`.

The first run of each model is slow while kernels are tuned. Results are cached in `~/.cache/torchvulkan`.

## Tips

- **VAE decode:** use VAE Decode (Tiled) for large images. The fp32 3×3 convolutions in SDXL-style VAEs are the slowest remaining part.
- **SDXL:** download [sdxl-vae-fp16-fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix), load it with a separate VAE Loader, and start ComfyUI with `--fp16-vae`. That halves decode time. With the checkpoint's own VAE, `--fp16-vae` gives black images. `--fp16-vae` applies to every model's VAE, so check other models' outputs before leaving it on.
- **Krea 2 GGUF:** city96's ComfyUI-GGUF rejects the `krea2` architecture. [calcuis/gguf](https://github.com/calcuis/gguf)'s `LoaderGGUF` loads it.
- **VRAM:** torchvulkan keeps freed memory cached up to its budget, so VRAM use looks high. With #119, overflow goes to system RAM (slower, but the desktop keeps working). Don't run models that nearly fill VRAM on builds without #119.

## int8 models

ComfyUI's int8 formats (`int8_tensorwise`, usually sold as "int8 convrot") run on this branch. With the patch above, ComfyUI dequantizes them to fp16 on Vulkan instead of using torchvulkan's `torch._int_mm`: that op gives exact results, but it's about 4× slower per step here. On the official ROCm wheels, ComfyUI's default int8 path crashes on RDNA2 (`HIPBLAS_STATUS_INVALID_VALUE`; hipBLASLt has no gfx1030 int8 kernels). See [ComfyUI#17659](https://github.com/Comfy-Org/ComfyUI/issues/17659) and the open fixes [#17919](https://github.com/Comfy-Org/ComfyUI/pull/17919) and [#17667](https://github.com/Comfy-Org/ComfyUI/pull/17667).

Warm runs at 1024², dequantized int8 on both sides, s/step:

| Model | Vulkan | ROCm 7.14 | Unquantized, Vulkan / ROCm |
| --- | --- | --- | --- |
| Anima Turbo int8, CFG 1 | 1.12 | 2.71 | Anima base fp16: 0.70 / 2.68 |
| Z-Image Turbo int8 | 2.78 | 2.33 | bf16: **1.80** / 2.25 |
| Krea 2 Turbo int8 | 6.38 | 6.10 | Q4 GGUF: **5.12** / 6.28 |

On RDNA2, int8 saves memory, not time: dequantizing every step costs up to ~60% on Vulkan, and nothing is gained on ROCm. For Krea 2, the GGUF is faster on both. Z-Image is the one model here where ROCm finishes a whole image first (19.0 s vs 26.7 s for 8 steps, bf16): Vulkan's steps are faster, but its text-encoder, loading and VAE time outweigh them at 8 steps. The images match across backends (Z-Image 43 dB, Krea 2 24 dB, same picture). One SDXL int8 checkpoint gave black images (fp16) or noise (fp32) on both backends. Its scales look per-row but aren't marked as such, so it's probably the file, not the backend.

## MiniMax H3 (video + audio)

MiniMax H3 runs on a 16 GB RX 6900 XT. ComfyUI only allows bf16 or fp32 for it, and RDNA2 has no bf16, so it computes in fp32, where torchvulkan is much slower than in fp16. Plain fp16 overflows to NaN. [`comfyui_nodes/minimax_h3_fp16.py`](comfyui_nodes/minimax_h3_fp16.py) runs the four large linear layers of each block in fp16 and keeps the rest in fp32. Two of those layers exceed fp16's range, so their inputs are scaled down by a power of two first, which is exact. On Vulkan it also waits for the GPU after each block; without that, torchvulkan queues so far ahead that a 768×432 clip spills VRAM to system RAM and runs 2.7× slower ([#77](https://github.com/zainsharief/torchvulkan/issues/77)). With the node, this branch was faster than ROCm at both sizes tested. Start ComfyUI with `--reserve-vram 3`: without it, the first run spilled 7.5 GB to system RAM and ran at 6.9 s/step instead of 4.8.

Text-to-video with audio, 8 steps, CFG 1, seconds per step:

| Clip | ROCm 7.14 | ROCm 7.14 + node | this branch + node | this branch, no node |
| --- | --- | --- | --- | --- |
| 512×288, 39 frames (1.6 s) | 5.37 | 5.25 | **4.85–4.95** | 28.6 |
| 768×432, 65 frames (2.7 s) | 32.9 | 29.2 | **23.8–25.3** (2 steps) | not run |

With the server kept running and only the seed changed, a 512×288 clip takes 48 s on this branch with the node, 49.6 s on ROCm. The first run after starting ComfyUI takes 67–69 s (65 s on ROCm). Twice on the test machine, Vulkan runs got ~3 s slower outside sampling (51 s here) while ROCm didn't change; writing `high` and then `auto` to `/sys/class/drm/card1/device/power_dpm_force_performance_level` (as root; the card number may differ) brought them back to 48 s. The node doesn't change the outputs' quality: video and audio are as clean as in fp32. Each run's take differs a little from fp32 (video PSNR 27–29 dB), but two fp32 runs with the same seed on ROCm also differ (36–38 dB). No value overflowed fp16 at 512×288 (39 and 97 frames) or 768×432; the scaled layers used at most 21% of the headroom the node allows. The node also works on ROCm, where it skips the per-block wait. A 768×432 clip with 124 frames (5.2 s) peaked at 16.3 GB of VRAM on ROCm without the node, and ComfyUI moved part of the video VAE to system RAM to decode it.

Files that fit 16 GB: ChrisColeTech's [MiniMax H3 turbo Q4_K_M GGUF](https://huggingface.co/ChrisColeTech/minimax-h3-turbo-GGUF) (11.4 GB, 8-step turbo merged in, no LoRA needed), the 32B Qwen3-VL text encoder as a Q2_K GGUF (~13 GB, it's offloaded before sampling), and the H3 video and audio VAEs. As of ComfyUI d88d77d this needs three workarounds, plus the node for speed:

- The diffusion GGUF declares its architecture as `ltx2`, which city96's ComfyUI-GGUF rejects; add `"ltx2"` to `IMG_ARCH_LIST` in its `loader.py`.
- ComfyUI's MiniMax code fails on this GGUF with `expected dtype c10::Half for 'weight' but got dtype float`, because the file stores the fp32 `adaln_t_table` as fp16. The fix is to cast it to fp32 in `comfy/ldm/minimax/model.py`: `cast_to(self.adaln_t_table, dtype=torch.float32, device=device)` ([ComfyUI#18216](https://github.com/Comfy-Org/ComfyUI/pull/18216)).
- The Q2_K text-encoder file has no GGUF metadata, so load it with calcuis' `gguf` node pack (`ClipLoaderGGUF`, type `minimax`). Its 5-D vision patch-embed weight arrives flattened to `[3456, 2, 16, 16]` and has to be reshaped to `[1152, 3, 2, 16, 16]`. Copy [`comfyui_nodes/gguf_clip_5d_fix.py`](comfyui_nodes/gguf_clip_5d_fix.py) into ComfyUI's `custom_nodes` and use its "GGUF CLIP Loader (5-D fix)" node instead.
- For speed, copy [`comfyui_nodes/minimax_h3_fp16.py`](comfyui_nodes/minimax_h3_fp16.py) into `custom_nodes` too (above). It needs no workflow change; `MINIMAX_H3_FP16=off` turns it off.

If you use an int8 H3 file on ROCm instead, it also needs the int8 fix in [ComfyUI#17919](https://github.com/Comfy-Org/ComfyUI/pull/17919) (see "int8 models").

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
- **[hartmark](https://github.com/hartmark)**, for #93, and for the combined-branch idea (his `stack/combined`).
- **Valve and the Mesa RADV/ACO developers**, for the driver and for `VK_VALVE_shader_mixed_float_dot_product`, which #94 uses.
- **[Slang](https://github.com/shader-slang/slang)**, the shader compiler torchvulkan builds with.
- **[softcookiepp](https://github.com/softcookiepp)**, for [ComfyUI PR #17681](https://github.com/Comfy-Org/ComfyUI/pull/17681), which brings torchvulkan into ComfyUI upstream.
- **xpnrt** (Reddit), for the Windows build steps and RX 6800 results.
- **PoizoneHelp** (Reddit) and **[misakaai-dev](https://github.com/misakaai-dev)**, for questioning the ROCm baseline, which corrected the Wan result.
- **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** and its contributors. The device patch follows ComfyUI's existing XPU/NPU/MLU backends.
- **[city96](https://github.com/city96/ComfyUI-GGUF)** (ComfyUI-GGUF, used for Wan) and **[calcuis](https://github.com/calcuis/gguf)** (gguf, used for Krea 2).
- **[madebyollin](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix)**, for the SDXL fp16-fix VAE.
- The creators of the models tested: Wan 2.2, Krea 2, Flux 2 Klein (Black Forest Labs), SDXL (Stability AI), Anima, and the community finetunes and merges used here.
- The PyTorch and ROCm teams, whose stack is the baseline everything here is measured against.

Reports from other RX 6000 cards are welcome: open an issue on this fork with your card, driver and numbers.
