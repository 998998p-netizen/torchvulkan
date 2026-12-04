# torchvulkan for RDNA2 (RX 6000) image and video generation

This branch, `rdna2/combined`, is **unofficial**. It is upstream torchvulkan v0.3.0 with six open pull requests merged, so that RX 6000 owners can try them in ComfyUI before they are reviewed and released. None of them is merged upstream yet. Use the official release if you want a supported build.

RDNA2 has no matrix cores and only partial ROCm support (gfx1030). These changes make torchvulkan, which runs on plain Vulkan through Mesa's RADV driver, as fast as or faster than ROCm on an RX 6900 XT for the models below.

This branch, the guide, and PRs #116–#119 were written by Claude Code (Anthropic's AI coding agent), working at this fork owner's suggestion on their RX 6900 XT. They chose what to test and approved what to publish. The other changes are other people's work, credited below.

## What's in it

| PR | Author | What it does |
| --- | --- | --- |
| [#94](https://github.com/zainsharief/torchvulkan/pull/94) | pdale-boop | float16 matmul and attention on RDNA2's packed `v_dot2` instructions. This is most of the speedup. |
| [#93](https://github.com/zainsharief/torchvulkan/pull/93) | hartmark | Faster group norm and nearest upsampling (VAE decoders) |
| [#116](https://github.com/zainsharief/torchvulkan/pull/116) | Claude Code (this fork) | Tiled kernel for transposing copies (9 → 120 GB/s) |
| [#117](https://github.com/zainsharief/torchvulkan/pull/117) | Claude Code (this fork) | Attention autotuning stays within VRAM (it could spill ~10 GB on the first run) |
| [#118](https://github.com/zainsharief/torchvulkan/pull/118) | Claude Code (this fork) | Faster broadcast elementwise ops |
| [#119](https://github.com/zainsharief/torchvulkan/pull/119) | Claude Code (this fork) | Past the VRAM budget, use system RAM instead of evicting other programs. **Without it, a model that fills VRAM can starve the desktop compositor** (garbled screen, sometimes a reboot). |

The branch's merge commits are these PRs' current heads, unchanged.

## Results

RX 6900 XT (16 GB), Linux, Mesa 26.3.1 RADV. ROCm is the official torch 2.15.0+rocm7.14 wheel with default settings (plus `TORCH_DISABLE_NATIVE_JIT=1`, without which torch 2.15's bmm doesn't compile for gfx1030). Same ComfyUI commit, seeds and workflows on both. Seconds per sampling step, from warm runs (the first run tunes kernels):

| Model | ROCm | torchvulkan 0.3.0 | this branch | vs ROCm |
| --- | --- | --- | --- | --- |
| Wan 2.2 I2V 14B, Q4_K_M GGUF, 480×480, 33 frames | 18.4 | 25.8 | **~9.5** ¹ | 1.9× faster |
| Anima, 1024², CFG 4 | 2.16–2.19 | 3.00 | **1.35–1.39** | 1.6× faster |
| Krea 2 Turbo, Q4_K_M GGUF, 1024², 8 steps | 6.3 | — ² | **5.0** | 1.2× faster |
| SDXL (Illustrious checkpoint), 1024², CFG 6 | ~0.50 | 1.12 | **0.49** | even per step ³ |
| Flux 2 Klein 9B, fp8, 1024², 4 steps | 2.8–3.75 | 12.3 | **3.1** ¹ | even |

¹ Measured on the build without #93 and #119, which don't change these models' sampling kernels.
² Not measured: on 0.3.0 this model filled VRAM and crashed the desktop compositor (the bug #119 fixes).
³ Per image, SDXL's fp32 VAE decode is ~1 s slower than ROCm. With the fp16-fix VAE (below) a 10-step image takes 6.5 s against ROCm's 7.5 s.

Anima and SDXL images match ROCm's as closely as the 0.3.0 release's do (31–41 dB PSNR, same seeds); Wan frames match visually. `tests/test_pytorch_ops.py`: 5817 passed, 1 failed (`grid_sampler_2d` float64, which also fails on v0.3.0).

## Build

Linux, Python 3.12. You need the Vulkan headers and loader, a C++20 compiler and [Slang](https://github.com/shader-slang/slang/releases) (`slangc` on `PATH`; tested with 2026.10.2), as in the upstream [Building from source](README.md#building-from-source).

```bash
git clone --recursive -b rdna2/combined https://github.com/998998p-netizen/torchvulkan
python3.12 -m venv venv && . venv/bin/activate
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install scikit-build-core setuptools_scm ninja
pip install --no-build-isolation ./torchvulkan
python -c "import torch, torchvulkan; print(torch.ones(2, device='vulkan') * 2)"
```

PyTorch must be the CPU build: torchvulkan supplies the GPU. Install torchvision from the same index, or ComfyUI's requirements may pull a CUDA build from PyPI.

## ComfyUI

1. Install ComfyUI's requirements into the same venv: `pip install -r requirements.txt`. torch and torchvision are already satisfied by the CPU builds above.
2. Register the vulkan device: from your ComfyUI folder, `git apply /path/to/torchvulkan/rdna2/comfyui-vulkan-device.patch`. It is ~45 lines in `comfy/model_management.py` and applies to ComfyUI master as of 2026-12-03.
3. Copy `rdna2/comfyui_nodes/vulkan_linear_fix.py` into `ComfyUI/custom_nodes/`. It works around a slow `F.linear` path that is still open upstream (Anima: 1.7 → 1.4 s/step).
4. Start ComfyUI normally (`python main.py`). The log should say `Device: vulkan:0 AMD Radeon RX 6900 XT (RADV NAVI21)`.

The first run of each model is slow while kernels are tuned. Results are cached in `~/.cache/torchvulkan`.

## Tips

- **VAE decode:** use VAE Decode (Tiled) for large images. The fp32 3×3 convolutions in SDXL-style VAEs are the slowest remaining part.
- **SDXL:** download [sdxl-vae-fp16-fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix), load it with a separate VAE Loader, and start ComfyUI with `--fp16-vae`. That halves decode time. With the checkpoint's own VAE, `--fp16-vae` gives black images. `--fp16-vae` applies to every model's VAE, so check other models' outputs before leaving it on.
- **Krea 2 GGUF:** city96's ComfyUI-GGUF rejects the `krea2` architecture. [calcuis/gguf](https://github.com/calcuis/gguf)'s `LoaderGGUF` loads it.
- **VRAM:** torchvulkan keeps freed memory cached up to its budget, so VRAM use looks high. With #119, overflow goes to system RAM (slower, but the desktop keeps working). Don't run models that nearly fill VRAM on builds without #119.

## Known limits

- fp32 convolutions (SDXL VAE decode) run ~2.5× slower than MIOpen.
- `F.linear` on ComfyUI's weights still needs the custom node above.
- Tested on one card (RX 6900 XT) and one driver (Mesa 26.3.1 RADV). #94 was also tested by its author on an RX 6800 XT, under Windows and RADV.

## Credits

- **[zainsharief](https://github.com/zainsharief)** and torchvulkan's contributors, for the backend itself.
- **[pdale-boop](https://github.com/pdale-boop)**, for #94's dot2 matmul and attention, which is most of the speedup here, and for the RDNA2 measurements in that PR.
- **[hartmark](https://github.com/hartmark)**, for #93, and for the combined-branch idea (his `stack/combined`).
- **Valve and the Mesa RADV/ACO developers**, for the driver and for `VK_VALVE_shader_mixed_float_dot_product`, which #94 uses.
- **[Slang](https://github.com/shader-slang/slang)**, the shader compiler torchvulkan builds with.
- **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** and its contributors. The device patch follows ComfyUI's existing XPU/NPU/MLU backends.
- **[city96](https://github.com/city96/ComfyUI-GGUF)** (ComfyUI-GGUF, used for Wan) and **[calcuis](https://github.com/calcuis/gguf)** (gguf, used for Krea 2).
- **[madebyollin](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix)**, for the SDXL fp16-fix VAE.
- The creators of the models tested: Wan 2.2, Krea 2, Flux 2 Klein (Black Forest Labs), SDXL (Stability AI), Anima, and the community finetunes and merges used here.
- The PyTorch and ROCm teams, whose stack is the baseline everything here is measured against.

Reports from other RX 6000 cards are welcome: open an issue on this fork with your card, driver and numbers.
