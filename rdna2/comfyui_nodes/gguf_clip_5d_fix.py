"""ComfyUI node: calcuis' ClipLoaderGGUF plus one fix for metadata-less Qwen3-VL GGUF text encoders.
GGUF stores at most 4 dims, so the 5-D vision patch-embed conv weight [1152,3,2,16,16] arrives
as [3456,2,16,16] with nothing recording the original shape. Same data order, so reshape it back."""
import logging
import nodes

FIX = {"visual.patch_embed.proj.weight": (3, 2, 16, 16)}  # original trailing dims
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
_base = nodes.NODE_CLASS_MAPPINGS.get("ClipLoaderGGUF")  # calcuis' gguf node pack, loaded before this file
if _base is None:
    logging.error("gguf_clip_5d_fix: calcuis ClipLoaderGGUF not loaded; node not registered")
else:
    class ClipLoaderGGUF5DFix(_base):
        TITLE = "GGUF CLIP Loader (5-D fix)"
        def load_data(self, ckpt_paths):
            data = super().load_data(ckpt_paths)
            for sd in data:
                for k, tail in FIX.items():
                    t = sd.get(k)
                    if t is not None and t.dim() == 4 and t.shape[0] % tail[0] == 0 and tuple(t.shape[1:]) == tail[1:]:
                        sd[k] = t.reshape((t.shape[0] // tail[0],) + tail)
                        logging.info("gguf_clip_5d_fix: %s %s -> %s", k, tuple(t.shape), tuple(sd[k].shape))
            return data
    NODE_CLASS_MAPPINGS["ClipLoaderGGUF5DFix"] = ClipLoaderGGUF5DFix
    NODE_DISPLAY_NAME_MAPPINGS["ClipLoaderGGUF5DFix"] = "GGUF CLIP Loader (5-D fix)"
