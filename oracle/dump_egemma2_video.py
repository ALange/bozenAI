"""Reference vector of the EmbeddingGemma 2 video path (mlx_vlm): frames -> vision tower (140 soft tokens per frame) -> text tower.
Writes the frames as PNG files next to the dump so bozen reads the same pixels.
Run with oMLX's bundled Python:  PYTHONPATH=<oMLX site-packages> <python> oracle/dump_egemma2_video.py <model dir> <out dir> <image> [n_frames]"""
import sys, json, numpy as np
import mlx.core as mx
from pathlib import Path
from PIL import Image
from mlx_vlm.utils import load_model, load_processor
mdir, out, src = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
nf = int(sys.argv[4]) if len(sys.argv) > 4 else 4
model = load_model(mdir); proc = load_processor(mdir)
img = Image.open(src).convert("RGB")
w, h = img.size
frames = []
for i in range(nf):   # a slow pan over the image: crops of 3/4 size
    cw, ch = w * 3 // 4, h * 3 // 4
    x0 = (w - cw) * i // max(nf - 1, 1); y0 = (h - ch) * i // max(nf - 1, 1)
    f = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((320, 240)); f.save(out / f"frame{i}.png"); frames.append(np.asarray(f))
video = np.stack(frames)   # (T, H, W, 3) uint8
inputs = proc(text="<|video|>", videos=[video], return_tensors="mlx", do_sample_frames=False)
ids = np.array(inputs["input_ids"])[0]
print({k: tuple(v.shape) if hasattr(v, "shape") else v for k, v in inputs.items()})
res = model(**inputs)
vec = np.array(res.text_embeds.astype(mx.float32))[0]
ids.astype(np.int32).tofile(out / "video_ids.bin"); vec.astype(np.float32).tofile(out / "video_vec.bin")
json.dump({"frames": nf, "ids": int(len(ids))}, open(out / "video_meta.json", "w"))
print("ids", len(ids), ids[:4].tolist(), "vec[:4]", vec[:4])
