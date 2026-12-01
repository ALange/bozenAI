"""Reference dumps for the Qwen3-VL vision tower (Qwen3.8-Flash-Next / Qwen3.8-27B) with oMLX's bundled mlx_vlm.

Loads ONLY the vision_tower.* tensors (not the language model), runs the reference image processor and vision tower on a
deterministic test image, and writes raw little-endian files into <out_dir>:
  image.png              the test image (synthetic, 640x480, shapes + gradients)
  pixel_values.f32       processor output [N_patches, 1536] fp32
  grid.json              {"grid_thw": [t, h, w], "n_tokens": ..., "size": [H, W]}
  patch_embed.f32        patch embedding + interpolated position embedding [N, 1152]
  block0.f32             after vision block 0 [N, 1152]
  merger.f32             final merger output [N/4, out_hidden]

usage (oMLX python):
  PYTHONPATH=<framework-mlx-base site-packages> python3 oracle/vision_ref.py <model_dir> <out_dir> [image]
"""
import json, os, sys, glob
import numpy as np
import mlx.core as mx
from PIL import Image, ImageDraw

from mlx_vlm.models.qwen3_vl.vision import VisionModel
from mlx_vlm.models.qwen3_vl.config import VisionConfig
from mlx_vlm.models.qwen3_vl import processing_qwen3_vl as P


def test_image(path):
    w, h = 640, 480
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = (int(255 * x / w), int(255 * y / h), int(255 * ((x + y) % 97) / 96))
    d = ImageDraw.Draw(img)
    d.rectangle([60, 60, 260, 200], fill=(220, 30, 30))
    d.ellipse([340, 120, 560, 380], fill=(30, 200, 60))
    d.polygon([(100, 420), (250, 260), (400, 440)], fill=(40, 60, 230))
    d.text((70, 230), "bozenai vision", fill=(255, 255, 255))
    img.save(path)
    return img


def main():
    model_dir, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    vc = dict(cfg["vision_config"])
    vcfg = VisionConfig.from_dict(vc) if hasattr(VisionConfig, "from_dict") else VisionConfig(**{k: v for k, v in vc.items() if k in VisionConfig.__dataclass_fields__})
    model = VisionModel(vcfg)
    weights = {}
    for f in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        w = mx.load(f)
        for k, v in w.items():
            if k.startswith("vision_tower."):
                weights[k[len("vision_tower."):]] = v
    weights = model.sanitize(weights)
    f32 = os.environ.get("VREF_F32") == "1"   # fp32 reference (the error scale of the bf16 reference itself)
    if f32: weights = {k: v.astype(mx.float32) for k, v in weights.items()}
    model.load_weights(list(weights.items()), strict=False)
    mx.eval(model.parameters())

    img = Image.open(sys.argv[3]).convert("RGB") if len(sys.argv) > 3 else test_image(os.path.join(out, "image.png"))
    pp = json.load(open(os.path.join(model_dir, "preprocessor_config.json")))
    proc = P.Qwen3VLImageProcessor(**{k: v for k, v in pp.items() if k in ("patch_size", "merge_size", "temporal_patch_size", "image_mean", "image_std", "size", "min_pixels", "max_pixels")})
    res = proc([img])
    pv = np.asarray(res["pixel_values"], dtype=np.float32)
    grid = np.asarray(res["image_grid_thw"]).reshape(-1, 3)[0].tolist()
    pv.tofile(os.path.join(out, "pixel_values.f32"))
    gthw = mx.array([grid])

    x = mx.array(pv).astype(mx.float32 if f32 else mx.bfloat16)
    sfx = "_fp32" if f32 else ""
    h = model.patch_embed(x)
    h = h + model.fast_pos_embed_interpolate(gthw)
    np.asarray(h.astype(mx.float32)).tofile(os.path.join(out, "patch_embed" + sfx + ".f32"))
    rot = model.rot_pos_emb(gthw).reshape(h.shape[0], -1)
    cu = mx.array([0, grid[1] * grid[2]], dtype=mx.int32)
    h0 = model.blocks[0](h, cu_seqlens=cu, rotary_pos_emb=rot)
    np.asarray(h0.astype(mx.float32)).tofile(os.path.join(out, "block0" + sfx + ".f32"))
    hh = h
    for blk in model.blocks:
        hh = blk(hh, cu_seqlens=cu, rotary_pos_emb=rot)
    np.asarray(hh.astype(mx.float32)).tofile(os.path.join(out, "pre_merger" + sfx + ".f32"))
    full, _ = model(x, gthw)
    np.asarray(full.astype(mx.float32)).tofile(os.path.join(out, "merger" + sfx + ".f32"))
    json.dump({"grid_thw": grid, "n_patches": int(pv.shape[0]), "n_tokens": int(full.shape[0]), "out_hidden": int(full.shape[1]),
               "size": [img.size[1], img.size[0]]}, open(os.path.join(out, "grid.json"), "w"))
    print("grid", grid, "patches", pv.shape, "tokens", full.shape)


if __name__ == "__main__":
    main()
