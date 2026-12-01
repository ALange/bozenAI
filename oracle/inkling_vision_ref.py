"""Reference dumps for the Inkling 2 vision tower with oMLX's bundled mlx_vlm (vision weights only).

Writes into <out_dir>: pixel_values.f32 (processor blocks), grid.json, embed.f32 (after pre-LayerNorm, CLS first),
layer0.f32, pre_proj.f32 (after the last layer, CLS first), features.f32 ([tokens][2304]).
usage: PYTHONPATH=<framework-mlx-base site-packages> python3 oracle/inkling_vision_ref.py <model_dir> <out_dir> <image>
"""
import json, os, sys, glob
import numpy as np
import mlx.core as mx
from PIL import Image
from mlx_vlm.models.inkling2.vision import VisionModel
from mlx_vlm.models.inkling2.config import VisionConfig
from mlx_vlm.models.inkling2.processing_inkling2 import Inkling2ImageProcessor


def main():
    model_dir, out, path = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    vc = dict(cfg["vision_config"])
    vcfg = VisionConfig.from_dict(vc) if hasattr(VisionConfig, "from_dict") else VisionConfig(**{k: v for k, v in vc.items() if k in VisionConfig.__dataclass_fields__})
    model = VisionModel(vcfg)
    w = {}
    for f in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        for k, v in mx.load(f).items():
            if not k.startswith("vision_tower."):
                continue
            sub = k[len("vision_tower."):].removeprefix("backbone.")
            sub = (sub.replace("ln_pre.", "pre_layernorm.").replace(".ln_1.", ".layernorm_before.").replace(".ln_2.", ".layernorm_after.")
                      .replace(".ls_1.gamma", ".lambda_1").replace(".ls_2.gamma", ".lambda_2")
                      .replace(".mlp.c_fc.", ".mlp.fc1.").replace(".mlp.c_proj.", ".mlp.fc2."))
            w[sub] = v
    f32 = os.environ.get("VREF_F32") == "1"   # fp32 reference (the error scale of the bf16 reference itself)
    if f32: w = {k: v.astype(mx.float32) for k, v in w.items()}
    sfx = "_fp32" if f32 else ""
    model.load_weights(list(w.items()), strict=True)
    mx.eval(model.parameters())
    img = Image.open(path).convert("RGB")
    res = Inkling2ImageProcessor().preprocess([img])
    pv = res["pixel_values"]
    grid = np.asarray(res["image_grid_thw"]).tolist()[0]
    np.asarray(pv.astype(mx.float32)).tofile(os.path.join(out, "pixel_values.f32"))
    # stage dumps: re-run the forward with hooks on the layer list
    stages = {}
    orig = [l.__call__ for l in model.layers]
    class Hook:
        def __init__(self, i, layer): self.i, self.layer = i, layer
        def __call__(self, x, cos, sin):
            if self.i == 0: stages["embed"] = x
            y = type(self.layer).__call__(self.layer, x, cos, sin)
            if self.i == 0: stages["layer0"] = y
            if self.i == len(model.layers) - 1: stages["pre_proj"] = y
            return y
    model.layers = [Hook(i, l) for i, l in enumerate(model.layers)]
    feats = model(pv, image_grid_thw=mx.array([grid]))
    mx.eval(feats)
    for k, v in stages.items():
        np.asarray(v.astype(mx.float32)).tofile(os.path.join(out, k + sfx + ".f32"))
    np.asarray(feats.astype(mx.float32)).tofile(os.path.join(out, "features" + sfx + ".f32"))
    json.dump({"grid": grid, "tokens": int(feats.shape[0]), "size": [img.size[1], img.size[0]]}, open(os.path.join(out, "grid.json"), "w"))
    print("grid", grid, "features", feats.shape)


if __name__ == "__main__":
    main()
