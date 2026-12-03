"""Reference activations of the EmbeddingGemma 2 vision path (mlx_vlm): preprocessing output, tower stages, soft tokens, final vector.
Run with oMLX's bundled Python:  PYTHONPATH=<oMLX site-packages> <python> oracle/dump_egemma2_vision.py <model dir> <out dir> <image> [<image> ...]"""
import sys, json, numpy as np
import mlx.core as mx
from pathlib import Path
from mlx_vlm.utils import load_model, load_processor, load_image, prepare_inputs
from mlx_vlm.prompt_utils import get_chat_template
mdir, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
model = load_model(mdir); proc = load_processor(mdir)
meta = []
for n, path in enumerate(sys.argv[3:]):
    image = load_image(path)
    messages = [{"role": "user", "content": [{"type": "image"}]}]
    prompt = get_chat_template(proc, messages, add_generation_prompt=True)
    inputs = prepare_inputs(proc, images=[image], prompts=prompt, image_token_index=getattr(model.config, "image_token_index", None))
    ids = np.array(inputs["input_ids"])[0]
    pv = np.array(inputs["pixel_values"]); pos = np.array(inputs["image_position_ids"])
    print(path, image.size, "prompt:", repr(prompt), "ids", ids.shape, "pixel_values", pv.shape, pv.dtype, "pos", pos.shape, [k for k in inputs.keys()])
    vt = model.vision_tower
    px = mx.array(pv); pp = mx.array(pos)
    # stage by stage (copy of VisionModel.__call__ for the position-ids path)
    if px.ndim == 2: px = px[None]
    if pp.ndim == 2: pp = pp[None]
    if px.ndim == 4: px = px.reshape(-1, px.shape[-2], px.shape[-1]); pp = pp.reshape(-1, pp.shape[-2], 2)
    padding = mx.all(pp == -1, axis=-1)
    x = vt.patch_embedder.embed_patches(px, pp, padding)
    mask = ~padding
    am = mx.expand_dims(mask, 1) * mx.expand_dims(mask, 2)
    fill = mx.array(-1e4, dtype=x.dtype)
    am = mx.expand_dims(mx.where(am, mx.array(0.0, dtype=x.dtype), fill), 1)
    taps = {}
    h = x; taps["patch"] = h
    for i, layer in enumerate(vt.encoder.layers):
        h = layer(h, pp, am)
        if i in (0, 7, 15): taps[f"l{i}"] = h
    out_len = px.shape[1] // 9
    pooled, pmask = vt.pooler(h, pp, padding, output_length=out_len)
    taps["pooled"] = pooled
    soft = model.embed_vision(pooled)
    taps["soft"] = soft
    res = model(**inputs)
    vec = np.array(res.text_embeds.astype(mx.float32))[0]
    np.array(ids, dtype=np.int32).tofile(out / f"v{n}_ids.bin"); pv.astype(np.float32).tofile(out / f"v{n}_pixels.bin"); pos.astype(np.int32).tofile(out / f"v{n}_pos.bin")
    for k, v in taps.items(): np.array(v.astype(mx.float32)).tofile(out / f"v{n}_{k}.bin")
    vec.astype(np.float32).tofile(out / f"v{n}_vec.bin")
    meta.append({"path": path, "size": list(image.size), "ids": int(ids.shape[0]), "patches": list(pv.shape), "soft": int(soft.shape[-2])})
    print("  vec[:4]", vec[:4], "soft", soft.shape)
json.dump(meta, open(out / "vision_meta.json", "w"))
